"""vLLM / OpenAI-compatible provider adapter.

Speaks the OpenAI /v1/chat/completions API, which is the wire-format
dialect exposed by vLLM, LiteLLM, and any OpenAI-compatible gateway.
This is NOT the OpenAI cloud service — it connects to a local endpoint
(e.g. a LiteLLM gateway at http://gpu-host:8000/v1).

The provider name is "vllm" to make it explicit that this is a local
inference backend, not the OpenAI company.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from atomics.benchmark.model_classes import classify_model, supports_thinking
from atomics.providers._openai_compat import (
    OpenAICompatibleTools,
    extract_openai_reasoning,
)
from atomics.providers._openai_compat import (
    usage_reasoning_tokens as _usage_reasoning_tokens,  # noqa: F401
)
from atomics.providers._tool_dialects import parse_openai_tool_calls
from atomics.providers.base import (
    BaseProvider,
    ChatMessage,
    ModelInfo,
    ProviderResponse,
    compute_tps,
    extract_openai_usage,
)
from atomics.providers.effort import apply_chat_effort, normalize_effort, qwen_template_effort
from atomics.providers.outcomes import capped_outcome
from atomics.providers.toolcalls import append_unrequested_tool_calls

_THINKING_MODEL_PREFIXES: tuple[str, ...] = ("qwen3", "qwen4", "deepseek-r1")


def _model_leaf(model: str) -> str:
    return model.rsplit("/", 1)[-1].lower()


def _model_supports_thinking(model: str) -> bool:
    leaf = _model_leaf(model)
    return any(leaf.startswith(p) for p in _THINKING_MODEL_PREFIXES)


def _is_qwen3(model: str) -> bool:
    return _model_leaf(model).startswith("qwen3")


def _qwen_thinking_extras(
    body: dict[str, Any],
    *,
    model: str,
    use_thinking: bool,
    effort: str | None,
    thinking_budget: int | None,
) -> dict[str, Any]:
    """Write Qwen/SGLang thinking keys onto an OpenAI-compat chat body."""
    native: dict[str, object] = {}
    if not _model_supports_thinking(model):
        return native
    template_kwargs: dict[str, object] = {"enable_thinking": use_thinking}
    if use_thinking and _is_qwen3(model):
        template_effort = qwen_template_effort(effort)
        if template_effort is not None:
            template_kwargs["reasoning_effort"] = template_effort
    body["chat_template_kwargs"] = template_kwargs
    native["chat_template_kwargs"] = template_kwargs
    if use_thinking and _is_qwen3(model) and thinking_budget is not None:
        custom = {"thinking_budget": thinking_budget}
        body["custom_params"] = custom
        native["custom_params"] = custom
    return native


def _swap_loaded(entry: dict[str, Any]) -> bool | None:
    """llama-swap / Strata ``status.value``; None when the server has no such field."""
    status = entry.get("status")
    if not isinstance(status, dict):
        return None
    value = status.get("value")
    if not isinstance(value, str):
        return None
    return value == "loaded"


def _listed_context(entry: dict[str, Any]) -> int | None:
    for key in ("max_model_len", "context_length"):
        raw = entry.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
            return raw
    return None


class VllmProvider(OpenAICompatibleTools, BaseProvider):
    """Provider for vLLM / OpenAI-compatible inference endpoints.

    Targets any server that implements POST /v1/chat/completions and
    GET /v1/models (vLLM, LiteLLM, llama.cpp server, llama-swap, Strata).
    llama-swap and Strata add ``status.value`` (``loaded`` or not) and a
    context length; ``list_models`` keeps both. A plain vLLM listing has
    neither, and those keys stay absent.

    Thinking mode for qwen3- and qwen4-family models is controlled via
    ``chat_template_kwargs.enable_thinking``. ``--effort`` is dual-written:
    top-level ``reasoning_effort`` for OpenAI-compat gateways, and
    ``chat_template_kwargs.reasoning_effort`` (low/medium/xhigh) for Qwen
    Jinja templates that ignore unknown keys. ``--thinking-budget`` is sent
    as SGLang ``custom_params.thinking_budget`` when thinking is on.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        default_model: str = "qwen2.5:3b",
        api_key: str = "dummy",
        *,
        timeout: float = 300.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
        self._api_key = api_key
        self._timeout = timeout
        if client is not None:
            self._client = client
        else:
            from atomics.validation import safe_async_httpx_transport

            self._client = httpx.AsyncClient(
                follow_redirects=False, transport=safe_async_httpx_transport()
            )

    @property
    def name(self) -> str:
        return "vllm"

    @property
    def default_model(self) -> str | None:
        return self._default_model

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _augment_tool_body(
        self,
        body: dict[str, Any],
        *,
        model: str,
        thinking: bool | None,
        thinking_budget: int | None,
        effort: str | None,
    ) -> dict[str, Any] | None:
        use_thinking = thinking if thinking is not None else _model_supports_thinking(model)
        extra = _qwen_thinking_extras(
            body,
            model=model,
            use_thinking=use_thinking,
            effort=effort,
            thinking_budget=thinking_budget,
        )
        return extra or None

    async def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        model: str | None = None,
        max_tokens: int = 1024,
        thinking: bool | None = None,
        thinking_budget: int | None = None,
        temperature: float | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
    ) -> ProviderResponse:
        return await self.generate_chat(
            [{"role": "user", "content": prompt}],
            system=system,
            model=model,
            max_tokens=max_tokens,
            thinking=thinking,
            thinking_budget=thinking_budget,
            temperature=temperature,
            effort=effort,
            reasoning_mode=reasoning_mode,
        )

    async def generate_chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        system: str = "",
        model: str | None = None,
        max_tokens: int = 1024,
        thinking: bool | None = None,
        thinking_budget: int | None = None,
        temperature: float | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
    ) -> ProviderResponse:
        model = model or self._default_model
        _ = reasoning_mode

        use_thinking = thinking if thinking is not None else _model_supports_thinking(model)

        chat_messages = [
            {"role": "system", "content": system or "You are a helpful assistant."},
            *messages,
        ]

        body: dict[str, Any] = {
            "model": model,
            "messages": chat_messages,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature
        native: dict[str, object] = {}
        reasoning_request = apply_chat_effort(body, effort)
        if reasoning_request:
            native.update(reasoning_request)

        native.update(
            _qwen_thinking_extras(
                body,
                model=model,
                use_thinking=use_thinking,
                effort=effort,
                thinking_budget=thinking_budget,
            )
        )

        t0 = time.monotonic()
        try:
            response = await self._client.post(
                f"{self._base_url}/chat/completions",
                json=body,
                headers=self._headers(),
                timeout=self._timeout,
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to vLLM endpoint at {self._base_url} — is it running?"
            ) from exc

        latency_ms = round((time.monotonic() - t0) * 1000, 2)

        data = response.json()
        choice = data["choices"][0] if data.get("choices") else {}
        message = choice.get("message") or {}
        tool_calls = parse_openai_tool_calls(message)
        inp, out, total, usage = extract_openai_usage(data)
        clean_text, thinking_text, thinking_tokens = extract_openai_reasoning(
            message.get("content") or "", message, usage, out
        )
        text = append_unrequested_tool_calls(clean_text, tool_calls)
        finish_reason = choice.get("finish_reason")

        # OpenAI-compatible HTTP call to a local gateway: latency is end-to-end
        # (network + queue + decode), so throughput is reported on wall-clock basis.
        tps = compute_tps(out, latency_ms / 1000)

        return ProviderResponse(
            text=text,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=total,
            model=model,
            latency_ms=latency_ms,
            estimated_cost_usd=0.0,
            tokens_per_second=tps,
            thinking_tokens=thinking_tokens,
            thinking_text=thinking_text,
            raw=data,
            outcome=None
            if tool_calls
            else capped_outcome(finish_reason, text, out, thinking_tokens),
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            tool_calls=tool_calls,
            effort=normalize_effort(effort),
            reasoning_request=native or None,
        )

    async def list_models(self) -> list[ModelInfo]:
        """Fetch available models from the OpenAI-compatible /v1/models endpoint."""
        try:
            response = await self._client.get(
                f"{self._base_url}/models",
                headers=self._headers(),
                timeout=10.0,
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to vLLM endpoint at {self._base_url} — is it running?"
            ) from exc

        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("data", []), list):
            raise ValueError("Invalid JSON payload from vLLM /models")
        results: list[ModelInfo] = []
        for entry in data.get("data", []):
            if not isinstance(entry, dict):
                continue
            name: str = entry.get("id", "")
            row: ModelInfo = {
                "name": name,
                "size_gb": 0.0,
                "parameter_size": "",
                "family": name.split(":")[0] if ":" in name else name.split("/")[-1],
                "model_class": classify_model(name).value,
                "thinking": supports_thinking(name),
            }
            loaded = _swap_loaded(entry)
            if loaded is not None:
                row["loaded"] = loaded
            context = _listed_context(entry)
            if context is not None:
                row["context"] = context
            results.append(row)
        return results

    async def health_check(self) -> bool:
        try:
            response = await self._client.get(
                f"{self._base_url}/models",
                headers=self._headers(),
                timeout=5.0,
            )
            return response.status_code == 200
        except Exception:
            return False
