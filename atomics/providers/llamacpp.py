"""llama.cpp server provider adapter — direct local inference without Ollama.

Targets the llama.cpp HTTP server (llama-server / llama-cpp-python),
which exposes an OpenAI-compatible /v1/chat/completions endpoint.

Start the server: llama-server -m model.gguf --port 8080
Auth: none (local server).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import httpx

from atomics.providers._openai_compat import OpenAICompatibleTools, extract_openai_reasoning
from atomics.providers._tool_dialects import parse_openai_tool_calls
from atomics.providers.base import (
    BaseProvider,
    ChatMessage,
    ProviderResponse,
    compute_tps,
    extract_openai_usage,
)
from atomics.providers.effort import apply_chat_effort, normalize_effort
from atomics.providers.outcomes import capped_outcome
from atomics.providers.toolcalls import append_unrequested_tool_calls


def _thinking_switch(body: dict[str, Any], thinking: bool | None) -> dict[str, Any] | None:
    """Set llama-server's per-request reasoning switch; None keeps its default.

    llama-server (``--jinja``) reads ``enable_thinking`` from
    ``chat_template_kwargs`` for any reasoning template, not only Qwen's.
    """
    if thinking is None:
        return None
    kwargs = {"enable_thinking": thinking}
    body["chat_template_kwargs"] = kwargs
    return {"chat_template_kwargs": kwargs}


class LlamaCppProvider(OpenAICompatibleTools, BaseProvider):
    """llama.cpp server adapter via OpenAI-compatible Chat Completions API."""

    # llama.cpp mounts the OpenAI surface under /v1; the other compatible
    # providers fold that into their base URL.
    _tool_path = "/v1/chat/completions"

    def _augment_tool_body(
        self,
        body: dict[str, Any],
        *,
        model: str,
        thinking: bool | None,
        thinking_budget: int | None,
        effort: str | None,
    ) -> dict[str, Any] | None:
        del model, thinking_budget, effort
        return _thinking_switch(body, thinking)

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        default_model: str = "local",
        *,
        timeout: float = 300.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._default_model = default_model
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
        return "llamacpp"

    @property
    def default_model(self) -> str:
        return self._default_model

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

        chat_messages = [
            {"role": "system", "content": system or "You are a helpful assistant."},
            *messages,
        ]

        body: dict[str, Any] = {
            "messages": chat_messages,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = temperature
        effort_request = apply_chat_effort(body, effort)
        switch = _thinking_switch(body, thinking)
        reasoning_request = {**(effort_request or {}), **switch} if switch else effort_request
        del thinking_budget, reasoning_mode

        t0 = time.monotonic()
        try:
            response = await self._client.post(
                f"{self._base_url}/v1/chat/completions",
                json=body,
                timeout=self._timeout,
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to llama.cpp server at {self._base_url} — "
                f"start with: llama-server -m model.gguf --port 8080"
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
            tps_basis="wall_clock",
            thinking_tokens=thinking_tokens,
            thinking_text=thinking_text,
            raw=data,
            outcome=None
            if tool_calls
            else capped_outcome(finish_reason, text, out, thinking_tokens),
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            tool_calls=tool_calls,
            effort=normalize_effort(effort),
            reasoning_request=reasoning_request,
        )

    async def health_check(self) -> bool:
        try:
            response = await self._client.get(
                f"{self._base_url}/health",
                timeout=5.0,
            )
            return response.status_code == 200
        except Exception:
            return False
