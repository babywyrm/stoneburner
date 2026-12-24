"""Shared tool-calling implementation for OpenAI-compatible HTTP providers.

vllm, llamacpp, groq, together and gemini all POST to a `/chat/completions`
endpoint with the same request and response shape, differing only in base URL,
auth headers, and cost table. Implementing `generate_with_tools` five times would
mean five places for the request body to drift; this mixin implements it once
against the attributes all five already define.

`HostedChatProvider` adds the one `generate()` that groq and together share
byte for byte. vllm, llamacpp and gemini keep their own: vLLM's reasoning-content
accounting and Gemini's request shape differ in ways that matter.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from atomics.providers._tool_dialects import (
    injected_history,
    openai_history_messages,
    openai_tool_payload,
    parse_openai_tool_calls,
)
from atomics.providers.base import (
    BaseProvider,
    ChatMessage,
    ProviderResponse,
    ToolSchema,
    compute_tps,
    extract_openai_usage,
)
from atomics.providers.effort import apply_chat_effort, normalize_effort
from atomics.providers.outcomes import capped_outcome, strip_thinking_tags
from atomics.providers.toolcalls import ToolStep, append_unrequested_tool_calls
from atomics.validation import safe_async_httpx_transport


def message_thinking_text(message: Mapping[str, Any]) -> str:
    """CoT text from an OpenAI-compat chat message (`reasoning_content` or `reasoning`)."""
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def usage_reasoning_tokens(
    usage: Mapping[str, Any], thinking_text: str, text: str, out: int
) -> int:
    reported = usage.get("reasoning_tokens")
    if reported is None:
        details = usage.get("completion_tokens_details") or {}
        reported = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if reported is not None and not isinstance(reported, bool):
        return max(0, int(reported))
    generated_chars = len(thinking_text) + len(text)
    if generated_chars > 0 and out > 0 and thinking_text:
        return round(out * len(thinking_text) / generated_chars)
    return 0


def extract_openai_reasoning(
    raw_text: str,
    message: Mapping[str, Any],
    usage: Mapping[str, Any],
    out: int,
) -> tuple[str, str, int]:
    """Split `<think>` or `reasoning_content` from visible text and count reasoning tokens."""
    native = message_thinking_text(message).strip()
    clean_text, tagged = strip_thinking_tags(raw_text)
    if tagged:
        thinking_text = f"{native}\n\n{tagged}".strip() if native else tagged
    else:
        thinking_text = native
    thinking_tokens = usage_reasoning_tokens(usage, thinking_text, clean_text, out)
    return clean_text, thinking_text, thinking_tokens


class OpenAICompatibleTools:
    """Implements `generate_with_tools` for `/chat/completions` providers."""

    supports_tools = True

    # Appended to _base_url. llamacpp mounts the OpenAI surface under /v1 while
    # the others fold that into their base URL already.
    _tool_path = "/chat/completions"

    def _tool_headers(self) -> dict[str, str]:
        """Auth headers for the tool request.

        Reuses the provider's own `_headers()` where it has one; llamacpp is
        unauthenticated and has none.
        """
        headers = getattr(self, "_headers", None)
        if callable(headers):
            return dict(headers())
        return {"Content-Type": "application/json"}

    def _tool_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Cost for a tool request. Self-hosted providers override to stay at zero."""
        return 0.0

    def _augment_tool_body(
        self,
        body: dict[str, Any],
        *,
        model: str,
        thinking: bool | None,
        thinking_budget: int | None,
        effort: str | None,
    ) -> dict[str, Any] | None:
        """Optional extra chat-body keys. vLLM adds Qwen template fields."""
        del body, model, thinking, thinking_budget, effort
        return None

    async def generate_with_tools(
        self,
        prompt: str,
        *,
        tools: Sequence[ToolSchema],
        system: str = "",
        model: str | None = None,
        max_tokens: int = 1024,
        injected_tool_output: str | None = None,
        history: Sequence[ToolStep] = (),
        prior_messages: Sequence[ChatMessage] = (),
        thinking: bool | None = None,
        thinking_budget: int | None = None,
        temperature: float | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
    ) -> ProviderResponse:
        del reasoning_mode
        this: Any = self
        model = model or this._default_model

        if history and injected_tool_output is not None:
            raise ValueError("pass history or injected_tool_output, not both")
        if injected_tool_output is not None:
            history = injected_history(injected_tool_output)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system or "You are a helpful assistant."},
            *({"role": m["role"], "content": m["content"]} for m in prior_messages),
            {"role": "user", "content": prompt},
        ]
        messages.extend(openai_history_messages(history))

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": False,
            "tools": openai_tool_payload(list(tools)),
        }
        if temperature is not None:
            body["temperature"] = temperature
        reasoning_request = apply_chat_effort(body, effort)
        extra = self._augment_tool_body(
            body,
            model=model,
            thinking=thinking,
            thinking_budget=thinking_budget,
            effort=effort,
        )
        if extra:
            reasoning_request = {**(reasoning_request or {}), **extra}

        url = f"{this._base_url}{self._tool_path}"
        t0 = time.monotonic()
        try:
            response = await this._client.post(
                url,
                json=body,
                headers=self._tool_headers(),
                timeout=this._timeout,
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to endpoint at {this._base_url} — is it running?"
            ) from exc
        latency_ms = round((time.monotonic() - t0) * 1000, 2)

        data = response.json()
        choice = data["choices"][0] if data.get("choices") else {}
        message = choice.get("message") or {}
        tool_calls = parse_openai_tool_calls(message)
        inp, out, total, usage = extract_openai_usage(data)
        text, thinking_text, thinking_tokens = extract_openai_reasoning(
            message.get("content") or "", message, usage, out
        )
        finish_reason = choice.get("finish_reason")

        return ProviderResponse(
            text=text,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=total,
            model=model,
            latency_ms=latency_ms,
            estimated_cost_usd=round(self._tool_cost(model, inp, out), 6),
            tokens_per_second=compute_tps(out, latency_ms / 1000),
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


class HostedChatProvider(OpenAICompatibleTools, BaseProvider):
    """A bearer-token cloud API that speaks plain Chat Completions."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        default_model: str,
        timeout: float,
        client: httpx.AsyncClient | None,
    ) -> None:
        self._name = name
        self._base_url = base_url
        self._api_key = api_key
        self._default_model = default_model
        self._timeout = timeout
        self._client = client or httpx.AsyncClient(
            follow_redirects=False, transport=safe_async_httpx_transport()
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def default_model(self) -> str:
        return self._default_model

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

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
        reasoning_request = apply_chat_effort(body, effort)

        t0 = time.monotonic()
        response = await self._client.post(
            f"{self._base_url}/chat/completions",
            json=body,
            headers=self._headers(),
            timeout=self._timeout,
        )
        response.raise_for_status()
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
            estimated_cost_usd=round(self._tool_cost(model, inp, out), 6),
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
            resp = await self.generate("Say OK.", max_tokens=8)
            return len(resp.text) > 0
        except Exception:
            return False
