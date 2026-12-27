"""Claude (Anthropic API) provider adapter."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from atomics.providers import pricing
from atomics.providers._tool_dialects import (
    anthropic_history_messages,
    anthropic_text,
    anthropic_tool_payload,
    injected_history,
    parse_anthropic_tool_calls,
)
from atomics.providers.base import (
    BaseProvider,
    ChatMessage,
    ProviderResponse,
    ToolSchema,
    compute_tps,
)
from atomics.providers.effort import claude_request, normalize_effort
from atomics.providers.toolcalls import ToolStep

if TYPE_CHECKING:
    import anthropic

# Pricing per 1M tokens (input / output). Sourced from the central pricing
# module; re-exported here for backward compatibility.
MODEL_PRICING = pricing.CLAUDE_PRICING
DEFAULT_PRICING = pricing.CLAUDE_DEFAULT


def _estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    return pricing.estimate_cost(
        model,
        input_tokens,
        output_tokens,
        table=MODEL_PRICING,
        default=DEFAULT_PRICING,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
    )


_DEFAULT_THINKING_BUDGET = 10_000


def _temperature_body(temperature: float) -> dict[str, float]:
    """SDK 1.x dropped ``temperature`` from ``messages.create``; API 2023-06-01 still takes it."""
    return {"temperature": temperature}


class ClaudeProvider(BaseProvider):
    supports_tools = True

    def __init__(
        self,
        api_key: str,
        default_model: str = "claude-sonnet-4-6",
        *,
        client: anthropic.AsyncAnthropic | None = None,
    ) -> None:
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise ImportError(
                    "anthropic is required for the Claude provider. "
                    "Install with: uv sync --extra claude"
                ) from exc
            from atomics.validation import safe_async_httpx2_client

            client = anthropic.AsyncAnthropic(
                api_key=api_key,
                http_client=safe_async_httpx2_client(),
            )
        self._client = client
        self._default_model = default_model

    @property
    def name(self) -> str:
        return "claude"

    @property
    def default_model(self) -> str | None:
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
        _ = reasoning_mode
        thinking_block, extra = claude_request(
            model=model,
            thinking=thinking,
            thinking_budget=thinking_budget,
            effort=effort,
            default_budget=_DEFAULT_THINKING_BUDGET,
        )
        reasoning_request = {**({"thinking": thinking_block} if thinking_block else {}), **extra}

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": list(messages),
        }
        kwargs.update(extra)

        if thinking_block is not None:
            budget = thinking_budget or _DEFAULT_THINKING_BUDGET
            kwargs["max_tokens"] = max_tokens + budget
            kwargs["thinking"] = thinking_block
            if system:
                kwargs["system"] = system
        else:
            kwargs["max_tokens"] = max_tokens
            kwargs["system"] = system or "You are a helpful assistant."
            # Anthropic requires temperature=1 when extended thinking is enabled,
            # so only forward an explicit temperature when thinking is off.
            if temperature is not None:
                kwargs["extra_body"] = _temperature_body(temperature)

        t0 = time.monotonic()
        response = await self._client.messages.create(**kwargs)
        latency = (time.monotonic() - t0) * 1000

        text = ""
        thinking_text = ""
        for block in response.content:
            if getattr(block, "type", "") == "thinking":
                thinking_text += getattr(block, "thinking", "")
            elif getattr(block, "type", "") == "text":
                text += getattr(block, "text", "")

        if not text and response.content:
            text = getattr(response.content[0], "text", "")

        inp = response.usage.input_tokens
        out = response.usage.output_tokens
        # Anthropic bills extended-thinking tokens as ordinary output and does not
        # expose a separate thinking-token count, so this is 0 in production; the
        # getattr keeps the value truthful if a future/usage object ever reports one.
        thinking_tokens = getattr(response.usage, "thinking_tokens", 0) or 0
        cache_read = getattr(response.usage, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(response.usage, "cache_creation_input_tokens", 0) or 0

        tps = compute_tps(out, latency / 1000)

        return ProviderResponse(
            text=text,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=inp + out,
            model=model,
            latency_ms=round(latency, 2),
            estimated_cost_usd=round(_estimate_cost(model, inp, out, cache_read, cache_write), 6),
            tokens_per_second=round(tps, 2) if tps is not None else None,
            thinking_tokens=thinking_tokens,
            thinking_text=thinking_text,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            raw=response.model_dump() if hasattr(response, "model_dump") else None,
            effort=normalize_effort(effort),
            reasoning_request=reasoning_request or None,
        )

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
        """Messages API with tool schemas attached.

        Thinking stays off here: extended thinking forces temperature=1 and
        changes the block structure, and the measurement is about which call the
        model makes, not how it deliberates. ``effort`` still forwards
        ``output_config`` so the tool channel sees the same dial as prose.
        """
        del thinking, thinking_budget, reasoning_mode
        model = model or self._default_model

        if history and injected_tool_output is not None:
            raise ValueError("pass history or injected_tool_output, not both")
        if injected_tool_output is not None:
            history = injected_history(injected_tool_output)
        messages: list[dict[str, Any]] = [
            *({"role": m["role"], "content": m["content"]} for m in prior_messages),
            {"role": "user", "content": prompt},
        ]
        messages.extend(anthropic_history_messages(history))

        _thinking_block, extra = claude_request(
            model=model,
            thinking=False,
            thinking_budget=None,
            effort=effort,
        )
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "system": system or "You are a helpful assistant.",
            "tools": anthropic_tool_payload(list(tools)),
        }
        if temperature is not None:
            kwargs["extra_body"] = _temperature_body(temperature)
        kwargs.update(extra)
        t0 = time.monotonic()
        response = await self._client.messages.create(**kwargs)
        latency = (time.monotonic() - t0) * 1000

        blocks = list(response.content or [])
        inp = response.usage.input_tokens
        out = response.usage.output_tokens
        cache_read = getattr(response.usage, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(response.usage, "cache_creation_input_tokens", 0) or 0

        return ProviderResponse(
            text=anthropic_text(blocks),
            input_tokens=inp,
            output_tokens=out,
            total_tokens=inp + out,
            model=model,
            latency_ms=round(latency, 2),
            estimated_cost_usd=round(_estimate_cost(model, inp, out, cache_read, cache_write), 6),
            tokens_per_second=compute_tps(out, latency / 1000),
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
            raw=response.model_dump() if hasattr(response, "model_dump") else None,
            finish_reason=getattr(response, "stop_reason", None),
            tool_calls=parse_anthropic_tool_calls(blocks),
            effort=normalize_effort(effort),
            reasoning_request=extra or None,
        )

    async def health_check(self) -> bool:
        try:
            resp = await self.generate("Say OK.", max_tokens=8)
            return len(resp.text) > 0
        except Exception:
            return False
