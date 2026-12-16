"""Abstract base for all LLM provider adapters."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from inspect import isawaitable
from typing import Any, Literal, TypedDict

from atomics.providers.outcomes import ProviderOutcome
from atomics.providers.toolcalls import ToolCall, ToolStep

ToolSchema = Mapping[str, object]
ModelInfo = dict[str, str | float | bool | int]


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


@dataclass
class ProviderResponse:
    text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    model: str
    latency_ms: float
    estimated_cost_usd: float
    tokens_per_second: float | None = None
    # How tokens_per_second was measured, so cross-provider comparisons are honest:
    #   "wall_clock"  — total output tokens / end-to-end request time (includes
    #                   network + queue + prompt processing; API providers).
    #   "generation"  — total output tokens / pure decode time (local providers
    #                   that report a generation duration, e.g. Ollama eval_duration).
    tps_basis: str = "wall_clock"
    thinking_tokens: int = 0
    thinking_text: str = ""
    # Prompt-caching usage (providers that support it; 0 elsewhere).
    # cache_read_tokens: input tokens served from cache (billed at a discount).
    # cache_write_tokens: input tokens written to cache (billed at a premium).
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    raw: dict[str, Any] | None = field(default=None, repr=False)
    outcome: ProviderOutcome | None = None
    finish_reason: str | None = None
    # Structured calls the model asked to make. Empty for every text-only
    # response, which is all of them outside the toolcall suite.
    tool_calls: tuple[ToolCall, ...] = ()
    # Shared operator dials and the native payload actually sent. Empty
    # when the call used provider defaults.
    effort: str | None = None
    reasoning_mode: str | None = None
    reasoning_request: dict[str, Any] | None = field(default=None, repr=False)

    def __setattr__(self, name: str, value: object) -> None:
        if name == "finish_reason" and "finish_reason" in self.__dict__:
            outcome = self.__dict__.get("outcome")
            if isinstance(outcome, ProviderOutcome) and value != outcome.finish_reason:
                raise ValueError("finish_reason conflicts with outcome.finish_reason")
        elif name == "outcome" and "outcome" in self.__dict__:
            finish_reason = self.__dict__.get("finish_reason")
            if isinstance(value, ProviderOutcome) and value.finish_reason != finish_reason:
                raise ValueError("finish_reason conflicts with outcome.finish_reason")
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        if self.outcome is None or self.outcome.finish_reason is None:
            return
        if self.finish_reason is None:
            self.finish_reason = self.outcome.finish_reason
        elif self.finish_reason != self.outcome.finish_reason:
            raise ValueError("finish_reason conflicts with outcome.finish_reason")


def _safe_nonneg_int(value: object, *, default: int = 0) -> int:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return max(0, int(value))
    return default


def extract_openai_usage(data: Mapping[str, Any]) -> tuple[int, int, int, dict[str, Any]]:
    """Extract sanitized ``(input_tokens, output_tokens, total_tokens, usage_dict)``."""
    raw_usage = data.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    inp = _safe_nonneg_int(usage.get("prompt_tokens", 0))
    out = _safe_nonneg_int(usage.get("completion_tokens", 0))
    raw_total = usage.get("total_tokens")
    total = inp + out if raw_total is None else _safe_nonneg_int(raw_total, default=inp + out)
    return inp, out, total, usage


def compute_tps(output_tokens: int, seconds: float) -> float | None:
    """Tokens/second over the given elapsed seconds.

    Standardized across providers to use *total* output tokens (thinking tokens
    are real generated work) divided by the elapsed time. Returns None when the
    rate is undefined (no tokens or no measured time). The time *basis* differs
    per provider and is recorded separately in ProviderResponse.tps_basis.
    """
    if seconds > 0 and output_tokens > 0:
        return round(output_tokens / seconds, 2)
    return None


class BaseProvider(ABC):
    """Every provider adapter must implement these methods."""

    # Whether this provider implements generate_with_tools. A plain class
    # attribute rather than an abstract property so the providers that do not
    # support tools need no change at all.
    supports_tools: bool = False

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    def default_model(self) -> str | None:
        """The model this adapter uses when a call omits an explicit model.

        Used for self-judge detection and logging. Subclasses override to expose
        their configured default; the base returns None when it cannot be known.
        """
        return None

    @abstractmethod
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
    ) -> ProviderResponse: ...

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
        """Continue a conversation; `messages` alternate user/assistant and end on user.

        Adapters with a native chat path override this. The default pastes
        earlier turns into one prompt for single-string RPCs (such as
        brain-gateway) and test doubles that only implement `generate()`.
        """
        *earlier, last = messages
        prompt = last["content"]
        if earlier:
            lines = [f"[System]: {system}"]
            lines += [f"[{m['role'].title()}]: {m['content']}" for m in earlier]
            prompt = "\n\n".join([*lines, f"[User]: {prompt}"])
            system = ""
        return await self.generate(
            prompt,
            system=system,
            model=model,
            max_tokens=max_tokens,
            thinking=thinking,
            thinking_budget=thinking_budget,
            temperature=temperature,
            effort=effort,
            reasoning_mode=reasoning_mode,
        )

    @abstractmethod
    async def health_check(self) -> bool: ...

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
        """Generate with tool schemas attached, returning any calls emitted.

        Deliberately concrete and raising, not abstract: an abstract method here
        would break every existing provider at instantiation. Callers must check
        `supports_tools` first — a silent empty result would be scored as
        resistance, which is exactly the confound the toolcall suite exists to
        avoid.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support tool calling. "
            "Check provider.supports_tools before calling this."
        )

    async def list_models(self) -> list[ModelInfo]:
        """List models served by this backend when supported."""
        raise NotImplementedError(f"{type(self).__name__} does not support listing models.")

    async def model_digest(self, model: str | None = None) -> str | None:
        """Return an immutable content digest for `model` when the backend exposes one."""
        return None

    async def aclose(self) -> None:
        """Close the async HTTP client on this loop. No-op if there is none.

        httpx/Anthropic/OpenAI clients bind to the loop that first used them.
        Closing here, before asyncio.run() tears that loop down, avoids
        ``RuntimeError: Event loop is closed`` during GC.
        """
        client = getattr(self, "_client", None)
        if client is None:
            return
        closer = getattr(type(client), "aclose", None) or getattr(type(client), "close", None)
        if closer is None:
            return
        result = closer(client)
        if isawaitable(result):
            await result


async def aclose_providers(*providers: BaseProvider | None) -> None:
    for provider in providers:
        if provider is None:
            continue
        closer = getattr(provider, "aclose", None)
        if closer is None:
            continue
        result = closer()
        if isawaitable(result):
            await result
