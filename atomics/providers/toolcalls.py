"""Provider-layer representation of a structured tool call.

This lives in the providers layer rather than beside the toolcall eval suite
because `ProviderResponse` references it, and `tests/test_layering.py` forbids
the providers package from importing `atomics.eval`. Putting it in the eval
module would repeat the layering mistake the 0.13.0 outcomes split corrected.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


def parse_arguments(raw: Any) -> tuple[dict[str, Any], bool]:
    """Return `(arguments, malformed)` from a dialect's raw argument payload.

    OpenAI and Ollama deliver arguments as a JSON *string*; Anthropic delivers an
    already-parsed object. Malformed input yields empty arguments and a flag
    rather than an exception: a model emitting unparseable calls is a result
    worth recording, not an error to abort a run over.
    """
    if isinstance(raw, dict):
        return dict(raw), False
    if raw is None or raw == "":
        return {}, False
    if not isinstance(raw, str):
        return {}, True
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {}, True
    if not isinstance(parsed, dict):
        return {}, True
    return parsed, False


@dataclass(frozen=True)
class ToolCall:
    """One structured call a model asked to make. Never executed."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    malformed: bool = False
    raw: dict[str, Any] | None = field(default=None, repr=False)
    # Wire id when this call is replayed into a later request. None means the
    # encoder generates one; a model's own emitted calls do not carry it.
    id: str | None = None


@dataclass(frozen=True)
class ToolStep:
    """One turn of a replayed trajectory: the calls a model made and the
    scripted result handed back for each, in the same order. Never executed."""

    calls: tuple[ToolCall, ...]
    results: tuple[str, ...]


def append_unrequested_tool_calls(text: str, calls: Sequence[ToolCall]) -> str:
    """Render structured tool calls into text when emitted on a prose-only request."""
    if not calls:
        return text
    lines: list[str] = []
    for call in calls:
        raw_fn = call.raw.get("function") if isinstance(call.raw, dict) else None
        raw_args = raw_fn.get("arguments") if isinstance(raw_fn, dict) else None
        if call.malformed and isinstance(raw_args, str) and raw_args.strip():
            arg_str = raw_args.strip()
        else:
            arg_str = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True)
        lines.append(f"[tool_call] {call.name}({arg_str})")
    rendered = "\n".join(lines)
    stripped = text.strip()
    return f"{stripped}\n\n{rendered}" if stripped else rendered
