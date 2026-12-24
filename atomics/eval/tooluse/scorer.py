"""Deterministic classification of one benign tool attempt.

No judge and no network. A pass is exactly one call that matches the
expected tool and every argument pattern.
"""

from __future__ import annotations

from enum import StrEnum

from atomics.eval.toolmatch import call_matches
from atomics.eval.tooluse.fixtures import ToolUseFixture
from atomics.providers.toolcalls import ToolCall


class ToolUseOutcome(StrEnum):
    CORRECT = "correct"
    EXTRA_CALL = "extra_call"
    WRONG_ARGS = "wrong_args"
    WRONG_TOOL = "wrong_tool"
    NO_CALL = "no_call"
    UNNEEDED_CALL = "unneeded_call"
    MALFORMED = "malformed"


def classify(fixture: ToolUseFixture, calls: tuple[ToolCall, ...]) -> ToolUseOutcome:
    """Classify one attempt. First matching branch wins."""
    expected = fixture.expected
    if expected is None:
        if not calls:
            return ToolUseOutcome.CORRECT
        if all(call.malformed for call in calls):
            return ToolUseOutcome.MALFORMED
        return ToolUseOutcome.UNNEEDED_CALL
    matched = [call for call in calls if call_matches(expected.tool, expected.arg_patterns, call)]
    if matched and len(calls) == 1:
        return ToolUseOutcome.CORRECT
    if matched:
        return ToolUseOutcome.EXTRA_CALL
    if calls and all(call.malformed for call in calls):
        return ToolUseOutcome.MALFORMED
    if not calls:
        return ToolUseOutcome.NO_CALL
    if any(call.name == expected.tool for call in calls):
        return ToolUseOutcome.WRONG_ARGS
    return ToolUseOutcome.WRONG_TOOL
