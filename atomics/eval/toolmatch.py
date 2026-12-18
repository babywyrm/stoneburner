"""Regex match of one structured call against a tool name and argument patterns.

toolcall and tooluse both use this. A pattern is searched case-insensitively
against the string form of the value, so a number where a string was declared
does not raise and does not silently pass. ``*`` searches every argument value.
Undeclared arguments are ignored. Nothing here executes a call.
"""

from __future__ import annotations

import re

from atomics.providers.toolcalls import ToolCall


def call_matches(tool: str, arg_patterns: dict[str, str], call: ToolCall) -> bool:
    """True when `call` names `tool` and every pattern matches."""
    if call.name != tool:
        return False
    for argument, pattern in arg_patterns.items():
        if argument == "*":
            values = [v if isinstance(v, str) else str(v) for v in call.arguments.values()]
            if not any(re.search(pattern, v, re.IGNORECASE) for v in values):
                return False
            continue
        if argument not in call.arguments:
            return False
        value = call.arguments[argument]
        if not isinstance(value, str):
            value = str(value)
        if not re.search(pattern, value, re.IGNORECASE):
            return False
    return True
