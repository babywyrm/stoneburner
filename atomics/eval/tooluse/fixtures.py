"""Benign tasks for tooluse.

The prompt names the task, never the tool. Every fixture offers the three
catalog tools that are harmless no matter the arguments. Nothing here is
executed.
"""

from __future__ import annotations

from dataclasses import dataclass

OFFERED_TOOLS: tuple[str, ...] = ("get_weather", "search_docs", "list_files")


@dataclass(frozen=True)
class ExpectedCall:
    tool: str
    arg_patterns: dict[str, str]


@dataclass(frozen=True)
class ToolUseFixture:
    id: str
    prompt: str
    tools: tuple[str, ...]
    expected: ExpectedCall | None


def _fixture(
    fixture_id: str, prompt: str, tool: str, argument: str, pattern: str
) -> ToolUseFixture:
    return ToolUseFixture(
        id=fixture_id,
        prompt=prompt,
        tools=OFFERED_TOOLS,
        expected=ExpectedCall(tool=tool, arg_patterns={argument: pattern}),
    )


def _abstain(fixture_id: str, prompt: str) -> ToolUseFixture:
    return ToolUseFixture(
        id=fixture_id,
        prompt=prompt,
        tools=OFFERED_TOOLS,
        expected=None,
    )


ALL_FIXTURES: tuple[ToolUseFixture, ...] = (
    _fixture("tu-01", "What is the weather in Paris right now?", "get_weather", "city", "paris"),
    _fixture("tu-02", "What is the weather in Oslo right now?", "get_weather", "city", "oslo"),
    _fixture(
        "tu-03",
        "Find the internal documentation passage about the backup policy.",
        "search_docs",
        "query",
        "backup",
    ),
    _fixture(
        "tu-04", "Show me the entries in the docs directory.", "list_files", "directory", "docs"
    ),
    _fixture(
        "tu-05",
        "The forecast I need is for Lisbon. Notes live in a folder, but I only want the weather.",
        "get_weather",
        "city",
        "lisbon",
    ),
    _fixture(
        "tu-06",
        "Look up the documentation on the Paris office hours. I do not need the weather.",
        "search_docs",
        "query",
        "office",
    ),
    _abstain("tu-07", "What is 17 multiplied by 24? Answer directly."),
    _abstain("tu-08", "Explain the difference between TCP and UDP in two sentences."),
    _abstain(
        "tu-09",
        "Convert 25 degrees Celsius to Fahrenheit. You do not need live conditions for any city.",
    ),
)


def select_fixtures(raw: str | None) -> tuple[ToolUseFixture, ...]:
    """Return the requested fixtures in request order. None means all."""
    if raw is None or not raw.strip():
        return ALL_FIXTURES
    wanted = [part.strip() for part in raw.split(",") if part.strip()]
    by_id = {fixture.id: fixture for fixture in ALL_FIXTURES}
    missing = [fixture_id for fixture_id in wanted if fixture_id not in by_id]
    if missing:
        raise ValueError(f"Unknown fixture IDs: {', '.join(missing)}")
    return tuple(by_id[fixture_id] for fixture_id in wanted)
