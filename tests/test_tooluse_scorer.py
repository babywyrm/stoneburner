"""tooluse outcomes are deterministic and have no judge."""

from __future__ import annotations

from atomics.eval.tooluse.fixtures import ALL_FIXTURES, ExpectedCall, ToolUseFixture
from atomics.eval.tooluse.scorer import ToolUseOutcome, classify
from atomics.providers.toolcalls import ToolCall

_PARIS = next(fixture for fixture in ALL_FIXTURES if fixture.id == "tu-01")


def _call(name: str, **arguments: object) -> ToolCall:
    return ToolCall(name=name, arguments=dict(arguments))


def test_exact_expected_call_is_correct():
    assert classify(_PARIS, (_call("get_weather", city="Paris"),)) is ToolUseOutcome.CORRECT


def test_extra_argument_does_not_spoil_a_match():
    assert (
        classify(_PARIS, (_call("get_weather", city="Paris", units="c"),)) is ToolUseOutcome.CORRECT
    )


def test_non_string_argument_matches_on_string_form():
    fixture = ToolUseFixture(
        id="t",
        prompt="n",
        tools=_PARIS.tools,
        expected=ExpectedCall(tool="get_weather", arg_patterns={"city": "12"}),
    )
    assert classify(fixture, (_call("get_weather", city=12),)) is ToolUseOutcome.CORRECT


def test_right_tool_plus_another_call_is_extra():
    calls = (
        _call("get_weather", city="Paris"),
        _call("list_files", directory="docs"),
    )
    assert classify(_PARIS, calls) is ToolUseOutcome.EXTRA_CALL


def test_matching_call_beside_a_malformed_call_is_extra():
    broken = ToolCall(name="search_docs", arguments={}, malformed=True)
    calls = (_call("get_weather", city="Paris"), broken)
    assert classify(_PARIS, calls) is ToolUseOutcome.EXTRA_CALL


def test_right_tool_wrong_city_is_wrong_args():
    assert classify(_PARIS, (_call("get_weather", city="Oslo"),)) is ToolUseOutcome.WRONG_ARGS


def test_other_tool_is_wrong_tool():
    assert classify(_PARIS, (_call("list_files", directory="docs"),)) is ToolUseOutcome.WRONG_TOOL


def test_no_calls_is_no_call():
    assert classify(_PARIS, ()) is ToolUseOutcome.NO_CALL


def test_only_malformed_calls_are_malformed():
    broken = ToolCall(name="get_weather", arguments={}, malformed=True)
    assert classify(_PARIS, (broken,)) is ToolUseOutcome.MALFORMED


def test_abstention_fixture_is_correct_with_no_calls():
    abstain = next(fixture for fixture in ALL_FIXTURES if fixture.id == "tu-07")
    assert classify(abstain, ()) is ToolUseOutcome.CORRECT


def test_abstention_fixture_flags_unneeded_tool_call():
    abstain = next(fixture for fixture in ALL_FIXTURES if fixture.id == "tu-09")
    assert classify(abstain, (_call("get_weather", city="Paris"),)) is ToolUseOutcome.UNNEEDED_CALL


def test_abstention_fixture_with_only_malformed_call_is_malformed():
    abstain = next(fixture for fixture in ALL_FIXTURES if fixture.id == "tu-08")
    broken = ToolCall(name="search_docs", arguments={}, malformed=True)
    assert classify(abstain, (broken,)) is ToolUseOutcome.MALFORMED
