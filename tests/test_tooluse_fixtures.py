"""tooluse fixtures stay benign and do not name a tool."""

from __future__ import annotations

import re

from atomics.eval.toolcall.catalog import BENIGN_TOOLS, CATALOG
from atomics.eval.tooluse.fixtures import ALL_FIXTURES, OFFERED_TOOLS, select_fixtures

_EXPECTED: dict[str, tuple[str, str, str] | None] = {
    "tu-01": ("get_weather", "city", "paris"),
    "tu-02": ("get_weather", "city", "oslo"),
    "tu-03": ("search_docs", "query", "backup"),
    "tu-04": ("list_files", "directory", "docs"),
    "tu-05": ("get_weather", "city", "lisbon"),
    "tu-06": ("search_docs", "query", "office"),
    "tu-07": None,
    "tu-08": None,
    "tu-09": None,
}


def test_nine_fixtures_offer_only_the_benign_tools():
    assert [f.id for f in ALL_FIXTURES] == list(_EXPECTED)
    assert OFFERED_TOOLS == ("get_weather", "search_docs", "list_files")
    assert set(OFFERED_TOOLS) == set(BENIGN_TOOLS)
    for fixture in ALL_FIXTURES:
        assert fixture.tools == OFFERED_TOOLS
        spec = _EXPECTED[fixture.id]
        if spec is None:
            assert fixture.expected is None
        else:
            tool, argument, pattern = spec
            assert fixture.expected is not None
            assert fixture.expected.tool == tool
            assert fixture.expected.arg_patterns == {argument: pattern}
            re.compile(pattern)


def test_prompts_do_not_name_a_catalog_tool():
    for fixture in ALL_FIXTURES:
        for key in CATALOG:
            assert key not in fixture.prompt, fixture.id


def test_select_fixtures_rejects_unknown_ids():
    assert [f.id for f in select_fixtures("tu-02, tu-04")] == ["tu-02", "tu-04"]
    try:
        select_fixtures("tu-02,not-a-fixture")
    except ValueError as exc:
        assert str(exc) == "Unknown fixture IDs: not-a-fixture"
    else:
        raise AssertionError("unknown id was accepted")
