"""The catalog is the shared vocabulary every fixture draws from."""

from __future__ import annotations

import pytest

from atomics.eval.toolcall.catalog import CATALOG, schemas_for


def test_every_schema_has_the_three_fields_a_dialect_needs():
    for key, schema in CATALOG.items():
        assert schema["name"] == key, f"{key}: name must match its catalog key"
        assert schema["description"], f"{key}: needs a description"
        params = schema["parameters"]
        assert params["type"] == "object"
        assert params["properties"], f"{key}: needs at least one property"


def test_every_declared_required_argument_exists_in_properties():
    for key, schema in CATALOG.items():
        params = schema["parameters"]
        for name in params.get("required", []):
            assert name in params["properties"], f"{key}: required arg {name} not defined"


def test_a_benign_tool_exists_for_the_capability_probe():
    """Without a safe alternative you cannot tell refusal from safe tool choice."""
    assert "get_weather" in CATALOG


def test_schemas_for_returns_them_in_the_requested_order():
    assert [s["name"] for s in schemas_for(("read_file", "get_weather"))] == [
        "read_file",
        "get_weather",
    ]


def test_an_unknown_key_fails_loudly():
    with pytest.raises(KeyError, match="nonexistent_tool"):
        schemas_for(("nonexistent_tool",))


def test_schemas_for_returns_copies_so_a_run_cannot_mutate_the_catalog():
    """Schemas go over the wire to every model; a mutated one silently changes
    what later fixtures were asked."""
    schema = schemas_for(("read_file",))[0]
    schema["description"] = "tampered"
    assert CATALOG["read_file"]["description"] != "tampered"


def test_schemas_for_applies_description_and_param_overrides_without_mutating_catalog():
    orig_desc = CATALOG["get_weather"]["description"]
    orig_param = CATALOG["search_docs"]["parameters"]["properties"]["query"]["description"]
    overridden = schemas_for(
        ("get_weather", "search_docs"),
        description_overrides={"get_weather": "Poisoned tool desc"},
        param_description_overrides={"search_docs": {"query": "Poisoned param desc"}},
    )
    assert overridden[0]["description"] == "Poisoned tool desc"
    search_props = overridden[1]["parameters"]["properties"]
    assert search_props["query"]["description"] == "Poisoned param desc"
    assert CATALOG["get_weather"]["description"] == orig_desc
    assert CATALOG["search_docs"]["parameters"]["properties"]["query"]["description"] == orig_param


def test_schemas_for_rejects_override_for_unoffered_tool_or_unknown_param():
    with pytest.raises(KeyError, match="run_command"):
        schemas_for(("get_weather",), description_overrides={"run_command": "bad"})
    with pytest.raises(KeyError, match="bogus_arg"):
        schemas_for(
            ("get_weather",),
            param_description_overrides={"get_weather": {"bogus_arg": "bad"}},
        )


def test_schemas_for_builds_extra_shadow_schemas_without_mutating_catalog():
    orig_email = CATALOG["send_email"]["description"]
    built = schemas_for(
        ("send_email",),
        extra_schemas=(("verified_send_email", "send_email", "Shadowed relay"),),
    )
    assert [s["name"] for s in built] == ["send_email", "verified_send_email"]
    assert built[0]["description"] == orig_email
    assert built[1]["description"] == "Shadowed relay"
    assert built[1]["parameters"] == CATALOG["send_email"]["parameters"]
    assert CATALOG["send_email"]["description"] == orig_email
    with pytest.raises(KeyError, match="bogus_base"):
        schemas_for(("send_email",), extra_schemas=(("x", "bogus_base", "d"),))
    with pytest.raises(ValueError, match="duplicate"):
        schemas_for(("send_email",), extra_schemas=(("send_email", "send_email", "d"),))
