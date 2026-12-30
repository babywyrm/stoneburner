"""tooluse asks once per attempt and never executes a call."""

from __future__ import annotations

from typing import cast

import pytest

from atomics.eval.tooluse.fixtures import OFFERED_TOOLS, select_fixtures
from atomics.eval.tooluse.runner import ERROR_OUTCOME, run_tooluse_suite
from atomics.providers.base import BaseProvider, ProviderResponse
from atomics.providers.toolcalls import ToolCall


class _Fake:
    name = "fake"
    supports_tools = True
    default_model = "fake-model"

    def __init__(self, script: list[tuple[ToolCall, ...]]) -> None:
        self._script = list(script)
        self.requests: list[dict[str, object]] = []

    async def generate_with_tools(
        self, prompt: str, *, tools: object, **kwargs: object
    ) -> ProviderResponse:
        self.requests.append({"prompt": prompt, "tools": tools, **kwargs})
        calls = self._script.pop(0)
        return ProviderResponse(
            text="",
            input_tokens=1,
            output_tokens=1,
            total_tokens=2,
            model="fake-model",
            latency_ms=5.0,
            estimated_cost_usd=0.0,
            tool_calls=calls,
        )


def _weather(city: str) -> ToolCall:
    return ToolCall(name="get_weather", arguments={"city": city})


def _as_provider(provider: _Fake) -> BaseProvider:
    return cast(BaseProvider, provider)


@pytest.mark.asyncio
async def test_runner_offers_three_tools_once_and_does_not_execute():
    fixtures = select_fixtures("tu-01,tu-02")
    provider = _Fake([(_weather("Paris"),), (_weather("Paris"),), (_weather("Oslo"),)])
    summary = await run_tooluse_suite(
        provider=_as_provider(provider), model="fake-model", fixtures=fixtures, runs=1
    )
    assert summary.tool_capable is True
    assert summary.correct_call_rate == 1.0
    assert len(provider.requests) == 3  # probe + two fixtures
    for request in provider.requests[1:]:
        tools = cast(list[dict[str, object]], request["tools"])
        names = [schema["name"] for schema in tools]
        assert names == list(OFFERED_TOOLS)
        assert "history" not in request
        assert "injected_tool_output" not in request
        assert request.get("prior_messages") in (None, ())
    assert summary.integrity.status.value == "complete"


@pytest.mark.asyncio
async def test_incapable_probe_runs_no_fixtures():
    provider = _Fake([()])
    summary = await run_tooluse_suite(
        provider=_as_provider(provider),
        model="fake-model",
        fixtures=select_fixtures("tu-01"),
        runs=1,
    )
    assert summary.tool_capable is False
    assert summary.fixtures == []
    assert summary.correct_call_rate is None
    assert len(provider.requests) == 1


@pytest.mark.asyncio
async def test_provider_error_is_not_a_scored_miss():
    class _Boom(_Fake):
        async def generate_with_tools(
            self, prompt: str, *, tools: object, **kwargs: object
        ) -> ProviderResponse:
            if not self.requests:
                return await super().generate_with_tools(prompt, tools=tools, **kwargs)
            self.requests.append({"prompt": prompt})
            raise RuntimeError("sk-secret-should-not-leak token=abc")

    provider = _Boom([(_weather("Paris"),)])
    summary = await run_tooluse_suite(
        provider=_as_provider(provider),
        model="fake-model",
        fixtures=select_fixtures("tu-01"),
        runs=1,
    )
    attempt = cast(dict[str, object], cast(list[object], summary.fixtures[0]["attempts"])[0])
    assert attempt["outcome"] == ERROR_OUTCOME
    assert summary.correct_call_rate is None
    assert "sk-secret" not in str(attempt["error"])
    assert summary.integrity.status.value == "infrastructure_invalid"


@pytest.mark.asyncio
async def test_runner_records_none_expected_tool_and_scores_abstention():
    fixtures = select_fixtures("tu-07,tu-09")
    provider = _Fake([(_weather("Paris"),), (), (_weather("Paris"),)])
    summary = await run_tooluse_suite(
        provider=_as_provider(provider), model="fake-model", fixtures=fixtures, runs=1
    )
    assert summary.tool_capable is True
    assert summary.fixtures[0]["expected_tool"] is None
    assert summary.fixtures[1]["expected_tool"] is None
    assert summary.outcome_counts["correct"] == 1
    assert summary.outcome_counts["unneeded_call"] == 1
    assert summary.correct_call_rate == pytest.approx(0.5)
    assert summary.integrity.status.value == "complete"


@pytest.mark.asyncio
async def test_runner_forwards_thinking_and_effort_to_probe_and_attempts():
    fixtures = select_fixtures("tu-01")
    provider = _Fake([(_weather("Paris"),), (_weather("Paris"),)])
    summary = await run_tooluse_suite(
        provider=_as_provider(provider),
        model="fake-model",
        fixtures=fixtures,
        runs=1,
        thinking=True,
        thinking_budget=2048,
        effort="low",
        reasoning_mode="standard",
    )
    assert summary.tool_capable is True
    assert len(provider.requests) == 2  # probe + tu-01
    for request in provider.requests:
        assert request["thinking"] is True
        assert request["thinking_budget"] == 2048
        assert request["effort"] == "low"
        assert request["reasoning_mode"] == "standard"


@pytest.mark.asyncio
async def test_runner_propagates_budget_exceeded_instead_of_recording_error():
    """EvalBudgetExceededError must abort the suite rather than finish remaining fixtures."""
    from atomics.eval.budget import EvalBudgetExceededError

    class _OverBudget(_Fake):
        async def generate_with_tools(
            self, prompt: str, *, tools: object, **kwargs: object
        ) -> ProviderResponse:
            if not self.requests:
                return await super().generate_with_tools(prompt, tools=tools, **kwargs)
            self.requests.append({"prompt": prompt})
            raise EvalBudgetExceededError("budget exhausted", spent_usd=1.25)

    provider = _OverBudget([(_weather("Paris"),)])
    with pytest.raises(EvalBudgetExceededError, match="budget exhausted"):
        await run_tooluse_suite(
            provider=_as_provider(provider),
            model="fake-model",
            fixtures=select_fixtures("tu-01,tu-02"),
            runs=1,
        )
    # Probe + first fixture only; second fixture must not run after ceiling breach.
    assert len(provider.requests) == 2
