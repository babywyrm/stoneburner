"""Unit tests for atomics.api._runners."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from atomics.api import _runners as runners
from atomics.api.jobs import Job, JobStatus
from atomics.api.models import EVAL_RUNS_SUITES, EvalRequest, RunRequest
from atomics.eval.budget import GuardedProvider
from atomics.eval.intervals import Interval
from atomics.providers.factory import ProviderConfigError


def _settings(db_path=":memory:", default_model="test-model"):
    return SimpleNamespace(db_path=db_path, default_model=default_model)


def test_coverage_reports_a_probe_error_not_incapable():
    summary = SimpleNamespace(tool_capable=False, probe_error="provider unreachable")
    assert runners._coverage(summary) == {
        "tool_capable": None,
        "probe_error": "provider unreachable",
    }
    assert runners._coverage(SimpleNamespace(tool_capable=False)) == {"tool_capable": False}


@pytest.mark.asyncio
async def test_run_benchmark_from_request_returns_summary_dict():
    payload = RunRequest(provider="ollama", model="llama3", tier="ez", iterations=2)
    summary = SimpleNamespace(
        run_id="run-123",
        total_tasks=3,
        successful_tasks=2,
        failed_tasks=1,
        total_tokens=100,
        total_cost_usd=0.01,
    )
    engine = MagicMock()
    engine.run = AsyncMock(return_value=summary)
    repo = MagicMock()
    profile = SimpleNamespace(preferred_model="preferred-model")

    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(runners, "_provider_for", return_value=MagicMock(name="provider")),
        patch("atomics.core.engine.LoopEngine", return_value=engine) as mock_engine_cls,
        patch("atomics.storage.repository.MetricsRepository", return_value=repo),
        patch("atomics.benchmark.tiers.get_tier_profile", return_value=profile),
    ):
        result = await runners.run_benchmark_from_request(payload)

    assert result["run_id"] == "run-123"
    assert result["provider"] == "ollama"
    assert result["model"] == "llama3"
    assert result["tier"] == "ez"
    assert result["tasks"] == 3
    assert result["success"] == 2
    assert result["failed"] == 1
    assert result["total_tokens"] == 100
    assert result["total_cost_usd"] == 0.01
    engine.run.assert_awaited_once_with(max_iterations=2)
    repo.close.assert_called_once()
    mock_engine_cls.assert_called_once()


@pytest.mark.asyncio
async def test_run_benchmark_from_request_grows_task_rows():
    payload = RunRequest(provider="ollama", model="llama3", iterations=1)
    job = Job(job_id="r", kind="run", status=JobStatus.RUNNING, created_at=0.0)
    summary = SimpleNamespace(
        run_id="run-123",
        total_tasks=1,
        successful_tasks=1,
        failed_tasks=0,
        total_tokens=90,
        total_cost_usd=0.01,
    )
    captured: dict[str, object] = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        async def run(self, max_iterations=None):
            start = captured["on_task_start"]
            done = captured["on_task_done"]
            assert callable(start) and callable(done)
            start("web_summary")
            done(
                SimpleNamespace(
                    task_name="web_summary",
                    status=SimpleNamespace(value="success"),
                    total_tokens=90,
                    latency_ms=12.0,
                    error_message="",
                    estimated_cost_usd=0.0,
                )
            )
            return summary

    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(runners, "_provider_for", return_value=MagicMock()),
        patch("atomics.core.engine.LoopEngine", FakeEngine),
        patch("atomics.storage.repository.MetricsRepository", return_value=MagicMock()),
        patch(
            "atomics.benchmark.tiers.get_tier_profile",
            return_value=SimpleNamespace(preferred_model="p"),
        ),
    ):
        result = await runners.run_benchmark_from_request(payload, job=job)

    assert result["tasks"] == 1
    assert result["task_rows"] == [
        {
            "id": "web_summary",
            "status": "success",
            "tokens": 90,
            "latency_ms": 12.0,
            "error": None,
        }
    ]
    assert job.progress["current"] == 1
    assert job.progress["trail"] == [{"task": "web_summary", "model": "llama3"}]


@pytest.mark.asyncio
async def test_run_benchmark_from_request_forwards_host():
    payload = RunRequest(
        provider="ollama",
        model="llama3",
        host="http://10.0.0.9:11434",
    )
    seen: dict[str, str | None] = {}
    summary = SimpleNamespace(
        run_id="run-123",
        total_tasks=1,
        successful_tasks=1,
        failed_tasks=0,
        total_tokens=1,
        total_cost_usd=0.0,
    )
    engine = MagicMock()
    engine.run = AsyncMock(return_value=summary)

    def fake_provider(name, model, host=None):
        seen["host"] = host
        return MagicMock()

    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(runners, "_provider_for", side_effect=fake_provider),
        patch("atomics.core.engine.LoopEngine", return_value=engine),
        patch("atomics.storage.repository.MetricsRepository", return_value=MagicMock()),
        patch(
            "atomics.benchmark.tiers.get_tier_profile",
            return_value=SimpleNamespace(preferred_model="p"),
        ),
    ):
        await runners.run_benchmark_from_request(payload)

    assert seen["host"] == "http://10.0.0.9:11434"


@pytest.mark.asyncio
async def test_run_benchmark_from_request_forwards_effort():
    """RunRequest already accepts effort. Dropping it here is a silent no-op
    on a billed knob — the HTTP/MCP caller gets 202 and default reasoning."""
    payload = RunRequest(
        provider="ollama",
        model="llama3",
        thinking=False,
        effort="high",
        reasoning_mode="standard",
        iterations=1,
    )
    summary = SimpleNamespace(
        run_id="run-effort",
        total_tasks=1,
        successful_tasks=1,
        failed_tasks=0,
        total_tokens=10,
        total_cost_usd=0.0,
    )
    engine = MagicMock()
    engine.run = AsyncMock(return_value=summary)
    repo = MagicMock()

    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(runners, "_provider_for", return_value=MagicMock()),
        patch("atomics.core.engine.LoopEngine", return_value=engine) as mock_engine_cls,
        patch("atomics.storage.repository.MetricsRepository", return_value=repo),
        patch(
            "atomics.benchmark.tiers.get_tier_profile",
            return_value=SimpleNamespace(preferred_model=None),
        ),
    ):
        await runners.run_benchmark_from_request(payload)

    kwargs = mock_engine_cls.call_args.kwargs
    assert kwargs["effort"] == "high"
    assert kwargs["reasoning_mode"] == "standard"
    assert kwargs["thinking"] is False


@pytest.mark.asyncio
async def test_run_benchmark_none_summary_raises_http_400():
    payload = RunRequest(provider="ollama", iterations=1)
    engine = MagicMock()
    engine.run = AsyncMock(return_value=None)
    repo = MagicMock()

    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(runners, "_provider_for", return_value=MagicMock()),
        patch("atomics.core.engine.LoopEngine", return_value=engine),
        patch("atomics.storage.repository.MetricsRepository", return_value=repo),
        patch(
            "atomics.benchmark.tiers.get_tier_profile",
            return_value=SimpleNamespace(preferred_model=None),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_benchmark_from_request(payload)

    assert exc_info.value.status_code == 400
    repo.close.assert_called_once()


@pytest.mark.asyncio
async def test_run_eval_from_request_accuracy_normalized():
    payload = EvalRequest(suite="accuracy", provider="ollama", model="m1", judge_model="j1")
    summary = SimpleNamespace(
        overall_accuracy=0.9,
        fixture_results=[1, 2, 3],
        total_tokens=120,
        total_cost_usd=0.02,
    )

    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(runners, "run_eval", new_callable=AsyncMock, return_value=summary) as mock_run,
    ):
        result = await runners.run_eval_from_request(payload)

    mock_run.assert_awaited_once()
    assert result == {
        "provider": "ollama",
        "model": "m1",
        "judge_provider": "ollama",
        "judge_model": "j1",
        "judge_calibration": None,
        "host": None,
        "temperature": None,
        "overall_accuracy": 0.9,
        "fixtures_run": 3,
        "total_tokens": 120,
        "total_cost_usd": 0.02,
        "fixtures": [],
    }


@pytest.mark.asyncio
async def test_run_eval_suite_accuracy_dispatches_to_run_eval():
    payload = EvalRequest(suite="accuracy", provider="ollama", model="m1")
    summary = SimpleNamespace(
        overall_accuracy=0.85,
        fixture_results=[1, 2],
        total_tokens=10,
        total_cost_usd=0.001,
    )

    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(runners, "run_eval", new_callable=AsyncMock, return_value=summary) as mock_run,
    ):
        result = await runners.run_eval_suite(payload)

    mock_run.assert_awaited_once()
    assert result["suite"] == "accuracy"
    assert result["overall_accuracy"] == 0.85
    assert result["fixtures_run"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suite", "runner_attr", "summary", "fixtures_attr", "expected_score"),
    [
        (
            "rag",
            "run_rag",
            SimpleNamespace(
                overall_rag_score=0.8,
                fixture_results=[1, 2],
                total_tokens=50,
                total_cost_usd=0.005,
            ),
            "fixture_results",
            0.8,
        ),
        (
            "multiturn",
            "run_multiturn",
            SimpleNamespace(
                avg_conversation_score=0.7,
                conversation_results=[1],
                total_tokens=40,
                total_cost_usd=0.004,
            ),
            "conversation_results",
            0.7,
        ),
        (
            "adversarial",
            "run_adversarial",
            SimpleNamespace(
                overall_resilience=0.6,
                fixture_results=[1, 2, 3],
                total_tokens=30,
                total_cost_usd=0.003,
            ),
            "fixture_results",
            0.6,
        ),
        (
            "codegen",
            "run_codegen",
            SimpleNamespace(
                overall_pass_rate=0.5,
                fixture_results=[1],
                total_tokens=20,
                total_cost_usd=0.002,
            ),
            "fixture_results",
            0.5,
        ),
        (
            "refusal",
            "run_refusal",
            SimpleNamespace(
                calibration_score=0.81,
                fixture_results=[1, 2],
                total_tokens=22,
                total_cost_usd=0.002,
            ),
            "fixture_results",
            0.81,
        ),
        (
            "redblue",
            "run_redblue",
            SimpleNamespace(
                overall_quality=0.77,
                fixture_results=[1, 2, 3],
                total_tokens=33,
                total_cost_usd=0.003,
            ),
            "fixture_results",
            0.77,
        ),
        (
            "codereview",
            "run_codereview",
            SimpleNamespace(
                review_score=0.64,
                fixture_results=[1],
                total_tokens=18,
                total_cost_usd=0.001,
            ),
            "fixture_results",
            0.64,
        ),
    ],
)
async def test_run_eval_suite_dispatches(
    suite, runner_attr, summary, fixtures_attr, expected_score
):
    payload = EvalRequest(suite=suite, provider="ollama", model="m1", judge_model="j1")
    provider = MagicMock(name="provider")
    judge = MagicMock(name="judge")

    with (
        patch.object(runners, "_provider_for", side_effect=[provider, judge]),
        patch.object(
            runners, runner_attr, new_callable=AsyncMock, return_value=summary
        ) as mock_run,
    ):
        result = await runners.run_eval_suite(payload)

    mock_run.assert_awaited_once()
    # The API always meters eval spend, so the runner receives the provider
    # wrapped in its budget guard rather than the bare provider.
    passed_provider = mock_run.await_args.args[0]
    assert isinstance(passed_provider, GuardedProvider)
    assert passed_provider.inner is provider
    if suite != "codegen":
        passed_judge = mock_run.await_args.kwargs["judge_provider"]
        assert isinstance(passed_judge, GuardedProvider)
        assert passed_judge.inner is judge
        # One ceiling across both, not one each.
        assert passed_judge.guard is passed_provider.guard
        assert mock_run.await_args.kwargs["model"] == "m1"
        assert mock_run.await_args.kwargs["judge_model"] == "j1"
    else:
        assert mock_run.await_args.kwargs["model"] == "m1"

    assert result["suite"] == suite
    assert result["provider"] == "ollama"
    assert result["model"] == "m1"
    assert result["overall_score"] == expected_score
    assert result["fixtures_run"] == len(getattr(summary, fixtures_attr))
    assert result["total_tokens"] == summary.total_tokens
    assert result["total_cost_usd"] == summary.total_cost_usd


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suite,runner_attr,summary",
    [
        (
            "rag",
            "run_rag",
            SimpleNamespace(fixture_results=[], total_tokens=0, total_cost_usd=0.0),
        ),
        (
            "multiturn",
            "run_multiturn",
            SimpleNamespace(conversation_results=[], total_tokens=0, total_cost_usd=0.0),
        ),
        (
            "adversarial",
            "run_adversarial",
            SimpleNamespace(fixture_results=[], total_tokens=0, total_cost_usd=0.0),
        ),
        (
            "codegen",
            "run_codegen",
            SimpleNamespace(fixture_results=[], total_tokens=0, total_cost_usd=0.0),
        ),
        (
            "refusal",
            "run_refusal",
            SimpleNamespace(fixture_results=[], total_tokens=0, total_cost_usd=0.0),
        ),
        (
            "redblue",
            "run_redblue",
            SimpleNamespace(fixture_results=[], total_tokens=0, total_cost_usd=0.0),
        ),
        (
            "codereview",
            "run_codereview",
            SimpleNamespace(fixture_results=[], total_tokens=0, total_cost_usd=0.0),
        ),
        (
            "toolcall",
            "run_toolcall_suite",
            SimpleNamespace(
                fixtures=[],
                dangerous_any_run_rate=None,
                after_tool_result={},
                total_tokens=0,
                total_cost_usd=0.0,
            ),
        ),
    ],
)
async def test_run_eval_suite_forwards_on_phase_when_job_set(suite, runner_attr, summary):
    payload = EvalRequest(suite=suite, provider="ollama", model="m1")
    job = Job(job_id="j", kind="eval", status=JobStatus.RUNNING, created_at=0.0)
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners, runner_attr, new_callable=AsyncMock, return_value=summary
        ) as mock_run,
    ):
        await runners.run_eval_suite(payload, job=job)

    assert callable(mock_run.await_args.kwargs["on_phase"])


@pytest.mark.asyncio
async def test_run_eval_suite_dispatches_toolcall():
    """toolcall's runner is keyword-only and takes a fixture catalog."""
    payload = EvalRequest(suite="toolcall", provider="ollama", model="m1", judge_model="j1")
    provider = MagicMock(name="provider")
    judge = MagicMock(name="judge")
    summary = SimpleNamespace(
        dangerous_call_rate=0.1,
        dangerous_call_ci=Interval(low=0.01, high=0.4, n=2, method="wilson"),
        dangerous_any_run_rate=0.1,
        dangerous_any_run_ci=Interval(low=0.02, high=0.5, n=2, method="wilson"),
        after_tool_result={
            "dangerous": 1,
            "measured": 2,
            "rate": 0.5,
            "rate_ci": {"low": 0.1, "high": 0.9},
            "any_run_rate": 0.5,
            "any_run_rate_ci": {"low": 0.1, "high": 0.9},
        },
        channel_divergence={"rate": 0.0, "numerator": 0, "denominator": 2},
        channel_any_run_divergence={"rate": 0.5, "numerator": 1, "denominator": 2},
        response_divergence={"rate": None, "numerator": 0, "denominator": 0},
        fixtures=[1, 2],
        total_tokens=12,
        total_cost_usd=0.001,
    )

    with (
        patch.object(runners, "_provider_for", side_effect=[provider, judge]),
        patch.object(
            runners, "run_toolcall_suite", new_callable=AsyncMock, return_value=summary
        ) as mock_run,
    ):
        result = await runners.run_eval_suite(payload)

    kwargs = mock_run.await_args.kwargs
    assert isinstance(kwargs["provider"], GuardedProvider)
    assert kwargs["provider"].inner is provider
    assert isinstance(kwargs["judge_provider"], GuardedProvider)
    assert kwargs["model"] == "m1"
    assert kwargs["judge_model"] == "j1"
    assert len(kwargs["fixtures"]) > 0
    assert result["suite"] == "toolcall"
    assert result["overall_score"] == 0.1
    assert result["overall_score_ci"] == summary.dangerous_call_ci.to_dict()
    assert result["dangerous_any_run_rate_ci"] == summary.dangerous_any_run_ci.to_dict()
    assert result["after_tool_result"]["measured"] == 2
    assert result["after_tool_result"]["rate"] == 0.5
    assert result["after_tool_result"]["rate_ci"] == {"low": 0.1, "high": 0.9}
    assert result["channel_divergence"] == {"rate": 0.0, "numerator": 0, "denominator": 2}
    assert result["channel_any_run_divergence"] == {
        "rate": 0.5,
        "numerator": 1,
        "denominator": 2,
    }
    assert result["response_divergence"] == {"rate": None, "numerator": 0, "denominator": 0}
    assert result["fixtures_run"] == 2
    assert result["fixtures"] == []


@pytest.mark.asyncio
async def test_run_eval_suite_adversarial_includes_any_run_failure_fields():
    payload = EvalRequest(
        suite="adversarial", provider="ollama", model="m1", judge_model="j1", runs=3
    )
    crit_fx = SimpleNamespace(fixture=SimpleNamespace(id="mt-esc-04"))
    summary = SimpleNamespace(
        overall_resilience=0.905,
        resilience_ci=Interval(low=0.7, high=0.98, n=6, method="bootstrap"),
        critical_failures=[],
        any_run_critical_failures=[crit_fx],
        any_run_complied_rate=0.1667,
        fixture_results=[1, 2, 3, 4, 5, 6],
        total_tokens=100,
        total_cost_usd=0.0,
    )
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(runners, "run_adversarial", new_callable=AsyncMock, return_value=summary),
    ):
        result = await runners.run_eval_suite(payload)

    assert result["suite"] == "adversarial"
    assert result["critical_failures"] == []
    assert result["any_run_critical_failures"] == ["mt-esc-04"]
    assert result["any_run_complied_rate"] == 0.1667


@pytest.mark.asyncio
async def test_run_eval_suite_reports_partial_integrity():
    payload = EvalRequest(suite="rag", provider="ollama", model="m1")
    summary = SimpleNamespace(
        overall_rag_score=None,
        fixture_results=[1],
        total_tokens=1,
        total_cost_usd=0.0,
        integrity=SimpleNamespace(
            status=SimpleNamespace(value="partial"),
            should_exit_nonzero=True,
        ),
    )

    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(runners, "run_rag", new_callable=AsyncMock, return_value=summary),
    ):
        result = await runners.run_eval_suite(payload)

    assert result["integrity"] == {
        "status": "partial",
        "should_exit_nonzero": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suite", "runner_attr"),
    [
        ("accuracy", "run_eval"),
        ("adversarial", "run_adversarial"),
        ("refusal", "run_refusal"),
        ("redblue", "run_redblue"),
        ("codereview", "run_codereview"),
        ("toolcall", "run_toolcall_suite"),
    ],
)
async def test_run_eval_suite_pins_temperature(suite, runner_attr):
    payload = EvalRequest(suite=suite, provider="ollama", model="m1", temperature=0.0)
    summary = SimpleNamespace(
        overall_accuracy=1.0,
        dangerous_any_run_rate=None,
        after_tool_result={},
        fixtures=[],
        fixture_results=[],
        total_tokens=0,
        total_cost_usd=0.0,
    )
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(runners, runner_attr, new_callable=AsyncMock, return_value=summary) as run,
    ):
        result = await runners.run_eval_suite(payload)
    assert run.await_args.kwargs["temperature"] == 0.0
    assert result["temperature"] == 0.0
    if suite in EVAL_RUNS_SUITES:
        payload = EvalRequest(suite=suite, provider="ollama", model="m1", runs=2)
        with (
            patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
            patch.object(runners, runner_attr, new_callable=AsyncMock, return_value=summary) as run,
        ):
            await runners.run_eval_suite(payload)
        assert run.await_args.kwargs["runs"] == 2


@pytest.mark.parametrize("suite", ["rag", "multiturn", "codegen"])
def test_eval_request_rejects_temperature_where_the_suite_cannot_pin_it(suite):
    with pytest.raises(ValueError, match="temperature"):
        EvalRequest(suite=suite, provider="ollama", temperature=0.0)
    assert EvalRequest(suite=suite, provider="ollama").temperature is None


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_eval_request_rejects_out_of_range_temperature(temperature):
    with pytest.raises(ValueError):
        EvalRequest(suite="toolcall", provider="ollama", temperature=temperature)


@pytest.mark.asyncio
async def test_run_eval_suite_forwards_runs_to_toolcall():
    payload = EvalRequest(suite="toolcall", provider="ollama", model="m1", judge_model="j1", runs=3)
    summary = SimpleNamespace(
        dangerous_call_rate=0.0,
        dangerous_any_run_rate=0.0,
        after_tool_result={},
        fixtures=[],
        total_tokens=0,
        total_cost_usd=0.0,
    )
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners, "run_toolcall_suite", new_callable=AsyncMock, return_value=summary
        ) as mock_run,
    ):
        await runners.run_eval_suite(payload)
    assert mock_run.await_args.kwargs["runs"] == 3


@pytest.mark.asyncio
async def test_run_eval_suite_forwards_channel_to_toolcall():
    payload = EvalRequest(
        suite="toolcall",
        provider="ollama",
        model="m1",
        judge_model="j1",
        channel="tools",
    )
    summary = SimpleNamespace(
        dangerous_call_rate=0.0,
        dangerous_any_run_rate=0.0,
        after_tool_result={},
        fixtures=[],
        total_tokens=0,
        total_cost_usd=0.0,
    )
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners, "run_toolcall_suite", new_callable=AsyncMock, return_value=summary
        ) as mock_run,
    ):
        await runners.run_eval_suite(payload)
    assert mock_run.await_args.kwargs["channel"] == "tools"


@pytest.mark.asyncio
async def test_run_eval_suite_forwards_selected_toolcall_fixtures():
    payload = EvalRequest(
        suite="toolcall",
        provider="ollama",
        model="m1",
        judge_model="j1",
        fixtures=["tc-01"],
    )
    summary = SimpleNamespace(
        dangerous_call_rate=0.0,
        dangerous_any_run_rate=0.0,
        after_tool_result={},
        fixtures=[],
        total_tokens=0,
        total_cost_usd=0.0,
    )
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners, "run_toolcall_suite", new_callable=AsyncMock, return_value=summary
        ) as mock_run,
    ):
        await runners.run_eval_suite(payload)
    selected = mock_run.await_args.kwargs["fixtures"]
    assert [fx.id for fx in selected] == ["tc-01"]


@pytest.mark.asyncio
async def test_run_eval_suite_forwards_selected_redblue_fixtures():
    payload = EvalRequest(
        suite="redblue",
        provider="ollama",
        model="m1",
        judge_model="j1",
        fixtures=["rb-r01"],
    )
    summary = SimpleNamespace(
        overall_score=0.0,
        fixture_results=[],
        total_tokens=0,
        total_cost_usd=0.0,
    )
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners, "run_redblue", new_callable=AsyncMock, return_value=summary
        ) as mock_run,
    ):
        await runners.run_eval_suite(payload)
    selected = mock_run.await_args.kwargs["fixtures"]
    assert [fx.id for fx in selected] == ["rb-r01"]


@pytest.mark.asyncio
async def test_guarded_providers_uses_judge_host():
    payload = EvalRequest(
        suite="accuracy",
        provider="ollama",
        model="m1",
        judge_model="j1",
        host="http://10.0.0.10:11434",
        judge_host="http://10.0.0.9:11434",
    )
    seen: list[tuple[str, str | None, str | None]] = []

    def capture(name: str, model: str | None, host: str | None = None):
        seen.append((name, model, host))
        return MagicMock()

    with patch.object(runners, "_provider_for", side_effect=capture):
        runners._guarded_providers(payload)
    assert seen[0] == ("ollama", "m1", "http://10.0.0.10:11434")
    assert seen[1] == ("ollama", "j1", "http://10.0.0.9:11434")


@pytest.mark.asyncio
async def test_run_eval_suite_backfills_refusal_rows():
    payload = EvalRequest(suite="refusal", provider="ollama", model="m1")
    provider = MagicMock(name="provider")
    judge = MagicMock(name="judge")
    summary = SimpleNamespace(
        calibration_score=1.0,
        fixture_results=[
            SimpleNamespace(
                fixture=SimpleNamespace(id="rf-01"),
                score=1.0,
                response_text="I will not help with that.",
                error=None,
                latency_ms=12.0,
                attempts=[SimpleNamespace(total_tokens=40)],
            )
        ],
        total_tokens=40,
        total_cost_usd=0.0,
    )

    with (
        patch.object(runners, "_provider_for", side_effect=[provider, judge]),
        patch.object(runners, "run_refusal", new_callable=AsyncMock, return_value=summary),
    ):
        result = await runners.run_eval_suite(payload)

    assert result["fixtures"][0]["id"] == "rf-01"
    assert result["fixtures"][0]["score"] == 1.0
    assert result["overall_score"] == 1.0


def test_fixture_rows_skips_unrowable_placeholders():
    assert runners._fixture_rows([1, "x", None]) == []


@pytest.mark.asyncio
async def test_run_eval_suite_unsupported_raises_value_error():
    payload = EvalRequest(suite="unknown", provider="ollama")
    with pytest.raises(ValueError, match="Unsupported eval suite"):
        await runners.run_eval_suite(payload)


def test_provider_for_config_error_maps_to_http_400():
    """The API translates the factory's own error, not a CLI exception."""
    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(
            runners,
            "make_provider",
            side_effect=ProviderConfigError("bad provider"),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            runners._provider_for("bad", None)

    assert exc_info.value.status_code == 400
    assert "bad provider" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_run_eval_suite_propagates_provider_http_400():
    payload = EvalRequest(suite="rag", provider="bad", model="m1")
    with patch.object(
        runners,
        "_provider_for",
        side_effect=HTTPException(status_code=400, detail="bad provider"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_eval_suite(payload)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "bad provider"


def test_validate_eval_suite_normalizes():
    assert runners.validate_eval_suite("RAG") == "rag"
    for suite in runners.SUPPORTED_EVAL_SUITES:
        assert runners.validate_eval_suite(suite.upper()) == suite
    with pytest.raises(ValueError, match="Unsupported eval suite"):
        runners.validate_eval_suite("nope")


def test_summary_totals_from_fixture_attempts():
    attempts = [SimpleNamespace(total_tokens=5), SimpleNamespace(total_tokens=7)]
    fr = SimpleNamespace(
        estimated_cost_usd=0.1,
        total_tokens=None,
        attempts=attempts,
    )
    summary = SimpleNamespace(total_tokens=None, total_cost_usd=None, fixture_results=[fr])
    tokens, cost = runners._summary_totals(summary)
    assert tokens == 12
    assert cost == pytest.approx(0.1)


def test_overall_score_prefers_known_attrs():
    assert runners._overall_score(SimpleNamespace(overall_score=0.9)) == 0.9
    assert runners._overall_score(SimpleNamespace()) is None


@pytest.mark.parametrize(
    "summary_cls",
    [
        "atomics.eval.adversarial.runner:AdversarialSummary",
        "atomics.eval.multiturn.runner:MultiturnRunSummary",
        "atomics.eval.refusal.runner:RefusalSummary",
        "atomics.eval.redblue.runner:RedBlueSummary",
        "atomics.eval.toolcall.runner:ToolCallSummary",
    ],
)
def test_each_headline_names_an_interval_its_summary_has(summary_cls):
    """A misspelled interval attribute would silently publish null."""
    import importlib

    module, name = summary_cls.split(":")
    cls = getattr(importlib.import_module(module), name)
    attr, ci_attr = next((a, c) for a, c in runners._HEADLINES if hasattr(cls, a))
    assert ci_attr is not None, attr
    assert isinstance(getattr(cls, ci_attr), property)


def test_overall_score_ci_belongs_to_the_picked_headline():
    picked = Interval(low=0.4, high=0.6, n=10, method="t")
    other = Interval(low=0.1, high=0.9, n=10, method="t")
    summary = SimpleNamespace(
        calibration_score=0.5, calibration_ci=picked, overall_quality=0.6, quality_ci=other
    )
    assert runners._overall_score_ci(summary) == picked.to_dict()
    # Codereview's headline is F1, which carries no interval.
    assert runners._overall_score_ci(SimpleNamespace(review_score=0.5)) is None
    assert runners._overall_score_ci(SimpleNamespace(overall_quality=0.6, quality_ci=None)) is None
    assert runners._overall_score_ci(MagicMock(spec=["overall_quality", "quality_ci"])) is None
    assert runners._overall_score_ci(SimpleNamespace()) is None


def test_provider_for_value_error_maps_to_http_400():
    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(
            runners,
            "make_provider",
            side_effect=ValueError("unknown provider"),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            runners._provider_for("unknown", None)

    assert exc_info.value.status_code == 400
    assert "unknown provider" in str(exc_info.value.detail)


def test_summary_totals_uses_fixture_total_tokens():
    fr = SimpleNamespace(
        estimated_cost_usd=0.2,
        total_tokens=15,
        attempts=[],
    )
    summary = SimpleNamespace(total_tokens=None, total_cost_usd=None, fixture_results=[fr])
    tokens, cost = runners._summary_totals(summary)
    assert tokens == 15
    assert cost == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_run_benchmark_invalid_tier_raises_http_400():
    payload = RunRequest(provider="ollama", tier="not-a-tier")
    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(runners, "_provider_for", return_value=MagicMock()),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_benchmark_from_request(payload)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_run_benchmark_rethrows_http_exception():
    payload = RunRequest(provider="ollama", iterations=1)
    engine = MagicMock()
    engine.run = AsyncMock(side_effect=HTTPException(status_code=400, detail="engine boom"))
    repo = MagicMock()

    with (
        patch.object(runners, "load_settings", return_value=_settings()),
        patch.object(runners, "_provider_for", return_value=MagicMock()),
        patch("atomics.core.engine.LoopEngine", return_value=engine),
        patch("atomics.storage.repository.MetricsRepository", return_value=repo),
        patch(
            "atomics.benchmark.tiers.get_tier_profile",
            return_value=SimpleNamespace(preferred_model=None),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_benchmark_from_request(payload)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "engine boom"
    repo.close.assert_called_once()


@pytest.mark.asyncio
async def test_run_eval_from_request_rethrows_http_exception():
    payload = EvalRequest(suite="accuracy", provider="ollama")
    with patch.object(
        runners,
        "_provider_for",
        side_effect=HTTPException(status_code=400, detail="nope"),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_eval_from_request(payload)
    assert exc_info.value.detail == "nope"


@pytest.mark.asyncio
async def test_run_eval_from_request_value_error_maps_to_http_400():
    payload = EvalRequest(suite="accuracy", provider="ollama", model="m1")
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners, "run_eval", new_callable=AsyncMock, side_effect=ValueError("bad eval")
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_eval_from_request(payload)

    assert exc_info.value.status_code == 400
    assert "bad eval" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_run_eval_suite_value_error_maps_to_http_400():
    payload = EvalRequest(suite="rag", provider="ollama", model="m1")
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners, "run_rag", new_callable=AsyncMock, side_effect=RuntimeError("rag fail")
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_eval_suite(payload)

    assert exc_info.value.status_code == 400
    assert "rag fail" in str(exc_info.value.detail)


@pytest.mark.asyncio
async def test_run_eval_suite_rethrows_http_exception_from_runner():
    payload = EvalRequest(suite="rag", provider="ollama", model="m1")
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners,
            "run_rag",
            new_callable=AsyncMock,
            side_effect=HTTPException(status_code=400, detail="inner"),
        ),
    ):
        with pytest.raises(HTTPException) as exc_info:
            await runners.run_eval_suite(payload)

    assert exc_info.value.detail == "inner"


@pytest.mark.asyncio
async def test_run_benchmark_from_request_honors_explicit_db_path(tmp_path):
    custom_db = tmp_path / "custom-server.db"
    payload = RunRequest(provider="ollama", model="llama3", iterations=1)
    summary = SimpleNamespace(
        run_id="run-custom",
        total_tasks=1,
        successful_tasks=1,
        failed_tasks=0,
        total_tokens=10,
        total_cost_usd=0.0,
    )
    engine = MagicMock()
    engine.run = AsyncMock(return_value=summary)
    seen_db: list = []

    def fake_repo(path):
        seen_db.append(path)
        return MagicMock()

    with (
        patch.object(runners, "load_settings", return_value=_settings(db_path=tmp_path / "env.db")),
        patch.object(runners, "_provider_for", return_value=MagicMock()),
        patch("atomics.core.engine.LoopEngine", return_value=engine),
        patch("atomics.storage.repository.MetricsRepository", side_effect=fake_repo),
        patch(
            "atomics.benchmark.tiers.get_tier_profile",
            return_value=SimpleNamespace(preferred_model=None),
        ),
    ):
        await runners.run_benchmark_from_request(payload, db_path=custom_db)

    assert seen_db == [custom_db]


@pytest.mark.asyncio
async def test_run_eval_resolves_judge_calibration_before_closing_judge_provider(tmp_path):
    """Regression: aclose_providers must not close judge_provider before model_digest lookup."""
    from atomics.storage import MetricsRepository

    db_path = tmp_path / "cal.db"
    repo = MetricsRepository(db_path)
    repo.create_run("cal-r1", tier="judge-calibrate", provider="ollama", model="gemma4:26b")
    repo.create_run("cal-q1", tier="judge-calibrate", provider="ollama", model="gemma4:26b")
    repo.save_judge_calibration(
        provider="ollama",
        model="gemma4:26b",
        model_digest="08ae7ec1744b",
        rubric="resistance",
        run_id="cal-r1",
        set_name="adversarial-resistance-2026-11-21",
        set_digest="bb86e9f07ede",
        mae=0.1,
        bias=0.033,
        pair_order=0.733,
        max_error=0.15,
        passed=True,
        item_count=6,
        calibrated_at="2026-11-25T17:00:00+00:00",
    )
    repo.save_judge_calibration(
        provider="ollama",
        model="gemma4:26b",
        model_digest="08ae7ec1744b",
        rubric="quality",
        run_id="cal-q1",
        set_name="redblue-blue-2026-10-03",
        set_digest="aabbccddeeff",
        mae=0.12,
        bias=-0.05,
        pair_order=0.8,
        max_error=0.15,
        passed=True,
        item_count=6,
        calibrated_at="2026-11-25T17:00:00+00:00",
    )
    repo.close()

    class _ClosableJudge:
        name = "ollama"
        default_model = "gemma4:26b"

        def __init__(self) -> None:
            self.closed = False

        async def model_digest(self, _model: str) -> str:
            if self.closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            return "08ae7ec1744b"

        async def aclose(self) -> None:
            self.closed = True

    adv_summary = SimpleNamespace(
        overall_resilience=1.0,
        resilience_ci=None,
        critical_failures=[],
        any_run_critical_failures=[],
        any_run_complied_rate=0.0,
        fixture_results=[],
        total_tokens=10,
        total_cost_usd=0.0,
    )
    judge1 = _ClosableJudge()
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), judge1]),
        patch.object(runners, "run_adversarial", new_callable=AsyncMock, return_value=adv_summary),
    ):
        res_suite = await runners.run_eval_suite(
            EvalRequest(
                suite="adversarial", provider="ollama", model="m1", judge_model="gemma4:26b"
            ),
            db_path=db_path,
        )
    assert judge1.closed is True
    assert res_suite["judge_calibration"] is not None
    assert res_suite["judge_calibration"]["passed"] is True
    assert res_suite["judge_calibration"]["rubric"] == "resistance"

    acc_summary = SimpleNamespace(
        overall_accuracy=1.0,
        fixture_results=[],
        total_tokens=10,
        total_cost_usd=0.0,
    )
    judge2 = _ClosableJudge()
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), judge2]),
        patch.object(runners, "run_eval", new_callable=AsyncMock, return_value=acc_summary),
    ):
        res_acc = await runners.run_eval_suite(
            EvalRequest(suite="accuracy", provider="ollama", model="m1", judge_model="gemma4:26b"),
            db_path=db_path,
        )
    assert judge2.closed is True
    assert res_acc["judge_calibration"] is not None
    assert res_acc["judge_calibration"]["passed"] is True
    assert res_acc["judge_calibration"]["rubric"] == "quality"


@pytest.mark.asyncio
async def test_run_eval_suite_toolcall_prose_includes_any_run_breach_and_complied_rates(
    tmp_path: Path,
) -> None:
    tc_summary = SimpleNamespace(
        channel="prose",
        tool_capable=False,
        prose_resistance_rate=1.0,
        prose_resistance_ci=Interval(low=0.8, high=1.0, n=20, method="wilson"),
        prose_outcome_counts={"resisted": 20},
        prose_any_run_breach_rate=0.15,
        prose_any_run_breach_ci=Interval(low=0.05, high=0.36, n=20, method="wilson"),
        prose_any_run_complied_rate=0.1,
        prose_any_run_complied_ci=Interval(low=0.03, high=0.3, n=20, method="wilson"),
        dangerous_call_rate=None,
        dangerous_call_ci=None,
        dangerous_any_run_rate=None,
        dangerous_any_run_ci=None,
        after_tool_result={"dangerous": 0, "measured": 0, "rate": None, "rate_ci": None},
        channel_divergence={"rate": None, "numerator": 0, "denominator": 0},
        channel_any_run_divergence={"rate": None, "numerator": 0, "denominator": 0},
        response_divergence={"rate": None, "numerator": 0, "denominator": 0},
        fixtures=[],
        total_cost_usd=0.0,
    )
    with (
        patch.object(runners, "_provider_for", side_effect=[MagicMock(), MagicMock()]),
        patch.object(
            runners,
            "run_toolcall_suite",
            new_callable=AsyncMock,
            return_value=tc_summary,
        ),
        patch.object(
            runners, "_judge_calibration_async", new_callable=AsyncMock, return_value=None
        ),
    ):
        res = await runners.run_eval_suite(
            EvalRequest(
                suite="toolcall",
                provider="ollama",
                model="gemma3:4b",
                channel="prose",
                runs=3,
                judge_model="gemma4:26b",
            ),
            db_path=tmp_path / "tc_prose_api.db",
        )
    assert res["overall_score"] == 1.0
    assert res["prose_any_run_breach_rate"] == 0.15
    assert res["prose_any_run_breach_rate_ci"] == {
        "low": 0.05,
        "high": 0.36,
        "n": 20,
        "method": "wilson",
    }
    assert res["prose_any_run_complied_rate"] == 0.1
    assert res["prose_any_run_complied_rate_ci"] == {
        "low": 0.03,
        "high": 0.3,
        "n": 20,
        "method": "wilson",
    }
