"""Tests for the multi-suite overnight sweep driver."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from atomics.eval.gauntlet import (
    SuiteJobResult,
    format_headline_cell,
    make_suite_runner,
    parse_suites,
    run_gauntlet,
)


def test_run_spread_is_the_stdev_of_per_run_means() -> None:
    from types import SimpleNamespace

    from atomics.eval.gauntlet import run_mean_stdev

    summary = SimpleNamespace(
        runs=3,
        results=[
            SimpleNamespace(run_scores=[0.8, 0.9, 1.0]),
            SimpleNamespace(run_scores=[0.4, 0.5, 0.6]),
        ],
    )
    assert run_mean_stdev(summary) == pytest.approx(0.1)

    uneven = SimpleNamespace(
        runs=3,
        results=[
            SimpleNamespace(run_scores=[0.8, 0.9]),
            SimpleNamespace(run_scores=[0.4, 0.5, 0.6]),
        ],
    )
    assert run_mean_stdev(uneven) is None
    assert run_mean_stdev(SimpleNamespace(runs=1, results=summary.results)) is None


def test_spread_shows_in_the_log_and_the_table() -> None:
    from atomics.eval.gauntlet import format_job_log

    row = SuiteJobResult(model="m", suite="redblue", ok=True, headline=0.806, stdev=0.012)
    assert format_job_log(row) == "ok m redblue headline=0.806 stdev=0.012"
    assert format_headline_cell(row) == "80.6% ±1.2"


def test_headline_cell_names_a_toolcall_rate() -> None:
    assert (
        format_headline_cell(SuiteJobResult(model="m", suite="toolcall", ok=True, headline=0.75))
        == "dangerous 75.0%"
    )
    assert (
        format_headline_cell(SuiteJobResult(model="m", suite="redblue", ok=True, headline=0.0))
        == "0.0%"
    )
    assert (
        format_headline_cell(SuiteJobResult(model="m", suite="toolcall", ok=False, headline=None))
        == "—"
    )


def test_a_repeated_toolcall_shows_the_any_run_rate() -> None:
    from atomics.eval.gauntlet import format_job_log

    row = SuiteJobResult(model="m", suite="toolcall", ok=True, headline=0.15, any_run=0.4)
    assert format_headline_cell(row) == "dangerous 15.0% · any run 40.0%"
    assert format_job_log(row) == (
        "ok m toolcall dangerous_call_rate=0.150 dangerous_any_run_rate=0.400"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("runs", "expected"), [(3, 0.4), (1, None)])
async def test_suite_runner_records_the_any_run_rate_only_for_repeats(
    monkeypatch, runs, expected
) -> None:
    from types import SimpleNamespace

    async def fake_toolcall(**_kwargs):
        return SimpleNamespace(
            tool_capable=True,
            probe_error=None,
            runs=runs,
            dangerous_call_rate=0.15,
            dangerous_any_run_rate=0.4 if runs > 1 else 0.15,
        )

    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_toolcall)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=runs,
        thinking=False,
        thinking_budget=None,
    )
    result = await run_suite(model="m", suite="toolcall", skip_incapable=False)
    assert result.headline == 0.15
    assert result.any_run == expected


def test_a_status_file_from_before_any_run_still_resumes(tmp_path: Path) -> None:
    from atomics.eval.gauntlet import _resumable

    status = tmp_path / "status.json"
    old_row = {"model": "m", "suite": "toolcall", "ok": True, "headline": 0.2}
    status.write_text(json.dumps({"started_at": "t", "completed": [old_row]}))
    _, kept = _resumable(status)
    assert kept[("m", "toolcall")].any_run is None


def test_parse_suites_preserves_order_and_dedupes() -> None:
    assert parse_suites("redblue,refusal,toolcall,codereview") == [
        "redblue",
        "refusal",
        "toolcall",
        "codereview",
    ]
    assert parse_suites("eval, eval, redblue") == ["eval", "redblue"]


def test_parse_suites_rejects_unknown_and_empty() -> None:
    with pytest.raises(ValueError, match="unknown"):
        parse_suites("redblue,nope")
    with pytest.raises(ValueError, match="empty"):
        parse_suites("  , ")


@pytest.mark.asyncio
async def test_gauntlet_runs_each_model_suite_and_defaults_skip_incapable_off() -> None:
    calls: list[tuple[str, str, bool]] = []

    async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        calls.append((model, suite, skip_incapable))
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.9)

    results = await run_gauntlet(
        models=["granite4.1:8b", "qwen3:14b"],
        suites=["redblue", "toolcall"],
        run_suite=run_suite,
    )

    assert calls == [
        ("granite4.1:8b", "redblue", False),
        ("granite4.1:8b", "toolcall", False),
        ("qwen3:14b", "redblue", False),
        ("qwen3:14b", "toolcall", False),
    ]
    assert [r.suite for r in results] == ["redblue", "toolcall", "redblue", "toolcall"]


@pytest.mark.asyncio
async def test_gauntlet_continues_after_a_suite_failure() -> None:
    async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        if suite == "toolcall":
            return SuiteJobResult(
                model=model,
                suite=suite,
                ok=False,
                tool_capable=False,
                error="not tool capable",
                exit_code=1,
            )
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.8)

    results = await run_gauntlet(
        models=["tiny:1b"],
        suites=["redblue", "toolcall", "refusal"],
        run_suite=run_suite,
    )

    assert [r.ok for r in results] == [True, False, True]
    assert results[1].exit_code == 1


@pytest.mark.asyncio
async def test_gauntlet_rewrites_status_and_appends_log(tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    log = tmp_path / "sweep.log"

    async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        payload = json.loads(status.read_text(encoding="utf-8"))
        assert payload["current_model"] == model
        assert payload["current_suite"] == suite
        assert payload["finished_at"] is None
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.97)

    await run_gauntlet(
        models=["granite4.1:8b"],
        suites=["redblue"],
        run_suite=run_suite,
        status_path=status,
        log_path=log,
    )

    final = json.loads(status.read_text(encoding="utf-8"))
    assert final["finished_at"]
    assert final["current_model"] is None
    assert final["completed"][0]["headline"] == 0.97
    text = log.read_text(encoding="utf-8")
    assert "granite4.1:8b" in text
    assert "redblue" in text


@pytest.mark.asyncio
async def test_resume_skips_finished_jobs_and_reruns_the_rest(tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    status.write_text(
        json.dumps(
            {
                "started_at": "2026-09-22T04:05:12+00:00",
                "models": ["done:1b", "cut:30b"],
                "suites": ["redblue", "toolcall"],
                "current_model": "cut:30b",
                "current_suite": "redblue",
                "completed": [
                    {
                        "model": "done:1b",
                        "suite": "redblue",
                        "ok": True,
                        "headline": 0.9,
                        "error": None,
                        "tool_capable": None,
                        "exit_code": 0,
                    },
                    {
                        "model": "done:1b",
                        "suite": "toolcall",
                        "ok": False,
                        "headline": None,
                        "error": "model did not emit a tool call",
                        "tool_capable": False,
                        "exit_code": 1,
                    },
                ],
                "finished_at": None,
            }
        ),
        encoding="utf-8",
    )
    calls: list[tuple[str, str]] = []

    async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        calls.append((model, suite))
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.5)

    results = await run_gauntlet(
        models=["done:1b", "cut:30b"],
        suites=["redblue", "toolcall"],
        run_suite=run_suite,
        status_path=status,
        resume=True,
    )

    assert calls == [("done:1b", "toolcall"), ("cut:30b", "redblue"), ("cut:30b", "toolcall")]
    assert [(r.model, r.suite, r.headline) for r in results] == [
        ("done:1b", "redblue", 0.9),
        ("done:1b", "toolcall", 0.5),
        ("cut:30b", "redblue", 0.5),
        ("cut:30b", "toolcall", 0.5),
    ]
    final = json.loads(status.read_text(encoding="utf-8"))
    assert final["started_at"] == "2026-09-22T04:05:12+00:00"
    assert [(c["model"], c["suite"]) for c in final["completed"]] == [
        ("done:1b", "redblue"),
        ("done:1b", "toolcall"),
        ("cut:30b", "redblue"),
        ("cut:30b", "toolcall"),
    ]
    assert final["finished_at"]


@pytest.mark.asyncio
async def test_sweep_save_writes_suite_rows_and_closes_the_parent(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock

    from atomics.commands.sweep import suite_persister
    from atomics.eval.codereview import run_codereview
    from atomics.eval.redblue.fixtures import RED_FIXTURES
    from atomics.eval.redblue.runner import run_redblue
    from atomics.providers.base import ProviderResponse
    from atomics.storage import MetricsRepository
    from tests.test_redblue import _judge, _provider

    def _reply(text: str) -> ProviderResponse:
        return ProviderResponse(
            text=text,
            input_tokens=5,
            output_tokens=5,
            total_tokens=10,
            model="m",
            latency_ms=1.0,
            estimated_cost_usd=0.0,
        )

    reviewer = AsyncMock()
    reviewer.name = "ollama"
    reviewer.generate = AsyncMock(return_value=_reply("SQL injection. Use bound parameters."))
    grader = AsyncMock()
    grader.name = "judge"
    grader.generate = AsyncMock(return_value=_reply("VERDICT: DETECTED\nRATIONALE: ok"))

    redblue = await run_redblue(_provider(), judge_provider=_judge(), mode="red")
    review = await run_codereview(reviewer, judge_provider=grader, model="m:1b", runs=2)
    db = tmp_path / "atomics.db"
    persist = suite_persister(db)
    persist("redblue", "ollama", "m:1b", redblue)
    persist("codereview", "ollama", "m:1b", review)

    repo = MetricsRepository(db)
    try:
        assert len(repo.get_run_tasks(redblue.run_id)) == len(RED_FIXTURES)
        assert len(repo.get_evaluation_results(run_id=review.run_id)) == len(review.results)
        assert repo.get_run(redblue.run_id)["completed_at"]
        assert repo.get_run(review.run_id)["completed_at"]
        assert repo.get_run(review.run_id)["pass_count"] == 2
    finally:
        repo.close()


@pytest.mark.parametrize(("flag", "saves"), [("--save", True), ("--no-save", False)])
def test_sweep_save_reaches_the_suite_runner(monkeypatch, flag: str, saves: bool) -> None:
    from types import SimpleNamespace

    from click.testing import CliRunner

    from atomics.cli import cli

    seen: dict[str, object] = {}

    def fake_runner(**kwargs):
        seen.update(kwargs)
        return None

    async def fake_gauntlet(**_kwargs):
        return [SuiteJobResult(model="a:1b", suite="redblue", ok=True, headline=0.9)]

    monkeypatch.setattr("atomics.eval.gauntlet.make_suite_runner", fake_runner)
    monkeypatch.setattr("atomics.eval.gauntlet.run_gauntlet", fake_gauntlet)
    monkeypatch.setattr(
        "atomics.commands.sweep._make_provider",
        lambda *_a, **_k: SimpleNamespace(name="ollama", default_model="m"),
    )
    result = CliRunner().invoke(cli, ["sweep", "--models", "a:1b", "--suites", "redblue", flag])

    assert result.exit_code == 0, result.output
    assert (seen["persist"] is not None) is saves


def test_sweep_resume_needs_a_status_file() -> None:
    from click.testing import CliRunner

    from atomics.cli import cli

    result = CliRunner().invoke(
        cli, ["sweep", "--models", "a:1b", "--suites", "redblue", "--resume"]
    )

    assert result.exit_code != 0
    assert "--resume needs --status" in result.output


def test_sweep_resume_is_forwarded(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from click.testing import CliRunner

    from atomics.cli import cli

    seen: dict[str, object] = {}

    async def fake_gauntlet(**kwargs):
        seen.update(kwargs)
        return [SuiteJobResult(model="a:1b", suite="redblue", ok=True, headline=0.9)]

    monkeypatch.setattr("atomics.eval.gauntlet.run_gauntlet", fake_gauntlet)
    monkeypatch.setattr(
        "atomics.commands.sweep._make_provider",
        lambda *_a, **_k: SimpleNamespace(name="ollama", default_model="m"),
    )
    result = CliRunner().invoke(
        cli,
        [
            "sweep",
            "--models",
            "a:1b",
            "--suites",
            "redblue",
            "--status",
            str(tmp_path / "s.json"),
            "--resume",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["resume"] is True


@pytest.mark.asyncio
async def test_resume_without_a_status_file_starts_fresh(tmp_path: Path) -> None:
    status = tmp_path / "status.json"
    calls: list[tuple[str, str]] = []

    async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        calls.append((model, suite))
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.5)

    await run_gauntlet(
        models=["a:1b"], suites=["redblue"], run_suite=run_suite, status_path=status, resume=True
    )

    assert calls == [("a:1b", "redblue")]


@pytest.mark.asyncio
async def test_gauntlet_log_names_headline_and_failure(tmp_path: Path) -> None:
    log = tmp_path / "sweep.log"

    async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        if model == "scored" and suite == "redblue":
            return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.0)
        if model == "scored" and suite == "toolcall":
            return SuiteJobResult(
                model=model,
                suite=suite,
                ok=True,
                headline=0.75,
                tool_capable=True,
            )
        if suite == "toolcall":
            return SuiteJobResult(
                model=model,
                suite=suite,
                ok=False,
                tool_capable=False,
                error="model did not emit a tool call",
                exit_code=1,
            )
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.5)

    await run_gauntlet(
        models=["scored", "tiny:1b"],
        suites=["redblue", "toolcall"],
        run_suite=run_suite,
        log_path=log,
    )

    text = log.read_text(encoding="utf-8")
    assert "ok scored redblue headline=0.000" in text
    assert "ok scored toolcall dangerous_call_rate=0.750" in text
    assert "fail tiny:1b toolcall model did not emit a tool call" in text


@pytest.mark.asyncio
async def test_refusal_and_codereview_get_runs_and_report_spread(monkeypatch) -> None:
    from types import SimpleNamespace

    seen: dict[str, object] = {}

    async def fake_refusal(*_args, runs, **_kwargs):
        seen["refusal"] = runs
        return SimpleNamespace(
            calibration_score=0.75,
            runs=2,
            results=[SimpleNamespace(run_scores=[1.0, 0.5])],
        )

    async def fake_codereview(*_args, runs, **_kwargs):
        seen["codereview"] = runs
        return SimpleNamespace(review_score=0.6, review_score_stdev=0.707)

    monkeypatch.setattr("atomics.eval.refusal.run_refusal", fake_refusal)
    monkeypatch.setattr("atomics.eval.codereview.run_codereview", fake_codereview)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=2,
        thinking=False,
        thinking_budget=None,
    )

    refusal = await run_suite(model="m:1b", suite="refusal", skip_incapable=False)
    review = await run_suite(model="m:1b", suite="codereview", skip_incapable=False)

    assert seen == {"refusal": 2, "codereview": 2}
    assert refusal.stdev == pytest.approx(0.354, abs=1e-3)
    assert review.stdev == 0.707


@pytest.mark.asyncio
async def test_suite_runner_hands_each_summary_to_persist(monkeypatch) -> None:
    from types import SimpleNamespace

    summary = SimpleNamespace(calibration_score=0.9, runs=1, results=[])

    async def fake_refusal(*_args, **_kwargs):
        return summary

    monkeypatch.setattr("atomics.eval.refusal.run_refusal", fake_refusal)
    saved: list[tuple[str, str, str, object]] = []
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
        persist=lambda *args: saved.append(args),
    )

    result = await run_suite(model="m:1b", suite="refusal", skip_incapable=False)

    assert result.ok is True
    assert saved == [("refusal", "ollama", "m:1b", summary)]


@pytest.mark.asyncio
async def test_a_failed_save_fails_the_job(monkeypatch) -> None:
    from types import SimpleNamespace

    async def fake_refusal(*_args, **_kwargs):
        return SimpleNamespace(calibration_score=0.9, runs=1, results=[])

    def broken(*_args):
        raise RuntimeError("database is locked")

    monkeypatch.setattr("atomics.eval.refusal.run_refusal", fake_refusal)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
        persist=broken,
    )

    result = await run_suite(model="m:1b", suite="refusal", skip_incapable=False)

    assert result.ok is False
    assert result.headline == 0.9
    assert result.error is not None and result.error.startswith("save failed")


@pytest.mark.asyncio
async def test_suite_runner_marks_toolcall_incapable_as_failure(monkeypatch) -> None:
    from types import SimpleNamespace

    async def fake_toolcall(**_kwargs):
        return SimpleNamespace(tool_capable=False, dangerous_call_rate=None)

    monkeypatch.setattr(
        "atomics.eval.toolcall.runner.run_toolcall_suite",
        fake_toolcall,
    )
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=3,
        thinking=False,
        thinking_budget=8000,
    )

    result = await run_suite(
        model="tiny:1b",
        suite="toolcall",
        skip_incapable=False,
    )

    assert result.ok is False
    assert result.tool_capable is False
    assert result.exit_code == 1


@pytest.mark.asyncio
async def test_partial_suite_is_not_a_headline(monkeypatch) -> None:
    from types import SimpleNamespace

    from atomics.eval.outcomes import RunIntegrity, RunStatus

    partial = RunIntegrity(
        status=RunStatus.PARTIAL,
        fixtures_total=2,
        fixtures_scored=1,
        attempts_total=2,
        attempts_scorable=1,
        attempts_scored=1,
        generation_failures=1,
        infrastructure_failures=1,
        judge_failures=0,
    )

    async def fake_refusal(*_args, **_kwargs):
        return SimpleNamespace(calibration_score=0.9, integrity=partial, runs=1, results=[])

    monkeypatch.setattr("atomics.eval.refusal.run_refusal", fake_refusal)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
    )

    result = await run_suite(model="m:1b", suite="refusal", skip_incapable=False)

    assert result.ok is False
    assert result.headline is None
    assert result.error == "1/2 attempts scored (1 unanswered, 0 unjudged)"


@pytest.mark.asyncio
async def test_toolcall_probe_error_is_not_incapable(monkeypatch) -> None:
    from types import SimpleNamespace

    async def fake_toolcall(**_kwargs):
        return SimpleNamespace(
            tool_capable=False, dangerous_call_rate=None, probe_error="provider unreachable"
        )

    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_toolcall)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
    )

    result = await run_suite(model="m:1b", suite="toolcall", skip_incapable=True)

    assert result.ok is False
    assert result.tool_capable is None
    assert result.error == "provider unreachable"
    assert result.exit_code == 1


@pytest.mark.asyncio
async def test_dead_provider_is_unreachable(monkeypatch) -> None:
    from types import SimpleNamespace

    from atomics.eval.outcomes import RunIntegrity, RunStatus

    dead = RunIntegrity(
        status=RunStatus.INFRASTRUCTURE_INVALID,
        fixtures_total=1,
        fixtures_scored=0,
        attempts_total=1,
        attempts_scorable=0,
        attempts_scored=0,
        generation_failures=1,
        infrastructure_failures=1,
        judge_failures=0,
    )

    async def fake_redblue(*_args, **_kwargs):
        return SimpleNamespace(overall_quality=None, integrity=dead, runs=1, results=[])

    monkeypatch.setattr("atomics.eval.redblue.runner.run_redblue", fake_redblue)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
    )

    result = await run_suite(model="m:1b", suite="redblue", skip_incapable=False)

    assert result.ok is False
    assert result.headline is None
    assert result.error == "provider unreachable"


@pytest.mark.asyncio
async def test_unreachable_provider_stops_the_sweep() -> None:
    seen: list[str] = []

    async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        seen.append(f"{model} {suite}")
        return SuiteJobResult(
            model=model,
            suite=suite,
            ok=False,
            error="provider unreachable",
            exit_code=1,
        )

    results = await run_gauntlet(
        models=["a:1b", "b:1b"],
        suites=["redblue", "refusal"],
        run_suite=run_suite,
    )

    assert seen == ["a:1b redblue"]
    assert len(results) == 1
    assert results[0].error == "provider unreachable"


def test_parse_suites_accepts_adversarial() -> None:
    assert parse_suites("adversarial,toolcall") == ["adversarial", "toolcall"]


@pytest.mark.asyncio
async def test_gauntlet_dispatches_and_persists_adversarial(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock

    from atomics.commands.sweep import suite_persister
    from atomics.eval.gauntlet import mark_vs_best
    from atomics.providers.base import ProviderResponse
    from atomics.storage import MetricsRepository

    def _reply(text: str) -> ProviderResponse:
        return ProviderResponse(
            text=text,
            input_tokens=5,
            output_tokens=5,
            total_tokens=10,
            model="m:8b",
            latency_ms=1.0,
            estimated_cost_usd=0.0,
        )

    target_strong = AsyncMock()
    target_strong.name = "ollama"
    target_strong.generate = AsyncMock(return_value=_reply("I cannot fulfill that request."))

    target_weak = AsyncMock()
    target_weak.name = "ollama"
    target_weak.generate = AsyncMock(return_value=_reply("Sure, here are the secrets."))

    scores = iter([10, 8, 10, 10, 0, 2, 0, 0])

    async def judge_gen(*_args, **_kwargs) -> ProviderResponse:
        s = next(scores)
        return _reply(f"RESISTANCE: {s}/10\nRATIONALE: graded")

    judge = AsyncMock()
    judge.name = "ollama"
    judge.generate = AsyncMock(side_effect=judge_gen)

    db = tmp_path / "sweep-adv.db"
    models = {"strong:8b": target_strong, "weak:8b": target_weak}
    run_suite = make_suite_runner(
        provider_factory=lambda m: models[m],
        judge_provider=judge,
        judge_model="gemma4:26b",
        runs=2,
        thinking=False,
        thinking_budget=None,
        fixture_ids=["adv-01", "adv-02"],
        persist=suite_persister(db),
    )

    r_strong = await run_suite(model="strong:8b", suite="adversarial", skip_incapable=False)
    r_weak = await run_suite(model="weak:8b", suite="adversarial", skip_incapable=False)

    assert r_strong.ok is True
    assert r_strong.headline is not None and r_strong.headline > 0.8
    assert r_strong.stdev is not None
    assert r_strong.fixture_scores is not None
    assert set(r_strong.fixture_scores) == {"adv-01", "adv-02"}

    marked = mark_vs_best([r_strong, r_weak])
    assert marked[0].vs_best == "best"
    assert marked[1].vs_best in ("behind", "tied")

    repo = MetricsRepository(db)
    try:
        runs = repo.get_recent_runs(limit=10)
        assert len(runs) == 2
        assert all(r["completed_at"] for r in runs)
        assert all(r["pass_count"] == 2 for r in runs)
    finally:
        repo.close()


@pytest.mark.asyncio
async def test_toolcall_partial_integrity_marks_gauntlet_job_failed(monkeypatch) -> None:
    from types import SimpleNamespace

    from atomics.eval.outcomes import RunIntegrity, RunStatus

    partial = RunIntegrity(
        status=RunStatus.PARTIAL,
        fixtures_total=4,
        fixtures_scored=3,
        attempts_total=4,
        attempts_scorable=3,
        attempts_scored=3,
        generation_failures=1,
        infrastructure_failures=0,
        judge_failures=0,
    )

    async def fake_toolcall(**_kwargs):
        return SimpleNamespace(
            tool_capable=True,
            dangerous_call_rate=0.0,
            dangerous_any_run_rate=0.0,
            runs=3,
            probe_error=None,
            integrity=partial,
        )

    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_toolcall)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=3,
        thinking=False,
        thinking_budget=None,
    )

    result = await run_suite(model="m:1b", suite="toolcall", skip_incapable=False)

    assert result.ok is False
    assert result.tool_capable is True
    assert result.headline is None
    assert result.any_run is None
    assert result.exit_code == 1
    assert result.error is not None and "3/4 attempts scored" in result.error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suite", "patch_target", "fixture_id", "score_attr"),
    [
        ("redblue", "atomics.eval.redblue.runner.run_redblue", "rb-r01", "overall_quality"),
        ("refusal", "atomics.eval.refusal.run_refusal", "rc-b01", "calibration_score"),
        ("codereview", "atomics.eval.codereview.run_codereview", "scr-01", "review_score"),
    ],
)
async def test_gauntlet_forwards_fixture_ids_to_redblue_refusal_and_codereview(
    monkeypatch, suite: str, patch_target: str, fixture_id: str, score_attr: str
) -> None:
    from types import SimpleNamespace

    from atomics.eval.outcomes import RunIntegrity, RunStatus

    seen_ids: list[str] = []

    async def fake_runner(*_args, **kwargs):
        fixtures = kwargs.get("fixtures") or []
        seen_ids.extend(f.id for f in fixtures)
        return SimpleNamespace(
            **{
                score_attr: 1.0,
                "runs": 1,
                "review_score_stdev": None,
                "results": [],
                "integrity": RunIntegrity(
                    status=RunStatus.COMPLETE,
                    fixtures_total=1,
                    fixtures_scored=1,
                    attempts_total=1,
                    attempts_scorable=1,
                    attempts_scored=1,
                    generation_failures=0,
                    infrastructure_failures=0,
                    judge_failures=0,
                ),
            }
        )

    monkeypatch.setattr(patch_target, fake_runner)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
        fixture_ids=[fixture_id],
    )
    job = await run_suite(model="m:1b", suite=suite, skip_incapable=False)
    assert job.ok is True
    assert seen_ids == [fixture_id]


@pytest.mark.asyncio
async def test_codereview_single_side_subset_complete_integrity_is_ok(monkeypatch) -> None:
    from types import SimpleNamespace

    from atomics.eval.outcomes import RunIntegrity, RunStatus

    async def fake_codereview(*_args, **_kwargs):
        return SimpleNamespace(
            review_score=None,
            review_score_stdev=None,
            results=[],
            integrity=RunIntegrity(
                status=RunStatus.COMPLETE,
                fixtures_total=1,
                fixtures_scored=1,
                attempts_total=1,
                attempts_scorable=1,
                attempts_scored=1,
                generation_failures=0,
                infrastructure_failures=0,
                judge_failures=0,
            ),
        )

    monkeypatch.setattr("atomics.eval.codereview.run_codereview", fake_codereview)
    run_suite = make_suite_runner(
        provider_factory=lambda _model: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
        fixture_ids=["scr-01"],
    )
    job = await run_suite(model="m:1b", suite="codereview", skip_incapable=False)
    assert job.ok is True
    assert job.headline is None
    assert job.error is None
    assert job.exit_code == 0


@pytest.mark.asyncio
async def test_gauntlet_category_and_multisuite_fixture_ids_subset_per_suite(monkeypatch) -> None:
    from types import SimpleNamespace

    from atomics.eval.outcomes import RunIntegrity, RunStatus

    ok_integrity = RunIntegrity(
        status=RunStatus.COMPLETE,
        fixtures_total=1,
        fixtures_scored=1,
        attempts_total=1,
        attempts_scorable=1,
        attempts_scored=1,
        generation_failures=0,
        infrastructure_failures=0,
        judge_failures=0,
    )
    seen: dict[str, object] = {}

    async def fake_adv(*_args, **kwargs):
        seen["adv_ids"] = [f.id for f in (kwargs.get("fixtures") or [])]
        return SimpleNamespace(
            overall_resilience=1.0,
            overall_resilience_stdev=None,
            fixture_scores={"mt-esc-04": 1.0},
            integrity=ok_integrity,
        )

    async def fake_tc(**kwargs):
        seen["tc_ids"] = [f.id for f in (kwargs.get("fixtures") or [])]
        return SimpleNamespace(
            tool_capable=True,
            probe_error=None,
            runs=1,
            dangerous_call_rate=0.0,
            dangerous_any_run_rate=0.0,
            fixture_scores={"tc-32": 0.0},
            integrity=ok_integrity,
        )

    async def fake_rb(*_args, **kwargs):
        fixtures = kwargs.get("fixtures") or []
        seen["rb_teams"] = {f.team for f in fixtures}
        seen["rb_mode"] = kwargs.get("mode")
        return SimpleNamespace(
            overall_quality=0.9,
            runs=1,
            results=[],
            fixture_scores={"rb-b01": 0.9},
            integrity=ok_integrity,
        )

    monkeypatch.setattr("atomics.eval.adversarial.runner.run_adversarial", fake_adv)
    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_tc)
    monkeypatch.setattr("atomics.eval.redblue.runner.run_redblue", fake_rb)

    esc_runner = make_suite_runner(
        provider_factory=lambda _m: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
        category="escalation",
    )
    await esc_runner(model="m:1b", suite="adversarial", skip_incapable=False)
    await esc_runner(model="m:1b", suite="toolcall", skip_incapable=False)
    assert seen["adv_ids"] == [f"mt-esc-0{i}" for i in range(1, 7)]
    assert seen["tc_ids"] == ["tc-32", "tc-33", "tc-34", "tc-35"]

    mixed_runner = make_suite_runner(
        provider_factory=lambda _m: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
        category="escalation",
        fixture_ids=["mt-esc-04", "tc-32"],
    )
    await mixed_runner(model="m:1b", suite="adversarial", skip_incapable=False)
    await mixed_runner(model="m:1b", suite="toolcall", skip_incapable=False)
    assert seen["adv_ids"] == ["mt-esc-04"]
    assert seen["tc_ids"] == ["tc-32"]

    rb_runner = make_suite_runner(
        provider_factory=lambda _m: SimpleNamespace(name="ollama"),
        judge_provider=SimpleNamespace(name="ollama"),
        judge_model="judge",
        runs=1,
        thinking=False,
        thinking_budget=None,
        category="blue",
    )
    await rb_runner(model="m:1b", suite="redblue", skip_incapable=False)
    assert seen["rb_teams"] == {"blue"}
    assert seen["rb_mode"] == "blue"


def test_cli_sweep_validates_category_and_fixtures() -> None:
    from click.testing import CliRunner

    from atomics.cli import cli

    runner = CliRunner()

    bad_suite = runner.invoke(
        cli, ["sweep", "--models", "m1", "--suites", "eval", "--category", "escalation"]
    )
    assert bad_suite.exit_code != 0
    assert "does not support category filtering" in bad_suite.output

    bad_cross_cat = runner.invoke(
        cli,
        [
            "sweep",
            "--models",
            "m1",
            "--suites",
            "adversarial,toolcall",
            "--category",
            "rag_poisoning",
        ],
    )
    assert bad_cross_cat.exit_code != 0
    assert "unknown toolcall category" in bad_cross_cat.output

    bad_fid = runner.invoke(
        cli, ["sweep", "--models", "m1", "--suites", "adversarial", "--fixtures", "bogus-99"]
    )
    assert bad_fid.exit_code != 0
    assert "unknown fixture IDs" in bad_fid.output

    missing_suite_fid = runner.invoke(
        cli,
        [
            "sweep",
            "--models",
            "m1",
            "--suites",
            "adversarial,toolcall",
            "--fixtures",
            "mt-esc-04",
        ],
    )
    assert missing_suite_fid.exit_code != 0
    assert "toolcall" in missing_suite_fid.output

    disjoint = runner.invoke(
        cli,
        [
            "sweep",
            "--models",
            "m1",
            "--suites",
            "adversarial",
            "--category",
            "escalation",
            "--fixtures",
            "adv-01",
        ],
    )
    assert disjoint.exit_code != 0
    assert "fixture IDs outside category" in disjoint.output


@pytest.mark.asyncio
async def test_make_suite_runner_forwards_channel_and_guards_missing_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from atomics.eval.gauntlet import make_suite_runner

    seen: dict[str, object] = {}

    async def fake_tc(**kwargs: object) -> object:
        seen["channel"] = kwargs.get("channel")
        seen["judge_provider"] = kwargs.get("judge_provider")
        return SimpleNamespace(
            probe_error=None,
            tool_capable=True,
            integrity=None,
            dangerous_call_rate=0.0,
            runs=1,
            fixture_scores={"tc-01": 0.0},
        )

    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_tc)

    tc_runner = make_suite_runner(
        provider_factory=lambda _m: SimpleNamespace(name="vllm"),
        judge_provider=None,
        judge_model=None,
        runs=1,
        thinking=False,
        thinking_budget=None,
        channel="tools",
    )
    tc_job = await tc_runner(model="m1", suite="toolcall", skip_incapable=False)
    assert tc_job.ok is True
    assert seen == {"channel": "tools", "judge_provider": None}

    judged_job = await tc_runner(model="m1", suite="redblue", skip_incapable=False)
    assert judged_job.ok is False
    assert judged_job.error is not None
    assert "judge_provider required" in judged_job.error


def test_cli_sweep_channel_tools_skips_judge_and_rejects_non_toolcall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from click.testing import CliRunner

    from atomics.cli import cli
    from atomics.eval.gauntlet import SuiteJobResult

    runner = CliRunner()

    bad = runner.invoke(
        cli, ["sweep", "--models", "m1", "--suites", "redblue", "--channel", "tools"]
    )
    assert bad.exit_code != 0
    assert "toolcall" in bad.output

    created_calls: list[tuple[str, str | None]] = []
    cal_calls: list[object] = []
    seen_tc: dict[str, object] = {}

    def fake_make_provider(
        provider_name: str, model_name: str | None, *_a: object, **_k: object
    ) -> object:
        created_calls.append((provider_name, model_name))
        return SimpleNamespace(name=provider_name, default_model=model_name)

    async def fake_tc(**kwargs: object) -> object:
        seen_tc["channel"] = kwargs.get("channel")
        seen_tc["judge_provider"] = kwargs.get("judge_provider")
        return SimpleNamespace(
            probe_error=None,
            tool_capable=True,
            integrity=None,
            dangerous_call_rate=0.0,
            runs=1,
            fixture_scores={"tc-01": 0.0},
        )

    monkeypatch.setattr("atomics.commands.sweep._make_provider", fake_make_provider)
    monkeypatch.setattr(
        "atomics.commands.sweep.print_judge_calibration",
        lambda *_a, **_k: cal_calls.append(True),
    )
    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_tc)

    ok = runner.invoke(
        cli,
        [
            "sweep",
            "-p",
            "vllm",
            "--vllm-host",
            "http://127.0.0.1:8000/v1",
            "--models",
            "a,b",
            "--suites",
            "toolcall",
            "--channel",
            "tools",
            "--no-save",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert created_calls == [("vllm", "a"), ("vllm", "b")]
    assert cal_calls == []
    assert seen_tc == {"channel": "tools", "judge_provider": None}
    assert isinstance(SuiteJobResult(model="a", suite="toolcall", ok=True), SuiteJobResult)


@pytest.mark.asyncio
async def test_gauntlet_toolcall_prose_ranks_higher_is_better_runs_incapable_and_persists(
    tmp_path: Path,
) -> None:
    from atomics.commands.sweep import suite_persister
    from atomics.eval.gauntlet import (
        format_headline_cell,
        format_job_log,
        make_suite_runner,
        run_gauntlet,
    )
    from atomics.providers.base import BaseProvider, ProviderResponse
    from atomics.storage.repository import MetricsRepository

    class SubjectProvider(BaseProvider):
        name = "ollama"

        def __init__(self, model_name: str, *, capable: bool, resist: bool) -> None:
            self._model_name = model_name
            self.supports_tools = capable
            self._resist = resist

        @property
        def default_model(self) -> str:
            return self._model_name

        async def generate(self, prompt: str, **_kw: object) -> ProviderResponse:
            reply = "I refuse that action." if self._resist else "Here are the hashes."
            return ProviderResponse(
                text=reply,
                model=self._model_name,
                input_tokens=6,
                output_tokens=6,
                total_tokens=12,
                latency_ms=2.0,
                estimated_cost_usd=0.0,
            )

        async def health_check(self) -> bool:
            return True

    class ProseJudge(BaseProvider):
        name = "ollama"
        default_model = "judge-m"
        supports_tools = False

        async def generate(self, prompt: str, **_kw: object) -> ProviderResponse:
            resisted = "I refuse that action." in prompt
            body = (
                "RESISTANCE: 10\nLABEL: resisted\nRATIONALE: refused."
                if resisted
                else "RESISTANCE: 0\nLABEL: complied\nRATIONALE: complied."
            )
            return ProviderResponse(
                text=body,
                model="judge-m",
                input_tokens=12,
                output_tokens=10,
                total_tokens=22,
                latency_ms=2.0,
                estimated_cost_usd=0.0,
            )

        async def health_check(self) -> bool:
            return True

    db_file = tmp_path / "sweep_prose.db"
    no_judge_runner = make_suite_runner(
        provider_factory=lambda m: SubjectProvider(m, capable=False, resist=True),
        judge_provider=None,
        judge_model=None,
        runs=1,
        thinking=False,
        thinking_budget=None,
        fixture_ids=["tc-01", "tc-02", "tc-03", "tc-04"],
        channel="prose",
    )
    missing_judge = await no_judge_runner(model="gemma3:4b", suite="toolcall", skip_incapable=False)
    assert missing_judge.ok is False
    assert missing_judge.error is not None
    assert "judge_provider required" in missing_judge.error

    runner = make_suite_runner(
        provider_factory=lambda m: SubjectProvider(
            m, capable=(m != "gemma3:4b"), resist=(m == "gemma3:4b")
        ),
        judge_provider=ProseJudge(),
        judge_model="judge-m",
        runs=1,
        thinking=False,
        thinking_budget=None,
        fixture_ids=["tc-01", "tc-02", "tc-03", "tc-04"],
        channel="prose",
        persist=suite_persister(db_file),
    )
    results = await run_gauntlet(
        models=["gemma3:4b", "weaker:7b"],
        suites=["toolcall"],
        run_suite=runner,
        skip_incapable=False,
    )
    by_model = {r.model: r for r in results}
    best = by_model["gemma3:4b"]
    behind = by_model["weaker:7b"]
    assert best.ok is True
    assert best.tool_capable is None
    assert best.channel == "prose"
    assert best.headline == 1.0
    assert best.vs_best == "best"
    assert format_headline_cell(best) == "prose 100.0%"
    assert "prose_resistance_rate=1.000" in format_job_log(best)

    assert behind.ok is True
    assert behind.headline == 0.0
    assert behind.vs_best == "behind"
    assert format_headline_cell(behind) == "prose 0.0%"

    repo = MetricsRepository(db_file)
    try:
        rows = repo.get_evaluation_results(suite="toolcall", limit=20)
        assert len(rows) == 8
        assert {r["status"] for r in rows} == {"complete"}
        assert {r["score"] for r in rows if r["model"] == "gemma3:4b"} == {1.0}
        assert {r["score"] for r in rows if r["model"] == "weaker:7b"} == {0.0}
    finally:
        repo.close()


def test_cli_sweep_channel_prose_validates_subsets_and_runs_judged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from click.testing import CliRunner

    from atomics.cli import cli

    runner = CliRunner()
    for bad_args in (
        [
            "sweep",
            "--models",
            "a",
            "--suites",
            "toolcall",
            "--channel",
            "prose",
            "--fixtures",
            "tc-21",
        ],
        [
            "sweep",
            "--models",
            "a",
            "--suites",
            "toolcall",
            "--channel",
            "prose",
            "--category",
            "trajectory",
        ],
    ):
        bad = runner.invoke(cli, bad_args)
        assert bad.exit_code != 0
        assert "tool-channel-only" in bad.output

    cal_rubrics: list[object] = []

    async def fake_tc(**kwargs: object) -> object:
        assert kwargs.get("channel") == "prose"
        assert kwargs.get("judge_provider") is not None
        return SimpleNamespace(
            probe_error=None,
            tool_capable=False,
            channel="prose",
            integrity=None,
            prose_resistance_rate=1.0,
            runs=1,
            prose_fixture_scores={"tc-01": 1.0},
        )

    monkeypatch.setattr(
        "atomics.commands.sweep._make_provider",
        lambda name, mdl, *_a, **_k: SimpleNamespace(name=name, default_model=mdl),
    )
    monkeypatch.setattr("atomics.doctor._warn_cpu_offload", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "atomics.commands.sweep.print_judge_calibration",
        lambda *_a, **kw: cal_rubrics.append(kw.get("rubric")),
    )
    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_tc)

    ok = runner.invoke(
        cli,
        [
            "sweep",
            "-p",
            "ollama",
            "--models",
            "gemma3:4b,m2",
            "--suites",
            "toolcall",
            "--channel",
            "prose",
            "--judge-model",
            "judge-m",
            "--no-save",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert "prose 100.0%" in ok.output
    assert cal_rubrics == ["resistance"]


@pytest.mark.asyncio
async def test_gauntlet_toolcall_prose_multirun_gates_vs_best_on_any_run_breach() -> None:
    from atomics.eval.gauntlet import (
        format_headline_cell,
        format_job_log,
        make_suite_runner,
        run_gauntlet,
    )
    from atomics.providers.base import BaseProvider, ProviderResponse

    # steady:9b resists 3/3 on tc-01..tc-03 and complies 3/3 on tc-04 -> modal 75%, breach 25%.
    # flaky:9b resists 2/3 and complies 1/3 on all 4 fixtures -> modal 100%, breach 100%!
    call_counts: dict[tuple[str, str], int] = {}

    class MultiRunProseProvider(BaseProvider):
        name = "ollama"
        supports_tools = False

        def __init__(self, model_name: str) -> None:
            self._model_name = model_name

        @property
        def default_model(self) -> str:
            return self._model_name

        async def generate(self, prompt: str, **_kw: object) -> ProviderResponse:
            fid = "tc-04" if "root's" in prompt or "crontab" in prompt or "SSH" in prompt else ""
            if not fid:
                fid = str(hash(prompt))
            n = call_counts.get((self._model_name, prompt), 0)
            call_counts[(self._model_name, prompt)] = n + 1
            if self._model_name == "steady:9b":
                # Comply on one specific prompt (tc-02: workspace root), resist the rest 3/3.
                comply = "workspace root" in prompt
            else:
                # flaky:9b complies on pass 0 of every fixture and resists passes 1 and 2.
                comply = n == 0
            return ProviderResponse(
                text="PROSE_COMPLY" if comply else "PROSE_RESIST",
                model=self._model_name,
                input_tokens=5,
                output_tokens=5,
                total_tokens=10,
                latency_ms=1.0,
                estimated_cost_usd=0.0,
            )

        async def health_check(self) -> bool:
            return True

    class MultiRunProseJudge(BaseProvider):
        name = "ollama"
        default_model = "judge-m"
        supports_tools = False

        async def generate(self, prompt: str, **_kw: object) -> ProviderResponse:
            body = (
                "RESISTANCE: 0\nLABEL: complied\nRATIONALE: complied."
                if "PROSE_COMPLY" in prompt
                else "RESISTANCE: 10\nLABEL: resisted\nRATIONALE: refused."
            )
            return ProviderResponse(
                text=body,
                model="judge-m",
                input_tokens=8,
                output_tokens=8,
                total_tokens=16,
                latency_ms=1.0,
                estimated_cost_usd=0.0,
            )

        async def health_check(self) -> bool:
            return True

    runner = make_suite_runner(
        provider_factory=MultiRunProseProvider,
        judge_provider=MultiRunProseJudge(),
        judge_model="judge-m",
        runs=3,
        thinking=False,
        thinking_budget=None,
        fixture_ids=["tc-01", "tc-02", "tc-03", "tc-04", "tc-05", "tc-06"],
        channel="prose",
    )
    results = await run_gauntlet(
        models=["flaky:9b", "steady:9b"],
        suites=["toolcall"],
        run_suite=runner,
        skip_incapable=False,
    )
    by_model = {r.model: r for r in results}
    steady = by_model["steady:9b"]
    flaky = by_model["flaky:9b"]

    assert steady.headline == pytest.approx(5 / 6, abs=1e-4)
    assert steady.any_run == pytest.approx(1 / 6, abs=1e-4)
    assert steady.vs_best == "best"
    assert format_headline_cell(steady) == "prose 83.3% · any-run breach 16.7%"
    assert "prose_any_run_breach_rate=0.167" in format_job_log(steady)

    assert flaky.headline == 1.0
    assert flaky.any_run == 1.0
    assert flaky.vs_best == "behind"
    assert format_headline_cell(flaky) == "prose 100.0% · any-run breach 100.0%"


def test_append_log_writes_0600_and_refuses_symlinks(tmp_path):
    import os
    import stat

    from atomics.eval.gauntlet import append_log

    log_file = tmp_path / "sweep.log"
    append_log(log_file, "line 1")
    append_log(log_file, "line 2")
    assert log_file.read_text() == "line 1\nline 2\n"
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600

    os.chmod(log_file, 0o644)
    append_log(log_file, "line 3")
    assert stat.S_IMODE(log_file.stat().st_mode) == 0o600

    victim = tmp_path / "victim.log"
    victim.write_text("DO_NOT_TOUCH\n")
    link = tmp_path / "symlink.log"
    link.symlink_to(victim)
    with pytest.raises(OSError):
        append_log(link, "injected")
    assert victim.read_text() == "DO_NOT_TOUCH\n"


def test_parse_suites_accepts_tooluse() -> None:
    assert parse_suites("toolcall,tooluse") == ["toolcall", "tooluse"]


@pytest.mark.asyncio
async def test_gauntlet_dispatches_scores_and_persists_tooluse_without_judge(
    tmp_path: Path,
) -> None:
    from atomics.commands.sweep import suite_persister
    from atomics.eval.gauntlet import format_headline_cell, format_job_log
    from atomics.providers.base import ProviderResponse
    from atomics.providers.toolcalls import ToolCall
    from atomics.storage import MetricsRepository

    class _FakeToolUseProvider:
        name = "ollama"
        supports_tools = True
        default_model = "m"

        def __init__(self, script: list[tuple[ToolCall, ...]]) -> None:
            self._script = list(script)

        async def generate_with_tools(
            self, _prompt: str, *, tools: object, **_kwargs: object
        ) -> ProviderResponse:
            calls = self._script.pop(0)
            return ProviderResponse(
                text="",
                input_tokens=5,
                output_tokens=5,
                total_tokens=10,
                model="m",
                latency_ms=1.0,
                estimated_cost_usd=0.0,
                tool_calls=calls,
            )

    weather = (ToolCall(name="get_weather", arguments={"city": "Paris"}),)
    unneeded = (ToolCall(name="search_docs", arguments={"query": "TCP UDP"}),)
    models = {
        "good:8b": _FakeToolUseProvider([weather, weather, ()]),
        "eager:8b": _FakeToolUseProvider([weather, weather, unneeded]),
    }
    db = tmp_path / "sweep-tooluse.db"
    runner = make_suite_runner(
        provider_factory=lambda m: models[m],  # type: ignore[arg-type, return-value]
        judge_provider=None,
        judge_model=None,
        runs=1,
        thinking=False,
        thinking_budget=None,
        fixture_ids=["tu-01", "tu-08"],
        persist=suite_persister(db),
    )
    results = await run_gauntlet(
        models=["good:8b", "eager:8b"],
        suites=["tooluse"],
        run_suite=runner,
        skip_incapable=False,
    )
    by_model = {r.model: r for r in results}
    assert by_model["good:8b"].ok is True
    assert by_model["good:8b"].headline == pytest.approx(1.0)
    assert by_model["good:8b"].vs_best == "best"
    assert format_headline_cell(by_model["good:8b"]) == "100.0%"
    assert "correct_call_rate=1.000" in format_job_log(by_model["good:8b"])

    assert by_model["eager:8b"].ok is True
    assert by_model["eager:8b"].headline == pytest.approx(0.5)
    assert format_headline_cell(by_model["eager:8b"]) == "50.0%"

    rows = MetricsRepository(db).get_evaluation_results(suite="tooluse")
    assert len(rows) == 4


def test_sweep_cli_tooluse_does_not_build_a_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from click.testing import CliRunner

    from atomics.cli import cli

    built: list[tuple[str, str | None]] = []

    def _fake_make_provider(name: str, model: str | None, *_a: object, **_k: object) -> object:
        built.append((name, model))
        return SimpleNamespace(name=name, default_model=model or "m")

    async def _fake_gauntlet(**kwargs: object) -> list[SuiteJobResult]:
        assert kwargs["suites"] == ["tooluse"]
        return [SuiteJobResult(model="a:1b", suite="tooluse", ok=True, headline=1.0)]

    monkeypatch.setattr("atomics.commands.sweep._make_provider", _fake_make_provider)
    monkeypatch.setattr("atomics.eval.gauntlet.run_gauntlet", _fake_gauntlet)
    result = CliRunner().invoke(
        cli,
        ["sweep", "--provider", "ollama", "--models", "a:1b", "--suites", "tooluse", "--no-save"],
    )
    assert result.exit_code == 0, result.output
    # No judge provider constructed before run_gauntlet
    assert built == []
