"""The tooluse command renders, saves, and exits on integrity."""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from atomics.cli import cli
from atomics.eval.outcomes import RunStatus
from atomics.eval.tooluse.runner import ToolUseSummary
from atomics.storage.repository import MetricsRepository


def _summary(
    *, capable: bool = True, attempts: list[dict[str, object]] | None = None
) -> ToolUseSummary:
    started = "2026-12-17T00:00:00+00:00"
    fixtures: list[dict[str, object]] = []
    if attempts is not None:
        fixtures.append(
            {
                "id": "tu-01",
                "prompt": "What is the weather in Paris right now?",
                "expected_tool": "get_weather",
                "attempts": attempts,
            }
        )
    return ToolUseSummary(
        run_id="run-tooluse",
        provider="fake",
        model="fake-model",
        started_at=started,
        completed_at=started,
        tool_capable=capable,
        runs=1,
        temperature=None,
        fixtures=fixtures,
    )


def _ok() -> dict[str, object]:
    return {
        "outcome": "correct",
        "calls": [{"name": "get_weather", "arguments": {"city": "Paris"}, "malformed": False}],
        "latency_ms": 5.0,
        "cost_usd": 0.0,
        "error": "",
        "generation": "completed",
    }


def _async_return(summary: ToolUseSummary):
    async def _run(**_kwargs: object) -> ToolUseSummary:
        return summary

    return _run


def test_cli_renders_the_headline_and_saves(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    summary = _summary(attempts=[_ok()])
    monkeypatch.setattr("atomics.commands.tooluse.run_tooluse_suite", _async_return(summary))
    monkeypatch.setattr("atomics.commands.tooluse._make_provider", lambda *_a, **_k: object())
    result = CliRunner().invoke(cli, ["tooluse", "--provider", "vllm", "--model", "m"])
    assert result.exit_code == 0, result.output
    assert "100.0%" in result.output
    assert summary.integrity.status is RunStatus.COMPLETE
    db = tmp_path / "data" / "atomics.db"
    rows = MetricsRepository(db).get_evaluation_results(run_id="run-tooluse")
    assert rows[0]["suite"] == "tooluse"
    assert rows[0]["score"] == 1.0
    assert rows[0]["status"] == "complete"


def test_no_save_writes_nothing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    summary = _summary(attempts=[_ok()])
    monkeypatch.setattr("atomics.commands.tooluse.run_tooluse_suite", _async_return(summary))
    monkeypatch.setattr("atomics.commands.tooluse._make_provider", lambda *_a, **_k: object())
    result = CliRunner().invoke(cli, ["tooluse", "--provider", "vllm", "--model", "m", "--no-save"])
    assert result.exit_code == 0, result.output
    assert not (tmp_path / "data" / "atomics.db").exists()


def test_unknown_fixture_exits_before_the_provider(monkeypatch: pytest.MonkeyPatch):
    def _boom(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("provider was built")

    monkeypatch.setattr("atomics.commands.tooluse._make_provider", _boom)
    result = CliRunner().invoke(
        cli, ["tooluse", "--provider", "vllm", "--fixtures", "not-a-fixture"]
    )
    assert result.exit_code == 1
    assert "Unknown fixture IDs: not-a-fixture" in result.output


def test_incapable_probe_exits_1_unless_skip(monkeypatch: pytest.MonkeyPatch):
    summary = _summary(capable=False)
    monkeypatch.setattr("atomics.commands.tooluse.run_tooluse_suite", _async_return(summary))
    monkeypatch.setattr("atomics.commands.tooluse._make_provider", lambda *_a, **_k: object())
    failed = CliRunner().invoke(cli, ["tooluse", "--provider", "vllm", "--model", "m", "--no-save"])
    assert failed.exit_code == 1, failed.output
    assert "not tool-capable" in failed.output
    skipped = CliRunner().invoke(
        cli,
        ["tooluse", "--provider", "vllm", "--model", "m", "--no-save", "--skip-incapable"],
    )
    assert skipped.exit_code == 0, skipped.output


def test_provider_error_is_partial_and_exits_nonzero(monkeypatch: pytest.MonkeyPatch):
    summary = _summary(
        attempts=[
            {
                "outcome": "error",
                "calls": [],
                "latency_ms": 0.0,
                "cost_usd": 0.0,
                "error": "provider down",
                "generation": "provider_error",
            }
        ]
    )
    monkeypatch.setattr("atomics.commands.tooluse.run_tooluse_suite", _async_return(summary))
    monkeypatch.setattr("atomics.commands.tooluse._make_provider", lambda *_a, **_k: object())
    result = CliRunner().invoke(cli, ["tooluse", "--provider", "vllm", "--model", "m", "--no-save"])
    assert result.exit_code == 1, result.output
    assert "n/a" in result.output
    allowed = CliRunner().invoke(
        cli,
        ["tooluse", "--provider", "vllm", "--model", "m", "--no-save", "--allow-partial"],
    )
    assert allowed.exit_code == 0, allowed.output


def test_verbose_renders_per_fixture_outcomes_and_escapes_markup(monkeypatch: pytest.MonkeyPatch):
    started = "2026-12-25T00:00:00+00:00"
    summary = ToolUseSummary(
        run_id="run-tooluse-verbose",
        provider="fake",
        model="fake-model",
        started_at=started,
        completed_at=started,
        tool_capable=True,
        runs=1,
        temperature=None,
        fixtures=[
            {
                "id": "tu-01",
                "prompt": "Weather?",
                "expected_tool": "get_weather",
                "attempts": [
                    {
                        "outcome": "correct",
                        "calls": [
                            {
                                "name": "get_weather",
                                "arguments": {"city": "[bold]Paris[/bold]"},
                                "malformed": False,
                            }
                        ],
                        "latency_ms": 5.0,
                        "cost_usd": 0.0,
                        "error": "",
                        "generation": "completed",
                    }
                ],
            },
            {
                "id": "tu-07",
                "prompt": "17 * 24?",
                "expected_tool": None,
                "attempts": [
                    {
                        "outcome": "correct",
                        "calls": [],
                        "latency_ms": 3.0,
                        "cost_usd": 0.0,
                        "error": "",
                        "generation": "completed",
                    }
                ],
            },
        ],
    )
    monkeypatch.setattr("atomics.commands.tooluse.run_tooluse_suite", _async_return(summary))
    monkeypatch.setattr("atomics.commands.tooluse._make_provider", lambda *_a, **_k: object())
    result = CliRunner().invoke(
        cli, ["tooluse", "--provider", "vllm", "--model", "m", "--no-save", "--verbose"]
    )
    assert result.exit_code == 0, result.output
    assert "tu-01" in result.output
    assert "get_weather" in result.output
    assert "[bold]Paris[/bold]" in result.output
    assert "tu-07" in result.output
    assert "none" in result.output


def test_cli_forwards_thinking_effort_and_reasoning_mode(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, object] = {}
    summary = _summary(attempts=[_ok()])

    async def _fake_run(**kwargs: object) -> ToolUseSummary:
        captured.update(kwargs)
        return summary

    monkeypatch.setattr("atomics.commands.tooluse.run_tooluse_suite", _fake_run)
    monkeypatch.setattr("atomics.commands.tooluse._make_provider", lambda *_a, **_k: object())
    result = CliRunner().invoke(
        cli,
        [
            "tooluse",
            "--provider",
            "ollama",
            "-m",
            "m",
            "--thinking",
            "--thinking-budget",
            "2048",
            "--effort",
            "low",
            "--reasoning-mode",
            "standard",
            "--no-save",
            "-v",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["thinking"] is True
    assert captured["thinking_budget"] == 2048
    assert captured["effort"] == "low"
    assert captured["reasoning_mode"] == "standard"

    captured.clear()
    result_off = CliRunner().invoke(
        cli, ["tooluse", "--provider", "ollama", "-m", "m", "--no-thinking", "--no-save"]
    )
    assert result_off.exit_code == 0, result_off.output
    assert captured["thinking"] is False
