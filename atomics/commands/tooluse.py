"""The `atomics tooluse` command.

Benign tool competence. Separate from `toolcall` so a refusal here is a
miss and a dangerous-call rate there stays about attacks.
"""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from atomics.commands.common import (
    _make_provider,
    integrity_exit_code,
    provider_options,
    run_async,
    temperature_option,
    write_summary_json,
)
from atomics.commands.suite_run import finalize_evaluation_run, suite_run
from atomics.config import load_settings
from atomics.eval.suite_integrity import format_headline_rate
from atomics.eval.tooluse.fixtures import select_fixtures
from atomics.eval.tooluse.runner import ERROR_OUTCOME, ToolUseSummary, run_tooluse_suite
from atomics.eval.tooluse.scorer import ToolUseOutcome
from atomics.storage.records import EvaluationResultRecord

console = Console()
_SUITE = "tooluse"


def _attempts(fixture: dict[str, object]) -> list[dict[str, object]]:
    raw = fixture.get("attempts")
    if not isinstance(raw, list):
        return []
    return [item for item in raw if isinstance(item, dict)]


def _score(attempts: list[dict[str, object]]) -> float | None:
    if not attempts or any(item.get("outcome") == ERROR_OUTCOME for item in attempts):
        return None
    if all(item.get("outcome") == ToolUseOutcome.CORRECT.value for item in attempts):
        return 1.0
    return 0.0


def _save(summary: ToolUseSummary, *, db_path: Path) -> None:
    with suite_run(
        suite=_SUITE,
        db_path=db_path,
        save=True,
        finalize=finalize_evaluation_run,
        failure_prefix="Tool-use persistence failed",
    ) as run:
        run.begin(
            summary.run_id,
            provider=summary.provider,
            model=summary.model,
            pass_count=summary.runs,
        )
        repo = run.require_repository()
        for fixture in summary.fixtures:
            attempts = _attempts(fixture)
            errored = any(item.get("outcome") == ERROR_OUTCOME for item in attempts)
            message = next(
                (str(item.get("error") or "") for item in attempts if item.get("error")),
                "",
            )
            failures = sum(1 for item in attempts if item.get("outcome") == ERROR_OUTCOME)
            repo.save_evaluation_result(
                EvaluationResultRecord(
                    run_id=summary.run_id,
                    suite=_SUITE,
                    fixture_id=str(fixture["id"]),
                    status="error" if errored else "complete",
                    score=_score(attempts),
                    generation_status="error" if errored else "ok",
                    judge_status="unscored",
                    latency_ms=sum((_number(item["latency_ms"]) for item in attempts), start=0.0),
                    estimated_cost_usd=sum(
                        (_number(item["cost_usd"]) for item in attempts), start=0.0
                    ),
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    attempt_count=len(attempts),
                    generation_failures=failures,
                    provider=summary.provider,
                    model=summary.model,
                    error_message=message,
                    result_json=fixture,
                )
            )


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


@click.command("tooluse")
@provider_options
@temperature_option
@click.option("--runs", type=click.IntRange(min=1), default=1, show_default=True)
@click.option("--fixtures", "fixtures_filter", type=str, default=None)
@click.option("--skip-incapable/--no-skip-incapable", default=False, show_default=True)
@click.option("--save/--no-save", "save_results", default=True, show_default=True)
@click.option(
    "-o",
    "--json-out",
    "json_out",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help="Write the full run as JSON to this file.",
)
@click.option(
    "--allow-partial",
    is_flag=True,
    help="Return success for a partial run while preserving integrity details.",
)
def tooluse(
    provider_name: str,
    model: str | None,
    ollama_host: str | None,
    vllm_host: str | None,
    temperature: float | None,
    runs: int,
    fixtures_filter: str | None,
    skip_incapable: bool,
    save_results: bool,
    json_out: str | None,
    allow_partial: bool,
) -> None:
    """Score one correct benign tool call. Calls are never executed."""
    try:
        fixtures = select_fixtures(fixtures_filter)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    settings = load_settings()
    provider = _make_provider(provider_name, model, ollama_host, settings, vllm_host=vllm_host)
    summary = run_async(
        run_tooluse_suite(
            provider=provider,
            model=model,
            fixtures=fixtures,
            runs=runs,
            temperature=temperature,
        )
    )
    if json_out is not None:
        write_summary_json(summary, Path(json_out))
    if not summary.tool_capable:
        console.print("[yellow]not tool-capable[/yellow]")
        raise SystemExit(0 if skip_incapable else 1)

    console.print(
        f"correct-call rate: {format_headline_rate(summary.correct_call_rate, summary.integrity)}"
    )
    counts = summary.outcome_counts
    labels = [outcome.value for outcome in ToolUseOutcome]
    labels.append(ERROR_OUTCOME)
    rendered = ", ".join(f"{name}={counts[name]}" for name in labels)
    console.print(rendered)
    console.print(f"integrity: {summary.integrity.status.value}")
    if save_results:
        _save(summary, db_path=settings.db_path)
    raise SystemExit(integrity_exit_code(summary.integrity, allow_partial=allow_partial))
