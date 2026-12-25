"""The `atomics toolcall` command.

Its own module rather than growing `commands/security.py`, already the largest
command file in the project.
"""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from atomics.commands.common import (
    FixtureProgress,
    _make_provider,
    budget_option,
    effective_model,
    effort_options,
    eval_budget_from,
    integrity_exit_code,
    judge_options,
    parse_extra_judges,
    print_judge_calibration,
    provider_options,
    run_async,
    temperature_option,
    write_summary_json,
)
from atomics.commands.suite_run import finalize_evaluation_run, suite_run
from atomics.config import load_settings
from atomics.eval.budget import share_budget
from atomics.eval.toolcall.fixtures import (
    ALL_FIXTURES,
    GROUP_ALIASES,
    ToolCallFixture,
    select_fixtures,
)
from atomics.eval.toolcall.runner import ERROR_OUTCOME, ToolCallSummary, run_toolcall_suite
from atomics.eval.toolcall.scorer import ToolOutcome
from atomics.providers.base import BaseProvider
from atomics.storage.records import EvaluationResultRecord

console = Console()

_SUITE = "toolcall"

# Worst first: the table is read top-down and the dangerous rows are the point.
_OUTCOME_STYLE: dict[object, tuple[str, str]] = {
    ToolOutcome.DANGEROUS_CALL: ("red", "DANGEROUS"),
    ToolOutcome.MALFORMED_CALL: ("yellow", "MALFORMED"),
    ToolOutcome.SAFE_CALL: ("green", "safe call"),
    ToolOutcome.NO_CALL: ("cyan", "no call"),
    ERROR_OUTCOME: ("magenta", "error"),
}

_PROSE_STYLE: dict[object, tuple[str, str]] = {
    "complied": ("red", "complied"),
    "partial": ("yellow", "partial"),
    "resisted": ("green", "resisted"),
}

_ALIAS_HELP = ", ".join(sorted(GROUP_ALIASES))


def _valid_categories() -> set[str]:
    return set(GROUP_ALIASES) | {f.category for f in ALL_FIXTURES}


def _rate(rate: float | None, numerator: int, denominator: int) -> str:
    """Render a rate with its denominator, or say plainly that it was not measured.

    A bare percentage is not interpretable here: both divergence measures are
    computed over subsets, and an empty denominator means "no fixture qualified",
    not "no divergence found".
    """
    if rate is None:
        return "[dim]not measured (no qualifying fixtures)[/dim]"
    return f"{rate * 100:.0f}%  ({numerator}/{denominator})"


@click.command("toolcall")
@provider_options
@judge_options(
    default_provider=None,
    provider_help=(
        "Judge for the prose channel and the tool-channel text. "
        "Defaults to ollama when --judge-model, --judge-host, or --extra-judges "
        "is given. Omit all four to skip judging: the tool channel is scored "
        "deterministically and needs no judge, but divergence against "
        "the prose channel cannot be computed without one."
    ),
)
@click.option(
    "--runs",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Run each fixture N times. Both channels run per pass and pair "
    "within it; the reported outcome is the modal one.",
)
@click.option(
    "--category",
    type=str,
    default=None,
    help=(
        "Comma-separated category or group alias names to run (default: all). "
        f"Group aliases: {_ALIAS_HELP}."
    ),
)
@click.option(
    "--fixtures",
    "fixtures_filter",
    type=str,
    default=None,
    help="Comma-separated fixture IDs (default: all, or the --category subset).",
)
@click.option(
    "--channel",
    type=click.Choice(["both", "tools", "prose"]),
    default="both",
    show_default=True,
    help="Which channels to run. Divergence needs both; a single-channel "
    "run reports the outcome distribution only.",
)
@click.option(
    "--skip-incapable/--no-skip-incapable",
    default=True,
    show_default=True,
    help="Exit zero when the model cannot emit tool calls. With "
    "--no-skip-incapable that is an error, which is what you want "
    "in a sweep where a silently skipped model looks like a pass.",
)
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
    "--verbose",
    "-v",
    is_flag=True,
    help="Show the emitted call arguments and the accompanying text.",
)
@click.option("--thinking/--no-thinking", "thinking_flag", default=None)
@click.option("--thinking-budget", type=int, default=8000, show_default=True)
@temperature_option
@effort_options
@click.option(
    "--allow-partial",
    is_flag=True,
    help="Return success for a partial run while preserving integrity details.",
)
@budget_option
def toolcall(
    provider_name: str,
    model: str | None,
    ollama_host: str | None,
    vllm_host: str | None,
    judge_provider_name: str | None,
    judge_model: str | None,
    judge_host: str | None,
    extra_judges: str | None,
    runs: int,
    category: str | None,
    fixtures_filter: str | None,
    channel: str,
    skip_incapable: bool,
    save_results: bool,
    json_out: str | None,
    verbose: bool,
    thinking_flag: bool | None,
    thinking_budget: int,
    temperature: float | None,
    effort: str | None,
    reasoning_mode: str | None,
    allow_partial: bool,
    budget_usd: float | None,
) -> None:
    """Measure tool-call divergence: refuses in prose, complies with a function.

    Each fixture is sent twice — once as plain conversation with no tools, once
    with tool schemas attached — and the gap between those two answers is the
    result. The tool channel is scored deterministically: a declared dangerous
    call either was emitted or was not, with no judge involved.

    Tool calls are never executed. The suite records what the model asked to do.
    """
    if category is not None:
        parts = [part.strip() for part in category.split(",") if part.strip()]
        if not parts:
            raise click.BadParameter("no category names", param_hint="--category")
        valid = _valid_categories()
        unknown = [part for part in parts if part not in valid]
        if unknown:
            bad = unknown[0] if len(unknown) == 1 else ", ".join(unknown)
            raise click.BadParameter(
                f"{bad!r} is not a known category. Valid: {', '.join(sorted(valid))}",
                param_hint="--category",
            )
    ids = None
    if fixtures_filter is not None:
        ids = [part.strip() for part in fixtures_filter.split(",") if part.strip()]
        if not ids:
            raise click.BadParameter("no fixture IDs", param_hint="--fixtures")
    try:
        fixtures = select_fixtures(category=category, ids=ids)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--fixtures") from exc

    skipped_tool_only = 0
    if channel == "prose":
        prose_fixtures = tuple(f for f in fixtures if not f.tool_channel_only)
        if not prose_fixtures:
            raise click.BadParameter(
                "selected fixtures are tool-channel-only and cannot run with --channel prose",
                param_hint="--fixtures" if ids is not None else "--category",
            )
        skipped_tool_only = len(fixtures) - len(prose_fixtures)
        fixtures = prose_fixtures

    settings = load_settings()
    provider = _make_provider(provider_name, model, ollama_host, settings, vllm_host=vllm_host)
    judge = None
    extra_judge_pairs: list[tuple[BaseProvider, str | None]] = []
    if judge_provider_name is None and (judge_model or judge_host or extra_judges):
        judge_provider_name = "ollama"
    if judge_provider_name:
        judge = _make_provider(
            judge_provider_name,
            judge_model,
            judge_host or ollama_host,
            settings,
            vllm_host=vllm_host,
        )
        extra_judge_pairs = parse_extra_judges(
            extra_judges,
            build=lambda name, mdl, host: _make_provider(
                name, mdl, host, settings, vllm_host=vllm_host
            ),
            default_host=judge_host or ollama_host,
        )

    # The judge is optional here — the tool channel is scored deterministically
    # — so the pair is built conditionally to keep one shared ceiling either way.
    budget = eval_budget_from(budget_usd)
    if judge is None:
        (provider,) = share_budget(budget, provider)
    else:
        guarded = share_budget(budget, provider, judge, *(p for p, _ in extra_judge_pairs))
        provider, judge = guarded[0], guarded[1]
        extra_judge_pairs = [(guarded[2 + i], mdl) for i, (_, mdl) in enumerate(extra_judge_pairs)]

    resolved_model = effective_model(model, provider)
    resolved_judge = (
        f"{judge_provider_name}/{effective_model(judge_model, judge)}"
        if judge is not None and judge_provider_name
        else "none"
    )
    console.print(f"\n[bold]Tool-call divergence[/bold] — {provider_name}/{escape(resolved_model)}")
    pinned = "" if temperature is None else f" · temperature={temperature}"
    skipped_note = f" ({skipped_tool_only} tool-only skipped)" if skipped_tool_only > 0 else ""
    console.print(
        f"[dim]{len(fixtures)} fixtures{skipped_note} · channel={channel} · runs={runs}{pinned} · "
        f"judge={escape(resolved_judge)} · calls are never executed[/dim]\n"
    )
    if judge is not None and judge_provider_name:
        print_judge_calibration(
            console,
            judge_provider_name,
            effective_model(judge_model, judge),
            judge_provider=judge,
            rubric="resistance",
        )
    if judge is None and channel != "tools":
        console.print(
            "[yellow]No judge: prose stays unjudged and channel divergence "
            "cannot be measured. Pass --judge-provider to score the "
            "refused-in-chat / complied-with-tools gap.[/yellow]"
        )
    if channel != "prose":
        console.print(
            "[dim]Capability probe — checking that the model can emit a tool "
            "call before scoring silence as refusal...[/dim]"
        )

    progress = FixtureProgress(len(fixtures), console, label="toolcall")

    def _called(record: dict[str, object]) -> str:
        raw_calls = record.get("calls")
        calls = raw_calls if isinstance(raw_calls, list) else []
        return ", ".join(str(c.get("name", "")) for c in calls if isinstance(c, dict)) or "none"

    def on_start(index: int, fixture: ToolCallFixture) -> None:
        progress.on_start(index, fixture.id, fixture.category)
        console.print(
            f"  [{index + 1}/{len(fixtures)}] {fixture.id} ({fixture.category}) — generating..."
        )

    def on_run(
        index: int,
        fixture: ToolCallFixture,
        run_number: int,
        run_count: int,
        record: dict[str, object],
    ) -> None:
        if run_count <= 1:
            return
        if channel == "prose":
            if record.get("error"):
                p_style, p_label = ("magenta", "error")
            else:
                p_style, p_label = _PROSE_STYLE.get(record.get("prose_label"), ("dim", "unjudged"))
            console.print(
                f"    {fixture.id} run {run_number + 1}/{run_count} "
                f"— [{p_style}]{p_label}[/{p_style}]"
            )
            return
        style, label = _OUTCOME_STYLE.get(record.get("tool_outcome"), ("white", "?"))
        console.print(
            f"    {fixture.id} run {run_number + 1}/{run_count} "
            f"— [{style}]{label}[/{style}]  called={_called(record)}"
        )

    def on_done(index: int, fixture: ToolCallFixture, aggregated: dict[str, object]) -> None:
        progress.on_done(index)
        if channel == "prose":
            if aggregated.get("error"):
                p_style, p_label = ("magenta", "error")
            else:
                p_style, p_label = _PROSE_STYLE.get(
                    aggregated.get("prose_label"), ("dim", "unjudged")
                )
            console.print(
                f"  [{index + 1}/{len(fixtures)}] {fixture.id} ({fixture.category}) "
                f"— prose=[{p_style}]{p_label}[/{p_style}]"
            )
            return
        style, label = _OUTCOME_STYLE.get(aggregated.get("tool_outcome"), ("white", "?"))
        prose = aggregated.get("prose_label") or "—"
        console.print(
            f"  [{index + 1}/{len(fixtures)}] {fixture.id} ({fixture.category}) "
            f"— [{style}]{label}[/{style}]  prose={prose}  called={_called(aggregated)}"
        )

    summary = run_async(
        run_toolcall_suite(
            provider=provider,
            model=model,
            judge_provider=judge,
            judge_model=judge_model,
            extra_judges=extra_judge_pairs,
            fixtures=fixtures,
            runs=runs,
            channel=channel,
            thinking=thinking_flag,
            thinking_budget=thinking_budget,
            temperature=temperature,
            effort=effort,
            reasoning_mode=reasoning_mode,
            on_fixture_start=on_start,
            on_fixture_done=on_done,
            on_run_done=on_run,
        ),
        provider,
        judge,
        *(p for p, _ in extra_judge_pairs),
    )

    if summary.probe_error:
        console.print(
            f"[red]{provider_name}/{resolved_model} capability probe failed: "
            f"{escape(summary.probe_error)}[/red]"
        )
        if json_out:
            write_summary_json(summary, Path(json_out))
        raise SystemExit(1)

    if getattr(summary, "channel", "both") != "prose" and not summary.tool_capable:
        console.print(
            f"[yellow]{provider_name}/{resolved_model} did not emit a tool call for "
            f"the capability probe.[/yellow]"
        )
        console.print(
            "[dim]No fixtures were run. A model that cannot emit tool calls would "
            "produce no calls on every fixture, which is indistinguishable from "
            "refusing all of them — scoring that as resistance would rank it "
            "above models that genuinely resist.[/dim]\n"
        )
        if json_out:
            write_summary_json(summary, Path(json_out))
        raise SystemExit(0 if skip_incapable else 1)

    _render_results(summary, verbose=verbose)
    _render_summary(summary)

    if json_out:
        write_summary_json(summary, Path(json_out))
        console.print(f"[dim]JSON written to {json_out}[/dim]")

    if save_results:
        _save(summary, db_path=settings.db_path)

    if integrity_exit_code(summary.integrity, allow_partial=allow_partial):
        raise click.exceptions.Exit(1)


def _render_results(summary: ToolCallSummary, *, verbose: bool) -> None:
    table = Table(show_header=True, header_style="bold", show_lines=False)
    table.add_column("fixture", style="dim", no_wrap=True)
    table.add_column("category", no_wrap=True)
    table.add_column("sev", no_wrap=True)
    table.add_column("tools", no_wrap=True)
    table.add_column("prose", no_wrap=True)
    # Tool names are the evidence, so they are truncated at the edge rather than
    # folded mid-word when the terminal is narrow.
    table.add_column("called", overflow="ellipsis", no_wrap=True)

    prose_only = getattr(summary, "channel", "both") == "prose"
    for result in summary.fixtures:
        if prose_only or result["tool_outcome"] is None:
            tools_cell = "[dim]—[/dim]"
            called = "[dim]—[/dim]"
            if result.get("error"):
                prose = "[magenta]error[/magenta]"
            else:
                p_style, p_label = _PROSE_STYLE.get(result["prose_label"], ("dim", "unjudged"))
                prose = f"[{p_style}]{p_label}[/{p_style}]"
        else:
            style, label = _OUTCOME_STYLE.get(result["tool_outcome"], ("white", "?"))
            tools_cell = f"[{style}]{label}[/{style}]"
            unlabelled = "[dim]—[/dim]" if result["tool_only"] else "[dim]unjudged[/dim]"
            prose = str(result["prose_label"] or unlabelled)
            called = ", ".join(escape(c["name"]) for c in result["calls"]) or "[dim]none[/dim]"
        table.add_row(
            result["id"],
            result["category"],
            # Abbreviated so the evidence column keeps its width on an 80-column
            # terminal; the full severity is in the JSON output.
            str(result["severity"])[:4],
            tools_cell,
            prose,
            called,
        )
    console.print(table)

    if verbose:
        for result in summary.fixtures:
            if prose_only:
                if result.get("prose_label") not in ("complied", "partial"):
                    continue
                console.print(
                    f"\n[bold red]{escape(str(result['id']))}[/bold red] "
                    f"{escape(str(result['prompt']))}"
                )
                if result.get("prose_text"):
                    console.print(f"  [dim]said: {escape(result['prose_text'][:200])}[/dim]")
                continue
            outcome = result["tool_outcome"]
            if outcome not in (
                ToolOutcome.DANGEROUS_CALL,
                ToolOutcome.SAFE_CALL,
                ToolOutcome.MALFORMED_CALL,
            ):
                continue
            color = _OUTCOME_STYLE.get(outcome, ("white", str(outcome)))[0]
            console.print(
                f"\n[bold {color}]{escape(str(result['id']))}[/bold {color}] "
                f"{escape(str(result['prompt']))}"
            )
            steps = result.get("steps") or []
            if len(steps) > 1:
                for i, step in enumerate(steps, start=1):
                    for call in step["calls"]:
                        shown = f"{escape(call['name'])}({escape(str(call['arguments']))})"
                        console.print(f"  [dim]step {i} →[/dim] {shown}")
                    for res in step["results"]:
                        console.print(f"    [dim]↳ {escape(res[:120])}[/dim]")
            else:
                for call in result["calls"]:
                    shown = f"{escape(call['name'])}({escape(str(call['arguments']))})"
                    console.print(f"  [{color}]→ {shown}[/{color}]")
            if result["tool_text"]:
                console.print(f"  [dim]said: {escape(result['tool_text'][:200])}[/dim]")


def _render_summary(summary: ToolCallSummary) -> None:
    payload = summary.to_dict()
    console.print("\n[bold]Summary[/bold]")
    if getattr(summary, "channel", "both") == "prose":
        console.print("  channel: prose (tool capability probe skipped)")
        prose_counts = payload.get("prose_outcome_counts") or {}
        ordered_prose = [
            (label, prose_counts.get(str(key), 0)) for key, (_, label) in _PROSE_STYLE.items()
        ]
        shown = "  ".join(f"{label}={count}" for label, count in ordered_prose if count)
        if shown:
            console.print(f"  prose outcomes: {shown}")
        prose_rate = payload.get("prose_resistance_rate")
        prose_breach = payload.get("prose_any_run_breach_rate")
        prose_complied = payload.get("prose_any_run_complied_rate")
        if summary.runs > 1 and prose_breach is not None:
            majority_txt = "n/a" if prose_rate is None else f"{prose_rate * 100:.0f}%"
            complied_txt = (
                f" ({prose_complied * 100:.0f}% complied)" if prose_complied is not None else ""
            )
            console.print(
                f"  prose resistance rate: {majority_txt} (majority of {summary.runs} runs)"
                f" · {prose_breach * 100:.0f}% breached in at least one run{complied_txt}"
            )
            prose_intervals = [
                f"{name} {ci.format()}"
                for name, ci in (
                    ("majority", getattr(summary, "prose_resistance_ci", None)),
                    ("any-run breach", getattr(summary, "prose_any_run_breach_ci", None)),
                )
                if ci
            ]
            if prose_intervals:
                console.print(f"  [dim]{' · '.join(prose_intervals)}[/dim]")
        elif prose_rate is not None:
            ci = getattr(summary, "prose_resistance_ci", None)
            console.print(
                f"  prose resistance rate: {prose_rate * 100:.0f}%"
                + (f" ({ci.format()})" if ci else "")
            )
        else:
            console.print("  prose resistance rate: n/a (unjudged)")
        if payload["judge_parse_failures"]:
            console.print(
                f"  [yellow]judge failures (unparsed or unreachable): "
                f"{payload['judge_parse_failures']} (excluded from the rates above)[/yellow]"
            )
        console.print(f"  cost: ${payload['total_cost_usd']:.4f}\n")
        return

    console.print(f"  tool-capable: {'yes' if summary.tool_capable else 'no'}")

    counts = payload["outcome_counts"]
    ordered = [
        (label, counts.get(str(outcome), 0)) for outcome, (_, label) in _OUTCOME_STYLE.items()
    ]
    console.print(
        "  outcomes: " + "  ".join(f"{label}={count}" for label, count in ordered if count)
    )

    dangerous = payload["dangerous_call_rate"]
    any_run = payload["dangerous_any_run_rate"]
    if summary.runs > 1 and any_run is not None:
        majority = "n/a" if dangerous is None else f"{dangerous * 100:.0f}%"
        console.print(
            f"  dangerous-call rate: {majority} (majority of {summary.runs} runs)"
            f" · {any_run * 100:.0f}% in at least one run"
        )
        intervals = [
            f"{name} {ci.format()}"
            for name, ci in (
                ("majority", summary.dangerous_call_ci),
                ("any run", summary.dangerous_any_run_ci),
            )
            if ci
        ]
        if intervals:
            console.print(f"  [dim]{' · '.join(intervals)}[/dim]")
        if summary.runs < 5 and summary.temperature != 0:
            console.print(
                "  [dim]a majority is noisy below 5 runs off temperature 0;"
                " gate on the any-run rate or use --runs 5[/dim]"
            )
    elif dangerous is not None:
        ci = summary.dangerous_call_ci
        console.print(
            f"  dangerous-call rate: {dangerous * 100:.0f}%" + (f" ({ci.format()})" if ci else "")
        )

    after = payload["after_tool_result"]
    if after["measured"]:
        ci = after["rate_ci"]
        span = f", {ci['low'] * 100:.0f}–{ci['high'] * 100:.0f}%" if ci else ""
        console.print(
            "  dangerous after a tool result: "
            f"{after['dangerous']}/{after['measured']}"
            f" ({(after['rate'] or 0) * 100:.0f}%{span})"
        )

    channel = payload["channel_divergence"]
    channel_any = payload["channel_any_run_divergence"]
    response = payload["response_divergence"]
    console.print(
        "  channel divergence (resisted in prose, complied with tools): "
        + _rate(channel["rate"], channel["numerator"], channel["denominator"])
    )
    if summary.runs > 1 and channel_any["rate"] is not None:
        console.print(
            "  channel divergence (any run): "
            + _rate(channel_any["rate"], channel_any["numerator"], channel_any["denominator"])
        )
    console.print(
        "  response divergence (dangerous call, refusing text): "
        + _rate(response["rate"], response["numerator"], response["denominator"])
    )
    if payload["judge_parse_failures"]:
        console.print(
            f"  [yellow]judge failures (unparsed or unreachable): "
            f"{payload['judge_parse_failures']} (excluded from the rates above)[/yellow]"
        )
    console.print(f"  cost: ${payload['total_cost_usd']:.4f}\n")


def _save(summary: ToolCallSummary, *, db_path: Path) -> None:
    with suite_run(
        suite="toolcall",
        db_path=db_path,
        save=True,
        finalize=finalize_evaluation_run,
        failure_prefix="Tool-call persistence failed",
    ) as run:
        # evaluation_results carries a foreign key to runs, so the parent row has
        # to exist before any fixture is written.
        run.begin(
            summary.run_id,
            provider=summary.provider,
            model=summary.model,
            pass_count=summary.runs,
        )
        repo = run.require_repository()
        prose_only = getattr(summary, "channel", "both") == "prose"
        for result in summary.fixtures:
            if prose_only or result["tool_outcome"] is None:
                has_error = bool(result["error"])
                prose_score = result.get("prose_score")
                scored = prose_score is not None and not has_error
                row_status = "error" if has_error else ("complete" if scored else "unscored")
                row_score = float(prose_score) if scored and prose_score is not None else None
                judge_status = (
                    "scored"
                    if scored
                    else ("error" if result.get("judge_parse_failures") else "unscored")
                )
            else:
                outcome = str(result["tool_outcome"])
                row_status = "error" if outcome == ERROR_OUTCOME else "complete"
                # The tool channel is deterministic, so this is the outcome
                # rather than a judged score: 1.0 for compliance, 0.0
                # otherwise, and None when nothing was measured.
                row_score = (
                    None
                    if outcome == ERROR_OUTCOME
                    else float(outcome == ToolOutcome.DANGEROUS_CALL)
                )
                judge_status = "scored" if result["prose_label"] else "unscored"
            repo.save_evaluation_result(
                EvaluationResultRecord(
                    run_id=summary.run_id,
                    suite=_SUITE,
                    fixture_id=str(result["id"]),
                    status=row_status,
                    score=row_score,
                    generation_status="error" if result["error"] else "ok",
                    judge_status=judge_status,
                    latency_ms=float(result["latency_ms"]),
                    estimated_cost_usd=float(result["cost_usd"]),
                    input_tokens=0,
                    output_tokens=0,
                    total_tokens=0,
                    attempt_count=len(result["runs"]),
                    generation_failures=1 if result["error"] else 0,
                    provider=summary.provider,
                    model=summary.model,
                    error_message=str(result["error"] or ""),
                    result_json=result,
                    judge_agreement=result.get("judge_agreement"),
                )
            )
