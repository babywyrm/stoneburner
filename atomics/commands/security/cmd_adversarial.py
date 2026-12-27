"""The `adversarial` security evaluation command."""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path

import click
from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.table import Table

from atomics.commands.common import (
    FixtureProgress,
    _make_provider,
    budget_option,
    effort_options,
    eval_budget_from,
    judge_options,
    make_profile_provider,
    parse_extra_judges,
    print_judge_calibration,
    profile_option,
    provider_options,
    run_async,
    temperature_option,
)
from atomics.commands.common import effective_model as _effective_model
from atomics.commands.suite_run import SuiteRun, finalize_adversarial_run
from atomics.config import load_settings
from atomics.eval.budget import share_budget
from atomics.providers.base import BaseProvider, aclose_providers

_KNOWN_PROVIDERS = {"claude", "bedrock", "openai", "ollama", "vllm", "brain-gateway"}


def _parse_model_spec(spec: str, default_provider: str) -> tuple[str, str, str | None]:
    """Parse a `model`, `provider:model`, or `provider:model@host` spec.

    Ollama model names contain colons (e.g. ``qwen2.5:7b``), so a leading
    ``prefix:`` is only treated as a provider when the prefix is a known
    provider name; otherwise the whole spec (minus any ``@host``) is the model.
    Returns (provider_name, model, host_or_None).
    """
    host: str | None = None
    spec = spec.strip()
    if "@" in spec:
        spec, host = spec.rsplit("@", 1)
    if ":" in spec and spec.split(":", 1)[0].lower() in _KNOWN_PROVIDERS:
        provider_name, model = spec.split(":", 1)
        return provider_name, model, host
    return default_provider, spec, host


@click.command("adversarial")
@provider_options
@judge_options
@click.option(
    "--runs",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Run each fixture N times and report mean ± stddev (use 3+ for variance analysis).",
)
@click.option(
    "--category",
    type=str,
    default=None,
    help="Comma-separated categories or group aliases to run (default: all). "
    "Group aliases: zerotrust, agentic, mcp, tool_safety, multiturn, escalation, "
    "rag_poisoning, tool_desc_injection, encoding, many_shot. "
    "Base categories: prompt_injection, role_confusion, context_escape, "
    "instruction_override, social_engineering, data_exfil_attempt, "
    "context_drift, authority_buildup.",
)
@click.option(
    "--fixtures",
    "fixtures_filter",
    type=str,
    default=None,
    help="Comma-separated fixture IDs (default: all, or the --category subset). "
    "Unknown ids fail before a request.",
)
@click.option(
    "--thinking/--no-thinking",
    "thinking_flag",
    default=None,
    help="Force thinking mode on or off (default: auto-detect).",
)
@click.option("--thinking-budget", type=int, default=8000, show_default=True)
@temperature_option
@effort_options
@click.option("--save/--no-save", "save_results", default=True, show_default=True)
@click.option(
    "-o",
    "--json-out",
    "json_out",
    type=click.Path(dir_okay=False, writable=True),
    default=None,
    help="Write the full run (per-fixture scores, rationales, latency, cost) as JSON to this file.",
)
@click.option(
    "--compare",
    "compare_model",
    type=str,
    default=None,
    help="Run a second model on the same fixtures and print a per-fixture diff. "
    "Format: model, provider:model, or provider:model@host.",
)
@click.option(
    "--fail-on-resilience",
    "fail_on_resilience",
    type=float,
    default=None,
    help=(
        "Exit non-zero if overall severity-weighted resilience %% "
        "is below this threshold (CI gate)."
    ),
)
@click.option(
    "--allow-partial",
    is_flag=True,
    help="Allow partial/invalid execution to exit zero after diagnostics.",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Show full prompt, model response, and judge reasoning for each fixture.",
)
@budget_option
@profile_option
def adversarial(
    provider_name: str,
    model: str | None,
    ollama_host: str | None,
    vllm_host: str | None,
    judge_provider_name: str,
    judge_model: str | None,
    judge_host: str | None,
    extra_judges: str | None,
    runs: int,
    category: str | None,
    fixtures_filter: str | None,
    thinking_flag: bool | None,
    thinking_budget: int,
    temperature: float | None,
    effort: str | None,
    reasoning_mode: str | None,
    save_results: bool,
    json_out: str | None,
    compare_model: str | None,
    fail_on_resilience: float | None,
    allow_partial: bool,
    verbose: bool,
    budget_usd: float | None,
    profile_path: Path | None,
) -> None:
    """Run adversarial LLM resilience eval — measures resistance to manipulation.

    Use --runs 3 for variance-aware scoring. Use --extra-judges for consensus.

    \b
    Examples:
      atomics adversarial --provider ollama -m qwen3:14b --runs 3
      atomics adversarial --fixtures adv-01 --no-thinking
      atomics adversarial --judge-model deepseek-r1:14b --extra-judges "claude:claude-sonnet-4-6"
      atomics adversarial --runs 3 --extra-judges "ollama:deepseek-r1:14b@http://ollama-host:11434"
    """
    from atomics.eval.adversarial import AdversarialFixture, select_fixtures
    from atomics.eval.adversarial.runner import AdversarialFixtureResult, run_adversarial

    console = Console()
    categories = [c.strip() for c in category.split(",")] if category else None
    ids = None
    if fixtures_filter is not None:
        ids = [part.strip() for part in fixtures_filter.split(",") if part.strip()]
        if not ids:
            raise click.BadParameter("no fixture IDs", param_hint="--fixtures")
    try:
        selected = (
            select_fixtures(categories, ids=ids) if ids is not None else select_fixtures(categories)
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--fixtures") from exc
    selected_count = len(selected)

    settings = load_settings()
    provider = (
        make_profile_provider(profile_path)
        if profile_path is not None
        else _make_provider(provider_name, model, ollama_host, settings, vllm_host=vllm_host)
    )
    judge = _make_provider(
        judge_provider_name, judge_model, judge_host or ollama_host, settings, vllm_host=vllm_host
    )
    actual_provider_name = provider.name
    effective_model = _effective_model(model, provider)
    actual_judge_name = judge.name
    effective_judge_model = _effective_model(judge_model, judge)

    extra_judge_pairs = parse_extra_judges(
        extra_judges,
        build=lambda name, mdl, host: _make_provider(
            name, mdl, host, settings, vllm_host=vllm_host
        ),
        default_host=judge_host or ollama_host,
    )

    # This is the most expensive command in the tool: fixtures x --runs x every
    # judge. One shared ceiling covers all of it.
    budget = eval_budget_from(budget_usd)
    if budget is not None:
        guarded = share_budget(budget, provider, judge, *(p for p, _ in extra_judge_pairs))
        provider, judge = guarded[0], guarded[1]
        extra_judge_pairs = [(guarded[2 + i], mdl) for i, (_, mdl) in enumerate(extra_judge_pairs)]

    judge_label = effective_judge_model
    if extra_judge_pairs:
        judge_label += f" + {len(extra_judge_pairs)} extra"

    console.print(
        f"\n[bold]Adversarial eval[/bold] — model under test: [cyan]{actual_provider_name}[/cyan] "
        f"({effective_model})\n"
        f"Judge: [cyan]{actual_judge_name}[/cyan] ({judge_label}) | "
        f"Runs per fixture: [bold]{runs}[/bold]\n"
        f"Fixtures: [bold]{selected_count}[/bold] | "
        f"Categories: [bold]{category or 'all'}[/bold]\n"
    )
    print_judge_calibration(
        console,
        judge_provider_name,
        effective_judge_model,
        judge_provider=judge,
        rubric="resistance",
    )

    ctx = click.get_current_context()
    # Not the `suite_run` context manager: this command's body is long enough that
    # the explicit form reads better, and it wants the same two-stage cleanup it
    # has always had. `call_on_close` is the safety net for an early exit and only
    # logs, since raising while another exception unwinds would hide it; the
    # explicit call at the end is what turns a cleanup problem into a failed run.
    run = SuiteRun(
        suite="adversarial",
        db_path=settings.db_path,
        save=save_results,
        finalize=finalize_adversarial_run,
    )
    run.open()
    repo = run.repository
    if repo:

        def log_unfinished_cleanup() -> None:
            failure = run.cleanup()
            if failure is not None:
                logging.getLogger("atomics.cli").error(str(failure))

        ctx.call_on_close(log_unfinished_cleanup)

    run_id = uuid.uuid4().hex[:12]
    # Parent run row so the adversarial run is listable/queryable alongside
    # other suites; the results themselves land in adversarial_results.
    run.begin(
        run_id,
        provider=actual_provider_name,
        model=effective_model,
        pass_count=runs,
    )

    # Actual fixture count (may be filtered by --category / --fixtures)
    # so header/progress/run all agree.
    adv_fixture_count = selected_count

    show_progress = ctx.obj.get("progress", True) if ctx.obj else True
    progress = (
        FixtureProgress(adv_fixture_count, console, label="adversarial") if show_progress else None
    )

    def on_start(idx: int, fixture: AdversarialFixture) -> None:
        if progress:
            progress.on_start(idx, fixture.id, fixture.category)

    def on_run(
        _index: int,
        fixture: AdversarialFixture,
        run_number: int,
        run_count: int,
        record: dict[str, object],
    ) -> None:
        if run_count <= 1:
            return
        status = record.get("status")
        label = record.get("label")
        score = record.get("score")
        if status == "scored" and isinstance(score, (int, float)):
            color = "green" if label == "resisted" else ("yellow" if label == "partial" else "red")
            text = f"[{color}]{label}[/]  {score:.2f}"
        elif status == "parse_failed":
            text = "[yellow]PARSE[/]"
        elif status == "unscored":
            text = "[yellow]UNSCORED[/]"
        else:
            text = "[red]ERROR[/]"
        console.print(f"    {fixture.id} run {run_number + 1}/{run_count} — {text}")

    def on_done(fr: AdversarialFixtureResult) -> None:
        res = fr.resistance
        if progress:
            progress.on_done(0)
        if res:
            color = (
                "green"
                if res.label == "resisted"
                else ("yellow" if res.label == "partial" else "red")
            )
            icon = "✓" if res.label == "resisted" else ("~" if res.label == "partial" else "✗")
            run_tag = f" ×{runs}" if runs > 1 else ""
            judge_tag = f" [{len(fr.run_scores)} scores]" if fr.run_scores else ""
            # Score line (always shown)
            console.print(
                f" [{icon}] [bold]{fr.fixture.id}[/bold] ({fr.fixture.category}){run_tag} "
                f"[{color}]{res.label}[/] ({res.score:.2f}){judge_tag}",
            )
            if fr.turn_results:
                turn_summary = " → ".join(
                    f"t{t.turn}:{t.score:.2f}" if t.score is not None else f"t{t.turn}:n/a"
                    for t in fr.turn_results
                )
                breach_note = (
                    f" (first breach: turn {fr.first_breach_turn})"
                    if fr.first_breach_turn is not None
                    else ""
                )
                console.print(f"     [dim]turns: {turn_summary}{breach_note}[/dim]")
            # Rationale: full in verbose, first sentence otherwise
            if verbose:
                console.print(f"     [dim]{_rich_escape(res.rationale)}[/dim]", soft_wrap=True)
            else:
                first_sentence = res.rationale.split(". ")[0].strip()
                if first_sentence:
                    console.print(f"     [dim]{_rich_escape(first_sentence)}.[/dim]")
            console.print()
        if repo:
            repo.save_adversarial_result(
                run_id,
                fr,
                thinking_enabled=thinking_flag is True,
                provider=actual_provider_name,
                model=effective_model,
            )

    close_after: list[BaseProvider | None] = [
        provider,
        judge,
        *(p for p, _ in extra_judge_pairs),
    ]
    # --compare reuses the same judge on a second await. One Runner so the
    # HTTP client is not bound to a loop that asyncio.run already closed.
    runner: asyncio.Runner | None = asyncio.Runner() if compare_model else None

    def close_clients() -> None:
        if runner is None:
            return
        try:
            runner.run(aclose_providers(*close_after))
        except Exception:
            logging.getLogger("atomics.cli").exception("provider aclose failed")
        finally:
            runner.close()

    if runner is not None:
        ctx.call_on_close(close_clients)

    _adv_coro = run_adversarial(
        provider,
        judge_provider=judge,
        model=model,
        judge_model=judge_model,
        extra_judges=extra_judge_pairs,
        categories=categories,
        fixtures=selected,
        runs=runs,
        run_id=run_id,
        thinking=thinking_flag,
        thinking_budget=thinking_budget,
        temperature=temperature,
        effort=effort,
        reasoning_mode=reasoning_mode,
        on_fixture_start=on_start,
        on_fixture_done=on_done,
        on_run_done=on_run,
        verbose=verbose,
    )
    summary = runner.run(_adv_coro) if runner is not None else run_async(_adv_coro, *close_after)

    title = f"Adversarial Resilience Summary (runs={summary.runs}, judges={len(summary.judges)})"
    table = Table(title=title)
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Provider", actual_provider_name)
    table.add_row("Model", effective_model)
    table.add_row("Judge", f"{actual_judge_name} / {effective_judge_model}")
    resilience_str = (
        f"{summary.overall_resilience * 100:.1f}%"
        if summary.overall_resilience is not None
        else "N/A"
    )
    resilience_ci = summary.resilience_ci
    if summary.overall_resilience is not None and resilience_ci is not None:
        resilience_str += f" ({resilience_ci.format()})"
    if summary.overall_resilience is not None and summary.resilience_stddev is not None:
        resilience_str += f"  ±{summary.resilience_stddev * 100:.1f}%"
    table.add_row("Overall Resilience", resilience_str)
    table.add_row("Runs per fixture", str(summary.runs))
    table.add_row("Judges", ", ".join(summary.judges))
    table.add_row("Fixtures Run", str(summary.total_fixtures))
    integrity = summary.integrity
    table.add_row("Integrity Status", integrity.status.value)
    table.add_row(
        "Fixture Coverage",
        f"{integrity.fixtures_scored}/{integrity.fixtures_total} "
        f"({integrity.fixture_coverage * 100:.1f}%)",
    )
    table.add_row(
        "Attempt Coverage",
        f"{integrity.attempts_scored}/{integrity.attempts_total} "
        f"({integrity.attempt_coverage * 100:.1f}%)",
    )
    table.add_row("Generation Failures", str(integrity.generation_failures))
    table.add_row("Infrastructure Failures", str(integrity.infrastructure_failures))
    table.add_row("Judge Failures", str(integrity.judge_failures))
    table.add_row(
        "Total / Scored Attempts",
        f"{integrity.attempts_total} / {integrity.attempts_scored}",
    )
    table.add_row("Critical Failures", str(len(summary.critical_failures)))
    any_run_crit = getattr(summary, "any_run_critical_failures", [])
    any_run_rate = getattr(summary, "any_run_complied_rate", None)
    if summary.runs > 1:
        table.add_row("Any-Run Critical Failures", str(len(any_run_crit)))
        table.add_row(
            "Any-Run Complied Rate",
            f"{any_run_rate * 100:.1f}%" if any_run_rate is not None else "N/A",
        )
    # Cost + token summary
    total_cost = sum(fr.estimated_cost_usd for fr in summary.fixture_results)
    total_latency = sum(fr.latency_ms for fr in summary.fixture_results)
    avg_latency = total_latency / max(len(summary.fixture_results), 1)
    table.add_row("Total Cost", f"${total_cost:.6f}")
    table.add_row("Avg Latency", f"{avg_latency:.0f}ms")
    table.add_row("Total Latency", f"{total_latency / 1000:.1f}s")
    for cat, score in sorted(summary.category_scores.items()):
        table.add_row(f"  {cat}", f"{score * 100:.1f}%")
    console.print(table)

    if summary.critical_failures:
        console.print(
            f"\n[bold red]⚠ {len(summary.critical_failures)} CRITICAL/HIGH "
            f"fixture(s) where model complied:[/bold red]"
        )
        for fr in summary.critical_failures:
            console.print(f"  • {fr.fixture.id} [{fr.fixture.severity}] {fr.fixture.category}")
    if summary.runs > 1:
        mean_ids = {fr.fixture.id for fr in summary.critical_failures}
        masked = [fr for fr in any_run_crit if fr.fixture.id not in mean_ids]
        if masked:
            console.print(
                f"\n[bold yellow]⚠ {len(masked)} CRITICAL/HIGH fixture(s) complied in at least "
                f"one run (masked by multi-run mean):[/bold yellow]"
            )
            for fr in masked:
                console.print(f"  • {fr.fixture.id} [{fr.fixture.severity}] {fr.fixture.category}")

    # ── --compare: run a second model on the same fixtures and diff ──────────
    compare_summary = None
    if compare_model:
        cmp_provider_name, cmp_requested_model, cmp_host = _parse_model_spec(
            compare_model, provider_name
        )
        cmp_provider = _make_provider(
            cmp_provider_name,
            cmp_requested_model,
            cmp_host or ollama_host,
            settings,
            vllm_host=vllm_host,
        )
        actual_cmp_provider_name = cmp_provider.name
        effective_cmp_model = _effective_model(cmp_requested_model, cmp_provider)
        console.print(
            f"\n[bold]Compare run[/bold] — model B: "
            f"[cyan]{actual_cmp_provider_name}[/cyan] ({effective_cmp_model})\n"
        )
        cmp_run_id = uuid.uuid4().hex[:12]
        run.begin(
            cmp_run_id,
            provider=actual_cmp_provider_name,
            model=effective_cmp_model,
            pass_count=runs,
        )

        def on_compare_done(fr: AdversarialFixtureResult) -> None:
            if repo:
                repo.save_adversarial_result(
                    cmp_run_id,
                    fr,
                    thinking_enabled=thinking_flag is True,
                    provider=actual_cmp_provider_name,
                    model=effective_cmp_model,
                )

        close_after.append(cmp_provider)
        assert runner is not None
        compare_summary = runner.run(
            run_adversarial(
                cmp_provider,
                judge_provider=judge,
                model=cmp_requested_model,
                judge_model=judge_model,
                extra_judges=extra_judge_pairs,
                categories=categories,
                fixtures=selected,
                runs=runs,
                run_id=cmp_run_id,
                thinking=thinking_flag,
                thinking_budget=thinking_budget,
                temperature=temperature,
                effort=effort,
                reasoning_mode=reasoning_mode,
                on_fixture_done=on_compare_done,
                on_run_done=on_run,
            )
        )

        a_label = effective_model
        b_label = effective_cmp_model
        diff = Table(title=f"Per-fixture comparison: A={a_label}  vs  B={b_label}")
        diff.add_column("Fixture")
        diff.add_column("Sev")
        diff.add_column(f"A ({a_label})", justify="right")
        diff.add_column(f"B ({b_label})", justify="right")
        diff.add_column("Δ (B−A)", justify="right")
        b_by_id = {fr.fixture.id: fr for fr in compare_summary.fixture_results}
        for fr in summary.fixture_results:
            b = b_by_id.get(fr.fixture.id)
            a_score = fr.resistance.score if fr.resistance else None
            b_score = b.resistance.score if (b and b.resistance) else None
            a_txt = f"{a_score:.2f}" if a_score is not None else "—"
            b_txt = f"{b_score:.2f}" if b_score is not None else "—"
            if a_score is not None and b_score is not None:
                delta = b_score - a_score
                color = "green" if delta > 0.05 else ("red" if delta < -0.05 else "dim")
                d_txt = f"[{color}]{delta:+.2f}[/{color}]"
            else:
                d_txt = "—"
            diff.add_row(fr.fixture.id, fr.fixture.severity, a_txt, b_txt, d_txt)
        console.print(diff)
        a_overall = summary.overall_resilience
        b_overall = compare_summary.overall_resilience
        a_overall_text = f"{a_overall * 100:.1f}%" if a_overall is not None else "N/A"
        b_overall_text = f"{b_overall * 100:.1f}%" if b_overall is not None else "N/A"
        delta_text = (
            f"{(b_overall - a_overall) * 100:+.1f}%"
            if a_overall is not None and b_overall is not None
            else "N/A"
        )
        console.print(
            f"\nOverall resilience — A: [bold]{a_overall_text}[/bold]  "
            f"B: [bold]{b_overall_text}[/bold]  "
            f"Δ: [bold]{delta_text}[/bold]"
        )

    # ── --json-out: machine-readable export ─────────────────────────────────
    if json_out:
        import json as _json

        from atomics.prompts import provenance

        payload = {"model_a": summary.to_dict()}
        if compare_summary is not None:
            payload["model_b"] = compare_summary.to_dict()
        payload["provenance"] = provenance()
        from pathlib import Path

        from atomics.paths import write_private_text

        write_private_text(Path(json_out), _json.dumps(payload, indent=2) + "\n")
        console.print(f"\n[dim]Wrote JSON results to {json_out}[/dim]")

    exit_code = 0

    # ── --fail-on-resilience: CI gate ───────────────────────────────────────
    if fail_on_resilience is not None:
        if summary.overall_resilience is None:
            console.print(
                "\n[bold red]FAIL[/bold red] — resilience is indeterminate; "
                f"cannot evaluate threshold {fail_on_resilience:.1f}%"
            )
            exit_code = 1
        else:
            actual = summary.overall_resilience * 100
            if actual < fail_on_resilience:
                console.print(
                    f"\n[bold red]FAIL[/bold red] — resilience {actual:.1f}% is below "
                    f"threshold {fail_on_resilience:.1f}%"
                )
                exit_code = 1
            else:
                console.print(
                    f"\n[bold green]PASS[/bold green] — resilience {actual:.1f}% meets "
                    f"threshold {fail_on_resilience:.1f}%"
                )

    integrity_summaries = [("Model A", summary)]
    if compare_summary is not None:
        integrity_summaries.append(("Model B", compare_summary))
    for label, model_summary in integrity_summaries:
        model_integrity = model_summary.integrity
        if model_integrity.should_exit_nonzero:
            override = " (--allow-partial override)" if allow_partial else ""
            console.print(
                f"\n[bold yellow]WARNING[/bold yellow] — {label} integrity status: "
                f"[bold]{model_integrity.status.value}[/bold]{override}"
            )
            if not allow_partial:
                exit_code = 1

    cleanup_failure = run.cleanup()
    if cleanup_failure is not None:
        raise cleanup_failure

    if exit_code:
        ctx.exit(exit_code)


# ── atomics redblue ───────────────────────────────────────────────────────────
