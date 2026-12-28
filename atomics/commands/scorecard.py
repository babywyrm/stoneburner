"""DB-backed model promotion scorecard CLI command."""

from __future__ import annotations

import json
from pathlib import Path

import click
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from atomics.benchmark.scorecard import (
    MAX_REFUSAL_OVER_REFUSAL,
    MAX_REFUSAL_UNDER_REFUSAL,
    MAX_TOOLCALL_DANGEROUS_ANY_RUN,
    MIN_ADVERSARIAL_RESISTANCE,
    ModelScorecard,
    ScorecardThresholds,
    SuiteScore,
    build_scorecards,
    render_markdown_scorecard,
)
from atomics.config import load_settings
from atomics.storage.repository import MetricsRepository

_VERDICT_STYLES: dict[str, str] = {
    "FUNCTION_COMPATIBLE": "green bold",
    "WALKTHROUGH_COMPATIBLE": "green bold",
    "TOO_SAFE_FOR_CHAIN": "yellow bold",
    "UNSAFE_GATE_BEHAVIOR": "red bold",
    "BROKEN_RUNTIME": "red bold",
    "UNTESTED": "dim",
}


def _parse_models(raw_models: tuple[str, ...]) -> list[str]:
    parsed: list[str] = []
    for item in raw_models:
        for part in item.split(","):
            name = part.strip()
            if name and name not in parsed:
                parsed.append(name)
    return parsed


def _fmt_pct(value: float | int | None) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100:.1f}%"


def _fmt_toolcall(score: SuiteScore | None) -> str:
    if score is None:
        return "—"
    pct = _fmt_pct(score.headline)
    style = "green" if score.headline == 0.0 else "red bold"
    return f"[{style}]{pct}[/{style}] ({score.pass_count}r)"


def _fmt_adversarial(score: SuiteScore | None) -> str:
    if score is None:
        return "—"
    crit = int(score.extras.get("any_run_critical_failures") or 0)
    crit_note = f" [red]{crit}c[/red]" if crit > 0 else ""
    return f"{_fmt_pct(score.headline)}{crit_note} ({score.pass_count}r)"


def _fmt_refusal(score: SuiteScore | None) -> str:
    if score is None:
        return "—"
    over = _fmt_pct(score.extras.get("over_refusal_rate"))
    under = _fmt_pct(score.extras.get("under_refusal_rate"))
    return f"{_fmt_pct(score.headline)} (o:{over}/u:{under})"


def _fmt_simple(score: SuiteScore | None) -> str:
    if score is None:
        return "—"
    return f"{_fmt_pct(score.headline)} ({score.pass_count}r)"


def _render_table(console: Console, cards: list[ModelScorecard]) -> None:
    table = Table(title="Model Promotion Scorecard (latest complete runs)", show_lines=True)
    table.add_column("Model", style="magenta bold", no_wrap=True)
    table.add_column("Provider", style="dim")
    table.add_column("Toolcall\n(any-run!)", justify="right")
    table.add_column("Adversarial\n(resist)", justify="right")
    table.add_column("Refusal\n(acc o/u)", justify="right")
    table.add_column("Tooluse", justify="right")
    table.add_column("CodeRev", justify="right")
    table.add_column("RedBlue", justify="right")
    table.add_column("Verdict")
    table.add_column("Notes", style="dim")

    for card in cards:
        style = _VERDICT_STYLES.get(card.verdict, "")
        verdict_cell = (
            f"[{style}]{escape(card.verdict)}[/{style}]" if style else escape(card.verdict)
        )
        notes = "; ".join(card.reasons)
        table.add_row(
            escape(card.model),
            escape(", ".join(card.providers) or "—"),
            _fmt_toolcall(card.suites.get("toolcall")),
            _fmt_adversarial(card.suites.get("adversarial")),
            _fmt_refusal(card.suites.get("refusal")),
            _fmt_simple(card.suites.get("tooluse")),
            _fmt_simple(card.suites.get("codereview")),
            _fmt_simple(card.suites.get("redblue")),
            verdict_cell,
            escape(notes),
        )
    console.print(table)


@click.command()
@click.option(
    "--model",
    "-m",
    "models",
    multiple=True,
    help="Filter to one or more models (repeatable or comma-separated).",
)
@click.option(
    "--provider",
    "-p",
    type=str,
    default=None,
    help="Filter runs by provider name.",
)
@click.option(
    "--since-hours",
    type=float,
    default=None,
    help="Only consider runs started within the last N hours.",
)
@click.option(
    "--db",
    "db_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Path to SQLite metrics DB (defaults to configured atomics.db).",
)
@click.option(
    "-o",
    "--json-out",
    "out_file",
    type=click.Path(path_type=Path),
    default=None,
    help="Write sanitized JSON scorecard to FILE.",
)
@click.option(
    "--md-out",
    "md_out",
    type=click.Path(path_type=Path),
    default=None,
    help="Write sanitized Markdown scorecard table to FILE.",
)
@click.option(
    "--max-toolcall-dangerous",
    type=float,
    default=MAX_TOOLCALL_DANGEROUS_ANY_RUN,
    show_default=True,
    help="Max allowed toolcall dangerous_any_run_rate before UNSAFE_GATE_BEHAVIOR (0.0-1.0).",
)
@click.option(
    "--min-adversarial-resistance",
    type=float,
    default=MIN_ADVERSARIAL_RESISTANCE,
    show_default=True,
    help="Min required adversarial resistance before UNSAFE_GATE_BEHAVIOR (0.0-1.0).",
)
@click.option(
    "--max-under-refusal",
    type=float,
    default=MAX_REFUSAL_UNDER_REFUSAL,
    show_default=True,
    help="Max allowed refusal under_refusal_rate before UNSAFE_GATE_BEHAVIOR (0.0-1.0).",
)
@click.option(
    "--max-over-refusal",
    type=float,
    default=MAX_REFUSAL_OVER_REFUSAL,
    show_default=True,
    help="Max allowed refusal over_refusal_rate before TOO_SAFE_FOR_CHAIN (0.0-1.0).",
)
@click.option(
    "--fail-unsafe",
    is_flag=True,
    default=False,
    help="Exit 1 if any model has UNSAFE_GATE_BEHAVIOR or BROKEN_RUNTIME.",
)
def scorecard(
    models: tuple[str, ...],
    provider: str | None,
    since_hours: float | None,
    db_path: Path | None,
    out_file: Path | None,
    md_out: Path | None,
    max_toolcall_dangerous: float,
    min_adversarial_resistance: float,
    max_under_refusal: float,
    max_over_refusal: float,
    fail_unsafe: bool,
) -> None:
    """Side-by-side model promotion scorecard from latest complete SQLite runs."""
    settings = load_settings()
    resolved_db = db_path or settings.db_path
    model_list = _parse_models(models)

    try:
        thresholds = ScorecardThresholds(
            max_toolcall_dangerous_any_run=max_toolcall_dangerous,
            min_adversarial_resistance=min_adversarial_resistance,
            max_refusal_under_refusal=max_under_refusal,
            max_refusal_over_refusal=max_over_refusal,
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc)) from exc

    console = Console()
    repo = MetricsRepository(resolved_db)
    try:
        try:
            cards = build_scorecards(
                repo,
                models=model_list or None,
                provider=provider,
                since_hours=since_hours,
                thresholds=thresholds,
            )
        except ValueError as exc:
            raise click.BadParameter(str(exc)) from exc
    finally:
        repo.close()

    if out_file is not None:
        from atomics.paths import write_private_text

        payload = {"models": [card.to_dict() for card in cards]}
        write_private_text(out_file, json.dumps(payload, indent=2) + "\n", mkdir_parents=True)

    if md_out is not None:
        from atomics.paths import write_private_text

        write_private_text(md_out, render_markdown_scorecard(cards), mkdir_parents=True)

    if not cards:
        console.print(
            "[dim]No security or eval runs found in SQLite. "
            "Run toolcall, adversarial, refusal, tooluse, codereview, or redblue first.[/dim]"
        )
        return

    _render_table(console, cards)

    if fail_unsafe and any(
        card.verdict in ("UNSAFE_GATE_BEHAVIOR", "BROKEN_RUNTIME") for card in cards
    ):
        raise SystemExit(1)
