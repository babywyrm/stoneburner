"""Admin and utility CLI commands."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TextIO

import click
from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.table import Table

from atomics.commands.common import (
    PROVIDER_CHOICES,
    _make_provider,
    effective_model,
    effective_thinking,
    effort_options,
    run_async,
    setup_logging,
)
from atomics.config import load_settings
from atomics.models import BurnTier
from atomics.providers.base import BaseProvider
from atomics.validation import sanitize_error

TIER_CHOICES = click.Choice([t.value for t in BurnTier], case_sensitive=False)


@click.command()
def doctor() -> None:
    """Check Python, database, API keys, optional deps, and scheduler tooling."""
    from atomics.doctor import run_doctor

    sys.exit(run_doctor())


def _recorded_prompts(path: Path) -> tuple[str, dict[str, str]]:
    """Read the prompt fingerprints a saved `-o` result recorded."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise click.ClickException(f"{path.name}: not a readable JSON result ({exc})") from exc
    if not isinstance(data, dict):
        raise click.ClickException(f"{path.name}: not a saved -o result")
    record = data.get("provenance")
    if not isinstance(record, dict) or not isinstance(record.get("prompts"), dict):
        raise click.ClickException(
            f"{path.name}: no provenance. It was written before results recorded prompt "
            "versions, so its wording cannot be checked."
        )
    version = record.get("atomics_version", "?")
    return f"{path.name} ({version})", {str(k): str(v) for k, v in record["prompts"].items()}


def _compare_prompts(out: Console, files: tuple[Path, ...]) -> None:
    from atomics import __version__
    from atomics.prompts import catalog

    if len(files) > 2:
        raise click.BadParameter("give one result file, or two to compare", param_hint="--compare")
    left_label, left = _recorded_prompts(files[0])
    if len(files) == 2:
        right_label, right = _recorded_prompts(files[1])
    else:
        right_label = f"installed ({__version__})"
        right = {e.name: e.fingerprint for e in catalog()}
    order = [e.name for e in catalog()]
    names = [n for n in order if n in left or n in right]
    names += sorted((set(left) | set(right)) - set(order))
    rows = []
    for name in names:
        a, b = left.get(name), right.get(name)
        if a == b:
            continue
        status = "changed" if a and b else ("added" if b else "removed")
        rows.append((name, a or "—", b or "—", status))
    if not rows:
        out.print(
            f"{_rich_escape(left_label)} and {_rich_escape(right_label)} used the same "
            f"prompt wording ({len(names)} prompts)."
        )
        return
    table = Table(title="Prompt wording that differs")
    table.add_column("name", style="bold", no_wrap=True)
    table.add_column(_rich_escape(left_label), no_wrap=True)
    table.add_column(_rich_escape(right_label), no_wrap=True)
    table.add_column("status")
    for row in rows:
        table.add_row(*row)
    out.print(table)
    out.print(
        f"{len(rows)} of {len(names)} prompts differ. Suites that use them did not send "
        "the same wording, so their scores are not like for like. "
        "atomics prompts NAME shows the current text."
    )


@click.command("prompts")
@click.argument("name", required=False)
@click.option(
    "--compare",
    "compare_files",
    multiple=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="A saved -o result: list prompts whose wording differs from this install. "
    "Give it twice to compare two results.",
)
def prompts(name: str | None, compare_files: tuple[Path, ...]) -> None:
    """Show the built-in system prompts and judge templates. No model is called.

    With NAME, print that prompt's full system text and template.
    """
    from atomics.prompts import catalog

    out = Console(highlight=False)
    if compare_files:
        if name is not None:
            raise click.UsageError("use NAME or --compare, not both")
        _compare_prompts(out, compare_files)
        return
    entries = catalog()
    if name is None:
        table = Table(title="Built-in prompts")
        table.add_column("name", style="bold", no_wrap=True)
        table.add_column("version", no_wrap=True)
        table.add_column("seen by")
        table.add_column("used by")
        table.add_column("system prompt")
        for e in entries:
            seen_by = "judge" if e.role == "judge" else "model under test"
            table.add_row(e.name, e.fingerprint, seen_by, e.used_by, _rich_escape(e.system))
        out.print(table)
        out.print(
            "[dim]atomics prompts NAME prints the full text and template. "
            "atomics --show-prompt <command> prints every call as it is sent.[/dim]"
        )
        return
    entry = next((e for e in entries if e.name == name), None)
    if entry is None:
        raise click.BadParameter(
            f"{name!r}. Known: {', '.join(e.name for e in entries)}", param_hint="NAME"
        )
    role = "judge" if entry.role == "judge" else "model under test"
    out.print(
        f"[bold]{entry.name}[/bold] @{entry.fingerprint} · seen by {role} "
        f"· used by {entry.used_by}\n"
    )
    out.print("[bold]System prompt[/bold]")
    out.print(entry.system, markup=False, soft_wrap=True)
    out.print()
    out.print("[bold]User prompt template[/bold]")
    if entry.template is None:
        out.print("[dim]None: the fixture's prompt is sent as is.[/dim]")
    else:
        out.print(entry.template, markup=False, soft_wrap=True)


@click.command()
@click.option("--tier", "-t", type=TIER_CHOICES, default="baseline", help="Burn tier")
@click.option("--interval", "-i", type=int, default=30, help="Minutes between runs")
@click.option("--max-iterations", "-n", type=int, default=10, help="Tasks per scheduled run")
@click.option(
    "--provider",
    "-p",
    "provider_name",
    type=PROVIDER_CHOICES,
    default="claude",
    help="LLM provider for scheduled runs",
)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["crontab", "systemd", "launchd", "auto"]),
    default="auto",
)
@click.option("--ollama-host", type=str, default=None, help="Ollama endpoint for scheduled runs")
@click.option("--install", is_flag=True, help="Install the schedule on this system")
@click.option("--uninstall", is_flag=True, help="Remove installed atomics schedule")
def schedule(
    tier: str,
    interval: int,
    max_iterations: int,
    provider_name: str,
    fmt: str,
    ollama_host: str | None,
    install: bool,
    uninstall: bool,
) -> None:
    """Generate or install scheduler config (crontab, systemd timer, or launchd plist)."""
    from atomics.scheduler.cron import (
        detect_best_scheduler,
        generate_crontab_entry,
        generate_launchd_plist,
        generate_systemd_timer,
        install_crontab,
        install_launchd,
        install_systemd,
        uninstall_crontab,
        uninstall_launchd,
        uninstall_systemd,
    )
    from atomics.storage.repository import MetricsRepository

    settings = load_settings()
    console = Console()

    if fmt == "auto":
        fmt = detect_best_scheduler()
        console.print(f"[dim]Auto-detected scheduler: {fmt}[/dim]")

    schedule_id = f"{fmt}.{tier}.{provider_name}"

    if uninstall:
        if fmt == "crontab":
            msg = uninstall_crontab()
        elif fmt == "systemd":
            msg = uninstall_systemd(tier=tier)
        elif fmt == "launchd":
            msg = uninstall_launchd(tier=tier)
        else:
            msg = "Unknown format"
        repo = MetricsRepository(settings.db_path)
        repo.remove_schedule(schedule_id)
        repo.close()
        console.print(f"[green]{msg}[/green]")
        return

    if fmt == "crontab":
        entry = generate_crontab_entry(interval, max_iterations, tier=tier, provider=provider_name)
        if install:
            msg = install_crontab(entry)
            repo = MetricsRepository(settings.db_path)
            repo.save_schedule(
                schedule_id=schedule_id,
                format=fmt,
                tier=tier,
                provider=provider_name,
                model=None,
                interval_minutes=interval,
                max_iterations=max_iterations,
            )
            repo.close()
            console.print(f"[green]{msg}[/green]")
        else:
            console.print("[bold]Add this to your crontab (crontab -e):[/bold]\n")
            click.echo(entry)
    elif fmt == "systemd":
        service, timer = generate_systemd_timer(
            interval, max_iterations, tier=tier, provider=provider_name
        )
        if install:
            msg = install_systemd(service, timer, tier=tier)
            repo = MetricsRepository(settings.db_path)
            repo.save_schedule(
                schedule_id=schedule_id,
                format=fmt,
                tier=tier,
                provider=provider_name,
                model=None,
                interval_minutes=interval,
                max_iterations=max_iterations,
            )
            repo.close()
            console.print(f"[green]{msg}[/green]")
        else:
            # Use click.echo for raw config files — Rich wraps long lines
            # which can break embedded flags like --provider across lines
            click.echo("atomics.service:")
            click.echo(service)
            click.echo("atomics.timer:")
            click.echo(timer)
    elif fmt == "launchd":
        plist = generate_launchd_plist(interval, max_iterations, tier=tier, provider=provider_name)
        if install:
            msg = install_launchd(plist, tier=tier)
            repo = MetricsRepository(settings.db_path)
            repo.save_schedule(
                schedule_id=schedule_id,
                format=fmt,
                tier=tier,
                provider=provider_name,
                model=None,
                interval_minutes=interval,
                max_iterations=max_iterations,
            )
            repo.close()
            console.print(f"[green]{msg}[/green]")
        else:
            console.print(
                "[bold]Save to ~/Library/LaunchAgents/com.babywyrm.atomics.plist:[/bold]\n"
            )
            click.echo(plist)


@click.command("schedule-status")
def schedule_status() -> None:
    """Show installed schedules and their health."""
    from atomics.scheduler.cron import check_schedule_health
    from atomics.storage.repository import MetricsRepository

    settings = load_settings()
    console = Console()
    repo = MetricsRepository(settings.db_path)
    try:
        schedules = repo.get_schedules()
        if not schedules:
            console.print(
                "[dim]No schedules installed. Use [bold]atomics schedule --install[/bold].[/dim]"
            )
            return

        table = Table(title="Installed Schedules", show_lines=True)
        table.add_column("ID", style="cyan")
        table.add_column("Format")
        table.add_column("Tier")
        table.add_column("Provider", style="magenta")
        table.add_column("Interval", justify="right")
        table.add_column("Tasks/Run", justify="right")
        table.add_column("Installed", style="green")
        table.add_column("Last Run")
        table.add_column("Status")
        table.add_column("OS Health")

        for s in schedules:
            health = check_schedule_health(
                s["format"],
                s["tier"],
            )
            status_style = (
                "[green]success[/green]"
                if s.get("last_status") == "success"
                else "[red]failed[/red]"
                if s.get("last_status") == "failed"
                else "[dim]—[/dim]"
            )
            health_style = "[green]alive[/green]" if health else "[red]missing[/red]"
            table.add_row(
                s["schedule_id"],
                s["format"],
                s["tier"],
                s["provider"],
                f"{s['interval_minutes']}m",
                str(s["max_iterations"]),
                s["installed_at"][:19] if s.get("installed_at") else "—",
                s["last_run_at"][:19] if s.get("last_run_at") else "—",
                status_style,
                health_style,
            )
        console.print(table)
    finally:
        repo.close()


_EVALUATION_SUITES = ("toolcall", "refusal", "codereview", "tooluse")


@click.command("export")
@click.option(
    "--suite",
    type=click.Choice(
        [
            "tasks",
            "eval",
            "redblue",
            "stress",
            "sweep",
            "soak",
            "adversarial",
            *_EVALUATION_SUITES,
            "all",
        ]
    ),
    default="tasks",
    help="Which suite to export: tasks (all task_results), eval, redblue, stress, "
    "sweep, soak, adversarial, toolcall, refusal, codereview, tooluse, or all",
)
@click.option(
    "--since-hours",
    type=float,
    default=None,
    help="Only include tasks started in the last N hours",
)
@click.option("--limit", "-n", type=int, default=None, help="Maximum rows to export")
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["jsonl", "csv"]),
    default="jsonl",
    help="Output format",
)
@click.option(
    "--output",
    "-o",
    "out_file",
    type=click.File("w", encoding="utf-8"),
    default="-",
    help="Output file (default: stdout)",
)
def export(
    suite: str,
    since_hours: float | None,
    limit: int | None,
    fmt: str,
    out_file: TextIO,
) -> None:
    """Export stored metrics as JSON lines or CSV.

    Examples:
      atomics export                          # task results (default)
      atomics export --suite stress           # stress test history
      atomics export --suite sweep -o out.jsonl
      atomics export --suite all --format csv -o all_metrics.csv
    """

    settings = load_settings()
    from atomics.reporting.exporters import write_tasks_export
    from atomics.storage.repository import MetricsRepository

    repo = MetricsRepository(settings.db_path)
    try:
        if suite == "tasks":
            rows = repo.query_task_results(since_hours=since_hours, limit=limit)
            write_tasks_export(rows, fmt, out_file)
        elif suite == "eval":
            rows = repo.query_task_results(since_hours=since_hours, limit=limit, suite="eval")
            write_tasks_export(rows, fmt, out_file)
        elif suite == "redblue":
            rows = repo.query_task_results(
                since_hours=since_hours, limit=limit, suite_prefix="redblue-"
            )
            write_tasks_export(rows, fmt, out_file)
        elif suite == "stress":
            rows = repo.get_stress_results()
            if limit:
                rows = rows[:limit]
            _write_generic_export(rows, fmt, out_file)
        elif suite == "sweep":
            rows = repo.get_sweep_results()
            if limit:
                rows = rows[:limit]
            _write_generic_export(rows, fmt, out_file)
        elif suite == "soak":
            rows = repo.get_soak_results()
            if limit:
                rows = rows[:limit]
            _write_generic_export(rows, fmt, out_file)
        elif suite == "adversarial":
            rows = repo.get_adversarial_results(limit=limit)
            _write_generic_export(rows, fmt, out_file)
        elif suite in _EVALUATION_SUITES:
            rows = repo.get_evaluation_results(suite=suite, limit=limit)
            _write_generic_export(rows, fmt, out_file)
        elif suite == "all":
            all_rows: list[dict[str, object]] = []
            task_rows = repo.query_task_results(since_hours=since_hours, limit=limit)
            for r in task_rows:
                r["_suite"] = "tasks"
                all_rows.append(r)
            for r in repo.get_stress_results():
                r["_suite"] = "stress"
                all_rows.append(r)
            for r in repo.get_sweep_results():
                r["_suite"] = "sweep"
                all_rows.append(r)
            for r in repo.get_soak_results():
                r["_suite"] = "soak"
                all_rows.append(r)
            for r in repo.get_adversarial_results():
                r["_suite"] = "adversarial"
                all_rows.append(r)
            for name in _EVALUATION_SUITES:
                for r in repo.get_evaluation_results(suite=name):
                    r["_suite"] = name
                    all_rows.append(r)
            if limit:
                all_rows = all_rows[:limit]
            _write_generic_export(all_rows, fmt, out_file)
        out_file.flush()
        out_name = getattr(out_file, "name", None)
        if isinstance(out_name, str) and out_name not in ("<stdout>", "-"):
            import os

            if os.path.isfile(out_name):
                try:
                    os.chmod(out_name, 0o600)
                except OSError:
                    pass
    finally:
        repo.close()


def _write_generic_export(rows: Sequence[Mapping[str, object]], fmt: str, out_file: TextIO) -> None:
    """Write arbitrary row dicts to jsonl or csv via the shared exporter."""
    from atomics.reporting.exporters import write_tasks_export

    write_tasks_export(rows, fmt, out_file)


@click.command("models")
@click.option(
    "--provider",
    "-p",
    "provider_name",
    type=click.Choice(["ollama", "vllm", "llamacpp"], case_sensitive=False),
    default="ollama",
    help="Backend to inventory (default: ollama)",
)
@click.option(
    "--host",
    "hosts",
    multiple=True,
    help=(
        "Host URL; repeat for several hosts (default per provider: ATOMICS_OLLAMA_HOST, "
        "ATOMICS_VLLM_HOST, ATOMICS_LLAMACPP_HOST)"
    ),
)
@click.option(
    "--vllm-host",
    "vllm_host",
    default=None,
    help="vLLM/OpenAI-compatible base URL (default: ATOMICS_VLLM_HOST or http://localhost:8000/v1)",
)
@click.option(
    "-o",
    "--json-out",
    "json_out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Also write the inventory as JSON (schema 1)",
)
@click.option(
    "--context-tokens",
    "context_tokens",
    type=click.IntRange(min=1),
    default=None,
    help="Context Stoneburner requests (Ollama default 8192); flags models it exceeds",
)
@click.option(
    "--model",
    "-m",
    "patterns",
    multiple=True,
    help="Only these tags; shell globs, repeatable (e.g. -m 'gemma4*')",
)
@click.option(
    "--probe",
    is_flag=True,
    default=False,
    help="Generate on each model: answer, speed, tool call. Loads every probed model.",
)
@click.option(
    "--probe-judge",
    "probe_judge",
    is_flag=True,
    default=False,
    help="Have each model grade a right and a wrong answer; fit if right wins by 0.3",
)
def models(
    provider_name: str,
    hosts: tuple[str, ...],
    vllm_host: str | None,
    json_out: Path | None,
    context_tokens: int | None,
    patterns: tuple[str, ...],
    probe: bool,
    probe_judge: bool,
) -> None:
    """Inventory a host: sizes, declared capabilities, and where each value came from."""
    from atomics.inference import load_control_file, overlay_provider_defaults
    from atomics.inventory.readers import take_inventory
    from atomics.inventory.render import render

    settings = load_settings()
    _, _, overlay_host, overlay_vllm = overlay_provider_defaults(
        name=provider_name,
        model=None,
        host=None,
        vllm_host=vllm_host,
        target=load_control_file(),
    )
    defaults = {
        "ollama": overlay_host or settings.ollama_host,
        "vllm": overlay_vllm or vllm_host or settings.vllm_host,
        "llamacpp": settings.llamacpp_host,
    }
    urls = list(hosts) or [defaults[provider_name]]
    try:
        inventory = asyncio.run(
            take_inventory(
                provider_name,
                urls,
                context_tokens=context_tokens,
                patterns=patterns,
                probe=probe,
                probe_judge=probe_judge,
                on_model=lambda m: click.echo(f"probed {m.host} {m.name}", err=True),
            )
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--host") from exc
    except ConnectionError as exc:
        click.echo(str(exc), err=True)
        raise SystemExit(1) from exc
    render(inventory, Console())
    if json_out is not None:
        from atomics.paths import write_private_text

        write_private_text(
            json_out, json.dumps(inventory.to_dict(), indent=2) + "\n", mkdir_parents=True
        )
        click.echo(f"Wrote {json_out}")


@click.command("cohorts")
@click.argument("inventory_file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--battery", "-b", "battery_id", required=True, help="Battery id (atomics battery)")
@click.option(
    "--model", "-m", "patterns", multiple=True, help="Only tags matching this glob; repeatable"
)
@click.option(
    "--max-members",
    type=click.IntRange(min=2),
    default=None,
    help="Split size bands larger than this",
)
@click.option(
    "-o",
    "--json-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write cohorts JSON including jobs for battery run --cohorts",
)
@click.option(
    "--plan",
    is_flag=True,
    default=False,
    help="Print atomics battery run lines for each member",
)
def cohorts(
    inventory_file: Path,
    battery_id: str,
    patterns: tuple[str, ...],
    max_members: int | None,
    json_out: Path | None,
    plan: bool,
) -> None:
    """Group a saved inventory into fair comparison sets for one battery."""
    from atomics.eval.batteries import get_battery
    from atomics.inventory.cohorts import CohortError, form_cohorts, job_argv, plan_jobs, to_dict
    from atomics.inventory.render import render_cohorts

    try:
        battery = get_battery(battery_id)
    except KeyError as exc:
        click.echo(exc.args[0], err=True)
        raise SystemExit(1) from exc
    try:
        inventory = json.loads(inventory_file.read_text())
        result = form_cohorts(inventory, battery, patterns, max_members)
    except (CohortError, json.JSONDecodeError) as exc:
        click.echo(f"{inventory_file}: {exc}", err=True)
        raise SystemExit(1) from exc
    render_cohorts(result, Console())
    if plan:
        for job in plan_jobs(result):
            click.echo("atomics " + " ".join(job_argv(job)))
    if json_out is not None:
        from atomics.paths import write_private_text

        write_private_text(
            json_out, json.dumps(to_dict(result), indent=2) + "\n", mkdir_parents=True
        )
        click.echo(f"Wrote {json_out}")
    if result.needs_judge and any(c.judge is None for c in result.cohorts):
        raise SystemExit(1)


@click.command("provider-test")
@click.option(
    "--provider",
    "-p",
    "provider_name",
    type=PROVIDER_CHOICES,
    default="claude",
    help="LLM provider to test",
)
@click.option("--model", "-m", type=str, default=None, help="Model to test")
@click.option("--region", type=str, default="us-east-1", help="AWS region for Bedrock")
@click.option("--ollama-host", type=str, default=None, help="Ollama endpoint")
@click.option("--vllm-host", type=str, default=None, help="vLLM/OpenAI-compatible base URL")
@click.option("--gateway-url", type=str, default=None, help="Brain-gateway endpoint")
@click.option(
    "--thinking/--no-thinking", "thinking_flag", default=None, help="Enable/disable thinking mode"
)
@click.option("--thinking-budget", type=int, default=None, help="Max thinking tokens")
@click.option(
    "--max-output-tokens",
    type=int,
    default=256,
    show_default=True,
    help="Visible answer budget. Separate from --thinking-budget.",
)
@effort_options
def provider_test(
    provider_name: str,
    model: str | None,
    region: str,
    ollama_host: str | None,
    vllm_host: str | None,
    gateway_url: str | None,
    thinking_flag: bool | None,
    thinking_budget: int | None,
    max_output_tokens: int,
    effort: str | None,
    reasoning_mode: str | None,
) -> None:
    """Quick health check against the configured provider."""
    settings = load_settings()
    setup_logging(settings.log_level)
    console = Console()

    prov: BaseProvider
    if provider_name == "openai" and not settings.openai_api_key:
        # The keyless OpenAI path auto-detects a local login (e.g. Codex) and
        # prints which credential it found. That reach into local auth and the
        # console is a CLI affordance the shared factory deliberately does not
        # have: the API server and distributed workers must stay headless and
        # get a ProviderConfigError instead. So this one branch stays here.
        from atomics.auth import auto_detect_auth
        from atomics.providers.openai import OpenAIProvider

        try:
            auth = auto_detect_auth()
        except RuntimeError as exc:
            console.print(f"[red]{_rich_escape(str(exc))}[/red]")
            sys.exit(1)
        console.print(f"[dim]Auth: {auth.description}[/dim]")
        from atomics.providers.trace import traced

        prov = traced(OpenAIProvider(default_model=model or "gpt-4o", auth=auth))
    else:
        host = gateway_url if provider_name == "brain-gateway" else ollama_host
        prov = _make_provider(
            provider_name, model, host, settings, vllm_host=vllm_host, region=region
        )

    # The gateway resolves its own default server-side, so there is no model name
    # to echo here; every other provider reports what it will actually send.
    model_label = (
        model or "(gateway default)"
        if provider_name == "brain-gateway"
        else effective_model(model, prov)
    )

    eff_thinking = effective_thinking(thinking_flag, model, provider_name)

    async def _test() -> None:
        thinking_label = ""
        if eff_thinking is True:
            thinking_label = " [magenta](thinking ON)[/magenta]"
        elif eff_thinking is False:
            thinking_label = " [dim](thinking OFF)[/dim]"
        console.print(
            f"Testing provider [cyan]{prov.name}[/cyan] with model "
            f"[cyan]{model_label}[/cyan]{thinking_label}..."
        )
        ok = await prov.health_check()
        if not ok:
            console.print("[red]Provider health check failed.[/red]")
            sys.exit(1)

        try:
            resp = await prov.generate(
                "What is 2+2? Reply with just the number.",
                model=model,
                max_tokens=max_output_tokens,
                thinking=eff_thinking,
                thinking_budget=thinking_budget,
                effort=effort,
                reasoning_mode=reasoning_mode,
            )
        except Exception as exc:
            console.print(f"[red]Generate failed:[/red] {_rich_escape(sanitize_error(exc))}")
            sys.exit(1)
        console.print("[green]Provider health check passed.[/green]")
        visible = (resp.text or "").strip()
        thinking_tokens = getattr(resp, "thinking_tokens", 0) or 0
        thinking_text = (getattr(resp, "thinking_text", "") or "").strip()
        if not visible and (thinking_tokens or thinking_text):
            console.print(
                f"[yellow]THINK[/yellow] visible answer empty; "
                f"{thinking_tokens} thinking tokens "
                "(raise --max-output-tokens / --thinking-budget, or --no-thinking)"
            )
        console.print(f"Response: {_rich_escape(visible)}")
        console.print(
            f"Tokens: in={resp.input_tokens} out={resp.output_tokens} total={resp.total_tokens}"
        )
        if effort or reasoning_mode:
            console.print(
                f"Effort: {effort or 'default'}"
                + (f"  mode: {reasoning_mode}" if reasoning_mode else "")
            )
        if getattr(resp, "reasoning_request", None):
            console.print(f"Reasoning request: {resp.reasoning_request}")
        if resp.thinking_tokens:
            console.print(f"Thinking tokens: {resp.thinking_tokens}")
        if resp.cache_read_tokens or resp.cache_write_tokens:
            console.print(
                f"Cache tokens: read={resp.cache_read_tokens} write={resp.cache_write_tokens}"
            )
        console.print(f"Latency: {resp.latency_ms:.0f}ms")
        console.print(f"Cost: ${resp.estimated_cost_usd:.6f}")
        if resp.tokens_per_second is not None:
            console.print(f"Throughput: {resp.tokens_per_second:.1f} tok/s ({resp.tps_basis})")

    run_async(_test(), prov)


@click.command()
@click.argument("shell", type=click.Choice(["bash", "zsh", "fish"]))
def completion(shell: str) -> None:
    """Print shell tab-completion script. Example: eval \"$(atomics completion zsh)\"."""
    from click.shell_completion import get_completion_class

    cls = get_completion_class(shell)
    if cls is None:
        console = Console()
        console.print(f"[red]No completion support for shell: {shell}[/red]")
        sys.exit(1)
    root = click.get_current_context().find_root().command
    comp = cls(root, {}, "atomics", "_ATOMICS_COMPLETE")
    click.echo(comp.source())
