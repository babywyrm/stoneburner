"""Environment diagnostics for macOS and Linux."""

from __future__ import annotations

import importlib.util
import platform
import shutil
import sqlite3
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rich.console import Console
from rich.markup import escape

from atomics.config import AtomicsSettings, load_settings
from atomics.paths import default_data_dir, default_db_path
from atomics.scheduler.cron import detect_best_scheduler

if TYPE_CHECKING:
    import httpx


def _doctor_get(
    url: str,
    *,
    timeout: float = 5.0,
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Issue a redirect-free, DNS-pinned GET for doctor diagnostics."""
    import httpx

    from atomics.validation import safe_httpx_transport

    with httpx.Client(
        timeout=timeout,
        follow_redirects=False,
        transport=safe_httpx_transport(),
    ) as client:
        return client.get(url, headers=headers)


@dataclass(frozen=True)
class NextStep:
    """One command a healthy install should run next. Never carries secrets."""

    command: str
    reason: str


def suggest_next_step(
    *,
    errors: int,
    ollama_reachable: bool,
    has_claude_key: bool,
    inference_backend: str | None = None,
    inference_url: str | None = None,
    inference_model: str | None = None,
) -> NextStep | None:
    """Pick a first-run command from what doctor already observed.

    inference.env backend wins: a vLLM box should not be told to hit Ollama.
    Else Ollama if it answers. Claude key is the fallback. Blocking errors
    suppress the suggestion. The default provider is not changed.
    """
    if errors:
        return None
    if (inference_backend or "").strip().lower() == "vllm":
        parts = ["atomics provider-test --provider vllm --no-thinking"]
        url = (inference_url or "").strip()
        model = (inference_model or "").strip()
        if url:
            parts.append(f"--vllm-host {url}")
        if model:
            parts.append(f"-m {model}")
        return NextStep(
            command=" ".join(parts),
            reason="inference.env backend is vllm.",
        )
    if ollama_reachable:
        return NextStep(
            command="atomics provider-test --provider ollama --no-thinking",
            reason="Ollama is reachable. --effort low is the native think dial.",
        )
    if has_claude_key:
        return NextStep(
            command="atomics provider-test",
            reason="Claude key is set. Default provider is Claude.",
        )
    return NextStep(
        command="atomics provider-test --provider ollama --no-thinking",
        reason="No cloud key. Start Ollama on http://localhost:11434, then run this.",
    )


def _warn_env_shadows_keychain(console: Console) -> None:
    """Env wins over keychain. Say so when both exist and disagree. Never print values."""
    import os

    from atomics.secrets import get_secret

    for name in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "TOGETHER_API_KEY",
        "GEMINI_API_KEY",
        "ATOMICS_VLLM_API_KEY",
    ):
        env_val = os.environ.get(name) or ""
        stored = get_secret(name) or ""
        if env_val and stored and env_val != stored:
            console.print(
                f"[yellow]{name}[/yellow] in the environment shadows the keychain (env wins)"
            )


def _probe_vllm_gateway(console: Console, settings: AtomicsSettings, url: str) -> None:
    """Reach a vllm control-file gateway. Never print the bearer or listing args."""
    from atomics.inference import load_control_file, overlay_vllm_api_key
    from atomics.validation import validate_endpoint_url

    try:
        base = validate_endpoint_url(url, label="INFERENCE_URL")
    except ValueError:
        console.print("[yellow]vLLM[/yellow] endpoint unusable")
        return
    key = overlay_vllm_api_key(
        settings_key=settings.vllm_api_key,
        target=load_control_file(),
    )
    headers = {"Authorization": f"Bearer {key}"} if key else None
    try:
        response = _doctor_get(
            f"{base.rstrip('/')}/models",
            timeout=5,
            headers=headers,
        )
        if response.status_code == 401:
            console.print(
                "[yellow]vLLM[/yellow] listing returned 401; set "
                "ATOMICS_VLLM_API_KEY or INFERENCE_API_KEY"
            )
            return
        response.raise_for_status()
        payload = response.json()
        data = payload.get("data", []) if isinstance(payload, dict) else []
        names = [
            str(entry.get("id", ""))
            for entry in data[:5]
            if isinstance(entry, dict) and entry.get("id")
        ]
        listed = f": {', '.join(escape(name) for name in names)}" if names else ""
        console.print(f"[green]vLLM[/green] reachable — {len(data)} model(s){listed}")
    except Exception:
        console.print("[yellow]vLLM[/yellow] not reachable")


def _warn_cpu_offload(console: Console, ollama_host: str) -> None:
    """Name each loaded model not fully in VRAM: a GPU run on CPU is hours slower."""
    from atomics.benchmark.labcompare import vram_fit_from_ps

    try:
        ps = _doctor_get(f"{ollama_host.rstrip('/')}/api/ps", timeout=5).json()
        loaded = [str(m["name"]) for m in ps.get("models", [])]
    except Exception:
        return
    for name in loaded:
        fit, _ = vram_fit_from_ps(ps, name)
        if fit is not None and fit < 1:
            console.print(
                f"[yellow]Ollama[/yellow] {escape(name)} loaded {fit:.0%} in VRAM; "
                "the rest runs on CPU"
            )


def run_doctor(settings: AtomicsSettings | None = None) -> int:
    """Print diagnostics. Returns 0 if healthy, 1 if blocking issues."""
    console = Console()
    settings = load_settings() if settings is None else settings
    errors = 0

    v = sys.version_info
    major, minor, micro = v[0], v[1], v[2]
    if (major, minor) < (3, 11):
        console.print(f"[red]Python 3.11+ required; found {major}.{minor}[/red]")
        errors += 1
    else:
        console.print(f"[green]Python {major}.{minor}.{micro}[/green] OK")

    console.print(f"[dim]Platform:[/dim] {platform.system()} ({platform.machine()})")

    db_path = settings.db_path
    console.print(f"[dim]Database path:[/dim] {db_path.resolve()}")
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.execute("SELECT 1")
        conn.close()
        console.print("[green]SQLite database[/green] OK (readable / creatable)")
    except OSError as exc:
        console.print(f"[red]Database path not usable:[/red] {exc}")
        errors += 1

    if settings.anthropic_api_key:
        console.print("[green]ANTHROPIC_API_KEY[/green] set")
    else:
        console.print("[yellow]ANTHROPIC_API_KEY[/yellow] not set (optional; needed for Claude)")

    if settings.openai_api_key:
        console.print("[green]OPENAI_API_KEY[/green] set")
    else:
        console.print("[yellow]OPENAI_API_KEY[/yellow] not set (optional; needed for OpenAI)")

    if importlib.util.find_spec("anthropic") is not None:
        console.print("[green]anthropic[/green] SDK available (Claude)")
    else:
        console.print(
            "[yellow]anthropic[/yellow] SDK not installed (optional; uv sync --extra claude)"
        )

    if importlib.util.find_spec("openai") is not None:
        console.print("[green]openai[/green] SDK available (OpenAI / Codex)")
    else:
        console.print(
            "[yellow]openai[/yellow] SDK not installed (optional; uv sync --extra openai)"
        )

    if importlib.util.find_spec("boto3") is not None:
        console.print("[green]boto3[/green] available (Bedrock)")
        try:
            import boto3

            sts = boto3.client("sts")
            sts.get_caller_identity()
            console.print("[green]AWS credentials[/green] valid")
        except Exception:
            console.print(
                "[yellow]AWS credentials[/yellow] not configured or invalid "
                "(check AWS_ACCESS_KEY_ID / AWS_PROFILE)"
            )
    else:
        console.print("[yellow]boto3[/yellow] not installed (optional; needed for Bedrock)")

    from atomics.inference import inspect_control_file
    from atomics.validation import validate_endpoint_url

    view = inspect_control_file()
    next_url: str | None = None
    if view is None:
        console.print(
            "[dim]inference.env:[/dim] not found "
            "(optional; $INFERENCE_ENV or /etc/agentic/inference.env)"
        )
    else:
        shown_url = view.url
        if view.url:
            try:
                shown_url = validate_endpoint_url(view.url, label="INFERENCE_URL")
                next_url = shown_url
            except ValueError:
                shown_url = "unusable"
        console.print(f"[green]inference.env[/green] {escape(view.path)}")
        console.print(
            "[dim]  backend="
            f"{escape(view.backend)} url={escape(shown_url)} model={escape(view.model)}[/dim]"
        )
        if view.backend == "vllm" and view.url:
            _probe_vllm_gateway(console, settings, view.url)

    ollama_reachable = False
    try:
        ollama_host = validate_endpoint_url(settings.ollama_host, label="Ollama endpoint")
    except ValueError:
        console.print("[yellow]Ollama[/yellow] endpoint unusable")
        ollama_host = ""
    else:
        console.print(f"[dim]Ollama endpoint:[/dim] {escape(ollama_host)}")
    try:
        if not ollama_host:
            raise ValueError("unusable")
        r = _doctor_get(f"{ollama_host.rstrip('/')}/api/tags", timeout=5)
        models = r.json().get("models", [])
        names = [escape(str(m["name"])) for m in models[:5]]
        ollama_reachable = True
        console.print(
            f"[green]Ollama[/green] reachable — {len(models)} model(s): {', '.join(names)}"
        )
    except Exception:
        console.print(
            "[yellow]Ollama[/yellow] not reachable (optional; needed for --provider ollama)"
        )
    if ollama_reachable:
        _warn_cpu_offload(console, ollama_host)

    sched = detect_best_scheduler()
    console.print(f"[dim]Preferred scheduler:[/dim] [cyan]{sched}[/cyan]")
    if sched == "crontab" and not shutil.which("crontab"):
        console.print("[yellow]crontab[/yellow] binary not found on PATH")
    if sched == "systemd" and not shutil.which("systemctl"):
        console.print("[yellow]systemctl[/yellow] not found on PATH")
    if sched == "launchd" and platform.system() != "Darwin":
        console.print("[dim]launchd is normal on macOS only[/dim]")

    if platform.system() == "Linux":
        data_dir = default_data_dir()
        console.print(f"[dim]Default data dir (Linux):[/dim] {data_dir}")
        console.print(f"[dim]Default DB without ATOMICS_DB_PATH:[/dim] {default_db_path()}")

    notify_bins = (
        ("osascript", "macOS notifications"),
        ("notify-send", "Linux notifications"),
    )
    for binary, desc in notify_bins:
        if shutil.which(binary):
            console.print(f"[green]{binary}[/green] found ({desc})")

    # Keychain secrets
    from atomics.secrets import keychain_available, list_secrets

    if keychain_available():
        stored = list_secrets()
        if stored:
            console.print(
                f"[green]OS keychain:[/green] {len(stored)} secret(s) stored ({', '.join(stored)})"
            )
        else:
            console.print(
                "[dim]OS keychain: available, no secrets stored "
                "(use 'atomics secrets set' to add)[/dim]"
            )
    else:
        console.print("[yellow]OS keychain: not available (secrets fallback disabled)[/yellow]")

    _warn_env_shadows_keychain(console)

    step = suggest_next_step(
        errors=errors,
        ollama_reachable=ollama_reachable,
        has_claude_key=bool(settings.anthropic_api_key),
        inference_backend=view.backend if view is not None else None,
        inference_url=next_url,
        inference_model=view.model if view is not None else None,
    )
    if step is not None:
        console.print()
        console.print(f"[bold]Next:[/bold] {escape(step.command)}")
        console.print(f"[dim]{step.reason}[/dim]")

    return 1 if errors else 0
