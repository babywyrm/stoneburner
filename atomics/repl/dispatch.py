"""Run one REPL line against the session and the API client."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from atomics.mcp.client import AtomicsApiClient, AtomicsApiError
from atomics.repl.display import (
    QuietWait,
    format_compare,
    format_distributed_runs_list,
    format_get_run,
    format_jobs_list,
    format_models_list,
    format_provider_test,
    format_recent_runs,
    format_scorecard,
    format_submitted,
    format_trends,
    format_workers_list,
)
from atomics.repl.parse import ParsedLine, ParseError, parse_line
from atomics.repl.session import SESSION_KEYS, Session, SessionError
from atomics.repl.wait import wait_for_job

HELP_TEXT = """\
Session: set, show, help, exit
Read:    health, list_models, list_jobs, get_job, get_run, compare, scorecard,
         recent_runs, trends, list_workers, get_distributed_run, list_distributed_runs
Spend:   provider_test, submit_run, submit_eval, submit_sweep, submit_battery,
         submit_stress, submit_soak, submit_distributed_run
Poll:    wait [--verbose] [JOB_ID]   one-liners; --verbose adds replies
Submit:  quiet headline + job id; --verbose keeps the JSON document
Reads:   list_jobs / list_models / list_workers / list_distributed_runs /
         provider_test / get_run / recent_runs / compare / scorecard / trends are quiet;
         --verbose keeps JSON

set KEY [VALUE]   set or clear a session field
show              print the session as JSON
Verbs match MCP tools. See docs/MCP_SERVER.md and docs/REPL.md.
"""

_BOOL = frozenset({"thinking", "verbose"})
_INT = frozenset(
    {
        "iterations",
        "interval",
        "runs",
        "limit",
        "hours",
        "duration_seconds",
        "concurrency",
        "sample_interval",
        "max_concurrency",
        "timeout_seconds",
        "max_retries",
    }
)
_FLOAT = frozenset({"budget_usd", "since_hours", "phase_seconds", "temperature"})
_LIST = frozenset({"models", "suites", "fixtures"})
_JSON_OBJECT = frozenset({"run_request", "eval_request"})
_SELECTOR = frozenset({"worker_selector"})
_SESSION_FIELDS = ("provider", "model", "effort", "reasoning_mode", "host")
_QUIET_FORMATTERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "list_jobs": format_jobs_list,
    "list_models": format_models_list,
    "list_workers": format_workers_list,
    "list_distributed_runs": format_distributed_runs_list,
    "provider_test": format_provider_test,
    "recent_runs": format_recent_runs,
    "get_run": format_get_run,
    "compare": format_compare,
    "scorecard": format_scorecard,
    "trends": format_trends,
}
_QUIET_READS = frozenset(_QUIET_FORMATTERS)

# verb -> (client method name, allowed kwargs, optional positional kwarg)
_VERBS: dict[str, tuple[str, frozenset[str], str | None]] = {
    "health": ("health", frozenset(), None),
    "list_models": ("list_models", frozenset({"provider", "host"}), None),
    "list_jobs": ("list_jobs", frozenset(), None),
    "get_job": ("get_job", frozenset(), "job_id"),
    "get_run": ("get_run", frozenset(), "run_id"),
    "compare": ("compare", frozenset({"by", "since_hours", "tier", "category"}), None),
    "scorecard": ("scorecard", frozenset({"models", "provider", "since_hours"}), None),
    "recent_runs": ("recent_runs", frozenset({"limit"}), None),
    "trends": ("trends", frozenset({"hours"}), None),
    "list_workers": ("list_workers", frozenset(), None),
    "get_distributed_run": ("get_distributed_run", frozenset(), "job_id"),
    "list_distributed_runs": ("list_distributed_runs", frozenset({"limit"}), None),
    "provider_test": (
        "provider_test",
        frozenset({"provider", "model", "host", "thinking", "effort", "reasoning_mode"}),
        None,
    ),
    "submit_run": (
        "submit_run",
        frozenset(
            {
                "provider",
                "model",
                "tier",
                "iterations",
                "interval",
                "thinking",
                "effort",
                "reasoning_mode",
                "host",
            }
        ),
        None,
    ),
    "submit_eval": (
        "submit_eval",
        frozenset(
            {
                "suite",
                "provider",
                "model",
                "host",
                "judge_provider",
                "judge_model",
                "fixtures",
                "category",
                "budget_usd",
                "thinking",
                "effort",
                "reasoning_mode",
                "judge_host",
                "runs",
                "channel",
                "temperature",
                "profile",
            }
        ),
        None,
    ),
    "submit_sweep": (
        "submit_sweep",
        frozenset(
            {
                "provider",
                "models",
                "suites",
                "fixtures",
                "category",
                "channel",
                "budget_usd",
                "judge_provider",
                "judge_model",
                "runs",
                "thinking",
                "effort",
                "reasoning_mode",
                "host",
                "judge_host",
                "temperature",
            }
        ),
        None,
    ),
    "submit_battery": (
        "submit_battery",
        frozenset(
            {
                "name",
                "provider",
                "budget_usd",
                "model",
                "judge_provider",
                "judge_model",
                "judge_host",
                "host",
                "thinking",
                "effort",
                "reasoning_mode",
                "runs",
                "profile",
                "temperature",
            }
        ),
        None,
    ),
    "submit_stress": (
        "submit_stress",
        frozenset(
            {
                "provider",
                "model",
                "budget_usd",
                "max_concurrency",
                "phase_seconds",
                "host",
            }
        ),
        None,
    ),
    "submit_soak": (
        "submit_soak",
        frozenset(
            {
                "provider",
                "model",
                "budget_usd",
                "duration_seconds",
                "concurrency",
                "sample_interval",
                "host",
            }
        ),
        None,
    ),
    "submit_distributed_run": (
        "submit_distributed_run",
        frozenset(
            {
                "mode",
                "run_request",
                "eval_request",
                "worker_selector",
                "timeout_seconds",
                "max_retries",
            }
        ),
        None,
    ),
}


@dataclass
class HandleResult:
    stdout: str = ""
    stderr: str = ""
    exit_loop: bool = False
    exit_code: int = 0


def handle_line(
    line: str,
    *,
    session: Session,
    client: AtomicsApiClient,
    write: Callable[[str], object] | None = None,
) -> HandleResult:
    try:
        parsed = parse_line(line)
    except ParseError as exc:
        return HandleResult(stderr=f"{exc}\n{HELP_TEXT}")
    if parsed is None:
        return HandleResult()
    if parsed.verb == "help":
        return HandleResult(stdout=HELP_TEXT)
    if parsed.verb == "exit":
        return HandleResult(exit_loop=True)
    if parsed.verb == "show":
        return HandleResult(stdout=json.dumps(session.as_dict(), indent=2) + "\n")
    if parsed.verb == "set":
        return _set(session, parsed.args)
    if parsed.verb == "wait":
        return _wait(parsed, session=session, client=client, write=write)
    if parsed.verb in _VERBS:
        return _call_api(parsed, session=session, client=client)
    return HandleResult(stderr=f"unknown verb {parsed.verb!r}\n{HELP_TEXT}")


def _set(session: Session, args: tuple[str, ...]) -> HandleResult:
    if not args:
        return HandleResult(stderr=f"set KEY [VALUE]\nkeys: {', '.join(SESSION_KEYS)}\n")
    key, value = args[0], (args[1] if len(args) > 1 else None)
    if len(args) > 2:
        return HandleResult(stderr="set takes KEY and optional VALUE\n")
    try:
        session.set(key, value)
    except SessionError as exc:
        return HandleResult(stderr=f"{exc}\n")
    return HandleResult()


def _wait(
    parsed: ParsedLine,
    *,
    session: Session,
    client: AtomicsApiClient,
    write: Callable[[str], object] | None = None,
) -> HandleResult:
    job_id = parsed.args[0] if parsed.args else session.last_job_id
    if not job_id:
        return HandleResult(stderr="wait needs a job id; submit something first, or pass one\n")
    if len(parsed.args) > 1:
        return HandleResult(stderr="wait takes an optional JOB_ID only\n")
    unknown = sorted(set(parsed.flags) - {"verbose"})
    if unknown:
        return HandleResult(stderr="wait takes --verbose and an optional JOB_ID\n")
    verbose = False
    if "verbose" in parsed.flags:
        try:
            verbose = bool(_coerce("verbose", parsed.flags["verbose"]))
        except ValueError as exc:
            return HandleResult(stderr=f"{exc}\n")

    def emit(text: str) -> None:
        if write is not None:
            write(text)
            return
        sys.stdout.write(text)
        sys.stdout.flush()

    color = write is None and sys.stdout.isatty()
    view = QuietWait(emit, color=color, verbose=verbose)

    try:
        last = wait_for_job(
            client,
            job_id,
            sleep=time.sleep,
            on_update=view.update,
            distributed=session.is_distributed_job(job_id),
        )
    except AtomicsApiError as exc:
        return HandleResult(stderr=f"{exc}\n")
    view.finish(last)
    return HandleResult()


def _call_api(parsed: ParsedLine, *, session: Session, client: AtomicsApiClient) -> HandleResult:
    method_name, allowed, positional = _VERBS[parsed.verb]
    display_only = (
        frozenset({"verbose"})
        if parsed.verb.startswith("submit_") or parsed.verb in _QUIET_READS
        else frozenset()
    )
    unknown = sorted(set(parsed.flags) - allowed - display_only)
    if unknown:
        return HandleResult(stderr=f"unknown flag --{unknown[0]}\n{HELP_TEXT}")
    kwargs: dict[str, Any] = {}
    verbose = False
    try:
        for name, raw in parsed.flags.items():
            if name in display_only:
                if name == "verbose":
                    verbose = bool(_coerce("verbose", raw))
                continue
            kwargs[name] = _coerce(name, raw)
    except ValueError as exc:
        return HandleResult(stderr=f"{exc}\n")
    if positional is not None:
        if not parsed.args:
            return HandleResult(stderr=f"{parsed.verb} needs a {positional}\n")
        if len(parsed.args) > 1:
            return HandleResult(stderr=f"{parsed.verb} takes one {positional}\n")
        kwargs[positional] = parsed.args[0]
    elif parsed.args:
        return HandleResult(stderr=f"{parsed.verb} does not take positional arguments\n")
    for field in _SESSION_FIELDS:
        if field in allowed and field not in kwargs:
            value = getattr(session, field)
            if value is not None:
                kwargs[field] = value
    if parsed.verb == "submit_sweep" and "models" not in kwargs and session.model is not None:
        kwargs["models"] = [session.model]
    try:
        body = getattr(client, method_name)(**kwargs)
    except AtomicsApiError as exc:
        return HandleResult(stderr=f"{exc}\n")
    except TypeError as exc:
        return HandleResult(stderr=f"{exc}\n")
    if isinstance(body, dict) and body.get("job_id") and parsed.verb.startswith("submit_"):
        session.remember_job(
            str(body["job_id"]),
            distributed=(parsed.verb == "submit_distributed_run"),
        )
        if not verbose:
            return HandleResult(stdout=format_submitted(body))
    if parsed.verb in _QUIET_READS and not verbose and isinstance(body, dict):
        formatter = _QUIET_FORMATTERS.get(parsed.verb)
        if formatter is not None:
            return HandleResult(stdout=formatter(body))
    return HandleResult(stdout=json.dumps(body, indent=2) + "\n")


def _coerce(name: str, raw: str) -> Any:
    if name in _BOOL:
        lowered = raw.lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        raise ValueError(f"--{name} expects true or false")
    if name in _INT:
        return int(raw)
    if name in _FLOAT:
        return float(raw)
    if name in _LIST:
        return [part for part in (item.strip() for item in raw.split(",")) if part]
    if name in _JSON_OBJECT:
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--{name} expects a JSON object") from exc
        if not isinstance(decoded, dict):
            raise ValueError(f"--{name} expects a JSON object")
        return decoded
    if name in _SELECTOR:
        if raw.lstrip().startswith("{"):
            try:
                decoded = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "--worker_selector expects key=value pairs or a JSON object"
                ) from exc
            if not isinstance(decoded, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in decoded.items()
            ):
                raise ValueError("--worker_selector expects string key/value pairs")
            return dict(decoded)
        pairs: dict[str, str] = {}
        for item in (part.strip() for part in raw.split(",")):
            if not item:
                continue
            if "=" not in item:
                raise ValueError("--worker_selector expects key=value pairs or a JSON object")
            key, val = item.split("=", 1)
            if not key:
                raise ValueError("--worker_selector expects non-empty label keys")
            pairs[key] = val
        if not pairs:
            raise ValueError("--worker_selector expects key=value pairs or a JSON object")
        return pairs
    return raw
