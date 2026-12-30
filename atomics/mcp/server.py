"""MCP server exposing a running atomics API as tools.

Every tool here is one authenticated HTTP call to `atomics server` (see
`atomics.mcp.client`). The API owns authentication, the per-eval budget ceiling,
and async job scheduling, so an agent driving this server gets exactly the
guardrails a remote HTTP caller gets — no more, and no separate copy of them.

The tool surface is deliberately bounded by what the API already exposes.
`sweep`, `stress`, and `soak` are endpoints with required budgets and hard
caps. `probe` stays CLI-only.

Runs, evals, sweeps, and load jobs are asynchronous: submitting returns a
job id immediately and the agent polls `get_job`. `list_models` and
`provider_test` are the two short synchronous probes. Nothing else blocks
on model work.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from atomics.mcp.client import AtomicsApiClient, AtomicsApiError

P = ParamSpec("P")
R = TypeVar("R")

INSTRUCTIONS = """Evaluate and benchmark language models through a running atomics API server.

Runs, evals, sweeps, and load jobs are asynchronous. `submit_run`,
`submit_eval`, `submit_sweep`, `submit_stress`, and `submit_soak` return a
job id; poll `get_job` until its status is `completed`. Distributed worker
jobs from `submit_distributed_run` live in the coordinator ledger; poll
`get_distributed_run` (or `list_distributed_runs`) after checking `list_workers`.

Read-only tools (`health`, `list_models`, `list_jobs`, `get_job`, `get_run`,
`compare`, `recent_runs`, `trends`, `list_workers`, `get_distributed_run`,
`list_distributed_runs`) are safe to call freely. `provider_test`
spends a few tokens on a fixed probe.
`submit_run`, `submit_eval`, `submit_sweep`, `submit_battery`, `submit_stress`,
`submit_soak`, and `submit_distributed_run` spend real provider tokens and money,
so treat them as costly.
`submit_sweep`, `submit_stress`, and `submit_soak` require an explicit
`budget_usd`. Stress caps concurrency at 8 and each phase at 15s. Soak
duration is seconds, 30–300. The CLI still owns hours-long soaks.
"""

READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False)
# Submitting spends tokens and money against a real provider account. It creates
# a job rather than mutating existing data, so it is not destructive, but it is
# emphatically not read-only either.
SPENDS = ToolAnnotations(read_only_hint=False, destructive_hint=False)


def build_server(client: AtomicsApiClient | None = None) -> MCPServer:
    """Build the MCP server, optionally against a supplied API client."""
    api = client if client is not None else AtomicsApiClient.from_env()
    server: MCPServer = MCPServer(
        name="atomics",
        title="Atomics model evaluation",
        instructions=INSTRUCTIONS,
        version=_version(),
    )

    def tool(annotations: ToolAnnotations) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Register a tool whose API failure reaches the agent with its reason.

        The SDK shows the agent only a `ToolError`'s message; any other
        exception becomes a bare `Error executing tool <name>`. The API's
        `detail` (budget exceeded, unknown provider) is meant for the agent,
        so it is re-raised as one. A crash is not, and keeps the bare message.
        """

        def register(fn: Callable[P, R]) -> Callable[P, R]:
            @functools.wraps(fn)
            def call(*args: P.args, **kwargs: P.kwargs) -> R:
                try:
                    return fn(*args, **kwargs)
                except AtomicsApiError as exc:
                    raise ToolError(str(exc)) from exc

            server.tool(annotations=annotations)(call)
            return call

        return register

    @tool(READ_ONLY)
    def list_models(provider: str = "ollama", host: str | None = None) -> Any:
        """List models loaded on an Ollama or vLLM instance.

        `provider` is `ollama` or `vllm`. Pass `host` to override the server's
        configured endpoint. Does not generate and does not spend tokens.
        """
        return api.list_models(provider=provider, host=host)

    @tool(SPENDS)
    def provider_test(
        provider: str,
        model: str | None = None,
        host: str | None = None,
        thinking: bool | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
    ) -> Any:
        """Health-check a provider and generate a fixed 2+2 probe.

        Spends a few tokens. The prompt is fixed server-side. Use this after
        `list_models` to confirm a tag answers before submitting an eval.
        `effort` is the shared reasoning dial (none/minimal/low/medium/high/xhigh/max;
        aliases `xl` and `ultra`). `reasoning_mode` is OpenAI-only (`standard`/`pro`).
        """
        return api.provider_test(
            provider=provider,
            model=model,
            host=host,
            thinking=thinking,
            effort=effort,
            reasoning_mode=reasoning_mode,
        )

    @tool(READ_ONLY)
    def health() -> Any:
        """Check that the atomics API server is reachable and serving.

        Call this first when another tool reports a connection problem.
        """
        return api.health()

    @tool(SPENDS)
    def submit_run(
        provider: str,
        model: str | None = None,
        tier: str = "ez",
        iterations: int = 3,
        interval: int = 5,
        thinking: bool | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
        host: str | None = None,
    ) -> Any:
        """Start a benchmark run and return its job id immediately.

        Spends provider tokens. `provider` is a provider name such as `claude`,
        `openai`, or `ollama`; omit `model` to use that provider's default.
        `tier` selects the task difficulty profile. `effort` / `reasoning_mode`
        are the shared reasoning dial (same values as `provider_test`). `host`
        is the inference endpoint (same meaning as `submit_eval`). Poll
        `get_job` for the result.
        """
        return api.submit_run(
            provider=provider,
            model=model,
            tier=tier,
            iterations=iterations,
            interval=interval,
            thinking=thinking,
            effort=effort,
            reasoning_mode=reasoning_mode,
            host=host,
        )

    @tool(SPENDS)
    def submit_eval(
        suite: str,
        provider: str,
        model: str | None = None,
        host: str | None = None,
        judge_provider: str | None = None,
        judge_model: str | None = None,
        fixtures: list[str] | None = None,
        category: str | None = None,
        budget_usd: float | None = None,
        thinking: bool | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
        judge_host: str | None = None,
        runs: int = 1,
        channel: str | None = None,
        temperature: float | None = None,
        profile: str | None = None,
    ) -> Any:
        """Start an eval suite and return its job id immediately.

        Spends provider tokens, for the judge as well as the model under test.
        `suite` is one of `accuracy`, `rag`, `multiturn`, `adversarial`,
        `codegen`, `refusal`, `redblue`, `toolcall`, `tooluse`, or `codereview`.
        `category` is an optional comma-separated category / group alias filter
        on `adversarial`, `toolcall`, or `redblue` (CLI `--category` / `--mode`).
        `budget_usd` caps the combined spend; leave it unset to accept
        the server's default ceiling. `host` is the inference endpoint
        (same meaning as `list_models`). `judge_provider` / `judge_model` /
        `judge_host` configure the judge (defaults to `ollama`; never use the
        model under test; unused for `codegen`, `tooluse`, and `toolcall` with
        `channel='tools'`). `profile` is an optional relative
        `profiles/...` YAML path on `adversarial`, `refusal`, or `redblue`
        (CLI `--profile`). `runs` is 1–3 on `adversarial`,
        `redblue`, `refusal`, `codereview`, `toolcall`, and `tooluse` only.
        `channel` is `both`, `tools`, or `prose` on `toolcall` only (CLI
        `--channel`). `effort` / `reasoning_mode` are the shared reasoning dial
        (same values as `provider_test`). `temperature` (0–2) pins the model
        under test on `accuracy`, `adversarial`, `redblue`, `refusal`,
        `codereview`, `toolcall`, and `tooluse`; unset keeps the model's own.
        Use 0 to compare models, not for safety evidence. Poll `get_job` for
        live `request` / `progress` and growing `result.fixtures` (every suite).
        """
        return api.submit_eval(
            suite=suite,
            provider=provider,
            model=model,
            host=host,
            judge_provider=judge_provider,
            judge_model=judge_model,
            fixtures=fixtures,
            category=category,
            budget_usd=budget_usd,
            thinking=thinking,
            effort=effort,
            reasoning_mode=reasoning_mode,
            judge_host=judge_host,
            runs=runs,
            channel=channel,
            temperature=temperature,
            profile=profile,
        )

    @tool(SPENDS)
    def submit_sweep(
        provider: str,
        models: list[str],
        suites: list[str],
        budget_usd: float,
        fixtures: list[str] | None = None,
        category: str | None = None,
        channel: str | None = None,
        judge_provider: str | None = None,
        judge_model: str | None = None,
        runs: int = 1,
        thinking: bool | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
        host: str | None = None,
        judge_host: str | None = None,
        temperature: float | None = None,
    ) -> Any:
        """Start a multi-model, multi-suite campaign and return a job id.

        Spends tokens. `budget_usd` is required. Name the models — there is no
        discover-everything flag; call `list_models` first. `suites` is a list
        from `eval`, `adversarial`, `redblue`, `refusal`, `toolcall`, `tooluse`,
        `codereview`.
        Optional `category` filters `adversarial`, `toolcall`, or `redblue` by
        comma-separated category or group alias; optional `fixtures` subsets
        fixture IDs across the requested suites; optional `channel` (`both`,
        `tools`, or `prose`) selects the `toolcall` channel mode when `toolcall`
        is in `suites`.
        `runs` is 1–3. `host` is the inference endpoint (same meaning as `submit_eval`).
        `judge_provider` / `judge_model` / `judge_host` configure the judge.
        `temperature` (0–2) pins every model under test; judges stay at 0.
        Poll `get_job` until `status` is `completed`.
        """
        return api.submit_sweep(
            provider=provider,
            models=models,
            suites=suites,
            budget_usd=budget_usd,
            fixtures=fixtures,
            category=category,
            channel=channel,
            judge_provider=judge_provider,
            judge_model=judge_model,
            runs=runs,
            thinking=thinking,
            effort=effort,
            reasoning_mode=reasoning_mode,
            host=host,
            judge_host=judge_host,
            temperature=temperature,
        )

    @tool(SPENDS)
    def submit_battery(
        name: str,
        provider: str,
        budget_usd: float,
        model: str | None = None,
        judge_provider: str | None = None,
        judge_model: str | None = None,
        judge_host: str | None = None,
        host: str | None = None,
        thinking: bool | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
        runs: int | None = None,
        profile: str | None = None,
        temperature: float | None = None,
    ) -> Any:
        """Run a named battery as one job and return its job id.

        Spends tokens. `budget_usd` is required. `name` is one of the five
        batteries (`desk-pass`, `blue-capability`, `red-capability`,
        `agent-gate`, `threat-model`). provider-test runs the fixed 2+2
        probe; qa runs the fixture file or profile and a FAIL marks the
        step not-ok. archreview stays on the CLI. `thinking` / `effort`
        forward onto every step (battery default is `--no-thinking` when
        `thinking` is unset). `host` is the inference endpoint; `judge_provider` /
        `judge_model` / `judge_host` configure the judge. `runs` repeats the adversarial,
        redblue, refusal, codereview, and toolcall steps; unset keeps each step's default
        (agent-gate's toolcall step runs 3). `temperature` (0–2) pins every
        step that samples the model except a qa profile, which sets its own.
        Poll `get_job` until `status` is `completed`.
        """
        return api.submit_battery(
            name=name,
            provider=provider,
            budget_usd=budget_usd,
            model=model,
            judge_provider=judge_provider,
            judge_model=judge_model,
            judge_host=judge_host,
            host=host,
            thinking=thinking,
            effort=effort,
            reasoning_mode=reasoning_mode,
            runs=runs,
            profile=profile,
            temperature=temperature,
        )

    @tool(SPENDS)
    def submit_stress(
        provider: str,
        model: str,
        budget_usd: float,
        max_concurrency: int = 4,
        phase_seconds: float = 10.0,
        host: str | None = None,
    ) -> Any:
        """Ramp concurrency to find saturation and return a job id.

        Spends tokens. `budget_usd` is required. One named model. Concurrency
        is 1–8; each phase is at most 15 seconds. Not a hours-long CLI soak.
        `host` is the inference endpoint (same meaning as `list_models`).
        Poll `get_job` until `status` is `completed`. Live `progress` and
        growing `result.phases` appear while it runs.
        """
        return api.submit_stress(
            provider=provider,
            model=model,
            budget_usd=budget_usd,
            max_concurrency=max_concurrency,
            phase_seconds=phase_seconds,
            host=host,
        )

    @tool(SPENDS)
    def submit_soak(
        provider: str,
        model: str,
        budget_usd: float,
        duration_seconds: int = 60,
        concurrency: int = 2,
        sample_interval: int = 15,
        host: str | None = None,
    ) -> Any:
        """Hold concurrency, classify drift, and return a job id.

        Spends tokens. `budget_usd` is required. `duration_seconds` is 30–300
        (not hours). Concurrency is 1–4. Verdict is STABLE / DEGRADED /
        UNSTABLE. `host` is the inference endpoint (same meaning as
        `list_models`). Poll `get_job` until `status` is `completed`. Live
        `progress` and growing `result.samples` appear while it runs.
        """
        return api.submit_soak(
            provider=provider,
            model=model,
            budget_usd=budget_usd,
            duration_seconds=duration_seconds,
            concurrency=concurrency,
            sample_interval=sample_interval,
            host=host,
        )

    @tool(READ_ONLY)
    def get_job(job_id: str) -> Any:
        """Fetch a submitted job's status, live progress, and growing result.

        Eval jobs append `result.fixtures` as each fixture finishes (every
        suite). Sweeps grow `result.jobs`. Stress grows `result.phases`.
        Soak grows `result.samples`. Runs grow `result.task_rows`. Status
        is `completed`, not `finished`.
        """
        return api.get_job(job_id)

    @tool(READ_ONLY)
    def list_jobs() -> Any:
        """List in-memory API jobs. Results are omitted; poll `get_job` for those."""
        return api.list_jobs()

    @tool(READ_ONLY)
    def get_run(run_id: str) -> Any:
        """Fetch one persisted run and its fixtures.

        Prompts and raw JSON are omitted by the API. This is a recorded run,
        not an in-memory job — use `get_job` for a submission still in flight.
        """
        return api.get_run(run_id)

    @tool(READ_ONLY)
    def trends(hours: int = 24) -> Any:
        """Hourly token and cost series for the last `hours` (1–168)."""
        return api.trends(hours=hours)

    @tool(READ_ONLY)
    def compare(
        by: str = "provider",
        since_hours: float | None = None,
        tier: str | None = None,
        category: str | None = None,
    ) -> Any:
        """Compare recorded results, grouped by `provider` or `model`.

        Reads already-stored results, so it costs nothing and spends nothing.
        """
        return api.compare(by=by, since_hours=since_hours, tier=tier, category=category)

    @tool(READ_ONLY)
    def scorecard(
        models: list[str] | None = None,
        provider: str | None = None,
        since_hours: float | None = None,
    ) -> Any:
        """Model promotion scorecard from latest complete SQLite runs across suites.

        Reads already-stored results across toolcall, adversarial, refusal,
        tooluse, codereview, and redblue and returns Compatibility Vocabulary
        verdicts without spending tokens.
        """
        return api.scorecard(models=models, provider=provider, since_hours=since_hours)

    @tool(READ_ONLY)
    def recent_runs(limit: int = 10) -> Any:
        """List the most recent recorded runs."""
        return api.recent_runs(limit=limit)

    @tool(READ_ONLY)
    def list_workers() -> dict[str, object]:
        """List registered distributed workers, their labels, and heartbeat status."""
        return api.list_workers()

    @tool(SPENDS)
    def submit_distributed_run(
        mode: str = "split",
        run_request: dict[str, object] | None = None,
        eval_request: dict[str, object] | None = None,
        worker_selector: dict[str, str] | None = None,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
    ) -> dict[str, object]:
        """Submit a distributed job (`split`, `fleet`, or `full`) to registered workers.

        Spends tokens on worker inference endpoints. Pass either `run_request`
        (matching `submit_run` fields) or `eval_request` (matching `submit_eval`
        fields; requires `mode` `full` or `fleet`), not both. `worker_selector`
        filters workers by label (`fleet` or `full` only). Poll
        `get_distributed_run` with the returned `job_id` — distributed jobs live
        in the coordinator ledger, not `get_job`.
        """
        return api.submit_distributed_run(
            mode=mode,
            run_request=run_request,
            eval_request=eval_request,
            worker_selector=worker_selector,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )

    @tool(READ_ONLY)
    def get_distributed_run(job_id: str) -> dict[str, object]:
        """Fetch one distributed job and its per-worker task statuses."""
        return api.get_distributed_run(job_id)

    @tool(READ_ONLY)
    def list_distributed_runs(limit: int = 20) -> dict[str, object]:
        """List recent distributed jobs (`limit` 1–100) owned by this caller."""
        return api.list_distributed_runs(limit=limit)

    return server


def _version() -> str:
    """The installed atomics version, or a placeholder when unavailable.

    Reported to MCP clients as the server version. An editable checkout without
    installed metadata should still start a server rather than fail here.
    """
    try:
        from atomics import __version__

        return str(__version__)
    except Exception:  # pragma: no cover - defensive; metadata is normally present
        return "0.0.0"


def main() -> None:
    """Run the server on stdio. Entry point for `atomics mcp`."""
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
