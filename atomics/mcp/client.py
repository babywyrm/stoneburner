"""HTTP client the MCP server uses to reach a running atomics API server.

The MCP server is a pure proxy, and this module is the whole of its reach into
atomics: every tool call becomes one authenticated HTTP request against
`atomics server`. Nothing here builds a provider, opens the metrics database, or
decides what a caller may spend.

That is the point. An MCP client is an LLM agent — a remote, automated caller,
not a local operator spending their own money deliberately. Routing through the
API means the agent inherits the guardrails the API already enforces: API-key
authentication, the per-eval dollar ceiling, and the bounds on iterations and
fixtures in `atomics.api.models`. Re-implementing those here would mean two
copies of a security decision, and the copy an agent talks to would be the one
nobody audits.
"""

from __future__ import annotations

import os
from types import TracebackType
from typing import Any
from urllib.parse import quote

import httpx

from atomics.validation import safe_httpx_transport, sanitize_error, validate_endpoint_url

DEFAULT_API_URL = "http://127.0.0.1:8000"
API_URL_ENV = "ATOMICS_API_URL"
API_KEY_ENV = "ATOMICS_API_KEY"
API_PREFIX = "/api/v1"

# Long enough to outlast a slow report query, short enough that an agent gets an
# error instead of hanging. Runs and evals are submitted as jobs and answered
# immediately with an id, so no tool call here waits on actual model work.
DEFAULT_TIMEOUT_SECONDS = 30.0


class AtomicsApiError(RuntimeError):
    """A request to the atomics API failed.

    Carries the HTTP status and the server's own `detail` string so a tool
    reports why it failed — unknown provider, budget exceeded, no such job —
    rather than a generic transport error. The message survives into the
    `ToolError` the MCP runtime raises, which is what the agent ultimately sees.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class AtomicsApiClient:
    """Authenticated HTTP client for one atomics API server."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_URL,
        api_key: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = validate_endpoint_url(base_url, label="api_url")
        headers = {"X-API-Key": api_key} if api_key else {}
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout,
            transport=transport if transport is not None else safe_httpx_transport(),
            follow_redirects=False,
        )

    @classmethod
    def from_env(cls, **kwargs: Any) -> AtomicsApiClient:
        """Build a client from `ATOMICS_API_URL` and `ATOMICS_API_KEY`.

        `ATOMICS_API_KEY` is the variable the CLI reference and `docs/API_SERVER.md`
        already tell operators to export for API calls, so an MCP client
        configured the same way needs no new credential.
        """
        base_url = os.environ.get(API_URL_ENV) or DEFAULT_API_URL
        api_key = os.environ.get(API_KEY_ENV) or None
        return cls(base_url, api_key, **kwargs)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> AtomicsApiClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{API_PREFIX}{path}"
        try:
            response = self._client.request(method, url, json=json, params=params)
        except httpx.ConnectError as exc:
            # By far the most likely failure, and the one whose default message
            # ("All connection attempts failed") tells an agent nothing about
            # the fix. Name the missing piece instead.
            raise AtomicsApiError(
                f"Cannot reach the atomics API at {self.base_url}. "
                "Start one with `atomics server --api-key ...`, or set ATOMICS_API_URL "
                "to point at a running server."
            ) from exc
        except httpx.HTTPError as exc:
            raise AtomicsApiError(
                f"Request to {self.base_url}{url} failed: {sanitize_error(exc)}"
            ) from exc
        return self._parse(response)

    @staticmethod
    def _path_id(value: str, *, label: str) -> str:
        if not value or value in {".", ".."}:
            raise AtomicsApiError(f"{label} must be a non-empty identifier")
        return quote(value, safe="")

    @staticmethod
    def _parse(response: httpx.Response) -> Any:
        if response.is_success:
            if not response.content:
                return {}
            try:
                return response.json()
            except ValueError:
                return {"raw": response.text}

        detail: str | None = None
        try:
            body = response.json()
        except ValueError:
            detail = response.text.strip() or None
        else:
            if isinstance(body, dict):
                raw = body.get("detail")
                detail = raw if isinstance(raw, str) else None
                if detail is None and raw is not None:
                    # FastAPI validation errors put a list of field errors here.
                    detail = str(raw)
        raise AtomicsApiError(
            detail or f"HTTP {response.status_code} from the atomics API",
            status_code=response.status_code,
        )

    def health(self) -> Any:
        """Liveness of the API server. The one endpoint that needs no key."""
        return self._request("GET", "/health")

    def submit_run(
        self,
        *,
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
        payload: dict[str, Any] = {
            "provider": provider,
            "tier": tier,
            "iterations": iterations,
            "interval": interval,
        }
        if model is not None:
            payload["model"] = model
        if thinking is not None:
            payload["thinking"] = thinking
        if effort is not None:
            payload["effort"] = effort
        if reasoning_mode is not None:
            payload["reasoning_mode"] = reasoning_mode
        if host is not None:
            payload["host"] = host
        return self._request("POST", "/runs", json=payload)

    def submit_eval(
        self,
        *,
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
        runs: int | None = None,
        channel: str | None = None,
        temperature: float | None = None,
        profile: str | None = None,
    ) -> Any:
        payload: dict[str, Any] = {"suite": suite, "provider": provider}
        if temperature is not None:
            payload["temperature"] = temperature
        if profile is not None:
            payload["profile"] = profile
        if model is not None:
            payload["model"] = model
        if host is not None:
            payload["host"] = host
        if judge_provider is not None:
            payload["judge_provider"] = judge_provider
        if judge_model is not None:
            payload["judge_model"] = judge_model
        if fixtures is not None:
            payload["fixtures"] = fixtures
        if category is not None:
            payload["category"] = category
        # Omitted rather than defaulted here so the server's DEFAULT_EVAL_BUDGET_USD
        # stays the single definition of what an unspecified budget means.
        if budget_usd is not None:
            payload["budget_usd"] = budget_usd
        if thinking is not None:
            payload["thinking"] = thinking
        if effort is not None:
            payload["effort"] = effort
        if reasoning_mode is not None:
            payload["reasoning_mode"] = reasoning_mode
        if judge_host is not None:
            payload["judge_host"] = judge_host
        if runs is not None:
            payload["runs"] = runs
        if channel is not None:
            payload["channel"] = channel
        return self._request("POST", "/evals", json=payload)

    def submit_sweep(
        self,
        *,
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
        payload: dict[str, Any] = {
            "provider": provider,
            "models": models,
            "suites": suites,
            "budget_usd": budget_usd,
            "runs": runs,
        }
        if fixtures is not None:
            payload["fixtures"] = fixtures
        if category is not None:
            payload["category"] = category
        if channel is not None:
            payload["channel"] = channel
        if temperature is not None:
            payload["temperature"] = temperature
        if judge_provider is not None:
            payload["judge_provider"] = judge_provider
        if judge_model is not None:
            payload["judge_model"] = judge_model
        if thinking is not None:
            payload["thinking"] = thinking
        if effort is not None:
            payload["effort"] = effort
        if reasoning_mode is not None:
            payload["reasoning_mode"] = reasoning_mode
        if host is not None:
            payload["host"] = host
        if judge_host is not None:
            payload["judge_host"] = judge_host
        return self._request("POST", "/sweeps", json=payload)

    def submit_battery(
        self,
        *,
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
        payload: dict[str, Any] = {
            "name": name,
            "provider": provider,
            "budget_usd": budget_usd,
        }
        if runs is not None:
            payload["runs"] = runs
        if temperature is not None:
            payload["temperature"] = temperature
        if model is not None:
            payload["model"] = model
        if judge_provider is not None:
            payload["judge_provider"] = judge_provider
        if judge_model is not None:
            payload["judge_model"] = judge_model
        if judge_host is not None:
            payload["judge_host"] = judge_host
        if host is not None:
            payload["host"] = host
        if thinking is not None:
            payload["thinking"] = thinking
        if effort is not None:
            payload["effort"] = effort
        if reasoning_mode is not None:
            payload["reasoning_mode"] = reasoning_mode
        if profile is not None:
            payload["profile"] = profile
        return self._request("POST", "/batteries", json=payload)

    def submit_stress(
        self,
        *,
        provider: str,
        model: str,
        budget_usd: float,
        max_concurrency: int = 4,
        phase_seconds: float = 10.0,
        host: str | None = None,
    ) -> Any:
        payload: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "budget_usd": budget_usd,
            "max_concurrency": max_concurrency,
            "phase_seconds": phase_seconds,
        }
        if host is not None:
            payload["host"] = host
        return self._request("POST", "/stress", json=payload)

    def submit_soak(
        self,
        *,
        provider: str,
        model: str,
        budget_usd: float,
        duration_seconds: int = 60,
        concurrency: int = 2,
        sample_interval: int = 15,
        host: str | None = None,
    ) -> Any:
        payload: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "budget_usd": budget_usd,
            "duration_seconds": duration_seconds,
            "concurrency": concurrency,
            "sample_interval": sample_interval,
        }
        if host is not None:
            payload["host"] = host
        return self._request("POST", "/soak", json=payload)

    def get_job(self, job_id: str) -> Any:
        return self._request("GET", f"/jobs/{self._path_id(job_id, label='job_id')}")

    def list_jobs(self) -> Any:
        """In-memory API jobs. The list omits `result`; poll `get_job` for that."""
        return self._request("GET", "/jobs")

    def get_run(self, run_id: str) -> Any:
        """One persisted run and its fixtures. Prompts and raw JSON are omitted."""
        return self._request("GET", f"/runs/{self._path_id(run_id, label='run_id')}")

    def trends(self, *, hours: int = 24) -> Any:
        return self._request("GET", "/reports/trends", params={"hours": hours})

    def compare(
        self,
        *,
        by: str = "provider",
        since_hours: float | None = None,
        tier: str | None = None,
        category: str | None = None,
    ) -> Any:
        params: dict[str, Any] = {"by": by}
        if since_hours is not None:
            params["since_hours"] = since_hours
        if tier is not None:
            params["tier"] = tier
        if category is not None:
            params["category"] = category
        return self._request("GET", "/compare", params=params)

    def scorecard(
        self,
        *,
        models: list[str] | None = None,
        provider: str | None = None,
        since_hours: float | None = None,
    ) -> Any:
        params: dict[str, Any] = {}
        if models:
            cleaned = [m.strip() for m in models if m.strip()]
            if cleaned:
                params["models"] = ",".join(cleaned)
        if provider is not None:
            params["provider"] = provider
        if since_hours is not None:
            params["since_hours"] = since_hours
        return self._request("GET", "/scorecard", params=params)

    def recent_runs(self, *, limit: int = 10) -> Any:
        return self._request("GET", "/reports/recent-runs", params={"limit": limit})

    def list_models(self, *, provider: str = "ollama", host: str | None = None) -> Any:
        params: dict[str, Any] = {"provider": provider}
        if host is not None:
            params["host"] = host
        return self._request("GET", "/models", params=params)

    def provider_test(
        self,
        *,
        provider: str,
        model: str | None = None,
        host: str | None = None,
        thinking: bool | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
    ) -> Any:
        payload: dict[str, Any] = {"provider": provider}
        if model is not None:
            payload["model"] = model
        if host is not None:
            payload["host"] = host
        if thinking is not None:
            payload["thinking"] = thinking
        if effort is not None:
            payload["effort"] = effort
        if reasoning_mode is not None:
            payload["reasoning_mode"] = reasoning_mode
        return self._request("POST", "/provider-test", json=payload)

    @staticmethod
    def _as_object(body: object) -> dict[str, object]:
        if isinstance(body, dict):
            return body
        return {"result": body}

    def list_workers(self) -> dict[str, object]:
        """Registered distributed workers and their heartbeat status."""
        return self._as_object(self._request("GET", "/workers"))

    def submit_distributed_run(
        self,
        *,
        mode: str = "split",
        run_request: dict[str, object] | None = None,
        eval_request: dict[str, object] | None = None,
        worker_selector: dict[str, str] | None = None,
        timeout_seconds: int | None = None,
        max_retries: int | None = None,
    ) -> dict[str, object]:
        """Submit a distributed job (`split`, `fleet`, or `full`) across workers."""
        payload: dict[str, object] = {"mode": mode}
        if run_request is not None:
            payload["run_request"] = run_request
        if eval_request is not None:
            payload["eval_request"] = eval_request
        if worker_selector is not None:
            payload["worker_selector"] = worker_selector
        if timeout_seconds is not None:
            payload["timeout_seconds"] = timeout_seconds
        if max_retries is not None:
            payload["max_retries"] = max_retries
        return self._as_object(self._request("POST", "/distributed/runs", json=payload))

    def get_distributed_run(self, job_id: str) -> dict[str, object]:
        """Fetch one distributed job and its task breakdowns."""
        return self._as_object(
            self._request("GET", f"/distributed/runs/{self._path_id(job_id, label='job_id')}")
        )

    def list_distributed_runs(self, *, limit: int = 20) -> dict[str, object]:
        """List recent distributed jobs owned by this caller."""
        return self._as_object(self._request("GET", "/distributed/runs", params={"limit": limit}))
