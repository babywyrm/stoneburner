from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from atomics.validation import is_metadata_or_link_local_endpoint, validate_endpoint_url

# Same value as atomics.api.callers.ANONYMOUS_CALLER. Importing it would pull
# FastAPI into every CLI start through atomics.api.
ANONYMOUS_OWNER = "anonymous"
MAX_DISTRIBUTED_ITERATIONS = 1000
MAX_DISTRIBUTED_INTERVAL_SECONDS = 3600
MAX_DISTRIBUTED_TIMEOUT_SECONDS = 86_400
MAX_DISTRIBUTED_RETRIES = 10
DEFAULT_DISTRIBUTED_BUDGET_USD = 10.0
MAX_DISTRIBUTED_BUDGET_USD = 1000.0
DEFAULT_MAX_REGISTERED_WORKERS = 128
MAX_DISTRIBUTED_THINKING_BUDGET = 131_072
MAX_WORKER_LABELS = 32
MAX_WORKER_LABEL_LEN = 128
MAX_WORKER_CAPABILITIES = 32
MAX_WORKER_CAPABILITY_LEN = 64
MAX_RESULT_JSON_CHARS = 2_000_000
MAX_WORKER_ERROR_CHARS = 4_096


def _validate_label_map(value: dict[str, str], *, field_name: str) -> dict[str, str]:
    if len(value) > MAX_WORKER_LABELS:
        raise ValueError(f"{field_name} cannot exceed {MAX_WORKER_LABELS} entries")
    for key, val in value.items():
        if not key or len(key) > MAX_WORKER_LABEL_LEN or len(val) > MAX_WORKER_LABEL_LEN:
            raise ValueError(
                f"{field_name} keys must be 1..{MAX_WORKER_LABEL_LEN} chars and values "
                f"<= {MAX_WORKER_LABEL_LEN} chars"
            )
    return value


class WorkerStatus(StrEnum):
    ONLINE = "online"
    OFFLINE = "offline"
    DISABLED = "disabled"


class AssignmentStatus(StrEnum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    PARTIAL = "partial"
    COMPLETED = "completed"
    FAILED = "failed"


class JobMode(StrEnum):
    SPLIT = "split"
    FULL = "full"
    FLEET = "fleet"


class Worker(BaseModel):
    worker_id: str
    labels: dict[str, str] = Field(default_factory=dict)
    capabilities: list[str] = Field(default_factory=list)
    endpoint: str | None = None
    status: WorkerStatus = WorkerStatus.ONLINE
    last_seen_at: datetime | None = None
    registered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorkerRegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labels: dict[str, str] = Field(default_factory=dict)
    capabilities: list[str] = Field(default_factory=list)
    endpoint: str | None = None

    @field_validator("labels")
    @classmethod
    def _bounded_labels(cls, value: dict[str, str]) -> dict[str, str]:
        return _validate_label_map(value, field_name="labels")

    @field_validator("capabilities")
    @classmethod
    def _bounded_capabilities(cls, value: list[str]) -> list[str]:
        if len(value) > MAX_WORKER_CAPABILITIES:
            raise ValueError(f"capabilities cannot exceed {MAX_WORKER_CAPABILITIES} entries")
        for cap in value:
            if not cap or len(cap) > MAX_WORKER_CAPABILITY_LEN:
                raise ValueError(f"capability names must be 1..{MAX_WORKER_CAPABILITY_LEN} chars")
        return value

    @field_validator("endpoint")
    @classmethod
    def _valid_endpoint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = validate_endpoint_url(value, label="worker endpoint")
        if is_metadata_or_link_local_endpoint(cleaned, label="worker endpoint"):
            raise ValueError("worker endpoint: metadata and link-local endpoints are not allowed")
        return cleaned


class WorkerRegisterResponse(BaseModel):
    worker_id: str


class DistributedRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: JobMode = JobMode.SPLIT
    run_request: dict[str, Any] | None = None
    eval_request: dict[str, Any] | None = None
    # Retained so the API can reject it explicitly; dropping the field would
    # make Pydantic ignore it and reintroduce silent no-op targeting.
    worker_selector: dict[str, str] | None = None
    timeout_seconds: int = Field(default=600, ge=1, le=MAX_DISTRIBUTED_TIMEOUT_SECONDS)
    max_retries: int = Field(default=2, ge=0, le=MAX_DISTRIBUTED_RETRIES)

    @field_validator("worker_selector")
    @classmethod
    def _bounded_selector(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        return _validate_label_map(value, field_name="worker_selector")

    @field_validator("run_request")
    @classmethod
    def _bounded_run_request(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        out = dict(value)
        if "provider" in out and out["provider"] is not None:
            raw_prov = out["provider"]
            if not isinstance(raw_prov, str) or not raw_prov.strip():
                raise ValueError("run_request.provider must be a non-empty string")
            cleaned_prov = raw_prov.strip().lower()
            from atomics.providers.factory import PROVIDER_NAMES

            if cleaned_prov not in PROVIDER_NAMES:
                raise ValueError(
                    f"Unknown run_request.provider {raw_prov!r}. "
                    f"Expected one of: {', '.join(PROVIDER_NAMES)}"
                )
            out["provider"] = cleaned_prov
        if "iterations" in out:
            it = out["iterations"]
            if (
                isinstance(it, bool)
                or not isinstance(it, int)
                or not (1 <= it <= MAX_DISTRIBUTED_ITERATIONS)
            ):
                raise ValueError(
                    f"run_request.iterations must be an integer in 1..{MAX_DISTRIBUTED_ITERATIONS}"
                )
        if "interval" in out and out["interval"] is not None:
            iv = out["interval"]
            if (
                isinstance(iv, bool)
                or not isinstance(iv, int)
                or not (0 <= iv <= MAX_DISTRIBUTED_INTERVAL_SECONDS)
            ):
                raise ValueError(
                    "run_request.interval must be an integer in "
                    f"0..{MAX_DISTRIBUTED_INTERVAL_SECONDS}"
                )
        if "budget" in out and out["budget"] is not None:
            b = out["budget"]
            if (
                isinstance(b, bool)
                or not isinstance(b, int | float)
                or not (0 < float(b) <= MAX_DISTRIBUTED_BUDGET_USD)
            ):
                raise ValueError(
                    f"run_request.budget must be a number in (0, {MAX_DISTRIBUTED_BUDGET_USD}]"
                )
        if "thinking_budget" in out and out["thinking_budget"] is not None:
            tb = out["thinking_budget"]
            if (
                isinstance(tb, bool)
                or not isinstance(tb, int)
                or not (1 <= tb <= MAX_DISTRIBUTED_THINKING_BUDGET)
            ):
                raise ValueError(
                    "run_request.thinking_budget must be an integer in "
                    f"1..{MAX_DISTRIBUTED_THINKING_BUDGET}"
                )
        from atomics.providers.effort import EffortError, normalize_effort, normalize_reasoning_mode

        if "effort" in out and out["effort"] is not None:
            if not isinstance(out["effort"], str):
                raise ValueError("run_request.effort must be a string")
            try:
                out["effort"] = normalize_effort(out["effort"])
            except EffortError as exc:
                raise ValueError(str(exc)) from exc
        if "reasoning_mode" in out and out["reasoning_mode"] is not None:
            if not isinstance(out["reasoning_mode"], str):
                raise ValueError("run_request.reasoning_mode must be a string")
            try:
                out["reasoning_mode"] = normalize_reasoning_mode(out["reasoning_mode"])
            except EffortError as exc:
                raise ValueError(str(exc)) from exc
        return out


class DistributedJob(BaseModel):
    job_id: str
    mode: JobMode
    parent_run_id: str | None = None
    status: JobStatus = JobStatus.PENDING
    request_json: str
    summary_json: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    # Caller digest that submitted the job. Scopes reads; never serialized.
    owner: str = Field(default=ANONYMOUS_OWNER, exclude=True)


class TaskAssignment(BaseModel):
    assignment_id: str
    job_id: str
    worker_id: str | None = None
    # None: claimable by any worker (split). Set: only this worker may run it
    # (fleet), and it is never reassigned elsewhere.
    target_worker_id: str | None = None
    status: AssignmentStatus = AssignmentStatus.PENDING
    task_spec: dict[str, Any]
    result_json: str | None = None
    retry_count: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None


class TaskResultSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: AssignmentStatus
    result_json: str | None = Field(default=None, max_length=MAX_RESULT_JSON_CHARS)
    error: str | None = Field(default=None, max_length=MAX_WORKER_ERROR_CHARS)

    @field_validator("status")
    @classmethod
    def _terminal_status(cls, value: AssignmentStatus) -> AssignmentStatus:
        if value not in (AssignmentStatus.COMPLETED, AssignmentStatus.FAILED):
            raise ValueError("status must be 'completed' or 'failed'")
        return value

    @field_validator("result_json")
    @classmethod
    def _valid_result_json(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("result_json must be valid JSON") from exc
        if not isinstance(parsed, dict):
            raise ValueError("result_json must be a JSON object")
        cost_containers: list[dict[str, Any]] = [parsed]
        summary = parsed.get("summary")
        if isinstance(summary, dict):
            cost_containers.append(summary)
        for container in cost_containers:
            for field_name in ("estimated_cost_usd", "total_cost_usd"):
                if field_name not in container or container[field_name] is None:
                    continue
                raw = container[field_name]
                if (
                    isinstance(raw, bool)
                    or not isinstance(raw, int | float)
                    or not math.isfinite(raw)
                    or not (0.0 <= float(raw) <= MAX_DISTRIBUTED_BUDGET_USD)
                ):
                    raise ValueError(
                        f"result_json.{field_name} must be a finite number in "
                        f"[0, {MAX_DISTRIBUTED_BUDGET_USD}]"
                    )
        return value
