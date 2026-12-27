"""Async job management for the atomics API server."""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from atomics.api.callers import ANONYMOUS_CALLER
from atomics.api.request_log import current_request_id
from atomics.storage.repository import MetricsRepository
from atomics.validation import deny_private_egress_context, sanitize_error

logger = logging.getLogger(__name__)


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str
    kind: str
    status: JobStatus
    created_at: float
    started_at: float | None = None
    completed_at: float | None = None
    result: Any = None
    error: dict[str, Any] | None = None
    # Digest of the API key that submitted this, never the key itself. Used to
    # hold one caller to their share of capacity.
    owner: str = ANONYMOUS_CALLER
    # Correlation ID of the request that submitted this job. The request has
    # returned long before the work finishes, so this is the only thread back
    # from a failure to who asked for it.
    request_id: str = ""
    # Resolved submit payload (suite / model / host / …). Set at submit time.
    request: dict[str, Any] | None = None
    # Live counters (eval fixtures, sweep cells, stress phases, soak samples).
    progress: dict[str, Any] | None = None
    _started_mono: float | None = field(default=None, repr=False)
    _task: asyncio.Task[None] | None = field(default=None, repr=False)


class TooManyActiveJobsError(RuntimeError):
    """The server is already running its configured maximum of concurrent jobs."""


class CallerQuotaExceededError(TooManyActiveJobsError):
    """One caller is already using their share of concurrent capacity.

    A subclass so routes that catch `TooManyActiveJobsError` keep working: both
    are `429`, and the distinction is in the message the caller reads.
    """


class CallerSpendQuotaExceededError(CallerQuotaExceededError):
    """One caller has exhausted their cumulative dollar ceiling across jobs."""


class CallerJobTimeQuotaExceededError(CallerQuotaExceededError):
    """One caller has exhausted their cumulative wall-clock job-seconds ceiling."""


def _finite_nonneg(value: object) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value):
        return max(0.0, float(value))
    return 0.0


def _result_cost_usd(result: Any) -> float:
    """Extract total dollar spend from a finished job's result payload."""
    if not isinstance(result, dict):
        return 0.0
    if "total_cost_usd" in result:
        return _finite_nonneg(result.get("total_cost_usd"))
    steps = result.get("steps")
    if isinstance(steps, list):
        total = 0.0
        for step in steps:
            if not isinstance(step, dict):
                continue
            total += _finite_nonneg(step.get("cost_usd"))
            nested = step.get("result")
            if isinstance(nested, dict):
                total += _finite_nonneg(nested.get("total_cost_usd"))
        return total
    return 0.0


class JobManager:
    """In-memory async job manager.

    Job state lives in this process, so it is bounded in two directions: how
    many jobs may run at once, and how many finished jobs are kept for polling
    afterwards. Without both, a caller who submits in a loop grows the dict
    until the server dies, and every retained result holds a full run summary.

    A third bound is per caller. The global limit alone lets whoever submits
    first take every slot, so a second key gets `429` until the first caller's
    work drains — a denial of service that needs no malice, just one impatient
    script.
    """

    DEFAULT_MAX_ACTIVE = 16
    DEFAULT_MAX_RETAINED = 256
    DEFAULT_MAX_ACTIVE_PER_CALLER = 4

    def __init__(
        self,
        *,
        max_active: int = DEFAULT_MAX_ACTIVE,
        max_retained: int = DEFAULT_MAX_RETAINED,
        max_active_per_caller: int = DEFAULT_MAX_ACTIVE_PER_CALLER,
        max_spend_usd_per_caller: float | None = None,
        max_job_seconds_per_caller: float | None = None,
        db_path: Path | None = None,
        extra_active_counts: Callable[[str], tuple[int, int]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        deny_private_egress: bool = False,
    ) -> None:
        if max_active < 1:
            raise ValueError(f"max_active must be positive, got {max_active}")
        if max_retained < 1:
            raise ValueError(f"max_retained must be positive, got {max_retained}")
        if max_active_per_caller < 1:
            raise ValueError(f"max_active_per_caller must be positive, got {max_active_per_caller}")
        if max_spend_usd_per_caller is not None and (
            isinstance(max_spend_usd_per_caller, bool)
            or not math.isfinite(max_spend_usd_per_caller)
            or max_spend_usd_per_caller <= 0
        ):
            raise ValueError(
                f"max_spend_usd_per_caller must be positive, got {max_spend_usd_per_caller}"
            )
        if max_job_seconds_per_caller is not None and (
            isinstance(max_job_seconds_per_caller, bool)
            or not math.isfinite(max_job_seconds_per_caller)
            or max_job_seconds_per_caller <= 0
        ):
            raise ValueError(
                f"max_job_seconds_per_caller must be positive, got {max_job_seconds_per_caller}"
            )
        self.jobs: dict[str, Job] = {}
        self.max_active = max_active
        self.max_retained = max_retained
        self.max_active_per_caller = max_active_per_caller
        self.max_spend_usd_per_caller = max_spend_usd_per_caller
        self.max_job_seconds_per_caller = max_job_seconds_per_caller
        self._extra_active_counts = extra_active_counts
        self._clock = clock
        self._deny_private_egress = deny_private_egress
        self._caller_spend: dict[str, float] = {}
        # ponytail: per-caller job-seconds is in-process only (resets on server
        # restart, no schema bump). Move into SQLite alongside caller_spend if
        # multi-restart local-GPU accounting is ever needed.
        self._caller_job_seconds: dict[str, float] = {}
        self._repo: MetricsRepository | None = (
            MetricsRepository(db_path) if db_path is not None else None
        )

    def close(self) -> None:
        """Close the backing SQLite repository when durable spend tracking is enabled."""
        if self._repo is not None:
            self._repo.close()
            self._repo = None

    @staticmethod
    def _is_active(job: Job) -> bool:
        return job.status in (JobStatus.PENDING, JobStatus.RUNNING)

    @property
    def active_count(self) -> int:
        return sum(1 for job in self.jobs.values() if self._is_active(job))

    def list_jobs(self) -> list[Job]:
        """Current jobs, newest first. Retention still applies."""
        return sorted(
            self.jobs.values(),
            key=lambda job: job.created_at,
            reverse=True,
        )

    def active_count_for(self, owner: str) -> int:
        """Concurrent jobs currently held by one caller."""
        return sum(1 for job in self.jobs.values() if job.owner == owner and self._is_active(job))

    def caller_spend_usd(self, owner: str) -> float:
        """Cumulative USD spent by one caller across jobs (SQLite-backed when configured)."""
        if self._repo is not None:
            return self._repo.get_caller_spend(owner)
        return round(self._caller_spend.get(owner, 0.0), 6)

    def record_spend(self, owner: str, cost_usd: float) -> float:
        """Record positive finite USD spend against `owner` and return their cumulative total."""
        cost = _finite_nonneg(cost_usd)
        if cost <= 0.0:
            return self.caller_spend_usd(owner)
        if self._repo is not None:
            return self._repo.record_caller_spend(owner, cost)
        self._caller_spend[owner] = self._caller_spend.get(owner, 0.0) + cost
        return round(self._caller_spend[owner], 6)

    def check_caller_spend(self, owner: str) -> None:
        """Raise CallerSpendQuotaExceededError when `owner` has reached their spend ceiling."""
        if self.max_spend_usd_per_caller is None:
            return
        spent = self.caller_spend_usd(owner)
        if spent >= self.max_spend_usd_per_caller:
            raise CallerSpendQuotaExceededError(
                f"caller has spent ${spent:.4f} "
                f"(per-caller spend limit ${self.max_spend_usd_per_caller:.2f})"
            )

    def caller_job_seconds(self, owner: str) -> float:
        """Cumulative wall-clock job seconds used by `owner`, including in-flight jobs."""
        total = self._caller_job_seconds.get(owner, 0.0)
        now = self._clock()
        for job in self.jobs.values():
            if (
                job.owner == owner
                and job.status is JobStatus.RUNNING
                and job._started_mono is not None
            ):
                total += max(0.0, now - job._started_mono)
        return round(total, 3)

    def record_job_seconds(self, owner: str, seconds: float) -> float:
        """Record positive finite wall-clock seconds against `owner` and return their total."""
        dur = _finite_nonneg(seconds)
        if dur > 0.0:
            self._caller_job_seconds[owner] = self._caller_job_seconds.get(owner, 0.0) + dur
        return self.caller_job_seconds(owner)

    def check_caller_job_time(self, owner: str) -> None:
        """Raise CallerJobTimeQuotaExceededError when `owner` has reached their job-time cap."""
        if self.max_job_seconds_per_caller is None:
            return
        used = self.caller_job_seconds(owner)
        if used >= self.max_job_seconds_per_caller:
            raise CallerJobTimeQuotaExceededError(
                f"caller has used {used:.1f}s of job time "
                f"(per-caller job-time limit {self.max_job_seconds_per_caller:.1f}s)"
            )

    def check_caller_quotas(self, owner: str) -> None:
        """Check cumulative per-caller spend and wall-clock job-time ceilings."""
        self.check_caller_spend(owner)
        self.check_caller_job_time(owner)

    async def submit(
        self,
        kind: str,
        work: Callable[[str], Awaitable[Any]],
        *,
        owner: str = ANONYMOUS_CALLER,
        request: dict[str, Any] | None = None,
        progress: dict[str, Any] | None = None,
    ) -> str:
        extra_total, extra_caller = (
            self._extra_active_counts(owner) if self._extra_active_counts is not None else (0, 0)
        )
        total_active = self.active_count + extra_total
        if total_active >= self.max_active:
            raise TooManyActiveJobsError(
                f"{total_active} jobs already running (limit {self.max_active})"
            )
        # Checked after the global limit so a busy server reports the real
        # reason rather than blaming the caller for someone else's load.
        held = self.active_count_for(owner) + extra_caller
        if held >= self.max_active_per_caller:
            raise CallerQuotaExceededError(
                f"caller already has {held} jobs running "
                f"(per-caller limit {self.max_active_per_caller})"
            )
        self.check_caller_quotas(owner)
        job_id = uuid.uuid4().hex
        job = Job(
            job_id=job_id,
            kind=kind,
            status=JobStatus.PENDING,
            created_at=time.time(),
            owner=owner,
            request_id=current_request_id(),
            request=request,
            progress=progress,
        )
        self.jobs[job_id] = job
        logger.info(
            "job_submitted job_id=%s kind=%s caller=%s request_id=%s",
            job_id,
            kind,
            owner,
            job.request_id,
        )
        job._task = asyncio.create_task(self._run(job, work))
        return job_id

    def _evict_finished(self) -> None:
        """Drop the oldest finished jobs once retention is exceeded.

        Only finished jobs are eligible, so a burst of submissions can never
        evict work that is still running.
        """
        finished = [
            job
            for job in self.jobs.values()
            if job.status in (JobStatus.COMPLETED, JobStatus.FAILED)
        ]
        excess = len(finished) - self.max_retained
        if excess <= 0:
            return
        finished.sort(key=lambda job: job.completed_at or job.created_at)
        for job in finished[:excess]:
            del self.jobs[job.job_id]

    async def _run(
        self,
        job: Job,
        work: Callable[[str], Awaitable[Any]],
    ) -> None:
        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        job._started_mono = self._clock()
        caught_exc: BaseException | None = None
        try:
            with deny_private_egress_context(self._deny_private_egress):
                job.result = await work(job.job_id)
            job.status = JobStatus.COMPLETED
            if job.progress is not None:
                job.progress = {**job.progress, "in_flight": None}
        except asyncio.CancelledError as exc:
            caught_exc = exc
            job.error = {"type": "CancelledError", "message": "job cancelled"}
            job.status = JobStatus.FAILED
            raise
        except Exception as exc:
            caught_exc = exc
            job.error = {"type": exc.__class__.__name__, "message": sanitize_error(exc)}
            job.status = JobStatus.FAILED
        finally:
            elapsed = (
                max(0.0, self._clock() - job._started_mono)
                if job._started_mono is not None
                else 0.0
            )
            job._started_mono = None
            if elapsed > 0.0:
                self.record_job_seconds(job.owner, elapsed)
            cost = _result_cost_usd(job.result)
            if cost <= 0.0 and caught_exc is not None:
                cost = _finite_nonneg(getattr(caught_exc, "spent_usd", 0.0))
            if cost > 0.0:
                self.record_spend(job.owner, cost)
            job.completed_at = time.time()
            logger.info(
                "job_finished job_id=%s kind=%s caller=%s request_id=%s status=%s duration_ms=%.1f",
                job.job_id,
                job.kind,
                job.owner,
                job.request_id,
                job.status.value,
                (job.completed_at - (job.started_at or job.completed_at)) * 1000,
            )
            # Pruning on completion rather than on submit keeps the bound exact
            # and still applies once submissions stop.
            self._evict_finished()

    async def wait_for(self, job_id: str, timeout: float | None = None) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        if job._task is None or job._task.done():
            return job
        if timeout is None:
            await job._task
        elif timeout > 0:
            # asyncio.wait does not cancel the task on timeout (unlike wait_for).
            await asyncio.wait({job._task}, timeout=timeout)
        return job
