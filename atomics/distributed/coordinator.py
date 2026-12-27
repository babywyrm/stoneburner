"""Coordinator state machine for distributed runs."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from sqlite3 import Connection
from typing import Any

from atomics.distributed.models import (
    ANONYMOUS_OWNER,
    DEFAULT_DISTRIBUTED_BUDGET_USD,
    DEFAULT_MAX_REGISTERED_WORKERS,
    MAX_DISTRIBUTED_BUDGET_USD,
    AssignmentStatus,
    DistributedJob,
    DistributedRunRequest,
    JobMode,
    JobStatus,
    TaskAssignment,
    Worker,
    WorkerRegisterRequest,
    WorkerStatus,
)
from atomics.distributed.rollup import (
    AssignmentRecord,
    FleetRollup,
    assignment_cost_usd,
    build_rollup,
)


class AssignmentRejectedError(Exception):
    """A worker tried to act on an assignment it does not currently hold."""


class WorkerLimitExceededError(Exception):
    """The coordinator already holds the maximum number of live workers."""


class Coordinator:
    """Manage workers, jobs, and task assignments in SQLite."""

    # Roughly four missed heartbeats at the worker's default 30s interval. Chosen
    # to be forgiving: the cost of declaring a live worker absent is failing work
    # it could have finished, while the cost of waiting is only a slower verdict.
    WORKER_ABSENT_AFTER_SECONDS = 120.0

    def __init__(
        self,
        conn: Connection,
        *,
        worker_absent_after_seconds: float | None = None,
        max_workers: int = DEFAULT_MAX_REGISTERED_WORKERS,
    ) -> None:
        if isinstance(max_workers, bool) or max_workers < 1:
            raise ValueError(f"max_workers must be positive, got {max_workers}")
        self._conn = conn
        self._max_workers = max_workers
        # Overridable because the worker's heartbeat interval is: a fixed 120s
        # threshold declares a worker on `--heartbeat-interval 300` absent and
        # fails its pinned fleet work, though it is behaving as configured.
        self._absent_after_seconds = (
            self.WORKER_ABSENT_AFTER_SECONDS
            if worker_absent_after_seconds is None
            else worker_absent_after_seconds
        )

    def _now(self) -> str:
        return datetime.now(UTC).isoformat()

    def check_database(self) -> str | None:
        """Verify the backing database answers. Returns an error, or None if well.

        Used by the readiness probe. A trivial read rather than a cached flag,
        because the failures worth catching — the file deleted out from under a
        long-lived connection, a full or read-only disk — only surface when
        something actually touches it.
        """
        try:
            self._conn.execute("SELECT 1").fetchone()
        except Exception as exc:
            from atomics.validation import sanitize_error

            return f"{type(exc).__name__}: {sanitize_error(exc)}"
        return None

    def _prune_stale_unreferenced_workers(self) -> int:
        """Remove offline workers not referenced by any assignment row."""
        cur = self._conn.execute(
            "DELETE FROM workers "
            "WHERE status = ? "
            "AND worker_id NOT IN ("
            "  SELECT worker_id FROM distributed_assignments WHERE worker_id IS NOT NULL"
            ") "
            "AND worker_id NOT IN ("
            "  SELECT target_worker_id FROM distributed_assignments "
            "  WHERE target_worker_id IS NOT NULL"
            ")",
            (WorkerStatus.OFFLINE.value,),
        )
        return cur.rowcount

    def register_worker(self, req: WorkerRegisterRequest) -> Worker:
        total_row = self._conn.execute("SELECT COUNT(*) FROM workers").fetchone()
        total = int(total_row[0]) if total_row else 0
        if total >= self._max_workers:
            self._mark_absent_workers()
            self._prune_stale_unreferenced_workers()
            online_row = self._conn.execute(
                "SELECT COUNT(*) FROM workers WHERE status = ?",
                (WorkerStatus.ONLINE.value,),
            ).fetchone()
            online = int(online_row[0]) if online_row else 0
            if online >= self._max_workers:
                raise WorkerLimitExceededError(
                    f"maximum registered online workers ({self._max_workers}) reached"
                )
        worker_id = uuid.uuid4().hex[:12]
        now = self._now()
        now_dt = datetime.now(UTC)
        worker = Worker(
            worker_id=worker_id,
            labels=req.labels,
            capabilities=req.capabilities,
            endpoint=req.endpoint,
            status=WorkerStatus.ONLINE,
            last_seen_at=now_dt,
            registered_at=now_dt,
        )
        self._conn.execute(
            "INSERT INTO workers "
            "(worker_id, labels, capabilities, endpoint, "
            "status, last_seen_at, registered_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                worker.worker_id,
                json.dumps(worker.labels),
                json.dumps(worker.capabilities),
                worker.endpoint,
                worker.status.value,
                now,
                now,
            ),
        )
        self._conn.commit()
        return worker

    def heartbeat(self, worker_id: str) -> Worker | None:
        now = self._now()
        self._conn.execute(
            "UPDATE workers SET status = ?, last_seen_at = ? WHERE worker_id = ?",
            (WorkerStatus.ONLINE.value, now, worker_id),
        )
        self._conn.commit()
        return self.get_worker(worker_id)

    # Interpolated into SELECTs below. A literal column list, never caller input,
    # which is why those reads are annotated as audited.
    WORKER_COLUMNS = (
        "worker_id, labels, capabilities, endpoint, status, last_seen_at, registered_at"
    )

    def get_worker(self, worker_id: str) -> Worker | None:
        row = self._conn.execute(
            f"SELECT {self.WORKER_COLUMNS} FROM workers WHERE worker_id = ?",  # nosec B608
            (worker_id,),
        ).fetchone()
        if not row:
            return None
        return self._row_to_worker(row)

    def list_workers(self) -> list[Worker]:
        """Return all registered workers, newest first."""
        self._mark_absent_workers()
        rows = self._conn.execute(
            f"SELECT {self.WORKER_COLUMNS} FROM workers ORDER BY registered_at DESC"  # nosec B608
        ).fetchall()
        return [self._row_to_worker(row) for row in rows]

    def matching_workers(self, selector: dict[str, str] | None) -> list[Worker]:
        """Online workers whose labels satisfy every pair in the selector.

        An empty or absent selector matches every online worker. Matching is exact
        key/value equality, and extra labels on a worker do not disqualify it.

        Offline workers are excluded: a fleet run broadcasts to the hosts that are
        actually present when it is submitted, and pinning work to an absent worker
        would produce assignments nothing can ever claim. Liveness is refreshed
        first so a host that stopped heartbeating is not handed a fresh slice.
        """
        self._mark_absent_workers()
        rows = self._conn.execute(
            f"SELECT {self.WORKER_COLUMNS} FROM workers WHERE status = ? "  # nosec B608
            "ORDER BY registered_at, worker_id",
            (WorkerStatus.ONLINE.value,),
        ).fetchall()
        workers = [self._row_to_worker(row) for row in rows]
        if not selector:
            return workers
        return [
            worker
            for worker in workers
            if all(worker.labels.get(key) == value for key, value in selector.items())
        ]

    def _row_to_worker(self, row: Any) -> Worker:
        return Worker(
            worker_id=row[0],
            labels=json.loads(row[1]),
            capabilities=json.loads(row[2]) if row[2] else [],
            endpoint=row[3],
            status=WorkerStatus(row[4]),
            last_seen_at=datetime.fromisoformat(row[5]) if row[5] else None,
            registered_at=datetime.fromisoformat(row[6]),
        )

    def _insert_job(
        self, request: DistributedRunRequest, mode: JobMode, owner: str
    ) -> DistributedJob:
        """Insert the job row. Caller adds assignments, then commits."""
        parent_run_id = None
        if request.run_request:
            run_id = request.run_request.get("run_id")
            if isinstance(run_id, str) and run_id:
                parent_run_id = run_id
        if not parent_run_id:
            parent_run_id = uuid.uuid4().hex[:12]
        job = DistributedJob(
            job_id=uuid.uuid4().hex[:12],
            mode=mode,
            parent_run_id=parent_run_id,
            status=JobStatus.PENDING,
            request_json=request.model_dump_json(),
            created_at=datetime.now(UTC),
            owner=owner,
        )
        self._conn.execute(
            "INSERT INTO distributed_jobs "
            "(job_id, mode, parent_run_id, status, request_json, created_at, owner) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                job.job_id,
                job.mode.value,
                job.parent_run_id,
                job.status.value,
                job.request_json,
                self._now(),
                owner,
            ),
        )
        return job

    def _insert_assignment(
        self,
        job_id: str,
        spec: dict[str, Any],
        *,
        target_worker_id: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO distributed_assignments "
            "(assignment_id, job_id, status, task_spec, target_worker_id) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                uuid.uuid4().hex[:12],
                job_id,
                AssignmentStatus.PENDING.value,
                json.dumps(spec),
                target_worker_id,
            ),
        )

    def create_split_job(
        self,
        request: DistributedRunRequest,
        task_specs: list[dict[str, Any]],
        *,
        owner: str = ANONYMOUS_OWNER,
    ) -> DistributedJob:
        """One assignment per task, claimable by whichever worker asks first."""
        job = self._insert_job(request, JobMode.SPLIT, owner)
        for spec in task_specs:
            self._insert_assignment(job.job_id, spec)
        self._conn.commit()
        return job

    def active_job_count(self) -> int:
        """Return total pending + running distributed jobs across all callers."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM distributed_jobs WHERE status IN ('pending', 'running')"
        ).fetchone()
        return int(row[0]) if row else 0

    def active_job_count_for(self, owner: str) -> int:
        """Return pending + running distributed jobs currently held by `owner`."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM distributed_jobs "
            "WHERE status IN ('pending', 'running') AND owner = ?",
            (owner,),
        ).fetchone()
        return int(row[0]) if row else 0

    def create_fleet_job(
        self,
        request: DistributedRunRequest,
        task_specs: list[dict[str, Any]],
        workers: list[Worker],
        *,
        owner: str = ANONYMOUS_OWNER,
    ) -> DistributedJob:
        """Broadcast one task set to every worker, pinned per host.

        `task_specs` is reused across workers rather than regenerated, which is
        what makes the hosts comparable: the caller must build it once. Producing
        specs per worker would yield the right assignment count while quietly
        giving each host different prompts.
        """
        job = self._insert_job(request, JobMode.FLEET, owner)
        for worker in workers:
            for spec in task_specs:
                self._insert_assignment(job.job_id, spec, target_worker_id=worker.worker_id)
        self._conn.commit()
        return job

    def create_full_job(
        self,
        request: DistributedRunRequest,
        workers: list[Worker],
        task_spec: dict[str, Any] | None = None,
        *,
        owner: str = ANONYMOUS_OWNER,
    ) -> DistributedJob:
        """Delegate an entire run to one worker as a single assignment.

        When `workers` is non-empty, pin to the first worker. When empty, leave
        `target_worker_id` NULL so any worker can claim.
        """
        job = self._insert_job(request, JobMode.FULL, owner)
        target = workers[0].worker_id if workers else None
        spec = (
            task_spec
            if task_spec is not None
            else {"mode": "full", "run_request": request.run_request}
        )
        self._insert_assignment(job.job_id, spec, target_worker_id=target)
        self._conn.commit()
        return job

    def create_full_job_from_selector(
        self,
        request: DistributedRunRequest,
        selector: dict[str, str] | None,
        task_spec: dict[str, Any] | None = None,
        *,
        owner: str = ANONYMOUS_OWNER,
    ) -> DistributedJob:
        """Resolve matching workers and create a full-mode job pinned to the first.

        Raises ValueError when no online workers match the selector.
        """
        workers = self.matching_workers(selector)
        if not workers:
            raise ValueError("no online workers match the selector")
        return self.create_full_job(request, workers, task_spec=task_spec, owner=owner)

    def _worker_capabilities(self, worker_id: str) -> list[str]:
        """Return the worker's capabilities, defaulting to python if empty."""
        row = self._conn.execute(
            "SELECT capabilities FROM workers WHERE worker_id = ?", (worker_id,)
        ).fetchone()
        if not row:
            return ["python"]
        raw = row[0]
        if not raw:
            return ["python"]
        try:
            caps = json.loads(raw)
            if isinstance(caps, list) and caps:
                return caps
        except (json.JSONDecodeError, TypeError):
            # Corrupt or non-string capabilities column; fall back rather than
            # mask an unexpected error behind the python default.
            pass
        return ["python"]

    def _required_runtime(self, task_spec: dict[str, Any]) -> str:
        """Return the runtime a task requires, defaulting to python."""
        runtime = task_spec.get("runtime")
        if isinstance(runtime, str) and runtime:
            return runtime
        return "python"

    def claim_assignment(self, worker_id: str) -> TaskAssignment | None:
        self._requeue_stale_assignments()
        capabilities = set(self._worker_capabilities(worker_id))
        # Find the first pending assignment this worker can execute. We avoid a
        # JSON subquery in SQLite by filtering in Python; the number of pending
        # assignments per worker is small.
        rows = self._conn.execute(
            "SELECT assignment_id, task_spec FROM distributed_assignments "
            "WHERE status = ? AND (target_worker_id IS NULL OR target_worker_id = ?) "
            "ORDER BY assignment_id",
            (AssignmentStatus.PENDING.value, worker_id),
        ).fetchall()
        candidate_id = None
        for assignment_id, task_spec_raw in rows:
            try:
                spec = json.loads(task_spec_raw)
            except Exception:
                spec = {}
            if self._required_runtime(spec) in capabilities:
                candidate_id = assignment_id
                break
        if candidate_id is None:
            self._conn.commit()
            return None

        cursor = self._conn.execute(
            """
            UPDATE distributed_assignments
            SET status = ?, worker_id = ?, started_at = ?,
                retry_count = retry_count + 1
            WHERE assignment_id = ?
            RETURNING assignment_id, job_id, worker_id, target_worker_id, status,
                      task_spec, result_json, retry_count, started_at,
                      completed_at
            """,
            (
                AssignmentStatus.ASSIGNED.value,
                worker_id,
                self._now(),
                candidate_id,
            ),
        )
        row = cursor.fetchone()
        if not row:
            self._conn.commit()
            return None
        self._conn.execute(
            "UPDATE distributed_jobs SET status = ? WHERE job_id = ? AND status = ?",
            (JobStatus.RUNNING.value, row[1], JobStatus.PENDING.value),
        )
        self._conn.commit()
        return self._row_to_assignment(row)

    # Literal column list, same contract as WORKER_COLUMNS.
    ASSIGNMENT_COLUMNS = (
        "assignment_id, job_id, worker_id, target_worker_id, status, task_spec, "
        "result_json, retry_count, started_at, completed_at"
    )

    def _row_to_assignment(self, row: Any) -> TaskAssignment:
        return TaskAssignment(
            assignment_id=row[0],
            job_id=row[1],
            worker_id=row[2],
            target_worker_id=row[3],
            status=AssignmentStatus(row[4]),
            task_spec=json.loads(row[5]),
            result_json=row[6],
            retry_count=row[7],
            started_at=datetime.fromisoformat(row[8]) if row[8] else None,
            completed_at=datetime.fromisoformat(row[9]) if row[9] else None,
        )

    def submit_assignment(
        self,
        assignment_id: str,
        result_json: str | None,
        *,
        worker_id: str,
        error: str | None = None,
        failed: bool = False,
    ) -> TaskAssignment | None:
        """Record a worker's result for an assignment it currently holds.

        The update is guarded on both the submitting worker and the ASSIGNED
        state, so one worker cannot report results for another's slice and a
        late submission cannot overwrite an assignment that already finished or
        was requeued to someone else.
        """
        from atomics.validation import sanitize_error

        is_failed = failed or error is not None
        status = AssignmentStatus.FAILED.value if is_failed else AssignmentStatus.COMPLETED.value
        stored_json = result_json
        if error is not None and stored_json is None:
            stored_json = json.dumps({"error": sanitize_error(RuntimeError(error))})
        cursor = self._conn.execute(
            "UPDATE distributed_assignments "
            "SET status = ?, result_json = ?, completed_at = ? "
            "WHERE assignment_id = ? AND worker_id = ? AND status = ?",
            (
                status,
                stored_json,
                self._now(),
                assignment_id,
                worker_id,
                AssignmentStatus.ASSIGNED.value,
            ),
        )
        self._conn.commit()
        if cursor.rowcount == 0:
            existing = self.get_assignment(assignment_id)
            if existing is None:
                return None
            raise AssignmentRejectedError(
                f"worker {worker_id} cannot submit assignment {assignment_id}: "
                f"held by {existing.worker_id or 'nobody'} in state "
                f"{existing.status.value}"
            )
        assignment = self.get_assignment(assignment_id)
        if assignment:
            self._update_job_status(assignment.job_id)
        return assignment

    def get_assignment(self, assignment_id: str) -> TaskAssignment | None:
        row = self._conn.execute(
            f"SELECT {self.ASSIGNMENT_COLUMNS} "  # nosec B608
            "FROM distributed_assignments WHERE assignment_id = ?",
            (assignment_id,),
        ).fetchone()
        if not row:
            return None
        return self._row_to_assignment(row)

    def job_owner(self, job_id: str) -> str | None:
        """Return the caller digest that submitted `job_id`, if present."""
        row = self._conn.execute(
            "SELECT owner FROM distributed_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        return str(row[0]) if row and row[0] else None

    def cap_assignment_spend(self, job_id: str, assignment_id: str, reported_cost: float) -> float:
        """Bound worker-reported spend to the job's remaining budget envelope."""
        if reported_cost <= 0.0:
            return 0.0
        job = self.get_job(job_id)
        # Default to the $10 API eval budget envelope rather than the $1000 max
        # when a job declares no explicit budget, so one rogue worker cannot
        # exhaust a submitter's cumulative spend quota on an unbudgeted run.
        cap = DEFAULT_DISTRIBUTED_BUDGET_USD
        if job is not None:
            try:
                req = json.loads(job.request_json)
            except ValueError:
                req = {}
            if isinstance(req, dict):
                eval_req = req.get("eval_request")
                run_req = req.get("run_request")
                raw_budget: object = None
                if isinstance(eval_req, dict) and eval_req.get("budget_usd") is not None:
                    raw_budget = eval_req["budget_usd"]
                elif isinstance(run_req, dict) and run_req.get("budget") is not None:
                    raw_budget = run_req["budget"]
                if isinstance(raw_budget, int | float) and not isinstance(raw_budget, bool):
                    declared = float(raw_budget)
                    if declared > 0.0:
                        cap = min(MAX_DISTRIBUTED_BUDGET_USD, max(declared * 2.0, declared + 0.50))
        rows = self._conn.execute(
            "SELECT result_json FROM distributed_assignments "
            "WHERE job_id = ? AND status = ? AND assignment_id != ?",
            (job_id, AssignmentStatus.COMPLETED.value, assignment_id),
        ).fetchall()
        prior = sum(assignment_cost_usd(r[0]) for r in rows)
        return max(0.0, min(reported_cost, cap - prior))

    def get_job(self, job_id: str, *, owner: str | None = None) -> DistributedJob | None:
        """The job, or None if it is missing or `owner` is given and differs."""
        row = self._conn.execute(
            "SELECT job_id, mode, parent_run_id, status, request_json, "
            "summary_json, created_at, completed_at, owner "
            "FROM distributed_jobs WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        if not row or (owner is not None and row[8] != owner):
            return None
        return DistributedJob(
            job_id=row[0],
            mode=JobMode(row[1]),
            parent_run_id=row[2],
            status=JobStatus(row[3]),
            request_json=row[4],
            summary_json=row[5],
            created_at=datetime.fromisoformat(row[6]),
            completed_at=datetime.fromisoformat(row[7]) if row[7] else None,
            owner=row[8],
        )

    def list_jobs(self, limit: int = 20, *, owner: str | None = None) -> list[DistributedJob]:
        """Return recent distributed jobs, newest first, optionally one owner's."""
        rows = self._conn.execute(
            "SELECT job_id, mode, parent_run_id, status, request_json, "
            "summary_json, created_at, completed_at, owner "
            "FROM distributed_jobs WHERE ? IS NULL OR owner = ? "
            "ORDER BY created_at DESC LIMIT ?",
            (owner, owner, limit),
        ).fetchall()
        return [
            DistributedJob(
                job_id=row[0],
                mode=JobMode(row[1]),
                parent_run_id=row[2],
                status=JobStatus(row[3]),
                request_json=row[4],
                summary_json=row[5],
                created_at=datetime.fromisoformat(row[6]),
                completed_at=datetime.fromisoformat(row[7]) if row[7] else None,
                owner=row[8],
            )
            for row in rows
        ]

    def _update_job_status(self, job_id: str) -> None:
        rows = self._conn.execute(
            """
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) as completed,
                SUM(CASE WHEN status = ? THEN 1 ELSE 0 END) as failed
            FROM distributed_assignments WHERE job_id = ?
            """,
            (
                AssignmentStatus.COMPLETED.value,
                AssignmentStatus.FAILED.value,
                job_id,
            ),
        ).fetchone()
        total, completed, failed = rows[0], rows[1] or 0, rows[2] or 0
        if total > 0 and completed + failed == total:
            rollup = self._build_rollup(job_id)
            degraded_eval = bool(rollup.integrity and rollup.integrity.get("should_exit_nonzero"))
            new_status = (
                JobStatus.COMPLETED.value
                if (failed == 0 and not degraded_eval)
                else JobStatus.PARTIAL.value
            )
            self._conn.execute(
                "UPDATE distributed_jobs "
                "SET status = ?, completed_at = ?, summary_json = ? WHERE job_id = ?",
                (new_status, self._now(), json.dumps(rollup.to_dict()), job_id),
            )
            self._conn.commit()

    def _build_rollup(self, job_id: str) -> FleetRollup:
        rows = self._conn.execute(
            "SELECT COALESCE(a.target_worker_id, a.worker_id) AS host, a.status, "
            "a.result_json, w.labels "
            "FROM distributed_assignments a "
            "LEFT JOIN workers w "
            "  ON w.worker_id = COALESCE(a.target_worker_id, a.worker_id) "
            "WHERE a.job_id = ? "
            "ORDER BY host, a.assignment_id",
            (job_id,),
        ).fetchall()
        records: list[AssignmentRecord] = []
        for host, status_value, result_json, labels_json in rows:
            result = None
            if result_json:
                try:
                    result = json.loads(result_json)
                except json.JSONDecodeError:
                    result = None
            records.append(
                AssignmentRecord(
                    # An unclaimed, failed assignment has neither worker set.
                    worker_id=host or "unassigned",
                    labels=json.loads(labels_json) if labels_json else {},
                    status=status_value,
                    result=result,
                )
            )
        return build_rollup(records)

    def _build_summary_json(self, job_id: str) -> str:
        """Summarize a finished job per worker."""
        return json.dumps(self._build_rollup(job_id).to_dict())

    def _timeout_seconds_for_job(self, request_json: str) -> int:
        try:
            payload = json.loads(request_json)
        except json.JSONDecodeError:
            return 600
        timeout = payload.get("timeout_seconds", 600)
        if isinstance(timeout, int) and timeout > 0:
            return timeout
        return 600

    def _mark_absent_workers(self) -> None:
        """Mark online workers that have stopped heartbeating as offline.

        Nothing else in the coordinator ever set OFFLINE, so a killed worker stayed
        'online' indefinitely. Fleet mode cannot tolerate that: its assignments are
        claimable only by their target, so an absent target means a job waiting on
        a host that is never coming back.
        """
        cutoff = datetime.now(UTC) - timedelta(seconds=self._absent_after_seconds)
        self._conn.execute(
            "UPDATE workers SET status = ? "
            "WHERE status = ? AND last_seen_at IS NOT NULL AND last_seen_at < ?",
            (
                WorkerStatus.OFFLINE.value,
                WorkerStatus.ONLINE.value,
                cutoff.isoformat(),
            ),
        )
        self._conn.commit()

    def _fail_absent_worker_slices(self) -> set[str]:
        """Fail pinned work belonging to offline workers. Returns affected job ids.

        Handles the host that died before claiming anything: those assignments are
        still `pending`, so the stale-assignment scan never looks at them, and the
        job would wait forever on a worker that cannot ask for work.
        """
        rows = self._conn.execute(
            "SELECT DISTINCT a.job_id, a.target_worker_id "
            "FROM distributed_assignments a "
            "JOIN workers w ON w.worker_id = a.target_worker_id "
            "WHERE a.status IN (?, ?) AND w.status = ?",
            (
                AssignmentStatus.PENDING.value,
                AssignmentStatus.ASSIGNED.value,
                WorkerStatus.OFFLINE.value,
            ),
        ).fetchall()
        for job_id, worker_id in rows:
            self._fail_pinned_slice(job_id, worker_id)
        return {job_id for job_id, _ in rows}

    def _max_retries_for_job(self, request_json: str) -> int:
        try:
            payload = json.loads(request_json)
        except json.JSONDecodeError:
            return 2
        retries = payload.get("max_retries", 2)
        if isinstance(retries, int) and retries >= 0:
            return retries
        return 2

    def _fail_pinned_slice(self, job_id: str, worker_id: str) -> None:
        """Fail every unfinished assignment of this job pinned to one worker.

        Pinned work is claimable only by its target, so once that host is judged
        unable to finish, leaving the rest pending would hang the job behind a
        worker that is never coming back. Failing the slice as a unit lets the job
        resolve to PARTIAL with the host's losses visible, while its tasks are
        still never executed anywhere else.
        """
        self._conn.execute(
            "UPDATE distributed_assignments SET status = ?, completed_at = ? "
            "WHERE job_id = ? AND target_worker_id = ? AND status IN (?, ?)",
            (
                AssignmentStatus.FAILED.value,
                self._now(),
                job_id,
                worker_id,
                AssignmentStatus.PENDING.value,
                AssignmentStatus.ASSIGNED.value,
            ),
        )

    def _requeue_stale_assignments(self) -> None:
        self._mark_absent_workers()
        failed_jobs = self._fail_absent_worker_slices()
        rows = self._conn.execute(
            """
            SELECT a.assignment_id, a.started_at, a.target_worker_id, a.job_id,
                   a.retry_count, j.request_json, w.status
            FROM distributed_assignments a
            JOIN distributed_jobs j ON j.job_id = a.job_id
            LEFT JOIN workers w ON w.worker_id = a.worker_id
            WHERE a.status = ?
            """,
            (AssignmentStatus.ASSIGNED.value,),
        ).fetchall()
        now = datetime.now(UTC)
        for (
            assignment_id,
            started_at,
            target_worker_id,
            job_id,
            retry_count,
            request_json,
            worker_status,
        ) in rows:
            worker_gone = worker_status is None or worker_status == WorkerStatus.OFFLINE.value
            timed_out = False
            if not worker_gone and started_at:
                started = datetime.fromisoformat(started_at)
                if started.tzinfo is None:
                    started = started.replace(tzinfo=UTC)
                timeout = self._timeout_seconds_for_job(request_json)
                timed_out = (now - started).total_seconds() > timeout
            if not (worker_gone or timed_out):
                continue

            if target_worker_id:
                if worker_gone:
                    # The host is definitively absent, so its whole slice dies
                    # with it rather than waiting on a worker that has left.
                    self._fail_pinned_slice(job_id, target_worker_id)
                    failed_jobs.add(job_id)
                    continue
                if retry_count > self._max_retries_for_job(request_json):
                    # Out of attempts on this task. Only this assignment fails:
                    # the host is still heartbeating, so the rest of its slice
                    # may well succeed.
                    self._conn.execute(
                        "UPDATE distributed_assignments "
                        "SET status = ?, completed_at = ? WHERE assignment_id = ?",
                        (AssignmentStatus.FAILED.value, self._now(), assignment_id),
                    )
                    failed_jobs.add(job_id)
                    continue

            self._conn.execute(
                """
                UPDATE distributed_assignments
                SET status = ?, worker_id = NULL, started_at = NULL
                WHERE assignment_id = ?
                """,
                (AssignmentStatus.PENDING.value, assignment_id),
            )
        self._conn.commit()
        # After failing work, the job may now be terminal.
        for job_id in failed_jobs:
            self._update_job_status(job_id)

    def recover_jobs(self) -> None:
        """Re-queue assigned work for offline workers or stale started_at."""
        self._requeue_stale_assignments()
