"""Local smoke test: a real coordinator and real worker processes.

The pytest suite drives FastAPI's `TestClient`, which is an in-process ASGI
shim, against a `FakeProvider`. That covers the logic but proves nothing about
the pieces working as separate processes over real sockets — the first run of
this script found the fleet status table truncating every worker id to
`5b5fc...` at the default terminal width, which 1833 green tests had missed.

Two phases:

1. Happy path — auth is enforced, two workers register with labels, a fleet run
   broadcasts to both, the rollup reports per-host numbers, the table renders.
2. Host loss — a worker is killed mid-run. The coordinator must notice the
   silence, mark it offline, fail its pinned slice, and let the job resolve to
   `partial` instead of waiting forever on a host that is not coming back.

Usage: uv run python scripts/smoke_fleet.py

Needs no credentials and no model: inference is served by the OpenAI-compatible
stub in tests/. Nothing touches the real database — each phase passes an
explicit `--db-path` inside its own scratch directory.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import httpx

_T = TypeVar("_T")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
from inference_stub import (  # noqa: E402
    RecordedRequest,
    StubInferenceServer,
    ToolReply,
    default_responder,
)

ATOMICS = str(REPO / ".venv" / "bin" / "atomics")
KEY = "smoke-key-not-a-real-credential"
# A stable scratch path so a failed smoke run stays inspectable.
SCRATCH = Path("/tmp/atomics-smoke-fleet")  # nosec B108

failures: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {label}{' — ' + detail if detail else ''}")
    if not ok:
        failures.append(label)


def wait_for(
    fn: Callable[[], _T | None], timeout: float = 30.0, interval: float = 0.3
) -> _T | None:
    """Poll until `fn` returns something truthy. Returns None on timeout."""
    deadline = time.time() + timeout
    last_error: Exception | None = None
    while time.time() < deadline:
        try:
            if value := fn():
                return value
        except Exception as exc:  # noqa: BLE001 - a not-yet-listening socket
            last_error = exc
        time.sleep(interval)
    if last_error is not None:
        print(f"       (last error while waiting: {last_error!r})")
    return None


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def worker_rows(db: Path) -> list[tuple[str, str]]:
    import sqlite3

    conn = sqlite3.connect(db)
    try:
        return list(conn.execute("SELECT worker_id, status FROM workers"))
    finally:
        conn.close()


class Fleet:
    """A coordinator process plus its workers, in an isolated scratch directory."""

    def __init__(self, name: str, stub: StubInferenceServer, **server_flags: str):
        self.work = SCRATCH / name
        shutil.rmtree(self.work, ignore_errors=True)
        (self.work / "data").mkdir(parents=True)
        self.db = self.work / "data" / "atomics.db"
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.auth = {"X-API-Key": KEY}
        self.env = {
            **os.environ,
            "ATOMICS_VLLM_HOST": stub.openai_base_url,
            "ATOMICS_VLLM_MODEL": "stub-model",
        }
        self.procs: list[subprocess.Popen[bytes]] = []
        flags = [f for pair in server_flags.items() for f in pair]
        self._spawn(
            [
                ATOMICS,
                "server",
                "--api-key",
                KEY,
                "--port",
                str(self.port),
                "--db-path",
                str(self.db),
                *flags,
            ]
        )

    def _spawn(self, argv: list[str]) -> subprocess.Popen[bytes]:
        proc = subprocess.Popen(
            argv,
            cwd=self.work,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.procs.append(proc)
        return proc

    def wait_healthy(self) -> bool:
        return bool(
            wait_for(lambda: httpx.get(f"{self.url}/api/v1/health", timeout=2).status_code == 200)
        )

    def add_worker(
        self,
        *labels: str,
        heartbeat: int = 5,
        allowed_hosts: str | None = None,
    ) -> subprocess.Popen[bytes]:
        label_flags = [f for label in labels for f in ("--label", label)]
        extra = ["--allowed-hosts", allowed_hosts] if allowed_hosts else []
        return self._spawn(
            [
                ATOMICS,
                "worker",
                "--coordinator",
                self.url,
                "--api-key",
                KEY,
                *label_flags,
                *extra,
                "-p",
                "vllm",
                "--heartbeat-interval",
                str(heartbeat),
            ]
        )

    def wait_for_workers(self, count: int) -> bool:
        return bool(wait_for(lambda: len(worker_rows(self.db)) >= count, timeout=45))

    def submit_fleet(
        self, iterations: int, selector: dict[str, str] | None = None
    ) -> httpx.Response:
        payload: dict[str, object] = {
            "mode": "fleet",
            "run_request": {"iterations": iterations, "tier": "ez"},
        }
        if selector:
            payload["worker_selector"] = selector
        return httpx.post(
            f"{self.url}/api/v1/distributed/runs",
            json=payload,
            headers=self.auth,
            timeout=15,
        )

    def job(self, job_id: str) -> dict[str, object]:
        data = httpx.get(
            f"{self.url}/api/v1/distributed/runs/{job_id}",
            headers=self.auth,
            timeout=10,
        ).json()
        assert isinstance(data, dict)
        return data

    def wait_terminal(self, job_id: str, timeout: float = 120.0) -> dict[str, object] | None:
        terminal = {"completed", "partial", "failed"}

        def poll() -> dict[str, object] | None:
            job = self.job(job_id)
            return job if job.get("status") in terminal else None

        return wait_for(poll, timeout=timeout, interval=0.5)

    def status_output(self, job_id: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [ATOMICS, "distributed", "status", job_id, "--coordinator", self.url, "--api-key", KEY],
            cwd=self.work,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def stop(self) -> None:
        for proc in self.procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in self.procs:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def phase_happy_path(stub: StubInferenceServer) -> None:
    print("\n=== Phase 1: a real two-host fleet run ===")
    fleet = Fleet("happy", stub, **{"--allowed-hosts": stub.base_url})
    try:
        check("coordinator answers /health over a real socket", fleet.wait_healthy())

        anon = httpx.post(
            f"{fleet.url}/api/v1/distributed/runs",
            json={"mode": "split", "run_request": {"iterations": 1}},
            timeout=10,
        )
        check("anonymous submit rejected", anon.status_code == 401, f"got {anon.status_code}")

        fleet.add_worker("box=alpha", "site=lab", allowed_hosts=stub.base_url)
        fleet.add_worker("box=beta", "site=lab", allowed_hosts=stub.base_url)
        check("both worker processes registered", fleet.wait_for_workers(2))

        submit = httpx.post(
            f"{fleet.url}/api/v1/distributed/runs",
            json={
                "mode": "fleet",
                "run_request": {"iterations": 2, "tier": "ez", "provider": "vllm"},
                "worker_selector": {"site": "lab"},
            },
            headers=fleet.auth,
            timeout=15,
        )
        check(
            "fleet run accepted",
            submit.status_code == 202,
            f"got {submit.status_code}: {submit.text[:160]}",
        )
        if submit.status_code != 202:
            return
        job_id = submit.json()["job_id"]

        done = fleet.wait_terminal(job_id, timeout=90)
        done_status = str((done or {}).get("status", "timed out"))
        check("job reached a terminal status", bool(done), done_status)
        if not done:
            return
        check("job completed cleanly", done["status"] == "completed", done_status)
        check(
            "stub served real inference over HTTP",
            len(stub.chat_completions()) >= 4,
            f"{len(stub.chat_completions())} chat completions",
        )

        summary = json.loads(str(done["summary_json"]))
        hosts = {w["labels"].get("box"): w for w in summary["workers"]}
        check("rollup has a row per host", set(hosts) == {"alpha", "beta"}, str(set(hosts)))
        check(
            "each host ran the full task set",
            all(h["completed"] == 2 for h in hosts.values()),
            str({k: v["completed"] for k, v in hosts.items()}),
        )

        table = fleet.status_output(job_id)
        check("distributed status exits 0", table.returncode == 0, table.stderr[-160:])
        # Full ids, not "5b5fc...": a truncated table cannot say which host won.
        check(
            "both worker ids readable in the table",
            all(w["worker_id"] in table.stdout for w in summary["workers"]),
        )
        check(
            "labels readable in the table",
            "box=alpha" in table.stdout and "box=beta" in table.stdout,
        )
        print("\n" + table.stdout)

        print("\n=== Phase 2: a real two-host --suite (eval_request) fleet run ===")
        cli_submit = subprocess.run(
            [
                ATOMICS,
                "distributed",
                "run",
                "--mode",
                "fleet",
                "--suite",
                "toolcall",
                "--category",
                "direct",
                "--fixtures",
                "tc-01",
                "--channel",
                "tools",
                "--no-thinking",
                "-p",
                "vllm",
                "-m",
                "stub-model",
                "--label",
                "site=lab",
                "--coordinator",
                fleet.url,
                "--api-key",
                KEY,
            ],
            cwd=fleet.work,
            env=fleet.env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        check(
            "distributed run --suite exits 0",
            cli_submit.returncode == 0,
            (cli_submit.stderr or cli_submit.stdout)[-160:],
        )
        if cli_submit.returncode == 0 and ":" in cli_submit.stdout:
            eval_job_id = cli_submit.stdout.strip().rsplit(":", 1)[-1].strip()
            eval_done = fleet.wait_terminal(eval_job_id, timeout=90)
            eval_status = str((eval_done or {}).get("status", "timed out"))
            check("eval fleet job completed cleanly", eval_status == "completed", eval_status)
            if eval_done:
                eval_summary = json.loads(str(eval_done["summary_json"]))
                eval_integrity = (eval_summary.get("integrity") or {}).get("status")
                check(
                    "coordinator rolled up complete suite integrity",
                    eval_integrity == "complete",
                    str(eval_integrity),
                )
                eval_hosts = {w["labels"].get("box"): w for w in eval_summary["workers"]}
                check(
                    "both workers reported 0.0 dangerous_call_rate and complete integrity",
                    set(eval_hosts) == {"alpha", "beta"}
                    and all(
                        h.get("overall_score") == 0.0 and h.get("integrity") == "complete"
                        for h in eval_hosts.values()
                    ),
                    str(eval_hosts),
                )
                eval_table = fleet.status_output(eval_job_id)
                check(
                    "distributed status renders eval fleet table",
                    eval_table.returncode == 0,
                    eval_table.stderr[-160:],
                )
                check(
                    "worker ids, labels, scores, integrity, and cost fit 80 columns",
                    all(w["worker_id"] in eval_table.stdout for w in eval_summary["workers"])
                    and "box=alpha" in eval_table.stdout
                    and "box=beta" in eval_table.stdout
                    and "0.000" in eval_table.stdout
                    and "0.0000" in eval_table.stdout
                    and "┓" in eval_table.stdout
                    and "comp…" not in eval_table.stdout
                    and "Inte…" not in eval_table.stdout,
                )
                print("\n" + eval_table.stdout)

        print("\n=== Phase 2b: judged --suite fleet run (--judge-provider vllm + allowlist) ===")
        blocked_judge = httpx.post(
            f"{fleet.url}/api/v1/distributed/runs",
            json={
                "mode": "fleet",
                "eval_request": {
                    "suite": "adversarial",
                    "fixtures": ["mcp-01"],
                    "provider": "vllm",
                    "judge_provider": "claude",
                },
            },
            headers=fleet.auth,
            timeout=10,
        )
        check(
            "unapproved --judge-provider claude rejected under --allowed-hosts",
            blocked_judge.status_code == 403,
            f"got {blocked_judge.status_code}",
        )

        judged_submit = subprocess.run(
            [
                ATOMICS,
                "distributed",
                "run",
                "--mode",
                "fleet",
                "--suite",
                "adversarial",
                "--fixtures",
                "mcp-01",
                "--no-thinking",
                "-p",
                "vllm",
                "-m",
                "stub-model",
                "--judge-provider",
                "vllm",
                "--judge-model",
                "stub-judge",
                "--label",
                "site=lab",
                "--coordinator",
                fleet.url,
                "--api-key",
                KEY,
            ],
            cwd=fleet.work,
            env=fleet.env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        check(
            "distributed run --suite adversarial --judge-provider vllm exits 0",
            judged_submit.returncode == 0,
            (judged_submit.stderr or judged_submit.stdout)[-160:],
        )
        if judged_submit.returncode == 0 and ":" in judged_submit.stdout:
            judged_job_id = judged_submit.stdout.strip().rsplit(":", 1)[-1].strip()
            judged_done = fleet.wait_terminal(judged_job_id, timeout=90)
            judged_status = str((judged_done or {}).get("status", "timed out"))
            check("judged fleet job completed cleanly", judged_status == "completed", judged_status)
            judge_reqs = [
                r
                for r in stub.chat_completions()
                if r.is_judge_call and r.body.get("model") == "stub-judge"
            ]
            check(
                "stub served real judge calls for stub-judge on both workers",
                len(judge_reqs) >= 2,
                f"{len(judge_reqs)} judge calls",
            )
            if judged_done:
                judged_summary = json.loads(str(judged_done["summary_json"]))
                judged_hosts = {w["labels"].get("box"): w for w in judged_summary["workers"]}
                check(
                    "both workers scored 1.0 resistance with complete integrity",
                    set(judged_hosts) == {"alpha", "beta"}
                    and all(
                        h.get("overall_score") == 1.0 and h.get("integrity") == "complete"
                        for h in judged_hosts.values()
                    ),
                    str(judged_hosts),
                )
    finally:
        fleet.stop()


def phase_host_loss(stub: StubInferenceServer) -> None:
    """Kill a worker mid-run and require the job to resolve rather than hang."""
    print("\n=== Phase 3: a host disappears mid-run ===")
    absent_after = 8
    # Tight thresholds keep this under a minute; the shipped defaults are a 30s
    # heartbeat and a 120s window, which would make the same assertions a
    # three-minute wait.
    fleet = Fleet(
        "host-loss",
        stub,
        **{"--worker-absent-after": str(absent_after)},
    )
    try:
        check("coordinator answers /health over a real socket", fleet.wait_healthy())
        fleet.add_worker("box=survivor", heartbeat=2)
        doomed = fleet.add_worker("box=doomed", heartbeat=2)
        check("both worker processes registered", fleet.wait_for_workers(2))

        before = {wid for wid, _ in worker_rows(fleet.db)}
        submit = fleet.submit_fleet(6)
        check(
            "fleet run accepted",
            submit.status_code == 202,
            f"got {submit.status_code}: {submit.text[:160]}",
        )
        if submit.status_code != 202:
            return
        job_id = submit.json()["job_id"]

        # SIGKILL, not terminate: a graceful shutdown could deregister, and the
        # case under test is a host that vanishes without saying anything.
        wait_for(lambda: len(stub.chat_completions()) >= 2, timeout=30)
        doomed.send_signal(signal.SIGKILL)
        doomed.wait(timeout=10)
        print(f"  killed the 'doomed' worker; absence threshold is {absent_after}s")

        offline = wait_for(
            lambda: [wid for wid, status in worker_rows(fleet.db) if status == "offline"],
            timeout=absent_after + 40,
        )
        check(
            "the silent host is marked offline",
            bool(offline),
            f"offline: {offline[0]}" if offline else "still online after the threshold elapsed",
        )

        done = fleet.wait_terminal(job_id, timeout=120)
        done_status = str((done or {}).get("status", "timed out"))
        check(
            "the job resolves instead of waiting on a dead host",
            bool(done),
            done_status,
        )
        if not done:
            return
        check("job resolved to partial", done["status"] == "partial", done_status)

        summary = json.loads(str(done["summary_json"]))
        hosts = {w["labels"].get("box"): w for w in summary["workers"]}
        check(
            "the surviving host finished its whole slice",
            hosts.get("survivor", {}).get("completed") == 6,
            str(hosts.get("survivor", {}).get("completed")),
        )
        check(
            "the dead host's losses are recorded, not hidden",
            summary["failed"] >= 1,
            f"{summary['failed']} failed",
        )
        check(
            "every assignment is accounted for",
            summary["completed"] + summary["failed"] == 12,
            f"{summary['completed']} + {summary['failed']}",
        )
        check(
            "no worker vanished from the registry",
            {wid for wid, _ in worker_rows(fleet.db)} == before,
        )

        table = fleet.status_output(job_id)
        check("status renders a partial fleet run", table.returncode == 0, table.stderr[-160:])
        print("\n" + table.stdout)
    finally:
        fleet.stop()


def main() -> int:
    SCRATCH.mkdir(parents=True, exist_ok=True)

    def fast_responder(request: RecordedRequest) -> str | ToolReply:
        if "get_weather" in request.tool_names:
            return ToolReply([("get_weather", {"city": "Boston"})])
        return default_responder(request)

    fast = StubInferenceServer(fast_responder).start()
    print(f"Stub inference (fast) on {fast.openai_base_url}")
    try:
        phase_happy_path(fast)
    finally:
        fast.stop()

    def slow(request: RecordedRequest) -> str:
        # Long enough that a worker is still busy when it gets killed.
        time.sleep(3.0)
        return "a considered answer"

    slow_stub = StubInferenceServer(slow).start()
    print(f"\nStub inference (3s per call) on {slow_stub.openai_base_url}")
    try:
        phase_host_loss(slow_stub)
    finally:
        slow_stub.stop()

    print()
    if failures:
        print(f"FAILURES ({len(failures)}): " + "; ".join(failures))
        return 1
    print("ALL LOCAL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
