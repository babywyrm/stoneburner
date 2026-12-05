import json

import pytest


def test_worker_help():
    from click.testing import CliRunner

    from atomics.commands.worker import worker

    runner = CliRunner()
    result = runner.invoke(worker, ["--help"])
    assert result.exit_code == 0
    assert "coordinator" in result.output


def test_distributed_help():
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    runner = CliRunner()
    result = runner.invoke(distributed, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output
    assert "status" in result.output


def test_distributed_status_outputs_clean_json(monkeypatch):
    """atomics distributed status should print clean JSON without Rich markup."""
    import httpx
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed
    from atomics.mcp.client import AtomicsApiClient as RealClient

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://coordinator:8000/api/v1/distributed/runs/abc123"
        assert request.headers.get("X-API-Key") == "client-key"
        return httpx.Response(
            200, json={"job_id": "abc123", "status": "completed", "mode": "split"}
        )

    monkeypatch.setattr(
        "atomics.commands.distributed.AtomicsApiClient",
        lambda base_url, api_key=None: RealClient(
            base_url, api_key, transport=httpx.MockTransport(handler)
        ),
    )

    runner = CliRunner()
    result = runner.invoke(
        distributed,
        [
            "status",
            "--coordinator",
            "http://coordinator:8000",
            "--api-key",
            "client-key",
            "abc123",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["job_id"] == "abc123"
    assert data["status"] == "completed"


def _capture_run_payload(monkeypatch) -> dict:
    """Invoke `distributed run` against a stubbed coordinator and return the payload."""
    import httpx

    from atomics.mcp.client import AtomicsApiClient as RealClient

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content.decode("utf-8")) if request.content else {})
        return httpx.Response(202, json={"job_id": "job-1"})

    monkeypatch.setattr(
        "atomics.commands.distributed.AtomicsApiClient",
        lambda base_url, api_key=None: RealClient(
            base_url, api_key, transport=httpx.MockTransport(handler)
        ),
    )
    return captured


def test_distributed_run_sends_pinned_provider(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--provider",
            "vllm",
            "--model",
            "qwen3:14b",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["run_request"]["provider"] == "vllm"
    assert captured["run_request"]["model"] == "qwen3:14b"


def test_distributed_run_omits_provider_when_unset(monkeypatch):
    """Without -p the request must stay silent so workers keep their own provider."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(distributed, ["run", "--api-key", "client-key"])
    assert result.exit_code == 0, result.output
    assert "provider" not in captured["run_request"]
    assert "model" not in captured["run_request"]


def test_distributed_run_rejects_label_in_split_mode(monkeypatch):
    """Split assigns to the next free worker, so a selector still cannot be honored."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--label",
            "gpu=1",
        ],
    )
    assert result.exit_code != 0
    assert "fleet" in result.output
    assert captured == {}, "no request should be submitted when --label is rejected"


def _stub_status_response(monkeypatch, payload: dict) -> None:
    import httpx

    from atomics.mcp.client import AtomicsApiClient as RealClient

    monkeypatch.setattr(
        "atomics.commands.distributed.AtomicsApiClient",
        lambda base_url, api_key=None: RealClient(
            base_url,
            api_key,
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)),
        ),
    )


_FLEET_STATUS = {
    "job_id": "job-1",
    "status": "partial",
    "mode": "fleet",
    "summary_json": json.dumps(
        {
            "workers": [
                {
                    # Realistic 12-hex id: short synthetic names hid the fact
                    # that Rich was truncating every column to unreadability.
                    "worker_id": "5b5fc1a2d3e4",
                    "labels": {"gpu": "4090"},
                    "completed": 4,
                    "failed": 0,
                    "input_tokens": 40,
                    "output_tokens": 80,
                    "mean_latency_ms": 120.5,
                    "p95_latency_ms": 200.0,
                    "mean_tokens_per_second": 55.0,
                    "estimated_cost_usd": 0.02,
                    "provider": "ollama",
                    "model": "qwen3:14b",
                },
                {
                    "worker_id": "683d3f5b7c8a",
                    "labels": {"gpu": "3060"},
                    "completed": 2,
                    "failed": 2,
                    "input_tokens": 20,
                    "output_tokens": 30,
                    "mean_latency_ms": 480.0,
                    "p95_latency_ms": 600.0,
                    "mean_tokens_per_second": 12.0,
                    "estimated_cost_usd": 0.01,
                    "provider": "ollama",
                    "model": "qwen3:14b",
                },
            ],
            "completed": 6,
            "failed": 2,
            "total_input_tokens": 60,
            "total_output_tokens": 110,
            "estimated_cost_usd": 0.03,
        }
    ),
}


def test_fleet_status_prints_a_row_per_host(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    _stub_status_response(monkeypatch, _FLEET_STATUS)
    result = CliRunner().invoke(distributed, ["status", "job-1", "--api-key", "client-key"])

    assert result.exit_code == 0, result.output
    # Identifiers must survive intact at the default 80-column width. Truncated
    # to "5b5fc…" and "box=a…" the table cannot answer which host was faster,
    # which is the only reason fleet mode exists.
    assert "5b5fc1a2d3e4" in result.output
    assert "683d3f5b7c8a" in result.output
    assert "gpu=4090" in result.output
    assert "gpu=3060" in result.output
    # The comparison is the point: both hosts' latencies must be visible.
    assert "120.5" in result.output
    assert "480.0" in result.output
    # Rendered, not dumped: raw JSON already contains every value above, so the
    # test would pass against the old output without these two assertions.
    assert "mean_latency_ms" not in result.output
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.output)


def test_a_host_that_ran_nothing_does_not_cost_the_table_a_column(monkeypatch):
    """The one run where the numbers matter most must not be the narrowest.

    A worker killed mid-run reports no model, which read as "the hosts disagree
    about the model" and brought the Model column back, squeezing the rest until
    a label rendered as `box=sur` / `vivor` across two lines.
    """
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    payload = json.loads(_FLEET_STATUS["summary_json"])
    dead = payload["workers"][1]
    dead.update({"completed": 0, "failed": 4, "model": None, "provider": None})
    status = {**_FLEET_STATUS, "summary_json": json.dumps(payload)}

    _stub_status_response(monkeypatch, status)
    result = CliRunner().invoke(distributed, ["status", "job-1", "--api-key", "client-key"])

    assert result.exit_code == 0, result.output
    assert "Model" not in result.output
    assert "model: qwen3:14b" in result.output
    # Both identifiers still whole, which is what the extra room buys.
    assert "5b5fc1a2d3e4" in result.output
    assert "683d3f5b7c8a" in result.output
    assert "gpu=3060" in result.output


def test_split_status_still_prints_plain_json(monkeypatch):
    """Split jobs keep their existing machine-readable output."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    _stub_status_response(monkeypatch, {"job_id": "job-1", "status": "completed", "mode": "split"})
    result = CliRunner().invoke(distributed, ["status", "job-1", "--api-key", "client-key"])

    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["mode"] == "split"


def test_status_json_out_writes_the_rollup(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    _stub_status_response(monkeypatch, _FLEET_STATUS)
    out = tmp_path / "fleet.json"
    result = CliRunner().invoke(
        distributed,
        ["status", "job-1", "--api-key", "client-key", "--json-out", str(out)],
    )

    assert result.exit_code == 0, result.output
    written = json.loads(out.read_text())
    assert written["job_id"] == "job-1"
    assert len(written["summary"]["workers"]) == 2


def test_fleet_mode_sends_the_label_selector(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--mode",
            "fleet",
            "--label",
            "gpu=4090",
            "--label",
            "site=lab",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["mode"] == "fleet"
    assert captured["worker_selector"] == {"gpu": "4090", "site": "lab"}


def test_fleet_mode_without_labels_sends_no_selector(monkeypatch):
    """An absent selector means every online worker, so omit the key entirely."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--mode",
            "fleet",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["mode"] == "fleet"
    assert "worker_selector" not in captured


def test_fleet_mode_rejects_a_malformed_label(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--mode",
            "fleet",
            "--label",
            "gpu",
        ],
    )
    assert result.exit_code != 0
    assert "key=value" in result.output
    assert captured == {}


def test_distributed_run_rejects_unknown_provider(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--provider",
            "not-a-provider",
        ],
    )
    assert result.exit_code != 0
    assert "not-a-provider" in result.output


def test_worker_cli_passes_provider_model_host(monkeypatch):
    """atomics worker should pass provider/model/host to WorkerClient."""
    import asyncio
    from unittest.mock import MagicMock

    from click.testing import CliRunner

    from atomics.commands.worker import worker

    fake_client = MagicMock()
    fake_client.shutdown = MagicMock()
    captured: dict = {}

    def fake_worker_client(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return fake_client

    monkeypatch.setattr("atomics.commands.worker.WorkerClient", fake_worker_client)
    monkeypatch.setattr(asyncio, "run", lambda coro: None)

    runner = CliRunner()
    result = runner.invoke(
        worker,
        [
            "--coordinator",
            "http://coordinator:8000",
            "--api-key",
            "worker-key",
            "--provider",
            "brain-gateway",
            "--host",
            "http://gpu-host:30080",
            "--model",
            "qwen3:4b",
            "--label",
            "box=239",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured, "WorkerClient was not instantiated"
    kwargs = captured["kwargs"]
    assert kwargs["provider_name"] == "brain-gateway"
    assert kwargs["host"] == "http://gpu-host:30080"
    assert kwargs["model"] == "qwen3:4b"


def test_full_mode_sends_run_request_and_selector(monkeypatch):
    """Full mode is accepted and can target a worker by label."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--mode",
            "full",
            "--label",
            "box=239",
            "--provider",
            "brain-gateway",
            "--model",
            "qwen3:4b",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["mode"] == "full"
    assert captured["worker_selector"] == {"box": "239"}
    assert captured["run_request"]["provider"] == "brain-gateway"
    assert captured["run_request"]["model"] == "qwen3:4b"


_FULL_STATUS = {
    "job_id": "job-2",
    "status": "completed",
    "mode": "full",
    "summary_json": json.dumps(
        {
            "summary": {
                "total_tasks": 5,
                "successful_tasks": 5,
                "failed_tasks": 0,
                "total_tokens": 1234,
                "total_cost_usd": 0.012,
                "avg_latency_ms": 145.5,
            }
        }
    ),
}


def test_full_status_prints_a_summary_table(monkeypatch):
    """Full mode status should render a compact summary rather than raw JSON."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    _stub_status_response(monkeypatch, _FULL_STATUS)
    result = CliRunner().invoke(distributed, ["status", "job-2", "--api-key", "client-key"])
    assert result.exit_code == 0, result.output
    assert "Full run" in result.output
    assert "5" in result.output
    assert "1234" in result.output
    with pytest.raises(json.JSONDecodeError):
        json.loads(result.output)


def test_full_status_without_summary_prints_plain_json(monkeypatch):
    """A full-mode job with no result yet should fall back to plain JSON."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    _stub_status_response(monkeypatch, {"job_id": "job-2", "status": "pending", "mode": "full"})
    result = CliRunner().invoke(distributed, ["status", "job-2", "--api-key", "client-key"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["mode"] == "full"


def test_distributed_run_sends_runtime_override(monkeypatch):
    """The --runtime flag reaches the coordinator run request."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    result = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "client-key",
            "--runtime",
            "node",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["run_request"]["runtime"] == "node"


def test_distributed_status_quotes_job_id_and_validates_coordinator(monkeypatch):
    import httpx
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed
    from atomics.mcp.client import AtomicsApiClient as RealClient

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(200, json={"job_id": "x", "status": "completed", "mode": "split"})

    monkeypatch.setattr(
        "atomics.commands.distributed.AtomicsApiClient",
        lambda base_url, api_key=None: RealClient(
            base_url, api_key, transport=httpx.MockTransport(handler)
        ),
    )
    res = CliRunner().invoke(
        distributed,
        ["status", "../workers", "--coordinator", "http://coordinator:8000", "--api-key", "k"],
    )
    assert res.exit_code == 0, res.output
    assert seen_urls == ["http://coordinator:8000/api/v1/distributed/runs/..%2Fworkers"]

    bad = CliRunner().invoke(
        distributed,
        ["status", "job-1", "--coordinator", "file:///etc/passwd", "--api-key", "k"],
    )
    assert bad.exit_code != 0
    assert "scheme" in bad.output.lower()


def test_fleet_status_escapes_rich_markup_in_labels_and_models(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    payload = {
        "job_id": "job-[bold red]FAKE[/]",
        "status": "completed",
        "mode": "fleet",
        "summary_json": json.dumps(
            {
                "workers": [
                    {
                        "worker_id": "w1",
                        "labels": {"t": "[red]X[/]"},
                        "completed": 1,
                        "failed": 0,
                        "mean_latency_ms": 10.0,
                        "p95_latency_ms": 10.0,
                        "mean_tokens_per_second": 50.0,
                        "estimated_cost_usd": 0.0,
                        "model": "m-[red]1[/red]",
                    }
                ],
                "completed": 1,
                "failed": 0,
                "total_output_tokens": 10,
                "estimated_cost_usd": 0.0,
            }
        ),
    }
    _stub_status_response(monkeypatch, payload)
    result = CliRunner().invoke(distributed, ["status", "job-1", "--api-key", "client-key"])
    assert result.exit_code == 0, result.output
    assert "job-[bold red]FAKE[/]" in result.output
    assert "m-[red]1[/red]" in result.output
    assert "t=[red]X[/]" in result.output


def test_distributed_cli_uses_atomics_api_client_and_handles_api_error(monkeypatch):
    from click.testing import CliRunner

    import atomics.commands.distributed as dist_mod
    from atomics.cli import cli
    from atomics.mcp.client import AtomicsApiError

    assert "worker-npm" not in cli.commands
    assert not hasattr(dist_mod, "httpx")

    class FailingClient:
        def __init__(self, base_url: str, api_key: str | None = None, **_kw):
            self.base_url = base_url

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def get_distributed_run(self, job_id: str):
            raise AtomicsApiError("HTTP 404 from /api/v1/distributed/runs: Job not found")

    monkeypatch.setattr("atomics.commands.distributed.AtomicsApiClient", FailingClient)
    res = CliRunner().invoke(dist_mod.distributed, ["status", "missing-id", "--api-key", "k"])
    assert res.exit_code != 0
    assert "Job not found" in res.output


def test_distributed_run_suite_dispatches_eval_request_and_renders_eval_status(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured: dict[str, object] = {}

    class EvalCaptureClient:
        def __init__(self, base_url: str, api_key: str | None = None, **_kw):
            captured["base_url"] = base_url
            captured["api_key"] = api_key

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def submit_distributed_run(self, **kwargs):
            captured.update(kwargs)
            return {"job_id": "eval-job-1"}

    monkeypatch.setattr("atomics.commands.distributed.AtomicsApiClient", EvalCaptureClient)

    split_err = CliRunner().invoke(
        distributed,
        ["run", "--api-key", "k", "--mode", "split", "--suite", "refusal"],
    )
    assert split_err.exit_code != 0
    assert "full" in split_err.output and "fleet" in split_err.output

    ok = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "k",
            "--mode",
            "fleet",
            "--suite",
            "refusal",
            "-p",
            "ollama",
            "-m",
            "qwen3:4b",
            "--judge-model",
            "qwen3:14b",
            "--runs",
            "2",
            "--budget",
            "1.5",
            "--fixtures",
            "rf-01,rf-02",
            "--temperature",
            "0.0",
            "--label",
            "tier=gpu",
        ],
    )
    assert ok.exit_code == 0, ok.output
    assert "eval-job-1" in ok.output
    assert captured.get("run_request") is None
    assert captured["mode"] == "fleet"
    assert captured["worker_selector"] == {"tier": "gpu"}
    assert captured["eval_request"] == {
        "suite": "refusal",
        "provider": "ollama",
        "model": "qwen3:4b",
        "judge_model": "qwen3:14b",
        "runs": 2,
        "budget_usd": 1.5,
        "fixtures": ["rf-01", "rf-02"],
        "temperature": 0.0,
    }

    fleet_eval_job = {
        "job_id": "eval-job-1",
        "status": "completed",
        "mode": "fleet",
        "summary_json": json.dumps(
            {
                "workers": [
                    {
                        "worker_id": "w-gpu1",
                        "labels": {"tier": "gpu"},
                        "completed": 1,
                        "failed": 0,
                        "mean_latency_ms": 120.0,
                        "p95_latency_ms": 120.0,
                        "mean_tokens_per_second": 42.0,
                        "estimated_cost_usd": 0.0,
                        "model": "qwen3:4b",
                        "suite": "refusal",
                        "overall_score": 0.917,
                        "integrity": "complete",
                    }
                ],
                "completed": 1,
                "failed": 0,
                "total_output_tokens": 200,
                "estimated_cost_usd": 0.0,
                "integrity": {"status": "complete"},
            }
        ),
    }
    _stub_status_response(monkeypatch, fleet_eval_job)
    status_out = CliRunner().invoke(distributed, ["status", "eval-job-1", "--api-key", "k"])
    assert status_out.exit_code == 0, status_out.output
    assert "0.917" in status_out.output
    assert "complete" in status_out.output


def test_eval_fleet_status_fits_80_columns_with_real_worker_ids(monkeypatch):
    """12-hex worker IDs + multi-label hosts must not clip Cost or truncate Integrity at 80 cols."""
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    fleet_eval_job = {
        "job_id": "1be4140260fa",
        "status": "completed",
        "mode": "fleet",
        "summary_json": json.dumps(
            {
                "workers": [
                    {
                        "worker_id": "250350a6a428",
                        "labels": {"box": "alpha", "site": "lab"},
                        "completed": 1,
                        "failed": 0,
                        "mean_latency_ms": 120.5,
                        "p95_latency_ms": 120.5,
                        "mean_tokens_per_second": 0.0,
                        "estimated_cost_usd": 0.0125,
                        "model": "stub-model",
                        "suite": "toolcall",
                        "overall_score": 0.0,
                        "integrity": "complete",
                    },
                    {
                        "worker_id": "ced7d3648d16",
                        "labels": {"box": "beta", "site": "lab"},
                        "completed": 1,
                        "failed": 0,
                        "mean_latency_ms": 145.2,
                        "p95_latency_ms": 145.2,
                        "mean_tokens_per_second": 0.0,
                        "estimated_cost_usd": 0.025,
                        "model": "stub-model",
                        "suite": "toolcall",
                        "overall_score": 0.25,
                        "integrity": "partial",
                    },
                ],
                "completed": 2,
                "failed": 0,
                "total_output_tokens": 0,
                "estimated_cost_usd": 0.0375,
                "integrity": {"status": "partial"},
            }
        ),
    }
    _stub_status_response(monkeypatch, fleet_eval_job)
    out = CliRunner().invoke(distributed, ["status", "1be4140260fa", "--api-key", "k"])
    assert out.exit_code == 0, out.output
    assert "250350a6a428" in out.output
    assert "ced7d3648d16" in out.output
    assert "box=alpha" in out.output
    assert "0.000" in out.output
    assert "0.250" in out.output
    assert "0.0125" in out.output
    assert "┓" in out.output
    assert "comp…" not in out.output
    assert "Inte…" not in out.output


def test_distributed_run_forwards_category_profile_thinking_and_effort(monkeypatch):
    from click.testing import CliRunner

    from atomics.commands.distributed import distributed

    captured = _capture_run_payload(monkeypatch)
    res_suite = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "k",
            "--mode",
            "fleet",
            "--suite",
            "adversarial",
            "--category",
            "escalation",
            "--profile",
            "profiles/examples/http-gate.yaml",
            "--no-thinking",
            "--effort",
            "xl",
            "--reasoning-mode",
            "pro",
        ],
    )
    assert res_suite.exit_code == 0, res_suite.output
    assert captured["eval_request"] == {
        "suite": "adversarial",
        "category": "escalation",
        "profile": "profiles/examples/http-gate.yaml",
        "thinking": False,
        "effort": "xhigh",
        "reasoning_mode": "pro",
    }

    captured_burn = _capture_run_payload(monkeypatch)
    res_burn = CliRunner().invoke(
        distributed,
        [
            "run",
            "--api-key",
            "k",
            "--thinking",
            "--effort",
            "low",
            "--reasoning-mode",
            "standard",
        ],
    )
    assert res_burn.exit_code == 0, res_burn.output
    assert captured_burn["run_request"]["thinking"] is True
    assert captured_burn["run_request"]["effort"] == "low"
    assert captured_burn["run_request"]["reasoning_mode"] == "standard"

    captured_bad = _capture_run_payload(monkeypatch)
    for flag, val in (
        ("--category", "escalation"),
        ("--profile", "profiles/examples/http-gate.yaml"),
    ):
        bad = CliRunner().invoke(distributed, ["run", "--api-key", "k", flag, val])
        assert bad.exit_code != 0
        assert "--suite" in bad.output
        assert captured_bad == {}


@pytest.mark.asyncio
async def test_distributed_task_specs_and_worker_forward_thinking_and_effort(monkeypatch):
    from types import SimpleNamespace

    from atomics.distributed.models import TaskAssignment
    from atomics.distributed.routes import _build_task_specs
    from atomics.distributed.worker_runner import execute_assignment, execute_full_run

    specs = _build_task_specs(
        {
            "tier": "ez",
            "iterations": 1,
            "provider": "ollama",
            "thinking": False,
            "effort": "low",
            "reasoning_mode": "standard",
        }
    )
    assert specs[0]["thinking"] is False
    assert specs[0]["effort"] == "low"
    assert specs[0]["reasoning_mode"] == "standard"

    seen_exec: dict[str, object] = {}

    async def fake_execute_task(_task, _prompt, **kwargs):
        seen_exec.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(
        "atomics.distributed.worker_runner.make_provider",
        lambda *_a, **_kw: SimpleNamespace(name="ollama"),
    )
    monkeypatch.setattr("atomics.distributed.worker_runner.execute_task", fake_execute_task)

    assignment = TaskAssignment(
        assignment_id="a1",
        job_id="j1",
        task_spec=specs[0],
    )
    await execute_assignment(assignment)
    assert seen_exec["thinking"] is False
    assert seen_exec["effort"] == "low"
    assert seen_exec["reasoning_mode"] == "standard"

    seen_engine: dict[str, object] = {}

    class FakeEngine:
        def __init__(self, *_args, **kwargs):
            seen_engine.update(kwargs)

        async def run(self, max_iterations: int = 1):
            return SimpleNamespace(
                run_id="r1",
                model_dump=lambda mode="json": {"run_id": "r1", "max_iterations": max_iterations},
            )

    monkeypatch.setattr("atomics.distributed.worker_runner.LoopEngine", FakeEngine)
    full_assignment = TaskAssignment(
        assignment_id="a2",
        job_id="j2",
        task_spec={
            "mode": "full",
            "run_request": {
                "tier": "ez",
                "iterations": 1,
                "thinking": True,
                "effort": "high",
                "reasoning_mode": "pro",
            },
        },
    )
    await execute_full_run(full_assignment)
    assert seen_engine["thinking"] is True
    assert seen_engine["effort"] == "high"
    assert seen_engine["reasoning_mode"] == "pro"


@pytest.mark.asyncio
async def test_distributed_split_forwards_provider_specific_hosts_and_enforces_lock_host(
    monkeypatch,
):
    from types import SimpleNamespace

    from atomics.distributed.models import TaskAssignment
    from atomics.distributed.routes import _build_task_specs
    from atomics.distributed.worker_runner import execute_assignment

    vllm_specs = _build_task_specs(
        {
            "tier": "ez",
            "iterations": 1,
            "provider": "vllm",
            "vllm_host": "http://127.0.0.1:8000",
        }
    )
    assert vllm_specs[0].get("vllm_host") == "http://127.0.0.1:8000"

    seen_provider: dict[str, object] = {}

    def fake_make_provider(name, model, host, settings, **kwargs):
        seen_provider["name"] = name
        seen_provider["host"] = host
        seen_provider["vllm_host"] = kwargs.get("vllm_host")
        return SimpleNamespace(name=name)

    async def fake_execute_task(_task, _prompt, **_kwargs):
        return {"ok": True}

    monkeypatch.setattr("atomics.distributed.worker_runner.make_provider", fake_make_provider)
    monkeypatch.setattr("atomics.distributed.worker_runner.execute_task", fake_execute_task)

    assignment = TaskAssignment(assignment_id="a-vllm", job_id="j-vllm", task_spec=vllm_specs[0])
    await execute_assignment(assignment)
    assert seen_provider["vllm_host"] == "http://127.0.0.1:8000"

    with pytest.raises(PermissionError, match="lock-host"):
        await execute_assignment(assignment, lock_host=True)
