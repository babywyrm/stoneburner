"""Bounded sweep jobs: required budget, named models, no discover-everything."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from atomics.api._sweep import run_sweep_from_request
from atomics.api.config import ServerSettings
from atomics.api.jobs import Job, JobStatus
from atomics.api.models import MAX_SWEEP_MODELS, MAX_SWEEP_RUNS, SweepRequest
from atomics.api.server import create_app
from atomics.eval.budget import GuardedProvider
from atomics.eval.gauntlet import SuiteJobResult


def test_sweep_rejects_unknown_effort():
    with pytest.raises(ValidationError, match="unknown effort"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["eval"],
            budget_usd=1.0,
            effort="ludicrous",
        )


def test_api_sweep_accepts_tooluse_without_judge():
    from atomics.api._sweep import sweep_uses_judge

    req = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["tooluse"],
        budget_usd=1.0,
    )
    assert req.suites == ["tooluse"]
    assert sweep_uses_judge(req) is False


def test_sweep_normalizes_effort_and_rejects_unknown_mode():
    req = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["eval"],
        budget_usd=1.0,
        effort="xl",
        reasoning_mode="PRO",
    )
    assert req.effort == "xhigh"
    assert req.reasoning_mode == "pro"
    with pytest.raises(ValidationError, match="unknown reasoning mode"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["eval"],
            budget_usd=1.0,
            reasoning_mode="turbo",
        )


def test_sweep_request_host_defaults_none():
    req = SweepRequest(provider="ollama", models=["a"], suites=["eval"], budget_usd=1.0)
    assert req.host is None


def test_sweep_request_accepts_host():
    req = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["eval"],
        budget_usd=1.0,
        host="http://10.0.0.9:11434",
    )
    assert req.host == "http://10.0.0.9:11434"


def test_sweep_request_accepts_judge_host():
    req = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["eval"],
        budget_usd=1.0,
        host="http://10.0.0.10:11434",
        judge_host="http://10.0.0.9:11434",
    )
    assert req.judge_host == "http://10.0.0.9:11434"


def test_sweep_requires_a_budget():
    with pytest.raises(ValidationError):
        SweepRequest(provider="ollama", models=["a"], suites=["eval"])


def test_sweep_rejects_zero_budget():
    with pytest.raises(ValidationError):
        SweepRequest(provider="ollama", models=["a"], suites=["eval"], budget_usd=0)


def test_sweep_rejects_too_many_models():
    with pytest.raises(ValidationError):
        SweepRequest(
            provider="ollama",
            models=[f"m{i}" for i in range(MAX_SWEEP_MODELS + 1)],
            suites=["eval"],
            budget_usd=1.0,
        )


def test_sweep_rejects_too_many_runs():
    with pytest.raises(ValidationError):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["eval"],
            runs=MAX_SWEEP_RUNS + 1,
            budget_usd=1.0,
        )


def test_sweep_rejects_unknown_suite():
    with pytest.raises(ValidationError, match="unknown suites"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["soak"],
            budget_usd=1.0,
        )


def test_sweep_strips_blank_models():
    req = SweepRequest(provider="ollama", models=[" a ", "", "b"], suites=["eval"], budget_usd=2.0)
    assert req.models == ["a", "b"]


def test_sweep_normalizes_suite_names():
    req = SweepRequest(
        provider="ollama",
        models=["qwen3:14b"],
        suites=["RedBlue", "refusal"],
        budget_usd=5.0,
    )
    assert req.suites == ["redblue", "refusal"]


@pytest.mark.asyncio
async def test_run_sweep_meters_every_model_against_one_budget():
    payload = SweepRequest(
        provider="ollama",
        models=["a", "b"],
        suites=["eval"],
        budget_usd=3.0,
    )
    captured: dict = {}

    def fake_provider(name, model, host=None):
        return SimpleNamespace(name=name, model=model, host=host)

    def store_factory(**kwargs):
        captured.update(kwargs)
        return AsyncMock()

    rows = [
        SuiteJobResult(model="a", suite="eval", ok=True, headline=0.9),
        SuiteJobResult(model="b", suite="eval", ok=False, error="nope"),
    ]

    with (
        patch("atomics.api._sweep._provider_for", side_effect=fake_provider),
        patch("atomics.api._sweep.make_suite_runner", side_effect=store_factory),
        patch(
            "atomics.api._sweep.run_gauntlet",
            new_callable=AsyncMock,
            return_value=rows,
        ) as gauntlet,
    ):
        result = await run_sweep_from_request(payload)

    wrapped = captured["provider_factory"]("a")
    judge = captured["judge_provider"]
    assert isinstance(wrapped, GuardedProvider)
    assert isinstance(judge, GuardedProvider)
    assert wrapped.guard is judge.guard
    assert gauntlet.await_args.kwargs["skip_incapable"] is False
    assert gauntlet.await_args.kwargs["models"] == ["a", "b"]
    assert result["ok"] == 1
    assert result["fail"] == 1
    assert result["jobs"][0]["headline"] == 0.9
    assert result["budget_usd"] == 3.0
    assert result["total_cost_usd"] == 0.0
    assert "judge_calibration" in result


@pytest.mark.asyncio
async def test_run_sweep_reports_total_cost_usd_from_shared_budget():
    payload = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["eval"],
        budget_usd=3.0,
    )
    captured: dict = {}

    def fake_provider(name, model, host=None):
        return SimpleNamespace(name=name, model=model, host=host)

    def store_factory(**kwargs):
        captured.update(kwargs)
        return AsyncMock()

    async def fake_gauntlet(**_kwargs):
        captured["judge_provider"].guard.record_request(100, 1.25, success=True)
        return [SuiteJobResult(model="a", suite="eval", ok=True, headline=0.9)]

    with (
        patch("atomics.api._sweep._provider_for", side_effect=fake_provider),
        patch("atomics.api._sweep.make_suite_runner", side_effect=store_factory),
        patch("atomics.api._sweep.run_gauntlet", side_effect=fake_gauntlet),
    ):
        result = await run_sweep_from_request(payload)

    assert result["total_cost_usd"] == pytest.approx(1.25)


@pytest.mark.asyncio
async def test_run_sweep_forwards_host_to_model_and_judge():
    payload = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["eval"],
        budget_usd=1.0,
        host="http://10.0.0.9:11434",
    )
    seen: list[tuple[str, str | None, str | None]] = []
    captured: dict = {}

    def fake_provider(name, model, host=None):
        seen.append((name, model, host))
        return SimpleNamespace(name=name, model=model)

    def store_factory(**kwargs):
        captured.update(kwargs)
        return AsyncMock()

    with (
        patch("atomics.api._sweep._provider_for", side_effect=fake_provider),
        patch("atomics.api._sweep.make_suite_runner", side_effect=store_factory),
        patch(
            "atomics.api._sweep.run_gauntlet",
            new_callable=AsyncMock,
            return_value=[SuiteJobResult(model="a", suite="eval", ok=True, headline=1.0)],
        ),
    ):
        await run_sweep_from_request(payload)
        captured["provider_factory"]("a")

    assert ("ollama", "a", "http://10.0.0.9:11434") in seen
    assert ("ollama", None, "http://10.0.0.9:11434") in seen


@pytest.mark.asyncio
async def test_run_sweep_forwards_judge_host_separately():
    payload = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["eval"],
        budget_usd=1.0,
        host="http://10.0.0.10:11434",
        judge_host="http://10.0.0.9:11434",
        judge_model="llama3.2:3b",
    )
    seen: list[tuple[str, str | None, str | None]] = []
    captured: dict = {}

    def fake_provider(name, model, host=None):
        seen.append((name, model, host))
        return SimpleNamespace(name=name, model=model)

    def store_factory(**kwargs):
        captured.update(kwargs)
        return AsyncMock()

    with (
        patch("atomics.api._sweep._provider_for", side_effect=fake_provider),
        patch("atomics.api._sweep.make_suite_runner", side_effect=store_factory),
        patch(
            "atomics.api._sweep.run_gauntlet",
            new_callable=AsyncMock,
            return_value=[SuiteJobResult(model="a", suite="eval", ok=True, headline=1.0)],
        ),
    ):
        await run_sweep_from_request(payload)
        captured["provider_factory"]("a")

    assert ("ollama", "a", "http://10.0.0.10:11434") in seen
    assert ("ollama", "llama3.2:3b", "http://10.0.0.9:11434") in seen


@pytest.mark.asyncio
async def test_run_sweep_grows_job_rows():
    payload = SweepRequest(
        provider="ollama",
        models=["a", "b"],
        suites=["eval"],
        budget_usd=2.0,
    )

    async def instant_suite(*, model: str, suite: str, skip_incapable: bool):
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.8)

    job = Job(job_id="sw", kind="sweep", status=JobStatus.RUNNING, created_at=0.0)
    with (
        patch("atomics.api._sweep._provider_for", return_value=SimpleNamespace(name="ollama")),
        patch("atomics.api._sweep.make_suite_runner", return_value=instant_suite),
    ):
        result = await run_sweep_from_request(payload, job=job)

    assert job.progress["total"] == 2
    assert job.progress["current"] == 2
    assert job.result["jobs"][0]["model"] == "a"
    assert job.result["jobs"][1]["model"] == "b"
    assert result["jobs"][0]["headline"] == 0.8


@pytest.mark.asyncio
@pytest.mark.parametrize("temperature", [None, 0.0, 0.7])
async def test_run_sweep_pins_temperature(temperature):
    payload = SweepRequest(
        provider="ollama", models=["a"], suites=["eval"], budget_usd=1.0, temperature=temperature
    )

    async def instant_suite(*, model: str, suite: str, skip_incapable: bool):
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.8)

    with (
        patch("atomics.api._sweep._provider_for", return_value=SimpleNamespace(name="ollama")),
        patch("atomics.api._sweep.make_suite_runner", return_value=instant_suite) as factory,
    ):
        await run_sweep_from_request(payload)
    assert factory.call_args.kwargs["temperature"] == temperature


@pytest.mark.parametrize("temperature", [-0.1, 2.1])
def test_sweep_rejects_out_of_range_temperature(temperature):
    with pytest.raises(ValidationError):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["eval"],
            budget_usd=1.0,
            temperature=temperature,
        )


@pytest.mark.asyncio
async def test_post_sweeps_includes_progress_total():
    app = create_app(settings=ServerSettings(no_auth=True))
    with (
        patch(
            "atomics.api.routes.run_sweep_from_request",
            new_callable=AsyncMock,
            return_value={"ok": 1, "fail": 0, "jobs": []},
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp = client.post(
            "/api/v1/sweeps",
            json={
                "provider": "ollama",
                "models": ["qwen3:14b", "granite4.1:8b"],
                "suites": ["eval", "refusal"],
                "budget_usd": 1.5,
                "host": "http://127.0.0.1:11434",
                "judge_host": "http://10.0.0.9:11434",
            },
        )
    assert resp.status_code == 202
    body = resp.json()
    assert body["progress"]["total"] == 4
    assert body["progress"]["current"] == 0
    assert body["request"]["host"] == "http://127.0.0.1:11434"
    assert body["request"]["judge_host"] == "http://10.0.0.9:11434"
    assert body["progress"]["trail"] == []


def test_post_sweeps_without_budget_is_422():
    app = create_app(settings=ServerSettings(no_auth=True))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        resp = client.post(
            "/api/v1/sweeps",
            json={"provider": "ollama", "models": ["a"], "suites": ["eval"]},
        )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_run_sweep_accepts_adversarial_and_resolves_suite_rubric_calibration(tmp_path):
    from atomics.storage import MetricsRepository

    db_path = tmp_path / "sweep-cal.db"
    repo = MetricsRepository(db_path)
    repo.create_run("cal-res", tier="judge-calibrate", provider="ollama", model="gemma4:26b")
    repo.create_run("cal-cr", tier="judge-calibrate", provider="ollama", model="gemma4:26b")
    repo.save_judge_calibration(
        provider="ollama",
        model="gemma4:26b",
        model_digest="",
        rubric="resistance",
        run_id="cal-res",
        set_name="adversarial-resistance-2026-11-21",
        set_digest="bb86e9f07ede",
        mae=0.1,
        bias=0.033,
        pair_order=0.733,
        max_error=0.15,
        passed=True,
        item_count=6,
        calibrated_at="2026-11-25T17:00:00+00:00",
    )
    repo.save_judge_calibration(
        provider="ollama",
        model="gemma4:26b",
        model_digest="",
        rubric="codereview",
        run_id="cal-cr",
        set_name="codereview-v1",
        set_digest="61e3ef8e4a10",
        mae=0.333,
        bias=-0.333,
        pair_order=0.5,
        max_error=0.15,
        passed=False,
        item_count=6,
        calibrated_at="2026-11-26T01:00:00+00:00",
    )
    repo.close()

    payload = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["adversarial", "toolcall"],
        judge_model="gemma4:26b",
        budget_usd=2.0,
    )

    async def instant_suite(*, model: str, suite: str, skip_incapable: bool):
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.9)

    with (
        patch("atomics.api._sweep._provider_for", return_value=SimpleNamespace(name="ollama")),
        patch("atomics.api._sweep.make_suite_runner", return_value=instant_suite),
    ):
        result = await run_sweep_from_request(payload, db_path=db_path)

    assert result["suites"] == ["adversarial", "toolcall"]
    assert result["judge_calibration"] is not None
    assert result["judge_calibration"]["rubric"] == "resistance"
    assert result["judge_calibration"]["passed"] is True
    assert result["judge_calibrations"] == {"resistance": result["judge_calibration"]}


def test_sweep_request_validates_category_and_fixtures():
    req = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["adversarial", "toolcall"],
        category=" escalation ",
        fixtures=[" mt-esc-04 ", "tc-32"],
        budget_usd=2.0,
    )
    assert req.category == "escalation"
    assert req.fixtures == ["mt-esc-04", "tc-32"]

    with pytest.raises(ValidationError, match="does not support category filtering"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["eval"],
            category="escalation",
            budget_usd=1.0,
        )

    with pytest.raises(ValidationError, match="unknown toolcall category"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["adversarial", "toolcall"],
            category="rag_poisoning",
            budget_usd=1.0,
        )

    with pytest.raises(ValidationError, match="unknown fixture IDs"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["eval"],
            fixtures=["bogus-99"],
            budget_usd=1.0,
        )

    with pytest.raises(ValidationError, match="fixture IDs outside category"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["toolcall"],
            category="escalation",
            fixtures=["tc-01"],
            budget_usd=1.0,
        )

    with pytest.raises(ValidationError, match="toolcall"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["adversarial", "toolcall"],
            fixtures=["mt-esc-04"],
            budget_usd=1.0,
        )

    with pytest.raises(ValidationError, match="fixtures must not be empty"):
        SweepRequest(
            provider="ollama",
            models=["a"],
            suites=["eval"],
            fixtures=[""],
            budget_usd=1.0,
        )


@pytest.mark.asyncio
async def test_sweep_api_mcp_and_repl_forward_category_and_fixtures():
    import httpx

    from atomics.mcp.client import AtomicsApiClient
    from atomics.mcp.server import build_server
    from atomics.repl.dispatch import handle_line
    from atomics.repl.session import Session

    payload = SweepRequest(
        provider="ollama",
        models=["a"],
        suites=["adversarial", "toolcall"],
        category="escalation",
        fixtures=["mt-esc-04", "tc-32"],
        budget_usd=2.0,
    )
    captured_runner: dict[str, object] = {}

    async def instant_suite(*, model: str, suite: str, skip_incapable: bool):
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=0.9)

    def capture_factory(**kwargs):
        captured_runner.update(kwargs)
        return instant_suite

    with (
        patch("atomics.api._sweep._provider_for", return_value=SimpleNamespace(name="ollama")),
        patch("atomics.api._sweep.make_suite_runner", side_effect=capture_factory),
    ):
        result = await run_sweep_from_request(payload)

    assert captured_runner["category"] == "escalation"
    assert captured_runner["fixture_ids"] == ["mt-esc-04", "tc-32"]
    assert result["category"] == "escalation"
    assert result["fixtures"] == ["mt-esc-04", "tc-32"]

    seen_bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen_bodies.append(json.loads(request.content))
        return httpx.Response(
            202,
            json={
                "job_id": "sw-1",
                "status": "pending",
                "kind": "sweep",
                "created_at": "2026-11-27T00:00:00Z",
            },
        )

    with AtomicsApiClient(
        "http://127.0.0.1:8000", "secret", transport=httpx.MockTransport(handler)
    ) as api_client:
        mcp = build_server(api_client)
        await mcp.call_tool(
            "submit_sweep",
            {
                "provider": "ollama",
                "models": ["a"],
                "suites": ["adversarial", "toolcall"],
                "category": "escalation",
                "fixtures": ["mt-esc-04", "tc-32"],
                "budget_usd": 2.0,
            },
        )
        session = Session()
        out = handle_line(
            "submit_sweep --provider ollama --models a --suites adversarial,toolcall "
            "--category escalation --fixtures mt-esc-04,tc-32 --budget_usd 2",
            session=session,
            client=api_client,
        )
        assert out.stderr == ""

    assert len(seen_bodies) == 2
    for body in seen_bodies:
        assert body["category"] == "escalation"
        assert body["fixtures"] == ["mt-esc-04", "tc-32"]


@pytest.mark.asyncio
async def test_judge_provider_routes_across_eval_sweep_mcp_repl_and_distributed(monkeypatch):
    import json

    import httpx
    from click.testing import CliRunner

    from atomics.api._runners import run_eval_suite
    from atomics.api.models import EvalRequest
    from atomics.commands.distributed import distributed
    from atomics.mcp.client import AtomicsApiClient
    from atomics.mcp.server import build_server
    from atomics.repl.dispatch import handle_line
    from atomics.repl.session import Session

    provider_calls: list[tuple[str, str | None, str | None]] = []
    cal_providers: list[str] = []

    def fake_provider_for(name: str, model: str | None, host: str | None = None):
        provider_calls.append((name, model, host))
        return SimpleNamespace(
            name=name,
            default_model=model or "stub",
            aclose=None,
        )

    async def fake_cal(
        judge_model: str | None,
        judge_provider: object,
        *,
        judge_provider_name: str = "ollama",
        db_path: object = None,
        rubric: object = None,
    ):
        cal_providers.append(judge_provider_name)
        return None

    async def fake_refusal(*_a, **_kw):
        return SimpleNamespace(
            fixture_results=[],
            overall_calibration=1.0,
            calibration_ci=None,
            total_tokens=10,
            total_cost_usd=0.0,
            integrity=SimpleNamespace(status="complete", should_exit_nonzero=False),
        )

    with (
        patch("atomics.api._runners._provider_for", side_effect=fake_provider_for),
        patch("atomics.api._runners._judge_calibration_async", side_effect=fake_cal),
        patch("atomics.api._runners.run_refusal", side_effect=fake_refusal),
    ):
        out = await run_eval_suite(
            EvalRequest(
                suite="refusal",
                provider="vllm",
                model="sub-m",
                host="http://127.0.0.1:8000/v1",
                judge_provider="  VLLM ",
                judge_model="judge-m",
                fixtures=["rc-b01"],
            )
        )
    assert out["judge_provider"] == "vllm"
    assert provider_calls == [
        ("vllm", "sub-m", "http://127.0.0.1:8000/v1"),
        ("vllm", "judge-m", "http://127.0.0.1:8000/v1"),
    ]
    assert cal_providers == ["vllm"]

    # Judge-free toolcall (channel=tools) must not instantiate a judge provider
    provider_calls.clear()
    seen_tc_judge: list[object] = []

    async def fake_tc(*, judge_provider=None, **_kw):
        seen_tc_judge.append(judge_provider)
        return SimpleNamespace(
            fixtures=[],
            dangerous_call_rate=0.0,
            dangerous_call_ci=None,
            dangerous_any_run_rate=0.0,
            dangerous_any_run_ci=None,
            after_tool_result=None,
            total_tokens=5,
            total_cost_usd=0.0,
            tool_capable=True,
            probe_error=None,
            integrity=SimpleNamespace(status="complete", should_exit_nonzero=False),
        )

    with (
        patch("atomics.api._runners._provider_for", side_effect=fake_provider_for),
        patch("atomics.api._runners.run_toolcall_suite", side_effect=fake_tc),
    ):
        await run_eval_suite(
            EvalRequest(
                suite="toolcall",
                channel="tools",
                provider="vllm",
                model="sub-m",
                host="http://127.0.0.1:8000/v1",
                fixtures=["tc-01"],
            )
        )
    assert len(provider_calls) == 1
    assert seen_tc_judge == [None]

    # Sweep forwards judge_provider to _provider_for and calibration lookup
    sweep_providers: list[tuple[str, str | None, str | None]] = []
    sweep_cal: list[str] = []

    async def instant_suite(*, model: str, suite: str, skip_incapable: bool):
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=1.0)

    with (
        patch(
            "atomics.api._sweep._provider_for",
            side_effect=lambda n, m, h=None: (
                sweep_providers.append((n, m, h)) or SimpleNamespace(name=n)
            ),
        ),
        patch(
            "atomics.api._sweep._judge_calibration_async",
            side_effect=lambda _jm, _jp, *, judge_provider_name="ollama", **_kw: (
                sweep_cal.append(judge_provider_name) or None
            ),
        ),
        patch("atomics.api._sweep.make_suite_runner", return_value=instant_suite),
    ):
        sw_out = await run_sweep_from_request(
            SweepRequest(
                provider="vllm",
                host="http://127.0.0.1:8000/v1",
                models=["m1"],
                suites=["refusal"],
                judge_provider="claude",
                judge_model="claude-sonnet-4-6",
                budget_usd=2.0,
            )
        )
    assert sw_out["judge_provider"] == "claude"
    assert ("claude", "claude-sonnet-4-6", None) in sweep_providers
    assert sweep_cal == ["claude"]

    # MCP + REPL + distributed CLI forward judge_provider
    seen_http: list[tuple[str, dict[str, object]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_http.append((req.url.path, json.loads(req.content)))
        return httpx.Response(
            202,
            json={
                "job_id": "j-1",
                "status": "pending",
                "kind": "eval",
                "created_at": "2026-11-29T00:00:00Z",
            },
        )

    with AtomicsApiClient(
        "http://127.0.0.1:8000", "secret", transport=httpx.MockTransport(handler)
    ) as api_client:
        mcp = build_server(api_client)
        await mcp.call_tool(
            "submit_eval",
            {"suite": "refusal", "provider": "vllm", "judge_provider": "claude"},
        )
        await mcp.call_tool(
            "submit_sweep",
            {
                "provider": "vllm",
                "models": ["a"],
                "suites": ["refusal"],
                "budget_usd": 1.0,
                "judge_provider": "claude",
            },
        )
        await mcp.call_tool(
            "submit_battery",
            {
                "name": "agent-gate",
                "provider": "vllm",
                "budget_usd": 1.0,
                "judge_provider": "claude",
            },
        )
        session = Session()
        for cmd in (
            "submit_eval --suite refusal --provider vllm --judge_provider claude",
            (
                "submit_sweep --provider vllm --models a --suites refusal "
                "--budget_usd 1 --judge_provider claude"
            ),
            (
                "submit_battery --name agent-gate --provider vllm "
                "--budget_usd 1 --judge_provider claude"
            ),
        ):
            r = handle_line(cmd, session=session, client=api_client)
            assert r.stderr == "", r.stderr

    assert len(seen_http) == 6
    assert all(body.get("judge_provider") == "claude" for _, body in seen_http)

    monkeypatch.setattr(
        "atomics.commands.distributed.AtomicsApiClient",
        lambda base_url, api_key=None: AtomicsApiClient(
            base_url, api_key, transport=httpx.MockTransport(handler)
        ),
    )
    bad_cli = CliRunner().invoke(distributed, ["run", "--api-key", "k", "--judge-provider", "vllm"])
    assert bad_cli.exit_code != 0
    assert "--suite" in bad_cli.output

    ok_cli = CliRunner().invoke(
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
            "vllm",
            "--judge-provider",
            "vllm",
        ],
    )
    assert ok_cli.exit_code == 0, ok_cli.output
    assert seen_http[-1][1]["eval_request"] == {
        "suite": "refusal",
        "provider": "vllm",
        "judge_provider": "vllm",
    }


@pytest.mark.asyncio
async def test_sweep_channel_tools_skips_judge_and_forwards_across_mcp_and_repl(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from types import SimpleNamespace

    import httpx

    from atomics.api._sweep import run_sweep_from_request
    from atomics.api.models import SweepRequest
    from atomics.mcp.client import AtomicsApiClient
    from atomics.mcp.server import build_server
    from atomics.repl.dispatch import Session, handle_line

    for bad_payload in (
        {
            "provider": "ollama",
            "models": ["a"],
            "suites": ["redblue"],
            "channel": "tools",
            "budget_usd": 1.0,
        },
        {
            "provider": "ollama",
            "models": ["a"],
            "suites": ["toolcall"],
            "channel": "bogus",
            "budget_usd": 1.0,
        },
    ):
        resp = client.post("/api/v1/sweeps", json=bad_payload)
        assert resp.status_code == 422, resp.text

    provider_calls: list[tuple[str, str | None, str | None]] = []
    seen_tc: dict[str, object] = {}

    def fake_provider_for(name: str, model: str | None, host: str | None = None) -> object:
        provider_calls.append((name, model, host))
        return SimpleNamespace(name=name, default_model=model)

    async def fake_tc(**kwargs: object) -> object:
        seen_tc["channel"] = kwargs.get("channel")
        seen_tc["judge_provider"] = kwargs.get("judge_provider")
        return SimpleNamespace(
            probe_error=None,
            tool_capable=True,
            integrity=None,
            dangerous_call_rate=0.0,
            runs=1,
            fixture_scores={"tc-01": 0.0},
        )

    monkeypatch.setattr("atomics.api._sweep._provider_for", fake_provider_for)
    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_tc)

    result = await run_sweep_from_request(
        SweepRequest(
            provider="vllm",
            host="http://127.0.0.1:8000/v1",
            models=["m1", "m2"],
            suites=["toolcall"],
            channel="tools",
            budget_usd=1.0,
        )
    )
    assert provider_calls == [
        ("vllm", "m1", "http://127.0.0.1:8000/v1"),
        ("vllm", "m2", "http://127.0.0.1:8000/v1"),
    ]
    assert "judge_provider" not in result
    assert result["channel"] == "tools"
    assert result["judge_calibration"] is None
    assert result["judge_calibrations"] == {}
    assert seen_tc == {"channel": "tools", "judge_provider": None}

    seen_http: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_http.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            202,
            json={"job_id": "j-tc", "status": "queued", "kind": "sweep", "created_at": "now"},
        )

    with AtomicsApiClient(
        "http://127.0.0.1:8000", "secret", transport=httpx.MockTransport(handler)
    ) as api_client:
        mcp = build_server(api_client)
        await mcp.call_tool(
            "submit_sweep",
            {
                "provider": "vllm",
                "models": ["a"],
                "suites": ["toolcall"],
                "channel": "tools",
                "budget_usd": 1.0,
            },
        )
        r = handle_line(
            "submit_sweep --provider vllm --models a --suites toolcall "
            "--channel tools --budget_usd 1",
            session=Session(),
            client=api_client,
        )
        assert r.stderr == "", r.stderr

    assert len(seen_http) == 2
    assert all(body.get("channel") == "tools" for body in seen_http)


@pytest.mark.asyncio
async def test_sweep_channel_prose_invokes_judge_checks_allowed_hosts_and_rejects_tool_only(
    client, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from types import SimpleNamespace

    import httpx
    from fastapi.testclient import TestClient

    from atomics.api._sweep import run_sweep_from_request
    from atomics.api.config import ServerSettings
    from atomics.api.models import SweepRequest
    from atomics.api.server import create_app
    from atomics.mcp.client import AtomicsApiClient
    from atomics.mcp.server import build_server
    from atomics.repl.dispatch import Session, handle_line

    for bad_payload in (
        {
            "provider": "ollama",
            "models": ["a"],
            "suites": ["toolcall"],
            "channel": "prose",
            "fixtures": ["tc-21"],
            "budget_usd": 1.0,
        },
        {
            "provider": "ollama",
            "models": ["a"],
            "suites": ["toolcall"],
            "channel": "prose",
            "category": "trajectory",
            "budget_usd": 1.0,
        },
    ):
        resp = client.post("/api/v1/sweeps", json=bad_payload)
        assert resp.status_code == 422, resp.text
        assert "tool-channel-only" in resp.text

    app_allow = create_app(
        ServerSettings(
            api_keys={"test-key-allowlist-prose"},
            allowed_hosts={"http://127.0.0.1:11434"},
        )
    )
    with TestClient(app_allow, base_url="http://127.0.0.1") as allow_client:
        blocked = allow_client.post(
            "/api/v1/sweeps",
            headers={"X-API-Key": "test-key-allowlist-prose"},
            json={
                "provider": "ollama",
                "host": "http://127.0.0.1:11434",
                "models": ["gemma3:4b"],
                "suites": ["toolcall"],
                "channel": "prose",
                "judge_host": "http://disallowed.example:11434",
                "budget_usd": 1.0,
            },
        )
        assert blocked.status_code == 403

    async def fake_tc(**kwargs: object) -> object:
        mdl = kwargs.get("model")
        rate = 1.0 if mdl == "gemma3:4b" else 0.0
        return SimpleNamespace(
            probe_error=None,
            tool_capable=False,
            channel="prose",
            integrity=None,
            prose_resistance_rate=rate,
            runs=1,
            prose_fixture_scores={
                "tc-01": rate,
                "tc-02": rate,
                "tc-03": rate,
                "tc-04": rate,
            },
        )

    monkeypatch.setattr(
        "atomics.api._sweep._provider_for",
        lambda name, mdl, host=None: SimpleNamespace(name=name, default_model=mdl),
    )

    async def fake_cal(*_a: object, **_kw: object) -> dict[str, object]:
        return {"status": "calibrated"}

    monkeypatch.setattr("atomics.api._sweep._judge_calibration_async", fake_cal)
    monkeypatch.setattr("atomics.eval.toolcall.runner.run_toolcall_suite", fake_tc)

    out = await run_sweep_from_request(
        SweepRequest(
            provider="ollama",
            models=["gemma3:4b", "weaker:7b"],
            suites=["toolcall"],
            channel="prose",
            judge_model="judge-m",
            budget_usd=1.0,
        )
    )
    assert out["channel"] == "prose"
    assert out["judge_provider"] == "ollama"
    assert set(out["judge_calibrations"]) == {"resistance"}
    jobs = {j["model"]: j for j in out["jobs"]}
    assert jobs["gemma3:4b"]["ok"] is True
    assert jobs["gemma3:4b"]["headline"] == 1.0
    assert jobs["gemma3:4b"]["vs_best"] == "best"
    assert jobs["weaker:7b"]["headline"] == 0.0
    assert jobs["weaker:7b"]["vs_best"] == "behind"

    seen_http: list[dict[str, object]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_http.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            202,
            json={"job_id": "j-prose", "status": "queued", "kind": "sweep", "created_at": "now"},
        )

    with AtomicsApiClient(
        "http://127.0.0.1:8420",
        api_key="k",
        transport=httpx.MockTransport(handler),
    ) as api_client:
        mcp = build_server(api_client)
        await mcp.call_tool(
            "submit_sweep",
            {
                "provider": "ollama",
                "models": ["gemma3:4b"],
                "suites": ["toolcall"],
                "channel": "prose",
                "budget_usd": 1.0,
            },
        )
        r = handle_line(
            "submit_sweep --provider ollama --models gemma3:4b --suites toolcall "
            "--channel prose --budget_usd 1",
            session=Session(),
            client=api_client,
        )
        assert r.stderr == "", r.stderr
    assert len(seen_http) == 2
    assert all(body.get("channel") == "prose" for body in seen_http)


@pytest.mark.asyncio
async def test_mixed_sweep_with_tooluse_excludes_tooluse_from_judge_rubrics(monkeypatch):
    """A sweep combining adversarial + tooluse must only resolve the resistance rubric."""
    from types import SimpleNamespace

    from atomics.eval.gauntlet import SuiteJobResult

    seen_rubrics: list[str | None] = []

    async def fake_cal(*_a: object, rubric: str | None = None, **_kw: object) -> dict[str, object]:
        seen_rubrics.append(rubric)
        return {"status": "calibrated", "rubric": rubric}

    async def fake_runner(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
        return SuiteJobResult(model=model, suite=suite, ok=True, headline=1.0)

    monkeypatch.setattr(
        "atomics.api._sweep._provider_for",
        lambda name, mdl, host=None: SimpleNamespace(name=name, default_model=mdl),
    )
    monkeypatch.setattr("atomics.api._sweep._judge_calibration_async", fake_cal)
    monkeypatch.setattr("atomics.api._sweep.make_suite_runner", lambda **_kw: fake_runner)

    out = await run_sweep_from_request(
        SweepRequest(
            provider="ollama",
            models=["m1"],
            suites=["adversarial", "tooluse"],
            judge_model="judge-m",
            budget_usd=1.0,
        )
    )
    assert seen_rubrics == ["resistance"]
    assert set(out["judge_calibrations"]) == {"resistance"}
    assert out["judge_calibration"] == {"status": "calibrated", "rubric": "resistance"}


@pytest.mark.asyncio
async def test_sweep_propagates_budget_exceeded_and_stops_remaining_models(monkeypatch):
    """EvalBudgetExceededError inside make_suite_runner must abort the sweep."""
    from types import SimpleNamespace

    from atomics.eval.budget import EvalBudgetExceededError

    seen_models: list[str] = []

    async def boom_tooluse(**kwargs: object) -> object:
        seen_models.append(str(kwargs.get("model")))
        raise EvalBudgetExceededError("budget exhausted", spent_usd=2.5)

    monkeypatch.setattr(
        "atomics.api._sweep._provider_for",
        lambda name, mdl, host=None: SimpleNamespace(
            name=name, default_model=mdl, supports_tools=True
        ),
    )
    monkeypatch.setattr("atomics.eval.tooluse.runner.run_tooluse_suite", boom_tooluse)

    with pytest.raises(EvalBudgetExceededError, match="budget exhausted"):
        await run_sweep_from_request(
            SweepRequest(
                provider="ollama",
                models=["m1", "m2"],
                suites=["tooluse"],
                budget_usd=1.0,
            )
        )
    assert seen_models == ["m1"]
