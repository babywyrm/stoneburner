"""Bounded stress and soak jobs: required budget, capped concurrency/duration."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from atomics.api._load import run_soak_from_request, run_stress_from_request
from atomics.api.config import ServerSettings
from atomics.api.jobs import Job, JobStatus
from atomics.api.models import (
    MAX_LOAD_PREDICT,
    MAX_SOAK_CONCURRENCY,
    MAX_SOAK_DURATION_SECONDS,
    MAX_STRESS_CONCURRENCY,
    MAX_STRESS_PHASE_SECONDS,
    SoakRequest,
    StressRequest,
)
from atomics.api.server import create_app
from atomics.eval.budget import GuardedProvider
from atomics.load.soak import SoakResult, SoakSample
from atomics.load.stress import ConcurrencyResult, StressResult


def test_stress_requires_a_budget():
    with pytest.raises(ValidationError):
        StressRequest(provider="ollama", model="qwen3:14b")


def test_stress_rejects_zero_budget():
    with pytest.raises(ValidationError):
        StressRequest(provider="ollama", model="qwen3:14b", budget_usd=0)


def test_stress_rejects_blank_model():
    with pytest.raises(ValidationError):
        StressRequest(provider="ollama", model="   ", budget_usd=1.0)


def test_stress_rejects_over_cap_concurrency():
    with pytest.raises(ValidationError):
        StressRequest(
            provider="ollama",
            model="qwen3:14b",
            budget_usd=1.0,
            max_concurrency=MAX_STRESS_CONCURRENCY + 1,
        )


def test_stress_rejects_over_cap_phase():
    with pytest.raises(ValidationError):
        StressRequest(
            provider="ollama",
            model="qwen3:14b",
            budget_usd=1.0,
            phase_seconds=MAX_STRESS_PHASE_SECONDS + 1,
        )


def test_soak_requires_a_budget():
    with pytest.raises(ValidationError):
        SoakRequest(provider="ollama", model="qwen3:14b")


def test_soak_rejects_over_cap_duration():
    with pytest.raises(ValidationError):
        SoakRequest(
            provider="ollama",
            model="qwen3:14b",
            budget_usd=1.0,
            duration_seconds=MAX_SOAK_DURATION_SECONDS + 1,
        )


def test_soak_rejects_over_cap_concurrency():
    with pytest.raises(ValidationError):
        SoakRequest(
            provider="ollama",
            model="qwen3:14b",
            budget_usd=1.0,
            concurrency=MAX_SOAK_CONCURRENCY + 1,
        )


def test_soak_rejects_interval_longer_than_duration():
    with pytest.raises(ValidationError, match="sample_interval"):
        SoakRequest(
            provider="ollama",
            model="qwen3:14b",
            budget_usd=1.0,
            duration_seconds=30,
            sample_interval=60,
        )


def test_soak_strips_model():
    req = SoakRequest(provider="ollama", model=" qwen3:14b ", budget_usd=1.0)
    assert req.model == "qwen3:14b"


@pytest.mark.asyncio
async def test_run_stress_meters_the_provider_and_caps_predict():
    payload = StressRequest(
        provider="ollama",
        model="qwen3:14b",
        budget_usd=2.0,
        max_concurrency=4,
        phase_seconds=5.0,
    )
    captured: dict = {}

    def fake_provider(name, model, host=None):
        return SimpleNamespace(name=name, model=model)

    result = StressResult(
        model="qwen3:14b",
        host="api",
        provider="ollama",
        peak_tps=12.5,
        saturation_concurrency=4,
        phases=[
            ConcurrencyResult(concurrency=1, requests=3, aggregate_tps=10.0, avg_latency_ms=100)
        ],
    )

    async def fake_run(provider, **kwargs):
        captured["provider"] = provider
        captured.update(kwargs)
        return result

    with (
        patch("atomics.api._load._provider_for", side_effect=fake_provider),
        patch("atomics.api._load.run_stress_provider", side_effect=fake_run),
    ):
        body = await run_stress_from_request(payload)

    assert isinstance(captured["provider"], GuardedProvider)
    assert captured["max_concurrency"] == 4
    assert captured["num_predict"] == MAX_LOAD_PREDICT
    assert "latencies" not in body["phases"][0]
    assert body["peak_tps"] == 12.5
    assert body["budget_usd"] == 2.0


@pytest.mark.asyncio
async def test_run_stress_forwards_host_to_provider():
    payload = StressRequest(
        provider="ollama",
        model="qwen3:14b",
        budget_usd=1.0,
        host="http://10.0.0.9:11434",
    )
    seen: dict = {}

    def fake_provider(name, model, host=None):
        seen["host"] = host
        return SimpleNamespace(name=name, model=model)

    result = StressResult(model="qwen3:14b", host="api", phases=[])

    async def fake_run(provider, **kwargs):
        return result

    with (
        patch("atomics.api._load._provider_for", side_effect=fake_provider),
        patch("atomics.api._load.run_stress_provider", side_effect=fake_run),
    ):
        await run_stress_from_request(payload)

    assert seen["host"] == "http://10.0.0.9:11434"


@pytest.mark.asyncio
async def test_run_stress_from_request_reports_start_then_done():
    payload = StressRequest(
        provider="ollama",
        model="qwen3:14b",
        budget_usd=1.0,
        max_concurrency=1,
        phase_seconds=5.0,
    )
    job = Job(job_id="s", kind="stress", status=JobStatus.RUNNING, created_at=0.0)
    snapshots: list[dict] = []

    result = StressResult(
        model="qwen3:14b",
        host="api",
        peak_tps=10.0,
        saturation_concurrency=1,
        phases=[
            ConcurrencyResult(
                concurrency=1,
                requests=3,
                failed=0,
                aggregate_tps=10.0,
                avg_latency_ms=100.0,
                p95_latency_ms=110.0,
            )
        ],
    )

    async def fake_run(provider, **kwargs):
        start = kwargs["on_phase_start"]
        done = kwargs["on_phase"]
        start(1)
        snapshots.append(dict(job.progress or {}))
        done(result.phases[0])
        snapshots.append(
            {
                "current": (job.progress or {}).get("current"),
                "in_flight": (job.progress or {}).get("in_flight"),
                "phases": list((job.result or {}).get("phases") or []),
            }
        )
        return result

    with (
        patch("atomics.api._load._provider_for", return_value=SimpleNamespace(name="ollama")),
        patch("atomics.api._load.run_stress_provider", side_effect=fake_run),
    ):
        await run_stress_from_request(payload, job=job)

    assert snapshots[0]["in_flight"] == {"concurrency": 1, "phase_seconds": 5.0}
    assert snapshots[1]["current"] == 1
    assert snapshots[1]["in_flight"] is None
    assert snapshots[1]["phases"][0]["concurrency"] == 1


@pytest.mark.asyncio
async def test_run_soak_meters_the_provider_and_caps_predict():
    payload = SoakRequest(
        provider="ollama",
        model="qwen3:14b",
        budget_usd=1.5,
        duration_seconds=60,
        concurrency=2,
        sample_interval=15,
    )
    captured: dict = {}

    def fake_provider(name, model, host=None):
        return SimpleNamespace(name=name, model=model)

    result = SoakResult(
        model="qwen3:14b",
        provider="ollama",
        concurrency=2,
        duration_seconds=60,
        verdict="STABLE",
        samples=[SoakSample(elapsed_seconds=15, requests=4, aggregate_tps=8.0)],
    )

    async def fake_run(provider, **kwargs):
        captured["provider"] = provider
        captured.update(kwargs)
        return result

    with (
        patch("atomics.api._load._provider_for", side_effect=fake_provider),
        patch("atomics.api._load.run_soak_provider", side_effect=fake_run),
    ):
        body = await run_soak_from_request(payload)

    assert isinstance(captured["provider"], GuardedProvider)
    assert captured["duration_seconds"] == 60.0
    assert captured["num_predict"] == MAX_LOAD_PREDICT
    assert body["verdict"] == "STABLE"
    assert body["samples"][0]["elapsed_seconds"] == 15


@pytest.mark.asyncio
async def test_post_stress_returns_a_job():
    app = create_app(settings=ServerSettings(no_auth=True))
    with (
        patch(
            "atomics.api.routes.run_stress_from_request",
            new_callable=AsyncMock,
            return_value={"verdict": None, "peak_tps": 1.0},
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp = client.post(
            "/api/v1/stress",
            json={
                "provider": "ollama",
                "model": "qwen3:14b",
                "budget_usd": 1.5,
            },
        )
    assert resp.status_code == 202
    assert resp.json()["kind"] == "stress"


@pytest.mark.asyncio
async def test_post_stress_202_progress_total_is_ladder_length():
    app = create_app(settings=ServerSettings(no_auth=True))
    with (
        patch(
            "atomics.api.routes.run_stress_from_request",
            new_callable=AsyncMock,
            return_value={"peak_tps": 1.0},
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp = client.post(
            "/api/v1/stress",
            json={
                "provider": "ollama",
                "model": "qwen3:14b",
                "budget_usd": 1.5,
                "max_concurrency": 2,
                "phase_seconds": 5.0,
            },
        )
    assert resp.status_code == 202
    assert resp.json()["progress"] == {
        "current": 0,
        "total": 2,
        "in_flight": None,
        "trail": [],
    }


def test_post_stress_without_budget_is_422():
    app = create_app(settings=ServerSettings(no_auth=True))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        resp = client.post(
            "/api/v1/stress",
            json={"provider": "ollama", "model": "qwen3:14b"},
        )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_post_soak_returns_a_job():
    app = create_app(settings=ServerSettings(no_auth=True))
    with (
        patch(
            "atomics.api.routes.run_soak_from_request",
            new_callable=AsyncMock,
            return_value={"verdict": "STABLE"},
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp = client.post(
            "/api/v1/soak",
            json={
                "provider": "ollama",
                "model": "qwen3:14b",
                "budget_usd": 1.0,
                "duration_seconds": 60,
            },
        )
    assert resp.status_code == 202
    assert resp.json()["kind"] == "soak"


@pytest.mark.asyncio
async def test_post_soak_202_progress_total_matches_actual_samples():
    app = create_app(settings=ServerSettings(no_auth=True))
    with (
        patch(
            "atomics.api.routes.run_soak_from_request",
            new_callable=AsyncMock,
            return_value={"verdict": "STABLE"},
        ),
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        resp = client.post(
            "/api/v1/soak",
            json={
                "provider": "ollama",
                "model": "qwen3:14b",
                "budget_usd": 1.0,
                "duration_seconds": 30,
                "sample_interval": 10,
            },
        )
    assert resp.status_code == 202
    assert resp.json()["progress"] == {
        "current": 0,
        "total": 2,
        "in_flight": None,
        "trail": [],
    }


def test_post_soak_hour_long_duration_is_422():
    app = create_app(settings=ServerSettings(no_auth=True))
    with TestClient(app, base_url="http://127.0.0.1") as client:
        resp = client.post(
            "/api/v1/soak",
            json={
                "provider": "ollama",
                "model": "qwen3:14b",
                "budget_usd": 1.0,
                "duration_seconds": 7200,
            },
        )
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_run_soak_from_request_reports_start_then_done():
    payload = SoakRequest(
        provider="ollama",
        model="qwen3:14b",
        budget_usd=1.0,
        duration_seconds=30,
        concurrency=2,
        sample_interval=10,
    )
    job = Job(job_id="sk", kind="soak", status=JobStatus.RUNNING, created_at=0.0)
    snapshots: list[dict] = []
    sample = SoakSample(
        elapsed_seconds=10.0,
        requests=4,
        failed=0,
        aggregate_tps=8.0,
        avg_latency_ms=100.0,
        p95_latency_ms=120.0,
    )
    result = SoakResult(
        model="qwen3:14b",
        provider="ollama",
        concurrency=2,
        duration_seconds=30,
        verdict="STABLE",
        samples=[sample],
    )

    async def fake_run(provider, **kwargs):
        kwargs["on_sample_start"](10.0)
        snapshots.append(dict(job.progress or {}))
        kwargs["on_sample"](sample)
        snapshots.append(
            {
                "current": (job.progress or {}).get("current"),
                "in_flight": (job.progress or {}).get("in_flight"),
                "samples": list((job.result or {}).get("samples") or []),
            }
        )
        return result

    with (
        patch("atomics.api._load._provider_for", return_value=SimpleNamespace(name="ollama")),
        patch("atomics.api._load.run_soak_provider", side_effect=fake_run),
    ):
        await run_soak_from_request(payload, job=job)

    assert snapshots[0]["in_flight"] == {"elapsed_seconds": 10.0, "concurrency": 2}
    assert snapshots[1]["current"] == 1
    assert snapshots[1]["in_flight"] is None
    assert snapshots[1]["samples"][0]["elapsed_seconds"] == 10.0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["stress", "soak"])
async def test_load_runners_error_mapping(kind):
    from fastapi import HTTPException

    from atomics.eval.budget import EvalBudgetExceededError

    if kind == "stress":
        payload = StressRequest(provider="ollama", model="qwen3:14b", budget_usd=1.0)
        runner = run_stress_from_request
        target = "atomics.api._load.run_stress_provider"
    else:
        payload = SoakRequest(
            provider="ollama",
            model="qwen3:14b",
            budget_usd=1.0,
            duration_seconds=30,
            sample_interval=10,
        )
        runner = run_soak_from_request
        target = "atomics.api._load.run_soak_provider"

    with patch("atomics.api._load._provider_for", return_value=SimpleNamespace(name="ollama")):
        with patch(target, side_effect=HTTPException(status_code=503, detail="down")):
            with pytest.raises(HTTPException) as exc_http:
                await runner(payload)
            assert exc_http.value.status_code == 503

        with patch(target, side_effect=EvalBudgetExceededError("over")):
            with pytest.raises(EvalBudgetExceededError):
                await runner(payload)

        with patch(target, side_effect=RuntimeError("boom")):
            with pytest.raises(HTTPException) as exc_rt:
                await runner(payload)
            assert exc_rt.value.status_code == 400
            assert "boom" in exc_rt.value.detail
