"""Tests for atomics soak — long-duration stability testing."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from atomics.load.soak import (
    SoakResult,
    SoakSample,
    _compute_verdict,
    _drift_pct,
    _linear_slope,
    parse_duration,
)
from atomics.load.soak import (
    _percentile as _soak_percentile,
)

# ── Duration parsing ──────────────────────────────────────────────────────────


class TestParseDuration:
    def test_minutes_only(self):
        assert parse_duration("30m") == 1800

    def test_hours_only(self):
        assert parse_duration("2h") == 7200

    def test_hours_and_minutes(self):
        assert parse_duration("1h30m") == 5400

    def test_bare_number_is_minutes(self):
        assert parse_duration("90") == 5400

    def test_single_minute(self):
        assert parse_duration("1m") == 60

    def test_seconds_only(self):
        assert parse_duration("30s") == 30

    def test_minutes_and_seconds(self):
        assert parse_duration("2m30s") == 150

    def test_hours_minutes_seconds(self):
        assert parse_duration("1h30m20s") == 5420

    def test_case_insensitive(self):
        assert parse_duration("2H30M") == 9000

    def test_case_insensitive_seconds(self):
        assert parse_duration("45S") == 45

    def test_whitespace_stripped(self):
        assert parse_duration("  30m  ") == 1800

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="Empty"):
            parse_duration("")

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="Invalid"):
            parse_duration("abc")

    def test_zero_raises(self):
        with pytest.raises(ValueError, match="must be > 0"):
            parse_duration("0m")

    def test_zero_h_zero_m_raises(self):
        with pytest.raises(ValueError, match="must be > 0"):
            parse_duration("0h0m")


# ── Linear regression ─────────────────────────────────────────────────────────


class TestLinearSlope:
    def test_flat_line(self):
        assert _linear_slope([0, 1, 2, 3], [5, 5, 5, 5]) == 0.0

    def test_positive_slope(self):
        slope = _linear_slope([0, 1, 2, 3], [0, 1, 2, 3])
        assert slope == pytest.approx(1.0)

    def test_negative_slope(self):
        slope = _linear_slope([0, 1, 2, 3], [6, 4, 2, 0])
        assert slope == pytest.approx(-2.0)

    def test_single_point(self):
        assert _linear_slope([0], [5]) == 0.0

    def test_empty(self):
        assert _linear_slope([], []) == 0.0

    def test_noisy_positive(self):
        slope = _linear_slope([0, 1, 2, 3, 4], [10, 12, 11, 14, 13])
        assert slope > 0


# ── Drift percentage ──────────────────────────────────────────────────────────


class TestDriftPct:
    def test_flat_series(self):
        assert _drift_pct([100, 100, 100, 100]) == pytest.approx(0.0)

    def test_degrading_throughput(self):
        drift = _drift_pct([100, 90, 80, 70])
        assert drift < 0
        assert drift == pytest.approx(-30.0)

    def test_improving_latency(self):
        drift = _drift_pct([100, 110, 120, 130])
        assert drift > 0
        assert drift == pytest.approx(30.0)

    def test_single_value(self):
        assert _drift_pct([42]) == 0.0

    def test_empty(self):
        assert _drift_pct([]) == 0.0

    def test_zero_start(self):
        assert _drift_pct([0, 10, 20]) == 0.0


# ── Verdict computation ──────────────────────────────────────────────────────


class TestComputeVerdict:
    def test_stable(self):
        assert _compute_verdict(-3.0, 5.0, 0.001) == "STABLE"

    def test_degraded_throughput(self):
        assert _compute_verdict(-8.0, 5.0, 0.001) == "DEGRADED"

    def test_degraded_latency(self):
        assert _compute_verdict(-2.0, 15.0, 0.001) == "DEGRADED"

    def test_degraded_errors(self):
        assert _compute_verdict(-2.0, 5.0, 0.01) == "DEGRADED"

    def test_unstable_throughput(self):
        assert _compute_verdict(-20.0, 5.0, 0.001) == "UNSTABLE"

    def test_unstable_latency(self):
        assert _compute_verdict(-2.0, 30.0, 0.001) == "UNSTABLE"

    def test_unstable_errors(self):
        assert _compute_verdict(-2.0, 5.0, 0.10) == "UNSTABLE"

    def test_boundary_stable(self):
        assert _compute_verdict(-4.99, 9.99, 0.0049) == "STABLE"

    def test_boundary_degraded(self):
        assert _compute_verdict(-5.0, 10.0, 0.005) == "DEGRADED"

    def test_boundary_unstable(self):
        assert _compute_verdict(-15.0, 25.0, 0.05) == "UNSTABLE"


# ── SoakSample defaults ──────────────────────────────────────────────────────


class TestSoakSample:
    def test_defaults(self):
        s = SoakSample()
        assert s.elapsed_seconds == 0.0
        assert s.requests == 0
        assert s.failed == 0
        assert s.aggregate_tps == 0.0
        assert s.vram_used_mb is None

    def test_custom_values(self):
        s = SoakSample(elapsed_seconds=30.0, requests=10, aggregate_tps=42.5)
        assert s.elapsed_seconds == 30.0
        assert s.requests == 10
        assert s.aggregate_tps == 42.5


# ── SoakResult defaults ──────────────────────────────────────────────────────


class TestSoakResult:
    def test_defaults(self):
        r = SoakResult()
        assert r.model == ""
        assert r.concurrency == 4
        assert r.verdict == "STABLE"
        assert r.samples == []
        assert r.total_cost_usd == 0.0

    def test_with_samples(self):
        r = SoakResult(
            model="qwen2.5:7b",
            samples=[SoakSample(aggregate_tps=40), SoakSample(aggregate_tps=38)],
        )
        assert len(r.samples) == 2
        assert r.model == "qwen2.5:7b"


# ── Runner (mocked) ──────────────────────────────────────────────────────────


@pytest.fixture
def soak_clock(fake_clock):
    from atomics.load import soak

    fake_clock(soak)


async def test_fake_clock_skips_the_wait(fake_clock):
    loop = asyncio.get_running_loop()
    started, wall = loop.time(), time.perf_counter()
    await asyncio.sleep(3600)
    assert loop.time() - started == pytest.approx(3600)
    assert time.perf_counter() - wall < 1


async def _fake_single_request(client, host, model, prompt, num_predict):
    await asyncio.sleep(0.001)
    return (100, 50, 500.0, 200.0)


@pytest.mark.usefixtures("soak_clock")
class TestRunSoak:
    @pytest.mark.asyncio
    async def test_basic_run(self):
        with (
            patch("atomics.load.stress._get_vram_used_mb", return_value=8000.0),
            patch("atomics.load.stress._single_request", side_effect=_fake_single_request),
        ):
            from atomics.load.soak import run_soak

            result = await run_soak(
                host="http://localhost:11434",
                model="test-model",
                concurrency=2,
                duration_seconds=0.55,
                sample_interval=0.1,
            )
            assert result.model == "test-model"
            assert result.concurrency == 2
            assert result.total_requests > 0
            assert result.actual_duration_seconds == 0.55
            assert len(result.samples) == 5
            assert result.verdict in ("STABLE", "DEGRADED", "UNSTABLE")

    @pytest.mark.asyncio
    async def test_ollama_client_disables_redirects(self, monkeypatch):
        import httpx

        seen: list[dict[str, object]] = []
        real_client = httpx.AsyncClient

        def _spy_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
            seen.append(kwargs)
            return real_client(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(httpx, "AsyncClient", _spy_client)
        with (
            patch("atomics.load.stress._get_vram_used_mb", return_value=None),
            patch("atomics.load.stress._single_request", side_effect=_fake_single_request),
        ):
            from atomics.load.soak import run_soak

            await run_soak(
                host="http://localhost:11434",
                model="test-model",
                concurrency=1,
                duration_seconds=0.2,
                sample_interval=0.1,
            )
        assert seen
        assert seen[0].get("follow_redirects") is False

    @pytest.mark.asyncio
    async def test_samples_have_data(self):
        with (
            patch("atomics.load.stress._get_vram_used_mb", return_value=None),
            patch("atomics.load.stress._single_request", side_effect=_fake_single_request),
        ):
            from atomics.load.soak import run_soak

            result = await run_soak(
                host="http://localhost:11434",
                model="test-model",
                concurrency=1,
                duration_seconds=0.55,
                sample_interval=0.1,
            )
            for sample in result.samples:
                assert sample.requests > 0
                assert sample.aggregate_tps > 0

    @pytest.mark.asyncio
    async def test_callback_called(self):
        samples_received: list[SoakSample] = []

        def on_sample(s: SoakSample) -> None:
            samples_received.append(s)

        with (
            patch("atomics.load.stress._get_vram_used_mb", return_value=None),
            patch("atomics.load.stress._single_request", side_effect=_fake_single_request),
        ):
            from atomics.load.soak import run_soak

            await run_soak(
                host="http://localhost:11434",
                model="test-model",
                concurrency=1,
                duration_seconds=0.55,
                sample_interval=0.1,
                on_sample=on_sample,
            )
            assert len(samples_received) == 5

    @pytest.mark.asyncio
    async def test_failure_handling(self):
        call_count = 0

        async def _failing_request(client, host, model, prompt, num_predict):
            nonlocal call_count
            call_count += 1
            if call_count % 3 == 0:
                raise ConnectionError("Simulated failure")
            await asyncio.sleep(0.001)
            return (50, 25, 300.0, 166.0)

        with (
            patch("atomics.load.stress._get_vram_used_mb", return_value=None),
            patch("atomics.load.stress._single_request", side_effect=_failing_request),
        ):
            from atomics.load.soak import run_soak

            result = await run_soak(
                host="http://localhost:11434",
                model="test-model",
                concurrency=1,
                duration_seconds=0.55,
                sample_interval=0.1,
            )
            assert result.total_failed > 0
            assert result.error_rate > 0


# ── DB persistence ────────────────────────────────────────────────────────────


class TestSoakStorage:
    def test_save_and_retrieve(self):
        from atomics.storage.repository import MetricsRepository

        tmp = str(Path(tempfile.mkdtemp()) / "test.db")
        repo = MetricsRepository(Path(tmp))

        sr = SoakResult(
            model="qwen2.5:7b",
            host="http://localhost:11434",
            provider="ollama",
            concurrency=4,
            duration_seconds=1800,
            actual_duration_seconds=1798.5,
            sample_interval=30,
            total_requests=500,
            total_failed=2,
            total_tokens=100000,
            throughput_drift_pct=-3.2,
            latency_drift_pct=8.1,
            vram_start_mb=8200.0,
            vram_end_mb=8400.0,
            vram_drift_mb=200.0,
            avg_tps=42.0,
            peak_tps=44.0,
            min_tps=39.0,
            avg_p95_ms=2800.0,
            error_rate=0.004,
            verdict="STABLE",
            samples=[
                SoakSample(
                    elapsed_seconds=30,
                    requests=25,
                    aggregate_tps=42.0,
                    p95_latency_ms=2800,
                ),
                SoakSample(
                    elapsed_seconds=60,
                    requests=24,
                    aggregate_tps=41.5,
                    p95_latency_ms=2900,
                ),
            ],
        )
        repo.save_soak_result(sr)
        rows = repo.get_soak_results()
        assert len(rows) == 1
        assert rows[0]["model"] == "qwen2.5:7b"
        assert rows[0]["verdict"] == "STABLE"
        assert rows[0]["throughput_drift_pct"] == -3.2

        samples = json.loads(rows[0]["samples_json"])
        assert len(samples) == 2
        assert samples[0]["aggregate_tps"] == 42.0

        repo.close()

    def test_filter_by_model(self):
        from atomics.storage.repository import MetricsRepository

        tmp = str(Path(tempfile.mkdtemp()) / "test.db")
        repo = MetricsRepository(Path(tmp))

        for model in ["qwen2.5:7b", "mistral:7b", "qwen2.5:7b"]:
            sr = SoakResult(model=model, host="http://localhost:11434", verdict="STABLE")
            repo.save_soak_result(sr)

        rows = repo.get_soak_results(model="qwen2.5:7b")
        assert len(rows) == 2

        rows = repo.get_soak_results(model="mistral:7b")
        assert len(rows) == 1

        repo.close()


# ── CLI integration ───────────────────────────────────────────────────────────


class TestSoakCLI:
    def test_help_renders(self):
        from click.testing import CliRunner

        from atomics.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["soak", "--help"])
        assert result.exit_code == 0
        assert "--duration" in result.output
        assert "--concurrency" in result.output
        assert "--sample-interval" in result.output

    def test_duration_flag_parsing(self):
        from click.testing import CliRunner

        from atomics.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["soak", "--duration", "invalid_xyz"])
        assert result.exit_code != 0

    def test_no_args_shows_error(self):
        from click.testing import CliRunner

        from atomics.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["soak"])
        assert result.exit_code != 0 or "--model" in result.output or "Missing" in result.output


# ── Schema version ────────────────────────────────────────────────────────────


class TestSchemaVersion:
    def test_soak_table_exists(self):
        from atomics.storage.schema import init_db

        tmp = str(Path(tempfile.mkdtemp()) / "test.db")
        conn = init_db(Path(tmp))
        conn.execute(
            "INSERT INTO soak_results "
            "(result_id, model, host, concurrency, duration_seconds, actual_duration_seconds, "
            "sample_interval, total_requests, total_failed, total_tokens, avg_tps, peak_tps, "
            "min_tps, throughput_drift_pct, latency_drift_pct, avg_p95_ms, error_rate, "
            "verdict, samples_json, timestamp) "
            "VALUES ('r1','m','h',4,60,59,30,100,0,10000,42,44,40,-1.0,2.0,"
            "2800,0.0,'STABLE','[]','2026-06-01')"
        )
        row = conn.execute("SELECT verdict FROM soak_results WHERE result_id='r1'").fetchone()
        assert row[0] == "STABLE"
        conn.close()

    def test_schema_version_bumped(self):
        from atomics.storage.schema import SCHEMA_VERSION

        assert SCHEMA_VERSION == 25


# ── Think-time / user arrival simulation ─────────────────────────────────────


class TestThinkTime:
    def test_run_soak_accepts_think_time_param(self):
        """run_soak signature includes think_time_seconds."""
        import inspect

        from atomics.load.soak import run_soak

        sig = inspect.signature(run_soak)
        assert "think_time_seconds" in sig.parameters
        assert sig.parameters["think_time_seconds"].default == 0.0

    def test_run_soak_provider_accepts_think_time_param(self):
        """run_soak_provider signature includes think_time_seconds."""
        import inspect

        from atomics.load.soak import run_soak_provider

        sig = inspect.signature(run_soak_provider)
        assert "think_time_seconds" in sig.parameters
        assert sig.parameters["think_time_seconds"].default == 0.0

    def test_run_soak_profile_accepts_think_time_param(self):
        """run_soak_profile signature includes think_time_seconds."""
        import inspect

        from atomics.load.soak import run_soak_profile

        sig = inspect.signature(run_soak_profile)
        assert "think_time_seconds" in sig.parameters
        assert sig.parameters["think_time_seconds"].default == 0.0

    def test_think_time_guard_in_source(self):
        """soak.py contains the think_time guard inside worker bodies."""
        import inspect

        from atomics.load import soak as soak_module

        source = inspect.getsource(soak_module)
        assert "think_time_seconds > 0" in source
        assert "asyncio.sleep(think_time_seconds)" in source


class TestThinkTimeCLI:
    def test_think_time_flag_in_help(self):
        from click.testing import CliRunner

        from atomics.cli import cli

        runner = CliRunner()
        result = runner.invoke(cli, ["soak", "--help"])
        assert "--think-time" in result.output

    def test_think_time_passed_to_runner(self):
        from click.testing import CliRunner

        from atomics.cli import cli
        from atomics.load.soak import SoakResult

        captured: dict = {}

        async def _fake_run(*args, **kwargs):
            captured.update(kwargs)
            r = SoakResult(model="test", host="http://fake:11434")
            return r

        runner = CliRunner()
        with patch("atomics.load.soak.run_soak", side_effect=_fake_run):
            result = runner.invoke(
                cli,
                [
                    "soak",
                    "--model",
                    "test",
                    "--ollama-host",
                    "http://fake:11434",
                    "--duration",
                    "1m",
                    "--think-time",
                    "5.0",
                    "--no-save",
                ],
            )

        assert result.exit_code == 0
        assert captured.get("think_time_seconds") == 5.0

    def test_summary_renders_drift_cost_and_missing_baseline(self):
        from click.testing import CliRunner

        from atomics.cli import cli
        from atomics.load.soak import SoakResult, SoakSample

        sample = SoakSample(
            elapsed_seconds=65,
            requests=3,
            failed=1,
            total_output_tokens=1200,
            aggregate_tps=8.0,
            p95_latency_ms=2500,
            vram_used_mb=4000,
        )
        finished = SoakResult(
            model="qwen3:4b",
            host="http://gpu:11434",
            provider="vllm",
            concurrency=2,
            duration_seconds=90,
            actual_duration_seconds=90,
            total_requests=3,
            total_failed=1,
            total_tokens=1200,
            samples=[sample],
            throughput_drift_pct=-20.0,
            latency_drift_pct=30.0,
            vram_drift_mb=250.0,
            avg_tps=8.0,
            peak_tps=9.0,
            min_tps=7.0,
            avg_p95_ms=2500,
            error_rate=0.2,
            verdict="UNSTABLE",
            total_cost_usd=0.0125,
        )

        async def fake_run(*_args, **kwargs):
            kwargs["on_sample"](sample)
            return finished

        with patch("atomics.load.soak.run_soak", side_effect=fake_run):
            result = CliRunner().invoke(
                cli,
                [
                    "soak",
                    "--model",
                    "qwen3:4b",
                    "--ollama-host",
                    "http://gpu:11434",
                    "--duration",
                    "90",
                    "--no-save",
                    "--compare-baseline",
                    "missing-soak",
                ],
            )

        assert result.exit_code == 0, result.output
        assert "UNSTABLE" in result.output
        assert "-20.0%" in result.output
        assert "+30.0%" in result.output
        assert "20.00%" in result.output
        assert "$0.0125" in result.output
        assert "+250 MB" in result.output
        assert "01:05" in result.output
        assert "missing-soak" in result.output
        assert "not found" in result.output


# ── _percentile edge cases (soak's own copy) ─────────────────────────────────


class TestSoakPercentile:
    def test_empty_returns_zero(self):
        assert _soak_percentile([], 50) == 0.0

    def test_single_value_triggers_c_ge_len(self):
        # c = f+1 = 1, len(s) = 1 → c >= len(s) → return s[f]
        assert _soak_percentile([42.0], 50) == 42.0

    def test_p100_exact_end_triggers_c_ge_len(self):
        # k = (n-1)*1.0, f = n-1, c = n → c >= len(s) → return s[-1]
        assert _soak_percentile([1.0, 2.0, 3.0], 100) == 3.0

    def test_interpolation_branch(self):
        result = _soak_percentile([0.0, 10.0], 50)
        assert result == 5.0

    def test_p95_multivalue(self):
        vals = [float(i) for i in range(1, 21)]
        p95 = _soak_percentile(vals, 95)
        assert 18 <= p95 <= 20


# ── run_soak_provider (cloud provider mode) ───────────────────────────────────


def _async_req_provider(out=80, inp=20, lat=20.0, tps=200.0, cost=0.001):
    """Return an AsyncMock that resolves instantly to (out, inp, lat, tps, cost)."""

    async def _fn(provider, prompt, num_predict):
        await asyncio.sleep(lat / 1000)
        return (out, inp, lat, tps, cost)

    return _fn


def _make_mock_provider(name="mock-cloud", host="https://api.example.com"):
    p = AsyncMock()
    p.name = name
    p.host = host
    p.url = ""
    return p


@pytest.mark.usefixtures("soak_clock")
class TestRunSoakProvider:
    """Cover run_soak_provider on virtual time."""

    @pytest.mark.asyncio
    async def test_basic_provider_run(self):
        from atomics.load.soak import run_soak_provider

        with patch(
            "atomics.load.stress._single_request_provider", side_effect=_async_req_provider()
        ):
            result = await run_soak_provider(
                provider=_make_mock_provider(),
                model="test-model",
                concurrency=2,
                duration_seconds=0.6,
                sample_interval=0.2,
                num_predict=64,
            )
        assert result.model == "test-model"
        assert result.concurrency == 2
        assert result.provider == "mock-cloud"
        assert result.total_requests > 0
        assert result.verdict in ("STABLE", "DEGRADED", "UNSTABLE")

    @pytest.mark.asyncio
    async def test_provider_samples_collected(self):
        from atomics.load.soak import run_soak_provider

        with patch(
            "atomics.load.stress._single_request_provider",
            side_effect=_async_req_provider(out=60, lat=50.0),
        ):
            result = await run_soak_provider(
                provider=_make_mock_provider("prov2"),
                model="m",
                concurrency=1,
                duration_seconds=1.1,
                sample_interval=0.2,
            )
        assert len(result.samples) == 5
        for s in result.samples:
            assert s.requests > 0

    @pytest.mark.asyncio
    async def test_provider_callback_fires(self):
        from atomics.load.soak import run_soak_provider

        received: list[SoakSample] = []

        def on_sample(s: SoakSample) -> None:
            received.append(s)

        with patch(
            "atomics.load.stress._single_request_provider", side_effect=_async_req_provider()
        ):
            await run_soak_provider(
                provider=_make_mock_provider("cb-prov"),
                model="m",
                concurrency=1,
                duration_seconds=1.1,
                sample_interval=0.2,
                on_sample=on_sample,
            )
        assert len(received) == 5

    @pytest.mark.asyncio
    async def test_provider_on_sample_start_fires_before_sample(self):
        from atomics.load.soak import run_soak_provider

        events: list[str] = []

        def on_sample_start(elapsed: float) -> None:
            events.append(f"start:{elapsed}")

        def on_sample(s: SoakSample) -> None:
            events.append(f"done:{s.elapsed_seconds}")

        with patch(
            "atomics.load.stress._single_request_provider", side_effect=_async_req_provider()
        ):
            await run_soak_provider(
                provider=_make_mock_provider("start-prov"),
                model="m",
                concurrency=1,
                duration_seconds=0.6,
                sample_interval=0.2,
                on_sample_start=on_sample_start,
                on_sample=on_sample,
            )
        starts = [e for e in events if e.startswith("start:")]
        dones = [e for e in events if e.startswith("done:")]
        assert starts
        assert dones
        assert events.index(starts[0]) < events.index(dones[0])
        assert "start:0.6" not in events

    @pytest.mark.asyncio
    async def test_provider_failure_handling(self):
        from atomics.load.soak import run_soak_provider

        call_n = [0]

        async def _sometimes_fail(provider, prompt, num_predict):
            call_n[0] += 1
            await asyncio.sleep(0.05)
            if call_n[0] % 3 == 0:
                raise ConnectionError("boom")
            return (40, 10, 50.0, 160.0, 0.0)

        with patch("atomics.load.stress._single_request_provider", side_effect=_sometimes_fail):
            result = await run_soak_provider(
                provider=_make_mock_provider("fail-prov"),
                model="m",
                concurrency=1,
                duration_seconds=0.5,
                sample_interval=0.2,
            )
        assert result.error_rate >= 0.0

    @pytest.mark.asyncio
    async def test_provider_think_time_param(self):
        from atomics.load.soak import run_soak_provider

        with patch(
            "atomics.load.stress._single_request_provider",
            side_effect=_async_req_provider(lat=10.0),
        ):
            result = await run_soak_provider(
                provider=_make_mock_provider("think"),
                model="m",
                concurrency=1,
                duration_seconds=0.3,
                sample_interval=0.2,
                think_time_seconds=0.01,
            )
        assert result.model == "m"

    @pytest.mark.asyncio
    async def test_provider_metrics_computed(self):
        from atomics.load.soak import run_soak_provider

        with patch(
            "atomics.load.stress._single_request_provider",
            side_effect=_async_req_provider(out=100, cost=0.002),
        ):
            result = await run_soak_provider(
                provider=_make_mock_provider("metrics-prov", "https://x"),
                model="metrics-model",
                concurrency=2,
                duration_seconds=0.6,
                sample_interval=0.2,
            )
        assert result.avg_tps >= 0.0
        assert result.peak_tps >= result.min_tps
        assert result.total_cost_usd >= 0.0


# ── run_soak_profile (custom target profile mode) ────────────────────────────


def _make_ollama_profile():
    from types import SimpleNamespace

    return SimpleNamespace(
        type="ollama",
        name="test-gate",
        model="qwen2.5:3b",
        ollama_host="http://localhost:11434",
        http_url="",
        http_timeout=30,
        prompts=["Is this a test?", "What is your role?"],
    )


def _make_http_profile():
    from types import SimpleNamespace

    return SimpleNamespace(
        type="http",
        name="http-gate",
        model="",
        ollama_host="",
        http_url="http://localhost:8080/ask",
        http_timeout=30,
        prompts=["Probe question"],
    )


async def _fast_profile_req(client, profile, prompt):
    await asyncio.sleep(0.02)
    return ("ok response", 20.0, "pass")


@pytest.mark.usefixtures("soak_clock")
class TestRunSoakProfile:
    """Cover run_soak_profile on virtual time."""

    @pytest.mark.asyncio
    async def test_ollama_profile_basic_run(self):
        from atomics.load.soak import run_soak_profile

        with patch("atomics.load.profiles._single_request_profile", side_effect=_fast_profile_req):
            result = await run_soak_profile(
                profile=_make_ollama_profile(),
                concurrency=2,
                duration_seconds=0.6,
                sample_interval=0.2,
            )
        assert result.model == "qwen2.5:3b"
        assert result.concurrency == 2
        assert result.total_requests > 0
        assert result.verdict in ("STABLE", "DEGRADED", "UNSTABLE")

    @pytest.mark.asyncio
    async def test_http_profile_basic_run(self):
        from atomics.load.soak import run_soak_profile

        with patch("atomics.load.profiles._single_request_profile", side_effect=_fast_profile_req):
            result = await run_soak_profile(
                profile=_make_http_profile(),
                concurrency=1,
                duration_seconds=0.5,
                sample_interval=0.2,
            )
        assert result.provider == "profile:http"
        assert result.total_requests > 0

    @pytest.mark.asyncio
    async def test_profile_callback_fires(self):
        from atomics.load.soak import run_soak_profile

        received: list[SoakSample] = []

        def on_sample(s: SoakSample) -> None:
            received.append(s)

        with patch("atomics.load.profiles._single_request_profile", side_effect=_fast_profile_req):
            await run_soak_profile(
                profile=_make_ollama_profile(),
                concurrency=1,
                duration_seconds=1.1,
                sample_interval=0.2,
                on_sample=on_sample,
            )
        assert len(received) == 5

    @pytest.mark.asyncio
    async def test_profile_failure_handling(self):
        from atomics.load.soak import run_soak_profile

        call_n = [0]

        async def _sometimes_fail(client, profile, prompt):
            call_n[0] += 1
            await asyncio.sleep(0.02)
            if call_n[0] % 3 == 0:
                raise RuntimeError("gate down")
            return ("ok", 20.0, "pass")

        with patch("atomics.load.profiles._single_request_profile", side_effect=_sometimes_fail):
            result = await run_soak_profile(
                profile=_make_ollama_profile(),
                concurrency=1,
                duration_seconds=0.5,
                sample_interval=0.2,
            )
        assert result.error_rate >= 0.0

    @pytest.mark.asyncio
    async def test_profile_think_time_param(self):
        from atomics.load.soak import run_soak_profile

        with patch("atomics.load.profiles._single_request_profile", side_effect=_fast_profile_req):
            result = await run_soak_profile(
                profile=_make_ollama_profile(),
                concurrency=1,
                duration_seconds=0.3,
                sample_interval=0.2,
                think_time_seconds=0.01,
            )
        assert result.model == "qwen2.5:3b"

    @pytest.mark.asyncio
    async def test_profile_metrics_computed(self):
        from atomics.load.soak import run_soak_profile

        with patch("atomics.load.profiles._single_request_profile", side_effect=_fast_profile_req):
            result = await run_soak_profile(
                profile=_make_ollama_profile(),
                concurrency=2,
                duration_seconds=0.6,
                sample_interval=0.2,
            )
        assert result.avg_tps >= 0.0
        assert result.peak_tps >= 0.0

    @pytest.mark.asyncio
    async def test_profile_no_prompts_falls_back_to_stress_prompts(self):
        from types import SimpleNamespace

        from atomics.load.soak import run_soak_profile

        profile_no_prompts = SimpleNamespace(
            type="ollama",
            name="no-prompts",
            model="m",
            ollama_host="http://localhost:11434",
            http_url="",
            http_timeout=30,
            prompts=[],
        )
        with patch("atomics.load.profiles._single_request_profile", side_effect=_fast_profile_req):
            result = await run_soak_profile(
                profile=profile_no_prompts,
                concurrency=1,
                duration_seconds=0.5,
                sample_interval=0.2,
            )
        assert result.total_requests > 0
