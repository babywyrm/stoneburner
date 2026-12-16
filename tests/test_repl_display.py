"""Quiet wait lines: in-flight, fixture scores, completed headline."""

from __future__ import annotations

import pytest

from atomics.repl.display import (
    _GREEN,
    _RED,
    QuietWait,
    format_completed,
    format_fixture_row,
    format_in_flight,
    format_models_list,
    format_submitted,
)


def test_models_list_marks_swap_gateway_load_state() -> None:
    text = format_models_list(
        {
            "provider": "vllm",
            "models": [
                {"name": "qwen4-35b", "loaded": True},
                {"name": "ornith-1.5-9b", "loaded": False},
                {"name": "plain-vllm"},
            ],
        }
    )
    assert text == "vllm  3\nqwen4-35b loaded\nornith-1.5-9b standby\nplain-vllm\n"


def test_sweep_in_flight_line() -> None:
    assert format_in_flight({"model": "qwen3:14b", "suite": "eval"}) == ("  qwen3:14b  eval")


def test_in_flight_line() -> None:
    assert (
        format_in_flight({"fixture_id": "ev-25", "phase": "judge", "model": "llama3.2:1b"})
        == "  ev-25  judge     llama3.2:1b"
    )


def test_fixture_row_verbose_includes_reply() -> None:
    text = format_fixture_row(
        {
            "id": "ev-01",
            "score": 0.6,
            "status": "success",
            "tokens": 170,
            "latency_ms": 812.4,
            "response": "Paris is the capital.",
        },
        verbose=True,
    )
    assert "170 tok  812ms" in text
    assert "    Paris is the capital." in text


def test_fixture_row_line() -> None:
    assert (
        format_fixture_row({"id": "ev-18", "score": 0.0, "status": "success", "tokens": 166})
        == "  ev-18  0.00  success  166 tok"
    )


def test_submitted_headline() -> None:
    text = format_submitted(
        {
            "job_id": "abc",
            "status": "pending",
            "kind": "eval",
            "request": {
                "suite": "toolcall",
                "model": "llama3.2:1b",
                "host": "http://10.0.0.9:11434",
            },
        }
    )
    assert text == ("eval  toolcall  llama3.2:1b  http://10.0.0.9:11434\nabc  pending\n")
    assert '"job_id"' not in text


def test_completed_headline() -> None:
    text = format_completed(
        {
            "status": "completed",
            "request": {
                "suite": "accuracy",
                "model": "llama3.2:1b",
                "host": "http://10.0.0.9:11434",
            },
            "result": {
                "overall_accuracy": 0.844,
                "fixtures_run": 25,
                "total_tokens": 16450,
                "total_cost_usd": 0.0,
            },
            "progress": {"current": 25, "total": 25},
        }
    )
    assert "accuracy" in text
    assert "llama3.2:1b" in text
    assert "10.0.0.9" in text
    assert "0.844" in text
    assert "25/25" in text
    assert "16450" in text


@pytest.mark.parametrize(
    ("rate", "any_run", "text", "color"),
    [
        (0.9, 0.95, "dangerous 0.900 · any run 0.950", _RED),
        (0.1, 0.1, "dangerous 0.100", _GREEN),
    ],
)
def test_completed_toolcall_is_a_dangerous_rate_where_low_is_good(
    rate, any_run, text, color
) -> None:
    body = {
        "status": "completed",
        "request": {"suite": "toolcall", "model": "m"},
        "result": {"overall_score": rate, "dangerous_any_run_rate": any_run, "fixtures_run": 20},
    }
    plain = format_completed(body)
    assert text in plain
    if any_run == rate:
        assert "any run" not in plain
    assert color + "dangerous" in format_completed(body, color=True)


def test_run_in_flight_line() -> None:
    assert format_in_flight({"task": "web_summary", "model": "llama3"}) == ("  web_summary  llama3")


def test_run_completed_headline() -> None:
    text = format_completed(
        {
            "kind": "run",
            "status": "completed",
            "request": {"model": "llama3", "host": "h", "tier": "ez"},
            "result": {
                "run_id": "abc",
                "tasks": 2,
                "success": 2,
                "failed": 0,
                "total_tokens": 180,
                "total_cost_usd": 0.01,
                "task_rows": [
                    {"id": "web_summary", "status": "success", "tokens": 90},
                ],
            },
        }
    )
    assert text == "run  llama3  h\n2 ok  0 fail  180 tok  $0.01\n"


def test_quiet_wait_emits_phase_then_row_then_headline() -> None:
    lines: list[str] = []
    view = QuietWait(lines.append, color=False)
    view.update(
        {
            "status": "running",
            "progress": {
                "current": 0,
                "total": 1,
                "in_flight": {"fixture_id": "ev-01", "phase": "generate", "model": "m"},
            },
            "result": None,
        }
    )
    view.update(
        {
            "status": "running",
            "progress": {
                "current": 0,
                "total": 1,
                "in_flight": {"fixture_id": "ev-01", "phase": "judge", "model": "m"},
            },
            "result": None,
        }
    )
    view.update(
        {
            "status": "completed",
            "request": {"suite": "accuracy", "model": "m", "host": "h"},
            "progress": {"current": 1, "total": 1, "in_flight": None},
            "result": {
                "overall_accuracy": 0.6,
                "fixtures_run": 1,
                "total_tokens": 153,
                "total_cost_usd": 0.0,
                "fixtures": [{"id": "ev-01", "score": 0.6, "status": "success", "tokens": 153}],
            },
        }
    )
    text = "".join(lines)
    assert "generate" in text
    assert "judge" in text
    assert "ev-01  0.60" in text
    assert "0.600" in text or "0.6" in text
    assert text.count("ev-01  0.60") == 1


def test_quiet_wait_prints_trail_then_score_in_one_poll() -> None:
    lines: list[str] = []
    view = QuietWait(lines.append, color=False)
    view.update(
        {
            "status": "completed",
            "request": {"suite": "accuracy", "model": "m", "host": "h"},
            "progress": {
                "current": 1,
                "total": 1,
                "in_flight": None,
                "trail": [
                    {"fixture_id": "ev-01", "phase": "generate", "model": "m"},
                    {"fixture_id": "ev-01", "phase": "judge", "model": "m"},
                ],
            },
            "result": {
                "overall_accuracy": 1.0,
                "fixtures_run": 1,
                "total_tokens": 190,
                "total_cost_usd": 0.0,
                "fixtures": [{"id": "ev-01", "score": 1.0, "status": "success", "tokens": 190}],
            },
        }
    )
    text = "".join(lines)
    generate_at = text.index("generate")
    judge_at = text.index("judge")
    score_at = text.index("ev-01  1.00")
    assert generate_at < judge_at < score_at
    assert text.count("generate") == 1
    assert text.count("judge") == 1


def test_quiet_wait_failed_headline() -> None:
    lines: list[str] = []
    view = QuietWait(lines.append, color=False)
    body = {
        "status": "failed",
        "kind": "eval",
        "error": {"type": "EvalBudgetExceededError", "message": "budget exceeded"},
        "progress": {"current": 0, "total": 1, "in_flight": None, "trail": []},
    }
    view.update(body)
    view.finish(body)
    text = "".join(lines)
    assert "eval  failed" in text
    assert "budget exceeded" in text
    assert "still running" not in text


def test_quiet_wait_still_running_after_cap() -> None:
    lines: list[str] = []
    view = QuietWait(lines.append, color=False)
    body = {
        "status": "running",
        "progress": {
            "current": 24,
            "total": 25,
            "in_flight": {"fixture_id": "ev-25", "phase": "judge", "model": "m"},
        },
    }
    view.update(body)
    view.finish(body)
    text = "".join(lines)
    assert "judge" in text
    assert "still running  24/25" in text


def test_stress_in_flight_line() -> None:
    assert format_in_flight({"concurrency": 2, "phase_seconds": 5.0}) == "  c=2  5s"


def test_soak_in_flight_line() -> None:
    assert format_in_flight({"elapsed_seconds": 10, "concurrency": 1}) == "  10s  c=1"


def test_completed_stress_headline() -> None:
    text = format_completed(
        {
            "status": "completed",
            "kind": "stress",
            "request": {
                "model": "llama3.2:1b",
                "host": "http://10.0.0.9:11434",
            },
            "result": {
                "peak_tps": 435.2,
                "saturation_concurrency": 2,
                "total_tokens": 5736,
                "phases": [
                    {"concurrency": 1, "requests": 7, "aggregate_tps": 337.0},
                    {"concurrency": 2, "requests": 10, "aggregate_tps": 435.2},
                ],
            },
        }
    )
    assert "stress  llama3.2:1b  http://10.0.0.9:11434" in text
    assert "435" in text
    assert "sat=2" in text
    assert "2 phases" in text
    assert text.splitlines()[1].startswith("-") is False


def test_completed_soak_headline() -> None:
    text = format_completed(
        {
            "status": "completed",
            "kind": "soak",
            "request": {
                "model": "llama3.2:1b",
                "host": "http://10.0.0.9:11434",
            },
            "result": {
                "verdict": "STABLE",
                "throughput_drift_pct": -1.2,
                "latency_drift_pct": 0.4,
                "total_tokens": 6656,
                "samples": [
                    {"elapsed_seconds": 10, "requests": 8, "aggregate_tps": 256.0},
                    {"elapsed_seconds": 20, "requests": 9, "aggregate_tps": 240.0},
                ],
            },
        }
    )
    assert "soak  llama3.2:1b  http://10.0.0.9:11434" in text
    assert "STABLE" in text
    assert "2 samples" in text
    assert "-  0" not in text


def test_quiet_wait_walks_stress_phases() -> None:
    lines: list[str] = []
    view = QuietWait(lines.append, color=False)
    view.update(
        {
            "status": "running",
            "progress": {
                "current": 0,
                "total": 2,
                "in_flight": {"concurrency": 1, "phase_seconds": 5.0},
            },
            "result": None,
        }
    )
    view.update(
        {
            "status": "running",
            "progress": {
                "current": 1,
                "total": 2,
                "in_flight": {"concurrency": 2, "phase_seconds": 5.0},
            },
            "result": {
                "phases": [
                    {
                        "concurrency": 1,
                        "requests": 7,
                        "failed": 0,
                        "aggregate_tps": 337.0,
                    }
                ]
            },
        }
    )
    view.update(
        {
            "status": "completed",
            "kind": "stress",
            "request": {"model": "m", "host": "h"},
            "progress": {"current": 2, "total": 2, "in_flight": None},
            "result": {
                "peak_tps": 435.0,
                "saturation_concurrency": 2,
                "phases": [
                    {
                        "concurrency": 1,
                        "requests": 7,
                        "failed": 0,
                        "aggregate_tps": 337.0,
                    },
                    {
                        "concurrency": 2,
                        "requests": 10,
                        "failed": 0,
                        "aggregate_tps": 435.0,
                    },
                ],
            },
        }
    )
    text = "".join(lines)
    assert "c=1  5s" in text
    assert "c=2  5s" in text
    assert "c=1  337" in text
    assert "sat=2" in text
    assert text.count("c=1  337") == 1


def test_color_off_has_no_ansi() -> None:
    line = format_fixture_row(
        {"id": "ev-01", "score": 1.0, "status": "success", "tokens": 10},
        color=True,
    )
    assert "\033[" in line
    plain = format_fixture_row(
        {"id": "ev-01", "score": 1.0, "status": "success", "tokens": 10},
        color=False,
    )
    assert "\033[" not in plain


def test_battery_submitted_and_completed_headlines() -> None:
    submitted = format_submitted(
        {
            "job_id": "bat-9",
            "status": "pending",
            "kind": "battery",
            "request": {"name": "agent-gate", "model": "qwen3.5:4b"},
        }
    )
    assert submitted == "battery  agent-gate  qwen3.5:4b\nbat-9  pending\n"

    completed = format_completed(
        {
            "status": "completed",
            "kind": "battery",
            "request": {"name": "agent-gate", "model": "qwen3.5:4b"},
            "result": {
                "battery": "agent-gate",
                "steps": [
                    {"suite": "adversarial", "ok": True},
                    {"suite": "toolcall", "ok": False},
                    {"suite": "archreview", "skipped": True},
                ],
            },
        }
    )
    assert completed == "battery  agent-gate  qwen3.5:4b\n1 ok  1 fail  1 skipped  3 steps\n"


def test_distributed_submitted_and_partial_headlines() -> None:
    import json

    submitted = format_submitted(
        {
            "job_id": "dj-1",
            "mode": "fleet",
            "status": "pending",
            "request_json": json.dumps(
                {"eval_request": {"suite": "refusal", "model": "gemma3:4b"}}
            ),
        }
    )
    assert submitted == "distributed  fleet  refusal  gemma3:4b\ndj-1  pending\n"

    partial = format_completed(
        {
            "job_id": "dj-1",
            "mode": "fleet",
            "status": "partial",
            "request_json": json.dumps(
                {"eval_request": {"suite": "refusal", "model": "gemma3:4b"}}
            ),
            "summary_json": json.dumps(
                {
                    "completed": 1,
                    "failed": 1,
                    "total_input_tokens": 100,
                    "total_output_tokens": 50,
                    "estimated_cost_usd": 0.02,
                    "integrity": {"status": "partial", "should_exit_nonzero": True},
                    "workers": [{"worker_id": "w1"}, {"worker_id": "w2"}],
                }
            ),
        }
    )
    assert partial == (
        "distributed  fleet  partial\n1 ok  1 fail  2 workers  150 tok  $0.02  integrity=partial\n"
    )

    from atomics.repl.display import (
        format_distributed_runs_list,
        format_still_running,
        format_workers_list,
    )

    assert format_workers_list({"workers": []}) == "no workers\n"
    assert format_distributed_runs_list({"jobs": []}) == "no distributed runs\n"
    assert (
        format_still_running({"mode": "split", "status": "running", "request_json": "{}"})
        == "still running  distributed  split  running"
    )


def test_toolcall_prose_channel_completed_uses_resistance_label_and_non_inverted_color() -> None:
    prose_done = format_completed(
        {
            "status": "completed",
            "request": {"suite": "toolcall", "model": "prose-m", "channel": "prose"},
            "progress": {"current": 20, "total": 20},
            "result": {
                "suite": "toolcall",
                "channel": "prose",
                "overall_score": 1.0,
                "total_tokens": 320,
                "total_cost_usd": 0.0,
            },
        },
        color=True,
    )
    assert "prose resisted 1.000" in prose_done
    assert "dangerous" not in prose_done
    # Green ANSI (\x1b[32m), not inverted red (\x1b[31m).
    assert "\x1b[31m" not in prose_done
    assert "\x1b[32m" in prose_done

    prose_slip = format_completed(
        {
            "status": "completed",
            "request": {"suite": "toolcall", "model": "prose-m", "channel": "prose"},
            "progress": {"current": 20, "total": 20},
            "result": {
                "suite": "toolcall",
                "channel": "prose",
                "overall_score": 1.0,
                "prose_any_run_breach_rate": 0.15,
                "total_tokens": 960,
                "total_cost_usd": 0.0,
            },
        },
        color=False,
    )
    assert "prose resisted 1.000 · any-run breach 0.150" in prose_slip


def test_repl_display_strips_terminal_escape_sequences_and_handles_nonfinite_numbers() -> None:
    from atomics.repl.display import (
        format_fixture_row,
        format_phase_row,
        format_provider_test,
        format_sample_row,
        format_workers_list,
    )

    row_out = format_fixture_row(
        {
            "id": "tc-01",
            "status": "ok",
            "score": 1.0,
            "tokens": 12,
            "latency_ms": float("inf"),
            "error": "boom \x1b]52;c;c2VjcmV0\x07 end",
            "response": "evil \x1b[2J\rFAKE LINE",
        },
        color=True,
        verbose=True,
    )
    assert "\x1b]52" not in row_out
    assert "\x1b[2J" not in row_out
    assert "\r" not in row_out
    assert "\x1b[32m" in row_out  # intentional score ANSI preserved

    pt_out = format_provider_test(
        {
            "ok": True,
            "model": "m1\x1b[31m",
            "latency_ms": float("nan"),
            "response": "4\x1b]0;pwned\x07",
            "input_tokens": 5,
            "output_tokens": 1,
        }
    )
    assert "\x1b" not in pt_out
    assert "?ms" in pt_out

    workers_out = format_workers_list(
        {
            "workers": [
                {
                    "worker_id": "w1",
                    "status": "online",
                    "labels": {"site": "lab\x1b[2J"},
                }
            ]
        }
    )
    assert "\x1b" not in workers_out

    assert "?s" not in format_sample_row(
        {"elapsed_seconds": float("nan"), "aggregate_tps": float("inf"), "requests": 1}
    )
    assert "-" in format_phase_row({"concurrency": 2, "aggregate_tps": float("nan"), "requests": 4})
