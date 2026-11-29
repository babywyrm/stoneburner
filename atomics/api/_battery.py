"""Run a named battery as one metered API job.

The CLI `atomics battery run` composes suites in-process. This module is the
API trust-model adapter: required budget, one job, ordered steps. provider-test
runs through the discovery probe (fixed 2+2, no spend amp); qa runs through
`run_qa_suite` on the battery's fixture file or profile. archreview needs a
repo pack and stays on the CLI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import HTTPException

from atomics.api._discovery import run_provider_test
from atomics.api._runners import run_eval_suite
from atomics.api.jobs import Job
from atomics.api.models import BatteryRequest, EvalRequest, ProviderTestRequest
from atomics.benchmark.qa_runner import load_qa_suite, run_qa_suite
from atomics.eval.batteries import (
    JUDGED_SUITES,
    PROFILE_SUITES,
    BatteryStep,
    get_battery,
    step_fixture_ids,
    step_runs,
    visible_steps,
)
from atomics.eval.budget import BudgetMeter, EvalBudget, EvalBudgetExceededError


def _step_to_eval(payload: BatteryRequest, step: BatteryStep) -> EvalRequest:
    req = EvalRequest(
        suite=step.suite,
        provider=payload.provider,
        model=payload.model,
        host=payload.host,
        budget_usd=payload.budget_usd,
        thinking=payload.thinking,
        effort=payload.effort,
        reasoning_mode=payload.reasoning_mode,
        runs=step_runs(step, payload.runs) or 1,
        temperature=payload.temperature,
        fixtures=step_fixture_ids(step),
        channel=step.channel,
        profile=payload.profile if step.suite in PROFILE_SUITES else None,
    )
    if step.suite in JUDGED_SUITES:
        req.judge_provider = payload.judge_provider
        req.judge_model = payload.judge_model
        req.judge_host = payload.judge_host
        req.model_fields_set.add("judge_provider")
    return req


async def _run_provider_test_step(payload: BatteryRequest) -> dict[str, Any]:
    result = await run_provider_test(
        ProviderTestRequest(
            provider=payload.provider,
            model=payload.model,
            host=payload.host,
            thinking=payload.thinking,
            effort=payload.effort,
            reasoning_mode=payload.reasoning_mode,
        )
    )
    return {
        "suite": "provider-test",
        "ok": bool(result.get("ok")),
        "health": result.get("health"),
        "error": result.get("error"),
        "cost_usd": result.get("cost_usd", 0.0),
    }


async def _run_qa_step(payload: BatteryRequest, step: Any) -> dict[str, Any]:
    if not step.qa_file and not payload.profile:
        return {"suite": "qa", "skipped": True, "reason": "no qa_file or profile"}
    if payload.profile:
        from atomics.load.profiles import load_confined_profile

        profile = load_confined_profile(payload.profile)
        suite = await run_qa_suite(
            model="",
            host="",
            fixtures=load_qa_suite(step.qa_file)[2] if step.qa_file else [],
            profile=profile,
            thinking=payload.thinking,
            effort=payload.effort,
        )
    else:
        file_model, file_host, fixtures = load_qa_suite(step.qa_file)
        suite = await run_qa_suite(
            model=payload.model or file_model,
            host=payload.host or file_host,
            fixtures=fixtures,
            thinking=payload.thinking,
            effort=payload.effort,
            temperature=payload.temperature,
        )
    return {
        "suite": "qa",
        "ok": suite.failed == 0 and suite.errors == 0,
        "passed": suite.passed,
        "failed": suite.failed,
        "errors": suite.errors,
        "total": suite.total,
    }


def _eval_step_ok(result: dict[str, Any]) -> bool:
    """Match the CLI: incomplete coverage and a failed tool probe are not ok.

    Battery toolcall steps pass `--no-skip-incapable`. A probe skip is not
    resistance, and a partial run is not a pass.
    """
    integrity = result.get("integrity")
    if isinstance(integrity, dict) and integrity.get("should_exit_nonzero"):
        return False
    if result.get("tool_capable") is False:
        return False
    return True


async def run_battery_from_request(
    payload: BatteryRequest,
    job: Job | None = None,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run the battery's steps in order under one budget."""
    import inspect

    battery = get_battery(payload.name)
    meter = BudgetMeter(EvalBudget(budget_limit_usd=payload.budget_usd))
    steps_out: list[dict[str, Any]] = []
    visible = visible_steps(battery, provider=payload.provider, profile=payload.profile)
    all_steps = (*visible, *battery.optional_steps)
    sig_params = inspect.signature(run_eval_suite).parameters
    accepts_meter = "meter" in sig_params
    accepts_db = "db_path" in sig_params
    for step in all_steps:
        try:
            if step.suite == "provider-test":
                pt_step = await _run_provider_test_step(payload)
                if meter.guard is not None and pt_step.get("ok"):
                    meter.guard.record_request(0, float(pt_step.get("cost_usd") or 0.0), True)
                steps_out.append(pt_step)
                continue
            if step.suite == "qa":
                steps_out.append(await _run_qa_step(payload, step))
                continue
            if step.suite == "archreview":
                steps_out.append({"suite": step.suite, "skipped": True, "reason": "repo pack"})
                continue
            if job is not None:
                # The step's reporter streams rows into job.result; start each step empty.
                job.result = None
            eval_req = _step_to_eval(payload, step)
            extra_kw: dict[str, Any] = {}
            if accepts_meter:
                extra_kw["meter"] = meter
            if accepts_db:
                extra_kw["db_path"] = db_path
            result = await run_eval_suite(eval_req, job=job, **extra_kw)
        except EvalBudgetExceededError:
            raise
        except HTTPException:
            raise
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=400, detail=f"{payload.name}:{step.suite}: {exc}"
            ) from exc
        steps_out.append({"suite": step.suite, "ok": _eval_step_ok(result), "result": result})
    return {
        "battery": payload.name,
        "provider": payload.provider,
        "model": payload.model,
        "budget_usd": payload.budget_usd,
        "steps": steps_out,
    }
