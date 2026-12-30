"""Run a bounded multi-suite sweep for an API request.

The overnight driver lives in `atomics.eval.gauntlet`. This module is only the
trust-model adapter: required budget, named models, no status files, one job
result. Discovering every tag on the host is a CLI flag and stays one.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from atomics.api._runners import (
    _judge_calibration_async,
    _provider_for,
    resolve_judge_host_input,
)
from atomics.api.job_progress import SweepJobReporter, sweep_job_total
from atomics.api.jobs import Job
from atomics.api.models import SweepRequest
from atomics.eval.budget import BudgetMeter, EvalBudget, EvalBudgetExceededError
from atomics.eval.calibration import suite_rubric
from atomics.eval.gauntlet import SuiteJobResult, make_suite_runner, run_gauntlet
from atomics.providers.base import BaseProvider, aclose_providers


def sweep_uses_judge(payload: SweepRequest) -> bool:
    """Return True when a `SweepRequest` constructs and invokes a judge."""
    if any(s not in {"codegen", "toolcall", "tooluse"} for s in payload.suites):
        return True
    if "toolcall" in payload.suites:
        if (payload.channel or "both").strip().lower() != "tools":
            return True
        return bool(
            "judge_provider" in payload.model_fields_set
            or payload.judge_model
            or payload.judge_host
        )
    return False


async def run_sweep_from_request(
    payload: SweepRequest,
    job: Job | None = None,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run models × suites under one shared dollar ceiling."""
    meter = BudgetMeter(EvalBudget(budget_limit_usd=payload.budget_usd))
    reporter = None
    if job is not None:
        reporter = SweepJobReporter(
            job,
            provider=payload.provider,
            models=list(payload.models),
            suites=list(payload.suites),
            runs=payload.runs,
            budget_usd=payload.budget_usd,
            total=sweep_job_total(payload),
        )

    created: list[BaseProvider] = []
    judge_provider: BaseProvider | None = None
    uses_judge = sweep_uses_judge(payload)

    def provider_factory(model_name: str) -> BaseProvider:
        wrapped = meter.wrap(_provider_for(payload.provider, model_name, payload.host))
        created.append(wrapped)
        return wrapped

    judge_host = resolve_judge_host_input(
        payload.provider, payload.host, payload.judge_provider, payload.judge_host
    )

    try:
        if uses_judge:
            judge_provider = meter.wrap(
                _provider_for(payload.judge_provider, payload.judge_model, judge_host)
            )
            explicit_judge = bool(
                "judge_provider" in payload.model_fields_set
                or payload.judge_model
                or payload.judge_host
            )
            judged_suites = [
                s
                for s in payload.suites
                if s not in {"codegen", "tooluse"}
                and not (
                    s == "toolcall"
                    and (payload.channel or "both") == "tools"
                    and not explicit_judge
                )
            ]
            rubrics = list(
                dict.fromkeys(suite_rubric("accuracy" if s == "eval" else s) for s in judged_suites)
            )
            judge_cals: dict[str, dict[str, object] | None] = {
                r: await _judge_calibration_async(
                    payload.judge_model,
                    judge_provider,
                    judge_provider_name=payload.judge_provider,
                    db_path=db_path,
                    rubric=r,
                )
                for r in rubrics
            }
            judge_cal = (
                judge_cals[rubrics[0]]
                if len(rubrics) == 1
                else await _judge_calibration_async(
                    payload.judge_model,
                    judge_provider,
                    judge_provider_name=payload.judge_provider,
                    db_path=db_path,
                )
            )
        else:
            judge_cals = {}
            judge_cal = None
        inner = make_suite_runner(
            provider_factory=provider_factory,
            judge_provider=judge_provider,
            judge_model=payload.judge_model,
            runs=payload.runs,
            thinking=payload.thinking,
            thinking_budget=None,
            fixture_ids=payload.fixtures,
            category=payload.category,
            channel=payload.channel,
            effort=payload.effort,
            reasoning_mode=payload.reasoning_mode,
            temperature=payload.temperature,
        )

        async def run_suite(*, model: str, suite: str, skip_incapable: bool) -> SuiteJobResult:
            if reporter is not None:
                reporter.start(model, suite)
            result = await inner(model=model, suite=suite, skip_incapable=skip_incapable)
            if reporter is not None:
                reporter.done(result)
            return result

        results = await run_gauntlet(
            models=payload.models,
            suites=payload.suites,
            run_suite=run_suite,
            skip_incapable=False,
        )
    except HTTPException:
        raise
    except EvalBudgetExceededError:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await aclose_providers(judge_provider, *created)

    jobs = [asdict(row) for row in results]
    out: dict[str, Any] = {
        "provider": payload.provider,
        **({"judge_provider": payload.judge_provider} if uses_judge else {}),
        "models": list(payload.models),
        "suites": list(payload.suites),
        "runs": payload.runs,
        "budget_usd": payload.budget_usd,
        "total_cost_usd": round(meter.guard.total_cost, 6) if meter.guard is not None else 0.0,
        "judge_calibration": judge_cal,
        "judge_calibrations": judge_cals,
        "ok": sum(1 for row in results if row.ok),
        "fail": sum(1 for row in results if not row.ok),
        "jobs": jobs,
    }
    if payload.category is not None:
        out["category"] = payload.category
    if payload.channel is not None:
        out["channel"] = payload.channel
    if payload.fixtures is not None:
        out["fixtures"] = list(payload.fixtures)
    return out
