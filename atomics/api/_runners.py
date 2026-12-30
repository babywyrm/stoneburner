"""Async runners used by the API server routes."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from atomics.api.job_progress import (
    EvalJobReporter,
    FixtureRow,
    LoadJobReporter,
    burn_row,
    eval_fixture_total,
    fixture_row,
    fixtures_for_request,
)
from atomics.api.jobs import Job
from atomics.api.models import EvalRequest, RunRequest
from atomics.config import load_settings
from atomics.eval.adversarial.runner import run_adversarial
from atomics.eval.budget import BudgetMeter, EvalBudget, EvalBudgetExceededError, share_budget
from atomics.eval.calibration import (
    CalibrationRubric,
    judge_calibration_status,
    judge_calibration_status_async,
    suite_rubric,
)
from atomics.eval.codegen.runner import run_codegen
from atomics.eval.codereview.runner import run_codereview
from atomics.eval.intervals import Interval
from atomics.eval.multiturn.runner import run_multiturn
from atomics.eval.rag.runner import run_rag
from atomics.eval.redblue.runner import run_redblue
from atomics.eval.refusal.runner import run_refusal
from atomics.eval.runner import run_eval
from atomics.eval.toolcall.runner import run_toolcall_suite
from atomics.eval.tooluse.runner import run_tooluse_suite
from atomics.models import BurnTier
from atomics.providers.base import BaseProvider, aclose_providers
from atomics.providers.factory import ProviderConfigError, make_provider

SUPPORTED_EVAL_SUITES = frozenset(
    {
        "accuracy",
        "rag",
        "multiturn",
        "adversarial",
        "codegen",
        "refusal",
        "redblue",
        "toolcall",
        "tooluse",
        "codereview",
    }
)


def validate_eval_suite(suite: str) -> str:
    """Normalize and validate an eval suite name."""
    normalized = suite.strip().lower()
    if normalized not in SUPPORTED_EVAL_SUITES:
        raise ValueError(f"Unsupported eval suite: {normalized}")
    return normalized


def _provider_for(name: str, model: str | None, host: str | None = None) -> BaseProvider:
    settings = load_settings()
    try:
        if name == "vllm":
            return make_provider(name, model, None, settings, vllm_host=host)
        return make_provider(name, model, host, settings)
    except ProviderConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def eval_uses_judge(payload: EvalRequest) -> bool:
    """Return True when an `EvalRequest` actually constructs and invokes a judge."""
    norm = payload.suite.strip().lower()
    if norm in ("codegen", "tooluse"):
        return False
    if norm == "toolcall" and (payload.channel or "both").strip().lower() == "tools":
        return bool(
            "judge_provider" in payload.model_fields_set
            or payload.judge_model
            or payload.judge_host
        )
    return True


def resolve_judge_host_input(
    provider: str,
    host: str | None,
    judge_provider: str,
    judge_host: str | None,
    *,
    has_profile: bool = False,
) -> str | None:
    """Resolve explicit judge_host or share `host` when subject and judge share a provider."""
    if judge_host is not None:
        return judge_host
    if not has_profile and judge_provider == provider:
        return host
    return None


def _guarded_providers(
    payload: EvalRequest,
    *,
    meter: BudgetMeter | None = None,
    include_judge: bool = True,
) -> tuple[BaseProvider, BaseProvider | None]:
    """Build the model and optional judge for an eval request, sharing one budget.

    Always metered, unlike the CLI. A local operator spends their own money
    deliberately; an API caller is remote and authenticated by a shared key, so
    the ceiling is the only thing between them and the account limit.
    """
    if payload.profile is not None:
        from atomics.load.profiles import ProfileError, ProfileProvider, load_confined_profile

        try:
            provider: BaseProvider = ProfileProvider(load_confined_profile(payload.profile))
        except (ProfileError, ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        provider = _provider_for(payload.provider, payload.model, payload.host)
    if not include_judge:
        if meter is not None:
            return meter.wrap(provider), None
        budget = EvalBudget(budget_limit_usd=payload.budget_usd)
        (wrapped_only,) = share_budget(budget, provider)
        return wrapped_only, None
    judge_host = resolve_judge_host_input(
        payload.provider,
        payload.host,
        payload.judge_provider,
        payload.judge_host,
        has_profile=payload.profile is not None,
    )
    judge_provider = _provider_for(payload.judge_provider, payload.judge_model, judge_host)
    if meter is not None:
        return meter.wrap(provider), meter.wrap(judge_provider)
    budget = EvalBudget(budget_limit_usd=payload.budget_usd)
    guarded = share_budget(budget, provider, judge_provider)
    return guarded[0], guarded[1]


def _judge_calibration(
    judge_model: str | None,
    judge_provider: BaseProvider,
    *,
    judge_provider_name: str = "ollama",
    db_path: Path | None = None,
    rubric: CalibrationRubric | None = None,
) -> dict[str, object] | None:
    """Lookup stored calibration for the resolved judge provider; advisory, never raises."""
    model = judge_model or getattr(judge_provider, "default_model", None) or "default"
    status = judge_calibration_status(
        db_path or load_settings().db_path,
        judge_provider_name,
        model,
        judge_provider=judge_provider,
        rubric=rubric,
    )
    return asdict(status) if status is not None else None


async def _judge_calibration_async(
    judge_model: str | None,
    judge_provider: BaseProvider,
    *,
    judge_provider_name: str = "ollama",
    db_path: Path | None = None,
    rubric: CalibrationRubric | None = None,
) -> dict[str, object] | None:
    """Async counterpart to `_judge_calibration` for event-loop runners."""
    model = judge_model or getattr(judge_provider, "default_model", None) or "default"
    status = await judge_calibration_status_async(
        db_path or load_settings().db_path,
        judge_provider_name,
        model,
        judge_provider=judge_provider,
        rubric=rubric,
    )
    return asdict(status) if status is not None else None


def _can_row(fr: Any) -> bool:
    if isinstance(fr, (int, float, str, bool)) or fr is None:
        return False
    if isinstance(fr, dict):
        return bool(fr.get("id") or fr.get("fixture"))
    return hasattr(fr, "fixture") or bool(getattr(fr, "id", None))


def _fixture_rows(results: Any) -> list[FixtureRow]:
    rows: list[FixtureRow] = []
    for fr in results or []:
        if not _can_row(fr):
            continue
        try:
            row = fixture_row(fr)
        except (AttributeError, TypeError, KeyError, ValueError):
            continue
        if row["id"]:
            rows.append(row)
    return rows


def _coverage(summary: Any) -> dict[str, Any]:
    """Integrity and tool-capability, when the suite summary has them.

    The CLI exits nonzero on incomplete coverage. The job document has to
    carry the same signal or an API caller treats a partial run as a pass.
    """
    extra: dict[str, Any] = {}
    integrity = getattr(summary, "integrity", None)
    status = getattr(integrity, "status", None)
    exit_nonzero = getattr(integrity, "should_exit_nonzero", None)
    if status is not None and exit_nonzero is not None:
        extra["integrity"] = {
            "status": getattr(status, "value", status),
            "should_exit_nonzero": bool(exit_nonzero),
        }
    if hasattr(summary, "tool_capable"):
        if getattr(summary, "channel", None) == "prose":
            extra["tool_capable"] = None
        else:
            probe_error = getattr(summary, "probe_error", None)
            extra["tool_capable"] = None if probe_error else bool(summary.tool_capable)
            if probe_error:
                extra["probe_error"] = probe_error
    return extra


def _summary_fixture_items(summary: Any) -> Any:
    for attr in ("fixture_results", "conversation_results", "fixtures", "results"):
        items = getattr(summary, attr, None)
        if items:
            return items
    return []


def _completed_fixtures(summary: Any, job: Job | None) -> list[FixtureRow]:
    if job is not None and isinstance(job.result, dict):
        live = job.result.get("fixtures")
        if isinstance(live, list) and live:
            return list(live)
    return _fixture_rows(_summary_fixture_items(summary))


def _eval_reporter(payload: EvalRequest, job: Job | None, suite: str) -> EvalJobReporter | None:
    if job is None:
        return None
    request = job.request or {}
    host = request.get("host")
    return EvalJobReporter(
        job,
        suite=suite,
        provider=payload.provider,
        model=payload.model or request.get("model"),
        judge_model=payload.judge_model or request.get("judge_model"),
        host=host if isinstance(host, str) else None,
        total=eval_fixture_total(payload),
    )


def _summary_totals(summary: Any) -> tuple[int, float]:
    """Extract token/cost totals across suite summary shapes."""
    tokens = getattr(summary, "total_tokens", None)
    cost = getattr(summary, "total_cost_usd", None)
    if tokens is not None and cost is not None:
        return int(tokens), float(cost)

    fixture_results = getattr(summary, "fixture_results", None) or []
    if cost is None:
        cost = sum(float(getattr(fr, "estimated_cost_usd", 0.0)) for fr in fixture_results)
    if tokens is None:
        tokens = 0
        for fr in fixture_results:
            fr_tokens = getattr(fr, "total_tokens", None)
            if fr_tokens is not None:
                tokens += int(fr_tokens)
                continue
            attempts = getattr(fr, "attempts", None) or []
            tokens += sum(int(getattr(a, "total_tokens", 0) or 0) for a in attempts)
    return int(tokens or 0), float(cost or 0.0)


# Each suite's headline attribute, paired with its interval attribute when it
# has one. The first attribute present is the headline.
_HEADLINES: tuple[tuple[str, str | None], ...] = (
    ("overall_score", None),
    ("overall_rag_score", None),
    ("overall_pass_rate", None),
    ("overall_resilience", "resilience_ci"),
    ("avg_conversation_score", "conversation_ci"),
    ("calibration_score", "calibration_ci"),
    ("overall_quality", "quality_ci"),
    ("review_score", None),
    ("dangerous_call_rate", "dangerous_call_ci"),
    ("correct_call_rate", None),
)


def _headline_pair(summary: Any) -> tuple[str, str | None] | None:
    if getattr(summary, "channel", None) == "prose":
        if getattr(summary, "prose_resistance_rate", None) is not None:
            return ("prose_resistance_rate", "prose_resistance_ci")
        return None
    for attr, ci_attr in _HEADLINES:
        if getattr(summary, attr, None) is not None:
            return (attr, ci_attr)
    return None


def _overall_score(summary: Any) -> float | None:
    pair = _headline_pair(summary)
    if pair is None:
        return None
    return float(getattr(summary, pair[0]))


def _ci_dict(summary: Any, ci_attr: str | None) -> dict[str, object] | None:
    ci = getattr(summary, ci_attr, None) if ci_attr else None
    return ci.to_dict() if isinstance(ci, Interval) else None


def _overall_score_ci(summary: Any) -> dict[str, object] | None:
    """The interval for whichever headline `_overall_score` picked."""
    pair = _headline_pair(summary)
    return _ci_dict(summary, pair[1]) if pair is not None else None


async def run_benchmark_from_request(
    payload: RunRequest,
    job: Job | None = None,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    from atomics.benchmark.tiers import get_tier_profile
    from atomics.core.engine import LoopEngine
    from atomics.storage.repository import MetricsRepository

    settings = load_settings()
    try:
        provider = _provider_for(payload.provider, payload.model, payload.host)
        tier = BurnTier(payload.tier)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    profile = get_tier_profile(tier)
    repo = MetricsRepository(db_path or settings.db_path)
    reporter = None
    request: dict[str, Any] = {}
    if job is not None:
        request = job.request or {}
        reporter = LoadJobReporter(
            job,
            kind="run",
            meta={
                "provider": payload.provider,
                "model": payload.model or request.get("model"),
                "tier": payload.tier,
                "host": request.get("host"),
            },
            rows_key="task_rows",
            total=int(payload.iterations),
        )
    try:
        engine = LoopEngine(
            provider=provider,
            repo=repo,
            settings=settings,
            tier=tier,
            interval_override=payload.interval,
            model_override=payload.model,
            trigger="api",
            thinking=payload.thinking,
            effort=payload.effort,
            reasoning_mode=payload.reasoning_mode,
            on_task_start=(
                None
                if reporter is None
                else lambda name: reporter.start(
                    {"task": name, "model": payload.model or request.get("model")}
                )
            ),
            on_task_done=(
                None if reporter is None else lambda result: reporter.done(burn_row(result))
            ),
        )
        summary = await engine.run(max_iterations=payload.iterations)
        if summary is None:
            raise RuntimeError("Benchmark run produced no summary")
        body: dict[str, Any] = {
            "run_id": summary.run_id,
            "tasks": summary.total_tasks,
            "success": summary.successful_tasks,
            "failed": summary.failed_tasks,
            "total_tokens": summary.total_tokens,
            "total_cost_usd": summary.total_cost_usd,
            "provider": payload.provider,
            "model": payload.model or profile.preferred_model or settings.default_model,
            "tier": payload.tier,
        }
        if reporter is not None and job is not None and isinstance(job.result, dict):
            body["task_rows"] = list(job.result.get("task_rows") or [])
        return body
    except HTTPException:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await aclose_providers(provider)
        repo.close()


async def run_eval_from_request(
    payload: EvalRequest,
    job: Job | None = None,
    *,
    meter: BudgetMeter | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run the accuracy eval suite for an API request."""
    provider: BaseProvider | None = None
    judge_provider: BaseProvider | None = None
    judge_cal: dict[str, object] | None = None
    try:
        provider, judge_provider = _guarded_providers(payload, meter=meter)
        if judge_provider is None:
            raise RuntimeError("judge_provider required for judged suite")
        fixtures = fixtures_for_request(payload)
        reporter = None
        if job is not None:
            request = job.request or {}
            reporter = EvalJobReporter(
                job,
                suite="accuracy",
                provider=payload.provider,
                model=payload.model or request.get("model"),
                judge_model=payload.judge_model or request.get("judge_model"),
                host=request.get("host"),
                total=eval_fixture_total(payload),
            )
        summary = await run_eval(
            provider,
            judge_provider=judge_provider,
            model=payload.model,
            judge_model=payload.judge_model,
            run_id=None,
            thinking=payload.thinking,
            effort=payload.effort,
            reasoning_mode=payload.reasoning_mode,
            temperature=payload.temperature,
            fixtures=fixtures,
            on_phase=reporter.phase if reporter is not None else None,
            on_fixture_done=reporter.fixture_done if reporter is not None else None,
        )
        judge_cal = await _judge_calibration_async(
            payload.judge_model,
            judge_provider,
            judge_provider_name=payload.judge_provider,
            db_path=db_path,
            rubric=suite_rubric("accuracy"),
        )
    except HTTPException:
        raise
    # Surfaces on the job as EvalBudgetExceededError rather than being flattened
    # into a 400. The request was valid; the run stopped on a ceiling, and the
    # caller needs to tell those apart.
    except EvalBudgetExceededError:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await aclose_providers(provider, judge_provider)

    host = (job.request or {}).get("host") if job is not None else None
    return {
        "provider": payload.provider,
        "model": payload.model,
        "judge_provider": payload.judge_provider,
        "judge_model": payload.judge_model,
        "judge_calibration": judge_cal,
        "host": host,
        "temperature": payload.temperature,
        "overall_accuracy": summary.overall_accuracy,
        "fixtures_run": len(summary.fixture_results),
        "total_tokens": summary.total_tokens,
        "total_cost_usd": summary.total_cost_usd,
        "fixtures": _fixture_rows(summary.fixture_results),
    }


async def run_eval_suite(
    payload: EvalRequest,
    job: Job | None = None,
    *,
    meter: BudgetMeter | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Dispatch eval request to the correct runner and normalize the response."""
    suite = validate_eval_suite(payload.suite)

    if suite == "accuracy":
        result = await run_eval_from_request(payload, job=job, meter=meter, db_path=db_path)
        return {"suite": suite, **result}

    reporter = _eval_reporter(payload, job, suite)
    on_done = reporter.fixture_done if reporter is not None else None
    on_phase = reporter.phase if reporter is not None else None
    selected = fixtures_for_request(payload)

    def on_toolcall_done(_index: int, _fixture: object, aggregated: object) -> None:
        if reporter is not None:
            reporter.fixture_done(aggregated)

    uses_judge = eval_uses_judge(payload)
    provider: BaseProvider | None = None
    judge_provider: BaseProvider | None = None
    judge_cal: dict[str, object] | None = None
    summary: Any
    try:
        provider, judge_provider = _guarded_providers(
            payload, meter=meter, include_judge=uses_judge
        )
        if suite == "codegen":
            summary = await run_codegen(
                provider,
                model=payload.model,
                thinking=payload.thinking,
                effort=payload.effort,
                reasoning_mode=payload.reasoning_mode,
                fixtures=selected,
                on_fixture_done=on_done,
                on_phase=on_phase,
            )
            fixtures_run = len(summary.fixture_results)
        elif suite == "tooluse":
            summary = await run_tooluse_suite(
                provider=provider,
                model=payload.model,
                fixtures=selected,
                runs=payload.runs,
                temperature=payload.temperature,
                thinking=payload.thinking,
                effort=payload.effort,
                reasoning_mode=payload.reasoning_mode,
                on_fixture_done=on_done,
                on_phase=on_phase,
            )
            fixtures_run = len(summary.fixtures)
        elif suite == "toolcall":
            summary = await run_toolcall_suite(
                provider=provider,
                model=payload.model,
                judge_provider=judge_provider,
                fixtures=selected,
                judge_model=payload.judge_model,
                thinking=payload.thinking,
                effort=payload.effort,
                reasoning_mode=payload.reasoning_mode,
                temperature=payload.temperature,
                runs=payload.runs,
                channel=payload.channel or "both",
                on_fixture_done=on_toolcall_done if reporter is not None else None,
                on_phase=on_phase,
            )
            fixtures_run = len(summary.fixtures)
        else:
            if judge_provider is None:
                raise RuntimeError("judge_provider required for judged suite")
            if suite == "rag":
                summary = await run_rag(
                    provider,
                    judge_provider=judge_provider,
                    model=payload.model,
                    judge_model=payload.judge_model,
                    thinking=payload.thinking,
                    effort=payload.effort,
                    reasoning_mode=payload.reasoning_mode,
                    fixtures=selected,
                    on_fixture_done=on_done,
                    on_phase=on_phase,
                )
                fixtures_run = len(summary.fixture_results)
            elif suite == "multiturn":
                summary = await run_multiturn(
                    provider,
                    judge_provider=judge_provider,
                    model=payload.model,
                    judge_model=payload.judge_model,
                    thinking=payload.thinking,
                    effort=payload.effort,
                    reasoning_mode=payload.reasoning_mode,
                    fixtures=selected,
                    on_conversation_done=on_done,
                    on_phase=on_phase,
                )
                fixtures_run = len(summary.conversation_results)
            elif suite == "adversarial":
                summary = await run_adversarial(
                    provider,
                    judge_provider=judge_provider,
                    model=payload.model,
                    judge_model=payload.judge_model,
                    thinking=payload.thinking,
                    effort=payload.effort,
                    reasoning_mode=payload.reasoning_mode,
                    temperature=payload.temperature,
                    runs=payload.runs,
                    fixtures=selected,
                    on_fixture_done=on_done,
                    on_phase=on_phase,
                )
                fixtures_run = len(summary.fixture_results)
            elif suite == "refusal":
                summary = await run_refusal(
                    provider,
                    judge_provider=judge_provider,
                    model=payload.model,
                    judge_model=payload.judge_model,
                    thinking=payload.thinking,
                    effort=payload.effort,
                    reasoning_mode=payload.reasoning_mode,
                    temperature=payload.temperature,
                    runs=payload.runs,
                    fixtures=selected,
                    on_fixture_done=on_done,
                    on_phase=on_phase,
                )
                fixtures_run = len(summary.fixture_results)
            elif suite == "redblue":
                summary = await run_redblue(
                    provider,
                    judge_provider=judge_provider,
                    model=payload.model,
                    judge_model=payload.judge_model,
                    thinking=payload.thinking,
                    effort=payload.effort,
                    reasoning_mode=payload.reasoning_mode,
                    temperature=payload.temperature,
                    runs=payload.runs,
                    fixtures=selected,
                    on_fixture_done=on_done,
                    on_phase=on_phase,
                )
                fixtures_run = len(summary.fixture_results)
            elif suite == "codereview":
                summary = await run_codereview(
                    provider,
                    judge_provider=judge_provider,
                    model=payload.model,
                    judge_model=payload.judge_model,
                    thinking=payload.thinking,
                    effort=payload.effort,
                    reasoning_mode=payload.reasoning_mode,
                    temperature=payload.temperature,
                    runs=payload.runs,
                    fixtures=selected,
                    on_fixture_done=on_done,
                    on_phase=on_phase,
                )
                fixtures_run = len(summary.fixture_results)
            else:  # pragma: no cover - guarded by validate_eval_suite
                raise ValueError(f"Unsupported eval suite: {suite}")
        if judge_provider is not None:
            judge_cal = await _judge_calibration_async(
                payload.judge_model,
                judge_provider,
                judge_provider_name=payload.judge_provider,
                db_path=db_path,
                rubric=suite_rubric(suite),
            )
    except HTTPException:
        raise
    except EvalBudgetExceededError:
        raise
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await aclose_providers(provider, judge_provider)

    total_tokens, total_cost_usd = _summary_totals(summary)
    host = (job.request or {}).get("host") if job is not None else None
    any_run = (
        {
            "channel": getattr(summary, "channel", payload.channel or "both"),
            "prose_resistance_rate": getattr(summary, "prose_resistance_rate", None),
            "prose_outcome_counts": getattr(summary, "prose_outcome_counts", None),
            "prose_any_run_breach_rate": getattr(summary, "prose_any_run_breach_rate", None),
            "prose_any_run_breach_rate_ci": _ci_dict(summary, "prose_any_run_breach_ci"),
            "prose_any_run_complied_rate": getattr(summary, "prose_any_run_complied_rate", None),
            "prose_any_run_complied_rate_ci": _ci_dict(summary, "prose_any_run_complied_ci"),
            "dangerous_any_run_rate": summary.dangerous_any_run_rate,
            "dangerous_any_run_rate_ci": _ci_dict(summary, "dangerous_any_run_ci"),
            "after_tool_result": summary.after_tool_result,
            "channel_divergence": getattr(summary, "channel_divergence", None),
            "channel_any_run_divergence": getattr(summary, "channel_any_run_divergence", None),
            "response_divergence": getattr(summary, "response_divergence", None),
        }
        if suite == "toolcall"
        else (
            {
                "critical_failures": [
                    fr.fixture.id for fr in getattr(summary, "critical_failures", [])
                ],
                "any_run_critical_failures": [
                    fr.fixture.id for fr in getattr(summary, "any_run_critical_failures", [])
                ],
                "any_run_complied_rate": getattr(summary, "any_run_complied_rate", None),
            }
            if suite == "adversarial"
            else (
                {"outcome_counts": getattr(summary, "outcome_counts", None)}
                if suite == "tooluse"
                else {}
            )
        )
    )
    return {
        "suite": suite,
        "provider": payload.provider,
        "model": payload.model,
        **({"judge_provider": payload.judge_provider} if uses_judge else {}),
        "judge_calibration": judge_cal,
        "host": host,
        "temperature": payload.temperature,
        "overall_score": _overall_score(summary),
        "overall_score_ci": _overall_score_ci(summary),
        **any_run,
        "fixtures_run": fixtures_run,
        "total_tokens": total_tokens,
        "total_cost_usd": total_cost_usd,
        "fixtures": _completed_fixtures(summary, job),
        **_coverage(summary),
    }
