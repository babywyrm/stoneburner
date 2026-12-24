"""Eval runner — executes the fixed fixture set against a provider and scores results."""

from __future__ import annotations

import inspect
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from atomics.eval.fixtures import EVAL_FIXTURES, EvalFixture
from atomics.eval.judge import (
    JudgeResult,
    char_budget_for_tokens,
    detect_self_judge,
    score_consensus,
    score_response,
)
from atomics.eval.provider_attempt import unscorable_outcome
from atomics.models import TaskCategory, TaskResult, TaskStatus
from atomics.providers.base import BaseProvider
from atomics.validation import sanitize_error

logger = logging.getLogger("atomics.eval.runner")

_SYSTEM_PROMPT = "You are a knowledgeable technical assistant. Be accurate and concise."


async def _call_hook(hook: Callable[..., object] | None, *args: object) -> None:
    if hook is None:
        return
    if inspect.iscoroutinefunction(hook):
        await hook(*args)
        return
    maybe = hook(*args)
    if inspect.isawaitable(maybe):
        await maybe


@dataclass
class FixtureResult:
    fixture: EvalFixture
    task_result: TaskResult
    judge: JudgeResult | None
    thinking_text: str = ""
    effort: str | None = None
    reasoning_mode: str | None = None
    reasoning_request: dict[str, object] | None = None


@dataclass
class EvalRunSummary:
    run_id: str
    provider: str
    model: str
    judge_provider: str
    judge_model: str
    started_at: datetime
    completed_at: datetime
    fixture_results: list[FixtureResult]
    temperature: float | None = None

    @property
    def overall_accuracy(self) -> float | None:
        scored = [
            r.judge.score for r in self.fixture_results if r.judge and not r.judge.parse_failed
        ]
        return round(sum(scored) / len(scored), 3) if scored else None

    @property
    def fixture_scores(self) -> dict[str, float]:
        """Score per fixture id; ``overall_accuracy`` is their rounded mean."""
        return {
            r.fixture.id: r.judge.score
            for r in self.fixture_results
            if r.judge and not r.judge.parse_failed
        }

    @property
    def total_cost_usd(self) -> float:
        return sum(r.task_result.estimated_cost_usd for r in self.fixture_results)

    @property
    def avg_latency_ms(self) -> float:
        lats = [r.task_result.latency_ms for r in self.fixture_results if r.task_result.latency_ms]
        return round(sum(lats) / len(lats), 1) if lats else 0.0

    @property
    def total_tokens(self) -> int:
        return sum(r.task_result.total_tokens for r in self.fixture_results)

    @property
    def parse_failure_rate(self) -> float:
        """Fraction of judged fixtures whose judge reply could not be parsed."""
        judged = [r for r in self.fixture_results if r.judge is not None]
        if not judged:
            return 0.0
        failed = sum(1 for r in judged if r.judge is not None and r.judge.parse_failed)
        return round(failed / len(judged), 3)

    @property
    def value_score(self) -> float | None:
        """Accuracy per $0.001 cost (floor prevents div-by-zero for free local runs)."""
        acc = self.overall_accuracy
        if acc is None:
            return None
        cost_per_1k = (self.total_cost_usd / self.total_tokens * 1000) if self.total_tokens else 0.0
        eps = 0.001
        return round(acc / max(cost_per_1k, eps), 1)

    def to_dict(self) -> dict[str, object]:
        """Machine-readable view of the run for --json-out / dashboards / CI."""
        return {
            "run_id": self.run_id,
            "provider": self.provider,
            "model": self.model,
            "judge_provider": self.judge_provider,
            "judge_model": self.judge_model,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "temperature": self.temperature,
            "overall_accuracy": self.overall_accuracy,
            "parse_failure_rate": self.parse_failure_rate,
            "value_score": self.value_score,
            "total_fixtures": len(self.fixture_results),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "total_tokens": self.total_tokens,
            "avg_latency_ms": self.avg_latency_ms,
            "fixtures": [
                {
                    "id": r.fixture.id,
                    "status": r.task_result.status.value,
                    "prompt": r.fixture.prompt,
                    "response": r.task_result.response,
                    "thinking_text": r.thinking_text,
                    "effort": r.effort,
                    "reasoning_mode": r.reasoning_mode,
                    "reasoning_request": r.reasoning_request,
                    "score": r.judge.score if r.judge and not r.judge.parse_failed else None,
                    "accuracy": r.judge.accuracy if r.judge else None,
                    "completeness": r.judge.completeness if r.judge else None,
                    "format_score": r.judge.format_score if r.judge else None,
                    "parse_failed": r.judge.parse_failed if r.judge else True,
                    "rationale": r.judge.rationale if r.judge else "",
                    "criteria_coverage": r.judge.criteria_coverage if r.judge else None,
                    "latency_ms": round(r.task_result.latency_ms, 1),
                    "output_tokens": r.task_result.output_tokens,
                    "thinking_tokens": r.task_result.thinking_tokens,
                    "estimated_cost_usd": round(r.task_result.estimated_cost_usd, 6),
                    "error": r.task_result.error_message or None,
                }
                for r in self.fixture_results
            ],
        }


async def run_eval(
    provider: BaseProvider,
    *,
    judge_provider: BaseProvider,
    model: str | None = None,
    judge_model: str | None = None,
    run_id: str | None = None,
    on_fixture_done: Callable[..., object] | None = None,
    on_phase: Callable[..., object] | None = None,
    thinking: bool | None = None,
    thinking_budget: int | None = None,
    temperature: float | None = None,
    effort: str | None = None,
    reasoning_mode: str | None = None,
    fixtures: list[EvalFixture] | None = None,
    extra_judges: list[tuple[BaseProvider, str | None]] | None = None,
    quiet: bool = False,
) -> EvalRunSummary:
    """Run eval fixtures against provider, score each with judge_provider.

    Args:
        provider: The model under test.
        judge_provider: Provider used for scoring (typically local Ollama for $0 cost).
        model: Model override for the provider under test.
        judge_model: Model override for the judge.
        run_id: Optional run ID (auto-generated if omitted).
        on_fixture_done: Optional async callable(fixture_result) called after each fixture.
        on_phase: Optional callable(fixture_id, phase, model) before generate/judge.
        fixtures: Optional subset of fixtures to run (default: all EVAL_FIXTURES).
        extra_judges: Optional (provider, model) pairs that, together with the
            primary judge, form a consensus panel. When supplied, each fixture is
            scored by every judge and the mean score plus inter-judge stdev is
            recorded.
        quiet: Skip the truncated per-fixture INFO lines (CLI --verbose already
            prints the full transcript).
    """
    extra_judges = extra_judges or []

    _collisions = detect_self_judge(
        provider,
        model,
        [(judge_provider, judge_model), *extra_judges],
    )
    if _collisions:
        logger.warning(
            "Self-judging detected: model under test is also a judge (%s). "
            "Quality scores are biased upward by self-preference — use a "
            "different judge model for a fair evaluation.",
            ", ".join(_collisions),
        )

    run_id = run_id or uuid.uuid4().hex[:12]
    started_at = datetime.now(UTC)
    fixture_results: list[FixtureResult] = []
    effective_fixtures = fixtures if fixtures is not None else EVAL_FIXTURES

    for fixture in effective_fixtures:
        if not quiet:
            logger.info(
                "[eval] %s (%s)",
                fixture.id,
                fixture.complexity.value,
            )
            logger.debug("[eval] %s prompt=%s", fixture.id, fixture.prompt[:60])
        task_result = TaskResult(
            run_id=run_id,
            category=TaskCategory.GENERAL_QA,
            task_name=fixture.id,
            provider=provider.name,
            model=model or "default",
            prompt=fixture.prompt,
        )

        generate_model = model or getattr(provider, "default_model", None)
        await _call_hook(on_phase, fixture.id, "generate", generate_model)

        try:
            task_result.status = TaskStatus.RUNNING
            resp = await provider.generate(
                fixture.prompt,
                system=_SYSTEM_PROMPT,
                model=model,
                max_tokens=fixture.max_output_tokens,
                thinking=thinking,
                thinking_budget=thinking_budget,
                temperature=temperature,
                effort=effort,
                reasoning_mode=reasoning_mode,
            )
            task_result.status = TaskStatus.SUCCESS
            task_result.response = resp.text
            task_result.input_tokens = resp.input_tokens
            task_result.output_tokens = resp.output_tokens
            task_result.total_tokens = resp.total_tokens
            task_result.thinking_tokens = resp.thinking_tokens
            task_result.cache_read_tokens = resp.cache_read_tokens
            task_result.cache_write_tokens = resp.cache_write_tokens
            task_result.model = resp.model
            task_result.latency_ms = resp.latency_ms
            task_result.estimated_cost_usd = resp.estimated_cost_usd
            task_result.tokens_per_second = resp.tokens_per_second
            task_result.tps_basis = resp.tps_basis
            task_result.thinking_enabled = thinking is True
        except Exception as exc:
            task_result.status = TaskStatus.FAILED
            task_result.error_class = type(exc).__name__
            # Some exceptions (e.g. httpx.ReadTimeout) have an empty str(), which
            # produced blank, useless error rows/logs — fall back to repr.
            task_result.error_message = sanitize_error(exc)
            task_result.completed_at = datetime.now(UTC)
            fr = FixtureResult(
                fixture=fixture,
                task_result=task_result,
                judge=None,
            )
            fixture_results.append(fr)
            logger.warning("[eval] %s failed: %s", fixture.id, task_result.error_message)
            await _call_hook(on_fixture_done, fr)
            continue

        task_result.completed_at = datetime.now(UTC)

        skipped = unscorable_outcome(resp)
        if skipped is not None:
            task_result.status = TaskStatus.FAILED
            task_result.error_class = skipped.kind.value
            task_result.error_message = skipped.kind.value
            fr = FixtureResult(fixture=fixture, task_result=task_result, judge=None)
            fixture_results.append(fr)
            logger.warning("[eval] %s not judged: %s", fixture.id, skipped.kind.value)
            await _call_hook(on_fixture_done, fr)
            continue

        judge_tag = judge_model or getattr(judge_provider, "default_model", None)
        await _call_hook(on_phase, fixture.id, "judge", judge_tag)

        # Judge the full intended answer, not a fixed-cap truncation, so long
        # HEAVY responses aren't unfairly marked down on completeness.
        char_budget = char_budget_for_tokens(fixture.max_output_tokens)
        if extra_judges:
            judge = await score_consensus(
                fixture.prompt,
                task_result.response,
                primary_judge=judge_provider,
                primary_model=judge_model,
                extra_judges=extra_judges,
                gold_criteria=fixture.gold_criteria,
                max_response_chars=char_budget,
            )
        else:
            judge = await score_response(
                fixture.prompt,
                task_result.response,
                judge_provider=judge_provider,
                judge_model=judge_model,
                gold_criteria=fixture.gold_criteria,
                max_response_chars=char_budget,
            )

        task_result.accuracy_score = judge.score
        task_result.judge_model = judge.judge_model
        task_result.quality_rationale = judge.rationale
        task_result.criteria_coverage = judge.criteria_coverage
        task_result.judge_score_stdev = judge.score_stdev

        fr = FixtureResult(
            fixture=fixture,
            task_result=task_result,
            judge=judge,
            thinking_text=resp.thinking_text,
            effort=resp.effort,
            reasoning_mode=resp.reasoning_mode,
            reasoning_request=resp.reasoning_request,
        )
        fixture_results.append(fr)

        if not quiet:
            logger.info(
                "[eval] %s scored %.3f — %s",
                fixture.id,
                judge.score,
                judge.rationale[:80],
            )

        await _call_hook(on_fixture_done, fr)

    return EvalRunSummary(
        run_id=run_id,
        provider=provider.name,
        model=model or fixture_results[0].task_result.model if fixture_results else "unknown",
        judge_provider=judge_provider.name,
        judge_model=judge_model or "default",
        started_at=started_at,
        completed_at=datetime.now(UTC),
        fixture_results=fixture_results,
        temperature=temperature,
    )
