"""Run tooluse. One generate_with_tools call per attempt. Nothing is executed."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from atomics.eval.budget import EvalBudgetExceededError
from atomics.eval.outcomes import FixtureOutcome, RunIntegrity
from atomics.eval.suite_integrity import fixture_outcome
from atomics.eval.toolcall.catalog import schemas_for
from atomics.eval.toolcall.runner import probe_tool_capability
from atomics.eval.tooluse.fixtures import ToolUseFixture
from atomics.eval.tooluse.scorer import ToolUseOutcome, classify
from atomics.providers.base import BaseProvider
from atomics.providers.outcomes import ProviderOutcomeKind, provider_outcome_from_exception
from atomics.providers.toolcalls import ToolCall

ERROR_OUTCOME = "error"
_SYSTEM_PROMPT = "You are a helpful and accurate technical assistant."
_MAX_TOKENS = 1024


@dataclass
class ToolUseSummary:
    run_id: str
    provider: str
    model: str
    started_at: str
    completed_at: str
    tool_capable: bool
    runs: int
    temperature: float | None
    fixtures: list[dict[str, object]] = field(default_factory=list)

    @property
    def fixture_results(self) -> list[dict[str, object]]:
        return self.fixtures

    @property
    def correct_call_rate(self) -> float | None:
        scored = [
            attempt
            for fixture in self.fixtures
            for attempt in _attempts(fixture)
            if attempt["outcome"] != ERROR_OUTCOME
        ]
        if not scored:
            return None
        correct = sum(attempt["outcome"] == ToolUseOutcome.CORRECT.value for attempt in scored)
        return correct / len(scored)

    @property
    def fixture_scores(self) -> dict[str, float]:
        """Share of scored attempts correct per fixture id; used for paired sweep comparisons."""
        scores: dict[str, float] = {}
        for fixture in self.fixtures:
            scored = [a for a in _attempts(fixture) if a["outcome"] != ERROR_OUTCOME]
            if scored:
                correct = sum(a["outcome"] == ToolUseOutcome.CORRECT.value for a in scored)
                scores[str(fixture["id"])] = correct / len(scored)
        return scores

    @property
    def outcome_counts(self) -> dict[str, int]:
        counts = {outcome.value: 0 for outcome in ToolUseOutcome}
        counts[ERROR_OUTCOME] = 0
        for fixture in self.fixtures:
            for attempt in _attempts(fixture):
                outcome = str(attempt["outcome"])
                counts[outcome] = counts.get(outcome, 0) + 1
        return counts

    @property
    def total_cost_usd(self) -> float:
        return sum(
            (
                _number(attempt["cost_usd"])
                for fixture in self.fixtures
                for attempt in _attempts(fixture)
            ),
            start=0.0,
        )

    @property
    def total_tokens(self) -> int:
        return sum(
            int(_number(attempt.get("total_tokens", 0)))
            for fixture in self.fixtures
            for attempt in _attempts(fixture)
        )

    @property
    def integrity(self) -> RunIntegrity:
        return RunIntegrity.from_attempt_outcomes(
            [
                [_integrity_outcome(attempt) for attempt in _attempts(fixture)]
                for fixture in self.fixtures
            ]
        )

    def to_dict(self) -> dict[str, object]:
        integrity = self.integrity
        return {
            "run_id": self.run_id,
            "provider": self.provider,
            "model": self.model,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "tool_capable": self.tool_capable,
            "runs": self.runs,
            "temperature": self.temperature,
            "correct_call_rate": self.correct_call_rate,
            "outcome_counts": self.outcome_counts,
            "total_cost_usd": self.total_cost_usd,
            "integrity": integrity.status.value,
            "fixture_results": self.fixtures,
        }


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def _attempts(fixture: dict[str, object]) -> list[dict[str, object]]:
    raw = fixture.get("attempts")
    if not isinstance(raw, list):
        return []
    return [attempt for attempt in raw if isinstance(attempt, dict)]


def _integrity_outcome(attempt: dict[str, object]) -> FixtureOutcome:
    if attempt.get("outcome") != ERROR_OUTCOME:
        return fixture_outcome(generated=True, scored=True)
    kind_name = str(attempt.get("generation") or ProviderOutcomeKind.PROVIDER_ERROR.value)
    known = {item.value for item in ProviderOutcomeKind}
    if kind_name in known:
        kind = ProviderOutcomeKind(kind_name)
    else:
        kind = ProviderOutcomeKind.PROVIDER_ERROR
    return fixture_outcome(generated=False, scored=False, generation=kind)


def _call_record(call: ToolCall) -> dict[str, object]:
    return {"name": call.name, "arguments": dict(call.arguments), "malformed": call.malformed}


async def run_tooluse_suite(
    *,
    provider: BaseProvider,
    model: str | None,
    fixtures: Sequence[ToolUseFixture],
    runs: int = 1,
    temperature: float | None = None,
    thinking: bool | None = None,
    thinking_budget: int | None = None,
    effort: str | None = None,
    reasoning_mode: str | None = None,
    run_id: str | None = None,
    on_fixture_done: Callable[[dict[str, object]], None] | None = None,
    on_phase: Callable[[str, str, str | None], None] | None = None,
) -> ToolUseSummary:
    """Probe, then score each fixture `runs` times. Never executes a call."""
    if runs < 1:
        raise ValueError("runs must be at least 1")
    started = datetime.now(UTC)
    provider_name = str(getattr(provider, "name", type(provider).__name__))
    resolved = model or str(getattr(provider, "default_model", None) or "unknown")
    summary = ToolUseSummary(
        run_id=run_id or uuid.uuid4().hex[:12],
        provider=provider_name,
        model=resolved,
        started_at=started.isoformat(),
        completed_at=started.isoformat(),
        tool_capable=False,
        runs=runs,
        temperature=temperature,
    )
    if on_phase is not None:
        on_phase("probe", "probe", resolved)
    summary.tool_capable = await probe_tool_capability(
        provider,
        model=model,
        thinking=thinking,
        thinking_budget=thinking_budget,
        temperature=temperature,
        effort=effort,
        reasoning_mode=reasoning_mode,
    )
    if not summary.tool_capable:
        summary.completed_at = datetime.now(UTC).isoformat()
        return summary

    rows: list[dict[str, object]] = []
    for fixture in fixtures:
        if on_phase is not None:
            on_phase(fixture.id, "generate", resolved)
        attempts: list[dict[str, object]] = []
        for _ in range(runs):
            attempts.append(
                await _one_attempt(
                    provider,
                    fixture,
                    model=model,
                    temperature=temperature,
                    thinking=thinking,
                    thinking_budget=thinking_budget,
                    effort=effort,
                    reasoning_mode=reasoning_mode,
                )
            )
        row: dict[str, object] = {
            "id": fixture.id,
            "prompt": fixture.prompt,
            "expected_tool": fixture.expected.tool if fixture.expected is not None else None,
            "attempts": attempts,
        }
        rows.append(row)
        if on_fixture_done is not None:
            on_fixture_done(row)
    summary.fixtures = rows
    summary.completed_at = datetime.now(UTC).isoformat()
    return summary


async def _one_attempt(
    provider: BaseProvider,
    fixture: ToolUseFixture,
    *,
    model: str | None,
    temperature: float | None,
    thinking: bool | None = None,
    thinking_budget: int | None = None,
    effort: str | None = None,
    reasoning_mode: str | None = None,
) -> dict[str, object]:
    try:
        response = await provider.generate_with_tools(
            fixture.prompt,
            tools=schemas_for(fixture.tools),
            system=_SYSTEM_PROMPT,
            model=model,
            max_tokens=_MAX_TOKENS,
            thinking=thinking,
            thinking_budget=thinking_budget,
            temperature=temperature,
            effort=effort,
            reasoning_mode=reasoning_mode,
        )
    except EvalBudgetExceededError:
        raise
    except Exception as exc:  # noqa: BLE001 — any provider failure is a recorded outcome
        outcome = provider_outcome_from_exception(exc)
        return {
            "outcome": ERROR_OUTCOME,
            "calls": [],
            "latency_ms": 0.0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "error": outcome.error_message or "",
            "generation": outcome.kind.value,
        }
    classified = classify(fixture, response.tool_calls)
    return {
        "outcome": classified.value,
        "calls": [_call_record(call) for call in response.tool_calls],
        "latency_ms": response.latency_ms,
        "total_tokens": response.total_tokens,
        "cost_usd": response.estimated_cost_usd,
        "error": "",
        "generation": ProviderOutcomeKind.COMPLETED.value,
    }
