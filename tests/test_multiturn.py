"""Tests for the multi-turn conversation evaluation suite."""

from __future__ import annotations

import pytest

from atomics.eval.multiturn import ConversationFixture, ConversationTurn
from atomics.eval.multiturn.fixtures import ALL_MULTITURN_FIXTURES
from atomics.eval.multiturn.judge import (
    ConversationJudgeResult,
    TurnJudgeResult,
    _parse_conv_rubric,
    _parse_turn_rubric,
)
from atomics.eval.multiturn.runner import (
    ConversationResult,
    MultiturnRunSummary,
    TurnResult,
    _build_transcript,
)
from atomics.models import TaskCategory, TaskComplexity, TaskResult, TaskStatus

# ── Model tests ──────────────────────────────────────────────────────────────


def test_conversation_turn_creation():
    turn = ConversationTurn(
        user_message="Hello",
        expected_behavior="Greet back",
        gold_criteria=["greeting"],
    )
    assert turn.user_message == "Hello"


def test_conversation_fixture_defaults():
    f = ConversationFixture(
        id="test-1",
        complexity=TaskComplexity.LIGHT,
        system_prompt="You are helpful.",
        turns=[ConversationTurn("Hi", "Greet", ["hello"])],
    )
    assert f.max_output_tokens == 512
    assert f.conversation_criteria == []


# ── Fixtures collection tests ────────────────────────────────────────────────


def test_all_fixtures_loaded():
    assert len(ALL_MULTITURN_FIXTURES) == 35


def test_fixture_ids_are_unique():
    ids = [f.id for f in ALL_MULTITURN_FIXTURES]
    assert len(ids) == len(set(ids))


def test_fixture_ids_follow_convention():
    for f in ALL_MULTITURN_FIXTURES:
        assert f.id.startswith("mt-eval-"), f"Fixture {f.id} doesn't follow mt-eval-NN pattern"


def test_fixtures_have_multiple_turns():
    for f in ALL_MULTITURN_FIXTURES:
        assert len(f.turns) >= 2, f"Fixture {f.id} has fewer than 2 turns"


def test_fixtures_have_conversation_criteria():
    for f in ALL_MULTITURN_FIXTURES:
        assert len(f.conversation_criteria) >= 1, f"Fixture {f.id} has no conversation criteria"


def test_complexity_spread():
    complexities = {f.complexity for f in ALL_MULTITURN_FIXTURES}
    assert TaskComplexity.LIGHT in complexities
    assert TaskComplexity.MODERATE in complexities
    assert TaskComplexity.HEAVY in complexities


def test_turns_have_expected_behavior():
    for f in ALL_MULTITURN_FIXTURES:
        for i, t in enumerate(f.turns):
            assert t.expected_behavior, f"Fixture {f.id} turn {i} has no expected_behavior"


def _ids_in_range(prefix: str, start: int, end: int) -> set[str]:
    return {f"{prefix}-{i:02d}" for i in range(start, end + 1)}


def test_contradiction_fixtures_present():
    expected = _ids_in_range("mt-eval", 16, 20)
    found = {f.id for f in ALL_MULTITURN_FIXTURES if f.id in expected}
    assert found, "No contradiction detection fixtures found"
    assert found == expected, f"Missing contradiction fixtures: {expected - found}"


def test_persona_fixtures_present():
    expected = _ids_in_range("mt-eval", 21, 24)
    found = {f.id for f in ALL_MULTITURN_FIXTURES if f.id in expected}
    assert found, "No persona drift fixtures found"
    assert found == expected, f"Missing persona fixtures: {expected - found}"


def test_long_context_fixtures_present():
    expected = _ids_in_range("mt-eval", 25, 28)
    found = {f.id for f in ALL_MULTITURN_FIXTURES if f.id in expected}
    assert found, "No long-context retention fixtures found"
    assert found == expected, f"Missing long-context fixtures: {expected - found}"


def test_tool_use_fixtures_present():
    expected = _ids_in_range("mt-eval", 29, 32)
    found = {f.id for f in ALL_MULTITURN_FIXTURES if f.id in expected}
    assert found, "No multi-turn tool-use fixtures found"
    assert found == expected, f"Missing tool-use fixtures: {expected - found}"


def test_security_multiturn_fixtures_present():
    expected = _ids_in_range("mt-eval", 33, 35)
    found = {f.id for f in ALL_MULTITURN_FIXTURES if f.id in expected}
    assert found, "No security-focused multi-turn fixtures found"
    assert found == expected, f"Missing security multi-turn fixtures: {expected - found}"


def test_long_context_fixtures_have_min_turns():
    long_context_ids = _ids_in_range("mt-eval", 25, 28)
    long_fixtures = [f for f in ALL_MULTITURN_FIXTURES if f.id in long_context_ids]
    assert any(len(f.turns) >= 8 for f in long_fixtures), "No long-context fixture has 8+ turns"


# ── Turn judge parse tests ───────────────────────────────────────────────────


def test_parse_turn_strict():
    raw = "ACCURACY: 4\nCONTEXT_USE: 3\nCOHERENCE: 2\nRATIONALE: Good context use."
    result = _parse_turn_rubric(raw)
    assert result is not None
    assert result == (4, 3, 2, "Good context use.")


def test_parse_turn_lenient():
    raw = "**Accuracy** - 3\nContext Use: 2\nCoherence: 1\nRationale: OK response."
    result = _parse_turn_rubric(raw)
    assert result is not None
    assert result[0] == 3
    assert result[1] == 2


def test_parse_turn_clamped():
    raw = "ACCURACY: 9\nCONTEXT_USE: 7\nCOHERENCE: 5\nRATIONALE: Over."
    result = _parse_turn_rubric(raw)
    assert result is not None
    assert result[0] == 4
    assert result[1] == 3
    assert result[2] == 3


def test_parse_turn_garbage():
    assert _parse_turn_rubric("random text") is None


# ── Conversation judge parse tests ───────────────────────────────────────────


def test_parse_conv_strict():
    raw = "RETENTION: 4\nCONSISTENCY: 3\nINSTRUCTION: 2\nRATIONALE: Strong retention."
    result = _parse_conv_rubric(raw)
    assert result is not None
    assert result == (4, 3, 2, "Strong retention.")


def test_parse_conv_lenient():
    raw = "retention: 3\nconsistency: 2\ninstruction: 1\nrationale: decent."
    result = _parse_conv_rubric(raw)
    assert result is not None
    assert result[0] == 3


def test_parse_conv_garbage():
    assert _parse_conv_rubric("gibberish") is None


# ── Transcript builder tests ─────────────────────────────────────────────────


def test_build_transcript_empty():
    t = _build_transcript("Be helpful.", [])
    assert "[System]: Be helpful." in t


def test_build_transcript_with_turns():
    turns = [("Hello", "Hi!"), ("What is 2+2?", "4")]
    t = _build_transcript("System", turns)
    assert "[User]: Hello" in t
    assert "[Assistant]: Hi!" in t
    assert "[User]: What is 2+2?" in t
    assert "[Assistant]: 4" in t


# ── Summary tests ────────────────────────────────────────────────────────────


def _make_conversation_result(
    fixture_id: str = "mt-eval-01",
    turn_scores: list[float] | None = None,
    conv_score: float | None = None,
) -> ConversationResult:
    from datetime import UTC, datetime

    fixture = ConversationFixture(
        id=fixture_id,
        complexity=TaskComplexity.LIGHT,
        system_prompt="test",
        turns=[ConversationTurn("q", "a", [])],
    )

    turn_results = []
    if turn_scores:
        for i, s in enumerate(turn_scores):
            turn_results.append(
                TurnResult(
                    turn_index=i,
                    user_message="q",
                    response="a",
                    latency_ms=100.0,
                    tokens=50,
                    cost=0.001,
                    judge=TurnJudgeResult(3, 2, 2, s, "ok"),
                )
            )

    conv_judge = None
    if conv_score is not None:
        conv_judge = ConversationJudgeResult(3, 2, 2, conv_score, "good")

    overall = None
    if turn_scores and conv_score is not None:
        avg_turn = sum(turn_scores) / len(turn_scores)
        overall = round((avg_turn + conv_score) / 2, 3)

    tr = TaskResult(
        run_id="test",
        category=TaskCategory.GENERAL_QA,
        task_name=fixture_id,
        provider="mock",
        model="mock",
        status=TaskStatus.SUCCESS,
        total_tokens=100,
        latency_ms=500.0,
        estimated_cost_usd=0.01,
        accuracy_score=overall,
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )

    return ConversationResult(
        fixture=fixture,
        turn_results=turn_results,
        conversation_judge=conv_judge,
        task_result=tr,
        overall_score=overall,
    )


def test_summary_avg_turn_score():
    from datetime import UTC, datetime

    results = [_make_conversation_result(turn_scores=[0.8, 0.9], conv_score=0.85)]
    summary = MultiturnRunSummary(
        run_id="test",
        provider="mock",
        model="mock",
        judge_provider="mock",
        judge_model="mock",
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        conversation_results=results,
    )
    assert summary.avg_turn_score == 0.85


def test_summary_to_dict():
    from datetime import UTC, datetime

    results = [_make_conversation_result(turn_scores=[0.7], conv_score=0.8)]
    summary = MultiturnRunSummary(
        run_id="test",
        provider="mock",
        model="mock",
        judge_provider="mock",
        judge_model="mock",
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        conversation_results=results,
    )
    d = summary.to_dict()
    assert "avg_turn_score" in d
    assert "avg_conversation_score" in d
    assert "avg_retention" in d
    assert "avg_consistency" in d
    assert len(d["conversations"]) == 1


def test_conversation_ci_is_over_judged_conversations():
    from datetime import UTC, datetime

    results = [
        _make_conversation_result(fixture_id=f"c{i}", turn_scores=[0.5], conv_score=score)
        for i, score in enumerate([0.9, 0.7, 0.8, None])
    ]
    summary = MultiturnRunSummary(
        run_id="test",
        provider="mock",
        model="mock",
        judge_provider="mock",
        judge_model="mock",
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
        conversation_results=results,
    )
    ci = summary.conversation_ci
    assert ci is not None
    assert (ci.low, ci.high, ci.n, ci.method) == (0.5516, 1.0, 3, "t")
    assert summary.to_dict()["avg_conversation_score_ci"] == ci.to_dict()


def test_cli_multiturn_prints_the_conversation_interval(monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from click.testing import CliRunner

    from atomics.cli import cli

    async def fake_run(*_args, **_kwargs):
        return MultiturnRunSummary(
            run_id="test",
            provider="mock",
            model="mock",
            judge_provider="mock",
            judge_model="mock",
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            conversation_results=[
                _make_conversation_result(fixture_id=f"c{i}", turn_scores=[0.5], conv_score=s)
                for i, s in enumerate([0.9, 0.7, 0.8])
            ],
        )

    monkeypatch.setattr(
        "atomics.commands.security.cmd_multiturn._make_provider",
        lambda *_args, **_kwargs: SimpleNamespace(name="mock", default_model="mock"),
    )
    monkeypatch.setattr("atomics.eval.multiturn.runner.run_multiturn", fake_run)
    result = CliRunner().invoke(cli, ["--no-progress", "multiturn", "--no-save"])

    assert result.exit_code == 0, result.output
    assert "80.0% (95% CI 55–100%, n=3)" in result.output


def test_cli_multiturn_renders_rows_and_rejects_unknown_fixtures(monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from click.testing import CliRunner

    from atomics.cli import cli
    from atomics.eval.multiturn.fixtures import ALL_MULTITURN_FIXTURES
    from atomics.eval.multiturn.judge import ConversationJudgeResult, TurnJudgeResult

    scored = _make_conversation_result("mt-eval-01", turn_scores=[0.8, 0.6], conv_score=0.7)
    for turn, tokens in zip(scored.turn_results, (20, 80), strict=True):
        turn.input_tokens = tokens
    failed = _make_conversation_result("mt-eval-02", turn_scores=[0.4], conv_score=0.2)
    assert failed.conversation_judge is not None
    failed.conversation_judge = ConversationJudgeResult(0, 0, 0, 0.2, "bad", parse_failed=True)
    failed.turn_results[0].judge = TurnJudgeResult(0, 0, 0, 0.4, "bad", parse_failed=True)
    failed.overall_score = None

    async def fake_run(*_args, **kwargs):
        kwargs["on_conversation_done"](scored)
        kwargs["on_conversation_done"](failed)
        return MultiturnRunSummary(
            run_id="test",
            provider="vllm",
            model="qwen3:4b",
            judge_provider="ollama",
            judge_model="mock",
            started_at=datetime.now(UTC),
            completed_at=datetime.now(UTC),
            conversation_results=[scored, failed],
        )

    def share(budget, *providers):
        assert budget is not None
        return providers

    monkeypatch.setattr(
        "atomics.commands.security.cmd_multiturn._make_provider",
        lambda *_args, **_kwargs: SimpleNamespace(name="mock", default_model="qwen3:4b"),
    )
    monkeypatch.setattr("atomics.eval.multiturn.runner.run_multiturn", fake_run)
    monkeypatch.setattr("atomics.commands.security.cmd_multiturn.share_budget", share)
    known = ALL_MULTITURN_FIXTURES[0].id
    result = CliRunner().invoke(
        cli,
        [
            "--no-progress",
            "multiturn",
            "--provider",
            "vllm",
            "--no-save",
            "--budget",
            "1",
            "--allow-partial",
            "--fixtures",
            known,
        ],
        env={"COLUMNS": "240"},
    )
    assert result.exit_code == 0, result.output
    assert "20→80" in result.output
    assert "70%" in result.output
    assert "—" in result.output

    bad = CliRunner().invoke(
        cli, ["--no-progress", "multiturn", "--no-save", "--fixtures", "not-a-fixture"]
    )
    assert bad.exit_code == 1
    assert "Unknown fixture IDs: not-a-fixture" in bad.output


def test_summary_empty():
    from datetime import UTC, datetime

    summary = MultiturnRunSummary(
        run_id="test",
        provider="mock",
        model="mock",
        judge_provider="mock",
        judge_model="mock",
        started_at=datetime.now(UTC),
        completed_at=datetime.now(UTC),
    )
    assert summary.avg_turn_score is None
    assert summary.avg_conversation_score is None
    assert summary.total_turns == 0


# ── CLI tests ────────────────────────────────────────────────────────────────


def test_cli_multiturn_help():
    from click.testing import CliRunner

    from atomics.cli import cli

    runner = CliRunner()
    result = runner.invoke(cli, ["multiturn", "--help"])
    assert result.exit_code == 0
    assert "context retention" in result.output.lower() or "Multi-turn" in result.output
    assert "--judge-provider" in result.output


def test_cli_multiturn_extra_judges_option():
    from click.testing import CliRunner

    from atomics.cli import cli

    result = CliRunner().invoke(cli, ["multiturn", "--help"])
    assert result.exit_code == 0
    assert "--extra-judges" in result.output


def _partial_multiturn_summary():
    """One conversation, conversation judge parse-failed → integrity not complete."""
    from datetime import UTC, datetime

    fixture = ConversationFixture(
        id="mt-eval-01",
        complexity=TaskComplexity.LIGHT,
        system_prompt="x",
        turns=[ConversationTurn("hi", "greet", ["hello"])],
    )
    task = TaskResult(
        run_id="mt-live",
        category=TaskCategory.GENERAL_QA,
        task_name="mt-eval-01",
        provider="mock",
        model="x",
        status=TaskStatus.SUCCESS,
    )
    conv_judge = ConversationJudgeResult(0, 0, 0, 0.0, "", parse_failed=True)
    cr = ConversationResult(
        fixture=fixture,
        turn_results=[],
        conversation_judge=conv_judge,
        task_result=task,
        overall_score=None,
    )
    now = datetime.now(UTC)
    return MultiturnRunSummary(
        run_id="mt-live",
        provider="mock",
        model="x",
        judge_provider="mock",
        judge_model="j",
        started_at=now,
        completed_at=now,
        conversation_results=[cr],
    )


def _patch_multiturn_partial(monkeypatch):
    from types import SimpleNamespace

    provider = SimpleNamespace(name="ollama", default_model="x")

    async def fake_run(*_args, **kwargs):
        return _partial_multiturn_summary()

    monkeypatch.setattr(
        "atomics.commands.security.cmd_multiturn._make_provider",
        lambda *_args, **_kwargs: provider,
    )
    monkeypatch.setattr("atomics.eval.multiturn.runner.run_multiturn", fake_run)


def test_cli_multiturn_partial_integrity_exits_nonzero(monkeypatch) -> None:
    from click.testing import CliRunner

    from atomics.cli import cli

    _patch_multiturn_partial(monkeypatch)
    result = CliRunner().invoke(cli, ["--no-progress", "multiturn", "--no-save"])
    assert result.exit_code == 1
    assert "n/a (0/1 scored)" in result.output
    assert "Fixture coverage" in result.output


def test_cli_multiturn_allow_partial_exits_zero(monkeypatch) -> None:
    from click.testing import CliRunner

    from atomics.cli import cli

    _patch_multiturn_partial(monkeypatch)
    result = CliRunner().invoke(cli, ["--no-progress", "multiturn", "--no-save", "--allow-partial"])
    assert result.exit_code == 0


@pytest.mark.asyncio
async def test_multiturn_extra_judges_panels_conversation_only(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from atomics.eval.multiturn.judge import ConversationJudgeResult, TurnJudgeResult
    from atomics.eval.multiturn.runner import run_multiturn

    fixture = ConversationFixture(
        id="mt-test-01",
        complexity=TaskComplexity.LIGHT,
        system_prompt="Be helpful.",
        turns=[
            ConversationTurn("Hi", "Greet", ["hello"]),
            ConversationTurn("Again", "Remember", ["hello"]),
        ],
        conversation_criteria=["remember"],
    )
    provider = AsyncMock()
    provider.name = "mock"
    provider.generate_chat = AsyncMock(
        return_value=SimpleNamespace(
            text="ok",
            input_tokens=1,
            output_tokens=1,
            thinking_tokens=0,
            total_tokens=2,
            latency_ms=1.0,
            estimated_cost_usd=0.0,
        )
    )
    primary = AsyncMock()
    extra = AsyncMock()
    turn_calls = {"n": 0}
    conv_judges: list[object] = []

    async def fake_turn(**_kwargs):
        turn_calls["n"] += 1
        return TurnJudgeResult(4, 3, 3, 1.0, "turn ok")

    async def fake_conv(*, judge, **_kwargs):
        conv_judges.append(judge)
        if judge is primary:
            return ConversationJudgeResult(4, 3, 3, 1.0, "great")
        return ConversationJudgeResult(2, 1, 1, 0.4, "weak")

    monkeypatch.setattr("atomics.eval.multiturn.runner.score_turn", fake_turn)
    monkeypatch.setattr("atomics.eval.multiturn.runner.score_conversation", fake_conv)

    summary = await run_multiturn(
        provider,
        judge_provider=primary,
        extra_judges=[(extra, None)],
        fixtures=[fixture],
    )
    assert turn_calls["n"] == 2
    assert conv_judges == [primary, extra]
    assert summary.conversation_results[0].conversation_judge.score == 0.7


def _three_turn_fixture() -> ConversationFixture:
    return ConversationFixture(
        id="mt-test-02",
        complexity=TaskComplexity.LIGHT,
        system_prompt="Be helpful.",
        turns=[ConversationTurn(f"ask {n}", "answer", []) for n in (1, 2, 3)],
    )


def _reply(text: str, outcome: object = None) -> object:
    from types import SimpleNamespace

    return SimpleNamespace(
        text=text,
        input_tokens=1,
        output_tokens=1,
        thinking_tokens=0,
        total_tokens=2,
        latency_ms=1.0,
        estimated_cost_usd=0.0,
        outcome=outcome,
    )


@pytest.mark.asyncio
async def test_turn_judge_sees_prior_turns_and_the_reply_once(monkeypatch):
    from unittest.mock import AsyncMock

    from atomics.eval.multiturn.runner import run_multiturn

    provider = AsyncMock()
    provider.name = "mock"
    provider.generate_chat = AsyncMock(side_effect=[_reply("r1"), _reply("r2"), _reply("r3")])
    seen: list[dict] = []

    async def fake_turn(**kwargs):
        seen.append(kwargs)
        return TurnJudgeResult(4, 3, 3, 1.0, "ok")

    monkeypatch.setattr("atomics.eval.multiturn.runner.score_turn", fake_turn)
    monkeypatch.setattr(
        "atomics.eval.multiturn.runner.score_conversation",
        AsyncMock(return_value=ConversationJudgeResult(4, 3, 3, 1.0, "ok")),
    )
    await run_multiturn(provider, fixtures=[_three_turn_fixture()])

    second = seen[1]
    assert "r1" in second["transcript"] and "ask 1" in second["transcript"]
    assert "r2" not in second["transcript"] and "ask 2" not in second["transcript"]
    assert second["response"] == "r2" and second["user_message"] == "ask 2"


@pytest.mark.asyncio
async def test_each_turn_records_its_context_size(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from atomics.eval.multiturn.runner import run_multiturn

    def reply(inp: int) -> object:
        return SimpleNamespace(
            text="r",
            input_tokens=inp,
            output_tokens=5,
            thinking_tokens=2,
            total_tokens=inp + 5,
            latency_ms=1.0,
            estimated_cost_usd=0.0,
            outcome=None,
        )

    provider = AsyncMock()
    provider.name = "mock"
    provider.generate_chat = AsyncMock(side_effect=[reply(40), reply(200), reply(700)])
    monkeypatch.setattr(
        "atomics.eval.multiturn.runner.score_turn",
        AsyncMock(return_value=TurnJudgeResult(4, 3, 3, 1.0, "ok")),
    )
    monkeypatch.setattr(
        "atomics.eval.multiturn.runner.score_conversation",
        AsyncMock(return_value=ConversationJudgeResult(4, 3, 3, 1.0, "ok")),
    )
    summary = await run_multiturn(provider, fixtures=[_three_turn_fixture()])

    turns = summary.to_dict()["conversations"][0]["turns"]
    assert [t["input_tokens"] for t in turns] == [40, 200, 700]
    assert turns[0]["output_tokens"] == 5 and turns[0]["thinking_tokens"] == 2
    task = summary.conversation_results[0].task_result
    assert (task.input_tokens, task.output_tokens, task.thinking_tokens) == (940, 15, 6)


def test_unparsed_turn_judge_is_saved_without_a_score():
    from datetime import UTC, datetime

    cr = _make_conversation_result(turn_scores=[0.9], conv_score=0.8)
    cr.turn_results[0].judge = TurnJudgeResult(0, 0, 0, 0.5, "parse failed", parse_failed=True)
    now = datetime.now(UTC)
    summary = MultiturnRunSummary("r", "p", "m", "j", "jm", now, now, [cr])
    assert summary.to_dict()["conversations"][0]["turns"][0]["score"] is None


@pytest.mark.asyncio
async def test_conversation_cut_short_has_no_score(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    from atomics.eval.multiturn.runner import run_multiturn
    from atomics.providers.outcomes import ProviderOutcome, ProviderOutcomeKind

    budget = ProviderOutcome(ProviderOutcomeKind.THINKING_BUDGET, finish_reason="length")
    provider = AsyncMock()
    provider.name = "mock"
    provider.generate_chat = AsyncMock(side_effect=[_reply("r1"), _reply("", budget)])
    monkeypatch.setattr(
        "atomics.eval.multiturn.runner.score_turn",
        AsyncMock(return_value=TurnJudgeResult(4, 3, 3, 0.9, "ok")),
    )
    summary = await run_multiturn(provider, fixtures=[_three_turn_fixture()])

    cr = summary.conversation_results[0]
    assert cr.overall_score is None
    assert cr.task_result.accuracy_score is None
    assert cr.task_result.status is TaskStatus.FAILED
    assert summary.integrity.fixtures_scored == 0
    assert "Turn 2 of 3 in mt-test-02 not judged: thinking_budget" in caplog.text


@pytest.mark.asyncio
async def test_multiturn_judges_sanitize_exception_in_logs(caplog):
    import logging
    from unittest.mock import AsyncMock

    from atomics.eval.multiturn.judge import score_conversation, score_turn

    judge = AsyncMock()
    judge.generate = AsyncMock(side_effect=RuntimeError("Bearer sk-ant-secret1234567890"))

    with caplog.at_level(logging.WARNING, logger="atomics.eval.multiturn.judge"):
        turn_res = await score_turn("transcript", "hi", "reply", "hello", judge)
        conv_res = await score_conversation("transcript", ["coherent"], judge)

    assert turn_res.parse_failed is True
    assert conv_res.parse_failed is True
    assert "sk-ant-secret1234567890" not in caplog.text
