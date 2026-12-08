"""Tests for distributed worker task execution runner."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from atomics.distributed.models import TaskAssignment
from atomics.distributed.worker_runner import execute_assignment, execute_full_run
from atomics.models import TaskCategory, TaskResult, TaskStatus


@pytest.mark.asyncio
async def test_execute_assignment_with_mock_provider():
    assignment = TaskAssignment(
        assignment_id="a1",
        job_id="j1",
        task_spec={"task_name": "general_qa/quick_question", "prompt": "hello"},
    )
    fake_provider = MagicMock()
    fake_provider.name = "mock"

    fake_result = TaskResult(
        run_id="j1",
        category=TaskCategory.GENERAL_QA,
        task_name="quick_question",
        provider="mock",
        model="mock-model",
        status=TaskStatus.SUCCESS,
        prompt="hello",
        response="world",
        input_tokens=10,
        output_tokens=20,
        total_tokens=30,
        latency_ms=12.5,
        completed_at=datetime.now(UTC),
    )

    with (
        patch(
            "atomics.distributed.worker_runner.make_provider",
            return_value=fake_provider,
        ) as make_provider,
        patch(
            "atomics.distributed.worker_runner.execute_task",
            new_callable=AsyncMock,
            return_value=fake_result,
        ) as exec_task,
        patch(
            "atomics.distributed.worker_runner.load_settings",
            return_value=MagicMock(name="settings"),
        ),
    ):
        result = await execute_assignment(
            assignment,
            provider_name="ollama",
            model="qwen3:14b",
        )

    make_provider.assert_called_once()
    assert make_provider.call_args.args[0] == "ollama"
    assert make_provider.call_args.args[1] == "qwen3:14b"

    exec_task.assert_awaited_once()
    call_kwargs = exec_task.await_args.kwargs
    assert call_kwargs["provider"] is fake_provider
    assert call_kwargs["run_id"] == "j1"
    assert call_kwargs["model"] == "qwen3:14b"
    task_arg = exec_task.await_args.args[0]
    prompt_arg = exec_task.await_args.args[1]
    assert task_arg.name == "quick_question"
    assert prompt_arg == "hello"

    assert isinstance(result, dict)
    assert result["run_id"] == "j1"
    assert result["task_name"] == "quick_question"
    assert result["status"] == "success"
    assert result["response"] == "world"
    assert result["provider"] == "mock"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_spec_extra", "expected_provider", "expected_model"),
    [
        ({}, "ollama", "qwen3:14b"),
        ({"provider": "vllm"}, "vllm", "qwen3:14b"),
        ({"provider": "vllm", "model": "pinned-model"}, "vllm", "pinned-model"),
        ({"model": "pinned-model"}, "ollama", "pinned-model"),
    ],
)
async def test_pinned_provider_overrides_worker_default(
    task_spec_extra: dict[str, str],
    expected_provider: str,
    expected_model: str,
):
    """A provider pinned on the task spec wins over the worker's own default."""
    assignment = TaskAssignment(
        assignment_id="a3",
        job_id="j3",
        task_spec={
            "task_name": "general_qa/quick_question",
            "prompt": "hello",
            **task_spec_extra,
        },
    )
    fake_result = TaskResult(
        run_id="j3",
        category=TaskCategory.GENERAL_QA,
        task_name="quick_question",
        provider="mock",
        model=expected_model,
        status=TaskStatus.SUCCESS,
        response="ok",
    )

    with (
        patch(
            "atomics.distributed.worker_runner.make_provider",
            return_value=MagicMock(name="provider"),
        ) as make_provider,
        patch(
            "atomics.distributed.worker_runner.execute_task",
            new_callable=AsyncMock,
            return_value=fake_result,
        ) as exec_task,
        patch(
            "atomics.distributed.worker_runner.load_settings",
            return_value=MagicMock(name="settings"),
        ),
    ):
        await execute_assignment(
            assignment,
            provider_name="ollama",
            model="qwen3:14b",
        )

    assert make_provider.call_args.args[0] == expected_provider
    assert make_provider.call_args.args[1] == expected_model
    # The pinned model must also reach cost/token attribution, not just the client.
    assert exec_task.await_args.kwargs["model"] == expected_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_name", "attribute"),
    [("vllm", "_base_url"), ("llamacpp", "_base_url"), ("ollama", "_host")],
)
async def test_worker_host_reaches_the_provider_it_selected(provider_name, attribute):
    """`atomics worker -p X -h URL` must actually talk to URL.

    The vllm branch of the factory reads its own `vllm_host` parameter, which the
    worker never passed, so `--host` was accepted and discarded and the worker
    quietly used ATOMICS_VLLM_HOST (default localhost:8000) instead of the box
    the operator named. Asserting on the constructed provider rather than on the
    factory call keeps this honest: it fails if the routing is dropped anywhere
    between the flag and the HTTP client.
    """
    host = "http://10.0.0.9:30080/v1"
    assignment = TaskAssignment(
        assignment_id="a4",
        job_id="j4",
        task_spec={"task_name": "general_qa/quick_question", "prompt": "hello"},
    )
    fake_result = TaskResult(
        run_id="j4",
        category=TaskCategory.GENERAL_QA,
        task_name="quick_question",
        provider=provider_name,
        model="m",
        status=TaskStatus.SUCCESS,
        response="ok",
    )

    with (
        patch(
            "atomics.distributed.worker_runner.execute_task",
            new_callable=AsyncMock,
            return_value=fake_result,
        ) as exec_task,
    ):
        await execute_assignment(assignment, provider_name=provider_name, host=host)

    provider = exec_task.await_args.kwargs["provider"]
    assert getattr(provider, attribute) == host.rstrip("/")


@pytest.mark.asyncio
async def test_execute_assignment_builds_fallback_task():
    assignment = TaskAssignment(
        assignment_id="a2",
        job_id="j2",
        task_spec={
            "task_name": "custom_suite/custom_task",
            "prompt": "do the thing",
            "max_output_tokens": 512,
        },
    )
    fake_result = TaskResult(
        run_id="j2",
        category=TaskCategory.GENERAL_QA,
        task_name="custom_task",
        provider="mock",
        model="m",
        status=TaskStatus.SUCCESS,
        response="ok",
    )

    with (
        patch(
            "atomics.distributed.worker_runner.make_provider",
            return_value=MagicMock(name="provider"),
        ),
        patch(
            "atomics.distributed.worker_runner.execute_task",
            new_callable=AsyncMock,
            return_value=fake_result,
        ) as exec_task,
        patch(
            "atomics.distributed.worker_runner.load_settings",
            return_value=MagicMock(name="settings"),
        ),
    ):
        result = await execute_assignment(assignment)

    task_arg = exec_task.await_args.args[0]
    assert task_arg.name == "custom_task"
    assert task_arg.prompt_template == "{prompt}"
    assert task_arg.max_output_tokens == 512
    assert result["task_name"] == "custom_task"


@pytest.mark.asyncio
async def test_execute_full_run_delegates_to_loop_engine():
    """A full-mode assignment should run the full LoopEngine and return summary + results."""
    assignment = TaskAssignment(
        assignment_id="a5",
        job_id="j5",
        task_spec={"mode": "full", "run_request": {"tier": "ez", "iterations": 2}},
    )
    fake_summary = MagicMock(run_id="run-5", model_dump=MagicMock(return_value={"run_id": "run-5"}))
    fake_rows = [
        (
            "t1",
            "run-5",
            "general_qa",
            "q1",
            "ollama",
            "m",
            "success",
            None,
            "p",
            "r",
            1,
            2,
            3,
            0,
            0,
            0,
            10,
            0.0,
            None,
            None,
            None,
            None,
        ),
    ]

    fake_repo = MagicMock()
    fake_repo.get_run_task_results.return_value = [{"task_id": "t1"}]
    fake_repo.close = MagicMock()

    fake_engine = MagicMock()
    fake_engine.run = AsyncMock(return_value=fake_summary)

    with (
        patch(
            "atomics.distributed.worker_runner.LoopEngine", return_value=fake_engine
        ) as engine_cls,
        patch("atomics.distributed.worker_runner.MetricsRepository", return_value=fake_repo),
        patch(
            "atomics.distributed.worker_runner.make_provider",
            return_value=MagicMock(name="provider"),
        ),
        patch(
            "atomics.distributed.worker_runner.load_settings",
            return_value=MagicMock(name="settings"),
        ),
    ):
        result = await execute_full_run(assignment, provider_name="ollama", model="m")

    engine_cls.assert_called_once()
    assert result["summary"] == {"run_id": "run-5"}
    assert len(result["task_results"]) == 1
    assert result["task_results"][0]["task_id"] == "t1"
    fake_repo.close.assert_called_once()


@pytest.mark.asyncio
async def test_execute_full_run_uses_run_request_provider_and_model():
    """Pinned provider/model in the run request should override worker defaults."""
    assignment = TaskAssignment(
        assignment_id="a6",
        job_id="j6",
        task_spec={
            "mode": "full",
            "run_request": {"provider": "vllm", "model": "vllm-model", "iterations": 1},
        },
    )

    with (
        patch("atomics.distributed.worker_runner.LoopEngine") as engine_cls,
        patch("atomics.distributed.worker_runner.MetricsRepository", return_value=MagicMock()),
        patch(
            "atomics.distributed.worker_runner.make_provider",
            return_value=MagicMock(name="provider"),
        ) as make_provider,
        patch("atomics.distributed.worker_runner.load_settings", return_value=MagicMock()),
    ):
        engine_cls.return_value.run = AsyncMock(
            return_value=MagicMock(run_id="r6", model_dump=MagicMock(return_value={"run_id": "r6"}))
        )
        await execute_full_run(
            assignment, provider_name="ollama", model="ollama-model", host="http://host"
        )

    assert make_provider.call_args.args[0] == "vllm"
    assert make_provider.call_args.args[1] == "vllm-model"
    assert make_provider.call_args.kwargs["vllm_host"] == "http://host"


@pytest.mark.asyncio
async def test_execute_full_run_cleans_up_temp_db_on_failure():
    """A failed full run should still delete the temporary SQLite file."""
    assignment = TaskAssignment(
        assignment_id="a7",
        job_id="j7",
        task_spec={"mode": "full", "run_request": {"iterations": 1}},
    )
    fake_repo = MagicMock()
    fake_repo.close = MagicMock()

    with (
        patch("atomics.distributed.worker_runner.MetricsRepository", return_value=fake_repo),
        patch("atomics.distributed.worker_runner.LoopEngine") as engine_cls,
        patch("atomics.distributed.worker_runner.make_provider", return_value=MagicMock()),
        patch("atomics.distributed.worker_runner.load_settings", return_value=MagicMock()),
    ):
        engine_cls.return_value.run = AsyncMock(return_value=None)
        with pytest.raises(RuntimeError, match="no summary"):
            await execute_full_run(assignment, provider_name="ollama")

    fake_repo.close.assert_called_once()


@pytest.mark.asyncio
async def test_execute_full_run_executes_eval_request_with_worker_defaults():
    assignment = TaskAssignment(
        assignment_id="a8",
        job_id="j8",
        task_spec={
            "mode": "full",
            "eval_request": {"suite": "refusal", "runs": 1},
        },
    )
    fake_eval_out = {
        "suite": "refusal",
        "provider": "ollama",
        "model": "gemma3:4b",
        "overall_score": 1.0,
        "fixtures_run": 2,
        "total_tokens": 80,
        "total_cost_usd": 0.0,
        "integrity": {"status": "complete", "should_exit_nonzero": False},
    }
    with patch(
        "atomics.api._runners.run_eval_suite",
        new_callable=AsyncMock,
        return_value=fake_eval_out,
    ) as run_suite:
        result = await execute_full_run(
            assignment,
            provider_name="ollama",
            model="gemma3:4b",
            host="http://127.0.0.1:19999",
        )

    run_suite.assert_awaited_once()
    req_arg = run_suite.await_args.args[0]
    assert (req_arg.suite, req_arg.provider, req_arg.model, req_arg.host) == (
        "refusal",
        "ollama",
        "gemma3:4b",
        "http://127.0.0.1:19999",
    )
    assert result["integrity"] == {"status": "complete", "should_exit_nonzero": False}


@pytest.mark.asyncio
async def test_lock_host_blocks_provider_and_judge_provider_switching_and_pins_judge():
    split_switch = TaskAssignment(
        assignment_id="a-lock-1",
        job_id="j-lock-1",
        task_spec={"task_name": "quick_question", "prompt": "hi", "provider": "openai"},
    )
    with pytest.raises(PermissionError, match="--lock-host"):
        await execute_assignment(
            split_switch,
            provider_name="ollama",
            host="http://127.0.0.1:11434",
            lock_host=True,
        )

    full_run_switch = TaskAssignment(
        assignment_id="a-lock-2",
        job_id="j-lock-2",
        task_spec={"mode": "full", "run_request": {"provider": "claude", "iterations": 1}},
    )
    with pytest.raises(PermissionError, match="--lock-host"):
        await execute_full_run(
            full_run_switch,
            provider_name="ollama",
            host="http://127.0.0.1:11434",
            lock_host=True,
        )

    eval_subject_switch = TaskAssignment(
        assignment_id="a-lock-3",
        job_id="j-lock-3",
        task_spec={"mode": "full", "eval_request": {"suite": "refusal", "provider": "openai"}},
    )
    with pytest.raises(PermissionError, match="--lock-host"):
        await execute_full_run(
            eval_subject_switch,
            provider_name="ollama",
            host="http://127.0.0.1:11434",
            lock_host=True,
        )

    eval_judge_switch = TaskAssignment(
        assignment_id="a-lock-4",
        job_id="j-lock-4",
        task_spec={
            "mode": "full",
            "eval_request": {"suite": "refusal", "judge_provider": "claude"},
        },
    )
    with pytest.raises(PermissionError, match="--lock-host"):
        await execute_full_run(
            eval_judge_switch,
            provider_name="ollama",
            host="http://127.0.0.1:11434",
            lock_host=True,
        )

    # Omitted judge_provider on a locked vLLM worker defaults judge_provider to vllm
    # so judge traffic stays on the worker's locked host instead of localhost:11434.
    locked_vllm_eval = TaskAssignment(
        assignment_id="a-lock-5",
        job_id="j-lock-5",
        task_spec={"mode": "full", "eval_request": {"suite": "refusal", "runs": 1}},
    )
    with patch(
        "atomics.api._runners.run_eval_suite",
        new_callable=AsyncMock,
        return_value={"suite": "refusal", "overall_score": 1.0},
    ) as run_suite:
        await execute_full_run(
            locked_vllm_eval,
            provider_name="vllm",
            model="qwen2.5:3b",
            host="http://127.0.0.1:18000/v1",
            lock_host=True,
        )
    req_arg = run_suite.await_args.args[0]
    assert req_arg.provider == "vllm"
    assert req_arg.judge_provider == "vllm"
    assert req_arg.host == "http://127.0.0.1:18000/v1"


@pytest.mark.asyncio
async def test_worker_runner_handles_null_numeric_overrides_without_type_error():
    assignment = TaskAssignment(
        assignment_id="a-null-1",
        job_id="j-null-1",
        task_spec={
            "task_name": "custom/task",
            "prompt": "hi",
            "max_output_tokens": None,
        },
    )
    fake_result = TaskResult(
        run_id="j-null-1",
        category=TaskCategory.GENERAL_QA,
        task_name="task",
        provider="ollama",
        model="m",
        status=TaskStatus.SUCCESS,
        response="ok",
    )
    with (
        patch("atomics.distributed.worker_runner.make_provider", return_value=MagicMock()),
        patch(
            "atomics.distributed.worker_runner.execute_task",
            new_callable=AsyncMock,
            return_value=fake_result,
        ) as exec_task,
        patch("atomics.distributed.worker_runner.load_settings", return_value=MagicMock()),
    ):
        await execute_assignment(assignment)
    assert exec_task.await_args.args[0].max_output_tokens == 1024

    full_assignment = TaskAssignment(
        assignment_id="a-null-2",
        job_id="j-null-2",
        task_spec={"mode": "full", "run_request": {"iterations": None}},
    )
    fake_repo = MagicMock()
    fake_repo.get_run_task_results.return_value = []
    with (
        patch("atomics.distributed.worker_runner.LoopEngine") as engine_cls,
        patch("atomics.distributed.worker_runner.MetricsRepository", return_value=fake_repo),
        patch("atomics.distributed.worker_runner.make_provider", return_value=MagicMock()),
        patch("atomics.distributed.worker_runner.load_settings", return_value=MagicMock()),
    ):
        engine_cls.return_value.run = AsyncMock(
            return_value=MagicMock(run_id="r", model_dump=MagicMock(return_value={"run_id": "r"}))
        )
        await execute_full_run(full_assignment)
    engine_cls.return_value.run.assert_awaited_once_with(max_iterations=1)
