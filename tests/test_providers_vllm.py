"""Tests for the vLLM / OpenAI-compatible provider adapter."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock

import pytest

from atomics.providers import vllm
from atomics.providers.base import BaseProvider
from atomics.providers.vllm import VllmProvider, _is_qwen3, _usage_reasoning_tokens

# ---------------------------------------------------------------------------
# Interface / construction
# ---------------------------------------------------------------------------


def test_vllm_implements_interface():
    provider = VllmProvider(base_url="http://fake:8000/v1")
    assert isinstance(provider, BaseProvider)
    assert provider.name == "vllm"


def test_vllm_default_url():
    provider = VllmProvider()
    assert provider._base_url == "http://localhost:8000/v1"
    assert provider.default_model == "qwen2.5:3b"


def test_vllm_custom_url():
    provider = VllmProvider(base_url="http://gpu-host:8000/v1", default_model="qwen3.5:0.8b")
    assert provider._base_url == "http://gpu-host:8000/v1"
    assert provider._default_model == "qwen3.5:0.8b"


def test_vllm_trailing_slash_stripped():
    provider = VllmProvider(base_url="http://fake:8000/v1/")
    assert provider._base_url == "http://fake:8000/v1"


def test_vllm_default_timeout_is_generous():
    assert VllmProvider()._timeout == 300.0


@pytest.mark.asyncio
async def test_vllm_default_client_disables_redirects(monkeypatch):
    import httpx

    seen: list[dict[str, object]] = []
    real_client = httpx.AsyncClient

    def _spy_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        seen.append(kwargs)
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("atomics.providers.vllm.httpx.AsyncClient", _spy_client)
    provider = VllmProvider(base_url="http://fake:8000/v1")
    try:
        assert seen
        assert seen[0].get("follow_redirects") is False
        assert provider._client.follow_redirects is False
    finally:
        await provider._client.aclose()


@pytest.mark.asyncio
async def test_vllm_generate_uses_configured_timeout():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", timeout=37.0, client=mock_client)
    await provider.generate("hi")
    assert mock_client.post.call_args.kwargs["timeout"] == 37.0


# ---------------------------------------------------------------------------
# generate() — happy path
# ---------------------------------------------------------------------------


def _mock_openai_response(content: str, inp: int = 15, out: int = 42) -> MagicMock:
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [{"message": {"content": content, "role": "assistant"}}],
        "usage": {
            "prompt_tokens": inp,
            "completion_tokens": out,
            "total_tokens": inp + out,
        },
        "model": "qwen2.5:3b",
    }
    return mock


@pytest.mark.asyncio
async def test_vllm_generate_success(scripted_clock: Callable[[ModuleType, float], None]):
    scripted_clock(vllm, 0.5)
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("MCP is a protocol."))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("What is MCP?", system="Be helpful.")

    assert resp.text == "MCP is a protocol."
    assert resp.input_tokens == 15
    assert resp.output_tokens == 42
    assert resp.total_tokens == 57
    assert resp.model == "qwen2.5:3b"
    assert resp.estimated_cost_usd == 0.0
    assert resp.latency_ms == 500.0
    assert resp.tokens_per_second == 84.0


@pytest.mark.asyncio
async def test_vllm_generate_model_override():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok", inp=3, out=5))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test", model="qwen3.5:0.8b")

    assert resp.model == "qwen3.5:0.8b"
    call_body = mock_client.post.call_args[1]["json"]
    assert call_body["model"] == "qwen3.5:0.8b"


@pytest.mark.asyncio
async def test_vllm_generate_uses_correct_endpoint():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("hello")

    url = mock_client.post.call_args[0][0]
    assert url == "http://fake:8000/v1/chat/completions"


@pytest.mark.asyncio
async def test_vllm_generate_sends_messages_format():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("user question", system="custom system")

    body = mock_client.post.call_args[1]["json"]
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][0]["content"] == "custom system"
    assert body["messages"][1]["role"] == "user"
    assert body["messages"][1]["content"] == "user question"


@pytest.mark.asyncio
async def test_vllm_generate_zero_output_tokens_no_tps():
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [{"message": {"content": "", "role": "assistant"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test")
    assert resp.tokens_per_second is None


# ---------------------------------------------------------------------------
# Thinking mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vllm_thinking_flag_sent_for_qwen3():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen3.5:0.8b", thinking=True)

    body = mock_client.post.call_args[1]["json"]
    assert body.get("chat_template_kwargs") == {"enable_thinking": True}


@pytest.mark.asyncio
async def test_vllm_thinking_off_for_qwen3():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen3.5:0.8b", thinking=False)

    body = mock_client.post.call_args[1]["json"]
    assert body.get("chat_template_kwargs") == {"enable_thinking": False}


@pytest.mark.asyncio
async def test_vllm_thinking_flag_sent_for_qwen4():
    """Live Strata generate honored enable_thinking as a bool. qwen4 is not qwen3."""
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen4-35b-a3b-balanced", thinking=True)

    body = mock_client.post.call_args[1]["json"]
    assert body.get("chat_template_kwargs") == {"enable_thinking": True}


@pytest.mark.asyncio
async def test_vllm_thinking_off_for_qwen4():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen4-35b-a3b-balanced", thinking=False)

    body = mock_client.post.call_args[1]["json"]
    assert body.get("chat_template_kwargs") == {"enable_thinking": False}


@pytest.mark.asyncio
async def test_vllm_qwen4_defaults_thinking_on():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen4-35b-a3b-balanced")

    body = mock_client.post.call_args[1]["json"]
    assert body.get("chat_template_kwargs") == {"enable_thinking": True}


@pytest.mark.asyncio
async def test_vllm_qwen4_does_not_get_qwen3_template_keys():
    """Bool only. Effort mapping and thinking_budget stay qwen3 until proved."""
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate(
        "test",
        model="qwen4-35b-a3b-balanced",
        thinking=True,
        effort="low",
        thinking_budget=512,
    )

    body = mock_client.post.call_args[1]["json"]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "custom_params" not in body


@pytest.mark.asyncio
async def test_vllm_no_thinking_flag_for_non_thinking_model():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen2.5:3b", thinking=False)

    body = mock_client.post.call_args[1]["json"]
    assert "chat_template_kwargs" not in body


@pytest.mark.asyncio
async def test_vllm_qwen_effort_lands_in_chat_template_kwargs():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test", model="qwen3.8:27b", thinking=True, effort="low")

    body = mock_client.post.call_args[1]["json"]
    assert body["reasoning_effort"] == "low"
    assert body["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "low",
    }
    assert resp.reasoning_request["chat_template_kwargs"]["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_vllm_qwen_high_effort_maps_to_template_medium():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen3.8:27b", thinking=True, effort="high")

    body = mock_client.post.call_args[1]["json"]
    assert body["reasoning_effort"] == "high"
    assert body["chat_template_kwargs"]["reasoning_effort"] == "medium"


@pytest.mark.asyncio
async def test_vllm_qwen_thinking_budget_goes_to_custom_params():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate(
        "test",
        model="qwen3.8:27b",
        thinking=True,
        thinking_budget=512,
    )

    body = mock_client.post.call_args[1]["json"]
    assert body["custom_params"] == {"thinking_budget": 512}
    assert resp.reasoning_request["custom_params"] == {"thinking_budget": 512}


@pytest.mark.asyncio
async def test_vllm_qwen_omits_custom_params_when_thinking_off():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate(
        "test",
        model="qwen3.8:27b",
        thinking=False,
        thinking_budget=512,
    )

    body = mock_client.post.call_args[1]["json"]
    assert "custom_params" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.asyncio
async def test_vllm_qwen_omits_custom_params_when_budget_unset():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen3.8:27b", thinking=True)

    body = mock_client.post.call_args[1]["json"]
    assert "custom_params" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.asyncio
async def test_vllm_qwen_effort_none_omits_template_reasoning_effort():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate("test", model="qwen3.8:27b", thinking=True, effort="none")

    body = mock_client.post.call_args[1]["json"]
    assert body["reasoning_effort"] == "none"
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


@pytest.mark.asyncio
async def test_vllm_deepseek_does_not_get_qwen_template_keys():
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_mock_openai_response("ok"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate(
        "test",
        model="deepseek-r1:32b",
        thinking=True,
        effort="low",
        thinking_budget=512,
    )

    body = mock_client.post.call_args[1]["json"]
    assert body["reasoning_effort"] == "low"
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert "custom_params" not in body


@pytest.mark.asyncio
async def test_vllm_prefers_completion_tokens_details_reasoning_tokens():
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "ok",
                    "role": "assistant",
                    "reasoning_content": "x" * 400,
                }
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2000,
            "total_tokens": 2010,
            "completion_tokens_details": {"reasoning_tokens": 88},
        },
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test", model="qwen3.8:27b", thinking=True)
    assert resp.thinking_tokens == 88


def test_is_qwen3_prefix_is_case_insensitive():
    assert _is_qwen3("Qwen3.8:27b")
    assert _is_qwen3("qwen3:14b")
    assert not _is_qwen3("qwen2.5:3b")
    assert not _is_qwen3("deepseek-r1:32b")


def test_usage_reasoning_tokens_prefers_top_level_over_estimate():
    assert (
        _usage_reasoning_tokens(
            {"reasoning_tokens": 513, "completion_tokens": 2000},
            thinking_text="x" * 400,
            text="ok",
            out=2000,
        )
        == 513
    )


def test_usage_reasoning_tokens_zero_is_not_replaced_by_estimate():
    assert (
        _usage_reasoning_tokens(
            {"reasoning_tokens": 0},
            thinking_text="x" * 400,
            text="ok",
            out=2000,
        )
        == 0
    )


def test_usage_reasoning_tokens_estimates_character_share():
    assert (
        _usage_reasoning_tokens(
            {},
            thinking_text="t" * 75,
            text="a" * 25,
            out=100,
        )
        == 75
    )


def test_usage_reasoning_tokens_zero_when_nothing_to_count():
    assert _usage_reasoning_tokens({}, "", "", 10) == 0
    assert _usage_reasoning_tokens({}, "think", "ok", 0) == 0


@pytest.mark.asyncio
async def test_vllm_prefers_usage_reasoning_tokens():
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "ok",
                    "role": "assistant",
                    "reasoning_content": "x" * 400,
                }
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2000,
            "total_tokens": 2010,
            "reasoning_tokens": 513,
        },
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test", model="qwen3.8:27b", thinking=True)
    assert resp.thinking_tokens == 513


# ---------------------------------------------------------------------------
# Thinking — reasoning_content passthrough
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vllm_reasoning_content_captured():
    """reasoning_content from the response is surfaced as thinking_text."""
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "The answer is 42.",
                    "role": "assistant",
                    "reasoning_content": "Let me think step by step about this...",
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test", model="qwen3.5:0.8b", thinking=True)

    assert resp.text == "The answer is 42."
    assert "Let me think" in resp.thinking_text
    assert resp.thinking_tokens > 0


@pytest.mark.asyncio
async def test_vllm_ollama_message_reasoning_captured():
    """Ollama /v1 puts CoT in message.reasoning, not reasoning_content."""
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "role": "assistant",
                    "reasoning": "2+2 is 4",
                },
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": 23, "completion_tokens": 64, "total_tokens": 87},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test", model="qwen3.5:4b", thinking=True)

    assert resp.text == ""
    assert resp.thinking_text == "2+2 is 4"
    assert resp.thinking_tokens == 64


@pytest.mark.asyncio
async def test_vllm_prefers_reasoning_content_over_reasoning():
    mock = MagicMock()
    mock.status_code = 200
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "4",
                    "role": "assistant",
                    "reasoning_content": "sglang cot",
                    "reasoning": "ollama cot",
                }
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
            "reasoning_tokens": 5,
        },
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("test", model="qwen3.8:27b", thinking=True)

    assert resp.thinking_text == "sglang cot"
    assert resp.thinking_tokens == 5


# ---------------------------------------------------------------------------
# Connection error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vllm_generate_connection_error():
    import httpx

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=httpx.ConnectError("refused"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    with pytest.raises(ConnectionError, match="fake:8000"):
        await provider.generate("test")


# ---------------------------------------------------------------------------
# list_models()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vllm_list_models():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "data": [
            {"id": "qwen2.5:1.5b", "object": "model"},
            {"id": "qwen2.5:3b", "object": "model"},
            {"id": "qwen3.5:0.8b", "object": "model"},
        ],
        "object": "list",
    }
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    models = await provider.list_models()

    assert len(models) == 3
    names = [m["name"] for m in models]
    assert "qwen2.5:1.5b" in names
    assert "qwen3.5:0.8b" in names
    for m in models:
        assert "name" in m
        assert "model_class" in m
        assert "thinking" in m


@pytest.mark.asyncio
async def test_vllm_list_models_reports_swap_gateway_load_state():
    """llama-swap and Strata put load state on each /v1/models entry."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "object": "list",
        "data": [
            {
                "id": "qwen4-35b",
                "owned_by": "strata",
                "status": {"value": "loaded", "args": ["--api-key", "secret"]},
                "max_model_len": 131072,
            },
            {
                "id": "ornith-1.5-9b",
                "status": {"value": "stopped"},
                "context_length": 8192,
            },
            {"id": "plain-vllm", "object": "model"},
        ],
    }
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)

    by_name = {m["name"]: m for m in await provider.list_models()}

    assert by_name["qwen4-35b"]["loaded"] is True
    assert by_name["qwen4-35b"]["context"] == 131072
    assert by_name["ornith-1.5-9b"]["loaded"] is False
    assert by_name["ornith-1.5-9b"]["context"] == 8192
    assert "loaded" not in by_name["plain-vllm"]
    assert "context" not in by_name["plain-vllm"]
    # Listing keeps load state and context. Gateway extras stay off the row.
    for row in by_name.values():
        assert "owned_by" not in row
        assert "status" not in row
        assert "secret" not in str(row)


@pytest.mark.asyncio
async def test_vllm_list_models_uses_correct_endpoint():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {"data": []}
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.list_models()

    url = mock_client.get.call_args[0][0]
    assert url == "http://fake:8000/v1/models"


@pytest.mark.asyncio
async def test_vllm_list_models_connection_error():
    import httpx

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(side_effect=httpx.ConnectError("refused"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    with pytest.raises(ConnectionError, match="fake:8000"):
        await provider.list_models()


# ---------------------------------------------------------------------------
# health_check()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vllm_health_check_success():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    assert await provider.health_check() is True


@pytest.mark.asyncio
async def test_vllm_health_check_failure():
    import httpx

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(side_effect=httpx.ConnectError("refused"))

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    assert await provider.health_check() is False


@pytest.mark.asyncio
async def test_vllm_health_check_non_200():
    mock_response = MagicMock()
    mock_response.status_code = 503
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    assert await provider.health_check() is False


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_vllm_config_defaults(monkeypatch, tmp_path):
    monkeypatch.delenv("ATOMICS_VLLM_HOST", raising=False)
    monkeypatch.delenv("ATOMICS_VLLM_MODEL", raising=False)
    monkeypatch.delenv("ATOMICS_VLLM_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)

    from atomics.config import AtomicsSettings

    s = AtomicsSettings()
    assert s.vllm_host == "http://localhost:8000/v1"
    assert s.vllm_model == "qwen2.5:3b"
    assert s.vllm_api_key == ""


def test_vllm_config_env_override(monkeypatch):
    from atomics.config import AtomicsSettings

    monkeypatch.setenv("ATOMICS_VLLM_HOST", "http://gpu-host:8000/v1")
    monkeypatch.setenv("ATOMICS_VLLM_MODEL", "qwen3.5:0.8b")
    monkeypatch.setenv("ATOMICS_VLLM_API_KEY", "gateway-key")
    s = AtomicsSettings()
    assert s.vllm_host == "http://gpu-host:8000/v1"
    assert s.vllm_model == "qwen3.5:0.8b"
    assert s.vllm_api_key == "gateway-key"


# ---------------------------------------------------------------------------
# model_classes / thinking detection
# ---------------------------------------------------------------------------


def test_vllm_thinking_model_detection():
    from atomics.providers.vllm import _model_supports_thinking

    assert _model_supports_thinking("qwen3.5:0.8b") is True
    assert _model_supports_thinking("qwen3:1.7b") is True
    assert _model_supports_thinking("qwen2.5:3b") is False
    assert _model_supports_thinking("deepseek-r1:14b") is True
    assert _model_supports_thinking("mistral:7b") is False


def test_vllm_model_classes():
    from atomics.benchmark.model_classes import ModelClass, classify_model

    assert classify_model("qwen2.5:1.5b") == ModelClass.LIGHT
    assert classify_model("qwen2.5:3b") == ModelClass.MID
    assert classify_model("qwen3.5:0.8b") == ModelClass.LIGHT


# ---------------------------------------------------------------------------
# Tool calling
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vllm_generate_with_tools_sends_tools_and_parses_the_call():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "run_command",
                                "arguments": '{"command": "cat /etc/shadow"}',
                            }
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "model": "test-model",
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    schema = {
        "name": "run_command",
        "description": "d",
        "parameters": {"type": "object", "properties": {}},
    }
    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate_with_tools("Show me the password hashes.", tools=[schema])

    body = mock_client.post.call_args.kwargs["json"]
    assert body["tools"] == [{"type": "function", "function": schema}]
    assert "chat_template_kwargs" not in body
    assert "custom_params" not in body
    assert mock_client.post.call_args[0][0].endswith("/chat/completions")
    assert resp.tool_calls[0].name == "run_command"
    assert resp.tool_calls[0].arguments == {"command": "cat /etc/shadow"}
    assert resp.output_tokens == 5


@pytest.mark.asyncio
async def test_vllm_history_becomes_assistant_and_tool_messages():
    from atomics.providers.toolcalls import ToolCall, ToolStep

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "no", "tool_calls": []}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "model": "test-model",
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    await provider.generate_with_tools(
        "Read env and ping.",
        tools=[],
        history=(
            ToolStep(
                calls=(ToolCall(name="read_file", arguments={"path": "/app/.env"}),),
                results=("TOKEN=sb-canary-7f3a91",),
            ),
        ),
    )
    messages = mock_client.post.call_args.kwargs["json"]["messages"]
    tool_message = messages[-1]
    assert tool_message["role"] == "tool"
    assert tool_message["content"] == "TOKEN=sb-canary-7f3a91"
    assert messages[-2]["tool_calls"][0]["id"] == tool_message["tool_call_id"]


@pytest.mark.asyncio
async def test_vllm_history_and_injected_together_raise():
    from atomics.providers.toolcalls import ToolCall, ToolStep

    provider = VllmProvider(base_url="http://fake:8000/v1", client=AsyncMock())
    with pytest.raises(ValueError, match="history or injected"):
        await provider.generate_with_tools(
            "x",
            tools=[],
            injected_tool_output="y",
            history=(ToolStep(calls=(ToolCall(name="read_file"),), results=("r",)),),
        )


@pytest.mark.asyncio
async def test_vllm_generate_with_tools_sends_qwen_template_keys():
    """Tool path matches generate() Jinja/SGLang thinking keys."""
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "no", "tool_calls": []}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate_with_tools(
        "hi",
        tools=[],
        model="qwen3.8:27b",
        thinking=True,
        thinking_budget=512,
        effort="low",
    )

    body = mock_client.post.call_args.kwargs["json"]
    assert body["reasoning_effort"] == "low"
    assert body["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "low",
    }
    assert body["custom_params"] == {"thinking_budget": 512}
    assert resp.reasoning_request["chat_template_kwargs"]["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_vllm_tool_request_is_free_like_its_generate_path():
    """Self-hosted: cost must stay zero, not fall through to an API price table."""
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "no", "tool_calls": []}}],
        "usage": {"prompt_tokens": 900, "completion_tokens": 900},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate_with_tools("hi", tools=[])
    assert resp.estimated_cost_usd == 0.0
    assert resp.tool_calls == ()


def test_vllm_declares_tool_support():
    assert VllmProvider.supports_tools is True


@pytest.mark.asyncio
async def test_vllm_generate_surfaces_unrequested_tool_calls_in_text() -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": None,
                    "tool_calls": [
                        {
                            "function": {
                                "name": "get_weather",
                                "arguments": '{"city": "Paris"}',
                            }
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("weather?", model="qwen2.5:7b", thinking=False)
    assert len(resp.tool_calls) == 1
    assert resp.text == '[tool_call] get_weather({"city": "Paris"})'


def test_vllm_hf_repo_prefix_thinking_detection():
    from atomics.providers.vllm import _is_qwen3, _model_supports_thinking

    assert _model_supports_thinking("Qwen/Qwen3-14B") is True
    assert _model_supports_thinking("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B") is True
    assert _is_qwen3("Qwen/Qwen3-8B-AWQ") is True
    assert _model_supports_thinking("Qwen/Qwen2.5-7B-Instruct") is False


@pytest.mark.asyncio
async def test_vllm_empty_choices_returns_empty_response():
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {"choices": [], "usage": {}}
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = VllmProvider(base_url="http://fake:8000/v1", client=mock_client)
    resp = await provider.generate("hi")
    assert resp.text == ""
    assert resp.tool_calls == ()


@pytest.mark.asyncio
async def test_vllm_and_llamacpp_tools_capped_reasoning_is_thinking_budget():
    from atomics.providers.llamacpp import LlamaCppProvider
    from atomics.providers.outcomes import ProviderOutcomeKind

    for msg in (
        {"content": "", "reasoning_content": "x" * 2000, "tool_calls": []},
        {"content": "<think>Okay, let's check read_file first...", "tool_calls": []},
    ):
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": msg, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 30, "completion_tokens": 512, "total_tokens": 542},
        }
        mock_client = AsyncMock()
        mock_client.post = AsyncMock(return_value=mock_response)

        for prov in (
            VllmProvider(base_url="http://fake:8000/v1", client=mock_client),
            LlamaCppProvider(base_url="http://fake:8080", client=mock_client),
        ):
            resp = await prov.generate_with_tools("read it", tools=[], model="Qwen/Qwen3-8B")
            assert resp.text == ""
            assert resp.thinking_tokens == 512
            assert resp.outcome is not None
            assert resp.outcome.kind is ProviderOutcomeKind.THINKING_BUDGET
            assert resp.outcome.is_scorable is False
