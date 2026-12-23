"""Tests for the brain-gateway (camazotz) provider adapter."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock

import pytest

from atomics.providers import brain_gateway
from atomics.providers.base import BaseProvider, ProviderResponse
from atomics.providers.brain_gateway import BrainGatewayProvider


def test_brain_gateway_implements_interface():
    provider = BrainGatewayProvider(url="http://fake:8080")
    assert isinstance(provider, BaseProvider)
    assert provider.name == "brain-gateway"


def test_brain_gateway_defaults():
    provider = BrainGatewayProvider()
    assert provider._url == "http://localhost:8080"
    assert provider._default_model is None


def test_brain_gateway_custom_url():
    provider = BrainGatewayProvider(url="http://gpu-host:30080", default_model="claude-haiku-4-5")
    assert provider._url == "http://gpu-host:30080"
    assert provider._default_model == "claude-haiku-4-5"


def test_brain_gateway_strips_trailing_slash():
    provider = BrainGatewayProvider(url="http://gpu-host:30080/")
    assert provider._url == "http://gpu-host:30080"


@pytest.mark.asyncio
async def test_brain_gateway_default_client_disables_redirects(monkeypatch):
    import httpx

    seen: list[dict[str, object]] = []
    real_client = httpx.AsyncClient

    def _spy_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        seen.append(kwargs)
        return real_client(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("atomics.providers.brain_gateway.httpx.AsyncClient", _spy_client)
    provider = BrainGatewayProvider(url="http://fake:8080")
    try:
        assert seen
        assert seen[0].get("follow_redirects") is False
        assert provider._client.follow_redirects is False
    finally:
        await provider.aclose()


@pytest.mark.asyncio
async def test_brain_gateway_generate_success(
    scripted_clock: Callable[[ModuleType, float], None],
):
    scripted_clock(brain_gateway, 0.5)
    inner_text = json.dumps(
        {
            "answer": "4",
            "prompt_source": "default",
            "_usage": {
                "input_tokens": 12,
                "output_tokens": 3,
                "cost_usd": 0.000081,
                "model": "claude-sonnet-4-6",
            },
        }
    )

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{"type": "text", "text": inner_text}],
            "isError": False,
        },
    }

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.put = AsyncMock(return_value=MagicMock(status_code=200))

    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)
    resp = await provider.generate("What is 2+2?")

    assert isinstance(resp, ProviderResponse)
    assert resp.text == "4"
    assert resp.input_tokens == 12
    assert resp.output_tokens == 3
    assert resp.total_tokens == 15
    assert resp.model == "claude-sonnet-4-6"
    assert resp.estimated_cost_usd == 0.000081
    assert resp.latency_ms == 500.0
    assert resp.tokens_per_second == 6.0

    call_args = mock_client.post.call_args
    payload = call_args.kwargs.get("json") or call_args[1].get("json")
    assert payload["method"] == "tools/call"
    assert payload["params"]["name"] == "config.ask_agent"
    assert payload["params"]["arguments"]["question"] == "What is 2+2?"


@pytest.mark.asyncio
async def test_brain_gateway_generate_with_model_switch():
    inner_text = json.dumps(
        {
            "answer": "test",
            "_usage": {
                "input_tokens": 5,
                "output_tokens": 2,
                "cost_usd": 0.0,
                "model": "llama3.2:3b",
            },
        }
    )

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": inner_text}], "isError": False},
    }

    mock_put_response = MagicMock()
    mock_put_response.status_code = 200

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.put = AsyncMock(return_value=mock_put_response)

    provider = BrainGatewayProvider(
        url="http://fake:8080", default_model="llama3.2:3b", client=mock_client
    )
    resp = await provider.generate("Hello")

    mock_client.put.assert_called_once()
    put_args = mock_client.put.call_args
    put_json = put_args.kwargs.get("json") or put_args[1].get("json")
    assert put_json == {"model": "llama3.2:3b"}
    assert resp.model == "llama3.2:3b"


@pytest.mark.asyncio
async def test_brain_gateway_generate_rpc_error():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "error": {"code": -32000, "message": "secret-from-the-rpc"},
    }

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.put = AsyncMock(return_value=MagicMock(status_code=200))

    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="RPC error -32000") as raised:
        await provider.generate("test")
    assert "secret-from-the-rpc" not in str(raised.value)


@pytest.mark.asyncio
async def test_brain_gateway_generate_empty_content():
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [], "isError": False},
    }

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.put = AsyncMock(return_value=MagicMock(status_code=200))

    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="empty content"):
        await provider.generate("test")


@pytest.mark.asyncio
async def test_brain_gateway_health_check_success():
    mock_response = MagicMock()
    mock_response.status_code = 200

    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)

    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)
    assert await provider.health_check() is True


@pytest.mark.asyncio
async def test_brain_gateway_health_check_failure():
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(side_effect=Exception("connection refused"))

    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)
    assert await provider.health_check() is False


@pytest.mark.asyncio
async def test_brain_gateway_connection_error():
    import httpx

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=httpx.ConnectError("connection refused"))
    mock_client.put = AsyncMock(return_value=MagicMock(status_code=200))

    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(ConnectionError, match="Cannot connect to brain-gateway"):
        await provider.generate("test")


@pytest.mark.asyncio
async def test_brain_gateway_no_usage_field():
    inner_text = json.dumps({"answer": "hello", "prompt_source": "default"})

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": inner_text}], "isError": False},
    }

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)

    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)
    resp = await provider.generate("test")

    assert resp.text == "hello"
    assert resp.input_tokens == 0
    assert resp.output_tokens == 0
    assert resp.estimated_cost_usd == 0.0
    assert resp.model == "unknown"


def _ok_response(answer: str = "ok") -> MagicMock:
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [{"type": "text", "text": json.dumps({"answer": answer})}],
            "isError": False,
        },
    }
    return mock_response


@pytest.mark.asyncio
async def test_a_system_prompt_is_part_of_the_question() -> None:
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_ok_response())
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    await provider.generate("What is 2+2?", system="Be accurate.")

    payload = mock_client.post.call_args.kwargs["json"]
    assert payload["params"]["arguments"]["question"] == "Be accurate.\n\nWhat is 2+2?"


@pytest.mark.asyncio
async def test_an_effort_pin_is_not_silently_ignored() -> None:
    mock_client = AsyncMock()
    mock_client.post = AsyncMock()
    mock_client.put = AsyncMock()
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="does not apply effort"):
        await provider.generate("hi", effort="low")
    mock_client.post.assert_not_called()
    mock_client.put.assert_not_called()


@pytest.mark.asyncio
async def test_a_reasoning_mode_is_not_silently_ignored() -> None:
    mock_client = AsyncMock()
    mock_client.post = AsyncMock()
    mock_client.put = AsyncMock()
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="does not apply reasoning mode"):
        await provider.generate("hi", reasoning_mode="high")
    mock_client.post.assert_not_called()
    mock_client.put.assert_not_called()


@pytest.mark.asyncio
async def test_a_thinking_pin_is_not_silently_ignored() -> None:
    mock_client = AsyncMock()
    mock_client.post = AsyncMock()
    mock_client.put = AsyncMock()
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="does not apply thinking"):
        await provider.generate("hi", thinking=False)
    mock_client.post.assert_not_called()
    mock_client.put.assert_not_called()


@pytest.mark.asyncio
async def test_a_default_thinking_budget_still_generates() -> None:
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=_ok_response())
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    resp = await provider.generate("hi", thinking_budget=8000)

    assert resp.text == "ok"
    mock_client.post.assert_called_once()


@pytest.mark.asyncio
async def test_a_temperature_is_not_silently_ignored() -> None:
    mock_client = AsyncMock()
    mock_client.post = AsyncMock()
    mock_client.put = AsyncMock()
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="does not apply temperature"):
        await provider.generate("hi", temperature=0.0)
    mock_client.post.assert_not_called()
    mock_client.put.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_model_switch_does_not_generate() -> None:
    import httpx

    request = httpx.Request("PUT", "http://fake:8080/config")
    refused = httpx.Response(500, request=request)
    mock_client = AsyncMock()
    mock_client.put = AsyncMock(return_value=refused)
    mock_client.post = AsyncMock()
    provider = BrainGatewayProvider(
        url="http://fake:8080", default_model="other", client=mock_client
    )

    with pytest.raises(RuntimeError, match="did not switch to other"):
        await provider.generate("hi")
    mock_client.post.assert_not_called()


@pytest.mark.asyncio
async def test_a_tool_error_is_not_a_generate() -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "isError": True,
            "content": [{"type": "text", "text": "secret-from-the-tool"}],
        },
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="tool call failed") as raised:
        await provider.generate("hi")
    assert "secret-from-the-tool" not in str(raised.value)


@pytest.mark.asyncio
async def test_unreadable_gateway_content_hides_the_body() -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": "not-json sk-ant-secret"}]},
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="unreadable") as raised:
        await provider.generate("hi")
    assert "sk-ant-secret" not in str(raised.value)


@pytest.mark.asyncio
async def test_get_config_rejects_non_object_json() -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = ["unexpected-list"]
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match="JSON object"):
        await provider.get_config()


@pytest.mark.parametrize(
    "sentinel",
    [
        "[ollama-unavailable]",
        "[cloud-stub]",
        "[cloud-error]",
        "[openai-stub]",
        "[openai-error]",
        "[bedrock-stub]",
        "[bedrock-error]",
    ],
)
@pytest.mark.asyncio
async def test_gateway_stub_or_backend_error_sentinel_is_not_scored_as_generate(
    sentinel: str,
) -> None:
    """camazotz brain-gateway returns HTTP 200 with sentinel prefixes when its
    upstream LLM is unconfigured or unreachable; scoring that echo as a model
    completion would forge a complete run."""
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"answer": f"{sentinel} sk-secret-prompt"}),
                }
            ]
        },
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    with pytest.raises(RuntimeError, match=r"brain-gateway backend unavailable") as raised:
        await provider.generate("sk-secret-prompt")
    msg = str(raised.value)
    assert "sk-secret-prompt" not in msg
    assert sentinel.strip("[]") in msg
    assert "[" not in msg


@pytest.mark.asyncio
async def test_gateway_clamps_negative_or_nonfinite_usage_numbers() -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "answer": "safe reply",
                            "_usage": {
                                "input_tokens": -50,
                                "output_tokens": "bad",
                                "cost_usd": -99.5,
                            },
                        }
                    ),
                }
            ]
        },
    }
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    provider = BrainGatewayProvider(url="http://fake:8080", client=mock_client)

    resp = await provider.generate("hello")
    assert resp.input_tokens == 0
    assert resp.output_tokens == 0
    assert resp.total_tokens == 0
    assert resp.estimated_cost_usd == 0.0
