"""Camazotz brain-gateway provider adapter.

Routes stoneburner benchmarks through camazotz's MCP brain gateway,
enabling comparative benchmarking of models controlled by camazotz's
provider-switching layer (cloud, local, bedrock, openai).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import httpx

from atomics.providers.base import BaseProvider, ProviderResponse, compute_tps

# camazotz brain-gateway returns HTTP 200 with these sentinel prefixes inside
# answer when its upstream LLM lacks credentials or fails; scoring them would
# treat a stubbed or broken gateway as a valid model response.
_BACKEND_UNAVAILABLE_PREFIXES: tuple[str, ...] = (
    "[ollama-unavailable]",
    "[cloud-stub]",
    "[cloud-error]",
    "[openai-stub]",
    "[openai-error]",
    "[bedrock-stub]",
    "[bedrock-error]",
)


class BrainGatewayProvider(BaseProvider):
    """Benchmark against a camazotz brain-gateway instance via MCP JSON-RPC."""

    def __init__(
        self,
        url: str = "http://localhost:8080",
        *,
        default_model: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = url.rstrip("/")
        self._default_model = default_model
        if client is not None:
            self._client = client
        else:
            from atomics.validation import safe_async_httpx_transport

            self._client = httpx.AsyncClient(
                follow_redirects=False, transport=safe_async_httpx_transport()
            )

    @property
    def name(self) -> str:
        return "brain-gateway"

    @property
    def default_model(self) -> str | None:
        return self._default_model

    async def generate(
        self,
        prompt: str,
        *,
        system: str = "",
        model: str | None = None,
        max_tokens: int = 1024,
        thinking: bool | None = None,
        thinking_budget: int | None = None,
        temperature: float | None = None,
        effort: str | None = None,
        reasoning_mode: str | None = None,
    ) -> ProviderResponse:
        # ask_agent has a question and nothing else. A pin we cannot send
        # must not be scored. max_tokens is always set by the caller and is
        # not on the RPC, so it is not applied. A thinking budget with no
        # thinking pin is the CLI default, not a request to think.
        if temperature is not None:
            raise RuntimeError("brain-gateway does not apply temperature; sampling is server-side")
        if effort is not None:
            raise RuntimeError("brain-gateway does not apply effort")
        if reasoning_mode is not None:
            raise RuntimeError("brain-gateway does not apply reasoning mode")
        if thinking is not None:
            raise RuntimeError("brain-gateway does not apply thinking")
        effective_model = model or self._default_model

        if effective_model:
            await self._switch_model(effective_model)

        question = f"{system}\n\n{prompt}" if system else prompt
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "config.ask_agent",
                "arguments": {"question": question},
            },
        }

        t0 = time.monotonic()
        try:
            resp = await self._client.post(
                f"{self._url}/mcp",
                json=payload,
                timeout=120.0,
            )
            resp.raise_for_status()
        except httpx.ConnectError as exc:
            raise ConnectionError(
                f"Cannot connect to brain-gateway at {self._url} — is it running?"
            ) from exc

        latency_ms = (time.monotonic() - t0) * 1000
        data = resp.json()

        if "error" in data:
            err = data["error"] if isinstance(data["error"], dict) else {}
            code = err.get("code")
            if isinstance(code, int) and not isinstance(code, bool):
                raise RuntimeError(f"brain-gateway RPC error {code}")
            raise RuntimeError("brain-gateway RPC error")

        result = data.get("result") or {}
        if result.get("isError"):
            raise RuntimeError("brain-gateway tool call failed")
        content = result.get("content", [])
        if not content:
            raise RuntimeError("brain-gateway returned empty content")

        try:
            inner = json.loads(content[0].get("text", "{}"))
        except json.JSONDecodeError as exc:
            raise RuntimeError("brain-gateway returned unreadable content") from exc
        text = inner.get("answer", inner.get("ai_analysis", inner.get("summary", "")))
        if isinstance(text, str):
            stripped = text.lstrip()
            for prefix in _BACKEND_UNAVAILABLE_PREFIXES:
                if stripped.startswith(prefix):
                    tag = prefix.strip("[]")
                    raise RuntimeError(f"brain-gateway backend unavailable ({tag})")

        raw_usage = inner.get("_usage", {})
        usage = raw_usage if isinstance(raw_usage, dict) else {}
        raw_inp = usage.get("input_tokens", 0)
        inp = (
            max(0, int(raw_inp))
            if isinstance(raw_inp, int | float)
            and not isinstance(raw_inp, bool)
            and math.isfinite(raw_inp)
            else 0
        )
        raw_out = usage.get("output_tokens", 0)
        out = (
            max(0, int(raw_out))
            if isinstance(raw_out, int | float)
            and not isinstance(raw_out, bool)
            and math.isfinite(raw_out)
            else 0
        )
        raw_cost = usage.get("cost_usd", 0.0)
        cost = (
            max(0.0, float(raw_cost))
            if isinstance(raw_cost, int | float)
            and not isinstance(raw_cost, bool)
            and math.isfinite(raw_cost)
            else 0.0
        )
        model_used = str(usage.get("model", effective_model or "unknown"))

        tps = compute_tps(out, latency_ms / 1000)

        return ProviderResponse(
            text=text,
            input_tokens=inp,
            output_tokens=out,
            total_tokens=inp + out,
            model=model_used,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            tokens_per_second=tps,
            raw=data,
        )

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get(
                f"{self._url}/health",
                timeout=5.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    async def get_config(self) -> dict[str, Any]:
        """Fetch the current brain-gateway runtime config."""
        resp = await self._client.get(f"{self._url}/config", timeout=5.0)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("brain-gateway /config did not return a JSON object")
        return data

    async def _switch_model(self, model: str) -> None:
        """Switch the active model. A failed switch must not be scored as that model."""
        try:
            resp = await self._client.put(
                f"{self._url}/config",
                json={"model": model},
                timeout=10.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"brain-gateway did not switch to {model}") from exc
