"""Async worker client that polls a coordinator for task assignments."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote

import httpx

from atomics.distributed.models import TaskAssignment, WorkerRegisterRequest
from atomics.distributed.worker_runner import (
    _compile_worker_allowed_hosts,
    execute_assignment,
    execute_full_run,
)
from atomics.validation import safe_async_httpx_transport, sanitize_error, validate_endpoint_url

logger = logging.getLogger("atomics.distributed.worker_client")

Executor = Callable[..., Awaitable[dict[str, Any]]]


def _worker_path_id(value: str, *, label: str) -> str:
    if not value or value in {".", ".."}:
        raise ValueError(f"Invalid {label}: {value!r}")
    return quote(value, safe="")


class WorkerClient:
    def __init__(
        self,
        coordinator_url: str,
        api_key: str,
        labels: dict[str, str] | None = None,
        endpoint: str | None = None,
        heartbeat_interval: int = 30,
        executor: Executor | None = None,
        *,
        provider_name: str = "ollama",
        model: str | None = None,
        host: str | None = None,
        allow_codegen: bool = False,
        lock_host: bool = False,
        allowed_hosts: set[str] | None = None,
        deny_private_egress: bool = False,
    ) -> None:
        self.coordinator_url = validate_endpoint_url(coordinator_url, label="coordinator")
        self.api_key = api_key
        self.labels = labels or {}
        self.endpoint = (
            validate_endpoint_url(endpoint, label="worker endpoint") if endpoint else None
        )
        _compile_worker_allowed_hosts(allowed_hosts)
        self.heartbeat_interval = heartbeat_interval
        self._executor: Executor = executor or execute_assignment
        self._provider_name = provider_name
        self._model = model
        self._host = host
        self._allow_codegen = allow_codegen
        self._lock_host = lock_host
        self._allowed_hosts = allowed_hosts
        self._deny_private_egress = deny_private_egress
        self._worker_id: str | None = None
        self._shutdown = asyncio.Event()
        self._client = httpx.AsyncClient(
            headers={"X-API-Key": api_key},
            timeout=httpx.Timeout(30.0),
            follow_redirects=False,
            transport=safe_async_httpx_transport(),
        )

    async def register(self) -> None:
        payload = WorkerRegisterRequest(
            labels=self.labels,
            endpoint=self.endpoint,
            capabilities=["python"],
        )
        resp = await self._client.post(
            f"{self.coordinator_url}/api/v1/workers/register",
            json=payload.model_dump(mode="json"),
        )
        resp.raise_for_status()
        self._worker_id = resp.json()["worker_id"]
        logger.info("Registered worker %s", self._worker_id)

    async def heartbeat(self) -> None:
        if not self._worker_id:
            return
        wid = _worker_path_id(self._worker_id, label="worker_id")
        await self._client.post(f"{self.coordinator_url}/api/v1/workers/{wid}/heartbeat")

    async def poll_and_execute(self) -> bool:
        if not self._worker_id:
            return False
        wid = _worker_path_id(self._worker_id, label="worker_id")
        resp = await self._client.get(f"{self.coordinator_url}/api/v1/workers/{wid}/jobs/next")
        resp.raise_for_status()
        data = resp.json()
        if not data:
            return False
        assignment = TaskAssignment(**data)
        aid = _worker_path_id(assignment.assignment_id, label="assignment_id")
        try:
            if assignment.task_spec.get("mode") == "full":
                result = await execute_full_run(
                    assignment,
                    provider_name=self._provider_name,
                    model=self._model,
                    host=self._host,
                    allow_codegen=self._allow_codegen,
                    lock_host=self._lock_host,
                    allowed_hosts=self._allowed_hosts,
                    deny_private_egress=self._deny_private_egress,
                )
            elif self._executor is execute_assignment:
                result = await execute_assignment(
                    assignment,
                    provider_name=self._provider_name,
                    model=self._model,
                    host=self._host,
                    lock_host=self._lock_host,
                    allowed_hosts=self._allowed_hosts,
                    deny_private_egress=self._deny_private_egress,
                )
            else:
                result = await self._executor(
                    assignment,
                    provider_name=self._provider_name,
                    model=self._model,
                    host=self._host,
                )
            await self._client.post(
                f"{self.coordinator_url}/api/v1/workers/{wid}/jobs/{aid}/result",
                json={"status": "completed", "result_json": json.dumps(result)},
            )
        except Exception as exc:
            err = sanitize_error(exc)
            logger.warning("Assignment %s failed: %s", assignment.assignment_id, err)
            await self._client.post(
                f"{self.coordinator_url}/api/v1/workers/{wid}/jobs/{aid}/result",
                json={"status": "failed", "error": err},
            )
        return True

    async def run(self) -> None:
        try:
            await self.register()
            while not self._shutdown.is_set():
                await self.heartbeat()
                worked = await self.poll_and_execute()
                if not worked:
                    try:
                        await asyncio.wait_for(
                            self._shutdown.wait(), timeout=self.heartbeat_interval
                        )
                    except TimeoutError:
                        pass
        finally:
            await self.close()

    def shutdown(self) -> None:
        self._shutdown.set()

    async def close(self) -> None:
        await self._client.aclose()
