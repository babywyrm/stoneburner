"""Probe connectors — fetch raw artifact content from file or HTTP."""

from __future__ import annotations

from pathlib import Path

from atomics.probe.config import ProbeTarget


class ProbeConnectorError(OSError):
    """Raised when an artifact cannot be fetched."""


async def fetch_artifact(target: ProbeTarget, *, max_bytes: int = 64_000) -> str:
    """Fetch artifact content for a probe target.

    Returns the content as a string, truncated to max_bytes if necessary.
    """
    if target.source == "file":
        return await _fetch_file(target, max_bytes=max_bytes)
    if target.source == "http":
        return await _fetch_http(target, max_bytes=max_bytes)
    raise ProbeConnectorError(
        f"Unsupported source '{target.source}' for target '{target.name}'. "
        "Valid sources: file, http"
    )


async def _fetch_file(target: ProbeTarget, *, max_bytes: int) -> str:
    from atomics.validation import sanitize_error

    raw_path = (target.path or "").strip()
    if not raw_path:
        raise ProbeConnectorError(f"Missing artifact file path for target '{target.name}'")
    path = Path(raw_path)
    if not path.is_file():
        raise ProbeConnectorError(
            f"Artifact regular file not found for target '{target.name}': {path}"
        )
    try:
        with path.open("rb") as fh:
            raw = fh.read(max_bytes)
    except OSError as exc:
        raise ProbeConnectorError(
            f"Failed to read artifact '{target.name}' ({path}): {sanitize_error(exc)}"
        ) from exc
    try:
        return raw.decode("utf-8", errors="replace")
    except Exception as exc:
        raise ProbeConnectorError(
            f"Failed to decode artifact '{target.name}' ({path}): {sanitize_error(exc)}"
        ) from exc


async def _fetch_http(target: ProbeTarget, *, max_bytes: int) -> str:
    import inspect

    import httpx

    from atomics.validation import (
        is_metadata_or_link_local_endpoint,
        safe_async_httpx_transport,
        sanitize_error,
        validate_endpoint_url,
    )

    label = f"Target '{target.name}' url"
    try:
        url = validate_endpoint_url(target.url or "", label=label)
        if is_metadata_or_link_local_endpoint(url, label=label):
            raise ValueError(f"{label}: metadata and link-local endpoints are not allowed")
    except ValueError as exc:
        raise ProbeConnectorError(str(exc)) from exc
    headers = target.headers or {}

    try:
        async with httpx.AsyncClient(
            headers=headers,
            timeout=15.0,
            follow_redirects=False,
            transport=safe_async_httpx_transport(),
        ) as client:
            if not inspect.iscoroutinefunction(client.stream):
                async with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        need = max_bytes - len(buf)
                        if need <= 0:
                            break
                        buf.extend(chunk[:need])
                        if len(buf) >= max_bytes:
                            break
                    content = bytes(buf)
            else:
                resp = await client.get(url)
                resp.raise_for_status()
                content = resp.content
                if len(content) > max_bytes:
                    content = content[:max_bytes]
            return content.decode("utf-8", errors="replace")
    except httpx.HTTPError as exc:
        msg = sanitize_error(
            RuntimeError(f"HTTP fetch failed for target '{target.name}' ({url}): {exc}")
        )
        raise ProbeConnectorError(msg) from exc
