"""Connect-time DNS/IP pinning blocks hostname-to-metadata SSRF and DNS rebinding."""

from __future__ import annotations

import http.server
import socket
import threading
from typing import Any

import httpcore
import httpx
import pytest


def _fake_addrinfo(*ips: str) -> list[tuple[int, int, int, str, tuple[Any, ...]]]:
    out: list[tuple[int, int, int, str, tuple[Any, ...]]] = []
    for ip in ips:
        if ":" in ip:
            out.append((socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip, 80, 0, 0)))
        else:
            out.append((socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 80)))
    return out


def test_resolve_safe_addresses_allows_loopback_and_lan_without_dns() -> None:
    from atomics.validation import resolve_safe_addresses

    called = False

    def _no_dns(*_args: object, **_kwargs: object) -> list[object]:
        nonlocal called
        called = True
        return []

    assert resolve_safe_addresses("127.0.0.1", 11434, resolver=_no_dns) == ("127.0.0.1",)
    assert resolve_safe_addresses("::1", 11434, resolver=_no_dns) == ("::1",)
    assert resolve_safe_addresses("10.0.0.10", 8000, resolver=_no_dns) == ("10.0.0.10",)
    assert called is False


@pytest.mark.parametrize(
    "host",
    [
        "169.254.169.254",
        "100.100.100.200",
        "fd00:ec2::254",
        "fe80::1",
        "0.0.0.0",
        "::ffff:169.254.169.254",
        "2002:a9fe:a9fe::1",
        "metadata.google.internal",
        "metadata.",
    ],
)
def test_resolve_safe_addresses_blocks_literal_metadata_and_known_names(host: str) -> None:
    from atomics.validation import resolve_safe_addresses

    with pytest.raises(ValueError, match="blocked"):
        resolve_safe_addresses(host, 80)


def test_resolve_safe_addresses_blocks_hostname_resolving_to_metadata() -> None:
    from atomics.validation import resolve_safe_addresses

    with pytest.raises(ValueError, match="blocked"):
        resolve_safe_addresses(
            "rebind.example",
            80,
            resolver=lambda *_a, **_k: _fake_addrinfo("169.254.169.254"),
        )


def test_resolve_safe_addresses_blocks_dual_record_with_any_metadata_ip() -> None:
    from atomics.validation import resolve_safe_addresses

    with pytest.raises(ValueError, match="blocked"):
        resolve_safe_addresses(
            "dual.example",
            80,
            resolver=lambda *_a, **_k: _fake_addrinfo("93.184.216.34", "169.254.169.254"),
        )


def test_sync_transport_blocks_metadata_dns_before_tcp_connect() -> None:
    from atomics.validation import safe_httpx_transport

    seen_hosts: list[str] = []

    class _SpyBackend(httpcore.NetworkBackend):
        def connect_tcp(self, host: str, port: int, **_kwargs: Any) -> httpcore.NetworkStream:
            seen_hosts.append(host)
            raise AssertionError("connect_tcp must not be called for blocked IP")

    transport = safe_httpx_transport(
        resolver=lambda *_a, **_k: _fake_addrinfo("169.254.169.254"),
        backend=_SpyBackend(),
    )
    with httpx.Client(transport=transport, follow_redirects=False) as client:
        with pytest.raises(httpx.ConnectError, match="blocked"):
            client.get("http://rebind.example/hook")

    assert seen_hosts == []


def test_sync_transport_pins_resolved_ip_and_prevents_rebinding() -> None:
    from atomics.validation import safe_httpx_transport

    calls = 0
    seen_hosts: list[str] = []

    def _rebinding_resolver(*_a: object, **_k: object) -> list[tuple[Any, ...]]:
        nonlocal calls
        calls += 1
        # First lookup returns safe IP; a second lookup would return IMDS.
        if calls == 1:
            return _fake_addrinfo("93.184.216.34")
        return _fake_addrinfo("169.254.169.254")

    class _SpyBackend(httpcore.NetworkBackend):
        def connect_tcp(self, host: str, port: int, **_kwargs: Any) -> httpcore.NetworkStream:
            seen_hosts.append(host)
            raise httpcore.ConnectError("stop-after-pin-check")

    transport = safe_httpx_transport(resolver=_rebinding_resolver, backend=_SpyBackend())
    with httpx.Client(transport=transport, follow_redirects=False) as client:
        with pytest.raises(httpx.ConnectError, match="stop-after-pin-check"):
            client.get("http://rebind.example/hook")

    assert calls == 1
    assert seen_hosts == ["93.184.216.34"]


@pytest.mark.asyncio
async def test_async_transport_blocks_metadata_dns_and_pins_safe_ip() -> None:
    from atomics.validation import safe_async_httpx_transport

    seen_hosts: list[str] = []

    class _SpyAsyncBackend(httpcore.AsyncNetworkBackend):
        async def connect_tcp(
            self, host: str, port: int, **_kwargs: Any
        ) -> httpcore.AsyncNetworkStream:
            seen_hosts.append(host)
            if host == "10.0.0.1":
                raise httpcore.ConnectError("first-ip-down")
            raise httpcore.ConnectError("pinned-second-ip")

    blocked = safe_async_httpx_transport(
        resolver=lambda *_a, **_k: _fake_addrinfo("fd00:ec2::254"),
        backend=_SpyAsyncBackend(),
    )
    async with httpx.AsyncClient(transport=blocked, follow_redirects=False) as client:
        with pytest.raises(httpx.ConnectError, match="blocked"):
            await client.get("http://imds6.example/artifact")
    assert seen_hosts == []

    fallback = safe_async_httpx_transport(
        resolver=lambda *_a, **_k: _fake_addrinfo("10.0.0.1", "10.0.0.2"),
        backend=_SpyAsyncBackend(),
    )
    async with httpx.AsyncClient(transport=fallback, follow_redirects=False) as client:
        with pytest.raises(httpx.ConnectError, match="pinned-second-ip"):
            await client.get("http://multi.example/artifact")
    assert seen_hosts == ["10.0.0.1", "10.0.0.2"]


def test_sync_transport_works_against_real_loopback_server() -> None:
    from atomics.validation import safe_httpx_transport

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            body = b"ok-pinned"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(transport=safe_httpx_transport(), follow_redirects=False) as client:
            resp = client.get(f"http://127.0.0.1:{port}/ping")
            assert resp.status_code == 200
            assert resp.text == "ok-pinned"
    finally:
        server.shutdown()
        server.server_close()


def test_worker_client_and_mcp_client_wire_pinned_transports() -> None:
    from atomics.distributed.worker_client import WorkerClient
    from atomics.mcp.client import AtomicsApiClient

    worker = WorkerClient(
        coordinator_url="http://127.0.0.1:8000",
        api_key="test-key",
        endpoint="http://127.0.0.1:11434",
    )
    assert type(worker._client._transport._pool._network_backend).__name__ == "_PinnedAsyncBackend"

    mcp_client = AtomicsApiClient("http://127.0.0.1:8000", api_key="test-key")
    try:
        assert (
            type(mcp_client._client._transport._pool._network_backend).__name__
            == "_PinnedSyncBackend"
        )
    finally:
        mcp_client.close()
