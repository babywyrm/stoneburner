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


@pytest.mark.asyncio
async def test_gemini_provider_wires_pinned_async_transport() -> None:
    from atomics.providers.gemini import GeminiProvider

    provider = GeminiProvider(api_key="test-key")
    try:
        assert (
            type(provider._client._transport._pool._network_backend).__name__
            == "_PinnedAsyncBackend"
        )
        assert provider._client.follow_redirects is False
    finally:
        await provider.aclose()


def test_ollama_model_digest_sync_uses_pinned_client(monkeypatch: pytest.MonkeyPatch) -> None:
    from atomics.providers.ollama import OllamaProvider

    seen: list[dict[str, object]] = []
    real_client = httpx.Client

    def _spy_client(*args: object, **kwargs: object) -> httpx.Client:
        seen.append(kwargs)
        transport = httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={"models": [{"name": "m:latest", "digest": "sha256:aabbcc1122334455"}]},
            )
        )
        return real_client(transport=transport, follow_redirects=False)

    monkeypatch.setattr("atomics.providers.ollama.httpx.Client", _spy_client)
    provider = OllamaProvider(host="http://127.0.0.1:11434", default_model="m:latest")
    digest = provider.model_digest_sync()
    assert digest == "aabbcc1122334455"
    assert seen
    assert seen[0].get("follow_redirects") is False
    transport = seen[0].get("transport")
    assert isinstance(transport, httpx.HTTPTransport)
    assert type(transport._pool._network_backend).__name__ == "_PinnedSyncBackend"


def test_every_httpx_call_in_package_is_redirect_free_and_ssrf_pinned() -> None:
    """Static AST guard: no httpx client or bare helper in atomics/ ships unpinned."""
    import ast
    from pathlib import Path

    bare_helpers = frozenset(
        {"get", "post", "put", "delete", "patch", "head", "options", "request", "stream"}
    )
    package_root = Path(__file__).resolve().parents[1] / "atomics"
    violations: list[str] = []

    def _uses_name(node: ast.AST, expected: str) -> bool:
        return any(isinstance(child, ast.Name) and child.id == expected for child in ast.walk(node))

    for path in sorted(package_root.rglob("*.py")):
        rel = path.relative_to(package_root.parent)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        direct_imports: dict[str, str] = {}
        httpx_aliases: set[str] = {"httpx"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "httpx":
                        httpx_aliases.add(alias.asname or "httpx")
            elif isinstance(node, ast.ImportFrom) and node.module == "httpx":
                for alias in node.names:
                    direct_imports[alias.asname or alias.name] = alias.name

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            attr: str | None = None
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id in httpx_aliases
            ):
                attr = func.attr
            elif isinstance(func, ast.Name) and func.id in direct_imports:
                attr = direct_imports[func.id]

            if attr is None:
                continue

            if attr in bare_helpers:
                violations.append(
                    f"{rel}:{node.lineno}: bare httpx.{attr}() cannot wire a pinned transport"
                )
                continue

            if attr not in {"Client", "AsyncClient"}:
                continue

            kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
            fr = kw.get("follow_redirects")
            if not (isinstance(fr, ast.Constant) and fr.value is False):
                violations.append(
                    f"{rel}:{node.lineno}: httpx.{attr}() missing follow_redirects=False"
                )

            expected_helper = (
                "safe_httpx_transport" if attr == "Client" else "safe_async_httpx_transport"
            )
            tr = kw.get("transport")
            if tr is None or not _uses_name(tr, expected_helper):
                violations.append(
                    f"{rel}:{node.lineno}: httpx.{attr}() missing transport={expected_helper}()"
                )

    assert violations == [], "Unpinned httpx usage detected:\n" + "\n".join(violations)


def test_every_sdk_client_wires_safe_async_httpx2_client_and_no_raw_write_text() -> None:
    """AST guards: OpenAI/Anthropic SDKs pin transport; atomics/ uses write_private_text."""
    import ast
    from pathlib import Path

    package_root = Path(__file__).resolve().parents[1] / "atomics"
    sdk_violations: list[str] = []
    write_violations: list[str] = []

    for path in sorted(package_root.rglob("*.py")):
        rel = path.relative_to(package_root.parent)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            # Guard 1: AsyncOpenAI / AsyncAnthropic must pass http_client=
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else (func.id if isinstance(func, ast.Name) else None)
            )
            if name in {"AsyncOpenAI", "AsyncAnthropic"}:
                kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                if "http_client" not in kw:
                    sdk_violations.append(
                        f"{rel}:{node.lineno}: {name}() missing http_client="
                        "safe_async_httpx2_client()"
                    )
            # Guard 2: no raw Path.write_text() bypassing 0o600 write_private_text()
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "write_text"
                and rel.as_posix() != "atomics/paths.py"
            ):
                write_violations.append(
                    f"{rel}:{node.lineno}: raw .write_text() bypasses write_private_text()"
                )

    assert sdk_violations == [], "Unpinned SDK clients detected:\n" + "\n".join(sdk_violations)
    assert write_violations == [], "Raw write_text() detected:\n" + "\n".join(write_violations)
