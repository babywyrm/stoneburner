"""Input validation helpers for CLI and config boundaries."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import urlparse

if TYPE_CHECKING:
    import httpcore
    import httpcore2
    import httpx
    import httpx2


def validate_endpoint_url(url: str, *, label: str = "URL") -> str:
    """Validate and normalize an HTTP(S) endpoint URL.

    Rejects file://, embedded credentials, path traversal, and non-HTTP schemes.
    Returns the cleaned URL (trailing slash stripped).

    Raises ValueError with a user-friendly message on invalid input.
    """
    url = url.strip().rstrip("/")
    if not url:
        raise ValueError(f"{label}: empty URL")

    if any(ord(ch) <= 32 or ord(ch) == 127 for ch in url):
        raise ValueError(f"{label}: URL must not contain whitespace or control characters")

    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"{label}: unsupported scheme {parsed.scheme!r} — only http/https allowed")

    if parsed.username or parsed.password:
        raise ValueError(f"{label}: embedded credentials not allowed in endpoint URLs")

    if not parsed.hostname:
        raise ValueError(f"{label}: missing hostname")

    if ".." in parsed.path:
        raise ValueError(f"{label}: path traversal ('..') not allowed")

    return url


def validate_http_headers(headers: object, *, label: str = "headers") -> dict[str, str]:
    """Validate custom HTTP headers against non-mapping inputs and CRLF/control chars."""
    if headers is None:
        return {}
    if not isinstance(headers, dict):
        raise ValueError(f"{label}: expected a mapping of header name to string value")
    out: dict[str, str] = {}
    for raw_name, raw_val in headers.items():
        if (
            not isinstance(raw_name, str)
            or not raw_name
            or ":" in raw_name
            or any(ord(ch) <= 32 or ord(ch) == 127 for ch in raw_name)
        ):
            raise ValueError(f"{label}: invalid header name {raw_name!r}")
        if not isinstance(raw_val, str):
            raise ValueError(f"{label}[{raw_name!r}]: header value must be a string")
        if any((ord(ch) < 32 and ch != "\t") or ord(ch) == 127 for ch in raw_val):
            raise ValueError(f"{label}[{raw_name!r}]: must not contain control characters")
        out[raw_name] = raw_val
    return out


@dataclass(frozen=True)
class AllowedEndpoint:
    """Normalized outbound HTTP(S) origin plus optional path boundary."""

    scheme: str
    host: str
    port: int
    path_prefix: str = ""


_METADATA_HOSTNAMES: frozenset[str] = frozenset(
    {"metadata", "metadata.google.internal", "metadata.goog", "instance-data"}
)
_CLOUD_METADATA_IPS: frozenset[ipaddress.IPv4Address | ipaddress.IPv6Address] = frozenset(
    {
        ipaddress.ip_address("100.100.100.200"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)
_THIS_NETWORK = ipaddress.ip_network("0.0.0.0/8")
_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_DENY_PRIVATE_EGRESS: ContextVar[bool] = ContextVar("atomics_deny_private_egress", default=False)


def is_private_egress_denied() -> bool:
    """Return True when the active request/job/worker context blocks private/loopback egress."""
    return _DENY_PRIVATE_EGRESS.get()


@contextmanager
def deny_private_egress_context(enabled: bool = True) -> Iterator[None]:
    """Scope connect-time blocking of RFC1918/loopback/CGNAT IPs to the enclosed block."""
    if not enabled:
        yield
        return
    token = _DENY_PRIVATE_EGRESS.set(True)
    try:
        yield
    finally:
        _DENY_PRIVATE_EGRESS.reset(token)


_NAT64_NETWORKS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)


def _embedded_ipv4s(ip: ipaddress.IPv6Address) -> list[ipaddress.IPv4Address]:
    embedded: list[ipaddress.IPv4Address] = []
    if ip.ipv4_mapped is not None:
        embedded.append(ip.ipv4_mapped)
    if ip.sixtofour is not None:
        embedded.append(ip.sixtofour)
    if ip.teredo is not None:
        server_ip, client_ip = ip.teredo
        embedded.extend((server_ip, client_ip))
    if any(ip in net for net in _NAT64_NETWORKS):
        embedded.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    if (int(ip) >> 32) == 0 and not ip.is_loopback and not ip.is_unspecified:
        embedded.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return embedded


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.scope_id is not None:
        ip = ipaddress.IPv6Address(int(ip))
    if (
        ip.is_link_local
        or ip.is_unspecified
        or (isinstance(ip, ipaddress.IPv4Address) and ip in _THIS_NETWORK)
        or ip in _CLOUD_METADATA_IPS
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        return any(_is_blocked_ip(v4) for v4 in _embedded_ipv4s(ip))
    return False


def _is_private_or_loopback_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.scope_id is not None:
        ip = ipaddress.IPv6Address(int(ip))
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_reserved
        or ip.is_multicast
        or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK)
    ):
        return True
    if isinstance(ip, ipaddress.IPv6Address):
        return any(_is_private_or_loopback_ip(v4) for v4 in _embedded_ipv4s(ip))
    return False


def _canonical_endpoint_host(url: str, *, label: str = "host") -> str:
    cleaned = validate_endpoint_url(url, label=label)
    parsed = urlparse(cleaned)
    raw_host = (parsed.hostname or "").lower().rstrip(".")
    if not raw_host:
        raise ValueError(f"{label}: missing hostname")
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address
    if "%" in raw_host:
        addr_only, _, scope = raw_host.partition("%")
        if scope.startswith("25"):
            scope = scope[2:]
        if not scope:
            raise ValueError(f"{label}: invalid IPv6 zone identifier")
        try:
            ip = ipaddress.IPv6Address(addr_only)
        except ValueError as exc:
            raise ValueError(f"{label}: percent-encoding not allowed in hostname") from exc
    else:
        try:
            ip = ipaddress.ip_address(raw_host)
        except ValueError:
            try:
                ip = ipaddress.IPv4Address(socket.inet_aton(raw_host))
            except OSError:
                return raw_host
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return str(ip)


def is_metadata_or_link_local_endpoint(url: str, *, label: str = "host") -> bool:
    """Return True if `url` targets a link-local, unspecified, or cloud-metadata address."""
    host = _canonical_endpoint_host(url, label=label)
    if host in _METADATA_HOSTNAMES:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        # Pure/no-network URL check: catches literal IPs and known metadata
        # names. Hostname-to-metadata SSRF and DNS rebinding are enforced at
        # TCP connect time by `safe_httpx_transport` / `safe_async_httpx_transport`.
        return False
    return _is_blocked_ip(ip)


def is_private_or_loopback_endpoint(url: str, *, label: str = "host") -> bool:
    """Return True if `url` targets localhost or a private/loopback/CGNAT/reserved IP."""
    host = _canonical_endpoint_host(url, label=label)
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return _is_private_or_loopback_ip(ip)


class AddrInfoResolver(Protocol):
    """Structural type for `socket.getaddrinfo`-compatible DNS resolvers."""

    def __call__(
        self,
        host: str,
        port: int,
        *,
        type: int = ...,
    ) -> Sequence[tuple[object, ...]]: ...


def _parse_ip_literal(raw_host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = raw_host.strip("[]")
    if "%" in cleaned:
        addr_only, _, _ = cleaned.partition("%")
        try:
            return ipaddress.IPv6Address(addr_only)
        except ValueError:
            return None
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        try:
            return ipaddress.IPv4Address(socket.inet_aton(cleaned))
        except OSError:
            return None


def resolve_safe_addresses(
    host: str,
    port: int,
    *,
    resolver: AddrInfoResolver | None = None,
    deny_private: bool | None = None,
) -> tuple[str, ...]:
    """Resolve `host` once and reject any link-local, unspecified, or metadata IP.

    When `deny_private` is True (or unset while `is_private_egress_denied()` is
    True), private/loopback/CGNAT/reserved/multicast IPs are also refused.
    Literal IPs are validated without calling DNS. For hostnames, every
    returned A/AAAA record must be allowed; if any record resolves to a blocked
    address, the entire connection is refused to defeat dual-record and DNS
    rebinding attacks.
    """
    block_private = is_private_egress_denied() if deny_private is None else deny_private
    normalized = host.strip().strip("[]").lower().rstrip(".")
    if not normalized:
        raise ValueError("empty host")
    if normalized in _METADATA_HOSTNAMES:
        raise ValueError(f"blocked metadata hostname: {host}")
    if block_private and (normalized == "localhost" or normalized.endswith(".localhost")):
        raise ValueError(f"blocked private or loopback hostname: {host}")

    literal_ip = _parse_ip_literal(normalized)
    if literal_ip is not None:
        if _is_blocked_ip(literal_ip):
            raise ValueError(f"blocked metadata or link-local address: {host}")
        if block_private and _is_private_or_loopback_ip(literal_ip):
            raise ValueError(f"blocked private or loopback address: {host}")
        if isinstance(literal_ip, ipaddress.IPv6Address) and literal_ip.ipv4_mapped is not None:
            return (str(literal_ip.ipv4_mapped),)
        return (str(literal_ip),)

    lookup = resolver if resolver is not None else socket.getaddrinfo
    entries = lookup(normalized, port, type=socket.SOCK_STREAM)
    safe_ips: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        if len(entry) < 5:
            continue
        sockaddr = entry[4]
        if not isinstance(sockaddr, tuple) or not sockaddr or not isinstance(sockaddr[0], str):
            continue
        raw_ip = sockaddr[0]
        parsed = _parse_ip_literal(raw_ip)
        if parsed is None:
            continue
        if _is_blocked_ip(parsed):
            raise ValueError(f"blocked metadata or link-local address resolved for {host}")
        if block_private and _is_private_or_loopback_ip(parsed):
            raise ValueError(f"blocked private or loopback address resolved for {host}")
        canonical = (
            str(parsed.ipv4_mapped)
            if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None
            else str(parsed)
        )
        if canonical not in seen:
            seen.add(canonical)
            safe_ips.append(canonical)
    if not safe_ips:
        raise OSError(f"could not resolve host: {host}")
    return tuple(safe_ips)


def safe_httpx_transport(
    *,
    resolver: AddrInfoResolver | None = None,
    backend: httpcore.NetworkBackend | None = None,
    deny_private: bool | None = None,
) -> httpx.HTTPTransport:
    """Build a sync httpx transport that pins DNS resolution and blocks metadata IPs."""
    import httpcore
    import httpx

    transport = httpx.HTTPTransport()
    pool = transport._pool
    inner = backend if backend is not None else pool._network_backend

    class _PinnedSyncBackend(httpcore.NetworkBackend):
        def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: Iterable[
                tuple[int, int, int]
                | tuple[int, int, bytes | bytearray]
                | tuple[int, int, None, int]
            ]
            | None = None,
        ) -> httpcore.NetworkStream:
            try:
                addresses = resolve_safe_addresses(
                    host, port, resolver=resolver, deny_private=deny_private
                )
            except ValueError as exc:
                raise httpcore.ConnectError(str(exc)) from exc
            except OSError as exc:
                raise httpcore.ConnectError(f"DNS resolution failed for {host}") from exc

            last_exc: httpcore.ConnectError | httpcore.ConnectTimeout | None = None
            for ip in addresses:
                try:
                    return inner.connect_tcp(
                        host=ip,
                        port=port,
                        timeout=timeout,
                        local_address=local_address,
                        socket_options=socket_options,
                    )
                except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                    last_exc = exc
            assert last_exc is not None  # addresses is non-empty
            raise last_exc

        def connect_unix_socket(
            self,
            path: str,
            timeout: float | None = None,
            socket_options: Iterable[
                tuple[int, int, int]
                | tuple[int, int, bytes | bytearray]
                | tuple[int, int, None, int]
            ]
            | None = None,
        ) -> httpcore.NetworkStream:
            return inner.connect_unix_socket(
                path=path, timeout=timeout, socket_options=socket_options
            )

        def sleep(self, seconds: float) -> None:
            inner.sleep(seconds)

    pool._network_backend = _PinnedSyncBackend()
    return transport


def _make_pinned_async_backend(
    httpcore_mod: Any,
    inner: Any,
    *,
    resolver: AddrInfoResolver | None = None,
    deny_private: bool | None = None,
) -> Any:
    """Build an AsyncNetworkBackend that pins DNS resolution and blocks metadata/private IPs."""
    import asyncio

    class _PinnedAsyncBackend(httpcore_mod.AsyncNetworkBackend):  # type: ignore[misc]
        async def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,
            local_address: str | None = None,
            socket_options: Iterable[
                tuple[int, int, int]
                | tuple[int, int, bytes | bytearray]
                | tuple[int, int, None, int]
            ]
            | None = None,
        ) -> Any:
            effective_deny = is_private_egress_denied() if deny_private is None else deny_private
            try:
                addresses = await asyncio.to_thread(
                    resolve_safe_addresses,
                    host,
                    port,
                    resolver=resolver,
                    deny_private=effective_deny,
                )
            except ValueError as exc:
                raise httpcore_mod.ConnectError(str(exc)) from exc
            except OSError as exc:
                raise httpcore_mod.ConnectError(f"DNS resolution failed for {host}") from exc

            last_exc: Exception | None = None
            for ip in addresses:
                try:
                    return await inner.connect_tcp(
                        host=ip,
                        port=port,
                        timeout=timeout,
                        local_address=local_address,
                        socket_options=socket_options,
                    )
                except (httpcore_mod.ConnectError, httpcore_mod.ConnectTimeout) as exc:
                    last_exc = exc
            assert last_exc is not None  # addresses is non-empty
            raise last_exc

        async def connect_unix_socket(
            self,
            path: str,
            timeout: float | None = None,
            socket_options: Iterable[
                tuple[int, int, int]
                | tuple[int, int, bytes | bytearray]
                | tuple[int, int, None, int]
            ]
            | None = None,
        ) -> Any:
            return await inner.connect_unix_socket(
                path=path, timeout=timeout, socket_options=socket_options
            )

        async def sleep(self, seconds: float) -> None:
            await inner.sleep(seconds)

    return _PinnedAsyncBackend()


def safe_async_httpx_transport(
    *,
    resolver: AddrInfoResolver | None = None,
    backend: httpcore.AsyncNetworkBackend | None = None,
    deny_private: bool | None = None,
) -> httpx.AsyncHTTPTransport:
    """Build an async httpx transport that pins DNS resolution and blocks metadata IPs."""
    import httpcore
    import httpx

    transport = httpx.AsyncHTTPTransport()
    pool = transport._pool
    inner = backend if backend is not None else pool._network_backend
    pool._network_backend = _make_pinned_async_backend(
        httpcore, inner, resolver=resolver, deny_private=deny_private
    )
    return transport


def safe_async_httpx2_client(
    *,
    resolver: AddrInfoResolver | None = None,
    backend: httpcore2.AsyncNetworkBackend | None = None,
    deny_private: bool | None = None,
) -> httpx2.AsyncClient:
    """Build a non-redirecting async httpx2 client with DNS pinning for OpenAI/Anthropic SDKs."""
    import httpcore2
    import httpx2

    transport = httpx2.AsyncHTTPTransport()
    pool = transport._pool
    inner = backend if backend is not None else pool._network_backend
    pool._network_backend = _make_pinned_async_backend(
        httpcore2, inner, resolver=resolver, deny_private=deny_private
    )
    return httpx2.AsyncClient(follow_redirects=False, transport=transport)


def parse_allowed_endpoint(url: str, *, label: str = "endpoint") -> AllowedEndpoint:
    """Validate and canonicalize an HTTP(S) endpoint URL for origin/path matching."""
    raw = url.strip()
    if "?" in raw or "#" in raw:
        raise ValueError(f"{label}: query strings and fragments are not allowed in endpoint URLs")
    cleaned = validate_endpoint_url(raw, label=label)
    parsed = urlparse(cleaned)
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{label}: invalid port in endpoint URL") from exc
    port = explicit_port if explicit_port is not None else (443 if parsed.scheme == "https" else 80)
    if port < 1 or port > 65535:
        raise ValueError(f"{label}: port out of range 1..65535")

    canonical_host = _canonical_endpoint_host(cleaned, label=label)
    path_prefix = parsed.path.rstrip("/")
    return AllowedEndpoint(
        scheme=parsed.scheme,
        host=canonical_host,
        port=port,
        path_prefix=path_prefix,
    )


def is_endpoint_allowed(
    url: str,
    allowed: Collection[AllowedEndpoint],
    *,
    label: str = "host",
) -> bool:
    """Return True if `url` matches one of the normalized `allowed` origins/prefixes."""
    candidate = parse_allowed_endpoint(url, label=label)
    for rule in allowed:
        if (
            candidate.scheme != rule.scheme
            or candidate.host != rule.host
            or candidate.port != rule.port
        ):
            continue
        if not rule.path_prefix:
            return True
        if candidate.path_prefix == rule.path_prefix or candidate.path_prefix.startswith(
            rule.path_prefix + "/"
        ):
            return True
    return False


_URL_USERINFO_PATTERN = re.compile(r"(https?://)[^/\s:@]+:[^/\s@]+@", re.IGNORECASE)
_WEBHOOK_SECRET_URL_PATTERN = re.compile(
    r"(https?://(?:hooks\.slack\.com/services"
    r"|(?:[a-z0-9-]+\.)?discord(?:app)?\.com/api/webhooks/\d+)/)"
    r"[^\s\"'<>;&,\])}]+",
    re.IGNORECASE,
)
_TOKEN_PATTERNS = re.compile(
    r"(Bearer\s+\S+"
    r"|sk-[a-zA-Z0-9_-]{10,}"
    r"|gsk_[a-zA-Z0-9_-]{20,}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|gh[pousr]_[a-zA-Z0-9]{20,}"
    r"|github_pat_[a-zA-Z0-9_]{20,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|xox[baprs]-[a-zA-Z0-9-]{10,})",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT_PREFIX = r"""
    (?P<prefix>
        (?<![a-z0-9_-])
        ["']?
        (?:
            password
            |passwd
            |api_key
            |access_token
            |refresh_token
            |client_secret
            |aws_secret_access_key
            |aws_session_token
            |x-api-key
            |x_api_key
            |x-amz-signature
            |x-amz-credential
            |x-amz-security-token
        )
        ["']?
        (?![a-z0-9_-])
        \s*(?:=|:)\s*
    )
"""
_QUOTED_SECRET_PATTERN = re.compile(
    _SECRET_ASSIGNMENT_PREFIX
    + r"""
    (?P<quote>["'])
    (?P<value>(?:\\.|(?!(?P=quote))[^\\])*)
    (?P=quote)
    """,
    re.IGNORECASE | re.VERBOSE,
)
_UNQUOTED_SECRET_PATTERN = re.compile(
    _SECRET_ASSIGNMENT_PREFIX
    + r"""
    (?P<value>[^"';&,\n}\]]*?\S)
    (?P<trailing>\s*)
    (?=[;&,\n}\]]|$)
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _redact_quoted_secret(match: re.Match[str]) -> str:
    return f"{match.group('prefix')}{match.group('quote')}[REDACTED]{match.group('quote')}"


def _redact_unquoted_secret(match: re.Match[str]) -> str:
    return f"{match.group('prefix')}[REDACTED]{match.group('trailing')}"


def sanitize_error(exc: BaseException) -> str:
    """Return a sanitized error string safe for DB persistence and log output.

    Strips common secret patterns (Bearer tokens, API keys) from the exception
    text to prevent accidental credential leakage into stored results or exports.
    """
    raw = str(exc) or repr(exc)
    sanitized = _URL_USERINFO_PATTERN.sub(r"\1[REDACTED]@", raw)
    sanitized = _WEBHOOK_SECRET_URL_PATTERN.sub(r"\1[REDACTED]", sanitized)
    sanitized = _QUOTED_SECRET_PATTERN.sub(_redact_quoted_secret, sanitized)
    sanitized = _UNQUOTED_SECRET_PATTERN.sub(_redact_unquoted_secret, sanitized)
    sanitized = _TOKEN_PATTERNS.sub("[REDACTED]", sanitized)
    return sanitized[:500]
