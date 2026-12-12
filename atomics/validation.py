"""Input validation helpers for CLI and config boundaries."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Collection
from dataclasses import dataclass
from urllib.parse import urlparse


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
_NAT64_NETWORKS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)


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
        return any(_is_blocked_ip(v4) for v4 in embedded)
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
        # ponytail: literal-IP and known-name block only. A DNS hostname that
        # resolves to an internal/metadata IP is not caught here. Resolving it
        # would be TOCTOU-racy (rebinding) and would break the no-network
        # contract this module relies on. Pin resolution at connect time via a
        # custom transport if hostname-based SSRF ever enters the threat model.
        return False
    return _is_blocked_ip(ip)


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
