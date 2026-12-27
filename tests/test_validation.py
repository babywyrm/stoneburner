"""Tests for atomics.validation — URL validation and error sanitization."""

from __future__ import annotations

import pytest

from atomics.validation import sanitize_error, validate_endpoint_url


class TestValidateEndpointUrl:
    def test_valid_http(self):
        assert validate_endpoint_url("http://203.0.113.10:11434") == "http://203.0.113.10:11434"

    def test_valid_https(self):
        assert validate_endpoint_url("https://api.example.com/v1/") == "https://api.example.com/v1"

    def test_strips_trailing_slash(self):
        assert validate_endpoint_url("http://host:8080/") == "http://host:8080"

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="empty URL"):
            validate_endpoint_url("")

    def test_rejects_file_scheme(self):
        with pytest.raises(ValueError, match="unsupported scheme"):
            validate_endpoint_url("file:///etc/passwd")

    def test_rejects_ftp_scheme(self):
        with pytest.raises(ValueError, match="unsupported scheme"):
            validate_endpoint_url("ftp://evil.com/data")

    def test_rejects_embedded_credentials(self):
        with pytest.raises(ValueError, match="embedded credentials"):
            validate_endpoint_url("http://user:pass@host:11434")

    def test_rejects_path_traversal(self):
        with pytest.raises(ValueError, match="path traversal"):
            validate_endpoint_url("http://host:11434/../../etc/passwd")

    def test_rejects_no_hostname(self):
        with pytest.raises(ValueError, match="missing hostname"):
            validate_endpoint_url("http://")

    def test_custom_label_in_error(self):
        with pytest.raises(ValueError, match="--ollama-host"):
            validate_endpoint_url("ftp://x", label="--ollama-host")

    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://localhost:11434\r\nX-Injected: 1",
            "http://localhost:11434/api\x00evil",
            "http://localhost:11434 /api/tags",
            "http://localhost:11434/\x7f",
        ],
    )
    def test_rejects_internal_whitespace_and_control_chars(self, bad_url: str):
        with pytest.raises(ValueError, match="whitespace or control"):
            validate_endpoint_url(bad_url)

    @pytest.mark.parametrize(
        "ssrf_url",
        [
            "http://2852039166",
            "http://0xa9fea9fe",
            "http://0251.0376.0251.0376",
            "http://169.254.43518",
            "http://0.0.0.1:11434",
        ],
    )
    def test_blocks_noncanonical_ipv4_metadata_and_this_network(self, ssrf_url: str):
        from atomics.validation import is_metadata_or_link_local_endpoint

        assert is_metadata_or_link_local_endpoint(ssrf_url) is True

    @pytest.mark.parametrize(
        "ssrf_url",
        [
            "http://[::169.254.169.254]:80",
            "http://[::0.0.0.2]:80",
            "http://[::ffff:0.0.0.1]:80",
            "http://[2002:a9fe:a9fe::1]:80",
            "http://[64:ff9b::169.254.169.254]:80",
            "http://[64:ff9b:1::169.254.169.254]:80",
            "http://[2001:0000:a9fe:a9fe:0000:0000:5601:5601]:80",
            "http://metadata/computeMetadata/v1/",
        ],
    )
    def test_blocks_ipv6_transition_and_bare_metadata_endpoints(self, ssrf_url: str):
        from atomics.validation import is_metadata_or_link_local_endpoint

        assert is_metadata_or_link_local_endpoint(ssrf_url) is True

    def test_allows_ipv6_loopback_and_public_ipv6(self):
        from atomics.validation import is_metadata_or_link_local_endpoint

        assert is_metadata_or_link_local_endpoint("http://[::1]:11434") is False
        assert is_metadata_or_link_local_endpoint("http://[2001:db8::1]:8000") is False

    def test_dns_hostname_is_not_resolved_documented_ceiling(self):
        # Deliberate ceiling: only literal IPs and known metadata names are
        # blocked. A DNS name is never resolved here (no-network contract), so
        # it returns False even if it would resolve to a metadata/internal IP.
        from atomics.validation import is_metadata_or_link_local_endpoint

        assert is_metadata_or_link_local_endpoint("http://metadata.example.com/") is False

    @pytest.mark.parametrize(
        "zoned_ssrf_url",
        [
            "http://[fd00:ec2::254%eth0]:80",
            "http://[fd00:ec2::254%25eth0]:80",
            "http://[fe80::1%25lo0]:11434",
            "http://[::ffff:169.254.169.254%25eth0]:80",
        ],
    )
    def test_blocks_ipv6_zone_scoped_cloud_metadata_and_link_local(self, zoned_ssrf_url: str):
        from atomics.validation import is_metadata_or_link_local_endpoint

        assert is_metadata_or_link_local_endpoint(zoned_ssrf_url) is True

    def test_canonicalizes_ipv6_zone_id_for_allowlist_and_rejects_bad_percent_hosts(self):
        from atomics.validation import (
            is_endpoint_allowed,
            is_metadata_or_link_local_endpoint,
            parse_allowed_endpoint,
        )

        allowed = [parse_allowed_endpoint("http://[::1]:11434")]
        assert is_endpoint_allowed("http://[::1%25lo0]:11434", allowed) is True
        assert is_endpoint_allowed("http://[::1%lo0]:11434", allowed) is True

        for malformed in (
            "http://169.254.169.254%25foo:80",
            "http://metadata%2egoogle.internal:80",
            "http://[fd00:ec2::254%]:80",
            "http://[fd00:ec2::254%25]:80",
        ):
            with pytest.raises(ValueError):
                is_metadata_or_link_local_endpoint(malformed)


class TestSanitizeError:
    def test_strips_bearer_token(self):
        exc = Exception("Request failed: Bearer sk-ant-api03-abc123def456 in headers")
        result = sanitize_error(exc)
        assert "sk-ant-api03" not in result
        assert "[REDACTED]" in result

    def test_strips_sk_key(self):
        exc = Exception("Auth error with key sk-abcdef123456789012345")
        result = sanitize_error(exc)
        assert "sk-abcdef" not in result
        assert "[REDACTED]" in result

    def test_strips_github_token(self):
        exc = Exception("ghp_ABCDEFghijklmnopqrstuv12345 expired")
        result = sanitize_error(exc)
        assert "ghp_" not in result

    def test_strips_aws_key(self):
        exc = Exception("AKIAIOSFODNN7EXAMPLE was rejected")
        result = sanitize_error(exc)
        assert "AKIAIOSFODNN7" not in result

    def test_strips_password_assignment(self):
        result = sanitize_error(Exception("Login failed: password=hunter2"))
        assert result == "Login failed: password=[REDACTED]"

    def test_strips_json_api_key_assignment(self):
        result = sanitize_error(Exception('Request body: {"api_key": "ordinary-looking-secret"}'))
        assert result == 'Request body: {"api_key": "[REDACTED]"}'

    def test_strips_full_quoted_multiword_secret(self):
        result = sanitize_error(Exception('client_secret: "two words", status: "denied"'))
        assert result == 'client_secret: "[REDACTED]", status: "denied"'

    def test_strips_quoted_secret_with_escaped_quote(self):
        result = sanitize_error(Exception('{"api_key":"abc\\"def-secret","status":"denied"}'))
        assert result == '{"api_key":"[REDACTED]","status":"denied"}'

    def test_strips_delimiter_bounded_unquoted_multiword_secret(self):
        result = sanitize_error(Exception("password=correct horse battery staple; status=denied"))
        assert result == "password=[REDACTED]; status=denied"

    def test_strips_cloud_credentials_from_signed_s3_url(self):
        message = (
            "GET https://bucket.s3.amazonaws.com/object?"
            "X-Amz-Algorithm=AWS4-HMAC-SHA256"
            "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20260711%2Fus-east-1%2Fs3"
            "&X-Amz-Signature=deadbeefcafebabe"
            "&X-Amz-Security-Token=session-token-secret"
            "&response-content-type=text%2Fplain"
        )

        result = sanitize_error(Exception(message))

        assert "AKIAIOSFODNN7EXAMPLE%2F20260711" not in result
        assert "%2F20260711%2Fus-east-1%2Fs3" not in result
        assert "deadbeefcafebabe" not in result
        assert "session-token-secret" not in result
        assert "X-Amz-Algorithm=AWS4-HMAC-SHA256" in result
        assert "response-content-type=text%2Fplain" in result
        assert result.count("[REDACTED]") == 3

    def test_strips_cloud_credentials_from_headers_and_environment(self):
        message = (
            'X-API-KEY: "abc\\"def-secret"\n'
            "AWS_SECRET_ACCESS_KEY=aws-secret-value\n"
            "aws_session_token: session-token-value\n"
            "status: denied"
        )

        result = sanitize_error(Exception(message))

        assert "abc" not in result
        assert "def-secret" not in result
        assert "aws-secret-value" not in result
        assert "session-token-value" not in result
        assert "status: denied" in result
        assert result.count("[REDACTED]") == 3

    def test_strips_underscore_api_header_key(self):
        result = sanitize_error(Exception("x_api_key=header-secret; status=denied"))

        assert result == "x_api_key=[REDACTED]; status=denied"

    def test_redacts_secret_before_truncating_message(self):
        secret = "start-secret-" + ("z" * 80) + "-end-secret"
        message = ("x" * 480) + f' api_key="{secret}"'

        result = sanitize_error(Exception(message))

        assert "start-secret" not in result
        assert "[REDACTED]" in result
        assert len(result) <= 500

    def test_preserves_ordinary_secret_related_prose(self):
        message = "The password policy and API key documentation are unavailable"
        assert sanitize_error(Exception(message)) == message

    def test_preserves_cloud_credential_key_names_in_prose(self):
        message = "Rotate AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN, and x-api-key regularly"
        assert sanitize_error(Exception(message)) == message

    def test_does_not_redact_larger_identifier_suffix(self):
        message = "notpassword=hunter2 is a harmless diagnostic field"
        assert sanitize_error(Exception(message)) == message

    def test_preserves_safe_content(self):
        exc = Exception("Connection refused to http://localhost:11434")
        result = sanitize_error(exc)
        assert "Connection refused" in result
        assert "localhost:11434" in result

    def test_truncates_long_messages(self):
        exc = Exception("x" * 1000)
        result = sanitize_error(exc)
        assert len(result) <= 510  # 500 + possible [REDACTED] expansion

    def test_handles_empty_str_exception(self):
        exc = ConnectionError()
        result = sanitize_error(exc)
        assert "ConnectionError" in result

    def test_strips_url_basic_auth_userinfo(self):
        exc = RuntimeError("ConnectError at https://admin:s3cr3tPass!@gateway.example.com/v1/chat")
        result = sanitize_error(exc)
        assert "s3cr3tPass!" not in result
        assert "admin:" not in result
        assert "https://[REDACTED]@gateway.example.com/v1/chat" in result

    @pytest.mark.parametrize(
        ("prefix", "body", "context"),
        [
            ("gsk_", "testpayload" * 3, "Groq 401 for key {s}"),
            ("AIza", "SyTestPayload00000000000000000000000", "Gemini rejected {s} on request"),
            ("ASIA", "IOSFODNN7EXAMPLE", "STS key {s} expired"),
            ("github_pat_", "11testpayload0000000000_testpayload", "GitHub auth failed: {s}"),
            ("gho_", "testpayload00000000000000", "OAuth token {s} revoked"),
            ("ghs_", "testpayload00000000000000", "App token {s} expired"),
            ("xoxb-", "000000000000-000000000000-testpayload000", "Slack error {s}"),
        ],
        ids=[
            "groq",
            "gemini",
            "aws-sts",
            "github-pat",
            "github-oauth",
            "github-app",
            "slack-bot",
        ],
    )
    def test_strips_provider_cloud_and_vcs_tokens(self, prefix: str, body: str, context: str):
        secret = prefix + body
        result = sanitize_error(RuntimeError(context.format(s=secret)))
        assert secret not in result
        assert secret[:8] not in result
        assert "[REDACTED]" in result

    @pytest.mark.parametrize(
        ("host_and_prefix", "secret_fragment"),
        [
            (
                "https://hooks.slack.com" + "/services/T00000000/B00000000/",
                "SlackHookPlaceholder99",
            ),
            ("https://discord.com" + "/api/webhooks/123456789012345678/", "DiscordPlaceholder_99"),
            ("https://canary.discord.com" + "/api/webhooks/987654321/", "CanaryPlaceholder_456"),
        ],
        ids=["slack-webhook", "discord-webhook", "discord-canary"],
    )
    def test_strips_slack_and_discord_webhook_secrets_from_urls(
        self, host_and_prefix: str, secret_fragment: str
    ):
        webhook_url = host_and_prefix + secret_fragment
        result = sanitize_error(RuntimeError(f"POST {webhook_url} returned 500"))
        assert secret_fragment not in result
        assert "[REDACTED]" in result


class TestSdkEgressGuard:
    """OpenAI and Anthropic SDK clients disable redirects and pin DNS."""

    def test_safe_async_httpx2_client_blocks_metadata_and_private_egress(self):
        import asyncio
        import socket

        from atomics.validation import deny_private_egress_context, safe_async_httpx2_client

        def _meta_resolver(host: str, port: int, *_args: object):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]

        def _private_resolver(host: str, port: int, *_args: object):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))]

        async def _probe() -> None:
            meta_client = safe_async_httpx2_client(resolver=_meta_resolver)
            try:
                assert meta_client.follow_redirects is False
                with pytest.raises(Exception, match="metadata|link-local"):
                    await meta_client.get("https://evil.example/v1/models")
            finally:
                await meta_client.aclose()

            priv_client = safe_async_httpx2_client(resolver=_private_resolver)
            try:
                with deny_private_egress_context(True):
                    with pytest.raises(Exception, match="private|loopback"):
                        await priv_client.get("https://rebind.example/v1/models")
            finally:
                await priv_client.aclose()

        asyncio.run(_probe())

    def test_openai_and_claude_providers_disable_redirects_and_pin_transport(self):
        pytest.importorskip("openai", reason="optional 'openai' extra not installed")
        pytest.importorskip("anthropic", reason="optional 'anthropic' extra not installed")
        from atomics.providers.claude import ClaudeProvider
        from atomics.providers.openai import OpenAIProvider

        openai_provider = OpenAIProvider(api_key="sk-test")
        claude_provider = ClaudeProvider(api_key="sk-ant-test")

        for provider in (openai_provider, claude_provider):
            http_client = provider._client._client
            assert http_client.follow_redirects is False
            backend = http_client._transport._pool._network_backend
            assert type(backend).__name__ == "_PinnedAsyncBackend"
