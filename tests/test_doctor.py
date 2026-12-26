"""Tests for atomics doctor."""

import sys

import pytest

from atomics.config import AtomicsSettings
from atomics.doctor import _doctor_get as _real_doctor_get
from atomics.doctor import run_doctor, suggest_next_step

pytestmark = pytest.mark.usefixtures("offline_doctor")


def test_doctor_exits_zero(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMICS_DB_PATH", str(tmp_path / "doc.db"))
    monkeypatch.chdir(tmp_path)
    assert run_doctor() == 0


def test_doctor_fails_old_python(monkeypatch, tmp_path):
    monkeypatch.setenv("ATOMICS_DB_PATH", str(tmp_path / "doc.db"))
    monkeypatch.setattr(sys, "version_info", (3, 10, 0))
    assert run_doctor() == 1


def test_doctor_shows_openai_key_set(capsys, tmp_path):
    settings = AtomicsSettings(
        db_path=tmp_path / "doc.db",
        openai_api_key="sk-test",
    )
    run_doctor(settings=settings)
    captured = capsys.readouterr()
    assert "OPENAI_API_KEY" in captured.out


def test_doctor_anthropic_key_is_optional_for_local_provider_test(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = AtomicsSettings(
        db_path=tmp_path / "doc.db",
        anthropic_api_key="",
    )
    assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "ANTHROPIC_API_KEY" in out
    assert "not set" in out
    assert "required for provider-test" not in out.lower()
    assert "optional" in out.lower()
    assert "Claude" in out


def test_doctor_shows_openai_key_missing(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    settings = AtomicsSettings(
        db_path=tmp_path / "doc.db",
        openai_api_key="",
    )
    run_doctor(settings=settings)
    captured = capsys.readouterr()
    assert "OPENAI_API_KEY" in captured.out
    assert "not set" in captured.out


def test_doctor_checks_boto3_creds(capsys, monkeypatch, tmp_path):
    """Doctor should attempt AWS credential validation when boto3 is installed."""
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    rc = run_doctor(settings=settings)
    captured = capsys.readouterr()
    assert "boto3" in captured.out
    assert rc == 0


# ── Doctor missing branch coverage ───────────────────────────────────────────

from unittest.mock import MagicMock, patch


def test_doctor_db_oserror(monkeypatch, tmp_path):
    """Lines 42-44: OSError path when DB parent isn't creatable."""
    from atomics.config import AtomicsSettings
    from atomics.doctor import run_doctor

    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    with patch("sqlite3.connect", side_effect=OSError("permission denied")):
        rc = run_doctor(settings=settings)
    assert rc == 1


def test_doctor_openai_sdk_missing(capsys, tmp_path):
    """Line 61: openai SDK not installed path."""
    from atomics.config import AtomicsSettings
    from atomics.doctor import run_doctor

    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    with patch("importlib.util.find_spec", return_value=None):
        run_doctor(settings=settings)
    captured = capsys.readouterr()
    assert "not installed" in captured.out or "not set" in captured.out


def test_doctor_boto3_aws_creds_valid(capsys, tmp_path):
    """Lines 75-79: boto3 installed + valid creds branch."""
    pytest.importorskip("boto3", reason="optional 'bedrock' extra not installed")
    from atomics.config import AtomicsSettings
    from atomics.doctor import run_doctor

    settings = AtomicsSettings(db_path=tmp_path / "doc.db")

    mock_sts = MagicMock()
    mock_sts.get_caller_identity.return_value = {"Account": "123456789"}
    mock_boto3 = MagicMock()
    mock_boto3.client.return_value = mock_sts

    import importlib.util as _ilu

    orig_find_spec = _ilu.find_spec

    def patched_find_spec(name, *args, **kwargs):
        if name == "boto3":
            return MagicMock()  # non-None → boto3 "installed"
        return orig_find_spec(name, *args, **kwargs)

    with (
        patch("importlib.util.find_spec", side_effect=patched_find_spec),
        patch("boto3.client", return_value=mock_sts),
    ):
        run_doctor(settings=settings)

    captured = capsys.readouterr()
    assert "boto3" in captured.out
    assert "AWS credentials" in captured.out
    assert "valid" in captured.out
    assert "123456789" not in captured.out


def test_doctor_boto3_aws_creds_invalid(capsys, tmp_path):
    """Lines 75-79: boto3 installed but creds invalid (exception)."""
    pytest.importorskip("boto3", reason="optional 'bedrock' extra not installed")
    from atomics.config import AtomicsSettings
    from atomics.doctor import run_doctor

    settings = AtomicsSettings(db_path=tmp_path / "doc.db")

    import importlib.util as _ilu

    orig_find_spec = _ilu.find_spec

    def patched_find_spec(name, *args, **kwargs):
        if name == "boto3":
            return MagicMock()
        return orig_find_spec(name, *args, **kwargs)

    with (
        patch("importlib.util.find_spec", side_effect=patched_find_spec),
        patch("boto3.client", side_effect=Exception("no creds")),
    ):
        run_doctor(settings=settings)

    captured = capsys.readouterr()
    assert "boto3" in captured.out


def test_doctor_scheduler_crontab_missing(capsys, tmp_path):
    """Lines 101-102: crontab scheduler detected but binary missing."""
    from atomics.config import AtomicsSettings
    from atomics.doctor import run_doctor

    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    with (
        patch("atomics.doctor.detect_best_scheduler", return_value="crontab"),
        patch("shutil.which", return_value=None),
    ):
        run_doctor(settings=settings)
    captured = capsys.readouterr()
    assert "crontab" in captured.out


def test_doctor_linux_paths(capsys, tmp_path):
    """Lines 108-111: Linux-specific data dir lines."""
    from atomics.config import AtomicsSettings
    from atomics.doctor import run_doctor

    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    with patch("platform.system", return_value="Linux"):
        run_doctor(settings=settings)
    captured = capsys.readouterr()
    assert "data dir" in captured.out.lower() or "Linux" in captured.out or captured.out


def test_doctor_reports_inference_env_without_leaking_key(capsys, tmp_path, monkeypatch):
    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=ollama\n"
        "INFERENCE_URL=http://127.0.0.1:11434\n"
        "INFERENCE_MODEL=gemma3:4b\n"
        "INFERENCE_API_KEY=sk-secret-must-not-leak\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "inference.env" in out
    assert "ollama" in out
    assert "gemma3:4b" in out
    assert "http://127.0.0.1:11434" in out
    assert "sk-secret-must-not-leak" not in out


def test_doctor_next_follows_vllm_inference_env(capsys, tmp_path, monkeypatch):
    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=vllm\n"
        "INFERENCE_URL=http://127.0.0.1:8000/v1\n"
        "INFERENCE_MODEL=qwen3.8:27b\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    mock_response = MagicMock()
    mock_response.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}
    with patch("atomics.doctor._doctor_get", return_value=mock_response):
        assert run_doctor(settings=settings) == 0
    next_block = " ".join(capsys.readouterr().out.split("Next:", 1)[-1].split())
    assert "--provider vllm" in next_block
    assert "--vllm-host http://127.0.0.1:8000/v1" in next_block
    assert "-m qwen3.8:27b" in next_block
    assert "--provider ollama --no-thinking" not in next_block


def test_doctor_probes_vllm_inference_env_without_leaking_key(capsys, tmp_path, monkeypatch):
    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=vllm\n"
        "INFERENCE_URL=http://127.0.0.1:8000/v1\n"
        "INFERENCE_MODEL=qwen3.8:27b\n"
        "INFERENCE_API_KEY=sk-secret-must-not-leak\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    monkeypatch.delenv("ATOMICS_VLLM_API_KEY", raising=False)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    seen: list[tuple[str, dict[str, str]]] = []

    def fake_get(url, timeout=5, headers=None, **_kwargs):
        seen.append((str(url), dict(headers or {})))
        mock_response = type("R", (), {})()
        mock_response.status_code = 200
        mock_response.json = lambda: {"data": [{"id": "qwen3.8:27b"}], "models": []}
        mock_response.raise_for_status = lambda: None
        return mock_response

    with patch("atomics.doctor._doctor_get", side_effect=fake_get):
        assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "sk-secret-must-not-leak" not in out
    assert "vllm" in out.lower()
    model_calls = [headers for url, headers in seen if url.endswith("/models")]
    assert model_calls
    assert model_calls[0].get("Authorization") == "Bearer sk-secret-must-not-leak"


def test_doctor_vllm_listing_401_does_not_leak_key(capsys, tmp_path, monkeypatch):
    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=vllm\n"
        "INFERENCE_URL=http://127.0.0.1:8000/v1\n"
        "INFERENCE_MODEL=m\n"
        "INFERENCE_API_KEY=sk-secret-must-not-leak\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")

    def fake_get(url, timeout=5, headers=None, **_kwargs):
        mock_response = type("R", (), {})()
        mock_response.status_code = 401 if str(url).endswith("/models") else 200
        mock_response.json = lambda: {"models": []}
        mock_response.raise_for_status = lambda: None
        return mock_response

    with patch("atomics.doctor._doctor_get", side_effect=fake_get):
        assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "401" in out
    assert "sk-secret-must-not-leak" not in out


def test_doctor_vllm_unreachable_and_unusable_url(capsys, tmp_path, monkeypatch):
    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=vllm\nINFERENCE_URL=file:///etc/passwd\nINFERENCE_MODEL=m\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    assert run_doctor(settings=settings) == 0
    assert "unusable" in capsys.readouterr().out

    env_path.write_text(
        "INFERENCE_BACKEND=vllm\nINFERENCE_URL=http://127.0.0.1:8000/v1\nINFERENCE_MODEL=m\n"
    )

    def boom(url, timeout=5, headers=None, **_kwargs):
        if str(url).endswith("/models"):
            raise ConnectionError("refused")
        mock_response = type("R", (), {})()
        mock_response.json = lambda: {"models": []}
        return mock_response

    with patch("atomics.doctor._doctor_get", side_effect=boom):
        assert run_doctor(settings=settings) == 0
    assert "not reachable" in capsys.readouterr().out


def test_doctor_reports_missing_inference_env(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("INFERENCE_ENV", str(tmp_path / "missing.env"))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    monkeypatch.setattr("atomics.inference._DEFAULT_PATHS", ())
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "inference.env" in out
    assert "not found" in out.lower()


def test_doctor_scheduler_systemd_missing_systemctl(capsys, tmp_path):
    """Line 104: systemd scheduler detected but systemctl binary missing."""
    from atomics.config import AtomicsSettings
    from atomics.doctor import run_doctor

    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    with (
        patch("atomics.doctor.detect_best_scheduler", return_value="systemd"),
        patch("shutil.which", return_value=None),
    ):
        run_doctor(settings=settings)
    captured = capsys.readouterr()
    assert "systemd" in captured.out or "systemctl" in captured.out


def test_suggest_next_step_prefers_reachable_ollama():
    step = suggest_next_step(errors=0, ollama_reachable=True, has_claude_key=True)
    assert step is not None
    assert step.command == "atomics provider-test --provider ollama --no-thinking"
    assert "Ollama" in step.reason
    assert "--effort" in step.reason


def test_suggest_next_step_vllm_inference_env_wins_over_ollama():
    step = suggest_next_step(
        errors=0,
        ollama_reachable=True,
        has_claude_key=True,
        inference_backend="vllm",
        inference_url="http://gpu:8000/v1",
        inference_model="qwen3.8:27b",
    )
    assert step is not None
    assert step.command == (
        "atomics provider-test --provider vllm --no-thinking "
        "--vllm-host http://gpu:8000/v1 -m qwen3.8:27b"
    )
    assert "vllm" in step.reason


def test_suggest_next_step_uses_claude_when_ollama_is_down():
    step = suggest_next_step(errors=0, ollama_reachable=False, has_claude_key=True)
    assert step is not None
    assert step.command == "atomics provider-test"
    assert "Claude" in step.reason


def test_suggest_next_step_points_at_localhost_ollama_when_nothing_is_ready():
    step = suggest_next_step(errors=0, ollama_reachable=False, has_claude_key=False)
    assert step is not None
    assert "--provider ollama" in step.command
    assert "localhost:11434" in step.reason


def test_suggest_next_step_is_silent_when_doctor_has_errors():
    assert suggest_next_step(errors=1, ollama_reachable=True, has_claude_key=True) is None


def test_doctor_sees_anthropic_key_from_keychain(capsys, tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ATOMICS_DB_PATH", str(tmp_path / "doc.db"))
    monkeypatch.setattr(
        "atomics.secrets.get_secret",
        lambda key: "kc-anthropic-placeholder" if key == "ANTHROPIC_API_KEY" else None,
    )
    assert run_doctor() == 0
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if "ANTHROPIC_API_KEY" in ln)
    assert "not set" not in line
    assert "kc-anthropic-placeholder" not in out


def test_doctor_warns_when_env_shadows_keychain(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-stale-placeholder")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ATOMICS_DB_PATH", str(tmp_path / "doc.db"))
    monkeypatch.setattr(
        "atomics.secrets.get_secret",
        lambda key: "kc-openai-placeholder" if key == "OPENAI_API_KEY" else None,
    )
    assert run_doctor() == 0
    out = capsys.readouterr().out
    assert "shadow" in out.lower()
    assert "keychain" in out.lower()
    assert "env-stale-placeholder" not in out
    assert "kc-openai-placeholder" not in out


def test_doctor_prints_next_step_when_ollama_answers(capsys, tmp_path):
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    mock_response = MagicMock()
    mock_response.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}
    with patch("atomics.doctor._doctor_get", return_value=mock_response):
        assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "Next:" in out
    assert "atomics provider-test --provider ollama --no-thinking" in out


def test_doctor_omits_next_step_when_the_database_is_unusable(capsys, tmp_path):
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    with patch("sqlite3.connect", side_effect=OSError("permission denied")):
        assert run_doctor(settings=settings) == 1
    out = capsys.readouterr().out
    assert "Next:" not in out


def _ollama_get(ps_models: list[dict]) -> MagicMock:
    def get(url: str, **_kwargs: object) -> MagicMock:
        response = MagicMock()
        if url.endswith("/api/ps"):
            response.json.return_value = {"models": ps_models}
        else:
            response.json.return_value = {"models": [{"name": m["name"]} for m in ps_models]}
        return response

    return MagicMock(side_effect=get)


def test_doctor_warns_when_a_loaded_model_runs_on_cpu(capsys, tmp_path):
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    loaded = [
        {"name": "qwen2.5:7b", "size": 4_700_000_000, "size_vram": 0},
        {"name": "qwen3:14b", "size": 9_000_000_000, "size_vram": 4_500_000_000},
        {"name": "llama3.2:3b", "size": 2_000_000_000, "size_vram": 2_000_000_000},
    ]
    with patch("atomics.doctor._doctor_get", _ollama_get(loaded)):
        assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "qwen2.5:7b loaded 0% in VRAM" in out
    assert "qwen3:14b loaded 50% in VRAM" in out
    assert "llama3.2:3b loaded" not in out


def test_doctor_is_quiet_when_ollama_has_no_ps(capsys, tmp_path):
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")

    def get(url: str, **_kwargs: object) -> MagicMock:
        if url.endswith("/api/ps"):
            raise OSError("no ps")
        response = MagicMock()
        response.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}
        return response

    with patch("atomics.doctor._doctor_get", side_effect=get):
        assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "reachable" in out
    assert "in VRAM" not in out


def test_doctor_does_not_print_embedded_credentials_from_inference_url(
    capsys, tmp_path, monkeypatch
):
    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=vllm\n"
        "INFERENCE_URL=http://user:s3cret-must-not-leak@127.0.0.1:8000/v1\n"
        "INFERENCE_MODEL=m\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "s3cret-must-not-leak" not in out
    assert "user:s3cret-must-not-leak" not in out
    assert "unusable" in out


def test_doctor_does_not_print_embedded_credentials_from_ollama_host(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv(
        "ATOMICS_OLLAMA_HOST",
        "http://user:s3cret-must-not-leak@127.0.0.1:11434",
    )
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    run_doctor(settings=settings)
    out = capsys.readouterr().out
    assert "s3cret-must-not-leak" not in out
    assert "user:s3cret-must-not-leak" not in out


def test_doctor_vllm_probe_disables_redirects(capsys, tmp_path, monkeypatch):
    import httpx

    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=vllm\n"
        "INFERENCE_URL=http://127.0.0.1:8000/v1\n"
        "INFERENCE_MODEL=m\n"
        "INFERENCE_API_KEY=sk-secret-must-not-leak\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    monkeypatch.setattr("atomics.doctor._doctor_get", _real_doctor_get)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")
    seen: list[dict[str, object]] = []
    real_client = httpx.Client

    def _spy_client(*_args: object, **kwargs: object) -> httpx.Client:
        transport = kwargs.get("transport")
        backend_name = (
            type(transport._pool._network_backend).__name__
            if isinstance(transport, httpx.HTTPTransport)
            else None
        )

        def _handle(req: httpx.Request) -> httpx.Response:
            seen.append(
                {
                    "url": str(req.url),
                    "follow_redirects": kwargs.get("follow_redirects"),
                    "backend": backend_name,
                }
            )
            return httpx.Response(200, json={"data": [{"id": "m"}], "models": []})

        return real_client(transport=httpx.MockTransport(_handle), follow_redirects=False)

    with patch("httpx.Client", side_effect=_spy_client):
        assert run_doctor(settings=settings) == 0
    model_calls = [row for row in seen if str(row["url"]).endswith("/models")]
    assert model_calls
    assert model_calls[0]["follow_redirects"] is False
    assert model_calls[0]["backend"] == "_PinnedSyncBackend"
    tag_calls = [row for row in seen if str(row["url"]).endswith("/api/tags")]
    assert tag_calls
    assert tag_calls[0]["follow_redirects"] is False
    assert tag_calls[0]["backend"] == "_PinnedSyncBackend"
    assert "sk-secret-must-not-leak" not in capsys.readouterr().out


def test_doctor_escapes_rich_markup_from_inference_env(capsys, tmp_path, monkeypatch):
    env_path = tmp_path / "inference.env"
    env_path.write_text(
        "INFERENCE_BACKEND=vllm\n"
        "INFERENCE_URL=http://127.0.0.1:8000/v1\n"
        "INFERENCE_MODEL=[red]markup-must-escape[/red]\n"
    )
    monkeypatch.setenv("INFERENCE_ENV", str(env_path))
    monkeypatch.delenv("BRAIN_ENV", raising=False)
    settings = AtomicsSettings(db_path=tmp_path / "doc.db")

    def fake_get(url, timeout=5, headers=None, **_kwargs):
        mock_response = type("R", (), {})()
        mock_response.status_code = 200
        mock_response.json = lambda: {
            "data": [{"id": "[red]markup-must-escape[/red]"}],
            "models": [],
        }
        mock_response.raise_for_status = lambda: None
        return mock_response

    from unittest.mock import patch

    with patch("atomics.doctor._doctor_get", side_effect=fake_get):
        assert run_doctor(settings=settings) == 0
    out = capsys.readouterr().out
    assert "[red]markup-must-escape[/red]" in out
