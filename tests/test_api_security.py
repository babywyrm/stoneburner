"""Regression tests for the v0.15.2 security fixes.

Each test corresponds to a finding from the 2026-08-02 audit. They assert the
boundary, not the implementation, so a future refactor that reopens the hole
still fails here.
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from atomics.api.config import ServerSettings, is_loopback_host
from atomics.api.server import create_app
from atomics.distributed.coordinator import AssignmentRejectedError, Coordinator
from atomics.distributed.models import (
    DistributedRunRequest,
    JobMode,
    WorkerRegisterRequest,
)
from atomics.storage.schema import init_db


class TestNoAuthRequiresLoopback:
    """--no-auth on a public interface exposes eval submission unauthenticated."""

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1", "[::1]"])
    def test_loopback_hosts_permit_no_auth(self, host):
        assert is_loopback_host(host) is True
        ServerSettings(host=host, no_auth=True)

    @pytest.mark.parametrize("host", ["0.0.0.0", "203.0.113.10", "::", "example.com"])
    def test_public_hosts_reject_no_auth(self, host):
        assert is_loopback_host(host) is False
        with pytest.raises(ValueError, match="no_auth cannot be combined"):
            ServerSettings(host=host, no_auth=True)

    def test_public_hosts_are_fine_with_a_key(self):
        settings = ServerSettings(host="0.0.0.0", api_keys={"k"})
        assert settings.host == "0.0.0.0"


class TestNoAuthRejectsForeignHostHeader:
    """A page that DNS-rebinds its own name to 127.0.0.1 is same-origin with a
    --no-auth server, and could submit evals and read the results back."""

    @staticmethod
    def _status(settings: ServerSettings, host: str, **headers: str) -> int:
        with TestClient(create_app(settings)) as client:
            return client.get("/api/v1/jobs", headers={"host": host, **headers}).status_code

    @pytest.mark.parametrize("host", ["127.0.0.1:8000", "localhost", "[::1]:8000"])
    def test_loopback_host_header_is_served(self, host, tmp_path):
        settings = ServerSettings(no_auth=True, db_path=tmp_path / "a.db")
        assert self._status(settings, host) == 200

    def test_rebound_host_header_is_refused(self, tmp_path):
        settings = ServerSettings(no_auth=True, db_path=tmp_path / "a.db")
        assert self._status(settings, "attacker.example:8000") == 421

    def test_keyed_server_does_not_check_host(self, tmp_path):
        settings = ServerSettings(api_keys={"k"}, db_path=tmp_path / "a.db")
        assert self._status(settings, "atomics.lab", **{"X-API-Key": "k"}) == 200


class TestWorkerKeysAreSeparable:
    """A worker credential must not also authorize run and eval submission."""

    def test_worker_keys_default_to_the_submitter_keys(self):
        settings = ServerSettings(api_keys={"shared"})
        assert settings.effective_worker_keys == {"shared"}

    def test_worker_keys_override_when_supplied(self):
        settings = ServerSettings(api_keys={"submit"}, worker_api_keys={"worker"})
        assert settings.effective_worker_keys == {"worker"}

    def test_a_worker_key_cannot_submit_evals(self, tmp_path):
        app = create_app(
            ServerSettings(
                api_keys={"submitter-key"},
                worker_api_keys={"worker-key"},
                db_path=tmp_path / "sec.db",
            )
        )
        with TestClient(app, base_url="http://127.0.0.1") as client:
            registered = client.post(
                "/api/v1/workers/register",
                json={},
                headers={"X-API-Key": "worker-key"},
            )
            assert registered.status_code == 200

            escalation = client.post(
                "/api/v1/evals",
                json={"suite": "codegen", "provider": "ollama"},
                headers={"X-API-Key": "worker-key"},
            )
            assert escalation.status_code == 401

    def test_a_submitter_key_cannot_act_as_a_worker(self, tmp_path):
        app = create_app(
            ServerSettings(
                api_keys={"submitter-key"},
                worker_api_keys={"worker-key"},
                db_path=tmp_path / "sec.db",
            )
        )
        with TestClient(app, base_url="http://127.0.0.1") as client:
            res = client.post(
                "/api/v1/workers/register",
                json={},
                headers={"X-API-Key": "submitter-key"},
            )
            assert res.status_code == 401


class TestAssignmentOwnership:
    """An assignment may only be completed by the worker holding it."""

    @pytest.fixture
    def coordinator(self, tmp_path):
        return Coordinator(init_db(tmp_path / "coord.db"))

    def test_another_worker_cannot_submit_your_result(self, coordinator):
        owner = coordinator.register_worker(WorkerRegisterRequest())
        attacker = coordinator.register_worker(WorkerRegisterRequest())
        coordinator.create_split_job(DistributedRunRequest(mode=JobMode.SPLIT), [{"i": 1}])
        assignment = coordinator.claim_assignment(owner.worker_id)
        assert assignment is not None

        with pytest.raises(AssignmentRejectedError):
            coordinator.submit_assignment(
                assignment.assignment_id,
                '{"forged": true}',
                worker_id=attacker.worker_id,
            )

        unchanged = coordinator.get_assignment(assignment.assignment_id)
        assert unchanged is not None
        assert unchanged.result_json is None

    def test_a_completed_assignment_cannot_be_overwritten(self, coordinator):
        owner = coordinator.register_worker(WorkerRegisterRequest())
        coordinator.create_split_job(DistributedRunRequest(mode=JobMode.SPLIT), [{"i": 1}])
        assignment = coordinator.claim_assignment(owner.worker_id)
        assert assignment is not None
        coordinator.submit_assignment(
            assignment.assignment_id, '{"ok": true}', worker_id=owner.worker_id
        )

        with pytest.raises(AssignmentRejectedError):
            coordinator.submit_assignment(
                assignment.assignment_id, '{"ok": false}', worker_id=owner.worker_id
            )

        final = coordinator.get_assignment(assignment.assignment_id)
        assert final is not None
        assert final.result_json == '{"ok": true}'

    def test_an_unknown_assignment_still_reports_not_found(self, coordinator):
        worker = coordinator.register_worker(WorkerRegisterRequest())
        result = coordinator.submit_assignment("does-not-exist", "{}", worker_id=worker.worker_id)
        assert result is None

    def test_the_route_rejects_a_mismatched_worker_with_409(self, tmp_path):
        app = create_app(ServerSettings(no_auth=True, db_path=tmp_path / "route.db"))
        with TestClient(app, base_url="http://127.0.0.1") as client:
            owner = client.post("/api/v1/workers/register", json={}).json()
            attacker = client.post("/api/v1/workers/register", json={}).json()
            client.post(
                "/api/v1/distributed/runs",
                json={"mode": "split", "run_request": {"iterations": 1}},
            )
            claimed = client.get(f"/api/v1/workers/{owner['worker_id']}/jobs/next").json()
            assert claimed is not None

            forged = client.post(
                f"/api/v1/workers/{attacker['worker_id']}/jobs/{claimed['assignment_id']}/result",
                json={"status": "completed", "result_json": '{"forged": true}'},
            )
            assert forged.status_code == 409

    def test_the_rightful_worker_still_succeeds_over_http(self, tmp_path):
        app = create_app(ServerSettings(no_auth=True, db_path=tmp_path / "route.db"))
        with TestClient(app, base_url="http://127.0.0.1") as client:
            owner = client.post("/api/v1/workers/register", json={}).json()
            client.post(
                "/api/v1/distributed/runs",
                json={"mode": "split", "run_request": {"iterations": 1}},
            )
            claimed = client.get(f"/api/v1/workers/{owner['worker_id']}/jobs/next").json()

            accepted = client.post(
                f"/api/v1/workers/{owner['worker_id']}/jobs/{claimed['assignment_id']}/result",
                json={"status": "completed", "result_json": '{"ok": true}'},
            )
            assert accepted.status_code == 200
            assert accepted.json()["status"] == "completed"


class TestDashboardEscaping:
    """Worker-supplied strings must never reach the DOM as markup."""

    def test_the_dashboard_builds_rows_without_innerhtml(self):
        from atomics.api.dashboard import _DASHBOARD_HTML

        script = _DASHBOARD_HTML.split("<script>", 1)[1]
        assert "createElement" in script
        assert "textContent" in script
        # Assigning to .innerHTML in the render path is how the stored XSS
        # happened. Matched with the dot so prose about it stays allowed.
        assert ".innerHTML" not in script

    def test_the_api_key_is_not_read_from_the_query_string_alone(self):
        from atomics.api.dashboard import _DASHBOARD_HTML

        assert "sessionStorage" in _DASHBOARD_HTML
        assert "history.replaceState" in _DASHBOARD_HTML
        assert "window.location.search" not in _DASHBOARD_HTML
        assert "location.search" not in _DASHBOARD_HTML

    def test_a_scripted_worker_label_is_stored_verbatim_not_rendered(self, tmp_path):
        """The payload round-trips as data; escaping happens at render time."""
        app = create_app(
            ServerSettings(no_auth=True, with_dashboard=True, db_path=tmp_path / "xss.db")
        )
        payload = "<script>alert(1)</script>"
        with TestClient(app, base_url="http://127.0.0.1") as client:
            client.post("/api/v1/workers/register", json={"labels": {"gpu": payload}})
            listed = client.get("/api/v1/workers").json()
            assert listed["workers"][0]["labels"]["gpu"] == payload

            page = client.get("/dashboard")
            assert payload not in page.text


class TestConstantTimeKeyComparison:
    def test_key_matching_accepts_a_configured_key(self):
        from atomics.api.auth import key_matches

        assert key_matches("right", {"right", "other"}) is True

    def test_key_matching_rejects_an_unknown_key(self):
        from atomics.api.auth import key_matches

        assert key_matches("wrong", {"right"}) is False

    def test_key_matching_handles_an_empty_key_set(self):
        from atomics.api.auth import key_matches

        assert key_matches("anything", set()) is False


class TestEveryRouteRequiresAuth:
    """A new route that forgets require_auth is open to anyone who can reach
    the port. Walks the live OpenAPI spec so the check grows with the API."""

    OPEN = frozenset({"/api/v1/health", "/api/v1/ready"})

    @pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key-0123456789"}])
    def test_every_api_route_rejects_a_caller_without_a_valid_key(self, tmp_path, headers):
        settings = ServerSettings(api_keys={"k" * 32}, db_path=tmp_path / "a.db")
        app = create_app(settings)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            paths = app.openapi()["paths"]
            served = {
                (method.upper(), path): client.request(
                    method.upper(), re.sub(r"\{[^}]+\}", "x", path), json={}, headers=headers
                ).status_code
                for path, ops in paths.items()
                for method in ops
                if path not in self.OPEN
            }
        assert len(served) > 20
        assert {route: code for route, code in served.items() if code != 401} == {}


class TestApiDocsStayLocal:
    """Swagger, ReDoc, and the schema map every route and parameter for an
    anonymous caller; they are served only by a loopback --no-auth server."""

    DOCS = ("/docs", "/redoc", "/openapi.json")

    def test_a_keyed_server_does_not_publish_its_api_map(self, tmp_path):
        settings = ServerSettings(api_keys={"k" * 32}, db_path=tmp_path / "a.db")
        with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            assert {path: client.get(path).status_code for path in self.DOCS} == dict.fromkeys(
                self.DOCS, 404
            )

    def test_a_local_no_auth_server_still_serves_docs(self, tmp_path):
        settings = ServerSettings(no_auth=True, db_path=tmp_path / "a.db")
        with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            assert {path: client.get(path).status_code for path in self.DOCS} == dict.fromkeys(
                self.DOCS, 200
            )


class TestOutboundAllowedHosts:
    """When --allowed-hosts is set, callers cannot steer inference or judge traffic elsewhere."""

    @pytest.mark.parametrize(
        "bad",
        [
            set(),
            {"ftp://127.0.0.1:11434"},
            {"http://user:pass@127.0.0.1:11434"},
            {"http://127.0.0.1:11434?leak=1"},
            {"http://127.0.0.1:11434#frag"},
            {"http://127.0.0.1:99999"},
        ],
    )
    def test_empty_or_malformed_allowed_hosts_rejected_at_startup(self, bad):
        with pytest.raises(ValueError):
            ServerSettings(api_keys={"k"}, allowed_hosts=bad)

    def test_origin_and_path_matching_blocks_port_scheme_and_prefix_bypasses(self):
        from atomics.api.config import DisallowedHostError

        settings = ServerSettings(
            api_keys={"k"},
            allowed_hosts={
                "http://10.0.0.5:11434",
                "https://vllm.example.com/v1",
                "http://[::1]:11434",
            },
        )
        for valid in (
            None,
            "http://10.0.0.5:11434",
            "http://10.0.0.5:11434/",
            "http://[::ffff:10.0.0.5]:11434",
            "https://VLLM.EXAMPLE.COM:443/v1",
            "https://vllm.example.com/v1/chat",
            "http://[0:0:0:0:0:0:0:1]:11434",
        ):
            settings.check_outbound_host(valid, label="host")

        for blocked in (
            "http://10.0.0.5:8000",
            "https://10.0.0.5:11434",
            "http://10.0.0.5.evil.example:11434",
            "https://vllm.example.com/v10",
            "https://vllm.example.com/admin",
            "https://vllm.example.com",
            "http://169.254.169.254/latest/meta-data",
        ):
            with pytest.raises(DisallowedHostError) as excinfo:
                settings.check_outbound_host(blocked, label="host")
            # Never enumerate the server's internal allowlist in error details.
            assert "10.0.0.5" not in str(excinfo.value)
            assert "vllm.example.com" not in str(excinfo.value)

    def test_every_outbound_route_enforces_allowed_hosts(
        self, tmp_path, jobs_never_run, monkeypatch
    ):
        async def fake_list_models(provider: str, host: str | None) -> dict[str, object]:
            return {"provider": provider, "models": []}

        async def fake_pt(payload: object) -> dict[str, object]:
            return {"ok": True, "health": True, "provider": "ollama", "response": "4"}

        monkeypatch.setattr("atomics.api.routes.list_models", fake_list_models)
        monkeypatch.setattr("atomics.api.routes.run_provider_test", fake_pt)

        allowed_url = "http://127.0.0.1:11434"
        forbidden_url = "http://10.99.0.9:11434"
        settings = ServerSettings(
            api_keys={"secret-key"},
            db_path=tmp_path / "allow.db",
            allowed_hosts={allowed_url},
        )
        headers = {"X-API-Key": "secret-key"}

        with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            # 1. Runs
            assert (
                client.post(
                    "/api/v1/runs",
                    json={"provider": "ollama", "host": forbidden_url},
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/runs",
                    json={"provider": "ollama", "host": allowed_url},
                    headers=headers,
                ).status_code
                == 202
            )

            # 2. Evals (both host and judge_host)
            r_eval = client.post(
                "/api/v1/evals",
                json={"suite": "accuracy", "provider": "ollama", "judge_host": forbidden_url},
                headers=headers,
            )
            assert r_eval.status_code == 403
            assert allowed_url not in r_eval.text

            # 3. Sweeps (host and judge_host)
            assert (
                client.post(
                    "/api/v1/sweeps",
                    json={
                        "provider": "ollama",
                        "models": ["m"],
                        "suites": ["eval"],
                        "budget_usd": 1.0,
                        "judge_host": forbidden_url,
                    },
                    headers=headers,
                ).status_code
                == 403
            )

            # 4. Batteries (host, judge_host, and profile target)
            assert (
                client.post(
                    "/api/v1/batteries",
                    json={
                        "name": "desk-pass",
                        "provider": "ollama",
                        "budget_usd": 1.0,
                        "host": forbidden_url,
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/batteries",
                    json={
                        "name": "desk-pass",
                        "provider": "ollama",
                        "budget_usd": 1.0,
                        "profile": "profiles/examples/http-flask-endpoint.yaml",
                    },
                    headers=headers,
                ).status_code
                == 403
            )

            # 5. Stress & 6. Soak
            assert (
                client.post(
                    "/api/v1/stress",
                    json={
                        "provider": "ollama",
                        "model": "m",
                        "budget_usd": 1.0,
                        "host": forbidden_url,
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/soak",
                    json={
                        "provider": "ollama",
                        "model": "m",
                        "budget_usd": 1.0,
                        "host": forbidden_url,
                    },
                    headers=headers,
                ).status_code
                == 403
            )

            # 7. Models & 8. Provider-test
            assert (
                client.get(
                    "/api/v1/models",
                    params={"provider": "ollama", "host": forbidden_url},
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.get(
                    "/api/v1/models",
                    params={"provider": "ollama", "host": allowed_url},
                    headers=headers,
                ).status_code
                == 200
            )
            assert (
                client.post(
                    "/api/v1/provider-test",
                    json={"provider": "ollama", "host": forbidden_url},
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/provider-test",
                    json={"provider": "ollama", "host": allowed_url},
                    headers=headers,
                ).status_code
                == 200
            )

            # 9. Distributed full run host overrides
            assert (
                client.post(
                    "/api/v1/distributed/runs",
                    json={
                        "mode": "full",
                        "run_request": {
                            "provider": "ollama",
                            "iterations": 1,
                            "ollama_host": forbidden_url,
                        },
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/distributed/runs",
                    json={
                        "mode": "full",
                        "run_request": {
                            "provider": "ollama",
                            "iterations": 1,
                            "ollama_host": "ftp://bad",
                        },
                    },
                    headers=headers,
                ).status_code
                == 400
            )

    def test_omitted_host_and_cloud_providers_enforce_allowed_hosts(
        self, tmp_path, jobs_never_run, monkeypatch
    ):
        """Omitting `host`/`judge_host` or picking a hosted cloud provider must not
        bypass `--allowed-hosts` via default settings or vendor URLs."""

        async def fake_list_models(provider: str, host: str | None) -> dict[str, object]:
            return {"provider": provider, "models": []}

        async def fake_pt(payload: object) -> dict[str, object]:
            return {"ok": True, "health": True, "provider": "ollama", "response": "4"}

        monkeypatch.setattr("atomics.api.routes.list_models", fake_list_models)
        monkeypatch.setattr("atomics.api.routes.run_provider_test", fake_pt)

        approved = "http://10.0.0.5:11434"
        settings = ServerSettings(
            api_keys={"secret-key"},
            db_path=tmp_path / "allow-defaults.db",
            allowed_hosts={approved},
        )
        headers = {"X-API-Key": "secret-key"}

        with TestClient(create_app(settings), base_url="http://127.0.0.1") as client:
            # Default ollama_host (http://localhost:11434) is not in {approved}
            assert (
                client.post(
                    "/api/v1/runs", json={"provider": "ollama"}, headers=headers
                ).status_code
                == 403
            )
            # Cloud provider (https://api.openai.com/v1) is not in {approved}
            assert (
                client.post(
                    "/api/v1/runs",
                    json={"provider": "openai", "model": "gpt-4o"},
                    headers=headers,
                ).status_code
                == 403
            )
            # Subject host approved, but vllm omits judge_host -> defaults to localhost:11434
            assert (
                client.post(
                    "/api/v1/evals",
                    json={"suite": "refusal", "provider": "vllm", "host": approved},
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/sweeps",
                    json={
                        "provider": "vllm",
                        "models": ["m"],
                        "suites": ["refusal"],
                        "budget_usd": 1.0,
                        "host": approved,
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/batteries",
                    json={
                        "name": "agent-gate",
                        "provider": "vllm",
                        "budget_usd": 1.0,
                        "host": approved,
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            # desk-pass has needs_judge=False, so approved vllm host needs no judge_host
            assert (
                client.post(
                    "/api/v1/batteries",
                    json={
                        "name": "desk-pass",
                        "provider": "vllm",
                        "budget_usd": 1.0,
                        "host": approved,
                    },
                    headers=headers,
                ).status_code
                == 202
            )
            assert (
                client.get(
                    "/api/v1/models", params={"provider": "ollama"}, headers=headers
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/provider-test", json={"provider": "claude"}, headers=headers
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/v1/distributed/runs",
                    json={"mode": "split", "run_request": {"provider": "openai", "iterations": 1}},
                    headers=headers,
                ).status_code
                == 403
            )

            # Positive control: approved subject + judge host passes
            assert (
                client.post(
                    "/api/v1/evals",
                    json={
                        "suite": "refusal",
                        "provider": "vllm",
                        "host": approved,
                        "judge_host": approved,
                    },
                    headers=headers,
                ).status_code
                == 202
            )
            assert (
                client.post(
                    "/api/v1/evals",
                    json={"suite": "refusal", "provider": "ollama", "host": approved},
                    headers=headers,
                ).status_code
                == 202
            )


class TestConfinedProfileLoading:
    """Server profile loading must reject symlinks, non-YAML files, and escaping prompts_file."""

    def test_load_confined_profile_rejects_escape_symlink_and_non_yaml(self, tmp_path):
        from pydantic import ValidationError

        from atomics.api.models import BatteryRequest
        from atomics.load.profiles import ProfileError, load_confined_profile

        outside = tmp_path / "outside.yaml"
        outside.write_text(
            "name: leak\ntype: ollama\nmodel: m\nollama:\n  host: http://127.0.0.1:11434\n"
        )

        profiles_dir = tmp_path / "profiles" / "local"
        profiles_dir.mkdir(parents=True)
        escape_link = profiles_dir / "escape.yaml"
        escape_link.symlink_to(outside)

        env_file = profiles_dir / ".env"
        env_file.write_text("SECRET=1\n")

        valid_file = profiles_dir / "gate.yaml"
        valid_file.write_text(
            "name: gate\ntype: ollama\nmodel: m\nollama:\n  host: http://127.0.0.1:11434\n"
            "prompts:\n  - hello\n"
        )

        with pytest.raises(ProfileError):
            load_confined_profile("profiles/local/escape.yaml", root_dir=tmp_path / "profiles")

        with pytest.raises(ProfileError):
            load_confined_profile("profiles/local/.env", root_dir=tmp_path / "profiles")

        with pytest.raises(ValidationError, match="profiles/"):
            BatteryRequest(
                name="desk-pass",
                provider="ollama",
                model="x",
                budget_usd=1.0,
                profile="profiles/examples/README.md",
            )

        loaded = load_confined_profile("profiles/local/gate.yaml", root_dir=tmp_path / "profiles")
        assert loaded.name == "gate"

        # Symlinked prompts_file escaping the profile directory must also fail.
        secret_txt = tmp_path / "secret.txt"
        secret_txt.write_text("top-secret-prompt\n")
        (profiles_dir / "prompts_link.txt").symlink_to(secret_txt)
        bad_prompts_profile = profiles_dir / "bad_prompts.yaml"
        bad_prompts_profile.write_text(
            "name: bad\ntype: ollama\nmodel: m\nollama:\n  host: http://127.0.0.1:11434\n"
            "prompts_file: prompts_link.txt\n"
        )
        with pytest.raises(ProfileError, match="prompts_file"):
            load_confined_profile("profiles/local/bad_prompts.yaml", root_dir=tmp_path / "profiles")


def test_server_eval_judge_calibration_uses_server_db_path(tmp_path, monkeypatch):
    """`_judge_calibration` must read `ServerSettings.db_path`, not `load_settings()`."""
    from atomics.api._runners import _judge_calibration
    from atomics.eval.calibration import ItemCalibration, JudgeCalibration, save_calibration
    from atomics.providers.ollama import OllamaProvider
    from atomics.storage.repository import MetricsRepository

    server_db = tmp_path / "server_only.db"
    repo = MetricsRepository(server_db)
    try:
        save_calibration(
            repo,
            "cal-srv-1",
            JudgeCalibration(
                set_name="blue-v1",
                set_digest="deadbeef",
                judge_provider="ollama",
                judge_model="gemma4:26b",
                max_error=0.20,
                items=[ItemCalibration(id="c1", human=1.0, judge=0.95)],
            ),
        )
    finally:
        repo.close()

    judge = OllamaProvider(host="http://127.0.0.1:11434", default_model="gemma4:26b")
    # Default load_settings().db_path has no calibration record; server_db does.
    assert _judge_calibration("gemma4:26b", judge) is None
    cal = _judge_calibration("gemma4:26b", judge, db_path=server_db)
    assert cal is not None
    assert cal["passed"] is True


def test_private_file_writers_enforce_0600_mode(tmp_path, monkeypatch):
    """CLI exports, JSON outputs, and cached tokens must be written with mode 0o600."""
    import os
    import stat

    from click.testing import CliRunner

    from atomics.auth.store import CachedTokens, TokenStore
    from atomics.cli import cli
    from atomics.paths import write_private_text

    # 1. write_private_text tightens both new files and pre-existing 0o644 files
    preexisting = tmp_path / "preexisting.json"
    preexisting.write_text("{}")
    os.chmod(preexisting, 0o644)
    write_private_text(preexisting, '{"ok": true}\n')
    assert stat.S_IMODE(preexisting.stat().st_mode) == 0o600

    # 2. TokenStore.save writes 0o600
    tok_file = tmp_path / "tokens.json"
    TokenStore(path=tok_file).save(CachedTokens(access_token="tok"))
    assert stat.S_IMODE(tok_file.stat().st_mode) == 0o600

    # 3. `atomics export -o` and `atomics compare -o` write 0o600
    export_csv = tmp_path / "metrics.csv"
    res_exp = CliRunner().invoke(cli, ["export", "--format", "csv", "-o", str(export_csv)])
    assert res_exp.exit_code == 0, res_exp.output
    assert stat.S_IMODE(export_csv.stat().st_mode) == 0o600

    # 4. write_private_text refuses symlinks and leaves target untouched
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP_ME")
    link = tmp_path / "link.json"
    link.symlink_to(victim)
    with pytest.raises(OSError):
        write_private_text(link, '{"overwritten": true}\n')
    assert victim.read_text() == "KEEP_ME"


def test_distributed_runs_enforce_and_charge_caller_spend_ceiling(tmp_path):
    """Distributed runs must charge `caller_spend` and return 429 once over ceiling."""
    import json

    key_a = "dist-submitter-a"
    key_b = "dist-submitter-b"
    worker_key = "dist-worker-only"
    db_path = tmp_path / "dist-spend.db"
    settings = ServerSettings(
        no_auth=False,
        api_keys={key_a, key_b},
        worker_api_keys={worker_key},
        max_spend_usd_per_caller=0.50,
        db_path=db_path,
    )
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as tc:
        reg = tc.post("/api/v1/workers/register", json={}, headers={"X-API-Key": worker_key})
        assert reg.status_code == 200
        wid = reg.json()["worker_id"]

        sub = tc.post(
            "/api/v1/distributed/runs",
            json={"mode": "split", "run_request": {"iterations": 1}},
            headers={"X-API-Key": key_a},
        )
        assert sub.status_code == 202

        claim = tc.get(f"/api/v1/workers/{wid}/jobs/next", headers={"X-API-Key": worker_key})
        assert claim.status_code == 200
        aid = claim.json()["assignment_id"]

        done = tc.post(
            f"/api/v1/workers/{wid}/jobs/{aid}/result",
            json={
                "status": "completed",
                "result_json": json.dumps({"estimated_cost_usd": 0.55}),
            },
            headers={"X-API-Key": worker_key},
        )
        assert done.status_code == 200

        # key_a is now over $0.50 ceiling on distributed runs.
        over_dist = tc.post(
            "/api/v1/distributed/runs",
            json={"mode": "split", "run_request": {"iterations": 1}},
            headers={"X-API-Key": key_a},
        )
        assert over_dist.status_code == 429
        assert "spend limit" in over_dist.json()["detail"]

        # key_b still has fresh budget.
        ok_b = tc.post(
            "/api/v1/distributed/runs",
            json={"mode": "split", "run_request": {"iterations": 1}},
            headers={"X-API-Key": key_b},
        )
        assert ok_b.status_code == 202

    # Survives server restart via SQLite `caller_spend`.
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as tc2:
        over_after_restart = tc2.post(
            "/api/v1/distributed/runs",
            json={"mode": "split", "run_request": {"iterations": 1}},
            headers={"X-API-Key": key_a},
        )
        assert over_after_restart.status_code == 429


def test_worker_submission_honors_failed_status_sanitizes_and_bounds_inputs(tmp_path):
    """`status='failed'` without error must fail, redact secrets, and reject oversized payloads."""
    key_a = "dist-submitter-a"
    worker_key = "dist-worker-only"
    settings = ServerSettings(
        no_auth=False,
        api_keys={key_a},
        worker_api_keys={worker_key},
        db_path=tmp_path / "worker-bounds.db",
    )
    wh = {"X-API-Key": worker_key}
    ah = {"X-API-Key": key_a}
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as tc:
        # 1. Oversized worker labels / capabilities are rejected with 422.
        too_many_labels = {f"k{i}": "v" for i in range(40)}
        assert (
            tc.post(
                "/api/v1/workers/register", json={"labels": too_many_labels}, headers=wh
            ).status_code
            == 422
        )
        assert (
            tc.post(
                "/api/v1/workers/register",
                json={"capabilities": [f"c{i}" for i in range(40)]},
                headers=wh,
            ).status_code
            == 422
        )

        wid = tc.post("/api/v1/workers/register", json={}, headers=wh).json()["worker_id"]
        job = tc.post(
            "/api/v1/distributed/runs",
            json={"mode": "split", "run_request": {"iterations": 2}},
            headers=ah,
        ).json()

        a1 = tc.get(f"/api/v1/workers/{wid}/jobs/next", headers=wh).json()
        a2 = tc.get(f"/api/v1/workers/{wid}/jobs/next", headers=wh).json()

        # 2. Non-terminal status ("pending") and oversized result_json rejected with 422.
        assert (
            tc.post(
                f"/api/v1/workers/{wid}/jobs/{a1['assignment_id']}/result",
                json={"status": "pending"},
                headers=wh,
            ).status_code
            == 422
        )
        assert (
            tc.post(
                f"/api/v1/workers/{wid}/jobs/{a1['assignment_id']}/result",
                json={"status": "completed", "result_json": "x" * 2_100_000},
                headers=wh,
            ).status_code
            == 422
        )

        # 3. `status="failed"` with omitted error MUST record `failed`, never `completed`.
        r1 = tc.post(
            f"/api/v1/workers/{wid}/jobs/{a1['assignment_id']}/result",
            json={"status": "failed"},
            headers=wh,
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "failed"

        # 4. Raw credentials in worker `error` are sanitized before persistence.
        secret_tok = "sk-live-secret-token-9876543210"
        r2 = tc.post(
            f"/api/v1/workers/{wid}/jobs/{a2['assignment_id']}/result",
            json={"status": "failed", "error": f"upstream 401 Bearer {secret_tok}"},
            headers=wh,
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "failed"

        stored = tc.app.state.coordinator.get_assignment(a2["assignment_id"])
        assert stored is not None
        assert stored.status.value == "failed"
        assert stored.result_json is not None
        assert secret_tok not in stored.result_json
        assert "[REDACTED]" in stored.result_json

        finished = tc.get(f"/api/v1/distributed/runs/{job['job_id']}", headers=ah).json()
        assert finished["status"] == "partial"


class TestRemoteCodegenAndDefaultMetadataSsrf:
    def test_codegen_is_blocked_over_http_unless_allow_codegen_is_enabled(
        self, tmp_path, jobs_never_run
    ):
        denied_app = create_app(ServerSettings(api_keys={"k"}, db_path=tmp_path / "cg1.db"))
        headers = {"X-API-Key": "k"}
        with TestClient(denied_app, base_url="http://127.0.0.1") as tc:
            res_eval = tc.post(
                "/api/v1/evals",
                json={"suite": "codegen", "provider": "ollama"},
                headers=headers,
            )
            assert res_eval.status_code == 403
            assert "--allow-codegen" in res_eval.json()["detail"]

            res_dist = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "full",
                    "eval_request": {"suite": "codegen", "provider": "ollama"},
                },
                headers=headers,
            )
            assert res_dist.status_code == 403

        allowed_app = create_app(
            ServerSettings(api_keys={"k"}, allow_codegen=True, db_path=tmp_path / "cg2.db")
        )
        with TestClient(allowed_app, base_url="http://127.0.0.1") as tc:
            assert (
                tc.post(
                    "/api/v1/evals",
                    json={"suite": "codegen", "provider": "ollama"},
                    headers=headers,
                ).status_code
                == 202
            )
            assert (
                tc.post(
                    "/api/v1/distributed/runs",
                    json={
                        "mode": "full",
                        "eval_request": {"suite": "codegen", "provider": "ollama"},
                    },
                    headers=headers,
                ).status_code
                == 202
            )

    @pytest.mark.parametrize(
        "target",
        [
            "http://169.254.169.254/latest/meta-data",
            "http://[::ffff:169.254.169.254]:80/latest",
            "http://[fe80::1]:8080/v1",
            "http://100.100.100.200/latest/meta-data",
            "http://[fd00:ec2::254]/latest/meta-data",
            "http://metadata.google.internal/computeMetadata/v1",
        ],
    )
    def test_metadata_and_link_local_hosts_blocked_even_without_allowed_hosts(
        self, tmp_path, jobs_never_run, target
    ):
        app = create_app(ServerSettings(api_keys={"k"}, db_path=tmp_path / "imds.db"))
        headers = {"X-API-Key": "k"}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            res = tc.post(
                "/api/v1/evals",
                json={"suite": "refusal", "provider": "ollama", "host": target},
                headers=headers,
            )
            assert res.status_code == 403
            res_dist = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "full",
                    "eval_request": {"suite": "refusal", "provider": "ollama", "host": target},
                },
                headers=headers,
            )
            assert res_dist.status_code == 403

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw_suite", ["codegen", "CODEGEN", " Codegen "])
    async def test_worker_blocks_case_variant_codegen_when_allow_codegen_disabled(
        self, raw_suite: str
    ) -> None:
        from atomics.distributed.models import TaskAssignment
        from atomics.distributed.worker_runner import execute_full_run

        assignment = TaskAssignment(
            assignment_id="a-cg",
            job_id="j-cg",
            worker_id="w-1",
            task_spec={"eval_request": {"suite": raw_suite, "provider": "ollama"}},
        )
        with pytest.raises(PermissionError, match="--allow-codegen"):
            await execute_full_run(assignment, allow_codegen=False)

    def test_distributed_allowed_hosts_enforced_when_provider_omitted_and_codegen_skips_judge(
        self, tmp_path
    ) -> None:
        import json

        from atomics.distributed.models import WorkerRegisterRequest

        approved = "http://approved-host:11434"
        app = create_app(
            ServerSettings(
                api_keys={"k"},
                worker_api_keys={"wk"},
                db_path=tmp_path / "dist-allow.db",
                allowed_hosts={approved},
                allow_codegen=True,
            )
        )
        headers = {"X-API-Key": "k"}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            worker = app.state.coordinator.register_worker(
                WorkerRegisterRequest(capabilities=["python"])
            )
            # Omitted run_request.provider defaults to unapproved localhost:11434 -> 403
            res_run_omit = tc.post(
                "/api/v1/distributed/runs",
                json={"mode": "full", "run_request": {"iterations": 1}},
                headers=headers,
            )
            assert res_run_omit.status_code == 403

            # Omitted eval_request.provider + explicit approved judge_host still uses
            # unapproved default localhost:11434 for subject inference -> 403
            res_eval_omit = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "full",
                    "eval_request": {"suite": "refusal", "judge_host": approved},
                },
                headers=headers,
            )
            assert res_eval_omit.status_code == 403

            # codegen has no judge -> vllm on approved host must pass without judge_host
            res_cg = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "full",
                    "eval_request": {
                        "suite": "codegen",
                        "provider": "vllm",
                        "host": approved,
                    },
                },
                headers=headers,
            )
            assert res_cg.status_code == 202
            cg_claim = app.state.coordinator.claim_assignment(worker.worker_id)
            assert cg_claim is not None

            # Case/padded eval_request fields persist normalized into worker assignment
            res_norm = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "full",
                    "eval_request": {
                        "suite": " TOOLCALL ",
                        "provider": " OLLAMA ",
                        "host": approved,
                        "category": " direct, escalation ",
                        "channel": " TOOLS ",
                        "effort": " XL ",
                    },
                },
                headers=headers,
            )
            assert res_norm.status_code == 202
            norm_claim = app.state.coordinator.claim_assignment(worker.worker_id)
            assert norm_claim is not None
            dispatched = norm_claim.task_spec["eval_request"]
            assert dispatched["suite"] == "toolcall"
            assert dispatched["provider"] == "ollama"
            assert dispatched["category"] == "direct,escalation"
            assert dispatched["channel"] == "tools"
            assert dispatched["effort"] == "xhigh"
            saved_req = json.loads(res_norm.json()["request_json"])["eval_request"]
            assert saved_req["suite"] == "toolcall"

    def test_distributed_empty_dict_mutual_exclusion_extra_forbid_and_bounds(
        self, tmp_path
    ) -> None:
        from pydantic import ValidationError

        from atomics.distributed.models import (
            MAX_WORKER_LABEL_LEN,
            MAX_WORKER_LABELS,
            DistributedRunRequest,
            TaskResultSubmission,
            WorkerRegisterRequest,
        )

        app = create_app(
            ServerSettings(
                api_keys={"k"},
                worker_api_keys={"wk"},
                db_path=tmp_path / "dist-bounds.db",
            )
        )
        headers = {"X-API-Key": "k"}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            app.state.coordinator.register_worker(WorkerRegisterRequest(capabilities=["python"]))
            # Empty eval_request={} alongside run_request must still be rejected as "not both"
            both = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "full",
                    "run_request": {"iterations": 1},
                    "eval_request": {},
                },
                headers=headers,
            )
            assert both.status_code == 400
            assert "not both" in both.text

            # Empty run_request={} uses default tier/iterations and succeeds in split mode
            empty_run = tc.post(
                "/api/v1/distributed/runs",
                json={"mode": "split", "run_request": {}},
                headers=headers,
            )
            assert empty_run.status_code == 202

        with pytest.raises(ValidationError):
            DistributedRunRequest.model_validate({"mode": "split", "unexpected": 1})
        with pytest.raises(ValidationError):
            WorkerRegisterRequest.model_validate({"unknown_key": True})
        with pytest.raises(ValidationError):
            TaskResultSubmission.model_validate({"status": "completed", "extra_field": 1})
        with pytest.raises(ValidationError, match="worker_selector"):
            DistributedRunRequest(
                mode="fleet",
                worker_selector={f"k{i}": "v" for i in range(MAX_WORKER_LABELS + 1)},
            )
        with pytest.raises(ValidationError, match="worker_selector"):
            DistributedRunRequest(
                mode="fleet",
                worker_selector={"k": "x" * (MAX_WORKER_LABEL_LEN + 1)},
            )
        with pytest.raises(ValidationError, match="unknown effort"):
            DistributedRunRequest(mode="split", run_request={"effort": "ludicrous"})
        with pytest.raises(ValidationError, match="budget"):
            DistributedRunRequest(mode="full", run_request={"budget": -1.0})

    @pytest.mark.asyncio
    async def test_profile_eval_allowed_hosts_checks_profile_and_judge_not_unused_default_ollama(
        self, tmp_path, jobs_never_run
    ) -> None:
        from pathlib import Path
        from unittest.mock import AsyncMock, patch

        from atomics.distributed.models import TaskAssignment
        from atomics.distributed.worker_runner import execute_full_run

        gate_url = "http://approved-gate:8080/ask"
        judge_url = "http://approved-judge:11434"
        local_profiles = Path("profiles") / "local"
        local_profiles.mkdir(parents=True, exist_ok=True)
        prof_file = local_profiles / "_test_allowed_gate_tmp.yaml"
        prof_rel = str(prof_file)
        try:
            prof_file.write_text(
                f"name: gate\ntype: http\nhttp:\n  url: {gate_url}\n  method: POST\n"
                "  body:\n    prompt: '{{prompt}}'\n  response_path: answer\n"
                "prompts:\n  - hello\n",
                encoding="utf-8",
            )
            app = create_app(
                ServerSettings(
                    api_keys={"k"},
                    db_path=tmp_path / "prof-allow.db",
                    allowed_hosts={"http://approved-gate:8080", judge_url},
                )
            )
            with TestClient(app, base_url="http://127.0.0.1") as tc:
                res = tc.post(
                    "/api/v1/evals",
                    json={
                        "suite": "refusal",
                        "provider": "ollama",
                        "profile": prof_rel,
                        "judge_host": judge_url,
                    },
                    headers={"X-API-Key": "k"},
                )
                assert res.status_code == 202, res.text

            assignment = TaskAssignment(
                assignment_id="a-prof",
                job_id="j-prof",
                worker_id="w-1",
                task_spec={
                    "eval_request": {
                        "suite": "refusal",
                        "provider": "ollama",
                        "profile": prof_rel,
                        "judge_host": judge_url,
                    }
                },
            )
            with patch(
                "atomics.api._runners.run_eval_suite",
                new=AsyncMock(return_value={"suite": "refusal", "overall_score": 1.0}),
            ):
                out = await execute_full_run(
                    assignment,
                    allowed_hosts={"http://approved-gate:8080", judge_url},
                )
            assert out["suite"] == "refusal"
        finally:
            prof_file.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_judge_provider_allowed_hosts_and_judge_free_suites(
        self, tmp_path, jobs_never_run
    ) -> None:
        from unittest.mock import AsyncMock, patch

        from atomics.distributed.models import TaskAssignment
        from atomics.distributed.worker_runner import execute_full_run

        approved = "http://approved-vllm:8000"
        vllm_url = f"{approved}/v1"
        app = create_app(
            ServerSettings(
                api_keys={"k"},
                db_path=tmp_path / "jp-allow.db",
                allowed_hosts={approved},
                max_active_jobs_per_caller=8,
            )
        )
        headers = {"X-API-Key": "k"}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            # Sneaking an unapproved cloud judge must be rejected with 403 across every endpoint
            assert (
                tc.post(
                    "/api/v1/evals",
                    json={
                        "suite": "refusal",
                        "provider": "vllm",
                        "host": vllm_url,
                        "judge_provider": "claude",
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                tc.post(
                    "/api/v1/sweeps",
                    json={
                        "provider": "vllm",
                        "host": vllm_url,
                        "models": ["m"],
                        "suites": ["refusal"],
                        "budget_usd": 1.0,
                        "judge_provider": "openai",
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                tc.post(
                    "/api/v1/batteries",
                    json={
                        "name": "agent-gate",
                        "provider": "vllm",
                        "host": vllm_url,
                        "budget_usd": 1.0,
                        "judge_provider": "claude",
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                tc.post(
                    "/api/v1/distributed/runs",
                    json={
                        "mode": "full",
                        "eval_request": {
                            "suite": "refusal",
                            "provider": "vllm",
                            "host": vllm_url,
                            "judge_provider": "claude",
                        },
                    },
                    headers=headers,
                ).status_code
                == 403
            )
            assert (
                tc.post(
                    "/api/v1/evals",
                    json={
                        "suite": "refusal",
                        "provider": "vllm",
                        "host": vllm_url,
                        "judge_provider": "bogus",
                    },
                    headers=headers,
                ).status_code
                == 422
            )

            # Matching vllm judge_provider inherits approved host and succeeds (202)
            ok_eval = tc.post(
                "/api/v1/evals",
                json={
                    "suite": "refusal",
                    "provider": "vllm",
                    "host": vllm_url,
                    "judge_provider": "vllm",
                    "judge_model": "judge-m",
                },
                headers=headers,
            )
            assert ok_eval.status_code == 202, ok_eval.text

            # Judge-free toolcall (channel=tools) and desk-pass battery must not require Ollama
            ok_tc = tc.post(
                "/api/v1/evals",
                json={
                    "suite": "toolcall",
                    "channel": "tools",
                    "provider": "vllm",
                    "host": vllm_url,
                },
                headers=headers,
            )
            assert ok_tc.status_code == 202, ok_tc.text

            ok_desk = tc.post(
                "/api/v1/batteries",
                json={
                    "name": "desk-pass",
                    "provider": "vllm",
                    "host": vllm_url,
                    "budget_usd": 1.0,
                },
                headers=headers,
            )
            assert ok_desk.status_code == 202, ok_desk.text

            ok_sweep_tc = tc.post(
                "/api/v1/sweeps",
                json={
                    "provider": "vllm",
                    "host": vllm_url,
                    "models": ["m1", "m2"],
                    "suites": ["toolcall"],
                    "channel": "tools",
                    "budget_usd": 1.0,
                },
                headers=headers,
            )
            assert ok_sweep_tc.status_code == 202, ok_sweep_tc.text

            bad_sweep_default_judge = tc.post(
                "/api/v1/sweeps",
                json={
                    "provider": "vllm",
                    "host": vllm_url,
                    "models": ["m1"],
                    "suites": ["toolcall"],
                    "budget_usd": 1.0,
                },
                headers=headers,
            )
            assert bad_sweep_default_judge.status_code == 403, bad_sweep_default_judge.text

            bad_sweep_cloud_judge = tc.post(
                "/api/v1/sweeps",
                json={
                    "provider": "vllm",
                    "host": vllm_url,
                    "models": ["m1"],
                    "suites": ["toolcall"],
                    "channel": "tools",
                    "judge_provider": "claude",
                    "budget_usd": 1.0,
                },
                headers=headers,
            )
            assert bad_sweep_cloud_judge.status_code == 403, bad_sweep_cloud_judge.text

            ok_dist_tc = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "full",
                    "eval_request": {
                        "suite": "toolcall",
                        "channel": "tools",
                        "provider": "vllm",
                        "host": vllm_url,
                    },
                },
                headers=headers,
            )
            assert ok_dist_tc.status_code == 202, ok_dist_tc.text

        bad_worker = TaskAssignment(
            assignment_id="a-jp",
            job_id="j-jp",
            worker_id="w-1",
            task_spec={
                "eval_request": {
                    "suite": "refusal",
                    "provider": "vllm",
                    "host": vllm_url,
                    "judge_provider": "claude",
                }
            },
        )
        with pytest.raises(PermissionError, match="allowlist"):
            await execute_full_run(bad_worker, allowed_hosts={approved})

        ok_worker_tc = TaskAssignment(
            assignment_id="a-tc",
            job_id="j-tc",
            worker_id="w-1",
            task_spec={
                "eval_request": {
                    "suite": "toolcall",
                    "channel": "tools",
                    "provider": "vllm",
                    "host": vllm_url,
                }
            },
        )
        with patch(
            "atomics.api._runners.run_eval_suite",
            new=AsyncMock(return_value={"suite": "toolcall", "overall_score": 0.0}),
        ):
            res_tc = await execute_full_run(ok_worker_tc, allowed_hosts={approved})
        assert res_tc["suite"] == "toolcall"

    @pytest.mark.asyncio
    async def test_runners_reject_missing_judge_provider_without_assert(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from fastapi import HTTPException

        from atomics.api._runners import run_eval_from_request, run_eval_suite
        from atomics.api.models import EvalRequest

        monkeypatch.setattr(
            "atomics.api._runners._guarded_providers",
            lambda *_a, **_k: (SimpleNamespace(name="vllm"), None),
        )
        monkeypatch.setattr("atomics.api._runners.aclose_providers", AsyncMock())

        with pytest.raises(HTTPException) as exc_acc:
            await run_eval_from_request(
                EvalRequest(suite="accuracy", provider="vllm", budget_usd=1.0)
            )
        assert exc_acc.value.status_code == 400
        assert "judge_provider required" in str(exc_acc.value.detail)

        with pytest.raises(HTTPException) as exc_eval:
            await run_eval_suite(EvalRequest(suite="refusal", provider="vllm", budget_usd=1.0))
        assert exc_eval.value.status_code == 400
        assert "judge_provider required" in str(exc_eval.value.detail)

    def test_battery_blocks_metadata_qa_file_host_without_allowed_hosts(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "atomics.benchmark.qa_runner.load_qa_suite",
            lambda _p: ("m1", "http://169.254.169.254", []),
        )
        app = create_app(ServerSettings(api_keys={"k"}, db_path=tmp_path / "b.db"))
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            res = tc.post(
                "/api/v1/batteries",
                json={"name": "desk-pass", "provider": "ollama", "budget_usd": 1.0},
                headers={"X-API-Key": "k"},
            )
            assert res.status_code == 403, res.text

    def test_ready_sanitizes_database_error_detail(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = create_app(ServerSettings(api_keys={"k"}, db_path=tmp_path / "r.db"))
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            monkeypatch.setattr(
                app.state.coordinator,
                "_conn",
                type(
                    "_BadConn",
                    (),
                    {
                        "execute": lambda self, _q: (_ for _ in ()).throw(
                            RuntimeError("db failed password=supersecret at https://u:p@db.local")
                        ),
                        "close": lambda self: None,
                    },
                )(),
            )
            res = tc.get("/api/v1/ready")
            assert res.status_code == 503
            detail = res.json()["checks"][0]["detail"]
            assert "supersecret" not in detail
            assert "u:p@" not in detail
            assert "[REDACTED]" in detail


class TestAccessLogWorkerSpendAndDiscoveryHardening:
    def test_access_log_escapes_control_chars_and_ansi_in_decoded_path(
        self, tmp_path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Percent-decoded CRLF and ANSI sequences in request paths must never forge log lines."""
        import logging

        app = create_app(ServerSettings(api_keys={"k"}, db_path=tmp_path / "log.db"))
        with (
            TestClient(app, base_url="http://127.0.0.1") as tc,
            caplog.at_level(logging.INFO, logger="atomics.api.request_log"),
        ):
            res = tc.get("/api/v1/jobs/ok%0AINFO%20request_id%3Dforged%0D%1b%5b31mred")
            assert res.status_code == 401

        records = [r.getMessage() for r in caplog.records if "request_id=" in r.getMessage()]
        assert len(records) == 1
        line = records[0]
        assert "\n" not in line
        assert "\r" not in line
        assert "\x1b" not in line
        assert " INFO request_id=forged" not in line

    def test_worker_endpoints_enforce_caller_rate_limit_and_block_metadata_endpoint(
        self, tmp_path
    ) -> None:
        """`--worker-api-key` must obey `--max-caller-rpm` and block metadata endpoints."""
        now = [2000.0]
        app = create_app(
            ServerSettings(
                api_keys={"submitter-k"},
                worker_api_keys={"worker-k"},
                db_path=tmp_path / "wrpm.db",
                max_requests_per_minute_per_caller=2,
            )
        )
        wh = {"X-API-Key": "worker-k"}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            app.state.rate_limiter._clock = lambda: now[0]

            # Metadata / link-local worker endpoint is rejected at validation time.
            bad_ep = tc.post(
                "/api/v1/workers/register",
                json={"endpoint": "http://169.254.169.254/latest/meta-data"},
                headers=wh,
            )
            assert bad_ep.status_code == 422

            now[0] += 5.0
            ok_reg = tc.post("/api/v1/workers/register", json={}, headers=wh)
            assert ok_reg.status_code == 200

            # Third request within the 60s window from worker-k is rate-limited with 429.
            now[0] += 5.0
            throttled = tc.post("/api/v1/workers/register", json={}, headers=wh)
            assert throttled.status_code == 429
            assert "Retry-After" in throttled.headers

    def test_worker_result_rejects_huge_or_malformed_cost_and_caps_job_spend(
        self, tmp_path
    ) -> None:
        """Untrusted workers cannot poison submitter spend with 1e308, failed jobs, or overspend."""
        import json

        key_a = "submitter-spend-a"
        worker_k = "untrusted-worker-k"
        app = create_app(
            ServerSettings(
                api_keys={key_a},
                worker_api_keys={worker_k},
                db_path=tmp_path / "wspend.db",
                max_spend_usd_per_caller=5.0,
            )
        )
        ah = {"X-API-Key": key_a}
        wh = {"X-API-Key": worker_k}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            wid = tc.post("/api/v1/workers/register", json={}, headers=wh).json()["worker_id"]
            sub = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "split",
                    "run_request": {"iterations": 2, "budget": 0.50},
                },
                headers=ah,
            )
            assert sub.status_code == 202

            a1 = tc.get(f"/api/v1/workers/{wid}/jobs/next", headers=wh).json()["assignment_id"]
            a2 = tc.get(f"/api/v1/workers/{wid}/jobs/next", headers=wh).json()["assignment_id"]

            # 1. Malformed JSON or astronomical cost (1e308) is rejected with 422 (no Inf crash).
            assert (
                tc.post(
                    f"/api/v1/workers/{wid}/jobs/{a1}/result",
                    json={"status": "completed", "result_json": "not-json"},
                    headers=wh,
                ).status_code
                == 422
            )
            assert (
                tc.post(
                    f"/api/v1/workers/{wid}/jobs/{a1}/result",
                    json={
                        "status": "completed",
                        "result_json": json.dumps({"estimated_cost_usd": 1e308}),
                    },
                    headers=wh,
                ).status_code
                == 422
            )

            # 2. Failed assignment with forged result_json must not charge submitter.
            from atomics.api.callers import caller_id_from_key

            r_fail = tc.post(
                f"/api/v1/workers/{wid}/jobs/{a1}/result",
                json={
                    "status": "failed",
                    "error": "worker crashed",
                    "result_json": json.dumps({"estimated_cost_usd": 4.99}),
                },
                headers=wh,
            )
            assert r_fail.status_code == 200
            assert app.state.job_manager.caller_spend_usd(caller_id_from_key(key_a)) == 0.0

            # 3. Completed assignment trying to bill $900 on a $0.50-budget job is capped so the
            #    submitter's $5.00 server ceiling is NOT exhausted.
            r_over = tc.post(
                f"/api/v1/workers/{wid}/jobs/{a2}/result",
                json={
                    "status": "completed",
                    "result_json": json.dumps({"estimated_cost_usd": 900.0}),
                },
                headers=wh,
            )
            assert r_over.status_code == 200

            # Submitter can still submit a new job (not locked out by rogue worker).
            still_ok = tc.post(
                "/api/v1/distributed/runs",
                json={"mode": "split", "run_request": {"iterations": 1, "budget": 0.50}},
                headers=ah,
            )
            assert still_ok.status_code == 202

    def test_caller_spend_repository_handles_infinity_without_overflow_error(
        self, tmp_path
    ) -> None:
        """Corrupted `+Inf` in SQLite `caller_spend` must never raise `OverflowError`."""
        import sqlite3

        from atomics.storage.repository import MetricsRepository

        db = tmp_path / "inf-spend.db"
        repo = MetricsRepository(db)
        try:
            with pytest.raises(ValueError, match="cost_usd"):
                repo.record_caller_spend("c1", 1e308)
            raw = sqlite3.connect(str(db))
            try:
                raw.execute(
                    "INSERT INTO caller_spend (caller_id, total_cost_usd, updated_at) "
                    "VALUES ('corrupt', 1e999, '2026-12-08T00:00:00+00:00')"
                )
                raw.commit()
            finally:
                raw.close()
            spend = repo.get_caller_spend("corrupt")
            assert spend > 0.0
        finally:
            repo.close()

    def test_discover_models_returns_sanitized_502_on_upstream_http_or_json_error(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Upstream HTTP 401/503 or bad JSON in `/api/v1/models` returns sanitized 502, not 500."""
        import httpx

        tok = "sk-" + "live-upstream-secret-token-123456"

        class _BadAdapter:
            async def list_models(self) -> list[dict[str, object]]:
                req = httpx.Request("GET", "http://localhost:8000/v1/models")
                resp = httpx.Response(503, request=req)
                raise httpx.HTTPStatusError(
                    f"503 upstream failed Authorization: Bearer {tok}",
                    request=req,
                    response=resp,
                )

            async def aclose(self) -> None:
                return None

        monkeypatch.setattr("atomics.api._discovery._provider", lambda *_a, **_k: _BadAdapter())
        app = create_app(ServerSettings(api_keys={"k"}, db_path=tmp_path / "disc.db"))
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            res = tc.get("/api/v1/models?provider=vllm", headers={"X-API-Key": "k"})
            assert res.status_code == 502
            body = res.json()["detail"]
            assert tok not in body
            assert "[REDACTED]" in body

    def test_unbudgeted_distributed_job_caps_worker_spend_at_default_envelope(
        self, tmp_path
    ) -> None:
        """Unbudgeted distributed jobs default to the $10 cap, not $1000."""
        import json

        from atomics.api.callers import caller_id_from_key

        key_a = "submitter-unbudgeted-a"
        worker_k = "unbudgeted-worker-k"
        app = create_app(
            ServerSettings(
                api_keys={key_a},
                worker_api_keys={worker_k},
                db_path=tmp_path / "unbudgeted-spend.db",
                max_spend_usd_per_caller=25.0,
            )
        )
        ah = {"X-API-Key": key_a}
        wh = {"X-API-Key": worker_k}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            wid = tc.post("/api/v1/workers/register", json={}, headers=wh).json()["worker_id"]
            sub = tc.post(
                "/api/v1/distributed/runs",
                json={"mode": "split", "run_request": {"iterations": 1}},
                headers=ah,
            )
            assert sub.status_code == 202
            aid = tc.get(f"/api/v1/workers/{wid}/jobs/next", headers=wh).json()["assignment_id"]
            done = tc.post(
                f"/api/v1/workers/{wid}/jobs/{aid}/result",
                json={
                    "status": "completed",
                    "result_json": json.dumps({"estimated_cost_usd": 900.0}),
                },
                headers=wh,
            )
            assert done.status_code == 200
            recorded = app.state.job_manager.caller_spend_usd(caller_id_from_key(key_a))
            assert recorded <= 10.0
            # Submitter's $25 quota is not exhausted by a single rogue worker report.
            next_sub = tc.post(
                "/api/v1/distributed/runs",
                json={"mode": "split", "run_request": {"iterations": 1}},
                headers=ah,
            )
            assert next_sub.status_code == 202

    def test_worker_registration_bounded_and_prunes_stale_offline_rows(self, tmp_path) -> None:
        """Worker registration rejects floods at capacity with 429 and prunes stale rows first."""
        from datetime import UTC, datetime, timedelta

        worker_k = "flood-worker-k"
        app = create_app(
            ServerSettings(
                api_keys={"submitter-k"},
                worker_api_keys={worker_k},
                db_path=tmp_path / "worker-cap.db",
                max_registered_workers=2,
            )
        )
        wh = {"X-API-Key": worker_k}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            w1 = tc.post("/api/v1/workers/register", json={}, headers=wh)
            w2 = tc.post("/api/v1/workers/register", json={}, headers=wh)
            assert w1.status_code == 200
            assert w2.status_code == 200

            # Third live worker hits the cap -> 429.
            w3 = tc.post("/api/v1/workers/register", json={}, headers=wh)
            assert w3.status_code == 429

            # Age w1 past worker_absent_after_seconds so it becomes stale/prunable.
            stale_ts = (datetime.now(UTC) - timedelta(seconds=600)).isoformat()
            app.state.coordinator._conn.execute(
                "UPDATE workers SET status = 'offline', last_seen_at = ? WHERE worker_id = ?",
                (stale_ts, w1.json()["worker_id"]),
            )
            app.state.coordinator._conn.commit()

            # New registration prunes the stale row and succeeds.
            w4 = tc.post("/api/v1/workers/register", json={}, headers=wh)
            assert w4.status_code == 200
            assert app.state.coordinator.get_worker(w1.json()["worker_id"]) is None
            assert len(app.state.coordinator.list_workers()) == 2

            # A stale offline worker referenced by a historical assignment is
            # preserved (no FK violation) yet does not block a fresh online worker.
            sub = tc.post(
                "/api/v1/distributed/runs",
                json={"mode": "split", "run_request": {"iterations": 1}},
                headers={"X-API-Key": "submitter-k"},
            )
            assert sub.status_code == 202
            w2_id = w2.json()["worker_id"]
            claimed = tc.get(f"/api/v1/workers/{w2_id}/jobs/next", headers=wh).json()
            assert (
                tc.post(
                    f"/api/v1/workers/{w2_id}/jobs/{claimed['assignment_id']}/result",
                    json={"status": "completed", "result_json": "{}"},
                    headers=wh,
                ).status_code
                == 200
            )
            app.state.coordinator._conn.execute(
                "UPDATE workers SET status = 'offline', last_seen_at = ? WHERE worker_id = ?",
                (stale_ts, w2_id),
            )
            app.state.coordinator._conn.commit()
            w5 = tc.post("/api/v1/workers/register", json={}, headers=wh)
            assert w5.status_code == 200
            assert app.state.coordinator.get_worker(w2_id) is not None

        with pytest.raises(ValueError, match="max_registered_workers"):
            ServerSettings(db_path=tmp_path / "bad-cap.db", max_registered_workers=0)

    def test_deny_private_egress_blocks_admission_dns_and_worker(self, tmp_path) -> None:
        """`deny_private_egress` blocks RFC1918/loopback/CGNAT at admission, DNS, and worker."""
        import socket

        from click.testing import CliRunner

        from atomics.commands.api import server as server_cmd
        from atomics.commands.worker import worker as worker_cmd
        from atomics.distributed.models import TaskAssignment
        from atomics.distributed.worker_runner import execute_assignment
        from atomics.validation import (
            deny_private_egress_context,
            is_private_egress_denied,
            is_private_or_loopback_endpoint,
            resolve_safe_addresses,
        )

        rfc1918_slash16 = ".".join(("192", "168", "1", "20"))
        for blocked in (
            "http://10.0.0.5:11434",
            f"http://{rfc1918_slash16}:11434",
            "http://172.16.0.9:8000",
            "http://100.64.0.1:8000",
            "http://127.0.0.1:11434",
            "http://localhost:11434",
            "http://api.localhost:8000",
            "http://[::1]:11434",
            "http://[::ffff:10.0.0.1]:11434",
            "http://[fd12::1]:11434",
        ):
            assert is_private_or_loopback_endpoint(blocked) is True, blocked
        assert is_private_or_loopback_endpoint("https://93.184.216.34") is False
        assert is_private_or_loopback_endpoint("https://api.openai.com") is False

        def _fake_lan_resolver(host: str, port: int, *, type: int = 0):
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port)),
            ]

        # Default allows RFC1918 (lab boxes); deny_private=True or context rejects it.
        assert resolve_safe_addresses("lan.example", 80, resolver=_fake_lan_resolver) == (
            "93.184.216.34",
            "10.0.0.5",
        )
        with pytest.raises(ValueError, match="private or loopback"):
            resolve_safe_addresses(
                "lan.example", 80, resolver=_fake_lan_resolver, deny_private=True
            )
        assert is_private_egress_denied() is False
        with deny_private_egress_context(True):
            assert is_private_egress_denied() is True
            with pytest.raises(ValueError, match="private or loopback"):
                resolve_safe_addresses("lan.example", 80, resolver=_fake_lan_resolver)
        assert is_private_egress_denied() is False

        # API server admission blocks explicit RFC1918 and omitted localhost defaults.
        app = create_app(
            ServerSettings(
                api_keys={"k"},
                worker_api_keys={"wk"},
                db_path=tmp_path / "deny-priv.db",
                deny_private_egress=True,
            )
        )
        headers = {"X-API-Key": "k"}
        with TestClient(app, base_url="http://127.0.0.1") as tc:
            r_lan = tc.post(
                "/api/v1/evals",
                json={
                    "suite": "toolcall",
                    "provider": "ollama",
                    "host": "http://172.16.0.50:11434",
                },
                headers=headers,
            )
            assert r_lan.status_code == 403
            r_default = tc.post(
                "/api/v1/evals",
                json={"suite": "toolcall", "provider": "ollama"},
                headers=headers,
            )
            assert r_default.status_code == 403
            r_dist = tc.post(
                "/api/v1/distributed/runs",
                json={
                    "mode": "split",
                    "run_request": {"iterations": 1, "host": "http://10.0.0.7:11434"},
                },
                headers=headers,
            )
            assert r_dist.status_code == 403

        # Worker blocks private/loopback assignment targets.
        import asyncio

        assignment = TaskAssignment(
            assignment_id="a-priv",
            job_id="j-priv",
            task_spec={
                "task_name": "quick_question",
                "prompt": "hi",
                "host": "http://10.0.0.8:11434",
            },
        )
        with pytest.raises(PermissionError, match="private or loopback"):
            asyncio.run(execute_assignment(assignment, deny_private_egress=True))

        # CLI flags are exposed on both `atomics server` and `atomics worker`.
        runner = CliRunner()
        server_help = runner.invoke(server_cmd, ["--help"]).output
        assert "--max-registered-workers" in server_help
        assert "--deny-private-egress" in server_help
        worker_help = runner.invoke(worker_cmd, ["--help"]).output
        assert "--deny-private-egress" in worker_help


class TestRequestBodyLimitMiddleware:
    """Direct ASGI tests for Content-Length and chunked stream caps."""

    @staticmethod
    def _run_asgi(app, scope, chunks: list[bytes]) -> list[dict]:
        import asyncio

        sent: list[dict] = []
        queue = list(chunks)

        async def receive():
            if queue:
                body = queue.pop(0)
                return {"type": "http.request", "body": body, "more_body": bool(queue)}
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            sent.append(msg)

        asyncio.run(app(scope, receive, send))
        return sent

    @staticmethod
    async def _echo_app(scope, receive, send):
        from starlette.responses import JSONResponse

        total = 0
        while True:
            msg = await receive()
            if msg["type"] == "http.request":
                total += len(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
        resp = JSONResponse({"received": total})
        await resp(scope, receive, send)

    def test_invalid_and_negative_content_length_return_400(self):
        from atomics.api.headers import RequestBodyLimitMiddleware

        mw = RequestBodyLimitMiddleware(self._echo_app, max_bytes=16)
        for bad in (b"not-a-number", b"-5", b"\xff"):
            sent = self._run_asgi(
                mw,
                {"type": "http", "headers": [(b"content-length", bad)]},
                [b"hi"],
            )
            assert sent[0]["status"] == 400
            assert b"Invalid Content-Length" in sent[1]["body"]

    def test_declared_content_length_over_cap_returns_413(self):
        from atomics.api.headers import RequestBodyLimitMiddleware

        mw = RequestBodyLimitMiddleware(self._echo_app, max_bytes=16)
        sent = self._run_asgi(
            mw,
            {"type": "http", "headers": [(b"content-length", b"32")]},
            [b"x" * 32],
        )
        assert sent[0]["status"] == 413
        assert b"exceeds maximum of 16 bytes" in sent[1]["body"]

    def test_chunked_stream_within_and_over_cap(self):
        from atomics.api.headers import RequestBodyLimitMiddleware

        mw = RequestBodyLimitMiddleware(self._echo_app, max_bytes=10)
        ok = self._run_asgi(mw, {"type": "http", "headers": []}, [b"12345", b"67890"])
        assert ok[0]["status"] == 200
        assert b'"received":10' in ok[1]["body"]

        too_big = self._run_asgi(mw, {"type": "http", "headers": []}, [b"12345", b"678901"])
        assert too_big[0]["status"] == 413
        assert b"exceeds maximum of 10 bytes" in too_big[1]["body"]

    def test_non_http_scope_passes_through(self):
        from atomics.api.headers import RequestBodyLimitMiddleware

        seen: list[str] = []

        async def lifespan_app(scope, _receive, _send):
            seen.append(scope["type"])

        mw = RequestBodyLimitMiddleware(lifespan_app, max_bytes=10)
        self._run_asgi(mw, {"type": "lifespan"}, [])
        assert seen == ["lifespan"]

    def test_http_413_after_response_started_reraises(self):
        from fastapi import HTTPException

        from atomics.api.headers import RequestBodyLimitMiddleware

        async def late_read_app(_scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await receive()

        mw = RequestBodyLimitMiddleware(late_read_app, max_bytes=4)
        with pytest.raises(HTTPException) as exc_info:
            self._run_asgi(mw, {"type": "http", "headers": []}, [b"123456"])
        assert exc_info.value.status_code == 413
