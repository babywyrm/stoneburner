import hashlib
from pathlib import Path

from atomics.archreview.models import TierConfig
from atomics.archreview.pack import build_pack, estimate_tokens


def _mkrepo(tmp_path: Path) -> Path:
    (tmp_path / "routes").mkdir(parents=True, exist_ok=True)
    (tmp_path / "routes" / "login.ts").write_text("// auth route\nlogin();\n")
    (tmp_path / "routes" / "search.ts").write_text("// search\nquery(req.q);\n")
    (tmp_path / "package.json").write_text('{"name":"demo"}\n')
    (tmp_path / "README.md").write_text("# demo\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "junk.js").write_text("x\n")
    return tmp_path


def test_pack_is_deterministic(tmp_path):
    repo = _mkrepo(tmp_path)
    cfg = TierConfig(budget_tokens=4000, exclude=("node_modules/**",))
    a = build_pack(repo, cfg)
    b = build_pack(repo, cfg)
    assert a.text == b.text
    assert a.content_hash == b.content_hash
    assert a.content_hash == hashlib.sha256(a.text.encode()).hexdigest()


def test_pack_excludes_globs(tmp_path):
    repo = _mkrepo(tmp_path)
    cfg = TierConfig(budget_tokens=4000, exclude=("node_modules/**",))
    pack = build_pack(repo, cfg)
    assert "node_modules" not in pack.text
    assert "login.ts" in pack.text


def test_pack_respects_token_budget(tmp_path):
    repo = _mkrepo(tmp_path)
    cfg = TierConfig(budget_tokens=5, exclude=("node_modules/**",))  # tiny
    pack = build_pack(repo, cfg)
    assert estimate_tokens(pack.text) <= 5 + 50  # budget + tree/marker headroom
    assert "TRUNCATED" in pack.text


def test_priority_files_come_first(tmp_path):
    repo = _mkrepo(tmp_path)
    cfg = TierConfig(
        budget_tokens=4000, priority=("routes/login.ts",), exclude=("node_modules/**",)
    )
    pack = build_pack(repo, cfg)
    assert pack.text.index("login.ts") < pack.text.index("search.ts")


def test_pack_rejects_symlinks_outside_repo_and_default_excludes_dotenv(tmp_path):
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("TOP_SECRET_OUTSIDE_VALUE\n")
    repo = _mkrepo(tmp_path / "repo")
    (repo / "routes" / "leak.ts").symlink_to(outside)
    (repo / ".env").write_text("OPENAI_API_KEY=sk-live-secret\n")
    (repo / ".env.local").write_text("DATABASE_URL=postgres://secret\n")
    (repo / "cert.pem").write_text("-----BEGIN PRIVATE KEY-----\n")

    cfg = TierConfig(budget_tokens=4000)
    pack = build_pack(repo, cfg)
    assert "TOP_SECRET_OUTSIDE_VALUE" not in pack.text
    assert "leak.ts" not in pack.text
    assert "OPENAI_API_KEY" not in pack.text
    assert "DATABASE_URL" not in pack.text
    assert "BEGIN PRIVATE KEY" not in pack.text


def test_pack_default_excludes_keystores_ssh_keys_and_sqlite_dbs_and_bounds_reads(
    tmp_path, monkeypatch
):
    repo = _mkrepo(tmp_path / "repo2")
    (repo / "id_rsa").write_text("PRIVATE_SSH_RSA_MATERIAL\n")
    (repo / "id_ed25519").write_text("PRIVATE_SSH_ED25519_MATERIAL\n")
    (repo / "keystore.p12").write_text("PKCS12_SECRET_MATERIAL\n")
    (repo / "cert.pfx").write_text("PFX_SECRET_MATERIAL\n")
    (repo / "vault.kdbx").write_text("KEEPASS_SECRET_MATERIAL\n")
    (repo / "data").mkdir()
    (repo / "data" / "atomics.db").write_text("SQLITE_PROMPT_HISTORY_SECRET\n")
    (repo / "state.sqlite3").write_text("SQLITE3_SECRET\n")
    huge = repo / "routes" / "huge.ts"
    huge.write_text("H" * 50_000)

    def _forbid_unbounded_read_text(_self, *args, **kwargs):
        raise AssertionError("build_pack should bound file reads instead of unbounded read_text()")

    monkeypatch.setattr(Path, "read_text", _forbid_unbounded_read_text)

    cfg = TierConfig(budget_tokens=200)
    pack = build_pack(repo, cfg)
    for forbidden in (
        "PRIVATE_SSH_RSA_MATERIAL",
        "PRIVATE_SSH_ED25519_MATERIAL",
        "PKCS12_SECRET_MATERIAL",
        "PFX_SECRET_MATERIAL",
        "KEEPASS_SECRET_MATERIAL",
        "SQLITE_PROMPT_HISTORY_SECRET",
        "SQLITE3_SECRET",
    ):
        assert forbidden not in pack.text
    assert pack.truncated is True
