"""Tests for cross-platform default paths and private file writes."""

import os
import stat
from pathlib import Path

import pytest

from atomics.paths import (
    append_private_text,
    default_data_dir,
    default_db_path,
    write_private_text,
)


@pytest.fixture(autouse=True)
def _real_default_data_dir(monkeypatch):
    """Undo conftest's isolation: these tests are about the real defaults."""
    monkeypatch.setattr("atomics.paths.default_data_dir", default_data_dir)


def test_default_paths_non_linux(monkeypatch):
    monkeypatch.setattr("atomics.paths.platform.system", lambda: "Darwin")
    assert default_data_dir() == Path("data")
    assert default_db_path() == Path("data") / "atomics.db"


def test_default_paths_linux_xdg(monkeypatch, tmp_path):
    monkeypatch.setattr("atomics.paths.platform.system", lambda: "Linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert default_data_dir() == tmp_path / "xdg" / "atomics"
    assert default_db_path() == tmp_path / "xdg" / "atomics" / "atomics.db"


def test_default_paths_linux_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr("atomics.paths.platform.system", lambda: "Linux")
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr("atomics.paths.Path.home", lambda: tmp_path)
    assert default_data_dir() == tmp_path / ".local" / "share" / "atomics"


def test_write_private_text_sets_0600_and_tightens_existing(tmp_path):
    target = tmp_path / "nested" / "secret.json"
    write_private_text(target, '{"ok": true}\n', mkdir_parents=True)
    assert target.read_text(encoding="utf-8") == '{"ok": true}\n'
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        # Even if permissions were loosened externally, rewrite restores 0o600.
        target.chmod(0o644)
        write_private_text(target, "updated")
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert target.read_text(encoding="utf-8") == "updated"


def test_append_private_text_appends_and_sets_0600(tmp_path):
    target = tmp_path / "logs" / "audit.log"
    append_private_text(target, "line1\n", mkdir_parents=True)
    append_private_text(target, "line2\n")
    assert target.read_text(encoding="utf-8") == "line1\nline2\n"
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600


def test_private_text_refuses_symlinks(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("original", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(victim)

    with pytest.raises(OSError, match="Refusing to write through symlink"):
        write_private_text(link, "pwned")
    with pytest.raises(OSError, match="Refusing to append through symlink"):
        append_private_text(link, "pwned")
    assert victim.read_text(encoding="utf-8") == "original"


def test_write_private_text_closes_fd_if_fchmod_fails(monkeypatch, tmp_path):
    target = tmp_path / "fail.txt"
    closed: list[int] = []
    real_close = os.close

    def _boom(_fd: int, _mode: int) -> None:
        raise OSError("fchmod failed")

    def _track_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr("atomics.paths.os.fchmod", _boom)
    monkeypatch.setattr("atomics.paths.os.close", _track_close)
    with pytest.raises(OSError, match="fchmod failed"):
        write_private_text(target, "data")
    assert len(closed) == 1
