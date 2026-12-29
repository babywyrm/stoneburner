"""Cross-platform default paths (XDG on Linux)."""

from __future__ import annotations

import os
import platform
from pathlib import Path


def default_data_dir() -> Path:
    """User data directory for Atomics state (database).

    Linux: ``$XDG_DATA_HOME/atomics`` or ``~/.local/share/atomics``.
    Other platforms: ``data`` under the current working directory (unchanged).
    """
    if platform.system() == "Linux":
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
        return base / "atomics"
    return Path("data")


def default_db_path() -> Path:
    return default_data_dir() / "atomics.db"


def _write_private(path: Path, data: str, *, append: bool, mkdir_parents: bool) -> None:
    if mkdir_parents:
        path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        action = "append" if append else "write"
        raise OSError(f"Refusing to {action} through symlink: {path}")
    mode_flag = os.O_APPEND if append else os.O_TRUNC
    flags = os.O_WRONLY | os.O_CREAT | mode_flag | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        handle = os.fdopen(fd, "a" if append else "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with handle:
        handle.write(data)
    if not hasattr(os, "fchmod"):
        try:
            path.chmod(0o600)
        except OSError:
            pass


def write_private_text(path: Path, data: str, *, mkdir_parents: bool = False) -> None:
    """Write UTF-8 text to ``path`` with ``0o600`` owner-only permissions."""
    _write_private(path, data, append=False, mkdir_parents=mkdir_parents)


def append_private_text(path: Path, data: str, *, mkdir_parents: bool = False) -> None:
    """Append UTF-8 text to ``path`` with ``0o600`` owner-only permissions, refusing symlinks."""
    _write_private(path, data, append=True, mkdir_parents=mkdir_parents)
