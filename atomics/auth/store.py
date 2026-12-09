"""Persistent token storage with XDG / macOS conventions."""

from __future__ import annotations

import json
import math
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class CachedTokens:
    access_token: str = ""
    refresh_token: str = ""
    id_token: str = ""
    expires_at: float = 0.0
    profile_name: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def expired(self) -> bool:
        if self.expires_at <= 0:
            return True
        return time.time() >= self.expires_at

    @property
    def needs_refresh(self) -> bool:
        """True if token expires within 5 minutes."""
        if self.expires_at <= 0:
            return True
        return time.time() >= (self.expires_at - 300)


def _default_auth_dir() -> Path:
    system = platform.system()
    if system == "Darwin":
        return Path.home() / "Library" / "Application Support" / "atomics"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "atomics"


class TokenStore:
    """Read/write cached OAuth tokens to disk."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path or (_default_auth_dir() / "auth.json")

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> CachedTokens:
        if not self._path.exists() or self._path.is_symlink():
            return CachedTokens()
        try:
            data = json.loads(self._path.read_text())
            if not isinstance(data, dict):
                return CachedTokens()
            raw_exp = data.get("expires_at", 0)
            try:
                exp = float(raw_exp)
            except (TypeError, ValueError):
                exp = 0.0
            if not math.isfinite(exp) or exp < 0:
                exp = 0.0
            raw_extra = data.get("extra", {})
            return CachedTokens(
                access_token=str(data.get("access_token", "")),
                refresh_token=str(data.get("refresh_token", "")),
                id_token=str(data.get("id_token", "")),
                expires_at=exp,
                profile_name=str(data.get("profile_name", "")),
                extra=raw_extra if isinstance(raw_extra, dict) else {},
            )
        except (json.JSONDecodeError, OSError):
            return CachedTokens()

    def save(self, tokens: CachedTokens) -> None:
        from atomics.paths import write_private_text

        write_private_text(self._path, json.dumps(asdict(tokens), indent=2), mkdir_parents=True)

    def clear(self) -> None:
        if self._path.exists():
            self._path.unlink()

    def has_valid_tokens(self) -> bool:
        tokens = self.load()
        return bool(tokens.access_token) and not tokens.expired
