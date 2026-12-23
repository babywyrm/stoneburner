"""Reference reader/resolver for the ``inference.env`` standard.

A vendor-neutral control file lets any box describe the LLM inference target it
is wired to, so any consumer (the ``atomics`` providers, the ``brain/`` scripts,
a downstream agent) can self-configure. See ``docs/INFERENCE_ENV.md`` for the
full specification.

This module is intentionally dependency-light (stdlib + ``atomics.providers``)
and carries **no** box-specific knowledge — no hosts, credentials, or k8s glue.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from atomics.providers.base import BaseProvider

# Canonical backend names == atomics provider names.
CANONICAL_BACKENDS: frozenset[str] = frozenset(
    {"ollama", "vllm", "openai", "claude", "bedrock", "brain-gateway"}
)
UNIVERSAL_TIERS: tuple[str, ...] = ("easy", "medium", "hard")

# Search order for load_control_file() when no explicit path is given.
_DEFAULT_PATHS: tuple[str, ...] = (
    "/opt/agentic/inference.env",
    "/etc/agentic/inference.env",
)
_ENV_OVERRIDES: tuple[str, ...] = ("INFERENCE_ENV", "BRAIN_ENV")

_TRUE: frozenset[str] = frozenset({"1", "true", "yes", "on"})


# ── env parsing + legacy normalization ────────────────────────────────────────


def parse_env(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines; ignore comments and blanks. Values kept verbatim."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, _, v = s.partition("=")
        out[k.strip()] = v.strip()
    return out


def normalize_legacy(raw: dict[str, str]) -> dict[str, str]:
    """Fold legacy ``brain/`` keys into the canonical ``INFERENCE_*`` schema.

    Canonical keys always win when both forms are present.
    """
    out = dict(raw)

    # Backend: INFERENCE_BACKEND wins; else map legacy INFERENCE_API.
    if "INFERENCE_BACKEND" not in out:
        api = out.get("INFERENCE_API", "").strip().lower()
        if api == "ollama":
            out["INFERENCE_BACKEND"] = "ollama"
        elif api == "openai":
            # brain/ "openai mode" means a LOCAL OpenAI-compatible gateway.
            out["INFERENCE_BACKEND"] = "vllm"

    backend = out.get("INFERENCE_BACKEND", "").strip().lower()
    # Pick the legacy field family that matches the resolved backend.
    if backend == "ollama":
        _fill(out, "INFERENCE_URL", raw.get("OLLAMA_URL"))
        _fill(out, "INFERENCE_MODEL", raw.get("OLLAMA_MODEL"))
        _fill(out, "INFERENCE_THINK", raw.get("OLLAMA_THINK"))
    elif backend in {"vllm", "openai"}:
        _fill(out, "INFERENCE_URL", raw.get("OPENAI_BASE_URL"))
        _fill(out, "INFERENCE_MODEL", raw.get("OPENAI_MODEL"))
        _fill(out, "INFERENCE_API_KEY", raw.get("OPENAI_API_KEY"))
    return out


def _fill(d: dict[str, str], key: str, value: str | None) -> None:
    if key not in d and value is not None:
        d[key] = value


# ── InferenceTarget ───────────────────────────────────────────────────────────


@dataclass
class InferenceTarget:
    """A resolved inference target read from an ``inference.env`` file."""

    backend: str = ""
    url: str = ""
    model: str = ""
    think: bool = False
    api_key: str = field(default="", repr=False)
    difficulty: str = ""
    pool: str = ""
    resolved_at: str = ""
    resolved_by: str = ""
    raw: dict[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_mapping(cls, raw: dict[str, str]) -> InferenceTarget:
        norm = normalize_legacy(raw)
        return cls(
            backend=norm.get("INFERENCE_BACKEND", "").strip().lower(),
            url=norm.get("INFERENCE_URL", ""),
            model=norm.get("INFERENCE_MODEL", ""),
            think=norm.get("INFERENCE_THINK", "false").strip().lower() in _TRUE,
            api_key=norm.get("INFERENCE_API_KEY", ""),
            difficulty=norm.get("INFERENCE_DIFFICULTY", ""),
            pool=norm.get("INFERENCE_POOL", ""),
            resolved_at=norm.get("INFERENCE_RESOLVED_AT", ""),
            resolved_by=norm.get("INFERENCE_RESOLVED_BY", ""),
            raw=norm,
        )

    @classmethod
    def from_text(cls, text: str) -> InferenceTarget:
        return cls.from_mapping(parse_env(text))


def _control_file_candidates(path: str | None = None) -> list[str]:
    if path is not None:
        return [path]
    candidates = [os.environ[e] for e in _ENV_OVERRIDES if os.environ.get(e)]
    candidates.extend(_DEFAULT_PATHS)
    return candidates


def _first_control_file_path(path: str | None = None) -> str | None:
    for cand in _control_file_candidates(path):
        if cand and os.path.isfile(cand):
            return cand
    return None


def load_control_file(path: str | None = None) -> InferenceTarget | None:
    """Load and normalize a control file.

    With ``path``: read that file (returns ``None`` if absent).
    Without: search ``$INFERENCE_ENV``, ``$BRAIN_ENV``, then the default paths;
    returns ``None`` if nothing is found so callers can fall back cleanly.
    """
    found = _first_control_file_path(path)
    if found is None:
        return None
    with open(found) as f:
        return InferenceTarget.from_text(f.read())


@dataclass(frozen=True)
class ControlFileView:
    """Safe summary of a control file for operator display.

    Deliberately omits ``api_key``. Do not add it.
    """

    path: str
    backend: str
    url: str
    model: str
    think: bool


def inspect_control_file(path: str | None = None) -> ControlFileView | None:
    """Load a control file for display. Never includes the API key."""
    found = _first_control_file_path(path)
    if found is None:
        return None
    target = load_control_file(found)
    if target is None:
        return None
    return ControlFileView(
        path=found,
        backend=target.backend,
        url=target.url,
        model=target.model,
        think=target.think,
    )


_OLLAMA_HOST_ENV = "ATOMICS_OLLAMA_HOST"
_OLLAMA_MODEL_ENV = "ATOMICS_OLLAMA_MODEL"
_VLLM_HOST_ENV = "ATOMICS_VLLM_HOST"
_VLLM_MODEL_ENV = "ATOMICS_VLLM_MODEL"


def overlay_provider_defaults(
    *,
    name: str,
    model: str | None,
    host: str | None,
    vllm_host: str | None = None,
    target: InferenceTarget | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str | None, str | None, str | None]:
    """Fill host/model from a control file when the caller left them unset.

    Precedence: explicit host/model/vllm_host, then ``ATOMICS_*`` env, then
    the file. The provider ``name`` is never changed — a default Claude run
    does not become Ollama because a file exists.
    """
    if target is None or name != target.backend:
        return name, model, host, vllm_host
    environ = os.environ if env is None else env
    if name == "ollama":
        if host is None and not environ.get(_OLLAMA_HOST_ENV) and target.url:
            host = target.url
        if model is None and not environ.get(_OLLAMA_MODEL_ENV) and target.model:
            model = target.model
    elif name == "vllm":
        if vllm_host is None and not environ.get(_VLLM_HOST_ENV) and target.url:
            vllm_host = target.url
        if model is None and not environ.get(_VLLM_MODEL_ENV) and target.model:
            model = target.model
    return name, model, host, vllm_host


def overlay_vllm_api_key(
    *,
    settings_key: str,
    target: InferenceTarget | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return the gateway bearer for a vllm provider.

    Precedence: ``ATOMICS_VLLM_API_KEY`` / settings, then the control file
    when its backend is ``vllm``. Empty means the caller keeps ``dummy``.
    ``env`` is accepted so tests can pin the process environment; the
    settings key already reflects env, ``.env``, and the OS keychain
    after ``load_settings()``.
    """
    if settings_key:
        return settings_key
    environ = os.environ if env is None else env
    env_key = environ.get("ATOMICS_VLLM_API_KEY", "")
    if env_key:
        return env_key
    if target is not None and target.backend == "vllm" and target.api_key:
        return target.api_key
    return ""


# ── resolver (agnostic intent -> resolved) ────────────────────────────────────


def resolve_model(machine: dict[str, object], difficulty: str) -> str:
    raw_dm = machine.get("difficulty_models")
    dm = raw_dm if isinstance(raw_dm, dict) else {}
    if difficulty not in dm:
        have = ", ".join(sorted(str(k) for k in dm)) or "(none)"
        raise ValueError(f"no model mapped for difficulty '{difficulty}' (have: {have})")
    return str(dm[difficulty])


def resolve_endpoint(profile: dict[str, object]) -> dict[str, str]:
    raw_ep = profile.get("endpoint")
    ep = raw_ep if isinstance(raw_ep, dict) else {}
    host = str(ep.get("host", ""))
    port = str(ep.get("port", ""))
    raw_url = ep.get("url")
    url = str(raw_url) if raw_url else (f"http://{host}:{port}" if host and port else "")
    return {
        "host": host,
        "port": port,
        "url": url,
        "backend": str(profile.get("backend", "ollama")),
        "api_key": str(profile.get("api_key", "") or ""),
    }


def check_model_compat(machine: dict[str, object], model: str) -> tuple[str, str]:
    raw_compat = machine.get("model_compatibility")
    compat = raw_compat if isinstance(raw_compat, dict) else {}
    incompatible: set[str] = set()
    compatible: set[str] = set()
    for key, val in compat.items():
        if not isinstance(val, list):
            continue
        target_set = incompatible if "incompat" in str(key) else compatible
        target_set.update(str(item) for item in val)
    if model in incompatible:
        return ("INCOMPATIBLE", f"{model} is listed incompatible for this machine")
    if compatible and model not in compatible:
        return ("UNTESTED", f"{model} not in compatible list")
    return ("OK", "")


def check_backend(machine: dict[str, object], backend: str) -> bool:
    raw_supported = machine.get("supported_backends")
    supported = (
        [str(item) for item in raw_supported] if isinstance(raw_supported, list) else ["ollama"]
    )
    return backend in supported


_UNSAFE_ENV_CHARS: frozenset[str] = frozenset("$`\"'\\;|&<>()")


def _validate_env_value(value: str, *, key: str) -> str:
    if any(ord(ch) <= 32 or ord(ch) == 127 or ch in _UNSAFE_ENV_CHARS for ch in value):
        raise ValueError(f"{key} contains control characters, whitespace, or shell metacharacters")
    return value


def render_env(intent: dict[str, str], resolved: dict[str, str], resolved_by: str) -> str:
    ts = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    pairs = (
        ("INFERENCE_DIFFICULTY", intent["difficulty"]),
        ("INFERENCE_POOL", intent["pool"]),
        ("INFERENCE_BACKEND", resolved["backend"]),
        ("INFERENCE_URL", resolved["url"]),
        ("INFERENCE_MODEL", resolved["model"]),
        ("INFERENCE_THINK", resolved["think"]),
        ("INFERENCE_API_KEY", resolved["api_key"]),
        ("INFERENCE_RESOLVED_BY", resolved_by),
    )
    checked = {k: _validate_env_value(str(v), key=k) for k, v in pairs}
    lines = [
        "# Inference control file — see docs/INFERENCE_ENV.md",
        "",
        "# INTENT",
        f"INFERENCE_DIFFICULTY={checked['INFERENCE_DIFFICULTY']}",
        f"INFERENCE_POOL={checked['INFERENCE_POOL']}",
        "",
        "# RESOLVED",
        f"INFERENCE_BACKEND={checked['INFERENCE_BACKEND']}",
        f"INFERENCE_URL={checked['INFERENCE_URL']}",
        f"INFERENCE_MODEL={checked['INFERENCE_MODEL']}",
        f"INFERENCE_THINK={checked['INFERENCE_THINK']}",
        f"INFERENCE_API_KEY={checked['INFERENCE_API_KEY']}",
        "",
        "# PROVENANCE",
        f"INFERENCE_RESOLVED_AT={ts}",
        f"INFERENCE_RESOLVED_BY={checked['INFERENCE_RESOLVED_BY']}",
        "",
    ]
    return "\n".join(lines)


def resolve(
    machine: dict[str, object],
    profile: dict[str, object],
    difficulty: str,
    pool: str,
    resolved_by: str,
) -> dict[str, object]:
    model = resolve_model(machine, difficulty)
    ep = resolve_endpoint(profile)
    think = str(machine.get("think_default", "false")).lower()
    resolved = {**ep, "model": model, "think": think}
    intent = {"difficulty": difficulty, "pool": pool}
    return {
        "intent": intent,
        "resolved": resolved,
        "compat": check_model_compat(machine, model),
        "backend_ok": check_backend(machine, ep["backend"]),
        "env": render_env(intent, resolved, resolved_by),
    }


# ── provider auto-load integration point ──────────────────────────────────────


def provider_from_target(target: InferenceTarget, *, client: Any | None = None) -> BaseProvider:
    """Build the matching ``atomics`` provider for a resolved target.

    Lazy-imports providers so importing this module stays cheap and free of
    optional deps (e.g. the ``openai`` package). ``client`` is backend-specific
    (httpx.AsyncClient for ollama/vllm, AsyncOpenAI for openai), so it is typed
    ``Any`` at this generic dispatch boundary.
    """
    backend = target.backend
    if backend == "ollama":
        from atomics.providers.ollama import OllamaProvider
        from atomics.validation import validate_endpoint_url

        url = validate_endpoint_url(target.url or "http://localhost:11434", label="INFERENCE_URL")
        return OllamaProvider(host=url, default_model=target.model, client=client)
    if backend == "vllm":
        from atomics.providers.vllm import VllmProvider
        from atomics.validation import validate_endpoint_url

        url = validate_endpoint_url(target.url or "http://localhost:8000/v1", label="INFERENCE_URL")
        return VllmProvider(
            base_url=url,
            default_model=target.model,
            api_key=target.api_key or "dummy",
            client=client,
        )
    if backend == "openai":
        from atomics.providers.openai import OpenAIProvider

        return OpenAIProvider(api_key=target.api_key, default_model=target.model, client=client)
    raise ValueError(
        f"unknown/unsupported backend '{backend}' "
        f"(expected one of: {', '.join(sorted(CANONICAL_BACKENDS))})"
    )


def load_provider(path: str | None = None, *, client: object | None = None) -> BaseProvider | None:
    """Convenience: load the control file and build its provider, or ``None``."""
    target = load_control_file(path)
    return provider_from_target(target, client=client) if target else None
