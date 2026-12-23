"""Build provider adapters from settings.

This lives in the providers layer rather than the command layer because the API
server and distributed workers need to construct providers too, and reaching up
into `atomics.commands` to do it inverted the dependency direction: a FastAPI
worker with a missing credential ended up raising a Click exception.

Adapter modules are imported inside each branch so that installing one optional
extra does not require the others.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import ParamSpec

from atomics.config import AtomicsSettings
from atomics.providers.base import BaseProvider
from atomics.validation import validate_endpoint_url

P = ParamSpec("P")

PROVIDER_NAMES: tuple[str, ...] = (
    "claude",
    "bedrock",
    "openai",
    "ollama",
    "vllm",
    "brain-gateway",
    "groq",
    "together",
    "gemini",
    "llamacpp",
)


class ProviderConfigError(Exception):
    """A provider could not be built from the supplied configuration.

    Covers a missing credential, an unusable endpoint URL, and an unknown
    provider name. Each caller renders it in its own idiom: the CLI re-raises it
    as a `ClickException`, the API returns 400, and a distributed worker fails
    the assignment.
    """


def _missing_sdk_is_config_error(fn: Callable[P, BaseProvider]) -> Callable[P, BaseProvider]:
    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> BaseProvider:
        try:
            return fn(*args, **kwargs)
        except ImportError as exc:
            raise ProviderConfigError(str(exc)) from exc

    return wrapper


def _traced_when_enabled(fn: Callable[P, BaseProvider]) -> Callable[P, BaseProvider]:
    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> BaseProvider:
        from atomics.providers.trace import traced

        return traced(fn(*args, **kwargs))

    return wrapper


def resolve_provider_endpoint(
    name: str,
    host: str | None,
    settings: AtomicsSettings,
    *,
    vllm_host: str | None = None,
    region: str = "us-east-1",
    host_label: str = "host",
    vllm_host_label: str = "vllm host",
) -> str:
    """Return the validated outbound HTTP(S) base URL ``make_provider`` targets."""
    from atomics.inference import load_control_file, overlay_provider_defaults

    name = name.strip().lower()
    name, _, host, vllm_host = overlay_provider_defaults(
        name=name,
        model=None,
        host=host,
        vllm_host=vllm_host,
        target=load_control_file(),
    )

    def _validated(url: str, *, label: str) -> str:
        try:
            return validate_endpoint_url(url, label=label)
        except ValueError as exc:
            raise ProviderConfigError(str(exc)) from exc

    if host is not None:
        host = _validated(host, label=host_label)
    if vllm_host is not None:
        vllm_host = _validated(vllm_host, label=vllm_host_label)

    if name == "claude":
        return "https://api.anthropic.com"
    if name == "bedrock":
        return f"https://bedrock-runtime.{region}.amazonaws.com"
    if name == "openai":
        return "https://api.openai.com/v1"
    if name == "groq":
        return "https://api.groq.com/openai/v1"
    if name == "together":
        return "https://api.together.xyz/v1"
    if name == "gemini":
        return "https://generativelanguage.googleapis.com/v1beta/openai"
    if name == "vllm":
        raw = vllm_host if vllm_host is not None else (host or settings.vllm_host)
        label = vllm_host_label if vllm_host is not None else host_label
        return _validated(raw, label=label)
    if name == "brain-gateway":
        return _validated(host or settings.brain_gateway_url, label=host_label)
    if name == "ollama":
        return _validated(host or settings.ollama_host, label=host_label)
    if name == "llamacpp":
        return _validated(host or settings.llamacpp_host, label=host_label)
    raise ProviderConfigError(f"Unknown provider: {name!r}. Valid: {', '.join(PROVIDER_NAMES)}")


@_missing_sdk_is_config_error
@_traced_when_enabled
def make_provider(
    name: str,
    model: str | None,
    host: str | None,
    settings: AtomicsSettings,
    *,
    vllm_host: str | None = None,
    region: str = "us-east-1",
    context_tokens: int | None = None,
    inference_timeout: int | None = None,
    host_label: str = "host",
    vllm_host_label: str = "vllm host",
) -> BaseProvider:
    """Build a provider instance, or raise `ProviderConfigError`.

    `host_label` and `vllm_host_label` name the offending setting in endpoint
    validation errors. The CLI passes its flag names; other callers leave the
    neutral defaults so a server does not claim a command-line flag was wrong.

    When ``host`` / ``model`` / ``vllm_host`` are unset, an ``inference.env``
    control file can fill them — but only if the requested provider matches
    the file's backend, and only if the matching ``ATOMICS_*`` env is unset.
    A vllm control file also fills the gateway bearer when
    ``ATOMICS_VLLM_API_KEY`` is unset. The provider name is never taken from
    the file.
    """
    from atomics.inference import (
        load_control_file,
        overlay_provider_defaults,
        overlay_vllm_api_key,
    )

    name = name.strip().lower()
    target = load_control_file()
    name, model, host, vllm_host = overlay_provider_defaults(
        name=name,
        model=model,
        host=host,
        vllm_host=vllm_host,
        target=target,
    )

    if host:
        try:
            host = validate_endpoint_url(host, label=host_label)
        except ValueError as exc:
            raise ProviderConfigError(str(exc)) from exc
    if vllm_host:
        try:
            vllm_host = validate_endpoint_url(vllm_host, label=vllm_host_label)
        except ValueError as exc:
            raise ProviderConfigError(str(exc)) from exc

    def _endpoint(url: str, *, label: str) -> str:
        try:
            return validate_endpoint_url(url, label=label)
        except ValueError as exc:
            raise ProviderConfigError(str(exc)) from exc

    if name == "claude":
        if not settings.anthropic_api_key:
            raise ProviderConfigError("ANTHROPIC_API_KEY not set. Export it or add to .env")
        from atomics.providers.claude import ClaudeProvider

        return ClaudeProvider(
            api_key=settings.anthropic_api_key,
            default_model=model or settings.default_model,
        )
    if name == "bedrock":
        from atomics.providers.bedrock import BedrockProvider

        return BedrockProvider(
            region=region,
            model_id=model or "us.anthropic.claude-sonnet-4-6",
        )
    if name == "openai":
        if not settings.openai_api_key:
            raise ProviderConfigError(
                "OPENAI_API_KEY not set. Export it or install with: uv sync --extra openai"
            )
        from atomics.providers.openai import OpenAIProvider

        return OpenAIProvider(
            api_key=settings.openai_api_key,
            default_model=model or "gpt-4o",
        )
    if name == "vllm":
        from atomics.providers.vllm import VllmProvider

        return VllmProvider(
            base_url=_endpoint(vllm_host or settings.vllm_host, label=vllm_host_label),
            default_model=model or settings.vllm_model,
            api_key=overlay_vllm_api_key(settings_key=settings.vllm_api_key, target=target)
            or "dummy",
            timeout=inference_timeout or settings.vllm_timeout,
        )
    if name == "brain-gateway":
        from atomics.providers.brain_gateway import BrainGatewayProvider

        return BrainGatewayProvider(
            url=_endpoint(host or settings.brain_gateway_url, label=host_label),
            default_model=model,
        )
    if name == "ollama":
        from atomics.providers.ollama import OllamaProvider

        return OllamaProvider(
            host=_endpoint(host or settings.ollama_host, label=host_label),
            default_model=model or settings.ollama_model,
            timeout=inference_timeout or settings.ollama_timeout,
            context_tokens=context_tokens,
        )
    if name == "llamacpp":
        from atomics.providers.llamacpp import LlamaCppProvider

        return LlamaCppProvider(
            base_url=_endpoint(host or settings.llamacpp_host, label=host_label),
            default_model=model or "local",
        )
    if name == "groq":
        if not settings.groq_api_key:
            raise ProviderConfigError(
                "GROQ_API_KEY not set. Get one at https://console.groq.com/keys"
            )
        from atomics.providers.groq import GroqProvider

        return GroqProvider(
            api_key=settings.groq_api_key,
            default_model=model or "llama-3.3-70b-versatile",
        )
    if name == "together":
        if not settings.together_api_key:
            raise ProviderConfigError(
                "TOGETHER_API_KEY not set. Get one at https://api.together.xyz/settings/api-keys"
            )
        from atomics.providers.together import TogetherProvider

        return TogetherProvider(
            api_key=settings.together_api_key,
            default_model=model or "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        )
    if name == "gemini":
        if not settings.gemini_api_key:
            raise ProviderConfigError(
                "GEMINI_API_KEY not set. Get one at https://aistudio.google.com/apikey"
            )
        from atomics.providers.gemini import GeminiProvider

        return GeminiProvider(
            api_key=settings.gemini_api_key,
            default_model=model or "gemini-2.5-flash",
        )
    raise ProviderConfigError(f"Unknown provider: {name!r}. Valid: {', '.join(PROVIDER_NAMES)}")
