"""Model class taxonomy for fair cross-provider comparison.

Maps model IDs to a class (light/mid/heavy) so the compare command can
flag mismatched comparisons and users can filter by class.
"""

from __future__ import annotations

import re
from enum import StrEnum


class ModelClass(StrEnum):
    LIGHT = "light"
    MID = "mid"
    HEAVY = "heavy"
    UNKNOWN = "unknown"


MODEL_CLASS_MAP: dict[str, ModelClass] = {
    # Claude via Anthropic API
    "claude-haiku-4-5-20251001": ModelClass.LIGHT,
    "claude-sonnet-4-6": ModelClass.MID,
    "claude-sonnet-4-20250514": ModelClass.MID,
    "claude-opus-4-5": ModelClass.HEAVY,
    "claude-opus-4-6": ModelClass.HEAVY,
    "claude-opus-4-7": ModelClass.HEAVY,
    "claude-fable-5": ModelClass.HEAVY,
    # Claude via Bedrock (inference profiles)
    "us.anthropic.claude-haiku-4-5-20251001-v1:0": ModelClass.LIGHT,
    "us.anthropic.claude-sonnet-4-6": ModelClass.MID,
    "us.anthropic.claude-sonnet-4-20250514-v1:0": ModelClass.MID,
    "us.anthropic.claude-sonnet-4-5-20250929-v1:0": ModelClass.MID,
    "us.anthropic.claude-opus-4-6-v1": ModelClass.HEAVY,
    "anthropic.claude-3-5-sonnet-20241022-v2:0": ModelClass.MID,
    "anthropic.claude-3-5-haiku-20241022-v1:0": ModelClass.LIGHT,
    "anthropic.claude-sonnet-4-20250514-v1:0": ModelClass.MID,
    # OpenAI
    "gpt-4o": ModelClass.MID,
    "gpt-4o-2024-11-20": ModelClass.MID,
    "gpt-4o-mini": ModelClass.LIGHT,
    "gpt-4o-mini-2024-07-18": ModelClass.LIGHT,
    "gpt-4.1": ModelClass.MID,
    "gpt-4.1-mini": ModelClass.LIGHT,
    "gpt-4.1-nano": ModelClass.LIGHT,
    "gpt-5": ModelClass.HEAVY,
    "gpt-5-turbo": ModelClass.MID,
    "gpt-5.3": ModelClass.HEAVY,
    "gpt-5.5": ModelClass.HEAVY,
    "gpt-5.5-turbo": ModelClass.MID,
    "gpt-5.6": ModelClass.HEAVY,
    "gpt-5.6-sol": ModelClass.HEAVY,
    "gpt-5.6-terra": ModelClass.MID,
    "gpt-5.6-luna": ModelClass.LIGHT,
    "o3": ModelClass.HEAVY,
    "o3-mini": ModelClass.MID,
    "o3-pro": ModelClass.HEAVY,
    "o4-mini": ModelClass.MID,
    "codex-mini-latest": ModelClass.LIGHT,
    # Ollama / local models
    "qwen2.5:1.5b": ModelClass.LIGHT,
    "qwen3:0.6b": ModelClass.LIGHT,
    "qwen3:1.7b": ModelClass.LIGHT,
    "qwen3.5:0.8b": ModelClass.LIGHT,
    "qwen3.5:2b": ModelClass.MID,
    "qwen2.5:3b": ModelClass.MID,
    "qwen3:4b": ModelClass.MID,
    "qwen3:8b": ModelClass.MID,
    "qwen2.5:7b": ModelClass.MID,
    "qwen2.5:14b": ModelClass.MID,
    "qwen2.5:32b": ModelClass.HEAVY,
    "qwen2.5:72b": ModelClass.HEAVY,
    "llama3.2:1b": ModelClass.LIGHT,
    "llama3.2:3b": ModelClass.MID,
    "llama3.1:8b": ModelClass.MID,
    "mistral:7b": ModelClass.MID,
    "mistral-nemo:12b": ModelClass.MID,
    "mistral-small:24b": ModelClass.HEAVY,
    "codellama:7b": ModelClass.MID,
    "gemma3:4b": ModelClass.MID,
    "gemma4:e4b": ModelClass.MID,
    "gemma4:12b": ModelClass.MID,
    "gemma4:26b": ModelClass.HEAVY,
    "gemma4:31b": ModelClass.HEAVY,
    "functiongemma:latest": ModelClass.LIGHT,
    "custom-agent:latest": ModelClass.LIGHT,
    "cogito:3b": ModelClass.MID,
    "ministral-3:3b": ModelClass.MID,
    "ministral-3:8b": ModelClass.MID,
    "granite4.1:3b": ModelClass.MID,
    "granite4.1:8b": ModelClass.MID,
    "granite4.2:3b": ModelClass.MID,
    "granite4.2:8b": ModelClass.MID,
    "granite4.2:30b": ModelClass.HEAVY,
    "deepseek-r1:14b": ModelClass.MID,
    "deepseek-r1:32b": ModelClass.HEAVY,
    "deepseek-r1:70b": ModelClass.HEAVY,
    "phi4-mini:3.8b": ModelClass.MID,
    "phi4-mini-reasoning:3.8b": ModelClass.MID,
    "phi4-mini:latest": ModelClass.MID,
    "phi4:14b": ModelClass.MID,
    "phi4:latest": ModelClass.MID,
    "qwen2.5-coder:14b": ModelClass.MID,
    "qwen3:14b": ModelClass.MID,
    "qwen3.5:4b": ModelClass.MID,
    "qwen3.5:9b": ModelClass.MID,
    "dolphin3:8b": ModelClass.MID,
    "dolphin3:latest": ModelClass.MID,
    "deepseek-r1:7b": ModelClass.MID,
    "phi4-reasoning:14b": ModelClass.MID,
    "mistral-small3.2:24b": ModelClass.HEAVY,
    "lfm2.5:8b": ModelClass.MID,
    "nemotron-3-nano:4b": ModelClass.MID,
    "smollm2:1.7b": ModelClass.LIGHT,
    "qwen3.6:27b": ModelClass.HEAVY,
    "qwen3.6:35b-a3b": ModelClass.HEAVY,
    "qwen3.8:27b": ModelClass.HEAVY,
    "gpt-oss:20b": ModelClass.HEAVY,
    "gpt-oss:120b": ModelClass.HEAVY,
    "muse-glimmer:30b": ModelClass.HEAVY,
    "nemotron-3.5-lightning:30b": ModelClass.HEAVY,
    "north-mini-code-1.0:latest": ModelClass.HEAVY,
}


THINKING_CAPABLE: frozenset[str] = frozenset(
    {
        # Claude — extended thinking via API
        "claude-opus-4-6",
        "claude-opus-4-7",
        "claude-fable-5",
        "claude-sonnet-4-6",
        "claude-sonnet-4-20250514",
        "claude-opus-4-5",
        "claude-sonnet-4-5-20250929",
        "claude-sonnet-4-5",
        # Claude via Bedrock
        "us.anthropic.claude-sonnet-4-6",
        "us.anthropic.claude-sonnet-4-20250514-v1:0",
        "us.anthropic.claude-opus-4-6-v1",
        # OpenAI reasoning models
        "o3",
        "o3-mini",
        "o3-pro",
        "o4-mini",
        "gpt-5",
        "gpt-5-turbo",
        "gpt-5.3",
        "gpt-5.5",
        "gpt-5.6",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        # Ollama — qwen3 family and deepseek-r1 use <think> tags
        "qwen3:0.6b",
        "qwen3:1.7b",
        "qwen3:4b",
        "qwen3:8b",
        "qwen3:14b",
        "qwen3:32b",
        "qwen3:72b",
        "qwen3.5:0.8b",
        "qwen3.5:2b",
        "qwen3.5:4b",
        "qwen3.5:9b",
        "qwen3.6:27b",
        "qwen3.6:35b-a3b",
        "qwen3.8:27b",
        "gpt-oss:20b",
        "gpt-oss:120b",
        "deepseek-r1:7b",
        "deepseek-r1:14b",
        "deepseek-r1:32b",
        "deepseek-r1:70b",
        "phi4-reasoning:14b",
        "phi4-mini-reasoning:3.8b",
        "granite4.2:3b",
        "granite4.2:8b",
        "granite4.2:30b",
        "gemma4:e4b",
        "gemma4:12b",
        "gemma4:26b",
        "gemma4:31b",
        "lfm2.5:8b",
        "muse-glimmer:30b",
        "nemotron-3.5-lightning:30b",
        "north-mini-code-1.0:latest",
    }
)

# Default thinking budget (tokens) per provider family
THINKING_BUDGET_DEFAULTS: dict[str, int] = {
    "claude": 10_000,
    "openai": 8_192,
    "ollama": 4_096,
}


def _model_key(model_id: str) -> str:
    """Lowercase leaf of an Ollama tag or an ``hf.co/org/Name:quant`` pull."""
    return model_id.rsplit("/", 1)[-1].casefold()


def _has_prefix(model_id: str, prefixes: tuple[str, ...]) -> bool:
    key = _model_key(model_id)
    return any(key.startswith(prefix) for prefix in prefixes)


def supports_thinking(model_id: str) -> bool:
    """Check if a model supports thinking/reasoning mode."""
    key = _model_key(model_id)
    if model_id in THINKING_CAPABLE or key in THINKING_CAPABLE:
        return True
    return _has_prefix(
        model_id,
        (
            "qwen3",
            "o3",
            "o4",
            "deepseek-r1",
            "phi4-reasoning",
            "phi4-mini-reasoning",
            "gpt-5",
            "gpt-oss",
            "claude-fable",
            "claude-mythos",
            "claude-opus-5",
            "granite4.2",
            "gemma4",
            "lfm2",
            "lfm3",
            "laguna",
            "muse-glimmer",
            "nemotron-3.5-lightning",
            "north-mini-code",
        ),
    )


# Native Ollama think: low/medium/high/max. Other CoT tags 400 on a string level.
#
# ornith is here but deliberately absent from supports_thinking: it honours a
# level, yet Ollama leaves the thinking field empty and the reasoning carries no
# <think> tags, so _strip_thinking cannot lift it out of the answer. Send a
# level when asked, never by default.
#
# Match on the model name, not Ollama's details.family. ornith-1.5:35b reports
# family "qwen35moe" because it is built on Qwen3.5, but it does not inherit
# Qwen's thinking shape: qwen3.8:27b returns CoT in the thinking field and a
# bare answer in response, while ornith returns the reasoning as the response.
# A family-keyed lookup would get this exactly backwards.
_OLLAMA_THINK_LEVEL_PREFIXES: tuple[str, ...] = (
    "qwen3",
    "granite4.2",
    "gemma4",
    "gpt-oss",
    "lfm2",
    "lfm3",
    "laguna",
    "muse-glimmer",
    "nemotron-3.5-lightning",
    "north-mini-code",
    "ornith",
)

# Ollama returns 400: "<tag> does not support thinking" (phi4-mini-reasoning).
_OLLAMA_THINK_FIELD_UNSUPPORTED_PREFIXES: tuple[str, ...] = (
    "phi4-mini-reasoning",
    "phi4-reasoning",
)


def supports_ollama_think_levels(model_id: str) -> bool:
    """True when Ollama accepts think: "low" / "medium" / "high" / "max"."""
    return _has_prefix(model_id, _OLLAMA_THINK_LEVEL_PREFIXES)


def supports_ollama_think_field(model_id: str) -> bool:
    """False when any native think field (bool or level) is a 400."""
    return not _has_prefix(model_id, _OLLAMA_THINK_FIELD_UNSUPPORTED_PREFIXES)


_PARAMETER_TAG = re.compile(
    r"[:-]e?(?P<n>0\.\d+|[1-9]\d{0,2}(?:\.\d+)?)b(?=-|:|$)",
    re.IGNORECASE,
)


def _class_from_parameter_tag(model_id: str) -> ModelClass | None:
    """Guess light/mid/heavy from an Ollama `:3b` / `:35b-a3b` or hyphen `-4b-` tag."""
    match = _PARAMETER_TAG.search(model_id)
    if match is None:
        return None
    n = float(match.group("n"))
    if n < 2:
        return ModelClass.LIGHT
    if n <= 14:
        return ModelClass.MID
    return ModelClass.HEAVY


def classify_model(model_id: str) -> ModelClass:
    """Return the class for a model ID, or a size-tag guess, or UNKNOWN."""
    mapped = MODEL_CLASS_MAP.get(model_id)
    if mapped is not None:
        return mapped
    sized = _class_from_parameter_tag(model_id)
    if sized is not None:
        return sized
    # laguna's published tags are `laguna-xs-2.1:latest` — no `:33b`. XS is
    # 33B total / 3B active (~20GB); S is 118B. Both sit with the heavy local
    # cohort. Class follows total weights, same as `35b-a3b`, not active params.
    if _model_key(model_id).startswith("laguna"):
        return ModelClass.HEAVY
    return ModelClass.UNKNOWN


def get_models_for_class(cls: ModelClass) -> list[str]:
    """Return all known model IDs in a given class."""
    return [m for m, c in MODEL_CLASS_MAP.items() if c == cls]
