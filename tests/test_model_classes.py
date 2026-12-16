"""Tests for the model class taxonomy."""

from atomics.benchmark.model_classes import (
    ModelClass,
    classify_model,
    get_models_for_class,
    supports_thinking,
)


def test_classify_known_light_models():
    assert classify_model("claude-haiku-4-5-20251001") == ModelClass.LIGHT
    assert classify_model("gpt-4o-mini") == ModelClass.LIGHT
    assert classify_model("gpt-4.1-nano") == ModelClass.LIGHT
    assert classify_model("codex-mini-latest") == ModelClass.LIGHT


def test_classify_known_mid_models():
    assert classify_model("claude-sonnet-4-6") == ModelClass.MID
    assert classify_model("gpt-4o") == ModelClass.MID
    assert classify_model("us.anthropic.claude-sonnet-4-6") == ModelClass.MID
    assert classify_model("o4-mini") == ModelClass.MID


def test_classify_known_heavy_models():
    assert classify_model("claude-opus-4-6") == ModelClass.HEAVY
    assert classify_model("claude-fable-5") == ModelClass.HEAVY
    assert classify_model("o3") == ModelClass.HEAVY
    assert classify_model("us.anthropic.claude-opus-4-6-v1") == ModelClass.HEAVY


def test_classify_unknown_model():
    assert classify_model("some-future-model-v99") == ModelClass.UNKNOWN


def test_classify_unmapped_size_tag_is_light_below_two_billion():
    assert classify_model("brand-new:0.8b") == ModelClass.LIGHT
    assert classify_model("brand-new:1.5b") == ModelClass.LIGHT


def test_classify_unmapped_size_tag_is_mid_through_fourteen_billion():
    assert classify_model("brand-new:2b") == ModelClass.MID
    assert classify_model("brand-new:e4b") == ModelClass.MID
    assert classify_model("brand-new:14b") == ModelClass.MID


def test_classify_unmapped_size_tag_is_heavy_above_fourteen_billion():
    assert classify_model("brand-new:24b") == ModelClass.HEAVY
    assert classify_model("brand-new:35b-a3b") == ModelClass.HEAVY


def test_classify_exact_map_wins_over_size_heuristic():
    assert classify_model("custom-agent:latest") == ModelClass.LIGHT


def test_get_models_for_class_light():
    models = get_models_for_class(ModelClass.LIGHT)
    assert "gpt-4o-mini" in models
    assert "claude-haiku-4-5-20251001" in models
    assert "gpt-4o" not in models


def test_get_models_for_class_heavy():
    models = get_models_for_class(ModelClass.HEAVY)
    assert "o3" in models
    assert "claude-opus-4-6" in models
    assert len(models) >= 3


def test_get_models_for_unknown_is_empty():
    assert get_models_for_class(ModelClass.UNKNOWN) == []


def test_classify_ollama_local_models():
    """All gateway models should be classified, not UNKNOWN."""
    assert classify_model("gemma3:4b") == ModelClass.MID
    assert classify_model("gemma4:e4b") == ModelClass.MID
    assert classify_model("functiongemma:latest") == ModelClass.LIGHT
    assert classify_model("llama3.2:1b") == ModelClass.LIGHT
    assert classify_model("qwen3.5:2b") == ModelClass.MID
    assert classify_model("ministral-3:3b") == ModelClass.MID
    assert classify_model("ministral-3:8b") == ModelClass.MID
    assert classify_model("qwen3:8b") == ModelClass.MID
    assert classify_model("qwen3.5:9b") == ModelClass.MID
    assert classify_model("granite4.1:3b") == ModelClass.MID
    assert classify_model("granite4.1:8b") == ModelClass.MID
    assert classify_model("granite4.2:3b") == ModelClass.MID
    assert classify_model("granite4.2:8b") == ModelClass.MID
    assert classify_model("lfm2.5:8b") == ModelClass.MID
    assert classify_model("muse-glimmer:30b") == ModelClass.HEAVY
    assert classify_model("nemotron-3.5-lightning:30b") == ModelClass.HEAVY
    assert classify_model("north-mini-code-1.0:latest") == ModelClass.HEAVY
    assert classify_model("mistral-nemo:12b") == ModelClass.MID
    assert classify_model("mistral-small:24b") == ModelClass.HEAVY
    assert classify_model("nemotron-3-nano:4b") == ModelClass.MID
    assert classify_model("phi4-mini-reasoning:3.8b") == ModelClass.MID
    assert classify_model("qwen3.6:27b") == ModelClass.HEAVY
    assert classify_model("qwen3.6:35b-a3b") == ModelClass.HEAVY
    assert classify_model("qwen3.8:27b") == ModelClass.HEAVY
    assert classify_model("smollm2:1.7b") == ModelClass.LIGHT
    assert classify_model("phi4-mini:3.8b") == ModelClass.MID
    assert classify_model("phi4:14b") == ModelClass.MID
    assert classify_model("dolphin3:8b") == ModelClass.MID
    assert classify_model("deepseek-r1:14b") == ModelClass.MID
    assert classify_model("custom-agent:latest") == ModelClass.LIGHT


def test_unsized_laguna_tags_classify_heavy():
    """Ollama publishes laguna as `:latest` with no `:Nb` size.

    The parameter heuristic cannot see 33B (XS) or 118B (S). compare
    records model_class on every response, so unknown is a blank row.
    """
    assert classify_model("laguna-xs-2.1:latest") == ModelClass.HEAVY
    assert classify_model("laguna-xs-2.1") == ModelClass.HEAVY
    assert classify_model("laguna-s-2.1") == ModelClass.HEAVY
    assert classify_model("gemma4:31b") == ModelClass.HEAVY
    assert classify_model("granite4.2:30b") == ModelClass.HEAVY
    assert classify_model("ornith-1.5:9b") == ModelClass.MID
    assert classify_model("ornith-1.5:35b") == ModelClass.HEAVY


def test_classify_local_gateway_lineup_fully_tagged():
    """Every model the local gateway serves must classify (never UNKNOWN),
    so compare/sweep tables don't show blanks."""
    gateway_models = [
        "cogito:3b",
        "deepseek-r1:7b",
        "deepseek-r1:14b",
        "dolphin3:8b",
        "dolphin3:latest",
        "functiongemma:latest",
        "gemma3:4b",
        "gemma4:12b",
        "gemma4:26b",
        "gemma4:e4b",
        "custom-agent:latest",
        "granite4.1:3b",
        "granite4.1:8b",
        "granite4.2:3b",
        "granite4.2:8b",
        "llama3.2:1b",
        "ministral-3:3b",
        "ministral-3:8b",
        "mistral:7b",
        "mistral-small3.2:24b",
        "phi4-mini:3.8b",
        "phi4-mini:latest",
        "phi4:latest",
        "phi4-reasoning:14b",
        "qwen2.5-coder:14b",
        "qwen2.5:1.5b",
        "qwen2.5:14b",
        "qwen2.5:3b",
        "qwen2.5:7b",
        "qwen3.5:0.8b",
        "qwen3.5:2b",
        "qwen3.5:4b",
        "qwen3.5:9b",
        "qwen3:1.7b",
        "qwen3:8b",
        "qwen3:14b",
        "qwen3:4b",
        "lfm2.5:8b",
        "mistral-nemo:12b",
        "mistral-small:24b",
        "nemotron-3-nano:4b",
        "phi4-mini-reasoning:3.8b",
        "qwen3.6:27b",
        "qwen3.6:35b-a3b",
        "qwen3.8:27b",
        "smollm2:1.7b",
    ]
    unknown = [m for m in gateway_models if classify_model(m) == ModelClass.UNKNOWN]
    assert unknown == [], f"unclassified gateway models: {unknown}"


def test_thinking_support_qwen3_5_family():
    """qwen3.5 models should be thinking-capable."""
    assert supports_thinking("qwen3.5:0.8b") is True
    assert supports_thinking("qwen3.5:2b") is True
    assert supports_thinking("qwen3.5:9b") is True
    assert supports_thinking("qwen3:8b") is True
    assert supports_thinking("qwen3.6:27b") is True
    assert supports_thinking("qwen3.8:27b") is True
    assert supports_thinking("phi4-mini-reasoning:3.8b") is True
    assert supports_thinking("gpt-oss:20b") is True
    assert supports_thinking("claude-fable-5") is True
    assert supports_thinking("granite4.2:3b") is True
    assert supports_thinking("granite4.2:8b") is True
    assert supports_thinking("gemma4:12b") is True
    assert supports_thinking("gemma4:e4b") is True
    assert supports_thinking("lfm2.5:8b") is True
    assert supports_thinking("muse-glimmer:30b") is True
    assert supports_thinking("nemotron-3.5-lightning:30b") is True
    assert supports_thinking("north-mini-code-1.0:latest") is True
    assert supports_thinking("nemotron-3-nano:4b") is False


def test_thinking_support_local_non_thinking_tags():
    """Ollama tags that do not advertise thinking must not get think levels.

    Sending think: "low" to mistral:7b is a 400. gemma3 is not gemma4.
    """
    assert supports_thinking("gemma3:4b") is False
    assert supports_thinking("mistral:7b") is False
    assert supports_thinking("phi4-mini:3.8b") is False
    assert supports_thinking("ministral-3:8b") is False


def test_ollama_think_levels_are_not_the_same_as_supports_thinking():
    """Native think: low/medium/high/max is a smaller set than CoT models.

    phi4-mini-reasoning 400s on any think field: "does not support thinking".
    CoT still arrives as <think> in the completion.
    """
    from atomics.benchmark.model_classes import (
        supports_ollama_think_field,
        supports_ollama_think_levels,
    )

    assert supports_ollama_think_levels("granite4.2:3b") is True
    assert supports_ollama_think_levels("gemma4:12b") is True
    assert supports_ollama_think_levels("gpt-oss:20b") is True
    assert supports_ollama_think_levels("qwen3.8:27b") is True
    assert supports_ollama_think_levels("lfm2.5:8b") is True
    assert supports_ollama_think_levels("muse-glimmer:30b") is True
    assert supports_ollama_think_levels("nemotron-3.5-lightning:30b") is True
    assert supports_ollama_think_levels("north-mini-code-1.0:latest") is True
    # Probed against Ollama: think "low" and think true both 200 with a
    # populated thinking field; think false returns the visible answer alone.
    assert supports_ollama_think_levels("laguna-xs-2.1:latest") is True
    assert supports_ollama_think_levels("laguna-s-2.1") is True
    # ornith honours a level (low spent 42 eval tokens, max spent 195) but
    # Ollama never fills the thinking field and the CoT carries no <think>
    # tags, so it cannot be split out of the answer. Levels on request, and
    # supports_thinking stays False below so nothing auto-enables it.
    assert supports_ollama_think_levels("ornith-1.5:9b") is True
    assert supports_ollama_think_levels("nemotron-3-nano:4b") is False
    assert supports_ollama_think_levels("phi4-mini-reasoning:3.8b") is False
    assert supports_ollama_think_levels("phi4-reasoning:14b") is False
    assert supports_ollama_think_levels("deepseek-r1:14b") is False
    assert supports_ollama_think_levels("mistral:7b") is False
    assert supports_ollama_think_field("qwen3.8:27b") is True
    assert supports_ollama_think_field("phi4-mini-reasoning:3.8b") is False
    assert supports_ollama_think_field("phi4-reasoning:14b") is False
    # Accepting a level is not a reason to turn thinking on by default: an
    # unstrippable CoT would land in the visible answer on every short fixture.
    assert supports_thinking("ornith-1.5:9b") is False
    # HF pulls keep the repo's capitalization and an hf.co/ prefix. Family
    # rules apply to that leaf, not only to a bare lowercase Ollama tag.
    hf_ornith = "hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q5_K_M"
    assert supports_ollama_think_levels(hf_ornith) is True
    assert supports_thinking(hf_ornith) is False
    assert supports_thinking("hf.co/org/Qwen3.8-27B:Q4_K_M") is True
    assert supports_ollama_think_field("hf.co/x/Phi4-mini-reasoning:3.8b") is False
    assert classify_model("hf.co/org/Laguna-XS-2.1:latest") == ModelClass.HEAVY
    # lfm3:1.7b probed on Ollama: think false returns the answer alone
    # (thinking field empty); think true and think "low" both fill the
    # thinking field and leave the answer in response, with no <think> tag.
    assert supports_thinking("lfm3:1.7b") is True
    assert supports_ollama_think_levels("lfm3:1.7b") is True
    assert supports_thinking("hf.co/org/LFM3-1.7B:Q4_K_M") is True
    assert supports_ollama_think_levels("hf.co/org/LFM3-1.7B:Q4_K_M") is True
    # Qwen4-9b-Preview did not load (unknown pre-tokenizer "qwen4").
    # nemotron-3.5-bolt:e4b did not init (dflash ctx_other). No generate,
    # so both stay off even though the size tag classifies.
    assert supports_thinking("Qwen4-9b-Preview") is False
    assert supports_ollama_think_levels("Qwen4-9b-Preview") is False
    assert supports_thinking("nemotron-3.5-bolt:e4b") is False
    assert supports_ollama_think_levels("nemotron-3.5-bolt:e4b") is False


def test_thinking_support_deepseek_r1_all_sizes():
    """All deepseek-r1 sizes should be thinking-capable."""
    assert supports_thinking("deepseek-r1:14b") is True
    assert supports_thinking("deepseek-r1:32b") is True
    assert supports_thinking("deepseek-r1:70b") is True


def test_thinking_support_phi4_not_thinking():
    """phi4 models don't use <think> tags."""
    assert supports_thinking("phi4-mini:3.8b") is False
    assert supports_thinking("phi4:14b") is False


def test_thinking_support_gemma3_not_thinking():
    """gemma3 does not advertise thinking. gemma4 does."""
    assert supports_thinking("gemma3:4b") is False
    assert supports_thinking("gemma3:12b") is False


def test_model_class_enum_values():
    assert ModelClass.LIGHT == "light"
    assert ModelClass.MID == "mid"
    assert ModelClass.HEAVY == "heavy"
    assert ModelClass.UNKNOWN == "unknown"


def test_classify_hyphen_sized_local_tags():
    assert classify_model("qwen-4b-stable:latest") == ModelClass.MID
    assert classify_model("qwen-4b-workhorse:latest") == ModelClass.MID
    assert classify_model("ornith-9b-stable:latest") == ModelClass.MID
    assert classify_model("ornith-9b:latest") == ModelClass.MID
    assert classify_model("brand-new-1.5b-instruct:latest") == ModelClass.LIGHT
    assert classify_model("brand-new-32b:q4_K_M") == ModelClass.HEAVY
    assert classify_model("brand-new-35b-a3b:latest") == ModelClass.HEAVY
    assert classify_model("custom-gate-0042b:latest") == ModelClass.UNKNOWN
    assert classify_model("release-2026b:latest") == ModelClass.UNKNOWN


def test_granite4_2_30b_and_gemma4_31b_registered():
    from atomics.benchmark.model_classes import MODEL_CLASS_MAP, THINKING_CAPABLE

    assert MODEL_CLASS_MAP["granite4.2:30b"] == ModelClass.HEAVY
    assert MODEL_CLASS_MAP["gemma4:31b"] == ModelClass.HEAVY
    assert "granite4.2:30b" in THINKING_CAPABLE
    assert "gemma4:31b" in THINKING_CAPABLE
