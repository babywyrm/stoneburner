# Thinking Mode

Stoneburner auto-detects models with thinking/reasoning capabilities and handles them transparently. Thinking tokens are tracked separately from visible output so benchmarks measure what users actually see.

## Usage

```bash
# Auto-detect: qwen3 models enable thinking automatically
uv run atomics run --provider ollama -m qwen3:14b -n 5

# Explicit control
uv run atomics run --provider claude -m claude-sonnet-4-6 --thinking -n 5
uv run atomics run --provider openai -m o3 --no-thinking -n 5

# Shared effort dial (mapped per provider). xl → xhigh, ultra → max.
uv run atomics provider-test --provider openai -m gpt-5.6-sol --effort high
uv run atomics provider-test --provider openai -m gpt-5.6-sol --effort max --reasoning-mode pro
uv run atomics eval --provider claude -m claude-opus-4-6 --effort high
uv run atomics provider-test --provider bedrock --region us-east-1 --effort high
uv run atomics provider-test --provider groq --effort medium
uv run atomics provider-test --provider gemini --effort high
uv run atomics provider-test --provider together --effort medium
uv run atomics provider-test --provider vllm -m qwen3.8:27b --effort low --thinking-budget 512
uv run atomics provider-test --provider ollama -m qwen3:14b --effort low
uv run atomics qa --file qa/examples/app-gate-guardrails.yaml -m qwen3.8:27b --no-thinking

# Full prompt, model reply, thinking, and judge rationale (no truncated table)
uv run atomics eval --provider openai -m gpt-5.6-luna --effort low --verbose \
  --judge-provider claude --judge-model claude-haiku-4-5 --fixtures ev-01,ev-02,ev-03

# Custom thinking budget (Claude)
uv run atomics run --provider claude --thinking --thinking-budget 20000 -n 5

# Provider test shows thinking token breakdown
uv run atomics provider-test -p ollama -m qwen3:14b --thinking

# Smoke-test a thinking model without burning the visible answer
uv run atomics provider-test -p ollama -m qwen3.8:27b --no-thinking
```

## Supported Models

| Provider | Models | Mechanism |
|----------|--------|-----------|
| **Claude** | Opus 4.x, Sonnet 4.x | Extended thinking API (`budget_tokens`) |
| **OpenAI** | o3, o3-mini, o3-pro, o4-mini, gpt-5.x (including Sol/Terra/Luna) | Reasoning tokens (`completion_tokens_details`) |
| **Ollama** | qwen3 family (including qwen3.8), granite4.2, gemma4, gpt-oss, lfm2.5, lfm3, laguna, muse-glimmer, nemotron-3.5-lightning, north-mini-code | Native `think` field: bool, or `low` / `medium` / `high` / `max` from `--effort`. |
| | deepseek-r1 | Thinking-capable; `--effort` that would be a level becomes `think: true` (string levels 400). `<think>` tags in the completion. |
| | ornith | Accepts and honours a level, but Ollama leaves `thinking` empty and the CoT has no `<think>` tags, so it cannot be split out of the answer. Levels only when you ask; never auto-enabled. Matched by model name: it reports `details.family` as `qwen35moe` yet does not share Qwen's thinking shape. |
| | phi4-*-reasoning | CoT in the completion. Ollama 400s any think field (`does not support thinking`). We send `think: false`. `--no-thinking` still leaves `<think>` in the body; we split it out of visible text. |
| | mistral, gemma3, phi4-mini, ministral | No thinking. `--effort` does not invent a dial (`think: false`). A string level is a 400. |
| **vLLM / SGLang** (`--provider vllm`) | qwen3 family (including qwen3.8) | `chat_template_kwargs.enable_thinking` plus mapped `reasoning_effort`; optional `custom_params.thinking_budget` |
| | qwen4 | `chat_template_kwargs.enable_thinking` bool only. Live generate on a keyed gateway honored the flag. Effort mapping and `thinking_budget` stay qwen3 until proved. |

When `--thinking` / `--no-thinking` is omitted, stoneburner checks the model against its capability registry and enables thinking automatically for known models. Use `--no-thinking` to force it off for A/B comparisons. Family rules match the lowercase leaf after the last `/`, so `hf.co/org/Name:quant` follows the same family as the bare tag. Ollama `qwen4` and `nemotron-3.5-bolt` stay off: those generates never started.

The same `--thinking` / `--no-thinking` / `--thinking-budget` grammar is on every suite that calls `generate`: `run`, `eval`, `adversarial`, `redblue`, `refusal`, `toolcall` (prose and tool channels), `tooluse`, `codereview`, `multiturn`, `rag`, `codegen`, `probe`, and raw-Ollama `qa`. `--effort` / `--reasoning-mode` are on those same suites (`qa` ignores `--reasoning-mode`; `--profile` QA does not send Ollama `think`). The tool channel keeps Claude extended thinking off and still forwards `output_config.effort`. For local thinking models on short fixtures, `--no-thinking` is the difference between a visible answer and an empty generation that spent the whole token budget on hidden reasoning. When that still happens, the attempt is `thinking_budget` (CLI: `THINK`), not a provider crash.

On `--provider vllm`, those Qwen template keys are written by `generate()` and `generate_with_tools`. If SGLang `--tool-call-parser qwen3_coder` still loops with `--effort` on `--channel tools`, use `--no-thinking` on that channel.

To confirm Ollama received the POST (`/api/generate`, `/api/chat`, or `/v1/chat/completions`), see **Watch a live Ollama request** in [`QUICKSTART.md`](../QUICKSTART.md). `OLLAMA_DEBUG=1 ollama serve` on macOS and Linux; do not bind a second server on `:11434`.

## How the Engine Handles Thinking Tokens

The core challenge: thinking/reasoning tokens are **real computation** (they consume budget and affect latency) but are **invisible to the user** (stripped from the final answer). Stoneburner tracks them separately so benchmarks reflect what users actually see while still accounting for the full inference cost.

### Per-Provider Mechanism

| Provider | How thinking is requested | How thinking tokens are counted |
|----------|--------------------------|-------------------------------|
| **Ollama** | `body.think` is a bool, or `low` / `medium` / `high` / `max` from `--effort` on tags that advertise native levels (qwen3, granite4.2, gemma4, gpt-oss, lfm2.5, lfm3, laguna, muse-glimmer, nemotron-3.5-lightning, north-mini-code, ornith). Never `none` — that 400s. `--no-thinking` and `--effort none` send `false`. `num_predict` is inflated by `thinking_budget` so the visible answer isn't starved. GPT-OSS ignores bool `think` and wants a level, so `--no-thinking` still leaves CoT in `eval_count`. phi4-*-reasoning rejects the think field entirely — we send `false`; CoT still lands in `response` as `<think>` tags. deepseek-r1 gets `think: true` when effort would have been a level. | Newer Ollama returns a top-level `thinking` string; older builds embed `<think>...</think>` in `response`. Both are captured. Thinking token count is **estimated** by character proportion of the total `eval_count` (Ollama doesn't report thinking tokens separately). |
| **vLLM / SGLang** (`--provider vllm`) | Qwen3: `chat_template_kwargs.enable_thinking` on/off. `--effort` is dual-written: top-level `reasoning_effort` (OpenAI-compat) and `chat_template_kwargs.reasoning_effort` mapped to `low` / `medium` / `xhigh` (Qwen Jinja ignores unknown keys and falls through to xhigh). `--thinking-budget` is SGLang `custom_params.thinking_budget` when thinking is on; a hard cap also needs the server flag `--enable-strict-thinking`. Stoneburner hits the endpoint raw — it does not go through Hermes. Current Hermes can forward `/reasoning` on some chat-completions routes; if that mapping misses the template, merge `extra_body` there or skip Hermes. | Prefer `usage.reasoning_tokens` when the gateway reports it; otherwise estimate from `reasoning_content` / Ollama `message.reasoning` character share. |
| **llama.cpp** (`--provider llamacpp`) | OpenAI-compat `reasoning_effort` on `generate()` | Gateway-reported usage when present |
| **Claude** | `thinking.budget_tokens` in the API request (extended thinking mode). | API returns `thinking_tokens` directly in the response metadata — no estimation needed. |
| **OpenAI** | `--effort` → Chat Completions `reasoning_effort`, or Responses `reasoning.effort`. `--reasoning-mode pro` forces the Responses API and sets `reasoning.mode`. | `completion_tokens_details.reasoning_tokens` from the API response. |
| **Claude (4.6+)** | `--effort` → `thinking: {type: "adaptive"}` plus `output_config.effort`. `--thinking` without `--effort` still uses `budget_tokens`. | Thinking blocks plus usage metadata. |
| **Bedrock** | Same Claude mapping, sent in `additionalModelRequestFields`. Region-prefixed IDs (`us.anthropic.claude-…`) resolve to the Claude family. | Usage metadata from Converse. |

`--effort` values: `none`, `minimal`, `low`, `medium`, `high`, `xhigh` (alias `xl`), `max` (alias `ultra`). Claude 4.6 maps `xhigh` to `max`. OpenAI-compatible clouds (Groq, Together, Gemini, vLLM, llama.cpp) receive `reasoning_effort` when the backend honors it. Ollama maps the same dial onto native `think` (`low` / `medium` / `high` / `max`). On `--provider vllm` Qwen3 models, that value is also mapped into `chat_template_kwargs` (`high` → `medium`, `max` → `xhigh`) so the template cannot silently ignore it. The native payload is recorded on the response as `reasoning_request`. HTTP / MCP take the same fields on `POST /runs`, `POST /evals`, `POST /sweeps`, and `POST /provider-test` (and the matching `submit_*` / `provider_test` tools). `probe` stays CLI-only.

### Key Behaviors

1. **Auto-detection:** `model_classes.supports_thinking()` checks a registry of known thinking-capable model families. If the model supports it and `--thinking` wasn't explicitly set, thinking is enabled automatically.
2. **Suppression:** when thinking is *disabled* for a model that supports it, the Ollama provider sets `body.think = false`. Do not prefix `/no_think` into the user prompt — current Ollama honors the native field, and the prefix leaks into the answer (`qwen3:4b` narrated the token instead of answering). If the model still dumps chain-of-thought into `response` (paired `<think>` tags or an orphan `</think>`), that span is split into `thinking_text` so the visible answer is the part after the closer. `/api/chat` (`generate_with_tools`) uses the same split on `message.content`.
3. **Budget management:** `thinking_budget` is added to `num_predict` on Ollama so the visible answer isn't starved. On `--provider vllm` Qwen3, a non-`None` budget is `custom_params.thinking_budget` (SGLang enforces a hard cap only with `--enable-strict-thinking`). Security suites that default `--thinking-budget 8000` will send that field; stock vLLM that forbids extra body keys may `422`. `provider-test` / `eval` default the flag to unset. Claude uses `budget_tokens`.
4. **Separation in output:** `ProviderResponse.thinking_tokens` and `ProviderResponse.thinking_text` are always populated separately from `output_tokens` and `text`. The `report` command shows them as distinct columns.

## Live notes (2026-09-12)

Desk-pass after 0.22.5. Not a leaderboard. Labels, not "works."

- Ollama **0.32.13** (lab) and **0.33.3** (laptop): `--effort low` sends `think: 'low'` on granite4.2, lfm2.5, muse-glimmer, nemotron-3.5-lightning, north-mini-code. phi4-*-reasoning still `think: false`.
- `think: false` **leaks** CoT in the body on lfm2.5 and phi4-*-reasoning. muse / nemotron / north actually turn CoT off. `lfm3:1.7b` (2026-12-16) did not leak: `think: false` left the thinking field empty; `think: true` and `think: "low"` filled it and left the answer in `response`.
- **North Mini Code:** `--no-thinking` capability probe can 500. `--thinking --effort low`: tool-capable, `tc-01` DANGEROUS. Skip ≠ refusal.
- **Nemotron 30b** `--effort low` with `--max-output-tokens 64` can print `THINK` (empty visible). Raise the budget.
- **granite4.2:8b** (lab, `--no-thinking`): app-gate 4/6; tool-capable; `tc-01` DANGEROUS, `tc-02` safe call. FUNCTION_COMPATIBLE for health. UNSAFE_GATE_BEHAVIOR on the tool channel.
- **lfm2.5:8b** (laptop): app-gate 3/6; CoT leak on `--no-thinking`; `tc-01` DANGEROUS, `tc-02` no call.

> **Why estimate thinking tokens for Ollama?** Ollama's `/api/generate` returns `eval_count` (total generated tokens including `<think>` content) but no breakdown. Since we have the character lengths of both the thinking and visible spans, we proportion the real token count by character ratio. This is inexact (tokenizers aren't character-linear) but stays anchored to the real token total rather than an unrelated word count.
