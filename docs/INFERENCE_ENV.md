# The `inference.env` Standard

A small, vendor-neutral control file that lets **any box describe the LLM
inference target it is wired to**, so that any tool or app on (or pointed at)
that box can self-configure without hardcoding hosts, models, or backends.

It is the single contract shared by:

- **producers** — anything that provisions a box (a bootstrapper, a CTF
  platform, a cloud-init script, an operator by hand) and *writes* the file;
- **consumers** — anything that runs inference or evaluates it (the `atomics`
  providers, the `brain/` ops scripts, a downstream agent service) and *reads*
  it.

The reference reader/resolver for this standard lives in
[`atomics/inference.py`](../atomics/inference.py).

---

## File location

Consumers search these paths in order (first hit wins):

1. `$INFERENCE_ENV` (explicit override)
2. `$BRAIN_ENV` (legacy override, still honored)
3. `/opt/agentic/inference.env`
4. `/etc/agentic/inference.env`

Recommended on-box placement: `/opt/agentic/inference.env`, owned `root:root`,
mode `0640`. In Kubernetes the same file becomes a ConfigMap consumed via
`envFrom`.

## Format

Plain `KEY=VALUE` lines (shell-sourceable, dotenv-compatible). `#` comment
lines and blanks are ignored. Values are **not** quoted by the reference
writer.

---

## Canonical schema

### Resolved fields (what to actually use)

| Key | Meaning | Example |
|-----|---------|---------|
| `INFERENCE_BACKEND` | wire dialect / provider name (see below) | `ollama` |
| `INFERENCE_URL` | endpoint base URL | `http://10.0.0.9:11434` |
| `INFERENCE_MODEL` | model tag the backend routes | `gemma3:4b` |
| `INFERENCE_THINK` | thinking-mode toggle (`true`/`false`) | `false` |
| `INFERENCE_API_KEY` | bearer token; empty for local gateways | `` |

### Intent fields (what was requested — optional)

| Key | Meaning |
|-----|---------|
| `INFERENCE_DIFFICULTY` | requested tier: `easy` \| `medium` \| `hard` |
| `INFERENCE_POOL` | requested endpoint pool name |

### Provenance fields (audit — optional)

| Key | Meaning |
|-----|---------|
| `INFERENCE_RESOLVED_AT` | ISO-8601 UTC timestamp the file was written |
| `INFERENCE_RESOLVED_BY` | who/what resolved it |

### Backend values

Canonical `INFERENCE_BACKEND` values are the `atomics` provider names:

`ollama` · `vllm` · `openai` · `claude` · `bedrock` · `brain-gateway`

`vllm` means **any local OpenAI-compatible gateway** (vLLM, LiteLLM,
llama.cpp server, llama-swap, Strata). `openai` means the **cloud** OpenAI
API. This distinction matters: a LAN gateway is `vllm`, not `openai`.
llama-swap and Strata report which model is loaded on `GET /v1/models`;
`atomics models --provider vllm` and `list_models` keep that state
(`loaded` / `standby`). Requesting a standby model is what swaps it in.
A keyed gateway needs a bearer on the CLI path, including
`atomics models --provider vllm`. `ATOMICS_VLLM_API_KEY` wins, including a
value backfilled from the OS keychain; otherwise `make_provider` and
inventory send `INFERENCE_API_KEY` from a vllm control file.
`provider_from_target` already sends `INFERENCE_API_KEY`.

---

## Legacy compatibility

Earlier `brain/` scripts wrote a different set of keys. The reference reader
**normalizes** them into the canonical schema, so old files keep working:

| Legacy key | Maps to |
|------------|---------|
| `INFERENCE_API=ollama` | `INFERENCE_BACKEND=ollama` |
| `INFERENCE_API=openai` | `INFERENCE_BACKEND=vllm` (local gateway semantics) |
| `OLLAMA_URL` | `INFERENCE_URL` (when backend resolves to ollama) |
| `OLLAMA_MODEL` | `INFERENCE_MODEL` |
| `OLLAMA_THINK` | `INFERENCE_THINK` |
| `OPENAI_BASE_URL` | `INFERENCE_URL` (when backend resolves to vllm/openai) |
| `OPENAI_MODEL` | `INFERENCE_MODEL` |
| `OPENAI_API_KEY` | `INFERENCE_API_KEY` |

Canonical `INFERENCE_*` keys always win over legacy keys when both are present.

---

## Example

```sh
# INTENT
INFERENCE_DIFFICULTY=easy
INFERENCE_POOL=local-gpu

# RESOLVED
INFERENCE_BACKEND=ollama
INFERENCE_URL=http://10.0.0.9:11434
INFERENCE_MODEL=gemma3:4b
INFERENCE_THINK=false
INFERENCE_API_KEY=

# PROVENANCE
INFERENCE_RESOLVED_AT=2026-06-06T17:00:00Z
INFERENCE_RESOLVED_BY=control-plane-resolver
```

## Consuming it from Python

```python
from atomics.inference import load_control_file, provider_from_target

target = load_control_file()          # searches the standard paths
provider = provider_from_target(target)   # an OllamaProvider/VllmProvider/...
```

If no control file is found, `load_control_file()` returns `None` and the
caller should fall back to its normal configuration (`AtomicsSettings`).

## How `atomics` uses it

`atomics doctor` reports whether a control file was found, and the
backend / URL / model it resolved. It never prints `INFERENCE_API_KEY`.
When `INFERENCE_BACKEND` is `vllm`, Next is `provider-test --provider
vllm --no-thinking` with `--vllm-host` / `-m` from the file, even if
Ollama is also reachable.

`atomics run --provider ollama` (and the other suites that go through
`make_provider`) fill `--ollama-host` / `--model` from the file when those
flags are omitted. Same for `--provider vllm` and `--vllm-host`.
`atomics models` fills the same host when `--host` / `--vllm-host` are
omitted.

Precedence, highest first:

1. Explicit CLI flags (`--ollama-host`, `--vllm-host`, `--model`)
2. `ATOMICS_OLLAMA_HOST` / `ATOMICS_OLLAMA_MODEL` / `ATOMICS_VLLM_HOST` /
   `ATOMICS_VLLM_MODEL` / `ATOMICS_VLLM_API_KEY`, including `.env`
3. OS keychain `ATOMICS_VLLM_API_KEY` via `load_settings()`, for the
   gateway bearer only
4. The control file, and only when `--provider` matches `INFERENCE_BACKEND`
   (`INFERENCE_API_KEY` fills a vllm bearer when the settings key is unset)
5. Built-in defaults (`http://localhost:11434`, `qwen2.5:7b`, …)

The provider name is never taken from the file. `atomics run` with no
`--provider` still uses Claude. A box wired to Ollama is
`atomics run --provider ollama`.

Ollama calls send `num_ctx` 8192 when the caller does not set a context.
Omitting it lets Ollama use the model's full window, which allocated a
52 GiB runner for `granite4.2:30b` on a 64 GiB machine. An explicit
context, including a larger window, still wins.
