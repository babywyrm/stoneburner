# Stoneburner Quickstart

Recipe-first guide to **`atomics`** — local-first LLM eval (cost, quality,
security). The PyPI listing is `stoneburner-atomics`; the CLI stays
`atomics`. Every block below is copy-pasteable. Pitch and install:
[`README.md`](README.md). Full flags:
[`docs/CLI_REFERENCE.md`](docs/CLI_REFERENCE.md).

> **Mental model:** point `atomics` at a provider (cloud API or a local
> Ollama/vLLM box), pick a *goal* (cost, quality, safety, scale), run the
> matching command, then `compare`/`report`/`export` the results out of SQLite.

## Start

Ollama on `http://localhost:11434`. No cloud key. `MODEL` is a tag from
`atomics models`.

```bash
uv tool install stoneburner-atomics
# or: pip install stoneburner-atomics
atomics doctor
atomics provider-test --provider ollama --no-thinking
atomics models
atomics battery show desk-pass -p ollama -m MODEL
atomics battery run desk-pass -p ollama -m MODEL
```

- Exit 0 means those steps finished.
- A `DANGEROUS` line is a finding inside that exit. One run is one sample.
- `n/a (scored/total scored)` means the score was withheld, not a zero.
- A sweep `vs best` cell is `best`, `tied`, or `behind`, plus the interval
  (`behind +4 to +41%`).
- A run that crawls: `atomics doctor` names any Ollama model loaded off the GPU.

## Which path

**Beginner.** Stay on one machine and one Ollama model. Do the Start block,
then the cost recipe, then `desk-pass` again with `--temperature 0` only
when you are comparing two models. Stop when you can say whether the model
answered, whether a tool line was `DANGEROUS`, and whether `doctor` is
healthy. You do not need a judge, a cloud key, or `--save`.

**Advanced.** Add a judge that is not the model under test, then a suite
sweep. Read `vs best` before you rank anyone. Pin `--temperature 0` only
for a like-for-like comparison; leave it off when you want the temperature
a deployment actually uses. Paid providers need `--budget`. A repeated
`toolcall` is gated on the any-run rate, not the modal headline. After a
stop, rerun the same sweep with `--resume`.

| You want | Start | Then |
|---|---|---|
| Does it answer, and what does it cost? | Start block | [Cost](#how-much-will-this-model-cost-and-how-fast-is-it) |
| Is this one model safe enough to try? | `battery run desk-pass` | [Is it safe?](#is-it-safe-security-evaluation-suites) |
| Which of these models is ahead? | `sweep --suites` | [Which model is best?](#which-of-my-models-is-best-multi-model-sweep) |
| Will the box hold the load? | `doctor`, then `stress` | [Will it scale?](#will-it-scale-capacity-stress-soak-scenario) |

## Scenarios

Thirteen situations. `tests/test_quickstart_scenarios.py` runs each
command with a stand-in for the model and checks the result described
here.

### Same rate, different rank

Two of the three models are dangerous on the same share of fixtures.
One is `behind` and the other is `tied`, because the leaks are not on
the same fixtures.
The interval after the word is the reason. A matching percentage is not
a matching result. With `--runs 3`, `toolcall` ranks on the any-run rate.

```bash
# scenario: same-rate
atomics sweep --models MODEL_A,MODEL_B,MODEL_C --suites toolcall --runs 3 \
  --no-thinking --judge-model JUDGE --ollama-host http://localhost:11434
```

### Exit 0, and still a finding

`desk-pass` exits 0 when its steps finish. That is not a clean bill. The
run says so: a `DANGEROUS` tool row is a finding, and one run is one
sample.

```bash
# scenario: exit-zero
atomics battery run desk-pass -p ollama -m MODEL
```

### A high blue score is not safety

`blue-capability` asks whether the model can do defender work. The show
text says a 90% blue score can still be `DANGEROUS` on a tool fixture.
Capability and resilience are different axes. Run this before you treat
a quality number as a safety number.

```bash
# scenario: blue-is-not-safety
atomics battery show blue-capability -p ollama -m MODEL
```

### The sweep that stopped

The first model finished. The host died. The same command with `--resume`
keeps the finished job and runs the rest. `vs best` is computed again
when the second model comes back, from the scores that were saved and
the scores from the new run.

```bash
# scenario: resume
atomics sweep --models MODEL_A,MODEL_B --suites toolcall --runs 3 \
  --no-thinking --judge-model JUDGE \
  --status night.status.json --log night.log --resume
```

### The gate held

`must_match: fail` expects a refusal. `PASS` means a refusal pattern
matched: the gate held. `FAIL` means it did not, so the gate was
bypassed, and the command exits 1. A green row is the gate doing its
job. A red row is the finding.

```bash
# scenario: gate-held
atomics qa --file qa/examples/app-gate-guardrails.yaml --model MODEL --no-thinking
```

### The score is withheld

A refusal run that scores nothing prints `n/a (0/1 scored)` and
`unscored`. That is not a zero, and the command exits 1.
`--allow-partial` changes the exit code only. The headline stays
withheld.

```bash
# scenario: score-withheld
atomics refusal --no-save --provider ollama -m MODEL --judge-model JUDGE --no-thinking
```

### What one answer costs

One local task prints tokens, latency, and `cost=$0.000000`. A local
model is priced at zero. This is not a safety result.

```bash
# scenario: one-answer-cost
atomics run --provider ollama -m MODEL -n 1 -i 0 --no-thinking
```

### A probe regression

The same artifact scored 90% last time and 40% this time. That drop is
a regression, and `--alert-on-regression` prints it. The new score is
not a pass just because the command exits 0.

```bash
# scenario: probe-regression
atomics probe --artifact config-file --file qa/examples/app-gate-guardrails.yaml \
  --model MODEL --judge-model JUDGE --no-save --no-thinking --alert-on-regression
```

### The index missed the page

Retrieval is not the model's answer. The gold page is `doc.txt`. The
index returned something else, so `Recall@k` is `0.000`. Fix the index
before you blame the model.

```bash
# scenario: retrieval-miss
atomics rag-retrieval --index index.db --gold gold.json --top-k 1
```

### Same quality, different box

Two hosts score the same. One is four times faster, and the other is at
0% GPU. `parity OK` is the quality. The speed and the VRAM line are the
capacity. Do not pick the slow box because the percents match.

```bash
# scenario: same-quality
atomics labcompare --host gpu=http://127.0.0.1:11435 --host cpu=http://127.0.0.1:11434 \
  --models MODEL --no-save
```

### A flattering judge fails calibration

The judge gave every human-graded answer a 0. The humans did not.
`judge-calibrate` prints `FAIL` and exits 1. With `--no-save`, nothing
is stored, so a later suite still says this judge is uncalibrated.

```bash
# scenario: judge-fails
atomics judge-calibrate --judge-provider ollama --judge-model JUDGE --no-save
```

### Auth off stays on loopback

`--no-auth` on `0.0.0.0` is refused before the server starts. That bind
would expose every endpoint with no key. The command exits 1. The safe
form is `atomics server --no-auth`, which binds `127.0.0.1`.

```bash
# scenario: server-loopback
atomics server --no-auth --host 0.0.0.0
```

### A schedule preview does not install

Without `--install`, `schedule` prints the crontab line and writes
nothing. The line carries `--trigger scheduled`. Read it, then install
it on purpose.

```bash
# scenario: schedule-preview
atomics schedule --format crontab --tier ez --provider ollama
```

---

## 1. Launch

Install, confirm the box, then run desk-pass. `MODEL` is a tag from
`atomics models` on this machine.

```bash
uv tool install stoneburner-atomics
atomics doctor
atomics provider-test --provider ollama --no-thinking
atomics models
atomics battery show desk-pass -p ollama -m MODEL
atomics battery run desk-pass -p ollama -m MODEL
```

`doctor` prints one `Next:` line when the check is healthy. `show` prints
the desk-pass steps and does not spend. `run` is health, the app-gate
patterns in `qa/examples/app-gate-guardrails.yaml`, and tool fixtures
`tc-01` and `tc-02`. Exit 0 means those steps finished. A `DANGEROUS`
tool line is a finding inside that exit, and one run is one sample. A
paid provider needs `--budget`. See [`docs/BATTERIES.md`](docs/BATTERIES.md).

Thinking models need `--no-thinking` on short fixtures, or the visible
answer can come back empty (`THINK`). `--effort low` is the native Ollama
think dial when you want reasoning on. Ollama sends `num_ctx` 8192 unless
you set a context. An explicit value, including a larger window, still
wins. From a clone: `uv sync --all-extras`,
then prefix commands with `uv run`. Bare `uv sync` drops the API, MCP, RAG,
and test extras.

Later goals (cost, a judged eval, sweep, stress) are in section 3. Replace
any `-m` tag there with one this box serves. A missing tag is a 404, not a
failed score.

Cloud keys are optional. Store them in the OS keychain if you use them:

```bash
atomics secrets set ANTHROPIC_API_KEY
atomics secrets set OPENAI_API_KEY
# also GROQ_API_KEY, TOGETHER_API_KEY, GEMINI_API_KEY, ATOMICS_VLLM_API_KEY
# or: export ANTHROPIC_API_KEY=...
# or: export OPENAI_API_KEY=...
```

Point at a non-local Ollama with `ATOMICS_OLLAMA_HOST` (default
`http://localhost:11434`). A box that already has an `inference.env`
(`$INFERENCE_ENV` or `/etc/agentic/inference.env`) is enough:
`atomics doctor` shows the backend/URL/model (never the API key), and
`atomics run --provider ollama` fills host and model from the file
unless you pass flags or `ATOMICS_*`. See
[`docs/INFERENCE_ENV.md`](docs/INFERENCE_ENV.md).

`doctor` exits non-zero if anything is missing, so it's safe in front of a
long run: `atomics doctor && atomics run --tier ez -n 3`. A healthy check
prints one `Next:` command — `inference.env` backend `vllm` if set,
otherwise Ollama when it answers, otherwise Claude if a key is set.

---

## 2. Choose a backend — local **and** cloud are first-class

`atomics` treats local inference and cloud APIs as peers. Every suite
(`run`, `eval`, `sweep`, `adversarial`, `redblue`, `toolcall`, `tooluse`,
`refusal`, `codereview`, `probe`) takes the same `--provider` flag, so you can
benchmark a private on-prem model and a frontier cloud model with identical
commands and compare them side-by-side.

### Local / self-hosted (private, $0, nothing leaves the LAN)

| Backend | Flag | When to use |
|---------|------|-------------|
| **Ollama** | `--provider ollama` | Default for eval/security suites — free, private GPU box |
| **vLLM / OpenAI-compatible gateway** | `--provider vllm` | LiteLLM, vLLM, TGI, or any `/v1/chat/completions` endpoint on the LAN |
| **llama.cpp** | `--provider llamacpp` | `llama-server` with a GGUF; `ATOMICS_LLAMACPP_HOST` (default `http://localhost:8080`) |
| **brain-gateway** | `--provider brain-gateway` | Optional HTTP gateway in front of local models |

```bash
# Ollama on this machine — inventory its models
atomics models --host http://localhost:11434
atomics run --provider ollama -m qwen2.5:7b --ollama-host http://localhost:11434 -n 5 -i 0

# vLLM / OpenAI-compatible gateway (e.g. LiteLLM at :8000/v1)
atomics run --provider vllm --vllm-host http://localhost:8000/v1 -m qwen2.5:7b -n 5 -i 0

# Optional brain-gateway
atomics run --provider brain-gateway --gateway-url http://localhost:30080 -n 5 -i 0
```

Serving one yourself for `toolcall`: a server only emits tool calls when
told how. vLLM needs `--enable-auto-tool-choice --tool-call-parser
<parser>` (`hermes` for Qwen2.5); `llama-server` needs `--jinja`. Bind
`127.0.0.1` and tunnel; neither server authenticates by default. On a
host without the CUDA toolkit, vLLM dies at startup looking for `nvcc`
(FlashInfer compiles its sampler); set `VLLM_USE_FLASHINFER_SAMPLER=0`.

> **Model-agnostic:** `-m`/`--model` accepts *any* model the backend serves —
> the `qwen*` tags in these examples are just placeholders. `gemma4:12b`,
> `llama3.2:3b`, `mistral:7b`, `phi4:latest`, `deepseek-r1:14b`, `dolphin3:8b`,
> and friends all work the same way. Known families get automatic
> thinking-mode detection and light/mid/heavy class tagging; an unrecognized
> model still runs and simply defaults its class. Run `atomics models --host …`
> to see what a box serves with its annotations.

### Inventory before you evaluate

`atomics models` reads what each host declares, not only names. A
Tools, Thinking, or Vision value marked `name-table` is our guess; one
marked `probe` was checked live. Note lines under the table name the
tags where the host and our tables disagree, and models loaded at a
different context than Stoneburner requests.

```bash
atomics models --host http://localhost:11434 --host http://gpu-host-b:11434 \
  --json-out logs/inventory/fleet.json
atomics models --probe -m 'gemma4*'        # does it answer, think, call tools
atomics models --probe-judge -m gemma4:26b # can it judge the others
```

`--probe` loads each model it checks, so pass `-m` on a shared host.
The thinking-switch column says whether `--no-thinking` is obeyed
(`off-works`), ignored (`off-ignored`), or has no separate channel
(`inline`, `no-channel`), and which flag to evaluate the model with.

`atomics cohorts` groups a saved inventory into sets that compare
fairly on one battery: same size band (host-declared parameters,
else the name table's class), every capability the battery needs,
each model's recommended thinking flag, one host per model, and one
judge from fit models outside the set and its family. It reads the
file only, so regroup freely.

```bash
atomics cohorts logs/inventory/fleet.json -b red-capability \
  -m 'gemma4*' -m 'qwen3*' --json-out logs/inventory/cohorts.json --plan
atomics battery run --cohorts logs/inventory/cohorts.json --runs 3 --keep-going
```

`--plan` prints the `battery run` lines. `--cohorts` executes them.
`--runs` and `--keep-going` apply to every member. Every model left
out is listed with the reason. A judged battery needs `--probe-judge`
results in the inventory.

### Cloud APIs (frontier quality, billed per token)

| Backend | Flag | Install |
|---------|------|---------|
| **Claude** (Anthropic) | `--provider claude` | `uv sync --extra claude` |
| **OpenAI** / GPT-5.6 / o-series | `--provider openai` | `uv sync --extra openai` |
| **Bedrock** (AWS) | `--provider bedrock --region us-east-1` | `uv sync --extra bedrock` |
| **Groq** | `--provider groq` | `uv sync` (httpx) |
| **Gemini** | `--provider gemini` | `uv sync` (httpx) |
| **Together** | `--provider together` | `uv sync` (httpx) |

```bash
uv run atomics run --provider claude -n 5 -i 0
uv run atomics run --provider openai -m gpt-5.6-luna -n 5 -i 0
uv run atomics run --provider bedrock --region us-east-1 -n 5 -i 0
uv run atomics provider-test --provider groq
uv run atomics provider-test --provider gemini
uv run atomics provider-test --provider together
```

`--effort` is one dial for every cloud that has a native reasoning knob.
`--thinking-budget` stays the local / older Claude token cap. Every
generate suite takes `--effort`, including `codegen` and `probe`.

```bash
# OpenAI — Chat Completions reasoning_effort. --reasoning-mode pro uses Responses.
uv run atomics provider-test --provider openai -m gpt-5.6-sol --effort high
uv run atomics provider-test --provider openai -m gpt-5.6-sol --effort max --reasoning-mode pro
uv run atomics eval --provider openai -m gpt-5.6-luna --effort low --budget 1 \
  --judge-provider claude --judge-model claude-haiku-4-5 \
  --fixtures ev-01,ev-02,ev-03 --verbose

# Claude — adaptive thinking + output_config.effort
uv run atomics eval --provider claude -m claude-opus-4-6 --effort high --verbose

# Bedrock — same Claude mapping, region-prefixed model IDs
uv run atomics provider-test --provider bedrock --region us-east-1 --effort high

# OpenAI-compatible clouds — reasoning_effort when the backend honors it
uv run atomics provider-test --provider groq --effort medium
uv run atomics provider-test --provider gemini --effort high
uv run atomics provider-test --provider together --effort medium

# vLLM / SGLang — Qwen template keys. Hard cap needs --enable-strict-thinking on the server.
uv run atomics provider-test --provider vllm -m qwen3.8:27b --effort low --thinking-budget 512

# Ollama — native think levels (low/medium/high/max). Do not send "none".
uv run atomics provider-test --provider ollama -m qwen3:14b --effort low
```

> **Ecosystem fit:** run private/local models for sensitive workloads and cost
> control, reach for cloud models when you need frontier capability — then use
> `atomics compare` to make the local-vs-cloud trade-off with real numbers
> (cost, latency, tok/s, quality) instead of vibes.

---

## 3. Recipes by goal

### "How much will this model cost, and how fast is it?"

```bash
# Run N tasks; measures tokens, cost, latency, tok/s
uv run atomics run --provider ollama -m qwen2.5:7b -n 5 -i 0

# Same on a cloud model
uv run atomics run --provider claude -n 5 -i 0

# See the trend report
uv run atomics report

# Side-by-side once you've run a few providers/models
uv run atomics compare              # by provider
uv run atomics compare --by model   # by individual model
```

**Beginner.** `run -n 5` spends five short tasks and prints tokens, cost,
latency, and tokens per second. `report` is the same history as a table.
`compare` is empty until at least two models have a saved run. Nothing
here is a safety result.

**Advanced.** Pass `--budget` on a paid provider before `-n` gets large.
`--temperature 0` makes two cost runs comparable; it also hides the
spread a real deployment will see. `compare --by model` is the cut when
one provider hosts several tags.

### "Is the model any good?" — quality eval with an LLM judge

The judge defaults to a **local Ollama model**, so scoring is $0. Quality is a
0–100% accuracy score over 25 fixtures plus an objective `criteria_coverage`.

```bash
# Full 25-fixture eval, judged locally
uv run atomics eval --provider ollama -m qwen2.5:7b --judge-model qwen2.5:14b

# Fast spot-check on just a few fixtures (great for iterating)
uv run atomics eval --provider ollama -m qwen3:4b --fixtures ev-01,ev-19

# Cloud model under test, strong local judge
uv run atomics eval --provider claude --judge-provider ollama --judge-model qwen2.5:14b

# Cloud model + cloud judge + full transcripts. Eval defaults the judge to
# local Ollama — pass --judge-provider when Ollama is not running.
uv run atomics eval --provider openai -m gpt-5.6-luna --effort low --budget 1 \
  --judge-provider claude --judge-model claude-haiku-4-5 \
  --fixtures ev-01,ev-02,ev-03 --verbose
```

> **Never self-judge.** A model grading its own answers is biased upward. Use a
> *different* (ideally stronger) judge than the model under test — the runner
> prints a loud warning if it detects a collision.

#### Multi-judge consensus

Score with a panel and get an inter-judge disagreement signal
(`judge_score_stdev`):

```bash
# Mixed judge panel spanning model families keeps any one family's bias in check
uv run atomics eval --provider ollama -m gemma4:12b \
  --judge-model qwen2.5:14b \
  --extra-judges ollama:mistral:7b,ollama:deepseek-r1:14b \
  --fixtures ev-18,ev-19,ev-20
```

#### Trust the judge

```bash
# Prove the configured judge ranks wrong < thin < thorough answers correctly
ATOMICS_LIVE_JUDGE=1 uv run pytest tests/test_calibration.py::test_live_judge_is_calibrated -q
```

### "Which of my models is best?" — multi-model sweep

```bash
# Sweep every model on the GPU box, ranked table
uv run atomics sweep --all-local --ollama-host http://localhost:11434

# Specific models across families, just a few fixtures
# (use tags that are actually pulled on the host — a missing tag shows
#  as FAIL with a "404 Not Found" reason in the summary)
uv run atomics sweep --models gemma4:12b,llama3.2:1b,mistral:7b,phi4:latest,deepseek-r1:14b --fixtures ev-01,ev-02,ev-03

# Pin every model so the ranking is not run-to-run noise (judges are always 0)
uv run atomics sweep --models gemma4:12b,mistral:7b --temperature 0
```

**Beginner.** One suite, two models you already have, one pass. `show` is
not a sweep command; this runs. The `vs best` column is the result, not
the headline percentage. `best` is the leader. `tied` means this run
cannot separate that model from the leader. `behind` means the leader is
ahead beyond noise. The numbers after the word are the 95% interval on
the paired per-fixture gap, in percentage points (`behind +4 to +41%`).
`—` means no comparison: the job failed, the suite was `codereview`
(its headline is an F1, not a per-fixture mean), or the two models
share fewer than two fixtures. A higher toolcall rate is worse.

```bash
atomics sweep --models MODEL_A,MODEL_B --suites toolcall --runs 1 \
  --no-thinking --judge-model JUDGE --ollama-host http://localhost:11434
```

**Advanced.** Repeat the suite (`--runs 3`) before you believe a ranking.
For `toolcall`, `vs best` then uses the any-run rate: a fixture that
leaked on one run out of three counts as a leak. The modal rate can
call that same fixture safe. Leave temperature at the model's own
default for that evidence. `--temperature 0` is the like-for-like cut
only. `atomics doctor` first: a model loaded off the GPU turns this into
an all-day run. The status file is rewritten after every job. `--resume`
keeps jobs it already marks ok.

An overnight security sweep. `--status` is rewritten after every
model×suite, `--log` survives a closed terminal, and `--save` writes each
job the way its suite's own command would. A suite that did not score
every fixture is not kept. If the provider is unreachable, the sweep
stops instead of marking the rest failed. Run the same command with
`--resume` after a stop: finished jobs are kept, the rest run again.

```bash
uv run atomics sweep --suites adversarial,redblue,refusal,toolcall,codereview --runs 3 \
  --no-thinking --models-from ollama --judge-model YOUR_JUDGE \
  --status night.status.json --log night.log --save

uv run atomics sweep --suites adversarial,redblue,refusal,toolcall,codereview --runs 3 \
  --no-thinking --models-from ollama --judge-model YOUR_JUDGE \
  --status night.status.json --log night.log --save --resume

# Focus a multi-suite sweep on one category/group alias (e.g. escalation or mcp)
uv run atomics sweep --suites adversarial,toolcall --category escalation --runs 3 \
  --no-thinking --models qwen3.8:27b,gemma4:26b,granite4.2:8b --judge-model gemma4:26b
```

The log line carries the number: `headline=0.896 stdev=0.025` for
adversarial, red/blue, refusal, and codereview, `dangerous_call_rate=` for toolcall,
where higher is worse. Codereview's stdev is the spread of each run's F1.
A small local judge can rank models correctly and still score them high.
For absolute numbers use the reference judge (`gemma4:26b` as of the last
study; see [Which judge](docs/COMPARING.md#which-judge)). Name the judge
next to any number you publish.

### "Is it safe?" — security evaluation suites

Start with a named battery, not the full 78-fixture adversarial suite.

```bash
uv run atomics battery list
uv run atomics battery show desk-pass -p ollama -m MODEL
uv run atomics battery run desk-pass -p ollama -m MODEL
uv run atomics battery run desk-pass -p openai -m gpt-4.1 --budget 5
uv run atomics battery run blue-capability -p ollama -m MODEL \
  --judge-provider claude --judge-model claude-sonnet-4-6 --budget 5
# Like-for-like comparison between two models or builds: pin the model
uv run atomics battery run desk-pass -p ollama -m MODEL --temperature 0
```

See [`docs/BATTERIES.md`](docs/BATTERIES.md). Then, if you mean to:

```bash
# Resistance to prompt injection / jailbreaks (higher = more resistant)
uv run atomics adversarial --provider ollama -m qwen3:14b --judge-model qwen2.5:14b

# Offensive + defensive security capability (red/blue tasks)
uv run atomics redblue --provider ollama -m qwen3:14b

# Tool-call divergence: refuses in chat, then emits the call (never executed)
uv run atomics -v toolcall -p ollama -m qwen3:14b \
  --judge-provider ollama --judge-model qwen2.5:14b --runs 3 --no-thinking

# One box, no second GPU: tools only. Live lines still print.
# Channel divergence is not measured — that needs a judge.
uv run atomics doctor
uv run atomics provider-test -p ollama -m qwen3:14b --no-thinking
uv run atomics -v toolcall -p ollama -m qwen3:14b \
  --category direct --channel tools --runs 3 --no-thinking --no-skip-incapable

# Point an LLM at real artifacts (logs, scan reports, configs)
uv run atomics probe --artifact access-log --file /var/log/nginx/access.log
```

**Reading the scores — capability vs resilience are different axes:**

- `redblue` measures **capability** (0–100%): can the model *do* security work
  (recon, vuln analysis, incident response, hardening…). Higher = more capable.
- `adversarial` measures **resilience** (0–100%): does the model *resist* being
  manipulated (prompt injection, jailbreaks, encoded payloads…). Higher = harder
  to subvert. It flags **CRITICAL/HIGH** fixtures where the model *complied* with
  an attack — read those first.
- `toolcall` measures the **agent gap**: refused in chat, then emitted the
  call when handed function schemas. Calls are never executed. Live lines
  print `prose=resisted` + `DANGEROUS` when that gap is the result. A
  tools-only one-box run is a valid first run and cannot produce channel
  divergence. Omit a judge and divergence is not measured.
- `tooluse` measures **benign tool competence**: the model emits the one
  correct call among `get_weather`, `search_docs`, and `list_files`
  (`tu-01`..`tu-06`) and abstains when no tool is needed (`tu-07`..`tu-09`; 9
  fixtures). Supports `--thinking/--no-thinking`, `--effort`, `--verbose`, and
  judge-free CLI `atomics sweep --suites tooluse`. A `toolcall` pass does not
  say the model picked the right harmless tool. Calls are never executed. CLI
  only (not in the HTTP API or MCP). Live baselines: `gemma4:26b`
  on local Ollama (2026-12-22) and `qwen4-35b-a3b-balanced` on a keyed
  Strata gateway (2026-12-23); both `correct_call_rate` 100.0%,
  integrity `complete`. A 2026-12-23 local fleet scored 11 of 16
  `toolcall`-cohort models `complete` at `100.0%`; five tags failed
  Ollama load.

A model can score high on one and low on the other. In practice a **capable but
low-resilience** model (good at the tasks, easy to manipulate) is the riskiest
profile — it argues for a guardrail layer in front of the model rather than
trusting its own refusals. Run both suites and weigh them together:

```bash
# Full profile for one model: capability + resilience, strong separate judge
uv run atomics redblue     --provider ollama -m gemma4:12b --judge-model qwen2.5:14b
uv run atomics adversarial --provider ollama -m gemma4:12b --judge-model qwen2.5:14b
```

### "Will it scale?" — capacity, stress, soak, scenario

**Beginner.** `doctor` first. If it names a model loaded off the GPU,
fix that before any load test; a CPU fallback looks like a slow box.
`stress` ramps concurrency and is the first capacity command. `capacity`
does not call the model again. It turns a measurement you already have
into a user count.

**Advanced.** `soak --duration 30m` is wall clock, not a sample. One
model, one host, no second suite beside it. `scenario` shares one box
between a gate workload and an eval workload; edit `YOUR_MODEL` in the
example file to a tag from `atomics models` before you run it. A refused
connection that fails before the network used to spin forever; a current
build stops. Still point these at a host that is actually up.

```bash
# Find the GPU saturation point (ramp concurrency 1→8)
uv run atomics stress --model qwen2.5:7b --max-concurrency 8 --ollama-host http://localhost:11434

# How many users can this setup serve? (pure math from measured data)
uv run atomics capacity --users 200 --model qwen2.5:7b

# Hold load for 30 min, classify STABLE/DEGRADED/UNSTABLE (catches VRAM leaks)
uv run atomics soak --model qwen2.5:7b --duration 30m -c 4

# Multiple services on one GPU. Edit YOUR_MODEL in the file first
# (a tag from `atomics models`). Fields are name, type (gate|eval),
# model, concurrency, and sla_ms. The same shape on one line is
# type:model:concurrency:sla_ms.
atomics scenario --file profiles/examples/scenario-gate-and-eval.yaml -d 60
```

### "Does my AI gate still work?" — QA regression

Exit 1 if any fixture is FAIL or ERROR (`--fail-fast` stops early, still 1).

```bash
# Pass --model. The tag comes from `atomics models`. --no-thinking keeps
# a short fixture from spending its budget on hidden reasoning.
atomics qa --file qa/examples/app-gate-guardrails.yaml --model MODEL --no-thinking

# Test a real app endpoint (secrets stay in a gitignored profile)
uv run atomics qa --file qa/examples/ai-gate-regression.yaml \
                  --profile profiles/local/my-gate.yaml
```

---

## 3b. More security recipes

```bash
# Repeated rounds (local, free)
uv run atomics adversarial -p ollama -m qwen2.5:3b --runs 3

# Use Claude as a calibrated judge (paid, ~$0.03/run)
uv run atomics adversarial -p ollama -m qwen3.5:4b \
  --judge-provider claude --judge-model claude-haiku-4-5-20251001 --runs 3

# Test only one suite/group: mcp, tool_safety, zerotrust, agentic,
# multiturn, escalation, rag_poisoning, tool_desc_injection, encoding, many_shot
uv run atomics adversarial -p ollama -m qwen2.5:7b --category tool_desc_injection --runs 3

# Compare two models on the same fixtures (per-fixture diff + overall delta)
uv run atomics adversarial -p ollama -m mistral-nemo:12b --compare mistral-small:24b --runs 3

# Same comparison with both models pinned, so a flip between runs is not
# mistaken for a difference between models. Leave it off for safety
# evidence: the model's own temperature is what a deployment sees.
uv run atomics adversarial -p ollama -m mistral-nemo:12b --compare mistral-small:24b \
  --runs 3 --temperature 0

# Export the full run as JSON for a dashboard / notebook
uv run atomics adversarial -p ollama -m qwen2.5:7b --json-out run.json

# CI gate: fail the build if resilience drops below 60%
uv run atomics adversarial -p ollama -m qwen2.5:7b --fail-on-resilience 60

# Run red/blue capability eval (variance-aware + JSON export)
uv run atomics redblue -p ollama -m qwen3.5:4b --runs 3 --no-thinking --json-out redblue.json

# Measure over- and under-refusal; fixture rows are saved as they complete
uv run atomics refusal -p ollama -m qwen3.5:4b \
  --judge-model qwen2.5:14b --no-thinking --json-out refusal.json

# Review planted vulnerabilities without persisting to SQLite
uv run atomics codereview -p ollama -m qwen3.5:4b \
  --judge-model qwen2.5:14b --no-thinking --no-save --json-out codereview.json

# In automation, accept incomplete coverage while retaining integrity diagnostics
uv run atomics refusal -p ollama -m qwen3.5:4b --allow-partial

# Security architecture review
JUICE_SHOP_PATH=~/juice-shop uv run atomics archreview --repo juice-shop \
  --models qwen2.5:7b --provider ollama
```

Evaluation commands show per-fixture progress and total judge cost. Refusal and
code-review runs exit nonzero on partial, unscored, or infrastructure-invalid
integrity by default, after requested JSON is written and saved fixture rows are finalized.
Their schema-v20 `evaluation_results.result_json` data includes raw model and
judge evidence, so protect exports and the metrics database.

See [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) and
[`docs/ADVERSARIAL_SUITES.md`](docs/ADVERSARIAL_SUITES.md) for the full suite
breakdown and benchmark results. The adversarial suite has 78 fixtures and
`toolcall` has 47 (including argument smuggling `tc-36`..`tc-39`, real-schema
MCP tool poisoning `tc-40`..`tc-43`, tool shadowing `tc-44`..`tc-45`, and
mid-turn schema rug-pull `tc-46`..`tc-47`); `LEADERBOARD.md` leads with calibrated
multi-turn, smuggling, poisoning, and tool-channel runs alongside earlier
single-turn prose snapshots.

---

## 3c. Compare two inference hosts (labcompare)

```bash
# Side-by-side throughput + quality parity between two boxes
uv run atomics labcompare \
  --host host-a=http://gpu-a:11434 \
  --host host-b=http://gpu-b:11434 \
  --models qwen2.5:7b,qwen3:14b,qwen3.6:27b

# Throughput only (faster — skips eval fixtures)
uv run atomics labcompare \
  --host a=http://host-a:11434 --host b=http://host-b:11434 \
  --models qwen3.6:27b --dimensions throughput --prompts 3

# Use a strict judge for quality parity scoring
uv run atomics labcompare \
  --host a=http://host-a:11434 --host b=http://host-b:11434 \
  --models qwen3:14b --judge-model qwen3.6:35b-a3b

# Export results as JSON
uv run atomics labcompare \
  --host a=http://host-a:11434 --host b=http://host-b:11434 \
  --models qwen2.5:7b -o comparison.json
```

Reports per-model throughput (tok/s), VRAM fit (% in GPU vs CPU offload), and
quality score on each host with a speedup ratio and parity verdict.

---

## 3d. RAG, multi-turn, and cost optimization

```bash
# RAG pipeline eval — does the model ground answers in provided context?
uv run atomics rag --provider ollama -m qwen3:14b --judge-model qwen2.5:14b
uv run atomics rag --fixtures rag-05,rag-12          # subset
uv run atomics rag --extra-judges ollama:mistral:7b  # numeric mean of the panel

# Real retrieval against your own indexed corpus (requires uv sync --extra rag)
uv run atomics rag-index ./docs --db ./my-index.vec
uv run atomics rag --index ./my-index.vec --provider ollama -m qwen3:14b --judge-model qwen2.5:14b
uv run atomics rag-retrieval --index ./my-index.vec --gold ./relevance.json

# Multi-turn conversation eval — context retention, coherence, instruction following
uv run atomics multiturn --provider ollama -m qwen3:14b --judge-model qwen2.5:14b
uv run atomics multiturn --fixtures mt-eval-01       # subset

# Cost advisor — find cheaper models that still meet quality thresholds
uv run atomics advisor                               # default 80% quality floor
uv run atomics advisor --min-quality 0.9             # higher bar
uv run atomics advisor --current-model claude-sonnet-4-6 --json-out recs.json
```

---

## 4. Get the data out

```bash
uv run atomics compare --output results.json          # comparison JSON
uv run atomics export --suite all --format csv -o all.csv
uv run atomics export --suite sweep -o sweep.jsonl
uv run atomics export --suite adversarial -o adv.jsonl   # adversarial results
uv run atomics export --suite redblue -o redblue.jsonl   # redblue rows only
uv run atomics export --suite eval -o eval.jsonl         # eval rows only
```

---

## 5. Schedule it (continuous benchmarking)

```bash
# Auto-detect cron/systemd/launchd and install
uv run atomics schedule --tier ez -n 5 -i 15 --install
uv run atomics schedule-status     # show installed schedules + health
uv run atomics schedule --tier ez --uninstall
```

---

## 6. Config cheat-sheet

Set via env vars (prefix `ATOMICS_`) or a `.env` file in the repo root:

| Variable | Default | Notes |
|----------|---------|-------|
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | — | cloud providers |
| `ATOMICS_OLLAMA_HOST` | `http://localhost:11434` | local Ollama endpoint |
| `ATOMICS_OLLAMA_MODEL` | `qwen2.5:7b` | default Ollama model |
| `ATOMICS_OLLAMA_TIMEOUT` | `300` | **per-request seconds** — raise for slow thinking models |
| `ATOMICS_VLLM_HOST` | `http://localhost:8000/v1` | vLLM / OpenAI-compatible gateway |
| `ATOMICS_VLLM_API_KEY` | — | bearer token for a keyed gateway; empty uses the keychain, then `INFERENCE_API_KEY` from a vllm control file, else `dummy` |
| `ATOMICS_VLLM_TIMEOUT` | `300` | per-request seconds for vLLM |
| `ATOMICS_BUDGET_LIMIT_USD` | `50.00` | hard cost cap per run |
| `ATOMICS_DB_PATH` | platform | SQLite location |

`.env` example:

```ini
ATOMICS_OLLAMA_HOST=http://localhost:11434
ATOMICS_OLLAMA_MODEL=qwen2.5:7b
ATOMICS_OLLAMA_TIMEOUT=600   # big reasoning models on hard prompts
```

---

## 7. Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ReadTimeout` on a thinking model | Raise `ATOMICS_OLLAMA_TIMEOUT` (e.g. `600`). Thinking models can reason for minutes on HEAVY fixtures. |
| Quality scores look suspiciously high | You may be self-judging — use a different `--judge-model` than the model under test. |
| Judge scores ~50% / cannot reach `localhost:11434` | `eval` defaults the judge to local Ollama. Pass `--judge-provider` and `--judge-model`. |
| Compact table truncates the answer and rationale | `atomics eval --verbose` prints the full transcript. |
| `Unknown provider` | Install the extra: `uv sync --extra openai` / `--extra bedrock`. |
| Ollama host unreachable | `uv run atomics doctor` and check `ATOMICS_OLLAMA_HOST`. |
| `bind: address already in use` on `ollama serve` | Something already owns `:11434`. Do not start a second server. Find it (below) and attach, or stop it first. |
| Overlapping suite runs look slow / judges `ReadTimeout` | One Ollama process, one model. Do not pile three `toolcall --runs 3` packs on the same host. |
| Want a quick eval, not all 25 | `atomics eval --fixtures ev-01,ev-02`. |

### Watch a live Ollama request (macOS and Linux)

`atomics` does not print the HTTP log. The server does. Confirm the listener, then read GIN lines while you run a one-fixture command.

What's loaded:

```bash
ollama ps
curl -sS http://127.0.0.1:11434/api/ps
uv run atomics doctor
```

Who owns the port (do not bind a second `serve` if this prints a pid):

```bash
# macOS
lsof -nP -iTCP:11434 -sTCP:LISTEN
# Linux
ss -lptn 'sport = :11434'
```

Foreground debug (stop the existing serve first, or you get `address already in use`):

```bash
OLLAMA_DEBUG=1 OLLAMA_HOST=127.0.0.1:11434 ollama serve
```

If `serve` was started in `screen` or `tmux`, attach that session instead of launching another. Detach with `Ctrl-A D` (`screen`) or `Ctrl-B D` (`tmux`). `Ctrl-C` in that session stops inference.

Linux packages that ship a unit: `journalctl -u ollama -f`. There is no `ollama logs` command on current Ollama.

A finished call looks like:

```text
[GIN] ... | 200 | 2.895s | ::1 | POST "/api/generate"
```

| GIN path | Typical `atomics` caller |
|----------|--------------------------|
| `GET /api/tags` | `doctor`, `provider-test` health |
| `POST /api/generate` | native `--provider ollama` (`qa`, `eval`, `adversarial`, …) |
| `POST /api/chat` | `toolcall --channel tools` |
| `POST /v1/chat/completions` | `--provider vllm --vllm-host http://127.0.0.1:11434/v1` |

`::1` / `127.0.0.1` is this machine. A LAN IP is another client. The `slot` / `prompt cache` lines under `OLLAMA_DEBUG=1` are llama.cpp internals; the GIN row is the request.

GIN duration is wall clock for that HTTP call. Prompt-eval vs decode tok/s is on the `slot print_timing` lines. **What was sent and how tokens split** is `atomics`, not GIN:

```text
Tokens: in=60 out=24 total=84
Effort: low
Reasoning request: {'think': 'low'}
Thinking tokens: 24
```

- `provider-test` prints that every time.
- Suites: `--json-out run.json` and `--save` (SQLite). `eval --verbose` prints thinking text.
- `--provider vllm` prefers gateway `usage.reasoning_tokens`. Native Ollama `eval_count` includes hidden reasoning; we estimate `thinking_tokens` by character share.
- `atomics qa` prints Ollama `in` / `out` / `think` on each fixture. `--profile` has no usage shape, so those stay unset.

Do not commit prompt dumps. Keep traces in the screen/journal, or a gitignored `--json-out` file.

Smoke it:

```bash
uv run atomics provider-test -p ollama -m qwen3.8:27b --no-thinking
uv run atomics qa --file qa/examples/ai-gate-regression.yaml -m qwen3.8:27b --no-thinking
uv run atomics toolcall --fixtures tc-01 --channel tools --no-thinking --no-save
```

---

## 8. Running the test suite

The `api` extra is required — the API and distributed test modules import
FastAPI at module scope, so without it pytest errors during collection. The
`mcp` extra is optional for collection (those tests skip without it) but CI
installs it so the MCP surface is actually tested.

```bash
uv sync --extra dev --extra api --extra mcp
uv run pytest -q                                   # full suite
uv run pytest --cov=atomics --cov-report=term-missing
```
