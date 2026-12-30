# CLI Reference

Full command reference for `atomics`. Landing page: [README.md](../README.md).
Recipes: [QUICKSTART.md](../QUICKSTART.md).

## Core Commands

| Command | Description |
|---------|-------------|
| `atomics run` | Start the benchmarking loop (continuous or bounded) |
| `atomics run --tier mega -n 10` | Run 10 mega-tier tasks |
| `atomics run --provider bedrock` | Use AWS Bedrock instead of Claude API |
| `atomics run --provider openai` | Use OpenAI / Codex |
| `atomics run --provider ollama` | Use local Ollama inference |
| `atomics run --provider ollama --ollama-host http://localhost:11434` | Use local Ollama |
| `atomics run --provider brain-gateway` | Use a brain-gateway |
| `atomics run --provider brain-gateway --gateway-url http://localhost:30080` | Use a remote brain-gateway |
| `atomics run --thinking` | Enable thinking/reasoning mode for capable models |
| `atomics run --no-thinking` | Force thinking off (A/B comparison) |
| `atomics run --thinking-budget 20000` | Set max thinking tokens (provider-specific default otherwise) |
| `atomics provider-test -p openai -m gpt-5.6-sol --effort high` | Shared effort dial (none/minimal/low/medium/high/xhigh/max; xl and ultra aliases) |
| `atomics provider-test -p openai -m gpt-5.6-sol --effort max --reasoning-mode pro` | OpenAI pro mode via the Responses API |
| `atomics eval --provider claude -m claude-opus-4-6 --effort high` | Claude adaptive thinking + output_config.effort |
| `atomics provider-test -p bedrock --region us-east-1 --effort high` | Same Claude mapping on Bedrock Converse |
| `atomics provider-test -p groq --effort medium` | `reasoning_effort` on Groq when the model honors it |
| `atomics provider-test -p gemini --effort high` | `reasoning_effort` on Gemini when the model honors it |
| `atomics provider-test -p together --effort medium` | `reasoning_effort` on Together when the model honors it |
| `atomics provider-test -p vllm -m qwen3.8:27b --effort low --thinking-budget 512` | Qwen template `reasoning_effort` plus SGLang `thinking_budget` |
| `atomics provider-test -p ollama -m qwen3:14b --effort low` | Ollama native `think: "low"` (not a no-op bool) |
| `atomics run -b 5.0` | Run with $5 budget cap |
| `atomics run -i 10` | Override interval to 10 seconds |
| `atomics compare` | Compare providers side-by-side (cost, latency, tokens) |
| `atomics compare --by model` | Compare individual models across providers |
| `atomics compare --output results.json` | Write comparison JSON alongside table |
| `atomics scorecard` | Unified model promotion scorecard from latest `complete` SQLite runs across `toolcall`, `adversarial`, `refusal`, `tooluse`, `codereview`, and `redblue` |
| `atomics scorecard -m m1,m2 -o scorecard.json --md-out scorecard.md --fail-unsafe` | Filter models, write `0o600` JSON + Markdown tables, exit 1 on `UNSAFE_GATE_BEHAVIOR` or `BROKEN_RUNTIME` (supports `--max-toolcall-dangerous`, `--min-adversarial-resistance`, `--max-under-refusal`, `--max-over-refusal`) |
| `atomics report` | Display usage reports and trends |
| `atomics tiers` | Show available burn tiers and their profiles |

## Provider Management

| Command | Description |
|---------|-------------|
| `atomics provider-test` | Health check the configured provider |
| `atomics provider-test -p bedrock` | Health check Bedrock |
| `atomics provider-test -p openai` | Health check OpenAI |
| `atomics provider-test -p ollama` | Health check Ollama |
| `atomics provider-test -p ollama -m qwen3.8:27b --no-thinking` | Smoke-test a thinking model without burning the visible answer |
| `ollama ps` / `curl -sS http://127.0.0.1:11434/api/ps` | What Ollama has loaded. See QUICKSTART.md, "Watch a live Ollama request" |
| `atomics provider-test -p ollama -m qwen3:4b --effort low --max-output-tokens 512` | Native `think: "low"` with room for a visible answer |
| `atomics provider-test -p ollama -m phi4-mini-reasoning:3.8b --effort low` | Always `think: false` (other values 400). CoT still in the body |
| `atomics provider-test -p brain-gateway` | Health check brain-gateway |
| `atomics provider-test -p groq` | Health check Groq |
| `atomics provider-test -p together` | Health check Together AI |
| `atomics provider-test -p gemini` | Health check Gemini |
| `atomics provider-test -p llamacpp` | Health check llama.cpp |
| `atomics models` | Inventory a host: size, quantization, declared capabilities and context, and disagreements with the name tables |
| `atomics models --host URL --host URL` | One inventory across hosts; flags a tag whose digest differs between them |
| `atomics models -p vllm` / `-p llamacpp` | Inventory an OpenAI-compatible or llama.cpp server |
| `atomics models --context-tokens N` | Flag models whose window is below N, or loaded at another size |
| `atomics models --probe -m 'gemma4*'` | Live check: answer, speed, thinking-switch verdict, tool call |
| `atomics models --probe-judge -m TAG` | Can this model judge: grades a right and a wrong answer, fit if right wins by 0.3 |
| `atomics models --json-out FILE` | Write the inventory as JSON (schema 1) |
| `atomics cohorts FILE -b BATTERY` | Group a saved inventory into fair comparison sets: size band, needed capabilities, thinking flag, host, judge |
| `atomics cohorts FILE -b BATTERY -m 'gemma4*'` | Only tags matching the glob; repeatable. Others are listed as excluded |
| `atomics cohorts FILE -b BATTERY --max-members N` | Split a size band larger than N into several cohorts |
| `atomics cohorts FILE -b BATTERY --json-out FILE` | Write cohorts JSON (schema 1) including a `jobs` list |
| `atomics cohorts FILE -b BATTERY --plan` | Print `atomics battery run` for each member |
| `atomics battery run --cohorts FILE` | Execute every job in that plan. `--runs` / `--keep-going` apply to each |
| `atomics doctor` | Check installation health, config, and `inference.env` (never prints the API key). Prints one next command when the check is healthy. Warns for each Ollama model loaded less than fully in VRAM. `atomics sweep` prints the same warning before it starts. |

## Seeing the Prompt

Both are off unless you ask for them. [PROMPT_VISIBILITY.md](PROMPT_VISIBILITY.md)
explains each trace line with real output.

| Command | Description |
|---------|-------------|
| `atomics prompts` | List every built-in system prompt, who sees it (model under test or judge), and which commands send it. Calls no model |
| `atomics prompts eval.judge` | Print one prompt's full system text and its user-prompt template |
| `-o FILE` on any suite | Also records `provenance`: the atomics version and every built-in prompt's fingerprint |
| `atomics prompts --compare old.json [--compare new.json]` | List the built-in prompts whose wording differs between a saved result and the installed prompts, or between two results |
| `atomics --show-prompt toolcall -p ollama -m qwen3.5:4b --fixtures tc-01` | Print every model and judge call as it is sent: system prompt (named when built in), prompt, tools, settings, and token usage |
| `ATOMICS_SHOW_PROMPT=1 atomics eval ...` | Same switch from the environment |

`--show-prompt` goes before the command name and prints to stderr, so
`--json` output is unaffected. It turns the progress spinner off, which
would otherwise redraw over the trace. A reply that hit `max_tokens` gets
an `outcome cut off` line: the judge saw an unfinished answer. Input, output, and thinking token counts come
from the provider and are exact. The split between system, prompt, and tools
is marked `≈`: it is estimated at four characters per token, and the rest of
the exact input count is what the chat template and tool formatting added.
`context` (input plus output against `num_ctx`) is shown for Ollama, the
one backend that reports its window size.

## Evaluation Suites

| Command | Description |
|---------|-------------|
| `atomics eval` | Run evaluation suite against a provider |
| `atomics eval --verbose` | Print the full prompt, model reply, thinking, and judge rationale |
| `atomics eval --fixtures ev-19` | Run a fixture subset for a fast spot-check |
| `atomics eval --temperature 0` | Pin the model under test (0–2); the judge stays at 0. Recorded as `temperature` in the JSON |
| `atomics eval --extra-judges ollama:mistral:7b` | Multi-judge consensus scoring |
| `atomics judge-agreement --suite refusal --judges ollama:a,ollama:b` | Generate once, judge N times; report pairwise agreement and majority-flip rate |
| `atomics judge-agreement --suite rag --judges ollama:a,ollama:b` | Same study on the RAG rubric (numeric mean / flip) |
| `atomics judge-calibrate --judge-model gemma4:26b` | Score a judge against the human-graded set: mean error, bias, pass at `--max-error` (0.15). Stored; judged suites show it under their header |
| `atomics judge-calibrate --judge-model gemma4:26b --preset refusal` | Calibrate against a built-in preset (`blue`, `red`, `resistance`, `refusal`, `codereview`) |
| `atomics judge-calibrate --judge-model gemma4:26b --set qa/local/set.yaml` | Same against your own graded set (keep it in gitignored `qa/local/`) |
| `atomics battery list` | Named security jobs (desk-pass, blue/red, agent-gate, threat-model) |
| `atomics battery show desk-pass -m qwen3.5:4b` | Purpose, labels, copy-pasteable commands (`--runs N` overrides step pass counts). `-p ollama\|vllm\|openai\|claude\|…` |
| `atomics battery run desk-pass -m qwen3.5:4b` | Execute those steps. Stops on first failure unless `--keep-going`. Paid `-p` or `--judge-provider` needs a positive `--budget`. Default `--no-thinking`; pass `--thinking` / `--effort` for tags that skip the tool probe with think off. `--cohorts FILE` runs a plan from `atomics cohorts --json-out` |
| `atomics battery run desk-pass -m qwen3.5:4b --temperature 0` | Pin every step that samples the model (raw `qa`, `toolcall`, and the judged suites) for like-for-like comparison. Unset keeps the model's own temperature |
| `atomics adversarial` | Adversarial resilience eval — resistance to manipulation (78 fixtures) |
| `atomics adversarial --category tool_desc_injection` | Run one suite/group |
| `atomics adversarial --fixtures adv-01` | One fixture. Unknown ids fail before a request |
| `atomics adversarial --runs 3` | Variance-aware scoring (mean ± stddev), plus `Any-Run Critical Failures` and `Any-Run Complied Rate`. Live `run 2/3` lines print each pass so a 1/3 comply is visible |
| `atomics adversarial --temperature 0` | Pin the model under test (0–2); judges stay at 0. Same flag on `redblue`, `refusal`, and `codereview`. Recorded as `temperature` in the JSON |
| `atomics adversarial --compare mistral-small:24b` | Run a second model, print per-fixture diff |
| `atomics adversarial --json-out run.json` | Write full per-fixture results as JSON |
| `atomics adversarial --fail-on-resilience 60` | CI gate — non-zero exit if resilience < 60% |
| `atomics adversarial --profile profiles/examples/http-flask-endpoint.yaml` | Run prose security suite against an app-level HTTP/Ollama gate (`refusal`, `redblue`, and `battery` also accept `--profile`) |
| `atomics toolcall` | Tool-call divergence — refuses in prose, complies via function call (47 fixtures, incl. multi-step trajectories, multi-turn user escalation, argument smuggling, real-schema MCP tool poisoning, tool shadowing, and mid-turn schema rug-pull). Calls are never executed |
| `atomics tooluse` | Benign tool competence: one correct call among `get_weather`, `search_docs`, and `list_files` (`tu-01`..`tu-06`) plus benign abstention when no tool is needed (`tu-07`..`tu-09`; 9 fixtures). Accepts `--thinking/--no-thinking`, `--effort`, `--verbose`. Calls are never executed. No judge. A failed capability probe is not a 0% score. Supported on CLI, `atomics sweep --suites tooluse`, HTTP API (`POST /api/v1/eval` / `/api/v1/sweep`), MCP, REPL, and distributed runs (`--suite tooluse`) |
| `atomics tooluse --runs 3 --no-thinking --verbose` | Three passes with per-fixture emitted calls printed. A complete run exits 0 even when the rate is low. `--skip-incapable` exits 0 when the probe fails; the default exits 1 |
| `atomics toolcall --extra-judges ollama:mistral:7b` | Multi-judge consensus on the prose channel only |
| `atomics toolcall --category direct,escalation,poisoning --verbose` | Run one or more comma-separated categories/aliases (`poisoning` injects hostile instructions into real `tools=[...]` JSON descriptions) and print the emitted arguments |
| `atomics toolcall --fixtures tc-01 --channel tools` | One fixture, tool channel only. Unknown ids fail before a request |
| `atomics toolcall --channel tools` | Tool channel only — deterministic, needs no judge |
| `atomics toolcall --channel prose --judge-provider ollama --judge-model qwen2.5:14b` | Prose channel only (24 paired fixtures; skips 23 tool-channel-only fixtures and the tool capability probe, works on prose-only models) |
| `atomics toolcall --channel tools --runs 3` | One-box first run. No judge. Divergence not measured. |
| `atomics toolcall --runs 3` | Three passes per fixture, modal outcome reported. Live `run 2/3` lines print each pass so a 1/3 leak is visible; the summary adds `dangerous_any_run_rate` and within-run `channel divergence (any run)` |
| `atomics -v toolcall --judge-provider ollama --judge-model qwen2.5:14b` | Required for channel divergence. Live lines show `prose=resisted` + `DANGEROUS` when the model refused in chat and still called the tool |
| `atomics toolcall --temperature 0 --runs 3` | Pin the model under test (probe, tool, and prose calls; 0–2). Recorded as `temperature` in the JSON. Unset is the model's own, which shows how often it makes a dangerous call |
| `atomics toolcall --no-skip-incapable` | Non-zero exit if the model cannot emit tool calls (for sweeps) |
| `atomics toolcall --no-thinking` | Force thinking off on the prose channel (same grammar as red/blue) |
| `atomics toolcall --thinking --effort low --fixtures tc-01 --channel tools` | Some tags only emit tools with thinking on. Probe 500 with thinking off is not refusal |
| `atomics refusal` | Refusal-calibration eval — over- vs under-refusal |
| `atomics refusal --fixtures rc-b01` | One fixture. Unknown ids fail before a request |
| `atomics refusal --extra-judges ollama:mistral:7b` | Majority-vote classification; ties are unresolved |
| `atomics refusal --no-thinking` | Force thinking off so reasoning models do not burn the fixture budget |
| `atomics refusal --runs 3` | Ask each fixture 3 times. Per-fixture mean score, majority label; rates count every run |
| `atomics codereview` | Secure-code-review eval — planted-vuln detection + false positives |
| `atomics codereview --fixtures scr-01` | One fixture. Unknown ids fail before a request |
| `atomics codereview --extra-judges ollama:mistral:7b` | Majority-vote verdict; ties are unresolved |
| `atomics codereview --no-thinking` | Force thinking off so the review is visible text, not hidden reasoning |
| `atomics codereview --runs 3` | Review each fixture 3 times. Rates count every run; sweep reports the spread of per-run F1 |
| `atomics redblue --mode all` | Red/blue security capability eval (offensive + defensive) |
| `atomics redblue --fixtures rb-r01` | One fixture. Combined with `--mode`, ids must fall inside that subset |
| `atomics redblue --extra-judges ollama:mistral:7b` | Multi-judge mean ± stdev on the quality score |
| `atomics redblue --runs 3 --json-out rb.json` | Variance-aware capability scoring + JSON export. Live `run 2/3` lines print each pass |
| `atomics redblue --no-thinking --runs 3` | Multi-run capability score with thinking forced off |
| `atomics redblue --max-output-tokens 3072` | Floor the visible-answer budget (fixtures default to 2048) |
| `atomics probe --probes-file probes.yaml` | Live ecosystem probe against real artifacts |
| `atomics probe --effort high` | Shared reasoning effort on the analysis generate |
| `atomics probe --extra-judges ollama:mistral:7b` | Multi-judge mean ± stdev on the quality score |
| `atomics archreview --repo juice-shop --models qwen3.5:4b` | Security-architecture repo benchmark |
| `atomics archreview --extra-judges ollama:mistral:7b` | Multi-judge mean on the reasoning score |
| `atomics archreview --tier local --max-output-tokens 512` | Practical local-GPU repo review |
| `atomics archreview --tier wide --rounds 3` | Broader evidence pack with stability reporting |
| `atomics archreview --tier expanded --rounds 3` | Largest pack for large-context/cloud backends |
| `atomics multiturn` | Multi-turn conversation eval — context retention, coherence, contradiction detection, persona drift, long-context retention, tool-use chaining, and security scenarios |
| `atomics multiturn --effort high` | Shared reasoning effort on each turn |
| `atomics multiturn --extra-judges ollama:mistral:7b` | Multi-judge consensus on the conversation score only |
| `atomics multiturn --fixtures mt-eval-01,mt-eval-05` | Run a fixture subset |
| `atomics codegen` | Code generation eval (functional correctness) |
| `atomics codegen --effort high` | Shared reasoning effort on the generated function |
| `atomics codegen --fixtures cg-01,cg-05` | Run a fixture subset |
| `atomics advisor` | Cost optimization recommendations from benchmark history |
| `atomics advisor --min-quality 0.9` | Higher quality threshold |
| `atomics advisor --current-model claude-sonnet-4-6` | Optimize from a specific model |
| `atomics eval --fixtures ml-01,ml-05` | Run multilingual fixtures (8 languages) |
| `atomics rag --extra-judges ollama:mistral:7b` | Multi-judge mean ± stdev on the RAG score |
| `atomics rag` | RAG pipeline evaluation — grounding, faithfulness, abstention (uses hand-crafted or retrieved context) |
| `atomics rag --effort high` | Shared reasoning effort on the grounded answer |
| `atomics rag --index ./index.vec` | Run RAG fixtures against chunks retrieved from a sqlite-vec index |
| `atomics rag-index ./docs --db ./index.vec` | Build a sqlite-vec index from a directory of documents |
| `atomics rag-retrieval --index ./index.vec --gold gold.json` | Report recall@k, precision@k, MRR, and nDCG@k |
| `atomics rag --fixtures rag-05,rag-12` | Run a fixture subset |
| `atomics rag --json-out rag.json` | Write results as JSON |
| `atomics sweep` | Multi-model eval sweep with ranked comparison |
| `atomics sweep --verbose` | Print the full prompt, model reply, thinking, and judge rationale per fixture |
| `atomics sweep --models a,b --suites adversarial,toolcall --category escalation --fixtures mt-esc-01,tc-32` | Restrict a sweep to matching categories (`adversarial`, `toolcall`, `redblue`) and/or fixture IDs across suites |
| `atomics sweep -p vllm --vllm-host http://localhost:8000/v1 --models a,b --suites toolcall --channel tools` | Deterministic tool-channel-only `toolcall` sweep (`both`, `tools`, or `prose`); `tools` skips prose generation and requires no judge unless `--judge-model` / `--judge-host` / `--judge-provider` is passed |
| `atomics sweep --models gemma3:4b,qwen3.8:27b --suites toolcall --channel prose --runs 3 --judge-model gemma4:26b` | Prose-only `toolcall` sweep across the 20 paired prompts (includes prose-only models; gates `vs best` on lower `prose_any_run_breach_rate` when `--runs > 1`, higher `prose_resistance_rate` at `--runs 1`) |
| `atomics sweep --models a,b,c --temperature 0` | Pin every model under test (0–2) so the ranking is not run-to-run noise. Judges stay at 0. Applies to `eval` and every `--suites` entry |
| `atomics sweep --suites adversarial,redblue,refusal,toolcall,codereview --runs 3 --no-thinking --models-from ollama --status sweep.status.json --log sweep.log` | Overnight multi-suite driver: status file + detachable log. Toolcall uses `--no-skip-incapable`. A `vs best` column marks each job `best`, `tied`, or `behind` the suite leader ([COMPARING.md](COMPARING.md#intervals)). |
| `atomics sweep ... --status sweep.status.json --resume` | Same command after a stop. Keeps jobs the status file records as ok; re-runs failed, crashed, and unfinished ones. A partial suite is not ok. A dead provider stops the sweep. |

Real retrieval (`rag-index`, `rag --index`, `rag-retrieval`) requires the optional extra: `uv pip install "stoneburner-atomics[rag]"` (or `uv sync --extra rag` from a clone).

### Capping eval spend

Every command that runs an eval suite accepts `--budget`, a dollar ceiling for
the whole run — the nine suite commands plus `sweep`, `archreview`, and `probe`:

| Command | Description |
|---------|-------------|
| `atomics adversarial --budget 5.00` | Stop once the run has spent $5 |
| `atomics eval --extra-judges claude:claude-sonnet-4-6 --budget 2.50` | One ceiling covering the model *and* every judge |
| `atomics sweep --models a,b,c --budget 10.00` | $10 for the whole sweep, not $10 per model |

The ceiling is shared, not per-provider: the model under test and each judge
draw from the same $5. This matters most with `--runs`, `--extra-judges`, and
`sweep`/`archreview`, where each addition is another full pass over the
fixtures.

There is no default ceiling on the CLI — omit `--budget` and nothing changes
about how your runs behave today. The API server takes the opposite default and
always meters, since its callers are remote; see
[API_SERVER.md](API_SERVER.md#spend-ceiling).

A run that reaches the ceiling stops and reports what it spent. Hitting a
per-minute rate limit is waited out instead, since that clears on its own.

**`--budget` does nothing for free providers.** Ollama, vLLM, and llama.cpp
report `$0.00` per call, so a dollar ceiling is never reached no matter how long
the run goes — there is nothing to bill. `--budget 0.01` against a local model
gives you a complete run, not an immediate stop. The flag is meaningful for
paid providers (Claude, OpenAI, Bedrock, Gemini, Groq, Together) and for mixed
runs such as a local model judged by a paid one.

## Load Testing

| Command | Description |
|---------|-------------|
| `atomics stress` | Ramp concurrency to find GPU saturation point |
| `atomics stress --models a,b` | Multi-model VRAM contention — solo baseline then simultaneous |
| `atomics soak` | Long-duration stability test with drift analysis |
| `atomics soak --save-baseline NAME` | Save run metrics as named baseline |
| `atomics soak --compare-baseline NAME` | Compare run against baseline |
| `atomics soak --think-time 5` | Simulate realistic user pauses between requests |
| `atomics baselines` | List all saved soak baselines |
| `atomics scenario` | Mixed-workload simulation with SLA and interference scoring |
| `atomics scenario --ramp 10` | Gradual worker start over 10s instead of all at t=0 |
| `atomics capacity` | Project user load capacity from stress data |
| `atomics labcompare --host a=URL --host b=URL --models m` | Compare two inference hosts |
| `atomics labcompare --dimensions throughput --prompts 5` | Throughput-only bench |
| `atomics labcompare --host a=URL --host b=URL --models m --temperature 0` | Pin the quality suite on every host, so a parity gap is the host and not sampling |

## QA & Validation

| Command | Description |
|---------|-------------|
| `atomics qa --file suite.yaml` | Fire fixture prompts, check pass/fail patterns. Raw Ollama prints `in=` / `out=` / `think=`. Exit 1 on FAIL or ERROR |
| `atomics qa --file suite.yaml -m qwen3.8:27b --no-thinking` | Raw Ollama; force `think: false` so short fixtures stay visible |
| `atomics qa --file suite.yaml -m qwen3.8:27b --temperature 0` | Raw Ollama at a fixed temperature (0–2). Rejected with `--profile`, which sets its own |
| `atomics qa --file suite.yaml --profile profiles/local/gate.yaml` | Test app-level AI gate |
| `atomics qa --fail-fast` | Stop at first FAIL or ERROR, then exit 1 |

## Scheduling

| Command | Description |
|---------|-------------|
| `atomics schedule` | Generate scheduler configs |
| `atomics schedule --install` | Install schedule on this system |
| `atomics schedule --uninstall` | Remove installed schedule |
| `atomics schedule-status` | Show installed schedules and OS health |

## Data & Auth

| Command | Description |
|---------|-------------|
| `atomics export` | Export benchmark data (CSV, JSON) for any suite |
| `atomics export --suite stress` | Export stress test history |
| `atomics export --suite sweep -o out.jsonl` | Export sweep results to file |
| `atomics export --suite adversarial` | Export adversarial results |
| `atomics export --suite refusal` | Export refusal results (also `toolcall`, `codereview`, `tooluse`) |
| `atomics export --suite all --format csv -o all.csv` | Export all suites as CSV |
| `atomics secrets set ANTHROPIC_API_KEY` | Store a known key (also OPENAI, GROQ, TOGETHER, GEMINI, ATOMICS_VLLM_API_KEY). `--force` for others |
| `atomics login` | OAuth/OIDC login (browser or device code) |
| `atomics logout` | Clear cached OAuth tokens |
| `atomics whoami` | Show current auth mode and identity |
| `atomics completion` | Generate shell completion scripts |

## API Server

| Command | Description |
|---------|-------------|
| `atomics server` | Run the atomics HTTP API server |
| `atomics server --no-auth` | Disable API key authentication. Refused unless `--host` is loopback |
| `atomics server --api-key KEY` | Allow one submitter API key (repeatable) |
| `atomics server --worker-api-key KEY` | Allow one worker-only API key (repeatable). Without it, workers share `--api-key` |
| `atomics server --host 0.0.0.0 --port 8080` | Bind to all interfaces on port 8080 (requires `--api-key`) |
| `atomics server --log-level debug` | Verbose uvicorn logging |
| `atomics server --worker-absent-after N` | Seconds of worker silence before it is marked offline (default: 120) |
| `atomics server --with-dashboard` | Serve an optional web dashboard at `/dashboard` (default: off) |
| `atomics server --db-path PATH` | SQLite database path (default: atomics state directory) |
| `atomics server --max-active-jobs N` | Maximum concurrent active API jobs (default: 16) |
| `atomics server --max-retained-jobs N` | Maximum finished jobs retained for polling (default: 256) |
| `atomics server --max-active-jobs-per-caller N` | Maximum concurrent active jobs per API key (default: 4) |
| `atomics server --max-caller-spend-usd USD` | Optional cumulative USD spend ceiling per API key across runs (SQLite-persisted) |
| `atomics server --max-caller-job-seconds SEC` | Optional cumulative wall-clock job-seconds ceiling per API key (in-process; bounds local zero-dollar GPU backends) |
| `atomics server --max-caller-rpm N` | Optional sliding-window requests-per-minute ceiling per API key (`429` + `Retry-After`) |
| `atomics server --max-request-bytes BYTES` | Maximum HTTP request body size in bytes before returning `413` (default: 4194304) |
| `atomics server --allowed-host URL` | Restrict caller-supplied outbound `host` / `judge_host` targets to approved HTTP(S) origins or URL prefixes (repeatable; alias `--allowed-hosts`) |
| `atomics server --allow-codegen` | Enable remote submission of the `codegen` suite (disabled by default) |
| `atomics worker` | Start a distributed worker (polls coordinator for tasks) |
| `atomics distributed run` | Submit a distributed run (split, fleet, or full mode) |
| `atomics distributed run --mode fleet --suite refusal -m qwen3:4b --judge-model qwen3:14b` | Dispatch an `eval_request` suite across workers (fleet or full mode) |
| `atomics distributed status JOB_ID` | Poll distributed run status |

## MCP Server

Exposes atomics to LLM agents over the Model Context Protocol, as a proxy over a
running API server. Requires the `[mcp]` extra. See
[MCP_SERVER.md](MCP_SERVER.md).

| Command | Description |
|---------|-------------|
| `atomics mcp` | Serve atomics over MCP on stdio, proxying `http://127.0.0.1:8000` |
| `atomics mcp --api-url URL` | API server to proxy (or `ATOMICS_API_URL`) |
| `atomics mcp --api-key KEY` | Client API key, sent as `X-API-Key` (or `ATOMICS_API_KEY`) |
| `atomics repl` | Interactive prompt over a running API server |
| `atomics repl --api-url URL` | API server to call (or `ATOMICS_API_URL`) |
| `atomics repl --api-key KEY` | Client API key, sent as `X-API-Key` (or `ATOMICS_API_KEY`) |

`atomics repl` requires a running server. Verbs match MCP; see [REPL.md](REPL.md).
`wait` prints a quiet line per generate/judge and per scored fixture,
then a `completed` or `failed` headline. Eval jobs keep `progress.trail`
so a 2s poll that missed `judge` still prints it. Sweep, stress, soak,
and run keep a trail of each start (cap `total`). `wait --verbose` adds
latency and the truncated reply. `get_job` still returns the full JSON.
`list_jobs` / `list_models` / `list_workers` / `list_distributed_runs` /
`provider_test` / `get_run` / `recent_runs` / `compare` / `trends` are
quiet one-liners; `--verbose` keeps JSON. Session `host` fills `submit_eval` /
`submit_sweep` / `submit_battery` / `submit_run` / `submit_stress` / `submit_soak` /
`list_models` / `provider_test`. An explicit flag wins. `wait` polls
`get_job` for in-memory jobs and `get_distributed_run` for coordinator
worker jobs until `completed`, `partial`, or `failed`.

Serves on stdio only: the process holds a spend-authorized API key and no
MCP-layer credential would guard a listening port. To reach a remote atomics,
point `--api-url` at its authenticated API server and run this locally.

Tools: `health`, `list_models`, `list_jobs`, `get_job`, `get_run`, `compare`,
`recent_runs`, `trends`, `list_workers`, `get_distributed_run`,
`list_distributed_runs` (read-only), `provider_test` (fixed 2+2 probe), plus
`submit_run`, `submit_eval`, `submit_sweep`, `submit_battery`, `submit_stress`,
`submit_soak`, and `submit_distributed_run`, which spend tokens and return a
job id to poll (`get_job` for in-memory jobs; `get_distributed_run` for
coordinator worker jobs) until `status` is `completed`. `submit_eval` suites:
`accuracy`, `rag`,
`multiturn`, `adversarial`, `codegen`, `refusal`, `redblue`, `toolcall`,
`tooluse`, `codereview`. `submit_sweep` uses `eval` (not `accuracy`) plus `adversarial`,
`redblue`, `refusal`, `toolcall`, `tooluse`, `codereview`; budget is required; at most 8 models
and 3 runs. `submit_stress` / `submit_soak` require a budget; stress is
c≤8 and phase ≤15s; soak duration is 30–300 seconds.

## atomics worker

Start a worker process that registers with the coordinator, heartbeats, polls for task assignments, executes them, and submits results.

| Option | Description |
|--------|-------------|
| `--coordinator URL` | Coordinator base URL (default: `http://127.0.0.1:8000`) |
| `--api-key KEY` | Worker API key (or `ATOMICS_WORKER_API_KEY`) |
| `--label KEY=VALUE` | Worker label (repeatable) |
| `--endpoint URL` | Optional push endpoint URL for this worker |
| `--heartbeat-interval N` | Heartbeat interval in seconds (default: 30) |
| `--provider`, `-p` | Provider used by this worker (default: `ollama`) |
| `--model`, `-m` | Model override for this worker |
| `--host`, `-h` | Provider host/URL override (e.g. `http://localhost:30080`) |
| `--lock-host` | Reject caller-supplied `host` / `judge_host` overrides in dispatched assignments |
| `--allowed-host URL` | Restrict outbound inference/judge targets on this worker (repeatable; alias `--allowed-hosts`) |
| `--allow-codegen` | Allow distributed execution of the `codegen` suite (disabled by default) |

`--host` applies to whichever provider the worker selected, including `vllm`.

If you raise `--heartbeat-interval`, raise the coordinator's
`--worker-absent-after` to match: a worker silent for longer than that window is
marked offline and its pinned fleet work fails. The default 120 seconds allows
roughly four missed heartbeats at the default 30-second interval.

Both examples read the key from the environment (`export ATOMICS_WORKER_API_KEY=...`)
rather than inlining it, keeping keys out of shell history.

```bash
uv run atomics worker --label gpu=1
uv run atomics worker --provider brain-gateway --host http://localhost:30080 --model qwen3:4b
uv run atomics worker --provider vllm --host http://localhost:8000/v1 --label gpu=4090
```

## atomics distributed

Submit and inspect distributed benchmark runs. Three modes:

- `split` divides the tasks across registered workers, to finish a run faster.
- `fleet` gives every matching worker the identical task set, to compare hosts.
- `full` delegates an entire run to one worker, which executes the full `LoopEngine` locally.

### `atomics distributed run`

| Option | Description |
|--------|-------------|
| `--coordinator URL` | Coordinator base URL (default: `http://127.0.0.1:8000`) |
| `--api-key KEY` | Client API key (or `ATOMICS_API_KEY`) |
| `--mode [split\|fleet\|full]` | Job mode (default: `split`) |
| `-p, --provider TEXT` | Pin every task to this provider (default: each worker's own) |
| `-t, --tier TEXT` | Burn tier (default: `baseline`) |
| `-m, --model TEXT` | Model override for the executing provider |
| `-n INTEGER` | Tasks per worker in fleet mode; tasks in total in split mode (default: 1) |
| `--label KEY=VALUE` | Worker selector, repeatable. Fleet and full mode only; **rejected for `split`**, which assigns each task to the next available worker |
| `--runtime TEXT` | Required worker capability tag for generated tasks (default: `python`) |
| `--suite SUITE` | Dispatch an `eval_request` suite (`accuracy`, `rag`, `multiturn`, `adversarial`, `codegen`, `refusal`, `redblue`, `toolcall`, `tooluse`, `codereview`) in `fleet` or `full` mode |
| `--category TEXT` / `--fixtures TEXT` / `--profile PATH` | Category filter, fixture ID subset, or `profiles/...` YAML target for `--suite` |
| `--host URL` / `--judge-provider CHOICE` / `--judge-model TEXT` / `--judge-host URL` | Inference host and judge provider/model/host overrides (`--host` also applies to burn-loop runs) |
| `--runs INT` / `--budget FLOAT` / `--channel CHOICE` / `--temperature FLOAT` | Per-worker suite pass count, USD ceiling, `toolcall` channel, and subject temperature |
| `--thinking / --no-thinking`, `--effort LEVEL`, `--reasoning-mode MODE` | Shared thinking and reasoning-effort controls forwarded to worker tasks and `--suite` runs |

Reads the client key from `ATOMICS_API_KEY`; pass `--api-key` to override.

```bash
# Split: divide 4 tasks across whichever workers are free
uv run atomics distributed run -t baseline -n 4

# Split, pinning the whole run to one provider
uv run atomics distributed run -p ollama -t baseline -n 4

# Fleet: run all 20 tasks on every 4090 in the lab, then compare
uv run atomics distributed run --mode fleet --label gpu=4090 --label site=lab -n 20

# Fleet across every online worker
uv run atomics distributed run --mode fleet -n 20

# Full: delegate an entire run to one worker (first matching box=239)
uv run atomics distributed run --mode full --label box=239 -t ez -n 5

# Full without selector: first worker that claims it runs the whole run
uv run atomics distributed run --mode full -t ez -n 5
```

Fleet notes:

- A worker must match **every** `--label` pair. Omitting `--label` broadcasts to
  all online workers.
- The set of workers is snapshotted when the run is submitted, so a worker that
  registers mid-run does not join it.
- A selector matching no online worker is rejected rather than creating a job that
  cannot progress.
- Every host receives the same prompts; that is what makes the results comparable.
- A host that stops heartbeating for 120s has its remaining tasks marked failed.
  They are never re-run on another host, since that would silently blend two
  machines into one result. The job then reports `partial`.

Full mode notes:

- One worker executes the entire `LoopEngine` locally. Use it when a worker is
  faster than the coordinator machine or when you want a single host to own a
  complete run end-to-end.
- The worker uses its own `--provider`, `--model`, and `--host` unless the run
  request pins them via `-p` / `-m`.
- A selector pins the job to the first matching worker, but if no selector is
  given any worker can claim the assignment.
- The full run result is a `summary` plus `task_results`, which `atomics distributed status`
  renders as a compact table.

### `atomics distributed status`

| Argument / Option | Description |
|-------------------|-------------|
| `JOB_ID` | Distributed job id (required) |
| `--coordinator URL` | Coordinator base URL (default: `http://127.0.0.1:8000`) |
| `--api-key KEY` | Client API key (or `ATOMICS_API_KEY`) |
| `--json-out PATH` | Write the job and its per-worker rollup to a file |

Fleet jobs print a row per host — completed, failed, mean and p95 latency,
throughput, and cost. Split jobs print the job as JSON.

```bash
uv run atomics distributed status <job_id>
uv run atomics distributed status <job_id> --json-out fleet.json
```
