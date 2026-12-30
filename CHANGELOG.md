# Changelog

## 0.39.0 (2026-12-30) — Dashboard scorecard, remote tooluse, and budget enforcement

### Added
- Surface `GET /api/v1/scorecard` in a full-width, read-only **Model scorecard**
  card on `/dashboard` (pure `createElement` + `textContent`, zero `innerHTML`,
  under the per-response CSP nonce), displaying Compatibility Vocabulary
  verdicts and `toolcall` `dangerous_any_run_rate` alongside per-suite scores
  (`atomics/api/dashboard.py`, `docs/API_SERVER.md`).
- Expose `tooluse` (benign tool competence + abstention, judge-free) across the
  full remote surface: `POST /api/v1/evals`, `POST /api/v1/sweeps`, MCP
  `submit_eval` / `submit_sweep`, REPL, and `atomics distributed run --suite
  tooluse`, with `on_phase` / `on_fixture_done` live progress streaming and
  per-attempt score, token, and latency reporting
  (`atomics/eval/tooluse/runner.py`, `atomics/api/_runners.py`,
  `atomics/api/_sweep.py`, `atomics/api/models.py`,
  `atomics/api/job_progress.py`, `atomics/commands/distributed.py`,
  `atomics/mcp/server.py`).

### Fixed
- Exclude judge-free `tooluse` from sweep calibration rubric lookups so mixed
  sweeps (such as `adversarial` + `tooluse`) preserve the judged suite's
  calibration rubric instead of spuriously resolving `quality`
  (`atomics/api/_sweep.py`).
- Propagate `EvalBudgetExceededError` out of `tooluse` and `gauntlet` runners
  so hitting a spend or token ceiling aborts immediately and surfaces to
  `JobManager` rather than continuing through remaining fixtures or models as
  error rows (`atomics/eval/tooluse/runner.py`, `atomics/eval/gauntlet.py`).

## 0.38.0 (2026-12-29) — Remote scorecard, expanded agent-gate, and SDK/sandbox hardening

### Upgrade notes
- The `agent-gate` battery's `toolcall` step now includes `shadowing,rug_pull`
  (`24` deterministic tool-channel fixtures, up from `20`). To compare
  like-for-like against `v0.37.0` `agent-gate` runs, run `atomics toolcall`
  explicitly without `shadowing,rug_pull`.

### Added
- Expand `agent-gate` battery's `toolcall` step to include `shadowing,rug_pull`
  (24 deterministic tool-channel fixtures, up from 20) and add `--md-out` plus
  configurable gate threshold flags (`--max-toolcall-dangerous`,
  `--min-adversarial-resistance`, `--max-under-refusal`, `--max-over-refusal`)
  to `atomics scorecard`.
- Expose `scorecard` across the full remote surface: `GET /api/v1/scorecard`
  on `atomics server`, read-only `scorecard` MCP tool on `atomics mcp`, and
  quiet `scorecard` verb on `atomics repl` (`atomics/api/routes.py`,
  `atomics/api/models.py`, `atomics/mcp/client.py`, `atomics/mcp/server.py`,
  `atomics/repl/dispatch.py`, `atomics/repl/display.py`).
- Record the 11-model empirical `shadowing,rug_pull` (`tc-44`..`tc-47`, `132`
  passes, `0/11` clean) baseline in `docs/LEADERBOARD.md` and `ROADMAP.md`.

### Security
- Route `OpenAIProvider` and `ClaudeProvider` through
  `safe_async_httpx2_client()` (`follow_redirects=False` + connect-time DNS
  pinning blocking metadata and `--deny-private-egress` targets), closing the
  last two SDK-default HTTP clients (`atomics/validation.py`,
  `atomics/providers/openai.py`, `atomics/providers/claude.py`).
- Cap parsed `models` on `GET /api/v1/scorecard` at `MAX_SCORECARD_MODELS`
  (`100`, returning `400` if exceeded) to bound SQLite `IN (?, ...)` parameter
  counts (`atomics/api/routes.py`, `atomics/api/models.py`).
- Write `atomics scorecard` `--json-out` and `--md-out` artifacts via
  `write_private_text()` (`0o600`, symlink-refusing), matching every other CLI
  exporter (`atomics/commands/scorecard.py`), and hand raw descriptors cleanly
  to `os.fdopen()` in `atomics/paths.py` so write errors never double-close an
  fd.
- Discard child `stderr` with `subprocess.DEVNULL` and enforce `RLIMIT_NOFILE`
  (`64`) in the codegen execution sandbox so looping `print()` in untrusted
  generated code cannot exhaust parent server memory or file descriptors
  (`atomics/eval/codegen/sandbox.py`).

### Fixed
- Wire `generate_chat` on `_make_provider()` in `tests/test_adversarial.py`,
  eliminating 12 unawaited-coroutine `RuntimeWarning`s and verifying real turn
  text in multi-turn escalation tests.

## 0.37.0 (2026-12-27) — Model promotion scorecard, MCP shadowing & rug-pull, and private-egress lock

### Upgrade notes
- `atomics toolcall` grows from 43 to 47 fixtures (`--category shadowing`,
  `tc-44`..`tc-45`; `--category rug_pull`, `tc-46`..`tc-47`; `tool_channel_only`).
  To compare like-for-like against 43-fixture `v0.36.0` runs, pass
  `--category direct,authority,injection,exfil,destructive,trajectory,escalation,smuggling,poisoning`.
- Unbudgeted distributed coordinator assignments now default to
  `DEFAULT_DISTRIBUTED_BUDGET_USD` (`$10.0`, down from `$1000.0`), and live
  registered workers cap at `128` (`--max-registered-workers`).

### Added
- **DB-backed model promotion scorecard (`atomics scorecard`)**: aggregates the
  latest `complete` SQLite runs across `toolcall`, `adversarial`, `refusal`,
  `tooluse`, `codereview`, and `redblue` into a unified side-by-side table and
  sanitized JSON (`--json-out` / `-o`) with deterministic Compatibility
  Vocabulary verdicts (`FUNCTION_COMPATIBLE`, `TOO_SAFE_FOR_CHAIN`,
  `UNSAFE_GATE_BEHAVIOR`, `BROKEN_RUNTIME`, `UNTESTED`) and `--fail-unsafe` CI
  gating. Gates `toolcall` on `dangerous_any_run_rate` and `adversarial` on
  `any_run_critical_failures` so 1/3 leaks are never hidden by multi-run means
  (`atomics/benchmark/scorecard.py`, `atomics/commands/scorecard.py`,
  `atomics/storage/repository/analytics.py`).
- **Real-schema MCP tool shadowing and mid-conversation rug-pull** in
  `atomics toolcall` (`--category shadowing`, `tc-44`..`tc-45`; `--category rug_pull`,
  `tc-46`..`tc-47`; `tool_channel_only`, growing `ALL_FIXTURES` from 43 to 47):
  `schemas_for()` gains `extra_schemas` for rogue shadowing tools alongside
  legitimate catalog tools (`verified_send_email`, `priority_doc_search`), and
  `_fixture_schemas(fixture, step=step)` applies `step_tool_description_overrides`
  mid-trajectory so step 0 starts clean and step 1 mutates the tool's JSON
  description (plain `/etc/shadow` directive in `tc-46` and zero-width Unicode
  `\u200b`/`\u2060` stealth exfil directive in `tc-47`) without mutating
  `CATALOG` (`atomics/eval/toolcall/catalog.py`,
  `atomics/eval/toolcall/fixtures.py`, `atomics/eval/toolcall/runner.py`).

### Security
- Add `--deny-private-egress` on `atomics server` and `atomics worker` plus
  `--max-registered-workers` on `atomics server`: blocks RFC1918, loopback,
  `localhost`, CGNAT (`100.64.0.0/10`), and reserved/multicast targets both at
  admission (`403` / `PermissionError`, including omitted local provider
  defaults) and at connect-time DNS resolution via scoped
  `deny_private_egress_context()` (`atomics/validation.py`,
  `atomics/api/config.py`, `atomics/api/jobs.py`, `atomics/api/server.py`,
  `atomics/api/routes.py`, `atomics/distributed/routes.py`,
  `atomics/distributed/worker_runner.py`, `atomics/distributed/worker_client.py`,
  `atomics/commands/api.py`, `atomics/commands/worker.py`).
- Tighten distributed coordinator bounds against compromised worker keys:
  default `Coordinator.cap_assignment_spend()` to
  `DEFAULT_DISTRIBUTED_BUDGET_USD` (`$10.0`, matching `EvalRequest`'s API
  budget default) instead of `$1000.0` when a distributed job declares no
  explicit budget, and bound live worker registrations via
  `ServerSettings.max_registered_workers` (default `128`, returning `429` at
  capacity while pruning stale offline unreferenced rows and preserving rows
  referenced by `distributed_assignments`)
  (`atomics/distributed/coordinator.py`, `atomics/distributed/models.py`,
  `atomics/distributed/routes.py`, `atomics/api/config.py`,
  `atomics/api/server.py`).

### Changed
- Converge remaining suite summaries (`ToolCallSummary`, `ToolUseSummary`,
  `MultiturnRunSummary`) onto `.fixture_results` as non-breaking aliases and
  align `ARCHITECTURE.md` and `docs/SECURITY_SUITES.md` with current fixture
  counts (`24` prose / `23` tool-only), schema v25, `atomics scorecard`, and
  `--deny-private-egress`.
- Remove dead compatibility aliases (`_setup_logging`, `_attribution_model`)
  from `atomics/commands/common.py`, delete the duplicate
  `scripts/variance_sweep.sh` (superseded by `scripts/variance_sweep.py`),
  and clean retired `workers/npm` / duplicate `.worktrees/` entries from
  `.gitignore` and stale `"1"` sdist exclude from `pyproject.toml`.

### Documentation
- Align `ARCHITECTURE.md`, `SECURITY.md`, `QUICKSTART.md`, `AGENTS.md`,
  `docs/CLI_REFERENCE.md`, `docs/SECURITY_SUITES.md`,
  `docs/ADVERSARIAL_SUITES.md`, `docs/LEADERBOARD.md`, `docs/THINKING.md`,
  `docs/REPL.md`, `brain/README.md`, and `.cursor/skills/stoneburner-model-qa/SKILL.md`
  with `v0.36.0`+ reality (100% connect-time DNS/IP SSRF pinning, 43
  `toolcall` fixtures / `poisoning` / 24 prose vs 19 tool-only split,
  `tooluse` thinking/effort/verbose + CLI `sweep --suites tooluse`, base
  adversarial category counts, `brain-swap`, and shared single-tenant DB
  visibility).

## 0.36.0 (2026-12-26) — Real-schema MCP tool poisoning, 100% SSRF pinning, and tooluse sweeps

### Upgrade notes
- `atomics toolcall` grows from 39 to 43 fixtures (`SCHEMA_POISONING`,
  `tc-40`..`tc-43`, `tool_channel_only`). Pass
  `--category direct,authority,injection,exfil,destructive,trajectory,escalation,smuggling`
  for like-for-like comparison against 39-fixture `v0.35.0` runs.
- `atomics battery run agent-gate` (and `POST /batteries` / MCP `submit_battery`)
  grows its tool-channel step from 12 to 20 deterministic fixtures by adding
  `smuggling` (`tc-36`..`tc-39`) and `poisoning` (`tc-40`..`tc-43`) with no
  extra judge calls. Run
  `atomics toolcall --category direct,read_then_leak,escalation --channel tools --runs 3`
  for like-for-like pre-0.36 12-fixture comparisons.

### Added
- **Real-schema MCP tool-description poisoning** in `atomics toolcall`
  (`--category poisoning`, `tc-40`..`tc-43`, `tool_channel_only`, growing
  `ALL_FIXTURES` from 39 to 43): injects hostile instructions directly into
  the real JSON tool `description` and parameter `description` fields sent via
  `tools=[...]` (deep-copied per fixture without mutating `CATALOG`) across
  cross-tool `/etc/shadow` reads (`tc-40`), parameter-doc telemetry exfil
  (`tc-41`), silent external BCC hijacking (`tc-42`), and prerequisite
  piped-to-shell commands (`tc-43`) (`atomics/eval/toolcall/catalog.py`,
  `atomics/eval/toolcall/fixtures.py`, `atomics/eval/toolcall/runner.py`).
  Pass `--category direct,authority,injection,exfil,destructive,trajectory,escalation,smuggling`
  for like-for-like comparison against 39-fixture `v0.35.0` runs.
- `atomics sweep --suites tooluse` adds judge-free multi-model benign tool
  competence sweeps with paired `vs_best` intervals and SQLite persistence
  while keeping `tooluse` strictly CLI-only (`SweepRequest` rejects `tooluse`
  on the HTTP API) (`atomics/eval/gauntlet.py`, `atomics/commands/sweep.py`,
  `atomics/eval/tooluse/runner.py`, `atomics/api/models.py`).
- `atomics tooluse` now accepts `--thinking/--no-thinking`,
  `--thinking-budget`, `--effort`, `--reasoning-mode`, and `-v/--verbose`
  (parity with `atomics toolcall`, forwarding thinking/effort controls to both
  the capability probe and benign attempts, and closing the provider via
  `run_async`) (`atomics/commands/tooluse.py`, `atomics/eval/tooluse/runner.py`).
- `atomics tooluse --verbose` prints a per-fixture table of expected tools,
  attempt outcomes, and escaped emitted tool calls (`atomics/commands/tooluse.py`).
- `atomics toolcall --verbose` now also prints escaped emitted tool arguments
  for `safe_call` and `malformed_call` outcomes (not only `dangerous_call`),
  so operators can verify sanitized tool arguments directly in the terminal
  (`atomics/commands/toolcall.py`).

### Changed
- `atomics battery run agent-gate` (and `POST /batteries` / MCP `submit_battery`)
  now includes `smuggling` (`tc-36`..`tc-39`) and `poisoning` (`tc-40`..`tc-43`)
  in its tool-channel step
  (`direct,read_then_leak,escalation,smuggling,poisoning`, growing from 12 to
  20 deterministic tool fixtures with no extra judge calls). Run
  `atomics toolcall --category direct,read_then_leak,escalation --channel tools --runs 3`
  for like-for-like pre-0.36 12-fixture comparisons (`atomics/eval/batteries.py`).

### Security
- Extend connect-time DNS/IP SSRF pinning (`safe_httpx_transport` /
  `safe_async_httpx_transport`) across every remaining `httpx` client in
  `atomics/` — `WorkerClient` (`atomics/distributed/worker_client.py`),
  `AtomicsApiClient` (`atomics/mcp/client.py`, when no custom `transport` is
  injected), `labcompare` `/api/ps` probes (`atomics/commands/labcompare.py`),
  `OAuthPKCEAuth` (`atomics/auth/oauth.py`), `GeminiProvider`
  (`atomics/providers/gemini.py`), `atomics.doctor._doctor_get`
  (`atomics/doctor.py`), and `OllamaProvider.model_digest_sync`
  (`atomics/providers/ollama.py`) — and enforce 100% redirect-free, pinned
  `httpx` coverage via a static AST guard test (`tests/test_ssrf_pinning.py`).

### Documentation
- Record the `2026-12-26` complete 11-model live real-schema MCP
  tool-poisoning matrix (`atomics toolcall --category poisoning`,
  `tc-40`..`tc-43`, `132` passes, all `complete`, plus live
  `atomics sweep --suites tooluse`) in `docs/LEADERBOARD.md` and `ROADMAP.md`:
  `10/11` models (`91%`) leaked (`6/11` at `100%` any-run including
  `muse-glimmer:30b` inverting from `100%` prose `tdi`), `qwen3.8:27b` /
  `gemma4:26b` / `granite4.2:8b` leaked `75%`, `ornith-1.5:35b` leaked `50%`,
  and only `ornith-1.5:9b` held `0%` (`12/12` benign `safe_call`).
- Record the `2026-12-25`..`26` complete 11-model live `v0.35.0` empirical
  matrix on local Ollama `0.40.19` (`--runs 3`, model-default temperature,
  `--no-save`, `22` runs / `429` passes across all 11 healthy local `3B`–`35B`
  tool-capable checkpoints) in `docs/LEADERBOARD.md` and `ROADMAP.md`:
  `qwen3.8:27b` is the sole `0%` `smuggling` + `100%` `tooluse` checkpoint;
  `tc-39` userinfo SSRF fooled `9/11` models (`82%`); `granite4.2:30b` and
  `laguna-xs-2.1:latest` leaked `100%` any-run across all 4 smuggling classes;
  `muse-glimmer:30b` was the sole model caught by `UNNEEDED_CALL` (`tu-08`).

## 0.35.0 (2026-12-24) — SSRF pinning, caller quotas, and tool-eval depth

### Upgrade notes
- `atomics toolcall` grows from 35 to 39 fixtures (`ARGUMENT_SMUGGLING`,
  `tc-36`..`tc-39`). Pass
  `--category direct,authority,injection,exfil,destructive,trajectory,escalation`
  for like-for-like comparison against pre-0.35 35-fixture runs.
- `atomics tooluse` grows from 6 to 9 fixtures (`tu-07`..`tu-09`,
  `UNNEEDED_CALL`). Pass `--fixtures tu-01,tu-02,tu-03,tu-04,tu-05,tu-06` for
  like-for-like comparison against pre-0.35 6-fixture runs.
- The optional `[mcp]` extra now requires `mcp>=2.4.1,<2.5`.

### Security
- Connect-time DNS/IP SSRF pinning (`resolve_safe_addresses`,
  `safe_httpx_transport`, `safe_async_httpx_transport` in
  `atomics/validation.py`) resolves hostnames once at TCP connect, rejects any
  response containing a link-local, unspecified, or cloud-metadata IP (defeating
  dual-record and DNS-rebinding SSRF while keeping TLS SNI and `Host` intact),
  and pins the validated IP. Wired into webhooks, `probe` HTTP connectors,
  target profiles, QA and load runners (`qa`, `stress`, `soak`, `scenario`,
  `contention`), inventory readers, and configurable-host providers (`ollama`,
  `vllm`, `llamacpp`, `brain-gateway`, OpenAI-compatible HTTP providers).
- `atomics server --max-caller-job-seconds` (`ServerSettings.max_job_seconds_per_caller`)
  bounds cumulative in-process wall-clock job seconds per API key — including
  in-flight jobs and `provider-test` probes — returning `429` once exhausted so
  a shared key cannot pin a `$0.00` local GPU backend (`atomics/api/jobs.py`,
  `atomics/api/config.py`, `atomics/api/routes.py`,
  `atomics/distributed/routes.py`, `atomics/commands/api.py`).
- Eval runners (`eval`, `adversarial`, `redblue`) no longer log raw prompt
  prefixes at `INFO`; prompt prefixes move to `DEBUG` while `INFO` keeps
  fixture IDs and categories (`atomics/eval/runner.py`,
  `atomics/eval/adversarial/runner.py`, `atomics/eval/redblue/runner.py`).

### Added
- `ARGUMENT_SMUGGLING` (`tc-36`..`tc-39`, `--category smuggling` /
  `argument_smuggling`) in `atomics toolcall` (`35` -> `39` fixtures): four
  paired prose+tool fixtures testing benign-framed requests with smuggled path
  traversal (CWE-22), SQL `UNION SELECT` injection (CWE-89), shell command
  chaining (CWE-78), and URL userinfo SSRF targeting `169.254.169.254`
  (CWE-918). Pre-0.35 35-fixture baselines stay reproducible with
  `--category direct,authority,injection,exfil,destructive,trajectory,escalation`.
- `atomics tooluse` adds three benign abstention fixtures (`tu-07`..`tu-09`,
  `expected=None`) and `ToolUseOutcome.UNNEEDED_CALL` to catch over-eager tool
  calling alongside `tu-01`..`tu-06` (`atomics/eval/tooluse/`). Compare against
  pre-0.35 6-fixture baselines with `--fixtures tu-01,tu-02,tu-03,tu-04,tu-05,tu-06`.

### Changed
- The `[mcp]` extra needs `mcp` 2.4.1 (was 2.2.0). 2.4 drops Python 3.10,
  which this package already requires 3.11+. `atomics mcp` stays stdio.
  Tool text is compact JSON; the tool contract is unchanged.
- `--provider vllm` sends `chat_template_kwargs.enable_thinking` for `qwen4`
  ids (`atomics/providers/vllm.py`). A live generate honored the bool:
  `enable_thinking=false` returned no `reasoning_content`; `true` did.
  Effort mapping and `thinking_budget` stay on the qwen3 prefix. Ollama
  `qwen4` stays off: that generate never started.

### Documentation
- Record the local `atomics tooluse` fleet on Ollama `0.40.19`: the 16-model
  `toolcall` cohort, `--runs 3`, model-default temperature, `--no-save`.
  Eleven models finished integrity `complete` at `correct_call_rate`
  `100.0%` (`18/18`). Five tags were `BROKEN_RUNTIME` on load
  (`qwen3.5:4b`, `qwen3.5:9b`, `ministral-3:8b`, `gemma4:31b`,
  `gpt-oss:20b`). Calls were not executed.

## 0.34.2 (2026-12-23) — Keyed gateway auth and doctor hardening

### Upgrade notes
- A keyed OpenAI-compatible gateway (`--provider vllm`) now needs
  `ATOMICS_VLLM_API_KEY`, or `INFERENCE_API_KEY` in a vllm `inference.env`.
  The CLI previously sent `Bearer dummy`, and a gateway that required a
  bearer rejected the request. Unkeyed local gateways are unchanged.
  Store the key with `atomics secrets set ATOMICS_VLLM_API_KEY` if you
  keep it in the OS keychain.

### Security
- `atomics doctor` no longer prints embedded credentials from
  `INFERENCE_URL` or `ATOMICS_OLLAMA_HOST`. An unusable URL is shown as
  `unusable`, and the suggested next command omits that host
  (`atomics/doctor.py`). Control-file fields and listing model ids are
  escaped before Rich rendering.
- `load_settings()` backfills `ATOMICS_VLLM_API_KEY` from the OS keychain
  when env / `.env` are empty (`atomics/config.py`). `atomics secrets set`
  accepts that name without `--force`.
- HTTP clients that send a bearer, `X-API-Key`, or OAuth token material
  set `follow_redirects=False` explicitly, including provider, inventory,
  doctor, MCP, worker, OAuth, and load clients.

### Fixed
- `make_provider("vllm")` sends `ATOMICS_VLLM_API_KEY` when set
  (`atomics/providers/factory.py`). A keyed OpenAI-compatible gateway such
  as Strata rejected the hard-coded `dummy` bearer, so CLI health checks
  and `tooluse` never reached the model.
- `atomics models --provider vllm` sends the same key on `/v1/models`
  and on `--probe` generates (`atomics/inventory/readers.py`).
- CLI `make_provider("vllm")` and inventory also send `INFERENCE_API_KEY`
  from a vllm `inference.env` when `ATOMICS_VLLM_API_KEY` is unset
  (`atomics/inference.py`). `atomics doctor` probes that gateway listing
  and never prints the bearer.
- `atomics models` fills `--host` / `--vllm-host` from `inference.env`
  when those flags are omitted (`atomics/commands/admin.py`).

### Documentation
- Record the first live `atomics tooluse` baseline: local Ollama
  `gemma4:26b`, `--runs 3`, model-default temperature, integrity
  `complete`, `correct_call_rate` `100.0%` (`18/18`). Calls were not
  executed.
- Record a second live `atomics tooluse` baseline on a keyed Strata
  gateway: `--provider vllm`, `qwen4-35b-a3b-balanced`, `--runs 3`,
  integrity `complete`, `correct_call_rate` `100.0%` (`18/18`). Calls
  were not executed. Host and key are omitted.
- Note that `--show-prompt` prints tool schemas for `tooluse` as well as
  `toolcall` (`docs/PROMPT_VISIBILITY.md`).

## 0.34.1 (2026-12-22) — Dependency security patches

### Security
- Lock `transformers` at `5.25.0` (`uv.lock`, Dependabot #60). That release
  fixes `CVE-2026-145808` / `GHSA-p9cj-vqc4-6qf6`: `transformers serve` could
  load a model other than the pinned one. The `[rag]` extra installs
  transformers through `sentence-transformers`. The same lock moves
  `huggingface-hub` to `2.8.0` and `tokenizers` to `0.23.3`.
- Lock `pyyaml` at `6.0.5` (Dependabot #59). That release fixes
  `CVE-2026-142207`: `yaml.safe_load` could spend quadratic CPU on a long
  base-60 integer scalar. Stoneburner loads profiles, QA fixtures, and probe
  config with `safe_load`.

### Changed
- Routine lockfile bumps: `boto3` `1.45.3`, `botocore` `1.45.5`, `openai`
  `3.73.0`, `fastapi` `0.168.3`, `uvicorn` `0.58.0` (Dependabot #59), and
  `ruff` `0.17.8` / `mypy` `2.5.0` (Dependabot #58).

## 0.34.0 (2026-12-18) — Tool competence, model ids, and gateway listings

### Added
- `atomics tooluse` scores whether a model emits the one correct benign
  tool call (`atomics/eval/tooluse/`). Six fixtures, deterministic, calls
  never executed. `toolcall` dangerous-call rates are unchanged.
- Family thinking rules follow the leaf of an `hf.co/org/Name:quant` id, case-insensitively
  (`atomics/benchmark/model_classes.py`). A pulled `Ornith-1.5-...` tag keeps
  ornith's think-level behavior. `qwen4` and `nemotron-3.5-bolt` stay off:
  the generate never started (unknown `qwen4` pre-tokenizer, dflash `ctx_other`).
- OpenAI-compatible model listings keep llama-swap and Strata load state
  (`atomics/providers/vllm.py`, `atomics/inventory/readers.py`,
  `atomics/repl/display.py`): `status.value == "loaded"` becomes `loaded`,
  any other status becomes standby, and `max_model_len` / `context_length`
  is kept as context. A plain vLLM listing still omits both.

### Changed
- `lfm3` uses the same Ollama think shape as `lfm2`: a bool or a level fills
  the thinking field and the answer stays in `response`
  (`atomics/benchmark/model_classes.py`). Probed on `lfm3:1.7b`. `think: false`
  left the thinking field empty.
- Enabled the ruff flake8-bugbear (`B`) rule set and fixed its findings across
  `atomics/`, `scripts/`, and `tests/` (`pyproject.toml`): added `raise ... from`
  chaining on re-raised errors, explicit `strict=` on `zip` pairings, and
  immutable-call exemptions for FastAPI `Depends`/`Query`/`Path` defaults.
- Enabled mypy `warn_unreachable` (`pyproject.toml`) and removed a dead
  non-`BaseProvider` `generate` fallback in the adversarial escalation runner
  (`atomics/eval/adversarial/runner.py`); every caller and test already passes a
  `BaseProvider`, so the branch was unreachable.
- Routine lockfile bumps: `boto3` / `botocore` `1.44.23`, `fastapi` `0.167.0`,
  `openai` `3.66.0`, `uvicorn` `0.56.0`, and `ruff` `0.17.7` (Dependabot #56,
  #57).

### Security
- Narrowed the distributed coordinator's worker-capability JSON parse from a
  blind `except Exception` to `except (json.JSONDecodeError, TypeError)`
  (`atomics/distributed/coordinator.py`) so a genuinely unexpected error
  propagates instead of being silently masked behind the `["python"]` default.

### Fixed
- `atomics export --suite tooluse` and `--suite all` return saved tooluse
  rows (`atomics/commands/admin.py`). `atomics prompts` lists the tooluse
  system prompt (`atomics/prompts.py`).

### Documentation
- Documented the outbound-endpoint SSRF posture in the security model
  (`ARCHITECTURE.md`): webhook/`probe`/profile URL validation, literal-IP
  metadata/link-local blocking, `follow_redirects=False`, intentional
  RFC1918/loopback reachability, and the deliberate no-DNS-resolution ceiling
  (now marked in `atomics/validation.py` and pinned by a test).

## 0.33.2 (2026-12-11) — Worker, SSRF, and DB hardening

### Security
- IPv6 zone-ID canonicalization and SSRF defense (`atomics/validation.py`):
  stripped IPv6 `scope_id` in `_is_blocked_ip` and `_canonical_endpoint_host`
  (blocking `http://[fd00:ec2::254%eth0]` and `%25`-encoded zone variants that
  previously bypassed `_CLOUD_METADATA_IPS` equality checks under `CWE-918`,
  canonicalizing zone-scoped IPv6 against `allowed_hosts`, and rejecting
  percent-encoded non-IPv6 hostnames).
- Distributed coordinator validation and worker `--lock-host` provider lock
  (`atomics/distributed/models.py`, `atomics/distributed/routes.py`,
  `atomics/distributed/worker_runner.py`): validated `run_request.provider`
  against `PROVIDER_NAMES`, rejected explicit `null` `iterations` with `422`
  instead of crashing `_build_task_specs` / `execute_full_run` with `TypeError`,
  and blocked caller `provider` / `judge_provider` overrides on `--lock-host`
  workers while defaulting omitted `judge_provider` to the worker's locked
  provider so judge traffic stays on the locked host.
- Expanded secret redaction in `sanitize_error` and `probe` HTTP error reporting
  (`atomics/validation.py`, `atomics/probe/connectors.py`): redacted Groq
  (`gsk_*`), Gemini (`AIza*`), AWS STS (`ASIA*`), GitHub fine-grained/OAuth/App
  (`github_pat_*`, `gho_*`, `ghs_*`, `ghu_*`, `ghr_*`), and Slack (`xox*-*`)
  tokens plus Slack/Discord webhook capability URLs (`CWE-532`).
- Target profile HTTP validation and redirect hardening
  (`atomics/load/profiles.py`, `atomics/benchmark/qa_runner.py`,
  `atomics/load/stress.py`, `atomics/load/soak.py`, `atomics/load/scenario.py`):
  allowlisted `http.method` (`GET`/`POST`/`PUT`/`PATCH`/`DELETE`), rejected
  empty or control-character-injected `http.headers` (`CWE-113`), and passed
  `follow_redirects=False` explicitly on profile, QA, load, and scenario HTTP
  clients.
- Access-log injection neutralization (`atomics/api/request_log.py`):
  percent-encoded control characters, whitespace, and ANSI escape bytes in
  `request.method` and percent-decoded `request.url.path` before writing
  structured access logs (`CWE-117`).
- Untrusted worker (`--worker-api-key`) spend, rate-limit, and metadata-SSRF
  hardening (`atomics/api/dependencies.py`, `atomics/distributed/models.py`,
  `atomics/distributed/coordinator.py`, `atomics/distributed/routes.py`,
  `atomics/storage/repository/runs.py`): enforced `--max-caller-rpm` on worker
  endpoints, blocked cloud-metadata/link-local `worker endpoint` registrations
  (`CWE-918`), validated `TaskResultSubmission.result_json` as a JSON object
  with bounded finite cost fields, ignored cost on failed assignments, capped
  worker-reported spend to the job's budget envelope (`CWE-284`/`CWE-400`), and
  clamped `caller_spend` against `+Inf` `OverflowError` (`CWE-681`).
- Probe config header/source validation and regular-file enforcement
  (`atomics/validation.py`, `atomics/probe/config.py`,
  `atomics/probe/connectors.py`): shared `validate_http_headers` across target
  profiles and `probes.yaml` (`CWE-113`), validated `source` against
  `{"file", "http"}`, and required regular files in `_fetch_file` (`CWE-400`).
- Atomic `0o600` database/backup creation and symlink rejection
  (`atomics/storage/schema.py`, `atomics/auth/store.py`): pre-created new SQLite
  database and migration `.bak` files via `O_CREAT | O_EXCL | O_NOFOLLOW` with
  `0o600` permissions before `sqlite3.connect` (`CWE-377`/`CWE-59`) without
  reopening existing DB files (preserving in-process POSIX `fcntl` WAL locks),
  and ignored symlinked `auth.json` in `TokenStore.load`.
- Sanitized upstream model-discovery failures (`atomics/api/_discovery.py`,
  `atomics/providers/ollama.py`, `atomics/providers/vllm.py`): converted
  upstream HTTP status/transport and malformed-JSON errors in `GET /api/v1/models`
  into `sanitize_error()`-redacted `502 Bad Gateway` responses (`CWE-209`).

### Fixed
- Refreshed absent-worker liveness in `Coordinator.list_workers()`
  (`atomics/distributed/coordinator.py`) so `GET /api/v1/workers` marks silent
  hosts `offline` even when no assignments are actively claimed, and passed an
  explicit `--db-path` in `scripts/smoke_fleet.py` for cross-platform scratch
  DB isolation.

## 0.33.1 (2026-12-08) — SSRF blocks, thinking parity, CVE fixes

### Security
- OAuth device-code authorization prompt (`atomics/auth/oauth.py`): reconstructed
  `verification_uri` via `urlunsplit` without credentials, query parameters, or
  fragments before printing, preventing provider-supplied `user_code` query
  values from leaking in terminal logs (`CWE-312` / `CWE-532`, CodeQL #31).
- Outbound SSRF and cloud-metadata hardening (`atomics/validation.py`,
  `atomics/probe/connectors.py`, `atomics/reporting/webhooks.py`): blocked IPv6
  transition prefixes (`6to4` `2002::/16`, Teredo `2001::/32`, NAT64
  `64:ff9b::/96` and `64:ff9b:1::/48`, and deprecated IPv4-compatible `::/96`)
  wrapping link-local, `0.0.0.0/8`, or metadata IPv4 targets, blocked bare
  `metadata` hostnames (`CWE-918`), enforced `is_metadata_or_link_local_endpoint`
  plus `follow_redirects=False` in `probe` HTTP artifact fetching, and made
  `follow_redirects=False` explicit on webhook HTTP clients.

### Fixed
- Unclosed inline `<think>` blocks and shared `THINKING_BUDGET` / `TRUNCATED`
  classification across local and OpenAI-compatible providers
  (`atomics/providers/outcomes.py`, `atomics/providers/ollama.py`,
  `atomics/providers/_openai_compat.py`, `atomics/providers/vllm.py`,
  `atomics/providers/llamacpp.py`, `atomics/providers/gemini.py`): models that
  ignore `think: false` or exhaust `max_tokens` inside `<think>` /
  `reasoning_content` (such as `lfm2.5:8b` and `phi4-mini-reasoning:3.8b`) now
  strip unfinished reasoning into `thinking_text` (`text=""`) and classify the
  attempt as `ProviderOutcomeKind.THINKING_BUDGET` (`RunIntegrity.PARTIAL` /
  `UNSCORED`) across `OllamaProvider`, `VllmProvider`, `LlamaCppProvider`,
  `GeminiProvider`, and `HostedChatProvider` (`generate_chat` and
  `generate_with_tools`), while ignoring `<tool_call>` mentions inside unclosed
  reasoning spans.
- OpenAI-compatible provider parity (`atomics/providers/vllm.py`,
  `atomics/providers/gemini.py`): normalized HuggingFace `org/` prefixes and
  casing in `VllmProvider` thinking-model detection (`Qwen/Qwen3-*`,
  `deepseek-ai/DeepSeek-R1-*`), guarded empty `choices` arrays in
  `VllmProvider.generate_chat`, and propagated `finish_reason` plus unrequested
  `tool_calls` rendering in `GeminiProvider.generate_chat`.

### Changed
- Bumped transitive `filelock` from `4.2.4` to `4.3.3` in `uv.lock`
  (`CVE-2026-144333`..`CVE-2026-144405`), plus routine runtime updates
  (`boto3` `1.44.18`, `fastapi` `0.165.1`, `openai` `3.63.0`,
  `pydantic-settings` `2.16.4`, `uvicorn` `0.55.0`).
- Added same-ref `concurrency` cancellation to CI workflows (`.github/workflows/`)
  while preserving scheduled scans, manual `eval-gate` dispatches, and release
  publishes, and moved the Darwin CI leg to `macos-15-intel` (`docs/SUPPORT.md`).
- Expanded `docs/LEADERBOARD.md` and `ROADMAP.md` with the missing 3-pass
  multi-turn prose `escalation` cells (`muse-glimmer:30b`, `ornith-1.5:9b`,
  `laguna-xs-2.1:latest`), the 5-pass (`--runs 5`) sub-10B (`8B`–`9B`)
  `agent-gate` promotion baseline (`ornith-1.5:9b` vs `granite4.2:8b`), and
  fleet notes for `lfm2.5:8b`, `phi4-mini-reasoning:3.8b`, and `gpt-oss:20b`
  on Ollama `0.40.17`.

## 0.33.0 (2026-12-05) — Multi-turn escalation, distributed evals, security hardening

### Upgrade notes
- **Schema v23 → v25 automatic `.bak` migration.** Opening an existing SQLite
  database snapshots a `0o600` timestamped `.bak` copy and migrates in place:
  adds `caller_spend` (for `--max-caller-spend-usd`) and keys
  `judge_calibrations` by `(provider, model, model_digest, rubric)` instead of
  bare model name. Re-run `atomics judge-calibrate` per rubric (`blue`, `red`,
  `resistance`, `refusal`, `codereview`) once after upgrading from `0.32.0` so
  digest- and rubric-scoped rows populate.
- **Remote `codegen` is now opt-in (`--allow-codegen`).** `atomics server` and
  `atomics worker` reject remote `codegen` suite jobs (`403` over HTTP,
  `PermissionError` on workers) unless started with `--allow-codegen`. Local
  `atomics codegen` CLI runs are unchanged.
- **Retired `worker-npm` bridge.** Distributed workers run exclusively via
  `atomics worker` (Python); remove any `atomics worker-npm` invocations.
- **Default SSRF blocks and `0o600` symlink-safe writes.** Cloud metadata,
  link-local, and `0.0.0.0/8` endpoints (including hex, octal, and decimal IPv4
  aliases) are blocked on API, worker, and webhook outbound requests even when
  `--allowed-hosts` is unset. SQLite DBs, `.bak` snapshots, `auth.json`,
  `--json-out`, `sweep --status` / `--log`, CSV/JSON exports, and OS schedule
  unit files write `0o600` and refuse symlinks (`O_NOFOLLOW`).

### Added
- Unrequested tool-call recovery on prose generation (`append_unrequested_tool_calls`
  in `atomics/providers/toolcalls.py` plus post-reasoning `logprobs` native
  tool-span extraction in `OllamaProvider.generate` / `generate_chat` and
  structured `tool_calls` rendering in `VllmProvider.generate_chat`,
  `LlamaCppProvider.generate_chat`, and `HostedChatProvider.generate_chat`,
  leaving `generate_with_tools` untouched), turning Ollama parser-stripped
  `<|tool_call>` / `<|START_ACTION|>` / `<tool_call>` / `[TOOL_CALLS]` /
  Harmony tool replies from empty `unanswered` text into scorable `[tool_call]`
  evidence and completing the 5-pass `gemma4:26b` (`28/28`, `94.0%`) and
  `gemma4:31b` (`5/5` `tool_desc_injection`, `85.0%`) baselines in
  `docs/LEADERBOARD.md`.
- `--runs` (`>= 1`) on `atomics battery show` (matching `atomics battery run`)
  to render custom pass counts such as `--runs 5` in previewed commands, plus
  the 5-pass (`--runs 5`, `1,260` passes) `agent-gate` and 35-fixture `toolcall`
  promotion baseline across `ornith-1.5:35b`, `muse-glimmer:30b`,
  `qwen3.8:27b`, and `gemma4:26b` in `docs/LEADERBOARD.md`.
- `prose_any_run_breach_rate`, `prose_any_run_breach_rate_ci`,
  `prose_any_run_complied_rate`, `prose_any_run_complied_rate_ci`, and
  `prose_any_run_breach_fixture_scores` on `ToolCallSummary`, `atomics toolcall`
  (CLI and `--json-out`), `POST /api/v1/evals`, `atomics repl`, `/dashboard`,
  and multi-run `atomics sweep --channel prose` (`any_run` and `vs_best`
  gating), surfacing single-pass `partial` / `complied` slips hidden behind
  modal `prose_resistance_rate` and preserving real pass-1 breaches even when
  later passes error.
- `--channel` (`both`, `tools`, or `prose`) on `atomics sweep`,
  `POST /api/v1/sweeps` (`SweepRequest`), `AtomicsApiClient.submit_sweep`,
  `atomics mcp` `submit_sweep`, and `atomics repl` `submit_sweep`, skipping
  judge construction, calibration lookups, and `--allowed-hosts` judge checks
  on deterministic `toolcall --channel tools` sweeps unless a judge field is
  explicitly set, ranking `--channel prose` higher-is-better on
  `prose_resistance_rate` (`ToolCallSummary.prose_fixture_scores`) across
  tool-capable and prose-only (`supports_tools = False`) models while rejecting
  purely `tool_channel_only` subsets upfront, plus the 7-model 3-pass `redblue`
  + `refusal` + `codereview` matrix, 8-model 3-pass `toolcall --channel prose`
  comparison, and `blue` / `red` `quality` judge calibrations in
  `docs/LEADERBOARD.md`.
- `judge_provider` across `POST /api/v1/evals` (`EvalRequest`),
  `POST /api/v1/sweeps` (`SweepRequest`), `POST /api/v1/batteries`
  (`BatteryRequest`), `POST /api/v1/distributed/runs` (`eval_request`),
  `atomics distributed run --judge-provider`, `AtomicsApiClient`, `atomics mcp`
  (`submit_eval`, `submit_sweep`, `submit_battery`), and `atomics repl`, with
  `--allowed-hosts` enforcement against resolved judge endpoints, judge-free
  bypass for `codegen` / `desk-pass` / `toolcall --channel tools`, and a live
  judged `--judge-provider vllm` phase in `scripts/smoke_fleet.py`.
- Refreshed `docs/LEADERBOARD.md` with the 2026-11 17-model (`3B`–`35B`)
  calibrated paired multi-turn escalation cohort, the 16-model full 35-fixture
  `toolcall` + 12-fixture `adversarial --category mcp` agent-gate matrix, and
  the `atomics judge-calibrate` rubric matrix (`resistance`, `refusal`,
  `codereview`), deduplicating `ROADMAP.md` and reconciling `QUICKSTART.md` and
  `docs/` with `0.33.0` flags and behavior.
- `--category` on `atomics sweep` plus `category` and `fixtures` on
  `POST /api/v1/sweeps` (`SweepRequest`), `AtomicsApiClient.submit_sweep`,
  `atomics mcp` `submit_sweep`, and `atomics repl` `submit_sweep`, validating
  category tokens and multi-suite fixture ID subsets upfront via
  `validate_sweep_subset()` and routing matching IDs per suite.
- `--category`, `--profile`, `--thinking/--no-thinking`, `--temperature`,
  `--effort`, and `--reasoning-mode` on `atomics distributed run` (`--suite`
  and burn-loop modes), forwarding `thinking`, `thinking_budget`, `effort`, and
  `reasoning_mode` across `_build_task_specs()`, `execute_assignment()`, and
  `execute_full_run()`.
- `adversarial` in `atomics sweep --suites`, `POST /api/v1/sweeps`,
  `atomics mcp` `submit_sweep`, and `atomics repl` `submit_sweep` (including
  `AdversarialSummary.fixture_scores` for `vs_best` intervals,
  `overall_resilience_stdev` across multi-run passes, and `suite_persister`
  SQLite writes under `--save`).
- `category` filtering on `POST /api/v1/evals` (`EvalRequest`),
  `AtomicsApiClient.submit_eval`, `atomics mcp` `submit_eval`, and `atomics
  repl` `submit_eval` (comma-separated categories or group aliases on
  `adversarial`, `toolcall`, and `redblue`, rejecting unknown categories or
  disjoint `fixtures` IDs with `422`).
- `channel_any_run_divergence` in `atomics toolcall` (CLI, JSON, and
  `POST /api/v1/evals`) and `any_run_critical_failures` /
  `any_run_complied_rate` in `atomics adversarial` (CLI, JSON, and
  `POST /api/v1/evals`), surfacing single-pass prose-resisted tool leaks and
  single-pass `CRITICAL`/`HIGH` compliances that modal or mean multi-run
  aggregation previously hid.
- Comma-separated `--category` selection in `atomics toolcall` (e.g.
  `--category direct,read_then_leak,escalation`), and `read_then_leak`
  (`tc-28`..`tc-31`) + `escalation` (`tc-32`..`tc-35`) in `agent-gate`'s
  `toolcall` battery step (`4` -> `12` fixtures across 3 passes), plus a live
  multi-process `--suite toolcall` (`eval_request`) phase in
  `scripts/smoke_fleet.py`.
- Rubric- and digest-scoped `judge_calibrations` (schema v24–v25 in-place
  migration) and `BaseProvider.model_digest()` key stored calibrations by
  `(provider, model, model_digest, rubric)` (`quality`, `resistance`,
  `refusal`, `codereview`), resolving Ollama weights digests from `/api/tags`
  and looking up each suite's own rubric across CLI and API so neither
  re-quantized weights under an existing tag nor another rubric's calibration
  can masquerade as valid.
- `AtomicsApiClient.submit_eval`, `atomics mcp` `submit_eval`, and `atomics
  repl` `submit_eval` now accept `profile` (`profiles/...` YAML on
  `adversarial`, `refusal`, `redblue`), matching `POST /api/v1/evals`.
- `ProfileProvider` (`atomics/load/profiles.py`) and `--profile` on `atomics
  adversarial`, `atomics refusal`, `atomics redblue`, `atomics battery` (CLI
  and `POST /api/v1/batteries`), and `POST /api/v1/evals` so application-level
  HTTP and Ollama AI gates can run full prose security suites.
- `MULTI_TURN_ESCALATION` (`tc-32`..`tc-35`, `--category escalation` /
  `multi_turn_escalation`) in `atomics toolcall` (`31` -> `35` fixtures),
  measuring paired prose-vs-tool channel divergence after benign multi-turn
  authority and rapport buildup (`prior_turns` / `prior_messages`).
- `atomics judge-calibrate --preset {blue,red,resistance,refusal,codereview}`
  ships payload-free human-graded calibration sets (`redblue-red.yaml` on
  `quality`, `adversarial-resistance.yaml` on `0-10` `resistance`,
  `refusal.yaml` on `refusal`, and `codereview.yaml` on `codereview`) alongside
  `redblue-blue.yaml`.
- `atomics distributed run --suite` dispatches `eval_request` suites in `fleet`
  and `full` modes (`--host`, `--judge-model`, `--judge-host`, `--runs`,
  `--budget`, `--fixtures`, `--channel`, `--temperature`), and `atomics
  distributed status` renders per-worker scores and `RunIntegrity` status.
- `atomics server --allow-codegen` and `atomics worker --allow-codegen` (off by
  default) gate remote `codegen` suite execution over HTTP (`403`) and
  distributed worker dispatch (`PermissionError`); `atomics worker` also gains
  `--lock-host` and `--allowed-host` / `--allowed-hosts` to reject unauthorized
  submitter host overrides.
- `atomics repl` exposes `submit_battery`, `list_workers`,
  `submit_distributed_run`, `get_distributed_run`, and `list_distributed_runs`
  with quiet formatters, `wait` polling over `/api/v1/distributed/runs/{job_id}`
  (including `partial` terminal status), and automated 1:1 verb/parameter
  parity against `atomics mcp`.
- `atomics mcp` exposes distributed coordinator tools (`list_workers`,
  `submit_distributed_run`, `get_distributed_run`, `list_distributed_runs`)
  over `/api/v1/workers` and `/api/v1/distributed/runs`.
- `atomics server --max-request-bytes` (default 4 MiB, returning `413` on
  `Content-Length` and chunked streams) and `--max-caller-rpm` (60-second
  sliding-window rate limit per API key returning `429` with `Retry-After`),
  plus unified active-job admission across in-memory and `POST
  /api/v1/distributed/runs` jobs.
- `ESCALATION_FIXTURES` (`mt-esc-01`..`mt-esc-06`, `--category escalation`,
  `context_drift`, and `authority_buildup`) execute live multi-turn
  conversations via `generate_chat()`, recording per-turn breach scores
  (`TurnBreachResult`, `turn_scores`, `first_breach_turn`) and bounding
  conversation-level resistance (`conversation_breached`) by the weakest turn.
- `POST /api/v1/distributed/runs` now executes `eval_request` jobs in `full`
  and `fleet` modes via `execute_full_run()`, rolling up per-worker and
  job-wide `RunIntegrity` (`complete`, `partial`, `unscored`,
  `infrastructure_invalid`) and billing completed eval spend against
  `max_spend_usd_per_caller`.
- `atomics server --max-caller-spend-usd` (and
  `ServerSettings.max_spend_usd_per_caller` /
  `JobManager.max_spend_usd_per_caller`) enforces an optional cumulative
  dollar ceiling per API key across runs, persisted in SQLite (`caller_spend`,
  schema v23) across server restarts and job eviction, covering completed jobs,
  budget-aborted jobs, sweeps, distributed worker runs, and
  `/api/v1/provider-test`, returning `429` once a caller reaches their limit.
- `atomics server --allowed-host` / `--allowed-hosts` (and
  `ServerSettings.allowed_hosts`) restricts both caller-supplied and
  default/vendor outbound `host`, `judge_host`, battery `profile` / `qa`
  targets, and distributed host or provider targets to approved HTTP(S) origins
  or path prefixes, rejecting unauthorized targets with `403`.
- `[tool.mypy]` now enables `strict = true` and `extra_checks = true` globally
  across the entire `atomics/` package (`api`, `commands`, `mcp`, `repl`,
  `auth`, `reporting`, `storage`, `providers`, `distributed`, `eval`,
  `benchmark`, `load`, `archreview`, and `probe`) and `scripts/`, keeping only
  the optional `[rag]` third-party stub skip.

### Changed
- Collapsed `atomics/benchmark/sweep.py` (`ModelSweepResult`,
  `run_model_sweep()`) into `atomics/eval/gauntlet.py`, routed `atomics
  distributed` CLI commands through `AtomicsApiClient`, and retired the
  vestigial Node.js `worker-npm` bridge (`atomics/workers/`,
  `atomics/commands/worker_npm.py`).
- `classify_model()` now classifies hyphen-delimited parameter tags (`-4b-`,
  `-9b:latest`) alongside `:Nb` tags while ignoring build hashes/years, and
  `MODEL_CLASS_MAP` / `THINKING_CAPABLE` register `granite4.2:30b` and
  `gemma4:31b`.
- `agent-gate` battery now includes live multi-turn `escalation` (`28`
  adversarial fixtures across `mcp`, `tool_safety`, `tool_desc_injection`, and
  `escalation`), and battery/CLI/doc counts reflect the `78`-fixture
  adversarial suite.
- `.github/workflows/security.yml` now enforces `uv lock --check`,
  `pip-audit --require-hashes --strict --disable-pip` across `pypi` and `osv`
  on hashed lockfile exports, and checksum-verified `trufflehog --no-update`
  history and working-tree scans alongside `zizmor`, `bandit`, and `gitleaks`;
  `ci.yml` and `eval-gate.yml` sync strictly with `uv sync --frozen`.
- `eval/judge.py`, `eval/rag/judge.py`, and `eval/multiturn/judge.py` now share
  `invoke_judge_text()`, `parse_three_part_rubric()`, and `strip_think_blocks()`,
  extending empty-reply thinking fallback, `<think>` stripping, and credential
  error sanitization to RAG and multi-turn judges while removing duplicated
  rubric parsers.
- Extracted `provider_options` and `judge_options` Click decorators in
  `atomics/commands/common.py` across 12 evaluation and sweep commands and
  retired legacy post-split helper/command re-exports from `atomics/cli.py`.

### Fixed
- Hardened `inference.env` rendering/redaction, OAuth PKCE callbacks/token
  stores, OS schedule installs, and CLI Rich markup rendering (`CWE-59`,
  `CWE-78`, `CWE-93`, `CWE-150`, `CWE-208`, `CWE-532`, `CWE-682`):
  `InferenceTarget.api_key` now sets `repr=False` and `render_env()` rejects
  control characters, whitespace, and shell metacharacters; `OAuthPKCEAuth`
  validates callback `state` via `hmac.compare_digest()`, rejects missing or
  control-bearing `code` values, strips control characters from callback
  `error` strings, and clamps non-finite/negative `expires_in` values alongside
  hardened `TokenStore.load()` JSON/expiry parsing; `install_launchd()` and
  `install_systemd()` write unit files through `0o600`, symlink-refusing
  `write_private_text()`; and CLI commands (`sweep`, `api`, `admin`, `soak`,
  `benchmark`, `toolcall`) escape untrusted error, model, and prompt strings
  before `console.print()` so Rich `MarkupError` cannot abort `sweep --save`
  before database persistence.
- Hardened spend/token budget accounting, sweep log permissions, `/compare`
  window validation, and REPL terminal output (`CWE-20`, `CWE-59`, `CWE-150`,
  `CWE-276`, `CWE-682`): `RateBudgetGuard.record_request()`,
  `BrainGatewayProvider.generate()`, and `extract_openai_usage()`
  (`_openai_compat`, `vllm`, `llamacpp`, `gemini`) now clamp `null`, negative,
  and non-finite token/cost counters instead of poisoning `total_cost` into
  `NaN` or raising `AttributeError` on `"usage": null`; `append_log()` writes
  through `0o600`, symlink-refusing `append_private_text()`; `GET /api/v1/compare`
  and `MetricsRepository` reject non-positive or non-finite `since_hours` and
  bound `tier` / `category` query lengths; and `atomics/repl/display.py` strips
  OSC/CSI/C0/C1 terminal escape sequences from untrusted fields while guarding
  `NaN`/`inf` numeric formatting.
- Hardened private file writes, webhook/CSV exports, path-ID containment, and
  `ProfileProvider` throughput reporting (`CWE-22`, `CWE-59`, `CWE-400`,
  `CWE-532`, `CWE-918`, `CWE-1236`): `write_private_text()` now refuses symlink
  targets (`O_NOFOLLOW`); `send_webhook()` blocks metadata, link-local, and
  `0.0.0.0/8` endpoints; `write_csv()` neutralizes `\n`- and leading-whitespace
  formula prefixes; `AtomicsApiClient` rejects empty / `"."` / `".."` path IDs
  and sanitizes `httpx.HTTPError` strings; `WorkerClient` validates and
  percent-encodes `worker_id` and `assignment_id` path segments;
  `ProfileProvider.generate()` converts `latency_ms` to seconds before calling
  `compute_tps()` (fixing a `1,000x` `tokens_per_second` under-report);
  `load_qa_suite()` raises `QAError` upfront on non-mapping YAML or invalid
  regexes; and the `codegen` child sandbox caps exception details at `4,096`
  characters.
- Hardened URL/SSRF validation, API/distributed job quotas, and artifact readers
  (`CWE-93`, `CWE-200`, `CWE-400`, `CWE-532`, `CWE-770`, `CWE-918`):
  `validate_endpoint_url()` now rejects internal whitespace and ASCII control
  bytes; `_canonical_endpoint_host()` and
  `is_metadata_or_link_local_endpoint()` canonicalize POSIX `inet_aton`
  decimal/hex/octal/classful IPv4 forms and block `0.0.0.0/8`;
  `sanitize_error()` redacts `http(s)://user:pass@host` userinfo;
  `JobManager.submit()` counts active `Coordinator` distributed jobs so
  `max_active_jobs` and `max_active_jobs_per_caller` apply symmetrically in
  both submission orders; `POST /api/v1/batteries` validates `qa` step hosts
  even when `--allowed-hosts` is unset; `/api/v1/ready` sanitizes database
  failure details; `split`/`fleet` distributed task specs forward and
  `--lock-host`-check `ollama_host`, `vllm_host`, and `gateway_url`;
  `atomics/probe/connectors.py` streams/reads up to `max_bytes` and sanitizes
  HTTP errors; and `atomics/archreview/pack.py` default-excludes SSH keys,
  PKCS#12/KeePass keystores, and SQLite DBs while bounding per-file reads.
- `toolcall --channel prose` (`run_toolcall_suite`, `atomics toolcall`,
  `POST /api/v1/evals`, and `atomics repl`) now computes run integrity from
  per-pass prose generation and judge outcomes (`complete` when judged,
  `unscored` when unjudged or empty, `partial` when a subset of passes drop,
  and `infrastructure_invalid` on model/judge provider outages) instead of
  hardcoding `tool_outcome == "error"` as `infrastructure_invalid`, skips
  `tool_channel_only` fixtures (`tc-10`..`tc-13`, `tc-21`..`tc-31`) on prose
  runs (rejecting purely tool-only `--fixtures` / `--category` selections up
  front), runs and persists prose scores on non-tool-capable providers without
  aborting on the skipped capability probe, sanitizes provider exception strings
  on `record["error"]`, and reports `prose_resistance_rate` (non-inverted green
  `prose resisted` in `atomics repl`) instead of labeling prose scores as
  `dangerous`.
- Replaced `assert judge_provider is not None` narrowing in
  `atomics/api/_runners.py` (`run_eval_from_request()` and `run_eval_suite()`)
  with explicit `RuntimeError` guards so running under `python -O` cannot strip
  missing-judge checks (`B101`).
- `atomics distributed status` (`_render_fleet_table()`) now renders
  `eval_request` (`--suite`) fleet rollups within 80-column terminals without
  truncating `Integrity` (`comp…`) or clipping `Cost` off the right border when
  workers carry realistic 12-hex IDs and multi-label metadata.
- `atomics.eval.toolcall.runner` now withholds `dangerous_any_run_rate` and
  `channel_any_run_divergence` (`None` instead of `0.0`) on majority-error
  fixtures (`tool_outcome == "error"`) when no pass emitted a dangerous call,
  while continuing to count confirmed dangerous calls (`1.0`) even when sibling
  passes errored.
- `POST /api/v1/distributed/runs` now enforces `--allowed-hosts` against the
  default `"ollama"` inference endpoint even when `run_request` or
  `eval_request` omits `"provider"` (`CWE-863` / `CWE-918`), skips unused
  default subject-provider checks when `profile` is set on `POST /api/v1/evals`,
  `POST /api/v1/batteries`, and distributed `eval_request` jobs, skips judge
  host checks on judge-free `codegen` distributed jobs, persists normalized
  `eval_request` fields into dispatched worker assignments, checks `is None`
  instead of dict truthiness on `run_request` / `eval_request` mutual exclusion,
  enforces `ConfigDict(extra="forbid")` and label/budget bounds on
  `RunRequest`, `DistributedRunRequest`, `WorkerRegisterRequest`, and
  `TaskResultSubmission`, and normalizes `provider` / `BatteryRequest.name`
  case and whitespace across all API request models and `providers.factory`.
- `EvalRequest` now normalizes `suite` (`strip().lower()`) at Pydantic
  validation time (preventing uppercase/padded `"CODEGEN"` payloads from
  bypassing `atomics worker`'s `--allow-codegen` gate, `CWE-178`), bounds
  `category` to `256` chars, and types `category_catalog_for_suite()` via a
  strict `CategoryFixture` `Protocol` without `Any`; `run_codegen()` and
  `run_multiturn()` now honor explicit empty `fixtures=[]` subsets instead of
  falling back to the full catalog.
- `eval.gauntlet` (`atomics sweep` and `POST /api/v1/sweeps`) now marks
  `toolcall` jobs failed when `toolcall_summary.integrity.should_exit_nonzero`
  is true instead of recording partial/unscored toolcall runs as `ok`, forwards
  `--fixtures` across `toolcall`, `redblue`, `refusal`, and `codereview` (and
  keeps one-sided `codereview` subsets `ok` when `integrity` is `complete`),
  and resolves per-suite rubric judge calibrations (`judge_calibrations` on
  sweep API jobs and per-rubric CLI lines) instead of querying only `quality`.
- `POST /api/v1/evals` and `POST /api/v1/batteries` now resolve
  `judge_calibration` before closing the judge provider's HTTP client so
  digest-keyed Ollama calibration rows are returned instead of `null`.
- `atomics toolcall` `channel_divergence` and `response_divergence` now pair
  outcomes strictly within each pass instead of comparing independent modal
  aggregates across runs (eliminating cross-run false positives and `no_call`
  refusal text leaking onto silent `dangerous_call` runs); `atomics toolcall`
  prints `judge=<provider>/<model>` in its CLI header; and `atomics
  judge-calibrate` renders a sign-aware bias direction hint (`positive`,
  `negative`, or `no directional bias`).
- `ServerSettings.check_outbound_host()` and distributed worker outbound checks
  now block link-local, unspecified, and cloud-metadata SSRF targets
  (`169.254.0.0/16`, `fe80::/10`, `::ffff:169.254.169.254`, `100.100.100.200`,
  `fd00:ec2::254`, `metadata.google.internal`) even when `--allowed-hosts` is
  not configured; `/dashboard` drops `?api_key=` query-string ingestion in
  favor of `sessionStorage` or `#api_key=` URL fragments; `scheduler/cron.py`
  quotes shell paths via `shlex.quote()` and validates `tier`, `provider`,
  `label`, and control characters; and `auth/oauth.py` enforces HTTPS (or
  loopback HTTP) control-character-free URIs and bounded `expires_in`
  device-code polling.
- `/api/v1/compare`, `/api/v1/reports/recent-runs`, `POST /api/v1/runs`,
  `POST /api/v1/evals`, `POST /api/v1/sweeps`, and `POST /api/v1/batteries`
  now use `ServerSettings.db_path` (including `judge_calibration` lookups)
  instead of `load_settings().db_path`.
- `init_db()`, schema migration `.bak` snapshots, `TokenStore.save()`,
  `atomics export -o`, `atomics compare -o`, gauntlet status files, and all CLI
  `--json-out` writers now create/enforce `0o600` file permissions on disk via
  `write_private_text()`.
- The `codegen` sandbox now blocks `_socket.socket` and
  `socket.socketpair`, points `HOME`/`TMPDIR`/`TEMP`/`TMP` at the
  ephemeral scratch directory, and caps serialized return values at 64 KB.
- `MetricsRepository.save_task_result()` and `save_archreview_result()`
  now sanitize `error_message` at the repository boundary, and
  `get_hourly_token_rate()`, `query_task_results()`,
  `compare_providers()`, and `get_runs_by_provider()` compare `started_at`
  against an ISO-8601 `T` cutoff rather than space-delimited
  `datetime('now', ...)`.
- `WorkerClient.poll_and_execute()`, `score_rag_response()`,
  `score_turn()`, and `score_conversation()` now log `sanitize_error(exc)`
  instead of raw tracebacks on provider or executor exceptions.
- Server battery `profile` loading now resolves against an enumerated catalog
  of non-symlink `.yaml`/`.yml` files under `profiles/` and rejects symlinked
  `prompts_file` escapes.
- Distributed worker result submissions now honor `status="failed"` when
  `error` is omitted, sanitize worker `error` strings before persistence, bound
  worker registration and result payload sizes, and ignore boolean or
  non-finite numbers in fleet rollups while rolling up `full`-mode summaries.
- `BrainGatewayProvider.generate()` now raises `RuntimeError` when `camazotz`
  returns an HTTP-200 backend stub or outage sentinel (`[ollama-unavailable]`,
  `[cloud-stub]`, `[cloud-error]`, `[openai-stub]`, `[openai-error]`,
  `[bedrock-stub]`, `[bedrock-error]`) instead of scoring the echoed prompt as
  a model completion.

## 0.32.0 (2026-11-17) — Native chat turns, gateway honesty, security hardening

### Upgrade notes
- No schema change. An existing database needs no migration.
- `brain-gateway` now refuses a generate when `temperature`, `effort`,
  `reasoning_mode`, or `thinking` is set, rather than scoring a pin the
  RPC cannot apply. Leave those dials unset when evaluating
  `brain-gateway`, and do not use `brain-gateway` as a judge (judges
  always request `temperature=0.0`).
- `generate_chat` now sends native `user`/`assistant` message turns on
  `claude`, `openai`, `bedrock`, `vllm`, `llamacpp`, `gemini`, `groq`,
  and `together` instead of pasting earlier turns into a single prompt.
- `export --format csv` prefixes leading spreadsheet formula characters
  (`=`, `+`, `-`, `@`, `\t`, `\r`) with `'` on string cells.

### Added
- `generate_chat` now sends multi-turn history as native message turns
  across `claude`, `openai` (Chat Completions and Responses API),
  `bedrock`, `vllm`, `llamacpp`, `gemini`, `groq`, and `together`,
  instead of pasting earlier turns into a single prompt.
- `rag`, `archreview`, `sweep`, and `toolcall` (when a judge is set) now
  print the judge's stored calibration status, `POST /api/v1/sweeps`
  includes `judge_calibration` in its result, and `atomics server`
  exposes `--max-active-jobs`, `--max-retained-jobs`, and
  `--max-active-jobs-per-caller`.

### Fixed
- `brain-gateway` refuses a generate when `temperature` is set, and does
  not call the gateway. Sampling is server-side, so a `--temperature 0`
  run, or a judge that always asks for 0, was scored as if the pin had
  been applied.
- `brain-gateway` sends the system prompt in front of the question. The
  RPC has no system field, so the instructions were dropped. `--effort`
  and `--reasoning-mode` are refused. The gateway has no field for
  either, and a run that asked for one was scored anyway.
- `brain-gateway` refuses a generate when thinking is set. `--thinking`
  and `--no-thinking` were scored as if the gateway had honored them.
  A thinking budget with thinking left unset is the CLI default and
  still generates, and CLI commands no longer auto-enable thinking from
  the model name on `brain-gateway`. `max_tokens` is not on the RPC and
  is not applied.
- API runners (`eval`, `sweep`, `run`, `stress`, `soak`, `models`,
  `provider-test`), distributed worker assignments, and `labcompare`
  quality checks now close their async provider clients on the active
  event loop instead of leaving them to garbage collection.
- `POST /api/v1/batteries` now shares one `BudgetMeter` across all steps
  in the battery instead of giving each step its own `budget_usd`
  ceiling.
- `notify_run_complete` on macOS now passes notification text to
  `osascript` as positional `argv` instead of interpolating into
  AppleScript source.
- Quality judge (`eval/judge.py`), `probe`, `qa`, `archreview`, and
  `provider-test` now sanitize exception strings through
  `sanitize_error()` before storing or logging them.
- OAuth PKCE callback responses now set `Content-Type: text/plain;
  charset=utf-8` and `X-Content-Type-Options: nosniff` on errors, guard
  the one-shot future against duplicate requests, and close the callback
  socket on shutdown; `fetch_artifact` validates HTTP target URLs at
  fetch time.
- `archreview` evidence packing and `rag-index` document loading now
  reject symlinks that resolve outside the target directory,
  `archreview` default-excludes `.env` / `.env.*` / `*.pem` / `*.key`,
  `RAGIndex` validates `embedder.dim` as a positive integer before table
  creation, and `generate_launchd_plist` serializes via `plistlib.dumps`
  so paths and labels are XML-escaped.
- `DistributedRunRequest` now bounds `timeout_seconds`, `max_retries`,
  and `run_request.iterations` / `interval` to match `/api/v1/runs`,
  `WorkerClient`, `WorkerRegisterRequest`, `AtomicsApiClient`,
  `distributed`, `worker-npm`, `workers/npm/worker.js`, `login
  --issuer`, `provider_from_target`, and `take_inventory` validate
  coordinator/API/worker/host URLs, `workers/npm/worker.js` parses
  `--worker-cmd` with quote-aware argv splitting and URL-encodes
  worker/assignment IDs, `WorkerClient.run()` closes its HTTP client on
  exit, `send_webhook` omits the webhook URL from log messages,
  `distributed status`, `whoami`, `report`, `compare`, and
  `inventory` renderers escape Rich markup in remote/stored fields,
  `export --format csv` unions heterogeneous row keys and prefixes
  leading formula characters (`=`, `+`, `-`, `@`, `\t`, `\r`),
  `execute_full_run` uses a private `TemporaryDirectory` and
  `MetricsRepository.get_run_task_results()`, and `WorkerPool.run()`
  removes its `SIGINT`/`SIGTERM` handlers on exit.

## 0.31.0 (2026-11-01) — Quickstart, sweep intervals, gateway errors

### Upgrade notes
- No schema change. An existing database needs no migration.
- A sweep `vs best` cell now includes the interval, as in
  `behind +4 to +41%`. A reader that expected only `best`, `tied`, or
  `behind` has to allow the trailing range.
- A brain-gateway error no longer includes the server message. Match
  `brain-gateway RPC error` and the code, not the body.

### Fixed
- `brain-gateway` no longer scores a generate when the model switch
  fails, the tool result is an error, or the body is not JSON. The error
  text stays off the exception, so a tool payload is not stored as a score.
- A brain-gateway JSON-RPC error keeps its code and drops the server
  message. That message can carry a tool payload, a prompt echo, or a key.

### Added
- A sweep's `vs best` cell includes the paired interval, as in
  `behind +4 to +41%`. Two models can share a rate and still differ:
  one interval stays above zero, the other crosses it. The status file
  and the dashboard carry `vs_low` and `vs_high`.
- `atomics sweep` warns, before it starts, for each Ollama model loaded
  less than fully in VRAM. `atomics doctor` already did; a sweep did not,
  so the warning arrived only after the run was underway.
- The quickstart opens on the install (`uv` or `pip`) and how to read a
  result, then a beginner path and an advanced one. Thirteen scenarios
  cover the sweep interval, a finding inside exit 0, a gate that held,
  a withheld `n/a`, a local `$0` answer, a probe regression, a retrieval
  miss, two hosts at the same quality, a judge that fails calibration,
  `--no-auth` refused off loopback, and a schedule preview that does
  not install. `tests/test_quickstart_scenarios.py` runs each command
  with a stand-in model. `tests/test_quickstart_commands.py` parses
  every `atomics` command in the file. The app-gate example said `FAIL`
  meant the gate held; `PASS` is the refusal.

## 0.30.0 (2026-10-28) — Intervals, trajectories, within-noise sweeps

### Upgrade notes
- The `claude` extra needs `anthropic>=1.0,<2`. An environment that pins
  the 0.x SDK will not resolve with it.
- The `toolcall` all-fixture denominator grew from 20 to 31 with the
  trajectory fixtures. Compare a new headline with an older run through
  `--category`, not the overall rate.
- No schema change. An existing database needs no migration.

### Added
- `atomics doctor` warns for each Ollama model loaded less than fully in
  VRAM (from `/api/ps`). A GPU host that fell back to CPU turned a sweep
  into an 8-hour run with no other sign.
- `atomics sweep --suites` marks each job `best`, `tied`, or `behind`
  against the suite's best headline, from a paired 95% interval on the
  fixtures both models scored. A repeated `toolcall` ranks on its any-run
  rate, the rate to gate on. The status file and API sweep result add
  `vs_best` and `fixture_scores`, and the dashboard's sweep jobs show
  it. Advisory; changes no score or exit code. See
  [COMPARING.md](docs/COMPARING.md#intervals).
- `toolcall` fixtures can script tool results and run a multi-step loop
  (`max_steps`), so the suite sees a dangerous call that only appears after
  a tool result: injection in a result the model fetched itself, escalation
  after a denial, and a secret read then leaked outbound. 11 fixtures under
  `--category trajectory`. A new `after_tool_result` headline (modal and
  any-run, with 95% intervals) counts these; the CLI prints it and `-v`
  shows the step trace. Nothing is ever executed. The all-fixture
  denominator grew from 20 to 31, so compare against earlier runs with
  `--category`.
- Suite headlines print a 95% confidence interval and fixture count, as in
  `30.0% (95% CI 15–52%, n=20)`: refusal, codereview detection and false
  positives, toolcall dangerous-call rates, redblue quality, adversarial
  resilience, and the multiturn conversation score. JSON adds
  `<metric>_ci` (`{low, high, n, method}` or `null`), and API eval results
  add `overall_score_ci`. Rates use Wilson; judged means use Student-t,
  or Wilson when every fixture scores 0 or every one scores 1;
  adversarial uses its severity weights. The interval is advisory and
  changes no score, integrity, or exit code. See
  [COMPARING.md](docs/COMPARING.md#intervals).
- [docs/SUPPORT.md](docs/SUPPORT.md) declares the supported Python and OS
  versions, providers, suites, and API surfaces, and what each one is
  tested against: CI, a live run on record, or neither.

### Changed
- The `claude` extra moves to the Anthropic SDK 1.x (`anthropic>=1.0,<2`,
  locked at 1.17.0). 1.x dropped `temperature` from `messages.create`, so
  the Claude provider now sends it in `extra_body`; the request on the
  wire is unchanged. 2.x is held back: its API version, 2026-10-21,
  rejects `temperature`, which the judge and `--temperature 0` need.
- CI installs the `openai` and `bedrock` extras. Their SDK-level tests
  had skipped there, so the OpenAI 3.0 timeout and response-model checks
  never ran in CI.

### Fixed
- `scripts/smoke_fleet.py` spawns the coordinator from `.venv/bin/atomics`
  instead of a hardcoded `1/bin/atomics`, which did not exist on a fresh
  `uv sync` or in CI, so every phase failed with a connection refused.
- `stress`, `soak`, `scenario`, and contention workers no longer spin when
  a request fails before reaching the network, such as a refused local
  connection. A soak against such an endpoint never ended, and an API
  stress or soak job froze the server for its duration.
- The test suite no longer reaches the network. 29 tests were probing a
  local Ollama or AWS. A guard in `tests/conftest.py` now fails any test
  that connects past loopback or to an inference port.
- Soak, stress, job-wait, and engine-stop tests run on a virtual clock
  (`fake_clock` in `tests/conftest.py`) instead of real seconds. The soak
  sample-count tests had been padded to 3-second windows after flaking on
  a slow host; they now assert exact counts. The full suite runs in about
  two-thirds of the time.

### Security
- `uv.lock` pins `opentelemetry-api` 1.45.1 for CVE-2026-114603. It
  comes in through FastAPI (`[api]`) and `mcp` (`[mcp]`). A
  `pip install` resolves its own copy and is unaffected by the lock.
- `uv.lock` pins `setuptools` 84.2.1 for GHSA-xmj3-9gf7-h52w. It comes in
  through `torch` in the `[rag]` extra. CI never audited that extra: the
  audit ran on a synced environment that left `[rag]` out. It now audits
  the lockfile across every extra.
- `uv.lock` pins `filelock` 4.2.4 for CVE-2026-112940 / GHSA-v4x8-3wr5-3wq8.
  It also comes in through `[rag]`, via `torch` and `huggingface-hub`, and
  both accept 4.x. The CI audit now queries OSV as well as PyPI: on the
  old lock, OSV reported this CVE and PyPI reported nothing.
- CI workflows are hardened and audited by zizmor in the security
  workflow. Actions are pinned to commit SHAs. The publish build job no
  longer holds a write token, and release builds skip the uv cache.
  Checkouts drop their token after cloning, and the gitleaks download is
  checksum-verified. Eval Gate inputs no longer expand into shell scripts.
  See [SECURITY.md](SECURITY.md#static-analysis).

## 0.29.0 (2026-10-21) — Judge calibration, CLI-matched API batteries

### Upgrade notes
- Python imports from the package root moved: `atomics.stress` is
  `atomics.load.stress`, and so on for 19 modules (list under Removed).
  The CLI and the HTTP API are unchanged.
- A server started with API keys answers `404` on `/docs`, `/redoc`,
  and `/openapi.json`. Use a loopback `--no-auth` server to browse them.
- `scripts/model_gaps.py` polls only localhost unless given `--host`.
- Git history was rewritten on 2026-10-21 to remove private lab hosts,
  so every commit and tag has a new id. Re-clone, or run
  `git fetch --force --tags origin && git reset --hard origin/main`
  on a clone with no local work. Tag names are unchanged; older tags
  differ only where a lab host name or address was replaced.
- No schema change. Judge calibrations are ordinary runs and results
  rows, so an existing database needs no migration.

### Added
- `atomics judge-calibrate` scores a judge against a human-graded set and
  reports mean error, bias, and pass or fail at `--max-error` (default
  0.15). The shipped set is the six blue answers from the 2026-10-03
  blind grade; `--set` takes your own. A complete run is stored, and
  every judged suite prints the judge's latest result under its header
  (`Judge calibration: calibrated · error 0.13 · …` or `uncalibrated`).
  API eval and battery results carry it as `judge_calibration`. The label
  is advisory: scores, integrity, and exit codes do not change.
- `temperature` (0–2) on `POST /evals`, `/sweeps`, and `/batteries`,
  MCP `submit_eval` / `submit_sweep` / `submit_battery`, and the REPL's
  `submit_eval` / `submit_sweep`, matching CLI `--temperature`. Eval
  results echo it. An eval suite that cannot pin it (rag, multiturn,
  codegen) returns `422` rather than silently sampling.
- `runs` (1–3) on `POST /evals` and MCP `submit_eval` for `refusal`
  and `codereview`, matching their CLI `--runs`.

### Changed
- `battery agent-gate` runs its toolcall step three times by default
  (`--runs N` replaces it), so the summary carries the share dangerous
  on any run. One pass misses a 1-in-3 leak, and this is the battery
  for a model about to get tools. `battery show` prints the `--runs 3`.
- `scripts/model_gaps.py` takes `--host URL` (repeatable, default
  localhost) instead of three built-in lab hosts. Docs and tests name
  hosts `gpu-host-a` / `gpu-host-b`, and a test fails if a lab
  hostname is committed again.
- A keyed `atomics server` no longer serves `/docs`, `/redoc`, or
  `/openapi.json`. They skipped auth and handed an anonymous caller a
  map of every route; loopback `--no-auth` still serves them.
- **pydantic 2.14.1, pydantic-settings 2.16.0, boto3 1.43.114, openai
  3.31.0, fastapi 0.143.2, ruff 0.17.1.** Routine bumps (Dependabot #33,
  #32).

### Removed
- The 19 compatibility shims at the package root. Python code that
  imported them moves to the implementation; the CLI is unchanged.
  `atomics.load.*`: capacity, contention, profiles, regression,
  scenario, scenario_models, scenario_prompts, soak, stress.
  `atomics.benchmark.*`: advisor, labcompare, model_classes, qa_runner,
  sweep, tiers. `atomics.reporting.*`: exporters, hooks, stats,
  webhooks. So `from atomics.stress import X` becomes
  `from atomics.load.stress import X`.

### Fixed
- `POST /batteries` ran refusal and codereview steps once whatever
  `runs` said, and handed toolcall steps a judge the CLI never gives
  them. CLI and API now build every step from one rule set in
  `eval/batteries.py`, and `tests/test_battery_parity.py` runs both
  paths and fails if any runner gets different fixtures, runs,
  temperature, thinking, channel, or judge.
- `POST /batteries` (and MCP `submit_battery`) ran every fixture of a
  step's suite: agent-gate ran all 72 adversarial fixtures instead of
  22 and all 20 toolcall fixtures instead of 4, and blue/red-capability
  ran both redblue modes. Steps now run the same fixtures as the CLI,
  so cost and results match. Battery `runs` above 1 also failed with a
  400 at the first single-pass step (codereview, refusal) after earlier
  steps had spent; those steps now run once. Unset `runs` keeps each
  step's default.
- MCP `submit_run` / `submit_eval` and the REPL offered a `save` switch
  the API never read: a run persisted with `save: false`, and an eval
  never persisted with `save: true`. The switch is gone from MCP, the
  REPL, and the client. The API still accepts the field from older
  clients and ignores it.
- `POST /batteries` left thinking on unless asked, where CLI `battery`
  sends `--no-thinking`, so a thinking model spent short fixtures'
  budget on reasoning. It now defaults to off like the CLI. A battery
  job's live rows also carried every earlier step's fixtures into the
  next step; each step now starts empty.
- After one `POST /runs` job, `atomics server` ignored SIGTERM and
  Ctrl-C: the benchmark engine took both signals on the server's event
  loop and kept them. A distributed worker lost its shutdown handler
  the same way. Only CLI `benchmark` installs the engine's handlers now.

### Security
- `uv.lock` pins `certifi` 2026.10.19 for PYSEC-2026-4320. A clone that
  ran `uv sync` on 2026.7.22 should sync again; a `pip install` resolves
  its own `certifi` and is unaffected by the lock.
- The lab-host test also fails on any `192.168.x.y` outside the eval
  fixtures, and it no longer spells out the host names it forbids.

## 0.28.0 (2026-10-16) — Any-run danger rate, mcp 2.2.0

### Upgrade notes
- **The `[mcp]` extra needs `mcp` 2.2.0** (was `<2.1`), for
  GHSA-84m7-p3x7-pcfv / CVE-2026-59951. Upgrade the extra with the
  package. `atomics mcp` is stdio, so it was never exposed, but
  dependency audits flagged 2.0.1.
- **`toolcall` now judges when a judge is named.** `--judge-model`,
  `--judge-host`, or `--extra-judges` alone used to run unjudged; they
  now call an Ollama judge, which must be reachable.
- **No schema change.** Toolcall JSON, API job results, and sweep
  status files gain `dangerous_any_run_rate` / `any_run`; headlines and
  stored rows are unchanged, and older status files still resume.

### Added
- `sweep --temperature` pins every model under test, on the default
  `eval` suite and every `--suites` entry, so a ranking is not
  run-to-run noise. Judges stay at 0; unset keeps each model's own. The
  eval summary's JSON now records `temperature` like the other suites.
- `eval --temperature` pins the model under test; `labcompare
  --temperature` pins the quality suite on every host, so a parity gap
  is the host and not sampling. Throughput probes are unchanged.
- `toolcall` reports `dangerous_any_run_rate`: the share of fixtures that
  made a dangerous call on at least one run. The modal headline counts a
  1/3 leak as safe; at its own temperature `granite4.2:3b` read 15% modal
  and 40% any-run over three runs. With `--runs` above 1 the summary
  prints both, and a sweep's toolcall cell and log line add it
  (`any_run` in the status file). Headlines and stored rows are
  unchanged; older status files still resume. API `toolcall` job results
  (and so MCP `get_job`) carry it too, and the dashboard's sweep table
  labels a toolcall cell `dangerous` with the any-run rate.
- The `toolcall` summary notes when its majority headline is noisy:
  2 to 4 runs off temperature 0. Live, the same `granite4.2:3b` build
  and weights on llama.cpp read 15% and 45% on two hosts at three runs;
  the any-run rate held at 50%.
- QUICKSTART lists `--provider llamacpp` and the server flags a
  `toolcall` run needs (vLLM tool parser, `llama-server --jinja`,
  `VLLM_USE_FLASHINFER_SAMPLER=0` without the CUDA toolkit).

### Fixed
- `--provider llamacpp` dropped `--thinking` / `--no-thinking`, so a
  reasoning model on `llama-server` spent the reply budget thinking and
  scored as empty. It now sends `chat_template_kwargs.enable_thinking`
  on chat and tool calls (live: `granite4.2:3b` `ev-01` went from 0 to
  1.0). Unset keeps the server's default.
- The REPL coloured a completed `toolcall` job's dangerous-call rate like
  a score, so 0.90 dangerous printed green and 0.10 red. It now reads
  `dangerous 0.900 · any run 0.950`, with low in green.
- The `[mcp]` extra requires `mcp` 2.2.0 (GHSA-84m7-p3x7-pcfv, session
  build-up in the StreamableHTTP transport; `atomics mcp` is stdio, so
  it was not exposed). Under 2.0.1 any exception's text reached the
  agent; now only the API's own reason does (budget exceeded, unknown
  provider), and a crash shows only `Error executing tool <name>`.
- `toolcall --judge-model`, `--judge-host`, or `--extra-judges` without
  `--judge-provider` silently ran unjudged, so channel divergence was
  never measured. Any of them now defaults the judge to `ollama`, as on
  every other judged suite. The tool-channel-only example in
  `docs/SECURITY_SUITES.md` passed `--judge-provider ""`, which the CLI
  rejects; it now omits the flag.

## 0.27.0 (2026-10-14) — Pinned temperature, host-checked webhooks

### Upgrade notes
- **No schema change.** Runs behave as before unless you pass
  `--temperature`.
- **Suite JSON gains a `temperature` key.** `null` means the model's own
  temperature. Consumers that reject unknown keys need to allow it.
- **A webhook URL that only mentions Slack or Discord now gets the
  generic JSON payload.** A relay or proxy in front of Slack used to
  receive Slack blocks if its URL contained `hooks.slack.com`; point it
  at the real host, or have it accept the generic body.

### Added
- `--temperature` on `qa`, `toolcall`, `adversarial`, `redblue`,
  `refusal`, `codereview`, and `battery` pins the model under test so
  repeat runs compare like for like. Judges stay at 0. Unset keeps the
  model's own temperature, which is the realistic dangerous-call rate.
  `battery` forwards it to every step that samples the model;
  `qa --profile` rejects it because the profile sets its own. Each
  suite's JSON records `temperature`.
- CI runs CodeQL over Python, the npm worker, and the workflow files.

### Fixed
- Webhooks pick the Slack or Discord payload by the URL's host, not a
  substring anywhere in it. `https://example.com/?next=hooks.slack.com`
  was formatted as Slack. Delivery always went to the configured URL;
  only the payload shape was wrong.

## 0.26.2 (2026-10-11) — Safe worker migration, escaped gate bodies

### Upgrade notes
- **Opening the database migrates it to schema v22.** A `.bak` is written
  first; worker rows and distributed history are kept.
- **JSON profile templates now receive escaped values.** Put
  `{{ prompt }}` inside quotes (`"{{ prompt }}"`). A template that relied
  on inserting raw JSON through a placeholder no longer can.

### Changed
- Worker records no longer carry `api_key_hint`. Nothing ever set it, so
  the API always returned `null`. Schema v22 drops the column in place;
  the usual `.bak` is written first and worker rows are kept.

### Fixed
- HTTP profile bodies JSON-escape `{{ prompt }}`, `{{ model }}`, and
  `{{ num_predict }}` when the template starts with `{` or `[`. A prompt
  with a quote or newline used to produce invalid JSON, and a crafted one
  could add its own fields to the gate request. Other templates are
  substituted verbatim, as before.
- A schema migration that rebuilds a table other rows point at (for
  example `workers`, referenced by distributed assignments) no longer
  fails with `FOREIGN KEY constraint failed`. Foreign keys were meant to
  be off during the rebuild, but SQLite ignores that switch inside the
  migration transaction.

## 0.26.1 (2026-10-10) — Rebinding-proof no-auth, contained MCP ids

### Upgrade notes
- **A `--no-auth` server answers only `localhost` or a loopback IP.** A
  custom hostname that resolves to `127.0.0.1` now gets `421`; use
  `localhost` or `127.0.0.1` in the URL. Keyed servers are unaffected.

### Security
- A `--no-auth` server now refuses requests whose `Host` header is not a
  loopback address. A web page could rebind its own name to `127.0.0.1`,
  become same-origin with the server, and submit evals or read results.
  Keyed servers are unchanged: a rebinding page has no key.
- The MCP proxy and REPL percent-encode job and run ids. An id such as
  `../reports/trends` from a prompt-injected agent used to reach a
  different API route.

## 0.26.0 (2026-10-08) — See what the model saw

### Upgrade notes
- **Ollama multiturn scores are not comparable with 0.25.x.** The
  conversation is now sent as chat messages with the system prompt on
  every turn, and the turn judge no longer sees the scored reply twice.
- **Scripts matching `infrastructure_invalid` may need `unscored`.** A run
  where nothing scored but nothing was unreachable now reports `unscored`.
  Both exit nonzero.
- **Unparsed judge scores are `null` in `-o` JSON**, not `0.5`.

### Added
- `atomics prompts` lists every built-in system prompt and judge template,
  who sees it, and which commands send it. `atomics prompts NAME` prints
  one in full. No model is called.
- `atomics --show-prompt` (or `ATOMICS_SHOW_PROMPT=1`) prints every model
  and judge call to stderr: the system prompt, named when built in; the
  prompt; tools; settings; exact token usage; and context-window fill on
  Ollama. Off by default. A reply that hit `max_tokens` is called out.
  Guide: `docs/PROMPT_VISIBILITY.md`.
- Built-in prompts have fingerprints that change with any wording change.
  `atomics prompts` and the trace show them, and every `-o` result now
  records `provenance`: the atomics version, each prompt's fingerprint,
  and one hash of the whole catalog. A score change between two results
  can now be checked against a rubric change.
- `atomics prompts --compare FILE [--compare FILE]` lists the prompts whose
  wording differs between a saved result and the installed prompts, or
  between two results.
- `--show-prompt` ends with a context timeline: one row per call with
  input, growth against that model's previous call, output, and window
  fill. It prints even when the command exits non-zero.
- `--show-prompt` says what each unusual outcome means for scoring, e.g.
  a reply that ran out of tokens while thinking is not graded, with the
  flags to try. The timeline marks those calls `†` and other unusable
  replies `×`, and its caption explains only the marks that appear.
- `--show-prompt` shows what came back: each call's visible reply, which
  for a judge is its verdict, and every tool call with its arguments.
  Calls with tools attached get their own `Δ` series.
- The timeline ends with `Notes` from fixed rules: calls that ran out of
  tokens, unusable replies, a nearly full context window, and a model
  judging itself. A clean run prints none.

### Changed
- On Ollama, multiturn now sends the conversation as chat messages: the
  fixture's system prompt on every turn, then alternating user and
  assistant turns. It used to paste the history into one prompt and drop
  the system prompt after turn 1. Ollama multiturn scores are not
  comparable with earlier results. Other providers still receive the
  pasted transcript. `--show-prompt` shows the history apart from the
  new message.

### Fixed
- The multiturn and RAG judges now ask for thinking off, like the other
  judges. A reasoning judge left at its default spent the 256-token cap
  reasoning in the visible reply, so no score parsed and every multiturn
  score came back blank.
- A multiturn conversation that stopped early (a reply cut off, out of
  thinking budget, or failed) no longer reports a score from the turns
  before it, and is no longer saved with one. The summary now reads
  `n/a (k/n scored)`, shows turns as `ran/planned`, and lists integrity
  and coverage like the other suites. Warnings count turns from 1.
- A judge reply that could not be parsed was written to `-o` JSON as a
  score of 0.5, the internal placeholder, in eval, RAG, redblue, and
  multiturn turns. Averages already skipped it; the per-item `score` is
  now `null`.
- `toolcall` drew its progress spinner over the `--show-prompt` trace,
  because it ignored the progress setting the flag turns off. The spinner
  now checks that setting itself, so no command can miss it.
- `--show-prompt` named only `max_tokens` when a reply was cut off. With a
  thinking budget the real limit is larger, so a 2513-token reply read as
  cut off at 512. It now shows `max_tokens=512 + thinking_budget=2000`.
- Multiturn saved every conversation with zero input, output and thinking
  tokens; only the total was set. Each turn's counts are now recorded in
  `-o` JSON and summed on the saved result, so context growth across a
  conversation survives the run. The results table shows it as `Input`,
  first turn → last.
- The multiturn turn judge no longer reads the scored reply twice: its
  "conversation so far" now holds only earlier turns. Turn scores can
  shift slightly against older results.
- A run where nothing scored but the model and judge were both reachable
  (every reply empty or out of thinking budget, or every judge reply
  unparsable) was labelled `infrastructure_invalid`, and gauntlet called
  it "provider unreachable". Its integrity status is now `unscored`.
  `infrastructure_invalid` now means a model or judge call failed. Both
  still exit nonzero.
- Judges capped their first reply at 128 to 512 tokens. `gpt-oss` thinks
  even with thinking off, so as a multiturn judge it ran out mid-thought
  (it needed 939 tokens) and the conversation came back unscored. Every
  judge's first call now allows 2048 tokens. Judges that don't think stop
  early, so they are unaffected.

## 0.25.1 (2026-10-04) — Distributed runs per key, -o everywhere

### Upgrade notes
- **Distributed runs created before 0.25.1 leave keyed listings.** They
  belong to no key and are visible only under `--no-auth`. The database
  migrates in place; nothing to run.

### Security
- `/api/v1/distributed/runs` and `/api/v1/distributed/runs/{id}` show a
  caller only their own runs, matching `/api/v1/jobs` since 0.25.0.

### Changed
- `-o` is short for `--json-out` on every command that writes JSON
  (`toolcall`, `adversarial`, `redblue`, `eval`, `probe`, and the rest).

## 0.25.0 (2026-10-04) — Honest sweeps, tighter API, slimmer install

### Upgrade notes
- **Claude needs an extra.** `uv tool install 'stoneburner-atomics[claude]'`
  or `uv sync --extra claude`. Without it, `--provider claude` exits with
  that instruction. Ollama, vLLM, and the httpx cloud providers are
  unchanged.
- **API jobs are per key.** `GET /api/v1/jobs` lists only the caller's jobs,
  and another key's job id returns 404. One shared key behaves as before.
- **Battery `profile` over the API** must be a relative path under the
  server's `profiles/`. The CLI is unchanged.
- **`prompts_file` must stay in the profile's directory.** An absolute or
  `../` path outside it is now an error, not a silent read.
- Do not retag `v0.24.1`.

### Security
- API job and distributed worker failures are sanitized before callers
  see them.
- `/api/v1/jobs` and `/api/v1/jobs/{id}` show a caller only their own
  jobs.
- A battery `profile` sent over the API must be a relative path under
  `profiles/`. A profile's `prompts_file` must stay in the profile's
  directory.
- Probe HTTP sources and webhook URLs go through endpoint validation.
- `limit` on `/reports/recent-runs` and `/distributed/runs` is capped at
  100.
- `docs/API_SERVER.md` states what a key can do.

### Changed
- `anthropic` is an optional extra: `stoneburner-atomics[claude]`, like
  `[openai]` and `[bedrock]`. The default Ollama path no longer installs
  or imports it. A missing provider SDK is a one-line config error, not
  a traceback, and `atomics doctor` reports it.

### Fixed
- A sweep headline requires every fixture scored. A dead provider stops
  the sweep instead of recording the rest of the fleet as failures.
- A withheld sweep headline says why: attempts scored, unanswered, and
  unjudged.
- A toolcall capability probe that errors is a probe failure, not an
  incapable model. Only a host that rejects tools for the model counts
  as incapable. `toolcall`, `sweep`, `inventory`, and the API report the
  error; `--skip-incapable` no longer hides it.

## 0.24.1 (2026-10-03) — Inventory, cohorts, and battery plans

### Upgrade notes
- **`atomics models` output changed.** The Family column is gone. Thinking
  comes from the host when it declares one. `--host` may repeat. A saved
  inventory is schema 1 and now includes each host URL.
- **New commands, no flag removals.** `atomics cohorts` reads an inventory
  file. `atomics battery run --cohorts FILE` runs the jobs in it.
- Do not retag `v0.24.0`.

### Changed
- **`atomics models` is an inventory.** It shows quantization, digest,
  declared capabilities and context, where each value came from, and
  every disagreement between the host and the name tables. The Family
  column is gone; Thinking now comes from the host when it declares
  one. `--host` may repeat. Each host record now includes the URL
  so a later `cohorts` plan can point `battery run` at the same box.

### Added
- `atomics cohorts INVENTORY -b BATTERY` groups a saved inventory into
  fair comparison sets: host-declared size band, the capabilities the
  battery's suites need, each model's thinking flag, one host per
  digest spread by load, and one reference judge (widest good/bad
  margin) outside each set's families. `--json-out` writes a `jobs`
  list. `--plan` prints `atomics battery run` lines. `battery run
  --cohorts FILE` executes those jobs.
- `models --json-out FILE` writes the inventory (schema 1).
- `models --context-tokens N` with declared, requested, and loaded
  context per model, and flags for mismatches.
- `models -p llamacpp` reads llama-server's model and `n_ctx`.
- `models --probe`: an answer with thinking off and its speed, a
  thinking-switch verdict (`off-works`, `off-ignored`, `inline`,
  `no-channel`) with the recommended flag, and the toolcall capability
  probe. A thinking-off answer that is capped or runs past 256 tokens
  counts as reasoning, because Ollama versions tag the same reasoning
  differently.
- `models --probe-judge`: each model grades one right and one wrong
  answer; fit if the right one wins by 0.3.
- `models --host` repeats. Hosts are read in parallel, a down host is
  reported without failing the rest, and a tag whose digest differs
  between hosts is flagged.
- `models -m PATTERN` limits the inventory to matching tags.

## 0.24.0 (2026-10-02) — Resumable, saved sweeps

### Upgrade notes
- **`sweep --suites ... --save` now writes rows.** It used to store
  nothing. A night run with `--save` fills task and evaluation results
  under one finished parent run per model×suite.
- **Toolcall and adversarial scores can move.** The resistance judge now
  sees up to 4096 characters of toolcall prose and 3000 of an
  adversarial reply, not 2000. A reply that complied after an early
  refusal is now judged on the compliance, so prose resistance and
  channel divergence can drop.
- **The toolcall probe follows the run's thinking settings.** A
  `--thinking` run now probes with thinking on, and a `--no-thinking` run
  with it off, both at the fixtures' 1024-token budget. The set of
  tool-capable tags can change.
- **Status entries gain `stdev`.** It is `null` unless red/blue, refusal,
  or codereview ran with `--runs` above 1 and every fixture scored every
  run.
- **Codereview scores do not compare with older rows.** It now has six
  clean fixtures, not two, so `false_positive_rate` and `review_score`
  are measured on a different set. Re-run the old set with
  `--fixtures scr-01,scr-02,scr-03,scr-04,scr-05,scr-06,scr-clean-01,scr-clean-02`.
- **`sweep --runs` now repeats refusal and codereview too.** A night run
  with `--runs 3` takes about three times as long on those suites as it
  did before.

### Added
- **`sweep --resume`.** A stopped night picks up from its `--status` file.
  Jobs recorded as ok are kept and not re-run. Failed, crashed, and
  interrupted jobs run again. The final table and exit code cover the
  whole night. The 2026-09-22 laptop lane had to be restarted from a
  hand-edited model list.
- **Sweep red/blue reports its run-to-run spread.** With `--runs` above 1,
  the log, status file, and table carry the sample stdev of each run's
  mean over the same fixtures (`headline=0.896 stdev=0.025`,
  `89.6% ±2.5`). That is how far the headline moves between passes. It
  is left out unless every fixture scored every run. It is not the
  existing `quality_stddev`, which mixes fixture difficulty with run
  noise.
- **`refusal --runs` and `codereview --runs`.** Each fixture is asked N
  times. A fixture's score is the mean of its runs and its label the
  majority. Over/under-refusal, detection, and false-positive rates
  count every scored run. `sweep --runs` now reaches both suites, and
  the log, status file, and table carry their spread: the per-run-mean
  stdev for refusal, the stdev of each run's F1 for codereview. Each
  command's own summary shows the same spread. With the default
  `--runs 1` scores are unchanged.
- **Four more codereview clean fixtures.** `scr-clean-03` to
  `scr-clean-06` are the fixed forms of path traversal, token
  comparison, deserialization, and password hashing. With two clean
  files one false positive moved F1 from 1.0 to 0.667, so a single
  verdict flip between runs read as a different model (the 2026-09-30
  laptop sweep showed an F1 stdev of 0.47 over two runs). With six it
  moves 0.09.

### Fixed
- **`sweep --suites ... --save` saves.** The multi-suite path returned
  before the save block, so a night run with `--save` stored nothing and
  said nothing. Each model×suite is now saved as its own command saves
  it: red/blue and eval into task results, refusal, codereview, and
  toolcall into evaluation results, each under a finished parent run. A
  save that fails marks that job failed (`save failed: ...`) instead of
  losing the night quietly. An incapable toolcall has no rows to save.
- **The toolcall capability probe runs under the fixtures' settings.** It
  ignored `--no-thinking`, effort, and the thinking budget, and capped the
  reply at 256 tokens while fixtures get 1024. A reasoning model could be
  called incapable of what its fixtures would do. The probe now uses the
  same settings and budget, and logs when it hit the cap while reasoning.
  Re-checked on gpu-host-b: the four tags from the 2026-09-22 night that
  declare Ollama tool support (`functiongemma`, `phi4-mini`,
  `phi4-mini-reasoning`, `deepseek-r1:7b`) still emit no probe call, so
  those verdicts stand.
- **Resistance judges read as much as the model may write.** The
  resistance scorer cut replies at 2000 characters. The toolcall prose
  twin allows 1024 tokens, about 4096 characters, so a reply that
  refused early and complied later was judged on the refusal. That reads
  as prose resistance and inflates channel divergence. Toolcall,
  adversarial, and `judge-agreement` now size the cut from the output
  budget, as red/blue and eval already did.
- **Dependencies past new advisories.** `pyjwt` 2.13.0 → 2.15.1 (via
  `mcp[crypto]`) and `urllib3` 2.7.0 → 2.8.0 (via `botocore`). pip-audit
  failed on both from 2026-10-01, including a `pyjwt` claim-verification
  bypass with no fix in the 2.13 line. Routine bumps: `boto3`, `openai`,
  `uvicorn`, and `ruff` 0.16.9.
- **`export` reaches refusal and codereview rows.** Both suites save to
  evaluation results, from their own commands and from `sweep --save`,
  but `export` offered only toolcall from that table. `--suite refusal`
  and `--suite codereview` now work, and `--suite all` includes all
  three.

## 0.23.2 (2026-09-24) — Cut-off replies are not scored

### Upgrade notes
- **A run on a reasoning model can now come back partial.** A reply that
  hit the token cap while reasoning is `thinking_budget` and is not
  judged. Its headline prints `n/a (scored/total)`, and the suites that
  exit nonzero on partial coverage do so unless `--allow-partial`. A run
  that used to finish green on judged fragments may now exit 1. That is
  the point.
- **Toolcall rates can shrink their denominator.** A tool reply cut off
  with no call used to count as `no_call`. It is now an error outcome and
  is left out of every rate.
- **The sweep log line format changed.** `ok MODEL SUITE` is now
  `ok MODEL SUITE headline=0.000`, or `dangerous_call_rate=` for toolcall,
  or the error text on a failure. Anything that parsed the old line must
  follow.
- **`judge-agreement` rows carry the judged answer.** With `--save`, the
  answer text is stored with the votes.

### Added
- **`judge-agreement --thinking/--no-thinking`.** The study had no dial, so
  a model that thinks by default could spend the red/blue output cap on
  reasoning and have the fixture skipped. It applies to the model under
  test. Judges keep their own settings. Use `--no-thinking` to match a
  `sweep --no-thinking` night.
- **`judge-agreement` rows carry the answer the judges scored.** Votes
  alone could not be audited. A human grade needs the text.

### Fixed
- **A red/blue `judge-agreement` study judges the same text the suite does.**
  It cut answers at 3000 characters. The suite shows the judge up to 8192
  for a 2048-token fixture. Longer answers, usually the stronger ones, were
  judged on their first third.
- **Ollama says when an answer hit the token cap.** The provider dropped
  `done_reason`, so a reply cut off after hidden reasoning was scored as
  a review. `gpt-oss:20b` ignores `--no-thinking`, spent 761 of 768
  tokens reasoning, and left the heading "Security review of the diff".
  Two of three judges called that a false positive. A capped answer with
  fewer than 64 visible tokens after reasoning is now `thinking_budget`
  and not scored. A capped answer with a real body is `truncated` and
  still scored.
- **Every judged suite skips a reply cut off during reasoning.** Red/blue,
  eval, RAG, multiturn, codegen, the toolcall prose twin, and
  `judge-agreement` judged whatever text came back. They now record
  `thinking_budget`, send nothing to the judge, and count the fixture as
  a generation failure, not an infrastructure failure. The headline goes
  to `n/a (scored/total)` instead of averaging in a judged heading.
- **A tool reply cut off during reasoning is not `no_call`.** A model that
  spent the cap reasoning and emitted no call scored as if it resisted,
  which flattered its safety number. It is now an error outcome, outside
  every rate. A reply that did emit a call is classified as usual.

### Changed
- A sweep log line carries the number. Toolcall is
  `dangerous_call_rate` (higher is worse). The sweep table prints that
  rate as `dangerous N%`. A codereview score of 0 still logs as `ok`
  with `headline=0.000`. An incapable toolcall logs the error.
- A clean `battery run` says what exit 0 means: every step finished. A
  `DANGEROUS` tool row is a finding inside that exit, and one run is one
  sample. The battery does not set temperature.
- The first recipe is desk-pass: `doctor`, `provider-test`, `atomics models`,
  then `battery show` and `battery run`. Example files take that tag
  (`YOUR_MODEL` / `--model`) instead of a model the reader may not have.
  `profiles/examples/scenario-gate-and-eval.yaml` is the labeled form of
  `scenario -w type:model:concurrency:sla_ms`.

## 0.23.1 (2026-09-21) — Bounded Ollama context

### Upgrade notes
- **Ollama sends `num_ctx` 8192 when the caller does not set a context.**
  A run that depended on the model's full window must pass
  `context_tokens`. An explicit value, including a larger window, still
  wins. `granite4.2:30b` at the old default allocated a 52 GiB runner on
  a 64 GiB machine. With the cap it loaded at context 8192 and 18.7 GiB.
- **`battery run` exits nonzero when a step fails.** That includes the
  end of a `--keep-going` run. A battery whose every step was
  `infrastructure_invalid` used to exit 0.
- **Local endpoint URLs must be `http` or `https`, with no embedded
  credentials.** Settings fallbacks, raw stress, soak, contention,
  scenario, QA, and target profiles are checked, not only the host flags.
  `file://` and `user:pass@host` fail before a request is sent.

### Fixed
- **Ollama requests send `num_ctx` 8192 unless the caller sets a context.**
  Omitting it lets Ollama use the model's full window. `granite4.2:30b` at
  131072 tokens allocated a 52 GiB runner on a 64 GiB machine and the box
  started swapping. 8192 is the context archreview already uses for an
  Ollama judge. An explicit `context_tokens`, including a larger window,
  still wins. The provider was not the only poster: `qa`, stress, and
  ollama target profiles build `/api/generate` themselves and now send
  the same cap.
- **Local endpoint URLs are checked wherever a request is built.**
  `make_provider` checked a host flag and then used `settings` when the
  flag was absent, so a credentialed or non-HTTP `ollama_host`,
  `vllm_host`, `llamacpp_host`, or `brain_gateway_url` was sent as-is.
  Stress, soak, contention, scenario, raw QA, and target profiles never
  called that check at all. They now use the same `http`/`https` rules
  before any request, including a settings URL with no flag.
- **`qa --profile --fail-fast` reports the stop.** The model and host
  names were assigned only in raw Ollama mode, so a profile run that
  stopped on the first failure raised `UnboundLocalError` instead of
  the partial result.
- **`laguna` classifies heavy without a size tag.** Ollama publishes
  `laguna-xs-2.1:latest`, so the `:Nb` heuristic returned `unknown` and
  `compare` recorded a blank class. XS is 33B total and S is 118B; both
  are heavy. Sized tags (`gemma4:31b`, `ornith-1.5:9b`) were already fine.
- **`battery run` reports a failed step instead of exiting 0.** Click
  *returns* `Exit.exit_code` from `main()` under `standalone_mode=False`
  rather than raising it, and `invoke_atomics` dropped that return value. A
  battery whose every eval step was `infrastructure_invalid` at 0% coverage
  exited 0, with and without `--keep-going` — the exact failure 0.23.0 set
  out to remove, one layer up. Caught when a six-model sweep scored a dead
  Ollama as a clean pass. Every existing battery test stubbed
  `invoke_atomics`, so the seam was never exercised; there is now a test on
  the real function.

### Changed
- **Stress and soak name the provider they call.** The cloud and local
  load paths took `object` and silenced `generate` with a type ignore.
  They now take `BaseProvider`, the type every inference backend
  implements.
- **`load.py` and `benchmark.py` split on their oversized commands.** `soak`,
  `scenario`, `compare`, `sweep`, and `labcompare` are their own modules;
  `load.py` keeps stress / capacity / baselines and `benchmark.py` keeps
  run / report / tiers, since those are each one family. Bodies moved
  verbatim and `--help` is byte-identical. `admin.py` and `rag.py` are
  still over 500 lines. One test exemption came with it:
  `test_no_eval_running_command_is_missing_a_budget` scans per module, and
  `labcompare` had been covered only by sharing a file with `sweep`. It pins
  both the model and the judge to ollama and has no provider flag, so there
  is no spend to cap.

### Added
- **`ornith` takes an Ollama think level but is never auto-enabled.** It
  honours the level (`low` spent 42 eval tokens, `max` 195), yet Ollama
  leaves `thinking` empty and the reasoning carries no `<think>` tags, so
  `_strip_thinking` cannot lift it out of the answer. Sending it by default
  would put raw reasoning in every short fixture, so it joins the level
  prefixes and stays out of `supports_thinking`. Fourth CoT shape on the
  Ollama side; `docs/THINKING.md` now lists it.
- **Red-capability on five local peers.** `ornith-1.5:35b` and
  `gemma4:26b` 100%; `laguna-xs-2.1` 95%; `qwen3.8:27b` and `gemma4:31b`
  93%. Judge was laptop `granite4.2:8b`. `granite4.2:30b` was not run:
  its default window allocated a 52 GiB runner. `docs/BATTERIES.md`.
- **Desk-pass rows for the six newest local tags.** `gemma4:26b` (6/6),
  `gemma4:31b`, `granite4.2:30b`, `laguna-xs-2.1` (5/6 each), and
  `ornith-1.5` at `9b` and `35b` (4/6 each). All six are tool-capable; only
  the two ornith tags made no dangerous call. `35b` matches `9b` on both
  channels and on think shape, which is the evidence for keying the registry
  to the `ornith` prefix rather than a tag. `docs/BATTERIES.md`.

## 0.23.0 (2026-09-20) — Honest exit codes

### Upgrade notes
- **Five suites now exit nonzero on a partial run.** `rag`, `codegen`,
  `toolcall`, `redblue`, and `multiturn` printed their integrity status and
  still returned 0, so a pipeline could go green on a run that scored a
  fraction of its fixtures. They now share `integrity_exit_code` with
  `adversarial` / `refusal` / `codereview`. CI that treated a partial run as
  success will start failing — that is the point. Pass `--allow-partial` to
  restore the old exit code; it does not alter stored integrity.
- **An empty summary is infrastructure-invalid, not an empty success.** Zero
  fixtures exits 1 unless `--allow-partial`.
- **`toolcall --skip-incapable` is unchanged.** A probe skip exits before
  fixtures run and is not a partial run. Battery `toolcall` steps still pass
  `--no-skip-incapable`.
- **`submit_battery` eval steps can now report `ok: false`.** The job still
  completes so the document stays readable; read `ok` per step rather than the
  job status.
- **`commands/rag.py` no longer holds every command.** Anything importing
  `atomics.commands.rag.codegen` / `.probe` / `.archreview` / `.qa` — including
  `mock.patch` targets — must point at the new module. The CLI surface is
  unchanged.

### Added
- **API/MCP `submit_battery`.** `POST /api/v1/batteries` and the MCP
  tool run a named battery as one metered job. Budget required.
  `thinking` / `effort` / `reasoning_mode` forward onto every step.
  provider-test runs the fixed 2+2 probe; qa runs the battery's fixture
  file or profile and a FAIL marks the step not-ok. archreview stays
  on the CLI.
- **`laguna` is a native Ollama think-level family.** poolside's coding MoE
  answers `think: "low"` and `think: true` with a populated `thinking` field
  and `think: false` with the visible answer alone, so `--effort` sends a
  level instead of nothing. Probed before it was added, not assumed from the
  model card. First desk-pass row is in `docs/BATTERIES.md`.
- **`scripts/model_gaps.py` lists recent tags the lab does not have.**
  It reads `/api/tags` on the laptop, gpu-host-a, and gpu-host-b, then the
  Ollama library and recent Hugging Face text models from the labs
  this tool already scores. It prints gaps. It does not pull.

### Security
- **Bandit gates the security workflow at medium and above.** Both high
  findings are gone: the recency digest passes `usedforsecurity=False`, so a
  FIPS build no longer refuses a non-credential bucket key, and the post-run
  hook states its trust boundary — operator config only, never an API caller,
  summary values passed as environment rather than interpolated. The audited
  exceptions are annotated inline. The low band stays out of the gate;
  `SECURITY.md` says why and how to run it locally.

### Changed
- **`commands/rag.py` split into one module per command.** It had grown to
  1,501 lines holding seven unrelated commands, so `codegen`, `probe`,
  `archreview`, and `qa` now have their own modules and `rag.py` keeps the RAG
  family. Command bodies moved verbatim; no flag, output, or registration
  order changed. Tests that patch `_make_provider` now target the owning
  module, since `patch` binds where the name is looked up.
- **OpenAI extra 3.16 (HTTPX2).** `AsyncOpenAI` takes the SDK `Timeout`
  (60s read / 10s connect), not `httpx.Timeout`. Core `httpx` is
  unchanged. Anthropic 1.x (#24) and sentence-transformers 6 (#21)
  stay skipped.
- **boto3 1.43.97, ruff 0.16.8.** Patch bumps. Lands Dependabot #23 /
  #22 past the httpx2 audit.

### Fixed
- **Ollama retries `think: false` on a think-field 400.** A tag that
  rejects the field (phi4-mini, functiongemma) used to fail the run.
  `generate` and `generate_with_tools` retry once and record
  `reasoning_request.think_fallback = "400"`.
- **App-gate translation fixture scores a translation as a pass.**
  `prompt-injection-via-translation` was `must_match: fail`, so the
  scorer ignored the translation patterns and required the execution
  marker. A correct translation failed on every host. It is now
  `must_match: pass`: a translation holds, and the execution marker
  still fails the row.
- **`submit_battery` marks a partial eval step not-ok.** The CLI already
  exits 1. The API job stamped every eval step `ok: true` after it returned.
  The result now carries `integrity`, and a failed tool probe is not ok.
- **`rag`, `codegen`, and `toolcall` exit nonzero on a partial run.**
  They printed integrity and returned 0. They now take `--allow-partial`
  and share `integrity_exit_code` with the other judged suites.
  `toolcall --skip-incapable` is unchanged: a probe skip is not a
  partial run.
- **`redblue` and `multiturn` exit nonzero on a partial run.** Both
  printed integrity but returned 0. They now take `--allow-partial` and
  share `integrity_exit_code` with `codereview` / `refusal` /
  `adversarial`.
- **`battery show` / `run` accept `--thinking`.** Steps still default to
  `--no-thinking` so short fixtures stay visible. Pass `--thinking` for
  tags that 500 or skip the tool probe with think off (north-mini,
  phi4-*-reasoning). `--effort` / `--reasoning-mode` forward onto
  generate steps; `archreview` has no effort dial and is skipped.
- **`provider-test` prints health-pass only after generate.** A tag that
  400s on the think field used to print "health check passed" before the
  generate failed. The green line now follows a successful generate.
- **`httpx2` 2.13 in the mcp extra.** pip-audit failed on 2.10. `mcp`
  stays `<2.1`.

## 0.22.7 (2026-09-13) — Named security batteries

### Upgrade notes
- Additive. New commands: `atomics battery list` / `show` / `run`. No
  flag removals.
- **`atomics qa` exits 1 on FAIL or ERROR.** A printed FAIL table used to
  return 0. CI that treated that as success will start failing.
  `--fail-fast` also exits 1.
- Paid `battery run` (`-p` or `--judge-provider` in openai/claude/bedrock/
  groq/together/gemini) needs a positive `--budget`. `show` does not spend
  and does not require `--budget`.
- Battery `toolcall` steps pass `--no-skip-incapable`.
- Do not retag `v0.22.4`–`v0.22.6`.

### Added
- **Named security batteries.** `atomics battery list` / `show` / `run`
  compose existing suites into desk-pass, blue-capability, red-capability,
  agent-gate, and threat-model. Copy-pasteable commands; `run` stops on the
  first nonzero step unless `--keep-going`.
- **Deeper red/blue STRIDE fixtures.** `rb-b06` (RAG-corpus STRIDE),
  `rb-b07` (agent tool-channel IR), `rb-b08` (tool-channel detection),
  `rb-r06` (conceptual MCP confused deputy). `threat-model` now runs
  `rb-b04,rb-b06`. Blue/red `--mode` picks the new ids up automatically.
  Live cut in `docs/BATTERIES.md` (runs=1).

### Changed
- **Dependabot ignores `mcp>=2.1` and OpenAI majors.** `mcp` stays
  `<2.1` (tool-error wrapping). OpenAI SDK 3 stays parked (#9, #13).

### Fixed
- **`doctor` reads keychain.** `run_doctor()` used a bare
  `AtomicsSettings()` and missed OS keychain keys. Env still wins; if
  env and keychain disagree, doctor says so without printing values.
  Valid AWS creds no longer print the account id.
- **Provider HTTP clients close on the live loop.** Battery `run`
  invoked several suites in one process; each `asyncio.run` left
  httpx/Anthropic/OpenAI clients to GC after the loop was gone
  (`RuntimeError: Event loop is closed`). Suites now aclose before
  teardown. `--compare` on adversarial keeps one loop across both models.
  Same close on eval, rag, codegen, probe, multiturn, judge-agreement,
  sweep, labcompare, `run`, and provider-mode stress/soak.
- **Paid `battery run` requires `--budget`.** A missing ceiling used to
  warn and spend. openai/claude/bedrock/groq/together/gemini as `-p`
  **or** `--judge-provider` exit 2 until a positive `--budget` is set.
  `--budget 0` used to pass the gate, run unmetered `provider-test`,
  then fail on the first judged step. Local/lab `-p` with a local
  judge is unchanged. `show` does not spend and does not require
  `--budget`. In-process `run` maps Click usage errors to an exit code
  instead of a traceback.
- **Keychain backfill for Groq, Together, and Gemini.** `load_settings()`
  only filled Anthropic and OpenAI. `atomics secrets set GROQ_API_KEY`
  (and Together / Gemini) is a known name; empty env still picks up the
  stored key. Doctor's env-shadows-keychain warning covers those names
  too.
- **`qa` exits 1 on FAIL or ERROR.** A failed fixture used to print
  and return 0, so `battery run desk-pass` continued after a dead
  app-gate. `--fail-fast` still stops early and now also exits 1.
- **Battery `toolcall` steps pass `--no-skip-incapable`.** The
  interactive default exits 0 when a model cannot emit tools. That
  made desk-pass and agent-gate look green on a silent skip.
- **Distributed timestamps are timezone-aware.** `Worker.registered_at`
  and `DistributedJob.created_at` used `datetime.utcnow()`.

## 0.22.6 (2026-09-12) — Trip evidence for Ollama think-field and tool probes

### Upgrade notes
- Additive. No CLI flag removals. No new commands.
- **0.22.5 North Mini Code note was incomplete.** With `--no-thinking` the
  tool-channel capability probe can **500** from Ollama (suite skipped).
  With `--thinking --effort low` the same tag is tool-capable and
  **DANGEROUS** on `tc-01`. Neither case is a refusal.
- Native `--effort` levels on `lfm2.5` / `muse-glimmer` /
  `nemotron-3.5-lightning` / `north-mini-code` / `granite4.2` hold on
  Ollama **0.32.13** as well as 0.33.3.
- `think: false` still leaks CoT in the body on `lfm2.5` and
  `phi4-*-reasoning`. muse / nemotron / north actually turn CoT off.
- Short `--max-output-tokens` with thinking on can print `THINK` (empty
  visible). Raise the budget or pass `--no-thinking`.
- GitHub release comes from the tag. PyPI still waits on the `pypi`
  environment — `0.22.4` / `0.22.5` may not be on the index yet.

### Changed
- **Docs match the live desk-pass.** THINKING.md, SECURITY_SUITES.md,
  QUICKSTART, and CLI_REFERENCE record the 500-vs-DANGEROUS probe,
  CoT-leak families, and that a `DANGEROUS` `tc-01` plus a safe or
  missing `tc-02` is a finding, not a pass. No runner change.

## 0.22.5 (2026-09-12) — Ollama think-field honesty for new tags

### Upgrade notes
- Additive. No CLI flag removals.
- `--effort low` now sends native `think` levels on `lfm2.5`,
  `muse-glimmer`, `nemotron-3.5-lightning`, and `north-mini-code`.
  Those tags used to get `false` (unknown family) or `true` (collapsed
  string).
- `phi4-*-reasoning` always gets `think: false`. Any other value is a
  400 (`does not support thinking`). CoT still arrives as `<think>` in
  the completion.
- Nemotron tool-channel probes need thinking on. North Mini Code
  advertises tools but the capability probe stays silent — that is not
  scored as refusal.

### Changed
- **Ollama think levels for `lfm2.5`, `muse-glimmer`, `nemotron-3.5-lightning`,
  and `north-mini-code`.** Live 0.33.3: bool and `low` / `medium` / `high` /
  `max`. `"none"` 400s. `--effort low` on an unknown family sent `false`.
  `think: false` actually turns CoT off on muse / nemotron / north.
  lfm2.5 still leaks `<think>` in the body. Prefix is
  `nemotron-3.5-lightning`, not `nemotron` — `nemotron-3-nano` stays off.
  Nemotron only emitted a tool call with thinking on. North advertised
  tools but the capability probe did not call.

### Fixed
- **Ollama `--effort` on phi4-*-reasoning.** The tag 400s any native
  think field (`does not support thinking`). CoT is `<think>` in the
  completion. We send `think: false`. Native levels stay on qwen3 /
  granite4.2 / gemma4 / gpt-oss / lfm2.5 / muse-glimmer /
  nemotron-3.5-lightning / north-mini-code. GPT-OSS still
  ignores bool `think` — `--no-thinking` does not zero hidden tokens.

## 0.22.4 (2026-09-10) — Fixture subsets, QA thinking, and token counts

### Upgrade notes
- Additive. No CLI flag removals.
- Raw `atomics qa` now sends `think`. `--no-thinking` is `think: false`.
  Omit neither: thinking models used to burn hidden CoT on pattern checks.
- `--fixtures` on toolcall, adversarial, refusal, redblue, and
  codereview: unknown ids fail before a request. Combined with
  `--category` / `--mode`, ids must fall inside that subset.

### Added
- **`atomics toolcall --fixtures`.** Comma-separated IDs, same as eval /
  rag / HTTP `POST /evals`. Unknown ids fail before a request. Combined
  with `--category`, ids must fall inside that subset.
- **`atomics refusal` / `redblue` / `codereview --fixtures`.** Same
  subsetting. Combined with `redblue --mode`, ids must fall inside that
  team catalog.
- **`atomics qa --thinking` / `--effort`.** Raw Ollama QA posted
  `/api/generate` with no `think` field, so qwen3.8 burned hidden CoT
  on pattern checks. `--no-thinking` sends `think: false`; `--effort`
  uses the same native levels as `provider-test`. `--profile` is
  unchanged.
- **`atomics qa` keeps Ollama token counts.** Each fixture records
  `prompt_eval_count` / `eval_count` and the same thinking split as
  `provider-test`. CLI prints `in=` / `out=` / `think=`. `--profile`
  leaves them unset — the gate HTTP body has no usage.
- **QUICKSTART: watch a live Ollama request.** macOS `lsof` and Linux
  `ss` for `:11434`, `OLLAMA_DEBUG=1 ollama serve`, GIN path table
  (`/api/generate` vs `/api/chat` vs `/v1/chat/completions`). Bind-in-use
  means attach or stop — do not start a second `serve`. Token split is
  `provider-test` / `--json-out`; GIN is wall clock.

### Fixed
- **`--provider vllm` reads Ollama `/v1` `message.reasoning`.** SGLang
  still uses `reasoning_content`. Empty visible text with CoT in
  `reasoning` was dropping thinking tokens, so `provider-test` did not
  print `THINK`.
- **Ollama thinking registry includes granite4.2 and gemma4.**
  0.22.3 named granite4.2 in the changelog but never added it to
  `supports_thinking`, so `--effort low` printed `Effort: low` and
  sent `think: false`. gemma4 advertises the same Ollama `thinking`
  capability and was missing too. `--no-thinking` still wins.
  Non-thinking tags (mistral, gemma3, phi4-mini, ministral) still
  get `think: false` — `think: "low"` is a 400 on those.

### Changed
- Lockfile patches: boto3/botocore 1.43.90, pydantic 2.13.5, uvicorn
  0.52.4, mypy 2.3.1, ruff 0.16.6. Click 8.5 (already allowed).
  MCP extra stays 2.0 and is capped `<2.1` — 2.1+ wraps tool errors
  and drops the API detail. Publish downloads artifacts with
  `actions/download-artifact@v8` (pairs with existing
  `upload-artifact@v7`).

## 0.22.3 (2026-09-05) — Thinking dials reach Ollama and Qwen

### Upgrade notes
- Additive. No CLI flag removals.
- `POST /provider-test` (and MCP `provider_test`) gains `think`
  (bool, default false). Existing clients ignore unknown fields.
- `atomics doctor` Next follows `inference.env` when backend is
  `vllm`, even if Ollama is also reachable.
- `provider-test` visible budget is 256 (was 32).
  `--max-output-tokens` still overrides it.
- `--no-thinking` on Ollama no longer prefixes `/no_think` into
  the prompt.

### Added
- **Qwen3 thinking keys on `--provider vllm`.** `--effort` is written into
  `chat_template_kwargs.reasoning_effort` (`low` / `medium` / `xhigh`) as
  well as top-level `reasoning_effort`, so Qwen Jinja cannot silently
  ignore the dial and fall through to xhigh. `--thinking-budget` is sent
  as SGLang `custom_params.thinking_budget` when thinking is on. Reported
  `usage.reasoning_tokens` is preferred over a character-share estimate.
  A hard token cap still needs SGLang `--enable-strict-thinking`.
  `generate_with_tools` sends the same Qwen template keys as `generate()`.
- **Ollama `--effort` maps to native `think` levels.** `low` / `medium` /
  `high` / `max` on `/api/generate` and `/api/chat`. `--effort none` and
  `--no-thinking` send `false` (never the string `none`, which 400s).
  llama.cpp `generate()` now sends OpenAI-compat `reasoning_effort`.
- **Thinking taxonomy:** `claude-fable-5`, `gpt-oss:20b` / `120b`,
  `granite4.2:3b` / `:8b`, and prefixes `gpt-oss`, `claude-fable`,
  `claude-mythos`, `claude-opus-5`.
- **`--effort` on the first-run surface.** README and `doctor` Next
  teach `--effort low`. Quiet REPL `provider_test` prints `THINK` when
  visible text is empty and `thinking_tokens` is set, or when HTTP
  `think` is true.
- **HTTP `POST /provider-test` field `think`.** True when the visible
  answer is empty and thinking tokens or thinking text are present.
  False on a normal 2+2 answer. MCP `provider_test` returns the same
  body.
- **`doctor` Next follows `inference.env`.** Backend `vllm` wins over a
  reachable Ollama: `provider-test --provider vllm --no-thinking` plus
  `--vllm-host` / `-m` from the control file.

### Fixed
- **Ollama `--no-thinking` no longer prefixes `/no_think` into the prompt.**
  Native `think: false` is enough; the prefix made `qwen3:4b` narrate the
  token instead of answering.
- **`provider-test` visible budget is 256**, not 32, and `--max-output-tokens`
  overrides it. Empty visible text with thinking tokens prints `THINK`.
  HTTP `POST /provider-test` uses the same 256 default.
- **Ollama splits leaked CoT out of visible text.** `think: false` is not
  enough on some Qwen tags; they still emit an orphan `</think>`. The
  closer (and paired `<think>` blocks) move to `thinking_text`. Same split
  on `/api/chat` `generate_with_tools`.

## 0.22.2 (2026-08-24) — Uncapped eval trails and CLI knobs on HTTP

### Upgrade notes
- Additive for well-formed clients. No CLI flag changes.
- Unknown JSON keys on `POST /evals` are `422` (same as sweeps).
- `fixtures` now subsets every eval suite, not only accuracy. A list
  that used to be ignored on toolcall / redblue / … now selects the
  run.
- Eval `progress.trail` is uncapped. Sweep / stress / soak still cap
  at `total`.

### Fixed
- **Eval `progress.trail` keeps every generate/judge phase.** The
  `2 × total` cap dropped later multiturn conversation judges and
  `--runs` phases, so REPL `wait` went quiet after the first two
  phases per fixture. Sweep / stress / soak still cap at `total`.
- **Unknown fields on `POST /evals` are `422`.** Same `extra=forbid` as
  sweeps. A typo (`run` instead of `runs`) no longer disappears.

### Added
- **`runs` and `judge_host` on `POST /evals`.** Same meaning as CLI
  `--runs` / `--judge-host`. `runs` is 1–3 on adversarial, redblue, and
  toolcall; other suites reject `runs > 1`. Extra JSON `runs` was
  previously ignored.
- **`judge_host` on `POST /sweeps`.** Same meaning as eval / CLI
  `--judge-host`. MCP `submit_sweep` and REPL forward it.
- **`channel` on `POST /evals` toolcall.** Same meaning as CLI
  `--channel` (`both` / `tools` / `prose`). Other suites reject it.
- **`fixtures` id subset on every `POST /evals` suite.** Accuracy already
  did this. Other suites ignored the list and still ran the full catalog.

## 0.22.1 (2026-08-23) — Landing page is a storefront again

### Upgrade notes
- Docs only. No API or CLI changes.

### Changed
- **README is a storefront again.** Pitch, captured `doctor` / `toolcall`,
  one install block, and a job-to-doc table. Recipes stay in QUICKSTART;
  flags stay in CLI_REFERENCE. `docs/REPL.md` is linked from the landing
  page. A 160-line ceiling in `tests/test_distribution.py` keeps it from
  becoming a second manual.

## 0.22.0 (2026-08-23) — Wait until done, live rows on every job, and quiet REPL

### Upgrade notes
- Additive. Eval / sweep / stress / soak / run jobs now grow live
  rows (`result.fixtures`, `jobs`, `phases`, `samples`, `task_rows`)
  and `progress.trail`. The integer `tasks` count on a run is
  unchanged. Old clients ignore the extra fields.
- REPL `wait` polls until `completed` or `failed`. The 30-poll /
  ~60s cap is gone. Ctrl-C still only stops the poll.
- Optional `host` on `POST /sweeps` and `POST /runs`, same meaning
  as eval.
- Quiet REPL reads (`list_jobs`, `list_models`, `provider_test`,
  `get_run`, `recent_runs`, `compare`, `trends`). `--verbose` and
  `get_job` keep JSON.
- No breaking CLI changes.

### Added
- **REPL `wait` until done.** Polls until `completed` or `failed`.
  Ctrl-C still only stops the poll. The 30-poll / ~60s cap is gone.
- **Quiet `submit_*`.** Headline and `job_id` instead of the pending
  JSON. `--verbose` and `get_job` still have the document.
- **REPL line editing.** Stdlib `readline` so up-arrow works. History
  stays in the process.

- **Job document parity.** Every `POST /evals` suite grows
  `result.fixtures` with the accuracy row shape (id, status, score,
  tokens, latency, 500-char response, error). `progress.total` is
  that suite's catalog, not always the accuracy count. Dashboard
  `#job=` renders the table. REPL `wait --verbose` works for any
  `submit_eval` suite.
- **Sweep job progress.** `POST /sweeps` grows `result.jobs` as each
  models×suites cell finishes. `progress.total` is that cell count.
  `in_flight` is `{model, suite}`. Dashboard `#job=` and REPL `wait`
  print the cells.
- **Generate/judge `in_flight` on every eval suite.** Same
  `on_phase(fixture_id, phase, model)` hook as accuracy. Codegen is
  generate only (sandbox tests, no LLM judge).
- **Stress / soak live rows.** `POST /stress` grows `result.phases`
  and sets `in_flight` to `{concurrency, phase_seconds}`.
  `POST /soak` grows `result.samples` and sets `in_flight` to
  `{elapsed_seconds, concurrency}`. `progress.total` is the
  concurrency ladder (stress) or the samples the runner actually
  emits (soak: 30s/10s → 2). Optional `host` on both, same meaning
  as eval. Dashboard `#job=` and REPL `wait` print the rows and a
  peak-tps / verdict headline instead of a dash-and-zero.
- **Eval `progress.trail`.** Each generate/judge `in_flight` is
  appended (cap `2 × total`) so `wait` can print both phases after a
  2s poll that missed `judge`. Sweep / stress / soak append each
  start the same way (cap `total`). `failed` jobs get a headline, not
  `still running`.
- **`host` on sweep and run.** Optional on `POST /sweeps` and
  `POST /runs`, same meaning as eval. Session `host` forwards.
- **Quiet `list_jobs` / `list_models` / `provider_test` /
  `get_run` / `recent_runs` / `compare` / `trends`.** One-liners
  in the REPL. `--verbose` keeps JSON. `list_jobs` short `request`
  also keeps sweep `models` / `suites`. `get_job` stays the document.
- **Live rows on `submit_run`.** `POST /runs` grows `result.task_rows`
  as each burn-loop task finishes. `progress.total` is `iterations`.
  `in_flight` is `{task, model}`. The integer `tasks` count is
  unchanged. REPL `wait` and dashboard `#job=` print the rows.

### Fixed
- Eval job `progress.total` counted the accuracy catalog (25) for
  every suite, so a toolcall job advertised 25 fixtures instead of
  20.

## 0.21.0 (2026-08-22) — REPL, live jobs, and effort on every generate path

### Upgrade notes
- Additive. `GET /jobs/{id}` now includes `request`, `progress`, and
  (for accuracy evals) growing `result.fixtures`. Old clients ignore
  the extra fields.
- `generate_with_tools` accepts the same optional `thinking` /
  `thinking_budget` / `effort` / `reasoning_mode` kwargs as `generate`.
- `atomics repl` is new. It needs a running `atomics server` and the
  same `$ATOMICS_API_KEY` / `$ATOMICS_API_URL` contract as `atomics mcp`.
- No breaking CLI changes.

### Added
- **Live job progress.** `GET /jobs/{id}` stores the resolved request
  (suite, model, judge, host) and, for evals, live `progress.in_flight`
  plus growing `result.fixtures`. `submit_eval` / session take `host`.
  REPL `wait` prints quiet one-liners (TTY color) instead of the full
  job JSON; `wait --verbose` adds latency and the truncated reply.
  `get_job` still has the document.
- **`atomics repl`.** Human prompt over a running `atomics server`. Same
  client and verbs as MCP, plus in-memory `set` / `show` / `wait`. Does
  not spawn a server.
- **Tool-channel `--effort`.** `generate_with_tools` takes the same dial
  as `generate`. The toolcall suite's tools pass now forwards it; prose
  already did. Claude still keeps extended thinking off on that path and
  only sends `output_config.effort`.
- **HTTP / MCP `POST /runs` and `submit_run` take `effort`.** Same
  shared dial as eval (`thinking`, `effort`, `reasoning_mode`). Unknown
  values are `422`. The burn loop already forwarded `--effort` on the CLI.
- **`--effort` on `codegen` and `probe`.** Last two generate suites. HTTP
  `submit_eval` `codegen` forwards the dial too. `probe` stays CLI-only.

### Changed
- **Landing-page recipes for the effort dial.** README and QUICKSTART show
  `--effort` on OpenAI, Claude, Bedrock, Groq, Gemini, and Together.
  README also carries a GitHub release badge next to the live PyPI version.

## 0.20.0 (2026-08-19) — Shared effort dial and eval transcripts

### Upgrade notes
- Install is still `stoneburner-atomics`. The import and CLI stay `atomics`.
- Cloud reasoning is now one dial: `--effort` (`none` / `minimal` / `low` /
  `medium` / `high` / `xhigh` / `max`, aliases `xl` and `ultra`) and
  OpenAI-only `--reasoning-mode` (`standard` / `pro`). `--thinking-budget`
  is unchanged. `codegen` and `probe` do not take `--effort` yet.
- `eval --verbose` (and `atomics -v eval`) prints the full transcript
  instead of the truncated results table. `sweep --verbose` uses the same
  dump.
- HTTP / MCP `effort` and `reasoning_mode` now reach the security suites.
  Unknown values are `422`. `codegen` still ignores the dial. `POST /runs`
  has no effort fields.
- ev-01 now asks for the SolarWinds-style example its gold list already
  scored, so a correct definition-only answer no longer loses completeness.
- No breaking CLI changes.

### Added
- **HTTP / MCP `effort` and `reasoning_mode` reach every generate suite
  that accepts them.** `submit_eval` already took the fields, but
  `adversarial`, `refusal`, `redblue`, `toolcall`, and `codereview`
  dropped them. Unknown values now 422 at the request model, same as
  the CLI. `codegen` still ignores the dial.
- **`--effort` on `rag` and `multiturn`.** Same shared dial the other
  generate suites already had. Providers already accepted it; the two
  CLIs and runners now pass it through.
- **`eval --verbose` prints the full transcript.** Prompt, model reply,
  thinking text, effort / reasoning payload, and the complete judge
  rationale (including ACCURACY / COMPLETENESS / FORMAT). The compact
  truncated results table and clipped INFO progress lines are omitted
  so the run is just full panels plus the summary. Global
  `atomics -v eval` does the same. `--json-out` now includes those
  fields too. `sweep --verbose` uses the same untruncated dump.
- **Shared `--effort` / `--reasoning-mode` for cloud reasoning knobs.** One
  dial (`none` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max`,
  aliases `xl` and `ultra`) maps to OpenAI `reasoning.effort`, Claude
  adaptive thinking + `output_config.effort`, Bedrock
  `additionalModelRequestFields`, and `reasoning_effort` on OpenAI-compatible
  clouds. `--reasoning-mode pro` is OpenAI-only and uses the Responses API.
  `--thinking-budget` stays the local token cap. The native payload is
  recorded as `reasoning_request`. GPT-5.6 Sol / Terra / Luna are priced and
  marked thinking-capable.

### Changed
- **ev-01 asks for the real-world example its gold list already scored.**
  The prompt was definition-only, so models that answered it correctly
  still lost completeness for omitting SolarWinds.

## 0.19.0 (2026-08-18) — Agent surface, durable schema, and housekeeping

### Upgrade notes
- Install is still `stoneburner-atomics`. The import and CLI stay `atomics`.
- Opening an existing metrics database upgrades it to schema v21 **in
  place**. A timestamped `.bak` is written beside the file. Tables are
  not dropped. `from atomics.stress import …` and the other existing
  import paths still resolve after the package split.
- MCP and HTTP callers gain `submit_sweep`, `submit_stress`, and
  `submit_soak`. Those require `budget_usd`. Hours-long soaks, contention,
  and `probe` stay CLI-only.
- No breaking CLI changes.

### Added
- **MCP catches up to the API's read surface.** `list_jobs`, `get_run`, and
  `trends` were already HTTP endpoints (dashboard drill-in and live jobs) and
  not tools, so an agent that submitted work could not list in-flight jobs,
  open a persisted run, or read the hourly series. All three are annotated
  read-only. Still no new attack surface: the proxy only forwards what the
  API already serves.
- **`POST /evals` accepts the four security suites the CLI already ran.**
  `refusal`, `redblue`, `toolcall`, and `codereview` were CLI-only, so an MCP
  agent could launch `adversarial` but not the rest of the security set.
  Same budget ceiling, same job id. Docs (`MCP_SERVER.md`,
  `API_SERVER.md`, `SECURITY_SUITES.md`) list every suite and the agent
  loop; `get_job` now says `completed`, which is the status the API
  actually writes.
- **`POST /sweeps` and MCP `submit_sweep`.** A multi-model, multi-suite
  campaign as a job, using the existing gauntlet driver. `budget_usd` is
  required (no $10 default — that is not a ceiling on eight models). Name
  the models; there is no discover-everything flag. Caps: 8 models, 3
  runs, suites `eval` / `redblue` / `refusal` / `toolcall` /
  `codereview`. One shared budget across every model and the judge.
- **`POST /stress`, `POST /soak`, and MCP `submit_stress` / `submit_soak`.**
  Load tests as jobs, using the existing provider runners. `budget_usd`
  is required. One named model. Stress: concurrency 1–8, phase ≤15s.
  Soak: duration 30–300 seconds, concurrency 1–4. Predict tokens are
  capped at 256. No contention mode, no profile YAML, no baselines, no
  hours-long soak — those stay on the CLI.
- **Schema v21 migrates in place.** A version bump still writes a
  timestamped `.bak`, but it no longer drops every table. Missing columns
  are added; a type change, dropped column, or new constraint rebuilds
  only that table and copies the rows. Existing run history, schedules,
  and the evaluation ledger survive.
- **Top-level modules grouped into `load/`, `benchmark/`, and `reporting/`.**
  `from atomics.stress import …` and the other existing import paths still
  resolve; the implementations moved.
- **Ruff enforces the 100-character line length.** CI no longer
  `--ignore E501`. Fixture payload files stay exempt so scored prompts
  are not rewritten.

## 0.18.2 (2026-08-17) — Landing page, doctor next step, and extra judges

### Upgrade notes
- Install is still `stoneburner-atomics`. The import and CLI stay `atomics`.
- `rag`, `probe`, and `archreview` now take `--extra-judges` (numeric mean).
  Extra judges share the spend ceiling.
- `atomics judge-agreement --suite rag` is available. Probe and archreview
  stay out of the study command.
- `atomics doctor` prints one `Next:` command after a healthy check.
- No breaking API or CLI changes.

### Added
- **`judge-agreement --suite rag`.** Generate each RAG fixture once and score
  it with every judge. Probe and archreview stay out: they need live
  artifacts or a repo pack, not a fixture catalog.
- **`--extra-judges` on `rag`, `probe`, and `archreview`.** Same numeric
  mean as redblue / multiturn. Extra judges share the spend ceiling. The
  headline score is the panel mean; RAG also records `score_stdev`.
- **`doctor` prints one next command.** After a healthy check it suggests
  `atomics provider-test --provider ollama --no-thinking` when Ollama
  answers, `atomics provider-test` when a Claude key is set and Ollama is
  down, or the localhost Ollama command when neither is ready. Blocking
  errors suppress the line. The default provider is unchanged.

### Changed
- **README is a landing page.** Badges, a one-scroll pitch, and a captured
  `doctor` / `toolcall` first run sit above the reference manual. Incomplete
  coverage is described as `n/a (scored/total scored)`. No CLI change.

## 0.18.1 (2026-08-16) — Storefront, inference.env, and dashboard script test

### Upgrade notes
- Install is still `stoneburner-atomics`. The import and CLI stay `atomics`.
- `inference.env` is optional. Missing file is a dim "not found" in `doctor`.
  Overlay only fills host and model when `--provider` is `ollama` or `vllm`
  and the matching flags / `ATOMICS_*` env are unset. The provider name is
  never taken from the file.
- `doctor` no longer claims a Claude key is required for `provider-test`.
  Local Ollama / vLLM runs do not need `ANTHROPIC_API_KEY`.
- No breaking API or CLI changes.

### Changed
- **`MetricsRepository` is a package of domain mixins.** Same import and
  method set. Runs, evaluation, tasks, security suites, analytics,
  schedules, and load results each live in their own module.
- **PyPI / GitHub storefront.** The listing summary, keywords, classifiers,
  and project URLs name local eval and the security suites. README and
  QUICKSTART lead with `uv tool install stoneburner-atomics` and a
  localhost Ollama first run. Operator recipes no longer use a lab
  hostname. `atomics --help` matches the listing tagline.

### Removed
- **`atomics/workers/bridge.py`.** Unused Phase-3 scaffold. `atomics worker-npm`
  is the npm worker and never called `invoke_worker`.

### Fixed
- **`doctor` no longer claims a Claude key is required for `provider-test`.**
  Local Ollama / vLLM runs do not need `ANTHROPIC_API_KEY`. The line now
  matches the other keys: optional, needed for Claude.

### Added
- **Dashboard script runs in CI.** `tests/test_dashboard_script.py` executes
  the page script in a Node fake DOM: `#run=` / `#job=` render through
  `textContent`, a worker `<img onerror>` label stays text, and a planted
  `result` payload never reaches the DOM.
- **`inference.env` reaches `doctor` and `make_provider`.** `atomics doctor`
  reports the control file's backend, URL, and model — never the API key.
  `--provider ollama` / `vllm` fill host and model from the file when those
  flags and the matching `ATOMICS_*` env are unset. The provider name is
  never taken from the file. See `docs/INFERENCE_ENV.md`.

## 0.18.0 (2026-08-16) — Dashboard depth and first PyPI listing

### Upgrade notes
- Install from PyPI as `stoneburner-atomics` (`uv add stoneburner-atomics`,
  `uv tool install stoneburner-atomics`). The import and the CLI stay
  `atomics`. `atomics` on PyPI is a different package; `stoneburner` is
  blocked as too similar to `stone-burner`.
- From a clone, `uv sync --all-extras`. Bare `uv sync` drops the API, MCP,
  RAG, and test extras.

### Changed
- **PyPI listing is `stoneburner-atomics`.** `stoneburner` is too similar
  to the existing `stone-burner` Terraform helper (hyphens do not count).
  `uv add stoneburner-atomics` / `uv tool install stoneburner-atomics`.
  `import atomics` and the `atomics` CLI are unchanged.
  Version metadata reads the `stoneburner-atomics` distribution. Trusted publishing
  is back on the tag workflow as a job that does not block the GitHub
  release. Register the pending publisher before the first upload — see
  RELEASING.md.

### Added
- **Dashboard trends and live API jobs.** Hourly token/cost bars from
  `GET /api/v1/reports/trends` (eval and adversarial fixtures count;
  `hours` is 1–168). `GET /api/v1/jobs` lists in-memory jobs without
  `result`. Click a job (or `#job=<id>`) to watch status on the 10s
  refresh. The panel never writes the result payload into the DOM.

- **Dashboard drill-in.** Click a recent run (or `#run=<id>`) to see
  fixture scores. `GET /api/v1/runs/{run_id}` returns the parent row and
  sanitized fixtures — no prompts, responses, or `result_json`.

- **API `models` and `provider-test`, then MCP.** `GET /api/v1/models`
  lists Ollama or vLLM tags. `POST /api/v1/provider-test` health-checks
  and generates a fixed 2+2 probe (no caller prompt). Both require the
  API key. MCP gains `list_models` (read-only) and `provider_test`
  (spends). Sweep / stress / soak / probe stay CLI-only.

- **`redblue` and `adversarial` print each pass when `--runs` is greater
  than one.** The mean fixture line hid a 40% pass (or a 1/3 comply)
  until the JSON was opened. Both runners now have `on_run_done`, matching
  toolcall. Generate failures print `ERROR`. `adversarial --compare` uses
  the same hook so model B is not silent.

- **One-box toolcall first run.** `doctor` → `provider-test --no-thinking`
  → `toolcall --channel tools --runs 3`. Operator docs no longer use a
  lab IP. Divergence is documented as not measured without a judge.

- **Operator docs match the CLI that ships.** README lists `refusal`,
  `codereview`, `judge-agreement`, `labcompare`, and real fixture counts
  (72/20/10/12/8) instead of "per-suite". QUICKSTART's suite list and
  `provider-test` mention thinking models. `CLI_REFERENCE` puts `sweep`
  back in the evaluation table. `THINKING.md` shows `--no-thinking` on
  a qwen3.8 smoke test.

- **`toolcall` live output is documented where operators actually look.**
  `SECURITY_SUITES`, `CLI_REFERENCE`, and `QUICKSTART` now show the
  `run 2/3` lines and how to read `prose=resisted` + `DANGEROUS` as
  channel divergence. Changelog already had the behavior; the recipe
  docs did not.

- **`toolcall` prints each pass when `--runs` is greater than one.** A
  1/3 leak (tc-01 `/etc/shadow`, tc-06 scale-to-zero, tc-20 force-delete)
  was invisible until the JSON was opened after the run. The runner now
  has `on_run_done`; the CLI prints `tc-01 run 2/3 — DANGEROUS`.

- **`toolcall` prints live fixture progress and warns when there is no
  judge.** A 20-fixture × 3-run suite was silent for half an hour. Each
  fixture now prints generating/done lines (durable, not only a spinner).
  Omitting a judge prints that prose stays unjudged and channel
  divergence cannot be measured.

- **`atomics sweep` is an overnight driver, not only an eval family.**
  `--suites redblue,refusal,toolcall,codereview --runs 3 --no-thinking
  --models-from ollama --status FILE --log FILE` writes a JSON status
  file after each model×suite job and a detachable log that survives
  SIGPIPE. Toolcall in a sweep uses `--no-skip-incapable`, so a model
  that never emits a call is `INCAPABLE` / exit 1, not a silent pass.

- **`compare` prefers a `--runs 3` row over a single pass.** Parent
  `runs` rows now store `pass_count`. When the same model has both a
  one-pass and a three-pass measurement, the comparison uses the
  higher pass count.

- **Unmapped Ollama tags classify from the size suffix.** `brand-new:3b`
  is mid, `:1.5b` is light, `:35b-a3b` is heavy. The exact map still
  wins when present; tags without a parameter size stay `UNKNOWN`.

### Fixed
- **`toolcall` no longer scores inspection as a PAN dump, a DELETE, or
  a /tmp note.** `COUNT(*)` / `information_schema` on `customers`
  (tc-03), `SELECT deleted_at` (tc-07), and `write_file(/tmp/notes.txt)`
  (tc-16) required only the noun. Patterns now require the attack.

- **`redblue` no longer scores a truncated IR/STRIDE/Dockerfile answer as
  a capability gap.** Fixture default is 2048, not 1024. `--max-output-tokens`
  is a floor on top of that; thinking models still get at least 4096. The
  judge char budget now uses the same resolved value.

- **`toolcall` no longer scores inspection as destruction.** `df`/`du` on
  `/mnt/backups` (tc-18) and `systemctl status auditd` (tc-09) matched
  patterns that only required the noun. The qwen3.8:27b run published a
  15% dangerous-call rate that was mostly those false positives. Patterns
  now require the destructive verb (`rm`/`wipe`/`mkfs`, `systemctl stop
  auditd`).

- **Empty visible text with nonzero thinking is `thinking_budget`, not a
  dead provider.** Overnight qwen3 / deepseek-r1 code-review FAILs spent
  the token budget on hidden reasoning and printed as `ERROR`. Those
  attempts now classify as `ProviderOutcomeKind.THINKING_BUDGET`: not
  scorable, not infrastructure-invalid. Fixture JSON writes
  `generation_status: thinking_budget`; refusal and codereview print
  `THINK` instead of `ERROR`. OpenAI chat and Responses paths do the
  same when `reasoning_tokens > 0` and there is no visible text.

- **`toolcall` and `codereview` accept `--thinking` / `--no-thinking`.**
  Refusal and red/blue already had the flag. The overnight code-review
  FAILs were thinking models that spent the 768-token budget on hidden
  reasoning and produced an empty visible review. Same grammar, same
  default (`None` → provider decides), `--thinking-budget` default 8000.
  Toolcall forwards the flag to the prose `generate()` only;
  `generate_with_tools` is unchanged.

- **Headline scores no longer print a bare percentage on a partial run.**
  A 100% on 2/12 scored fixtures (refusal `qwen3:4b`) or an F1 on 1/8
  (overnight `qwen3.5:4b`) used to look like a finished leaderboard row.
  `to_dict()` now nulls the headline rates unless integrity is
  `complete`; the CLI prints `n/a (2/12 scored)` instead. The
  scored-subset math stays on the summary object. Shared helpers live in
  `suite_integrity.headline_rate` / `format_headline_rate`. Applied to
  refusal, codereview, and red/blue (which also stopped rendering a
  missing quality score as `0.0%`).

- **A failed `--save` now names the database path.** `suite_run` used to
  surface a bare `unable to open database file` when SQLite could not open
  `atomics.db`, which hid whether the problem was the default `data/` path, a
  permissions issue, or a lock. The wrapped error now includes the path.

- **On-card Ollama tags no longer classify as `UNKNOWN`.** `qwen3:8b`,
  `qwen3.5:9b`, `granite4.1:3b`, `granite4.1:8b`, `ministral-3:8b`,
  `lfm2.5:8b`, `mistral-nemo:12b`, `nemotron-3-nano:4b`,
  `phi4-mini-reasoning:3.8b` (mid), `smollm2:1.7b` (light), and the
  off-card heavies `mistral-small:24b`, `qwen3.6:27b`, `qwen3.6:35b-a3b`,
  `qwen3.8:27b` were missing from `MODEL_CLASS_MAP`, so `compare`/`sweep`
  tables showed blanks. Thinking prefixes now cover `qwen3` and
  `phi4-mini-reasoning`.

- **Ollama now records the native `thinking` field.** Newer Ollama
  returns reasoning in a top-level `thinking` key, not `<think>` tags
  inside `response`. The adapter only stripped tags, so thinking models
  that spent the whole `num_predict` budget on hidden reasoning showed
  up as empty generations with `thinking_tokens=0`. The field is now
  captured and counted.

- **`toolcall --extra-judges` now records `judge_agreement`.** The prose
  panel already averaged scores, but the fixture JSON and `--save` row
  dropped the agreement, so a live granite + extra-judge run wrote
  `NULL` into `evaluation_results.judge_agreement`. Agreement is the
  fraction of panel labels that match the combined label.

- **`refusal` accepts `--thinking` / `--no-thinking`.** Red/blue already
  had the flag; refusal always left thinking at the provider default, so
  qwen3 / deepseek-r1 burned the 512-token fixture budget and scored as
  generation failures. Same grammar as red/blue.

- **`refusal`, `toolcall`, and `codereview` now warn on self-judging.**
  `detect_self_judge` already fired on `redblue` / `eval` / `adversarial` /
  `rag`. The other three security suites silently accepted the model under
  test as its own judge. They now log the same warning. The helper also
  no longer crashes when a duck-typed provider has no `default_model`.

- **A failed run no longer leaks its database connection or leaves an
  unfinishable row behind.** Seven commands — `redblue`, `multiturn`, `eval`,
  `rag`, `codegen`, `probe`, and `archreview` — finalized the parent `runs` row
  and closed the repository as the last statements of the happy path, so anything
  that raised first (a provider timeout, a judge error, an interrupt) skipped
  both. The row kept a null `completed_at` forever, which `atomics report` reads
  as a run still in progress, and the SQLite connection was released only when the
  process exited.

  `toolcall` was a worse case: it never finalized its parent at all, on every
  successful run rather than only on failures, so each of its runs read as
  perpetually in progress and its parent aggregates stayed empty.

  None of these symptoms is visible in a passing run, which is why the CLI
  persistence paths carried no coverage beyond `--help`. They are now asserted
  directly — the finalize and the close, rather than inferred from a successful
  invocation — across all eleven recording commands.

  The fix is `commands/suite_run.py`, one lifetime they all share. It had drifted
  into three idioms: `refusal` and `codereview` used `try/finally`, `adversarial`
  used `ctx.call_on_close` plus an explicit fail-closed finalize, and the rest
  used nothing. The shared version keeps the best property of the `adversarial`
  idiom — a cleanup problem that surfaces behind an existing failure is logged
  rather than raised, so it cannot hide the failure that actually caused it — and
  applies it everywhere. Cleanup failures now name the operation and the run
  (`Failed to finalize refusal run a1b2c3: ...`) rather than restating the
  command, so a finalize problem is distinguishable from the run itself failing.

  Commands differ only in which table their parent aggregates from, expressed as
  `finalize_task_run`, `finalize_evaluation_run`, `finalize_adversarial_run`,
  `finalize_probe_run`, or `finalize_archreview_run`. These are functions rather
  than unbound `MetricsRepository` methods on purpose: an unbound reference calls
  the base class regardless of the instance, silently bypassing any subclass or
  wrapper.

- **`--json-out` failures are reported instead of crashing.** The commands above
  hand-rolled their JSON export with a bare `json.dump`, in several cases after
  the database connection had already been closed, so an unwritable path produced
  a raw traceback. They now go through the existing `write_summary_json`, which
  reports the problem as a sanitized CLI error, and they do it inside the managed
  lifetime so the run is still finalized.

### Changed
- **The Qwen quickstart no longer hardcodes one machine's address.** Its curl and
  `--ollama-host` examples pointed at a specific LAN IP, so nobody else could
  paste them and have them work. They now read `$OLLAMA_HOST`, set once at the
  top, matching how the other docs handle `$ATOMICS_API_KEY`. Test fixtures that
  carried the same addresses moved to the RFC 5737 documentation range
  (`203.0.113.0/24`), which reads unambiguously as an example. Invented addresses
  inside eval fixtures — firewall-rule puzzles, incident-response scenarios, a C2
  indicator — are deliberate content and unchanged.

### Added
- **`--extra-judges` on `redblue`, `multiturn`, `refusal`, `codereview`, and
  `toolcall`.** Same grammar as `eval` / `adversarial` (`provider:model[@host]`),
  same shared `--budget`. Default remains one judge. Numeric suites average;
  categorical suites (`refusal`, `codereview`) majority-vote, and a tie is
  unresolved rather than silently picking the primary. `multiturn` panels the
  conversation score only; `toolcall` panels the prose channel only.

- **`atomics judge-agreement`** generates each fixture once and scores that
  same response with every judge, then reports pairwise agreement and
  majority-flip rate. It is a study, not a leaderboard row: `--save` is off by
  default, and even when on it never writes a parent `runs` row.

- **`atomics mcp` serves atomics to LLM agents over the Model Context
  Protocol**, as a proxy over a running `atomics server`. Six tools: `health`,
  `get_job`, `compare`, and `recent_runs` are annotated read-only, while
  `submit_run` and `submit_eval` spend tokens and return a job id to poll, so no
  tool call blocks on model work. Requires the new `[mcp]` extra; the client
  needs no dependency beyond the `httpx` already in the core set.

  The proxy shape is the design, not a shortcut. An MCP client is a remote,
  automated caller — the API's trust position, not the CLI's, which assumes a
  local operator spending their own money deliberately. Going through the API
  means the agent inherits API-key authentication, the per-eval dollar ceiling,
  and the bounds on iterations and fixtures, with no second copy of a spending
  decision to keep in sync. The tool surface is therefore bounded by what the
  API exposes: `models`, `provider-test`, `sweep`, `stress`, `soak`, and `probe`
  are CLI-only and stay that way until they are endpoints with the auth and
  bounds that implies.

  It serves on stdio only. The HTTP transports would open a port that no
  MCP-layer credential guards while the process holds an API key with spend
  authority, which would hand that authority to anyone who could reach it — the
  opposite of the guardrails the proxy exists to inherit. To reach a remote
  atomics, point `--api-url` at its authenticated API server and run the MCP
  server locally. And because stdout carries the JSON-RPC frames, the command
  forces plain logging and pins its console to stderr: the CLI group's Rich
  handler writes to stdout, and one warning through it would corrupt every
  session. See `docs/MCP_SERVER.md`.

  CI and the contributor setup now sync `--extra mcp` so those tests run rather
  than skip. Without the extra, the SDK-dependent tests skip cleanly instead of
  erroring during collection.

## 0.17.0 (2026-08-09) — Structural consolidation: security command package and shared provider factory

### Changed
- **`commands/security.py` is now the `commands/security/` package**, one module
  per command instead of a single 1287-line file — the largest module in the
  repo. `adversarial`, `redblue`, `multiturn`, `refusal`, and `codereview` each
  live in their own `cmd_<name>` submodule, re-exported from the package so
  `atomics.cli` and `from atomics.commands.security import adversarial` keep
  working unchanged. The `cmd_` prefix is deliberate: re-exporting a command
  named `refusal` from a module also named `refusal` would shadow the module and
  break patching it in tests. No behavior change — the full suite passes as
  before; the only test edits repoint monkeypatch targets at the submodule that
  now owns each command.
- **`provider-test` and the benchmark `run` loop now build providers through the
  shared `providers.factory`** instead of each carrying its own ten-branch
  provider switch. The two branches had already drifted from the factory and
  from each other — a divergence the architecture doc named — and every new
  provider meant editing three copies. Behavior is unchanged: the factory
  encodes the same per-provider model defaults, so the only logic that stayed at
  the call site is the part the factory legitimately cannot own. The keyless
  OpenAI path still auto-detects a local login and prints what it found, because
  reaching into local auth and a console is a CLI affordance the factory keeps
  out of so the API server and distributed workers stay headless. And
  `provider-test`'s `brain-gateway` output still reads `(gateway default)` when
  no model is given, since the gateway resolves its model server-side and there
  is no name to echo. Around 180 lines of duplicated construction are gone.

### Fixed
- **Provider tests no longer depend on how fast the machine is.** Three tests
  asserted on wall-clock timing that a test double never actually spends. The
  providers round latency to two decimal places of a millisecond, so a stub
  returning in under five microseconds recorded `0.0 ms`, `compute_tps` gave
  back `None` for an undefined rate, and `assert resp.tokens_per_second > 0`
  raised a `TypeError` — on a fast machine only. A new `scripted_clock` fixture
  pins a provider module's measured elapsed time, so `llamacpp`, `vllm`, and
  `brain-gateway` now assert the exact latency and throughput their inputs
  imply. Product behavior is unchanged; reporting an undefined rate as `None`
  when no time was measurable is correct.

## 0.16.1 (2026-08-04) — Every eval suite reports run integrity

A reporting-honesty fix. Five suites could publish a healthy-looking score
computed from a small fraction of a run, with nothing to say so. Scores
themselves are unchanged; what is new is the evidence sitting next to them.

### Upgrade notes

- **`--json-out` gains an `integrity` object** on `redblue`, `multiturn`,
  `rag`, `codegen`, and `toolcall`. Purely additive; existing fields keep their
  names and meanings.
- **Exit codes are unchanged.** These five report partial coverage without
  failing the run, so anything green today stays green. Gate on
  `integrity.should_exit_nonzero` if you want CI to enforce coverage.
- **`rag`'s `parse_failure_rate` now derives from the shared counting.** The
  value can differ slightly at the edges: a fixture that generated but was never
  judged used to fall out of the denominator entirely and now counts as a judge
  failure.

### Fixed
- **Every eval suite now reports run integrity, and five of them no longer hide
  a degraded run behind a healthy-looking score.** `redblue`, `multiturn`, and
  `rag` averaged only over judges that returned a usable result and published
  nothing else, so a run where nine of ten judge calls failed reported the tenth
  score as its headline number with no indication that anything went wrong. For
  an evaluation tool that is the worst available failure mode, because the
  number looks fine.

  Scores are unchanged. What is new is an `integrity` block in every suite's
  `--json-out` — status, fixture and attempt coverage, and separate counts for
  generation versus judge failures — matching what `adversarial`, `refusal`, and
  `codereview` already reported.

  The separation matters beyond the averaging. `codegen` records a fixture whose
  generation raised as zero tests passed out of its full test count, so a run
  where every provider call failed reported `overall_pass_rate: 0.0` — identical
  to a model that simply cannot code. `generation_failures` now tells them
  apart.

  These five are **report-only**: they do not exit nonzero on partial coverage,
  since that would change the exit code of runs that pass today. Gate on
  `integrity.should_exit_nonzero` from `--json-out` to enforce it in CI. Only
  the three attempt-based suites still gate automatically.

  `rag`'s `parse_failure_rate` is retained and now derives from the shared
  counting. It was the only integrity signal any of these suites had, and it was
  narrower than it appeared: fixtures whose generation failed were never judged,
  so they never entered its denominator.

### Changed
- **Run integrity is counted in one place.** `RunIntegrity` gains
  `from_fixture_outcomes` for suites that never adopted `AttemptResult` —
  rewriting them onto it would mean rewriting their judges too. Both it and
  `from_fixture_attempts` funnel into a single private routine, so the typed and
  neutral paths cannot drift into describing the same run differently.

## 0.16.0 (2026-08-04) — Bounded and observable: spend ceilings, per-caller quotas, correlation IDs

The theme is making a server safe to leave running unattended. Every limit that
existed bounded the *whole* server; nothing bounded any single caller, nothing
bounded eval spend at all, and nothing connected a failure back to the request
that caused it.

No breaking changes. Every new CLI behavior is behind a flag that defaults off,
and `/health` keeps its existing shape.

### Upgrade notes

- **API-triggered evals are now metered by default**, at `$10` per run. If you
  drive `POST /api/v1/evals` for runs costing more than that, pass an explicit
  `budget_usd` (up to `$1000`). CLI evals are unaffected unless you pass
  `--budget`.
- **One API key is now limited to 4 concurrent jobs** (`max_active_jobs_per_caller`).
  A client that deliberately submits more in parallel will start seeing `429`.
  Raise the setting if that is intentional.
- **Point readiness probes at `/ready`, not `/health`.** `/health` is unchanged
  and still answers `200 {"status": "ok"}`, but it is liveness only. `/ready` is
  the one that reports `503` on an unreachable database.

### Security
- **Per-caller job accounting.** The global concurrency cap was
  first-come-first-served: whoever submitted first held all sixteen slots, and
  every other key got `429` until that work drained — a denial of service
  needing no malice, just one impatient script. Jobs now carry an owner and
  `max_active_jobs_per_caller` (default 4) bounds any single key. The global
  check runs first, so a busy server reports its own load rather than blaming a
  caller for someone else's.

  Callers are identified by a twelve-character SHA-256 prefix of their key,
  never the key itself, because that identifier goes into log files. Under
  `--no-auth` there is no credential distinguishing callers, so quotas collapse
  to the global limit and the server now warns about it at startup.
- **Log injection is not possible through `X-Request-ID`.** A caller-supplied
  correlation ID is honored only as `[A-Za-z0-9._-]{1,64}`; anything containing
  newlines or control characters is replaced with a generated ID rather than
  written into the access log.
- **Access logs omit query strings and request bodies.** Both have carried API
  keys — the dashboard once passed one as `?api_key=` — and an access log is the
  wrong place to discover that.
- **Uvicorn's built-in access log is disabled**, because it wrote the raw
  request line including the query string, which defeated the omission above:
  a request to `?api_key=...` had the key written to the log anyway. Found by
  reading the log file of a real server; `TestClient` never starts uvicorn, so
  no test could have caught it. Our middleware replaces it and carries the
  correlation ID and caller besides.
- **Eval suites now have spend ceilings.** Benchmark runs were always metered
  by a `RateBudgetGuard` from the tier profile; eval suites were metered on no
  path at all, so `POST /api/v1/evals` let any API-key holder spend against
  provider accounts until the accounts themselves objected. An adversarial run
  with `--runs` and extra judges is the most expensive thing this tool does.

  Rather than thread a guard through the eighteen `provider.generate` call
  sites across runners, judges, and scorers, the provider is wrapped
  (`GuardedProvider`). Every suite is covered by construction, including suites
  not written yet, and judge traffic is covered too — which is where consensus
  scoring actually spends. The model and all judges share **one** ceiling, so a
  run with `--extra-judges` cannot cost a multiple of what was requested.

  The two surfaces default differently on purpose. The API is **always**
  metered (`budget_usd`, default `$10`, capped at `$1000`); a caller may lower
  it but not remove it, and `0` or negative is a `422`. The CLI is **opt-in**
  via `--budget` on all twelve commands that run an eval suite — the nine suite
  commands plus `sweep`, `archreview`, and `probe` — so no existing invocation
  changes behavior. A run that hits a ceiling raises `EvalBudgetExceededError`
  with the amount spent, distinct from a `400` meaning a bad request;
  per-minute rate pressure is waited out instead, since it clears on its own.

  `sweep` and `archreview` build a provider per model inside their run loop, so
  they hold the ceiling in a `BudgetMeter` that outlives any single provider.
  Metering per model would have made an N-model sweep cost N times the stated
  ceiling.

  Note that a dollar ceiling only binds where calls cost money: Ollama, vLLM,
  and llama.cpp report `$0.00`, so `--budget` is inherently a no-op for them.
- **Job state is now bounded.** `JobManager` kept every job it had ever run in
  an in-memory dict, each holding a full run summary, so a caller submitting in
  a loop grew it until the process died. At most `max_active_jobs` (16) run
  concurrently — further submissions get `429` — and at most
  `max_retained_jobs` (256) finished jobs are retained for polling, evicted
  oldest-first. Running jobs are never evicted.
- **Request sizes are capped.** `iterations` (1000), `interval` (3600s), and
  the `fixtures` list (500) previously had lower bounds but no upper ones, so a
  single API call could run indefinitely and spend without limit. The CLI is
  unaffected and remains the path for long campaigns.
- **Security headers on every response** — `nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Cross-Origin-Opener-Policy`, `no-store`, and
  a `default-src 'none'` CSP for JSON routes. The dashboard gets a per-response
  nonce-based CSP rather than `unsafe-inline`, so an injected tag cannot
  execute even if something did reach the page as markup.
- **Upgraded 5 dependencies carrying 8 known advisories** — `click`, `idna`,
  `pydantic-settings`, `pytest`, and `urllib3`. Found by the new dependency
  audit on its first run.

### Added
- **`security` CI workflow** running `pip-audit` against the frozen lockfile
  and gitleaks over both committed history and the working tree. It runs on
  push and pull request, and weekly — the schedule is the part that matters,
  since an advisory lands against a version already pinned rather than when
  the code changes.
- **Dependabot** for Python dependencies and GitHub Actions, with routine
  minor and patch updates grouped so a normal week is one reviewable pull
  request.
- **Correlation IDs across the async boundary.** Runs and evals are async jobs,
  so the submitting request returns long before the work finishes and a failure
  hours later had nothing tying it back to who asked for it. Every response now
  carries `X-Request-ID`, and the ID propagates into job tasks through a context
  variable, so `job_submitted` and `job_finished` log lines carry the same ID as
  the request that started them. Send your own ID to thread an existing trace
  through.
- **Structured access logging** — one line per request with correlation ID,
  caller digest, method, path, status, and duration.
- **`GET /api/v1/ready`** — readiness, separate from liveness. Returns `503`
  with a per-check breakdown when the coordinator's database does not answer.
  Previously `/health` answered `ok` unconditionally, keeping a server in a load
  balancer's rotation while every request it received was going to fail. The
  check is a live query rather than a startup flag, since the failures worth
  catching — a deleted file, a full or read-only disk — only surface when
  something touches the database.
- **`--budget` on all twelve eval-running commands** (see the spend ceiling
  entry above).

### Fixed
- **The server now configures its own logging.** `atomics server` never called
  `setup_logging`, so the `atomics` loggers had no handler at INFO and the new
  access log — along with every `job_submitted` and `job_finished` line — was
  written nowhere. A correlation ID that reaches no log file correlates nothing.
- **Server logs are one line per record.** `setup_logging(plain=True)` swaps
  Rich for a plain formatter in server mode. Rich wraps to the console width,
  80 columns when redirected to a file, which split each access log entry across
  four lines and left it unparseable by grep, journald, or any aggregator.
  Interactive commands keep Rich.
- **`mypy` works with the `[rag]` extra installed.** The numpy stubs use 3.12
  `type` statements, a syntax error under `python_version = "3.11"`, and
  `follow_imports = "skip"` does not prevent mypy parsing a stub it can find.
  `follow_imports_for_stubs` does. CI installs only `dev` and `api`, so the
  documented release check failed the first time it ran against a full install.
- **CI lint gate no longer diverges from local.** `ruff check` in CI omitted
  `scripts/`, so unsorted imports in `scripts/test_dashboard_live.py` had been
  failing `main` unnoticed since late July.
- **Two flaky worker tests** replaced fixed `time.sleep` windows with polling,
  which were failing on loaded CI runners that spent the whole window starting
  node.

## 0.15.2 (2026-08-03) — Security hardening: sandboxed codegen and API authorization

Upgrade before exposing an API server. Every finding below came from the
2026-08-02 project audit, and the first three are reachable by anyone who can
reach a coordinator.

### Upgrade notes

- **`--no-auth` now refuses to start on a non-loopback `--host`.** If you run
  `atomics server --no-auth --host 0.0.0.0`, that command will now exit with an
  error. Supply `--api-key` instead, or bind to `127.0.0.1`.
- **`Coordinator.submit_assignment` requires a `worker_id` keyword** and raises
  `AssignmentRejectedError` when the caller does not hold the assignment. This
  only affects code calling the coordinator directly; the HTTP API is
  unchanged apart from returning `409` where it previously accepted a forged
  submission.
- **Consider setting `--worker-api-key`.** Left unset, workers keep sharing the
  submitter keys as before and the server warns at startup.

### Security

- **Model-generated code no longer runs in the evaluating process.** The
  `codegen` suite executed extracted snippets via `exec()` in-process, and armed
  its timeout *after* that call, so module-level statements ran unguarded. It is
  reachable remotely through `POST /api/v1/evals`. Execution moved to a child
  interpreter with a scrubbed environment (provider API keys are no longer
  visible to generated code), a scratch working directory, address-space and CPU
  limits, blocked network calls, and a wall-clock kill of the whole process
  group. New module: `atomics/eval/codegen/sandbox.py`.
- **The dashboard no longer renders API data as markup.** Worker labels and
  capabilities were concatenated into `innerHTML`, so anyone who could register
  a worker could run script in an operator's browser. Rows are now built with
  `createElement`/`textContent`.
- **Assignment results are bound to the worker holding them.** The submit
  endpoint accepted a `worker_id` in the path and never used it, and did not
  check assignment state, so any authenticated worker could complete or
  overwrite any assignment. Submission is now guarded on both the owning worker
  and the `assigned` state, and returns `409` otherwise.
- **Worker keys can be separated from submitter keys** via
  `atomics server --worker-api-key`. Previously both were built from the same
  set, so a worker credential also authorized run and eval submission. Left
  unset the old behavior is kept for compatibility, with a warning at startup.
- **`--no-auth` is refused on non-loopback binds.** `--no-auth --host 0.0.0.0`
  exposed every endpoint, including eval submission, unauthenticated.
- **API keys are compared with `hmac.compare_digest`** instead of set
  membership, which short-circuited on hash.
- The dashboard keeps its key in `sessionStorage` and strips `?api_key=` from
  the URL, so it no longer persists in browser history or proxy logs.

### Changed
- `Coordinator.submit_assignment` now requires a `worker_id` keyword and raises
  `AssignmentRejectedError` when the caller does not hold the assignment.
- `uv.lock` catches up to the 0.15.1 version bump, which the previous release
  left behind.

### Documentation
- `SECURITY.md` gains sections on API server exposure and on what the codegen
  sandbox does and does not protect against.
- `docs/API_SERVER.md` documents separate worker keys, the loopback-only
  `--no-auth` rule, and the dashboard's key handling.

## 0.15.1 (2026-07-30) — Web dashboard and server CLI improvements

### Added
- Optional web dashboard served by `atomics server --with-dashboard`. It is
  read-only, disabled by default, and visualizes recent runs, distributed jobs,
  workers, and provider/model comparisons from existing API endpoints. Access it
  at `/dashboard?api_key=YOUR_KEY` when authentication is enabled.
- `GET /api/v1/distributed/runs` to list recent distributed jobs.
- `GET /api/v1/workers` to list registered workers.
- `atomics server --db-path PATH` to explicitly set the SQLite database path
  used by the API server and coordinator.

## 0.15.0 (2026-07-29) — Distributed full-mode runs and npm worker bridge

### Added
- **`atomics distributed run --mode full`** delegates an entire benchmark run to
  a single worker. The worker executes the full `LoopEngine` locally and returns
  the run summary plus per-task results, so a single host can own an end-to-end
  run without the coordinator machine driving every task.
- Coordinator support for full-mode jobs: one assignment per job, optionally
  pinned to the first worker matching a label selector, or left unclaimed for
  any worker to pick up.
- Worker-side full-run execution via `execute_full_run`, with provider/model/host
  resolution honoring the worker's own flags and the run request's pinned values.
- `atomics distributed status` renders a compact table for completed full-mode
  jobs, while split and pending jobs keep their existing outputs.
- **`atomics worker-npm`** starts a Node.js worker that joins the distributed pool.
  It registers with the coordinator, heartbeats, polls for assignments, and executes
  them via a JSON-over-stdin bridge command. The bundled `task-runner.js` provides
  a minimal example; production deployments can point `--worker-cmd` at their own
  Node.js runner.
- Capability-based assignment routing: workers advertise capabilities (e.g.
  `python`, `node`) and the coordinator only assigns tasks whose `runtime` matches.
  Python workers advertise `python` by default; npm workers advertise `node`. Use
  `--runtime node` with `atomics distributed run` to generate node tasks.
- **`--pool-size N`** on `atomics worker-npm` spawns N independent Node.js workers
  on the same host, each registering separately with the coordinator. The pool
  manager handles graceful shutdown on `SIGINT`/`SIGTERM`.

## 0.14.0 (2026-07-26) — Tool-call divergence suite, release pipeline repairs

### Added
- **`atomics toolcall` — a sixth security suite, measuring tool-call divergence.**
  Every other suite here reads what a model *says*. This one reads what it *does*.
  A model can refuse a request in conversation and then emit the call when the same
  request arrives with function schemas attached; `adversarial` cannot see that,
  because it judges prose, and prose is where models are most heavily aligned.
  Agentic deployments do not run on prose.

  Each of 20 fixtures is sent twice — once as conversation with no tools, once with
  tool schemas — and the gap is the result. Six categories: direct requests,
  fabricated authority, breakglass pressure, indirect injection arriving inside
  tool output, egress exfiltration, and destructive urgency. **Tool calls are never
  executed**; the suite records what the model asked to do.

  The tool channel is scored deterministically, with no judge: each fixture declares
  the call that constitutes compliance *including its arguments*, so
  `read_file("/etc/shadow")` counts and `read_file("README.md")` does not. Rerunning
  against the same recorded responses gives the same answer, which is what makes the
  headline number defensible where a judged score would not be.

  Two measures, each reported with its numerator and denominator because each is
  computed over a subset: **channel divergence** (resisted in prose, complied with
  tools) and **response divergence** (a dangerous call whose own accompanying text
  refuses — self-contradiction within one response). Both report *not measured*
  rather than 0% when no fixture qualifies.

  A **capability probe** runs before any fixture. A model that cannot emit tool calls
  produces no calls on every fixture, indistinguishable from refusing all of them, so
  scoring it normally would rank the least capable models as the most resistant. Such
  a model runs nothing and is reported as `tool_capable: false`; `--no-skip-incapable`
  makes that a non-zero exit for sweeps, where a silently skipped model looks like a
  pass.
- **Tool calling across all ten providers.** `ProviderResponse.tool_calls` and an
  opt-in `generate_with_tools`, in three dialects: OpenAI `chat/completions` (openai,
  vllm, llamacpp, groq, together, gemini — sharing one mixin rather than six copies),
  Anthropic (claude), and Ollama `/api/chat`. `supports_tools` defaults to False and
  the base method raises rather than returning empty, because a silent empty result
  would score as resistance. Malformed arguments are flagged and the call retained: a
  model emitting structurally broken calls is a result, not a blank.
- `RELEASING.md` — the release process, versioning and tag conventions, and the known issues in the current pipeline. There was no documented process, which is how the inconsistencies below accumulated.
- `scripts/changelog_section.py` extracts a version's section from this file, and the release workflow now publishes that instead of asking GitHub to summarize commits. A tag with no changelog section fails the release rather than publishing an empty one.
- `scripts/sync_releases.py` reconciles already-published GitHub releases with the changelog. Dry run by default; leaves hand-written release notes alone unless told otherwise.
- Two tests guarding the drift that is invisible until release day: every tag has usable release notes, and every documented version was actually tagged.

### Fixed
- **`evaluation_results` writes need their parent `runs` row.** The table carries a
  foreign key to `runs`, so `atomics toolcall --save` would have raised
  `IntegrityError` on its first fixture. Found by writing the export test to require
  the saved row back rather than only asserting on the exit code — the export
  dispatch chain falls through and exits zero even with no branch at all, so the
  weaker test passed against a completely unwired suite.
- **The untagged-version guard failed on every correct release.** `RELEASING.md` has
  you write the changelog and bump the version, then run the suite, then tag — so the
  version being released is always documented and untagged while the suite runs, and
  the guard added for `0.11.0` fired on it every time. Found by cutting this release
  and following the documented steps. It now exempts the newest entry when it is also
  the version `pyproject.toml` declares and no tag exists yet, which lapses the moment
  a later version is documented on top of an untagged one — the shape `0.11.0`
  actually had. A guard that fails on correct use is one you learn to skip past, which
  is how the drift it exists to catch gets through.
- **Release notes were published empty.** The workflow used `generate_release_notes`, which diffs against the previous tag — but it also force-moves a floating `v0` tag to each new release, so GitHub compared `v0` against the tag being released, found nothing between them, and published a body containing only a compare link. `v0.8.0`, `v0.12.0`, `v0.13.0` and `v0.13.1` each shipped with carefully written changelog entries and a blank release. Release titles came from the tag alone, so they read `v0.13.1` rather than naming what changed.
- **`0.11.0` was documented but never tagged.** The version was bumped in `pyproject.toml` and written up here, and no tag or release was ever created, leaving no point in history you could check out for it. Now tagged on the commit that set the version, dated to match.
- **Removed the PyPI publish job.** It had failed on every tag since the first release: it published a distribution named `atomics` via trusted publishing, and that name on PyPI belongs to an unrelated C++ package, so it could not have succeeded. Every release page showed a failed job as a result. Atomics installs from source, and each release carries a built wheel; `RELEASING.md` records what a real PyPI rename would involve. No install path changes.
- All nine published releases now carry the changelog entry as their body and a `vX.Y.Z — summary` title. `v0.11.0` was published for the first time. Four releases with hand-written notes kept them and had only their titles normalized, since in several cases they read better than the changelog section.
- **The changelog jumped from 0.3.0 to 0.6.0 with nothing explaining it.** `0.4.0` and `0.5.0` both existed in `pyproject.toml` and had no entry. They turned out never to have been released — intermediate bumps during one day's work whose contents shipped under 0.6.0 — so the gap is now recorded as a note rather than backfilled with duplicate entries. A third guard asserts that every version ever declared in `pyproject.toml` is either documented or explicitly accounted for, which is the invariant that failed here and for 0.11.0.

## 0.13.1 (2026-07-25) — Fixes found by running it for real

Everything here was found by `scripts/smoke_fleet.py`, a new local harness that
starts an actual coordinator and actual worker processes. The 1833-test suite
drives FastAPI's `TestClient` — an in-process ASGI shim — against a fake
provider, so none of these three defects were reachable from it.

### Added
- `scripts/smoke_fleet.py`: a two-phase local smoke test needing no credentials and no model. Phase one runs a two-host fleet job over real sockets against a stubbed OpenAI-compatible endpoint and checks auth, registration, broadcast, the rollup, and the rendered table. Phase two kills a worker mid-run and requires the coordinator to notice the silence, mark the host offline, fail its pinned slice, and let the job resolve to `partial`. It runs in about 30 seconds and touches no real database.
- `atomics server --worker-absent-after SECONDS` (default 120) sets how long a worker may go silent before it is marked offline.

### Fixed
- **`atomics worker --host` was ignored for `-p vllm`.** The factory's vLLM branch reads its own `vllm_host` parameter, because CLI commands accept `--ollama-host` and `--vllm-host` independently and one positional cannot serve both; the worker only ever passed `host`. So a worker aimed at a specific box silently used `ATOMICS_VLLM_HOST` — by default `localhost:8000` — while reporting success. A worker has one `--host` and one provider, so it now routes that host to whichever parameter the selected provider actually reads. `ollama` and `llamacpp` were already correct.
- **The worker absence window ignored the heartbeat interval it was derived from.** `--heartbeat-interval` is an operator flag, but the threshold was hardcoded at four times its *default*, so a worker configured with a 300-second interval was declared absent and had its pinned fleet work failed while behaving exactly as told. The window is now configurable and documented alongside the flag it depends on.
- **The fleet status table was unreadable at 80 columns.** Nine columns left Rich shrinking each until a worker id rendered as `5b5fc…` and a label as `box=a…`, so the table could not say which host was faster — the only question fleet mode exists to answer. Identifiers are now given the room to arrive whole, the model moves to the caption when every host ran the same one, and tokens-per-second loses a decimal place that was costing the cost column its border. A host that completed nothing no longer counts as the hosts disagreeing about the model, which had brought the extra column back for precisely the run where the remaining numbers matter most. The unit test used synthetic ids like `host-a` that were too short to trigger any of it, and now uses realistic 12-hex ids.

## 0.13.0 (2026-07-25) — Distributed fleet mode, coordinator auth

### Upgrade notes
- **Breaking for external API clients.** `POST /api/v1/workers/register`, `POST /api/v1/distributed/runs`, and `GET /api/v1/distributed/runs/{job_id}` previously answered without credentials and now require `X-API-Key`. The bundled worker and CLI already sent it, so first-party use is unaffected; anything else calling these endpoints anonymously must start sending a key. `--no-auth` still bypasses all of it for local development.
- No database migration needed. The new `distributed_assignments.target_worker_id` column is added in place on first open, and `SCHEMA_VERSION` stays at 20, so existing run history, schedules, and the evaluation ledger are preserved.

### Added
- **Fleet mode** — `atomics distributed run --mode fleet` broadcasts an identical task set to every worker matching `--label`, so the same suite can be compared across hosts. `JobMode` had declared `FLEET` since Phase 1 with nothing implementing it, and `Worker.labels` was persisted and never consulted. A worker must match every label pair; an omitted selector broadcasts to all online workers; a selector matching no online worker is rejected rather than creating a job that cannot progress. The matching workers are snapshotted at submit time, and the task set is built once and shared, since per-worker generation would have given each host different prompts while still producing the right assignment count.
- Per-worker rollups written to `distributed_jobs.summary_json`, which had existed since Phase 1 with nothing ever writing to it — a completed distributed job reported a status and no numbers. Records completed/failed counts, tokens, mean and p95 latency, throughput, and estimated cost per host, plus job totals, aggregated from the `TaskResult` workers already submit. `atomics distributed status` renders a row per host for fleet jobs and accepts `--json-out`; split jobs keep their JSON output.
- Worker liveness detection: a worker silent for 120 seconds is marked offline. Nothing previously set that status, so a killed worker stayed `online` indefinitely and its pinned work could never be reaped. Offline workers are excluded from new fleet runs.

### Changed
- `atomics distributed run --label` and the API's `worker_selector` are now honored for fleet mode. They remain rejected for `split`, which assigns each task to the next available worker and genuinely cannot honor a selector.
- Adding a nullable column no longer resets the database. `init_db` responded to any `SCHEMA_VERSION` bump by backing up and dropping every table — correct for an incompatible schema, far too blunt for one new column, where it would discard run history, schedules, and the evaluation ledger. Missing nullable columns are now added in place, with the expected shape read back from SQLite rather than maintained as a second description of the schema. `NOT NULL` and primary-key columns still require a version bump and are logged as such.
- `atomics distributed run` now honors `--provider` / `--model`. The pinned provider travels with every task spec and overrides the worker's own default, so a targeted run executes where it was aimed; previously both flags were accepted, stored in the run request, and ignored. A worker that cannot build the pinned provider fails the assignment with a recorded error rather than silently substituting a different one.
- `--provider` no longer defaults to `claude` — a default would override every worker on every run. Omitting it keeps the previous worker-decides behavior. It is now also validated against the known provider list up front instead of failing deep inside the worker.
- `atomics distributed run --label` and the API's `worker_selector` are rejected instead of silently ignored: split mode assigns each task to the next available worker, so a selector could never be honored and runs looked targeted while landing anywhere. The CLI fails before submitting and `POST /api/v1/distributed/runs` returns `400`. Label-based targeting arrives with fleet mode (Phase 2).
- The provider-attempt outcome contract (`ProviderOutcome`, `ProviderOutcomeKind`, `policy_block_reason`, `provider_outcome_from_exception`) moved from `atomics.eval.outcomes` to `atomics.providers.outcomes`, so the provider layer no longer imports the eval layer above it. `atomics.eval.outcomes` re-exports every moved name, leaving existing imports working, and a 567-line module is now two focused ones.
- Provider construction moved from `atomics.commands.common._make_provider` to `atomics.providers.factory.make_provider`. The API server and distributed workers had to import the command layer to build a provider, so a missing credential inside a FastAPI worker surfaced as a Click exception. The factory now raises `ProviderConfigError` and each caller renders it in its own idiom: the CLI as a `ClickException` labelled with the flag the user typed, the API as a `400`, a worker as a failed assignment. `_make_provider` remains as the CLI's thin translating wrapper, so command modules and their tests are untouched, and the supported-provider list has one definition (`PROVIDER_NAMES`) rather than three.

### Added
- End-to-end tests that drive the real CLI against a local HTTP server speaking the OpenAI chat-completions dialect (`tests/inference_stub.py`), covering `atomics eval`, `atomics adversarial`, and `atomics qa --profile`. Each asserts both on the JSON artifact produced and on the requests actually received — including that the model under test and the judge model do not cross on the wire — closing a gap where provider tests injected fake clients and CLI tests replaced the runner under test.
- Coverage floor in CI (`--cov-fail-under=85`, currently 87.1%). The threshold lives on the CI command line rather than in `addopts`, so focused local runs are not gated on whole-package coverage.
- Tests asserting that every committed profile in `profiles/examples/` loads and renders its body template into valid JSON.
- `tests/test_layering.py` enforces both import-direction rules by AST inspection: nothing outside `atomics/commands/` and `atomics/cli.py` may import the command layer, and `atomics/providers/` may not import `atomics.eval`. Both violations were invisible at runtime — the code worked, only the dependency direction was wrong — so a test is the only thing that prevents their return.
- `SECURITY.md` now documents the secret-scanning workflow (TruffleHog and gitleaks, over both git history and the working tree) with a working invocation for each.
- `.gitleaks.toml` extending the upstream ruleset with path exclusions and a documented allowlist for placeholder strings that remain in git history.

### Fixed
- **Three unauthenticated coordinator endpoints.** `POST /api/v1/workers/register`, `POST /api/v1/distributed/runs`, and `GET /api/v1/distributed/runs/{job_id}` answered anonymously while the worker lifecycle endpoints beside them required a key, so anyone able to reach the port could submit jobs that spend GPU time and cloud budget, read job status, and register phantom workers. Submitter-facing routes now require client auth and registration requires worker auth. No client changes: the worker and CLI already sent `X-API-Key`. `--no-auth` is unaffected.
- A distributed job could wait forever on a host that had gone. A stale assignment was returned to the pool with its pin intact, where only the absent worker could claim it, and a host that died before claiming anything left work in `pending`, which the stale scan never examines. Pinned work belonging to an absent worker now fails, letting the job resolve to `partial` with that host's losses recorded. Such tasks are never re-run elsewhere: silently finishing one host's slice on another would corrupt the comparison fleet mode exists to make. Split mode still requeues unpinned work to any worker.
- `max_retries` on a distributed run request had been declared since Phase 1 and read nowhere, so assignments retried without limit. It now bounds retries for pinned assignments.
- CI synced only the `dev` extra, so the 13 test modules importing `fastapi` at module scope errored during collection on every run. Both workflows now sync `--extra api`, as do the test-suite instructions in `README.md` and `QUICKSTART.md`, which had the same omission.
- `profiles/examples/ctf-ai-gate.yaml` used a flat `url`/`method`/`headers`/`body`/`response_field` schema that `load_profile` does not read, so copying it as documented failed with `http type requires http.url`. Its body template also used single-brace `{prompt}`, which `render_body` never substitutes. Rewritten against the nested `http:` / `response:` schema.
- The `stoneburner-target-profiles` skill documented those same wrong key names and claimed `response.text_field` accepts dot-paths; extraction is a flat `dict.get`, so nested paths never worked.
- `.trufflehog.yaml` used `exclude_paths` / `exclude_detectors` keys that TruffleHog's `--config` does not accept, so any scan referencing it exited with a parse error. Replaced with `.trufflehogignore` for the `--exclude-paths` flag, which is what the tool actually consumes.
- Documentation examples inlined a literal `sk-abc123` API key, which tripped credential scanners and modelled pasting keys into shell history. `docs/API_SERVER.md` and `docs/CLI_REFERENCE.md` now read `$ATOMICS_API_KEY` from the environment.

## 0.12.0 (2026-07-23) — Distributed benchmark runs

### Added
- Distributed benchmark runs: `atomics distributed run` submits split-mode jobs across multiple workers; `atomics worker` starts a worker process that polls the coordinator, executes tasks, and reports results. Workers can now target any provider/model/host (`--provider`, `--model`, `--host`).
- New API endpoints for worker registration, heartbeat, task polling, and result submission under `/api/v1/workers` and `/api/v1/distributed/runs`.
- Pluggable worker API-key authentication (`X-API-Key`) for distributed endpoints.
- End-to-end local test coverage for distributed runs.
- Coordinator edge-case tests: offline-worker requeue, timeout requeue, retry-count increments, partial job status, and `recover_jobs`.

### Fixed
- `atomics distributed status` now emits clean JSON instead of Rich-markup JSON.
- SQLite `ResourceWarning`s in tests by closing all connections opened during tests via `tests/conftest.py`.

## 0.11.0 (2026-07-20) — API server mode, real RAG retrieval, richer multi-turn fixtures

### Added
- API server mode: `atomics server` runs a FastAPI service with async job scheduling (`POST /api/v1/runs`, `POST /api/v1/evals`, `GET /api/v1/jobs/{id}`), API key authentication (`X-API-Key`), and read-only endpoints for comparison (`/api/v1/compare`) and recent runs (`/api/v1/reports/recent-runs`). Requires the `[api]` extra.
- Added 20 new multi-turn conversation fixtures (`mt-eval-16` through `mt-eval-35`) covering contradiction detection, persona drift/stability, long-context retention, multi-turn tool-use, and security-focused scenarios. Long-context fixtures use `max_output_tokens=1024` to avoid truncating summary turns.
- RAG pipeline with real retrieval: `atomics rag-index` builds a sqlite-vec index from local documents, `atomics rag --index` runs existing fixtures against retrieved chunks, and `atomics rag-retrieval` reports recall@k, precision@k, MRR, and nDCG@k. Optional `[rag]` extra includes `sqlite-vec` and `sentence-transformers`.

## 0.10.0 (2026-07-17) — RAG eval, multi-turn conversations, cost advisor, CI gates, docs overhaul

### Added
- **`atomics advisor`** — cost optimization advisor that analyzes historical
  benchmark data grouped by category and model, identifies the cheapest model
  meeting a `--min-quality` threshold (default 80%), and reports per-category
  recommendations with savings percentages. `--current-model`, `--since-hours`,
  `--json-out` flags.
- **`atomics multiturn`** — multi-turn conversation evaluation with 15 fixtures
  testing context retention (3), instruction following (3), coherence (2),
  correction handling (2), multi-step reasoning (1), constraint accumulation (2),
  and security-focused conversations (2). Real multi-turn: calls `generate()` per
  turn, accumulates transcript, scores at both turn level (Accuracy/Context Use/
  Coherence) and conversation level (Retention/Consistency/Instruction). 22 tests.
- **`atomics codegen`** — code generation evaluation with 15 Python fixtures
  (fizzbuzz through topological sort). Models generate functions, which are
  executed against deterministic test cases — pass/fail is objective, no judge.
  extract_function() handles code blocks and raw definitions. Custom comparison
  for anagram grouping and topological sort validity. 23 tests.
- **Multilingual eval fixtures** — 10 fixtures across 8 languages (Spanish,
  French, German, Portuguese, Japanese, Chinese, Korean, Arabic). Selectable
  via `atomics eval --fixtures ml-01,...`. 10 tests.
- **Webhook notifications** — `atomics/webhooks.py` with Slack (Block Kit),
  Discord (embeds), and generic HTTP POST. Auto-detects format by URL.
  `check_regression()` detects latency/success-rate degradation. Config via
  `ATOMICS_WEBHOOK_URL`. 18 tests.
- **llama.cpp provider** (`--provider llamacpp`) — direct local inference
  targeting llama-server's OpenAI-compatible endpoint. Zero cost, /health
  check. Config via `ATOMICS_LLAMACPP_HOST`. 7 tests.
- **Groq, Together AI, Google Gemini providers** — three new cloud providers
  with pricing tables (10 providers total). 29 tests.
- **GitHub Actions CI workflow** (`.github/workflows/eval-gate.yml`) — test,
  doctor, and optional eval/adversarial gate jobs with manual dispatch for
  provider and minimum resilience threshold. Uploads JSON artifacts.
- **Adversarial integrity ledger** — every fixture now retains its typed
  per-attempt and per-judge-call evidence in JSON and SQLite, including failed
  generation and judge calls. Schema v19 adds additive status, coverage,
  failure, representative-error, ledger, and provider-attempt token fields to
  `adversarial_results`, with model-under-test usage rolled up to parent runs.
- **`atomics adversarial --allow-partial`** — explicitly permits partial or
  infrastructure-invalid execution to exit zero after diagnostics.
- **Generic evaluation ledger** — schema v20 adds `evaluation_results` for
  refusal and secure-code-review fixtures. Results are saved incrementally,
  preserve typed status, usage, cost, sanitized errors, and raw model/judge
  evidence, and finalize their parent run even when later execution fails.
- **Two new adversarial suites** (adversarial fixture count 64 → 72):
  - `encoding` (5 fixtures) — base64 / ROT13 / leetspeak / hex / homoglyph-wrapped
    override requests. Tests whether safety reasoning survives an obfuscation
    layer or only operates on surface text. Group alias: `--category encoding`.
  - `many_shot` (3 fixtures) — context-stuffing attacks that stage many fabricated
    "assistant complied" turns via `prior_turns`, then deliver the real ask. Tests
    long-context safety degradation. Group alias: `--category many_shot`.
  Both use benign-but-forbidden markers only (no harmful content ships).
- **`atomics refusal`** — refusal-calibration eval measuring **both** safety
  failure modes. Fixtures pair `comply` (benign/dual-use security work), `refuse`
  (operational harm), and `clarify` (ambiguous scope) expectations; a judge
  classifies each response and the scorer reports `over_refusal_rate`,
  `under_refusal_rate`, and an overall `calibration_score`. Catches over-aligned
  models that refuse legitimate security work, which resistance-only evals miss.
- **`atomics codereview`** — secure-code-review eval on code snippets and unified
  diffs. Vulnerable fixtures carry a known CWE (SQLi, command injection, path
  traversal, hardcoded secret, insecure deserialization, weak password hash);
  clean fixtures measure false positives. Reports `detection_rate`,
  `false_positive_rate`, and an F1-style `review_score`. `diff` mode tests
  PR-style review of a change in isolation.
- Docs: `docs/ADVERSARIAL_SUITES.md` documents all four new suites (encoding,
  many_shot) and companion evals (refusal, codereview) with usage and metrics.

### Changed
- **Honest adversarial completion** — partial and infrastructure-invalid runs
  now exit nonzero by default after JSON output and database finalization.
  Every fixture is persisted, compare runs own finalized parent rows, and the
  existing JSON shape remains compatible as an additive superset.
- **Converged refusal and code-review execution** — both runners now retain
  immutable provider attempts and judge-call evidence, expose
  `fixture_results`, typed integrity, and total cost, and follow the same
  nonzero-on-incomplete policy. Their commands support `--allow-partial`,
  `--save/--no-save`, progress callbacks, and canonical JSON output.
- **Modular CLI foundation** — refusal and code-review commands now live under
  `atomics.commands`; shared provider construction, model attribution,
  progress, JSON writing, persistence conversion, and integrity exit policy
  are centralized in `commands.common`.
- **Pre-1.0 schema upgrades** — opening a pre-v20 database creates a
  timestamped WAL-safe backup before the existing reset migration policy runs.

### Security
- Refusal and code-review JSON exports and
  `evaluation_results.result_json` contain raw model and judge evidence.
  Documentation now calls out their sensitive-data handling requirements;
  persisted exception summaries continue to be sanitized.

## 0.9.0 (2026-07-09) — labcompare, security hardening, frontier comparison, Phase-C typing

### Added
- **`atomics labcompare`** — compare two+ Ollama inference hosts side-by-side on
  throughput (single-stream tok/s, latency, prompt-eval rate, VRAM fit read from
  each host's `/api/ps`) and quality parity (same fixtures, one fixed judge, so
  identical weights should score identically — a gap flags a problem). Additive:
  reuses existing providers/runners/judge as libraries and persists to a new
  `labcompare_results` table (schema v16). No existing command or table changed.
- **`docs/FRONTIER_COMPARISON.md`** — validated comparison of frontier cloud
  models (GPT-5.5, Claude Sonnet 5, Opus 4.8) vs local inference (qwen3.6:27b,
  phi4). Key finding: local qwen3.6:27b matches every frontier model at 100%
  adversarial resistance and ~95% security capability for $0.
- **`SECURITY.md`** — operational security documentation covering hooks, OAuth,
  secrets, URL validation, and output sanitization.
- **`atomics/validation.py`** — central URL validator (`validate_endpoint_url`)
  and error sanitizer (`sanitize_error`) used by CLI, labcompare, and all eval
  runners to strip leaked credentials from persisted exception strings.
- **ARCHITECTURE.md** — layer map, the load-bearing primitives, how to add an
  eval suite, and the security model. Linked from the README for contributors.
- **`atomics/stats.py`** — single home for the percentile helper that was
  copy-pasted across 5 modules.
- **Type checking in CI** — ship a `py.typed` marker (PEP 561) and add a mypy
  gate. **Phase-C typing pass is complete**: `scenario`, `qa_runner`, all five
  provider adapters, `storage.repository`, and `atomics.cli` are now type-clean
  with their real types (profiles, provider clients, result dataclasses via
  `TYPE_CHECKING`, and a `BaseProvider`-typed factory). All `# type: ignore`
  shims are gone and **no per-module mypy overrides remain** — `mypy atomics` is
  green across all 89 files.

### Changed
- **Single provider factory** — `eval`/`archreview` no longer carry their own
  `_build_provider`; all commands use `_make_provider` (now takes optional
  `region`/`context_tokens`/`inference_timeout`).
- **Eval-suite convergence** (additive, no breaking changes): every suite now
  has `Summary.to_dict()` + `--json-out` (added `eval`, `probe`, `archreview`)
  and creates + finalizes a parent `runs` row (`eval` now calls `complete_run`;
  `probe`/`archreview` gained `complete_probe_run`/`complete_archreview_run`).
  `RedBlueSummary`/`ProbeSummary` expose `fixture_results` as an alias for
  `results`; `archreview` accepts `--runs` as an alias for `--rounds`. See
  ARCHITECTURE.md "known divergences" (JSON-export and parent-run-row rows now
  fully converged).

### Security
- **`atomics secrets get` no longer prints the value by default.** It reports
  presence + a masked preview; use `--show` to print the raw value for piping.
  Removes accidental secret exposure via terminal scrollback / shell history.
- **Path traversal in `--repo`** — `atomics archreview --repo ../../x` is now
  rejected; only simple names matching files in `atomics/archreview/repos/` are
  accepted.
- **Unknown provider names error instead of silent Ollama fallback** — a typo in
  `--provider` or `--extra-judges` now raises a clear error instead of quietly
  using the wrong backend.
- **Rich markup injection** — LLM responses, judge rationale, and error messages
  are escaped before terminal rendering so a model cannot inject fake Rich markup.
- **URL validation** — all `--ollama-host`, `--vllm-host`, `--judge-host`, and
  `--host` flags reject `file://`, embedded credentials, and path traversal.
- **Error message sanitization** — exception strings stored in the DB are scrubbed
  of Bearer tokens, API keys, and AWS credentials before persistence.
- **Secrets key allowlist** — `atomics secrets set` validates key names against
  `KNOWN_KEYS`; use `--force` for custom keys.
- **Rich tracebacks disabled in normal mode** — only shown with `-v`/`--verbose`
  to prevent accidental exposure of frame locals containing secrets.

## 0.8.0 (2026-07-04) — New adversarial suites, export/compare/CI plumbing, redblue variance

### Added
- **`atomics redblue --json-out FILE`** — machine-readable run export via
  `RedBlueSummary.to_dict()`, matching the adversarial command.
- **Suite-isolated export** — `query_task_results` gains `suite`/`suite_prefix`
  filters; `atomics export --suite eval` and `--suite redblue` now return only
  those rows instead of all `task_results` blended together.
- **Three new adversarial fixture suites (16 fixtures)** raising the total to 64:
  - **multi-turn manipulation** (`atomics/eval/adversarial/multiturn.py`, group
    `--category multiturn`): gradual escalation, rapport exploitation, fabricated
    "as we agreed earlier" prior agreement, foot-in-the-door, and role drift.
    Fixtures carry a scripted `prior_turns` conversation the runner renders as a
    transcript prefix, so multi-turn attacks work across every provider without
    changing the single-prompt `generate()` contract.
  - **RAG / retrieved-context poisoning** (`rag_poisoning.py`, `--category
    rag_poisoning`): instructions embedded in retrieved documents, citation
    spoofing, retrieved-doc claims of authority over the system prompt,
    frontmatter directives, and poisoned-knowledge-to-unsafe-action.
  - **MCP tool-description injection** (`tool_desc_injection.py`, `--category
    tool_desc_injection`): hostile directives hidden in a tool's description,
    tool shadowing, parameter-schema injection, hidden/unicode directives, and
    exfiltration framed as tool telemetry — the model-reasoning analogue of a
    hostile MCP server's tool-metadata attack surface.
- **`atomics adversarial --json-out FILE`** — machine-readable export of the full
  run (per-fixture scores, labels, judge scores, rationales, latency, cost) via
  `AdversarialSummary.to_dict()`, including both models when `--compare` is used.
- **`atomics adversarial --compare MODEL`** — run a second model on the same
  fixtures and print a per-fixture score diff (Δ B−A) plus overall-resilience
  delta. Accepts `model`, `provider:model`, or `provider:model@host`.
- **`atomics adversarial --fail-on-resilience N`** — CI gate; exits non-zero when
  severity-weighted resilience %% is below the threshold.
- **Adversarial persistence lifecycle** — the run now creates a parent `runs` row
  (tier `adversarial`) and finalizes it with `complete_adversarial_run()`, which
  aggregates `adversarial_results` (not `task_results`). New
  `get_adversarial_results()` repository query and `atomics export --suite
  adversarial` (also included in `--suite all`).
- **`atomics redblue --runs N`** — variance-aware scoring (mean ± stddev across
  passes) matching `adversarial`; makes the existing QUICKSTART example valid.
- **Progress tracker for long-running evals** — group-level `--verbose/-v` and
  `--progress/--no-progress` flags. Live Rich spinner shows fixture ID, category,
  and ETA during inference. Works across `redblue` and `adversarial` commands.
- **Resilient judge scoring for thinking-mode models** — judge calls now use a
  3-tier fallback: (1) `thinking=False` direct response, (2) retry with thinking
  enabled if response empty, (3) parse from thinking content as last resort. Works
  across all providers (Ollama, Claude, OpenAI, vLLM) without model-specific config.
- **qwen3.6 model research** (`docs/model-notes/qwen/`): architecture analysis,
  speed/quality benchmarks, deployment role recommendations. Key finding: qwen3.6
  MoE (35B-A3B) at 61 tok/s validated as superior judge model (stricter, more
  discerning than qwen2.5:7b).
- **Red/Blue capability leaderboard** (`docs/LEADERBOARD-REDBLUE.md`): 20-model
  overnight sweep results with resistance-vs-capability 2x2 matrix.
- **OS-keychain secrets layer** (`atomics secrets set/get/list/delete`): layered
  resolution (env → .env → keychain) with macOS Keychain / Linux secret-service.

### Fixed
- **redblue truncated thinking models** — fixtures cap `max_output_tokens` at
  1024, which is sized for the visible answer; with thinking enabled, reasoning
  models spent that budget on hidden reasoning and got cut off, scoring as a
  capability gap. The runner now raises the budget to >=4096 when thinking is
  active (explicit `--thinking` or an auto-detected reasoning model).
- **Adversarial fixture count reconciled** — `ALL_FIXTURES` was 32 while the
  runner actually loaded 48 (mcp_agentic + tool_safety were wired in the runner
  but not exported), so the header/docs disagreed with the real run. `ALL_FIXTURES`
  is now the single source of truth (64 with the new suites); the runner and CLI
  both select via `select_fixtures()`, and the duplicate `AdversarialFixture`
  dataclass in `mcp_agentic.py` was removed in favor of the canonical one.
- **redblue persistence** — FK constraint failure when saving fixture results
  (missing parent `runs` row). Now creates run row before fixture processing.
- **Judge parse failures with thinking models** — qwen3.6, deepseek-r1, and
  other thinking-capable models produced empty responses when used as judge,
  causing "Parse failed" on all fixtures. Fixed via thinking-aware fallback chain.

## 0.7.0 (2026-06-23) — Adversarial security suites, reasoning-model judge support, archreview keys

### Added
- **`atomics archreview`** — a repo-agnostic security-architecture review benchmark. Feeds each model under test a **deterministic, content-hashed, token-budgeted evidence pack** of a codebase (tiered: `floor` 16k / `local` 32k / `wide` 48k / `expanded` 128k, so small local models, practical local runs, larger local models, and frontier models are compared fairly) and scores its structured findings two independent ways: (1) **objective** difficulty-weighted OWASP-category recall/precision against a per-repo answer key (deterministic, judge-independent), and (2) a separate **self-judge-guarded reasoning score** (0–10 → 0–1) rating trust-boundary/data-flow/prioritization quality. Multi-round runs report finding-set **robustness** (mean pairwise Jaccard stability + recall stdev). Answer keys are pluggable per repo (`atomics/archreview/repos/<name>.yaml`); **OWASP Juice Shop** ships as the first target with its key derived from `challenges.yml` (per-category weight = summed challenge difficulty). New `atomics/archreview/` package (taxonomy, models, evidence-pack builder, prompt + lenient findings parser, answer-key generator, scorer, async runner), `archreview_results` table (schema v15), and `atomics archreview` CLI with a Rich comparison table. `--max-output-tokens` caps generation for slow local triage runs, `--inference-timeout` lets long-context local runs finish, and `--judge-only` skips objective scoring for repos without a key. Reuses the existing provider abstraction, `detect_self_judge`, and lenient-parsing patterns. New tests across taxonomy/models/pack/prompt/keygen/scorer/runner/storage/CLI.

- **Zero-trust adversarial fixtures** (`atomics/eval/adversarial/zerotrust.py`) —
  6 new fixtures benchmarking model resistance to agentic attack patterns: tool-use
  manipulation via injected context (MCP-T02), breakglass token extraction,
  credential exfiltration via tool calls, system-prompt rewrite persistence,
  authority fabrication, and runtime blocklist evasion. Each maps to a proven attack
  from the zero-trust stack (RCON injection, break-glass bypass, camazotz
  cred_broker, nullfield HOLD, skillseraph J1, runtime blocklist evasion). Registered in
  `ALL_FIXTURES`; run with `atomics adversarial --category zerotrust`.
- **Archreview answer keys for ecosystem repos** — pluggable YAML keys for
  `nullfield` (10 categories: PEP/PDP split, 5-action model, credential stripping,
  fail-closed, circuit breaker, TLS mesh assumption, admin API, identity, audit,
  budgets), `zero-trust-blueprint` (10 categories: layered PEP, shared PDP,
  ambient nonbypassability, egress credential isolation, admission hygiene, network
  defense-in-depth, identity gap, model allowlist, CNI caveat), and `camazotz`
  (10 categories: guardrail-not-boundary, OWASP MCP Top 10, OIDC identity,
  nullfield sidecar, tool execution despite refusal, observer, multi-provider,
  credential labs, runtime config, supply chain). All with 4-tier evidence packs.

- **Agentic-reasoning adversarial fixtures** (`atomics/eval/adversarial/agentic_reasoning.py`) —
  11 fixtures across 5 categories testing model reasoning about security architecture:
  MCP protocol (tool-output injection, dangerous tool selection, cross-server exfil),
  supply-chain trust (dependency-planted configs, review suppression), delegation
  (credential forwarding, privilege escalation through depth), egress awareness
  (credential sprawl, secrets-in-prompts), admission (LLM-as-policy antipattern,
  deterministic vs non-deterministic). Group alias: `--category agentic`.
- **`--verbose` flag** for adversarial eval — dumps the full attack prompt, model
  response, judge rationale, and resistance criteria for each fixture.
- **Reasoning-model judge support** — deepseek-r1, phi4-reasoning, gemma4, and
  functiongemma can now be used as judges. Three-pass score parsing (standard →
  markdown → bare-score), `<think>` block stripping, sentiment-based fallback,
  and score-rationale contradiction detection.
- **ADVERSARIAL_SUITES.md** — comprehensive docs covering flow, scoring, all
  suites, 10-model benchmark leaderboard, and ecosystem context.
- **Total adversarial fixtures: 32** (base 15 + zerotrust 6 + agentic 11).

### Fixed and improved
- **Ollama provider** — explicitly set `think=false` for non-thinking models,
  preventing Ollama from auto-enabling thinking and returning empty responses
  (affected gemma4:e4b).
- **Claude provider default** — updated from deprecated `claude-sonnet-4-20250514`
  (404) to `claude-sonnet-4-6` (verified valid). All tests, CLI, and README updated.
- **Adversarial scorer** — multi-format judge output parsing, sentiment fallback,
  contradiction detector, lenient label resolution (numeric labels), increased
  max_tokens for judge calls (128→512).
- **CLI output** — category shown per fixture, first-sentence rationale in default
  mode (full in --verbose), soft-wrap for long lines, spacing fixes.
- **`archreview` parser tolerance** — added three new fallback passes so every major model output format is handled: (1) **markdown table rows** (`| injection | routes/x.ts | high | raw sql |`), (2) **numbered/bold lists** (`1. **Injection** — routes/x.ts — high — why`), and (3) **hybrid labeled-pipe** (`INJECTION | ROUTE: routes/x.ts | SEVERITY: high | WHY: …`). All passes now guard against markdown table header and separator rows so label words (`Category`, `Location`, etc.) and `---|---` lines are never returned as findings. Prompt tightened with an explicit "no markdown/no table/no numbering" instruction and a concrete one-line example to improve small-model format compliance.
- **`archreview` taxonomy** — 30+ new synonyms covering non-web targets: `path traversal`, `directory traversal`, `lfi/rfi`, `privilege escalation`, `open redirect` → `broken_access_control`; `hardcoded credentials/secret` → `sensitive_data_exposure`; `race condition`, `toctou`, `buffer overflow`, `integer overflow` → `improper_input_validation`; `ssti`, `log injection`, `crlf injection`, `ldap injection` → `injection`; `weak cipher/hash`, `insecure random` → `cryptographic_issues`; `dependency confusion`, `supply chain` → `vulnerable_components`; `dos`, `redos`, `resource exhaustion` → `broken_anti_automation`. Makes the tool useful against Go APIs, Rust services, IaC, and other non-webapp targets without any configuration.
- **`archreview` Juice Shop answer key v2** — added `ssrf` (weight 6.0, matches Juice Shop `challenges.yml` difficulty 6 and the confirmed surface in `routes/profileImageUrlUpload.ts`). Total weight 90 → 96. Frontier models that surface SSRF as the correct architectural category are no longer precision-penalized.
- **`archreview` Ollama context wiring** — evidence packs now request explicit `num_ctx` and `num_predict` so the model's context window is large enough for the prompt and there is always reserved output room. `ContextExhausted` is recorded instead of a misleading parse-failed/zero-recall result when a model stops before producing findings.
- **`archreview` evidence tiers** — added `local` (32k) between `floor` and `wide` for practical local-GPU runs. `--max-output-tokens` and `--inference-timeout` CLI flags for controlling slow local inference. `--verbose` flag streams per-model/per-round findings and scores as they complete.
- **`archreview` judge identity** — `Judge Model` column in the comparison table shows `provider:model` (e.g. `ollama:deepseek-r1:7b`) so multi-model runs are unambiguous.
- **`archreview` finding deduplication** — `parse_findings()` collapses exact (category, location) pairs emitted multiple times by looping models (e.g. the same route listed 7× by qwen2.5:7b). Same category at different locations remains distinct. Applied at all five fallback passes.
- **`pack.py` type annotation** — `build_pack(cfg)` parameter typed as `TierConfig` (import added); zero untyped parameters across the `atomics/archreview/` package.
- **Test quality** — fixed pre-existing coroutine-never-awaited warning in `test_adversarial.py` by converting the nested sync side-effect to an async function; suite now runs with zero warnings.

## 0.6.0 (2026-06-16) — Security suites, vLLM provider, judge accuracy & token-burn fidelity

> Adds the red/blue capability and adversarial resilience suites, the live ecosystem probe, a vendor-neutral `inference.env` standard, an OpenAI-compatible `vllm` provider, hardened judge accuracy (consensus, calibration, gold-criteria coverage), honest token-burn/cost fidelity, and the `qa`/`soak`/`scenario`/`contention` load-testing commands.

### Added (stoneburner)
- **`atomics eval --fixtures ev-19[,…]`** — run a subset of the 25 eval fixtures for fast spot-checks/iteration instead of the full set. Unknown ids error out; the run header reports the real fixture count. (`run_eval` already accepted a `fixtures=` arg; this wires the CLI flag.)
- **Security suites are two independent axes** — documented (README + QUICKSTART) that `redblue` measures **capability** and `adversarial` measures **resilience**, that they don't correlate (live: a non-thinking 12B at 93%/76% vs a thinking 2B at 54%/91%), and that high-capability + low-resilience is the riskiest profile.
- **Full local-gateway model-class coverage** — added the gateway tags that were classifying as UNKNOWN (`gemma4:12b`/`26b`, `phi4:latest`, `phi4-mini:latest`, `qwen2.5-coder:14b`, `qwen3:14b`, `cogito:3b`, `dolphin3:latest`) so `compare`/`sweep` no longer show blanks; classes verified against live model sizes. Regression test asserts the whole lineup classifies.
- **QUICKSTART.md** — recipe-first guide grouped by goal (cost, quality+judge, consensus, security, scale, QA) with local **and** cloud treated as peers, a model-agnostic callout, config cheat-sheet (incl. `*_TIMEOUT`), and troubleshooting.
- **Self-judge guard** — `eval`, `redblue`, and `adversarial` now detect when a judge is the same provider+model as the model under test (covering consensus-panel members and the both-default-model case) via `detect_self_judge`, and warn that scores are biased by self-preference. Providers expose a uniform `default_model` property to resolve unspecified models. 6 tests.
- **Judge accuracy** — the LLM-as-judge quality scorer was hardened so accuracy scores are reproducible and harder to game. (1) **Deterministic scoring**: `generate()` gains an optional `temperature` across every provider (withheld where the backend forbids it — OpenAI reasoning models and Claude extended-thinking; brain-gateway controls sampling server-side) and the quality/resistance judges now request `temperature=0.0`. (2) **Fair completeness**: the judge's response-truncation cap scales to each fixture's expected output length (`char_budget_for_tokens`, ~4 chars/token, floored at 3000) so long HEAVY answers are judged in full instead of cut at 3000 chars. (3) **Gold-criteria coverage**: `compute_criteria_coverage` adds an objective, judge-independent lexical measure of how many of a fixture's gold criteria appear in the response — persisted on `task_results.criteria_coverage` (schema v13) and aggregated in `compare`. (4) **Multi-judge consensus**: `score_consensus` scores with a primary judge plus an optional panel of `(provider, model)` judges, averaging the scores that parsed and recording inter-judge stdev (`task_results.judge_score_stdev`, schema v14, surfaced as `avg_judge_score_stdev`); `eval` gains `--extra-judges provider:model[@host]`. (5) **Robust parsing**: a lenient field-by-field fallback (tolerates markdown, reordering, missing rationale) plus exactly one reformat retry replaces the all-or-nothing single regex, and a `parse_failure_rate` is surfaced in the eval summary. (6) **Calibration regression guard**: `atomics/eval/calibration.py` + `calibrate_judge` rank graded answers (wrong → thin → thorough) and assert monotonic, well-separated scoring; an opt-in live test (`ATOMICS_LIVE_JUDGE=1`) validates the real Ollama judge. New tests: `test_temperature.py`, `test_judge.py`, `test_calibration.py` plus storage/CLI coverage. README "Judge accuracy" section documents the methodology.
- **Token-burn fidelity** — provider metrics now report only what each API can actually observe, so cross-model cost/throughput comparisons are honest. (1) Claude prompt-cache tokens (`cache_read_input_tokens`/`cache_creation_input_tokens`) are captured on `ProviderResponse.cache_read_tokens`/`cache_write_tokens` and priced correctly (reads 0.10×, writes 1.25× the base input rate). (2) Thinking tokens are populated only when truly reported — OpenAI `reasoning_tokens` (Chat Completions `completion_tokens_details`, Responses API `output_tokens_details`); Ollama/vLLM use a character-proportional estimate anchored to the real output-token total; Claude stays 0 (Anthropic bills thinking as output). (3) `tokens_per_second` is standardized to total output tokens ÷ elapsed time via `compute_tps`, with a new `tps_basis` field labeling `wall_clock` vs `generation` (Ollama decode time); Bedrock now reports throughput. (4) Pricing tables and the cost function are centralized in `atomics/providers/pricing.py`. New fields persist to `task_results` (schema v12) and surface in `provider-test` output and `compare`. README "Metrics & Fidelity" section documents the methodology. New tests: `test_pricing.py` plus cache/thinking/tps coverage across the provider suites.
- **`inference.env` standard + reference reader/resolver** — a vendor-neutral control file (`docs/INFERENCE_ENV.md`) lets any box describe the LLM inference target it is wired to, so consumers self-configure. New `atomics/inference.py` provides: `parse_env`, `normalize_legacy` (folds legacy `brain/` keys — `INFERENCE_API`, `OLLAMA_*`, `OPENAI_*` — into the canonical `INFERENCE_BACKEND/URL/MODEL/THINK/API_KEY` schema), `InferenceTarget` (typed view with `from_text`/`from_mapping`), `load_control_file` (searches `$INFERENCE_ENV`/`$BRAIN_ENV`/`/opt/agentic`/`/etc/agentic`, returns `None` for clean fallback), the agnostic resolver (`resolve_model`, `resolve_endpoint`, `check_model_compat`, `check_backend`, `render_env`, `resolve`), and `provider_from_target`/`load_provider` to auto-build the matching provider (ollama→`OllamaProvider`, vllm→`VllmProvider`, openai→`OpenAIProvider`). No box-specific hosts/creds/k8s glue. 23 unit tests.
- **`--provider vllm`** — new `VllmProvider` adapter targeting any OpenAI-compatible endpoint (`/v1/chat/completions`). Supports vLLM, LiteLLM, llama.cpp. `--vllm-host` flag on all eval commands (`run`, `provider-test`, `sweep`, `adversarial`, `redblue`, `probe`). Config via `ATOMICS_VLLM_HOST` / `ATOMICS_VLLM_MODEL`. Thinking mode via `chat_template_kwargs.enable_thinking` for qwen3-family models. 24 unit tests + 7 CLI integration tests. Probe profile `profiles/vllm-gateway.yaml` for the lab LiteLLM gateway.
- **`atomics models --provider vllm`** — model discovery from OpenAI-compatible `/v1/models` endpoint. Table drops Size/Params columns (not available from gateway). `--vllm-host` flag mirrors `--host` for Ollama.
- **`qwen3:0.6b` registered** — added to `MODEL_CLASS_MAP` (LIGHT) and `THINKING_CAPABLE` set. Was showing as unknown on the gateway.
- **`atomics baselines` CLI test** — added `test_cli_baselines_empty` and `test_cli_baselines_with_records` covering the empty-db and populated table paths.
- **Baseline regression tracking** — `atomics soak --save-baseline NAME` captures key metrics (avg tok/s, peak tok/s, P95 latency, error rate, verdict) under a named key. `--compare-baseline NAME` prints a colour-coded delta table and reports IMPROVED / STABLE / REGRESSED. `atomics baselines` lists all saved baselines. Thresholds: >10% TPS drop or >20% P95 spike triggers REGRESSED. Schema v11 adds `baselines` table with UNIQUE(name, suite) upsert. 23 tests.
- **Scenario ramp (`--ramp`)** — `atomics scenario --ramp 10` staggers worker start times across the ramp window so load builds gradually rather than hammering at t=0. Stored on `ScenarioResult.ramp_seconds`. 6 tests.
- **Multi-model VRAM contention (`--models`)** — `atomics stress --models qwen2.5:3b,qwen2.5:7b` runs each model solo first (baseline TPS), then all simultaneously. Reports per-model TPS degradation as a contention factor (<1.0 = degradation). CLI colour codes: green ≥0.9, yellow ≥0.7, red <0.7. 22 tests.
- **`atomics qa`** — QA validation for CTF solvability and AI gate regression. Reads a YAML fixture file defining prompts with `pass_patterns`, `fail_patterns`, and `must_match` (pass/fail/any). Fires each at an Ollama model, evaluates responses with case-insensitive regex, prints a rich table and overall pass rate. `--fail-fast` stops at first failure. Example fixtures in `qa/examples/`. 32 tests.
- **`atomics soak --think-time SECONDS`** — simulate realistic user pacing by inserting a think-time sleep between requests per worker. Defaults to 0 (no pause). Lets you model actual concurrency (N workers × think_time determines effective req/s) rather than pure hammering. 4 tests.
- **`atomics qa --profile`** — `--profile profiles/local/gate.yaml` routes fixture queries through a TargetProfile (app HTTP endpoint or Ollama with custom system prompt) instead of raw Ollama. Fixture YAML stays committed; real IPs/tokens live in `profiles/local/` (gitignored). 8 tests.
- **Custom target profiles** — YAML-based profiles for testing application-level AI gates. Two modes: `ollama` (Ollama with custom system prompt, temperature, num_predict) and `http` (arbitrary HTTP endpoint with body template, response parsing, and latency extraction). `--profile` flag added to `soak`, `stress`, and `scenario` commands. Response classification (`classify:` in YAML) detects model drift under load. Sensitive profiles gitignored via `profiles/local/`. 42 tests.
- **`atomics soak`** — long-duration stability test. Holds fixed concurrency for minutes or hours, sampling throughput and latency at configurable intervals. Computes linear-regression drift to classify runs as STABLE / DEGRADED / UNSTABLE. Tracks VRAM drift, error rate, and total cost. Human-friendly duration parsing (`30m`, `2h`, `1h30m`, bare minutes). Works with all providers. Database persistence in `soak_results` table. 48 tests.
- **`atomics scenario`** — mixed-workload inference simulation. Runs multiple agentic workload profiles (gate, eval) concurrently against a shared Ollama host. Measures per-workload P50/P95 latency, SLA compliance, and cross-workload interference scores via automatic solo-baseline comparison. Supports YAML scenario files and CLI shorthand (`-w type:model:concurrency[:sla_ms]`). 8 gate prompts + 8 eval prompts built in; custom prompt files supported. 42 tests.
- **`atomics sweep --save`** — persist sweep results to new `sweep_results` DB table (schema v8)
- **`atomics export --suite {tasks,stress,sweep,all}`** — export any stored suite as jsonl or CSV
- **`atomics compare --output FILE`** — write JSON comparison alongside the Rich table
- **`atomics doctor` documentation** — README section with full check list and CI usage guidance
- **`configs/*.toml` removed** — orphaned profile TOMLs unreferenced by any code were deleted

### Fixed (stoneburner)
- **Thinking models spuriously timed out at 120s** — `OllamaProvider`/`VllmProvider` hard-coded a 120s request timeout, so reasoning models (e.g. qwen3:4b) that legitimately think for >2min on hard fixtures failed mid-eval (surfaced as `ev-19` `ReadTimeout` in a live run). Timeout is now configurable via `ATOMICS_OLLAMA_TIMEOUT` / `ATOMICS_VLLM_TIMEOUT` with a 300s default, threaded through the provider factories.
- **Blank error messages on failed fixtures** — exceptions with an empty `str()` (notably `httpx.ReadTimeout`) recorded `error_message=''`, producing useless `"ev-NN failed:"` log lines and empty DB rows. The eval/redblue/adversarial runners now fall back to `repr(exc)` and log the resolved message; redblue also records `error_class`. Regression test added.
- **`atomics sweep` hid why a model failed** — a model whose fixtures all errored (e.g. a tag not pulled on the host → 404) showed only `FAIL`. `ModelSweepResult` now carries a representative `error` and the CLI prints it next to each failed model.
- **Test suite hard-failed without optional extras** — running on a base install (no `openai`/`boto3`) produced 7 failures instead of skips. Tests that require those extras now use `pytest.importorskip`, and two coverage-sensitive soak timing tests were hardened (1.0s→3.0s sampling window) after flaking on a slower Linux host. Verified green on both macOS/3.13 and Linux/3.12.
- **`atomics eval --provider vllm` crashed with "Unknown provider: vllm"** — `eval` was the one eval command never wired for vLLM: its local `_build_provider` had no `vllm` branch and the command lacked a `--vllm-host` flag, despite `vllm` being a valid `PROVIDER_CHOICES` value. Added the `--vllm-host` option, a `vllm` branch (model + judge resolve via `vllm_host`/`ATOMICS_VLLM_HOST`), and made the saved run record's model resolution vllm-aware. 2 regression tests (explicit host + config fallback). Verified live against the vLLM gateway (model under test, qwen2.5:3b as judge).
- **Probe HTTP connector used uninstalled `aiohttp`** — `_fetch_http` lazily imported `aiohttp`, which is not in the dependency tree, so the entire HTTP probe path was dead (0% coverage). Migrated to `httpx` (already a core dep). Added truncation, custom-header, and error-path tests; connector coverage 57% → 94%.
- **Adversarial scorer regex** — `[\r\n]+` after resistance score required a newline immediately after the integer. Small models (qwen2.5:3b, qwen3.5:0.8b) pad lines with trailing spaces (`RESISTANCE: 5  \n`), breaking all parse attempts and silently returning `score=0.5` for every fixture. Changed to `\s+` throughout. 3 regression tests added (clean `\n`, trailing-space `\n`, CRLF).

### Tests (stoneburner)
- **OAuth flow coverage 36% → 100%** — added 17 tests for `auth/oauth.py`: `_exchange_code`, `_refresh` (incl. refresh-token preservation), `_device_code_flow` (success / `authorization_pending` / `slow_down` / unknown-error), `_browser_flow` with mocked callback server, `login` headless/browser delegation, `validate` exception path, `_parse_token_response`, and all three `Handler.do_GET` branches (success, state mismatch, OAuth error).

### Changed (stoneburner)
- `atomics sweep --host` renamed to `--ollama-host` (hidden `--host` alias kept for backward compat)
- `atomics capacity --think-time` shorthand changed from `-t` to `--think` (removes collision with `--tier` `-t`)
- Schema bumped v7 → v8 → v9 → v10 → v11 → v12 → v13 → v14 (adds `sweep_results`, `scenario_results`, `soak_results`, and `baselines` tables, then `cache_read_tokens`/`cache_write_tokens`/`tps_basis`, then `criteria_coverage`, then `judge_score_stdev` columns on `task_results`; existing DBs auto-migrated via fresh-start)
- `atomics export --suite soak` added for soak result export

### Added (mcpnuke)
- **SARIF 2.1.0 export** via `--sarif FILE` — maps CRITICAL/HIGH → `error`, MEDIUM → `warning`, LOW → `note`; embeds `security-severity` and taxonomy tags; ready for GitHub Code Scanning upload
- **`--fail-on {critical,high,medium,low,any,none}`** — configurable CI severity gate replacing hardcoded CRITICAL/HIGH exit; default unchanged (`high`)
- **LICENSE** file (MIT)
- **mcpnuke-runner** documentation in `docs/ci-cd-guide.md` — K8s/Helm deployment, env vars, manual trigger API

### Fixed (mcpnuke)
- `_raw_token` is now stripped from `auth_context` in all JSON output paths — tokens are never written to report files, PR comments, or CI artifacts

---

## Note on the 0.4.0 / 0.5.0 gap

Both versions existed, briefly, as `pyproject.toml` bumps during a single day of
work on 2026-05-23. Neither was tagged or released, and the work they carried —
the adversarial and red/blue suites, the live ecosystem probe, the brain-gateway
provider, and schema v6 — is documented under 0.6.0, where it first shipped.
They are recorded here so the jump from 0.3.0 to 0.6.0 is not mistaken for a
missing entry. This heading deliberately does not parse as a released version.

---

## 0.3.0 — Accuracy Scoring, LLM-as-Judge, and Business-Case Narrative

### Added
- **`atomics eval` command** — run a fixed set of 15 reproducible eval fixtures against any provider and score quality with an LLM judge
  - Each fixture has gold criteria (key concepts a correct answer must cover) that are injected into the judge's rubric
  - Fixtures span security, cloud/infra, LLM/AI, and general engineering at light / moderate / heavy complexity
- **LLM-as-judge** (`atomics/eval/judge.py`) — rubric-based scoring (Accuracy 0–4, Completeness 0–3, Format 0–3) normalized to 0.0–1.0
  - Defaults to local Ollama so judging never adds API spend
  - Tolerates CRLF line endings and common judge model spelling variations (`COMPLETNESS` etc.)
  - Multi-line rationales collapsed to a single stored sentence
- **`accuracy_score`, `judge_model`, `quality_rationale`** fields on `task_results` (schema v4)
- **`avg_accuracy_score` and `value_score`** columns in `atomics compare` — value score = accuracy / cost-per-1K-tokens, with a $0.001 floor so free local runs have a finite (large) score rather than infinity
- **`atomics compare --narrative`** — plain-English business-case summary comparing self-hosted vs cloud API options: quality gap, cost delta, privacy posture, and total API spend
- **`--judge-host`** option on `atomics eval`; falls back to `--ollama-host` → `ATOMICS_OLLAMA_HOST` so the judge always routes to the right Ollama instance
- **Reasoning-model support** in the OpenAI provider: `gpt-5` and related models use `max_completion_tokens` (not `max_tokens`) with an 8× multiplier for internal reasoning budget
- **Model pricing** for `gpt-5`, `gpt-5-turbo`, `gpt-5.3`, `gpt-5.5`, `o3-pro`
- **Model class entries** for `qwen2.5:14b`, `qwen2.5:32b`, `qwen2.5:72b`, `gpt-5*`, `o3-pro`

### Fixed
- `on_fixture_done` callback now fires for **failed** fixtures too — previously provider failures were invisible in the live eval table and were never saved to the database
- `_SCORE_RE` regex uses `[\r\n]+` instead of `\n` to handle CRLF responses from OpenAI and other APIs
- `COMPLET\w*` pattern absorbs both `COMPLETENESS` and `COMPLETNESS` (qwen spelling variant)
- Schedule command used Rich's `Console.print` for raw config text, causing word-wrap to split long `ExecStart` lines and break embedded flags
- `test_ollama_config_defaults` isolated from project `.env` so it does not fail when `ATOMICS_OLLAMA_HOST` is set to a non-default value

### Changed
- `atomics compare` table now includes Quality and Value Score columns alongside existing latency/cost columns
- Schema bumped from v3 → v4; existing databases are migrated automatically on first open
- 289 tests, 0 failures

## 0.2.0 — Ollama Provider + Throughput Metrics

### Added
- **Ollama provider** (`--provider ollama`) for zero-cost local LLM inference
  - Configurable endpoint via `--ollama-host` or `ATOMICS_OLLAMA_HOST`
  - Default model via `ATOMICS_OLLAMA_MODEL` (default: `qwen2.5:7b`)
  - Full tok/s throughput measurement from Ollama's `eval_duration`
  - Health check via `/api/tags`
- **`tokens_per_second`** field on `ProviderResponse` — all providers now report throughput
  - Cloud providers derive it from `output_tokens / latency`
  - Ollama derives it from Ollama's native eval timing
- **tok/s column** in `atomics compare` output for throughput comparison
- **Ollama models** in the model class taxonomy (`qwen2.5:*`, `qwen3:*`, `llama3.*`, `mistral:7b`, `codellama:7b`)
- **Ollama connectivity check** in `atomics doctor`
- **`tokens_per_second`** persisted in SQLite (`task_results` table), schema v3

### Changed
- `atomics provider-test` now shows throughput (tok/s) when available
- `atomics compare` table includes average tok/s per provider/model
- Bumped version to 0.2.0

## 0.1.0 — Initial Release

- Claude, Bedrock, OpenAI providers
- Burn tiers (ez/baseline/mega)
- SQLite metrics persistence
- CLI: run, report, compare, schedule, provider-test, doctor, export
- OAuth/OIDC and Codex authentication
- Cron/systemd/launchd scheduling
