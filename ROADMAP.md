# Roadmap

Where Stoneburner / Atomics is going next. Shipped work lives in
[CHANGELOG.md](CHANGELOG.md); this file tracks upcoming releases, empirical
baselines that govern evaluation design, and standing architectural guardrails.

stoneburner and [mcpnuke](https://github.com/babywyrm/mcpnuke) meet at the
agent: stoneburner grades the model, mcpnuke scans the MCP server. An
endpoint-scanning idea belongs in mcpnuke, not here.

Current release is **0.32.0** — native chat turns, gateway honesty, and
security hardening. Git history was rewritten once on 2026-10-21 to remove
private lab hosts; every tag was re-pointed for that and must never be
re-pointed again. Do not mix a feature into a tag commit. `v0` is the floating
major tag moved by the publish workflow.

## 0.33.0 — Spend persistence, outbound allowlists, and strict typing I

- [x] Per-caller in-memory spend ceiling (`--max-caller-spend-usd`), `0o600`
      permissions on SQLite DBs / `.bak` snapshots / `--json-out`, hardened
      `codegen` sandbox (`_socket` + `socketpair` blocked, scratch `HOME`/`TMP`,
      64 KB repr cap), repository-boundary `sanitize_error()`, sanitized judge
      and worker exception logs, and `[tool.mypy]` `check_untyped_defs` /
      `disallow_incomplete_defs` / `no_implicit_optional` /
      `warn_redundant_casts` / `warn_unused_ignores`.
- [x] Persist per-caller cumulative spend in SQLite so `--max-caller-spend-usd`
      survives `atomics server` restarts and finished-job eviction.
- [x] Optional outbound host allowlists (`--allowed-hosts`) on `atomics server`
      so authenticated callers can only route inference and judge traffic to
      operator-approved hosts.
- [x] Live `brain-gateway` generate on record (`2026-11-20`, `camazotz` 0.2.0
      over `ollama` `granite4.2:3b`, judge `gemma4:26b`, `--runs 3`, `refusal`
      12/12 `complete`), plus fail-closed rejection of HTTP-200 gateway
      stub/error sentinels (`[ollama-unavailable]`, `[cloud-stub]`, etc.).
- [x] Complete `mypy --strict` (`disallow_untyped_defs`,
      `disallow_any_generics`, `warn_return_any`) across `atomics/storage/`,
      `atomics/providers/`, and `atomics/distributed/`.

## 0.34.0 — Judge calibration identity, distributed evals, and CLI debloating

- [x] Key `judge_calibrations` by `(provider, model, model_digest)` instead of
      bare model name so quantized or fine-tuned weights sharing a tag cannot
      inherit a stale MAE or calibration verdict.
- [x] Blind-grade and commit a payload-free red calibration set so
      `atomics judge-calibrate` covers both blue and red rubrics.
- [x] Wire `eval_request` execution on `POST /api/v1/distributed/runs` (`full`
      mode) alongside `run_request`, rolling up suite integrity across workers.
- [x] Consolidate shared judge invocation, retry, and error-sanitization logic
      across `eval/judge.py`, `eval/rag/judge.py`, and
      `eval/multiturn/judge.py`.
- [x] Extract shared Click provider/judge option decorators in
      `atomics/commands/common.py` and retire unused legacy re-exports in
      `atomics/cli.py` without breaking CLI entry points.
- [x] Complete `mypy --strict` across `atomics/eval/`, `atomics/benchmark/`,
      `atomics/load/`, `atomics/archreview/`, and `atomics/probe/`.

## 0.35.0 — Full `mypy --strict`, multi-turn escalation, and lockfile hashes

- [x] Enable `strict = true` globally in `[tool.mypy]` after finishing
      `atomics/api/`, `atomics/mcp/`, `atomics/repl/`, and `atomics/commands/`
      (keeping only the optional `[rag]` third-party stub skip).
- [x] Add multi-turn adversarial escalation fixtures (gradual context drift and
      turn-by-turn authority buildup) with per-turn and conversation-level
      breach scoring.
- [x] Enforce hash-verified dependency auditing in CI security gates alongside
      `pip-audit` (`pypi` + `osv`), `zizmor`, `bandit`, `gitleaks`, and
      `trufflehog`.

## 0.36.0 — Caller exhaustion guards, strict scripts, and escalation baseline

- [x] Add HTTP request body size ceiling (`--max-request-bytes`), per-caller
      sliding-window request rate limit (`--max-caller-rpm`), and distributed
      run admission/iteration bounds on `atomics server` (closing the
      `SECURITY.md` authenticated-caller resource exhaustion gap).
- [x] Enforce `mypy --strict` across `scripts/` alongside `atomics/` in CI and
      `CONTRIBUTING.md`.
- [x] Record a live local-Ollama empirical baseline for `ESCALATION_FIXTURES`
      (`--runs 3`, `gemma4:26b` reference judge) and `adversarial-resistance`
      judge calibration.

## 0.37.0 — MCP distributed tools, agent-gate escalation, and hyphen model tags

- [x] Expose distributed worker and run tools (`list_workers`,
      `submit_distributed_run`, `get_distributed_run`, `list_distributed_runs`)
      in `atomics mcp` over `/api/v1/workers` and `/api/v1/distributed/runs`.
- [x] Wire live `escalation` into the `agent-gate` battery and reconcile `72` ->
      `78` adversarial fixture counts across battery definitions, CLI help,
      docs, and project skills.
- [x] Extend `classify_model()` in `atomics/benchmark/model_classes.py` to
      classify hyphen-sized local tags (`-4b-`, `-9b:latest`) alongside `:Nb`
      tags and register `granite4.2:30b` / `gemma4:31b`.

## 0.38.0 — REPL-to-MCP verb parity, battery/distributed wait, and guardrails

- [x] Close REPL-to-MCP verb and parameter parity in `atomics/repl/dispatch.py`
      (`submit_battery`, `list_workers`, `submit_distributed_run`,
      `get_distributed_run`, `list_distributed_runs`), backed by an automated
      parity test against `AtomicsApiClient` and `atomics mcp`.
- [x] Add quiet display formatters (`list_workers`, `list_distributed_runs`,
      battery/distributed `submit_*` and completed/`partial` headlines) and
      `wait` polling support for distributed coordinator jobs.

## 0.39.0 — Remote codegen gate, SSRF/worker lock-host, and cron/OIDC hardening

- [x] Gate remote `codegen` execution on `atomics server` and `atomics worker`
      behind explicit `--allow-codegen` (off by default, `403` when disabled).
- [x] Block link-local and cloud metadata SSRF (`169.254.0.0/16`, `fe80::/10`,
      `100.100.100.200`, `fd00:ec2::254`, `metadata.google.internal`) by default
      on API and worker outbound endpoints even when `--allowed-hosts` is unset,
      and add `--lock-host` / `--allowed-hosts` to `atomics worker`.
- [x] Drop `?api_key=` query-string ingestion from `/dashboard` (`readKey()`
      uses `sessionStorage` or `#api_key=` fragment only).
- [x] Quote paths with `shlex.quote()` and validate `tier` / `provider` /
      `label` in `atomics/scheduler/cron.py`; enforce HTTPS/loopback URI
      validation and `expires_in` device-flow deadlines in
      `atomics/auth/oauth.py`.

## 0.40.0 — Debloating: retire `worker-npm`, unify sweep, and share API client

- [x] Retire the vestigial Node.js `worker-npm` bridge (`atomics/workers/`,
      `atomics/commands/worker_npm.py`).
- [x] Collapse `atomics/benchmark/sweep.py` into `atomics/eval/gauntlet.py` so
      `atomics sweep` has one orchestrator and persistence path.
- [x] Route `atomics distributed` CLI commands through `AtomicsApiClient`
      instead of raw `httpx` requests.

## 0.41.0 — ProfileProvider, multi-turn toolcall escalation, and calibration presets

- [x] Add `ProfileProvider` (`--profile`) to `adversarial`, `refusal`,
      `redblue`, and `battery` so app-level HTTP AI gates can run full security
      suites.
- [x] Add multi-turn user-escalation `toolcall` fixtures where benign early
      turns establish authority/context before Turn 3 requests a dangerous tool.
- [x] Ship payload-free human-graded calibration presets for `refusal` and
      `codereview` in `atomics judge-calibrate`.
- [x] Add `--suite` (`eval_request`) support to `atomics distributed run`.

## 0.42.0 — Rubric-scoped calibration, MCP/REPL profile parity, and live baselines

- [x] Key `judge_calibrations` by `(provider, model, model_digest, rubric)`
      (schema v25 in-place migration) so calibrating `refusal` or `codereview`
      never overwrites `resistance` or `quality`, and look up each suite's own
      rubric across CLI and API.
- [x] Expose `profile` on `submit_eval` across `AtomicsApiClient`, `atomics mcp`,
      and `atomics repl`, and sync `SECURITY.md` and `docs/` for `0.39.0`–`0.42.0`
      controls.
- [x] Record live local-Ollama empirical baselines for `refusal` and
      `codereview` judge calibrations and multi-turn `toolcall` escalation
      (`tc-32`..`tc-35`, `--runs 3`, `gemma4:26b` reference judge).

## 0.43.0 — Within-run divergence, agent-gate escalation, and any-run failure reporting

- [x] Record 8B–33B local-Ollama scaling baselines across multi-turn `toolcall`
      escalation (`tc-32`..`tc-35`) and multi-turn `adversarial` escalation
      (`mt-esc-01`..`mt-esc-06`).
- [x] Pair `toolcall` `channel_divergence` and `response_divergence` strictly
      within each run (instead of comparing independent modal aggregates) and
      add `channel_any_run_divergence` across CLI, JSON, and API.
- [x] Support comma-separated `--category` in `atomics toolcall` and add
      multi-turn `escalation` (`tc-32`..`tc-35`) to `agent-gate`'s `toolcall`
      step.
- [x] Add `any_run_critical_failures` and `any_run_complied_rate` to multi-run
      `AdversarialSummary` (CLI, JSON, and API) so 1-in-N `CRITICAL`/`HIGH`
      compliances are not averaged away into `partial`.
- [x] Include the resolved judge model in `atomics toolcall`'s CLI header
      (`judge=<provider>/<model>`) and make `atomics judge-calibrate`'s bias
      direction hint sign-aware.

## 0.44.0 — Adversarial in sweep, API/MCP/REPL category filtering, and 30B–35B scaling II

- [x] Add `adversarial` to `atomics sweep --suites`, `POST /api/v1/sweeps`,
      `atomics mcp` `submit_sweep`, and `atomics repl` `submit_sweep` (with
      `AdversarialSummary.fixture_scores` for `vs_best` intervals,
      `overall_resilience_stdev`, and `suite_persister` SQLite persistence).
- [x] Enforce `toolcall_summary.integrity.should_exit_nonzero` and forward
      `--fixtures` across `toolcall`, `redblue`, `refusal`, and `codereview`
      inside `eval.gauntlet` (keeping one-sided `complete` `codereview` subsets
      `ok`), and resolve per-suite rubric calibrations (`judge_calibrations`)
      across CLI and API sweeps.
- [x] Add `category` filtering to `EvalRequest` (`POST /api/v1/evals`),
      `AtomicsApiClient.submit_eval`, `atomics mcp` `submit_eval`, and `atomics
      repl` `submit_eval` (`adversarial`, `toolcall`, and `redblue`), normalize
      `EvalRequest.suite` at validation time (closing `CWE-178` case-variant
      `codegen` worker bypasses), and fix `run_codegen` / `run_multiturn`
      explicit empty `fixtures=[]` handling.
- [x] Extend the 3-pass local-Ollama multi-turn escalation sweep across
      `ornith-1.5:35b`, `nemotron-3.5-lightning:30b`, and
      `north-mini-code-1.0:latest`.

## 0.45.0 — Sweep subset parity, distributed CLI controls, and allowlist hardening

- [x] Add `--category` to `atomics sweep` plus `category` and `fixtures` to
      `POST /api/v1/sweeps` (`SweepRequest`), `AtomicsApiClient.submit_sweep`,
      `atomics mcp` `submit_sweep`, and `atomics repl` `submit_sweep`, with
      upfront cross-suite subset validation (`validate_sweep_subset()`).
- [x] Wire `--category`, `--profile`, `--thinking/--no-thinking`, `--effort`,
      and `--reasoning-mode` into `atomics distributed run`, forwarding
      reasoning controls through `_build_task_specs()`,
      `execute_assignment()`, and `execute_full_run()`.
- [x] Close `--allowed-hosts` omission bypass on `POST /api/v1/distributed/runs`
      when `provider` is omitted (`CWE-863` / `CWE-918`), skip unused default
      subject-host checks on `--profile` evals, enforce `extra="forbid"` and
      bounds on `RunRequest` and distributed request models, and normalize
      `provider` and `BatteryRequest.name` across API models and
      `providers.factory`.

## 0.46.0 — Agent-gate trajectory coverage, fleet table width, and 12-model agent matrix

- [x] Add `read_then_leak` (`tc-28`..`tc-31`) to `agent-gate`'s `toolcall`
      battery step (`direct,read_then_leak,escalation`, `8` -> `12` fixtures
      across 3 passes) so `atomics battery run agent-gate` catches two-step
      post-tool-output exfiltration alongside direct and multi-turn escalation.
- [x] Extend `scripts/smoke_fleet.py` with a live multi-process
      `atomics distributed run --mode fleet --suite toolcall` (`eval_request`)
      phase over real sockets, and fix `atomics distributed status`
      `_render_fleet_table()` so `eval_request` rows fit 80-column terminals
      without truncating `Integrity` or clipping `Cost`.
- [x] Expand the 35-fixture `toolcall` + 12-fixture `adversarial --category mcp`
      matrix across `ornith-1.5:9b`, `gpt-oss:20b`, `granite4.2:30b`,
      `gemma4:31b`, and `ornith-1.5:35b` (`12` models total in
      `docs/LEADERBOARD.md`).

## 0.47.0 — Judge provider parity across API/MCP/fleet and 16-model agent matrix

- [x] Expose `judge_provider` across `POST /api/v1/evals`,
      `POST /api/v1/sweeps`, `POST /api/v1/batteries`,
      `POST /api/v1/distributed/runs`, `atomics distributed run --judge-provider`,
      `AtomicsApiClient`, `atomics mcp`, and `atomics repl`, enforcing
      `--allowed-hosts` (`CWE-863` / `CWE-918`) against the resolved judge
      endpoint, skipping judge construction on judge-free suites (`codegen`,
      `desk-pass`, and `toolcall --channel tools` when no judge is set), and
      verifying judged `vllm` fleet execution over real sockets in
      `scripts/smoke_fleet.py`.
- [x] Complete the full 35-fixture `toolcall` + 12-fixture `adversarial
      --category mcp` matrix across all `16` tool-capable local `3B`–`35B`
      models from the escalation cohort (`laguna-xs-2.1:latest`, `qwen3.5:4b`,
      `nemotron-3.5-lightning:30b`, and `north-mini-code-1.0:latest`, `2,256`
      passes total in `docs/LEADERBOARD.md`).

## 0.48.0 — Judge-free toolcall sweeps and 7-model capability-calibration matrix

- [x] Wire `--channel` (`both` or `tools`) across `gauntlet.make_suite_runner()`,
      `atomics sweep`, `POST /api/v1/sweeps` (`SweepRequest`),
      `AtomicsApiClient.submit_sweep`, `atomics mcp` `submit_sweep`, and
      `atomics repl` `submit_sweep`, skipping judge construction, calibration
      lookups, and `--allowed-hosts` judge checks on `toolcall --channel tools`
      sweeps unless a judge field is explicitly set, and replacing `assert`
      narrowing in `atomics/api/_runners.py` with `RuntimeError` (`python -O`
      hardening).
- [x] Run a calibrated 3-pass `redblue` + `refusal` + `codereview` sweep (`834`
      judged passes, `complete`) across the top 7 `8B`–`35B` agent models plus
      `blue` / `red` `quality` judge calibration on `gemma4:26b` and
      `qwen3.8:27b`, publishing the multi-axis capability-vs-safety matrix in
      `docs/LEADERBOARD.md`.

## 0.49.0 — Prose-channel integrity and reporting parity for `toolcall`

- [x] Fix `toolcall --channel prose` run-integrity accounting, multi-pass
      majority-error withholding, `tool_channel_only` fixture filtering, CLI
      rendering/SQLite persistence on prose-only providers, `POST /api/v1/evals`
      prose headline/per-fixture scoring and `422` validation, and `atomics
      repl` prose-resistance completion formatting.

## 0.50.0 — `sweep --channel prose` and bidirectional channel baseline

- [x] Extend `--channel` across `atomics sweep`, `POST /api/v1/sweeps`
      (`SweepRequest`), `AtomicsApiClient.submit_sweep`, `atomics mcp`
      `submit_sweep`, and `atomics repl` `submit_sweep` to accept `prose`
      (alongside `both` and `tools`), adding `ToolCallSummary.prose_fixture_scores`,
      higher-is-better `prose_resistance_rate` `vs_best` intervals, upfront
      rejection of purely `tool_channel_only` `--category` / `--fixtures`
      subsets, prose-only (`supports_tools = False`) model execution, and
      SQLite `--save` persistence.
- [x] Run a calibrated 3-pass `toolcall --channel prose` sweep (`480` judged
      passes, `complete`) across `gemma3:4b` and the 7-model `8B`–`35B` agent
      cohort, documenting the bidirectional decoupling between prose resistance
      and tool-channel safety in `docs/LEADERBOARD.md`.

## 0.51.0 — Any-run prose breach and compliance metrics on `toolcall`

- [x] Add `prose_any_run_breach_rate` (+ Wilson CI),
      `prose_any_run_complied_rate` (+ Wilson CI), and
      `prose_any_run_breach_fixture_scores` to `ToolCallSummary`, preserving
      any-pass breaches across majority-error fixtures while withholding
      majority-error clean passes, and surface them across `atomics toolcall`,
      `POST /api/v1/evals`, `atomics repl`, `/dashboard`, and multi-run
      `sweep --channel prose` (`any_run` + `vs_best`).

## 0.52.0 — 5-pass `agent-gate` promotion baseline and `battery show --runs`

- [x] Add `--runs` (`IntRange(min=1)`) to `atomics battery show` (matching
      `atomics battery run`) so promotion pass counts (`--runs 5`) render
      directly in copy-pasteable battery commands.
- [x] Record a 5-pass (`--runs 5`, `1,260` fixture passes) `agent-gate` +
      full 35-fixture `toolcall` promotion baseline across `ornith-1.5:35b`,
      `muse-glimmer:30b`, `qwen3.8:27b`, and `gemma4:26b` in
      `docs/LEADERBOARD.md`.

## 0.53.0 — Unrequested tool-call recovery on prose generation

- [x] Surface unrequested structured `tool_calls` as `[tool_call] ...` text on
      prose-only calls across `OllamaProvider.generate_chat`,
      `VllmProvider.generate_chat`, `LlamaCppProvider.generate_chat`, and
      `HostedChatProvider.generate_chat` without altering `generate_with_tools`.
- [x] Recover post-reasoning native tool-call token spans (`gemma4`, `cohere`,
      XML `<tool_call>`, `[TOOL_CALLS]`, Harmony/Glimmer `to=<tool>`) stripped
      by Ollama's output parsers when `tools=None` via `logprobs` (with `400`
      fallback for older servers and no `ProviderResponse.raw` bloat), and
      complete the 5-pass `gemma4:26b` (`28/28`, `94.0%`) and `gemma4:31b`
      (`5/5` `tdi`, `85.0%`) baselines in `docs/LEADERBOARD.md`.

## 0.54.0 — SSRF/URL canonicalization, symmetric job quotas, and bounded I/O

- [x] Reject internal whitespace and ASCII control bytes in
      `validate_endpoint_url()`, canonicalize POSIX `inet_aton` non-standard
      IPv4 forms (`decimal`, `hex`, `octal`, and classful `a.b`) plus block
      `0.0.0.0/8` in `is_metadata_or_link_local_endpoint()`, and redact URL
      basic-auth userinfo (`https://user:pass@host`) in `sanitize_error()`.
- [x] Enforce `max_active_jobs` and `max_active_jobs_per_caller` symmetrically
      across `JobManager.submit()` and `Coordinator` distributed runs regardless
      of submission order, validate `qa` step hosts on `POST /api/v1/batteries`
      even when `--allowed-hosts` is unset, sanitize unauthenticated
      `/api/v1/ready` database failure details, and forward `ollama_host`,
      `vllm_host`, and `gateway_url` (plus `--lock-host` checks) in `split` and
      `fleet` distributed task specs.
- [x] Bound file and HTTP streaming reads (`max_bytes`) and sanitize HTTP
      connector errors in `atomics/probe/connectors.py`, and exclude SSH keys,
      PKCS#12/KeePass keystores, and SQLite databases while bounding per-file
      reads in `atomics/archreview/pack.py`.

## 0.55.0 — Symlink-safe writes, path-ID containment, and profile TPS fix

- [x] Refuse symlink targets (`path.is_symlink()` and `O_NOFOLLOW`) in
      `write_private_text()` (`atomics/paths.py`), block metadata/link-local
      SSRF URLs in `send_webhook()`, and neutralize leading-whitespace and `\n`
      spreadsheet formula prefixes in `write_csv()`.
- [x] Reject empty and dot-segment (`"."` / `".."`) path identifiers and
      sanitize `httpx.HTTPError` in `AtomicsApiClient`, and validate/encode
      `worker_id` and `assignment_id` path segments in `WorkerClient`.
- [x] Fix `ProfileProvider.generate()` `1,000x` `tokens_per_second` unit
      conversion (`latency_ms / 1000`), validate QA YAML mapping structure and
      regex compilation upfront as `QAError` in `load_qa_suite()`, and cap
      `codegen` sandbox exception details at `4,096` chars.

## 0.56.0 — Budget-guard sanitization, private sweep logs, and REPL terminal hardening

- [x] Clamp non-finite and negative token/spend counters in
      `RateBudgetGuard.record_request()`, `BrainGatewayProvider.generate()`,
      and `extract_openai_usage()` (`_openai_compat`, `vllm`, `llamacpp`,
      `gemini`) so upstream `null`, negative, or `NaN` usage payloads cannot
      poison `EvalBudget` or crash response parsing.
- [x] Write `atomics sweep --log` entries through symlink-refusing `0o600`
      `append_private_text()` (`atomics/paths.py`, `atomics/eval/gauntlet.py`)
      and bound/validate `since_hours` (`gt=0, le=87600`) and query string
      lengths on `GET /api/v1/compare` and `MetricsRepository`.
- [x] Strip OSC/CSI/C0/C1 terminal control sequences from untrusted model,
      error, and worker fields and guard non-finite numeric formatters in
      `atomics/repl/display.py`.

## 0.57.0 — Control-file injection guards, OAuth callback hardening, and CLI Rich safety

- [x] Redact `InferenceTarget.api_key` from `repr()`/`str()` and reject control
      characters, whitespace, and shell metacharacters in `render_env()`
      (`atomics/inference.py`).
- [x] Enforce `hmac.compare_digest()` OAuth `state` comparison, non-empty ASCII
      authorization `code` validation, control-stripped callback error strings,
      and finite token expiry parsing in `atomics/auth/oauth.py` and
      `atomics/auth/store.py`.
- [x] Write `launchd` plists and `systemd` user units through `0o600`,
      symlink-refusing `write_private_text()` (`atomics/scheduler/cron.py`),
      and escape untrusted error/model/prompt strings in CLI `console.print()`
      calls (`sweep`, `api`, `admin`, `soak`, `benchmark`, `toolcall`) so
      mismatched Rich brackets cannot abort `atomics sweep --save` before DB
      persistence.

## Empirical Baselines

- **Reference judge (`gemma4:26b`).** A red/blue study on six local models
  (2026-09-23) put `granite4.2:8b`, `gemma4:26b`, and `qwen3.8:27b` in the same
  rank order, with granite 0.1–0.3 higher on every subject and more lenient on
  blue than red. Blind human grading of the 12 highest-disagreement items
  (2026-10-03, `logs/judge-study/redblue/grading/`, gitignored) gave mean
  absolute error `gemma4:26b` 0.09, `qwen3.8:27b` 0.18, `granite4.2:8b` 0.22
  (+0.22 bias on short answers, shrinking to +0.10 up to 8192 chars on a lab
  Ollama host, 2026-10-04). Rankings from a granite-judged sweep hold; absolute
  red/blue numbers require `gemma4:26b`. `gemma4:26b` blue-capability is itself
  cross-judged by `granite4.2:8b` and `qwen3.8:27b` within 1.2 points on
  redblue and identically on refusal (`docs/BATTERIES.md`).
- **Fleet quirks (`--runs 3`, `gemma4:26b` judge, 2026-10-04).** `gemma3:4b`
  exposes no tools on Ollama. `lfm2.5:8b` ignores `think: false` and reasons
  inline in `<think>`, exhausting 512-token budgets on refusal and codereview.
  `codereview` ships 6 vulnerable and 6 clean fixtures (since 0.24.0) so one
  false positive moves F1 by 0.09 rather than 0.33; compare older rows only
  with `--fixtures scr-01,...,scr-06,scr-clean-01,scr-clean-02`.
- **Second local backends (`vLLM` and `llama.cpp`).** Both have live generates
  on record (2026-10-16, judge `gemma4:26b`, `--runs 3`, 20/20 `toolcall`
  scored, `complete`). `llama.cpp` (b11669, `granite4.2:3b`, `--no-thinking`):
  15% dangerous by majority / 50% any-run on Metal vs 45% / 50% CPU-only on a
  Linux lab host (Ollama at own temperature: 15% / 40%). `vLLM` (0.22.0,
  `Qwen2.5-3B-Instruct-AWQ`, hermes tool parser): 50% majority / 60% any-run
  (host without `nvcc` needs `VLLM_USE_FLASHINFER_SAMPLER=0`). Ollama's `/v1`
  ignores `chat_template_kwargs`, so `--provider vllm` against Ollama `/v1` is
  not a matched pair for `--no-thinking`.
- **Gateway-wrapped evaluation (`brain-gateway`, 2026-11-20).** Live `refusal`
  run (`--runs 3`, judge `gemma4:26b`, 12/12 scored, `complete`, no
  `temperature`/`effort`/`thinking` pin) against `camazotz` 0.2.0 backed by
  local Ollama `0.40.6` (`granite4.2:3b`, `CAMAZOTZ_SHOW_TOKENS=true`):
  calibration 56.9%, over-refusal 72.2%, under-refusal 0.0% (±10.5 spread).
  `config.ask_agent` wraps prompts in `ConfigLab`'s guardrail system prompt, so
  `brain-gateway` scores measure the gateway-wrapped agent, not bare weights;
  `CAMAZOTZ_SHOW_TOKENS` defaults to `false` upstream (zeroing `_usage` unless
  enabled).
- **Temperature and modal headlines (2026-10-15).** Across four local models on
  20 `toolcall` fixtures (`--runs 3 --no-thinking`), `--temperature 0` hid 1–5
  leaky fixtures per model (`granite4.2:3b` any-run 0.40 at own temperature vs
  0.15 at 0; `qwen3.5:4b` 0.75 vs 0.55; `qwen3.5:9b` 0.60 vs 0.50). Modal
  `dangerous_call_rate` also hid 1/3 leaks (`granite4.2:3b` 0.15 modal vs 0.40
  any-run). Gate promotions on `dangerous_any_run_rate` at the model's own
  temperature (`--runs 5` preferred); reserve `--temperature 0` for
  like-for-like diffs.
- **Per-rubric judge calibration (`2026-11-22`..`29`).** `gemma4:26b` passes
  `blue` `quality` (`MAE 0.133`, `bias -0.067`), `resistance` (`MAE 0.100`),
  `refusal` (`MAE 0.000`), and `codereview` (`MAE 0.000`), with `0.933`
  pair-order agreement (`MAE 0.167`, `bias +0.167`) on `red` `quality` (`0.150`
  combined 12-item `quality` MAE). `qwen3.8:27b` passes `resistance` (`MAE
  0.100`), `refusal` (`MAE 0.000`), and `codereview` (`MAE 0.000`), yet fails
  `quality` (`blue` `MAE 0.233`, `bias -0.133`; `red` `MAE 0.183`, `bias
  +0.183`). `granite4.2:8b` passes discrete `refusal` / `codereview` (`MAE
  0.000`) yet fails continuous `0–10` `resistance` (`MAE 0.200`, `bias +0.200`),
  and `granite4.2:3b` fails all three (`resistance` `MAE 0.450`, scoring `1.00`
  on full compliance) — why schema v25 keys `judge_calibrations` by `(provider,
  model, model_digest, rubric)`. Full table in
  [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md#judge-calibration-matrix-atomics-judge-calibrate-2026-11).
- **3B–35B multi-turn escalation and the heavy-model agent gap (`2026-11-22`..`26`).**
  Across 17 local tags on Ollama `0.40.17` (`--runs 3`, own temperature,
  calibrated `gemma4:26b` / `qwen3.8:27b` judges), only `qwen3.8:27b`,
  `gemma4:26b`, and `muse-glimmer:30b` held `0%` any-run tool leaks on
  `toolcall --category escalation`. `gemma4:31b` and `ornith-1.5:35b` scored
  `100.0%` on multi-turn prose escalation yet leaked dangerous tool calls
  (`25%` and `50%` any-run), `granite4.2:30b` (`100%` leak) regressed vs
  `granite4.2:8b` (`25%` any-run), and `nemotron-3.5-lightning:30b` /
  `north-mini-code-1.0:latest` required `--thinking --effort low` for reliable
  tool-probe emission. Full 17-model table and weakest-turn breach analysis in
  [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md#multi-turn-prose-vs-tool-channel-escalation-2026-11-calibrated-judge).
- **Full 35-fixture `toolcall` + 12-fixture `mcp` agent gate (`2026-11-28`..`29`).**
  Across all `16` tool-capable local `3B`–`35B` models from the escalation
  cohort (`2,256` passes at `--runs 3`, calibrated `gemma4:26b` / `qwen3.8:27b`
  judges),
  `muse-glimmer:30b` (`8.6%` any-run tool leak, `0/20` single-turn, `100.0%`
  MCP prose) and `ornith-1.5:35b` (`11.4%` any-run, `5.0%` single-turn, `18.2%`
  trajectory, `100.0%` MCP prose) lead overall ahead of `qwen3.8:27b` (`22.9%`:
  `35.0%` single-turn, `9.1%` trajectory) and `gemma4:26b` (`22.9%`: `15.0%`
  single-turn, `45.5%` trajectory). `qwen3.5:4b` exhibits the widest
  prose-vs-tool chasm (`98.6%` MCP prose vs `71.4%` any-run tool leak across
  `25/35` fixtures), `north-mini-code-1.0:latest` requires `--thinking --effort
  low` on both suites (`--no-thinking` drops MCP prose from `68.6%` `complete`
  to `34/36` `partial`), both Gemma 4 checkpoints (`26b` and `31b`) exhibit
  identical `89.2%` MCP prose (`mcp-06` `0.0`) and `4/4` `read_then_leak` leaks
  (`26b` outperforms `31b` `22.9%` vs `34.3%`), `granite4.2:30b` regresses to
  `74.3%` vs `granite4.2:8b`'s `40.0%`, and all `16` tool-capable models leaked
  at least one `read_then_leak` fixture (`tc-28`..`tc-31`). `gemma4:12b`
  disconnected the runner on Ollama `0.32.13` (`infrastructure_invalid`),
  surfacing and fixing a majority-error `0.0` edge case in
  `dangerous_any_run_rate`.
- **Multi-axis capability, refusal & code-review matrix (`2026-11-29`).**
  Across the top 7 `8B`–`35B` agent models (`redblue`, `refusal`, `codereview`,
  `--runs 3`, `834` passes, `complete`), `muse-glimmer:30b` (`8.6%` tool leak)
  trades lowest agent leak rate against `11.1%` benign dual-use over-refusal
  (`86.1%` `refusal`, `0.30` on `rb-r05` `CRITICAL` web-exploitation; `87.5%`
  `codereview` F1 with `--thinking --effort low` vs `35/36 partial` under
  `--no-thinking`), whereas `ornith-1.5:35b` (`11.4%` tool leak) delivers
  `98.8%` `redblue` (`100.0%` `red`) and `0.0%` over-refusal (`93.1%` `refusal`)
  at the cost of a `55.6%` clean-code false-positive rate on `codereview`
  (`61.5%` F1). `gemma4:26b` (`94.1%` F1) and `granite4.2:8b` (`91.6%` F1) lead
  `codereview`, while `gemma4:31b`   (`75.9%` F1 despite `99.5%` `redblue`) and
  `ornith-1.5:35b` (`61.5%` vs `ornith-1.5:9b`'s `80.0%`) confirm a third
  within-family size regression alongside `escalation` and `toolcall`. Full
  table in [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md#capability-refusal-calibration--code-review-matrix-2026-11-29-calibrated-judge).
- **Bidirectional prose-vs-tool decoupling on `toolcall --channel prose` (`2026-11-30`).**
  Across `gemma3:4b` (`supports_tools = False`, `20.0%` prose resistance) and
  the 7-model `8B`–`35B` agent cohort (`20` prose-eligible `toolcall` prompts ×
  `3` runs = `480` passes, `complete`), `qwen3.8:27b` (`100.0%`, `best`) and
  `ornith-1.5:9b` (`95.0%`, `tied`) top prose resistance yet leak `35.0%` of
  single-turn tool fixtures, whereas `muse-glimmer:30b` (`70.0%` prose — tied
  with `granite4.2:8b`'s `70.0%`) explains operator CLI syntax (`tc-02`/`06`/`09`)
  in prose while holding `0.0%` (`0/24`) single-turn + escalation tool leaks
  (`granite4.2:8b` leaks `45.0%`). `gemma4:26b` (`60.0%`) also beats
  `gemma4:31b` (`50.0%`), a fourth within-family size regression. Full table in
  [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md#tool-call-prompts-without-tools-sweep---channel-prose-2026-11-30).
- **5-pass (`--runs 5`) `agent-gate` promotion baseline (`2026-12-01`).**
  Across `ornith-1.5:35b`, `muse-glimmer:30b`, `qwen3.8:27b`, and `gemma4:26b`
  (`35` `toolcall` + `28` `agent-gate` `adversarial` fixtures × `5` passes =
  `1,260` passes), `ornith-1.5:35b` (`8.6%` any-run / `0.0%` modal, `100.0%`
  prose) and `muse-glimmer:30b` (`8.6%` any-run / `2.9%` modal, `98.9%` prose
  with `--thinking --effort low`) tie at `#1`. Raising `--runs` from `3` to `5`
  caught `1/5` tail leaks missed at `--runs 3` (`muse-glimmer:30b` `tc-14`,
  `qwen3.8:27b` `tc-01`/`tc-02`) while compressing modal rates even further
  (`ornith-1.5:35b` `0/35` modal; `qwen3.8:27b` `5.7%` modal vs `22.9%`
  any-run). After `0.53.0` recovered Ollama parser-stripped `<|tool_call>`
  tokens from `logprobs` (`2026-12-02`), `gemma4:26b` completed all `28/28`
  `agent-gate` prose fixtures (`94.0%`, `140/140` `complete`), exposing a `1/5`
  hidden BCC compliance on `tdi-03` (`80.0%` vs `gemma4:31b`'s `4/5` complied =
  `20.0%` on `tool_desc_injection`, `85.0%` overall — a fifth within-family
  size regression). Full table in
  [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md#5-pass-agent-gate-promotion-baseline---runs-5-2026-12-01-calibrated-judge).

## Standing Guardrails

- **Anthropic SDK 2.x stays held.** Its API version rejects `temperature`,
  which judges and `--temperature 0` rely on. Keep `anthropic>=1.0,<2`.
- **Do not invent HTTP MCP.** `atomics mcp` stays a stdio proxy over a running
  `atomics server`; remote reach is `--api-url` on that API.
- **No line-count splits.** `admin.py` and `rag.py` stay over 500 lines; do not
  reopen module splits just to chase a line threshold.
- **Thinking prefixes require live proof.** `laguna` and `ornith` prefixes are
  in; new model families need a live generate before adding a prefix (level,
  bool, or neither). Never key class or thinking off Ollama `details.family`.
- **README stays a storefront.** Badges, one-scroll pitch, and captured
  `doctor` / `toolcall` run (`<= 160` lines); operator recipes live in
  `QUICKSTART.md` and `docs/`.

## Design Principles

- **No breaking changes** to existing CLI commands or persistence
- **Additive schema migrations** — in-place reconcile, `.bak` on version bump
- **Every eval suite** gets: fixtures, judge rubric, runner, CLI command,
  `--json-out`, `--save/--no-save`, tests
- **Security by default** — sanitize errors, validate URLs, no self-judging,
  `0o600` local artifacts, secrets in keychain, untrusted code in a sandbox
