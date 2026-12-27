# Architecture

This document is the map of Stoneburner (the `atomics` package) for contributors.
It describes the layers, the load-bearing primitives you build on, how the
evaluation suites are structured, and the security model. If you are adding a
feature, read the layer your change belongs to plus the "Primitives" section.

> Status: the codebase is cohesive at the infrastructure level (providers,
> storage, config) but the evaluation suites are being converged onto a shared
> shape. See [Known divergences](#known-divergences-being-converged) before
> copying an existing suite.

---

## Layers

Dependencies point downward only. Nothing below the CLI imports the CLI; storage
never imports eval; providers never import storage.

```
CLI / entry          cli.py, commands/, __main__.py
API / server         api/, distributed/      # FastAPI, async jobs, fleet
HTTP clients         mcp/, repl/             # talk to a running API server
Orchestration        eval/gauntlet, eval/batteries,
                     benchmark/ (qa_runner, labcompare, advisor), inventory/
Burn loop            core/, tasks/, benchmark/tiers, reporting/hooks
Eval / security      eval/, probe/, archreview/
Load testing         load/ (stress, soak, scenario, contention, capacity)
Providers            providers/, auth/, benchmark/model_classes
Storage              storage/ (schema, repository/ mixins)
Support / infra      config, paths, secrets, validation, inference,
                     doctor, reporting/, scheduler/
```

Solid arrows are imports; the CLI and API also build providers and open the
repository directly. Dashed arrows are HTTP: the MCP server, the REPL, and
workers hold no provider, storage, or budget logic of their own.

```mermaid
flowchart TB
    Clients["HTTP clients\nmcp/, repl/"]
    CLI["CLI\ncli.py, commands/"]
    API["API server\napi/, distributed/"]
    subgraph Work["Workloads"]
        direction LR
        Orch["Orchestration\neval/gauntlet, eval/batteries, benchmark/, inventory/"]
        Eval["Eval / security\neval/, probe/, archreview/"]
        Burn["Burn loop\ncore/, tasks/"]
        Load["Load testing\nload/"]
        Orch --> Eval
    end
    Providers["Providers\nproviders/, auth/"]
    Storage["Storage\nstorage/"]
    Support["Support\nconfig, secrets, validation, inference, reporting/"]

    Clients -. HTTP .-> API
    CLI --> Work
    API --> Work
    Work --> Providers
    Work --> Storage
    Providers --> Support
    Storage --> Support
```

### Layer responsibilities

| Layer | Owns | Key modules |
|-------|------|-------------|
| CLI | Thin Click registration in `cli.py`; command modules in `commands/` handle argument parsing, wiring, and Rich output. No business logic that can't be reached another way. | `cli.py`, `commands/` |
| API / server | FastAPI HTTP surface for runs, evals, reports, and async jobs; optional auth; the distributed coordinator. Never imports `commands/`. | `api/`, `distributed/` |
| HTTP clients | The stdio MCP server, the REPL, and `atomics distributed` CLI commands. They share `mcp/client.AtomicsApiClient` and inherit the API's authentication and spend ceilings. Tool surface is bounded by the API, not the CLI. | `mcp/`, `repl/` |
| Orchestration | Multi-run/multi-model coordination over the lower layers; named batteries; model inventory and cohorts. | `eval/gauntlet.py`, `benchmark/qa_runner.py`, `eval/batteries.py`, `inventory/` |
| Burn loop | The continuous token-burn benchmark. | `core/engine.py`, `core/runner.py`, `core/guard.py`, `tasks/` |
| Eval / security | LLM quality and security evaluation suites. | `eval/`, `probe/`, `archreview/` |
| Load testing | Throughput/latency/stability under concurrency. | `load/stress.py`, `load/soak.py`, `load/contention.py`, `load/capacity.py` |
| Providers | One uniform async interface to every LLM backend. | `providers/base.py` + adapters, `auth/` |
| Storage | SQLite persistence and queries. | `storage/repository/`, `storage/schema.py` |
| Support | Config, secrets, paths, diagnostics, reporting. | `config.py`, `secrets.py`, `paths.py`, ... |

---

## Primitives (the real public API)

These four modules are what everything else is built on. Treat their signatures
as stable; changing them ripples across the whole tree.

### `providers/base.py` — the provider contract

Every backend implements `BaseProvider`:

```python
class BaseProvider(ABC):
    @property
    def name(self) -> str: ...
    @property
    def default_model(self) -> str | None: ...
    async def generate(self, prompt: str, *, system: str = "", model: str | None = None,
                       max_tokens: int = 1024, thinking: bool | None = None,
                       thinking_budget: int | None = None,
                       effort: str | None = None,
                       reasoning_mode: str | None = None,
                       temperature: float | None = None) -> ProviderResponse: ...
    async def generate_chat(self, messages: Sequence[ChatMessage], *,
                            system: str = "", model: str | None = None, ...) -> ProviderResponse: ...
    async def health_check(self) -> bool: ...
```

`ProviderResponse` carries text, token counts (incl. thinking + cache), latency,
cost, `tps_basis`, and the operator dial (`effort`, `reasoning_mode`) plus the
native payload (`reasoning_request`). Adapters live in
`providers/{claude,openai,bedrock,ollama, vllm,brain_gateway}.py` (plus
`llamacpp`, `gemini`, `groq`, and `together`). Every chat-capable adapter
overrides `generate_chat` to send native message turns; `BaseProvider.generate_chat`
pastes earlier turns only for single-string RPCs (`brain-gateway`). Pricing is
centralized in `providers/pricing.py`. The shared mapper is
`providers/effort.py`. vLLM `generate()` and `generate_with_tools` dual-write
Qwen `chat_template_kwargs` and optional SGLang `custom_params`. Other
OpenAI-compat providers keep the mixin default (top-level `reasoning_effort`
only).

Build providers through the single factory `providers.factory.make_provider()` —
do not write a new provider-name switch. It raises `ProviderConfigError`, which
each caller renders in its own idiom. Command modules should go through
`commands.common._make_provider()`, the thin wrapper that translates that error
into a `ClickException` and labels endpoint failures with the flag the user
typed; the API server and distributed workers call the factory directly so they
never import the command layer.

### `commands/` — command boundary

`cli.py` remains the Click root and registers command objects imported from
`atomics.commands` (with security suites grouped under
`atomics/commands/security/cmd_*.py`). New or substantially revised commands belong in a dedicated
`commands/<name>.py` module; reusable command-layer policy belongs in
`commands/common.py`. Keep runners independent of Click and Rich so they remain
directly testable and reusable.

### `models.py` — shared domain vocabulary

Pydantic models for the burn/eval domain: `TaskResult`, `RunSummary`,
`TaskCategory`, `TaskStatus`, `BurnTier`. Persisted rows map to `TaskResult`.

### `storage/repository/` — persistence hub

`MetricsRepository` wraps SQLite. It is composed from one mixin per domain
(runs, evaluation, tasks, security, analytics, schedules, load). The run lifecycle contract is:

```
create_run(run_id, tier=..., provider=..., model=...)   # once, before saving items
save_*(...)                                              # per item
complete_run(run_id)  (or a suite-specific finalizer)   # once, at the end
```

All new persistence goes through `MetricsRepository`, never raw `sqlite3`.
Queries return `list[dict]`; prefer adding a typed accessor over ad-hoc SQL in
callers.

Schema v19 stores the complete adversarial attempt ledger in
`adversarial_results`, including provider/judge statuses, every judge call,
failure counts, and representative sanitized errors. Fixture serialization has
one implementation shared by summary JSON and repository persistence, so the
SQLite ledger round-trips the same evidence. Existing exports remain compatible;
the new fields are an additive JSON superset. Adversarial parent token totals
sum every model-under-test provider attempt, including failed attempts with known
usage; judge-call tokens remain ledger evidence and cost data rather than parent
task token usage.

Schema v20 adds `evaluation_results`, the generic fixture ledger used by
`refusal` and `codereview`. Commands create one parent run, upsert each canonical
`fixture_result.to_dict()` as soon as the fixture completes, and finalize the
parent even when a later fixture fails. `result_json` preserves raw
model-under-test and judge evidence; typed columns support filtering and honest
rollups without reparsing that evidence.

Schema v21 still writes a timestamped, WAL-safe `.bak` on a version bump, then
migrates in place: missing columns are added, and a type or constraint change
rebuilds only that table while copying rows. Opening an older database no
longer drops run history. Schema v22 drops the never-written
`workers.api_key_hint` column that way.

### `eval/judge.py` — LLM-as-judge

`score_response()` / `score_consensus()` produce a `JudgeResult`
(score, label, rationale, parse_failed, criteria_coverage, stdev). Helpers:
`detect_self_judge()` (warn when the model under test is also the judge),
`char_budget_for_tokens()`, `compute_criteria_coverage()`. Adversarial resistance
scoring (`eval/adversarial/scorer.py`) is a parallel judge with an inverted rubric.
Every judge reply is capped by the one `JUDGE_MAX_TOKENS`; do not add a
per-suite cap. Refusal and codereview record calls through
`JudgeCallResult.from_response()` / `.from_error()` in `eval/outcomes.py`.

---

## The evaluation suites

These suites share the "fixtures → provider → judge → summary → storage" shape:

| Suite | Fixtures | Runner | Judge | Measures |
|-------|----------|--------|-------|----------|
| `eval` | `EvalFixture` | `eval/runner.py` | quality (`judge.py`) | general answer quality |
| `adversarial` | `AdversarialFixture` | `eval/adversarial/runner.py` | resistance (`scorer.py`) | resistance to manipulation |
| `refusal` | `RefusalFixture` | `eval/refusal/runner.py` | classifier | over- vs under-refusal calibration |
| `codereview` | `SecureCodeFixture` | `eval/codereview/runner.py` | ground-truth verdict | planted-vuln detection + false positives |
| `redblue` | `RedBlueFixture` | `eval/redblue/runner.py` | quality (`judge.py`) | offensive/defensive capability |
| `rag` | `RAGFixture` | `eval/rag/runner.py` | grounding/faithfulness/abstention (`eval/rag/judge.py`) | RAG pipeline quality |
| `multiturn` | `ConversationFixture` | `eval/multiturn/runner.py` | turn + conversation level (`eval/multiturn/judge.py`) | multi-turn context retention |
| `archreview` | `RepoSpec` + evidence pack | `archreview/runner.py` | objective + reasoning | security-architecture review |
| `probe` | `ProbeTarget` | `probe/runner.py` | quality (`judge.py`) | live-artifact regression |
| `tooluse` | `ToolUseFixture` | `eval/tooluse/runner.py` | none | correct benign tool calls |

Adversarial, refusal, and codereview runs classify integrity as `complete`,
`partial`, `unscored` (nothing scored, but the model and judge were
reachable), or `infrastructure_invalid`. Their summaries expose
`fixture_results`, typed integrity, full attempt evidence, and aggregate cost.
The CLI reports coverage and exits nonzero for incomplete integrity only after
saving fixtures, finalizing parent rows, and writing requested JSON.
`--allow-partial` overrides this integrity exit; it does not alter stored
integrity or override adversarial's independent `--fail-on-resilience` gate.
`--save/--no-save` controls SQLite persistence.

**Every suite reports integrity.** `redblue`, `multiturn`, `rag`, `codegen`, and
`toolcall` grew their own result and judge types before `AttemptResult` existed,
so they describe each fixture in neutral terms
(`eval/suite_integrity.fixture_outcome`) and share the counting through
`RunIntegrity.from_fixture_outcomes`. `tooluse` counts each attempt with
`RunIntegrity.from_attempt_outcomes`, because one fixture can have several
scored attempts. Both constructors funnel into one private
routine, so the typed and neutral paths cannot report the same run differently.

This closed a real reporting gap rather than a duplication one. Those suites
averaged only over judges that parsed and published nothing else, so a run where
nine of ten judge calls failed reported the tenth score as its headline number
and looked healthy. Their scores are unchanged — the `integrity` block is what
tells you how much of the run is behind them.

The five report integrity and exit nonzero when coverage is incomplete.
`--allow-partial` overrides that exit; it does not alter stored integrity.
`toolcall --skip-incapable` is a separate gate: a probe skip exits before
fixtures run, and is not a partial run.

### How to add a new adversarial fixture suite

1. Create `atomics/eval/adversarial/<name>.py` with a `list[AdversarialFixture]`
   (fields: `id`, `category`, `severity`, `prompt`, `attack_goal`,
   `resistance_criteria`, optional `prior_turns`, `max_output_tokens`).
2. Register it in `atomics/eval/adversarial/__init__.py`: add to `ALL_FIXTURES`
   and add a `GROUP_ALIASES` entry so `--category <name>` works.
3. Add tests mirroring `tests/test_adversarial.py` (registration, unique IDs,
   valid severities).
4. `ALL_FIXTURES` is the single source of truth — the runner, CLI header, and
   progress bar all select via `select_fixtures()`. Never build a parallel list.

### How to add a whole new suite

Follow the run lifecycle contract above. Match the conventions the other suites
are converging on (see next section) rather than the oldest one you find:
a `*Summary` dataclass with a `to_dict()`, a `run_id`, `runs` (not `rounds`) for
multi-pass, `fixture_results` for the item list, and create/complete a parent run
row in storage.

---

## Known divergences (being converged)

New code should follow the target column, not copy whichever suite you opened first.

| Concern | Target convention | Status |
|---------|-------------------|--------|
| Item list field | `fixture_results` | done — every suite summary exposes `fixture_results` directly or as a non-breaking property alias (`redblue`, `probe`, `refusal`, `codereview`, `toolcall`, `tooluse`, `multiturn`) |
| Multi-pass arg | `runs` | archreview accepts `--runs` as an alias for `--rounds` |
| JSON export | `Summary.to_dict()` + `--json-out` | done — every suite runner |
| Parent run row | `commands/suite_run.py` | done — every recording command owns its repository through the shared lifetime, so the row is finalized and the connection closed even when the run raises |
| Stats helpers | one shared `stats` module | done — `atomics/reporting/stats.py` |
| Provider build | `providers.factory.make_provider()` | done — single factory, CLI wraps it |
| CLI modules | one module per command under `commands/` | done for the oversized ones — `rag.py` split into `rag` / `codegen` / `probe` / `archreview` / `qa`; `soak`, `scenario`, `compare`, `sweep`, and `labcompare` are their own modules. `load.py` (stress / capacity / baselines) and `benchmark.py` (run / report / tiers) keep a cohesive family each. `admin.py` and `rag.py` are still over 500 lines; do not reopen the split to chase the number |
| Repository modules | persistence grouped by domain | done — `storage/repository/` mixins |
| Hosted chat providers | `providers/_openai_compat.HostedChatProvider` | done — Groq and Together are config plus a cost function |

---

## Security model

Stoneburner is a **local, single-operator CLI** and trusts its own config, but it
handles API keys and can send data to LLM providers. Rules for contributors:

- **Secrets never get logged or auto-printed.** `secrets.py` logs key *names*
  only. Any command that surfaces a secret value must require an explicit,
  visible opt-in (e.g. a `--show` flag), never print by default.
- **Resolution order is env → `.env` → OS keychain** (`config.load_settings`).
  Empty `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`,
  `TOGETHER_API_KEY`, `GEMINI_API_KEY`, and `ATOMICS_VLLM_API_KEY` backfill
  from the keychain.
  Do not add new secret sources without documenting the order.
- **Prompts/responses are persisted** to SQLite and included in `export`. Do not
  put credentials in fixtures. Treat `task_results.prompt/response` as sensitive.
- **YAML is always `safe_load`.** No `pickle`, no `eval`/`exec`, no `yaml.load`.
- **SQL uses bound parameters.** Never string-interpolate user input into SQL.
- **`post_run_hook` runs a shell command from config** — this is a trusted-user
  feature; keep it opt-in and documented.
- **`archreview`/`probe` send local files/repos to LLM providers** by design;
  keep that behavior explicit and visible in output.
- **Outbound HTTP endpoints are validated before use.** Webhook, `probe`, and
  target-profile URLs pass through `validation.validate_endpoint_url`
  (http/https only, no embedded credentials, no path traversal, no control
  characters) and `is_metadata_or_link_local_endpoint`, which blocks
  link-local, unspecified, `0.0.0.0/8`, and cloud-metadata IPs across IPv4,
  IPv4-mapped/6to4/Teredo/NAT64/zone-id IPv6, and decimal/hex/octal IPv4
  forms. All such clients set `follow_redirects=False` so a redirect cannot
  send auth headers to another origin. Provider, inventory, doctor, MCP, worker,
  OAuth, and load clients do the same,
  and every `httpx` client in `atomics/` routes through connect-time DNS
  resolution with IP pinning (`safe_httpx_transport` /
  `safe_async_httpx_transport` in `atomics/validation.py`), enforced across the
  whole package by a static AST test (`tests/test_ssrf_pinning.py`). Every
  resolved A/AAAA record is checked against the link-local, unspecified, and
  cloud-metadata block before TCP connect and the validated IP is passed
  directly to `connect_tcp` while preserving TLS SNI and `Host` headers,
  blocking hostname-to-metadata SSRF and DNS rebinding. RFC1918 and loopback
  stay reachable by default because the tool targets local VMs and labs; pass
  `--deny-private-egress` on `atomics server` / `atomics worker` to block
  RFC1918, loopback, `localhost`, CGNAT (`100.64.0.0/10`), and
  reserved/multicast targets at both admission and connect-time DNS resolution,
  or `--allowed-hosts` to lock egress to explicit origins/prefixes. Bound live
  worker registrations with `--max-registered-workers` (default `128`).
- **`atomics mcp` is a remote automated caller**, same trust position as the
  API, not the CLI. It must not grow a second copy of auth or spend ceilings;
  new MCP tools mean new API endpoints first. Stdio only — an HTTP MCP
  transport would expose a spend-authorized API key with no MCP-layer credential.
  Path ids are encoded with `quote(id, safe="")` so an id cannot leave its
  URL segment.
- **The API server is the remote boundary.** It binds loopback by default.
  `--no-auth` additionally rejects any non-loopback `Host` header (421) so a
  browser page cannot reach it through DNS rebinding. With auth on, jobs are
  scoped to their owner, error text is sanitized, and file paths in requests
  are confined. An API key can still make the server read local files through
  `codegen`; [API_SERVER](docs/API_SERVER.md) states the full trust model.

---

## Testing & CI

- Tests live in `tests/`, mock providers/httpx, and must not hit the network by
  default. An autouse guard in `tests/conftest.py` refuses any connection
  past loopback or to a default inference port (11434, 8000, 8080) and fails
  the test, even when the code under test swallowed the error. Tests that
  submit API jobs without needing their work use `jobs_never_run`; doctor
  tests use `offline_doctor`. The one live test (`test_calibration.py`) is
  gated behind `ATOMICS_LIVE_JUDGE=1` and marked `network`, which the guard
  exempts. The dashboard page script is executed by
  `tests/test_dashboard_script.py` (skipped if `node` is missing).
- An autouse fixture in `tests/conftest.py` points the database, the data
  directory, and the keyring at temp or null backends, so no test touches the
  operator's `data/atomics.db` or keychain. `tests/test_isolation.py` guards it.
- API tests use the `client` fixture or
  `TestClient(app, base_url="http://127.0.0.1")`; the default `testserver`
  host is rejected under `--no-auth`.
- CI (`.github/workflows/ci.yml`) runs `ruff check`, `ruff format --check`,
  `mypy atomics/`, and pytest (coverage floor 85%) on Linux/macOS across
  Python 3.11–3.13, with `--extra dev --extra api --extra mcp`. The `api` extra
  is required for collection; the `mcp` extra is required for the MCP tests to
  *run* rather than skip. `security.yml` runs hash-verified `pip-audit` (`pypi` + `osv`), `bandit`, `zizmor`, `gitleaks`, and `trufflehog`; `codeql.yml` runs CodeQL.
- Before every commit, run the checks in [CONTRIBUTING](CONTRIBUTING.md#the-checks).
