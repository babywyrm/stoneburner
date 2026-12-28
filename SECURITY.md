# Security

Reporting a vulnerability comes first; everything after it documents the
operational security decisions in stoneburner that users and operators should
be aware of.

## Reporting a vulnerability

**Do not open a public issue for a security problem.** Use GitHub's private
reporting instead:

[Report a vulnerability](https://github.com/babywyrm/stoneburner/security/advisories/new)

If private reporting is unavailable to you, open a public issue containing only
"security report, requesting contact" and no details, and a private channel
will be arranged.

### What to include

A working proof of concept helps more than anything else. Beyond that: the
version or commit, which component is affected (CLI, API server, coordinator,
worker, dashboard, an eval suite), and what an attacker gains.

### Scope

This is a benchmarking tool, not a hosted service, so severity depends heavily
on deployment. In scope, roughly in order of interest:

- Anything reachable over the API server or coordinator endpoints without the
  corresponding key, or that lets one key act with another's privileges
- Escapes from the codegen sandbox (see below for what it does and does not
  claim)
- Credential disclosure — provider keys, OAuth tokens, keychain contents —
  through logs, exports, error messages, or the database
- Injection into the terminal, the dashboard, or persisted records

Out of scope: findings that require an attacker who already has local code
execution as the operator, and the deliberate risks documented later in this
file (post-run hooks, custom OIDC issuers). Per-caller resource controls are
configurable via `--max-active-jobs-per-caller`, `--max-caller-spend-usd`,
`--max-caller-rpm`, and `--max-request-bytes`.

### What to expect

This is a single-maintainer project, so the honest answer is best effort rather
than a contractual SLA: acknowledgement within about a week, a fix or a written
decision not to fix before any public disclosure, and credit in the changelog
unless you would rather not be named. If you plan to publish, say so and a
timeline can be agreed rather than discovered.

## Secret scanning

Run both scanners before pushing. The git-history scans are the ones that
matter — they cover exactly what leaves the machine, and ignore untracked local
files such as `profiles/local/`, `qa/local/`, and `.env`.

```bash
# Committed history
trufflehog --no-update git file://. --results=verified,unknown --fail \
  --exclude-detectors=Polygon,Pastebin,URI,Lob
gitleaks git --no-banner --config .gitleaks.toml

# Working tree, including staged-but-uncommitted changes
trufflehog --no-update filesystem . --exclude-paths=.trufflehogignore \
  --results=verified,unknown --fail \
  --exclude-detectors=Polygon,Pastebin,URI,Lob
gitleaks dir --no-banner --config .gitleaks.toml
```

Both should report no findings. Configuration notes:

- `Polygon`, `Pastebin`, `URI`, and `Lob` are excluded as high-noise TruffleHog
  detectors. The first three fire on public endpoint URLs in fixtures and
  documentation. `Lob` treats pytest names (`test_the_server_configures_…`)
  as verified test-mode API keys.
- TruffleHog's `--config` accepts only custom detector definitions, so path and
  detector exclusions must be CLI flags. Paths live in `.trufflehogignore`.
- `.gitleaks.toml` must be passed explicitly; gitleaks does not auto-discover
  it. It extends the upstream ruleset with path exclusions and an allowlist for
  documented placeholders that remain in git history.
- Examples in `docs/` read keys from `$ATOMICS_API_KEY` rather than inlining
  them. Keep it that way: a literal `sk-`-prefixed placeholder trips
  credential detectors and trains readers to paste keys into shell history.

## Static analysis

```bash
uv run --with bandit bandit -q -r atomics/ scripts/ -ll
```

Medium and high are at zero and CI keeps them there, so anything this prints is
new. `-ll` drops the low band on purpose: it is 60 findings that are structural
here rather than defects — asserts inside fixtures, `random` for task
shuffling, argv-list `subprocess` calls — and a gate that needs 60 suppressions
stops being read.

Audited exceptions carry an inline `# nosec <id>` with the reason on the line
above, because bandit parses every word after `# nosec` as another test id. The
suppressed set is the SQL builders that interpolate a literal column list or a
quoted identifier while binding every caller value with `?`, the `/tmp` paths
that are fixture data or smoke scratch, and the post-run hook below.

```bash
uvx zizmor@1.31.1 --offline --min-severity low .github/workflows
```

zizmor audits the workflows. Every action is pinned to a commit SHA with
its version in a comment, and Dependabot's `github-actions` updates move
both. Checkouts drop their token (`persist-credentials: false`) except the
release job's, which pushes the floating major tag. Release builds run
without the uv cache. Workflow inputs reach `run:` scripts through `env:`,
never `${{ }}` expansion. The CI gitleaks download is checked against its
release SHA-256. Exceptions carry `# zizmor: ignore[<audit>]` with the reason
above them.

CI also runs CodeQL (`.github/workflows/codeql.yml`) over Python, the dashboard
test harness JavaScript, and the workflow files, on every push, pull request,
and weekly. Findings land in the repository's code-scanning alerts; on a pull
request, a new critical- or high-severity one fails the code-scanning check.

## Dependency auditing

`.github/workflows/security.yml` checks lockfile consistency (`uv lock --check`),
exports every extra from `uv.lock` with SHA-256 digests (`uv export --frozen
--all-extras`), and runs `pip-audit --require-hashes --strict --disable-pip`
against both `pypi` (verifying artifact SHA-256 digests and PyPI advisories)
and `osv` on every push, pull request, and weekly schedule.

## Post-run hooks (`--hook` / `ATOMICS_POST_RUN_HOOK`)

The `atomics run --hook "command"` flag (or `ATOMICS_POST_RUN_HOOK` env var)
executes an arbitrary shell command after each burn-loop iteration. This is
intentional — it enables notification scripts, log rotation, and custom
integrations.

**Risks:**
- The command runs with the same privileges as the atomics process.
- On shared machines or in CI, any process that can set environment variables
  or modify the hook flag can achieve code execution.
- The hook is passed to `subprocess.run(..., shell=True)`.

**Mitigations:**
- Do not use hooks on shared/untrusted machines without restricting who can
  set the environment or pass CLI flags.
- Consider running atomics in a sandboxed container when hooks are enabled.
- Hooks are opt-in — they do not run unless explicitly configured.

## Custom OIDC issuer (`atomics login --issuer`)

The `--issuer` flag allows specifying a custom OpenID Connect provider for
OAuth-based authentication. This is intended for enterprise environments with
private identity providers.

**Risks:**
- A malicious `--issuer` URL could point the local OAuth callback server at an
  attacker-controlled OIDC endpoint, potentially capturing tokens.
- The device authorization flow polls the issuer's token endpoint repeatedly.

**Mitigations:**
- Only use `--issuer` with URLs you trust and control.
- Built-in profiles (no `--issuer`) connect only to known providers.
- Token storage uses `0o600` file permissions and OS keychain when available.

## Secrets storage

Secrets stored via `atomics secrets set` use the OS keychain (macOS Keychain,
Linux secret-service, Windows Credential Locker). Values are never written to
disk as plaintext, never logged, and never included in exported results.
Known names: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`,
`TOGETHER_API_KEY`, `GEMINI_API_KEY`, `ATOMICS_VLLM_API_KEY`, plus
`OLLAMA_API_KEY` and Bedrock store-only names. `load_settings()` backfills
the five paid API keys and the vLLM gateway key when env / `.env` are
empty. `atomics secrets get` masks values by default; use `--show` to
reveal.

## URL validation

Endpoint URLs must be `http://` or `https://`. Embedded credentials, `file://`,
and path traversal are rejected.

That check runs on `--ollama-host`, `--vllm-host`, `--judge-host`, and `--host`,
and on the settings value used when the flag is omitted (`ollama_host`,
`vllm_host`, `llamacpp_host`, `brain_gateway_url`). Raw stress, soak,
contention, scenario, and QA posts use it too, as do ollama and http target
profiles. A bad URL fails before a request is sent.

On `atomics server` and `atomics worker`, remote submissions also reject
link-local, unspecified, and cloud-metadata addresses (`169.254.0.0/16`,
`fe80::/10`, `100.100.100.200`, `fd00:ec2::254`, `metadata.google.internal`,
including IPv6 zone-scoped forms such as `%eth0` / `%25eth0`) and
percent-encoded non-IPv6 hostnames by default (`403` on the API,
`PermissionError` on the worker), even when `--allowed-hosts` is unset. Worker
registration (`POST /api/v1/workers/register`) applies the same metadata and
link-local block to `endpoint` (`422`). Operators can lock outbound `host`,
`judge_host`, `profile`, and distributed endpoint overrides to approved origins
or URL prefixes via `--allowed-host` / `--allowed-hosts` on `atomics server` and
`--allowed-hosts` or `--lock-host` on `atomics worker` (`--lock-host` also pins
`provider` and `judge_provider` to the worker's configured backend). Target
profile, QA, load (`stress`, `soak`, `scenario`), `probe`, webhook, provider,
inventory, doctor, MCP, worker, and OAuth HTTP clients disable redirects
(`follow_redirects=False`). Every `httpx` client in `atomics/` — webhooks,
`probe` HTTP connectors, target profiles, QA and load runners (`qa`, `stress`,
`soak`, `scenario`, `contention`), inventory readers, `labcompare` host probes,
worker coordinator clients, MCP API clients, `doctor` reachability checks,
OAuth PKCE/device flows, and HTTP providers (`ollama`, `vllm`, `llamacpp`,
`brain-gateway`, `gemini`, and OpenAI-compatible providers) — plus the
`httpx2`-backed OpenAI and Anthropic SDK providers (`safe_async_httpx2_client`)
— also uses connect-time DNS resolution with IP pinning (`safe_httpx_transport`
/ `safe_async_httpx_transport` / `safe_async_httpx2_client` in
`atomics/validation.py`), enforced package-wide by `tests/test_ssrf_pinning.py`: every resolved A/AAAA record is checked against the
link-local, unspecified, and cloud-metadata block before TCP connect and the
validated IP is passed directly to `connect_tcp`, blocking hostname-to-metadata
SSRF and DNS rebinding while preserving TLS SNI and `Host` headers. Profile clients also allowlist `http.method`
(`GET`, `POST`, `PUT`, `PATCH`, `DELETE`) and reject custom HTTP headers
containing empty/colon names or control characters (`CWE-113`).

## API server exposure

`atomics server` was designed for a trusted operator on a trusted network. Its
authorization model is a shared key, not per-caller identity, so treat reaching
the port as equivalent to holding the key.

- `--no-auth` is refused on any non-loopback `--host`. It disables
  authentication for every route, including eval submission.
- Every route but `/api/v1/health` and `/api/v1/ready` needs a key. A test
  walks the live OpenAPI schema and requires `401` without one, so a new
  route that forgets auth fails CI.
- `/docs`, `/redoc`, and `/openapi.json` bypass auth and map every route, so
  only a loopback `--no-auth` server serves them.
- Workers authenticate with `--worker-api-key` when supplied. Leave it unset and
  workers share the submitter keys, which means a worker credential also
  authorizes runs and evals. Set it whenever workers run on hosts you do not
  control; the server warns at startup when they are shared.
- A worker may only submit results for an assignment it currently holds and has
  not already finished. Other submissions are rejected with `409`.
- Worker endpoints also enforce `--max-caller-rpm`. `POST /api/v1/workers/register`
  bounds live online registrations (`ServerSettings.max_registered_workers`,
  default `128`, returning `429` at capacity) and prunes stale offline worker
  rows that have no assignment references. `TaskResultSubmission`
  requires `result_json` to be a JSON object with finite cost fields in
  `[0, 1000]`, ignores reported cost on `failed` assignments, and caps
  cumulative worker-reported spend to the job's declared budget envelope
  (defaulting to `$10.0` when a distributed job declares no explicit budget) so an
  untrusted worker key cannot exhaust a submitter's `--max-caller-spend-usd`
  quota or overflow `caller_spend`.
- In-memory jobs (`/api/v1/jobs`) and distributed jobs (`/api/v1/distributed/runs`)
  are scoped to the submitting key; persisted metrics (`GET /api/v1/runs`,
  `GET /api/v1/runs/{run_id}`, `/api/v1/compare`) and `GET /api/v1/workers`
  reflect the server's shared single-tenant SQLite database across authenticated
  keys. `/dashboard` serves the static HTML shell unauthenticated; all API calls
  it makes still require a valid key (unless `--no-auth`).
- Keys are compared with `hmac.compare_digest`.
- Every response carries `nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, and a restrictive CSP. The dashboard's CSP
  uses a per-response nonce rather than `unsafe-inline`. The dashboard reads
  `#api_key=` from the URL fragment into `sessionStorage`, scrubs the fragment
  via `history.replaceState`, and ignores `?api_key=` query parameters so keys
  cannot leak through referrer headers or proxy logs.

Resource bounds, all configurable on `ServerSettings`:

| Bound | Default | What it prevents |
|-------|---------|------------------|
| `max_active_jobs` | 16 | Unbounded concurrent runs; excess gets `429` |
| `max_retained_jobs` | 256 | The job dict growing until the process dies |
| `max_registered_workers` | 128 | Unbounded worker registration flooding SQLite (`--max-registered-workers`, `429` at capacity; prunes stale unreferenced offline rows first) |
| `deny_private_egress` | `False` | Optional one-flag RFC1918, loopback, CGNAT, and reserved/multicast egress block at admission (`403`) and connect-time DNS resolution (`--deny-private-egress` on `atomics server` and `atomics worker`) |
| `iterations` | 1000 | A single request running indefinitely |
| `interval` | 3600s | The same, via a long sleep between tasks |
| `fixtures` | 500 | An oversized eval request |
| `models` (`/api/v1/scorecard`) | 100 | Unbounded SQLite `IN (?, ...)` parameter lists (`400` above 100) |
| `budget_usd` | 10.0 | One eval spending without limit; capped at 1000 |
| `max_active_jobs_per_caller` | 4 | One key taking every slot and starving the rest (spans in-memory + distributed jobs) |
| `max_spend_usd_per_caller` | `None` | Optional cumulative dollar ceiling per key across jobs (`--max-caller-spend-usd`) |
| `max_rpm_per_caller` | `None` | Optional sliding-window request-rate cap per key (`--max-caller-rpm`, `429` + `Retry-After`) |
| `max_request_bytes` | `4194304` | Oversized HTTP bodies rejected at ASGI ingress (`--max-request-bytes`, `413`) |
| `allowed_hosts` | `None` | Optional outbound origin/URL-prefix allowlist for caller `host` / `judge_host` / eval & battery `profile` / distributed runs (`--allowed-host` / `--allowed-hosts`); non-matching targets get `403` |
| `allow_codegen` | `False` | Remote `codegen` execution disabled by default (`403` on API, `PermissionError` on worker) unless `--allow-codegen` is passed |

These cap how much *one server* will do at once. The per-caller bound is the
one that makes the others fair: a global limit alone is first-come-first-served,
so whoever submits first holds all sixteen slots and every other key gets `429`
until that work drains. Under `--no-auth` there is no credential distinguishing
callers, so the per-caller bound collapses into the global one.

## MCP server (`atomics mcp`)

`atomics mcp` is a proxy over a running API server, not a second implementation
of atomics. An MCP client is an LLM agent: a remote, automated caller. That is
the API's trust position, not the CLI's, so the MCP process holds no provider,
storage, or budget logic of its own. Every tool call is one authenticated HTTP
request, and the agent inherits the API-key, per-eval dollar ceiling, and
iteration/fixture bounds already documented above. See
[docs/MCP_SERVER.md](docs/MCP_SERVER.md).

- Serves on **stdio only**. The HTTP MCP transports would open a port that no
  MCP-layer credential guards while this process holds an API key with spend
  authority.
- The tool surface is bounded by the API. `sweep`, `stress`, and `soak`
  are endpoints with required `budget_usd` and hard caps (8 models / 3
  runs for sweep; c≤8 and 15s phases for stress; 300s and c≤4 for soak).
  No discover-everything flag. Hours-long soaks, contention, and `probe`
  stay CLI-only.
- `submit_run`, `submit_eval`, `submit_sweep`, `submit_battery`,
  `submit_stress`, `submit_soak`, `submit_distributed_run`, and
  `provider_test` are annotated as not read-only. The
  rest are annotated read-only.
- On stdio, stdout is the JSON-RPC channel. Status and logs go to stderr.

## Logging

Access logs record the correlation ID, a caller digest, method, path, status,
and duration. They deliberately omit query strings and request bodies, both of
which have carried API keys. Uvicorn's built-in access log is disabled for the
same reason — it writes the raw request line, query string included, which
would reintroduce the leak the middleware avoids.

Callers appear as a twelve-character SHA-256 prefix of their key, never the key.
Logs are read, shipped, and retained far more casually than credentials are, so
the identifier is stable enough to attribute activity and useless as a
credential.

A caller-supplied `X-Request-ID` is accepted only as `[A-Za-z0-9._-]{1,64}`.
Anything else is replaced with a generated ID, since an identifier containing
newlines or control characters can forge log entries. Control characters,
whitespace, and ANSI escape bytes in `request.method` and percent-decoded
`request.url.path` are percent-encoded before writing access log lines.

Note that prompts and responses are still persisted to SQLite unencrypted
(database and `.bak` files are created `0o600`), and eval runners log prompt
prefixes only at `DEBUG` (not `INFO`). Treat the results database and debug
logs as sensitive.

## Spend ceilings on eval suites

Benchmark runs have always been metered: `LoopEngine` builds a `RateBudgetGuard`
from the tier profile. Eval suites had no equivalent, which mattered because
`POST /api/v1/evals` is reachable by any holder of an API key and an adversarial
run with extra judges is the most expensive operation this tool performs.

Every eval provider is now wrapped in a guard that meters spend, hourly tokens,
requests per minute, and consecutive failures. The model under test and every
judge share **one** ceiling, so a run with `--extra-judges` cannot quietly cost
a multiple of what was asked for. Judge traffic is metered too — that is where
consensus scoring actually spends.

The two surfaces default differently, deliberately:

| Surface | Default | Why |
|---------|---------|-----|
| `POST /api/v1/evals` | Always metered, `$10` | The caller is remote and holds a shared key |
| `atomics <suite>` | No ceiling unless `--budget` | A local operator is spending their own money on a run they started |

An API caller may lower `budget_usd` but cannot remove it; `0` and negative
values are rejected with `422`, and the ceiling itself is capped at `$1000`.
When a run hits a ceiling it stops with `EvalBudgetExceededError` rather than
continuing to spend, and the job records that as the failure reason. Per-minute
request pressure is waited out instead, since it clears on its own.

Two limits worth stating plainly:

- `budget_usd` bounds a **single run**. To cap a caller's cumulative spend
  across submissions, pass `--max-caller-spend-usd` (or set
  `ServerSettings.max_spend_usd_per_caller`), which persists per-key spend in
  SQLite (`caller_spend` table, schema v23) across server restarts and job
  eviction and rejects further submissions or `provider-test` probes from that
  key with `429` once the ceiling is reached.
- A dollar ceiling only binds where calls cost money. Local providers (Ollama,
  vLLM, llama.cpp) report `$0.00`, so `budget_usd` and `--max-caller-spend-usd`
  never trip for them. To cap one key's share of a shared local GPU, pass
  `--max-caller-job-seconds` (or set `ServerSettings.max_job_seconds_per_caller`),
  which tracks cumulative in-process wall-clock job seconds per caller (including
  in-flight jobs and `provider-test` probes) and rejects further submissions from
  that key with `429` once the ceiling is reached.

## Generated code execution (codegen suite)

The `codegen` suite executes code written by the model under test. Remote
submission over `POST /api/v1/evals` and distributed `eval_request` is disabled
by default (`403` on `atomics server`, `PermissionError` on `atomics worker`)
unless `--allow-codegen` is passed at startup. When enabled (or invoked locally
on the CLI), each snippet runs in a child interpreter with:

- an environment stripped of provider credentials
- a temporary working directory, discarded afterwards
- address-space, CPU, file-size, and open-file-descriptor (`RLIMIT_NOFILE`) limits
- discarded child `stderr` (`DEVNULL`), so looping `print()` cannot buffer memory in the parent server
- `socket` calls blocked
- a wall-clock timeout that kills the whole process group, which also covers
  module-level statements

This is a real boundary but not a jail. It assumes a model producing incorrect
or careless code, not an adversary with a sandbox escape. Do not expose the
codegen suite to untrusted callers, and prefer running it in a container.

## LLM output rendering

LLM responses and judge rationale are escaped before Rich terminal rendering
to prevent markup injection (e.g., a model outputting `[bold red]FAKE[/]`).

## Error message persistence

Exception strings stored in the database (`error_message` columns), returned in
API error payloads (`GET /api/v1/models`, `/api/v1/ready`, job and worker
failures), or raised by `probe` HTTP connectors are sanitized via
`sanitize_error()` to redact Bearer/Basic/URL credentials, OpenAI/Anthropic
(`sk-*`), Groq (`gsk_*`), Gemini (`AIza*`), AWS (`AKIA*`/`ASIA*`), GitHub
(`ghp_*`, `github_pat_*`, `gho_*`, `ghu_*`, `ghs_*`, `ghr_*`), and Slack
(`xox*-*`) tokens plus Slack/Discord webhook capability URLs before persistence,
response serialization, and export.

## Evaluation evidence and exports

Adversarial, refusal, and code-review JSON exports contain raw model responses
and judge-call evidence, including visible response text, thinking text, the
effective text that was parsed, and sanitized error diagnostics. Refusal and
code-review persist the same canonical evidence in
`evaluation_results.result_json`. These fields can still contain prompts,
generated secrets, personal data, source code, or other sensitive content.

Treat evaluation exports and the Stoneburner metrics database as sensitive.
`init_db()` and schema migration `.bak` snapshots atomically pre-create files
with `O_NOFOLLOW` and `0o600` permissions before `sqlite3.connect` (refusing
symlinked database paths), `TokenStore.load()` ignores symlinked `auth.json`,
and `write_summary_json()` (`--json-out`) writes with `0o600` permissions; keep
directory access restricted to
trusted operators, and avoid committing or uploading exports to public systems.
Use `--no-save` when durable local evidence is unnecessary; this does not redact
explicit `--json-out` output.
