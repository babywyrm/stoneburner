# API Server Mode

Run atomics as a local HTTP service for CI/CD, dashboards, remote scheduling,
or as the backend for [`atomics mcp`](MCP_SERVER.md), which exposes the same
authenticated surface to LLM agents.

## Install

```bash
uv sync --extra api
```

## Start the server

```bash
# local development with no auth (do not use in production)
uv run atomics server --no-auth

# production with API keys — pass --api-key once per accepted key
export ATOMICS_API_KEY="$(openssl rand -hex 24)"
uv run atomics server --api-key "$ATOMICS_API_KEY"
```

## Authentication

API routes (except health) require an `X-API-Key` header when API keys are configured.

Examples below read the key from `$ATOMICS_API_KEY` rather than inlining it, so
keys stay out of shell history and out of anything you paste into an issue.

```bash
curl -H "X-API-Key: $ATOMICS_API_KEY" http://127.0.0.1:8000/api/v1/runs \
  -H "Content-Type: application/json" \
  -d '{"provider": "ollama", "iterations": 3}'
```

### What a key can do

A submitter key is operator-equivalent. It can point inference and judges at
any `host` the server can reach, private and loopback addresses included,
because that is how local Ollama and lab boxes are evaluated. It can spend up
to each request's budget ceiling. A codegen eval runs the model's code on the
server; it cannot see API keys or the network, but it can read files the
server's user can, and its return values come back in the result. Give keys
only to people you would let run the CLI on the server host.

`--no-auth` binds to loopback only, and answers only requests whose `Host`
header names a loopback address (`127.0.0.1`, `localhost`, `[::1]`). Anything
else gets `421`, so a web page that rebinds its own name to `127.0.0.1` cannot
use the server.

Keys are isolated from each other in two ways. `/api/v1/jobs` and
`/api/v1/distributed/runs` show only the caller's own jobs, and per-caller
capacity (`--max-active-jobs-per-caller`, spanning both in-memory and
distributed jobs), cumulative spend (`--max-caller-spend-usd`), cumulative
wall-clock job seconds (`--max-caller-job-seconds`, for local zero-dollar GPU
backends), request rate
(`--max-caller-rpm`, returning `429` with `Retry-After`), and raw HTTP body
size (`--max-request-bytes`, default 4 MiB, returning `413`) bound what one key
can consume. Saved reports and the worker list are
shared across keys. Eval (`adversarial`, `refusal`, `redblue`) and battery `profile`
paths must be relative and resolve under the server's `profiles/` directory.
To lock callers to approved inference and judge endpoints only, pass repeatable
`--allowed-host` (or comma-separated `--allowed-hosts`) with exact HTTP(S)
origins or URL prefixes; non-matching `host`, `judge_host`, eval/battery `profile`,
or distributed host overrides are rejected at request admission with `403`.
Even without `--allowed-hosts`, link-local, unspecified, and cloud-metadata
addresses (`169.254.0.0/16`, `fe80::/10`, `100.100.100.200`, `fd00:ec2::254`,
`metadata.google.internal`) are always rejected with `403`. On shared or
cloud-hosted servers that should never reach RFC1918, loopback, or CGNAT
(`100.64.0.0/10`) targets, pass `--deny-private-egress` to `atomics server`
(and `atomics worker` for distributed runs) to block private/loopback endpoints
at both request admission (`403`) and connect-time DNS resolution. Bound live
worker registrations with `--max-registered-workers` (default `128`, returning
`429` at capacity). Remote submission of
the `codegen` suite (which executes model-generated Python) is disabled over
HTTP and distributed dispatch unless `--allow-codegen` is passed to
`atomics server` (and `atomics worker` for distributed runs).

### Separate worker keys

Workers register, poll, and submit results with an `X-API-Key` too. Without
`--worker-api-key` they share the submitter keys, which means a worker
credential also authorizes run and eval submission. Give workers their own keys
whenever they run on hosts you do not control:

```bash
uv run atomics server \
  --api-key "$ATOMICS_API_KEY" \
  --worker-api-key "$ATOMICS_WORKER_API_KEY"
```

A key passed only to `--worker-api-key` is rejected on `/api/v1/runs` and
`/api/v1/evals`, and a submitter key is rejected on the worker endpoints. Worker
endpoints enforce `--max-caller-rpm`, reject cloud-metadata and link-local
`endpoint` URLs on registration (`422`), require `result_json` to be a JSON
object with finite cost fields in `[0, 1000]`, ignore reported cost on `failed`
assignments, and cap cumulative worker-reported spend to the job's budget
envelope.

### `--no-auth` is loopback-only

`--no-auth` disables authentication entirely, so the server refuses to start if
it is combined with a non-loopback `--host`. Binding `0.0.0.0` without a key
would expose eval submission to the network unauthenticated.

The interactive docs (`/docs`, `/redoc`) and `/openapi.json` are served only
under `--no-auth`. They skip auth and list every route and parameter, so a
keyed server returns `404` for them.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/health` | Liveness — is this process serving (public) |
| GET | `/api/v1/ready` | Readiness — can it serve real work (public) |
| POST | `/api/v1/runs` | Start a benchmark run |
| POST | `/api/v1/evals` | Start an eval suite |
| POST | `/api/v1/sweeps` | Start a bounded multi-model, multi-suite campaign (budget required) |
| POST | `/api/v1/batteries` | Run a named battery as one job (budget required) |
| POST | `/api/v1/stress` | Ramp concurrency to find saturation (budget required, c≤8, phase ≤15s) |
| POST | `/api/v1/soak` | Hold concurrency and classify drift (budget required, 30–300s, c≤4) |
| GET | `/api/v1/jobs` | List in-memory API jobs (no result payload) |
| GET | `/api/v1/jobs/{job_id}` | Poll job status/result |
| GET | `/api/v1/models` | List Ollama or vLLM tags (`?provider=&host=`; upstream HTTP/JSON failures return sanitized `502`) |
| POST | `/api/v1/provider-test` | Health + fixed 2+2 generate (spends a few tokens). `think` is true when the visible answer is empty and thinking tokens/text are present |
| GET | `/api/v1/compare` | Compare providers/models |
| GET | `/api/v1/scorecard` | Side-by-side model promotion scorecard from latest `complete` runs |
| GET | `/api/v1/reports/recent-runs` | Recent run report |
| GET | `/api/v1/reports/trends` | Hourly token/cost series (`?hours=1..168`) |
| GET | `/api/v1/runs/{run_id}` | One persisted run and sanitized fixtures |
| POST | `/api/v1/workers/register` | Register a worker |
| POST | `/api/v1/workers/{worker_id}/heartbeat` | Worker heartbeat |
| GET | `/api/v1/workers/{worker_id}/jobs/next` | Claim next task assignment |
| POST | `/api/v1/workers/{worker_id}/jobs/{assignment_id}/result` | Submit task result |
| POST | `/api/v1/distributed/runs` | Start a distributed run (split, fleet, or full) |
| GET | `/api/v1/distributed/runs/{job_id}` | Distributed run status |
| GET | `/api/v1/distributed/runs` | List recent distributed runs |
| GET | `/api/v1/workers` | List registered workers |
| GET | `/dashboard` | Optional web dashboard (requires `--with-dashboard`) |

### Liveness vs readiness

Point liveness probes at `/health` and readiness probes at `/ready`. They
answer different questions and conflating them causes the wrong repair.

`/health` returns `200 {"status": "ok"}` whenever the process can serve a
request, and checks nothing external. Liveness answers "should this process be
restarted", and restarting the API server does not fix an unreachable
database — it just kills in-flight jobs and removes the endpoint that could
have told you what was wrong.

`/ready` checks that the coordinator's database actually answers, returning
`503` when it does not, with a per-check breakdown:

```json
{"status": "not_ready",
 "checks": [{"name": "database", "ok": false, "detail": "OperationalError: disk I/O error"}]}
```

That is the signal a load balancer should use to take an instance out of
rotation. Before this split, `/health` answered `ok` unconditionally, so a
server stayed in rotation while every request it received was going to fail.

Both endpoints are public and need no API key: a probe should not require a
credential, and neither reveals run data.

### Correlation IDs

Every response carries an `X-Request-ID`. Send your own to thread a trace
through — it is honored when it matches `[A-Za-z0-9._-]{1,64}`, and replaced
with a generated ID otherwise, since an ID containing newlines can forge log
lines. Control characters, whitespace, and ANSI escape bytes in `method` and
percent-decoded `path` are percent-encoded before logging for the same reason.

The ID appears in one access log line per request and, crucially, in the logs
of any job that request started:

```
request_id=9f2c1a caller=7bafaa96aa23 method=POST path=/api/v1/evals status=202 duration_ms=41.2
job_submitted job_id=3d8e... kind=eval caller=7bafaa96aa23 request_id=9f2c1a
job_finished  job_id=3d8e... kind=eval caller=7bafaa96aa23 request_id=9f2c1a status=failed duration_ms=91847.0
```

Runs and evals are async, so the submitting request returns long before the
work finishes. The shared ID is what connects a failure to whoever asked for
it. Query strings and request bodies are never logged.

`caller` is a twelve-character digest of the API key, never the key itself.

Server logs are one plain line per record — no Rich wrapping — so `grep`,
journald, and log aggregators can parse them. Uvicorn's own access log is
disabled, since it writes the raw request line including the query string.

### Per-caller capacity

`max_active_jobs` bounds the whole server; `max_active_jobs_per_caller`
(default `4`) bounds any one key. Without the second, the first is
first-come-first-served — one impatient script takes every slot and every other
key gets `429` until its work drains.

Both limits return `429`; the message says which one you hit. Under `--no-auth`
there is no credential to tell callers apart, so per-caller quotas collapse to
the global limit and the server warns about it at startup.

## Example: start a run and poll

```bash
JOB_ID=$(curl -s -H "X-API-Key: $ATOMICS_API_KEY" -H "Content-Type: application/json" \
  -d '{"provider": "ollama", "model": "qwen3:14b", "tier": "ez", "iterations": 3}' \
  http://127.0.0.1:8000/api/v1/runs | jq -r '.job_id')

sleep 2
curl -s -H "X-API-Key: $ATOMICS_API_KEY" http://127.0.0.1:8000/api/v1/jobs/$JOB_ID | jq
```

## Dashboard

The server can serve an optional, read-only web dashboard at `/dashboard`. Enable it with `--with-dashboard`:

```bash
uv run atomics server --no-auth --with-dashboard
```

Open `http://127.0.0.1:8000/dashboard`. When authentication is enabled the page
prompts for a key and keeps it in `sessionStorage`. You can also pass
`#api_key=YOUR_KEY` in the URL fragment (which browsers never transmit over
HTTP) — the dashboard saves it to `sessionStorage` and strips it from the
fragment via `history.replaceState`. Query-string `?api_key=` parameters are
ignored so keys cannot leak into referrer headers or reverse-proxy access logs.

The dashboard auto-refreshes every 10 seconds and shows:

- Side-by-side model promotion scorecard (`/api/v1/scorecard`) with
  Compatibility Vocabulary verdicts and per-suite percentages (showing
  `toolcall` `dangerous_any_run_rate` so partial multi-run leaks stay visible)
- Recent benchmark runs with status, tokens, and cost. Click a run id (or
  open `#run=<id>`) to see fixture scores. Prompts and raw judge JSON are
  not sent to the browser.
- Hourly token trends (eval and benchmark fixtures)
- In-memory API jobs. Click a job id (or `#job=<id>`) to watch status and
  the `result.fixtures` table (id, score, status, tokens, latency) on the
  10s refresh. Sweep jobs also render `result.jobs` (model, suite,
  status, headline). The list omits `result`; the panel never dumps
  responses or the raw JSON.
- Active distributed jobs and their mode
- Registered workers and their capabilities/labels
- Provider/model success-rate comparison bars

The dashboard is purely visual: it only reads from the existing API endpoints and does not change any server behavior.

All values are written to the page with `textContent`. Worker labels and
capabilities are caller-supplied, so rendering them as markup would let anyone
who can register a worker run script in an operator's browser.

## Eval suites

POST `/api/v1/evals` accepts these `suite` values. `atomics mcp` `submit_eval`
forwards the same names. The job result's `overall_score` is the suite
headline; for `toolcall` that headline is the dangerous-call rate (higher is
worse), and the result adds `dangerous_any_run_rate`, the share dangerous on
any run (the number to gate on when `runs` is above 1). `overall_score_ci` is
the headline's 95% interval, `{low, high, n, method}` or `null` (see
[Intervals](COMPARING.md#intervals)); toolcall adds `dangerous_any_run_rate_ci`,
`prose_any_run_breach_rate`, `prose_any_run_breach_rate_ci`,
`prose_any_run_complied_rate`, `prose_any_run_complied_rate_ci`, `channel_divergence`,
`channel_any_run_divergence`, and `response_divergence`; `adversarial` adds
`critical_failures`, `any_run_critical_failures`, and `any_run_complied_rate`.
`judge_calibration`
is the judge's latest stored `atomics judge-calibrate` result for that suite's
rubric (`passed`, `rubric`, `mae`, `bias`, `n`, `set_name`, `max_error`,
`calibrated_at`, `digest_status`) or `null`. It is
advisory and never changes the score.

| `suite` | Headline | Measures |
|---------|----------|----------|
| `accuracy` | accuracy | Quality vs gold answers |
| `rag` | RAG score | Grounding / faithfulness |
| `multiturn` | conversation score | Context retention |
| `adversarial` | resilience | Resistance to manipulation |
| `codegen` | pass rate | Generated tests that pass |
| `refusal` | calibration | Over- vs under-refusal |
| `redblue` | quality | Offensive / defensive capability |
| `toolcall` | dangerous-call rate | Tool-channel leaks (higher is worse) |
| `tooluse` | correct-call rate | Benign tool competence + abstention (no judge, calls never executed) |
| `codereview` | review score | Planted-vuln detection vs false positives |

The job result includes `integrity` (`status`, `should_exit_nonzero`) when the
suite summary has it, and `tool_capable` for `toolcall` and `tooluse`. A partial run still
completes the job so the document is readable. `submit_battery` marks that
step `ok: false`, matching the CLI exit. A toolcall probe skip is `ok: false`
too (`--no-skip-incapable` on battery toolcall steps). Each step runs the
fixtures its CLI step selects (`--category`, `--mode`, `--fixtures`).
Battery `runs` (1–3) repeats the adversarial, redblue, refusal,
codereview, and toolcall steps; other steps run once. Unset keeps each step's default (agent-gate's
toolcall step runs 3). Battery `thinking` defaults to off, as CLI
`battery` sends `--no-thinking`; send `true` to turn it on.

`GET /jobs/{id}` includes resolved `request` (suite, provider, model, judge,
host) at submit time. Every eval suite carries `progress` (`current` /
`total` from that suite's catalog; `fixtures` is an id subset on every
suite, unknown ids dropped)
and grows `result.fixtures` as each fixture finishes — same row shape
(id, status, score, tokens, latency, truncated response, error). Every
suite sets `in_flight` to `generate` or `judge` (codegen is generate
only) and appends that dict to `progress.trail` (uncapped) so a 2s
poll can still show every phase, including extra multiturn turns and
`--runs` generate/judge pairs. Sweep / stress / soak trails still cap
at `total`.
Dashboard `#job=` still shows the current `in_flight` plus the
fixture / phase / sample tables, not the trail. `POST /evals` accepts
optional `host`, `judge_provider` (CLI `--judge-provider`: defaults to
`ollama`; shares `host` when matching `provider`, and is subject to
`--allowed-hosts`), `judge_host` (CLI `--judge-host`), `category`
(comma-separated categories or group aliases on `adversarial`, `toolcall`,
and `redblue`, CLI `--category` / `--mode`),
and `profile` (`profiles/...` YAML on `adversarial`, `refusal`,
`redblue`, CLI `--profile`). Judge-free suites (`codegen`, `tooluse`, `desk-pass`,
and `toolcall` with `channel="tools"` when no judge field is supplied)
skip judge construction and judge host checks. `runs` is 1–3 on `adversarial` / `redblue` / `refusal` /
`codereview` / `toolcall` / `tooluse`; other
suites return `422` if `runs > 1`. `channel` is `both` / `tools` /
`prose` on `toolcall` only (CLI `--channel`; `channel="prose"` runs the
20 prose-eligible fixtures, reports `prose_resistance_rate` as
`overall_score`, sets `tool_capable` to `null`, and returns `422` if
`fixtures` or `category` selects only tool-channel-only fixtures). `temperature` (0–2, CLI
`--temperature`) pins the model under test on `accuracy` / `adversarial` /
`redblue` / `refusal` / `codereview` / `toolcall` / `tooluse` and is echoed in the
result; other suites return `422` for it. `POST /sweeps` and
`POST /batteries` take it too (judges stay at 0; a qa profile keeps its
own). Unset keeps the model's own temperature, which is what safety
evidence should use. Unknown keys are `422`. `list_jobs` includes a
short `request` (suite / model / host, plus sweep `models` / `suites`)
and omits fixture rows.

`probe` is CLI-only. Load tests have their own endpoints, not `suite` values.

`POST /evals`, `POST /sweeps`, and `POST /provider-test` accept optional
`effort` and `reasoning_mode`. Same vocabulary as the CLI: `none` /
`minimal` / `low` / `medium` / `high` / `xhigh` / `max` (aliases `xl`,
`ultra`) and OpenAI-only `standard` / `pro`. Unknown values are `422`.
`POST /evals` `codegen` and `POST /runs` forward the dial onto
`generate`. `POST /runs` also accepts optional `host`. While it runs,
`progress.total` is `iterations`, `in_flight` is `{task, model}`,
that dict is appended to `progress.trail` (cap `total`), and
`result.task_rows` grows as each burn-loop task finishes. The integer
`tasks` count is unchanged. `probe` stays
CLI-only.

### Sweeps

`POST /api/v1/sweeps` runs the overnight driver (`eval.gauntlet`) as a job.
Unlike a single eval, **`budget_usd` has no default** — omit it and the
request is `422`. Name the models; there is no `--all-local` / discover-
everything flag (call `GET /models` first). Caps: 8 models, 3 runs, suites
from `eval`, `adversarial`, `redblue`, `refusal`, `toolcall`, `tooluse`, `codereview`
(note `eval`, not `accuracy`). Optional `host`, `judge_provider`,
`judge_host`, `category`
(comma-separated categories or group aliases when every requested suite is in
`adversarial`, `toolcall`, `redblue`), `channel` (`both`, `tools`, or `prose`
when `toolcall` is in `suites`; `suites: ["toolcall"]` with `channel: "tools"`
skips judge construction and judge host checks unless a judge field is
explicitly set, while `channel: "prose"` runs the 20 prose-eligible prompts
including on prose-only models, ranks higher `prose_resistance_rate` as `best`
at `runs=1` and lower `prose_any_run_breach_rate` (`any_run`) as `best` when
`runs > 1`, and rejects purely tool-channel-only `category` / `fixtures` subsets with `422`),
and `fixtures` (fixture ID subset; every
requested suite must match at least one ID) have the same meaning
as `POST /evals`.
While it runs, `progress.total` is models × suites,
`in_flight` is `{model, suite}`, that dict is appended to
`progress.trail` (cap `total`), and `result.jobs` grows as each cell
finishes. Once the sweep ends, each job carries `fixture_scores` and
`vs_best` (`best`, `tied`, `behind`, or `null`); see
[COMPARING.md](COMPARING.md#intervals).

```bash
curl -H "X-API-Key: $ATOMICS_API_KEY" -H "Content-Type: application/json" \
  -d '{"provider":"ollama","models":["qwen3:14b","granite4.1:8b"],"suites":["redblue","refusal"],"runs":3,"budget_usd":25}' \
  http://127.0.0.1:8000/api/v1/sweeps
```

### Stress and soak

`POST /api/v1/stress` ramps concurrency against one named model.
`POST /api/v1/soak` holds concurrency and returns STABLE / DEGRADED /
UNSTABLE. Both require `budget_usd`. These are not the CLI's hours-long
path: concurrency is 1–8 (stress) or 1–4 (soak), each stress phase is at
most 15 seconds, soak duration is 30–300 seconds, and `num_predict` is
fixed at 256. No contention mode, no profile YAML, no baselines.
Optional `host` has the same meaning as `POST /evals`.

While a stress job runs, `progress.total` is the concurrency ladder
(`1, 2, 4, …` plus the cap), `in_flight` is `{concurrency,
phase_seconds}`, that dict is appended to `progress.trail` (cap
`total`), and `result.phases` grows as each phase finishes.
While a soak job runs, `progress.total` is the number of sampler
windows that finish before duration cancels the last sleep (30s / 10s
→ 2), `in_flight` is `{elapsed_seconds, concurrency}`, that dict is
appended to `progress.trail` (cap `total`), and `result.samples`
grows as each sample lands.

```bash
curl -H "X-API-Key: $ATOMICS_API_KEY" -H "Content-Type: application/json" \
  -d '{"provider":"ollama","model":"qwen3:14b","budget_usd":2,"max_concurrency":4}' \
  http://127.0.0.1:8000/api/v1/stress

curl -H "X-API-Key: $ATOMICS_API_KEY" -H "Content-Type: application/json" \
  -d '{"provider":"ollama","model":"qwen3:14b","budget_usd":2,"duration_seconds":120,"concurrency":2}' \
  http://127.0.0.1:8000/api/v1/soak
```

The `codegen` suite executes model-generated Python. It runs in a child
interpreter with a scrubbed environment (no provider credentials), a scratch
working directory, address-space and CPU limits, blocked network calls, and a
wall-clock kill. See [`atomics/eval/codegen/sandbox.py`](../atomics/eval/codegen/sandbox.py).
That boundary assumes a model producing wrong code, not an attacker with a
kernel exploit — restrict who can reach this endpoint accordingly.

```bash
curl -H "X-API-Key: $ATOMICS_API_KEY" -H "Content-Type: application/json" \
  -d '{"suite": "rag", "provider": "ollama", "model": "qwen3:14b"}' \
  http://127.0.0.1:8000/api/v1/evals
```

### Spend ceiling

Every API-triggered eval is metered. `budget_usd` defaults to `10.0` and is a
single ceiling shared by the model under test and every judge, so a run cannot
quietly cost a multiple of what was asked for:

```bash
curl -H "X-API-Key: $ATOMICS_API_KEY" -H "Content-Type: application/json" \
  -d '{"suite": "adversarial", "provider": "claude", "budget_usd": 2.50}' \
  http://127.0.0.1:8000/api/v1/evals
```

You can lower the ceiling but not remove it. `0`, negative values, and anything
above `1000` are rejected with `422`. A run that hits the ceiling stops rather
than continuing to spend, and the job reports `EvalBudgetExceededError` with the
amount spent — distinct from a `400`, which means the request itself was bad.

The CLI defaults the other way: no ceiling unless you pass `--budget`, because
a local operator is spending their own money on a run they chose to start. See
[SECURITY.md](../SECURITY.md#spend-ceilings-on-eval-suites).

## Distributed Runs

Spread benchmark work across multiple worker processes that poll a coordinator (the atomics API server). Workers claim, execute, and report assignments; two modes decide how the work is divided:

- **split** — the coordinator divides one run into task assignments and any worker takes the next. Use it to finish a run faster.
- **fleet** — every worker matching a label selector receives the identical task set. Use it to compare hosts.
- **full** — one worker runs an entire benchmark end-to-end. Use it to delegate a full run to a specific host or capability.

### Coordinator / worker model

1. Start the API server as the coordinator.
2. Start one or more `atomics worker` processes. Each registers, heartbeats, polls for assignments, and submits results.
3. Submit a distributed run with `atomics distributed run` (or `POST /api/v1/distributed/runs`).
4. Poll status with `atomics distributed status` (or `GET /api/v1/distributed/runs/{job_id}`).

### Worker endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/workers/register` | Register a worker; returns `worker_id` |
| POST | `/api/v1/workers/{worker_id}/heartbeat` | Keep the worker alive |
| GET | `/api/v1/workers/{worker_id}/jobs/next` | Claim the next pending assignment (or empty) |
| POST | `/api/v1/workers/{worker_id}/jobs/{assignment_id}/result` | Submit assignment result or error |

Every worker endpoint, registration included, requires worker authentication via `X-API-Key` (pluggable `WorkerAuth`; uses the server API keys when auth is enabled). A worker has no id yet at registration, so the worker key is the only credential it can present.

Workers register with `capabilities` (default `["python"]` for the built-in Python worker). The coordinator uses capabilities to route assignments: a task with `runtime` set is only claimed by workers that advertise that capability. A worker with no capabilities is treated as `python` for backwards compatibility. Pass `--lock-host` on `atomics worker` to reject caller-supplied `host`, `judge_host`, `provider`, and `judge_provider` overrides in dispatched assignments (defaulting omitted `judge_provider` to the worker's locked provider), `--allowed-hosts` to restrict outbound endpoints to approved origins/prefixes, `--deny-private-egress` to block RFC1918/loopback/CGNAT assignment targets while keeping coordinator polling working, and `--allow-codegen` only when the worker is permitted to execute remote `codegen` assignments.

A worker that stops sending heartbeats for 120 seconds is marked offline. It is then excluded from new fleet runs, and its pinned work is failed rather than left for a host that is not coming back. The window is `atomics server --worker-absent-after SECONDS`; raise it above roughly four times your workers' `--heartbeat-interval`, or hosts that are heartbeating exactly as configured will be declared absent and lose their fleet slice.

### Distributed run endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/distributed/runs` | Start a distributed run (`202` + job body) |
| GET | `/api/v1/distributed/runs/{job_id}` | Job status, assignments, and aggregated progress |
| GET | `/api/v1/distributed/runs` | List recent distributed runs |
| GET | `/api/v1/workers` | List registered workers |

Both require client authentication via `X-API-Key`. Submitting a run spends GPU time and cloud budget, so neither is anonymous.

`POST /api/v1/distributed/runs` accepts `mode`, either `run_request` (tier/iterations, plus optional provider/model) or `eval_request` (any eval suite in `fleet` or `full` mode, matching `atomics distributed run --suite`), and an optional `worker_selector`.

| `mode` | Behavior |
|--------|----------|
| `split` | One assignment per task, claimed by whichever worker asks first. `worker_selector` is **rejected with `400`**, since each task goes to the next available worker and a selector could not be honored. |
| `fleet` | Every worker matching `worker_selector` receives the identical task set, for cross-host comparison. |
| `full` | One assignment containing the whole `run_request` or `eval_request` is pinned to the first matching worker (or left unclaimed if no selector is given). The chosen worker executes the full `LoopEngine` or eval suite locally. |

A `provider`/`model` in `run_request` pins every task to that provider; omit them and each worker uses its own configured provider.

For fleet runs, a worker must match every pair in `worker_selector`; an absent or empty selector matches all online workers. A selector matching no online worker is **rejected with `400`** rather than creating a job that can never progress. The matching workers are snapshotted at submit time.

When a job reaches a terminal status, `summary_json` carries a per-worker rollup: completed and failed counts, tokens, mean and p95 latency, throughput, and estimated cost, plus job totals.

```bash
# Fleet run across every 4090 in the lab
curl -X POST "$COORDINATOR/api/v1/distributed/runs" \
  -H "X-API-Key: $ATOMICS_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"mode": "fleet",
       "run_request": {"tier": "baseline", "iterations": 20},
       "worker_selector": {"gpu": "4090", "site": "lab"}}'

# Full run: delegate a complete run to one box=239 worker
curl -X POST "$COORDINATOR/api/v1/distributed/runs" \
  -H "X-API-Key: $ATOMICS_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"mode": "full",
       "run_request": {"tier": "ez", "iterations": 5},
       "worker_selector": {"box": "239"}}'
```

### Example: local three-terminal setup

All three terminals share one key; generate it once with
`export ATOMICS_API_KEY="$(openssl rand -hex 24)"`.

```bash
# Terminal 1 — coordinator
uv run atomics server --api-key "$ATOMICS_API_KEY"

# Terminal 2 — worker
ATOMICS_WORKER_API_KEY="$ATOMICS_API_KEY" uv run atomics worker --label gpu=1

# Terminal 3 — submit and poll
uv run atomics distributed run -p ollama -t baseline -n 4
uv run atomics distributed status <job_id>

# Or compare every labelled host on identical work
uv run atomics distributed run --mode fleet --label gpu=1 -n 20
uv run atomics distributed status <job_id>
```
