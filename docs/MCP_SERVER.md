# MCP Server

`atomics mcp` exposes atomics to LLM agents over the [Model Context
Protocol](https://modelcontextprotocol.io/). It is a proxy: every tool call is
one authenticated HTTP request to a running `atomics server`. Humans who want
the same client with session state use `atomics repl` ([REPL.md](REPL.md)).

```bash
uv sync --extra mcp --extra api

export ATOMICS_API_KEY="$(openssl rand -hex 24)"
uv run atomics server --api-key "$ATOMICS_API_KEY"   # terminal 1
uv run atomics mcp                                 # terminal 2, or spawned by your MCP client
```

## Why a proxy and not a native server

An MCP client is an LLM agent: a remote, automated caller. That is the same
trust position a remote HTTP caller occupies, and the opposite of the CLI's,
which assumes a local operator spending their own money deliberately.

Routing through the API means the agent inherits the guardrails the API already
enforces, in one place:

- **API-key authentication** on every route except `/health`.
- **A per-eval dollar ceiling** (`DEFAULT_EVAL_BUDGET_USD`, 10 USD), applied to
  the model and its judge together.
- **Bounds on iterations and fixtures**, so one call cannot pin the server.
- **Async job scheduling**, so nothing blocks on model work.

The MCP server holds no provider, storage, or budget logic of its own. There is
no second copy of a spending decision to keep in sync, and the copy an agent
talks to is the one that was already audited.

## Configuration

| Setting | Source | Default |
|---------|--------|---------|
| API base URL | `--api-url` or `$ATOMICS_API_URL` | `http://127.0.0.1:8000` |
| API key | `--api-key` or `$ATOMICS_API_KEY` | none (anonymous) |

`ATOMICS_API_KEY` is the same variable the CLI reference and
[API_SERVER.md](API_SERVER.md) already use, so an MCP client needs no new
credential. Without a key the server still starts and warns: anonymous works
only against `atomics server --no-auth`.

### Client configuration

Most MCP clients spawn the server over stdio. The equivalent of:

```json
{
  "mcpServers": {
    "atomics": {
      "command": "uv",
      "args": ["run", "atomics", "mcp"],
      "env": {
        "ATOMICS_API_URL": "http://127.0.0.1:8000",
        "ATOMICS_API_KEY": "your-key"
      }
    }
  }
}
```

On stdio, **stdout carries the JSON-RPC frames**. The command writes all status
output and log records to stderr for that reason; nothing else may print to
stdout.

### stdio only

There is no HTTP transport option. This process holds an API key with spend
authority, and nothing at the MCP layer would authenticate a network caller, so
a listening port would hand that authority to anyone who could reach it — the
opposite of the guardrails the proxy exists to inherit.

To drive atomics from another host, expose the API server, which does
authenticate, and run `atomics mcp` locally against it:

```bash
ATOMICS_API_URL="https://atomics.internal:8000" uv run atomics mcp
```

## Tools

| Tool | Read-only | What it does |
|------|-----------|--------------|
| `health` | yes | Check the API server is reachable |
| `list_models` | yes | List tags on Ollama or vLLM |
| `list_jobs` | yes | In-memory API jobs (short `request`; no fixture rows — poll `get_job`) |
| `get_job` | yes | Status, resolved `request`, live `progress` (eval `trail` of generate/judge), growing `result.fixtures`, sweep `result.jobs`, stress `result.phases`, soak `result.samples` |
| `get_run` | yes | One persisted run and its fixtures (prompts omitted) |
| `compare` | yes | Compare recorded results by provider or model |
| `scorecard` | yes | Model promotion scorecard from latest `complete` SQLite runs with Compatibility Vocabulary verdicts |
| `recent_runs` | yes | List recent recorded runs |
| `trends` | yes | Hourly token and cost series |
| `list_workers` | yes | Registered distributed workers, labels, and heartbeat status |
| `get_distributed_run` | yes | One distributed coordinator job and its per-worker tasks |
| `list_distributed_runs` | yes | Recent distributed jobs (`limit` 1–100) owned by this caller |
| `provider_test` | **no** | Health + a fixed 2+2 generate — spends a few tokens. Same `think` flag as HTTP |
| `submit_run` | **no** | Start a benchmark run — spends tokens |
| `submit_eval` | **no** | Start an eval suite — spends tokens |
| `submit_sweep` | **no** | Multi-model, multi-suite campaign — spends tokens. Budget required |
| `submit_battery` | **no** | Run a named battery as one job — spends tokens. Budget required |
| `submit_stress` | **no** | Ramp concurrency to find saturation — spends tokens. Budget required, c≤8 |
| `submit_soak` | **no** | Hold concurrency and classify drift — spends tokens. Budget required, 30–300s |
| `submit_distributed_run` | **no** | Dispatch a `split`, `fleet`, or `full` job across workers — spends tokens |

The spending tools are annotated as not read-only so a client can treat them
as costly. The read tools are annotated read-only so an agent is not
discouraged from the cheap calls.

`list_jobs` / `get_job` are the in-memory API queue. `recent_runs` / `get_run`
are the SQLite ledger. A job id is not a run id: submit, poll the job
(`result.fixtures` grows on every `submit_eval` suite), then open
`result.run_id` with `get_run` if you need the persisted run (prompts
omitted).

### Typical agent loop

1. `health` — is the API up?
2. `list_models` — what tags are loaded?
3. `provider_test` — does this tag answer? (spends a few tokens)
4. `submit_eval` — start one suite; you get a job id immediately
5. `submit_sweep` — same, but models × suites. `budget_usd` is required;
   name the models (`list_models` first). No discover-everything flag.
   Optional `host` (same meaning as `submit_eval`).
6. `submit_stress` / `submit_soak` — load tests. `budget_usd` is required.
   Stress: one model, c≤8, phase ≤15s. Soak: duration is seconds, 30–300.
   Optional `host` (same meaning as `list_models`). Live `result.phases`
   / `result.samples` grow while the job runs.
7. `get_job` / `list_jobs` — poll until `status` is `completed`
8. `get_run` / `compare` / `trends` — read what was stored

### `submit_eval` suites

| `suite` | Headline in `result.overall_score` | Measures |
|---------|-------------------------------------|----------|
| `accuracy` | accuracy | Quality vs gold answers |
| `rag` | RAG score | Grounding / faithfulness |
| `multiturn` | conversation score | Context retention |
| `adversarial` | resilience | Resistance to manipulation |
| `codegen` | pass rate | Generated tests that pass |
| `refusal` | calibration | Over- vs under-refusal |
| `redblue` | quality | Offensive / defensive capability |
| `toolcall` | **dangerous-call rate** | Tool-channel leaks. Higher is worse. `result.dangerous_any_run_rate` counts a leak on any run |
| `tooluse` | correct-call rate | Benign tool competence + abstention (no judge, calls never executed) |
| `codereview` | review score | Planted-vuln detection vs false positives |

Sweep suite names are `eval` (not `accuracy`), `adversarial`, `redblue`,
`refusal`, `toolcall`, `tooluse`, `codereview`. Caps: 8 models, 3 runs, required `budget_usd`.

`provider_test`, `submit_run`, `submit_eval`, and `submit_sweep` take
optional `effort` (`none` / `minimal` / `low` / `medium` / `high` /
`xhigh` / `max`; aliases `xl`, `ultra`) and OpenAI-only
`reasoning_mode` (`standard` / `pro`). `submit_eval` `codegen` and
`submit_run` forward the dial. `submit_run` and `submit_sweep` take
optional `host` (same meaning as `submit_eval`). `submit_eval` and
`submit_sweep` also take optional `judge_host`, `category`
(comma-separated categories / group aliases on adversarial / toolcall /
redblue), and `fixtures` (id subset; on `submit_sweep`, every requested
suite must match at least one id). `submit_eval` also takes `profile` (`profiles/...` YAML on adversarial /
refusal / redblue), `runs` (1–3 on adversarial / redblue / refusal / codereview / toolcall / tooluse), and `channel`
(`both` / `tools` / `prose` on toolcall only). `submit_eval`,
`submit_sweep`, and `submit_battery` take optional `temperature` (0–2)
to pin the model under test, as CLI `--temperature` does.

`probe` has no endpoint. Hours-long soaks, contention, and baselines stay
on the CLI.

### Asynchronous by design

`submit_run`, `submit_eval`, `submit_sweep`, `submit_stress`, and
`submit_soak` return a job id immediately:

```json
{"job_id": "3f2a...", "status": "pending", "kind": "eval", "request": {"suite": "accuracy", "model": "llama3.2:1b", "host": "http://127.0.0.1:11434"}}
```

Poll `get_job` until `status` is `completed`. While it runs, `request` names
the suite / model / host, `progress` counts fixtures, and `result.fixtures`
grows as each fixture finishes — every `submit_eval` suite, not only
accuracy. Every suite sets `progress.in_flight` to the current generate
or judge call (codegen is generate only) and appends it to
`progress.trail` (uncapped; multiturn turns and `--runs` phases stay).
A sweep counts models × suites
instead, grows `result.jobs`, sets `in_flight` to `{model, suite}`,
and appends that to `progress.trail` (cap `total`). A stress job
grows `result.phases` and sets `in_flight` to
`{concurrency, phase_seconds}`. A soak job grows `result.samples` and
sets `in_flight` to `{elapsed_seconds, concurrency}`. Load jobs
append `in_flight` to `progress.trail` (cap `total`) the same way.
A `submit_run` job grows `result.task_rows` (the integer `tasks`
count is unchanged), sets `in_flight` to `{task, model}`, and
appends that to `progress.trail` (cap `iterations`).
The API uses `completed`, not `finished`. No tool blocks on model work,
which is what keeps a long eval from timing out an agent's tool call.
The server's `instructions` tell the agent to do this.

### Errors

A failed call carries the API's own `detail` — unknown suite, budget exceeded,
no such job — rather than a bare status code, so the agent can act on it. An
unreachable API names the missing piece instead of reporting a generic
connection error.

## Scope

The tool surface is bounded by what the API exposes. `sweep`, `stress`, and
`soak` are endpoints with a required budget and hard caps. Hours-long
soaks, contention, and `probe` stay CLI-only.

Note the symmetry worth keeping in mind: atomics ships an adversarial suite that
tests models against MCP and agentic manipulation (`--category mcp`). A server
that can spend money and start load is exactly the kind of target that suite
describes. Keep the tool surface narrow and the API key scoped.
