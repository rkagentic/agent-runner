# agent-runner

agent-runner runs Claude tool-use agents as durable background jobs. A client posts a goal, a
tool allowlist and a step budget. A Celery worker then drives a manually written tool-use loop
on the official `anthropic` SDK, and it persists every model turn and every tool call in
PostgreSQL before moving on. If a worker process dies mid-run, the run resumes on another
worker from the stored transcript, and tool calls that had already completed are not run
again. Transient API errors back off through Celery retries. Tools marked as risky pause the
run until a human approves or rejects the call. Progress is available over REST and
server-sent events.

> **Verification note.** No Anthropic API key was available while this was built, so **live
> Claude runs were not exercised**. All automated tests and the Docker smoke test use a
> scripted fake model. The production client was tested only against a mocked HTTP transport
> that replays hand-written SSE streams through the real SDK.

## Contents

- [Architecture](#architecture)
- [How durability works](#how-durability-works)
- [Reliability](#reliability)
- [Human in the loop](#human-in-the-loop)
- [Tools and guardrails](#tools-and-guardrails)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Testing](#testing)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Limitations](#limitations)

## Architecture

```mermaid
flowchart LR
    client([Client])
    subgraph app [one Docker image]
        api[FastAPI<br/>api]
        worker[Celery worker<br/>RunExecutor]
        beat[Celery beat]
    end
    pg[(PostgreSQL<br/>runs, steps, tickets)]
    sample[(PostgreSQL schema 'sample'<br/>fictional data, read-only role)]
    redis[(Redis<br/>broker + pub/sub)]
    claude[[Claude API]]
    web[[allowlisted domains]]

    client -- "POST /runs, approve, reject, cancel" --> api
    client -- "GET /runs/{id}, /events (SSE)" --> api
    api -- "create run, record decisions" --> pg
    api -- "enqueue run_agent" --> redis
    redis -- "deliver (acks_late)" --> worker
    beat -- "reap_stuck_runs every 30 s" --> redis
    worker -- "lease, steps, results" --> pg
    worker -- "sql_query, describe_schema" --> sample
    worker -- "http_get" --> web
    worker -- "messages stream" --> claude
    worker -- "progress events" --> redis
    redis -- "pub/sub" --> api
```

PostgreSQL is the source of truth. Redis carries Celery messages and a live event feed, and
losing either of those loses no run state. Run state lives in two tables. `runs` holds one row
per run: its status, lease, counters and token usage. `steps` holds one row per model turn and
one per tool call.

### Run lifecycle

```mermaid
stateDiagram-v2
    [*] --> queued: POST /runs
    queued --> running: a worker takes the lease
    running --> running: model turn or tool result persisted
    running --> retrying: transient model error
    retrying --> running: Celery retry after backoff
    running --> awaiting_approval: tool requires approval
    awaiting_approval --> queued: approve or reject
    running --> queued: reaper, worker lost (lease expired)
    running --> succeeded: final answer (end_turn)
    running --> failed: fatal error, budget, deadline, refusal, max_tokens
    running --> cancelled: cancel noticed between steps
    queued --> cancelled: cancel
    retrying --> cancelled: cancel
    awaiting_approval --> cancelled: cancel
    queued --> failed: deadline passed (reaper)
    retrying --> failed: deadline passed (reaper)
    awaiting_approval --> failed: deadline passed (reaper)
    succeeded --> [*]
    failed --> [*]
    cancelled --> [*]
```

## How durability works

**Every step is persisted before the next one starts.** The model's response is streamed and
then stored as a `model_turn` step in a JSON column. The content is stored exactly as the API
returned it, including thinking blocks and their signatures. The same transaction inserts one
`tool_call` step per `tool_use` block (status `pending`). The pair `(run_id, tool_use_id)` has
a unique index. Each tool call moves from `pending` to `running` (with an `attempts` counter)
and then to `completed`, which stores the result.

**Every delivery is a resume.** `run_agent(run_id)` can arrive any number of times: the first
delivery, a redelivery after a crash, a backoff retry, a re-enqueue by the reaper, or a resume
after approval. Each time, the executor does the following:

1. It takes the run's lease (`lease_owner`, `lease_expires_at`) under a row lock.
2. It rebuilds the Messages API transcript from the `steps` rows.
3. It continues from the first tool call of the latest turn that has no result. If there is
   none, it asks the model for the next turn.

The tool rules below give the exactly-once guarantees:

- A tool call that has a recorded result is never executed again. On resume, the stored
  result is replayed to the model.
- Read-only tools (`describe_schema`, `sql_query`, `http_get`) run outside the database
  transaction, and their result is recorded afterwards. If a worker dies between running the
  tool and committing the result, the read runs again on resume. This shows as
  `attempts: 2` and is tested.
- Transactional tools (`create_ticket`) run inside the same transaction that records their
  result. That transaction holds the run's row lock and has passed a lease-ownership check.
  The insert is also keyed on `"{run_id}:{tool_use_id}"`. The ticket and the tool result
  commit together or not at all.

**Leases fence out stale workers.** While a worker drives a run, a heartbeat thread extends the
lease every `LEASE_SECONDS / 4` and reads the run's `cancel_requested` flag. Every write the
loop makes goes through a transaction that locks the run row and checks that this worker still
owns the lease. A worker that lost its lease (for example, it stalled past `LEASE_SECONDS` and
another worker took over) cannot record a stale turn or result. It stops with `lease_lost`.

**Two recovery paths:**

- *The pool process dies* (SIGKILL, OOM). The task uses `acks_late=True` and
  `reject_on_worker_lost=True`, so Celery requeues the message instead of acknowledging it,
  and another process receives it right away. The dead worker's lease is still live at that
  point, so the new delivery does not barge in. It re-schedules itself (Celery retry) for when
  the lease runs out and then takes over.
- *The whole worker dies, or a message is lost.* Nothing requeues the message: with Redis it
  only comes back after the visibility timeout (see below). The `reap_stuck_runs` beat task
  runs every `REAPER_INTERVAL_SECONDS` and handles four cases:
  - A `running` run with an expired lease is re-enqueued. After `MAX_RECOVERIES` such
    re-enqueues it fails as `recovery_limit` (protection against a run that kills its worker
    every time).
  - A `queued` run waiting longer than `QUEUED_STUCK_SECONDS` is re-enqueued. Enqueueing
    happens after the database commit, so a broker outage leaves the run queued in the
    database.
  - A `retrying` run well past its `retry_at` is re-enqueued.
  - A non-terminal run past its deadline that no live worker holds is failed.

Duplicate deliveries are expected, and the lease makes them harmless. A delivery for a run
that is finished or paused is dropped. A delivery for a run that another live worker holds
waits for that worker's lease to run out and then re-checks.

**Exact transcript replay.** The system prompt, tool definitions, model and request settings
are snapshotted onto the run when it is created. Assistant content is replayed from a `json`
column, not `jsonb`, so key order is preserved. As a result, the transcript prefix that a
resumed worker sends is byte-for-byte what the first worker sent, even across deploys that
change the defaults. This matters because a thinking block is only valid in the conversation
that produced it. The fake model imitates this check: it hashes each turn together with the
prefix that produced it, and it rejects a replay that differs. The crash tests depend on that
check.

### Celery and Redis settings, and the visibility-timeout trade-off

These semantics were checked against the Celery documentation:
[`task_acks_late`](https://docs.celeryq.dev/en/stable/userguide/configuration.html#task-acks-late),
[`task_reject_on_worker_lost`](https://docs.celeryq.dev/en/stable/userguide/configuration.html#task-reject-on-worker-lost),
and the [Redis visibility timeout](https://docs.celeryq.dev/en/stable/getting-started/backends-and-brokers/redis.html#visibility-timeout).

- `acks_late` acknowledges the message after the task returns, not when it starts.
- Without `reject_on_worker_lost`, Celery *acknowledges* the message when the child process
  is lost, so the run would never be redelivered. With it, the message is requeued.
- Redis has no native acks. Celery keeps a delivered but unacknowledged message in an
  `unacked` hash, and restores it to the queue if it is not acknowledged within
  `visibility_timeout` (1 hour by default; `CELERY_VISIBILITY_TIMEOUT_SECONDS` here).

The trade-off:

- **Short timeout.** Messages stranded by a dead worker come back sooner. But any task that
  runs longer than the timeout is delivered a second time while it is still running. ETA and
  countdown tasks (backoff retries) count too, because they sit unacked in the worker until
  they are due. A countdown longer than the timeout is redelivered over and over.
- **Long timeout.** Fewer spurious redeliveries, but slower recovery when only Redis can
  restore the message.

This project keeps the 1 hour default and does not rely on the visibility timeout for
recovery. The reaper recovers runs within about `LEASE_SECONDS + REAPER_INTERVAL_SECONDS`, and
a test proves it. A redelivery of a long-running run finds a live lease and backs off. The
settings refuse a backoff cap or lease that is not below the visibility timeout, so countdown
tasks are always due first. `worker_prefetch_multiplier=1` limits each worker process to one
reserved message, so a crash strands at most one run per process.

## Reliability

| Situation | Behaviour |
|---|---|
| 429, 529/overloaded, 5xx, 408/409, connection errors and timeouts, a mid-stream `overloaded_error` or `api_error` event, unparseable streamed tool input | Retryable. The run moves to `retrying`, releases its lease and is retried with `self.retry(countdown=...)`. The `x-should-retry` and `retry-after` headers are honoured. |
| Other 4xx (invalid request, authentication, permission, not found) and unexpected exceptions | The run fails immediately with `error.code = "model_error"` and the API's message. |
| More than `MODEL_RETRY_MAX` consecutive transient errors | The run fails with `model_unavailable`. The counter lives in the database, so it survives redeliveries. |
| `stop_reason: refusal`, `max_tokens`, `model_context_window_exceeded` | The run fails. Partial output is discarded, and tool calls in a truncated turn are not run. |
| Step budget (`max_steps` model turns) used up | The run fails with `step_budget_exhausted`. |
| Wall-clock deadline (`timeout_seconds` from creation) | Checked before each step and while a model response is streaming. The reaper enforces it for runs no worker holds. Fails with `deadline_exceeded`. |
| `POST /runs/{id}/cancel` | If no live worker holds the run, it is cancelled immediately. Otherwise `cancel_requested` is set. The heartbeat notices it within `LEASE_SECONDS / 4`, interrupts a streaming model call, and the loop ends the run as `cancelled` before the next step. |

Backoff uses "equal jitter": `delay = e/2 + random(0, e/2)` with
`e = min(cap, base * 2^attempt)`. A server `retry-after` raises the delay, up to the cap.
SDK-level retries are off by default (`ANTHROPIC_SDK_MAX_RETRIES=0`), so every retry shows on
the run (`model_retries`, `last_error`) and does not hold a worker slot while it waits.

Claude requests stream through `client.beta.messages.stream(...)` and use the following
settings:

- adaptive thinking with summarized display;
- `output_config.effort` (default `high`);
- top-level prompt caching;
- `max_tokens` 64000;
- `fallbacks: "default"` with the `server-side-fallback-2026-07-01` beta header.

The server-side fallback can be turned off with `ANTHROPIC_REFUSAL_FALLBACKS=off`. Client tools
set `eager_input_streaming`, and every tool input is validated against its pydantic model
before the tool runs. Invalid input goes back to the model as an error `tool_result`.

## Human in the loop

When the model calls a tool marked `requires_approval` (here, `create_ticket`), the run pauses
as `awaiting_approval`. It releases its lease, so no worker is held while it waits.
`GET /runs/{id}` then shows `pending_approval` (the tool name and input).

- `POST /runs/{id}/approve` marks the call approved and enqueues a new task. The tool runs
  when the run resumes.
- `POST /runs/{id}/reject` records the call as an error `tool_result` without running it. The
  model sees `"rejected by a human reviewer; the tool was not run"` and the optional reason on
  its next turn.

Both accept an optional body `{"reason": "..."}`. The time a run spends waiting for a decision
counts against its wall-clock timeout.

## Tools and guardrails

| Tool | What it does | Approval |
|---|---|---|
| `describe_schema` | Lists the tables, columns and table comments of the `sample` schema. | no |
| `sql_query` | Runs one read-only `SELECT` against the `sample` schema. | no |
| `http_get` | Fetches a text or JSON URL on an allowlisted domain. | no |
| `create_ticket` | Inserts into `tickets`. It is idempotent per `(run_id, tool_use_id)`. | **yes** |

The `sample` schema holds **fictional** data (customers, products, orders, order lines of a
made-up outdoor-gear shop). The migration generates it deterministically, and the table
comments say it is fictional.

`sql_query` is restricted in several independent layers, and each layer is tested:

1. **Parser check.** pglast (PostgreSQL's own parser) must find exactly one plain `SELECT`
   (CTEs and set operations are allowed). The check rejects:
   - `SELECT ... INTO`;
   - row locks (`FOR UPDATE`/`FOR SHARE`);
   - data-modifying CTEs;
   - a denylist of functions with side effects or escape hatches: `set_config`,
     `pg_read_file`, `lo_*`, `dblink*`, advisory locks, `nextval`/`setval`,
     `query_to_xml` and others.
2. **Dedicated role.** The tool connects through its own engine, as a login role with
   `SELECT` on `sample.*` only and no access to the application's tables. The role's defaults
   are `default_transaction_read_only=on`, `statement_timeout=10s` and `search_path=sample`.
3. **Per-query transaction.** Each query runs with `SET TRANSACTION READ ONLY` and a
   transaction-local `statement_timeout` (`SQL_STATEMENT_TIMEOUT_MS`). It reads through a
   server-side cursor, which accepts only queries, and the transaction is always rolled back
   afterwards. A client-side cancel acts as a backstop if the server timeout never fires.
4. **Result caps.** The tool fetches at most `SQL_ROW_LIMIT + 1` rows and returns at most
   `SQL_ROW_LIMIT`, trimmed further to `SQL_MAX_RESULT_BYTES`. It tells the model when a
   result was truncated.

`http_get` has the following limits:

- https only (http is opt-in);
- no credentials in URLs;
- the host must match `HTTP_GET_ALLOWED_DOMAINS` (or be a subdomain of one);
- hosts that resolve to non-public addresses (private, loopback, link-local and similar) are refused;
- redirects are followed manually (at most 3), and each one is re-checked;
- only text, JSON or XML bodies are accepted;
- the body is streamed and cut at `HTTP_GET_MAX_BYTES`;
- every request has a timeout.

## Quickstart

You need Docker with Compose v2. The stack uses host ports 8100 (API), 5442 (PostgreSQL) and
6390 (Redis), and the Compose project name `agent-runner`.

**Local demo without Claude** (scripted fake model, no API key, nothing billed):

```sh
APP_ENV=dev MODEL_BACKEND=fake docker compose up -d --build --wait
python3 scripts/smoke.py            # creates a run, follows its SSE stream, checks the result

curl -s localhost:8100/runs -H 'content-type: application/json' \
  -d '{"goal": "Which three products earned the most revenue?", "tools": ["describe_schema", "sql_query"]}'
curl -N localhost:8100/runs/<run-id>/events
```

**With Claude:** put `ANTHROPIC_API_KEY` in your shell or in `.env` (copy `.env.example`),
then run `docker compose up -d --build --wait`. `APP_ENV` defaults to `production`, and in
that mode the fake backend is refused at startup. Before you share the stack, set
`POSTGRES_PASSWORD` and `READONLY_DB_PASSWORD`. Their development defaults are in
`docker-compose.yml`.

Stop and remove everything, including the volume:

```sh
docker compose down -v
```

**Development without Docker for the app:**

```sh
uv sync
docker compose up -d postgres redis
uv run ruff check . && uv run ruff format --check . && uv run mypy
uv run pytest
```

## Configuration

Settings come from environment variables (or `.env`). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | required | SQLAlchemy URL for the app (`postgresql+psycopg://...`). |
| `READONLY_DATABASE_URL` | required | URL for the read-only role. The migration creates the role from this URL's user and password. |
| `REDIS_URL` | `redis://localhost:6379/0` | Celery broker and event pub/sub. |
| `APP_ENV` | `production` | `production`, `dev` or `test`. |
| `MODEL_BACKEND` | `anthropic` | `anthropic`, or `fake` (refused unless `APP_ENV` is `dev`/`test`). |
| `ANTHROPIC_API_KEY` | unset | Read by the SDK. |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Model id, snapshotted per run. |
| `ANTHROPIC_EFFORT` | `high` | `output_config.effort`. |
| `ANTHROPIC_MAX_TOKENS` | `64000` | Per model turn. |
| `ANTHROPIC_THINKING_DISPLAY` | `summarized` | Adaptive thinking display (`summarized` or `omitted`). |
| `ANTHROPIC_REFUSAL_FALLBACKS` | `default` | `default` enables server-side fallback (beta); `off` disables it. |
| `ANTHROPIC_TIMEOUT_SECONDS` | `600` | HTTP timeout per request. |
| `ANTHROPIC_SDK_MAX_RETRIES` | `0` | In-process SDK retries before the Celery backoff applies. |
| `DEFAULT_MAX_STEPS` / `MAX_STEPS_LIMIT` | `20` / `100` | Step budget default and upper bound. |
| `DEFAULT_RUN_TIMEOUT_SECONDS` / `MAX_RUN_TIMEOUT_SECONDS` | `900` / `86400` | Wall-clock timeout default and upper bound. |
| `LEASE_SECONDS` | `60` | Run lease. The heartbeat runs every lease/4. |
| `REAPER_INTERVAL_SECONDS` | `30` | Beat schedule for `reap_stuck_runs`. |
| `QUEUED_STUCK_SECONDS` | `120` | When a `queued` or `retrying` run counts as lost. |
| `MAX_RECOVERIES` | `5` | Re-enqueues after lost workers before the run fails. |
| `MODEL_RETRY_MAX` | `8` | Consecutive transient errors before the run fails. |
| `MODEL_RETRY_BASE_SECONDS` / `MODEL_RETRY_CAP_SECONDS` | `2` / `120` | Backoff base and cap. |
| `CELERY_QUEUE` | `agent-runs` | Queue for runs and the reaper. |
| `CELERY_VISIBILITY_TIMEOUT_SECONDS` | `3600` | Redis visibility timeout. Must exceed the backoff cap and the lease. |
| `SQL_STATEMENT_TIMEOUT_MS` / `SQL_ROW_LIMIT` / `SQL_MAX_RESULT_BYTES` | `3000` / `200` / `64000` | `sql_query` limits. |
| `HTTP_GET_ALLOWED_DOMAINS` | `example.com` | Comma-separated allowlist. |
| `HTTP_GET_MAX_BYTES` / `HTTP_GET_TIMEOUT_SECONDS` | `100000` / `10` | `http_get` limits. |
| `HTTP_GET_ALLOW_HTTP` / `HTTP_GET_ALLOW_PRIVATE_NETWORKS` | `false` / `false` | Opt-ins for plain http and private addresses. |

## API reference

| Method and path | Description |
|---|---|
| `GET /healthz` | Database and Redis ping. |
| `GET /tools` | Available tools with input schemas and `requires_approval`. |
| `POST /runs` | Create a run. Body: `{"goal": str, "tools": [str], "max_steps"?: int, "timeout_seconds"?: int}`. Returns `201` and the run, or `422` for unknown tools or limits that are too high. |
| `GET /runs?status=&limit=` | Recent runs, without steps. |
| `GET /runs/{id}` | Status, steps (turns and tool calls with results and attempts), usage (input, output, cache creation and cache read tokens), `pending_approval`, `final_output`, `error`. |
| `GET /runs/{id}/events` | Server-sent events (see below). |
| `POST /runs/{id}/cancel` | Returns `202`. Returns `409` if the run is already finished. |
| `POST /runs/{id}/approve` | Approve the pending tool call. Body optional: `{"reason": str}`. Returns `202`, or `409` if nothing is pending. |
| `POST /runs/{id}/reject` | Reject the pending tool call. Body optional: `{"reason": str}`. Returns `202`, or `409`. |

The SSE stream has the following event types:

- `snapshot`: the full run, sent first;
- `run.status`: a status or counter change;
- `step.created`, `step.updated`: step changes;
- `end`: the final status; the stream then closes.

The server also sends keep-alive comments every 15 s. The stream subscribes to Redis before it
reads the snapshot, so no event falls between the two. Events are a live view only. A client
that reconnects gets a fresh snapshot, because pub/sub does not replay missed messages.

## Testing

```sh
docker compose up -d postgres redis   # integration tests use these (ports 5442 and 6390)
uv run pytest                          # unit + integration + real-worker tests
uv run pytest -m "not integration"     # unit tests only, no services needed
```

The integration tests (re)create a separate `agent_runner_test` database and use Redis
database 15, which is flushed at the start of each session. Without the services, the
integration tests are skipped, unless `REQUIRE_SERVICES=1` is set (as in CI), which makes them
fail instead.

| Area | Where | What is covered |
|---|---|---|
| Unit | `tests/unit/` | SQL parser guard; backoff; error classification; settings validation; transcript rebuild (including the fallback echo rule); tool schemas; `http_get` against a mock transport; the fake model; the production Claude client driven through the real SDK over a mocked HTTP transport (request shape, beta header, thinking signature preserved, malformed tool JSON, mid-stream errors, abort). |
| Loop | `tests/integration/test_loop.py` | Happy path; transient retry and give-up; non-retryable errors; refusal and `max_tokens`; step budget; wall-clock timeout; cancellation between steps and during a model call; approve and reject; invalid input; tools outside the allowlist; simulated crashes (resume without re-running completed tools, a crash inside a read-only tool, a crash inside the ticket transaction); lease fencing; every reaper rule. |
| SQL | `tests/integration/test_sql_tool.py` | Rejects INSERT, UPDATE, DELETE, DDL, multiple statements, `FOR UPDATE`, `SELECT INTO`, data-modifying CTEs and `set_config`. Times out `pg_sleep`. Caps rows and bytes. The later layers hold when the parser check is bypassed. The role cannot write, create objects or read app tables. |
| API | `tests/integration/test_api.py` | All endpoints and validation errors; approve and reject over HTTP; SSE snapshot and end for finished runs; live SSE through Redis pub/sub. |
| Worker | `tests/integration/test_worker.py` | A real `celery worker` subprocess (prefork, with embedded beat) runs the happy path, retries transient errors, enforces the step budget, cancels a running loop, handles approve and reject, and drops messages for unknown runs. |
| Crash-resume | `tests/integration/test_worker_crash.py` | **Child killed:** SIGKILL the pool process during the final model call, after approval and three completed tools. The run completes after redelivery, with no beat running. Each tool ran exactly once, one ticket exists, and the replayed transcript passed the fake's prefix check. **Whole worker killed:** SIGKILL the entire worker process group; a new worker's reaper recovers the run well inside the visibility timeout. |

## Design decisions and trade-offs

- **A hand-written loop, not the SDK tool runner.** Each turn and each tool result has to be
  committed before the next step, and resumes start from arbitrary points. The SDK's tool
  runner keeps the loop in memory.
- **The database is the source of truth, and Celery is only transport.** Correctness rests on
  the run lease and per-step state, not on Celery's delivery guarantees, which are
  at-least-once with Redis. Duplicate deliveries are expected and cheap.
- **Backoff through Celery retries, not in-process sleeps.** A worker slot is not held while
  waiting, every retry is visible on the run, and a crash during backoff loses nothing. The
  cost is a short re-claim per attempt.
- **Paused runs hold no task.** Approval is a database state plus a fresh enqueue, so a run can
  wait without tying up a worker or a broker message.
- **Exactly-once for side effects, at-least-once for reads.** Exactly-once would need the
  effect and its record in one transaction, which works for database tools like
  `create_ticket`. For HTTP and SQL reads, re-running after a crash is acceptable and visible
  (`attempts`).
- **Snapshots per run.** Prompt, tools, model and request settings are frozen at creation, so
  a deploy cannot change a run mid-flight or invalidate its thinking blocks.
- **The fake model is gated by configuration.** `MODEL_BACKEND=fake` is rejected unless
  `APP_ENV` is `dev` or `test`. Runs record `model_backend`, and fake answers are labelled
  `[fake model]`.

## Limitations

- **Claude itself was not exercised.** See the note at the top. The SSE event shapes in the
  client tests were written from the SDK and API documentation, not recorded from live
  traffic.
- There is no authentication or authorization on the API, including approve and reject. Put
  it behind a gateway.
- A tool call in progress is not interrupted by cancellation or the deadline. It is bounded by
  the tool's own timeouts.
- Read-only tools can run twice if a worker dies after the tool returns but before its result
  commits.
- The reaper runs as a task on the same queue as runs. If every worker process is busy with a
  long run, reaping waits for a free process.
- The transcript grows without compaction. Very long runs end with `context_window_exceeded`.
- The `http_get` private-address check resolves DNS before connecting, so a DNS-rebinding
  window remains. There is no outbound proxy support.
- No per-user quotas, rate limits or cost accounting beyond token counts.
- The CI, CodeQL and Dependabot configurations have not been run on GitHub. Their commands
  were run locally.

## License

MIT. See [LICENSE](LICENSE).
