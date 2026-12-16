# API and web UI

[← README](../README.md) · **English** | [Українська](uk/api.md)

The HTTP API of the final agent and the Angular chat on top of it.

## HTTP API

The final agent behind FastAPI, for the UI and other clients: JSON answers, a stream of Server-Sent Events, the
memory and conversations in Redis, a rate limit and a daily budget per key, invoices and claims that run only when
the employee confirms them, and batches of questions in a background worker.

```bash
cp .env.example .env          # OPENROUTER_API_KEY: the only secret
make up                       # = docker compose up --build: ui + api + worker + redis -> http://127.0.0.1:8000/docs
```

Without containers (Redis still in Docker): `make redis`, then `make api` and `make worker` in two terminals.
The first `docker compose build` downloads the local models (~300 MB) and embeds the chunks into the image, so a
container starts in seconds. Behind a proxy that inspects TLS, put its root CA into `docker/certs/` first.

```bash
curl -s -X POST localhost:8000/v1/ask -H "X-User-Id: UA-001" \
     -H "Content-Type: application/json" -d '{"question": "Скільки днів відпустки мені належить?"}'
curl -N -X POST localhost:8000/v1/ask/stream -H "X-User-Id: UA-001" \
     -H "Content-Type: application/json" -d '{"question": "Скільки днів відпустки мені належить?"}'
```

**Who is asking.** Every `/v1` request says it in `X-User-Id`: the employee the request is for (demo:
`UA-001` Ukraine, `US-001` USA, `CR-001` Costa Rica contractor). Answers, memory, conversations, the rate
limit and the budget are per employee. For now the API is open: there are no API keys, and the only secret
is `OPENROUTER_API_KEY`, set at deploy. Anyone who reaches the port may ask as any employee, so compose
publishes it on 127.0.0.1 only; sign-in (a gateway, or tokens from the UI) comes before the API is exposed.
In `/docs` pick the employee in the `X-User-Id` examples of an endpoint.

**The user id stands in for the API key.** The rate limit and the budget are meant to be per API key, but HR Compass
has no keys of its own yet: a client will be identified by the company's sign-in (SSO), which is not connected. Until
then **the `X-User-Id` is the key**: the Redis counters are `hrc:rl:<user id>:<minute>` and
`hrc:budget:<user id>:<day>`, and the 429s, `GET /v1/me` and the alerts all count per user id. When the company's
auth is connected, the gateway checks the token and passes on the employee it belongs to. The limits stay as they
are and are keyed by that verified id (`api/deps.py` `enforce_limits` takes the subject from one place). Today the
id is trusted, not verified, so the limits protect against a client in a loop, not against someone who sends
other employees' ids.

```mermaid
flowchart LR
    UI(["UI / client"]) -->|"X-User-Id"| MW["middleware<br/>request_id · access log · 500 boundary"]
    MW --> DEP["user → rate limit → budget"]
    DEP --> SVC["AgentService<br/>memory lock · conversation · cache"]
    SVC --> AG["Agent.aturn (async)"]
    AG -->|"AsyncToolLLM: one client, stream, fallback"| OR[("OpenRouter")]
    AG -->|"asyncio.to_thread + slots"| KN["search on the CPU<br/>(fastembed, Qdrant, BM25, rerank)"]
    SVC <--> RD[("Redis<br/>memory · conversations · cache<br/>limits · actions · jobs")]
    UI -->|"POST /v1/batch → 202"| RD
    RD --> WK["arq worker<br/>the same agent, read-only"]
```

| Endpoint | What it does |
|---|---|
| `GET /health`, `GET /ready` | the process answers; ready = the index is loaded and Redis answers (503 otherwise) |
| `GET /v1/ops/metrics` | latency, traffic, errors, saturation over the last 15 min of the service's logs, and the alerts that fire ([Observability](operations.md#observability-trace-metrics-alerts)) |
| `GET /v1/me` | who the key acts for, the day's budget and what is spent |
| `POST /v1/ask` `{question, conversation_id?}` | one turn: `answer`, `citations`, `pending_actions`, `cached`, `partial`, `stop`, `usage` (tokens, $), `request_id`, `trace` (how the turn went, below) |
| `POST /v1/ask/stream` | the same turn as SSE: `start`, `progress`, `token`, `reset`, `done` (the final answer), `error` |
| `GET /v1/conversations`, `GET /v1/conversations/{id}` | the employee's open conversations, the turns of one |
| `POST /v1/conversations/{id}/end` | a summary of the conversation goes to the memory for the next ones |
| `POST /v1/actions/{id}/confirm` / `reject`, `GET /v1/actions/{id}` | an invoice or claim the assistant prepared: it runs only on confirm, once |
| `POST /v1/feedback` `{rating, comment}` | thumbs up / down; a down with a comment becomes a rule for future answers |
| `GET /v1/memory`, `DELETE /v1/memory` | what is remembered; "forget me" (memory and open conversations) |
| `POST /v1/batch` `{questions}` → `202 {job_id}`, `GET /v1/jobs/{id}` | many questions in the background, progress and results |

The contract for the UI is the OpenAPI schema (`/openapi.json`, `/docs`): versioned under `/v1`, fields are only
added within a version. The bundled UI ([Web UI](#web-ui)) calls the API on its own origin, so it needs no CORS;
`[api].cors_origins` is for a browser client on another origin, and CORS exposes `X-Request-ID` and
`Retry-After` to it. The stream is a `POST`, so the UI reads it with `fetch` and a `ReadableStream` (the browser's
`EventSource` can only `GET`). `token` events show the answer as it is generated; `reset` means "drop the text
shown so far" (the model turned to a tool, or the critic sent the answer back); `done` carries the final answer.

**Async.** Every route is `async def` and nothing in it blocks the event loop: the model is awaited through one
`OpenRouterClient` (one `httpx.AsyncClient`, created in the lifespan, with timeouts, retries and the fallback
models); the search runs on the CPU (local embedder, cross-encoder), so it goes to worker threads
(`asyncio.to_thread`), at most `[api].tool_slots` at once. The agent itself is async (`Agent.aturn`); the CLI and
the evals run it in one `asyncio.run`. A test checks that two slow turns overlap instead of queueing.

**Errors.** Always `{"error": {"code", "message", "request_id"}}`, never a traceback (that goes to the log with the
same `request_id`):

| code | HTTP | when |
|---|---|---|
| `invalid_request` | 422 | the body or a header does not fit its schema, e.g. no `X-User-Id` (`details` lists the fields); the model is not called |
| `not_found` | 404 | an unknown `X-User-Id` (checked before the limits, so it counts nothing); an unknown or someone else's conversation, action or job |
| `busy` | 409 | another request of the same employee holds their memory (`Retry-After`) |
| `action_rejected` / `action_invalid` | 409 / 422 | confirming a rejected action / an action that fails its checks |
| `rate_limited` | 429 | more than `[api].rate_per_minute` model-calling requests a minute (`Retry-After`) |
| `budget_exceeded` | 429 | the key's model cost of the UTC day reached `[api].daily_budget_usd` (`Retry-After`) |
| `model_unavailable` | 502 | the model failed after its retries and the fallback models; not cached |
| `dependency_unavailable` | 503 | Redis or the batch queue is not reachable |
| `timeout` | 504 | the turn took longer than `[api].request_timeout_s` |
| `internal` | 500 | anything else |

**The turn's trace.** `trace` holds the numbers of the turn's log line: the spans of every stage (`guard_in`,
`memory`, `context`, each `llm` call with the model that answered, its tokens, cost and time to the first token,
each `tool:<name>` with its status and the wait for a tool slot, the parts of a search: `search.embed`, `vector`,
`bm25`, `rerank`; `critic`, `guard_out`), the tool calls, how often the critic sent the answer back, the guards'
decisions, the searches, the context dropped to fit, the kinds of personal data masked (counts). Names, numbers and
statuses only: no question, answer, tool arguments, document text, critic remark or guard rule, as in the log (a test
checks it). `null` for an answer from the cache.

After a stream has started, the status is already 200: a failure comes as an `error` event. A client that goes
away cancels the turn: the model stream is closed, the memory lock released, nothing is saved for the cut turn.

**Logging.** Each request gets a `request_id` (the client's `X-Request-ID`, or a new one), returned in the header
and in every error. One access line per request (`logs/api.log`, JSON lines; in the container JSON to stdout):
method, route template, status, ms, employee (the user id, which is also the limits' key), cached, tokens, $, stop. The agent's, the
search's and the model client's lines of the request carry the same `request_id`, worker threads included.
Questions and answers are logged only at DEBUG, as everywhere in the project.

**The cache** (Redis, `[api].cache_ttl_s`). Only the first answer of a conversation, keyed by sha256 of everything
it depends on: the question (case and spaces ignored), the employee (answers are personal: country, groups, HR record), the
model, the settings fingerprint (prompt versions, search mode ...), the agent config, the index version (a hash of
the chunks' manifest) and what the memory holds about the employee. What is **not** cached, and why:

- a follow-up: its answer depends on the conversation;
- a turn that prepared an invoice or claim, used `remember`, or called anything but read-only tools: a cached "I
  prepared your claim" would skip the action;
- a partial answer, an answer the critic still objected to, a failed tool, a model error: one minute of a
  provider outage must not become an hour of bad answers;
- a turn that met personal data (a phone, an ІПН, an e-mail, a card, an IBAN): the answer goes back with the real
  values, so a cache entry would keep them in Redis in clear text.

**Limits.** Per employee (the user id is the key until the company's sign-in is connected, see above), in Redis: a fixed one-minute window (`INCR` and `EXPIRE` in one `MULTI`/`EXEC`, so a crash
between them cannot leave a counter without a TTL) over the model-calling routes (`ask`, `stream`, `batch`; a
batch counts once), and a daily budget in dollars from the real `usage.cost` of every turn. The request limit
protects the service, the budget protects the wallet: ten 2000-character questions cost more than ten short ones.

**Side effects.** In the API the agent never runs an invoice or a claim. Its `confirm` answers "pending", so the
model tells the employee what will happen, and the call with its validated arguments becomes a pending action in
the answer. Only `POST /v1/actions/{id}/confirm` runs it, from code, with exactly those arguments: a text in a
document or in the question cannot make it happen. A repeated confirm returns the same record (the tools'
idempotency ledger).

**Memory and state.** Redis holds everything between requests (keys under `hrc:`), so the API can restart or run
twice: the employee's memory (no TTL; `DELETE /v1/memory` erases it), conversations (TTL), pending actions, jobs.
Redis runs with an append-only file on a volume. While a request works on an employee's memory it holds a lock
(`SET NX PX`, released with `WATCH`/`MULTI` only by its owner), so two parallel requests of one employee cannot
overwrite each other's memory; the second one waits up to `[api].lock_timeout_s`, then gets 409 `busy`.

**Background jobs: a queue, not BackgroundTasks.** `POST /v1/batch` stores the job in Redis and puts it into the
arq queue; the `worker` service answers the questions one by one (read-only: no conversation, no side effects).
With FastAPI's `BackgroundTasks` the job would live in the API process: a restart or a deploy would leave it
`running` forever. With the queue the job waits in Redis, and a worker that stopped mid-job gets it again. arq
warns that a job may run more than once, so it is safe to repeat: each result is written once per question
(`HSETNX`), answered questions are skipped, and answers go through the cache, so a repeat pays for nothing twice.

## Web UI

The chat for employees, in `ui/`: Angular 21 (standalone components, signals), no UI library. The employee enters
their ID (checked with `GET /v1/me`; the header then shows their name, position, country and how much of the day's
budget is spent) and asks. The answer streams in as it is written, with a line saying what the assistant is doing
(searching the documents, calculating, checking the answer). The chunk labels the model cites become numbered
references to a list of source documents. An invoice or a claim the assistant prepared shows its exact arguments
with **Confirm** / **Reject**, which call `POST /v1/actions/{id}/confirm` or `reject`. **Stop** cancels the turn;
**New conversation** closes the current one (`POST /v1/conversations/{id}/end`), so its summary goes to the
employee's memory. Every API error is shown as a sentence for the employee, with the wait from `Retry-After` and
the `request_id` to quote.

**The details panel** (right of the chat; **Details** / **Hide details**, remembered in the browser; under the chat
on a narrow screen) shows the current conversation turn by turn:

- the conversation: turns, cost, tokens (in, cached, out), time, and the day's budget;
- each turn: the model that answered (two models = the fallback was used), cost, tokens, the time to the first token
  on the screen and the total (the page's clock) next to the server's, the stop reason, the `request_id`;
- the timeline of the server's spans (the API's `trace`) as bars on the turn's time axis, with the model, tokens,
  cost and first-token time of every model call and the parts of every search;
- the agent: model calls, tools and their statuses, searches and chunks, the critic, the guards, the context;
- the stream as the page received it, with times: start, each model call and tool, resets, the first token, `done`
  or the error (HTTP status, code, `Retry-After`). This is also the only log of a turn that failed before an answer.

```bash
docker compose up --build     # the UI at http://127.0.0.1:8080 (nginx), the API behind it
# development: the API from the venv (make redis, make api), then
make ui-install               # = cd ui && npm ci (Node 20.19+, 22.12+ or 24+)
make ui                       # = cd ui && npm start -> http://localhost:4200, live reload
make ui-test                  # Vitest: the SSE parser, the stores, the page; fetch is the only fake
make ui-types                 # after a change of api/schemas.py: regenerate the UI's API types
```

```mermaid
flowchart LR
    B(["browser"]) -->|"/ (static files)"| NG["ui: nginx :8080<br/>Angular app"]
    B -->|"/v1 (JSON, SSE)"| NG
    NG -->|"proxy, buffering off"| API["api :8000"]
    DEV(["ng serve :4200"]) -.->|"/v1 proxy (development)"| API
```

**One origin.** The page always calls `/v1` on its own origin: nginx proxies it to the `api` service with buffering
off (otherwise the stream would arrive in one piece at the end), and `ng serve` proxies it to `127.0.0.1:8000`
(`ui/proxy.conf.json`). No CORS, no API address built into the bundle. The `ui` port, like the API's, is published on
127.0.0.1 only.

**The contract is generated.** `ui/src/app/core/api-schema.ts` comes from the API's OpenAPI schema
(`make ui-types`, no running server needed). The CI job `ui` regenerates it and fails when the committed file
differs, so a change of the API's schemas cannot silently break the UI. Then it runs the UI's tests and the
production build; `docker.yml` starts the UI with the stack and checks its page and `/v1` through its proxy.

**Who is asking.** The ID is kept in `sessionStorage`, so a reload keeps it and a closed tab forgets it. Like the
API, the UI does not sign anyone in: whoever opens it may type any ID. The company's sign-in comes before the UI or
the API is exposed beyond the host ([HTTP API](#http-api)).
