# Operations: logs, metrics, alerts

[← README](../README.md) · **English** | [Українська](uk/operations.md)

What the service writes down, what is measured from it, and when somebody is woken up.

## Logging

Each component writes its own file, `logs/<component>.log` (`ingest`, `index`, `search`, `chat`, `eval`; JSON lines,
rotated 5 MB × 5), plus readable text on the console. A file line:

```json
{"ts": "...", "level": "INFO", "logger": "hr_compass.assistant.application.ask_question", "component": "chat",
 "run_id": "-", "request_id": "a3065fc3", "doc": "-", "msg": "ask done", "kind": "answer", "found": true,
 "cited": 1, "context_tokens": 607, "model": "openai/gpt-4o-mini", "input_tokens": 1859, "cost": 0.000335, "ms": 6289}
```

- `run_id` correlates an ingest run, `request_id` a question, `doc` a document:
  `jq 'select(.doc=="b74f157d2a1d")' logs/ingest.log` is the story of one file.
- Every search is logged: mode, groups, country, the top hits as `<doc hash>#<chunk>:<score>`, timing.
- **Privacy**: the API key is never logged. Question texts, chunk texts, document paths and titles (they hold people's
  names) appear only at DEBUG (`-v` / `--debug`); INFO lines carry sizes, hash refs, scores, tokens, cost and timings.
- `--log-file <path>` or `HR_COMPASS_LOG_FILE` overrides the file; `off` disables it.

## Observability: trace, metrics, alerts

**Trace.** No tracing server: every request is a set of JSON log lines with one `request_id` (the client's
`X-Request-ID` or a new one; tools in worker threads keep it). The API access line has the route, status, ms,
employee, cached, tokens and $. The agent's `turn` line has the stop, the tools, the guard decisions, `not_found`,
tokens (cached among them), $, seconds and `stages_ms`, the time per stage from the spans: `llm` (each call with its
TTFT and tokens), `tool:<name>`, `search.embed / vector / bm25 / rerank`, `critic`, `guard_in / guard_out`. The full
spans are in the trace (`trace["spans"]`, the eval trace files). One request: `jq 'select(.request_id=="…")'
logs/*.log`.

**Metrics: the four signals** (`hr_compass/shared/metrics.py`), over the last 15 minutes of the JSON logs:
- live: `GET /v1/ops/metrics` (`?window_min=60`) reads the log files of the API and the worker and returns the
  signals and the alert rules that fire now (it sends nothing);
- from the command line: `hr-compass metrics` (`make metrics`) over `logs/api.log`, `worker.log`, `agentic.log`, any
  file with `--log`, or `--log -` for stdin.

In compose the API and the worker write JSON lines both to stdout and to `/app/logs/*.log` on the `logs` volume
(`HR_COMPASS_LOG_FILE`). The `alerts` service and the endpoint read those files.

| Signal | What is measured |
|---|---|
| Latency | p50 / p95 / p99 of the API model routes (`/ask`, `/ask/stream`, `/batch`) and of the agent turns; the share of the turn time per stage |
| Traffic | requests and turns, per minute; cached answers; tokens; $ and $ per hour |
| Errors | API 5xx and 4xx by code; the provider's failures per attempt by status (429, 402, 5xx) or error (timeouts); turns that ended with `llm_error`; turns a backup model answered; guard blocks; the share of "not found" answers ("не знаю") |
| Saturation | 429 `rate_limited`, 429 `budget_exceeded`, 409 `busy`, 504; turns stopped by an agent limit (steps, tokens, $, time); the most-spent employee's share of the daily budget (the whole day, from the Redis counters the limit uses); batch jobs started and not done |

**Alerts** (`hr-compass metrics --alerts --notify`, `make alerts`; thresholds in `[alerts]`). In compose the
`alerts` service runs the rules every `ALERT_EVERY_S` seconds (300 by default) over the last 15 minutes of the api and
worker logs; the daily budget it reads from the counters in Redis (without Redis, from the day's log). It needs no
model key. Outside compose, run `make alerts` from cron. When a rule fires,
the command exits 1 and posts the alert, with its reason and its action, to `ALERT_WEBHOOK_URL` (`.env`). That is the
team channel (a Slack-compatible incoming webhook), where **the on-call developer** picks it up. A page means act
now, a ticket means today.

| Alert | Condition (15 min) | What to do |
|---|---|---|
| **`model_unavailable`** (page) | the provider refused the key or the credits (HTTP 401 / 402 / 403) even once; or ≥ 10 % of ≥ 5 turns ended with `llm_error`; or ≥ 5 answers were 502 `model_unavailable` | 402: top up the OpenRouter credits or raise the key's limit. 401 / 403: rotate `OPENROUTER_API_KEY`. 429 / 5xx / timeouts: check status.openrouter.ai and that the `[fallback]` models still exist in `/api/v1/models`. Meanwhile the API answers 502 `model_unavailable` with `Retry-After`, nothing is cached |
| `on_backup_model` (ticket) | a backup model answered in ≥ 20 % of ≥ 5 turns | employees still get answers, from another model with another cost and speed. Check status.openrouter.ai and the main model in `/api/v1/models`; a long outage → make the backup the main model |
| `slow_answers` (ticket) | turn p95 > 25 s over ≥ 5 turns (the bench of the main model: 15.7 s) | see which stage grew: `llm` = the provider or the model (compare with `make bench`); `tool:search_docs` = the CPU (the rerank; lower `[api].tool_slots` or the candidates) |
| `budget_near` (ticket) | one employee spent ≥ 80 % of `[api].daily_budget_usd` today, or any 429 `budget_exceeded` | look at that employee's requests: a client in a loop or abuse → block or lower the limit; a real need → raise the budget |
| `not_found_spike` (ticket) | ≥ 30 % of ≥ 5 answers said the documents do not have it | the index may be stale or empty: `GET /ready`, re-run ingest + index, then `hr-compass eval retrieval --gate` |

The 401 / 402 / 403 rule fires on one failure: the retries and the fallback models cannot fix a key or an empty
account, and every request after it fails the same way.

**It fires.** On 2026-12-13 the benchmark ran out of OpenRouter credits: 32 requests got HTTP 402 within 30 seconds.
The log of those 9 minutes (turn and model-client lines, no texts) is `evals/observability/incident-402.jsonl`.
Replayed, the alert pages with the right action (`evals/observability/alert-402.txt`):

```
$ hr-compass metrics --log evals/observability/incident-402.jsonl --alerts
...
errors
  provider failures (per attempt) {'402': 32} | turns with llm_error 32 (22%)
...
[page] model_unavailable: the provider refused the key or the credits: {'402': 32}
  do: 402: top up the OpenRouter credits or raise the key's limit; ...
exit code: 1
```

**A drill on the running stack** (2026-12-13, `docker compose up`):
1. Real traffic went through the API: answers, a cache hit, a stream, a 422, a 404, and a burst to 429. The alert
   rules fired nothing.
2. The API was restarted with an invalid OpenRouter key and asked 3 new questions. All got 502
   `model_unavailable` with `Retry-After: 30`.
3. `GET /v1/ops/metrics` showed the page at once.
4. Within 20 s the `alerts` service posted it over HTTP to a webhook receiver standing in for the channel.

Evidence:
- `evals/observability/api-incident-401.jsonl`: the API's own log file, with no question texts and no key;
- `alerts-service.log`: the service's runs;
- `webhook-received.json`: the POST the channel got.

The drill also found a false alarm: the failed turns counted as "не знаю" answers and fired `not_found_spike` as
well. The share now counts only turns that ended with an answer.

The tests:
- `tests/shared/test_metrics.py` replays both logs (402 and 401), checks each rule on its condition and a healthy
  window on none, and checks the post to the webhook on a fake transport (no network);
- `tests/api/test_ops_metrics.py` checks the endpoint.

The post to a real Slack channel needs the team's webhook URL in `.env`. The same POST went to the local receiver.
