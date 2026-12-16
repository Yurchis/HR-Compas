# HR Compass web UI

The chat for employees: enter an employee ID, ask HR questions, see the answer as it is written with its sources,
confirm or reject an invoice or a claim the assistant prepared. Angular 21 (standalone components, signals,
zoneless), no UI library; the only runtime dependency besides Angular is `marked` (Markdown in answers).

## Run

| | Command | Where |
|---|---|---|
| Everything in containers | `docker compose up --build` (repo root) | http://127.0.0.1:8080 |
| Development | `make api` (API on :8000), then `npm start` here | http://localhost:4200 |

Node 20.19+, 22.12+ or 24+. Install with `npm ci`. In both cases the page calls the API on its own origin:
`ng serve` proxies `/v1` to `127.0.0.1:8000` (`proxy.conf.json`), nginx proxies `/v1` to the `api` service
(`nginx.conf`, with buffering off so the answer streams). No CORS is involved.

## Structure

```
src/app/core/api.ts           the HTTP client: X-User-Id on every call, the SSE stream of POST /v1/ask/stream
src/app/core/api-schema.ts    the API types, generated from its OpenAPI schema: never edit by hand
src/app/core/sse.ts           the text/event-stream parser (a POST stream: EventSource can only GET)
src/app/core/api-error.ts     the API's error shape -> a sentence for the employee (Retry-After included)
src/app/core/employee.store   who is asking: the ID checked with GET /v1/me, kept for the browser tab
src/app/core/chat.store       the conversation: tokens, reset, done, error; stop; new conversation; actions
src/app/chat/                 the chat page; citations.ts turns the chunk labels of an answer into numbered sources
src/app/employee/             the employee ID field, the profile and the day's budget
src/app/details/              the details panel: per turn the model, cost, tokens, timings, the server's spans as a
                              timeline (AskOut.trace), the agent's tools and checks, the stream log
src/testing/fake-api.ts       the tests' network boundary: fetch answers from routes, the rest is real code
```

## Commands

| Command | What it does |
|---|---|
| `npm test` | the unit tests (Vitest), once; `npm run test:watch` keeps watching |
| `npm run build` | the production build into `dist/ui/browser` |
| `make ui-types` (repo root) | regenerate `api-schema.ts` after the API's schemas change; CI fails when it is stale |
