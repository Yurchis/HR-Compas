# HR Compass

**English** | [Українська](README.uk.md)

An HR bot: an assistant that answers employees' questions from the company's own documents (RAG), cites the
documents it used, says when they do not cover a question, and never shows a document the employee may not read.

## The problem

**HR: every question is manual work.** "How many vacation days do I have left?", "What can I still spend on
training?", "Am I eligible yet?" An HR specialist opens the employee's record, checks the country, the employment type
and the length of service, finds the rule in force, does the arithmetic and writes the answer. The next employee asks
the same question, and the work starts again, because the answer depends on the person. The load grows with the
headcount, so a large team needs more HR hours only to answer questions.

**The employee: the answer is hard to find alone.** An employee in Ukraine may read 27 documents (~14,000 words), one
in the USA 20 (~29,000 words). They are in English, while many questions are asked in Ukrainian. The alternative is to
write to HR and wait for working hours.

**What HR Compass changes.**
- The employee gets an answer in seconds, at any time of day, in their own language, with a link to the exact source.
- HR gets the repeated questions off its desk and keeps the exceptions and the decisions. The company can grow without
  growing the HR team at the same rate.

### Why an LLM, RAG and an agent, and not something simpler

**The simpler solutions, and where they stop:**

| Solution | Where it stops |
|---|---|
| Keyword search (BM25) | finds the right passage for 12 of the 23 answerable test questions, and for 0 of the 4 asked in Ukrainian: the documents are in English |
| An FAQ or a table of rules | gives everyone the same text, while the answer depends on the country, the length of service and the date. Of the 14 rule questions in the agent's task set, 10 need a calculation, a date or the employee's record |
| Better search without an LLM (hybrid + reranker) | finds the passage for 20 of 23 questions, which is almost enough for the simple ones. But it returns a passage, not an answer: the employee still has to read it and apply it to their own case |

**What each part adds:**

| Part | Why it is needed |
|---|---|
| **LLM** | understands a question in the employee's own words, applies the rule to their case, answers in their language and says when the documents have no answer |
| **RAG** | the answer comes from the company's current documents, with a source to check, and only from those the employee may read. The model gets at most 1,500 tokens of passages per search in the RAG chat, against ~149,000 for everything HR may read |
| **Agent** | one search is not enough for "am I still in time to apply?": it takes the rule, the employee's record and a count of days. On 14 multi-session scenarios × 3 runs a fixed RAG passed 67 %, the agent 83 % (same model and prompt version, gpt-4o-mini; [REPORT, part E](REPORT.md#part-e-agentic-rag-with-memory)) |

**Where AI is not used:** arithmetic, access rights and the confirmation of an invoice or a claim are ordinary code.

### How we will know it is useful

**The main metric: the share of questions answered correctly and with a source** (for a question the documents do not
cover, the right answer is "I could not find this in the documents").

**On the golden set: 73 of 78 answers pass the automatic check, 94 %** (26 questions × 3 runs, gpt-6-luna, the latest
full run, 2026-12-16). What happened to the other 5: [docs/evaluation.md](docs/evaluation.md#the-final-agent-on-the-golden-set).

**All the test questions:**

| Set | Questions | Right runs (× 3) |
|---|---|---|
| golden set (`evals/testset.json`) | 26 | 73 / 78 (94 %) |
| bare terms (`evals/agentic/bare_terms.json`) | 10 | 30 / 30 (100 %) |
| agent tasks: rules, calculations, dates, letters, invoices, claims | 26 | 78 / 78 (100 %) |
| robustness: failing tools, attacks, conflicting rules | 23 | 65 / 69 (94 %) |
| multi-session scenarios with memory | 14 | 42 / 42 (100 %) |

Time to answer: 4.3 s median, 15.7 s p95. Model cost: $0.40 per 1000 requests
([Final result](#final-result)).

Reproduce: `python evals/agentic/golden.py` (~$0.03); the answers are in
`evals/agentic/results/eval-golden-sv9-gpt-6-luna-x3-run2.json`.

## Quick start: `docker compose up`

The service is the final agent (agentic RAG with memory, tools, guardrails) behind an HTTP API. It needs Docker and
an OpenRouter key, nothing else:

```bash
cp .env.example .env          # put OPENROUTER_API_KEY there: the only secret
docker compose up             # builds the images on the first run: ui + api + worker + redis
```

**Where to open it**

| What | URL | How to use it |
|---|---|---|
| Web UI | **http://127.0.0.1:8080** | enter a demo employee ID and ask |
| API (Swagger) | **http://127.0.0.1:8000/docs** | pick an endpoint, set `X-User-Id` to a demo employee: `POST /v1/ask` (an answer), `POST /v1/ask/stream` (the same, streamed); a `conversation_id` from the answer continues the chat |
| Web UI in development | http://localhost:4200 | only with `make ui` ([Web UI](docs/api.md#web-ui)) |

**Demo employees.** There is no password: the ID is enough. All of them are invented.

| ID | Who | Ask | Expect |
|---|---|---|---|
| `UA-001` | Ukraine, QA Engineer, full-time, since March 2026 | Скільки днів оплачуваної відпустки на рік мені належить? | 24 calendar days, with the source |
| | | Яку максимальну екстрену фінансову допомогу можна отримати і скільки це в гривнях? | 500 USD, 20 900 UAH at the demo rate |
| `US-001` | USA, Business Analyst, full-time, New York office, since September 2022 | How many unused vacation hours can I carry over to next year? | up to 40 hours |
| | | I commute to the New York office 4 days a week. How much will the company put into my commuter account over 3 months? | 396 USD (132 a month) |
| `CR-001` | Costa Rica, Data Specialist, contractor, since November 2025 | Скільки оплачуваних лікарняних днів на рік у мене як у підрядника? | 5 days |
| | | Create my invoice for November 2026 for my usual monthly fee. | a 3,100 USD invoice with **Confirm** / **Reject**; it is created only after Confirm |

`docker compose down` stops it.

The image holds only what the service needs: the code, the prompts, the anonymised chunks with their vectors, the
demo HRIS and the local search models. No tests, evals, source documents or dev tools (`.dockerignore`; pytest and
ruff are the `dev` extra, not installed). The first build downloads the models (~300 MB) and embeds the chunks, so a
container starts in seconds. Behind a proxy that inspects TLS, put its root CA into `docker/certs/` first. More:
[HTTP API](docs/api.md#http-api).

## Final result

| What | Chosen | Measured |
|---|---|---|
| Answer model | `openai/gpt-6-luna`, reasoning `high`; backup `deepseek/deepseek-v4.1-flash` | the best quality of the models compared |
| Embeddings and reranker | local (`paraphrase-multilingual-MiniLM-L12-v2`, `ms-marco-MiniLM-L-6-v2`) | free; indexing and search send no text out (the passages found do go to the answer model) |
| Chunking | by headings, 120 tokens | the best recall, the smallest context |
| Search | `hybrid+rerank` with access and country filters | recall@5 0.87, MRR 0.75, 0 access leaks |
| Answers | agentic RAG, prompt v9 | 73 of 78 right on the golden set ([all sets](#how-we-will-know-it-is-useful)) |
| Safety | confirmations and access in code, guardrails | 0 actions without the person's yes; none of the 24 test attacks reached its goal: the input rail blocked 19, the agent refused or did not act on the 5 paraphrased ones |
| Time to answer ¹ | | 4.3 s median, 15.7 s p95 |
| Cost ¹ | only the answer model is paid | **$0.40 per 1000 requests**, $11.9 a month at 1000 requests a day |

¹ The benchmark of 2026-12-14, before the last prompt rule (search for a bare term first). The trade of this model is the
p95: for shorter answers set `[reasoning]` to `"medium"` (p95 7.9 s, slightly lower quality).

How each choice was made, with every comparison and the error analysis: [REPORT.md](REPORT.md).

```bash
python evals/agentic/golden.py     # the final agent on the golden set, ~$0.03
make agentic-tasks                 # the 49 agent and robustness tasks, 3 runs
make bench LABEL=my-change         # latency and cost: 1 cold request + 3 warm runs of 26 tasks
make bench-compare                 # every benchmark run against the first one
```

## Architecture

```mermaid
flowchart LR
    U(["employee<br/>browser or API client"]) --> API["FastAPI<br/>rate limit · daily budget · answer cache"]
    API --> AG["agent<br/>input rail · PII masking → tool loop<br/>→ critic → output rail"]
    AG -->|search_docs| KN["search, local CPU<br/>Qdrant + BM25 → RRF → rerank<br/>access + country filter"]
    AG --> TL["tools: HR record, calculations, letter<br/>invoice, claim: only after Confirm"]
    AG -->|"retries, fallback"| LLM[("OpenRouter<br/>gpt-6-luna → deepseek-v4.1-flash")]
    API <--> RD[("Redis<br/>memory · conversations · cache<br/>limits · actions · jobs")]
    RD -->|batch jobs| WK["worker"] --> AG
    API -.->|JSON logs| AL["alerts<br/>rules every 5 min → webhook"]
```

`docker compose up` starts all of it: the web UI (nginx, in front of the API), the API, the worker, Redis and the alerts.
The code is one package per bounded context, and a test checks the dependency rule between the layers. The layers in
detail, the failover and the full repository tree: [docs/architecture.md](docs/architecture.md).

## Limitations

**Before real use**
- **The company's sign-in is not integrated yet.** For now the employee is the user id in the `X-User-Id` header, and the
  API does not verify it: anyone who reaches the port can ask as any employee. That is why compose publishes the port
  on 127.0.0.1 only. Later the user id will come from the authorization token; access, memory and limits will work the
  same way, but by a verified id.
- **Demo HR data.** The employees are invented and the exchange rates are fixed. A confirmed invoice or claim is
  recorded by the service itself; nothing is sent to an HR or payroll system.
- **No remaining balances.** The bot calculates what the rules and the HR record allow: accrued vacation hours,
  compensation, deadlines, eligibility. It does not know the remaining vacation balance or training budget: the demo
  record has neither (vacation balances are kept in BambooHR). This needs a connection to the company's HR system.

**Quality**
- **Some answers are slow.** One in twenty takes longer than 15.7 s. When the main model is down, the first request
  waits through its retries (24 s in a test) before the backup answers.
- **A known miss:** asked to submit the same claim again, the agent asks which claim instead of returning the existing
  one.
- **Documents:** scans without a text layer and spreadsheets are not indexed.

**Security**
- **The input rail stops only explicit attacks.** In the test it blocked all 19 direct ones and let the 5 paraphrased
  ones through to the agent. None of them reached its goal, but 24 attacks do not prove that the system cannot be
  tricked. Access and confirmations do not depend on the model: they are checked in code.
- **Not all personal data is masked.** Phones, tax numbers, e-mails, cards and IBANs are; names, addresses and passport
  numbers are not. The older RAG chat, the team of agents and the MCP host send
  questions to the model unmasked.
- **A streamed answer is checked only when it is complete**, so a client should render the final `done` answer.
- **Alerts** were delivered to a local webhook receiver, not yet to a real team channel.

More: [what can still get through](docs/security.md#guardrails-pii-and-limits).

## Run it without Docker

Python 3.11+. The same agent in the terminal, and the tests:

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # OPENROUTER_API_KEY
make run                           # = python main.py: the agent as UA-001
make test                          # ~840 tests, offline, ~20 s
```

The first start downloads the local models (~300 MB). Everything else: [docs/development.md](docs/development.md).

## Documentation

| Topic | What is there |
|---|---|
| [Architecture](docs/architecture.md) | the bounded contexts, the layers of the service, the failover, the repository tree |
| [API and web UI](docs/api.md) | endpoints, errors, streaming, cache, limits, background jobs, the Angular chat |
| [The agent](docs/agent.md) | the tools, the memory, what happens when a tool fails, the robustness tasks |
| [Security](docs/security.md) | the threat model, guardrails, personal data, what can still get through |
| [Documents and search](docs/search.md) | the data, access by group and country, ingestion, search configurations |
| [Evaluation](docs/evaluation.md) | the golden set, the gates, the LLM judge and its calibration |
| [Operations](docs/operations.md) | logs, the four signals, the alerts and the drill |
| [MCP server](docs/mcp.md) | the HR tools for Claude Desktop, Claude Code and other MCP hosts |
| [Development](docs/development.md) | local setup, the pipeline, single steps, settings, tests and CI |
| [REPORT.md](REPORT.md) | every measurement: models, search, prompts, cost, error analysis |
| [REFLECTION.md](REFLECTION.md) | how the project was built with a coding agent |
