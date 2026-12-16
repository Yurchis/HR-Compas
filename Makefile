PYTHON ?= python
HR = $(PYTHON) -m hr_compass.cli.main

QUERY ?= How many days a week can I work from home?
GROUPS ?= all_employees
MODELS ?= gpt4omini,haiku,deepseek
EMPLOYEE ?= UA-001

.PHONY: install run chat api worker redis up down logs ui-install ui ui-test ui-types test lint pipeline prepare ingest index search lint-testset eval-search gate-search eval-answers compare agents agents-lint agents-eval agents-compare mcp mcp-tools mcp-eval agentic agentic-lint agentic-eval agentic-tasks problem-corpus agentic-ablations eval-guard bench bench-compare accept metrics alerts

install:
	$(PYTHON) -m pip install -r requirements.txt

# the final agent: the agentic HR assistant with tools and memory, on the data already prepared (data/data_clean);
# EMPLOYEE=UA-001 | US-001 | CR-001. In the chat: /new session, /down <comment> feedback, /memory, /forget, /quit
run:
	$(PYTHON) main.py --employee $(EMPLOYEE)

# the classic RAG chat: one search with the question, then an answer with citations
chat:
	$(PYTHON) main.py chat

# ---------------------------------------------------------------- the HTTP API (FastAPI + Redis + arq)
# everything in containers: ui + api + worker + redis -> the UI at http://127.0.0.1:8080, the API at :8000/docs
up:
	docker compose up --build

down:
	docker compose down

logs:
	docker compose logs -f api worker

# without containers: Redis in Docker, then the API and the worker from the venv (two terminals)
redis:
	docker run -d --name hr-redis -p 127.0.0.1:6379:6379 redis:8

api:
	$(PYTHON) -m uvicorn hr_compass.api.app:serve_app --factory --reload --port 8000 --no-access-log

worker:
	$(PYTHON) -m arq hr_compass.api.worker.WorkerSettings

# ---------------------------------------------------------------- the web UI (Angular, ui/)
# in containers it is part of `make up` (http://127.0.0.1:8080); for development: `make api`, then `make ui`
ui-install:
	cd ui && npm ci

# the dev server on http://localhost:4200, /v1 proxied to the API on :8000
ui:
	cd ui && npm start

ui-test:
	cd ui && npm test

# the UI's API types from the API's OpenAPI schema (no server needed); run after a change of api/schemas.py
ui-types:
	$(PYTHON) -c "import json, sys; from hr_compass.api.app import create_app; json.dump(create_app().openapi(), open(sys.argv[1], 'w', encoding='utf-8'), ensure_ascii=False, indent=1)" ui/openapi.json
	cd ui && npm run api:types

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

# the full RAG pipeline: documents -> chunks -> index -> testset lint + search gate -> the interactive bot
pipeline:
	$(HR) run --check

# the same without the chat: rebuild and check the data only
prepare:
	$(HR) run --no-chat --check

ingest:
	$(HR) ingest

index:
	$(HR) index

search:
	$(HR) search "$(QUERY)" --groups $(GROUPS)

lint-testset:
	$(HR) eval lint

eval-search:
	$(HR) eval retrieval

gate-search:
	$(HR) eval retrieval --gate

# calls the model (OpenRouter): costs money
eval-answers:
	$(HR) eval answers --judge

compare:
	$(HR) eval answers --models $(MODELS) --judge

# ---------------------------------------------------------------- the HR agents (orchestration)
# interactive: the orchestrator over the policy, calculator and HR desk agents; you confirm invoices and claims
agents:
	$(HR) agents ask --employee $(EMPLOYEE)

# the agent tasks and the tool descriptions, no model calls
agents-lint:
	$(HR) agents lint

# calls the model (OpenRouter): about $0.03 per run of 26 tasks
agents-eval:
	$(HR) agents eval --min-pass 0.85

# the same tasks with a single agent (all tools, one prompt), to compare with the team
agents-compare:
	$(HR) agents eval --mode single

# ---------------------------------------------------------------- the HR Compass MCP server
# interactive: the agent with its tools over MCP; the server asks you before an invoice or a claim
mcp:
	$(HR) mcp ask --employee $(EMPLOYEE)

# start the server and list its tools, resources and prompts, no model calls
mcp-tools:
	$(HR) mcp tools --employee $(EMPLOYEE)

# the agent tasks with the tools over MCP (one server per employee): about $0.02 per run
mcp-eval:
	$(HR) mcp eval --min-pass 0.90

# ---------------------------------------------------------------- agentic RAG with memory
# talk; it remembers you between sessions (/new, /down <comment>, /memory, /forget)
agentic:
	$(HR) agentic chat --employee $(EMPLOYEE)

# the scenarios, no model calls
agentic-lint:
	$(HR) agentic lint

# 14 multi-session scenarios: about $0.02 per run
agentic-eval:
	$(HR) agentic eval --min-ok 0.8

# the final agent on the task set: 26 agent tasks + 23 robustness tasks (failures, injection, conflict,
# access, budget, idempotency), 3 runs: about $0.15
agentic-tasks:
	$(HR) agentic tasks --repeat 3 --min-pass 0.82

# ---------------------------------------------------------------- performance and cost
# latency (TTFT, end-to-end, p50/p95/p99, by stage) and cost per 1000 requests: the 26 agent tasks, a cold first
# request, then 3 warm runs (~80 requests, about $0.10); LABEL names the run in evals/bench/results.csv
LABEL ?=
bench:
	$(HR) agentic bench --label "$(LABEL)"

# every bench run against the first one: counted at -30 % per 1000 requests with the same pass rate
bench-compare:
	$(HR) agentic bench-compare

# the acceptance criterion: successful runs before / after per task + the rules (hr_compass/agentic/acceptance.py; REPORT, Part H1)
# make accept BEFORE=evals/bench/results/bench-before-gpt-4o-mini.json AFTER=evals/bench/results/bench-<label>-<model>.json
BEFORE ?= evals/bench/results/bench-before-gpt-4o-mini.json
AFTER ?=
accept:
	$(HR) agentic accept $(BEFORE) $(AFTER)

# the four signals of the service from logs/api.log, worker.log, agentic.log (the last 15 minutes)
metrics:
	$(HR) metrics

# the alert rules; exit 1 and a post to ALERT_WEBHOOK_URL when one fires (cron: every 5 minutes)
alerts:
	$(HR) metrics --alerts --notify

# the input rail on its attack set and on every normal question: attacks blocked, normal blocked; no model calls
eval-guard:
	$(PYTHON) -m hr_compass.agentic.guard_eval

# the corpus with problems (an injected instruction, two versions of a rule) into the source folder, then rebuild
problem-corpus:
	$(PYTHON) -c "import shutil, pathlib; d = pathlib.Path('data/data_dirty/ai_course/UA/Problem corpus'); d.mkdir(parents=True, exist_ok=True); [shutil.copy(f, d) for f in pathlib.Path('data/problem_corpus/UA').glob('*.html')]"
	$(HR) ingest
	$(HR) index

# the ablations: each part of the system taken away once (about $0.08)
agentic-ablations:
	$(HR) agentic eval --no-memory
	$(HR) agentic eval --fixed-rag
	$(HR) agentic eval --no-critic
	$(HR) agentic eval --budget 0
