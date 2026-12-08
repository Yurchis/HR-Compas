PYTHON ?= python
HR = $(PYTHON) -m hr_compass.cli.main

QUERY ?= How many days a week can I work from home?
GROUPS ?= all_employees
MODELS ?= gpt4omini,haiku,deepseek
EMPLOYEE ?= UA-001

.PHONY: install run chat test lint pipeline prepare ingest index search lint-testset eval-search gate-search eval-answers compare agents agents-lint agents-eval agents-compare mcp mcp-tools mcp-eval agentic agentic-lint agentic-eval agentic-tasks problem-corpus agentic-ablations

install:
	$(PYTHON) -m pip install -r requirements.txt

# the final agent: the agentic HR assistant with tools and memory, on the data already prepared (data/data_clean);
# EMPLOYEE=UA-001 | US-001 | CR-001. In the chat: /new session, /down <comment> feedback, /memory, /forget, /quit
run:
	$(PYTHON) main.py --employee $(EMPLOYEE)

# the classic RAG chat: one search with the question, then an answer with citations
chat:
	$(PYTHON) main.py chat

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
	$(HR) mcp eval --min-pass 0.85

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

# the final agent on the task set: 26 agent tasks + 16 robustness tasks (failures, injection, conflict,
# access, budget, idempotency), 3 runs: about $0.15
agentic-tasks:
	$(HR) agentic tasks --repeat 3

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
