# Architecture

[← README](../README.md) · **English** | [Українська](uk/architecture.md)

Domain-driven design, one package per bounded context, each with three layers:

| Context | Domain (pure) | Application (use cases, ports) | Infrastructure (adapters) |
|---|---|---|---|
| `ingestion` | normalise, chunk, dedup, document metadata | `IngestDocuments` (incremental) | PDF / DOCX / HTML extractors, dataset files |
| `knowledge` | `ChunkRecord`, `AccessPolicy`, `Query` / `Hit`, retriever ports, RRF | hybrid + rerank composition, `SearchService` | fastembed, Qdrant, BM25, rerankers |
| `assistant` | `Reply`, `RagAnswer`, `Intake`, context with `[S1]` labels | `AskQuestion` (RAG) | resilient LLM over OpenRouter |
| `evaluation` | testset + lint, scores, judge contract, retrieval metrics, gate | retrieval eval, answer eval, judge | testset and result files |

`shared/` is the kernel every context uses (paths, settings, logging, the OpenRouter gateway, tokenizer, prompt files);
`cli/` is the command line and the **composition root**: the only place that decides which adapter implements which
port. `api/` is the second composition root: the same agent and search behind FastAPI ([HTTP API](api.md#http-api));
nothing else imports it. The dependency rule is enforced by `tests/test_architecture.py`: a domain imports no I/O library and no other
layer, an application never imports infrastructure, the kernel never imports a context, and no module keeps state in
globals (models, caches and clients are objects built once per command).

```mermaid
flowchart LR
    DOCS[("data/data_dirty<br/>Usa · UA · costa Rica")] -->|hr-compass ingest| ING["ingestion<br/>extract · normalise · chunk"]
    ING --> CHUNKS[("data/data_clean/chunks.jsonl<br/>ChunkRecord: access · country")]
    CHUNKS -->|hr-compass index| KN["knowledge<br/>vector (Qdrant) + BM25 → RRF → rerank<br/>access + country filter"]
    Q(["question + user groups"]) -->|hr-compass chat| AS["assistant<br/>intake → condense → search → answer"]
    AS --> KN
    AS -->|"structured JSON, retries, fallback"| OR[("OpenRouter")]
    AS --> R(["answer + cited chunks"])
    TS[("evals/testset.json")] -->|hr-compass eval| EV["evaluation<br/>lint · recall/MRR · scores · judge · gate"]
    EV --> KN
    EV --> AS
    EV --> RES[("evals/results/")]
```

## Layers: gateway, reasoning, retrieval, memory, failover

The running service (the API and the final agent) by layer. Each box names the code that does it.

```mermaid
flowchart TB
    U(["employee: UI / curl<br/>X-User-Id"])

    subgraph GW["Gateway: who asks, how much, what gets in"]
        direction LR
        API["FastAPI /v1 (api/)<br/>Pydantic schemas: 422 · request_id · access log"]
        LIM["rate limit + daily $ budget per employee<br/>Redis INCR+EXPIRE (api/limits.py) → 429 + Retry-After"]
        CACHE["answer cache (api/cache.py)<br/>key: question · employee · model · prompt versions · index · memory"]
        RIN["input rail + PII masking<br/>(agentic/guard.py, shared/pii.py)"]
        API --> LIM --> CACHE --> RIN
    end

    subgraph RS["Reasoning: what to do"]
        direction LR
        AG["Agent.aturn (agentic/agent.py)<br/>tool loop, prompt v9<br/>limits: 8 steps · 60k tokens · $0.03 · 120 s"]
        TL["tools (agents/tools.py)<br/>calculate · days_between · business_days · convert_currency<br/>get_employee_profile (only the caller) · draft_hr_letter"]
        ACT["side effects: invoice, claim<br/>→ pending action → POST /actions/{id}/confirm (code, not text)"]
        CR["critic (code): sources, invented numbers"]
        ROUT["output rail: links, images, canary, prompt leak"]
        AG --> TL
        AG --> ACT
        AG --> CR --> ROUT
    end

    subgraph RT["Retrieval: what the documents say"]
        direction LR
        SD["search_docs (knowledge/)<br/>fastembed → Qdrant  +  BM25 → RRF → cross-encoder rerank"]
        ACL["access + country filter in the query<br/>(config/access.json)"]
        DR["document rail: an instruction in a chunk is cut out<br/>(agents/documents.py)"]
        SD --- ACL
        SD --> DR
    end

    subgraph MEM["Memory: what is known about the person"]
        direction LR
        LT["long-term, per employee (agentic/memory.py)<br/>facts · feedback rules · episodes; no TTL; DELETE /v1/memory"]
        ST["conversation history (Redis, TTL)<br/>context budget: old turns dropped first"]
        LK["memory lock: SET NX PX → 409 busy"]
    end

    subgraph FO["Failover: when something below fails"]
        direction LR
        CL["OpenRouterClient (shared/openrouter.py)<br/>timeouts · retry with backoff, jitter, Retry-After"]
        CH["model chain [fallback]<br/>gpt-6-luna (reasoning high) → deepseek-v4.1-flash"]
        DG["honest degradation<br/>all models failed: 502 model_unavailable + Retry-After, not cached<br/>a tool failed: UNAVAILABLE, the answer says so · Redis down: 503 · slow: 504<br/>a limit hit: a partial answer, not cached"]
        CL --> CH --> DG
    end

    OR[("OpenRouter")]
    RD[("Redis: AOF volume")]
    WK["arq worker: POST /v1/batch → 202 job_id<br/>the same agent, read-only"]

    U --> API
    RIN --> AG
    AG -->|search_docs| SD
    AG <-->|read / remember| LT
    AG <--> ST
    AG -->|model calls| CL
    CH --> OR
    LIM -.-> RD
    CACHE -.-> RD
    LT -.-> RD
    ST -.-> RD
    API -->|batch| RD --> WK --> AG
    ROUT -->|"answer + citations + pending actions (JSON or SSE)"| U
```

The failover is tested without a network: the chain answers with the next model when one gives up
(`tests/shared/test_openrouter_stream.py`, `tests/assistant/test_resilient_llm.py`). When every model fails, the API
answers 502 `model_unavailable` and caches nothing (`tests/api/test_ask.py`). A model that gave up after its retries is
put aside for `[fallback].cooldown_s` (60 s): the next steps and requests go straight to the backup instead of waiting
through the retries again. It is tried again after that, or at once if the backup fails too. Tool failures come from the fault
flags of the robustness tasks: f01–f07 cover a timeout, a 429, a 503, a broken schema, and a failed or lost side effect. The `model_unavailable` alert pages when the provider refuses the
key or the credits ([Observability](operations.md#observability-trace-metrics-alerts)). Every model of the chain must exist in
`/api/v1/models`. A retired slug answers 400, which is in `skip_statuses`, so it ends the chain instead of passing to
the next model. That is why `google/gemini-2.5-flash` (retired) was replaced on 2026-12-13, and a test checks the
shipped chain.

**The chain: `openai/gpt-6-luna` (reasoning `high`) → `deepseek/deepseek-v4.1-flash`.** The backup is another provider,
so an OpenAI outage does not take it down too; a test checks that every model of the chain is priced and from its own
provider. Why these two: [REPORT, H12](../REPORT.md#h12-the-main-model-on-prompt-v9-the-full-comparison).

## Repository structure

```
main.py              entry point: python main.py = make run = the final agent (agentic chat); python main.py chat =
                     the RAG chat (make chat); python main.py run = the full pipeline (make pipeline)
hr_compass/          the service, one package per bounded context (see above)
config/              settings.toml (every tunable number), access.json (who may read what),
                     experiments/ (one config per chunking variant: headings / fixed × 120 / 250 tokens)
prompts/             prompt versions + CHANGELOG.md; agents/ = the agents' prompts and tool descriptions
data/                data_clean/chunks.jsonl + manifest.json (anonymised chunks, in git); mock/ = the demo HRIS
                     of the agents (invented people, fixed exchange rates); problem_corpus/ = three documents
                     with problems (an injected instruction, two versions of one rule);
                     data_dirty/ (source documents) and experiments/ (chunking variants) are git-ignored
evals/               testset.json (golden set), labels.json (hand labels for the judge), testset_review.md,
                     results/ (every eval run and the baselines); README.md maps the scoring functions;
                     agents/ = the agent tasks and their eval results; mcp/ = the same tasks over MCP;
                     agentic/ = the multi-session scenarios and the robustness tasks of the final agent;
                     bench/ = the performance benchmark; observability/ = a real incident log and its alert
tests/               tests, mirroring the package
ui/                  the web UI: an Angular chat over the HTTP API, served by nginx (docs/api.md)
Dockerfile           the image of the API and the batch worker; ui/Dockerfile = the UI's; compose.yaml = ui + api +
                     worker + redis (make up)
.github/workflows/   CI: ruff + pytest (with a Redis service), the evals with a threshold, and the Docker stack
                     (build, compose up, smoke test), on every push and pull request
docs/                the documentation in detail, one file per topic; docs/uk/ = in Ukrainian
REPORT.md            retrieval and answer metrics, error analysis, conclusions
REFLECTION.md        how the project was built with a coding agent; CLAUDE.md = the agent's instructions
```
