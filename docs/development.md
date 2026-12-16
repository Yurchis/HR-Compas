# Development

[← README](../README.md) · **English** | [Українська](uk/development.md)

Local Python instead of Docker: setup, the command-line chats, the pipeline, settings, tests.

## Development setup (local Python: the CLI chat, tests, evals)

Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt    # = pip install -e ".[dev]": the package, the `hr-compass` command, pytest, ruff
cp .env.example .env               # OPENROUTER_API_KEY, the only secret (chat and answer evals need it)
```

The embedding model (~220 MB) and the reranker (~80 MB) are downloaded on first use into `.models/`.

## Run with one command

**The final agent on the data already prepared** (`data/data_clean` and the cached vectors):

```bash
make run                         # = python main.py: the agentic HR assistant, as UA-001
make run EMPLOYEE=CR-001         # = python main.py --employee CR-001; demo employees: UA-001, US-001, CR-001
python main.py "Скільки днів відпустки мені належить?"     # one question, then exit
```

`python main.py [question] [options]` is `hr-compass agentic chat`.

It is the agent of [Agentic RAG with memory](agent.md#agentic-rag-with-memory): it decides when and how to search,
uses the tools (HR record, calculations, letters, invoices and claims after your `y`), and remembers you between
sessions. In the chat: `/new` a new session, `/down <comment>` feedback, `/memory`, `/forget`, `/quit`.

**The classic RAG chat** (one search with the question, then an answer with citations):

```bash
make chat                                             # = python main.py chat: the interactive chat
python main.py chat "How many days a week can I work from home?"       # one answer
python main.py chat "Скільки днів відпустки?" --country UA --groups all_employees,hr --debug
```

`python main.py chat` is `hr-compass chat`. Both work without activating `.venv` (`main.py` re-runs itself with `.venv`'s Python).
It starts in a few seconds because nothing is rebuilt. The prepared chunks are in git, so this works from a fresh clone.
On a new machine the first start downloads the local models (~300 MB) and embeds the chunks (~1 min). If no data
is there, it says so and points to `make pipeline`.

**The full RAG pipeline** (a separate command):

```bash
make pipeline                                         # = python main.py run --check: documents ... -> the chat
python main.py run                                    # the same without the checks
make prepare                                          # = python main.py run --no-chat --check: rebuild + check only
```

`python main.py run` is `hr-compass run`. It goes through the whole pipeline in order and stops at the first step that
fails. With no documents in `[ingest].source_dir` it stops at once and leaves the prepared data untouched:

```
[1/3] ingest   documents -> chunks           unchanged files are reused, so a re-run takes about a second
[2/3] index    chunks -> vectors -> index    vectors come from the cache; stops if the access check fails
      checks   (--check) testset lint + search quality gate against evals/results/retrieval_baseline.json
[3/3] chat     one answer, or the interactive chat
```

The first run on a new machine also downloads the models (~300 MB) and embeds every chunk (~1 min); after that the
whole run, from the documents to an answer, takes about 6 s. Each step logs to its own file (`logs/ingest.log`,
`logs/index.log`, `logs/eval.log`, `logs/chat.log`). Options: `--groups`, `--country`, `--model`, `--no-intake`,
`--debug` (as for `chat`), `--full` (re-ingest every file), `--check`, `--no-chat`.

## Run a single step

```bash
hr-compass ingest                  # documents -> chunks (incremental); make ingest
hr-compass index                   # chunks -> vectors (cached) -> index, access check; make index
hr-compass eval lint               # the testset still matches the chunks
hr-compass eval retrieval --gate   # search quality against the baseline; make gate-search
hr-compass chat                    # the RAG chat only (the data must be prepared); make chat, python main.py chat
hr-compass chat "How many days a week can I work from home?" --groups all_employees --debug
```

`python main.py <command>` is the same as `hr-compass <command>`.

## Configuration

Everything tunable is in `config/settings.toml`; an unknown key or an invalid value is a startup error.

| Section | What |
|---|---|
| `[openrouter]`, `[models]`, `[pricing]` | main model, aliases for `--model` / `--models`, prices |
| `[reasoning]` | reasoning effort per model (`none` … `high`); a model not listed gets no parameter |
| `[generation]` | temperature (0), top_p, max_tokens |
| `[timeout]` | Pattern 1: connect/read/write/pool timeouts + a hard deadline per attempt |
| `[retry]` | Pattern 2: retry on 429/5xx/timeouts with exponential backoff, jitter, `Retry-After` |
| `[structured_output]` | Pattern 3: `json_schema` in every request, pydantic validation, repair requests |
| `[fallback]` | Pattern 4: the next model when one runs out of attempts; not for 400-403; how long a failed model is put aside |
| `[ingest]`, `[ingest.countries]` | folders, chunking strategy (headings / fixed), chunk size, fixed overlap, tokenizer, archive marker, country folders |
| `[embeddings]` | provider (local / openrouter), model, dimension, batch, model and cache folders |
| `[search]` | mode, k, candidates, RRF k, reranker (local / openrouter) |
| `[rag]` | answer / intake / condense prompts, history turns, context budget |
| `[access]`, `[access.inherits]` | rules file, default groups, group hierarchy |
| `[eval]` | testset, labels, results folder, gate tolerance, judge prompts |
| `[logging]` | log folder, rotation |

## Tests

```bash
python -m pytest -q        # make test: ~840 tests, offline (models and the API are faked), ~20 s
python -m ruff check .     # make lint
```

Tests mirror the package (`tests/<context>/`), use explicit fakes (`tests/fakes.py`) instead of patching module
globals, and include the architecture rule, PII-free INFO logs and an end-to-end CLI run with a mocked API. Some
tests skip themselves:
- tests that need the downloaded models, until `hr-compass index` has fetched them;
- tests of the real testset against the corpus, until `hr-compass ingest` has run;
- live judge tests, unless `HR_COMPASS_LIVE=1`.

**CI** (`.github/workflows/tests.yml`, GitHub Actions) runs three jobs on every push and pull request. Any one
failing fails the run:

| Job | What runs | Fails when |
|---|---|---|
| `tests` | `ruff check` and `pytest` on Python 3.11 and 3.12 (~840 tests; a few skip: downloaded models, live judge) | a test fails or the linter complains |
| `ui` | the UI's API types are regenerated from the API's schemas, then the unit tests (Vitest) and the production build | the committed types are stale, a test fails or the build breaks |
| `evals` | the real evals on the committed chunks, local models only (free, no API key): `eval lint`, `eval retrieval --gate`, `agents lint`, `agentic lint` | the testset or an agent task no longer matches the chunks; recall@5 or MRR of any search configuration drops by more than 0.05 against `evals/results/retrieval_baseline.json`; a question that was found is no longer found; a search returns a chunk the user may not read |

The `evals` job caches the models (~300 MB) and the chunk vectors between runs, and keeps the measured numbers as the
`retrieval-eval` artifact.

The answer evals (`hr-compass eval answers --gate`) call a paid model, so they are not in CI and stay a local release
step.
