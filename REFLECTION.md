# Reflection: building HR Compass with a coding agent

The whole project was written with Claude Code as the coding agent, in Russian prompts, starting from reference
implementations (ingestion, RAG, evaluation, agents, MCP). The agent worked under the project instructions in [`CLAUDE.md`](CLAUDE.md)
(what the project is, what the repository must contain, its technical constraints). My
global instructions added two rules that mattered: reply in the language of my question, and keep everything in the
repository (code, README, REPORT, commits) in English.

The history was squashed once (see episode 2), so the early work is in `ff3a16e` and the later steps are separate
commits. The episodes below come from my session transcripts; the dates are those of the sessions.

## 1. Ingestion, step by step (2026-11-12)

**What I asked.** "Find the code that handles HTML, DOC and PDF in the reference code and do the same in my project", then the
ingestion steps one by one (normalise, content hash, near-duplicates with 5-shingles, chunking by headings, chunk
records with access and versions, dataset version, an incremental run).

**What the agent did well.** Each task became a small, pure function with its own tests
(`hr_compass/ingestion/domain/normalize.py`, `dedup.py`, `chunking.py`, `tests/ingestion/`), and the extractors
keep the structure the chunker needs (headings → `#`, lists, tables as `| a | b |`).

**What I had to redo.** My first prompt asked for all three formats at once; the agent started on all of them, and I
stopped it twice ("stop, let's start with HTML", "I need the processing code", "where is the processed text?"). One
format per prompt, each with a visible output, worked. Later I noticed that the "120-token" chunks were not all
120 tokens. The agent explained that the limit is soft: a paragraph or a table is never cut. I had it measure and
document this, not hide it: 57 chunks over the limit, and why
([REPORT, "Chunk size: the first cut"](REPORT.md#a5-chunk-size-the-first-cut-limit-120-tokens)). Then it compared
headings and fixed chunking at 120 and 250 tokens on the same testset, which is why headings-120 is the default.

**How I checked it.** pytest on the pure functions; `hr-compass eval chunks` (sizes, mid-sentence starts, cut
tables); reading `chunks.jsonl` myself ("check the integrity of the JSON and the chunks").

## 2. Anonymising the corpus, and rewriting the history (2026-11-15)

**What I asked.** "Go through every file and replace company names, phones, e-mails and people's names."

**What the agent did well.** It listed what each file contained before changing anything and asked about the unclear
cases. That is how I found out which files were offers and personal documents and deleted them myself.

**What I had to redo.** It started on `data/data_clean`, which is an output of the pipeline. I redirected it to the
source, `data/data_dirty`, so the next ingest stays clean. The replacement names were mine, not the agent's
(the two company names → `it-product` and `It-outsource`, salaries → 100 $, one address for every office). A test
now fails if a real company or owner name reaches a file git would commit (`tests/test_no_private_data.py`); it
caught this very file in its first draft. After that I asked
it to check the whole project for personal or company data again. After that check I put `data/data_dirty` into
`.gitignore` and deleted the logs. Because earlier commits had contained the original files, I had the history
squashed and force-pushed (hence the single first commit `ff3a16e`).

**How I checked it.** A second, independent search of the repository for names, e-mails and amounts, after the
changes and not by the same prompt that made them. The access rules are in `config/access.json`, and every
`hr-compass index` runs an access check ("nothing an ordinary employee may not read").

## 3. A reviewer prompt that found a fake dedup (2026-11-15/16)

**What I asked.** I had the agent write a strict reviewer prompt from the acceptance criteria ("score only on evidence:
files, code, results of commands"), then ran it on my own repository in a clean session.

**What the agent did well.** As a reviewer it was harder on the project than as an author. It found that dedup only
*reported* near-duplicates, so an archived handbook still answered questions (q23 in the testset).

**What I had to redo.** The fix I asked for: "drop documents with the same `doc_hash`, mark near-duplicate older
versions as superseded, keep `Archive/` out of answers"
(`hr_compass/ingestion/domain/dedup.py` → `superseded`, `knowledge/domain/retrieval.py` → `current_only`). Then the
order mattered: pytest and ruff first, re-ingest, the retrieval eval, and only then the claim that q23 was fixed.
q23 still fails in retrieval with the local model (REPORT A3): the archived chunk ranks above the current one. The
report says so instead of calling it fixed.

**How I checked it.** `tests/ingestion/test_dedup.py`; `hr-compass eval retrieval --gate` against
`evals/results/retrieval_baseline.json`; the testset review (`evals/testset_review.md`), which I asked the agent to
verify against the files itself and then read.

## 4. Calibrating the LLM judge on my own labels (2026-11-15)

**What I asked.** "Prepare data for calibration", then "first check it yourself and write where it is false or where
you cannot judge".

**What the agent did well.** It picked 30 real answers (every case once, the three models in rotation) and wrote the
calibration command (`hr-compass eval calibrate`).

**What I had to redo.** The labels had to be mine, not the agent's, or the calibration would measure the agent against
itself. I set `"correct": false` in `evals/labels.json` blind to the judge. The judge agreed with me on 28/30. The
one false pass (q23-deepseek, an answer faithful to the *archived* handbook) came from our reference answer, which
mentioned the outdated value. The fix went into the testset (a `trap` field), not into the judge prompt
(REPORT B4, "Judge calibration").

**How I checked it.** Agreement, false pass and false fail against my labels; re-running `eval calibrate` after the
reference fix (1.00 on that run, so 0.93–1.00 is the honest range).

## 5. Agents, MCP, agentic RAG, and an audit against the assignment (2026-12-06 … 2026-12-08)

**What I asked.** "Take the reference agent loop as the base and do the same with my own agents", "take the reference MCP server and implement my MCP
server with error handling and logging", "agentic RAG, do it fully with logging", and at the end "check whether
everything of the assignment is done", followed by "fix it".

**What the agent did well.** The guard for side effects is code, not prompt (`agents/loop.py: guard`, and MCP
elicitation in `mcp_server/server.py`). The evals score in code without a judge. And the eval found real bugs that
were fixed in code, not by loosening the checks (REPORT E3): episodes that kept "my manager said 30 days", and a
`remember` example that came back after `/forget`.

**What I had to redo or push back on.**
- The audit showed that several parts of the assignment were missing even though the project "looked done":
  - no fault injection, no retries, no checks of what a tool returns, no idempotency key;
  - no injected instruction and no two versions of a rule in the corpus;
  - no explicit 403 over MCP, no `REFLECTION.md`.

  The takeaway: ask for an audit against the text of the assignment, item by item, before calling a step done.
- In the fix itself, the agent's first drafts had bugs that the tests or a reread caught before anything ran:
  - a circular import between `tools.py` and `documents.py`;
  - a sentence splitter in `quarantine` that would have cut "2.62" into "2. 62";
  - f-strings with nested quotes that only work on Python 3.12, while the project promises 3.11;
  - PowerShell's `Set-Content` writing a UTF-8 BOM into three source files.
- The first real run of the new task set passed 0.60, although all 569 tests were green. Most of its failures were
  bugs in the code the agent had just written, not in the model (REPORT F3):
  - a check that blocked a valid claim, because two dates joined by a space read as "15 202";
  - a critic check that made the model rewrite a correct invoice answer into "could not be checked";
  - an eval that counted a lost-then-repeated invoice as nothing created;
  - a substring check that passed because "дат" sits inside "подати".

  The scripted tests checked what we expected; only the real model found what we had not. The prompt rule the agent
  proposed for s12 ("ask first") broke 7 tasks. It was replaced in a new version (v6), and the v5 run stays in the
  report as the "first run".

**How I checked it.**
- The full test suite and ruff after every change (`tests/agents/test_robustness.py`,
  `tests/agentic/test_robustness.py`, `tests/mcp_server/`).
- `hr-compass agentic lint` for the task set; the retrieval gate after adding the new documents, to be sure they did
  not change search quality.
- The real eval repeated three times (REPORT part F), whose first run is kept to show what the failures were before
  the fixes.

## What I take from it

- **One step, one visible result.** The agent does more at once than I can review; a prompt per task with an output
  I can open kept the work reviewable.
- **Verification is mine.** The checks that mattered were the ones I ran or labelled myself:
  - hand labels for the judge;
  - a reviewer prompt in a clean session;
  - a second search for personal data;
  - an audit against the assignment text.

  An agent checking its own work in the same session finds less.
- **Keep the instructions in the repository.** [`CLAUDE.md`](CLAUDE.md) told every session what the project requires,
  so "where is `prompts/`, `results/`, `REPORT.md`" did not have to be repeated. The language rule (English in the
  repo, my language in the chat) saved a rewrite of every README.
