# Documents and search

[← README](../README.md) · **English** | [Українська](uk/search.md)

What data the bot answers from, how documents become chunks, and how a chunk is found.

## Data, access and countries

- **What is in git:** the prepared chunks `data/data_clean/chunks.jsonl` (1783 chunks of 43 documents) and
  `data/data_clean/manifest.json` (every source file with its status, title, country, access groups, chunk count and
  content hashes).
  - Both are built from the anonymised documents: company names became It-product / It-outsource, people's names,
    e-mails, phones and personal amounts were replaced, and personal documents (offers, PDPs, employee
    spreadsheets) were removed.
  - So `make run` works from a fresh clone. It needs only the API key; the local models download on first use.
- `data/data_dirty/` holds the source documents. They are **not in git** (git-ignored): `make pipeline` rebuilds the
  chunks from them. They are sorted by country: the first folder named in `[ingest.countries]` (`Usa`, `UA`,
  `costa Rica`) is the document's country; no such folder = company-wide.
- `config/access.json` maps a path prefix or glob to the groups that may read it; the longest match wins, no match =
  nobody. `[access.inherits]` builds the hierarchy: `hr`, `managers` and `leadership` include `all_employees`, so an
  HR user sees the company policies too. Access is enforced by the search (a Qdrant filter, BM25 checks the same rule),
  never by a prompt.

## Ingestion

`hr-compass ingest` turns every PDF / DOCX / HTML file into normalised markdown and chunk records in
`data/data_clean/`: `chunks.jsonl`, one `<file>.md` per document, `manifest.json` (dataset_version: the same inputs,
pipeline and rules give the same id), `_report.json` and `audit.jsonl` (append-only lineage: what happened to each file
in each run). It is incremental: an unchanged file is reused with its original `ingested_at`; access groups and
countries are recomputed every run, so editing the rules needs no re-ingest; a file gone from the input loses its
chunks. Scans without a text layer and unsupported types are reported, not indexed. `--full` re-ingests everything.

**Dedup** runs over the whole folder at the end of every run (`ingestion/domain/dedup.py`), because it depends on
the other files:
- **Exact duplicates.** Each document is hashed after normalisation (`doc_hash`, sha256 of the canonical text, so line
  endings, spacing and Unicode forms do not matter). Of several documents with one hash, one copy is kept: a current
  one over an archived one, then the shorter path. The others stay in `manifest.json` with `duplicate_of` and
  0 chunks, so they are not indexed twice.
- **Near-duplicates** (word 5-shingles, Jaccard ≥ 0.8) are listed per document in `manifest.json`
  (`near_duplicates`). They are versions of one document, so the outdated ones are marked **superseded**:
  - every document under `[ingest].archive_marker` (`/Archive/`), replaced by its most similar current version
    (`superseded_by`);
  - of two current versions with different effective dates, the older one;
  - current versions that cannot be ordered (no dates, or the same date) are both kept, so no rule is lost.
- Superseded chunks stay in `chunks.jsonl` (flag `superseded`) and in the index, but **search skips them for
  answers** (`Query.current_only`, a Qdrant `must_not` filter, the same rule in BM25). An answer must come from the
  rule in force: the prompt rule "the newer source wins" cannot help when only the old version was retrieved.
A change of the chunking (`strategy`, `chunk_tokens`, `fixed_overlap`) also re-ingests everything once; texts that
come out the same keep their cached vectors. Every run gets its own id (its UTC start time in microseconds, always
after the previous run's id). Two runs started within one tick of the Windows clock (~15 ms) therefore never share
an id, and their events in `audit.jsonl` never mix.

Chunks (`[ingest].strategy = "headings"`): split on headings, whole paragraphs / list items / table rows packed up to
120 tokens (a table piece repeats its header), the section path in front of the text for embedding. The other strategy,
`"fixed"`, is a sliding window of `chunk_tokens` tokens with `fixed_overlap` = 20 shared tokens; headings-120
is the default because it has the best recall in the chat's search and the smallest context
([REPORT, A6](../REPORT.md#a6-chunking-strategy-headings-vs-fixed)). The limit is soft: a sentence, a table row or a list
item longer than it is never cut ([REPORT, A5](../REPORT.md#a5-chunk-size-the-first-cut-limit-120-tokens)).

## Search

| Config | How | Good at |
|---|---|---|
| `vector` | the query is embedded (`paraphrase-multilingual-MiniLM-L12-v2`, fastembed), Qdrant cosine | other wording, another language |
| `bm25` | keyword search over section path + text | exact codes and names (`DB-450`, `PFL-DC`) |
| `hybrid` | top-20 of both fused by Reciprocal Rank Fusion, 1 / (60 + rank) | both; ranks, not scores (scales differ) |
| `hybrid+rerank` | the 20 hybrid candidates re-ordered by a cross-encoder (`ms-marco-MiniLM-L-6-v2`, or OpenRouter `/rerank` with `[search].reranker = "openrouter"`) | the right chunk at the top; slower |

```bash
hr-compass search "DB-450" --groups all_employees,hr --config hybrid+rerank    # make search QUERY="..."
hr-compass eval retrieval                  # recall@5 / MRR / context tokens per config -> evals/results/retrieval_eval.json
hr-compass eval chunks                     # how the chunking cuts the corpus -> evals/results/chunk_stats.json
hr-compass eval pairs --skip-archived      # semantic near-duplicates from different documents
```

The shipped search is `hybrid+rerank`: recall@5 0.87, MRR 0.75 on the 23 answerable questions, 0 chunks shown to a user
who may not read them. All configurations: [REPORT, A7](../REPORT.md#a7-search-configurations-by-question-kind-local-embeddings).

**Another embedding model.** The default is local: free, offline, and indexing sends no text out. A provider model finds
more (vector search alone: 0.96 / 0.84), but every chunk's text is sent to the provider once
([REPORT, A8](../REPORT.md#a8-embedding-model-local-or-openrouter)). To switch, set this and run `make prepare`:

```toml
[embeddings]
provider = "openrouter"
model = "openai/text-embedding-3-large"
dim = 3072
```
