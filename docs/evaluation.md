# Evaluation

[← README](../README.md) · **English** | [Українська](uk/evaluation.md)

`evals/testset.json` is the golden set: 26 cases, each with the user's `groups`, the `relevant` chunks (quotes, so the
labels survive re-chunking), the `must` facts an answer has to contain (every group needs one option; Ukrainian
options for Ukrainian answers) and a `reference` answer. Kinds: paraphrase 11, exact 4, cross-lingual 4, access 2,
stale 2 (an archived handbook says otherwise), no_answer 3 (the bot must abstain).

```bash
hr-compass eval lint                                   # test the tests: no model calls, exit 1 on problems
hr-compass eval retrieval --save-baseline | --gate     # search quality gate (evals/results/retrieval_baseline.json)
hr-compass eval retrieval --lenient                    # another chunking: a quote it cuts is a miss, not an error
hr-compass eval chunks                                 # chunk sizes, mid-sentence starts, cut tables, over the limit
hr-compass eval answers --judge                        # the real bot on every case (calls the model); make eval-answers
hr-compass eval answers --models gpt4omini,haiku,deepseek --judge   # model comparison table; make compare
hr-compass eval answers --repeat 3                     # pass@1, passed every run, flaky cases
hr-compass eval answers --save-baseline | --gate       # answer quality gate (evals/results/answers_baseline.json)
hr-compass eval calibrate                              # the judge against answers labelled by people (evals/labels.json)
```

- **chunks** (free, no model): chunk count, median / p95 / max tokens, chunks over `[ingest].chunk_tokens`, chunks that
  start mid-sentence, cut table rows, chunks under 20 tokens and chunks without a section path. Together with
  `retrieval --lenient` it compares chunkings ([REPORT, A6](../REPORT.md#a6-chunking-strategy-headings-vs-fixed)).
- **retrieval** also reports `ctx tok`: the mean tokens of the top-k chunks, which is what the answer model reads and
  pays for.
- **lint** reports, one line each: missing fields, duplicate ids, quotes that match no chunk, archived or unreadable
  relevant chunks, `must` facts not in the relevant chunks or not in the reference, no_answer cases with facts, kinds
  with fewer than 2 cases.
- **Deterministic scores** (free): `facts` (every `must` group in the answer), `cited` (a relevant chunk among the
  cited ones), `abstain` (no_answer: the bot said it did not find it), `pass`; plus `false_abstain`, pass by kind,
  cost, latency p50/p95.
- **LLM judge** (`prompts/judge-v3/`): correctness against the reference (grades yes/no, paraphrases, other languages)
  and groundedness against the cited sources (catches an answer that cites the right chunk and still invents a rule).
- **Judge calibration** (`eval calibrate`, ~$0.003): the judge against answers a person labelled.
  - `evals/labels.json` holds 30 real answers of the last run: every case once, the three models in rotation, plus
    4 cases where the scores disagree.
  - The file shows the question, the reference and the answer. The judge's verdict is left out on purpose, so it
    cannot bias the labeller.
  - Set `"correct"` to `true` or `false` for each answer and add a `"note"` when unsure.
  - The command refuses to run while any answer is still `null`, before any paid call.
  - It reports agreement, false pass and false fail of the judge and of the deterministic `pass`, and the ids where
    the judge and the person disagree.
  - Regenerating the file from a new run overwrites any labels, so keep labelled files.
- **Gate**: every baseline number worse by more than 0.05 (`false_abstain` and leaks: higher), every baseline number not
  measured now, every case that passed and fails now (`regression: q16`) → exit 1. Checked on purpose: a tokenizer change
  that drops words under 6 letters took hybrid+rerank recall from 0.83 to 0.70 (on the corpus before anonymisation) and
  the gate failed with 11 regressions.

Every result file carries the `dataset_version` and the settings `fingerprint` (sha256 of the effective settings
without the key), so any number can be reproduced. Live tests of the judge: `HR_COMPASS_LIVE=1 python -m pytest
tests/evaluation/test_judge.py` (~$0.001).
