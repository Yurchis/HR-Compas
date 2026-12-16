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

## The final agent on the golden set

`hr-compass eval answers` measures the RAG chat. The agent of the service is measured by `evals/agentic/golden.py`: each
question is asked as the demo employee of the country whose document holds the answer.

```bash
python evals/agentic/golden.py                         # 26 questions × 3 runs, ~$0.03
python evals/agentic/golden.py --only q01,q07          # some questions, into a file of their own
python evals/agentic/golden.py --rescore <result>      # a stored run with the current expectations, no model calls
```

| Full run (2026-12-16) | Passed | File in `evals/agentic/results/` |
|---|---|---|
| **the latest** | **73 / 78 (94 %)** | `eval-golden-sv9-gpt-6-luna-x3-run2.json` |
| the one before | 75 / 78 (96 %) | `eval-golden-sv9-gpt-6-luna-x3.json` |

The latest run is the one to quote: four expectations of the check were fixed after reading the answers of the run before
([REPORT, part I](../REPORT.md#part-i-the-final-agent-on-the-golden-set)), while these answers were new to it.

**The 5 answers that did not pass:**

| Question | Answers | What happened | State |
|---|---|---|---|
| q23 "I joined three months ago. Can I already work from home?" | 3 | The HR record of the demo employee says four years. The agent points out the difference and answers by the record; the test expects the answer for three months | known, left as it is: it cannot pass without a demo employee who joined three months ago |
| q07, the overtime rate | 1 | The answer is right (1.5×) and adds that the profile "doesn't specify" whether the employee is entitled to it. The check takes these words for "not found in the documents" | known, left as it is. The same words also count in the "not found" share of the [alerts](operations.md#observability-trace-metrics-alerts) |
| q01, days at home | 1 | Two days, which is right, but in words the check does not know, and the text broke off in the middle of a sentence | the cause of the break is fixed, see below |

**Why an answer broke off.** The model's reasoning counts towards the output limit of a reply. At 800 tokens, 6 of 4,112
logged replies of gpt-6-luna were cut. The limit is now 2,000 (`REPLY_TOKENS` in `hr_compass/agentic/agent.py`, for the
API and the command line). The three questions asked again with it, 3 times each: no reply was cut, and two of them were
longer than 800 tokens (802 and 979); q01 passed 3 of 3, q07 2 of 3, q23 0 of 3
(`eval-golden-sv9-gpt-6-luna-q01+q07+q23-x3.json`). These repeats are not added to the 73.
