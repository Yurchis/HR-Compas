"""The final agent on the golden set (evals/testset.json, 26 questions): how many answers are right, with a source.

    python evals/agentic/golden.py [--repeat 3] [--system v9]       calls the model, ~$0.01 a run
    python evals/agentic/golden.py --cases evals/agentic/bare_terms.json      another set in the same format
    python evals/agentic/golden.py --only q01,q07                             some questions, into a file of their own
    python evals/agentic/golden.py --rescore evals/agentic/results/eval-golden-<tag>.json     a stored run scored again
                                                                   with the current expectations, no model calls

Who asks: the demo employee of the country whose document holds the answer (company-wide documents and the no-answer
questions: UA-001), with the access groups of the case. The scores are those of the RAG answer evals
(evaluation/domain/scores.py): the expected facts are in the answer AND a relevant chunk is cited; for a no-answer
question, the agent says the documents do not have it. The agent knows the employee, so a case may expect the answer for
that person instead of every tier (`must_for`). The checks are substrings: read the failed answers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from dotenv import load_dotenv

from hr_compass.agentic.agent import AgentConfig
from hr_compass.agentic.tasks import RESULTS, run_task
from hr_compass.agents import loop, tools
from hr_compass.agents.documents import all_documents
from hr_compass.agents.evaluate import EVAL_TODAY
from hr_compass.cli.agentic_command import _config, _documents, _llm
from hr_compass.cli.container import Container
from hr_compass.evaluation.domain.scores import score
from hr_compass.evaluation.domain.testset import for_employee, resolve_cases
from hr_compass.evaluation.infrastructure.files import load_testset
from hr_compass.shared.paths import ROOT
from hr_compass.shared.pii import mask_text
from hr_compass.shared.settings import Settings

BY_COUNTRY = {"UA": "UA-001", "USA": "US-001", "Costa Rica": "CR-001"}


def asker(case: dict, chunks: dict) -> str:
    countries = [chunks[c].country for c in case.get("relevant", []) if chunks[c].country]
    return BY_COUNTRY[countries[0]] if countries else "UA-001"


def scored(answer: str, stop: str, case: dict, employee: str, chunks: dict) -> dict:
    found = stop == "answer" and not any(m in loop.norm(answer) for m in loop.NOT_FOUND)
    cited = [i for i in chunks if re.search(re.escape(i) + r"(?!\d)", answer)]
    return score({"found": found, "answer": answer, "cited": cited}, for_employee(case, employee))


def rescore(path: Path, cases_path: Path) -> None:
    c = Container(Settings.load(None))
    cases = {case["id"]: case for case in resolve_cases(load_testset(cases_path), c.chunks_by_id)}
    run = json.loads(path.read_text(encoding="utf-8"))
    before = run["passed"]
    for row in run["rows"]:
        was = row["pass"]
        row.update(scored(row["answer"], row["stop"], cases[row["id"]], row["employee"], c.chunks_by_id))
        if row["pass"] != was:
            print(row["run"], row["id"], f"{was} -> {row['pass']}")
    run["passed"] = sum(bool(r["pass"]) for r in run["rows"])
    run["pass"] = run["passed"] / run["total"]
    path.write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"pass {before} -> {run['passed']} of {run['total']} = {run['pass']:.3f} | {path.name}")


async def main(repeat: int, system: str, cases_path: Path, only: list[str]) -> None:
    load_dotenv(ROOT / ".env")
    c = Container(Settings.load(None))
    args = argparse.Namespace(model=None, system=system, tools=AgentConfig().tools)
    cfg, employees, chunks = _config(c, args), tools.load_employees(), c.chunks_by_id
    cases = [case for case in resolve_cases(load_testset(cases_path), chunks) if not only or case["id"] in only]
    if unknown := set(only) - {case["id"] for case in cases}:
        raise SystemExit(f"no such questions: {sorted(unknown)}")
    documents, every, fx = _documents(c), all_documents(c.chunks), tools.load_fx_rates()
    rows = []
    async with _llm(c, args) as llm:
        for run in range(1, repeat + 1):
            for case in cases:
                who = asker(case, chunks)
                person = {who: {**employees[who], "groups": case["groups"]}}
                trace = await run_task(llm, {"employee": who, "question": case["question"]}, cfg, person, c.search,
                                       documents, every, fx)
                answer = trace["answer"] or ""
                s = scored(answer, trace["stop"], case, who, chunks)
                rows.append({"run": run, "id": case["id"], "kind": case["kind"], "employee": who, **s,
                             "stop": trace["stop"], "seconds": trace["seconds"], "usd": trace["usd"],
                             "answer": mask_text(answer)})
                print(run, case["id"], case["kind"], who, "pass" if s["pass"] else f"FAIL {s}", flush=True)
        model = llm.model
    name = "golden" if cases_path.stem == "testset" else cases_path.stem.replace("_", "-")
    passed = sum(bool(r["pass"]) for r in rows)
    out = {"today": EVAL_TODAY.isoformat(), "model": model, "config": cfg.tag(), "questions": len(cases),
           "runs": repeat, "passed": passed, "total": len(rows), "pass": passed / len(rows),
           "usd": sum(r["usd"] for r in rows), "rows": rows}
    some = f"-{'+'.join(only)}" if only else ""
    path = RESULTS / f"eval-{name}-{cfg.tag()}-{model.split('/')[-1]}{some}-x{repeat}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"pass {passed}/{len(rows)} = {out['pass']:.3f} | ${out['usd']:.4f} | {path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--system", default=AgentConfig().system, help="prompts/agentic/<version>")
    ap.add_argument("--cases", type=Path, default=ROOT / "evals" / "testset.json")
    ap.add_argument("--only", default="", help="question ids, comma-separated")
    ap.add_argument("--rescore", type=Path, help="a stored result: score its answers again, no model calls")
    a = ap.parse_args()
    if a.rescore:
        rescore(a.rescore, a.cases)
    else:
        asyncio.run(main(a.repeat, a.system, a.cases, [i for i in a.only.split(",") if i]))
