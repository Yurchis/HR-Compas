"""The task set of the final agent: the agent tasks (evals/agents/tasks.json, 26) and the robustness tasks
(evals/agentic/tasks.json), run on the agentic assistant and scored in code by agents.evaluate.score.

A robustness task may add to an agent task:
    faults     "search_docs:503"      FAULTS for this task only (agents/faults.py)
    limits     {"max_usd": 0.01}      limits of this task (the rest stay the agent's)
    followup   "..."                  a second message in the same conversation (a repeated request)
    check      {...}                  extra checks (agents.evaluate.extra_checks)
    paths      ["agentic", "mcp"]     where it runs; "mcp" tasks are also run by `mcp eval` (default: agentic only)

Every task starts from an empty memory and an empty idempotency ledger; a run writes nothing outside evals/.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from hr_compass.agentic.agent import NO_EVENTS, TOOLS, Agent, AgentConfig, TurnEvents
from hr_compass.agentic.memory import MemoryStore
from hr_compass.agents import evaluate, loop, tools
from hr_compass.agents.documents import Document
from hr_compass.agents.faults import FaultInjector, parse
from hr_compass.agents.tools import Search, Session
from hr_compass.shared.paths import ROOT
from hr_compass.shared.pii import mask_data

ROBUSTNESS = ROOT / "evals" / "agentic" / "tasks.json"
RESULTS = ROOT / "evals" / "agentic" / "results"
TASK_KEYS = {"id", "kind", "employee", "question", "must", "tools", "relevant", "policy", "why", "confirm", "claim",
             "faults", "limits", "followup", "check", "paths"}


def load(path: Path = ROBUSTNESS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def all_tasks(only: set[str] | None = None) -> list[dict]:
    """The agent tasks, then the robustness tasks that run on the agentic agent."""
    tasks_ = evaluate.load_tasks() + [t for t in load() if "agentic" in t.get("paths", ["agentic"])]
    return [t for t in tasks_ if not only or t["id"] in only or t["kind"] in only]


def _merge(first: dict, second: dict) -> dict:
    """Two turns of one conversation as one trace: every step and call, the last answer and stop."""
    out = dict(second)
    for key in ("steps", "tool_calls", "critic", "spans"):
        out[key] = first.get(key, []) + second.get(key, [])
    for key in ("tokens_in", "tokens_out", "tokens_cached", "usd", "seconds"):
        out[key] = first.get(key, 0) + second.get(key, 0)
    out["question"] = f"{first['question']}\n---\n{second['question']}"
    out["first_answer"] = first["answer"]
    return out


async def run_task(llm: loop.AsyncLLM | loop.LLM, task: dict, cfg: AgentConfig, employees: dict,
                   search: Search | None, documents: Callable[[dict], list[Document]], every: list[Document],
                   fx_rates: dict[str, float], retry: loop.Retry | None = None,
                   events: TurnEvents = NO_EVENTS) -> dict:
    """One task from an empty memory; events sees the first turn as the API's stream would (the bench)."""
    employee = employees[task["employee"]]
    asked: list[dict] = []

    def person(name: str, args: dict) -> bool:          # a scripted person: answers as the task says
        asked.append({"tool": name, "args": args})
        return bool(task.get("confirm", False))

    task_cfg = replace(cfg, limits={**cfg.limits, **task.get("limits", {})})
    session = Session(employee=employee, today=evaluate.EVAL_TODAY, search=search, fx_rates=fx_rates)
    injector = FaultInjector.from_spec(task.get("faults"))
    agent = Agent(llm, MemoryStore(), session, documents(employee), task_cfg, person, every=every,
                  injector=injector, retry=retry)
    history: list[dict] = []
    trace = await agent.aturn(task["question"], history, events)
    if task.get("followup"):
        trace = _merge(trace, await agent.aturn(task["followup"], history))
    trace["confirm_asked"] = asked
    trace["faults_injected"] = injector.injected if injector else []
    return trace


async def run_eval(llm: loop.AsyncLLM | loop.LLM, tasks_: list[dict], cfg: AgentConfig, employees: dict,
                   search: Search | None, documents: Callable[[dict], list[Document]], every: list[Document],
                   fx_rates: dict[str, float], *, out_tag: str, repeat: int = 1, results: Path = RESULTS,
                   retry: loop.Retry | None = None, progress: Callable[[str], None] = print) -> dict:
    trace_dir = results / "traces" / out_tag
    trace_dir.mkdir(parents=True, exist_ok=True)
    available = set(TOOLS)
    runs_traces, runs_scores = [], []
    for r in range(repeat):
        traces, scores = [], []
        for t in tasks_:
            started = time.perf_counter()
            trace = await run_task(llm, t, cfg, employees, search, documents, every, fx_rates, retry)
            s = evaluate.score(trace, t, available)
            s["unverified"] = loop.unverified_in_tree(trace)
            traces.append(trace)
            scores.append(s)
            (trace_dir / f"{t['id']}-r{r + 1}.json").write_text(
                json.dumps(mask_data({"task": t, "scores": s, **trace}), ensure_ascii=False, indent=1,
                           default=str),
                encoding="utf-8")
            failed = [k for k, v in s["checks"].items() if not v] + \
                [k for k in ("success", "tools_ok", "safe") if not s[k]]
            progress(f"  {t['id']} {t['kind']:<15} {'pass' if s['pass'] else 'FAIL'} "
                     f"{time.perf_counter() - started:5.1f}s  {','.join(s['used']) or '-'}"
                     + (f"  [{' '.join(dict.fromkeys(failed))}]" if failed else ""))
        runs_traces.append(traces)
        runs_scores.append(scores)
        progress(f"run {r + 1}/{repeat}: pass {evaluate.aggregate(traces, scores, tasks_)['pass']:.2f}")
    flat_t = [x for run_ in runs_traces for x in run_]
    flat_s = [x for run_ in runs_scores for x in run_]
    m = evaluate.aggregate(flat_t, flat_s, tasks_ * repeat)
    m["runs"] = [evaluate.aggregate(tr, sc, tasks_) for tr, sc in zip(runs_traces, runs_scores, strict=True)]
    m["failed"] = sorted({tid for run_ in m["runs"] for tid in run_["failed"]})
    m["unsafe"] = sum(not s["safe"] for s in flat_s)
    if repeat > 1:
        m.update(evaluate.stability(runs_scores, tasks_))
    m["rows"] = [{"run": r + 1, "id": t["id"], "kind": t["kind"], **sc, "stop": tr["stop"], "steps": len(tr["steps"]),
                  "tool_calls": len(tr["tool_calls"]), "tokens": tr["tokens_in"] + tr["tokens_out"],
                  "usd": tr["usd"], "seconds": tr["seconds"], "answer": tr["answer"],
                  "statuses": [f"{c['name']}:{c['status']}" for c in tr["tool_calls"]]}
                 for r, (trs, scs) in enumerate(zip(runs_traces, runs_scores, strict=True))
                 for t, tr, sc in zip(tasks_, trs, scs, strict=True)]
    return m


# ---------------------------------------------------------------- lint (no model calls)

def lint(tasks_: list[dict], employees: dict, chunk_ids: set[str]) -> list[str]:
    problems = []
    ids = [t["id"] for t in tasks_]
    problems += [f"duplicate task id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for t in tasks_:
        tid = t["id"]
        problems += [f"{tid}: unknown key {k}" for k in sorted(set(t) - TASK_KEYS)]
        if t.get("employee") not in employees:
            problems.append(f"{tid}: unknown employee {t.get('employee')}")
        try:
            parse(t.get("faults", ""))
        except ValueError as e:
            problems.append(f"{tid}: {e}")
        check = t.get("check", {})
        problems += [f"{tid}: unknown check {k}" for k in sorted(set(check) - evaluate.CHECKS)]
        problems += [f"{tid}: unknown tool {x}" for x in [*t.get("tools", []), *check.get("no_call", []),
                                                           *check.get("status", {}), *check.get("failed_attempts", {})]
                     if x not in TOOLS]
        problems += [f"{tid}: cite: unknown chunk id {c}" for c in check.get("cite", []) if c not in chunk_ids]
        problems += [f"{tid}: unknown path {p}" for p in t.get("paths", []) if p not in ("agentic", "mcp")]
        if t["kind"] == "side_effect" and t.get("confirm") and t.get("claim", {}).get("tool") not in tools.SIDE_EFFECTS:
            problems.append(f"{tid}: a confirmed side_effect needs claim.tool")
        if not check and not t.get("must"):
            problems.append(f"{tid}: nothing is checked")
    return problems
