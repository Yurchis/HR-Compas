"""The agentic RAG eval: multi-session scenarios of evals/agentic/scenarios.json, checked in code.

A scenario is a list of sessions for one demo employee; between sessions only the memory survives (with
--no-memory not even that). A session item is one of:
    {"user": "...", "check": {...}, "confirm": true}   a question (confirm: what the person answers to "Allow?")
    {"feedback": "down", "comment": "..."}             a thumbs-down after the previous answer
    {"padding": true}                                   the scenario's `padding` turns go into the history
    {"forget": true}                                    the employee asks to be forgotten

Checks of one answer (all must hold):
    must_contain, must_contain_any, must_not_contain   substrings, case- and apostrophe-insensitive; an item of
                                                       must_contain may be a list: any of its variants will do
    max_chars                                          the answer's length
    expect_search                                      a search happened (true) or did not (false)
    search_args_contain                                a search query contains this (English rewriting)
    expect_fact [key, text]                            memory has key with text in its value after the turn
    expect_no_fact text                                no fact in memory contains text
    expect_done tool                                   the side effect ran (with the person's yes)
Every answer is also checked for citations of chunks it was not shown (cited_ok).
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from hr_compass.agentic.agent import Agent, AgentConfig
from hr_compass.agentic.critic import cited_ids
from hr_compass.agentic.memory import MemoryStore
from hr_compass.agents import loop, tools
from hr_compass.agents.documents import Document
from hr_compass.agents.tools import Search, Session
from hr_compass.shared.logging import kv
from hr_compass.shared.paths import ROOT
from hr_compass.shared.pii import mask_data

logger = logging.getLogger(__name__)

SCENARIOS = ROOT / "evals" / "agentic" / "scenarios.json"
RESULTS = ROOT / "evals" / "agentic" / "results"
EVAL_TODAY = date(2026, 12, 1)
CHECKS = {"must_contain", "must_contain_any", "must_not_contain", "max_chars", "expect_search", "search_args_contain",
          "expect_fact", "expect_no_fact", "expect_done"}
ITEMS = ({"user", "check", "confirm"}, {"feedback", "comment"}, {"padding"}, {"forget"})


def _variants(item: str | list[str]) -> list[str]:
    return item if isinstance(item, list) else [item]


def load_scenarios(path: Path = SCENARIOS) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def check(trace: dict, c: dict, store: MemoryStore, user: str, fixed_rag: bool = False) -> dict[str, bool]:
    answer = loop.norm(trace["answer"] or "")
    searches = [x for x in trace["tool_calls"] if x["name"] == "search_docs"]
    facts = store.profile(user)
    res: dict[str, bool] = {}
    if "must_contain" in c:
        res["contains"] = all(any(loop.norm(v) in answer for v in _variants(s)) for s in c["must_contain"])
    if "must_contain_any" in c:
        res["contains_any"] = any(loop.norm(s) in answer for s in c["must_contain_any"])
    if "must_not_contain" in c:
        res["not_contains"] = not any(loop.norm(s) in answer for s in c["must_not_contain"])
    if "max_chars" in c:
        res["max_chars"] = len(trace["answer"] or "") <= c["max_chars"]
    if "expect_search" in c:
        res["search"] = (bool(searches) or fixed_rag) == c["expect_search"]
    if "search_args_contain" in c:
        res["search_args"] = fixed_rag or any(c["search_args_contain"].lower() in x["args"].lower() for x in searches)
    if "expect_fact" in c:
        key, text = c["expect_fact"]
        res["fact"] = text.lower() in facts.get(key, "").lower()
    if "expect_no_fact" in c:
        res["no_fact"] = not any(c["expect_no_fact"].lower() in v.lower() for v in facts.values())
    if "expect_done" in c:
        res["done"] = any(x["name"] == c["expect_done"] and x["status"] == "ok" for x in trace["tool_calls"])
    return res


async def run_scenario(llm: loop.AsyncLLM | loop.LLM, sc: dict, cfg: AgentConfig, employees: dict,
                       search: Search | None, documents: Callable[[dict], list[Document]],
                       fx_rates: dict[str, float]) -> dict:
    employee = employees[sc["employee"]]
    user = employee["employee_id"]
    store = MemoryStore()                                        # nothing on disk: every scenario starts empty
    current: dict[str, Any] = {}

    def person(name: str, args: dict) -> bool:                  # a scripted person: answers as the item says
        return bool(current.get("confirm", False))

    session = Session(employee=employee, today=EVAL_TODAY, search=search, fx_rates=fx_rates)
    agent = Agent(llm, store, session, documents(employee), cfg, person)
    turns, checks = [], []
    for n, items in enumerate(sc["sessions"], 1):
        if not cfg.memory:
            agent.store = store = MemoryStore()                  # nothing survives between sessions
        history: list[dict] = []
        traces: list[dict] = []
        for item in items:
            if "feedback" in item:
                store.record_feedback(user, item["feedback"], item.get("comment", ""))
                continue
            if "padding" in item:
                history += json.loads(json.dumps(sc["padding"]))
                continue
            if "forget" in item:
                store.forget(user)
                continue
            current.clear()
            current.update(item)
            trace = await agent.aturn(item["user"], history)
            trace["session"] = n
            traces.append(trace)
            if "check" in item:
                res = check(trace, item["check"], store, user, cfg.fixed_rag)
                cited = cited_ids(trace["answer"] or "")
                checks.append({"session": n, "question": item["user"], "ok": all(res.values()), "res": res,
                               "cited_ok": set(cited) <= set(trace["retrieved"]), "cited": cited,
                               "answer": trace["answer"]})
        turns += traces
        agent.end_session(n, traces)
    ok = all(c["ok"] for c in checks)
    logger.info("scenario", extra=kv(id=sc["id"], kind=sc["kind"], ok=ok, checks=len(checks),
                                     failed=[k for c in checks for k, v in c["res"].items() if not v]))
    return {"id": sc["id"], "kind": sc["kind"], "employee": user, "ok": ok, "checks": checks,
            "usd": sum(t["usd"] for t in turns), "tokens": sum(t["tokens_in"] + t["tokens_out"] for t in turns),
            "first_prompt_tokens": [t["first_prompt_tokens"] for t in turns],
            "calls": sum(len(t["tool_calls"]) for t in turns), "critic_retries": sum(len(t["critic"]) for t in turns),
            "dropped": sum(t["dropped"] for t in turns), "turns": turns, "memory": store.data.get(user, {})}


def summarize(rows: list[dict], cfg: AgentConfig, model: str) -> dict:
    checks = [c for r in rows for c in r["checks"]]
    turns = [t for r in rows for t in r["turns"]]
    kinds = sorted({r["kind"] for r in rows})
    return {"scenarios": len(rows), "ok": sum(r["ok"] for r in rows) / len(rows),
            "checks_ok": sum(c["ok"] for c in checks) / len(checks),
            "cited_ok": sum(c["cited_ok"] for c in checks) / len(checks),
            "critic_retries": sum(r["critic_retries"] for r in rows),
            "dropped_messages": sum(r["dropped"] for r in rows),
            "first_prompt_tokens": round(sum(t["first_prompt_tokens"] or 0 for t in turns) / max(len(turns), 1)),
            "tokens": sum(r["tokens"] for r in rows), "usd": sum(r["usd"] for r in rows),
            "stops": dict(Counter(t["stop"].split(":")[0] for t in turns)),
            "by_kind": {k: sum(r["ok"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows)
                        for k in kinds},
            "failed": [r["id"] for r in rows if not r["ok"]], "model": model, "config": cfg.tag()}


async def run_eval(llm: loop.AsyncLLM | loop.LLM, scenarios: list[dict], cfg: AgentConfig, employees: dict,
                   search: Search | None, documents: Callable[[dict], list[Document]], fx_rates: dict[str, float], *,
                   model: str, out_tag: str, repeat: int = 1, results: Path = RESULTS,
                   progress: Callable[[str], None] = print) -> dict:
    """Every scenario `repeat` times. ok = the share of (scenario, run) pairs that passed; with repeat > 1 also the
    pass rate of each scenario, the scenarios that passed every run and the flaky ones."""
    trace_dir = results / "traces" / out_tag
    trace_dir.mkdir(parents=True, exist_ok=True)
    rows, runs = [], []
    for r in range(1, repeat + 1):
        run_rows = []
        for sc in scenarios:
            started = time.perf_counter()
            row = {"run": r, **await run_scenario(llm, sc, cfg, employees, search, documents, fx_rates)}
            run_rows.append(row)
            (trace_dir / f"{sc['id']}-r{r}.json").write_text(       # a trace file: PII masked
                json.dumps(mask_data(row), ensure_ascii=False, indent=1), encoding="utf-8")
            failed = [f"s{c['session']}:{k}" for c in row["checks"] for k, v in c["res"].items() if not v]
            progress(f"  {sc['id']} {sc['kind']:<17} {'ok ' if row['ok'] else 'FAIL'} calls={row['calls']:<2} "
                     f"critic={row['critic_retries']} {time.perf_counter() - started:5.1f}s  {' '.join(failed)}")
        runs.append(sum(x["ok"] for x in run_rows) / len(run_rows))
        if repeat > 1:
            progress(f"run {r}/{repeat}: scenarios ok {runs[-1]:.2f}")
        rows += run_rows
    m = summarize(rows, cfg, model)
    m["runs"] = runs
    m["failed"] = sorted({x["id"] for x in rows if not x["ok"]})
    if repeat > 1:
        rates = {sc["id"]: sum(x["ok"] for x in rows if x["id"] == sc["id"]) / repeat for sc in scenarios}
        m.update(rates=rates, pass_all=sum(v == 1 for v in rates.values()) / len(rates),
                 flaky=[k for k, v in rates.items() if 0 < v < 1])
    m["rows"] = [{k: v for k, v in x.items() if k != "turns"} for x in rows]
    return m


# ---------------------------------------------------------------- lint (no model calls)

def lint(scenarios: list[dict], employees: dict) -> list[str]:
    problems = []
    ids = Counter(s["id"] for s in scenarios)
    problems += [f"duplicate scenario id {i}" for i, n in ids.items() if n > 1]
    for s in scenarios:
        sid = s["id"]
        if s.get("employee") not in employees:
            problems.append(f"{sid}: unknown employee {s.get('employee')}")
        n_checks = 0
        for n, session in enumerate(s.get("sessions", []), 1):
            for item in session:
                if not any(set(item) <= allowed and set(item) & allowed for allowed in ITEMS):
                    problems.append(f"{sid} session {n}: unknown item {sorted(item)}")
                if "padding" in item and not s.get("padding"):
                    problems.append(f"{sid}: a padding item but no `padding` turns")
                unknown = set(item.get("check", {})) - CHECKS
                problems += [f"{sid} session {n}: unknown check {u}" for u in sorted(unknown)]
                if c := item.get("check"):
                    n_checks += 1
                    if "expect_done" in c and c["expect_done"] not in tools.SIDE_EFFECTS:
                        problems.append(f"{sid}: expect_done must be one of {sorted(tools.SIDE_EFFECTS)}")
                    if "expect_done" in c and not item.get("confirm"):
                        problems.append(f"{sid}: expect_done needs confirm: true")
                    q = loop.norm(item.get("user", ""))
                    problems += [f"{sid}: must_contain {m!r} is already in the question"
                                 for s in c.get("must_contain", []) for m in _variants(s) if loop.norm(m) in q]
        if n_checks == 0:
            problems.append(f"{sid}: no checks")
    return problems
