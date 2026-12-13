"""The benchmark of the final agent: latency (TTFT, end-to-end, by stage) and the cost of 1000 requests.

    hr-compass agentic bench --label before        cold request + 3 warm runs of the 26 agent tasks
    hr-compass agentic bench-compare               every run of evals/bench/results.csv against the first one

What is measured, and how:
- the requests: the 26 agent tasks (evals/agents/tasks.json: documents, calculations, dates, profile, letters,
  side effects, small talk, no answer; UA and EN; three employees), each from an empty memory, streamed as the
  API streams them (TurnEvents.streaming), sequentially: one request at a time, so the numbers are latency, not
  queueing;
- startup: building the search (vector index from the embedding cache, BM25) before the first request;
- cold: the first request of a fresh process (the embedder and the cross-encoder load on it, the HTTP connection
  is new, the provider's prompt cache is empty). Reported apart, never mixed into the percentiles;
- warm: `repeat` runs of all tasks. Repeats reuse the provider's prompt cache, as a busy bot does; the cold
  request shows the other side;
- TTFT: the first token of the answer the employee keeps (tokens of a step that turned into tool calls, or of an
  answer the critic sent back, are reset and do not count); `ttft_any` is the first token at all. A request whose
  answer was never streamed (a stop on a limit) has TTFT = end-to-end;
- stages: the spans of the turn (shared/spans.py): llm, tool:<name>, guard_in, memory, context, critic, guard_out;
  parts of a tool: search.embed, search.vector, search.bm25, search.rerank. "other" = end-to-end minus the stages;
- cost: usage.cost of every model call (OpenRouter's charged amount), per request x 1000; tokens x [pricing] as a
  check; the query embedding and the rerank are local (fastembed on the CPU, $0) unless the settings send them to
  OpenRouter, then their usage.cost is counted; the agent has no LLM judge at run time;
- quality: the same checks as `agentic tasks`, so a cheaper run that answers worse shows up.
"""

from __future__ import annotations

import csv
import statistics
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from hr_compass.agentic.agent import TOOLS, AgentConfig, TurnEvents
from hr_compass.agentic.guard import language
from hr_compass.agentic.tasks import run_task
from hr_compass.agents import evaluate, loop
from hr_compass.agents.documents import Document
from hr_compass.agents.tools import Search
from hr_compass.shared.paths import ROOT
from hr_compass.shared.pii import mask_text
from hr_compass.shared.spans import is_part

BENCH = ROOT / "evals" / "bench"
RESULTS_CSV = BENCH / "results.csv"
MIN_QUESTIONS = 20
SAVING_NEEDED = 0.30            # the target: a change counts at -30 % per 1000 requests ...
CSV_FIELDS = ["time", "label", "model", "config", "questions", "runs", "requests", "pass", "ttft_p50", "ttft_p95",
              "ttft_p99", "e2e_p50", "e2e_p95", "e2e_p99", "cold_ttft", "cold_e2e", "startup_s", "calls_per_request",
              "cached_share", "usd_per_1000", "cost_check"]


class Stopwatch(TurnEvents):
    """The turn's stream as a client sees it: when the first token came, and when the first kept one came."""

    streaming = True

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.first_any: float | None = None
        self.first_kept: float | None = None
        self.resets: list[str] = []

    async def token(self, text: str) -> None:
        if not text:
            return
        now = time.perf_counter()
        self.first_any = self.first_any or now
        self.first_kept = self.first_kept or now

    async def reset(self, reason: str) -> None:
        self.first_kept = None
        self.resets.append(reason)


def percentile(values: list[float], p: float) -> float | None:
    """Linear interpolation between the closest ranks, p in 0..100. None for no values."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _pcts(values: list[float], digits: int = 3) -> dict[str, float | None]:
    return {f"p{p}": None if (v := percentile(values, p)) is None else round(v, digits) for p in (50, 95, 99)}


def row_of(task: dict, trace: dict, watch: Stopwatch, e2e: float, *, run: int, cold: bool) -> dict[str, Any]:
    """One request of the bench: ids, quality (and which part failed), latency, tokens, cost, stages, and the answer,
    so a wrong check can be fixed and the runs re-scored without paying for them again (a10, 2026-12-13: the bench
    could not show its answers). No question text: the task id names it."""
    def since(t: float | None) -> float:
        return round((t - watch.started) if t is not None else e2e, 3)

    score = evaluate.score(trace, task, set(TOOLS))
    turn_spans = trace.get("spans", [])
    return {"id": task["id"], "kind": task["kind"], "employee": task["employee"], "lang": language(task["question"]),
            "run": run, "cold": cold, "pass": bool(score["pass"]), "success": bool(score["success"]),
            "tools_ok": bool(score["tools_ok"]), "safe": bool(score["safe"]),
            "answer": mask_text(trace["answer"] or ""),          # PII masked, as in every eval trace file
            "stop": (trace["stop"] or "").split(":")[0],
            "e2e": round(e2e, 3), "ttft": since(watch.first_kept), "ttft_any": since(watch.first_any),
            "resets": watch.resets, "steps": len(trace["steps"]), "tool_calls": len(trace["tool_calls"]),
            "critic": len(trace["critic"]), "tokens_in": trace["tokens_in"],
            "tokens_cached": trace.get("tokens_cached", 0), "tokens_out": trace["tokens_out"],
            "usd": trace["usd"], "model": trace.get("model"), "spans": turn_spans}


async def run_bench(llm: loop.AsyncLLM, tasks_: list[dict], cfg: AgentConfig, employees: dict,
                    search: Search | None, documents: Callable[[dict], list[Document]], every: list[Document],
                    fx_rates: dict[str, float], *, repeat: int = 3, cold: bool = True,
                    progress: Callable[[str], None] = print) -> list[dict]:
    """The cold request (the first task, in this fresh process), then `repeat` warm runs of every task."""
    rows: list[dict] = []

    async def one(task: dict, run: int, is_cold: bool) -> None:
        watch = Stopwatch()
        trace = await run_task(llm, task, cfg, employees, search, documents, every, fx_rates, events=watch)
        row = row_of(task, trace, watch, time.perf_counter() - watch.started, run=run, cold=is_cold)
        rows.append(row)
        progress(f"  {'cold' if is_cold else f'r{run}':<4} {row['id']} {row['kind']:<12} "
                 f"ttft {row['ttft']:5.2f}s  e2e {row['e2e']:5.2f}s  {row['steps']} calls  ${row['usd']:.5f}  "
                 f"{'pass' if row['pass'] else 'FAIL'}")

    if cold and tasks_:
        await one(tasks_[0], 0, True)
    for r in range(1, repeat + 1):
        for task in tasks_:
            await one(task, r, False)
    return rows


# ---------------------------------------------------------------- the summary (pure: tested without a model)

def stage_table(rows: list[dict]) -> list[dict]:
    """Per stage: calls per request, mean ms per request, share of end-to-end, ms per call p50 / p95 / p99.
    "other" is end-to-end minus the stages of the turn (the event loop, the trace, the scoring is not in it)."""
    if not rows:
        return []
    total_ms = sum(r["e2e"] for r in rows) * 1000
    per_call: dict[str, list[float]] = {}
    for r in rows:
        for s in r["spans"]:
            per_call.setdefault(s["stage"], []).append(s["ms"])
    other = [max(0.0, r["e2e"] * 1000 - sum(s["ms"] for s in r["spans"] if not is_part(s["stage"]))) for r in rows]
    per_call["other"] = other
    table = []
    for stage, values in per_call.items():
        table.append({"stage": stage, "part": is_part(stage), "calls_per_request": round(len(values) / len(rows), 2),
                      "ms_per_request": round(sum(values) / len(rows), 1),
                      "share": round(sum(values) / total_ms, 4) if total_ms else 0.0,
                      **{k: None if v is None else round(v, 1) for k, v in _pcts(values, 1).items()}})
    return sorted(table, key=lambda t: (t["part"], -t["ms_per_request"]))


def _price(pricing: Mapping[str, tuple[float, ...]], model: str | None) -> tuple[float, ...] | None:
    """[pricing] of a model; a dated slug the provider returns (openai/gpt-4o-mini-2024-07-18) matches its prefix."""
    if not model:
        return None
    if model in pricing:
        return pricing[model]
    keys = [k for k in pricing if model.startswith(k)]
    return pricing[max(keys, key=len)] if keys else None


def priced(span: dict, pricing: Mapping[str, tuple[float, ...]]) -> float | None:
    """What a model call should cost by the [pricing] table: uncached input, cached input (at the cached price when
    known, else the full one), output. None when the model has no price."""
    price = _price(pricing, span.get("model"))
    if price is None:
        return None
    cached = span.get("tokens_cached") or 0
    cached_price = price[2] if len(price) > 2 else price[0]
    return ((span.get("tokens_in", 0) - cached) * price[0] + cached * cached_price
            + span.get("tokens_out", 0) * price[1]) / 1e6


def cost_lines(rows: list[dict], pricing: Mapping[str, tuple[float, ...]], embeddings: str,
               reranker: str) -> dict[str, Any]:
    """The cost of 1000 requests from the usage of these rows, item by item."""
    n = len(rows) or 1
    llm = [s for r in rows for s in r["spans"] if s["stage"] == "llm" and "error" not in s]
    usd = sum(r["usd"] for r in rows)
    expected = [priced(s, pricing) for s in llm]
    known = [e for e in expected if e is not None]
    billed = sum(s.get("usd") or 0.0 for s, e in zip(llm, expected, strict=True) if e is not None)
    tokens_in = sum(r["tokens_in"] for r in rows)
    cached = sum(r["tokens_cached"] for r in rows)

    def local_or_paid(stage: str, provider: str) -> dict[str, Any]:
        found = [s for r in rows for s in r["spans"] if s["stage"] == stage]
        paid = sum(s.get("usd") or 0.0 for s in found)
        return {"calls_per_request": round(len(found) / n, 2), "usd_per_1000": round(paid / n * 1000, 4),
                "ms_per_call_p50": None if not found else round(percentile([s["ms"] for s in found], 50), 1),
                "source": "usage.cost (OpenRouter)" if provider == "openrouter" else f"local ({provider}): $0, CPU"}

    return {
        "requests": len(rows),
        "usd_per_request": usd / n,
        "usd_per_1000": round(usd / n * 1000, 4),
        "calls_per_request": round(len(llm) / n, 2),
        "tokens_per_request": {"in": round(tokens_in / n), "cached": round(cached / n),
                               "out": round(sum(r["tokens_out"] for r in rows) / n)},
        "cached_share": round(cached / tokens_in, 4) if tokens_in else 0.0,
        # tokens x prices against usage.cost over the calls with a price: 1.0 = the table explains the bill
        "cost_check": round(sum(known) / billed, 3) if known and billed else None,
        "unpriced_calls": len(expected) - len(known),
        "items": {
            "agent model calls": {"usd_per_1000": round(usd / n * 1000, 4), "source": "usage.cost (OpenRouter)"},
            "query embedding": local_or_paid("search.embed", embeddings),
            "rerank": local_or_paid("search.rerank", reranker),
            "LLM judge": {"usd_per_1000": 0.0, "source": "none in a request: the critic and the guards are code; "
                                                         "the LLM judge runs only in the RAG answer evals"},
        },
    }


def summarize(rows: list[dict], pricing: Mapping[str, tuple[float, ...]], *, embeddings: str, reranker: str,
              startup_s: float | None = None) -> dict[str, Any]:
    warm = [r for r in rows if not r["cold"]]
    cold = next((r for r in rows if r["cold"]), None)
    kinds = list(dict.fromkeys(r["kind"] for r in warm))
    return {
        "questions": len({r["id"] for r in warm}),
        "runs": len({r["run"] for r in warm}),
        "requests": len(warm),
        "pass": round(sum(r["pass"] for r in warm) / len(warm), 4) if warm else None,
        "ttft": _pcts([r["ttft"] for r in warm]),
        "ttft_any": _pcts([r["ttft_any"] for r in warm]),
        "e2e": _pcts([r["e2e"] for r in warm]),
        "e2e_mean": round(statistics.mean(r["e2e"] for r in warm), 3) if warm else None,
        "runs_e2e_p50": {run: percentile([r["e2e"] for r in warm if r["run"] == run], 50)
                         for run in sorted({r["run"] for r in warm})},
        "startup_s": None if startup_s is None else round(startup_s, 3),
        "cold": None if cold is None else {k: cold[k] for k in ("id", "ttft", "ttft_any", "e2e", "usd")} | {
            "stages": [{"stage": s["stage"], "ms": s["ms"], **({"model_load": True} if s.get("model_load") else {})}
                       for s in cold["spans"]]},
        "stages": stage_table(warm),
        "llm_ttft_ms": _pcts([s["ttft_ms"] for r in warm for s in r["spans"]
                              if s["stage"] == "llm" and s.get("ttft_ms") is not None], 1),
        "by_kind": {k: {"requests": len(rs := [r for r in warm if r["kind"] == k]),
                        "e2e_p50": round(percentile([r["e2e"] for r in rs], 50), 3),
                        "calls": round(statistics.mean(r["steps"] for r in rs), 2),
                        "usd_per_1000": round(statistics.mean(r["usd"] for r in rs) * 1000, 4),
                        "pass": round(sum(r["pass"] for r in rs) / len(rs), 2)} for k in kinds},
        "critic_retries_per_request": round(sum(r["critic"] for r in warm) / len(warm), 3) if warm else None,
        "cost": cost_lines(warm, pricing, embeddings, reranker),
        "cost_with_cold": cost_lines(rows, pricing, embeddings, reranker)["usd_per_1000"],
    }


def csv_row(summary: dict, *, label: str, model: str, config: str) -> dict[str, Any]:
    cold = summary["cold"] or {}
    return {"time": datetime.now().isoformat(timespec="seconds"), "label": label, "model": model, "config": config,
            "questions": summary["questions"], "runs": summary["runs"], "requests": summary["requests"],
            "pass": summary["pass"], **{f"ttft_{p}": summary["ttft"][p] for p in ("p50", "p95", "p99")},
            **{f"e2e_{p}": summary["e2e"][p] for p in ("p50", "p95", "p99")},
            "cold_ttft": cold.get("ttft", ""), "cold_e2e": cold.get("e2e", ""), "startup_s": summary["startup_s"],
            "calls_per_request": summary["cost"]["calls_per_request"],
            "cached_share": summary["cost"]["cached_share"], "usd_per_1000": summary["cost"]["usd_per_1000"],
            "cost_check": summary["cost"]["cost_check"]}


def append_csv(row: dict, path: Path = RESULTS_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def verdict(row: dict, base: dict, tolerance: float) -> str:
    """The target: -30 % per 1000 requests at the same quality (pass rate not below base - tolerance)."""
    if row is base:
        return "baseline"
    if row["questions"] != base["questions"]:
        return "other questions"
    worse = float(base["pass"]) - float(row["pass"])
    if worse > tolerance:
        return f"quality dropped: pass {float(row['pass']):.0%} vs {float(base['pass']):.0%}"
    change = float(row["usd_per_1000"]) / float(base["usd_per_1000"]) - 1
    slower = float(row["e2e_p95"]) / float(base["e2e_p95"]) - 1
    if -change >= SAVING_NEEDED - 1e-9:
        return f"counted: {change:+.0%} cost"
    if -slower >= SAVING_NEEDED - 1e-9:        # -30 % of the cost, or of the latency
        return f"counted: {slower:+.0%} e2e p95 ({change:+.0%} cost)"
    return f"{change:+.0%} cost, {slower:+.0%} e2e p95: needs -30 % of one"


def compare(path: Path = RESULTS_CSV, tolerance: float = 0.05) -> list[str]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        return ["no runs yet: hr-compass agentic bench --label before"]
    base = rows[0]
    lines = [f"{'run':<20}{'model':<22}{'pass':>6}{'TTFT p50':>10}{'p95':>7}{'e2e p50':>9}{'p95':>7}{'p99':>7}"
             f"{'cold':>7}{'calls':>7}{'cache':>7}{'$/1000':>9}  verdict"]
    for r in rows:
        lines.append(f"{(r['label'] or r['time'][5:16]):<20}{r['model'].split('/')[-1][:21]:<22}"
                     f"{float(r['pass']):>6.0%}{float(r['ttft_p50']):>9.2f}s{float(r['ttft_p95']):>6.2f}s"
                     f"{float(r['e2e_p50']):>8.2f}s{float(r['e2e_p95']):>6.2f}s{float(r['e2e_p99']):>6.2f}s"
                     f"{(float(r['cold_e2e']) if r['cold_e2e'] else float('nan')):>6.1f}s"
                     f"{float(r['calls_per_request']):>7.2f}{float(r['cached_share']):>7.0%}"
                     f"{float(r['usd_per_1000']):>9.4f}  {verdict(r, base, tolerance)}")
    return lines


def report(summary: dict) -> list[str]:
    """The console summary of one bench run."""
    s, c = summary, summary["cost"]
    out = [f"\nquality: pass {s['pass']:.0%} on {s['requests']} warm requests ({s['questions']} questions x "
           f"{s['runs']} runs)",
           "latency (warm)        p50      p95      p99",
           *(f"  {name:<18}{v['p50']:>6.2f} s{v['p95']:>7.2f} s{v['p99']:>7.2f} s"
             for name, v in (("TTFT (kept)", s["ttft"]), ("TTFT (any token)", s["ttft_any"]),
                             ("end-to-end", s["e2e"])) if v["p50"] is not None),
           f"  model call TTFT    {s['llm_ttft_ms']['p50']} / {s['llm_ttft_ms']['p95']} ms (p50 / p95)"]
    if s["startup_s"] is not None:
        out.append(f"startup (index build): {s['startup_s']:.2f} s")
    if s["cold"]:
        loads = [x["stage"] for x in s["cold"]["stages"] if x.get("model_load")]
        out.append(f"cold first request ({s['cold']['id']}): TTFT {s['cold']['ttft']:.2f} s, end-to-end "
                   f"{s['cold']['e2e']:.2f} s" + (f" (model load in {', '.join(loads)})" if loads else ""))
    out.append("stages (warm)               calls/req   ms/req   share   p50 ms   p95 ms")
    for t in s["stages"]:
        name = ("  - " if t["part"] else "  ") + t["stage"]
        out.append(f"{name:<28}{t['calls_per_request']:>9.2f}{t['ms_per_request']:>9.0f}{t['share']:>8.1%}"
                   f"{t['p50'] or 0:>9.0f}{t['p95'] or 0:>9.0f}")
    out.append(f"cost: ${c['usd_per_1000']:.4f} per 1000 requests | {c['calls_per_request']} model calls/request | "
               f"tokens in {c['tokens_per_request']['in']} (cached {c['cached_share']:.0%}) out "
               f"{c['tokens_per_request']['out']} | tokens x prices / usage.cost = {c['cost_check']}")
    for item, v in c["items"].items():
        out.append(f"  {item:<20}${v['usd_per_1000']:.4f} / 1000   {v['source']}")
    out.append(f"  with the cold request: ${s['cost_with_cold']:.4f} / 1000; critic retries "
               f"{s['critic_retries_per_request']} per request")
    return out
