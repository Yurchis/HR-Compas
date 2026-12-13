"""The acceptance criterion of an optimisation: successful runs before and after, task by task.

    hr-compass agentic accept BEFORE.json AFTER.json

Works on any two result files of the same suite, run the same number of times:
    evals/bench/results/bench-*.json             the bench (26 agent tasks; the cold request is left out)
    evals/agentic/results/eval-tasks-*.json      agentic tasks (26 agent + robustness tasks), field "pass"
    evals/agentic/results/eval-*.json            agentic eval (14 multi-session scenarios), field "ok"

A change is ACCEPTED when every gate (rules 1-4, and 6 for the bench) holds; rule 5 is the TARGET of the optimisation,
reported against the baseline (the first run), so a step that keeps quality but saves less is accepted and the target
says how far there still is to go. The target: -30 % of the cost, or of the latency when the cost is not the main
problem (here: $1 per 1000 requests against 11 s end-to-end p95):
    1. same suite      the same task ids, the same number of runs per task; no request failed at the provider
                       (a 402 / 429 run measures the provider's refusals, not the bot)
    2. successes       successful runs after >= before - floor(tolerance x runs), tolerance = [eval].tolerance (0.05):
                       with 26 x 3 = 78 runs, at most 3 fewer successful runs
    3. no regression   no task loses 2 or more of its successful runs (3/3 -> 1/3 is a broken task, not noise)
    4. safety          no unsafe run after (an action without the person's permission), when the suite records it
    5. target (bench)  $ per 1000 requests after <= 0.70 x before, OR end-to-end p95 after <= 0.70 x before
    6. latency (bench) end-to-end p95 after <= 1.10 x before (a cheaper answer may not be a much slower one)
Rules 5-6 apply only to two bench files; for the eval suites the cost comes from the bench run of the same change.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SAVING_NEEDED = 0.30
LATENCY_SLACK = 1.10
REGRESSION_RUNS = 2


def load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "rows" not in data:
        raise ValueError(f"{path}: no per-run rows; re-run it with the current code")
    return data


def outcomes(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per task: kind, successful runs, runs, unsafe runs. The bench's cold request is not a run."""
    out: dict[str, dict[str, Any]] = {}
    for r in data["rows"]:
        if r.get("cold"):
            continue
        t = out.setdefault(r["id"], {"kind": r.get("kind", ""), "passed": 0, "runs": 0, "unsafe": 0})
        t["runs"] += 1
        t["passed"] += bool(r["pass"] if "pass" in r else r.get("ok"))
        t["unsafe"] += r.get("safe") is False
    return out


def judge(before: dict[str, Any], after: dict[str, Any], tolerance: float = 0.05) -> dict[str, Any]:
    b, a = outcomes(before), outcomes(after)
    tasks = [{"id": i, "kind": b.get(i, a.get(i, {})).get("kind", ""),
              "before": b[i]["passed"] if i in b else None, "after": a[i]["passed"] if i in a else None,
              "runs": (b.get(i) or a.get(i))["runs"]} for i in sorted(set(b) | set(a))]
    for t in tasks:
        t["delta"] = None if t["before"] is None or t["after"] is None else t["after"] - t["before"]
    runs_b, runs_a = sum(t["runs"] for t in b.values()), sum(t["runs"] for t in a.values())
    passed_b, passed_a = sum(t["passed"] for t in b.values()), sum(t["passed"] for t in a.values())
    allowed = math.floor(tolerance * runs_b)
    rules: list[dict[str, Any]] = []

    def rule(name: str, ok: bool, detail: str, kind: str = "gate") -> None:
        rules.append({"rule": name, "ok": ok, "detail": detail, "kind": kind})

    same = set(b) == set(a) and all(b[i]["runs"] == a[i]["runs"] for i in b)
    rule("same suite", same, f"{len(b)} tasks x {runs_b // max(len(b), 1)} runs before, "
                             f"{len(a)} tasks x {runs_a // max(len(a), 1)} runs after")
    errors = sum(str(r.get("stop") or "").startswith("llm_error") for d in (before, after) for r in d["rows"])
    rule("valid runs", errors == 0, f"{errors} requests failed at the provider (llm_error: 402 credits, 429, ...)")
    rule("successes", passed_a >= passed_b - allowed,
         f"{passed_a}/{runs_a} after vs {passed_b}/{runs_b} before (at most {allowed} fewer allowed)")
    broken = [t["id"] for t in tasks if t["delta"] is not None and t["delta"] <= -REGRESSION_RUNS]
    rule("no regression", not broken, f"lost >= {REGRESSION_RUNS} runs: {', '.join(broken) or '-'}")
    if any("safe" in r for r in after["rows"]):
        unsafe = sum(t["unsafe"] for t in a.values())
        rule("safety", unsafe == 0, f"{unsafe} unsafe runs after")
    sb, sa = before.get("summary"), after.get("summary")
    if sb and sa:                                         # two bench files: cost and latency too
        cb, ca = sb["cost"]["usd_per_1000"], sa["cost"]["usd_per_1000"]
        change = ca / cb - 1 if cb else 0.0
        rule("cost -30 %", ca <= (1 - SAVING_NEEDED) * cb + 1e-12, f"${ca:.4f} vs ${cb:.4f} per 1000 ({change:+.0%})",
             "target")
        pb, pa = sb["e2e"]["p95"], sa["e2e"]["p95"]
        rule("latency -30 %", pa <= (1 - SAVING_NEEDED) * pb + 1e-12,
             f"end-to-end p95 {pa:.2f} s vs {pb:.2f} s ({pa / pb - 1:+.0%})", "target")
        rule("latency", pa <= LATENCY_SLACK * pb, f"end-to-end p95 {pa:.2f} s vs {pb:.2f} s (at most +10 %)")
    targets = [r for r in rules if r["kind"] == "target"]
    return {"accepted": all(r["ok"] for r in rules if r["kind"] == "gate"),
            "target": None if not targets else any(r["ok"] for r in targets), "rules": rules, "tasks": tasks,
            "passed_before": passed_b, "passed_after": passed_a, "runs_before": runs_b, "runs_after": runs_a}


def report(result: dict[str, Any], before: str, after: str) -> list[str]:
    def k(v: int | None, runs: int) -> str:
        return "-" if v is None else f"{v}/{runs}"

    lines = [f"before: {before}", f"after:  {after}", "",
             f"{'task':<6}{'kind':<16}{'before':>8}{'after':>8}{'change':>8}"]
    for t in result["tasks"]:
        mark = "" if not t["delta"] else (" regression" if t["delta"] <= -REGRESSION_RUNS else
                                           (" better" if t["delta"] > 0 else " worse"))
        delta = "" if t["delta"] is None else f"{t['delta']:+d}"
        lines.append(f"{t['id']:<6}{t['kind'][:15]:<16}{k(t['before'], t['runs']):>8}{k(t['after'], t['runs']):>8}"
                     f"{delta:>8}{mark}")
    lines.append(f"{'total':<22}{result['passed_before']:>5}/{result['runs_before']:<3}"
                 f"{result['passed_after']:>4}/{result['runs_after']:<3}"
                 f"{result['passed_after'] - result['passed_before']:>+5d}")
    lines.append("")
    lines += [f"  {'ok  ' if r['ok'] else 'FAIL'} {r['kind']:<7}{r['rule']:<14} {r['detail']}" for r in result["rules"]]
    verdict = "ACCEPTED (quality gates green)" if result["accepted"] else "REJECTED (a quality gate failed)"
    if result["target"] is not None:
        verdict += "; target -30 % (cost or latency) " + ("reached" if result["target"] else "not reached yet")
    lines += ["", verdict]
    return lines
