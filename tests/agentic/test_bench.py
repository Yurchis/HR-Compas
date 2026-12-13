"""The benchmark without a model: the turn's spans, TTFT of the kept answer, percentiles, the stage table, the cost
of 1000 requests (cached input at its price, local search at $0), the -30 % verdict, and a whole run on a fake
model."""

from __future__ import annotations

import asyncio

import pytest

from hr_compass.agentic import bench
from hr_compass.agentic.agent import AgentConfig
from hr_compass.agents import evaluate as agent_tasks
from hr_compass.agents.loop import Reply
from tests.agentic.test_agent import make_agent
from tests.agents.scripted import CONTRACTOR, EMPLOYEE_UA, RATES, ScriptedLLM, answer, call, calls

PRICING = {"openai/gpt-4o-mini": (0.15, 0.60, 0.075), "x/no-cache": (1.0, 2.0)}


def test_a_turn_records_its_stages():
    llm = ScriptedLLM([calls(call("search_docs", {"query": "paid vacation days per year"})),
                       answer("24 календарні дні [UA/vacation.pdf#0].")])

    trace = make_agent(llm).turn("Скільки днів відпустки?", [])

    stages = [s["stage"] for s in trace["spans"]]
    assert stages == ["guard_in", "memory", "context", "llm", "tool:search_docs", "llm", "critic", "guard_out"]
    first = trace["spans"][3]
    assert (first["step"], first["tokens_in"], first["tool_calls"], first["usd"]) == (1, 100, 1, 0.001)
    assert trace["spans"][4]["status"] == "ok" and all(s["ms"] >= 0 for s in trace["spans"])
    assert trace["tokens_cached"] == 0


def test_cached_tokens_of_the_model_reach_the_trace():
    llm = ScriptedLLM([Reply("Привіт! Чим допомогти?", [], 3000, 10, 0.0003, "m", 2048)])

    trace = make_agent(llm).turn("Привіт!", [])

    assert trace["tokens_cached"] == 2048 and trace["steps"][0]["tokens_cached"] == 2048
    assert [s["tokens_cached"] for s in trace["spans"] if s["stage"] == "llm"] == [2048]


def test_ttft_is_the_first_token_of_the_answer_that_was_kept():
    async def stream() -> bench.Stopwatch:
        w = bench.Stopwatch()
        await w.token("Let me check")          # a step that turned into tool calls
        first = w.first_any
        await w.reset("tool_calls")
        await w.token("")                       # an empty piece is not a token
        assert w.first_kept is None and w.first_any == first
        await w.token("24 дні")
        return w

    w = asyncio.run(stream())
    assert w.first_kept is not None and w.first_kept >= w.first_any and w.resets == ["tool_calls"]


def test_percentile_interpolates_between_ranks():
    values = [float(x) for x in range(1, 21)]           # 1..20
    assert bench.percentile(values, 50) == pytest.approx(10.5)
    assert bench.percentile(values, 99) == pytest.approx(19.81)
    assert bench.percentile([3.0], 95) == 3.0 and bench.percentile([], 50) is None


def row(e2e: float, spans: list[dict], *, cold: bool = False, run: int = 1, usd: float = 0.001, ok: bool = True,
        kind: str = "docs_only", tokens=(3000, 2048, 50)) -> dict:
    return {"id": f"a{run}{len(spans)}", "kind": kind, "run": run, "cold": cold, "pass": ok, "e2e": e2e, "ttft": e2e,
            "ttft_any": e2e, "steps": sum(s["stage"] == "llm" for s in spans), "critic": 0, "usd": usd,
            "tokens_in": tokens[0], "tokens_cached": tokens[1], "tokens_out": tokens[2], "spans": spans}


def llm_span(ms: float, tin: int = 3000, cached: int = 2048, out: int = 50, usd: float | None = None,
             model: str = "openai/gpt-4o-mini") -> dict:
    expected = ((tin - cached) * 0.15 + cached * 0.075 + out * 0.60) / 1e6
    return {"stage": "llm", "ms": ms, "model": model, "tokens_in": tin, "tokens_cached": cached, "tokens_out": out,
            "usd": expected if usd is None else usd, "ttft_ms": ms / 2}


def test_the_stage_table_splits_the_time_and_keeps_the_rest_as_other():
    spans = [llm_span(600), {"stage": "tool:search_docs", "ms": 300}, {"stage": "search.rerank", "ms": 200},
             {"stage": "search.embed", "ms": 50}]
    table = {t["stage"]: t for t in bench.stage_table([row(1.0, spans), row(1.0, spans, run=2)])}

    assert table["llm"]["share"] == pytest.approx(0.6) and table["tool:search_docs"]["share"] == pytest.approx(0.3)
    assert table["other"]["ms_per_request"] == pytest.approx(100.0)        # the parts are inside the tool, not added
    assert table["search.rerank"]["part"] and table["search.rerank"]["p50"] == 200.0
    assert [t["stage"] for t in bench.stage_table([row(1.0, spans)])][-2:] == ["search.rerank", "search.embed"]


def test_cost_of_1000_requests_prices_cached_input_and_checks_usage_cost():
    rows = [row(1.0, [llm_span(500), llm_span(400)], usd=2 * llm_span(0)["usd"]) for _ in range(4)]
    cost = bench.cost_lines(rows, PRICING, "fastembed m", "cross-encoder r")

    per_call = ((3000 - 2048) * 0.15 + 2048 * 0.075 + 50 * 0.60) / 1e6
    assert cost["usd_per_1000"] == pytest.approx(round(2 * per_call * 1000, 4))
    assert cost["cost_check"] == 1.0 and cost["calls_per_request"] == 2.0
    assert cost["cached_share"] == pytest.approx(2048 / 3000, abs=1e-4)
    assert cost["items"]["query embedding"]["usd_per_1000"] == 0.0
    assert cost["items"]["query embedding"]["source"].startswith("local")
    assert cost["items"]["LLM judge"]["usd_per_1000"] == 0.0


def test_a_model_without_a_cached_price_pays_the_full_input_and_a_dated_slug_finds_its_price():
    assert bench.priced({"model": "x/no-cache", "tokens_in": 1000, "tokens_cached": 500, "tokens_out": 0},
                        PRICING) == pytest.approx(1000 * 1.0 / 1e6)
    assert bench.priced({"model": "openai/gpt-4o-mini-2024-07-18", "tokens_in": 1000, "tokens_out": 0},
                        PRICING) == pytest.approx(1000 * 0.15 / 1e6)
    assert bench.priced({"model": "unknown/m", "tokens_in": 1}, PRICING) is None


def test_a_paid_search_counts_its_usage_cost():
    spans = [llm_span(500), {"stage": "search.embed", "ms": 80, "usd": 0.00001, "provider": True}]
    cost = bench.cost_lines([row(1.0, spans)], PRICING, "openrouter", "cross-encoder r")
    assert cost["items"]["query embedding"]["usd_per_1000"] == pytest.approx(0.01)
    assert cost["items"]["query embedding"]["source"].startswith("usage.cost")


def test_the_summary_keeps_the_cold_request_out_of_the_percentiles():
    load = {"stage": "search.rerank", "ms": 3000, "model_load": True}
    rows = [row(9.0, [llm_span(900), load], cold=True, run=0)] + [row(1.0 + i / 10, [llm_span(500)]) for i in range(5)]
    s = bench.summarize(rows, PRICING, embeddings="fastembed m", reranker="cross-encoder r", startup_s=1.234)

    assert s["requests"] == 5 and s["e2e"]["p99"] < 9.0 and s["cold"]["e2e"] == 9.0
    assert {"stage": "search.rerank", "ms": 3000, "model_load": True} in s["cold"]["stages"]
    assert s["startup_s"] == 1.234 and s["pass"] == 1.0 and s["by_kind"]["docs_only"]["requests"] == 5
    assert s["cost_with_cold"] > s["cost"]["usd_per_1000"] or s["cost_with_cold"] == s["cost"]["usd_per_1000"]
    assert any("cold first request" in line for line in bench.report(s))


@pytest.mark.parametrize(("pass_", "usd", "expected"), [
    (0.90, 0.70, "counted: -30%"),
    (0.90, 0.80, "-20% cost, +0% e2e p95: needs -30 % of one"),
    (0.80, 0.50, "quality dropped"),
    (0.87, 0.60, "counted: -40%"),                 # within the tolerance
])
def test_the_verdict_needs_minus_30_percent_at_the_same_quality(pass_, usd, expected):
    base = {"questions": "26", "pass": "0.9", "usd_per_1000": "1.0", "e2e_p95": "10.0"}
    assert bench.verdict({"questions": "26", "pass": str(pass_), "usd_per_1000": str(usd), "e2e_p95": "10.0"}, base,
                         0.05) \
        .startswith(expected)
    assert bench.verdict(base, base, 0.05) == "baseline"


def test_a_bench_row_keeps_the_answer_with_pii_masked():
    """The answer is kept so a wrong check can be re-scored (a10); the employee got the real values, the file not."""
    task = {"id": "x1", "kind": "no_tool", "employee": "UA-001", "question": "Привіт", "must": [], "tools": []}
    trace = {"answer": "Подзвоніть на +380 67 123 45 67.", "stop": "answer", "steps": [{}], "tool_calls": [],
             "critic": [], "tokens_in": 1, "tokens_out": 1, "usd": 0.0, "spans": []}
    row = bench.row_of(task, trace, bench.Stopwatch(), 1.0, run=1, cold=False)
    assert "+380" not in row["answer"] and "<PHONE_1>" in row["answer"]


def test_a_whole_run_on_a_fake_model_writes_a_comparable_csv_row(tmp_path):
    class Model:
        model = "openai/gpt-4o-mini"

        async def chat(self, messages, specs=None, on_token=None):
            if on_token is not None:
                await on_token("Я HR Compass, ")
                await on_token("допоможу з питаннями HR.")
            return Reply("Я HR Compass, допоможу з питаннями HR.", [], 3000, 12, 0.0003, self.model, 1024)

    tasks_ = [t for t in agent_tasks.load_tasks() if t["kind"] == "no_tool"]
    employees = {"UA-001": EMPLOYEE_UA, "US-001": {**EMPLOYEE_UA, "employee_id": "US-001", "country": "USA"},
                 "CR-001": CONTRACTOR}
    seen: list[str] = []
    rows = asyncio.run(bench.run_bench(Model(), tasks_, AgentConfig(), employees, None, lambda e: [], [], RATES,
                                       repeat=2, progress=seen.append))

    assert [r["cold"] for r in rows] == [True] + [False] * 2 * len(tasks_) and len(seen) == len(rows)
    assert all(0 < r["ttft"] <= r["e2e"] and r["resets"] == [] for r in rows)
    assert rows[1]["answer"] == "Я HR Compass, допоможу з питаннями HR." and {"success", "tools_ok"} <= set(rows[1])
    s = bench.summarize(rows, PRICING, embeddings="fastembed m", reranker="cross-encoder r")
    assert s["runs"] == 2 and s["cost"]["tokens_per_request"] == {"in": 3000, "cached": 1024, "out": 12}
    path = tmp_path / "results.csv"
    bench.append_csv(bench.csv_row(s, label="before", model="openai/gpt-4o-mini", config="sv7"), path)
    bench.append_csv(bench.csv_row(s, label="same", model="openai/gpt-4o-mini", config="sv7"), path)
    lines = bench.compare(path)
    assert "baseline" in lines[1] and "+0% cost, +0% e2e p95: needs -30 % of one" in lines[2]
    faster = {"questions": "26", "pass": "0.9", "usd_per_1000": "0.9", "e2e_p95": "6.0"}
    assert bench.verdict(faster, {**faster, "usd_per_1000": "1.0", "e2e_p95": "10.0"}, 0.05) == \
        "counted: -40% e2e p95 (-10% cost)"
