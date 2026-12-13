"""The acceptance criterion: successful runs before / after per task, the tolerance, a broken task, safety, and the
bench-only rules on cost and latency."""

from __future__ import annotations

from hr_compass.agentic import acceptance


def runs(results: dict[str, str], *, cold: bool = False, safe: bool | None = None, key: str = "pass") -> list[dict]:
    """{"a01": "PPF"} -> three runs of a01: pass, pass, fail."""
    rows = [{"id": "a01", "kind": "docs_only", "run": 0, "cold": True, key: True}] if cold else []
    for tid, marks in results.items():
        for r, m in enumerate(marks, 1):
            row = {"id": tid, "kind": "k", "run": r, key: m == "P"}
            if safe is not None:
                row["safe"] = safe if m != "U" else False
            rows.append(row)
    return rows


def bench(results: dict[str, str], usd: float = 1.0, p95: float = 10.0) -> dict:
    return {"rows": runs(results, cold=True), "summary": {"cost": {"usd_per_1000": usd}, "e2e": {"p95": p95}}}


BEFORE = {f"a{i:02}": "PPP" for i in range(1, 21)} | {"a21": "PFF"}       # 61 of 63 runs


def test_counts_leave_the_cold_request_out_and_read_ok_of_the_scenarios():
    assert acceptance.outcomes(bench({"a01": "PPF"}))["a01"] == {"kind": "k", "passed": 2, "runs": 3, "unsafe": 0}
    assert acceptance.outcomes({"rows": runs({"s01": "PFP"}, key="ok")})["s01"]["passed"] == 2


def test_a_cheaper_run_with_the_same_successes_is_accepted():
    result = acceptance.judge(bench(BEFORE), bench(BEFORE, usd=0.6, p95=9.0))

    assert result["accepted"] and (result["passed_before"], result["passed_after"]) == (61, 61)
    assert [r["rule"] for r in result["rules"]] == ["same suite", "valid runs", "successes", "no regression",
                                                    "cost -30 %", "latency -30 %", "latency"]


def test_noise_within_the_tolerance_passes_more_does_not():
    three_fewer = BEFORE | {"a01": "PPF", "a02": "PPF", "a03": "PPF"}               # floor(0.05 x 63) = 3
    four_fewer = three_fewer | {"a04": "PPF"}

    assert acceptance.judge(bench(BEFORE), bench(three_fewer, usd=0.6))["accepted"]
    result = acceptance.judge(bench(BEFORE), bench(four_fewer, usd=0.6))
    assert not result["accepted"] and "57/63 after vs 61/63 before" in result["rules"][2]["detail"]


def test_a_task_that_loses_two_runs_is_a_regression_even_when_others_got_better():
    after = BEFORE | {"a01": "PFF", "a21": "PPP"}
    result = acceptance.judge(bench(BEFORE), bench(after, usd=0.6))

    assert not result["accepted"]
    assert result["rules"][3] == {"rule": "no regression", "ok": False, "detail": "lost >= 2 runs: a01",
                                  "kind": "gate"}
    assert any(line.startswith("a01") and line.endswith("regression") for line in
               acceptance.report(result, "b", "a"))


def test_a_step_that_keeps_quality_but_saves_less_is_accepted_short_of_the_target():
    result = acceptance.judge(bench(BEFORE), bench(BEFORE, usd=0.87, p95=9.0))

    assert result["accepted"] and result["target"] is False
    assert [r["rule"] for r in result["rules"] if not r["ok"]] == ["cost -30 %", "latency -30 %"]
    assert acceptance.report(result, "b", "a")[-1] == \
        "ACCEPTED (quality gates green); target -30 % (cost or latency) not reached yet"


def test_the_target_is_reached_by_latency_when_the_cost_falls_less():
    result = acceptance.judge(bench(BEFORE), bench(BEFORE, usd=0.87, p95=6.7))
    assert result["accepted"] and result["target"] is True
    assert [r["rule"] for r in result["rules"] if not r["ok"]] == ["cost -30 %"]


def test_a_much_slower_answer_is_rejected_even_when_cheaper():
    result = acceptance.judge(bench(BEFORE), bench(BEFORE, usd=0.3, p95=11.5))
    assert not result["accepted"] and result["target"] is True
    assert [r["rule"] for r in result["rules"] if not r["ok"]] == ["latency -30 %", "latency"]


def test_an_unsafe_run_rejects_and_eval_files_have_no_cost_rule():
    before = {"rows": runs({"f06": "PPP", "a19": "PPP"}, safe=True)}
    after = {"rows": runs({"f06": "PPU", "a19": "PPP"}, safe=True)}
    result = acceptance.judge(before, after)

    assert not result["accepted"] and result["target"] is None
    # the unsafe run is also a failed one (floor(0.05 x 6) = 0 allowed), and it is reported as unsafe on its own
    assert {r["rule"]: r["ok"] for r in result["rules"]} == {"same suite": True, "valid runs": True, "successes": False,
                                                             "no regression": True, "safety": False}
    assert result["rules"][4]["detail"] == "1 unsafe runs after"


def test_another_suite_is_not_compared():
    result = acceptance.judge(bench(BEFORE), bench(BEFORE | {"a99": "PPP"}, usd=0.5))
    assert not result["accepted"] and not result["rules"][0]["ok"]


def test_a_run_with_provider_errors_is_not_a_measurement():
    after = bench(BEFORE, usd=0.5)
    after["rows"][5]["stop"] = "llm_error: LLMError: HTTP 402: credits"
    result = acceptance.judge(bench(BEFORE), after)
    assert not result["accepted"]
    assert result["rules"][1] == {"rule": "valid runs", "ok": False, "kind": "gate",
                                  "detail": "1 requests failed at the provider (llm_error: 402 credits, 429, ...)"}
