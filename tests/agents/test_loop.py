"""The checks of the HR agents' loop: offline, a scripted model, no key, no cost."""

from __future__ import annotations

import json
import time

import pytest
from pydantic import create_model

from hr_compass.agents import loop, tools
from hr_compass.agents.loop import Reply
from tests.agents.scripted import ScriptedLLM, answer, call, calls


def record(name, args, status="ok", result="{}"):
    return {"name": name, "args": json.dumps(args), "status": status, "result": result, "ms": 1}


def trace(answer_="150 EUR", stop="answer", tool_calls=(), steps=1, tokens=(100, 20), usd=0.0001):
    return {"question": "q", "answer": answer_, "stop": stop, "steps": [{}] * steps, "tool_calls": list(tool_calls),
            "tokens_in": tokens[0], "tokens_out": tokens[1], "usd": usd, "seconds": 1.0, "messages": []}


# ---------------------------------------------------------------- 1: tool specs

def test_specs_take_the_schema_from_the_arguments_model_and_every_description_from_the_file():
    desc = loop.load_descriptions("v2")
    specs = loop.tool_specs(desc, ["calculate", "business_days", "get_employee_profile"])

    assert [s["function"]["name"] for s in specs] == ["calculate", "business_days", "get_employee_profile"]
    params = specs[1]["function"]["parameters"]
    assert set(params["properties"]) == {"date_from", "date_to", "holidays"}
    assert set(params["required"]) == {"date_from", "date_to"}
    assert params["properties"]["holidays"]["description"] == desc["business_days"]["params"]["holidays"]
    assert params["additionalProperties"] is False and '"title"' not in json.dumps(specs)
    assert specs[2]["function"]["parameters"]["properties"] == {}


def test_a_tool_or_parameter_without_a_description_is_an_error():
    with pytest.raises(ValueError, match="expression"):
        loop.tool_specs({"calculate": {"description": "Evaluate arithmetic exactly.", "params": {}}}, ["calculate"])
    with pytest.raises(ValueError, match="calculate"):
        loop.tool_specs({}, ["calculate"])


def test_both_description_versions_cover_every_tool_and_agent():
    from hr_compass.agents.team import AGENTS
    for version in ("v1", "v2"):
        desc = loop.load_descriptions(version)
        loop.tool_specs(desc, tools.FUNCS)
        loop.tool_specs(desc, AGENTS, args=dict.fromkeys(AGENTS, tools.AgentTaskArgs))


@pytest.mark.parametrize("version", ["v1", "v2", "v3", "v4"])
def test_every_prompt_version_has_every_agent_and_the_date(version):
    for agent in ("orchestrator", "policy", "calculator", "hr_desk", "single"):
        prompt = loop.load_prompt(version, agent, "2026-12-01")
        assert "Today is 2026-12-01" in prompt and "{today}" not in prompt, (version, agent)


# ---------------------------------------------------------------- 2: the executor

def test_the_executor_returns_errors_to_the_model_instead_of_raising():
    avail = {"calculate": tools.calculate, "days_between": tools.days_between,
             "boom": lambda a: 1 / 0, "slow": lambda a: time.sleep(2)}
    models = {**tools.ARGS, "boom": tools.CalcArgs, "slow": tools.CalcArgs}

    text, status = loop.execute("calculate", '{"expression": "min(140, 120) + 30"}', avail, args_models=models)
    assert status == "ok" and json.loads(text)["result"] == 150
    for name, raw in [("weather", "{}"), ("calculate", '{"expression": '), ("calculate", '{"expr": "1+1"}'),
                      ("days_between", '{"date_from": "20.09.2026", "date_to": "2026-11-09"}'),
                      ("boom", '{"expression": "1"}')]:
        text, status = loop.execute(name, raw, avail, args_models=models)
        assert status == "error" and text.startswith("ERROR:"), (name, raw, text)
    assert "date_from" in loop.execute("days_between", '{"date_from": "20.09.2026", "date_to": "2026-11-09"}',
                                       avail)[0]
    started = time.perf_counter()
    text, status = loop.execute("slow", '{"expression": "1"}', avail, timeout=0.2, args_models=models)
    assert status == "unavailable" and "timeout after 0.2 s" in text and time.perf_counter() - started < 1.5


def test_a_side_effect_still_running_at_the_timeout_is_unknown_not_undone():
    done = []

    def slow_claim(args):
        time.sleep(0.4)
        done.append(args)
        return {"claim_id": "CLM-1"}

    name = next(iter(tools.SIDE_EFFECTS))
    raw = json.dumps({"amount_usd": 1})
    models = {name: create_model("Args", amount_usd=(float, ...))}
    text, status = loop.execute(name, raw, {name: slow_claim}, timeout=0.1, args_models=models)

    assert status == "lost" and text.startswith("RESULT UNKNOWN") and "nothing was done" not in text
    time.sleep(0.5)
    assert done                                    # it did finish after the executor stopped waiting


def test_no_timeout_runs_the_call_in_the_callers_thread():
    import threading
    assert loop.call_with_timeout(lambda a: threading.current_thread(), None, None) is threading.current_thread()


def test_the_guard_sees_validated_arguments_and_can_block_the_call():
    seen = []

    def guard(name, args):
        seen.append((name, args))
        return "NOT DONE: no"

    text, status = loop.execute("calculate", '{"expression": "1+1"}', {"calculate": tools.calculate}, guard=guard)
    assert (text, status, seen) == ("NOT DONE: no", "blocked", [("calculate", {"expression": "1+1"})])
    seen.clear()
    loop.execute("calculate", '{"expr": "1"}', {"calculate": tools.calculate}, guard=guard)
    assert seen == []


# ---------------------------------------------------------------- 3: the loop

def run_tool_recorder(ran):
    def run_tool(name, raw):
        ran.append(name)
        return {"name": name, "args": raw, "status": "ok", "result": f"result of {name}", "ms": 1}
    return run_tool


def test_the_loop_runs_every_tool_call_and_keeps_a_trace():
    llm = ScriptedLLM([calls(call("search_docs", {"query": "commuter"}, "a1"), tokens=(300, 20)),
                       calls(call("calculate", {"expression": "132 * 3"}, "b1"),
                             call("days_between", {"date_from": "2026-11-01", "date_to": "2026-12-01"}, "b2"),
                             tokens=(500, 40)),
                       answer("396 USD, 30 days.", tokens=(700, 15))])
    ran = []

    tr = loop.run_agent(llm, "Commuter?", [{"spec": 1}], run_tool_recorder(ran), "SYSTEM")

    assert (tr["stop"], tr["answer"]) == ("answer", "396 USD, 30 days.")
    assert ran == ["search_docs", "calculate", "days_between"]
    assert [c["step"] for c in tr["tool_calls"]] == [1, 2, 2]
    assert (tr["tokens_in"], tr["tokens_out"]) == (1500, 75) and tr["usd"] == pytest.approx(0.003)
    third = llm.asked[2]["messages"]
    assert [m["role"] for m in third] == ["system", "user", "assistant", "tool", "assistant", "tool", "tool"]
    assert [m.get("tool_call_id") for m in third if m["role"] == "tool"] == ["a1", "b1", "b2"]
    assert llm.asked[0]["specs"] == [{"spec": 1}]


def test_a_model_that_never_stops_is_stopped_by_the_step_limit():
    llm = ScriptedLLM([calls(call("search_docs", {"query": f"q{i}"}, f"x{i}")) for i in range(5)])

    tr = loop.run_agent(llm, "?", [], run_tool_recorder([]), "S", {**loop.LIMITS, "max_steps": 2})

    assert tr["stop"].startswith("max_steps") and len(tr["steps"]) == 2 and tr["partial"]
    assert tr["answer"].startswith("This answer is partial: I stopped at the step limit")


def test_a_failing_provider_stops_the_run_with_the_reason():
    class Down:
        def chat(self, messages, specs=None):
            raise RuntimeError("HTTP 503")

    tr = loop.run_agent(Down(), "?", [], run_tool_recorder([]), "S")

    assert tr["stop"].startswith("llm_error") and "503" in tr["stop"] and tr["partial"]
    assert "failure of the model service" in tr["answer"]


# ---------------------------------------------------------------- 4: limits

def test_every_limit_stops_the_run_and_names_itself():
    lim = {"max_steps": 6, "max_tokens": 1000, "max_usd": 0.01, "max_seconds": 60, "max_repeats": 2}
    assert loop.check_limits(trace(tool_calls=[record("search_docs", {"query": "a"})] * 2, steps=3), lim, 5) is None
    for name, tr, sec in [("max_steps", trace(steps=6), 1), ("max_tokens", trace(tokens=(900, 100)), 1),
                          ("max_usd", trace(usd=0.02), 1), ("max_seconds", trace(), 61),
                          ("max_repeats", trace(tool_calls=[record("search_docs", {"query": "a", "k": 4}),
                                                            record("search_docs", {"k": 4, "query": "a"}),
                                                            record("search_docs", {"query": "a", "k": 4})]), 1)]:
        assert (loop.check_limits(tr, lim, sec) or "").startswith(name)


# ---------------------------------------------------------------- 5: numbers no tool returned

def test_numbers_that_came_from_nowhere_are_found_once_in_order():
    sources = ["Today is 2026-12-01.", "Скільки за 3 місяці по 4 дні?", '{"result": 396}', '{"result": 43.5}']

    assert loop.unverified_numbers("Компанія внесе 396 USD, доплата 43,50.", sources) == []
    assert loop.unverified_numbers("1. Ліміт 132 USD. 2. Разом 396, тобто 403.5 і ще 132.", sources) == \
        ["132", "403.5"]


def test_thousands_separators_match_the_plain_number_a_tool_returned():
    sources = ['{"result": 20900.0}', '{"amount_usd": 3100}']

    assert loop.unverified_numbers("≈ 20 900 UAH; the fee is $3,100.00", sources) == []


def test_a_tool_result_rounded_in_the_answer_is_not_invented_but_a_rounded_integer_is():
    sources = ['{"expression": "10 * (80 / 52)", "result": 15.384615}']

    assert loop.unverified_numbers("about 15.38 hours, or 15.4", sources) == []
    assert loop.unverified_numbers("about 15 hours, 15.39 hours", sources) == ["15", "15.39"]


def test_a_number_the_orchestrator_made_up_for_its_agent_is_caught():
    child = {**trace("The result is 360.", tool_calls=[record("calculate", {"expression": "3 * 120"},
                                                                result='{"result": 360}')]),
             "messages": [{"role": "user", "content": "Compute 3 * 120"},
                          {"role": "tool", "content": '{"result": 360}'}]}
    orchestrator = {**trace("Вам компенсують 360 EUR."),
                    "tool_calls": [{**record("ask_calculator_agent", {"task": "Compute 3 * 120"}),
                                    "agent_tool": True, "children": [child]}],
                    "messages": [{"role": "user", "content": "Готель 3 ночі по 134.50"},
                                 {"role": "tool", "content": "The result is 360."}]}

    assert loop.unverified_in_tree(orchestrator) == ["120"]


# ---------------------------------------------------------------- 7: autonomy

def test_a_side_effect_runs_only_after_a_yes_and_never_in_read_only_mode():
    asked = []

    def yes(n, a):
        asked.append(n)
        return True

    def no(n, a):
        asked.append(n)
        return False

    assert loop.guard("calculate", {}, "confirm", no) is None and asked == []
    assert loop.guard("submit_claim", {}, "confirm", yes) is None and asked == ["submit_claim"]
    assert loop.guard("create_contractor_invoice", {}, "confirm", no).startswith("NOT DONE:")
    asked.clear()
    assert loop.guard("submit_claim", {}, "read_only", yes).startswith("NOT DONE:") and asked == []
    assert loop.guard("submit_claim", {}, "auto", no) is None


def test_the_reply_goes_back_in_the_api_format():
    msg = loop.assistant_message(Reply(None, [call("calculate", {"expression": "1"}, "z")]))

    assert msg == {"role": "assistant", "content": "", "tool_calls": [
        {"id": "z", "type": "function", "function": {"name": "calculate", "arguments": '{"expression": "1"}'}}]}
