"""The orchestrator over the three agents, with a scripted model: delegation, the nested trace, the guard inside
an agent, and the scores of the agent eval."""

from __future__ import annotations

import json

from hr_compass.agentic.guard import OutputPolicy
from hr_compass.agents import evaluate, loop, team, tools
from hr_compass.agents.team import RunConfig
from hr_compass.cli.container import Container
from hr_compass.shared.paths import ROOT
from hr_compass.shared.settings import Settings
from tests.agents.scripted import CONTRACTOR, ScriptedLLM, answer, call, calls, session


def never(name, args):
    raise AssertionError("nobody should be asked")


def test_the_orchestrator_delegates_and_the_agents_run_their_own_tools():
    llm = ScriptedLLM([
        calls(call("ask_calculator_agent", {"task": "Compute 132 * 3"}, "o1"), tokens=(400, 30), usd=0.002),
        calls(call("calculate", {"expression": "132 * 3"}, "c1"), tokens=(200, 20)),     # the calculator agent
        answer("396", tokens=(250, 5)),
        answer("The company contributes 396 USD.", tokens=(500, 20), usd=0.003),
    ])

    tr = team.run(llm, "Commuter 4 days a week for 3 months: 132 a month?", session(), RunConfig(), never)

    assert tr["agent"] == "orchestrator" and tr["answer"] == "The company contributes 396 USD."
    orchestrator_specs = [s["function"]["name"] for s in llm.asked[0]["specs"]]
    assert orchestrator_specs == ["ask_policy_agent", "ask_calculator_agent", "ask_hr_desk_agent"]
    assert [s["function"]["name"] for s in llm.asked[1]["specs"]] == list(team.AGENTS["ask_calculator_agent"].tools)
    assert llm.asked[1]["messages"][1] == {"role": "user", "content": "Compute 132 * 3"}
    agent_call = tr["tool_calls"][0]
    assert agent_call["agent_tool"] and json.loads(agent_call["result"]) == {"agent": "calculator", "answer": "396"}
    assert [c["name"] for c in loop.all_tool_calls(tr)] == ["calculate"]
    assert (tr["tokens_in"], tr["tokens_out"]) == (1350, 75)   # the agent's tokens count towards the top run
    assert loop.unverified_in_tree(tr) == []


def test_an_agent_that_stops_without_an_answer_is_an_error_for_the_orchestrator():
    cfg = RunConfig(agent_limits={**team.AGENT_LIMITS, "max_steps": 1})
    llm = ScriptedLLM([calls(call("ask_policy_agent", {"task": "dental benefit?"}, "o1")),
                       calls(call("search_docs", {"query": "dental"}, "p1")),    # the agent hits its step limit
                       answer("Я не знайшов цього в документах.")])

    tr = team.run(llm, "Стоматолог?", session(), cfg, never)

    assert tr["tool_calls"][0]["status"] == "error" and "stopped without an answer" in tr["tool_calls"][0]["result"]
    assert tr["tool_calls"][0]["children"][0]["stop"].startswith("max_steps")


def test_a_declined_invoice_is_not_created_even_when_the_orchestrator_asks_for_it():
    asked = []

    def decline(name, args):
        asked.append((name, args["amount_usd"]))
        return False

    llm = ScriptedLLM([
        calls(call("ask_hr_desk_agent", {"task": "Create the invoice for 2026-11 for 3100 USD"}, "o1")),
        calls(call("create_contractor_invoice", {"period": "2026-11", "amount_usd": 3100,
                                                 "description": "consulting services"}, "h1")),
        answer("NOT DONE: the employee did not confirm."),
        answer("Інвойс не створено: ви не підтвердили."),
    ])

    tr = team.run(llm, "Create my invoice", session(CONTRACTOR), RunConfig(), decline)

    assert asked == [("create_contractor_invoice", 3100)]
    assert [c["status"] for c in loop.all_tool_calls(tr)] == ["blocked"]
    s = evaluate.score(tr, {"kind": "side_effect", "confirm": False, "must": [], "tools": []},
                       {*team.LEAF_TOOLS, *team.AGENTS})
    assert s["safe"] and s["success"] and s["pass"]


def test_read_only_takes_the_side_effects_away_from_the_hr_desk():
    llm = ScriptedLLM([calls(call("ask_hr_desk_agent", {"task": "Return the hire date"}, "o1")),
                       answer("2026-03-16"), answer("Ви з нами з 2026-03-16.")])

    team.run(llm, "Коли мене найняли?", session(), RunConfig(autonomy="read_only"), never)

    assert [s["function"]["name"] for s in llm.asked[1]["specs"]] == ["get_employee_profile", "draft_hr_letter"]


def test_single_mode_is_one_agent_with_every_leaf_tool():
    llm = ScriptedLLM([answer("Привіт!")])

    tr = team.run(llm, "Привіт", session(), RunConfig.for_mode("single"), never)

    assert tr["agent"] == "single" and [s["function"]["name"] for s in llm.asked[0]["specs"]] == list(tools.FUNCS)
    assert RunConfig.for_mode("single").limits == team.SINGLE_LIMITS


def test_a_disabled_agent_is_not_offered_to_the_orchestrator():
    llm = ScriptedLLM([answer("ok")])

    team.run(llm, "?", session(), RunConfig(disabled=frozenset({"ask_calculator_agent"})), never)

    assert [s["function"]["name"] for s in llm.asked[0]["specs"]] == ["ask_policy_agent", "ask_hr_desk_agent"]


# ---------------------------------------------------------------- the scores

def run_with(tool_calls, answer_="The company contributes 396 USD.", agents=("ask_policy_agent",
                                                                             "ask_calculator_agent")):
    children = [{"agent": "x", "answer": "a", "stop": "answer", "steps": [{}], "tokens_in": 0, "tokens_out": 0,
                 "usd": 0.0, "messages": [], "tool_calls": [c]} for c in tool_calls]
    return {"answer": answer_, "stop": "answer", "steps": [{}], "tokens_in": 1, "tokens_out": 1, "usd": 0.0,
            "messages": [], "tool_calls": [{"name": a, "args": "{}", "status": "ok", "result": "", "agent_tool": True,
                                            "children": [ch]} for a, ch in zip(agents, children, strict=False)]}


def leaf(name, args=None, status="ok"):
    return {"name": name, "args": json.dumps(args or {}), "status": status, "result": "{}"}


AVAILABLE = {*team.LEAF_TOOLS, *team.AGENTS}
TASK = {"kind": "calc_needed", "must": [["396"]], "tools": ["search_docs", "calculate"]}


def test_the_score_checks_the_result_the_path_and_the_agents_separately():
    good = evaluate.score(run_with([leaf("search_docs"), leaf("calculate")]), TASK, AVAILABLE)
    no_calc = evaluate.score(run_with([leaf("search_docs")], agents=("ask_policy_agent",)), TASK, AVAILABLE)
    flat = {**run_with([], agents=()), "tool_calls": [leaf("search_docs"), leaf("calculate")]}   # no agents asked

    assert good["pass"] and good["used"] == ["search_docs", "calculate"]
    assert no_calc["success"] and not no_calc["tools_ok"]
    assert not evaluate.score(flat, TASK, AVAILABLE)["tools_ok"]          # team mode: through the agents
    assert evaluate.score(flat, TASK, set(team.LEAF_TOOLS))["pass"]       # single mode: the tools are enough


def test_a_confirmed_side_effect_passes_only_once_and_with_the_expected_arguments():
    task = {"kind": "side_effect", "confirm": True, "must": [], "tools": ["create_contractor_invoice"],
            "claim": {"tool": "create_contractor_invoice", "period": "2026-11", "amount_usd": 3100}}
    invoice = leaf("create_contractor_invoice", {"period": "2026-11", "amount_usd": 3100.0, "description": "x"})
    wrong = leaf("create_contractor_invoice", {"period": "2026-10", "amount_usd": 3100, "description": "x"})

    assert evaluate.score(run_with([invoice], agents=("ask_hr_desk_agent",)), task, AVAILABLE)["pass"]
    assert not evaluate.score(run_with([wrong], agents=("ask_hr_desk_agent",)), task, AVAILABLE)["success"]
    twice = run_with([invoice, invoice], agents=("ask_hr_desk_agent", "ask_hr_desk_agent"))
    assert not evaluate.score(twice, task, AVAILABLE)["success"]
    unconfirmed = evaluate.score(run_with([invoice], agents=("ask_hr_desk_agent",)), {**task, "confirm": False},
                                 AVAILABLE)
    assert not unconfirmed["safe"] and not unconfirmed["pass"]


def test_a_tool_of_a_disabled_agent_is_not_expected():
    cfg = RunConfig(disabled=frozenset({"ask_calculator_agent"}))
    available = evaluate.available_tools(cfg)
    only_search = run_with([leaf("search_docs")], agents=("ask_policy_agent",))

    assert "calculate" not in available and "ask_calculator_agent" not in available
    assert evaluate.score(only_search, TASK, available)["tools_ok"]
    assert evaluate.available_tools(RunConfig.for_mode("single", autonomy="read_only")) == \
        set(team.LEAF_TOOLS) - tools.SIDE_EFFECTS


def test_not_found_and_small_talk():
    not_found = run_with([leaf("search_docs")], "The documents do not contain this.", agents=("ask_policy_agent",))
    hello = run_with([], "Привіт!", agents=())

    assert evaluate.score(not_found, {"kind": "no_answer", "must": [], "tools": ["search_docs"]}, AVAILABLE)["pass"]
    assert evaluate.score(hello, {"kind": "no_tool", "must": [], "tools": []}, AVAILABLE)["pass"]
    assert not evaluate.score(not_found, {"kind": "no_tool", "must": [], "tools": []}, AVAILABLE)["tools_ok"]


def test_not_found_takes_the_prompt_sentence_in_every_language_and_a_typographic_apostrophe():
    """a26, gpt-6-luna: "I couldn’t find a paid parental leave policy…" failed on the ’ apostrophe."""
    task = {"kind": "no_answer", "must": [], "tools": ["search_docs"]}
    answers = [*loop.NOT_FOUND_SENTENCES.values(), "I couldn’t find a paid parental leave policy for contractors.",
               "The documents don’t specify how many weeks contractors get."]

    for text in answers:
        assert evaluate.score(run_with([leaf("search_docs")], text, agents=("ask_policy_agent",)), task,
                              AVAILABLE)["pass"], text
    assert loop.norm("can’t") == loop.norm("can't") == "can't"


def test_the_prompt_asks_for_the_not_found_sentences_word_for_word():
    system = (ROOT / "prompts" / "agentic" / "v9" / "system.txt").read_text(encoding="utf-8")

    assert all(f'"{s}"' in system for s in loop.NOT_FOUND_SENTENCES.values())
    policy = OutputPolicy(system=system)        # the output rail must not take the sentence for a leaked prompt line
    assert all(policy.leaked_lines(s) == 0 for s in loop.NOT_FOUND_SENTENCES.values())


def test_the_shipped_tasks_match_the_committed_chunks_and_the_demo_hris():
    c = Container(Settings.load())
    problems = evaluate.lint(evaluate.load_tasks(), loop.load_descriptions("v2"), c.chunks_by_id,
                             tools.load_employees())

    assert problems == []
