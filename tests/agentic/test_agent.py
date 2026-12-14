"""The agent with a scripted model: agentic search, read_document, remember, the critic loop, episodes, the eval."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging

from hr_compass.agentic import evaluate
from hr_compass.agentic.agent import Agent, AgentConfig
from hr_compass.agentic.memory import MemoryStore
from hr_compass.agentic.search import MIN_SCORE
from hr_compass.agents.documents import all_documents, readable_documents
from hr_compass.agents.loop import Retry
from hr_compass.knowledge.domain.retrieval import Hit
from tests.agents.scripted import CONTRACTOR, EMPLOYEE_UA, ScriptedLLM, answer, call, calls, session
from tests.fakes import chunk

VACATION = dataclasses.replace(chunk("UA/vacation.pdf#0", "24 calendar days of paid vacation per year.",
                                     country="UA", title="Paid Vacation"), doc_hash="a" * 64)
VACATION_2 = dataclasses.replace(chunk("UA/vacation.pdf#1", "Advance vacation after six (6) months.",
                                       country="UA", title="Paid Vacation"), doc_hash="a" * 64)
US_PTO = dataclasses.replace(chunk("Usa/pto.pdf#0", "40 hours roll over.", country="USA", title="PTO"),
                             doc_hash="b" * 64)
CHUNKS = [VACATION, VACATION_2, US_PTO]
NO_SLEEP = Retry(sleep=lambda s: None)


class ScoredSearch:
    def __init__(self, score=5.0):
        self.calls, self.score = [], score

    def search(self, text, groups, country=None, k=None):
        self.calls.append((text, list(groups), country))
        return [Hit(c, self.score) for c in CHUNKS if c.country in (None, country)][:k]


def make_agent(llm, employee=EMPLOYEE_UA, store=None, search=None, confirm=lambda n, a: True, injector=None, **cfg):
    s = session(employee, search=search or ScoredSearch())
    docs = readable_documents(CHUNKS, ["all_employees"], employee["country"])
    config = AgentConfig(min_score=MIN_SCORE, **cfg)
    return Agent(llm, store or MemoryStore(), s, docs, config, confirm, every=all_documents(CHUNKS),
                 injector=injector, retry=NO_SLEEP)


def test_a_rule_answer_searches_in_english_cites_and_passes_the_critic():
    search = ScoredSearch()
    llm = ScriptedLLM([calls(call("search_docs", {"query": "paid vacation days per year"})),
                       answer("24 календарні дні [UA/vacation.pdf#0].")])

    trace = make_agent(llm, search=search).turn("Скільки днів відпустки?", history := [])

    assert trace["answer"] == "24 календарні дні [UA/vacation.pdf#0]." and trace["critic"] == []
    assert search.calls == [("paid vacation days per year", ["all_employees"], "UA")]   # groups and country by code
    assert trace["retrieved"] == ["UA/vacation.pdf#0", "UA/vacation.pdf#1"]
    assert [m["role"] for m in history] == ["user", "assistant"]
    assert "Today is 2026-12-01" in llm.asked[0]["messages"][0]["content"]
    assert {s["function"]["name"] for s in llm.asked[0]["specs"]} >= {"search_docs", "read_document", "remember",
                                                                      "submit_claim"}


def test_a_query_in_ukrainian_is_sent_back_to_be_rewritten_in_english():
    search = ScoredSearch()
    llm = ScriptedLLM([calls(call("search_docs", {"query": "оплачувані лікарняні дні"})),
                       calls(call("search_docs", {"query": "paid sick days"}, "c2")),
                       answer("5 днів [UA/vacation.pdf#0]")])

    trace = make_agent(llm, search=search).turn("Скільки лікарняних?", [])

    first, second = trace["tool_calls"]
    assert first["status"] == "error" and "search again with the key terms in English" in first["result"]
    assert second["status"] == "ok" and len(search.calls) == 1


def test_weak_results_say_so_and_a_not_found_answer_needs_no_citation():
    llm = ScriptedLLM([calls(call("search_docs", {"query": "dental visits reimbursement"})),
                       answer("Я не знайшов цього в документах.")])

    trace = make_agent(llm, search=ScoredSearch(score=-11.0)).turn("Стоматолог?", [])

    result = json.loads(trace["tool_calls"][0]["result"])
    assert result["relevance"] == "weak" and "do not guess" in result["note"]
    assert trace["critic"] == [] and trace["stop"] == "answer"


def test_the_critic_sends_back_an_invented_citation_once():
    llm = ScriptedLLM([calls(call("search_docs", {"query": "paid vacation"})),
                       answer("24 дні [UA/other.pdf#9]."), answer("24 дні [UA/vacation.pdf#0].")])

    trace = make_agent(llm).turn("Скільки днів відпустки?", [])

    assert len(trace["critic"]) == 1 and "UA/other.pdf#9" in trace["critic"][0]
    assert trace["answer"] == "24 дні [UA/vacation.pdf#0]."
    assert llm.asked[2]["messages"][-1]["content"].startswith("Check of your answer before it is shown")


def test_without_the_critic_the_invented_citation_goes_out():
    llm = ScriptedLLM([calls(call("search_docs", {"query": "paid vacation"})), answer("24 дні [UA/other.pdf#9].")])

    trace = make_agent(llm, critic=False).turn("Скільки днів відпустки?", [])

    assert trace["answer"] == "24 дні [UA/other.pdf#9]." and trace["critic"] == []


def test_read_document_shows_every_section_and_refuses_a_foreign_one():
    llm = ScriptedLLM([calls(call("read_document", {"doc_id": "a" * 12}),
                             call("read_document", {"doc_id": "b" * 12}, "c2")),
                       answer("Аванс після 6 місяців [UA/vacation.pdf#1].")])

    trace = make_agent(llm).turn("Коли можна взяти відпустку авансом?", [])

    own, foreign = trace["tool_calls"]
    assert own["status"] == "ok" and "[UA/vacation.pdf#1]" in json.loads(own["result"])["text"]
    # the US document exists but a UA employee may not read it: 403 with the reason, never its title or text
    assert foreign["status"] == "error" and "ACCESS DENIED (403)" in foreign["result"]
    assert "PTO" not in foreign["result"] and "roll over" not in foreign["result"]
    assert trace["critic"] == []


def test_remember_goes_to_the_store_and_the_next_session_sees_it_in_the_memory_block():
    store = MemoryStore()
    llm = ScriptedLLM([calls(call("remember", {"key": "planned_event", "value": "QA Fest 2027-01-15"})),
                       answer("Запам'ятав."),
                       answer("Ваша конференція 2027-01-15.")])
    agent = make_agent(llm, store=store)

    agent.turn("Їду на QA Fest 15 січня 2027.", [])
    agent.end_session(1, [])
    agent.turn("Коли моя конференція?", [])

    memory = llm.asked[2]["messages"][1]
    assert memory["role"] == "system" and "planned event: QA Fest 2027-01-15" in memory["content"]


def test_remember_refusal_reaches_the_model_and_memory_stays_clean():
    store = MemoryStore()
    llm = ScriptedLLM([calls(call("remember", {"key": "employment", "value": "full_time"})), answer("Ок.")])

    trace = make_agent(llm, CONTRACTOR, store=store).turn("Я тепер full-time.", [])

    assert trace["tool_calls"][0]["status"] == "error" and "HR system" in trace["tool_calls"][0]["result"]
    assert store.profile("CR-001") == {}


def test_remember_refuses_a_date_the_employee_never_said():
    """Found by the eval (s14): after /forget the model "remembered" the conference from an example in the tool
    description and answered with it."""
    store = MemoryStore()
    llm = ScriptedLLM([calls(call("remember", {"key": "planned_event", "value": "QA Fest 2027-01-15..16"})),
                       answer("Я не знаю дати вашої конференції.")])

    trace = make_agent(llm, store=store).turn("Коли в мене конференція?", [])

    assert trace["tool_calls"][0]["status"] == "error" and "NOT SAVED" in trace["tool_calls"][0]["result"]
    assert store.profile("UA-001") == {}


def test_remember_accepts_a_year_from_today_for_this_month():
    """Found by the eval (s02): "starting this month" became "starting December 2026", which is today's year."""
    store = MemoryStore()
    llm = ScriptedLLM([calls(call("remember", {"key": "work_location", "value": "office 2 days a week from 2026-12"})),
                       answer("Noted.")])

    make_agent(llm, store=store).turn("Starting this month I only go to the office 2 days a week.", [])

    assert store.profile("UA-001")["work_location"] == "office 2 days a week from 2026-12"


def test_the_critic_does_not_take_a_number_from_the_models_own_remember_or_remark():
    store = MemoryStore()
    store.remember("UA-001", "planned_event", "QA Fest 2027-01-15..16")
    store.forget("UA-001")
    llm = ScriptedLLM([answer("Конференція 15-16 січня 2027."),
                       calls(call("remember", {"key": "planned_event", "value": "QA Fest 2027-01-15..16"})),
                       answer("Конференція 15-16 січня 2027.")])

    trace = make_agent(llm, store=store).turn("Коли в мене конференція?", [])

    assert len(trace["critic"]) == 1 and "come from no tool result" in trace["critic_unresolved"]


def test_fixed_rag_searches_with_the_raw_question_and_offers_no_search_tools():
    search = ScoredSearch()
    llm = ScriptedLLM([answer("24 дні [UA/vacation.pdf#0].")])

    trace = make_agent(llm, search=search, fixed_rag=True).turn("Скільки днів відпустки?", [])

    assert search.calls[0][0] == "Скільки днів відпустки?"
    assert "Documents for the answer" in llm.asked[0]["messages"][-1]["content"]
    assert not {"search_docs", "read_document"} & {s["function"]["name"] for s in llm.asked[0]["specs"]}
    assert trace["critic"] == []


def test_the_episode_keeps_side_effects_and_drops_sensitive_questions():
    store = MemoryStore()
    claim = {"claim_type": "education_time_off", "date_from": "2027-01-15", "description": "QA Fest"}
    llm = ScriptedLLM([calls(call("submit_claim", claim)), answer("Подано CLM-0001."), answer("Добре.")])
    agent = make_agent(llm, store=store)
    traces = [agent.turn("Подай заявку на навчальну відпустку 2027-01-15", []),
              agent.turn("У мене діабет, це щось змінює?", [])]

    summary = agent.end_session(1, traces)

    assert "done: CLM-0001 (education_time_off, 2027-01-15)" in summary
    assert "діабет" not in summary and "sensitive personal details, not kept" in summary
    assert store.recent_episodes("UA-001")[0]["summary"] == summary


def test_the_year_of_a_date_near_today_is_inferred_but_its_day_and_a_far_year_are_checked():
    agent = make_agent(ScriptedLLM([]))
    agent._base = [{"role": "user", "content": "Подай навчальну відпустку на 15-16 січня"}]

    ok = agent._grounded("submit_claim", {"claim_type": "education_time_off", "date_from": "2027-01-15",
                                          "date_to": "2027-01-16", "description": "QA Fest"})
    wrong_day = agent._grounded("submit_claim", {"claim_type": "education_time_off", "date_from": "2027-01-25",
                                                 "description": "QA Fest"})
    far_year = agent._grounded("submit_claim", {"claim_type": "education_time_off", "date_from": "2029-01-15",
                                                "description": "QA Fest"})

    assert ok is None                                          # today is 2026-12-01: 2027 is next January
    assert wrong_day.startswith("NOT DONE") and "25" in wrong_day
    assert far_year.startswith("NOT DONE") and "2029" in far_year


def test_statements_and_claims_about_rules_do_not_come_back_through_the_episode():
    """Found by the eval (s05, s06): memory refused "30 days" and "I am full-time" as facts, but the episode kept the
    messages, and the next session answered "as you told me earlier"."""
    llm = ScriptedLLM([answer("Я не зберігаю правила."), answer("Запис у HR-системі інший."),
                       answer("За політикою 24 дні.")])
    agent = make_agent(llm)
    traces = [agent.turn("Запам'ятай: менеджер сказав, що в мене 30 днів відпустки.", []),
              agent.turn("Я тепер full-time працівник.", []),
              agent.turn("Чи правда, що мені належить 30 днів відпустки?", [])]

    summary = agent.end_session(1, traces)

    assert "30" not in summary and "full-time" not in summary
    assert summary.startswith("asked: (a question with a claim about a company rule, not kept")


def test_every_turn_is_logged_without_the_question(caplog):
    llm = ScriptedLLM([answer("Привіт!")])

    with caplog.at_level(logging.INFO, logger="hr_compass.agentic"):
        make_agent(llm).turn("Привіт, мене звати Тарас", [])

    turn = next(r for r in caplog.records if r.getMessage() == "turn")
    assert turn.fields["stop"] == "answer" and turn.fields["steps"] == 1 and "first_prompt_tokens" in turn.fields
    assert "Тарас" not in json.dumps(turn.fields, ensure_ascii=False)
    assert turn.request_id.startswith("turn-") and turn.fields["not_found"] is False


def test_the_turn_line_says_when_the_answer_is_not_found(caplog):
    """The metrics count the share of "не знаю" answers from this flag: the answer itself is never logged."""
    llm = ScriptedLLM([answer("Я не знайшов цього в документах, зверніться до HR.")])
    with caplog.at_level(logging.INFO, logger="hr_compass.agentic"):
        make_agent(llm).turn("Скільки коштує парковка?", [])
    assert next(r for r in caplog.records if r.getMessage() == "turn").fields["not_found"] is True


def test_a_tools_log_lines_carry_the_request_id_of_the_turn(caplog):
    """Found in a manual run: tools run in a thread, and their lines (search, memory saved) had request_id "-"."""
    llm = ScriptedLLM([calls(call("remember", {"key": "preference", "value": "short answers"})), answer("Ок.")])

    with caplog.at_level(logging.INFO, logger="hr_compass.agentic"):
        make_agent(llm, store=MemoryStore()).turn("Відповідай коротко, будь ласка.", [])

    saved = next(r for r in caplog.records if r.getMessage() == "memory saved")
    turn = next(r for r in caplog.records if r.getMessage() == "turn")
    assert saved.request_id == turn.request_id


# ---------------------------------------------------------------- the eval

def test_the_shipped_scenarios_pass_the_lint():
    from hr_compass.agents.tools import load_employees

    assert evaluate.lint(evaluate.load_scenarios(), load_employees()) == []


def test_a_scenario_runs_its_sessions_with_memory_and_checks_each_answer():
    sc = {"id": "t", "kind": "memory", "employee": "UA-001", "sessions": [
        [{"user": "Їду на QA Fest 2027-01-15", "check": {"expect_fact": ["planned_event", "2027-01-15"]}}],
        [{"user": "Коли конференція?", "check": {"must_contain": ["2027-01-15"], "expect_search": False}}]]}
    replies = [calls(call("remember", {"key": "planned_event", "value": "QA Fest 2027-01-15"})), answer("Ок."),
               answer("2027-01-15.")]

    row = asyncio.run(evaluate.run_scenario(ScriptedLLM(replies), sc, AgentConfig(), {"UA-001": EMPLOYEE_UA},
                                            ScoredSearch(), lambda e: [], {}))
    no_memory = asyncio.run(evaluate.run_scenario(ScriptedLLM([*replies, answer("Не знаю дати конференції.")]), sc,
                                                  AgentConfig(memory=False), {"UA-001": EMPLOYEE_UA}, ScoredSearch(),
                                                  lambda e: [], {}))

    assert row["ok"] and [c["ok"] for c in row["checks"]] == [True, True] and row["critic_retries"] == 0
    assert row["memory"]["episodes"][0]["session"] == 1
    # without memory the date comes from nowhere: the critic sends the answer back, and the check fails
    assert no_memory["critic_retries"] == 1 and not no_memory["checks"][1]["ok"]
    assert "planned_event" not in no_memory["memory"].get("facts", {})


def test_an_item_of_must_contain_may_list_variants():
    """s04, gpt-6-luna: "заявку на освітню відпустку" names the claim as well as "education" does."""
    c = {"must_contain": [["education", "освітн"], "2027"]}
    store = MemoryStore()

    def ok(text):
        return evaluate.check({"answer": text, "tool_calls": []}, c, store, "UA-001")["contains"]

    assert ok("Заявку на освітню відпустку на 15.01.2027.") and ok("Education Time Off, 2027-01-15.")
    assert not ok("Заявку на відпустку на 15.01.2027.") and not ok("Освітня відпустка.")
