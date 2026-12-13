"""aturn as the API uses it: streamed tokens and progress events, a reset when the streamed step turned out to call
tools or the critic sent the answer back, a side effect left PENDING for the person, the caller's request_id, and
turns of several conversations at once in one event loop."""

from __future__ import annotations

import asyncio
import logging
import time

from hr_compass.agentic.agent import TurnEvents
from hr_compass.agents import loop
from hr_compass.shared.logging import context_filter, log_context
from tests.agentic.test_agent import make_agent
from tests.agents.scripted import ScriptedLLM, answer, call, calls


class Recorder(TurnEvents):
    streaming = True

    def __init__(self) -> None:
        self.events: list[tuple] = []

    async def progress(self, stage, data):
        self.events.append(("progress", stage, data))

    async def token(self, text):
        self.events.append(("token", text))

    async def reset(self, reason):
        self.events.append(("reset", reason))


def kinds(rec: Recorder) -> list[str]:
    return [e[0] if e[0] != "progress" else f"progress:{e[1]}" for e in rec.events]


def test_the_answer_is_streamed_after_the_tool_steps():
    llm = ScriptedLLM([calls(call("search_docs", {"query": "paid vacation days per year"})),
                       answer("24 календарні дні [UA/vacation.pdf#0].")])
    rec = Recorder()

    trace = asyncio.run(make_agent(llm).aturn("Скільки днів відпустки?", [], rec))

    assert kinds(rec) == ["progress:model", "progress:tool", "progress:model", "token"]
    assert rec.events[1] == ("progress", "tool", {"name": "search_docs", "status": "ok"})   # no arguments
    assert rec.events[-1] == ("token", trace["answer"])


def test_text_streamed_in_a_step_that_calls_tools_is_reset():
    first = calls(call("search_docs", {"query": "paid vacation days per year"}))
    first.content = "Let me check the policy."
    rec = Recorder()

    asyncio.run(make_agent(ScriptedLLM([first, answer("24 календарні дні [UA/vacation.pdf#0].")]))
                .aturn("Скільки днів відпустки?", [], rec))

    assert kinds(rec)[:3] == ["progress:model", "token", "reset"] and rec.events[2] == ("reset", "tool_calls")


def test_an_answer_the_critic_sends_back_is_reset_and_streamed_again():
    llm = ScriptedLLM([answer("Вам належить 30 днів відпустки."),          # no search, a number from nowhere
                       calls(call("search_docs", {"query": "paid vacation days per year"})),
                       answer("24 календарні дні [UA/vacation.pdf#0].")])
    rec = Recorder()

    trace = asyncio.run(make_agent(llm).aturn("Скільки днів відпустки?", [], rec))

    assert ("reset", "critic") in rec.events and ("progress", "critic", {}) in rec.events
    after_reset = [e[1] for e in rec.events[rec.events.index(("reset", "critic")):] if e[0] == "token"]
    assert after_reset == [trace["answer"]] and len(trace["critic"]) == 1


def test_without_a_streaming_sink_the_model_is_not_asked_to_stream():
    seen: list = []

    class Model:
        model = "m"

        async def chat(self, messages, specs=None, on_token=None):
            seen.append(on_token)
            return answer("Привіт! Чим допомогти?")

    asyncio.run(make_agent(Model(), critic=False).aturn("Привіт", []))

    assert seen == [None]


def test_a_side_effect_waits_for_the_person_when_confirm_says_pending():
    proposed: list = []

    def confirm(name, args):
        proposed.append((name, args))
        return loop.PENDING

    llm = ScriptedLLM([calls(call("submit_claim", {"claim_type": "education_time_off", "date_from": "2027-01-15",
                                                   "date_to": "2027-01-16", "description": "QA Fest"})),
                       answer("Заявку підготовлено, підтвердіть її в застосунку.")])

    trace = asyncio.run(make_agent(llm, confirm=confirm, critic=False).aturn(
        "Подай заявку на навчальну відпустку 2027-01-15 - 2027-01-16", []))

    record = trace["tool_calls"][0]
    assert record["status"] == "blocked" and record["result"].startswith("PENDING: submit_claim did not run")
    assert proposed and proposed[0][0] == "submit_claim" and proposed[0][1]["date_from"] == "2027-01-15"


def test_the_turn_keeps_the_callers_request_id(caplog):
    caplog.handler.addFilter(context_filter())
    llm = ScriptedLLM([answer("Привіт! Чим допомогти?")])

    async def go():
        with log_context(request_id="req-123"), caplog.at_level(logging.INFO, logger="hr_compass"):
            await make_agent(llm, critic=False).aturn("Привіт", [])

    asyncio.run(go())

    turns = [r for r in caplog.records if r.getMessage() == "turn"]
    assert turns and turns[0].request_id == "req-123"


def test_turns_of_two_conversations_overlap_in_one_loop():
    """A slow model call of one conversation does not hold up the other: the event loop is never blocked."""

    class SlowModel:
        model = "m"

        async def chat(self, messages, specs=None, on_token=None):
            await asyncio.sleep(0.2)
            return answer("Привіт! Чим допомогти?")

    async def go():
        a, b = make_agent(SlowModel(), critic=False), make_agent(SlowModel(), critic=False)
        started = time.perf_counter()
        await asyncio.gather(a.aturn("Привіт", []), b.aturn("Привіт", []))
        return time.perf_counter() - started

    assert asyncio.run(go()) < 0.35
