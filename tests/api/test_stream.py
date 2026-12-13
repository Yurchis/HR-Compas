"""POST /v1/ask/stream: the SSE events in order, the tokens adding up to the final answer, a reset when the critic
sends an answer back, an error event after the 200, and the checks before the stream starts."""

from __future__ import annotations

import json

import pytest

from hr_compass.shared.llm import LLMError
from tests.agents.scripted import answer, call, calls
from tests.api.conftest import UA

pytestmark = pytest.mark.asyncio

CITED = "24 календарні дні [UA/vacation.pdf#0]."


def parse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        name, data = None, []
        for line in block.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].strip())
        if name:
            events.append((name, json.loads("\n".join(data))))
    return events


async def stream(api, body: dict, headers=UA):
    r = await api.client.post("/v1/ask/stream", json=body, headers=headers)
    return r, parse(r.text)


async def test_the_events_come_in_order_and_the_tokens_make_the_answer(api):
    api.script(calls(call("search_docs", {"query": "paid vacation days per year"})), answer(CITED))

    r, events = await stream(api, {"question": "Скільки днів відпустки?"})

    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    names = [e for e, _ in events]
    assert names == ["start", "progress", "progress", "progress", "token", "token", "done"]
    assert events[2][1] == {"stage": "tool", "name": "search_docs", "status": "ok"}
    done = events[-1][1]
    assert "".join(d["text"] for e, d in events if e == "token") == done["answer"] == CITED
    assert events[0][1]["conversation_id"] == done["conversation_id"] and done["citations"][0]["title"]


async def test_a_reset_tells_the_ui_to_drop_an_answer_the_critic_sent_back(api):
    api.script(answer("Вам належить 30 днів відпустки."),
               calls(call("search_docs", {"query": "paid vacation days per year"})), answer(CITED))

    _, events = await stream(api, {"question": "Скільки днів відпустки?"})

    names = [e for e, _ in events]
    reset = names.index("reset")
    assert events[reset][1] == {"reason": "critic"}
    assert "".join(d["text"] for e, d in events[reset:] if e == "token") == events[-1][1]["answer"] == CITED


async def test_a_failure_after_the_200_is_an_error_event(api):
    api.script(LLMError(["fake/model: HTTP 503"]))

    r, events = await stream(api, {"question": "Привіт"})

    assert r.status_code == 200 and [e for e, _ in events] == ["start", "progress", "error"]
    assert events[-1][1]["error"]["code"] == "model_unavailable" and events[-1][1]["error"]["request_id"]


async def test_a_cached_answer_streams_as_one_token(api):
    api.script(calls(call("search_docs", {"query": "paid vacation days per year"})), answer(CITED))
    await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)

    _, events = await stream(api, {"question": "Скільки днів відпустки?"})

    assert [e for e, _ in events] == ["start", "token", "done"] and events[-1][1]["cached"] is True


async def test_the_checks_answer_with_their_status_before_the_stream(api):
    r = await api.client.post("/v1/ask/stream", json={"question": "Привіт"})
    bad = await api.client.post("/v1/ask/stream", json={"question": ""}, headers=UA)

    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request"
    assert bad.status_code == 422 and api.llm.calls == 0
