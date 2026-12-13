"""PII through the API: the model gets masks, the employee gets the real values (in the answer and in the stream,
where a placeholder may arrive in pieces), the conversation keeps what the employee typed."""

from __future__ import annotations

import json

import pytest

from tests.agents.scripted import answer, call, calls
from tests.api.conftest import UA
from tests.api.test_stream import stream

pytestmark = pytest.mark.asyncio

TAXID, PHONE = "3012345670", "+380 67 123 45 67"
QUESTION = f"Мій ІПН {TAXID}, телефон {PHONE}. Скільки днів відпустки?"
REPLY = "Номер <PHONE_1> є у профілі. 24 календарні дні [UA/vacation.pdf#0]."
SHOWN = f"Номер {PHONE} є у профілі. 24 календарні дні [UA/vacation.pdf#0]."


def record(api) -> list:
    sent, chat = [], api.llm.chat

    async def recording(messages, specs=None, on_token=None):
        sent.append(json.dumps(messages, ensure_ascii=False))
        return await chat(messages, specs, on_token)
    api.llm.chat = recording
    return sent


async def test_ask_masks_for_the_model_and_answers_with_the_values(api):
    api.script(calls(call("search_docs", {"query": "paid vacation days per year"})), answer(REPLY))
    sent = record(api)

    body = (await api.client.post("/v1/ask", json={"question": QUESTION}, headers=UA)).json()

    assert sent and all(TAXID not in s and "123 45 67" not in s and "<TAXID_1>" in s for s in sent)
    assert body["answer"] == SHOWN
    conv = (await api.client.get(f"/v1/conversations/{body['conversation_id']}", headers=UA)).json()
    assert conv["turns"] == [{"question": QUESTION, "answer": SHOWN}]


async def test_the_stream_shows_the_values_even_when_a_placeholder_is_split(api):
    head = "24 календарні дні [UA/vacation.pdf#0]. Номер "
    reply = head + "<PHONE_1>" + (" є у профілі, дякую" * 5)[:len(head)]
    assert len(head) < len(reply) // 2 < len(head) + len("<PHONE_1>")    # FakeLLM streams two halves: split inside
    api.script(calls(call("search_docs", {"query": "paid vacation days per year"})), answer(reply))

    _, events = await stream(api, {"question": QUESTION})

    tokens = [d["text"] for e, d in events if e == "token"]
    assert "".join(tokens) == events[-1][1]["answer"] == reply.replace("<PHONE_1>", PHONE)
    assert not any("<PH" in t for t in tokens)
