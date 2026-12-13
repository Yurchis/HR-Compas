"""PII through the API: the model gets masks, the employee gets the real values (in the answer and in the stream,
where a placeholder may arrive in pieces), and Redis keeps none of them: conversations, jobs, memory and the cache
hold "<PHONE>" or nothing."""

from __future__ import annotations

import json

import pytest

from hr_compass.api.worker import answer_batch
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
    assert conv["turns"] == [{"question": "Мій ІПН <TAXID>, телефон <PHONE>. Скільки днів відпустки?",
                              "answer": "Номер <PHONE> є у профілі. 24 календарні дні [UA/vacation.pdf#0]."}]


async def dump_redis(redis) -> str:
    """Every value of every key, whatever its type: what a stolen dump or AOF file would show."""
    out = []
    async for key in redis.scan_iter("*"):
        kind = await redis.type(key)
        value = {"string": redis.get, "hash": redis.hgetall, "set": redis.smembers}.get(kind)
        if value is not None:
            out.append(json.dumps(await value(key), ensure_ascii=False, default=list))
        elif kind == "zset":
            out.append(json.dumps(await redis.zrange(key, 0, -1), ensure_ascii=False))
        elif kind == "list":
            out.append(json.dumps(await redis.lrange(key, 0, -1), ensure_ascii=False))
    return "\n".join(out)


async def test_no_personal_data_is_left_anywhere_in_redis(api):
    search = call("search_docs", {"query": "paid vacation days per year"})
    remember = call("remember", {"key": "preference", "value": "дзвоніть на <PHONE_1>"})
    api.script(calls(remember, search), answer(REPLY), calls(search), answer(REPLY), calls(search), answer(REPLY))

    first = (await api.client.post("/v1/ask", json={"question": QUESTION}, headers=UA)).json()   # remember refused
    await api.client.post("/v1/feedback", json={"rating": "down", "comment": f"Не пиши {PHONE} у відповідях"},
                          headers=UA)
    await api.client.post(f"/v1/conversations/{first['conversation_id']}/end", headers=UA)       # an episode
    kept = (await api.client.post("/v1/ask", json={"question": QUESTION}, headers=UA)).json()    # a conversation
    job = (await api.client.post("/v1/batch", json={"questions": [QUESTION]}, headers=UA)).json()
    await answer_batch({"runtime": api.rt}, job["job_id"])

    assert first["answer"] == kept["answer"] == SHOWN            # the employee still sees the real values
    kinds = {key.split(":")[1] async for key in api.redis.scan_iter("hrc:*")}
    assert {"conv", "job", "mem"} <= kinds                        # the stores were written, and checked below
    dump = await dump_redis(api.redis)
    for value in (TAXID, "123 45 67", "671234567"):
        assert value not in dump
    assert "<PHONE>" in dump and "<TAXID>" in dump
    memory = (await api.client.get("/v1/memory", headers=UA)).json()
    assert memory["facts"] == {} and memory["feedback"] == ["Не пиши <PHONE> у відповідях"]
    assert "<TAXID>" in memory["episodes"][0]["summary"]


async def test_an_answer_built_on_personal_data_is_not_cached(api):
    turn = [calls(call("search_docs", {"query": "paid vacation days per year"})), answer(REPLY)]
    api.script(*turn, *turn)

    first = (await api.client.post("/v1/ask", json={"question": QUESTION}, headers=UA)).json()
    again = (await api.client.post("/v1/ask", json={"question": QUESTION}, headers=UA)).json()

    assert first["answer"] == again["answer"] == SHOWN
    assert again["cached"] is False and api.llm.calls == 4         # the model answered twice
    assert await api.rt.redis.keys("hrc:cache:*") == []           # the phone never reached the cache


async def test_the_stream_shows_the_values_even_when_a_placeholder_is_split(api):
    head = "24 календарні дні [UA/vacation.pdf#0]. Номер "
    reply = head + "<PHONE_1>" + (" є у профілі, дякую" * 5)[:len(head)]
    assert len(head) < len(reply) // 2 < len(head) + len("<PHONE_1>")    # FakeLLM streams two halves: split inside
    api.script(calls(call("search_docs", {"query": "paid vacation days per year"})), answer(reply))

    _, events = await stream(api, {"question": QUESTION})

    tokens = [d["text"] for e, d in events if e == "token"]
    assert "".join(tokens) == events[-1][1]["answer"] == reply.replace("<PHONE_1>", PHONE)
    assert not any("<PH" in t for t in tokens)
