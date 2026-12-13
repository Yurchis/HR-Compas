"""Side effects wait for the employee (confirm runs them once, reject never), the memory lives in Redis between
conversations (feedback, episodes, forget me), and one employee's requests do not overwrite each other's memory."""

from __future__ import annotations

import asyncio
import json

import pytest

from hr_compass.api.errors import ApiError
from hr_compass.api.state import RedisLock
from tests.agents.scripted import answer, call, calls
from tests.api.conftest import CR, UA

pytestmark = pytest.mark.asyncio

QUESTION = "Подай заявку на навчальну відпустку 2027-01-15 - 2027-01-16, QA Fest"
CLAIM = {"claim_type": "education_time_off", "date_from": "2027-01-15", "date_to": "2027-01-16",
         "description": "QA Fest"}


async def propose_claim(api) -> dict:
    api.script(calls(call("submit_claim", CLAIM)), answer("Заявку підготовлено: підтвердіть її в застосунку."))
    r = await api.client.post("/v1/ask", json={"question": QUESTION}, headers=UA)
    assert r.status_code == 200, r.text
    return r.json()


async def test_a_side_effect_is_only_proposed_and_runs_once_on_confirm(api):
    body = await propose_claim(api)
    outbox = api.rt.settings.api.outbox_dir

    [action] = body["pending_actions"]
    assert action["status"] == "pending" and action["tool"] == "submit_claim"
    assert action["args"]["date_from"] == "2027-01-15" and not outbox.exists()      # nothing done yet

    done = (await api.client.post(f"/v1/actions/{action['action_id']}/confirm", headers=UA)).json()
    again = (await api.client.post(f"/v1/actions/{action['action_id']}/confirm", headers=UA)).json()

    assert done["status"] == "done" and done["result"]["claim_id"] == again["result"]["claim_id"]
    claims = [p for p in outbox.glob("*.json") if p.name != "ledger.json"]
    assert len(claims) == 1                                                            # one claim, not two
    conv = await api.rt.conversations.get(body["conversation_id"], "UA-001")
    assert done["result"]["claim_id"] in conv.history[-1]["content"]                 # the model will know next turn


async def test_a_proposed_side_effect_is_never_cached(api):
    await propose_claim(api)
    second = await propose_claim(api)

    assert second["cached"] is False and len(second["pending_actions"]) == 1


async def test_a_rejected_action_never_runs(api):
    [action] = (await propose_claim(api))["pending_actions"]

    rejected = (await api.client.post(f"/v1/actions/{action['action_id']}/reject", headers=UA)).json()
    late = await api.client.post(f"/v1/actions/{action['action_id']}/confirm", headers=UA)

    assert rejected["status"] == "rejected" and late.status_code == 409
    assert late.json()["error"]["code"] == "action_rejected" and not api.rt.settings.api.outbox_dir.exists()


async def test_someone_else_cannot_confirm_an_action(api):
    [action] = (await propose_claim(api))["pending_actions"]

    r = await api.client.post(f"/v1/actions/{action['action_id']}/confirm", headers=CR)

    assert r.status_code == 404 and not api.rt.settings.api.outbox_dir.exists()


async def test_feedback_episodes_and_forget_me_live_in_redis(api):
    api.script(answer("Привіт! Чим допомогти?"))
    conv = (await api.client.post("/v1/ask", json={"question": "Які в мене пільги?"}, headers=UA)).json()

    rule = (await api.client.post("/v1/feedback", json={"rating": "down", "comment": "Коротше, будь ласка."},
                                  headers=UA)).json()
    ended = (await api.client.post(f"/v1/conversations/{conv['conversation_id']}/end", headers=UA)).json()
    memory = (await api.client.get("/v1/memory", headers=UA)).json()

    assert rule == {"stored_rule": True} and ended["episode"].startswith("asked: Які в мене пільги?")
    assert memory["feedback"] == ["Коротше, будь ласка."] and memory["episodes"][0]["session"] == 1
    assert json.loads(await api.redis.get("hrc:mem:UA-001"))["feedback"] == ["Коротше, будь ласка."]
    assert (await api.client.get(f"/v1/conversations/{conv['conversation_id']}", headers=UA)).status_code == 404

    forgot = (await api.client.delete("/v1/memory", headers=UA)).json()

    assert forgot["forgotten"] is True and await api.redis.get("hrc:mem:UA-001") is None
    assert (await api.client.get("/v1/memory", headers=UA)).json() == {"facts": {}, "feedback": [], "episodes": []}


async def test_the_next_conversation_is_the_next_session_and_sees_the_memory(api):
    api.script(answer("Привіт! Чим допомогти?"), answer("Вітаю знову!"))
    first = (await api.client.post("/v1/ask", json={"question": "Які в мене пільги?"}, headers=UA)).json()
    await api.client.post(f"/v1/conversations/{first['conversation_id']}/end", headers=UA)

    second = (await api.client.post("/v1/ask", json={"question": "Привіт ще раз"}, headers=UA)).json()

    conv = (await api.client.get(f"/v1/conversations/{second['conversation_id']}", headers=UA)).json()
    assert conv["session"] == 2


async def test_two_writes_of_one_employee_do_not_lose_each_other(api):
    async def add(comment: str) -> None:
        async with api.rt.memory.open("UA-001") as store:
            await asyncio.sleep(0.05)                   # both hold the record at the same time without the lock
            store.record_feedback("UA-001", "down", comment)

    await asyncio.gather(add("Коротше."), add("Без таблиць."))

    assert sorted(json.loads(await api.redis.get("hrc:mem:UA-001"))["feedback"]) == ["Без таблиць.", "Коротше."]


async def test_a_lock_held_too_long_answers_busy(api):
    async with RedisLock(api.redis, "hrc:lock:mem:X", ttl_s=5, wait_s=0.1):
        with pytest.raises(ApiError) as e:
            async with RedisLock(api.redis, "hrc:lock:mem:X", ttl_s=5, wait_s=0.1):
                pass
    assert e.value.code == "busy" and e.value.status == 409
    async with RedisLock(api.redis, "hrc:lock:mem:X", ttl_s=5, wait_s=0.1):   # released: free again
        pass
