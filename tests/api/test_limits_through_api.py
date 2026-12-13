"""The limits of one turn hold through the API, not only in the agent: a model that keeps calling tools stops on
max_steps, an expensive one on max_usd; the employee gets a partial answer with 200, the turn is not cached, and its
cost is spent from the key's daily budget. (The rate limit and the daily budget: test_ask.py.)"""

from __future__ import annotations

import pytest

from hr_compass.agentic.agent import LIMITS
from hr_compass.api import limits
from tests.agents.scripted import answer, call, calls
from tests.api.conftest import UA

pytestmark = pytest.mark.asyncio


async def test_a_model_that_never_stops_calling_tools_stops_on_max_steps(api):
    api.script(*[calls(call("calculate", {"expression": f"{i} + 1"}, f"c{i}")) for i in range(LIMITS["max_steps"] + 2)])

    r = await api.client.post("/v1/ask", json={"question": "Порахуй щось"}, headers=UA)

    body = r.json()
    assert r.status_code == 200 and body["stop"].startswith("max_steps") and body["partial"] is True
    assert api.llm.calls == LIMITS["max_steps"] and body["answer"] and body["cached"] is False


async def test_an_expensive_turn_stops_on_max_usd_and_is_spent_from_the_budget(api):
    usd = LIMITS["max_usd"]                                      # one step already spends the turn's budget
    api.script(calls(call("calculate", {"expression": "2 + 2"}), usd=usd), answer("4", usd=usd))

    body = (await api.client.post("/v1/ask", json={"question": "Скільки буде 2 + 2?"}, headers=UA)).json()

    assert body["stop"].startswith("max_usd") and body["partial"] is True and api.llm.calls == 1
    assert await limits.spent(api.redis, "UA-001") == pytest.approx(usd)
