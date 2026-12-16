"""POST /v1/ask and the checks around it: the key, the schema, the cache, the limits, the model failing, the error
shape, the request id and the access log."""

from __future__ import annotations

import logging

import pytest

from hr_compass.api.deps import get_service
from hr_compass.shared.llm import LLMError
from hr_compass.shared.logging import context_filter
from tests.agents.scripted import answer, call, calls
from tests.api.conftest import CR, UA

pytestmark = pytest.mark.asyncio

SEARCH = calls(call("search_docs", {"query": "paid vacation days per year"}))
CITED = "24 календарні дні [UA/vacation.pdf#0]."


def vacation_turn():
    return [calls(call("search_docs", {"query": "paid vacation days per year"})), answer(CITED)]


async def test_health_and_ready(api):
    assert (await api.client.get("/health")).json() == {"status": "ok"}
    ready = await api.client.get("/ready")
    assert ready.status_code == 200 and ready.json()["redis"] is True and ready.json()["index_chunks"] == 3


async def test_an_answer_with_citations_usage_and_a_conversation(api):
    api.script(*vacation_turn())

    r = await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)

    body = r.json()
    assert r.status_code == 200 and body["answer"] == CITED and body["cached"] is False and body["stop"] == "answer"
    assert body["citations"] == [{"chunk_id": "UA/vacation.pdf#0", "title": "Paid Vacation"}]
    assert body["usage"] == {"tokens_in": 200, "tokens_cached": 0, "tokens_out": 20, "usd": 0.002}
    assert body["model"] == "fake/model"
    assert r.headers["X-Request-ID"] == body["request_id"]
    conv = (await api.client.get(f"/v1/conversations/{body['conversation_id']}", headers=UA)).json()
    assert conv["turns"] == [{"question": "Скільки днів відпустки?", "answer": CITED}] and conv["session"] == 1


async def test_the_answer_says_how_the_turn_went_without_any_text(api):
    api.script(*vacation_turn())
    question = "Скільки днів відпустки?"

    body = (await api.client.post("/v1/ask", json={"question": question}, headers=UA)).json()

    trace = body["trace"]
    assert trace["model_calls"] == 2 and trace["searches"] == 1 and trace["retrieved"] >= 1
    assert trace["tool_calls"] == [{"name": "search_docs", "status": "ok", "step": 1}]
    llm = [s for s in trace["spans"] if s["stage"] == "llm"]
    assert [(s["step"], s["model"], s["tokens_in"], s["tokens_out"]) for s in llm] == [
        (1, "fake/model", 100, 10), (2, "fake/model", 100, 10)]
    assert {"guard_in", "context", "tool:search_docs", "critic"} <= {s["stage"] for s in trace["spans"]}
    assert all(s["ms"] >= 0 and s["at_ms"] >= 0 for s in trace["spans"]) and trace["seconds"] >= 0
    dumped = str(trace)
    assert question not in dumped and "paid vacation days" not in dumped and "календарні" not in dumped


async def test_an_answer_from_the_cache_has_no_trace(api):
    api.script(*vacation_turn())
    await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)

    again = (await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)).json()

    assert again["cached"] is True and again["trace"] is None


async def test_a_follow_up_continues_the_conversation_with_its_history(api):
    api.script(*vacation_turn(), *vacation_turn())
    first = (await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)).json()

    second = await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?",
                                                    "conversation_id": first["conversation_id"]}, headers=UA)

    assert second.status_code == 200 and second.json()["conversation_id"] == first["conversation_id"]
    assert second.json()["cached"] is False and api.llm.calls == 4      # a follow-up never comes from the cache
    history = (await api.rt.conversations.get(first["conversation_id"], "UA-001")).history
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    listed = (await api.client.get("/v1/conversations", headers=UA)).json()
    assert [c["conversation_id"] for c in listed] == [first["conversation_id"]]


async def test_the_same_first_question_comes_from_the_cache_without_the_model(api):
    api.script(*vacation_turn())
    first = (await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)).json()

    again = (await api.client.post("/v1/ask", json={"question": "  Скільки   днів відпустки? "}, headers=UA)).json()

    assert again["cached"] is True and again["answer"] == first["answer"] and api.llm.calls == 2
    assert again["citations"] == first["citations"] and again["usage"]["usd"] == 0.0
    assert again["conversation_id"] != first["conversation_id"]       # a new conversation, served from the cache


async def test_the_cache_is_personal(api):
    api.script(default=answer("Привіт! Чим допомогти?"))
    await api.client.post("/v1/ask", json={"question": "Привіт"}, headers=UA)

    other = (await api.client.post("/v1/ask", json={"question": "Привіт"}, headers=CR)).json()

    assert other["cached"] is False and api.llm.calls == 2


async def test_the_user_comes_with_the_request_and_no_key_is_needed(api):
    no_user = await api.client.get("/v1/me")
    unknown = await api.client.get("/v1/me", headers={"X-User-Id": "XX-999"})
    cr = await api.client.get("/v1/me", headers=CR)

    assert no_user.status_code == 422 and no_user.json()["error"]["code"] == "invalid_request"
    assert no_user.json()["error"]["request_id"] == no_user.headers["X-Request-ID"]
    assert unknown.status_code == 404 and unknown.json()["error"]["message"] == "Unknown user XX-999."
    assert cr.status_code == 200 and cr.json()["profile"]["employee_id"] == "CR-001"
    assert [k async for k in api.redis.scan_iter("hrc:rl:*")] == [] and api.llm.calls == 0


async def test_swagger_shows_the_user_header_with_the_demo_employees(api):
    spec = (await api.client.get("/openapi.json")).json()

    [user] = [p for p in spec["paths"]["/v1/ask"]["post"]["parameters"] if p["name"] == "X-User-Id"]
    assert user["in"] == "header" and user["required"] is True and "UA-001" in user["description"]
    assert set(user["examples"]) == {"UA-001", "US-001", "CR-001"}
    assert "securitySchemes" not in spec.get("components", {})                 # open: no Authorize


@pytest.mark.parametrize("body",[{"question": ""}, {}, {"question": "Привіт", "conversation_id": "not-an-id"},
                                  {"question": "x" * 2001}])
async def test_a_bad_request_is_422_and_the_model_is_not_called(api, body):
    r = await api.client.post("/v1/ask", json=body, headers=UA)

    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_request" and api.llm.calls == 0


async def test_someone_elses_conversation_is_not_found(api):
    api.script(*vacation_turn())
    mine = (await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)).json()

    r = await api.client.post("/v1/ask", json={"question": "Що там?", "conversation_id": mine["conversation_id"]},
                              headers=CR)

    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"
    assert (await api.client.get(f"/v1/conversations/{mine['conversation_id']}", headers=CR)).status_code == 404


@pytest.mark.parametrize("api_settings", [{"rate_per_minute": 2}])
async def test_the_rate_limit_answers_429_with_retry_after(api):
    api.script(default=answer("Привіт! Чим допомогти?"))
    codes = [(await api.client.post("/v1/ask", json={"question": f"Привіт {i}"}, headers=UA)) for i in range(3)]

    assert [r.status_code for r in codes] == [200, 200, 429]
    assert codes[2].json()["error"]["code"] == "rate_limited" and 1 <= int(codes[2].headers["Retry-After"]) <= 60
    assert (await api.client.post("/v1/ask", json={"question": "Привіт"}, headers=CR)).status_code == 200  # per key


@pytest.mark.parametrize("api_settings", [{"daily_budget_usd": 0.0015}])
async def test_the_daily_budget_stops_the_key_until_midnight(api):
    api.script(*vacation_turn())                       # 2 model calls x $0.001 = $0.002 > $0.0015
    assert (await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)).status_code \
        == 200

    r = await api.client.post("/v1/ask", json={"question": "Скільки лікарняних?"}, headers=UA)

    assert r.status_code == 429 and r.json()["error"]["code"] == "budget_exceeded" and api.llm.calls == 2
    assert int(r.headers["Retry-After"]) > 0
    me = (await api.client.get("/v1/me", headers=UA)).json()
    assert me["budget"]["spent_usd"] == 0.002 and me["profile"]["employee_id"] == "UA-001"


async def test_the_model_failing_is_502_and_the_error_is_not_cached(api):
    api.script(LLMError(["fake/model: HTTP 503: down"]), *vacation_turn())

    failed = await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)
    retried = await api.client.post("/v1/ask", json={"question": "Скільки днів відпустки?"}, headers=UA)

    assert failed.status_code == 502 and failed.json()["error"]["code"] == "model_unavailable"
    assert retried.status_code == 200 and retried.json()["cached"] is False and api.llm.calls == 3
    assert (await api.client.get("/v1/conversations", headers=UA)).json().__len__() == 1   # the failed one: not kept


async def test_an_unexpected_error_is_500_without_the_traceback(api, caplog):
    def broken():
        raise RuntimeError("secret internals")

    api.app.dependency_overrides[get_service] = broken
    with caplog.at_level(logging.ERROR, logger="hr_compass"):
        r = await api.client.post("/v1/ask", json={"question": "Привіт"}, headers=UA)

    assert r.status_code == 500 and r.json()["error"]["code"] == "internal" and "secret" not in r.text
    assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]
    assert any(rec.exc_info for rec in caplog.records)          # the traceback is in the log


async def test_redis_down_is_503(api):
    import fakeredis

    server = fakeredis.FakeServer()
    server.connected = False
    api.rt.redis = fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    api.app.dependency_overrides.clear()     # get_redis reads the runtime again; the model is not reached anyway

    r = await api.client.post("/v1/ask", json={"question": "Привіт"}, headers=UA)

    assert r.status_code == 503 and r.json()["error"]["code"] == "dependency_unavailable"


async def test_the_request_id_of_the_client_is_kept_and_every_request_is_logged(api, caplog):
    caplog.handler.addFilter(context_filter())
    api.script(answer("Привіт! Чим допомогти?"))
    with caplog.at_level(logging.INFO, logger="hr_compass"):
        r = await api.client.post("/v1/ask", json={"question": "Привіт"}, headers={**UA, "X-Request-ID": "ui-42"})

    assert r.headers["X-Request-ID"] == "ui-42" and r.json()["request_id"] == "ui-42"
    line = next(rec for rec in caplog.records if rec.getMessage() == "request")
    assert line.request_id == "ui-42"
    assert {k: line.fields[k] for k in ("method", "route", "status", "employee", "cached")} == {
        "method": "POST", "route": "/v1/ask", "status": 200, "employee": "UA-001", "cached": False}
    assert "Привіт" not in str(line.fields)                        # no question texts in the access log
    turn = next(rec for rec in caplog.records if rec.getMessage() == "turn")
    assert turn.request_id == "ui-42"                               # the agent's lines carry it too


async def test_cors_lets_the_ui_read_the_request_id(api):
    r = await api.client.options("/v1/ask", headers={"Origin": "http://localhost:5173",
                                                     "Access-Control-Request-Method": "POST",
                                                     "Access-Control-Request-Headers": "x-user-id,content-type"})

    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "http://localhost:5173"
    got = await api.client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert "x-request-id" in got.headers["access-control-expose-headers"].lower()
