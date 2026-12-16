"""The streamed chat completion: text pieces as they arrive, tool calls from their deltas, comments skipped, retries
only before the first piece, an error in the middle of the stream; and the fallback chain of AsyncToolLLM on top."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from hr_compass.agents.loop import AsyncToolLLM
from hr_compass.shared import openrouter
from hr_compass.shared.llm import LLMError
from hr_compass.shared.openrouter import OpenRouterClient, OpenRouterError
from hr_compass.shared.settings import FallbackConfig, RetryConfig, Settings


def settings(**overrides) -> Settings:
    return Settings(**{"api_key": "test-key", "retry": RetryConfig(max_retries=2),
                       "fallback": FallbackConfig(models=()), **overrides})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def instant(delay: float) -> None:
        return None

    monkeypatch.setattr(openrouter.asyncio, "sleep", instant)


def sse(*chunks: dict | str) -> bytes:
    """An SSE body: dicts become "data: {json}", strings are sent as they are (comments, [DONE])."""
    lines = [c if isinstance(c, str) else f"data: {json.dumps(c)}" for c in chunks]
    return ("\n\n".join(lines) + "\n\n").encode()


def delta(content: str | None = None, tool_calls: list | None = None, finish: str | None = None) -> dict:
    d: dict = {}
    if content is not None:
        d["content"] = content
    if tool_calls is not None:
        d["tool_calls"] = tool_calls
    return {"model": "m", "choices": [{"delta": d, "finish_reason": finish}]}


USAGE = {"model": "m", "choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.0002}}


def stream(s: Settings, handler, tokens: list[str]):
    async def on_token(text: str) -> None:
        tokens.append(text)

    async def go():
        async with OpenRouterClient(s, transport=httpx.MockTransport(handler)) as client:
            return await client.stream_with_tools([{"role": "user", "content": "hi"}], [], model="m",
                                                  on_token=on_token)
    return asyncio.run(go())


def test_text_comes_in_pieces_comments_are_skipped_and_usage_is_kept():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse(": OPENROUTER PROCESSING", delta("24 кален"), delta("дарні дні"),
                                               delta(finish="stop"), USAGE, "data: [DONE]"))

    tokens: list[str] = []
    result = stream(settings(), handler, tokens)

    assert tokens == ["24 кален", "дарні дні"] and result.text == "24 календарні дні"
    assert (result.prompt_tokens, result.completion_tokens, result.cost_usd) == (12, 3, 0.0002)
    assert seen["body"]["stream"] is True and seen["body"]["usage"] == {"include": True}


def test_tool_calls_are_assembled_from_their_deltas():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse(
            delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "search_docs", "arguments": '{"que'}}]),
            delta(tool_calls=[{"index": 0, "function": {"arguments": 'ry": "vacation"}'}}]),
            delta(finish="tool_calls"), "data: [DONE]"))

    tokens: list[str] = []
    result = stream(settings(), handler, tokens)

    assert tokens == [] and result.text is None
    assert result.tool_calls == (("c1", "search_docs", '{"query": "vacation"}'),)


def test_a_failure_before_the_first_piece_is_retried():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "overloaded"}})
        return httpx.Response(200, content=sse(delta("ok"), delta(finish="stop"), "data: [DONE]"))

    tokens: list[str] = []
    assert stream(settings(), handler, tokens).text == "ok" and calls["n"] == 2 and tokens == ["ok"]


def test_an_error_in_the_middle_of_the_stream_is_not_retried():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=sse(delta("Почат"), {"error": {"code": 502, "message": "provider down"}}))

    tokens: list[str] = []
    with pytest.raises(OpenRouterError, match="provider down"):
        stream(settings(), handler, tokens)
    assert calls["n"] == 1 and tokens == ["Почат"]   # the user saw it: a repeat would show it twice


def test_a_stream_that_stops_without_an_end_is_an_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse(delta("half")))

    with pytest.raises(OpenRouterError, match="ended before"):
        stream(settings(), handler, [])


def test_a_request_error_is_not_retried():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    with pytest.raises(OpenRouterError) as e:
        stream(settings(), handler, [])
    assert e.value.status_code == 400 and calls["n"] == 1


# ---------------------------------------------------------------- AsyncToolLLM: the fallback chain


def chat(s: Settings, handler, *, stream_tokens: list[str] | None = None):
    async def on_token(text: str) -> None:
        stream_tokens.append(text)    # type: ignore[union-attr]

    async def go():
        async with OpenRouterClient(s, transport=httpx.MockTransport(handler)) as client:
            llm = AsyncToolLLM(s, client)
            return await llm.chat([{"role": "user", "content": "hi"}], [],
                                  on_token=on_token if stream_tokens is not None else None)
    return asyncio.run(go())


def by_model(answers: dict[str, httpx.Response | bytes]):
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        seen.append(model)
        a = answers[model]
        return a if isinstance(a, httpx.Response) else httpx.Response(200, content=a)
    return handler, seen


def test_the_next_model_answers_when_the_main_one_gives_up():
    s = settings(model="main", retry=RetryConfig(max_retries=0), fallback=FallbackConfig(models=("backup",)))
    handler, seen = by_model({"main": httpx.Response(503, json={"error": {"message": "down"}}),
                              "backup": httpx.Response(200, json={
                                  "model": "backup", "choices": [{"message": {"content": "ok"},
                                                                  "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 5, "completion_tokens": 1, "cost": 0.0001}})})

    reply = chat(s, handler)

    assert (reply.content, reply.model, reply.usd) == ("ok", "backup", 0.0001) and seen == ["main", "backup"]


OK = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


def chats(s: Settings, handler, clock: Clock, pauses: list[float]) -> None:
    """One chat per pause (seconds before it), on one AsyncToolLLM, as the steps and the requests of one process."""
    async def go():
        async with OpenRouterClient(s, transport=httpx.MockTransport(handler)) as client:
            llm = AsyncToolLLM(s, client, clock=clock)
            for pause in pauses:
                clock.now += pause
                assert (await llm.chat([{"role": "user", "content": "hi"}], [])).content == "ok"
    asyncio.run(go())


def test_a_model_that_gave_up_is_not_asked_again_until_its_cooldown_ends():
    s = settings(model="main", fallback=FallbackConfig(models=("backup",), cooldown_s=60))
    answers = {"main": httpx.Response(503, json={"error": {"message": "down"}}),
               "backup": httpx.Response(200, json=OK)}
    handler, seen = by_model(answers)

    chats(s, handler, Clock(), [0, 5, 5])
    assert seen == ["main"] * 3 + ["backup"] * 3         # the retries of the main model are paid once, not per step

    seen.clear()
    chats(s, handler, Clock(), [0, 61])
    assert seen == (["main"] * 3 + ["backup"]) * 2       # after the cooldown it gets another chance


def test_the_main_model_is_back_after_it_recovers():
    s = settings(model="main", retry=RetryConfig(max_retries=0), fallback=FallbackConfig(models=("backup",)))
    replies = [httpx.Response(503, json={"error": {"message": "down"}}), httpx.Response(200, json=OK),
               httpx.Response(200, json=OK)]
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["model"])
        return replies.pop(0) if seen[-1] == "main" else httpx.Response(200, json=OK)

    chats(s, handler, Clock(), [0, 61, 1])
    assert seen == ["main", "backup", "main", "main"]


def test_a_paused_model_is_the_last_resort_when_the_backup_fails_too():
    s = settings(model="main", retry=RetryConfig(max_retries=0), fallback=FallbackConfig(models=("backup",)))
    down = httpx.Response(503, json={"error": {"message": "down"}})
    replies = {"main": [down, httpx.Response(200, json=OK)], "backup": [httpx.Response(200, json=OK), down]}
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["model"])
        return replies[seen[-1]].pop(0)

    chats(s, handler, Clock(), [0, 1])
    assert seen == ["main", "backup", "backup", "main"]


def test_a_request_the_model_cannot_take_does_not_put_it_aside():
    s = settings(model="main", fallback=FallbackConfig(models=("backup",)))
    handler, seen = by_model({"main": httpx.Response(413, json={"error": {"message": "too long"}}),
                              "backup": httpx.Response(200, json=OK)})

    chats(s, handler, Clock(), [0, 1])
    assert seen == ["main", "backup"] * 2


def test_every_answer_of_a_backup_is_logged_for_the_alert(caplog):
    s = settings(model="main", retry=RetryConfig(max_retries=0), fallback=FallbackConfig(models=("backup",)))
    handler, _ = by_model({"main": httpx.Response(503, json={"error": {"message": "down"}}),
                           "backup": httpx.Response(200, json=OK)})
    with caplog.at_level("WARNING"):
        chats(s, handler, Clock(), [0, 1, 1])
    assert [r.getMessage() for r in caplog.records].count("fallback model answered") == 3


def test_a_key_or_payment_error_is_not_fallen_back_on():
    s = settings(model="main", fallback=FallbackConfig(models=("backup",)))
    handler, seen = by_model({"main": httpx.Response(402, json={"error": {"message": "no credits"}})})

    with pytest.raises(LLMError, match="no credits"):
        chat(s, handler)
    assert seen == ["main"]


def test_a_stream_broken_after_the_first_words_is_not_fallen_back_on():
    s = settings(model="main", fallback=FallbackConfig(models=("backup",)))
    handler, seen = by_model({"main": sse(delta("Почат"), {"error": {"code": 502, "message": "gone"}})})

    tokens: list[str] = []
    with pytest.raises(LLMError):
        chat(s, handler, stream_tokens=tokens)
    assert seen == ["main"] and tokens == ["Почат"]


def test_cached_prompt_tokens_are_read_from_the_usage():
    usage = {"model": "m", "choices": [], "usage": {"prompt_tokens": 3000, "completion_tokens": 3, "cost": 0.0002,
                                                    "prompt_tokens_details": {"cached_tokens": 2048}}}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=sse(delta("ok"), delta(finish="stop"), usage, "data: [DONE]"))

    assert stream(settings(), handler, []).cached_tokens == 2048
    assert stream(settings(), lambda r: httpx.Response(200, content=sse(delta("ok"), delta(finish="stop"), USAGE,
                                                                         "data: [DONE]")), []).cached_tokens is None


def test_the_plain_tool_call_reads_cached_tokens_too():
    body = {"model": "m", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1500, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 1024}}}

    async def go():
        transport = httpx.MockTransport(lambda r: httpx.Response(200, json=body))
        async with OpenRouterClient(settings(), transport=transport) as client:
            return await client.complete_with_tools([{"role": "user", "content": "hi"}], [], model="m")

    assert asyncio.run(go()).cached_tokens == 1024
