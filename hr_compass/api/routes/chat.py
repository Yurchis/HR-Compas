"""Asking the assistant: a JSON answer, or the same turn as a stream of Server-Sent Events; the conversations.

The stream (POST /v1/ask/stream, text/event-stream; the UI reads it with fetch + a ReadableStream, because the
browser's EventSource can only GET):

    event: start     data: {"conversation_id": "..."}                       as soon as the conversation is known
    event: progress  data: {"stage": "model", "step": 1}                    a model call starts
                     data: {"stage": "tool", "name": "search_docs", "status": "ok"}
                     data: {"stage": "critic"}                              the answer was sent back for a fix
    event: token     data: {"text": "..."}                                  a piece of the answer
    event: reset     data: {"reason": "tool_calls" | "critic" | "guard" | "llm_error"}   forget the tokens shown so far
    event: done      data: {AskOut}                                         the final answer: show this one
    event: error     data: {"error": {"code", "message", "request_id"}}     the status is already 200

A request that fails its checks (key, limits, schema) gets its error status before the stream starts. When the
client goes away, the turn is cancelled: the model stream is closed (the providers that support it stop
generating), the employee's memory lock is released, and nothing is saved for the cut turn.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse, ServerSentEvent

from hr_compass.api.deps import Limited, Service, Who
from hr_compass.api.errors import ERROR_RESPONSES, ApiError, error_body
from hr_compass.api.schemas import AskIn, AskOut, ConversationOut, ConversationSummary, EndOut, Turn
from hr_compass.api.service import StreamEvents

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["chat"], responses=ERROR_RESPONSES)


@router.post("/ask", response_model=AskOut)
async def ask(body: AskIn, who: Limited, service: Service) -> AskOut:
    """One turn of the conversation; pass the conversation_id of the answer to continue it."""
    return await service.ask(who, body.question, body.conversation_id)


class QueueEvents(StreamEvents):
    """The turn's events as SSE events in a queue; None ends the stream."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[ServerSentEvent | None] = asyncio.Queue()

    async def put(self, event: str, data: Any) -> None:
        await self.queue.put(ServerSentEvent(event=event, data=data))

    async def start(self, conversation_id: str) -> None:
        await self.put("start", {"conversation_id": conversation_id})

    async def progress(self, stage: str, data: dict[str, Any]) -> None:
        await self.put("progress", {"stage": stage, **data})

    async def token(self, text: str) -> None:
        await self.put("token", {"text": text})

    async def reset(self, reason: str) -> None:
        await self.put("reset", {"reason": reason})


@router.post("/ask/stream", response_class=EventSourceResponse,
             responses={200: {"description": "start, progress, token, reset, done | error (see the module doc)"}})
async def ask_stream(body: AskIn, who: Limited, service: Service) -> AsyncIterator[ServerSentEvent]:
    """The same turn as POST /v1/ask, streamed: progress, the answer's tokens as they come, then `done`."""
    events = QueueEvents()

    async def run() -> None:
        try:
            out = await service.ask(who, body.question, body.conversation_id, events)
            await events.put("done", out.model_dump(mode="json"))
        except ApiError as e:
            await events.put("error", e.body())
        except Exception:
            logger.exception("stream failed")
            await events.put("error", error_body("internal", "Internal error; quote the request_id when reporting "
                                                 "it."))
        finally:
            await events.queue.put(None)

    task = asyncio.create_task(run())
    try:
        while (event := await events.queue.get()) is not None:
            yield event
    finally:
        if not task.done():
            task.cancel()
            logger.info("client disconnected, the turn is cancelled")


@router.get("/conversations", response_model=list[ConversationSummary])
async def conversations(who: Who, service: Service) -> list[ConversationSummary]:
    """The employee's open conversations, newest first."""
    return [ConversationSummary(conversation_id=c.id, title=c.title, updated=c.updated)
            for c in await service.rt.conversations.list(who.employee_id)]


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
async def conversation(conversation_id: str, who: Who, service: Service) -> ConversationOut:
    c = await service.rt.conversations.get(conversation_id, who.employee_id)
    turns = [Turn(question=t["question"], answer=t["answer"]) for t in c.traces if t.get("stop") != "action"]
    return ConversationOut(conversation_id=c.id, session=c.session, title=c.title, turns=turns, created=c.created,
                           updated=c.updated)


@router.post("/conversations/{conversation_id}/end", response_model=EndOut)
async def end(conversation_id: str, who: Who, service: Service) -> EndOut:
    """Close the conversation: a short summary of it goes to the employee's memory for the next ones."""
    return EndOut(conversation_id=conversation_id, episode=await service.end(who, conversation_id))
