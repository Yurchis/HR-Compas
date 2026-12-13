"""What the assistant remembers about the employee, their feedback, and "forget me"."""

from __future__ import annotations

from fastapi import APIRouter

from hr_compass.api.deps import Service, Who
from hr_compass.api.errors import ERROR_RESPONSES
from hr_compass.api.middleware import note
from hr_compass.api.schemas import FeedbackIn, FeedbackOut, ForgetOut, MemoryOut

router = APIRouter(prefix="/v1", tags=["memory"], responses=ERROR_RESPONSES)


@router.get("/memory", response_model=MemoryOut)
async def memory(who: Who, service: Service) -> MemoryOut:
    store = await service.rt.memory.snapshot(who.employee_id)
    record = store.data.get(who.employee_id, {})
    return MemoryOut(facts=record.get("facts", {}), feedback=record.get("feedback", []),
                     episodes=record.get("episodes", []))


@router.delete("/memory", response_model=ForgetOut)
async def forget(who: Who, service: Service) -> ForgetOut:
    """Forget everything about the employee: facts, feedback rules, episodes and the open conversations."""
    async with service.rt.memory.open(who.employee_id) as store:
        had = store.forget(who.employee_id)
        deleted = await service.rt.conversations.delete_all(who.employee_id)
    note(forgotten=had, conversations=deleted)
    return ForgetOut(forgotten=had, conversations_deleted=deleted)


@router.post("/feedback", response_model=FeedbackOut)
async def feedback(body: FeedbackIn, who: Who, service: Service) -> FeedbackOut:
    """A thumbs up or down on the last answer; a thumbs-down with a comment becomes a rule for future answers."""
    async with service.rt.memory.open(who.employee_id) as store:
        stored = store.record_feedback(who.employee_id, body.rating, body.comment)
    return FeedbackOut(stored_rule=stored)
