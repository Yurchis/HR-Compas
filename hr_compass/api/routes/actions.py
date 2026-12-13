"""The side effects the assistant prepared (an invoice, a claim): the employee looks at the exact arguments and
confirms or rejects. Confirm runs the tool from code with those arguments; a repeated confirm returns the same
record (the tools' idempotency ledger)."""

from __future__ import annotations

from fastapi import APIRouter

from hr_compass.api.deps import Service, Who
from hr_compass.api.errors import ERROR_RESPONSES, ErrorBody
from hr_compass.api.schemas import ActionOut
from hr_compass.api.service import action_out

router = APIRouter(prefix="/v1/actions", tags=["actions"], responses=ERROR_RESPONSES)


@router.get("/{action_id}", response_model=ActionOut)
async def get_action(action_id: str, who: Who, service: Service) -> ActionOut:
    return action_out(await service.rt.actions.get(action_id, who.employee_id))


@router.post("/{action_id}/confirm", response_model=ActionOut,
             responses={409: {"model": ErrorBody, "description": "The action was rejected"}})
async def confirm(action_id: str, who: Who, service: Service) -> ActionOut:
    return await service.confirm(who, action_id)


@router.post("/{action_id}/reject", response_model=ActionOut)
async def reject(action_id: str, who: Who, service: Service) -> ActionOut:
    return await service.reject(who, action_id)
