"""FastAPI dependencies: everything a route needs from outside comes through Depends, so tests swap it with one
line (app.dependency_overrides[get_llm] = lambda: FakeLLM()) instead of patching modules.

Who asks: `X-User-Id`, the employee the request is for (the answers are personal). The API is open: no client
keys; the only secret is OPENROUTER_API_KEY, set at deploy. The order of the checks of a model-calling route (R1): the
user (422 / 404) -> the rate limit (429) -> the daily budget (429) -> the cache -> the model. A request for an unknown
user never touches the counters; the limits count per employee.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, Header, Request
from redis.asyncio import Redis

from hr_compass.agents import loop
from hr_compass.api import limits
from hr_compass.api.errors import ApiError
from hr_compass.api.middleware import note
from hr_compass.api.runtime import Runtime
from hr_compass.api.service import AgentService, Identity

USER_ID = Header(
    alias="X-User-Id", pattern=r"^[A-Za-z0-9_-]{1,32}$",
    description="The employee the request is for (an id of the HRIS). Demo employees: **UA-001** (Ukraine, "
                "full-time QA Engineer), **US-001** (USA, full-time Business Analyst), **CR-001** (Costa Rica, "
                "contractor). Answers, memory, conversations and limits are per employee.",
    openapi_examples={
        "UA-001": {"summary": "UA-001: Ukraine, full-time QA Engineer", "value": "UA-001"},
        "US-001": {"summary": "US-001: USA, full-time Business Analyst", "value": "US-001"},
        "CR-001": {"summary": "CR-001: Costa Rica, contractor", "value": "CR-001"},
    })


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


def get_llm(rt: Annotated[Runtime, Depends(get_runtime)]) -> loop.AsyncLLM:
    return rt.llm


def get_redis(rt: Annotated[Runtime, Depends(get_runtime)]) -> Redis:
    return rt.redis


def get_queue(rt: Annotated[Runtime, Depends(get_runtime)]) -> Any:
    if rt.arq is None:
        raise ApiError("dependency_unavailable", 503, "Batch processing is not available.", retry_after=30)
    return rt.arq


def get_service(rt: Annotated[Runtime, Depends(get_runtime)],
                llm: Annotated[loop.AsyncLLM, Depends(get_llm)]) -> AgentService:
    return AgentService(rt, llm)


def get_identity(rt: Annotated[Runtime, Depends(get_runtime)], user_id: Annotated[str, USER_ID]) -> Identity:
    employee = rt.employees.get(user_id)
    if employee is None:
        raise ApiError("not_found", 404, f"Unknown user {user_id}.")
    note(employee=user_id)
    return Identity(employee=employee)


async def enforce_limits(who: Annotated[Identity, Depends(get_identity)],
                         rt: Annotated[Runtime, Depends(get_runtime)],
                         redis: Annotated[Redis, Depends(get_redis)]) -> Identity:
    """For the routes that call the model: count the request, then check the day's money."""
    await limits.hit_rate_limit(redis, who.employee_id, rt.settings.api.rate_per_minute)
    await limits.check_budget(redis, who.employee_id, rt.settings.api.daily_budget_usd)
    return who


Who = Annotated[Identity, Depends(get_identity)]
Limited = Annotated[Identity, Depends(enforce_limits)]
Service = Annotated[AgentService, Depends(get_service)]
RuntimeDep = Annotated[Runtime, Depends(get_runtime)]
