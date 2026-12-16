"""Liveness, readiness, the live metrics, and who the key acts for (the UI's header)."""

from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse
from redis.exceptions import RedisError

from hr_compass.api import limits
from hr_compass.api.deps import RuntimeDep, Who
from hr_compass.api.schemas import BudgetOut, Health, MeOut, Profile, Ready
from hr_compass.shared import metrics, spend
from hr_compass.shared.settings import Settings

router = APIRouter()

LOGS = ("api.log", "worker.log")      # the files of the API and the batch worker in [logging].dir (compose: a volume)


def live_metrics(settings: Settings, window_min: float | None, spent: dict[str, float]) -> dict[str, Any]:
    paths: list[Path] = [settings.logging.dir / name for name in LOGS]
    with ExitStack() as stack:
        records = metrics.read([stack.enter_context(p.open(encoding="utf-8")) for p in paths if p.is_file()])
    if not records:
        return {"sources": [str(p) for p in paths], "signals": None, "alerts": [],
                "note": "no JSON log lines yet: the logs go to a file only with HR_COMPASS_LOG_FILE (compose sets it)"}
    s = metrics.signals(metrics.last(records, window_min or settings.alerts.window_min),
                        settings.api.daily_budget_usd, spent or metrics.spent_in_log(records))
    return {"sources": [str(p) for p in paths if p.is_file()], "signals": s,
            "alerts": metrics.evaluate(s, settings.alerts)}


@router.get("/v1/ops/metrics", tags=["system"])
async def live(rt: RuntimeDep, window_min: float | None = Query(None, gt=0, le=1440)) -> JSONResponse:
    """The four signals (latency, traffic, errors, saturation) over the last window of this service's JSON logs, and
    the alert rules on them, as `hr-compass metrics --alerts --json` computes them. Read-only: nothing is sent; the
    `alerts` service of compose is the one that notifies."""
    try:
        spent = await spend.spent_on(rt.redis, spend.utc_day(time.time()))
    except (RedisError, OSError):
        spent = {}                                 # the metrics matter most when something is down: use the log
    return JSONResponse(await asyncio.to_thread(live_metrics, rt.settings, window_min, spent))


@router.get("/health", response_model=Health, tags=["system"])
async def health() -> Health:
    """The process answers (for the container's healthcheck). Says nothing about Redis or the model."""
    return Health()


@router.get("/ready", response_model=Ready, tags=["system"], responses={503: {"model": Ready}})
async def ready(rt: RuntimeDep) -> JSONResponse:
    """Ready to answer: the index is loaded and Redis answers. 503 otherwise, so a balancer waits."""
    try:
        redis_ok = bool(await rt.redis.ping())
    except (RedisError, OSError):
        redis_ok = False
    ok = redis_ok and bool(rt.chunks)
    body = Ready(status="ready" if ok else "not_ready", redis=redis_ok, index_chunks=len(rt.chunks),
                 model=rt.settings.model, batch_queue=rt.arq is not None)
    return JSONResponse(body.model_dump(), status_code=200 if ok else 503)


@router.get("/v1/me", response_model=MeOut, tags=["system"])
async def me(who: Who, rt: RuntimeDep) -> MeOut:
    e = who.employee
    profile = Profile(employee_id=who.employee_id, name=e.get("name", ""), country=e.get("country"),
                      position=e.get("position"), employment=e.get("employment"))
    budget = BudgetOut(daily_usd=rt.settings.api.daily_budget_usd,
                       spent_usd=round(await limits.spent(rt.redis, who.employee_id), 6),
                       rate_per_minute=rt.settings.api.rate_per_minute)
    return MeOut(profile=profile, budget=budget)
