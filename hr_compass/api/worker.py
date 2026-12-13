"""The batch worker: arq on the same Redis.

    arq hr_compass.api.worker.WorkerSettings            (make worker; the `worker` service in compose)

Why a queue and not FastAPI's BackgroundTasks: a background task lives in the API process, so a restart or a deploy
leaves its job "running" forever with nobody to finish it. The queue keeps the job in Redis; a worker that stops
mid-job gets it again on its next start. arq says it plainly: "Jobs may be called more than once!" So a job must be
safe to repeat: every result is written once per question index (HSETNX) and a question already answered is
skipped, the answers go through the cache, and a batch question never runs a side effect (its confirm says no).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, ClassVar

from arq.connections import RedisSettings
from dotenv import load_dotenv

from hr_compass.api.errors import ApiError
from hr_compass.api.runtime import DEFAULT_REDIS_URL, Runtime, build_runtime
from hr_compass.api.service import AgentService
from hr_compass.shared.logging import configure_logging, kv, log_context, resolve_log_file
from hr_compass.shared.paths import ROOT
from hr_compass.shared.settings import Settings

logger = logging.getLogger(__name__)

load_dotenv(ROOT / ".env")


async def answer_batch(ctx: dict[str, Any], job_id: str) -> str:
    rt: Runtime = ctx["runtime"]
    job = await rt.jobs.raw(job_id)
    if not job:
        logger.warning("job not found (expired?)", extra=kv(job=job_id[:8]))
        return "missing"
    questions: list[str] = json.loads(job["questions"])
    employee = rt.employees.get(job["employee_id"])
    if employee is None:
        await rt.jobs.set_status(job_id, "failed")
        return "failed"
    service = AgentService(rt, rt.llm)
    await rt.jobs.set_status(job_id, "running")
    with log_context(run_id=f"job-{job_id[:8]}"):
        logger.info("job started", extra=kv(job=job_id[:8], questions=len(questions), attempt=ctx.get("job_try", 1)))
        for i, question in enumerate(questions):
            if await rt.jobs.has_result(job_id, i):       # done before a restart: skip, do not pay twice
                continue
            with log_context(request_id=f"{job_id[:8]}-{i}"):
                try:
                    result = await service.answer_one(employee, question)
                except ApiError as e:
                    result = {"error": e.code, "message": e.message}
                except Exception as e:
                    logger.exception("question failed")
                    result = {"error": "internal", "message": type(e).__name__}
            await rt.jobs.put_result(job_id, i, result)
        await rt.jobs.set_status(job_id, "done")
        logger.info("job done", extra=kv(job=job_id[:8]))
    return "done"


async def startup(ctx: dict[str, Any]) -> None:
    settings = Settings.load()
    configure_logging("worker", console_level=logging.INFO,
                      log_file=resolve_log_file("worker", None, settings.logging.dir),
                      console_json=os.environ.get("HR_COMPASS_LOG_JSON") == "1")
    ctx["runtime"] = await build_runtime(settings, with_queue=False)


async def shutdown(ctx: dict[str, Any]) -> None:
    if rt := ctx.get("runtime"):
        await rt.aclose()


class WorkerSettings:
    functions: ClassVar = [answer_batch]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(os.environ.get("REDIS_URL") or DEFAULT_REDIS_URL)
    max_jobs = 4                 # jobs at once; each runs its questions one by one
    job_timeout = 1800           # 50 questions x up to 150 s would be more: the per-question deadline stops each
    max_tries = 3                # a job that crashed (not a question that failed) is tried again, safely
    keep_result = 3600
