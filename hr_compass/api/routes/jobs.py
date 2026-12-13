"""Many questions in the background: 202 with a job id at once, the answers in the worker (arq), the progress by
GET /v1/jobs/{id}. A question that fails gets an `error` in its result; the job still ends `done`."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from hr_compass.api.deps import Limited, Service, Who, get_queue
from hr_compass.api.errors import ERROR_RESPONSES, ApiError
from hr_compass.api.middleware import note
from hr_compass.api.schemas import BatchIn, JobAccepted, JobOut

router = APIRouter(prefix="/v1", tags=["jobs"], responses=ERROR_RESPONSES)


@router.post("/batch", status_code=202, response_model=JobAccepted)
async def batch(body: BatchIn, who: Limited, service: Service,
                queue: Annotated[Any, Depends(get_queue)]) -> JSONResponse:
    """Counts as one request against the rate limit; every question's cost counts against the daily budget."""
    api = service.rt.settings.api
    if len(body.questions) > api.batch_max:
        raise ApiError("invalid_request", 422, f"questions: at most {api.batch_max}")
    if any(not q.strip() or len(q) > api.max_question_chars for q in body.questions):
        raise ApiError("invalid_request", 422, f"questions: each 1..{api.max_question_chars} characters")
    job_id = await service.rt.jobs.create(who.employee_id, body.questions)
    await queue.enqueue_job("answer_batch", job_id, _job_id=job_id)   # the job id: a repeated enqueue is ignored
    note(job=job_id[:8], questions=len(body.questions))
    accepted = JobAccepted(job_id=job_id, status_url=f"/v1/jobs/{job_id}")
    return JSONResponse(accepted.model_dump(), status_code=202)


@router.get("/jobs/{job_id}", response_model=JobOut)
async def job(job_id: str, who: Who, service: Service) -> JobOut:
    return JobOut(**await service.rt.jobs.get(job_id, who.employee_id))
