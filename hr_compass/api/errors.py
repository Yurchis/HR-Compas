"""Errors of the API: one shape for every failure, so a client (the UI) handles them in one place.

    {"error": {"code": "rate_limited", "message": "...", "request_id": "3f9c..."}}       + Retry-After when it helps

code                   HTTP  when
invalid_request        422   the body or a header does not fit its schema, e.g. no X-User-Id (details: [{loc, msg}])
not_found              404   an unknown X-User-Id; an unknown or someone else's conversation, action or job
method_not_allowed     405
action_rejected        409   confirming an action the employee already rejected
action_invalid         422   a confirmed action failed its own checks
busy                   409   another request of the same employee holds their memory; Retry-After
rate_limited           429   too many model-calling requests per minute; Retry-After = seconds to the next window
budget_exceeded        429   the employee's model cost of the day is spent; Retry-After = seconds to midnight UTC
model_unavailable      502   the model service failed after its retries and the fallback models
dependency_unavailable 503   Redis (or the batch queue) is not reachable
timeout                504   the turn did not finish within api.request_timeout_s
internal               500   anything else: the traceback goes to the log, never to the client
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from redis.exceptions import RedisError
from starlette.exceptions import HTTPException as StarletteHTTPException

from hr_compass.shared.logging import current, kv

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """A failure the client should see: its code, HTTP status, a message for a person, maybe Retry-After."""

    def __init__(self, code: str, status: int, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.code, self.status, self.message, self.retry_after = code, status, message, retry_after

    def body(self) -> dict[str, Any]:
        return error_body(self.code, self.message)

    def headers(self) -> dict[str, str]:
        return {"Retry-After": str(self.retry_after)} if self.retry_after is not None else {}


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    details: list[dict[str, Any]] | None = None


class ErrorBody(BaseModel):
    """The body of every error response."""

    error: ErrorDetail


def error_body(code: str, message: str, details: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message, "request_id": current("request_id")}
    if details is not None:
        error["details"] = details
    return {"error": error}


def not_found(what: str) -> ApiError:
    return ApiError("not_found", 404, f"{what} not found")


# the error responses of the OpenAPI schema (/docs): every route may answer with these
ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorBody, "description": text} for status, text in (
        (404, "Unknown user, conversation, action or job"), (422, "The request does not fit its schema"),
        (429, "Rate limit or daily budget (Retry-After)"), (500, "Internal error (see the log by request_id)"))}


def install(app: FastAPI) -> None:
    """The handlers that turn every failure into the one error shape."""

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        level = logging.ERROR if exc.status >= 500 else logging.INFO
        logger.log(level, "request failed", extra=kv(code=exc.code, status=exc.status))
        return JSONResponse(exc.body(), status_code=exc.status, headers=exc.headers())

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": [str(p) for p in e.get("loc", ())], "msg": e.get("msg", "")} for e in exc.errors()]
        message = "; ".join(f"{'.'.join(d['loc'])}: {d['msg']}" for d in details)[:300]
        return JSONResponse(error_body("invalid_request", message, details), status_code=422)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return JSONResponse(error_body(code, str(exc.detail)), status_code=exc.status_code,
                            headers=getattr(exc, "headers", None))

    @app.exception_handler(RedisError)
    async def redis_down(request: Request, exc: RedisError) -> JSONResponse:
        logger.error("redis failed", extra=kv(error=type(exc).__name__, detail=str(exc)[:200]))
        return JSONResponse(error_body("dependency_unavailable", "The state store is not available; try again "
                                       "later."), status_code=503, headers={"Retry-After": "5"})
