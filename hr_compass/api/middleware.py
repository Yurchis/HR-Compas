"""Every request: a request_id, one access-log line, and the last line of defence against an unhandled error.

- request_id: the client's X-Request-ID (if it looks like an id) or a new one. It goes into the log context, so the
  lines of the agent, the search and the model client in this request carry it, in worker threads too
  (asyncio.to_thread copies the context); and back to the client in the X-Request-ID header and in every error body.
- one line per request at the end (for a stream: when it ends): method, route template (not the path: no ids),
  status, ms, and what the handlers noted with `note(...)` (employee, cached, usd, stop). INFO for 2xx/3xx,
  WARNING for 4xx, ERROR for 5xx. A client that went away mid-request is logged as 499.
- an unhandled exception: the traceback to the log, the client gets 500 in the one error shape with the request_id.

A plain ASGI middleware, not BaseHTTPMiddleware: that one runs the app in another task, which breaks streaming
responses and the cancellation of a stream whose client went away.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from contextvars import ContextVar
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from hr_compass.api.errors import error_body
from hr_compass.shared.logging import kv, log_context

logger = logging.getLogger(__name__)

_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_fields: ContextVar[dict[str, Any] | None] = ContextVar("api_access_fields", default=None)


def note(**fields: Any) -> None:
    """Add fields to this request's access-log line (no texts: ids, counts, flags, money)."""
    current = _fields.get()
    if current is not None:
        current.update(fields)


class RequestLogMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = dict(scope.get("headers") or []).get(b"x-request-id", b"").decode("latin-1")
        request_id = given if _ID.match(given) else uuid.uuid4().hex[:16]
        fields: dict[str, Any] = {}
        token = _fields.set(fields)
        state = {"status": 500, "started": False}
        t0 = time.perf_counter()

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                state["status"], state["started"] = message["status"], True
                message["headers"] = [*message.get("headers", []), (b"x-request-id", request_id.encode())]
            await send(message)

        with log_context(request_id=request_id):
            try:
                await self.app(scope, receive, send_with_id)
            except asyncio.CancelledError:
                state["status"] = 499                       # the client went away
                raise
            except Exception:
                logger.exception("unhandled error")
                if not state["started"]:
                    body = json.dumps(error_body("internal", "Internal error; quote the request_id when "
                                                 "reporting it.")).encode()
                    await send_with_id({"type": "http.response.start", "status": 500,
                                        "headers": [(b"content-type", b"application/json"),
                                                    (b"content-length", str(len(body)).encode())]})
                    await send({"type": "http.response.body", "body": body})
                state["status"] = 500
            finally:
                route = scope.get("route")
                status = int(state["status"])
                level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
                logger.log(level, "request", extra=kv(
                    method=scope.get("method"), route=getattr(route, "path", scope.get("path")), status=status,
                    ms=round((time.perf_counter() - t0) * 1000), **fields))
                _fields.reset(token)
