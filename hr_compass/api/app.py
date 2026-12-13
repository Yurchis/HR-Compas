"""The FastAPI app of HR Compass.

    uvicorn hr_compass.api.app:create_app --factory --port 8000     (make api; docs: http://127.0.0.1:8000/docs)
    docker compose up                                                 api + worker + redis

create_app(runtime) is the composition root of the API: the lifespan builds the Runtime once (index, models, one
model client, Redis, the queue) and closes it after the last request; a test passes its own Runtime with fakes.
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from hr_compass import __version__
from hr_compass.api import errors
from hr_compass.api.middleware import RequestLogMiddleware
from hr_compass.api.routes import actions, chat, jobs, memory, system
from hr_compass.api.runtime import Runtime, build_runtime
from hr_compass.shared.logging import configure_logging, resolve_log_file
from hr_compass.shared.paths import ROOT
from hr_compass.shared.settings import Settings

logger = logging.getLogger(__name__)

DESCRIPTION = """The HR assistant of HR Compass over HTTP: answers from the company documents with citations,
remembers the employee between conversations, prepares invoices and claims that run only after the employee
confirms them.

Open: no API keys (the only secret is the model key, set at deploy). Every `/v1` request says who asks in
`X-User-Id`, an employee id, e.g. **UA-001** (demo: UA-001, US-001, CR-001): pick it in the examples of each
endpoint.

Errors: always `{"error": {"code", "message", "request_id"}}`; every response carries `X-Request-ID`."""


def create_app(runtime: Runtime | None = None, settings: Settings | None = None) -> FastAPI:
    settings = runtime.settings if runtime is not None else (settings or Settings.load())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        rt = runtime or await build_runtime(settings)
        app.state.runtime = rt
        try:
            yield
        finally:
            if runtime is None:            # a runtime a test passed in is the test's to close
                await rt.aclose()
                logger.info("runtime closed")

    app = FastAPI(title="HR Compass API", version=__version__, description=DESCRIPTION, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.api.cors_origins), allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["Content-Type", "X-User-Id", "X-Request-ID"],
                       expose_headers=["X-Request-ID", "Retry-After"])
    app.add_middleware(RequestLogMiddleware)      # added last = outermost: it sees every response, CORS included
    errors.install(app)
    for module in (system, chat, memory, actions, jobs):
        app.include_router(module.router)
    return app


def serve_app() -> FastAPI:
    """The uvicorn factory of the real server: .env, logging (JSON to stdout with HR_COMPASS_LOG_JSON=1, e.g. in
    a container; a file logs/api.log unless HR_COMPASS_LOG_FILE=off), then the app."""
    load_dotenv(ROOT / ".env")
    settings = Settings.load()
    configure_logging("api", console_level=logging.INFO,
                      log_file=resolve_log_file("api", None, settings.logging.dir),
                      max_bytes=settings.logging.max_bytes, backup_count=settings.logging.backup_count,
                      console_json=os.environ.get("HR_COMPASS_LOG_JSON") == "1")
    return create_app(settings=settings)
