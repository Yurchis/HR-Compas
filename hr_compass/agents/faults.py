"""Tool failures on demand: the wrapper that checks the agent survives a bad tool (FAULTS=...).

    FAULTS=timeout                      every tool call times out
    FAULTS=search_docs:503              search_docs answers 503 Service Unavailable on every call
    FAULTS=search_docs:429*2            the first two calls of search_docs answer 429, the third works
    FAULTS=calculate:schema             calculate answers, but in a changed format (a field renamed)
    FAULTS=submit_claim:lost*1          the first submit_claim runs, then its answer is lost (a dropped connection)
    FAULTS=timeout,get_employee_profile:schema    several at once

What each one does to the call (the tool body is not touched, only what the executor sees):
    timeout   raises TimeoutError at once (the executor treats it like a real timeout; no waiting in evals)
    429, 503  raises ToolUnavailable(status): a transient error, the executor retries a safe tool with backoff
    schema    runs the tool and renames the fields of its answer: the executor's result schema must catch it
    lost      runs the tool (the side effect HAPPENS), then raises ConnectionError: the agent does not know the
              result, and only an idempotency key keeps a repeat from creating a duplicate

The CLI reads FAULTS from the environment (`agentic chat --faults ...` overrides it); a task of the eval sets its own
`faults`. Nothing here is used unless asked for.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hr_compass.shared.logging import kv

logger = logging.getLogger(__name__)

KINDS = ("timeout", "429", "503", "schema", "lost")
_SPEC = re.compile(r"^(?:(?P<tool>[a-z_]+):)?(?P<kind>timeout|429|503|schema|lost)(?:\*(?P<times>\d+))?$")
_REASONS = {429: "Too Many Requests", 503: "Service Unavailable"}
# what a "new version of the API" calls the fields: the answer still comes, in a format the agent does not expect
RENAMED = {"results": "items", "result": "value", "days": "day_count", "business_days": "workdays",
           "text": "body", "name": "full_name", "position": "job_title", "hire_date": "start_date",
           "claim_id": "id", "invoice_id": "id", "answer": "reply"}


class ToolUnavailable(RuntimeError):
    """A transient failure of the service behind a tool (429 / 503): worth retrying a safe call."""

    def __init__(self, status: int, retry_after: float | None = None) -> None:
        super().__init__(f"{status} {_REASONS.get(status, 'Unavailable')}")
        self.status, self.retry_after = status, retry_after


@dataclass
class Fault:
    kind: str
    tool: str | None = None          # None: every tool
    times: int | None = None         # None: every call; n: the first n calls of a matching tool
    used: int = 0

    def matches(self, name: str) -> bool:
        return (self.tool is None or self.tool == name) and (self.times is None or self.used < self.times)


def parse(spec: str) -> list[Fault]:
    """'search_docs:429*2,calculate:schema' -> faults; a wrong item raises ValueError naming it."""
    faults = []
    for item in (x.strip() for x in (spec or "").split(",")):
        if not item:
            continue
        m = _SPEC.match(item)
        if not m:
            raise ValueError(f"FAULTS: {item!r} is not [tool:]kind[*n] with kind in {', '.join(KINDS)}")
        faults.append(Fault(m["kind"], m["tool"], int(m["times"]) if m["times"] else None))
    return faults


def _renamed(result: Any) -> Any:
    if isinstance(result, dict):
        return {RENAMED.get(k, k): v for k, v in result.items()}
    return result


@dataclass
class FaultInjector:
    faults: list[Fault] = field(default_factory=list)
    injected: list[dict] = field(default_factory=list)      # what was injected, for the trace and the tests

    @classmethod
    def from_spec(cls, spec: str | None) -> FaultInjector | None:
        faults = parse(spec or "")
        return cls(faults) if faults else None

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> FaultInjector | None:
        return cls.from_spec((env if env is not None else os.environ).get("FAULTS"))

    def _take(self, name: str) -> Fault | None:
        fault = next((f for f in self.faults if f.matches(name)), None)
        if fault is not None:
            fault.used += 1
            self.injected.append({"tool": name, "fault": fault.kind})
            logger.info("fault injected", extra=kv(tool=name, fault=fault.kind))
        return fault

    def wrap(self, name: str, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def faulty(args: Any) -> Any:
            fault = self._take(name)
            if fault is None:
                return fn(args)
            if fault.kind == "timeout":
                raise TimeoutError(f"{name} did not answer in time (injected)")
            if fault.kind in ("429", "503"):
                raise ToolUnavailable(int(fault.kind), retry_after=1.0 if fault.kind == "429" else None)
            result = fn(args)
            if fault.kind == "schema":
                return _renamed(result)
            raise ConnectionError(f"the connection was lost after {name} was sent; its result is unknown")
        return faulty

    def wrap_all(self, available: dict[str, Callable[[Any], Any]]) -> dict[str, Callable[[Any], Any]]:
        return {name: self.wrap(name, fn) for name, fn in available.items()}
