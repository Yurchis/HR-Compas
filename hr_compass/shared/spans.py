"""Spans: where the time of one request goes, stage by stage, without a tracing backend.

    with spans.recording() as recorded:          # the agent, around one turn
        with spans.span("llm", step=1) as s:     # anywhere below, also in worker threads (asyncio.to_thread
            ...                                  # copies the context, so the spans land in the same list)
            s["tokens_in"] = 3500
        spans.note(usd=0.0004)                   # an attribute for the innermost open span (e.g. a provider cost)
    recorded  -> [{"stage": "llm", "step": 1, "tokens_in": 3500, "at_ms": 0.1, "ms": 812.4}, ...]

Outside `recording()` a span costs two perf_counter calls and records nothing, so the search, the embedder and the
reranker are instrumented once and only a caller that asks gets the spans (the agent turn, the bench). A span holds
stage names, durations, counts and costs, never texts: the trace and the log line may be kept.

Stage names: a top-level stage is a step of the turn (guard_in, memory, context, llm, tool:<name>, critic,
guard_out); a name with a dot is a part of the stage that contains it (search.embed inside tool:search_docs).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_recorded: ContextVar[list[dict[str, Any]] | None] = ContextVar("hr_compass_spans", default=None)
_origin: ContextVar[float] = ContextVar("hr_compass_spans_origin", default=0.0)
_open: ContextVar[dict[str, Any] | None] = ContextVar("hr_compass_open_span", default=None)


@contextmanager
def recording() -> Iterator[list[dict[str, Any]]]:
    """Collect the spans of everything run inside (this task, and threads started from it), in start order."""
    spans: list[dict[str, Any]] = []
    token, origin = _recorded.set(spans), _origin.set(time.perf_counter())
    try:
        yield spans
    finally:
        _recorded.reset(token)
        _origin.reset(origin)


@contextmanager
def span(stage: str, **attrs: Any) -> Iterator[dict[str, Any]]:
    """Time a stage. The yielded dict is the record: set attributes on it, also after the block."""
    record: dict[str, Any] = {"stage": stage, **attrs}
    spans = _recorded.get()
    started = time.perf_counter()
    if spans is not None:                   # kept in start order; "ms" is set when it ends
        record["at_ms"] = round((started - _origin.get()) * 1000, 2)
        spans.append(record)
    token = _open.set(record)
    try:
        yield record
    finally:
        _open.reset(token)
        record["ms"] = round((time.perf_counter() - started) * 1000, 2)


def current() -> list[dict[str, Any]]:
    """The spans that have ended, in start order (empty outside `recording()`)."""
    return [s for s in _recorded.get() or [] if "ms" in s]


def note(**attrs: Any) -> None:
    """Add attributes to the innermost open span (nothing outside a span)."""
    record = _open.get()
    if record is not None:
        record.update(attrs)


def is_part(stage: str) -> bool:
    """search.embed is a part of a stage (counted inside it); llm, tool:search_docs are stages of the turn."""
    return "." in stage


def by_stage(spans: list[dict[str, Any]]) -> dict[str, float]:
    """Total ms per stage name, as recorded (for the turn log line)."""
    out: dict[str, float] = {}
    for s in spans:
        out[s["stage"]] = round(out.get(s["stage"], 0.0) + s["ms"], 2)
    return out
