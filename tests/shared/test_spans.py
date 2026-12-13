"""Spans: recorded only inside `recording()`, in start order, from worker threads too; `note` reaches the innermost
open span; the search marks its parts."""

from __future__ import annotations

import asyncio

from hr_compass.knowledge.application.retrievers import RerankingRetriever
from hr_compass.knowledge.domain.chunk import ChunkRecord
from hr_compass.knowledge.domain.retrieval import Hit, Query
from hr_compass.shared import spans


def test_outside_a_recording_nothing_is_kept():
    with spans.span("llm") as s:
        s["tokens_in"] = 10
    assert spans.current() == [] and s["ms"] >= 0 and "at_ms" not in s


def test_spans_are_kept_in_start_order_with_their_attributes():
    with spans.recording() as recorded:
        with spans.span("tool:search_docs"):
            with spans.span("search.rerank", candidates=20):
                spans.note(model_load=True)
            spans.note(status="ok")
        ordered = spans.current()

    assert recorded == ordered and [s["stage"] for s in ordered] == ["tool:search_docs", "search.rerank"]  # by start
    assert ordered[1] == {**ordered[1], "candidates": 20, "model_load": True}
    assert ordered[0]["status"] == "ok" and "model_load" not in ordered[0]
    assert spans.by_stage(ordered).keys() == {"tool:search_docs", "search.rerank"}
    assert spans.is_part("search.rerank") and not spans.is_part("tool:search_docs")


def test_a_span_in_a_worker_thread_lands_in_the_same_recording():
    def work() -> None:
        with spans.span("search.embed"):
            pass

    async def turn() -> list[dict]:
        with spans.recording():
            with spans.span("tool:search_docs"):
                await asyncio.to_thread(work)
            return spans.current()

    assert [s["stage"] for s in asyncio.run(turn())] == ["tool:search_docs", "search.embed"]


def test_two_recordings_at_once_do_not_mix():
    async def turn(name: str) -> list[str]:
        with spans.recording():
            with spans.span(name):
                await asyncio.sleep(0)
            return [s["stage"] for s in spans.current()]

    async def both() -> list[list[str]]:
        return list(await asyncio.gather(turn("a"), turn("b")))

    assert asyncio.run(both()) == [["a"], ["b"]]


class Inner:
    def search(self, query: Query) -> list[Hit]:
        chunk = ChunkRecord("UA/a.pdf#0", "UA/a.pdf", "A", "", ("all_employees",), "h", 0, 3, "vacation days",
                            "v1", "2026-12-01")
        return [Hit(chunk, 1.0)]


class Reranker:
    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [5.0] * len(texts)


def test_the_rerank_is_a_part_of_the_search():
    with spans.recording():
        RerankingRetriever(Inner(), Reranker(), 20).search(Query("vacation", frozenset({"all_employees"}), 5))
        [s] = spans.current()
    assert s["stage"] == "search.rerank" and s["candidates"] == 1
