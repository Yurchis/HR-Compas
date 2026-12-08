"""The MCP server in memory (no subprocess, no index, no model): a Session with a fake search and a few documents."""

from __future__ import annotations

import dataclasses
import time

import pytest

from hr_compass.agents.documents import all_documents
from hr_compass.knowledge.domain.retrieval import Hit
from hr_compass.mcp_server.server import create_server, readable_documents
from tests.agents.scripted import CONTRACTOR, EMPLOYEE_UA, session
from tests.fakes import chunk


def doc_chunk(chunk_id, text, doc, **kw):
    return dataclasses.replace(chunk(chunk_id, text, **kw), doc_hash=f"{doc:0<64}")


CHUNKS = [
    doc_chunk("UA/vacation.pdf#0", "24 calendar days of paid vacation.", "aaaa", country="UA", title="Vacation UA",
              section="Vacation"),
    doc_chunk("UA/vacation.pdf#1", "Unused days carry over.", "aaaa", country="UA", title="Vacation UA",
              section="Carryover"),
    doc_chunk("Usa/pto.pdf#0", "US employees accrue PTO hourly.", "bbbb", country="USA", title="PTO USA"),
    doc_chunk("Global/code.pdf#0", "Be kind.", "cccc", title="Code of Conduct"),
    doc_chunk("Global/salaries.pdf#0", "Salary bands.", "dddd", title="Salary Bands", access=("hr",)),
    doc_chunk("UA/old.pdf#0", "20 days.", "eeee", country="UA", title="Vacation UA 2020", superseded=True),
]


class FakeSearch:
    def __init__(self, error: Exception | None = None, delay: float = 0.0):
        self.calls, self.error, self.delay = [], error, delay

    def search(self, text, groups, country=None, k=None):
        self.calls.append((text, list(groups), country, k))
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return [Hit(CHUNKS[0], 0.9)]


@pytest.fixture
def make_server(tmp_path):
    def make(employee=EMPLOYEE_UA, search=None, read_only=False):
        s = session(employee, search=search or FakeSearch(), outbox=tmp_path / "outbox")
        docs = readable_documents(CHUNKS, s.groups, s.country)
        return create_server(s, docs, read_only=read_only, every=all_documents(CHUNKS)), s
    return make


@pytest.fixture
def contractor():
    return CONTRACTOR
