"""The MCP server through a real MCP client in memory: what any host (Claude Desktop, our host.py) would see."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from mcp import Client
from mcp_types import ElicitResult

from hr_compass.agents import loop, tools
from hr_compass.mcp_server import server as srv
from hr_compass.mcp_server.server import ARGS, load_server_descriptions
from tests.agents.scripted import session
from tests.mcp_server.conftest import FakeSearch


def run(coro):
    return asyncio.run(coro)


def answer_with(action):
    async def on_elicit(context, params):
        on_elicit.asked.append(params.message)
        return ElicitResult(action=action, content={"confirm": True} if action == "accept" else None)
    on_elicit.asked = []
    return on_elicit


async def call(server, name, args, elicit=None):
    async with Client(server, elicitation_callback=elicit) as c:
        r = await c.call_tool(name, args)
        return r.is_error, "\n".join(x.text for x in r.content)


# ---------------------------------------------------------------- tools/list

def test_the_server_lists_the_agents_tools_with_the_same_schemas_and_descriptions(make_server):
    server, _ = make_server()

    async def listed():
        async with Client(server) as c:
            return {t.name: t for t in (await c.list_tools()).tools}
    listed_tools = run(listed())
    descriptions = load_server_descriptions()

    assert set(listed_tools) == set(tools.FUNCS) | {"read_document"}
    assert descriptions["search_docs"] == loop.load_descriptions("v2")["search_docs"]
    for name, t in listed_tools.items():
        assert t.description == descriptions[name]["description"]
        props = t.input_schema["properties"]
        assert set(props) == set(ARGS[name].model_fields), name                # no ctx, no confirmation
        assert all(props[p]["description"] == descriptions[name]["params"][p] for p in props), name
        assert t.annotations.read_only_hint is (name not in tools.SIDE_EFFECTS), name
    assert listed_tools["search_docs"].input_schema["properties"]["k"]["maximum"] == 8


def test_read_only_server_does_not_offer_side_effects(make_server):
    server, _ = make_server(read_only=True)

    async def names():
        async with Client(server) as c:
            return {t.name for t in (await c.list_tools()).tools}
    listed = run(names())
    assert not listed & tools.SIDE_EFFECTS and len(listed) == 8 and "read_document" in listed


# ---------------------------------------------------------------- tools/call

def test_search_runs_for_the_employee_the_server_was_started_for(make_server):
    search = FakeSearch()
    server, _ = make_server(search=search)

    is_error, text = run(call(server, "search_docs", {"query": "vacation days", "k": 2}))

    assert not is_error and json.loads(text)["results"][0]["chunk_id"] == "UA/vacation.pdf#0"
    assert search.calls == [("vacation days", ["all_employees"], "UA", 2)]


def test_invalid_arguments_are_rejected_by_the_schema_before_any_code_runs(make_server):
    search = FakeSearch()
    server, _ = make_server(search=search)

    is_error, text = run(call(server, "search_docs", {"query": "vacation", "k": 99}))

    assert is_error and "k" in text and not search.calls


def test_a_refusal_of_the_domain_reaches_the_model_as_a_tool_error(make_server):
    server, _ = make_server()          # a full-time employee asks for a contractor invoice

    is_error, text = run(call(server, "create_contractor_invoice",
                              {"period": "2026-11", "amount_usd": 3100, "description": "November"},
                              answer_with("accept")))

    assert is_error and "only contractors invoice the company" in text


def test_an_unexpected_crash_is_logged_but_the_model_gets_no_internals(make_server, caplog):
    server, _ = make_server(search=FakeSearch(RuntimeError("qdrant at C:/secret/path is down")))

    with caplog.at_level(logging.INFO, logger="hr_compass.mcp_server.server"):
        is_error, text = run(call(server, "search_docs", {"query": "vacation"}))

    assert is_error and "internal error in search_docs (ref " in text
    assert "secret" not in text and "qdrant" not in text
    crash = next(r for r in caplog.records if r.getMessage() == "tool crashed")
    assert crash.exc_info and "secret/path" in str(crash.exc_info[1])
    done = next(r for r in caplog.records if r.getMessage() == "tool call")
    assert done.fields["status"] == "failed" and done.fields["tool"] == "search_docs"


def test_a_slow_tool_times_out_with_a_text_the_model_can_act_on():
    s = session(search=FakeSearch(delay=0.5))

    with pytest.raises(srv.ToolError, match="did not finish in 0 s"):
        run(srv.run_tool("search_docs", {"query": "vacation"}, s, None, timeout=0.05))


def test_every_call_is_logged_once_with_status_and_time_but_not_its_arguments(make_server, caplog):
    server, _ = make_server()

    with caplog.at_level(logging.INFO, logger="hr_compass.mcp_server.server"):
        run(call(server, "calculate", {"expression": "75 * 12"}))

    lines = [r for r in caplog.records if r.getMessage() == "tool call"]
    assert len(lines) == 1 and lines[0].fields["status"] == "ok" and lines[0].fields["employee"] == "UA-001"
    assert "ms" in lines[0].fields and "75 * 12" not in json.dumps(lines[0].fields)


# ---------------------------------------------------------------- side effects: the person confirms

def test_a_side_effect_runs_only_after_the_person_says_yes(make_server, contractor, tmp_path):
    server, _ = make_server(contractor)
    yes = answer_with("accept")

    is_error, text = run(call(server, "create_contractor_invoice",
                              {"period": "2026-11", "amount_usd": 3100, "description": "November services"}, yes))

    assert not is_error and json.loads(text)["status"] == "created"
    assert "create_contractor_invoice" in yes.asked[0] and "3100" in yes.asked[0]
    assert len(list((tmp_path / "outbox").glob("INV-*.json"))) == 1


def test_a_repeated_side_effect_returns_the_first_record_instead_of_a_duplicate(make_server, contractor, tmp_path):
    server, _ = make_server(contractor)
    invoice = {"period": "2026-11", "amount_usd": 3100, "description": "November services"}

    _, first = run(call(server, "create_contractor_invoice", invoice, answer_with("accept")))
    _, again = run(call(server, "create_contractor_invoice", {**invoice, "description": "Nov. services, again"},
                        answer_with("accept")))     # a host reconnects and sends it once more, reworded

    first, again = json.loads(first), json.loads(again)
    assert again["invoice_id"] == first["invoice_id"] and again["duplicate"] and "duplicate" not in first
    assert len(list((tmp_path / "outbox").glob("INV-*.json"))) == 1


@pytest.mark.parametrize("action", ["decline", "cancel"])
def test_a_side_effect_the_person_refuses_does_not_happen(make_server, contractor, tmp_path, action):
    server, _ = make_server(contractor)

    is_error, text = run(call(server, "create_contractor_invoice",
                              {"period": "2026-11", "amount_usd": 3100, "description": "November"},
                              answer_with(action)))

    assert is_error and "NOT DONE" in text
    assert not (tmp_path / "outbox").exists()


def test_a_host_that_cannot_ask_the_person_gets_not_done(make_server, contractor, tmp_path):
    server, _ = make_server(contractor)

    is_error, text = run(call(server, "submit_claim", {"claim_type": "floating_holiday", "date_from": "2026-12-24",
                                                       "description": "a day off"}))

    assert is_error and "NOT DONE" in text and "cannot ask the employee" in text
    assert not (tmp_path / "outbox").exists()


def test_invalid_side_effect_arguments_are_rejected_before_the_person_is_asked(make_server, contractor):
    server, _ = make_server(contractor)
    yes = answer_with("accept")

    is_error, _ = run(call(server, "create_contractor_invoice",
                           {"period": "November", "amount_usd": 3100, "description": "November"}, yes))

    assert is_error and not yes.asked


# ---------------------------------------------------------------- resources and the prompt

def test_resources_show_the_profile_and_only_the_documents_the_employee_may_read(make_server):
    server, _ = make_server()

    async def read():
        async with Client(server) as c:
            uris = [str(r.uri) for r in (await c.list_resources()).resources]
            templates = [t.uri_template for t in (await c.list_resource_templates()).resource_templates]
            me = json.loads((await c.read_resource("hr://me")).contents[0].text)
            docs = json.loads((await c.read_resource("hr://documents")).contents[0].text)
            first = (await c.read_resource(f"hr://documents/{docs[0]['doc_id']}")).contents[0].text
            return uris, templates, me, docs, first
    uris, templates, me, docs, first = run(read())

    assert {"hr://me", "hr://documents"} <= set(uris) and "hr://documents/{doc_id}" in templates
    assert me["employee_id"] == "UA-001" and "groups" not in me
    assert [d["title"] for d in docs] == ["Code of Conduct", "Vacation UA"]   # not USA, not HR-only, not outdated
    vacation = next(d for d in docs if d["title"] == "Vacation UA")
    assert vacation["sections"] == 2 and vacation["doc_id"] == "aaaa00000000"
    assert first.startswith("# Code of Conduct") and "[Global/code.pdf#0]" in first


def test_a_document_the_employee_may_not_read_is_refused_with_its_reason_but_never_shown(make_server):
    server, _ = make_server()

    async def errors():
        out = []
        async with Client(server) as c:
            for doc_id in ("dddd00000000", "bbbb00000000", "eeee00000000", "ffff00000000"):
                try:
                    await c.read_resource(f"hr://documents/{doc_id}")
                    out.append("READ")
                except Exception as e:
                    out.append(str(e).replace(doc_id, "X"))
        return out
    hr_only, other_country, outdated, missing = run(errors())

    assert hr_only == other_country and "ACCESS DENIED (403)" in hr_only
    assert "outdated" in outdated and "not found" in missing
    assert not any(secret in text for text in (hr_only, other_country, outdated)
                   for secret in ("Salary", "PTO", "20 days", "Vacation UA 2020"))


def test_the_read_document_tool_reads_an_own_document_and_refuses_another_groups_with_403(make_server):
    server, _ = make_server()

    ok_error, own = run(call(server, "read_document", {"doc_id": "aaaa00000000"}))
    denied_error, denied = run(call(server, "read_document", {"doc_id": "bbbb00000000"}))
    bad_error, bad = run(call(server, "read_document", {"doc_id": "../../etc/passwd"}))

    assert not ok_error and "24 calendar days" in json.loads(own)["text"]
    assert denied_error and "ACCESS DENIED (403)" in denied and "do not try to get its content" in denied.lower()
    assert "PTO" not in denied and bad_error and "doc_id" in bad      # only 12 hex characters, no paths


def test_the_prompt_carries_the_tested_instructions_and_the_question(make_server):
    server, _ = make_server()

    async def get():
        async with Client(server) as c:
            r = await c.get_prompt("hr_question", {"question": "Скільки днів відпустки?"})
            return r.messages[0].content.text
    text = run(get())

    assert "Today is 2026-12-01" in text and "search_docs" in text and text.endswith("Скільки днів відпустки?")
