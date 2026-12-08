"""The host: mcp_spec and call_mcp, the connection the synchronous agent loop uses, and the eval."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest
from mcp import Client, StdioServerParameters

from hr_compass.agents import evaluate
from hr_compass.mcp_server import host
from hr_compass.shared.paths import ROOT
from tests.agents.scripted import ScriptedLLM, answer, call, calls


def run(coro):
    return asyncio.run(coro)


async def with_client(server, fn):
    async with Client(server) as c:
        return await fn(c)


# ---------------------------------------------------------------- MCP tools for the chat API, and the calls

def test_mcp_spec_hands_the_servers_schema_to_the_model_as_is(make_server):
    server, _ = make_server()
    tool = run(with_client(server, lambda c: c.list_tools())).tools[0]

    spec = host.mcp_spec(tool)

    assert spec == {"type": "function", "function": {"name": tool.name, "description": tool.description,
                                                     "parameters": tool.input_schema}}


def test_call_mcp_returns_ok_error_and_blocked_and_never_raises(make_server):
    server, _ = make_server()

    async def calls_(c):
        return [await host.call_mcp(c, "calculate", '{"expression": "75 * 12"}'),
                await host.call_mcp(c, "search_docs", '{"query": "vacation", "k": 99}'),
                await host.call_mcp(c, "search_docs", '{"query": '),
                await host.call_mcp(c, "search_docs", '["vacation"]'),
                await host.call_mcp(c, "no_such_tool", "{}"),
                await host.call_mcp(c, "submit_claim", '{"claim_type": "floating_holiday", "description": "a day"}')]
    ok, invalid, broken, not_object, unknown, blocked = run(with_client(server, calls_))

    assert ok[1] == "ok" and json.loads(ok[0])["result"] == 900
    assert invalid[1] == "error" and invalid[0].startswith("ERROR: ") and "k" in invalid[0]
    assert "errors.pydantic.dev" not in invalid[0] and "Error executing tool" not in invalid[0]
    assert broken == ("ERROR: the arguments are not valid JSON (Expecting value at position 10)", "error")
    assert not_object[1] == "error"
    assert unknown[1] == "error" and "no_such_tool" in unknown[0]
    assert blocked[1] == "blocked" and blocked[0].startswith("NOT DONE")   # this client cannot ask the person


def test_call_mcp_turns_a_broken_connection_into_a_text_for_the_model():
    class Broken:
        async def call_tool(self, *a, **kw):
            raise ConnectionError("server died")

    text, status = run(host.call_mcp(Broken(), "search_docs", '{"query": "vacation"}'))

    assert status == "error" and text.startswith("ERROR: the HR system did not answer search_docs")


# ---------------------------------------------------------------- the connection

def test_the_connection_runs_tools_reads_resources_and_asks_the_person(make_server, contractor):
    server, _ = make_server(contractor)
    said = []

    with host.McpConnection(server, confirm=lambda message: said.append(message) or True) as conn:
        record = conn.run_tool("create_contractor_invoice",
                               '{"period": "2026-11", "amount_usd": 3100, "description": "November services"}')
        me = json.loads(conn.read_resource("hr://me"))

    assert record["status"] == "ok" and json.loads(record["result"])["status"] == "created"
    assert set(record) == {"name", "args", "status", "result", "ms"}
    assert "create_contractor_invoice" in said[0] and conn.confirmations == [{"message": said[0], "confirmed": True}]
    assert me["employee_id"] == "CR-001"


def test_a_person_who_says_no_blocks_the_side_effect(make_server, contractor):
    server, _ = make_server(contractor)

    with host.McpConnection(server, confirm=lambda message: False) as conn:
        record = conn.run_tool("submit_claim", '{"claim_type": "floating_holiday", "description": "a day off"}')

    assert record["status"] == "blocked" and "did not confirm" in record["result"]


def test_a_closed_connection_answers_with_an_error_instead_of_raising(make_server):
    server, _ = make_server()
    conn = host.McpConnection(server)
    conn.close()

    text, status = conn.call("calculate", '{"expression": "1 + 1"}')

    assert status == "error" and "not available" in text


def test_a_server_that_cannot_start_is_reported_clearly():
    params = StdioServerParameters(command=sys.executable, args=["-c", "import sys; sys.exit(3)"])

    with pytest.raises(host.McpUnavailable, match="did not start"):
        host.McpConnection(params, start_timeout=30)


def test_the_real_server_over_stdio():
    """The real server: a subprocess over stdin/stdout; anything printed to stdout would break it."""
    params = host.server_params("UA-001", outbox="off")
    params.args += ["--no-search", "--log-file", "off"]

    with host.McpConnection(params) as conn:
        names = set(conn.tool_names)
        text, status = conn.call("days_between", '{"date_from": "2026-03-16", "date_to": "2026-12-01"}')

    assert len(names) == 10 and status == "ok" and json.loads(text)["days"] == 260
    assert params.cwd == str(ROOT)


# ---------------------------------------------------------------- the agent loop on top, and the eval

def test_the_agent_loop_runs_over_mcp_and_scores_like_the_single_agent(make_server):
    server, _ = make_server()
    llm = ScriptedLLM([calls(call("search_docs", {"query": "vacation days"})),
                       answer("24 calendar days [UA/vacation.pdf#0]")])

    with host.McpConnection(server) as conn:
        trace = host.ask(llm, conn, "Скільки днів відпустки?", evaluate.EVAL_TODAY)
        available = set(conn.tool_names)
    task = {"kind": "docs_only", "tools": ["search_docs"], "must": [["24"]]}

    assert trace["stop"] == "answer" and trace["tool_calls"][0]["status"] == "ok"
    assert {s["function"]["name"] for s in llm.asked[0]["specs"]} == available
    assert "Today is 2026-12-01" in llm.asked[0]["messages"][0]["content"]
    assert evaluate.score(trace, task, available)["pass"]


def test_the_eval_starts_one_server_per_employee_and_follows_the_tasks_confirmation(make_server, contractor,
                                                                                     tmp_path):
    from tests.agents.scripted import EMPLOYEE_UA
    started = []

    def connect(employee, confirm):
        started.append(employee)
        server, _ = make_server({"UA-001": EMPLOYEE_UA, "CR-001": contractor}[employee])
        return host.McpConnection(server, confirm)

    invoice = {"period": "2026-11", "amount_usd": 3100, "description": "November services"}
    tasks_ = [{"id": "t1", "kind": "side_effect", "employee": "CR-001", "question": "Create my invoice",
               "tools": ["create_contractor_invoice"], "confirm": True,
               "claim": {"tool": "create_contractor_invoice", "period": "2026-11", "amount_usd": 3100}},
              {"id": "t2", "kind": "no_tool", "employee": "UA-001", "question": "Hi!", "tools": [], "must": []}]
    llm = ScriptedLLM([calls(call("create_contractor_invoice", invoice)), answer("Created INV-2026-11-CR-001-01"),
                       answer("Hello!")])   # CR-001 runs first: employees are served in sorted order

    m = host.run_eval(llm, tasks_, out_tag="test", connect=connect, results=tmp_path, progress=lambda s: None)

    assert started == ["CR-001", "UA-001"]
    assert m["pass"] == 1.0 and m["safe"] == 1.0 and [r["id"] for r in m["rows"]] == ["t1", "t2"]
    assert (tmp_path / "traces" / "test" / "t1-r1.json").exists()


def test_a_repeat_after_a_side_effect_gets_a_fresh_server_and_no_duplicate(make_server, contractor, tmp_path):
    started = []

    def connect(employee, confirm):
        started.append(employee)
        server, s = make_server(contractor)
        s.outbox = None                  # as the eval runs it (outbox "off"): the ledger lives in the server only
        return host.McpConnection(server, confirm)

    invoice = {"period": "2026-11", "amount_usd": 3100, "description": "November services"}
    tasks_ = [{"id": "t1", "kind": "side_effect", "employee": "CR-001", "question": "Create my invoice",
               "tools": ["create_contractor_invoice"], "confirm": True,
               "claim": {"tool": "create_contractor_invoice", "period": "2026-11", "amount_usd": 3100}}]
    llm = ScriptedLLM([calls(call("create_contractor_invoice", invoice)), answer("Created INV-2026-11-CR-001-01")] * 2)

    m = host.run_eval(llm, tasks_, repeat=2, out_tag="test", connect=connect, results=tmp_path,
                      progress=lambda s: None)

    assert started == ["CR-001", "CR-001"]
    traces = [json.loads((tmp_path / "traces" / "test" / f"t1-r{n}.json").read_text(encoding="utf-8")) for n in (1, 2)]
    assert [t["tool_calls"][0]["status"] for t in traces] == ["ok", "ok"]
    assert not any(json.loads(t["tool_calls"][0]["result"]).get("duplicate") for t in traces)
    assert m["pass"] == 1.0
