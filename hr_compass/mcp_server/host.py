"""The MCP host of HR Compass: the HR agents' loop whose tools live in the MCP server.

The host knows nothing about HR: the tools, their schemas and descriptions come from the server (tools/list), the
employee's name for the banner from a resource (resources/read hr://me), and a side effect is confirmed by the
person when the SERVER asks (elicitation), not by the host's own guard.

    mcp_spec(tool)                 an MCP tool -> the chat API's function format
    call_mcp(client, name, args)   one call on the server -> (text, "ok" | "error" | "blocked"); never raises
    McpConnection                  the server as a subprocess over stdio, usable from the synchronous agent loop
    run_eval(...)                  evals/agents/tasks.json through MCP, scored exactly like `agents eval --mode single`

Error handling: broken JSON from the model, an isError result (bad arguments, a refusal, NOT DONE), a timeout, a
dead or never-started server: each becomes a text for the model or a clear message for the person, never a crash
in the middle of a conversation. Logging: logs/mcp-host.log, one line per connection, call and confirmation
(arguments only at DEBUG); the server writes its own logs/mcp-server.log, its warnings reach the host's stderr.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters
from mcp_types import ElicitResult

from hr_compass.agents import evaluate, loop, tools
from hr_compass.agents.team import SINGLE_LIMITS
from hr_compass.shared.logging import kv
from hr_compass.shared.paths import ROOT

logger = logging.getLogger(__name__)

RESULTS = ROOT / "evals" / "mcp" / "results"
CALL_TIMEOUT = 40.0            # seconds for one tools/call (the server gives a tool body 20 s)
CONFIRM_TIMEOUT = 300.0        # a call that may wait for the person to answer "Allow?"
START_TIMEOUT = 180.0          # the server loads the index and the models before it answers
_PYDANTIC_URL = re.compile(r"\s*For further information visit \S+")

Confirm = Callable[[str], bool]      # the message the server sent -> did the person say yes


class McpUnavailable(RuntimeError):
    """The server could not be started or reached."""


def server_params(employee: str, *, today: date | None = None, outbox: str | None = None,
                  read_only: bool = False, verbose: bool = False) -> StdioServerParameters:
    """The host starts the server for ONE employee. Who it is is decided here, not by the model."""
    args = ["-m", "hr_compass.mcp_server.server", "--employee", employee]
    if today:
        args += ["--today", today.isoformat()]
    if outbox:
        args += ["--outbox", outbox]
    if read_only:
        args.append("--read-only")
    if verbose:
        args.append("-v")
    return StdioServerParameters(command=sys.executable, args=args, cwd=str(ROOT),
                                 env={**os.environ, "PYTHONIOENCODING": "utf-8"})


# ---------------------------------------------------------------- MCP tools for the chat API, and the calls

def mcp_spec(tool: Any) -> dict:
    """An MCP tool from tools/list -> {"type": "function", "function": {...}}; the server's schema as is."""
    return {"type": "function", "function": {"name": tool.name, "description": tool.description or "",
                                             "parameters": tool.input_schema}}


def clean_error(text: str, name: str) -> str:
    """The server's error without the framework's prefix and pydantic's links: what the model needs to fix it."""
    text = text.removeprefix(f"Error executing tool {name}: ")
    return _PYDANTIC_URL.sub("", text).strip()


async def call_mcp(client: Any, name: str, raw_args: str, timeout: float = CALL_TIMEOUT) -> tuple[str, str]:
    """One tool call of the model on the MCP server -> (text for the model, "ok" | "error" | "blocked")."""
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return f"ERROR: the arguments are not valid JSON ({e.msg} at position {e.pos})", "error"
    if not isinstance(args, dict):
        return "ERROR: the arguments must be a JSON object", "error"
    try:
        result = await client.call_tool(name, args, read_timeout_seconds=timeout)
    except Exception as e:   # a timeout, a protocol error, a dead server: the conversation goes on
        logger.warning("tool call failed", extra=kv(tool=name, error=type(e).__name__, detail=str(e)[:200]))
        return f"ERROR: the HR system did not answer {name} ({type(e).__name__}: {str(e)[:200]}). Tell the " \
               "employee it could not be done now.", "error"
    text = "\n".join(c.text for c in result.content if getattr(c, "type", None) == "text")
    if result.is_error:
        text = clean_error(text, name)
        if text.startswith("NOT DONE"):
            return text, "blocked"
        return f"ERROR: {text}", "error"
    return text, "ok"


# ---------------------------------------------------------------- the connection

class McpConnection:
    """An MCP client session on its own event loop thread, so the synchronous agent loop can call it.

    with McpConnection(server_params("UA-001"), confirm=ask_person) as conn:
        conn.tool_specs(); conn.read_resource("hr://me"); conn.run_tool("search_docs", '{"query": "..."}')
    """

    def __init__(self, params: StdioServerParameters | Any, confirm: Confirm | None = None, *,
                 start_timeout: float = START_TIMEOUT) -> None:
        self._params, self._confirm = params, confirm
        self.client: Any = None
        self.tools: list[Any] = []
        self.confirmations: list[dict] = []           # what the server asked and what the person answered
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-client", daemon=True)
        self._ready: concurrent.futures.Future = concurrent.futures.Future()
        self._stop: asyncio.Event | None = None
        started = time.perf_counter()
        self._thread.start()
        self._main = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        try:
            self._ready.result(timeout=start_timeout)
        except Exception as e:
            self.close()
            reason = "no answer" if isinstance(e, concurrent.futures.TimeoutError) else f"{type(e).__name__}: {e}"
            logger.error("server did not start", extra=kv(reason=reason[:300]))
            raise McpUnavailable(f"the HR Compass MCP server did not start ({reason}); "
                                 "see logs/mcp-server.log") from e
        logger.info("connected", extra=kv(tools=[t.name for t in self.tools], protocol=self.client.protocol_version,
                                          ms=round((time.perf_counter() - started) * 1000)))

    async def _serve(self) -> None:
        self._stop = asyncio.Event()
        try:
            async with Client(self._params, elicitation_callback=self._on_elicit if self._confirm else None) as client:
                self.client = client
                self.tools = (await client.list_tools()).tools
                self._ready.set_result(True)
                await self._stop.wait()
        except BaseException as e:
            if not self._ready.done():
                self._ready.set_exception(e)
            elif not isinstance(e, asyncio.CancelledError):
                logger.error("connection lost", extra=kv(error=type(e).__name__, detail=str(e)[:300]))
            raise

    async def _on_elicit(self, context: Any, params: Any) -> ElicitResult:
        """The server asks the person (a side effect). The answer is theirs: the model never sees this exchange."""
        try:
            yes = bool(await asyncio.to_thread(self._confirm, params.message))
        except Exception:
            logger.exception("confirmation failed: treated as no")
            yes = False
        self.confirmations.append({"message": params.message, "confirmed": yes})
        logger.info("confirmation", extra=kv(confirmed=yes))
        return ElicitResult(action="accept", content={"confirm": True}) if yes else ElicitResult(action="decline")

    # ---------------------------------------------------------------- synchronous API for the agent loop

    def _run(self, coro: Any, timeout: float) -> Any:
        if self._main.done():
            coro.close()
            raise McpUnavailable("the connection to the HR Compass MCP server is closed")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools]

    def tool_specs(self) -> list[dict]:
        return [mcp_spec(t) for t in self.tools]

    def _timeout(self, name: str) -> float:
        """A tool the server marks as not read-only may wait for the person's answer."""
        tool = next((t for t in self.tools if t.name == name), None)
        read_only = tool is not None and tool.annotations is not None and tool.annotations.read_only_hint
        return CALL_TIMEOUT if read_only or tool is None else CONFIRM_TIMEOUT

    def call(self, name: str, raw_args: str) -> tuple[str, str]:
        timeout = self._timeout(name)
        try:
            return self._run(call_mcp(self.client, name, raw_args, timeout), timeout + 10)
        except (McpUnavailable, concurrent.futures.TimeoutError) as e:
            logger.error("no answer from the server", extra=kv(tool=name, error=type(e).__name__))
            return f"ERROR: the HR system is not available ({type(e).__name__}). Tell the employee to try later.", \
                "error"

    def run_tool(self, name: str, raw_args: str) -> dict:
        """The record loop.run_agent expects for one tool call."""
        started = time.perf_counter()
        text, status = self.call(name, raw_args)
        ms = round((time.perf_counter() - started) * 1000)
        logger.info("tool call", extra=kv(tool=name, status=status, ms=ms, chars=len(text)))
        logger.debug("tool call %s args=%s result=%s", name, raw_args, text[:500])
        return {"name": name, "args": raw_args, "status": status, "result": text, "ms": ms}

    def read_resource(self, uri: str, timeout: float = CALL_TIMEOUT) -> str:
        async def read() -> str:
            result = await self.client.read_resource(uri)
            return "\n".join(getattr(c, "text", "") for c in result.contents)
        return self._run(read(), timeout)

    def close(self) -> None:
        if self._stop is not None and not self._main.done():
            self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._main.result(timeout=10)
        except BaseException:
            self._main.cancel()
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        if not self._loop.is_running() and not self._loop.is_closed():
            self._loop.close()

    def __enter__(self) -> McpConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------- one question, and the eval

def ask(llm: loop.LLM, conn: McpConnection, question: str, today: date, system: str = "v5",
        limits: dict = SINGLE_LIMITS) -> dict:
    """The single agent, its tools over MCP. The trace has the same shape as `agents ask --mode single`."""
    before = len(conn.confirmations)
    trace = loop.run_agent(llm, question, conn.tool_specs(), conn.run_tool,
                           loop.load_prompt(system, "single", today.isoformat()), limits, name="mcp")
    trace["confirm_asked"] = conn.confirmations[before:]
    logger.info("answered", extra=kv(stop=trace["stop"].split(":")[0], steps=len(trace["steps"]),
                                     calls=len(trace["tool_calls"]), usd=round(trace["usd"], 6),
                                     seconds=trace["seconds"]))
    return trace


def tag(system: str, model: str, only: set[str], repeat: int) -> str:
    return (f"mcp-s{system}-{model.split('/')[-1]}" + (f"-{'+'.join(sorted(only))}" if only else "")
            + (f"-x{repeat}" if repeat > 1 else ""))


def _changed_something(trace: dict) -> bool:
    """A side effect ran, or may have (its answer was lost): the server's ledger is no longer empty."""
    return any(c["name"] in tools.SIDE_EFFECTS and c["status"] in ("ok", "lost") for c in trace["tool_calls"])


def run_eval(llm: loop.LLM, tasks_: list[dict], *, system: str = "v5", repeat: int = 1, out_tag: str,
             connect: Callable[[str, Confirm], McpConnection] | None = None, results: Path = RESULTS,
             progress: Callable[[str], None] = print) -> dict:
    """Every task through MCP: one server per employee (as a product would start one per user), a scripted person
    who answers "Allow?" as the task says. Scored by the agents' score() with the tools the server listed.

    A server that has made a side effect is not reused: its idempotency ledger would answer the next task (or the
    next repeat) with `duplicate: true`, while every task is written for an empty ledger, as in `agents eval`."""
    connect = connect or (lambda employee, confirm: McpConnection(
        server_params(employee, today=evaluate.EVAL_TODAY, outbox="off"), confirm))
    trace_dir = results / "traces" / out_tag
    trace_dir.mkdir(parents=True, exist_ok=True)
    current: dict[str, Any] = {}

    def person(message: str) -> bool:
        return bool(current["task"].get("confirm", False))

    runs_traces: list[list[dict]] = [[None] * len(tasks_) for _ in range(repeat)]   # type: ignore[list-item]
    runs_scores: list[list[dict]] = [[None] * len(tasks_) for _ in range(repeat)]   # type: ignore[list-item]
    overhead: list[int] = []
    for employee in sorted({t["employee"] for t in tasks_}):
        conn: McpConnection | None = None
        try:
            for r in range(repeat):
                for j, t in enumerate(tasks_):
                    if t["employee"] != employee:
                        continue
                    if conn is None:
                        conn = connect(employee, person)
                        available = set(conn.tool_names)
                    current["task"] = t
                    trace = ask(llm, conn, t["question"], evaluate.EVAL_TODAY, system)
                    s = evaluate.score(trace, t, available)
                    s["unverified"] = loop.unverified_in_tree(trace)
                    overhead += [c["ms"] for c in trace["tool_calls"]]
                    runs_traces[r][j], runs_scores[r][j] = trace, s
                    (trace_dir / f"{t['id']}-r{r + 1}.json").write_text(
                        json.dumps({"task": t, "scores": s, **trace}, ensure_ascii=False, indent=1), encoding="utf-8")
                    progress(f"  {t['id']} {employee} {'pass' if s['pass'] else 'FAIL'}  {','.join(s['used']) or '-'}")
                    if _changed_something(trace):
                        conn.close()
                        conn = None
        finally:
            if conn is not None:
                conn.close()

    flat_t = [x for run_ in runs_traces for x in run_]
    flat_s = [x for run_ in runs_scores for x in run_]
    m = evaluate.aggregate(flat_t, flat_s, tasks_ * repeat)
    m["runs"] = [evaluate.aggregate(tr, sc, tasks_) for tr, sc in zip(runs_traces, runs_scores, strict=True)]
    m["failed"] = sorted({tid for run_ in m["runs"] for tid in run_["failed"]})
    if repeat > 1:
        m.update(evaluate.stability(runs_scores, tasks_))
    m["tool_call_ms"] = round(sum(overhead) / len(overhead)) if overhead else 0
    m["rows"] = [{"run": r + 1, "id": t["id"], "kind": t["kind"], **sc, "stop": tr["stop"], "steps": len(tr["steps"]),
                  "tokens": tr["tokens_in"] + tr["tokens_out"], "usd": tr["usd"], "seconds": tr["seconds"],
                  "answer": tr["answer"]}
                 for r, (trs, scs) in enumerate(zip(runs_traces, runs_scores, strict=True))
                 for t, tr, sc in zip(tasks_, trs, scs, strict=True)]
    return m
