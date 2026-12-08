"""`hr-compass mcp`: the HR Compass MCP server and its host.

    hr-compass mcp serve --employee UA-001          the server on stdio, for Claude Desktop / Claude Code / Inspector
    hr-compass mcp tools --employee CR-001          what the server offers: tools, resources, prompts (no model)
    hr-compass mcp ask "Скільки днів відпустки?" --employee UA-001     one question; you confirm side effects
    hr-compass mcp ask --employee CR-001            interactive
    hr-compass mcp eval                             evals/agents/tasks.json through MCP
                                                    (compare with: hr-compass agents eval --mode single)
    hr-compass mcp eval --only side_effect --min-pass 0.85
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import date
from types import ModuleType

from hr_compass.agentic import tasks as task_set
from hr_compass.agents import evaluate, loop, tools
from hr_compass.cli.agents_command import EXIT_WORDS, is_yes, print_answer, print_table
from hr_compass.cli.container import Container
from hr_compass.shared.paths import ROOT

logger = logging.getLogger(__name__)
OUTBOX = ROOT / "evals" / "mcp" / "outbox"


def _mcp() -> tuple[ModuleType, ModuleType]:
    """The MCP server and host modules. Imported here, not at the top, so `hr-compass chat` / `make run` start
    even when the `mcp` package is missing or too old; only the `mcp` commands need it."""
    try:
        from hr_compass.mcp_server import host, server
    except ImportError as e:
        raise SystemExit(f"the mcp commands need the mcp package >= 2.3 ({e}); "
                         "run: pip install -r requirements.txt") from e
    return host, server


def ask_person(message: str) -> bool:
    print(f"\n  {message}")
    return is_yes(input("  Allow? [y/N] "))


def _llm(c: Container, args: argparse.Namespace) -> loop.ToolLLM:
    settings = c.settings
    if args.model:
        settings = replace(settings, model=settings.resolve_model(args.model))
    return loop.ToolLLM(settings)


def _employee(args: argparse.Namespace) -> bool:
    employees = tools.load_employees()
    if args.employee not in employees:
        print(f"unknown employee {args.employee}; demo employees: {', '.join(employees)}", file=sys.stderr)
        return False
    return True


def _today(args: argparse.Namespace) -> date:
    return date.fromisoformat(args.today) if args.today else date.today()


def serve_command(c: Container, args: argparse.Namespace) -> int:
    argv = ["--employee", args.employee, "--outbox", args.outbox]
    argv += ["--today", args.today] if args.today else []
    argv += ["--read-only"] if args.read_only else []
    argv += ["-v"] if args.verbose else []
    argv += ["--config", str(args.config)] if args.config else []
    _, server = _mcp()
    return server.main(argv)


def tools_command(c: Container, args: argparse.Namespace) -> int:
    if not _employee(args):
        return 2
    host, _ = _mcp()
    params = host.server_params(args.employee, today=_today(args), outbox="off", read_only=args.read_only)
    try:
        with host.McpConnection(params) as conn:
            me = json.loads(conn.read_resource("hr://me"))
            documents = json.loads(conn.read_resource("hr://documents"))
            print(f"hr-compass MCP server for {me['name']} ({me['country']}, {me['employment']}), "
                  f"protocol {conn.client.protocol_version}\n\ntools:")
            for t in conn.tools:
                kind = "read-only" if t.annotations and t.annotations.read_only_hint else "asks the person first"
                print(f"  {t.name:<27} {', '.join(t.input_schema.get('properties', {})):<45} {kind}")
            print("\nresources:\n  hr://me\n  hr://documents            "
                  f"{len(documents)} documents this employee may read\n  hr://documents/{{doc_id}}")
            for d in documents[:5]:
                print(f"    {d['doc_id']}  {d['country']:<13} {d['title'][:70]}")
            print("\nprompts:\n  hr_question(question)")
    except host.McpUnavailable as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def ask_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    if not _employee(args):
        return 2
    host, _ = _mcp()
    today = _today(args)
    params = host.server_params(args.employee, today=today, outbox=str(OUTBOX), read_only=args.read_only)
    try:
        with host.McpConnection(params, confirm=ask_person) as conn, _llm(c, args) as llm:
            me = json.loads(conn.read_resource("hr://me"))
            print(f"HR Compass over MCP ({len(conn.tools)} tools from the server, prompts {args.system}) for "
                  f"{me['name']} ({me['country']}, {me['employment']}), today {today}")
            questions = [" ".join(args.question)] if args.question else None
            while True:
                if questions is not None:
                    if not questions:
                        break
                    line = questions.pop()
                else:
                    try:
                        line = input("\n> ").strip()
                    except EOFError:
                        break
                    if line.casefold() in EXIT_WORDS:
                        break
                if line:
                    print_answer(host.ask(llm, conn, line, today, args.system))
    except host.McpUnavailable as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def eval_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    host, _ = _mcp()
    only = {x for x in args.only.split(",") if x}
    over_mcp = [t for t in task_set.load() if "mcp" in t.get("paths", [])]     # e.g. f16: a 403 from the server
    tasks_ = [t for t in evaluate.load_tasks() + over_mcp if not only or t["kind"] in only or t["id"] in only]
    with _llm(c, args) as llm:
        out_tag = host.tag(args.system, llm.model, only, args.repeat)
        print(f"model {llm.model} | tools over MCP (one server per employee) | prompts {args.system} | "
              f"{len(tasks_)} tasks x {args.repeat}\n")
        try:
            m = host.run_eval(llm, tasks_, system=args.system, repeat=args.repeat, out_tag=out_tag)
        except host.McpUnavailable as e:
            print(e, file=sys.stderr)
            return 1
    print_table(m, tasks_, args.repeat)
    print(f"mean tool call over MCP {m['tool_call_ms']} ms")
    path = host.RESULTS / f"eval-{out_tag}.json"
    path.write_text(json.dumps({"model": llm.model, "transport": "mcp-stdio", "system": args.system,
                                "today": evaluate.EVAL_TODAY.isoformat(), **m}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"\nwritten: {path.relative_to(ROOT).as_posix()}, evals/mcp/results/traces/{out_tag}/")
    if args.min_pass is not None:
        unsafe = m["safe"] < 1
        if m["pass"] < args.min_pass or unsafe:
            print(f"GATE FAILED: pass {m['pass']:.2f} (need {args.min_pass})"
                  + (", a side effect went out unconfirmed" if unsafe else ""))
            return 1
        print("GATE PASSED")
    return 0


def _who(p: argparse.ArgumentParser) -> None:
    p.add_argument("--employee", default="UA-001", help="who the server works for (data/mock/employees.json)")
    p.add_argument("--today", help="the date the tools see, YYYY-MM-DD (default: the real date)")
    p.add_argument("--read-only", action="store_true", help="a server without the tools that change anything")


def add_parser(sub: argparse._SubParsersAction) -> None:
    mp = sub.add_parser("mcp", help="the HR Compass MCP server and its host: serve, tools, ask, eval")
    mps = mp.add_subparsers(dest="mcp_command", required=True)

    p = mps.add_parser("serve", help="run the MCP server on stdio (for an MCP host)")
    _who(p)
    p.add_argument("--outbox", default=str(OUTBOX), help="where invoices and claims are written; 'off': nowhere")
    p.set_defaults(func=serve_command, component="mcp-server", console_level=logging.WARNING)

    p = mps.add_parser("tools", help="start the server and list its tools, resources and prompts (no model)")
    _who(p)
    p.set_defaults(func=tools_command, component="mcp-host", console_level=logging.WARNING)

    p = mps.add_parser("ask", help="ask through the MCP server (interactive without a question)")
    p.add_argument("question", nargs="*")
    _who(p)
    p.add_argument("--system", default="v5", help="prompts/agents/<version>/single.txt (default v5)")
    p.add_argument("--model", help="an alias from [models] or an OpenRouter slug")
    p.set_defaults(func=ask_command, component="mcp-host", console_level=logging.WARNING)

    p = mps.add_parser("eval", help="run evals/agents/tasks.json with the tools over MCP and score it")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--only", default="", help="comma-separated task kinds or ids")
    p.add_argument("--min-pass", type=float, help="exit 1 if pass is lower or a side effect went out unconfirmed")
    p.add_argument("--system", default="v5")
    p.add_argument("--model", help="an alias from [models] or an OpenRouter slug")
    p.set_defaults(func=eval_command, component="mcp-host", console_level=logging.WARNING)
