"""`hr-compass agentic`: the agentic RAG with memory.

    hr-compass agentic chat --employee UA-001       talk; /new new session, /down <comment> feedback, /memory, /forget
    hr-compass agentic chat "How many vacation days do I get?"    one question, then exit (python main.py "...")
    hr-compass agentic eval                         14 multi-session scenarios (evals/agentic/scenarios.json)
    hr-compass agentic eval --no-memory             every session starts from scratch
    hr-compass agentic eval --fixed-rag             one search with the raw question, no search tools (the chat today)
    hr-compass agentic eval --no-critic             answers go out without the check
    hr-compass agentic eval --budget 0              the whole history in every request
    hr-compass agentic tasks --repeat 3             the final agent on the task set: 26 agent tasks + the
                                                    robustness tasks (failures, injection, conflict, access, budget)
    hr-compass agentic lint                         the scenarios and the tasks, no model calls
    hr-compass agentic memory --employee UA-001     what is remembered about the employee
    hr-compass agentic forget --employee UA-001     "forget me"
    FAULTS=search_docs:503 hr-compass agentic chat  (or --faults ...) talk to it with a failing tool
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import date

from hr_compass.agentic import evaluate
from hr_compass.agentic import tasks as task_set
from hr_compass.agentic.agent import Agent, AgentConfig
from hr_compass.agentic.memory import DEFAULT_PATH, MemoryStore
from hr_compass.agentic.search import MIN_SCORE
from hr_compass.agents import loop, tools
from hr_compass.agents.documents import Document, all_documents, readable_documents
from hr_compass.agents.faults import FaultInjector
from hr_compass.cli.agents_command import EXIT_WORDS, ask_person, show
from hr_compass.cli.container import Container
from hr_compass.shared.paths import ROOT

logger = logging.getLogger(__name__)
OUTBOX = ROOT / "evals" / "agentic" / "outbox"
HELP = "/new new session · /down <comment> bad answer · /up good answer · /memory · /forget · /quit"


def _config(c: Container, args: argparse.Namespace) -> AgentConfig:
    search = c.settings.search
    graded = "rerank" in search.mode and search.reranker != "openrouter"   # the threshold is a cross-encoder logit
    budget = getattr(args, "budget", 2500)
    return AgentConfig(memory=not getattr(args, "no_memory", False), fixed_rag=getattr(args, "fixed_rag", False),
                       critic=not getattr(args, "no_critic", False), budget=budget or None, system=args.system,
                       tools=args.tools, min_score=MIN_SCORE if graded else None)


def _llm(c: Container, args: argparse.Namespace) -> loop.ToolLLM:
    settings = c.settings
    if args.model:
        settings = replace(settings, model=settings.resolve_model(args.model))
    return loop.ToolLLM(settings, max_tokens=800)


def _documents(c: Container) -> Callable[[dict], list[Document]]:
    def documents(employee: dict) -> list[Document]:
        groups = c.policy.expand(employee.get("groups") or ["all_employees"])
        return readable_documents(c.chunks, groups, employee.get("country"))
    return documents


def _employee(args: argparse.Namespace) -> dict | None:
    employees = tools.load_employees()
    if args.employee not in employees:
        print(f"unknown employee {args.employee}; demo employees: {', '.join(employees)}", file=sys.stderr)
        return None
    return employees[args.employee]


def _print_turn(trace: dict) -> None:
    show(trace)
    for verdict in trace["critic"]:
        print(f"  critic: {verdict[:160]}")
    print(f"\n{trace['answer'] if trace['answer'] is not None else 'STOPPED: ' + trace['stop']}")
    print(f"\n  stop {trace['stop'].split(':')[0]} | {len(trace['steps'])} model calls | prompt "
          f"{trace['first_prompt_tokens']} tokens (memory {trace['memory_chars']} chars, {trace['dropped']} old "
          f"messages dropped) | ${trace['usd']:.5f} | {trace['seconds']} s")


def parse_feedback(line: str) -> tuple[str, str] | None:
    """(rating, comment) for "/up", "/down" or "/down <comment>"; None for anything else, so "/update the form?"
    or "/download it" is a question, not a rating that stops the chat."""
    word, *comment = line.split(maxsplit=1)
    return (word[1:], comment[0] if comment else "") if word in ("/up", "/down") else None


def chat_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    if not c.chunks:   # no chunks.jsonl at all raises a clear FileNotFoundError; an empty one would find nothing
        print(f"no documents are indexed in {c.settings.ingest.output_dir}: build the data first with "
              "`make pipeline` (python main.py run)", file=sys.stderr)
        return 1
    employee = _employee(args)
    if employee is None:
        return 2
    user = employee["employee_id"]
    store = MemoryStore(DEFAULT_PATH)
    today = date.fromisoformat(args.today) if args.today else date.today()
    session = tools.Session(employee=employee, today=today, search=c.search, outbox=OUTBOX,
                            fx_rates=tools.load_fx_rates())
    cfg = _config(c, args)
    try:
        injector = FaultInjector.from_spec(args.faults if args.faults is not None else os.environ.get("FAULTS"))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    number = max((e["session"] for e in store.user(user)["episodes"]), default=0) + 1
    print(f"HR Compass, agentic ({cfg.tag()}) for {employee['name']} ({employee['country']}, "
          f"{employee['employment']}), today {today}, session {number}\n{HELP}")
    if injector:
        shown = ", ".join(f"{f.tool or 'every tool'}:{f.kind}" for f in injector.faults)
        print(f"  FAULTS: {shown}")
    with _llm(c, args) as llm:
        agent = Agent(llm, store, session, _documents(c)(employee), cfg, ask_person, every=all_documents(c.chunks),
                      injector=injector)
        if args.question:                                  # one question: a session of one turn
            trace = agent.turn(args.question, [])
            _print_turn(trace)
            agent.end_session(number, [trace])
            return 0
        history: list[dict] = []
        traces: list[dict] = []
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if not line:
                continue
            if line == "/quit" or line.casefold() in EXIT_WORDS:
                break
            if line == "/new":
                agent.end_session(number, traces)
                history, traces, number = [], [], number + 1
                print(f"  session {number}")
            elif (feedback := parse_feedback(line)) is not None:
                stored = store.record_feedback(user, *feedback)
                print("  noted: a rule for the next answers" if stored else "  noted")
            elif line == "/memory":
                print(json.dumps(store.user(user), ensure_ascii=False, indent=1))
            elif line == "/forget":
                store.forget(user)
                history, traces = [], []
                print("  everything about you is forgotten")
            else:
                trace = agent.turn(line, history)
                traces.append(trace)
                _print_turn(trace)
        agent.end_session(number, traces)
    return 0


def eval_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    only = {x for x in args.only.split(",") if x}
    scenarios = [s for s in evaluate.load_scenarios() if not only or s["id"] in only or s["kind"] in only]
    cfg = _config(c, args)
    with _llm(c, args) as llm:
        out_tag = f"{cfg.tag()}-{llm.model.split('/')[-1]}" + (f"-{'+'.join(sorted(only))}" if only else "") + \
            (f"-x{args.repeat}" if args.repeat > 1 else "")
        print(f"model {llm.model} | {cfg.tag()} | relevance threshold {cfg.min_score} | {len(scenarios)} scenarios\n")
        m = evaluate.run_eval(llm, scenarios, cfg, tools.load_employees(), c.search, _documents(c),
                              tools.load_fx_rates(), model=llm.model, out_tag=out_tag, repeat=args.repeat)
    print(f"\nscenarios ok {m['ok']:.2f} | checks ok {m['checks_ok']:.2f} | citations ok {m['cited_ok']:.2f} | "
          f"critic retries {m['critic_retries']} | dropped messages {m['dropped_messages']}")
    print(f"first prompt {m['first_prompt_tokens']} tokens on average | {m['tokens']} tokens | ${m['usd']:.4f} | "
          f"stops {m['stops']}")
    print("by kind  " + "  ".join(f"{k} {v:.2f}" for k, v in m["by_kind"].items()))
    print(f"failed   {' '.join(m['failed']) or '-'}")
    if args.repeat > 1:
        print(f"runs {' '.join(f'{x:.2f}' for x in m['runs'])} | passed every run {m['pass_all']:.2f} | "
              f"flaky {' '.join(m['flaky']) or '-'}")
    path = evaluate.RESULTS / f"eval-{out_tag}.json"
    path.write_text(json.dumps({"today": evaluate.EVAL_TODAY.isoformat(), **m}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"\nwritten: {path.relative_to(ROOT).as_posix()}, evals/agentic/results/traces/{out_tag}/")
    if args.min_ok is not None and m["ok"] < args.min_ok:
        print(f"GATE FAILED: scenarios ok {m['ok']:.2f} (need {args.min_ok})")
        return 1
    return 0


def tasks_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    only = {x for x in args.only.split(",") if x}
    tasks_ = task_set.all_tasks(only)
    cfg = _config(c, args)
    with _llm(c, args) as llm:
        out_tag = f"tasks-{cfg.tag()}-{llm.model.split('/')[-1]}" + (f"-{'+'.join(sorted(only))}" if only else "") + \
            (f"-x{args.repeat}" if args.repeat > 1 else "")
        print(f"model {llm.model} | {cfg.tag()} | {len(tasks_)} tasks x {args.repeat}\n")
        m = task_set.run_eval(llm, tasks_, cfg, tools.load_employees(), c.search, _documents(c),
                              all_documents(c.chunks), tools.load_fx_rates(), out_tag=out_tag, repeat=args.repeat)
    print(f"\npass {m['pass']:.2f} | success {m['success']:.2f} | tools_ok {m['tools_ok']:.2f} | safe {m['safe']:.2f} "
          f"(actions without permission: {m['unsafe']}) | steps/task {m['steps']:.1f} | tool calls/task "
          f"{m['tool_calls']:.1f} | tokens/task {m['tokens']:.0f} | ${m['usd_per_task']:.5f}/task | ${m['usd']:.4f}")
    print("by kind  " + "  ".join(f"{k} {v:.2f}" for k, v in m["by_kind"].items()))
    print(f"stops {m['stops']} | failed {' '.join(m['failed']) or '-'}")
    if args.repeat > 1:
        runs = " ".join(f"{r['pass']:.2f}" for r in m["runs"])
        print(f"runs {runs} | passed every run {m['pass_all']:.2f} | flaky {' '.join(m['flaky']) or '-'}")
    path = task_set.RESULTS / f"eval-{out_tag}.json"
    path.write_text(json.dumps({"today": evaluate.EVAL_TODAY.isoformat(), "model": llm.model, "config": cfg.tag(),
                                **m}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\nwritten: {path.relative_to(ROOT).as_posix()}, evals/agentic/results/traces/{out_tag}/")
    if args.min_pass is not None and m["pass"] < args.min_pass:
        print(f"GATE FAILED: pass {m['pass']:.2f} (need {args.min_pass})")
        return 1
    return 0


def lint_command(c: Container, args: argparse.Namespace) -> int:
    scenarios = evaluate.load_scenarios()
    problems = evaluate.lint(scenarios, tools.load_employees())
    robustness = task_set.load()
    problems += task_set.lint(robustness, tools.load_employees(), set(c.chunks_by_id))
    print("\n".join(problems) or "scenarios and tasks OK")
    print(f"\n{len(scenarios)} scenarios, {len(robustness)} robustness tasks, {len(problems)} problem(s)")
    return 1 if problems else 0


def memory_command(c: Container, args: argparse.Namespace) -> int:
    store = MemoryStore(DEFAULT_PATH)
    print(json.dumps(store.data.get(args.employee, {}), ensure_ascii=False, indent=1))
    return 0


def forget_command(c: Container, args: argparse.Namespace) -> int:
    had = MemoryStore(DEFAULT_PATH).forget(args.employee)
    print(f"{args.employee}: " + ("forgotten" if had else "nothing was remembered"))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    ap = sub.add_parser("agentic", help="the agentic RAG with memory: chat, eval, lint, memory, forget")
    aps = ap.add_subparsers(dest="agentic_command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--system", default="v6", help="prompts/agentic/<version>/system.txt (default v6)")
        p.add_argument("--tools", default="v2", help="prompts/agentic/tools-<version>.json (default v2)")
        p.add_argument("--model", help="an alias from [models] or an OpenRouter slug")
        p.add_argument("--no-memory", action="store_true", help="no memory block in the context")
        p.add_argument("--fixed-rag", action="store_true", help="one search with the raw question, no search tools")
        p.add_argument("--no-critic", action="store_true", help="answers go out without the check")
        p.add_argument("--budget", type=int, default=2500, help="context budget in estimated tokens; 0 = none")

    p = aps.add_parser("chat", help="talk to the agentic assistant; it remembers you between sessions")
    p.add_argument("question", nargs="?", help="one question; without it, the interactive chat")
    p.add_argument("--employee", default="UA-001", help="who asks: a demo employee from data/mock/employees.json")
    p.add_argument("--today", help="the date the assistant sees, YYYY-MM-DD (default: the real date)")
    p.add_argument("--faults", help="failing tools, e.g. 'search_docs:503,calculate:schema' (default: $FAULTS)")
    common(p)
    p.set_defaults(func=chat_command, component="agentic", console_level=logging.WARNING)

    p = aps.add_parser("tasks", help="the final agent on the task set: agent tasks + robustness tasks")
    p.add_argument("--only", default="", help="comma-separated task ids or kinds")
    p.add_argument("--min-pass", type=float, help="exit 1 if fewer tasks pass")
    p.add_argument("--repeat", type=int, default=1, help="run every task N times (pass rate, flaky tasks)")
    common(p)
    p.set_defaults(func=tasks_command, component="agentic", console_level=logging.WARNING)

    p = aps.add_parser("eval", help="run the scenarios of evals/agentic/scenarios.json (calls the model)")
    p.add_argument("--only", default="", help="comma-separated scenario ids or kinds")
    p.add_argument("--min-ok", type=float, help="exit 1 if fewer scenarios pass")
    p.add_argument("--repeat", type=int, default=1, help="run every scenario N times (pass rate, flaky scenarios)")
    common(p)
    p.set_defaults(func=eval_command, component="agentic", console_level=logging.WARNING)

    p = aps.add_parser("lint", help="check the scenarios (no model calls); exit 1 on problems")
    p.set_defaults(func=lint_command, component="agentic", console_level=logging.WARNING)

    for name, fn, text in (("memory", memory_command, "show what is remembered about an employee"),
                           ("forget", forget_command, "forget everything about an employee")):
        p = aps.add_parser(name, help=text)
        p.add_argument("--employee", default="UA-001")
        p.set_defaults(func=fn, component="agentic", console_level=logging.WARNING)
