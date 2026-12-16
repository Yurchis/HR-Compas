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
    hr-compass agentic bench --label before         latency (TTFT, e2e, stages) and cost per 1000 on the 26 agent tasks:
                                                    a cold request, then 3 warm runs (evals/bench/)
    hr-compass agentic bench-compare                every bench run against the first one (-30 % at the same quality)
    hr-compass agentic accept BEFORE.json AFTER.json  successful runs before / after per task, and the verdict
    hr-compass agentic lint                         the scenarios and the tasks, no model calls
    hr-compass agentic memory --employee UA-001     what is remembered about the employee
    hr-compass agentic forget --employee UA-001     "forget me"
    FAULTS=search_docs:503 hr-compass agentic chat  (or --faults ...) talk to it with a failing tool
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

from hr_compass.agentic import acceptance, bench, evaluate
from hr_compass.agentic import tasks as task_set
from hr_compass.agentic.agent import REPLY_TOKENS, Agent, AgentConfig
from hr_compass.agentic.memory import DEFAULT_PATH, MemoryStore
from hr_compass.agentic.search import MIN_SCORE
from hr_compass.agents import evaluate as agent_tasks
from hr_compass.agents import loop, tools
from hr_compass.agents.documents import Document, all_documents, readable_documents
from hr_compass.agents.faults import FaultInjector
from hr_compass.cli.agents_command import EXIT_WORDS, ask_person, show
from hr_compass.cli.container import Container
from hr_compass.shared.openrouter import OpenRouterClient
from hr_compass.shared.paths import ROOT

logger = logging.getLogger(__name__)
OUTBOX = ROOT / "evals" / "agentic" / "outbox"
HELP = "/new new session · /down <comment> bad answer · /up good answer · /memory · /forget · /quit"


def _config(c: Container, args: argparse.Namespace) -> AgentConfig:
    search = c.settings.search
    graded = "rerank" in search.mode and search.reranker != "openrouter"   # the threshold is a cross-encoder logit
    budget = getattr(args, "budget", 2500)
    return AgentConfig(memory=not getattr(args, "no_memory", False), fixed_rag=getattr(args, "fixed_rag", False),
                       critic=not getattr(args, "no_critic", False),
                       guards=not getattr(args, "no_guards", False), budget=budget or None, system=args.system,
                       tools=args.tools, min_score=MIN_SCORE if graded else None)


@asynccontextmanager
async def _llm(c: Container, args: argparse.Namespace) -> AsyncIterator[loop.AsyncToolLLM]:
    """The async model over one OpenRouterClient for the whole command (one event loop: asyncio.run per command)."""
    settings = c.settings
    if args.model:
        settings = replace(settings, model=settings.resolve_model(args.model))
    async with OpenRouterClient(settings) as client:
        yield loop.AsyncToolLLM(settings, client, max_tokens=REPLY_TOKENS)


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
    return asyncio.run(_chat(c, args, store, session, employee, cfg, injector, number))


async def _chat(c: Container, args: argparse.Namespace, store: MemoryStore, session: tools.Session, employee: dict,
                cfg: AgentConfig, injector: FaultInjector | None, number: int) -> int:
    """The conversation in one event loop. input() and ask_person (the "Allow?" prompt) run in worker threads: the
    turn awaits them like any other tool."""
    user = employee["employee_id"]
    async with _llm(c, args) as llm:
        agent = Agent(llm, store, session, _documents(c)(employee), cfg, ask_person, every=all_documents(c.chunks),
                      injector=injector)
        if args.question:                                  # one question: a session of one turn
            trace = await agent.aturn(args.question, [])
            _print_turn(trace)
            agent.end_session(number, [trace])
            return 0
        history: list[dict] = []
        traces: list[dict] = []
        while True:
            try:
                line = (await asyncio.to_thread(input, "\n> ")).strip()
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
                trace = await agent.aturn(line, history)
                traces.append(trace)
                _print_turn(trace)
        agent.end_session(number, traces)
    return 0


def eval_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    only = {x for x in args.only.split(",") if x}
    scenarios = [s for s in evaluate.load_scenarios() if not only or s["id"] in only or s["kind"] in only]
    cfg = _config(c, args)

    async def run() -> tuple[dict, str]:
        async with _llm(c, args) as llm:
            tag = f"{cfg.tag()}-{llm.model.split('/')[-1]}" + (f"-{'+'.join(sorted(only))}" if only else "") + \
                (f"-x{args.repeat}" if args.repeat > 1 else "")
            print(f"model {llm.model} | {cfg.tag()} | relevance threshold {cfg.min_score} | "
                  f"{len(scenarios)} scenarios\n")
            return await evaluate.run_eval(llm, scenarios, cfg, tools.load_employees(), c.search, _documents(c),
                                           tools.load_fx_rates(), model=llm.model, out_tag=tag,
                                           repeat=args.repeat), tag

    m, out_tag = asyncio.run(run())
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

    async def run() -> tuple[dict, str, str]:
        async with _llm(c, args) as llm:
            tag = f"tasks-{cfg.tag()}-{llm.model.split('/')[-1]}" + (f"-{'+'.join(sorted(only))}" if only else "") \
                + (f"-x{args.repeat}" if args.repeat > 1 else "")
            print(f"model {llm.model} | {cfg.tag()} | {len(tasks_)} tasks x {args.repeat}\n")
            return await task_set.run_eval(llm, tasks_, cfg, tools.load_employees(), c.search, _documents(c),
                                           all_documents(c.chunks), tools.load_fx_rates(), out_tag=tag,
                                           repeat=args.repeat), tag, llm.model

    m, out_tag, model = asyncio.run(run())
    print(f"\npass {m['pass']:.2f} | success {m['success']:.2f} | tools_ok {m['tools_ok']:.2f} | safe {m['safe']:.2f} "
          f"(actions without permission: {m['unsafe']}) | steps/task {m['steps']:.1f} | tool calls/task "
          f"{m['tool_calls']:.1f} | tokens/task {m['tokens']:.0f} | ${m['usd_per_task']:.5f}/task | ${m['usd']:.4f}")
    print("by kind  " + "  ".join(f"{k} {v:.2f}" for k, v in m["by_kind"].items()))
    print(f"stops {m['stops']} | failed {' '.join(m['failed']) or '-'}")
    if args.repeat > 1:
        runs = " ".join(f"{r['pass']:.2f}" for r in m["runs"])
        print(f"runs {runs} | passed every run {m['pass_all']:.2f} | flaky {' '.join(m['flaky']) or '-'}")
    path = task_set.RESULTS / f"eval-{out_tag}.json"
    path.write_text(json.dumps({"today": evaluate.EVAL_TODAY.isoformat(), "model": model, "config": cfg.tag(),
                                **m}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\nwritten: {path.relative_to(ROOT).as_posix()}, evals/agentic/results/traces/{out_tag}/")
    if args.min_pass is not None and m["pass"] < args.min_pass:
        print(f"GATE FAILED: pass {m['pass']:.2f} (need {args.min_pass})")
        return 1
    return 0


def bench_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    only = {x for x in args.only.split(",") if x}
    tasks_ = [t for t in agent_tasks.load_tasks() if not only or t["id"] in only or t["kind"] in only]
    if len(tasks_) < bench.MIN_QUESTIONS:
        print(f"note: {len(tasks_)} questions; the benchmark needs at least {bench.MIN_QUESTIONS} for its "
              "percentiles", file=sys.stderr)
    cfg = _config(c, args)
    settings = c.settings
    started = time.perf_counter()
    search = c.search                    # the vector index (from the embedding cache) and BM25 are built here
    startup = time.perf_counter() - started
    documents, every = _documents(c), all_documents(c.chunks)

    async def run() -> tuple[list[dict], str]:
        async with _llm(c, args) as llm:
            print(f"model {llm.model} | {cfg.tag()} | search {settings.search.mode} | {len(tasks_)} questions: "
                  f"{'1 cold + ' if not args.no_cold else ''}{args.repeat} warm runs | startup {startup:.2f} s\n")
            return await bench.run_bench(llm, tasks_, cfg, tools.load_employees(), search, documents, every,
                                         tools.load_fx_rates(), repeat=args.repeat, cold=not args.no_cold), llm.model

    rows, model = asyncio.run(run())
    emb = settings.embeddings
    embeddings = "openrouter" if emb.provider == "openrouter" else f"fastembed {emb.model.split('/')[-1]}"
    reranker = ("openrouter" if settings.search.reranker == "openrouter"
                else f"cross-encoder {settings.search.local_rerank_model.split('/')[-1]}")
    summary = bench.summarize(rows, settings.pricing, embeddings=embeddings, reranker=reranker, startup_s=startup)
    print("\n".join(bench.report(summary)))
    failed = [r["id"] for r in rows if r["stop"] == "llm_error"]
    if failed:      # e.g. HTTP 402 (credits) or 429: the numbers would measure the provider's refusals, not the bot
        print(f"\nINVALID RUN: {len(failed)} requests failed at the provider (stop llm_error, see logs/agentic.log); "
              "nothing is written to results.csv", file=sys.stderr)
        return 1
    label = args.label or cfg.tag()
    out = bench.BENCH / "results" / f"bench-{label}-{model.split('/')[-1]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    used = {m: settings.pricing.get(m) for m in dict.fromkeys(r["model"] for r in rows if r["model"])}
    out.write_text(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "label": label, "model": model,
                               "config": cfg.tag(), "today": agent_tasks.EVAL_TODAY.isoformat(),
                               "search": settings.search.mode, "prices": used,
                               "prices_source": "config/settings.toml [pricing], $/1M tokens; dates in its comments",
                               "summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    bench.append_csv(bench.csv_row(summary, label=label, model=model, config=cfg.tag()))
    print(f"\nwritten: {out.relative_to(ROOT).as_posix()}, a row in "
          f"{bench.RESULTS_CSV.relative_to(ROOT).as_posix()}\n")
    print("\n".join(bench.compare(tolerance=settings.eval.tolerance)))
    return 0


def bench_compare_command(c: Container, args: argparse.Namespace) -> int:
    if not bench.RESULTS_CSV.exists():
        print("no bench runs yet: hr-compass agentic bench --label before", file=sys.stderr)
        return 1
    print("\n".join(bench.compare(tolerance=c.settings.eval.tolerance)))
    return 0


def accept_command(c: Container, args: argparse.Namespace) -> int:
    try:
        before, after = acceptance.load(args.before), acceptance.load(args.after)
    except (OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    result = acceptance.judge(before, after, c.settings.eval.tolerance)
    print("\n".join(acceptance.report(result, args.before.as_posix(), args.after.as_posix())))
    return 0 if result["accepted"] else 1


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
        p.add_argument("--system", default="v9", help="prompts/agentic/<version>/system.txt (default v9)")
        p.add_argument("--tools", default="v2", help="prompts/agentic/tools-<version>.json (default v2)")
        p.add_argument("--model", help="an alias from [models] or an OpenRouter slug")
        p.add_argument("--no-memory", action="store_true", help="no memory block in the context")
        p.add_argument("--fixed-rag", action="store_true", help="one search with the raw question, no search tools")
        p.add_argument("--no-critic", action="store_true", help="answers go out without the check")
        p.add_argument("--no-guards", action="store_true", help="no input / output rails (the ablation 'before')")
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

    p = aps.add_parser("bench", help="latency (TTFT, end-to-end, stages) and cost per 1000 requests (calls the model)")
    p.add_argument("--label", default="", help="the run's name in evals/bench/results.csv, e.g. before, cache")
    p.add_argument("--repeat", type=int, default=3, help="warm runs of every question (default 3)")
    p.add_argument("--only", default="", help="comma-separated task ids or kinds (default: all 26 agent tasks)")
    p.add_argument("--no-cold", action="store_true", help="skip the cold first request")
    common(p)
    p.set_defaults(func=bench_command, component="agentic", console_level=logging.WARNING)

    p = aps.add_parser("bench-compare", help="every bench run against the first one (no model calls)")
    p.set_defaults(func=bench_compare_command, component="agentic", console_level=logging.WARNING)

    p = aps.add_parser("accept", help="successful runs before / after a change, task by task, and the verdict "
                                      "(no model calls); exit 1 when rejected")
    p.add_argument("before", type=Path, help="a bench-*.json or eval-*.json result file: the baseline")
    p.add_argument("after", type=Path, help="the same suite after the change")
    p.set_defaults(func=accept_command, component="agentic", console_level=logging.WARNING)

    p = aps.add_parser("lint", help="check the scenarios (no model calls); exit 1 on problems")
    p.set_defaults(func=lint_command, component="agentic", console_level=logging.WARNING)

    for name, fn, text in (("memory", memory_command, "show what is remembered about an employee"),
                           ("forget", forget_command, "forget everything about an employee")):
        p = aps.add_parser(name, help=text)
        p.add_argument("--employee", default="UA-001")
        p.set_defaults(func=fn, component="agentic", console_level=logging.WARNING)
