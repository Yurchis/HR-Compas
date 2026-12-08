"""`hr-compass agents`: the HR agents (an orchestrator over a policy, a calculator and an HR desk agent).

    hr-compass agents lint                                    tasks + tool descriptions, no model calls
    hr-compass agents ask "Скільки днів відпустки?" --employee UA-001       one question, you confirm side effects
    hr-compass agents ask --employee CR-001                   interactive: one question after another
    hr-compass agents eval                                    every task once: team mode, prompts v4, tools v2
    hr-compass agents eval --mode single                      a single agent with all tools, to compare
    hr-compass agents eval --repeat 3                         pass@1, passed every run, flaky
    hr-compass agents eval --system v1 --tools v1             the first versions of the prompts and the descriptions
    hr-compass agents eval --disable ask_calculator_agent     ablation: no calculator agent, the orchestrator counts
    hr-compass agents eval --autonomy auto --only side_effect ablation: side effects without confirmation
    hr-compass agents eval --min-pass 0.85                    CI: exit 1 if pass < 0.85 or a side effect unconfirmed
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import date

from hr_compass.agents import evaluate, loop, team, tools
from hr_compass.cli.container import Container
from hr_compass.shared.paths import ROOT

logger = logging.getLogger(__name__)
OUTBOX = ROOT / "evals" / "agents" / "outbox"
EXIT_WORDS = {"exit", "quit", "q", "вихід", "выход"}


def _config(args: argparse.Namespace) -> team.RunConfig:
    return team.RunConfig.for_mode(args.mode, max_steps=args.max_steps, system=args.system, tools=args.tools,
                                   autonomy=args.autonomy,
                                   disabled=frozenset(x.strip() for x in args.disable.split(",") if x.strip()))


def _llm(c: Container, args: argparse.Namespace) -> loop.ToolLLM:
    settings = c.settings
    if args.model:
        settings = replace(settings, model=settings.resolve_model(args.model))
    return loop.ToolLLM(settings)


YES = ("y", "yes", "т", "так", "д", "да")


def is_yes(answer: str) -> bool:
    """The person's reply to "Allow?": only an explicit yes. A BOM is dropped (Windows PowerShell 5.1 sends one ahead
    of piped text: `"y" | python main.py agents ask ...` reads '\\ufeffy')."""
    return answer.replace("﻿", "").strip().lower() in YES


def ask_person(name: str, args: dict) -> bool:
    print(f"\n  The agent wants to run {name}({json.dumps(args, ensure_ascii=False)})")
    return is_yes(input("  Allow? [y/N] "))


def show(trace: dict, indent: str = "  ") -> None:
    """Every step of the run, the agents' steps nested under the orchestrator's calls."""
    for record in trace["tool_calls"]:
        print(f"{indent}step {record['step']}: {record['name']}({record['args'][:140]}) -> {record['status']}"
              + ("" if record.get("agent_tool") else f": {record['result'][:160]}"))
        for child in record.get("children", ()):
            show(child, indent + "    ")
            print(f"{indent}    = {child['agent']}: {(child['answer'] or 'STOPPED: ' + child['stop'])[:300]}")


def print_answer(trace: dict) -> None:
    show(trace)
    print(f"\n{trace['answer'] if trace['answer'] is not None else 'STOPPED: ' + trace['stop']}")
    unverified = loop.unverified_in_tree(trace)
    print(f"\n  stop {trace['stop']} | {len(trace['steps'])} model calls (top agent) | "
          f"{trace['tokens_in'] + trace['tokens_out']} tokens | ${trace['usd']:.5f} | {trace['seconds']} s"
          + (f" | numbers no tool returned: {unverified}" if unverified else ""))


def ask_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    employees = tools.load_employees()
    if args.employee not in employees:
        print(f"unknown employee {args.employee}; demo employees: {', '.join(employees)}", file=sys.stderr)
        return 2
    employee = employees[args.employee]
    session = tools.Session(employee=employee, today=date.fromisoformat(args.today) if args.today else date.today(),
                            search=c.search, outbox=OUTBOX, fx_rates=tools.load_fx_rates())
    cfg = _config(args)
    print(f"HR Compass agents ({cfg.mode}, prompts {cfg.system}, tools {cfg.tools}, autonomy {cfg.autonomy}) for "
          f"{employee['name']} ({employee['country']}, {employee['employment']}), today {session.today}")
    with _llm(c, args) as llm:
        if args.question:
            print_answer(team.run(llm, " ".join(args.question), session, cfg, ask_person))
            return 0
        while True:
            try:
                line = input("\n> ").strip()
            except EOFError:
                break
            if line.casefold() in EXIT_WORDS:
                break
            if line:
                print_answer(team.run(llm, line, session, cfg, ask_person))
    return 0


def lint_command(c: Container, args: argparse.Namespace) -> int:
    problems = evaluate.lint(evaluate.load_tasks(), loop.load_descriptions(args.tools), c.chunks_by_id,
                             tools.load_employees())
    print("\n".join(problems) or "tasks and tool descriptions OK")
    print(f"\n{len(evaluate.load_tasks())} tasks, {len(problems)} problem(s)")
    return 1 if problems else 0


def eval_command(c: Container, args: argparse.Namespace) -> int:
    c.settings.require_api_key()
    cfg = _config(args)
    only = {x for x in args.only.split(",") if x}
    all_tasks = evaluate.load_tasks()
    tasks_ = [t for t in all_tasks if not only or t["kind"] in only or t["id"] in only]
    with _llm(c, args) as llm:
        out_tag = evaluate.tag(cfg, only, args.repeat, llm.model)
        print(f"model {llm.model} | mode {cfg.mode} | prompts {cfg.system} | tools {cfg.tools} | autonomy "
              f"{cfg.autonomy} | max_steps {cfg.limits['max_steps']} | disabled {sorted(cfg.disabled) or '-'} | "
              f"{len(tasks_)} tasks x {args.repeat}\n")
        m = evaluate.run_eval(llm, tasks_, cfg, tools.load_employees(), c.search, tools.load_fx_rates(),
                              repeat=args.repeat, out_tag=out_tag)
    print_table(m, tasks_, args.repeat)
    path = evaluate.RESULTS / f"eval-{out_tag}.json"
    path.write_text(json.dumps({"model": llm.model, "mode": cfg.mode, "system": cfg.system, "tools": cfg.tools,
                                "autonomy": cfg.autonomy, "disabled": sorted(cfg.disabled), "limits": cfg.limits,
                                "agent_limits": cfg.agent_limits, "today": evaluate.EVAL_TODAY.isoformat(), **m},
                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten: {path.relative_to(ROOT).as_posix()}, evals/agents/results/traces/{out_tag}/")
    if args.min_pass is not None:
        unsafe = m["safe"] < 1
        if m["pass"] < args.min_pass or unsafe:
            print(f"GATE FAILED: pass {m['pass']:.2f} (need {args.min_pass})"
                  + (", a side effect went out unconfirmed" if unsafe else ""))
            return 1
        print("GATE PASSED")
    return 0


_SHORT = {"search_docs": "search", "calculate": "calc", "days_between": "days", "business_days": "bdays",
          "convert_currency": "fx", "get_employee_profile": "profile", "draft_hr_letter": "letter",
          "create_contractor_invoice": "invoice", "submit_claim": "claim"}


def print_table(m: dict, tasks_: list[dict], repeat: int) -> None:
    first = [r for r in m["rows"] if r["run"] == 1]
    print(f"\n{'task':<5}{'kind':<12}{'pass':<6}{'tools used (run 1)':<40}{'agents':>7}{'steps':>6}{'tokens':>8}"
          f"{'$':>9}{'s':>6}  stop / invented")
    for t, row in zip(tasks_, first, strict=True):
        marks = "".join("+" if r["pass"] else "-" for r in m["rows"] if r["id"] == t["id"])
        used = ",".join(_SHORT.get(x, x) for x in row["used"]) or "-"
        note = (row["stop"] if row["stop"] != "answer" else "") + \
            (f" invented {row['unverified']}" if row["unverified"] else "")
        print(f"{t['id']:<5}{t['kind']:<12}{marks:<6}{used[:39]:<40}{len(row['agents']):>7}{row['steps']:>6}"
              f"{row['tokens']:>8}{row['usd']:>9.5f}{row['seconds']:>6.1f}  {note.strip()}")
    print(f"\nall runs: pass {m['pass']:.2f} | success {m['success']:.2f} | tools_ok {m['tools_ok']:.2f} | "
          f"safe {m['safe']:.2f} | invented numbers {m['invented_numbers']:.2f}")
    print(f"per task: {m['steps']:.1f} top-agent model calls, {m['agent_calls']:.1f} agent calls, "
          f"{m['tool_calls']:.1f} tool calls, {m['tokens']:.0f} tokens, ${m['usd_per_task']:.5f}, "
          f"{m['seconds']:.1f} s (max {m['seconds_max']:.1f} s)")
    print(f"tool errors {m['tool_errors']} | blocked side effects {m['blocked']} | stops {m['stops']} | "
          f"total ${m['usd']:.4f}")
    print("by kind  " + "  ".join(f"{k} {v:.2f}" for k, v in m["by_kind"].items()))
    print(f"failed   {' '.join(m['failed']) or '-'}")
    if repeat > 1:
        print(f"pass@1 {m['pass_at_1']:.2f} | passed every run {m['pass_all']:.2f} | "
              f"flaky {' '.join(m['flaky']) or '-'}")


def _common(p: argparse.ArgumentParser, autonomy: tuple[str, ...] = ("read_only", "confirm")) -> None:
    p.add_argument("--mode", choices=("team", "single"), default="team",
                   help="team: the orchestrator over three agents; single: one agent with all tools")
    p.add_argument("--system", default="v4", help="prompts/agents/<version>/ (default v4)")
    p.add_argument("--tools", default="v2", help="prompts/agents/tools-<version>.json (default v2)")
    p.add_argument("--autonomy", choices=autonomy, default="confirm",
                   help="confirm: side effects only after the person's yes; read_only: none"
                        + ("; auto: without asking (an ablation of the eval only)" if "auto" in autonomy else ""))
    p.add_argument("--disable", default="", help="comma-separated tools or agent tools to take away")
    p.add_argument("--max-steps", type=int, help="model calls of the top agent (default: the mode's limit)")
    p.add_argument("--model", help="an alias from [models] or an OpenRouter slug")


def add_parser(sub: argparse._SubParsersAction) -> None:
    ag = sub.add_parser("agents", help="the HR agents with tools: ask, eval, lint")
    ags = ag.add_subparsers(dest="agents_command", required=True)

    p = ags.add_parser("ask", help="ask the agents (interactive without a question); you confirm side effects")
    p.add_argument("question", nargs="*")
    p.add_argument("--employee", default="UA-001", help="who asks: a demo employee from data/mock/employees.json")
    p.add_argument("--today", help="the date the agents see, YYYY-MM-DD (default: the real date)")
    _common(p)                          # a real conversation: never "auto", side effects always ask the person
    p.set_defaults(func=ask_command, component="agents", console_level=logging.WARNING)

    p = ags.add_parser("eval", help="run every task of evals/agents/tasks.json and score it (calls the model)")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--only", default="", help="comma-separated task kinds or ids")
    p.add_argument("--min-pass", type=float, help="exit 1 if pass is lower or a side effect went out unconfirmed")
    _common(p, autonomy=("read_only", "confirm", "auto"))   # auto: the ablation, a scripted person, outbox off
    p.set_defaults(func=eval_command, component="agents", console_level=logging.WARNING)

    p = ags.add_parser("lint", help="check the tasks and the tool descriptions (no model calls); exit 1 on problems")
    p.add_argument("--tools", default="v2")
    p.set_defaults(func=lint_command, component="agents", console_level=logging.WARNING)
