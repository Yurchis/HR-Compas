"""The HR agents: an orchestrator whose tools are three agents, each with its own prompt and tools.

    orchestrator ──ask_policy_agent──────► policy agent      search_docs                       (RAG)
                 ──ask_calculator_agent──► calculator agent  calculate, days_between, business_days, convert_currency
                 ──ask_hr_desk_agent─────► hr desk agent     get_employee_profile, draft_hr_letter,
                                                             create_contractor_invoice*, submit_claim*

Every agent is the same loop (loop.run_agent) with other tools and another system prompt; an agent used as a tool
gets one task text from the orchestrator and returns its final answer. Agents never talk to each other: the
orchestrator reads a rule from the policy agent and hands the numbers to the calculator. The guard sits in the
executor of the leaf tools, so a side effect needs a person's yes whoever asks for it.

mode "single" is the baseline for comparison: one model with all leaf tools and one prompt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from hr_compass.agents import loop, tools
from hr_compass.agents.faults import FaultInjector
from hr_compass.agents.tools import AgentTaskArgs, Session


@dataclass(frozen=True)
class Agent:
    prompt: str                       # prompts/agents/<version>/<prompt>.txt
    tools: tuple[str, ...]


AGENTS = {
    "ask_policy_agent": Agent("policy", ("search_docs",)),
    "ask_calculator_agent": Agent("calculator", ("calculate", "days_between", "business_days", "convert_currency")),
    "ask_hr_desk_agent": Agent("hr_desk", ("get_employee_profile", "draft_hr_letter", "create_contractor_invoice",
                                           "submit_claim")),
}
LEAF_TOOLS = tuple(tools.FUNCS)

ORCHESTRATOR_LIMITS = {"max_steps": 8, "max_tokens": 60_000, "max_usd": 0.03, "max_seconds": 150, "max_repeats": 2}
AGENT_LIMITS = {"max_steps": 5, "max_tokens": 20_000, "max_usd": 0.01, "max_seconds": 50, "max_repeats": 2}
SINGLE_LIMITS = {"max_steps": 8, "max_tokens": 40_000, "max_usd": 0.02, "max_seconds": 90, "max_repeats": 2}


@dataclass(frozen=True)
class RunConfig:
    mode: Literal["team", "single"] = "team"
    system: str = "v4"                # prompts/agents/<system>/*.txt
    tools: str = "v2"                 # prompts/agents/tools-<tools>.json
    autonomy: str = "confirm"         # read_only | confirm | auto
    disabled: frozenset[str] = frozenset()    # leaf tools or agent tools taken away (ablation)
    limits: dict = field(default_factory=lambda: dict(ORCHESTRATOR_LIMITS))
    agent_limits: dict = field(default_factory=lambda: dict(AGENT_LIMITS))

    def leaf(self, names: tuple[str, ...]) -> list[str]:
        """The leaf tools an agent gets: not disabled, no side effects in read-only mode."""
        return [n for n in names if n not in self.disabled
                and not (self.autonomy == "read_only" and n in tools.SIDE_EFFECTS)]

    def agents(self) -> list[str]:
        return [n for n in AGENTS if n not in self.disabled]

    @classmethod
    def for_mode(cls, mode: Literal["team", "single"] = "team", *, max_steps: int | None = None,
                 **kwargs: object) -> RunConfig:
        """The default limits of the mode's top agent, with an optional step limit (ablation)."""
        limits = default_limits(mode)
        if max_steps is not None:
            limits["max_steps"] = max_steps
        return cls(mode=mode, limits=limits, **kwargs)  # type: ignore[arg-type]


def default_limits(mode: str) -> dict:
    return dict(SINGLE_LIMITS if mode == "single" else ORCHESTRATOR_LIMITS)


def run(llm: loop.LLM, question: str, session: Session, cfg: RunConfig,
        confirm: Callable[[str, dict], bool], injector: FaultInjector | None = None) -> dict:
    """Answer one question for `session`; the trace of the top agent, its agents' traces inside its tool calls.
    `injector`: FAULTS on the leaf tools."""
    descriptions = loop.load_descriptions(cfg.tools)
    today = session.today.isoformat()

    def leaf_runner(names: list[str]) -> Callable[[str, str], dict]:
        return loop.make_runner(tools.bind(session, names), cfg.autonomy, confirm, injector=injector)

    if cfg.mode == "single":
        names = cfg.leaf(LEAF_TOOLS)
        return loop.run_agent(llm, question, loop.tool_specs(descriptions, names), leaf_runner(names),
                              loop.load_prompt(cfg.system, "single", today), cfg.limits, name="single")

    children: list[dict] = []

    def agent_tool(agent: Agent) -> Callable[[AgentTaskArgs], dict]:
        names = cfg.leaf(agent.tools)
        specs = loop.tool_specs(descriptions, names)
        system = loop.load_prompt(cfg.system, agent.prompt, today)

        def ask(args: AgentTaskArgs) -> dict:
            child = loop.run_agent(llm, args.task, specs, leaf_runner(names), system, cfg.agent_limits,
                                   name=agent.prompt)
            children.append(child)
            if child["stop"] != "answer":
                raise RuntimeError(f"the {agent.prompt} agent stopped without an answer ({child['stop']}); "
                                   f"what it had: {child['answer'][:300]}")
            return {"agent": agent.prompt, "answer": child["answer"]}
        return ask

    names = cfg.agents()
    available = {n: agent_tool(AGENTS[n]) for n in names}
    models = dict.fromkeys(names, AgentTaskArgs)
    # A whole agent: never retried, and no thread timeout. Its own limits (max_seconds, max_steps) bound it, and it
    # may wait for the person to confirm a side effect: a timeout here would leave it running in the background
    # while the employee is told nothing was done.
    runner = loop.make_runner(available, cfg.autonomy, confirm, args_models=models,
                              timeout=None, children=children, retry=loop.NO_RETRY)
    return loop.run_agent(llm, question, loop.tool_specs(descriptions, names, args=models), runner,
                          loop.load_prompt(cfg.system, "orchestrator", today), cfg.limits, name="orchestrator")
