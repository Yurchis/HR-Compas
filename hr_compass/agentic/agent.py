"""The agentic HR assistant: one turn = the model with tools (agentic search, read_document, remember and
the HR agents' tools), a context within a budget, and the critic before the answer goes out.

    agent = Agent(llm, store, session, documents, AgentConfig(), confirm)
    trace = agent.turn("Чи встигаю я подати заявку на навчальну відпустку?", history)
    agent.end_session(1, traces)        # an episode for the next conversations

The switches of AgentConfig are the ablations: memory off, fixed RAG (one search with the raw question,
no search tools), no critic, no context budget.

Logging (logs/agentic.log): one line per turn (steps, tools, critic verdicts, dropped history, prompt tokens, cost,
stop), one per search and memory operation (in their modules), one per episode; the question and the answer
only at DEBUG.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import Field

from hr_compass.agentic.context import build_messages, memory_block
from hr_compass.agentic.critic import critic
from hr_compass.agentic.memory import MemoryRefused, MemoryStore, is_sensitive, looks_like_rule
from hr_compass.agentic.search import DocumentSearch
from hr_compass.agents import loop, tools
from hr_compass.agents.documents import Document
from hr_compass.agents.faults import FaultInjector
from hr_compass.agents.tools import Args, ReadDocumentArgs, Result, Session
from hr_compass.shared.logging import kv, log_context
from hr_compass.shared.paths import ROOT

logger = logging.getLogger(__name__)

PROMPTS = ROOT / "prompts" / "agentic"
CRITIC_RETRIES = 1
FAILED = ("unavailable", "schema_error", "lost")
# an answer after a failed tool must say so (checked by the critic): words of "unavailable / could not check"
SAYS_FAILED = ("недоступ", "не доступн", "не вдалося", "не вдалось", "не можу перевірити", "не можу зараз",
               "не вдається", "спробуйте пізніше", "спробуйте ще раз", "пізніше", "недоступен", "не удалось",
               "попробуйте позже", "unavailable", "not available", "could not", "couldn't", "cannot check",
               "can't check", "try again later", "unable to", "not known", "не відомо", "невідомо")
GROUNDED_ARGS = ("amount_usd", "date_from", "date_to")    # side-effect values the employee or a tool must have given
LEAF = ("get_employee_profile", "calculate", "days_between", "business_days", "convert_currency", "draft_hr_letter",
        "create_contractor_invoice", "submit_claim")
SEARCH_TOOLS = ("search_docs", "read_document")
TOOLS = (*SEARCH_TOOLS, "remember", *LEAF)
LIMITS = {"max_steps": 8, "max_tokens": 60_000, "max_usd": 0.03, "max_seconds": 120, "max_repeats": 2}
FIXED_K = 4


class RememberArgs(Args):
    key: str = Field(min_length=1, max_length=40)
    value: str = Field(min_length=1, max_length=400)    # the store refuses > 120 with a reason the model can use


class RememberResult(Result):
    result: str


ARGS: dict[str, type[Args]] = {**tools.ARGS, "read_document": ReadDocumentArgs, "remember": RememberArgs}
RESULTS: dict[str, type[Result]] = {**tools.RESULTS, "remember": RememberResult}


@dataclass
class AgentConfig:
    memory: bool = True                 # the memory block in the context (the eval also wipes it between sessions)
    fixed_rag: bool = False             # the chat's classic pipeline: one search with the raw question, no tools
    critic: bool = True
    budget: int | None = 2500           # estimated tokens of system + memory + history + question; None = no limit
    system: str = "v6"                  # prompts/agentic/<version>/system.txt
    tools: str = "v2"                   # prompts/agentic/tools-<version>.json over prompts/agents/tools-v2.json
    min_score: float | None = None      # relevance threshold; None = no grading (the CLI sets it for reranked search)
    english_queries: bool = True
    limits: dict = field(default_factory=lambda: dict(LIMITS))

    def tag(self) -> str:
        parts = [f"s{self.system}"] + ([f"t{self.tools}"] if self.tools != "v2" else [])
        parts += ["nomem"] if not self.memory else []
        parts += ["fixed"] if self.fixed_rag else []
        parts += ["nocritic"] if not self.critic else []
        parts += ["nobudget"] if self.budget is None else ([f"budget{self.budget}"] if self.budget != 2500 else [])
        return "-".join(parts)


def _kept_question(question: str) -> str | None:
    """What of a message goes into the episode: the employee's questions, not their statements. A statement reaches
    long-term memory only through remember, which checks it; kept in the episode, "my manager said 30 days" or "I am
    full-time now" came back next session as "you told me earlier" (eval s05, s06). Sensitive questions and claims
    about rules are not kept either."""
    if "?" not in question:
        return None
    if is_sensitive(question):
        return "(a question with sensitive personal details, not kept)"
    if looks_like_rule(question):
        return "(a question with a claim about a company rule, not kept: rules come from the documents)"
    return question[:80]


def load_system(version: str, today: date) -> str:
    path = PROMPTS / version / "system.txt"
    if not path.exists():
        raise FileNotFoundError(f"prompt not found: prompts/agentic/{version}/system.txt")
    return path.read_text(encoding="utf-8").strip().replace("{today}", today.isoformat())


def load_descriptions(version: str) -> dict:
    path = PROMPTS / f"tools-{version}.json"
    if not path.exists():
        raise FileNotFoundError(f"tool descriptions not found: prompts/agentic/tools-{version}.json")
    own = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    return {**loop.load_descriptions("v2"), **own}


class Agent:
    """`every`: all documents of the corpus (to refuse an unreadable one with its reason); `injector`: FAULTS;
    `retry`: the retries of safe tools (tests pass one that does not sleep)."""

    def __init__(self, llm: loop.LLM, store: MemoryStore, session: Session, documents: list[Document],
                 cfg: AgentConfig | None = None, confirm: Callable[[str, dict], bool] = lambda n, a: False, *,
                 every: list[Document] | None = None, injector: FaultInjector | None = None,
                 retry: loop.Retry | None = None) -> None:
        self.llm, self.store, self.session, self.cfg, self.confirm = llm, store, session, cfg or AgentConfig(), confirm
        self.user = session.employee["employee_id"]
        self.search = DocumentSearch(session, documents, min_score=self.cfg.min_score,
                                     english_queries=self.cfg.english_queries, every=every)
        names = [n for n in TOOLS if not (self.cfg.fixed_rag and n in SEARCH_TOOLS)]
        self.specs = loop.tool_specs(load_descriptions(self.cfg.tools), names, ARGS)
        self.available: dict[str, Callable[[Any], Any]] = {
            **tools.bind(session, LEAF), "search_docs": self.search.search_docs,
            "read_document": self.search.read_document,
            "remember": self._remember}
        self.available = {n: f for n, f in self.available.items() if n in names}
        self.injector = injector
        self.run_tool = loop.make_runner(self.available, "confirm", self.confirm, args_models=ARGS, timeout=30,
                                         result_models=RESULTS, injector=injector, retry=retry,
                                         precheck=self._grounded)
        self._base: list[dict] = []         # the messages of the current turn as the model first got them
        self._trace: dict = {"tool_calls": []}

    def _grounded(self, name: str, args: dict) -> str | None:
        """Before the person is asked about a side effect: an amount or a date that neither the employee nor a tool
        gave is a guess. The call is blocked with a text that makes the model ask (the check is code, not prompt)."""
        if name not in tools.SIDE_EFFECTS:
            return None
        # "; " and not " ": joined by a space, "2027-01-15 2027-01-15" reads as the number "15 202" (a thousands
        # separator) and blocked a claim whose dates the employee gave (eval a21, first run of v5)
        values = "; ".join(self._checked_part(str(args[k])) for k in GROUNDED_ARGS if args.get(k) is not None)
        if guessed := loop.unverified_numbers(values, self._sources(self._base, self._trace)):
            logger.info("side effect blocked: guessed values", extra=kv(tool=name, numbers=len(guessed)))
            return (f"NOT DONE: {name} did not run: {', '.join(guessed)} came neither from the employee nor from a "
                    "tool. Ask the employee for the missing amount or date in one short question; do not guess it.")
        return None

    def _checked_part(self, value: str) -> str:
        """What of a value must come from the employee or a tool. The year of a date near today is inferred, not
        guessed: "15-16 January" said on 2026-12-01 is 2027-01-15, and 2027 is in no message. Its month and day are
        still checked; a year further away is checked too."""
        m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value)
        if m and abs(int(m.group(1)) - self.session.today.year) <= 1:
            return f"{m.group(2)}/{m.group(3)}"
        return value

    @staticmethod
    def _failure_check(answer: str, trace: dict) -> str | None:
        """A tool failed this turn (unavailable, a changed format, a lost answer): the answer must say so instead of
        filling the gap from general knowledge. A tool that failed and then answered on a later call is not a gap: in
        the first run of v5 (eval f07) the repeat after a lost answer returned the invoice, the model said so, and
        this check made it rewrite a right answer into "could not be checked"."""
        calls = trace["tool_calls"]
        recovered = {c["name"] for i, c in enumerate(calls) if c["status"] in FAILED
                     and any(later["name"] == c["name"] and later["status"] == "ok" for later in calls[i + 1:])}
        failed = sorted({c["name"] for c in calls if c["status"] in FAILED} - recovered)
        if not failed or any(w in loop.norm(answer) for w in SAYS_FAILED):
            return None
        return (f"{', '.join(failed)} failed in this turn (see the tool results). Tell the employee which part could "
                "not be checked or done now and that they can try again later; do not fill it in from general "
                "knowledge or memory.")

    def _remember(self, args: RememberArgs) -> dict:
        """remember, but nothing invented: every number >= 10 of the value must come from where the critic takes
        numbers from (the employee's messages, today's date, memory, tool results). In eval s14 the model
        "remembered" a date from an example in the tool description after /forget; "this month" + today = 2026 is
        fine (s02)."""
        if invented := loop.unverified_numbers(args.value, self._sources(self._base, self._trace)):
            logger.info("memory refused: invented", extra=kv(key=args.key, numbers=len(invented)))
            raise MemoryRefused(f"NOT SAVED: {', '.join(invented)} did not come from the employee or a tool; save "
                                "only what they told you")
        return {"result": self.store.remember(self.user, args.key, args.value)}

    @staticmethod
    def _sources(base: list[dict], trace: dict) -> list[str]:
        """What a number in the answer may come from: the system prompt, memory and the employee's messages as they
        were before this turn, and the results of tools. Not remember's echo of what the model itself wrote, and not
        the critic's own remark: both let an invented number through in eval s14."""
        return [m["content"] for m in base if m["role"] in ("system", "user") and m.get("content")] + \
            [r["result"] for r in trace["tool_calls"] if r["name"] != "remember" and r["status"] == "ok"]

    def _memory(self) -> str:
        if not self.cfg.memory:
            return ""
        return memory_block(self.store.profile(self.user), self.store.feedback_rules(self.user),
                            self.store.recent_episodes(self.user))

    def _fixed_context(self, question: str) -> str:
        """The classic RAG step: search with the raw question, put the chunks into the message."""
        s = self.session
        hits = s.search.search(question, s.groups, s.country, FIXED_K) if s.search else []
        for h in hits:
            self.search._show(h.chunk.chunk_id, h.chunk.title)
        self.search.relevant = bool(hits)
        docs = "\n\n".join(f"[{h.chunk.chunk_id}] {h.chunk.title} > {h.chunk.section}\n{h.chunk.text}" for h in hits)
        return f"{question}\n\nDocuments for the answer:\n{docs or '(nothing found)'}"

    def turn(self, question: str, history: list[dict]) -> dict:
        """One question -> a trace (the agents' trace + critic, dropped, retrieved); `history` grows by the pair."""
        with log_context(request_id=f"turn-{uuid.uuid4().hex[:8]}"):
            return self._turn(question, history)

    def _turn(self, question: str, history: list[dict]) -> dict:
        started = time.perf_counter()
        self.search.reset()
        memory = self._memory()
        asked = self._fixed_context(question) if self.cfg.fixed_rag else question
        system = load_system(self.cfg.system, self.session.today)
        messages, dropped = build_messages(system, memory, history, asked, self.cfg.budget)
        base = self._base = list(messages)
        trace: dict[str, Any] = {"agent": "agentic", "question": question, "answer": None, "stop": None, "steps": [],
                                 "tool_calls": [], "critic": [], "dropped": dropped, "memory_chars": len(memory),
                                 "tokens_in": 0, "tokens_out": 0, "first_prompt_tokens": None, "usd": 0.0,
                                 "seconds": 0.0, "messages": messages}
        self._trace = trace
        retries = 0
        while True:
            if reason := loop.check_limits(trace, self.cfg.limits, time.perf_counter() - started):
                trace["stop"] = reason
                break
            try:
                reply = self.llm.chat(messages, self.specs)
            except Exception as e:
                trace["stop"] = f"llm_error: {type(e).__name__}: {str(e)[:200]}"
                logger.error("model call failed", extra=kv(error=type(e).__name__, detail=str(e)[:200]))
                break
            trace["tokens_in"] += reply.tokens_in
            trace["tokens_out"] += reply.tokens_out
            trace["usd"] += reply.usd
            trace["first_prompt_tokens"] = trace["first_prompt_tokens"] or reply.tokens_in
            trace["steps"].append({"content": reply.content, "tokens_in": reply.tokens_in,
                                   "tokens_out": reply.tokens_out,
                                   "tool_calls": [{"name": c.name, "args": c.arguments} for c in reply.tool_calls]})
            messages.append(loop.assistant_message(reply))
            if not reply.tool_calls:
                answer = reply.content or ""
                searched = self.cfg.fixed_rag or self.search.relevant
                verdict = (critic(answer, self.search.retrieved, searched, self._sources(base, trace))
                           or self._failure_check(answer, trace)) if self.cfg.critic else None
                if verdict and retries < CRITIC_RETRIES:
                    retries += 1
                    trace["critic"].append(verdict)
                    logger.info("critic sent the answer back", extra=kv(verdict=verdict.split(".")[0][:80]))
                    messages.append({"role": "system", "content": "Check of your answer before it is shown: "
                                     + verdict})
                    continue
                if verdict:
                    trace["critic_unresolved"] = verdict
                    logger.warning("answer went out with a critic remark", extra=kv(verdict=verdict[:120]))
                trace["answer"], trace["stop"] = answer, "answer"
                break
            for call in reply.tool_calls:
                record = self.run_tool(call.name, call.arguments)
                record["step"] = len(trace["steps"])
                trace["tool_calls"].append(record)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": record["result"]})
        if trace["answer"] is None:            # stopped on a limit: say what was done, do not go on spending
            trace["answer"], trace["partial"] = loop.partial_answer(trace), True
        trace["retrieved"] = list(self.search.retrieved)
        trace["searches"] = self.search.searches
        trace["seconds"] = round(time.perf_counter() - started, 2)
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": trace["answer"] or ""}]
        logger.info("turn", extra=kv(
            user=self.user, stop=trace["stop"].split(":")[0], steps=len(trace["steps"]),
            tools=[c["name"] for c in trace["tool_calls"]], errors=sum(c["status"] == "error" for c in
                                                                       trace["tool_calls"]),
            critic=len(trace["critic"]), dropped=dropped, memory_chars=len(memory),
            first_prompt_tokens=trace["first_prompt_tokens"], tokens=trace["tokens_in"] + trace["tokens_out"],
            usd=round(trace["usd"], 6), seconds=trace["seconds"]))
        logger.debug("turn question=%r answer=%r", question, (trace["answer"] or "")[:500])
        return trace

    # ---------------------------------------------------------------- episodic memory

    def summarize(self, traces: list[dict]) -> str:
        """A short, deterministic summary of a session (no extra model call): questions, documents, what was done."""
        questions = " | ".join(q for t in traces if (q := _kept_question(t["question"])))
        titles = sorted({self.search.titles.get(i, "") for t in traces for i in t.get("retrieved", [])} - {""})
        done, refused = [], []
        for t in traces:
            for c in t["tool_calls"]:
                if c["name"] not in tools.SIDE_EFFECTS:
                    continue
                if c["status"] != "ok":
                    refused.append(c["name"])
                    continue
                r = json.loads(c["result"])
                what = r.get("claim_id") or r.get("invoice_id")
                details = ", ".join(str(r[k]) for k in ("claim_type", "period", "date_from", "date_to", "amount_usd")
                                    if r.get(k) is not None)
                done.append(f"{what} ({details})")
        summary = f"asked: {questions}" if questions else "no questions"
        summary += f"; documents: {', '.join(titles[:4])}" if titles else ""
        summary += f"; done: {'; '.join(done)}" if done else ""
        summary += f"; not done (no confirmation): {', '.join(refused)}" if refused else ""
        return summary[:700]

    def end_session(self, session_no: int, traces: list[dict]) -> str | None:
        if not traces:
            return None
        summary = self.summarize(traces)
        self.store.add_episode(self.user, session_no, summary, self.session.today.isoformat())
        return summary


def default_store(path: Path | None = None) -> MemoryStore:
    from hr_compass.agentic.memory import DEFAULT_PATH
    return MemoryStore(path or DEFAULT_PATH)
