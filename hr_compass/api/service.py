"""What the API does with the agent: one object per request, over the process's Runtime.

ask(employee, question, conversation?)                         POST /v1/ask, /v1/ask/stream
    the employee's memory locked (their other requests wait) -> the conversation (new or theirs, 404 otherwise)
    -> the cache, for the first turn -> the agent's turn with a deadline -> the cost to the daily budget
    -> side effects the model proposed become pending actions -> the conversation and the memory saved
    -> the answer cached if it may be (cache.py)
answer_one(...)                                                the batch worker: one question, read-only
confirm / reject an action                                     the side effect runs here, from code, not the model
end a conversation                                             its episode goes to the memory

Side effects: the agent's `confirm` answers PENDING, so the model tells the employee what will happen, and the call
with its validated arguments is kept as an action. Only POST /v1/actions/{id}/confirm runs it, with exactly those
arguments: a text in a document or in the question cannot make it happen. The tools' own idempotency (the outbox
ledger) makes a repeated confirm return the same record.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from hr_compass.agentic.agent import NO_EVENTS, Agent, TurnEvents
from hr_compass.agentic.context import memory_block
from hr_compass.agentic.critic import cited_ids
from hr_compass.agentic.memory import MemoryStore
from hr_compass.agents import loop, tools
from hr_compass.api import cache, limits
from hr_compass.api.errors import ApiError
from hr_compass.api.middleware import note
from hr_compass.api.runtime import Runtime
from hr_compass.api.schemas import ActionOut, AskOut, Citation, TraceGuard, TraceSpan, TraceTool, TurnTrace, Usage
from hr_compass.api.state import Action, Conversation, compact
from hr_compass.shared.logging import current, kv

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Identity:
    """Who asks: the employee of X-User-Id."""

    employee: dict[str, Any]

    @property
    def employee_id(self) -> str:
        return str(self.employee["employee_id"])



class StreamEvents(TurnEvents):
    """TurnEvents with the start of the stream: the conversation id, as soon as it is known."""

    streaming = True

    async def start(self, conversation_id: str) -> None:
        return None


def action_out(a: Action) -> ActionOut:
    return ActionOut(action_id=a.id, tool=a.tool, args=a.args, status=a.status, result=a.result,  # type: ignore[arg-type]
                     conversation_id=a.conversation_id, created=a.created, expires_at=a.expires_at)


def turn_trace(trace: dict) -> TurnTrace:
    """The agent's trace without its texts (messages, step contents, tool arguments and results, critic remarks,
    guard rules): what the turn's log line holds, for the UI."""
    return TurnTrace(
        seconds=trace.get("seconds", 0.0), model_calls=len(trace.get("steps", [])),
        tool_calls=[TraceTool(name=c["name"], status=c["status"], step=c.get("step"))
                    for c in trace.get("tool_calls", [])],
        critic_returns=len(trace.get("critic", [])), critic_unresolved=bool(trace.get("critic_unresolved")),
        guards=[TraceGuard(stage=g["stage"], decision=g["decision"], ms=g.get("ms")) for g in trace.get("guards", [])],
        searches=trace.get("searches", 0), retrieved=len(trace.get("retrieved", [])),
        dropped_turns=trace.get("dropped", 0), memory_chars=trace.get("memory_chars", 0),
        pii=dict(trace.get("pii") or {}),
        spans=[TraceSpan.model_validate(s) for s in trace.get("spans", [])])


def _unique(proposals: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    seen, out = set(), []
    for name, args in proposals:
        key = (name, json.dumps(args, sort_keys=True))
        if key not in seen:
            seen.add(key)
            out.append((name, args))
    return out


class AgentService:
    def __init__(self, rt: Runtime, llm: loop.AsyncLLM) -> None:
        self.rt, self.llm = rt, llm

    # ---------------------------------------------------------------- building blocks

    def session(self, employee: dict) -> tools.Session:
        rt = self.rt
        return tools.Session(employee=employee, today=rt.today(), search=rt.search,
                             outbox=rt.settings.api.outbox_dir, fx_rates=rt.fx_rates)

    def agent(self, employee: dict, store: MemoryStore, confirm: Any) -> Agent:
        return Agent(self.llm, store, self.session(employee), self.rt.documents(employee), self.rt.agent_config,
                     confirm, every=self.rt.every, tool_slots=self.rt.tool_slots)

    def _cache_key(self, question: str, employee_id: str, store: MemoryStore) -> str:
        rt, cfg = self.rt, self.rt.agent_config
        block = memory_block(store.profile(employee_id), store.feedback_rules(employee_id),
                             store.recent_episodes(employee_id)) if cfg.memory else ""
        return cache.cache_key(question=question, employee_id=employee_id, model=self.llm.model,
                               settings_fingerprint=rt.settings.fingerprint()[:16], config_tag=cfg.tag(),
                               index_version=rt.index_version, today=rt.today().isoformat(), memory_block=block)

    async def _turn(self, agent: Agent, question: str, history: list[dict], events: TurnEvents, user: str) -> dict:
        try:
            async with asyncio.timeout(self.rt.settings.api.request_timeout_s):
                trace = await agent.aturn(question, history, events)
        except TimeoutError:
            raise ApiError("timeout", 504, "The answer took too long; try a narrower question.") from None
        await limits.spend(self.rt.redis, user, trace["usd"])
        if (trace["stop"] or "").startswith("llm_error") and not trace["steps"]:
            raise ApiError("model_unavailable", 502, "The model service is not available right now; try again "
                           "later.", retry_after=30)
        return trace

    @staticmethod
    def _citations(answer: str, retrieved: list[str], titles: dict[str, str]) -> list[Citation]:
        return [Citation(chunk_id=i, title=titles.get(i, "")) for i in cited_ids(answer) if i in retrieved]

    # ---------------------------------------------------------------- a turn

    async def ask(self, who: Identity, question: str, conversation_id: str | None,
                  events: TurnEvents = NO_EVENTS) -> AskOut:
        limit = self.rt.settings.api.max_question_chars
        if len(question) > limit:
            raise ApiError("invalid_request", 422, f"question: at most {limit} characters")
        user = who.employee_id
        async with self.rt.memory.open(user) as store:
            if conversation_id:
                conv = await self.rt.conversations.get(conversation_id, user)
            else:
                session = max((e["session"] for e in store.user(user)["episodes"]), default=0) + 1
                conv = self.rt.conversations.new(user, session, question)
            if isinstance(events, StreamEvents):
                await events.start(conv.id)
            key = self._cache_key(question, user, store) if not conv.history else None
            if key and (hit := await cache.get(self.rt.redis, key)):
                return await self._from_cache(conv, question, hit, events)

            proposals: list[tuple[str, dict]] = []

            def confirm(name: str, args: dict) -> str:
                proposals.append((name, args))
                return loop.PENDING

            history = list(conv.history)
            trace = await self._turn(self.agent(who.employee, store, confirm), question, history, events, user)
            actions = [await self.rt.actions.create(user, conv.id, name, args) for name, args in _unique(proposals)]
            conv.history = history
            conv.traces.append(compact(trace))
            await self.rt.conversations.save(conv)
            if key and not actions and cache.cacheable(trace):
                await cache.put(self.rt.redis, key, {
                    "answer": trace["answer"], "stop": trace["stop"], "model": trace.get("model"),
                    "retrieved": trace["retrieved"], "titles": trace["titles"]}, self.rt.settings.api.cache_ttl_s)
        note(conversation=conv.id[:8], cached=False, stop=trace["stop"].split(":")[0], usd=round(trace["usd"], 6),
             tokens=trace["tokens_in"] + trace["tokens_out"], actions=len(actions))
        return AskOut(answer=trace["answer"] or "", conversation_id=conv.id, request_id=current("request_id"),
                      cached=False, partial=bool(trace.get("partial")), stop=trace["stop"], model=trace.get("model"),
                      citations=self._citations(trace["answer"] or "", trace["retrieved"], trace["titles"]),
                      pending_actions=[action_out(a) for a in actions],
                      usage=Usage(tokens_in=trace["tokens_in"], tokens_cached=trace.get("tokens_cached", 0),
                                  tokens_out=trace["tokens_out"],
                                  usd=round(trace["usd"], 6)),
                      trace=turn_trace(trace))

    async def _from_cache(self, conv: Conversation, question: str, hit: dict, events: TurnEvents) -> AskOut:
        if events.streaming:
            await events.token(hit["answer"])
        conv.history += [{"role": "user", "content": question}, {"role": "assistant", "content": hit["answer"]}]
        conv.traces.append({"question": question, "answer": hit["answer"], "retrieved": hit["retrieved"],
                            "titles": hit["titles"], "stop": hit["stop"], "tool_calls": []})
        await self.rt.conversations.save(conv)
        note(conversation=conv.id[:8], cached=True, stop=hit["stop"], usd=0.0)
        logger.info("answer from the cache", extra=kv(conversation=conv.id[:8]))
        return AskOut(answer=hit["answer"], conversation_id=conv.id, request_id=current("request_id"), cached=True,
                      partial=False, stop=hit["stop"], model=hit.get("model"),
                      citations=self._citations(hit["answer"], hit["retrieved"], hit["titles"]))

    # ---------------------------------------------------------------- the batch worker

    async def answer_one(self, employee: dict, question: str) -> dict[str, Any]:
        """One question of a batch: no conversation, memory read-only, no side effects (confirm says no), the cache
        both ways. A repeat after a worker restart comes from the cache: the batch is safe to run again."""
        user = str(employee["employee_id"])
        store = await self.rt.memory.snapshot(user)
        key = self._cache_key(question, user, store)
        if hit := await cache.get(self.rt.redis, key):
            return {"answer": hit["answer"], "cached": True, "partial": False}
        await limits.check_budget(self.rt.redis, user, self.rt.settings.api.daily_budget_usd)
        trace = await self._turn(self.agent(employee, store, lambda n, a: False), question, [], NO_EVENTS, user)
        if cache.cacheable(trace):
            await cache.put(self.rt.redis, key, {
                "answer": trace["answer"], "stop": trace["stop"], "model": trace.get("model"),
                "retrieved": trace["retrieved"], "titles": trace["titles"]}, self.rt.settings.api.cache_ttl_s)
        return {"answer": trace["answer"] or "", "cached": False, "partial": bool(trace.get("partial"))}

    # ---------------------------------------------------------------- actions

    def _execute(self, employee: dict, tool: str, args: dict) -> dict:
        """The side effect itself, in a worker thread (it writes the outbox). Arguments validated again: the record
        is what the model proposed, and the tool checks it as it would in the conversation."""
        parsed = tools.ARGS[tool].model_validate(args)
        return tools.bind(self.session(employee), [tool])[tool](parsed)

    async def confirm(self, who: Identity, action_id: str) -> ActionOut:
        action = await self.rt.actions.get(action_id, who.employee_id)
        if action.status == "rejected":
            raise ApiError("action_rejected", 409, "This action was rejected; ask the assistant again to prepare a "
                           "new one.")
        if action.status == "pending":
            async with self.rt.confirm_lock:
                action = await self.rt.actions.get(action_id, who.employee_id)   # a parallel confirm may have run it
                if action.status == "pending":
                    try:
                        action.result = await asyncio.to_thread(self._execute, who.employee, action.tool, action.args)
                    except (ValidationError, ValueError) as e:
                        raise ApiError("action_invalid", 422, f"The action failed its checks: {str(e)[:200]}") from e
                    action.status = "done"
                    await self.rt.actions.save(action)
                    await self._record(action, f"The employee confirmed {action.tool}; it was done: "
                                       f"{json.dumps(action.result, ensure_ascii=False)}")
                    logger.info("action confirmed", extra=kv(tool=action.tool, action=action.id[:8]))
        note(action=action.id[:8], tool=action.tool)
        return action_out(action)

    async def reject(self, who: Identity, action_id: str) -> ActionOut:
        action = await self.rt.actions.get(action_id, who.employee_id)
        if action.status == "pending":
            action.status = "rejected"
            await self.rt.actions.save(action)
            await self._record(action, f"The employee declined {action.tool}; it was not done.")
            logger.info("action rejected", extra=kv(tool=action.tool, action=action.id[:8]))
        return action_out(action)

    async def _record(self, action: Action, text: str) -> None:
        """What happened to the action goes into its conversation, so the model knows it next turn and the episode
        lists the claim id. A conversation that already expired is fine: the action has its own record."""
        if not action.conversation_id:
            return
        try:
            async with self.rt.memory.open(action.employee_id):
                conv = await self.rt.conversations.get(action.conversation_id, action.employee_id)
                conv.history.append({"role": "assistant", "content": f"({text})"})
                done = action.status == "done"
                conv.traces.append({"question": f"({action.tool} {action.status})", "answer": "", "retrieved": [],
                                    "titles": {}, "stop": "action", "tool_calls": [{
                                        "name": action.tool, "status": "ok" if done else "blocked",
                                        "result": json.dumps(action.result, ensure_ascii=False) if done else ""}]})
                await self.rt.conversations.save(conv)
        except ApiError as e:
            if e.code != "not_found":
                raise

    # ---------------------------------------------------------------- the end of a conversation

    async def end(self, who: Identity, conversation_id: str) -> str | None:
        async with self.rt.memory.open(who.employee_id) as store:
            conv = await self.rt.conversations.get(conversation_id, who.employee_id)
            episode = self.agent(who.employee, store, lambda n, a: False).end_session(conv.session, conv.traces)
            await self.rt.conversations.delete(conv)
        return episode
