"""Everything the API keeps between requests, in Redis (keys under "hrc:"):

    hrc:mem:{employee}            the employee's long-term memory (agentic/memory.py's record), no TTL
    hrc:lock:mem:{employee}       held while a request works on that memory (SET NX PX: dies with its TTL)
    hrc:conv:{id}                 a conversation: history for the model, compact traces for the episode, TTL
    hrc:convs:{employee}          the employee's conversations, newest first (a sorted set), for the UI list
    hrc:action:{id}               an invoice / claim waiting for the employee's confirm, TTL
    hrc:job:{id}                  a batch job: owner, questions, status, progress, results, TTL

Redis is the one place of state, so the API process can restart (or run twice) and the worker sees the same data.
Memory lives without TTL: it is the point of the feature; "forget me" (DELETE /v1/memory) erases it.

No personal data is written here (data minimisation): conversations and jobs are stored redacted (a phone, an ІПН,
an e-mail, a card, an IBAN become "<PHONE>" ...; shared/pii.py), the memory refuses such values, and a turn that met
them is not cached. The employee still gets the real values in the answer of the turn itself; the stored copy and
the next turns see only the kind. Pending actions keep their validated arguments: they are needed to run them.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from redis.asyncio import Redis
from redis.exceptions import WatchError

from hr_compass.agentic.memory import MemoryStore
from hr_compass.agents import tools
from hr_compass.api.errors import ApiError, not_found
from hr_compass.shared.pii import redact_data, redact_messages, redact_text

P = "hrc:"
EMPTY_MEMORY = {"facts": {}, "feedback": [], "episodes": []}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_id() -> str:
    return uuid.uuid4().hex


# ---------------------------------------------------------------- a lock


class RedisLock:
    """A lock for one employee's memory, across requests and processes. SET NX PX takes it (it expires by itself if
    the holder dies), WATCH + MULTI releases it only if it is still ours. (redis-py's Lock needs Lua scripts.)"""

    def __init__(self, redis: Redis, key: str, *, ttl_s: float, wait_s: float) -> None:
        self.redis, self.key, self.ttl_ms, self.wait_s = redis, key, int(ttl_s * 1000), wait_s
        self.token = new_id()

    async def __aenter__(self) -> RedisLock:
        deadline = time.monotonic() + self.wait_s
        while not await self.redis.set(self.key, self.token, nx=True, px=self.ttl_ms):
            if time.monotonic() >= deadline:
                raise ApiError("busy", 409, "Another request of this employee is still running; try again in a "
                               "moment.", retry_after=2)
            await asyncio.sleep(0.05)
        return self

    async def __aexit__(self, *exc: object) -> None:
        async with self.redis.pipeline(transaction=True) as pipe:
            try:
                await pipe.watch(self.key)
                if await pipe.get(self.key) == self.token:
                    pipe.multi()
                    pipe.delete(self.key)
                    await pipe.execute()
                else:
                    await pipe.unwatch()
            except WatchError:       # someone changed the key between WATCH and EXEC: it is not ours any more
                pass


# ---------------------------------------------------------------- memory


class RedisMemory:
    """The agent's MemoryStore on one employee's record in Redis.

        async with memory.open("UA-001") as store:    # locked: the employee's other requests wait
            ... agent turns on store ...                  # written back when the block ends without an error
        store = await memory.snapshot("UA-001")       # read-only, no lock (the batch worker)
    """

    def __init__(self, redis: Redis, *, lock_ttl_s: float, lock_wait_s: float) -> None:
        self.redis, self.lock_ttl_s, self.lock_wait_s = redis, lock_ttl_s, lock_wait_s

    @staticmethod
    def key(user: str) -> str:
        return f"{P}mem:{user}"

    async def snapshot(self, user: str) -> MemoryStore:
        raw = await self.redis.get(self.key(user))
        return MemoryStore(data={user: json.loads(raw)} if raw else {})

    @asynccontextmanager
    async def open(self, user: str) -> AsyncIterator[MemoryStore]:
        async with RedisLock(self.redis, f"{P}lock:mem:{user}", ttl_s=self.lock_ttl_s, wait_s=self.lock_wait_s):
            store = await self.snapshot(user)
            before = json.dumps(store.data.get(user), sort_keys=True)
            yield store
            after = store.data.get(user)
            if after is None or after == EMPTY_MEMORY:
                await self.redis.delete(self.key(user))
            elif json.dumps(after, sort_keys=True) != before:
                await self.redis.set(self.key(user), json.dumps(after, ensure_ascii=False))


# ---------------------------------------------------------------- conversations


def compact(trace: dict) -> dict:
    """What a conversation keeps of a turn: enough for the UI and the episode summary (Agent.summarize), without the
    messages and the tool results (document texts), except the results of side effects (the claim ids)."""
    return {"question": trace["question"], "answer": trace.get("answer") or "",
            "retrieved": list(trace.get("retrieved", [])), "titles": dict(trace.get("titles", {})),
            "stop": trace.get("stop"),
            "tool_calls": [{"name": c["name"], "status": c["status"],
                            "result": c["result"] if c["name"] in tools.SIDE_EFFECTS else ""}
                           for c in trace.get("tool_calls", [])]}


@dataclass
class Conversation:
    id: str
    employee_id: str
    session: int                       # the episode number in the employee's memory
    title: str
    history: list[dict] = field(default_factory=list)      # the messages the model gets next turn
    traces: list[dict] = field(default_factory=list)       # compact traces, for the turns and the episode
    created: str = field(default_factory=now_iso)
    updated: str = field(default_factory=now_iso)


class ConversationStore:
    def __init__(self, redis: Redis, ttl_s: int) -> None:
        self.redis, self.ttl_s = redis, ttl_s

    def new(self, employee_id: str, session: int, question: str) -> Conversation:
        title = " ".join(question.split())[:60]
        return Conversation(id=new_id(), employee_id=employee_id, session=session, title=title)

    async def get(self, conversation_id: str, employee_id: str) -> Conversation:
        raw = await self.redis.get(f"{P}conv:{conversation_id}")
        conv = Conversation(**json.loads(raw)) if raw else None
        if conv is None or conv.employee_id != employee_id:   # someone else's is "not found" too: no probing
            raise not_found("conversation")
        return conv

    @staticmethod
    def stored(conv: Conversation) -> dict[str, Any]:
        """What Redis gets: the texts redacted. Ids, dates, chunk ids and titles of documents are left as they are."""
        data = asdict(conv)
        data["title"] = redact_text(conv.title)
        data["history"] = redact_messages(conv.history)
        data["traces"] = [{**t, "question": redact_text(t.get("question") or ""),
                           "answer": redact_text(t.get("answer") or ""),
                           "tool_calls": redact_data(t.get("tool_calls", []))} for t in conv.traces]
        return data

    async def save(self, conv: Conversation) -> None:
        conv.updated = now_iso()
        index = f"{P}convs:{conv.employee_id}"
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.set(f"{P}conv:{conv.id}", json.dumps(self.stored(conv), ensure_ascii=False), ex=self.ttl_s)
            pipe.zadd(index, {conv.id: time.time()})
            pipe.expire(index, self.ttl_s)
            await pipe.execute()

    async def list(self, employee_id: str, limit: int = 50) -> list[Conversation]:
        index = f"{P}convs:{employee_id}"
        ids = await self.redis.zrevrange(index, 0, limit - 1)
        raws = await self.redis.mget([f"{P}conv:{i}" for i in ids]) if ids else []
        expired = [i for i, raw in zip(ids, raws, strict=True) if raw is None]
        if expired:
            await self.redis.zrem(index, *expired)
        return [Conversation(**json.loads(raw)) for raw in raws if raw]

    async def delete(self, conv: Conversation) -> None:
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.delete(f"{P}conv:{conv.id}")
            pipe.zrem(f"{P}convs:{conv.employee_id}", conv.id)
            await pipe.execute()

    async def delete_all(self, employee_id: str) -> int:
        index = f"{P}convs:{employee_id}"
        ids = await self.redis.zrange(index, 0, -1)
        if ids:
            await self.redis.delete(*[f"{P}conv:{i}" for i in ids])
        await self.redis.delete(index)
        return len(ids)


# ---------------------------------------------------------------- pending actions


@dataclass
class Action:
    id: str
    employee_id: str
    conversation_id: str | None
    tool: str
    args: dict[str, Any]
    status: str = "pending"            # pending | done | rejected
    result: dict[str, Any] | None = None
    created: str = field(default_factory=now_iso)
    expires_at: str = ""


class ActionStore:
    def __init__(self, redis: Redis, ttl_s: int) -> None:
        self.redis, self.ttl_s = redis, ttl_s

    async def create(self, employee_id: str, conversation_id: str | None, tool: str, args: dict) -> Action:
        expires = (datetime.now(UTC) + timedelta(seconds=self.ttl_s)).isoformat(timespec="seconds")
        action = Action(id=new_id(), employee_id=employee_id, conversation_id=conversation_id, tool=tool, args=args,
                        expires_at=expires)
        await self.save(action)
        return action

    async def get(self, action_id: str, employee_id: str) -> Action:
        raw = await self.redis.get(f"{P}action:{action_id}")
        action = Action(**json.loads(raw)) if raw else None
        if action is None or action.employee_id != employee_id:
            raise not_found("action")
        return action

    async def save(self, action: Action) -> None:
        await self.redis.set(f"{P}action:{action.id}", json.dumps(asdict(action), ensure_ascii=False),
                             ex=self.ttl_s)


# ---------------------------------------------------------------- batch jobs


class JobStore:
    """One hash per job: owner, total, processed, status, created, questions (JSON), r:{index} (JSON results).
    A result is written once per index: a job that runs again after a worker restart skips what is done.
    Questions are redacted when the job is created (the worker answers the redacted text: a batch is read-only and
    needs no phone number to answer), results when they are written."""

    def __init__(self, redis: Redis, ttl_s: int) -> None:
        self.redis, self.ttl_s = redis, ttl_s

    @staticmethod
    def key(job_id: str) -> str:
        return f"{P}job:{job_id}"

    async def create(self, employee_id: str, questions: list[str]) -> str:
        job_id = new_id()
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.hset(self.key(job_id), mapping={
                "employee_id": employee_id, "status": "queued", "total": len(questions),
                "processed": 0, "created": now_iso(),
                "questions": json.dumps([redact_text(q) for q in questions], ensure_ascii=False)})
            pipe.expire(self.key(job_id), self.ttl_s)
            await pipe.execute()
        return job_id

    async def raw(self, job_id: str) -> dict[str, str]:
        return await self.redis.hgetall(self.key(job_id))

    async def get(self, job_id: str, employee_id: str) -> dict[str, Any]:
        job = await self.raw(job_id)
        if not job or job.get("employee_id") != employee_id:
            raise not_found("job")
        results = sorted(({"index": int(k[2:]), **json.loads(v)} for k, v in job.items() if k.startswith("r:")),
                         key=lambda r: r["index"])
        return {"job_id": job_id, "status": job["status"], "total": int(job["total"]),
                "processed": int(job["processed"]), "results": results, "created": job["created"]}

    async def set_status(self, job_id: str, status: str) -> None:
        await self.redis.hset(self.key(job_id), "status", status)

    async def has_result(self, job_id: str, index: int) -> bool:
        return bool(await self.redis.hexists(self.key(job_id), f"r:{index}"))

    async def put_result(self, job_id: str, index: int, result: dict) -> None:
        """The result and the progress together; a repeat of the same index changes nothing (HSETNX)."""
        if await self.redis.hsetnx(self.key(job_id), f"r:{index}", json.dumps(redact_data(result), ensure_ascii=False)):
            await self.redis.hincrby(self.key(job_id), "processed", 1)
