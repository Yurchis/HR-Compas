"""The answer cache: the first answer of a conversation, keyed by everything it depends on.

The key (sha256) holds: the question normalized (case folded, spaces trimmed and collapsed), the employee (the answer is
personal: country, groups, profile; a shared key would hand one employee's answer to another), the model, the
settings fingerprint (prompt versions, search mode, limits ...), the agent config tag, the index version (a hash of
the chunks' manifest: new documents, new answers), the date the assistant sees (deadlines move with it) and the
memory block (what the assistant remembers about the employee changes the answer).

Not cached:
- follow-ups (a turn with history): the answer depends on the conversation;
- a turn that used a tool with a side effect, remembered something, or left an action pending: a cached
  "I prepared your claim" would skip the action;
- a partial answer (a limit stopped the turn), an answer the critic still objected to, a failed tool, an error:
  one minute of a provider outage must not become an hour of bad answers;
- a turn that met personal data (a phone, an ІПН, an e-mail, a card, an IBAN in the question, the memory or a
  document): the answer goes back with the real values, so caching it would keep them in Redis in clear text, and
  an answer built on someone's phone number is never asked again anyway.
TTL: api.cache_ttl_s (an hour). New documents change the index version, so stale answers stop matching at once.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from redis.asyncio import Redis

from hr_compass.api.state import P

READ_ONLY_TOOLS = {"search_docs", "read_document", "calculate", "days_between", "business_days", "convert_currency",
                   "get_employee_profile"}


def normalize(question: str) -> str:
    """Spaces and case do not change a question: "  СКІЛЬКИ днів? " and "скільки днів?" share one entry."""
    return " ".join(question.casefold().split())


def cache_key(*, question: str, employee_id: str, model: str, settings_fingerprint: str, config_tag: str,
              index_version: str, today: str, memory_block: str) -> str:
    raw = "\n".join((normalize(question), employee_id, model, settings_fingerprint, config_tag, index_version, today,
                     hashlib.sha256(memory_block.encode()).hexdigest()))
    return f"{P}cache:{hashlib.sha256(raw.encode()).hexdigest()}"


def cacheable(trace: dict) -> bool:
    return (trace.get("stop") == "answer" and not trace.get("partial") and not trace.get("critic_unresolved")
            and not trace.get("pii")            # {kind: count} of the masked values; empty = none
            and all(c["name"] in READ_ONLY_TOOLS and c["status"] == "ok" for c in trace.get("tool_calls", [])))


async def get(redis: Redis, key: str) -> dict[str, Any] | None:
    raw = await redis.get(key)
    return json.loads(raw) if raw else None


async def put(redis: Redis, key: str, payload: dict[str, Any], ttl_s: int) -> None:
    await redis.set(key, json.dumps(payload, ensure_ascii=False), ex=ttl_s)
