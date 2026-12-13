"""Two limits per API key, both in Redis, so they hold across processes and restarts.

Requests: a fixed one-minute window. INCR and EXPIRE go in one transaction (MULTI/EXEC): with EXPIRE as a second,
separate command a crash between the two leaves a counter without a TTL, and the key is stuck at 429 for good.
INCR does not reset the TTL, so the window does not grow with every request. Only the model-calling requests count
(ask, stream, batch): the UI polls jobs and reads conversations freely.

Money: the requests limit counts a 40-character question like a 2000-character one, but the bill is in tokens. So
next to it, a daily budget: the real cost of every turn (usage.cost of OpenRouter) is added to the key's counter of
the UTC day; once it is spent, 429 budget_exceeded until midnight. The check comes before the turn, the spending
after it (a turn's cost is known only at its end; the agent's own max_usd bounds one turn).
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

from redis.asyncio import Redis

from hr_compass.api.errors import ApiError
from hr_compass.api.state import P

WINDOW_S = 60
BUDGET_TTL_S = 2 * 86_400


def _day(now: float) -> str:
    return datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")


def seconds_to_midnight(now: float) -> int:
    return max(1, 86_400 - int(now) % 86_400)


async def hit_rate_limit(redis: Redis, subject: str, per_minute: int, now: float | None = None) -> int:
    """Count one request; 429 with Retry-After (seconds to the next window) above the limit. Returns the count."""
    now = time.time() if now is None else now
    key = f"{P}rl:{subject}:{int(now // WINDOW_S)}"
    async with redis.pipeline(transaction=True) as pipe:
        count, _ = await pipe.incr(key).expire(key, WINDOW_S).execute()
    if count > per_minute:
        raise ApiError("rate_limited", 429, f"Too many requests: {per_minute} per minute per key.",
                       retry_after=WINDOW_S - int(now) % WINDOW_S or WINDOW_S)
    return int(count)


async def spent(redis: Redis, subject: str, now: float | None = None) -> float:
    now = time.time() if now is None else now
    return float(await redis.get(f"{P}budget:{subject}:{_day(now)}") or 0.0)


async def check_budget(redis: Redis, subject: str, daily_usd: float, now: float | None = None) -> None:
    now = time.time() if now is None else now
    if await spent(redis, subject, now) >= daily_usd:
        raise ApiError("budget_exceeded", 429, f"The daily model budget of this key (${daily_usd:.2f}) is spent.",
                       retry_after=seconds_to_midnight(now))


async def spend(redis: Redis, subject: str, usd: float, now: float | None = None) -> None:
    if usd <= 0:
        return
    now = time.time() if now is None else now
    key = f"{P}budget:{subject}:{_day(now)}"
    async with redis.pipeline(transaction=True) as pipe:
        await pipe.incrbyfloat(key, usd).expire(key, BUDGET_TTL_S).execute()
