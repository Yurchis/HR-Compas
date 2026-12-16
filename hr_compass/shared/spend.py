"""The day's model cost per employee: one Redis counter per employee and UTC day. The API adds the real cost of every
turn to it (api/limits.py), batch turns included; the alerts and the live metrics read it (shared/metrics.py).

    hrc:budget:{employee}:{YYYY-MM-DD}      a float, USD
"""

from __future__ import annotations

from datetime import UTC, datetime

from redis.asyncio import Redis

BUDGET = "hrc:budget:"


def utc_day(now: float) -> str:
    return datetime.fromtimestamp(now, UTC).strftime("%Y-%m-%d")


def budget_key(subject: str, day: str) -> str:
    return f"{BUDGET}{subject}:{day}"


async def spent_on(redis: Redis, day: str) -> dict[str, float]:
    """USD of every employee who spent anything on that day; {} when nobody did (or the counters have expired)."""
    keys = [key async for key in redis.scan_iter(match=budget_key("*", day), count=500)]
    values = await redis.mget(keys) if keys else []
    return {key.removeprefix(BUDGET).rsplit(":", 1)[0]: float(value)
            for key, value in zip(keys, values, strict=True) if value is not None}
