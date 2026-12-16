"""The Redis details against a real server, where fakeredis could differ: MULTI/EXEC of the rate limit with its TTL,
the lock released only by its owner, INCRBYFLOAT of the budget. Runs when HR_COMPASS_TEST_REDIS_URL is set (CI's
Redis service container, or `make redis` locally); skipped otherwise. Uses DB 15 and cleans only its own keys."""

from __future__ import annotations

import os
import uuid

import pytest
import pytest_asyncio
from redis.asyncio import Redis
from redis.exceptions import RedisError

from hr_compass.api import limits
from hr_compass.api.errors import ApiError
from hr_compass.api.state import RedisLock
from hr_compass.shared.spend import budget_key, utc_day

URL = os.environ.get("HR_COMPASS_TEST_REDIS_URL", "")
pytestmark = [pytest.mark.asyncio,
              pytest.mark.skipif(not URL, reason="HR_COMPASS_TEST_REDIS_URL is not set (no real Redis)")]


@pytest_asyncio.fixture
async def redis():
    client = Redis.from_url(URL, decode_responses=True)
    try:
        await client.ping()
    except (RedisError, OSError) as e:
        await client.aclose()
        pytest.skip(f"Redis at {URL} is not reachable: {e}")
    yield client
    await client.aclose()


async def test_the_rate_limit_counts_in_one_transaction_with_a_ttl(redis):
    key_id = f"test-{uuid.uuid4().hex[:8]}"
    now = 1_800_000_010.0
    key = f"hrc:rl:{key_id}:{int(now // 60)}"
    try:
        assert [await limits.hit_rate_limit(redis, key_id, 2, now) for _ in range(2)] == [1, 2]
        assert 0 < await redis.ttl(key) <= 60
        with pytest.raises(ApiError) as e:
            await limits.hit_rate_limit(redis, key_id, 2, now)
        assert e.value.status == 429 and e.value.retry_after == 50
    finally:
        await redis.delete(key)


async def test_the_lock_is_released_only_by_its_owner(redis):
    key = f"hrc:lock:test-{uuid.uuid4().hex[:8]}"
    try:
        async with RedisLock(redis, key, ttl_s=5, wait_s=0.1):
            await redis.set(key, "someone-else")          # the TTL expired and another request took it
        assert await redis.get(key) == "someone-else"      # not deleted by the first owner
    finally:
        await redis.delete(key)


async def test_the_budget_adds_floats(redis):
    key_id = f"test-{uuid.uuid4().hex[:8]}"
    now = 1_800_000_000.0
    try:
        await limits.spend(redis, key_id, 0.0012, now)
        await limits.spend(redis, key_id, 0.0008, now)
        assert await limits.spent(redis, key_id, now) == pytest.approx(0.002)
    finally:
        await redis.delete(budget_key(key_id, utc_day(now)))
