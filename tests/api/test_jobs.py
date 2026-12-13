"""Batch jobs: 202 with a job id, the worker's function run directly (no worker process), a failing question that
does not fail the job, a repeat after a "restart" that pays for nothing twice, the owner check; and the limits'
Redis details (one transaction, a TTL that is always set)."""

from __future__ import annotations

import pytest

from hr_compass.api import cache, limits
from hr_compass.api.errors import ApiError
from hr_compass.api.worker import answer_batch
from hr_compass.shared.llm import LLMError
from tests.agents.scripted import answer
from tests.api.conftest import CR, UA

pytestmark = pytest.mark.asyncio


async def test_a_batch_is_accepted_queued_and_answered_by_the_worker(api):
    r = await api.client.post("/v1/batch", json={"questions": ["Привіт", "Як справи?", "Дякую"]}, headers=UA)

    assert r.status_code == 202 and r.json()["status"] == "queued"
    job_id = r.json()["job_id"]
    assert api.queue.jobs == [("answer_batch", (job_id,), {"_job_id": job_id})]
    queued = (await api.client.get(f"/v1/jobs/{job_id}", headers=UA)).json()
    assert (queued["status"], queued["processed"], queued["total"]) == ("queued", 0, 3)

    api.script(answer("Привіт!"), LLMError(["fake/model: HTTP 503"]), answer("Будь ласка!"))
    assert await answer_batch({"runtime": api.rt}, job_id) == "done"

    job = (await api.client.get(f"/v1/jobs/{job_id}", headers=UA)).json()
    assert (job["status"], job["processed"]) == ("done", 3)
    assert [r.get("answer") for r in job["results"]] == ["Привіт!", None, "Будь ласка!"]
    assert job["results"][1]["error"] == "model_unavailable"


async def test_a_job_run_again_after_a_restart_answers_only_what_is_missing(api):
    job_id = (await api.client.post("/v1/batch", json={"questions": ["Привіт", "Дякую"]}, headers=UA)).json()["job_id"]
    api.script(answer("Привіт!"), answer("Будь ласка!"))
    await answer_batch({"runtime": api.rt}, job_id)
    calls = api.llm.calls

    await answer_batch({"runtime": api.rt}, job_id)            # arq: "Jobs may be called more than once!"

    job = (await api.client.get(f"/v1/jobs/{job_id}", headers=UA)).json()
    assert api.llm.calls == calls and job["processed"] == 2 and len(job["results"]) == 2


async def test_someone_elses_job_is_not_found_and_a_bad_batch_is_422(api):
    job_id = (await api.client.post("/v1/batch", json={"questions": ["Привіт"]}, headers=UA)).json()["job_id"]

    assert (await api.client.get(f"/v1/jobs/{job_id}", headers=CR)).status_code == 404
    assert (await api.client.post("/v1/batch", json={"questions": []}, headers=UA)).status_code == 422
    too_many = await api.client.post("/v1/batch", json={"questions": ["q"] * 51}, headers=UA)
    assert too_many.status_code == 422 and too_many.json()["error"]["code"] == "invalid_request"


async def test_a_batch_without_a_queue_is_503(api):
    api.rt.arq = None

    r = await api.client.post("/v1/batch", json={"questions": ["Привіт"]}, headers=UA)

    assert r.status_code == 503 and r.json()["error"]["code"] == "dependency_unavailable"


# ---------------------------------------------------------------- the Redis details of the limits and the cache


async def test_the_rate_window_always_has_a_ttl_and_resets(api):
    now = 1_800_000_030.0                                   # 30 s into a minute
    assert await limits.hit_rate_limit(api.redis, "k", 2, now) == 1
    ttl = await api.redis.ttl(f"hrc:rl:k:{int(now // 60)}")
    assert 0 < ttl <= 60
    await limits.hit_rate_limit(api.redis, "k", 2, now)
    with pytest.raises(ApiError) as e:
        await limits.hit_rate_limit(api.redis, "k", 2, now)
    assert e.value.retry_after == 30
    assert await limits.hit_rate_limit(api.redis, "k", 2, now + 60) == 1   # the next window


async def test_the_budget_adds_up_the_real_cost_of_the_day(api):
    now = 1_800_000_000.0
    await limits.spend(api.redis, "k", 0.3, now)
    await limits.spend(api.redis, "k", 0.25, now)
    assert await limits.spent(api.redis, "k", now) == pytest.approx(0.55)
    with pytest.raises(ApiError) as e:
        await limits.check_budget(api.redis, "k", 0.5, now)
    assert e.value.code == "budget_exceeded" and 0 < e.value.retry_after <= 86_400
    await limits.check_budget(api.redis, "k", 0.5, now + 86_400)           # a new day


async def test_the_cache_key_changes_with_everything_the_answer_depends_on():
    base = {"question": "Скільки днів?", "employee_id": "UA-001", "model": "m", "settings_fingerprint": "f1",
            "config_tag": "sv6", "index_version": "i1", "today": "2026-12-01", "memory_block": ""}
    key = cache.cache_key(**base)
    assert cache.cache_key(**{**base, "question": "  Скільки   днів? "}) == key
    assert cache.cache_key(**{**base, "question": "СКІЛЬКИ ДНІВ?"}) == key
    for field, other in (("employee_id", "UA-002"), ("model", "m2"), ("settings_fingerprint", "f2"),
                         ("config_tag", "sv7"), ("index_version", "i2"), ("today", "2026-12-02"),
                         ("memory_block", "planned_event: QA Fest")):
        assert cache.cache_key(**{**base, field: other}) != key, field
