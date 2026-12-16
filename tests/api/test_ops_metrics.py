"""GET /v1/ops/metrics: the four signals and the alert rules over the service's own log files, live."""

from __future__ import annotations

import dataclasses
import json
import time

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from hr_compass.api import limits
from hr_compass.shared.settings import LoggingConfig
from tests.shared.test_metrics import healthy, line, turn

pytestmark = pytest.mark.asyncio


def use_logs(api, tmp_path, lines: list[str]) -> None:
    (tmp_path / "api.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    api.rt.settings = dataclasses.replace(api.rt.settings, logging=LoggingConfig(dir=tmp_path))


async def test_the_live_metrics_read_the_log_of_the_api(api, tmp_path):
    use_logs(api, tmp_path, [*healthy(), line(10, "request failed", code="rate_limited", status=429)])
    r = await api.client.get("/v1/ops/metrics")
    body = r.json()
    assert r.status_code == 200 and body["alerts"] == []
    assert body["signals"]["traffic"]["model_requests"] == 10 and body["signals"]["saturation"]["rate_limited"] == 1
    assert body["sources"] == [str(tmp_path / "api.log")]


async def test_a_firing_rule_is_in_the_answer_but_nothing_is_sent(api, tmp_path):
    use_logs(api, tmp_path, [*healthy(), line(11, "llm stream rejected model=m status=401 (no retry) attempt=1/4"),
                             turn(11, stop="llm_error: OpenRouterError")])
    body = (await api.client.get("/v1/ops/metrics", params={"window_min": 60})).json()
    assert [a["alert"] for a in body["alerts"]] == ["model_unavailable"]
    assert body["signals"]["errors"]["provider"] == {"401": 1}


async def test_the_day_s_spend_comes_from_the_budget_counters(api, tmp_path):
    """Spent over the day, batch turns included: the last minutes of the log show none of it."""
    use_logs(api, tmp_path, healthy())
    await limits.spend(api.redis, "US-001", 0.45)
    await limits.spend(api.redis, "UA-001", 0.02)
    await limits.spend(api.redis, "UA-001", 0.45, time.time() - 86_400)          # yesterday: not today's budget
    body = (await api.client.get("/v1/ops/metrics")).json()
    sat = body["signals"]["saturation"]
    assert (sat["top_key"], sat["top_key_budget_share"]) == ("US-001", 0.9)
    assert [a["alert"] for a in body["alerts"]] == ["budget_near"]


async def test_the_metrics_answer_when_redis_is_down(api, tmp_path, monkeypatch):
    async def down(*args):
        raise RedisConnectionError("down")

    monkeypatch.setattr("hr_compass.api.routes.system.spend.spent_on", down)
    use_logs(api, tmp_path, healthy())
    r = await api.client.get("/v1/ops/metrics")
    assert r.status_code == 200 and r.json()["signals"]["saturation"]["top_key"] == "UA-001"


async def test_without_log_files_the_endpoint_says_so(api, tmp_path):
    api.rt.settings = dataclasses.replace(api.rt.settings, logging=LoggingConfig(dir=tmp_path / "none"))
    body = (await api.client.get("/v1/ops/metrics")).json()
    assert body["signals"] is None and "HR_COMPASS_LOG_FILE" in body["note"]


async def test_a_bad_window_is_422(api):
    r = await api.client.get("/v1/ops/metrics", params={"window_min": 0})
    assert r.status_code == 422 and json.loads(r.text)["error"]["code"] == "invalid_request"
