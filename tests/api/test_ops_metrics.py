"""GET /v1/ops/metrics: the four signals and the alert rules over the service's own log files, live."""

from __future__ import annotations

import dataclasses
import json

import pytest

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


async def test_without_log_files_the_endpoint_says_so(api, tmp_path):
    api.rt.settings = dataclasses.replace(api.rt.settings, logging=LoggingConfig(dir=tmp_path / "none"))
    body = (await api.client.get("/v1/ops/metrics")).json()
    assert body["signals"] is None and "HR_COMPASS_LOG_FILE" in body["note"]


async def test_a_bad_window_is_422(api):
    r = await api.client.get("/v1/ops/metrics", params={"window_min": 0})
    assert r.status_code == 422 and json.loads(r.text)["error"]["code"] == "invalid_request"
