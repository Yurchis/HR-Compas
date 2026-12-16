"""The four signals from the JSON logs and the alerts on them; the 402 incident of 2026-12-13 replayed from its log."""

from __future__ import annotations

import io
import json
from argparse import Namespace
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from hr_compass.cli import metrics_command
from hr_compass.cli.container import Container
from hr_compass.shared import metrics
from hr_compass.shared.paths import ROOT
from hr_compass.shared.settings import AlertConfig, Settings


@pytest.fixture(autouse=True)
def no_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REDIS_URL", raising=False)      # a developer's .env must not lead the tests to a real Redis


INCIDENT = ROOT / "evals" / "observability" / "incident-402.jsonl"
T0 = datetime(2026, 12, 13, 10, 0, tzinfo=UTC)


def line(minute: float, msg: str, **fields) -> str:
    return json.dumps({"ts": (T0 + timedelta(minutes=minute)).isoformat(), "level": "INFO", "msg": msg, **fields})


def turn(minute: float, stop: str = "answer", seconds: float = 4.0, **fields) -> str:
    base = {"stop": stop, "seconds": seconds, "tokens": 9000, "usd": 0.001, "guards": [], "not_found": False,
            "stages_ms": {"llm": 3000, "tool:search_docs": 800, "search.rerank": 700}}
    return line(minute, "turn", **{**base, **fields})


def healthy() -> list[str]:
    lines = []
    for i in range(10):
        lines += [line(i, "request", route="/v1/ask", status=200, ms=4000 + 100 * i, employee="UA-001",
                       cached=i == 9, usd=0.001), turn(i)]
    return lines


def signals_of(lines: list[str], budget: float = 0.5) -> dict:
    return metrics.signals(metrics.read([io.StringIO("\n".join(lines))]), budget)


def test_a_healthy_window_has_its_four_signals_and_fires_nothing():
    s = signals_of([*healthy(), "not json", line(5, "request", route="/v1/me", status=200, ms=3)])
    assert s["traffic"]["requests"] == 11 and s["traffic"]["model_requests"] == 10 and s["traffic"]["turns"] == 10
    assert s["traffic"]["cached"] == 1 and s["traffic"]["usd"] == pytest.approx(0.01)
    assert s["latency"]["api_ms"]["p50"] == pytest.approx(4450) and s["latency"]["turn_s"]["p95"] == 4.0
    assert s["latency"]["stages"] == {"llm": pytest.approx(0.789), "tool:search_docs": pytest.approx(0.211)}
    assert s["errors"]["model_failed_rate"] == 0 and s["errors"]["not_found_rate"] == 0
    assert s["saturation"]["top_key"] == "UA-001" and s["saturation"]["top_key_budget_share"] == pytest.approx(0.02)
    assert metrics.evaluate(s, AlertConfig()) == []


def test_errors_and_saturation_are_counted_by_kind():
    lines = [
        *healthy(),
        line(10, "request failed", code="rate_limited", status=429), line(10, "request", route="/v1/ask", status=429),
        line(10, "request failed", code="budget_exceeded", status=429), line(10, "request failed", code="busy"),
        line(10, "request", route="/v1/ask", status=502), line(10, "request", route="/v1/ask", status=500),
        line(10, "llm stream attempt failed model=m attempt=1/4 status=429 attempt_time=0.2s"),
        line(10, "llm attempt failed model=m attempt=2/4 error=ReadTimeout attempt_time=30s"),
        line(10, "llm stream failed model=m after 4 attempts total=9.00s: x"),        # a summary, not an attempt
        turn(10, stop="guard_input"), turn(10, guards=["output:changed"]), turn(10, stop="max_steps"),
        turn(10, not_found=True), line(10, "job started", job="j1"), line(10, "job started", job="j2"),
        line(11, "job done", job="j1")]
    s = signals_of(lines)
    assert s["errors"]["http_5xx"] == 2 and s["errors"]["http_4xx"] == 1
    assert s["errors"]["codes"] == {"rate_limited": 1, "budget_exceeded": 1, "busy": 1}
    assert s["errors"]["provider"] == {"429": 1, "ReadTimeout": 1}
    assert s["errors"]["guard_blocks"] == 2 and s["errors"]["not_found"] == 1
    sat = s["saturation"]
    assert (sat["rate_limited"], sat["budget_exceeded"], sat["busy"]) == (1, 1, 1)
    assert sat["agent_limit_stops"] == {"max_steps": 1} and sat["jobs_in_flight"] == 1


def test_the_window_ends_at_the_newest_line():
    records = metrics.read([io.StringIO("\n".join([turn(0), turn(10), turn(30)]))])
    assert len(metrics.last(records, 15)) == 1 and len(metrics.last(records, 31)) == 3


@pytest.mark.parametrize(("extra", "alert"), [
    ([turn(11, stop="llm_error: OpenRouterError")] * 2, "model_unavailable"),           # 2 of 12 turns
    ([line(11, "llm call rejected model=m status=401 (no retry) attempt=1/4")], "model_unavailable"),
    ([turn(11, seconds=40)] * 3, "slow_answers"),
    ([line(11, "request", route="/v1/ask", status=200, employee="UA-002", usd=0.45)], "budget_near"),
    ([line(11, "request failed", code="budget_exceeded")], "budget_near"),
    ([turn(11, not_found=True)] * 6, "not_found_spike"),
    ([line(11, "fallback model answered", model="backup", request_id=f"r{i}") for i in range(3)]
     + [turn(11, request_id=f"r{i}") for i in range(3)], "on_backup_model"),            # 3 of 13 turns
])
def test_each_alert_fires_on_its_condition(extra, alert):
    fired = metrics.evaluate(signals_of(healthy() + extra), AlertConfig())
    assert [f["alert"] for f in fired] == [alert] and fired[0]["action"] and fired[0]["why"]


def test_a_turn_with_many_calls_on_the_backup_counts_once():
    calls = [line(11, "fallback model answered", model="backup", request_id="r1")] * 4
    s = signals_of([*healthy(), *calls, turn(11, request_id="r1")])
    assert s["errors"]["backup_turns"] == 1 and metrics.evaluate(s, AlertConfig()) == []      # 1 of 11: a blip


def test_the_shipped_latency_threshold_is_above_the_normal_p95_of_the_main_model():
    """The bench of gpt-6-luna (reasoning high): p95 15.7 s. A threshold near it opens a ticket on a normal day."""
    bench = json.loads((ROOT / "evals/bench/results/bench-pair-v9-high-gpt-6-luna.json").read_text(encoding="utf-8"))
    p95 = metrics.percentile([r["e2e"] for r in bench["rows"] if not r["cold"]], 0.95)
    assert Settings.load().alerts.p95_seconds > 1.5 * p95


def spread_over_the_day() -> list[str]:
    """$0.45 of the $0.50 budget, evenly over five hours: the last 15 minutes hold 5 % of it."""
    return [line(m, "request", route="/v1/ask", status=200, ms=4000, employee="UA-001", usd=0.0015)
            for m in range(300)]


def test_the_budget_alert_sees_the_whole_day_not_the_window(tmp_path, capsys):
    log = tmp_path / "api.log"
    log.write_text("\n".join(spread_over_the_day()), encoding="utf-8")
    assert metrics_command.metrics_command(Container(Settings()), args(log=[str(log)], json=True)) == 1
    out = json.loads(capsys.readouterr().out)
    assert [a["alert"] for a in out["alerts"]] == ["budget_near"] and "UA-001 spent 90%" in out["alerts"][0]["why"]


def test_yesterdays_spend_is_not_todays():
    yesterday = line(-11 * 60, "request", route="/v1/ask", status=200, employee="UA-001", usd=0.45)
    today = line(0, "request", route="/v1/ask", status=200, employee="UA-001", usd=0.01)
    records = metrics.read([io.StringIO(f"{yesterday}\n{today}")])
    assert metrics.spent_in_log(records) == {"UA-001": pytest.approx(0.01)}


def test_the_redis_counters_win_over_the_log_and_the_log_stands_in_for_them(tmp_path, monkeypatch, capsys):
    """The counters hold what the access log does not: the batch worker's turns."""
    calm, seen = tmp_path / "calm.log", []
    calm.write_text("\n".join(healthy()), encoding="utf-8")
    monkeypatch.setattr(metrics_command, "spent_in_redis", lambda day: seen.append(day) or {"US-001": 0.41})
    assert metrics_command.metrics_command(Container(Settings()), args(log=[str(calm)])) == 1
    assert "employee US-001 spent 82% of the daily budget" in capsys.readouterr().out and seen == ["2026-12-13"]


def test_an_unreachable_redis_does_not_stop_the_alerts(monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1/0")
    assert metrics_command.spent_in_redis("2026-12-13") == {}


def test_a_rate_alert_needs_enough_turns():
    """1 failed turn of 2 is 50 %, but not a trend: min_turns."""
    s = signals_of([turn(0), turn(1, stop="llm_error: x")])
    assert metrics.evaluate(s, AlertConfig()) == []


def test_the_402_incident_of_2026_12_13_pages_from_its_own_log():
    """The bench ran out of OpenRouter credits: 32 requests got HTTP 402 in 30 seconds. Replayed from the real log
    (turn and model-client lines, no texts), the alert fires with the action: top up the credits."""
    with INCIDENT.open(encoding="utf-8") as f:
        s = metrics.signals(metrics.read([f]), 0.5)
    fired = metrics.evaluate(s, AlertConfig())
    assert s["errors"]["provider"] == {"402": 32} and s["errors"]["model_failed_turns"] == 32
    assert [f["alert"] for f in fired] == ["model_unavailable"] and fired[0]["severity"] == "page"
    assert "top up the OpenRouter credits" in metrics.message(fired, s)


LIVE = ROOT / "evals" / "observability" / "api-incident-401.jsonl"


def test_the_real_api_log_of_the_401_drill():
    """The log of the compose API (2026-12-13): real traffic (answers, a cache hit, a stream, 422, 404, a burst to
    429), then the API restarted with an invalid key: 3 questions got 502 model_unavailable. Read from the file the
    API wrote, the signals are right and the alert pages once; the failed turns are not "не знаю" answers."""
    with LIVE.open(encoding="utf-8") as f:
        s = metrics.signals(metrics.read([f]), 0.5)
    e, sat, t = s["errors"], s["saturation"], s["traffic"]
    assert e["provider"] == {"401": 3} and e["model_failed_turns"] == 3 and e["http_5xx"] == 3
    assert e["codes"]["model_unavailable"] == 3 and e["codes"]["rate_limited"] == 1 and e["codes"]["not_found"] == 1
    assert sat["rate_limited"] == 1 and t["cached"] == 10 and t["turns"] == 8
    assert e["not_found"] <= 1                                    # at most the parking question, of the 5 answers
    assert [f["alert"] for f in metrics.evaluate(s, AlertConfig())] == ["model_unavailable"]


def args(**kw) -> Namespace:
    return Namespace(**{"log": [str(INCIDENT)], "window": None, "alerts": True, "notify": False, "json": False,
                        **kw})


def test_the_command_exits_1_when_an_alert_fires_and_0_when_none(tmp_path, capsys):
    calm = tmp_path / "calm.log"
    calm.write_text("\n".join(healthy()), encoding="utf-8")
    c = Container(Settings())
    assert metrics_command.metrics_command(c, args()) == 1
    assert "[page] model_unavailable" in capsys.readouterr().out
    assert metrics_command.metrics_command(c, args(log=[str(calm)])) == 0
    assert "alerts: none fired" in capsys.readouterr().out
    assert metrics_command.metrics_command(c, args(log=[str(tmp_path / "none.log")])) == 2


def test_json_output_holds_the_signals_and_the_alerts(capsys):
    metrics_command.metrics_command(Container(Settings()), args(json=True))
    out = json.loads(capsys.readouterr().out)
    assert set(out["signals"]) == {"window", "latency", "traffic", "errors", "saturation"}
    assert out["alerts"][0]["alert"] == "model_unavailable"


def test_notify_posts_the_alert_text_to_the_webhook():
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200)

    assert metrics_command.notify("HR Compass: 1 alert(s)", "https://hooks.example/x",
                                  httpx.Client(transport=httpx.MockTransport(handler)))
    assert sent == [{"text": "HR Compass: 1 alert(s)"}]
    assert not metrics_command.notify("x", "https://hooks.example/x",
                                      httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))))


def test_notify_without_a_webhook_only_prints(monkeypatch, capsys):
    monkeypatch.delenv(metrics_command.WEBHOOK_ENV, raising=False)
    assert metrics_command.metrics_command(Container(Settings()), args(notify=True)) == 1
    assert "is not set" in capsys.readouterr().err
