"""hr-compass metrics: the four signals of the service from its JSON logs, and the alerts on them.

    hr-compass metrics                       the last [alerts].window_min of logs/api.log, worker.log, agentic.log
    hr-compass metrics --window 60 --json    another window, machine-readable
    hr-compass metrics --alerts              exit 1 when an alert fires (cron / a scheduler acts on it)
    hr-compass metrics --alerts --notify     ... and post it to ALERT_WEBHOOK_URL (a Slack-compatible webhook)
    docker compose logs --no-log-prefix --since 15m api worker | hr-compass metrics --log - --alerts

The signals and the rules: hr_compass/shared/metrics.py; the thresholds: [alerts] in config/settings.toml.
The day's spend per employee comes from the budget counters in Redis (REDIS_URL); when it is not set, does not answer
or has no counter of the log's day (an old log replayed), from all the log lines of that day.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from contextlib import ExitStack
from pathlib import Path

import httpx
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from hr_compass.cli.container import Container
from hr_compass.shared import metrics, spend
from hr_compass.shared.logging import kv

logger = logging.getLogger(__name__)

WEBHOOK_ENV = "ALERT_WEBHOOK_URL"
SOURCES = ("api.log", "worker.log", "agentic.log")


def notify(text: str, url: str, client: httpx.Client | None = None) -> bool:
    """Post the alert to the team channel; a failed post is logged, the exit code still says the alert fired."""
    try:
        with client or httpx.Client(timeout=10) as http:
            http.post(url, json={"text": text}).raise_for_status()
        return True
    except httpx.HTTPError as exc:
        logger.error("alert webhook failed", extra=kv(error=type(exc).__name__))
        return False


def spent_in_redis(day: str) -> dict[str, float]:
    """The budget counters of that day; {} when there are none or Redis cannot be read (the log is used instead)."""
    url = os.environ.get("REDIS_URL", "").strip()
    if not url:
        return {}

    async def read() -> dict[str, float]:
        redis = Redis.from_url(url, decode_responses=True, socket_connect_timeout=2, socket_timeout=2,
                               retry=Retry(NoBackoff(), 0))
        try:
            return await spend.spent_on(redis, day)
        finally:
            await redis.aclose()

    try:
        return asyncio.run(read())
    except (RedisError, OSError) as exc:
        logger.warning("the budget counters are not readable, using the log", extra=kv(error=type(exc).__name__))
        return {}


def metrics_command(c: Container, args: argparse.Namespace) -> int:
    paths = args.log or [c.settings.logging.dir / name for name in SOURCES]
    with ExitStack() as stack:
        streams = [sys.stdin if str(p) == "-" else stack.enter_context(Path(p).open(encoding="utf-8"))
                   for p in paths if str(p) == "-" or Path(p).is_file()]
        records = metrics.read(streams)
    if not records:
        print(f"no JSON log lines in {', '.join(map(str, paths))}", file=sys.stderr)
        return 2
    window = metrics.last(records, args.window or c.settings.alerts.window_min)
    spent = spent_in_redis(metrics.day(records)) or metrics.spent_in_log(records)
    s = metrics.signals(window, c.settings.api.daily_budget_usd, spent)
    fired = metrics.evaluate(s, c.settings.alerts) if args.alerts else []
    if args.json:
        print(json.dumps({"signals": s, "alerts": fired}, ensure_ascii=False, indent=2, default=str))
    else:
        print("\n".join(metrics.report(s)))
        if args.alerts:
            print("\n" + (metrics.message(fired, s) if fired else "alerts: none fired"))
    for f in fired:
        logger.warning("alert fired", extra=kv(alert=f["alert"], severity=f["severity"], why=f["why"][:200]))
    if fired and args.notify:
        url = os.environ.get(WEBHOOK_ENV, "")
        if not url:
            print(f"--notify: {WEBHOOK_ENV} is not set; the alert is only printed", file=sys.stderr)
        elif notify(metrics.message(fired, s), url):
            print(f"sent to {WEBHOOK_ENV}")
    return 1 if fired else 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("metrics", help="latency, traffic, errors, saturation from the logs; --alerts")
    p.add_argument("--log", action="append", help="a JSON log file, or - for stdin (repeatable; default: "
                                                   "logs/api.log, worker.log, agentic.log)")
    p.add_argument("--window", type=float, help="minutes before the newest line (default [alerts].window_min)")
    p.add_argument("--alerts", action="store_true", help="check the alert rules; exit 1 when one fires")
    p.add_argument("--notify", action="store_true", help=f"post fired alerts to ${WEBHOOK_ENV}")
    p.add_argument("--json", action="store_true", help="the signals and the alerts as JSON")
    p.set_defaults(func=metrics_command, component="metrics", console_level=logging.WARNING)
