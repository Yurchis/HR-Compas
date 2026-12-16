"""The four golden signals from the JSON logs, and the alerts on them.

    hr-compass metrics [--log FILE ...] [--window 15] [--alerts] [--notify] [--json]

The service already writes one JSON line per event with a shared request_id; this module reads those lines, so
there is no metrics server to run. Files: logs/api.log, logs/worker.log, logs/agentic.log; `-` is stdin, for the
container, which logs to stdout: `docker compose logs --no-log-prefix api worker | hr-compass metrics --log -`.
The lines it uses:
    "request"         the API access line: route, status, ms, employee, cached, usd
    "request failed"  an ApiError and its code (rate_limited, budget_exceeded, busy, model_unavailable, timeout ...)
    "turn"            one agent turn: stop, seconds, tokens, usd, guards, not_found, stages_ms
    "<kind> attempt failed ..." / "<kind> ... rejected ..."   one failed call to the provider: its HTTP status or
                      the error (a timeout); every attempt counts, retries included
    "fallback model answered"   a model call that a backup model answered; its request_id names the turn
The window ends at the newest line read, so an old log is read as it was at its end: an incident can be replayed
(`evals/observability/incident-402.jsonl`).

    latency     p50 / p95 / p99 of the API model routes and of the agent turns; where the turn time went (stages)
    traffic     requests and turns, per minute; cached answers; tokens; $ and $ per hour
    errors      the API's 5xx and 4xx by code; the provider's 429 / 402 / 5xx / timeouts; turns that ended with
                llm_error; turns a backup model answered; guard blocks; the share of "not found" answers
    saturation  rate-limit and budget 429s, busy 409s, turns stopped by an agent limit, the most-spent employee's
                share of the daily budget, batch jobs started and not done

The daily budget is the one signal that does not fit the window: an employee who spends it evenly over the day never
spends much in 15 minutes. So the caller passes the day's spend, from the Redis counters the limit itself uses
(shared/spend.py) or, without Redis, from the whole day of the log (`spent_in_log`).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, TextIO

from hr_compass.shared.settings import AlertConfig

MODEL_ROUTES = ("/ask", "/ask/stream", "/batch")      # the routes that call the model (the rest read Redis)
LIMIT_STOPS = ("max_steps", "max_tokens", "max_usd", "max_seconds", "max_repeats")
_STATUS = re.compile(r"\b(?:status|code)=(\d{3})\b")
_ERROR = re.compile(r"\berror=(\w+)")


def read(streams: Iterable[TextIO]) -> list[dict[str, Any]]:
    """JSON log lines with a parsable `ts`, oldest first; anything else (text console lines) is skipped."""
    records = []
    for stream in streams:
        for line in stream:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
                record["_ts"] = datetime.fromisoformat(record["ts"])
            except (ValueError, KeyError, TypeError):
                continue
            records.append(record)
    return sorted(records, key=lambda r: r["_ts"])


def last(records: list[dict[str, Any]], minutes: float) -> list[dict[str, Any]]:
    """The records of the last `minutes` before the newest one."""
    if not records:
        return []
    end = records[-1]["_ts"]
    return [r for r in records if r["_ts"] > end - timedelta(minutes=minutes)]


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _pcts(values: list[float]) -> dict[str, float | None]:
    return {f"p{int(q * 100)}": percentile(values, q) for q in (0.50, 0.95, 0.99)}


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def day(records: list[dict[str, Any]]) -> str:
    """The UTC day of the newest record, as the budget counters name it."""
    return records[-1]["_ts"].astimezone(UTC).date().isoformat()


def spent_in_log(records: list[dict[str, Any]]) -> dict[str, float]:
    """USD per employee on the newest record's day, from the API access lines. Pass the uncut log, not a window. The
    batch worker writes no access line, so its turns are only in the Redis counters."""
    spent: Counter[str] = Counter()
    newest = day(records) if records else ""
    for r in records:
        if r.get("msg") == "request" and r.get("employee") and day([r]) == newest:
            spent[str(r["employee"])] += float(r.get("usd") or 0)
    return dict(spent)


def _provider_failure(r: dict[str, Any]) -> str | None:
    """'429', '402', '503', 'ReadTimeout' ... for one failed attempt of a call to the provider; None otherwise."""
    msg = str(r.get("msg", ""))
    if "attempt failed" not in msg and " rejected " not in msg:
        return None
    if status := _STATUS.search(msg):
        return status.group(1)
    error = _ERROR.search(msg)
    return error.group(1) if error else "other"


def signals(records: list[dict[str, Any]], daily_budget_usd: float,
            spent: dict[str, float] | None = None) -> dict[str, Any]:
    """The four signals of these records (already cut to a window). `spent`: the day's USD per employee; None = what
    these records show, which is enough only when they cover the day."""
    requests = [r for r in records if r.get("msg") == "request"]
    model_requests = [r for r in requests if str(r.get("route", "")).endswith(MODEL_ROUTES)]
    failed = Counter(str(r.get("code")) for r in records if r.get("msg") == "request failed")
    turns = [r for r in records if r.get("msg") == "turn"]
    stops = Counter(str(r.get("stop", "")).split(":")[0] for r in turns)
    provider = Counter(f for r in records if (f := _provider_failure(r)))
    minutes = max((records[-1]["_ts"] - records[0]["_ts"]).total_seconds() / 60, 1 / 60) if records else 0.0

    stages: Counter[str] = Counter()
    for t in turns:
        for stage, ms in (t.get("stages_ms") or {}).items():
            if "." not in stage:                            # top level only: search.* is inside tool:search_docs
                stages[stage] += float(ms)
    total_ms = sum(stages.values())

    blocked = sum(1 for t in turns if t.get("stop") in ("guard_input", "guard_output") or t.get("guards"))
    # "не знаю" among the answers only: a turn that failed (llm_error, a guard, a limit) says "could not" for another
    # reason, and counting it would page twice for one incident (found on the 401 drill); old lines lack the field
    judged = [t for t in turns if "not_found" in t and t.get("stop") == "answer"]
    usd = sum(float(r.get("usd") or 0) for r in turns) or sum(float(r.get("usd") or 0) for r in requests)
    spent = spent_in_log(records) if spent is None else spent
    top_key, top_usd = max(spent.items(), key=lambda item: item[1]) if spent else (None, 0.0)
    by_backup = {r.get("request_id") for r in records if r.get("msg") == "fallback model answered"}
    on_backup = sum(1 for t in turns if t.get("request_id") in by_backup)
    started = {r.get("job") for r in records if r.get("msg") == "job started"}
    done = {r.get("job") for r in records if r.get("msg") == "job done"}

    return {
        "window": {"from": records[0]["ts"] if records else None, "to": records[-1]["ts"] if records else None,
                   "minutes": round(minutes, 1), "lines": len(records)},
        "latency": {
            "api_ms": _pcts([float(r["ms"]) for r in model_requests if "ms" in r]),
            "turn_s": _pcts([float(t["seconds"]) for t in turns if "seconds" in t]),
            "stages": {k: round(v / total_ms, 3) for k, v in stages.most_common(5) if v / total_ms >= 0.001}
            if total_ms else {},
        },
        "traffic": {
            "requests": len(requests), "model_requests": len(model_requests), "turns": len(turns),
            "per_minute": round(max(len(requests), len(turns)) / minutes, 2) if minutes else 0.0,
            "cached": sum(1 for r in requests if r.get("cached") is True),
            "tokens": sum(int(t.get("tokens") or 0) for t in turns),
            "usd": round(usd, 6), "usd_per_hour": round(usd / minutes * 60, 4) if minutes else 0.0,
        },
        "errors": {
            "http_5xx": sum(1 for r in requests if int(r.get("status", 0)) >= 500),
            "http_4xx": sum(1 for r in requests if 400 <= int(r.get("status", 0)) < 500),
            "codes": dict(failed),
            "provider": dict(provider),
            "model_failed_turns": stops["llm_error"],
            "model_failed_rate": _rate(stops["llm_error"], len(turns)),
            "backup_turns": on_backup, "backup_rate": _rate(on_backup, len(turns)),
            "guard_blocks": blocked, "guard_block_rate": _rate(blocked, len(turns)),
            "not_found": sum(1 for t in judged if t["not_found"]),
            "not_found_rate": _rate(sum(1 for t in judged if t["not_found"]), len(judged)),
        },
        "saturation": {
            "rate_limited": failed["rate_limited"], "budget_exceeded": failed["budget_exceeded"],
            "busy": failed["busy"], "timeouts": failed["timeout"],
            "agent_limit_stops": {s: stops[s] for s in LIMIT_STOPS if stops[s]},
            "top_key": top_key, "top_key_budget_share": round(top_usd / daily_budget_usd, 3) if spent else None,
            "jobs_in_flight": len(started - done),
        },
    }


# ---------------------------------------------------------------- alerts


@dataclass(frozen=True)
class Alert:
    name: str
    severity: str                  # page: act now; ticket: today
    condition: str                 # in words, with the thresholds
    action: str                    # what the person who gets it does first
    check: Callable[[dict[str, Any], AlertConfig], str | None]   # the measured reason when it fires, else None


def _model_down(s: dict[str, Any], c: AlertConfig) -> str | None:
    e, turns = s["errors"], s["traffic"]["turns"]
    human = {k: v for k, v in e["provider"].items() if k in ("401", "402", "403")}
    if human:                                              # retries and the fallback cannot fix a key or the credits
        return f"the provider refused the key or the credits: {human}"
    rate = e["model_failed_rate"]
    if turns >= c.min_turns and rate is not None and rate >= c.model_error_rate:
        return f"{e['model_failed_turns']} of {turns} turns ended with llm_error ({rate:.0%})"
    if e["codes"].get("model_unavailable", 0) >= c.min_turns:
        return f"{e['codes']['model_unavailable']} answers were 502 model_unavailable"
    return None


def _on_backup(s: dict[str, Any], c: AlertConfig) -> str | None:
    e, turns = s["errors"], s["traffic"]["turns"]
    if turns >= c.min_turns and e["backup_rate"] is not None and e["backup_rate"] >= c.backup_rate:
        return (f"a backup model answered in {e['backup_turns']} of {turns} turns ({e['backup_rate']:.0%}); "
                f"provider failures: {e['provider'] or '-'}")
    return None


def _slow(s: dict[str, Any], c: AlertConfig) -> str | None:
    p95, turns = s["latency"]["turn_s"]["p95"], s["traffic"]["turns"]
    if turns >= c.min_turns and p95 is not None and p95 > c.p95_seconds:
        return f"turn p95 {p95:.1f} s over {turns} turns; time by stage: {s['latency']['stages']}"
    return None


def _budget(s: dict[str, Any], c: AlertConfig) -> str | None:
    share = s["saturation"]["top_key_budget_share"]
    if (share is not None and share >= c.budget_share) or s["saturation"]["budget_exceeded"]:
        return (f"employee {s['saturation']['top_key']} spent {share or 0:.0%} of the daily budget; "
                f"{s['saturation']['budget_exceeded']} requests got 429 budget_exceeded")
    return None


def _not_found(s: dict[str, Any], c: AlertConfig) -> str | None:
    rate, n = s["errors"]["not_found_rate"], s["errors"]["not_found"]
    if rate is not None and s["traffic"]["turns"] >= c.min_turns and rate >= c.not_found_rate:
        return f"{n} answers said the documents do not have it ({rate:.0%})"
    return None


ALERTS = (
    Alert("model_unavailable", "page",
          "the provider refused the key or the credits (401 / 402 / 403) at least once, or >= model_error_rate of "
          ">= min_turns turns ended with llm_error, or >= min_turns answers were 502 model_unavailable",
          "402: top up the OpenRouter credits or raise the key's limit; 401 / 403: rotate OPENROUTER_API_KEY; "
          "429 / 5xx / timeouts: check status.openrouter.ai, and that the [fallback] models still exist in "
          "/api/v1/models; the API meanwhile answers 502 model_unavailable with Retry-After",
          _model_down),
    Alert("on_backup_model", "ticket",
          "a backup model answered in >= backup_rate of >= min_turns turns: the employees get answers, but from "
          "another model, with another cost and speed",
          "check status.openrouter.ai and the main model in /api/v1/models; an outage passes by itself (the main "
          "model is tried again every [fallback].cooldown_s); a long one -> set the backup as [openrouter].model",
          _on_backup),
    Alert("slow_answers", "ticket", "turn p95 > p95_seconds over >= min_turns turns",
          "see which stage grew in `stages`: llm = the provider or the model (compare with `make bench`); "
          "tool:search_docs = the CPU (search.rerank; lower [api].tool_slots or the rerank candidates)",
          _slow),
    Alert("budget_near", "ticket",
          "one employee spent >= budget_share of [api].daily_budget_usd today, or a 429 budget_exceeded",
          "look at that employee's requests in api.log: a loop in a client or abuse -> block or lower the limit; a "
          "real need -> raise [api].daily_budget_usd",
          _budget),
    Alert("not_found_spike", "ticket", ">= not_found_rate of >= min_turns answers said the documents lack it",
          "the index may be stale or empty: check `GET /ready` and the index version, re-run ingest + index, then "
          "`hr-compass eval retrieval --gate`",
          _not_found),
)


def evaluate(s: dict[str, Any], config: AlertConfig) -> list[dict[str, str]]:
    """The alerts that fire on these signals: name, severity, why (measured), action."""
    fired = []
    for alert in ALERTS:
        if why := alert.check(s, config):
            fired.append({"alert": alert.name, "severity": alert.severity, "why": why, "action": alert.action})
    return fired


def message(fired: list[dict[str, str]], s: dict[str, Any]) -> str:
    """One text for the team channel (a Slack-compatible webhook takes {"text": ...})."""
    head = f"HR Compass: {len(fired)} alert(s), window {s['window']['from']} .. {s['window']['to']}"
    return "\n".join([head, *(f"[{f['severity']}] {f['alert']}: {f['why']}\n  do: {f['action']}" for f in fired)])


def report(s: dict[str, Any]) -> list[str]:
    def fmt(p: dict[str, float | None], unit: str, scale: float = 1.0) -> str:
        return " / ".join("-" if v is None else f"{v * scale:.2f}" for v in p.values()) + f" {unit} (p50/p95/p99)"

    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v:.0%}"

    w, lat, t, e, sat = s["window"], s["latency"], s["traffic"], s["errors"], s["saturation"]
    return [
        f"window {w['from']} .. {w['to']} ({w['minutes']} min, {w['lines']} lines)",
        "latency",
        f"  API model routes  {fmt(lat['api_ms'], 's', 0.001)}",
        f"  agent turns       {fmt(lat['turn_s'], 's')}",
        f"  turn time by stage {lat['stages'] or '-'}",
        "traffic",
        f"  requests {t['requests']} (model {t['model_requests']}, cached {t['cached']}) | turns {t['turns']} | "
        f"{t['per_minute']}/min | tokens {t['tokens']} | ${t['usd']:.4f} (${t['usd_per_hour']:.4f}/hour)",
        "errors",
        f"  API 5xx {e['http_5xx']} | 4xx {e['http_4xx']} | codes {e['codes'] or '-'}",
        f"  provider failures (per attempt) {e['provider'] or '-'} | turns with llm_error {e['model_failed_turns']} "
        f"({pct(e['model_failed_rate'])}) | on a backup model {e['backup_turns']} ({pct(e['backup_rate'])})",
        f"  guard blocks {e['guard_blocks']} ({pct(e['guard_block_rate'])}) | \"not found\" answers "
        f"{e['not_found']} ({pct(e['not_found_rate'])})",
        "saturation",
        f"  429 rate_limited {sat['rate_limited']} | 429 budget_exceeded {sat['budget_exceeded']} | 409 busy "
        f"{sat['busy']} | 504 {sat['timeouts']}",
        f"  agent limit stops {sat['agent_limit_stops'] or '-'} | jobs in flight {sat['jobs_in_flight']}",
        f"  most-spent employee today {sat['top_key'] or '-'}: {pct(sat['top_key_budget_share'])} of the daily budget",
    ]
