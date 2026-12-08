"""A scripted model for the agent tests: returns the replies it was given, in order, and records what it was sent."""

from __future__ import annotations

import json
from datetime import date

from hr_compass.agents.loop import Reply, ToolCall
from hr_compass.agents.tools import Session

EMPLOYEE_UA = {"employee_id": "UA-001", "name": "Demo Employee UA", "country": "UA", "position": "QA Engineer",
               "employment": "full_time", "hire_date": "2026-03-16", "net_salary_usd": 2000,
               "groups": ["all_employees"]}
CONTRACTOR = {"employee_id": "CR-001", "name": "Demo Contractor CR", "country": "Costa Rica",
              "position": "Data Specialist", "employment": "contractor", "hire_date": "2025-11-03",
              "monthly_fee_usd": 3100, "groups": ["all_employees"]}
RATES = {"USD": 1.0, "UAH": 41.8}


class ScriptedLLM:
    def __init__(self, replies=()):
        self.replies, self.asked = list(replies), []

    def chat(self, messages, specs=None):
        self.asked.append({"messages": [dict(m) for m in messages], "specs": specs})
        if not self.replies:
            raise AssertionError("the agent called the model more often than scripted")
        return self.replies.pop(0)


def call(name, args, cid="c1"):
    return ToolCall(cid, name, args if isinstance(args, str) else json.dumps(args))


def answer(text, tokens=(100, 10), usd=0.001):
    return Reply(text, [], tokens[0], tokens[1], usd)


def calls(*tool_calls, tokens=(100, 10), usd=0.001):
    return Reply(None, list(tool_calls), tokens[0], tokens[1], usd)


def session(employee=None, **kw) -> Session:
    kw.setdefault("today", date(2026, 12, 1))
    return Session(employee=employee or EMPLOYEE_UA, fx_rates=RATES, **kw)
