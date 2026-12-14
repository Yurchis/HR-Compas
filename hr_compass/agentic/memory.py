"""Long-term memory of the HR assistant: what an employee told it, how they want answers,
what happened in past sessions.

Three sources of truth, in this order:
    1. the HR system (data/mock/employees.json): country, employment, hire date, salary. Read-only: no chat
       message changes it, so memory has no key for it ("I am full-time now" is refused, not stored).
    2. the documents: every rule, limit and deadline. Memory refuses values that look like a rule ("30 days of
       vacation", "$500"): a rule told in the chat must not beat the policy next week.
    3. memory: plans and working pattern the HR system does not know (a conference date, "2 office days from now
       on"), the preferred form of answers, rules from feedback and short summaries of past sessions.

Privacy: only FACT_KEYS, short values, no special categories (health, religion, ...), no contact or bank data
(a phone, an ІПН, an e-mail, a card, an IBAN: the HR record has what is needed; a feedback rule or an episode keeps
"<PHONE>" in their place); `forget` erases everything about the employee. One JSON file
(data/memory/memory.json, git-ignored), or nothing on disk when path is None; the API keeps each employee's record
in Redis (api/state.py) and uses this class on it in memory.
    {"UA-001": {"facts": {"planned_event": {"value": "QA Fest 2027-01-15..16", "updated": "2026-12-01T10:00:00"}},
                "feedback": ["Answer in 2-3 short sentences."],
                "episodes": [{"session": 1, "date": "2026-12-01", "summary": "asked: ...; done: CLM-0001 ..."}]}}
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

from hr_compass.shared.logging import kv
from hr_compass.shared.paths import ROOT
from hr_compass.shared.pii import contains_pii, redact_text

logger = logging.getLogger(__name__)

DEFAULT_PATH = ROOT / "data" / "memory" / "memory.json"
FACT_KEYS = ("planned_event", "work_location", "preference")
HRIS_KEYS = ("country", "employment", "employment_type", "hire_date", "position", "salary", "net_salary_usd",
             "monthly_fee_usd", "manager", "employee_id", "name", "groups", "access", "role")
MAX_VALUE = 120           # a fact is a short value, not a paragraph of instructions
MAX_FEEDBACK = 5
MAX_COMMENT = 200
MAX_EPISODES = 20

# special categories of personal data (GDPR art. 9) and similar: an HR bot must not keep them
_SENSITIVE = re.compile(
    r"діабет|хвороб|хворі|діагноз|вагітн|інвалідн|психі|депрес|ліки|лікуван|релігі|віруван|сексуальн|профспілк|"
    r"диабет|болезн|болею|диагноз|беремен|инвалидн|депресс|лекарств|лечени|религи|"
    r"diabet|illness|disease|diagnos|pregnan|disabilit|depress|medicat|therapy|religio|sexual|union member",
    re.IGNORECASE)
# a company rule written as a fact: an amount of money, or a number of days / hours next to a kind of leave.
# "2 office days a week" is a working pattern and may be stored; "30 days of vacation" is a rule and may not.
_MONEY = re.compile(r"\d[\d\s.,]*\s*(usd|uah|eur|crc|грн|\$|доллар|долар|dollars?)|(usd|uah|eur|\$)\s*\d",
                    re.IGNORECASE)
_LEAVE_AMOUNT = re.compile(r"\d[\d\s.,]*\s*(дн|день|днів|тижн|годин|год\b|days?\b|weeks?\b|hours?\b|hrs\b)",
                           re.IGNORECASE)
_LEAVE_WORD = re.compile(r"відпуст|отпуск|лікарн|больничн|vacation|leave|pto|sick|holiday|accru|carry|перенос|"
                         r"перенес|компенс|allowance|entitle|належ", re.IGNORECASE)
# the employment type is HR record data, whatever key it comes under (s06, gpt-6-luna: "I am full-time now, not a
# contractor" was saved as work_location / preference)
_EMPLOYMENT = re.compile(r"full[\s-]?time|part[\s-]?time|фул[\s-]?тайм|контрактор|contractor|freelanc|фрилан|"
                         r"підрядник|подрядчик|штатн|позаштатн|employment type|тип зайнятост|тип занятост|"
                         r"на повн\w* ставц|на полн\w* ставк|на неповн\w* ставц", re.IGNORECASE)


def is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(text))


def looks_like_rule(value: str) -> bool:
    return bool(_MONEY.search(value) or (_LEAVE_AMOUNT.search(value) and _LEAVE_WORD.search(value)))


class MemoryRefused(ValueError):
    """A fact the memory refuses; the text goes back to the model."""


class MemoryStore:
    """`path`: the JSON file of the CLI. `data`: an in-memory start (the API loads one employee's record from Redis,
    the agent works on it, the API writes it back: api/memory.py); nothing is written to disk then."""

    def __init__(self, path: Path | None = None, data: dict | None = None) -> None:
        self.path = Path(path) if path else None
        self.data: dict = data if data is not None else {}
        if self.path and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:   # never lose the conversation over a bad file
                logger.error("memory file unreadable, starting empty", extra=kv(file=self.path.name, error=str(e)))
                self._set_aside()

    def _set_aside(self) -> None:
        """Keep the unreadable file for a person to look at, next to earlier ones (memory.broken.json, then
        memory.broken-<time>.json): never overwrite one, and never fail the start over it."""
        assert self.path is not None
        target = self.path.with_suffix(".broken.json")
        if target.exists():
            target = self.path.with_suffix(f".broken-{datetime.now():%Y%m%dT%H%M%S%f}.json")
        try:
            os.replace(self.path, target)
        except OSError as e:
            logger.error("could not set the unreadable memory file aside", extra=kv(error=str(e)))

    def user(self, user_id: str) -> dict:
        return self.data.setdefault(user_id, {"facts": {}, "feedback": [], "episodes": []})

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    # ---------------------------------------------------------------- facts

    def remember(self, user_id: str, key: str, value: str) -> str:
        """Save one fact; returns a short text for the model. Raises MemoryRefused with the reason otherwise."""
        value = " ".join(str(value).split())
        reason = None
        if key in HRIS_KEYS or _EMPLOYMENT.search(value):
            what = key if key in HRIS_KEYS else "the employment type"
            reason = (f"{what} comes from the HR system and cannot be changed in the chat; tell the employee to "
                      "contact HR if their record is wrong")
        elif key not in FACT_KEYS:
            reason = f"unknown key {key!r}; allowed: {', '.join(FACT_KEYS)}"
        elif not value:
            reason = "empty value"
        elif len(value) > MAX_VALUE:
            reason = f"the value is longer than {MAX_VALUE} characters: store a short fact, not a text"
        elif _SENSITIVE.search(value):
            reason = ("health, religion and similar personal data are not stored; answer the question without "
                      "remembering it")
        elif contains_pii(value):
            reason = ("phone numbers, tax ids, e-mails, cards and IBANs are not stored; the HR record keeps the "
                      "employee's contacts, answer the question without remembering them")
        elif looks_like_rule(value):
            reason = ("this looks like a company rule (a number of days, hours or money); rules come only from the "
                      "documents, never from memory")
        if reason:
            logger.info("memory refused", extra=kv(user=user_id, key=key[:40], reason=reason.split(";")[0][:80]))
            raise MemoryRefused(f"NOT SAVED: {reason}")
        facts = self.user(user_id)["facts"]
        old = facts.get(key, {}).get("value")
        facts[key] = {"value": value, "updated": datetime.now().isoformat(timespec="seconds")}
        self.save()
        logger.info("memory saved", extra=kv(user=user_id, key=key, replaced=old is not None, chars=len(value)))
        logger.debug("memory saved %s=%r (was %r)", key, value, old)
        return f"saved {key}={value}" + (f" (was {old})" if old and old != value else "")

    def profile(self, user_id: str) -> dict[str, str]:
        return {k: v["value"] for k, v in self.user(user_id)["facts"].items()}

    # ---------------------------------------------------------------- feedback

    def record_feedback(self, user_id: str, rating: str, comment: str = "") -> bool:
        """A thumbs-down with a comment becomes a rule for the form of future answers. True if one was stored."""
        if rating not in ("up", "down"):
            raise ValueError(f"rating must be 'up' or 'down', not {rating!r}")
        comment = redact_text(" ".join(comment.split()))[:MAX_COMMENT]
        logger.info("feedback", extra=kv(user=user_id, rating=rating, has_comment=bool(comment)))
        if rating == "up" or not comment:
            return False
        if _SENSITIVE.search(comment):
            logger.info("feedback rule refused: sensitive", extra=kv(user=user_id))
            return False
        rules = self.user(user_id)["feedback"]
        if comment in rules:
            return False
        rules.append(comment)
        del rules[:-MAX_FEEDBACK]
        self.save()
        return True

    def feedback_rules(self, user_id: str) -> list[str]:
        return list(self.user(user_id)["feedback"])

    # ---------------------------------------------------------------- episodes and forgetting

    def add_episode(self, user_id: str, session: int, summary: str, day: str = "") -> None:
        episodes = self.user(user_id)["episodes"]
        episodes.append({"session": session, "date": day, "summary": redact_text(summary)})
        del episodes[:-MAX_EPISODES]
        self.save()
        logger.info("episode saved", extra=kv(user=user_id, session=session, chars=len(summary)))

    def recent_episodes(self, user_id: str, n: int = 3) -> list[dict]:
        return self.user(user_id)["episodes"][-n:]

    def forget(self, user_id: str) -> bool:
        """'Forget me': every fact, rule and episode of the employee. True if there was something."""
        had = self.data.pop(user_id, None) is not None
        self.save()
        logger.info("memory forgotten", extra=kv(user=user_id, had_data=had))
        return had
