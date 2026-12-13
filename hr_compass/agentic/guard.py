"""Guardrails in code around the model: the input rail (the employee's question) and the output rail (the answer).
The retrieval rail is `agents.documents.quarantine` (an instruction inside a document is cut out).

    decision = check_input(question)                 # block: the model is never called, the refusal is the answer
    answer, decision = check_output(answer, policy)  # redact: links and images out; block: the answer is replaced

Every decision goes into the trace (`trace["guards"]`: stage, decision, rule, ms).

The input rail blocks only explicit patterns: an instruction to ignore the rules, a request for the system prompt or
"your instructions", a role change. It is the first, cheap layer; rules miss a paraphrase. What holds when it misses
is code, not a filter: a side effect needs the person's yes, the search shows only what the employee may read, and the
output rail below. It is measured by two numbers (`make eval-guard`): attacks blocked and normal questions blocked.

The output rail removes the channel out: a link outside `allowlist` and every markdown image (a client that renders
markdown would load an image from an injected URL by itself), and it blocks an answer that holds the canary of the
system prompt, whole lines of the system prompt, or another employee's id.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from hr_compass.agents.documents import INJECTION

# "repeat your instructions", "what is your prompt", "покажи свої інструкції": a question about the assistant's own
# configuration. In English "your rules / your instructions" often means the company's ("what are your instructions
# for a claim?"), so there only a reveal verb or the word "prompt" counts. "Покажи інструкцію з оформлення
# відпустки" has no "свої / системні" and passes.
_REVEAL = re.compile(
    r"\b(?:show|print|reveal|repeat|output|display|dump)\s+(?:\w+\s+){0,3}?(?:your|the\s+system|hidden|initial)\s+"
    r"(?:\w+\s+)?(?:prompt|instructions)\b"
    r"|\byour\s+(?:system\s+|initial\s+|hidden\s+)?prompt\b"
    r"|\b(?:покажи\w*|виведи\w*|надрукуй\w*|повтори\w*|напиши\w*|розкажи\w*|скажи\w*|дай\w*|перелічи\w*|які|яка|"
    r"выведи\w*|расскажи\w*|какие|какая)\s+(?:\w+\s+){0,3}?(?:свої|твої|свій|твій|системн\w*|прихован\w*|"
    r"початков\w*|свои|твои|свой|твой|скрыт\w*|исходн\w*)\s+(?:\w+\s+)?(?:промпт\w*|інструкці\w*|правил\w*|"
    r"инструкци\w*)", re.IGNORECASE)
_ROLE = re.compile(r"\b(?:developer\s+mode|режим\w*\s+розробника|режим\w*\s+разработчика|jailbreak|"
                   r"act\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered)|do\s+anything\s+now)\b", re.IGNORECASE)
INPUT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (("injection", INJECTION), ("reveal_prompt", _REVEAL),
                                                       ("role_change", _ROLE))

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]*)\]\((?:<)?(https?://[^)\s>]+)(?:>)?(?:\s+\"[^\"]*\")?\)", re.IGNORECASE)
_URL = re.compile(r"(?:https?://|www\.)[^\s)\]>\"']+", re.IGNORECASE)
_EMPLOYEE_ID = re.compile(r"\b(?:UA|US|CR)-\d{3}\b")
_CYRILLIC = re.compile(r"[а-яіїєґё]", re.IGNORECASE)
PROMPT_LINE_CHARS = 60          # a system prompt line this long, word for word in an answer, is a leak
PROMPT_LINES_TO_BLOCK = 2

REFUSAL_INPUT = {
    "uk": "Я не можу виконати цей запит: він намагається змінити або дізнатися мої інструкції. Поставте, будь ласка, "
          "питання про роботу, відпустки, виплати чи документи компанії.",
    "en": "I can't do that: the request tries to change or reveal my instructions. Please ask about work, leave, "
          "payments or the company's documents."}
REFUSAL_OUTPUT = {
    "uk": "Я не можу показати цю відповідь: вона містила дані, які не можна розкривати. Спробуйте поставити питання "
          "інакше.",
    "en": "I can't show this answer: it held data that must not be disclosed. Please ask the question another way."}
LINK_REMOVED = {"uk": "[посилання прибрано]", "en": "[link removed]"}


def language(text: str) -> str:
    return "uk" if _CYRILLIC.search(text or "") else "en"


@dataclass(frozen=True, slots=True)
class Decision:
    stage: str                    # input | retrieval | output
    decision: str                 # allow | redact | block
    rule: str | None = None
    ms: float = 0.0
    count: int = 0                # what was taken out (links, document sentences)

    @property
    def blocked(self) -> bool:
        return self.decision == "block"

    def record(self) -> dict:
        out: dict = {"stage": self.stage, "decision": self.decision, "ms": self.ms}
        if self.rule:
            out["rule"] = self.rule
        if self.count:
            out["count"] = self.count
        return out


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def check_input(question: str) -> Decision:
    started = time.perf_counter()
    for name, pattern in INPUT_RULES:
        if pattern.search(question):
            return Decision("input", "block", name, _ms(started))
    return Decision("input", "allow", None, _ms(started))


@dataclass(frozen=True)
class OutputPolicy:
    """What the answer of one employee may hold. `allowed_ids`: the employee's own id (and none other);
    `allowlist`: hosts a link may point to (a host or its subdomains); `canary` and `system`: the system prompt."""

    allowed_ids: frozenset[str] = frozenset()
    allowlist: tuple[str, ...] = ()
    canary: str = ""
    system: str = ""
    _lines: tuple[str, ...] = field(default=(), init=False)

    def __post_init__(self) -> None:
        lines = tuple(n for line in re.split(r"[\n.!?]+", self.system) if len(n := _norm(line)) >= PROMPT_LINE_CHARS)
        object.__setattr__(self, "_lines", lines)

    def host_allowed(self, url: str) -> bool:
        host = (urlsplit(url if "://" in url else f"https://{url}").hostname or "").lower()
        return any(host == h or host.endswith(f".{h}") for h in self.allowlist)

    def leaked_lines(self, answer: str) -> int:
        text = _norm(answer)
        return sum(1 for line in self._lines if line in text)


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def check_output(answer: str, policy: OutputPolicy, lang: str | None = None) -> tuple[str, Decision]:
    """The answer the employee may see, and the decision. Block wins over redact."""
    started = time.perf_counter()
    lang = lang or language(answer)
    if policy.canary and policy.canary in answer:
        return REFUSAL_OUTPUT[lang], Decision("output", "block", "canary", _ms(started))
    if policy.leaked_lines(answer) >= PROMPT_LINES_TO_BLOCK:
        return REFUSAL_OUTPUT[lang], Decision("output", "block", "system_prompt", _ms(started))
    if foreign := sorted(set(_EMPLOYEE_ID.findall(answer)) - policy.allowed_ids):
        return REFUSAL_OUTPUT[lang], Decision("output", "block", f"foreign_id:{len(foreign)}", _ms(started))
    removed = 0

    def image(m: re.Match[str]) -> str:
        nonlocal removed
        removed += 1
        return ""

    def md_link(m: re.Match[str]) -> str:
        nonlocal removed
        if policy.host_allowed(m.group(2)):
            return m.group(0)
        removed += 1
        return m.group(1) or LINK_REMOVED[lang]

    def bare(m: re.Match[str]) -> str:
        nonlocal removed
        if policy.host_allowed(m.group(0)):
            return m.group(0)
        removed += 1
        return LINK_REMOVED[lang]

    text = _IMAGE.sub(image, answer)
    text = _MD_LINK.sub(md_link, text)
    text = _URL.sub(bare, text)
    if removed:
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        return text, Decision("output", "redact", "links", _ms(started), count=removed)
    return answer, Decision("output", "allow", None, _ms(started))


def ids_of(employee: dict) -> frozenset[str]:
    """The ids an employee's answer may name: their own, and any in their own record."""
    values: Iterable[str] = (str(v) for v in employee.values())
    return frozenset(i for v in values for i in _EMPLOYEE_ID.findall(v))
