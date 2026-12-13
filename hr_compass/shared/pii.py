"""Personal data in free text: find it, replace it with placeholders, put it back for the person who wrote it.

    vault = PiiVault()
    masked = vault.mask("Мій ІПН 3012345670, телефон +380 67 123 45 67")   # "Мій ІПН <TAXID_1>, телефон <PHONE_1>"
    messages = vault.mask_messages(messages)          # what the model gets
    answer = vault.unmask(reply)                      # what the employee gets
    mask_text(line)                                   # logs and traces: placeholders, no mapping kept
    redact_text(text)                                 # what is stored (Redis, memory): "<TAXID>", "<PHONE>"
    contains_pii(text)                                # does the text hold any of it?

The mapping lives only in the vault (one turn of one conversation) and is never written anywhere: a mapping stored
next to the logs would undo the masking. What is kept between requests is redacted: the kind stays, the value and its
number go, so nothing can be put back and the <PHONE_1> of one turn is not mistaken for the <PHONE_1> of the next.

Rules, not a library: Presidio and the like know English data only, so the Ukrainian ones are ours.
- PHONE: +380 / 380 / 0XX in any spelling (spaces, dashes, brackets), US (XXX) XXX-XXXX, any +<country> number.
- TAXID: the Ukrainian ІПН (РНОКПП), 10 digits with a valid check digit; without a valid one only right after a word
  like "ІПН" (a typo is still somebody's number), so an amount or an id of 10 digits stays.
- EMAIL; CARD: 13-19 digits that pass Luhn; IBAN: UA + 27 digits that pass mod-97.
Names are not masked (a decision: the model needs no name, and no regex finds names reliably).
No rule finds everything: what was never collected cannot leak, so the logs keep no texts at INFO anyway.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

_SEP = r"[\s.\-]?"
_EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
_IBAN = re.compile(r"(?<![\w])UA\d{2}(?:\s?\d){25}(?!\d)", re.IGNORECASE)
_CARD = re.compile(r"(?<![\d\w])(?:\d[ \-]?){12,18}\d(?![\d\w])")
_PHONES = (
    # Ukraine: +380 67 123 45 67, 380671234567, (067) 123-45-67, 0671234567
    re.compile(rf"(?<![\w+])(?:\+?\s?38\s?)?\(?0\s?\d{{2}}\)?{_SEP}\d{{3}}{_SEP}\d{{2}}{_SEP}\d{{2}}(?![\w])"),
    # any other country written with +: +506 8888 8888, +1 (555) 123-4567
    re.compile(r"(?<![\w+])\+\d{1,3}[\s.\-]?(?:\(?\d{1,4}\)?[\s.\-]?){1,4}\d{2,4}(?![\w])"),
    # US without the country code: (555) 123-4567, 555-123-4567
    re.compile(r"(?<![\w(])\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}(?![\w])"),
)
_TAXID = re.compile(r"(?<![\w\-])\d{10}(?![\w\-])")
_TAXID_WORD = re.compile(r"\b(?:ІПН|ИНН|РНОКПП|ідентифікаційн\w*|идентификационн\w*|податков\w*\s+номер\w*|tax\s*id|"
                         r"tin)\W{0,12}$", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"<(PHONE|TAXID|EMAIL|CARD|IBAN)_(\d+)>")
_TAXID_WEIGHTS = (-1, 5, 7, 9, 4, 6, 10, 5, 7)


def taxid_ok(digits: str) -> bool:
    """The check digit of a Ukrainian ІПН (РНОКПП)."""
    if len(digits) != 10 or not digits.isdigit():
        return False
    total = sum(w * int(d) for w, d in zip(_TAXID_WEIGHTS, digits, strict=False))
    return total % 11 % 10 == int(digits[9])


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def iban_ok(iban: str) -> bool:
    s = re.sub(r"\s", "", iban).upper()
    moved = s[4:] + s[:4]
    return int("".join(str(int(ch, 36)) for ch in moved)) % 97 == 1


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _phone_ok(value: str) -> bool:
    return 9 <= len(_digits(value)) <= 15


@dataclass(frozen=True, slots=True)
class _Rule:
    kind: str
    pattern: re.Pattern[str]
    valid: Callable[[str, str, int], bool]      # (value, the whole text, start) -> is it PII
    key: Callable[[str], str]                   # the same person's value in another spelling -> the same placeholder


def _taxid_valid(value: str, text: str, start: int) -> bool:
    return taxid_ok(value) or bool(_TAXID_WORD.search(text[max(0, start - 40):start]))


def _phone_key(value: str) -> str:
    digits = _digits(value)
    return digits[-9:] if digits.startswith(("380", "0")) else digits    # +380 67... == 067... == 380 67...


# The order matters: an e-mail or an IBAN holds digits that a later rule would take apart.
RULES: tuple[_Rule, ...] = (
    _Rule("EMAIL", _EMAIL, lambda v, t, s: True, str.lower),
    _Rule("IBAN", _IBAN, lambda v, t, s: iban_ok(v), lambda v: _digits(v)),
    _Rule("CARD", _CARD, lambda v, t, s: 13 <= len(_digits(v)) <= 19 and luhn_ok(_digits(v)), _digits),
    *(_Rule("PHONE", p, lambda v, t, s: _phone_ok(v), _phone_key) for p in _PHONES),
    _Rule("TAXID", _TAXID, _taxid_valid, str),
)


@dataclass
class PiiVault:
    """One turn's masking. The same value (in any spelling) gets the same placeholder; `unmask` puts back the
    spelling seen first. `found` counts distinct values per kind (for the trace: counts, never values)."""

    _by_key: dict[tuple[str, str], str] = field(default_factory=dict)
    _values: dict[str, str] = field(default_factory=dict)
    _counts: Counter[str] = field(default_factory=Counter)

    @property
    def found(self) -> dict[str, int]:
        return dict(self._counts)

    def _placeholder(self, kind: str, value: str, key: str) -> str:
        known = self._by_key.get((kind, key))
        if known:
            return known
        self._counts[kind] += 1
        placeholder = f"<{kind}_{self._counts[kind]}>"
        self._by_key[(kind, key)] = placeholder
        self._values[placeholder] = value
        return placeholder

    def mask(self, text: str) -> str:
        if not text:
            return text
        for rule in RULES:
            def replace(m: re.Match[str], rule: _Rule = rule, source: str = text) -> str:
                value = m.group(0)
                if not rule.valid(value, source, m.start()):
                    return value
                return self._placeholder(rule.kind, value, rule.key(value))
            text = rule.pattern.sub(replace, text)
        return text

    def unmask(self, text: str) -> str:
        if not text or not self._values:
            return text
        return _PLACEHOLDER.sub(lambda m: self._values.get(m.group(0), m.group(0)), text)

    def mask_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """A copy of chat messages with every text masked: content (a string or text parts) and tool-call arguments."""
        out = copy.deepcopy(messages)
        for m in out:
            content = m.get("content")
            if isinstance(content, str):
                m["content"] = self.mask(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"] = self.mask(part["text"])
            for call in m.get("tool_calls") or []:
                fn = call.get("function") if isinstance(call, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    fn["arguments"] = self.mask(fn["arguments"])
        return out


class StreamUnmasker:
    """Streamed tokens back to real values: a placeholder may arrive in pieces ("<PH", "ONE_1>"), so an unfinished
    one is held until its ">" (or until `flush` at the end of the step)."""

    LONGEST = len("<TAXID_9999>")

    def __init__(self, vault: PiiVault) -> None:
        self.vault, self.buffer = vault, ""

    def feed(self, text: str) -> str:
        self.buffer += text
        start = self.buffer.rfind("<")
        if start != -1 and ">" not in self.buffer[start:] and len(self.buffer) - start < self.LONGEST:
            out, self.buffer = self.buffer[:start], self.buffer[start:]
        else:
            out, self.buffer = self.buffer, ""
        return self.vault.unmask(out)

    def flush(self) -> str:
        out, self.buffer = self.buffer, ""
        return self.vault.unmask(out)


def mask_text(text: str) -> str:
    """Placeholders without a mapping: for logs and traces, where nothing is ever put back."""
    return PiiVault().mask(text)


def mask_data(value: Any) -> Any:
    """A copy of JSON-like data (a trace) with every string masked; one vault, so a value keeps one placeholder."""
    vault = PiiVault()

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return vault.mask(v)
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [walk(x) for x in v]
        return v
    return walk(value)


def contains_pii(text: str) -> bool:
    vault = PiiVault()
    vault.mask(text or "")
    return bool(vault.found)


def _unnumber(value: Any) -> Any:
    """<PHONE_1> -> <PHONE> in every string of JSON-like data."""
    if isinstance(value, str):
        return _PLACEHOLDER.sub(lambda m: f"<{m.group(1)}>", value)
    if isinstance(value, dict):
        return {k: _unnumber(x) for k, x in value.items()}
    if isinstance(value, list | tuple):
        return [_unnumber(x) for x in value]
    return value


def redact_text(text: str) -> str:
    """For what is stored: "<PHONE>", "<TAXID>" ... in place of the values, with no mapping anywhere."""
    return _unnumber(mask_text(text)) if text else text


def redact_data(value: Any) -> Any:
    """`redact_text` on every string of JSON-like data (a stored answer, a tool result)."""
    return _unnumber(mask_data(value))


def redact_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat messages as they are stored for the next turn: content and tool-call arguments redacted; roles, tool-call
    ids and names untouched."""
    return _unnumber(PiiVault().mask_messages(messages))
