"""The leaf tools of the HR agents. The shape: every tool takes one Pydantic model with its arguments and returns
a dict that can go to JSON; the descriptions the model sees are NOT here, they live in prompts/agents/tools-vN.json.

    policy agent      search_docs                                   the RAG search (access groups + country)
    calculator agent  calculate, days_between, business_days, convert_currency
    hr desk agent     get_employee_profile, draft_hr_letter, create_contractor_invoice*, submit_claim*

* a side effect (SIDE_EFFECTS): it runs only after a person said yes (loop.guard). A demo: nothing leaves the
laptop; with an outbox folder the created invoices and claims are written there as JSON.

The tools act for one person, the Session: who asks (a record of the demo HRIS, data/mock/employees.json), which
groups they read with, which date is today. The model never passes an employee id: it cannot read someone else's
profile or file a claim in their name.

Contracts both ways: ARGS validates what the model sends, RESULTS what a tool answers (loop.execute checks both; a
renamed or missing field is a visible schema error, never a silent None in the answer).

Idempotency: a side effect is keyed in code by who, what and the business fields (an invoice: the period; a claim:
its type, dates and amount; a claim without dates also by the month it is filed in, so next month's commuter
claim for the same amount is a new claim), never by free text the model may reword. A repeat with the same key
(the employee asks again, the agent retries after a lost answer, a host reconnects) returns the record made the
first time and creates nothing. With an outbox the keys survive restarts (outbox/ledger.json).
"""

from __future__ import annotations

import ast
import hashlib
import json
import operator
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hr_compass.agents.documents import quarantine
from hr_compass.knowledge.domain.retrieval import Hit
from hr_compass.shared.paths import ROOT

MOCK_DIR = ROOT / "data" / "mock"


class Search(Protocol):
    def search(self, text: str, groups: Iterable[str], country: str | None = None,
               k: int | None = None) -> list[Hit]: ...


@dataclass
class Session:
    """The person the agents work for, and what the tools need to act for them."""

    employee: dict[str, Any]                 # a record of the demo HRIS
    today: date
    search: Search | None = None             # None: search_docs answers that the documents are unavailable
    outbox: Path | None = None               # where side effects are written; None: nowhere (evals)
    fx_rates: dict[str, float] = field(default_factory=dict)
    _last_id: int = field(default=0, repr=False)
    _ledger: dict[str, dict] | None = field(default=None, repr=False)

    @property
    def groups(self) -> list[str]:
        return list(self.employee.get("groups") or ["all_employees"])

    @property
    def country(self) -> str | None:
        return self.employee.get("country")

    def next_id(self) -> int:
        """A number no record in the ledger has used yet. The ledger outlives the process and is shared by every
        employee of the outbox, so a counter that restarts at 1 would reuse CLM-0001 and overwrite its outbox file."""
        used = (int(m.group(1)) for r in self.ledger.values()
                if (m := re.search(r"(\d+)$", str(r.get("claim_id") or r.get("invoice_id") or ""))))
        self._last_id = max(self._last_id, *used, 0) + 1
        return self._last_id

    # ---------------------------------------------------------------- idempotency keys of the side effects

    @property
    def ledger(self) -> dict[str, dict]:
        """idempotency key -> the record created with it (from outbox/ledger.json when there is an outbox)."""
        if self._ledger is None:
            path = self.outbox / "ledger.json" if self.outbox else None
            self._ledger = json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else {}
        return self._ledger

    def remember_done(self, key: str, record: dict) -> None:
        self.ledger[key] = record
        if self.outbox is not None:
            self.outbox.mkdir(parents=True, exist_ok=True)
            (self.outbox / "ledger.json").write_text(json.dumps(self.ledger, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")


def load_employees(path: Path = MOCK_DIR / "employees.json") -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def load_fx_rates(path: Path = MOCK_DIR / "fx_rates.json") -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: float(v) for k, v in data.items() if not k.startswith("_")}


# ---------------------------------------------------------------- arguments

class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoArgs(Args):
    pass


class SearchArgs(Args):
    query: str = Field(min_length=2, max_length=300)
    k: int = Field(default=4, ge=1, le=8)


class CalcArgs(Args):
    expression: str = Field(min_length=1, max_length=200)


class DaysArgs(Args):
    date_from: date
    date_to: date


class BusinessDaysArgs(Args):
    date_from: date
    date_to: date
    holidays: list[date] = Field(default_factory=list, max_length=40)


Currency = Literal["USD", "UAH", "EUR", "CRC"]


class ConvertArgs(Args):
    amount: float = Field(ge=0, le=10_000_000)
    from_currency: Currency
    to_currency: Currency


class LetterArgs(Args):
    letter_type: Literal["employment_verification"]
    addressee: str = Field(default="To Whom It May Concern", min_length=2, max_length=120)
    include_salary: bool = False


class InvoiceArgs(Args):
    period: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    amount_usd: float = Field(gt=0, le=20_000)
    description: str = Field(min_length=3, max_length=200)


ClaimType = Literal["education_time_off", "floating_holiday", "emergency_assistance", "employee_loan",
                    "commuter_benefit"]


# What a claim of each type cannot do without. A missing one is an error that tells the model to ask the employee:
# the check is code, so a model that would fill in a plausible date or amount is stopped before anyone is asked.
CLAIM_NEEDS: dict[str, tuple[str, ...]] = {
    "education_time_off": ("date_from",), "floating_holiday": ("date_from",),
    "emergency_assistance": ("amount_usd",), "employee_loan": ("amount_usd",), "commuter_benefit": ("amount_usd",)}


class ClaimArgs(Args):
    claim_type: ClaimType
    date_from: date | None = None
    date_to: date | None = None
    amount_usd: float | None = Field(default=None, gt=0, le=50_000)
    description: str = Field(min_length=3, max_length=300)

    @model_validator(mode="after")
    def _has_what_the_type_needs(self) -> ClaimArgs:
        missing = [f for f in CLAIM_NEEDS[self.claim_type] if getattr(self, f) is None]
        if missing:
            raise ValueError(f"{' and '.join(missing)} is required for a {self.claim_type} claim and was not given: "
                             "ask the employee for it in one short question; do not guess it")
        return self


class ReadDocumentArgs(Args):
    doc_id: str = Field(pattern=r"^[0-9a-f]{12}$")


class AgentTaskArgs(Args):
    """The argument of an agent used as a tool by the orchestrator."""

    task: str = Field(min_length=3, max_length=1500)


# ---------------------------------------------------------------- search_docs

def search_docs(args: SearchArgs, s: Session) -> dict:
    """The project's hybrid search over the documents this person may read, of their country or company-wide."""
    if s.search is None:
        raise RuntimeError("the document search is not available")
    hits = s.search.search(args.query, s.groups, s.country, args.k)
    return {"results": [{"chunk_id": h.chunk.chunk_id, "title": h.chunk.title, "section": h.chunk.section,
                         "country": h.chunk.country or "company-wide", "text": quarantine(h.chunk.text)[0]}
                        for h in hits]}


# ---------------------------------------------------------------- calculate (a safe evaluator, never eval())

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS: dict[str, Callable[..., Any]] = {"min": min, "max": max, "round": round, "abs": abs}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent is too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"not allowed in an expression: {ast.unparse(node)!r}")


def calculate(args: CalcArgs, s: Session | None = None) -> dict:
    """Safe arithmetic: numbers, + - * / // % **, brackets, min, max, round, abs. No eval() of arbitrary code."""
    result = _eval(ast.parse(args.expression, mode="eval"))
    return {"expression": args.expression, "result": round(result, 6)}


# ---------------------------------------------------------------- dates

def days_between(args: DaysArgs, s: Session | None = None) -> dict:
    """Calendar days from date_from to date_to (negative if date_to is earlier)."""
    return {"date_from": args.date_from.isoformat(), "date_to": args.date_to.isoformat(),
            "days": (args.date_to - args.date_from).days}


def business_days(args: BusinessDaysArgs, s: Session | None = None) -> dict:
    """Monday-Friday from date_from to date_to, both included, minus the given holidays that fall on those days.

    The holidays come from the documents (the policy agent reads them), not from a calendar in code: the company
    observes its own list (US holidays, Ukrainian ones as floating holidays)."""
    if args.date_to < args.date_from:
        raise ValueError("date_to is before date_from")
    if (args.date_to - args.date_from).days > 366:
        raise ValueError("the period is longer than a year")
    days = [args.date_from + timedelta(n) for n in range((args.date_to - args.date_from).days + 1)]
    weekdays = [d for d in days if d.weekday() < 5]
    excluded = sorted({h for h in args.holidays if h in set(weekdays)})
    return {"date_from": args.date_from.isoformat(), "date_to": args.date_to.isoformat(),
            "weekdays": len(weekdays), "holidays_excluded": [h.isoformat() for h in excluded],
            "business_days": len(weekdays) - len(excluded)}


# ---------------------------------------------------------------- convert_currency

def convert_currency(args: ConvertArgs, s: Session) -> dict:
    """Fixed demo rates (data/mock/fx_rates.json), for illustration only."""
    rates = s.fx_rates
    missing = [c for c in (args.from_currency, args.to_currency) if c not in rates]
    if missing:
        raise ValueError(f"no demo rate for {', '.join(missing)}")
    rate = rates[args.to_currency] / rates[args.from_currency]
    return {"amount": args.amount, "from_currency": args.from_currency, "to_currency": args.to_currency,
            "rate": round(rate, 6), "result": round(args.amount * rate, 2),
            "note": "demo rate, not the rate Accounting will use on the payment date"}


# ---------------------------------------------------------------- the demo HRIS

_PUBLIC = ("employee_id", "name", "country", "position", "employment", "hire_date", "manager", "office",
           "office_days_per_week", "net_salary_usd", "monthly_fee_usd")


def get_employee_profile(args: NoArgs, s: Session) -> dict:
    """The record of the person asking (never of anyone else): country, position, employment type, hire date..."""
    return {k: s.employee[k] for k in _PUBLIC if k in s.employee}


def draft_hr_letter(args: LetterArgs, s: Session) -> dict:
    """An employment verification letter from the company template, filled from the profile. A draft: HR signs it."""
    e = s.employee
    status = {"full_time": "Full-time", "part_time": "Part-time", "contractor": "Contractor"}.get(
        e.get("employment", ""), e.get("employment", ""))
    lines = [f"{s.today:%B} {s.today.day}, {s.today.year}", "", f"{args.addressee},", "",
             f"This letter is to verify that {e['name']} is currently employed with the Company as a {e['position']}. "
             f"They have been employed with us since {e['hire_date']}.", "", "Employment Details:",
             f"- Employee Name: {e['name']}", f"- Job Title: {e['position']}", f"- Employment Status: {status}",
             f"- Start Date: {e['hire_date']}"]
    if args.include_salary:
        salary = e.get("net_salary_usd") or e.get("monthly_fee_usd")
        if salary is None:
            raise ValueError("the profile has no salary to include")
        lines.append(f"- Current Salary: {salary} USD per month")
    lines += ["", "Please feel free to contact us if you require any additional information or clarification.", "",
              "Sincerely,", "HR Business Partner"]
    return {"status": "draft", "letter_type": args.letter_type,
            "note": "a draft for HR to check and sign; nothing was sent", "text": "\n".join(lines)}


# ---------------------------------------------------------------- side effects

SIDE_EFFECTS = {"create_contractor_invoice", "submit_claim"}   # tools that change something outside the conversation
# The business identity of a side effect: what makes two requests the same one (free text is left out on purpose).
IDEMPOTENCY_FIELDS = {"create_contractor_invoice": ("period",),
                      "submit_claim": ("claim_type", "date_from", "date_to", "amount_usd")}


def idempotency_key(tool: str, args: BaseModel, s: Session) -> str:
    data = args.model_dump(mode="json")
    basis = {"employee": s.employee["employee_id"], "tool": tool,
             **{k: data.get(k) for k in IDEMPOTENCY_FIELDS[tool]}}
    if tool == "submit_claim" and data.get("date_from") is None:
        basis["month"] = s.today.strftime("%Y-%m")   # an undated claim (commuter benefit...) is one per amount a month
    return hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest()[:16]


def _already_done(key: str, s: Session) -> dict | None:
    done = s.ledger.get(key)
    if done is None:
        return None
    # the note says that the record EXISTS: after a lost answer the model read "already done earlier" as a failure
    # and told the employee the invoice could not be checked (eval f07, first run of v5)
    return {**done, "duplicate": True,
            "note": "this record exists: it was made by an earlier call with the same details (also when that "
                    "call's answer was lost); nothing new was created. Tell the employee it is done and give its id."}


def create_contractor_invoice(args: InvoiceArgs, s: Session) -> dict:
    """A monthly invoice of a contractor to the company: one per period. A demo: written to the outbox."""
    e = s.employee
    if e.get("employment") != "contractor":
        raise ValueError(f"only contractors invoice the company; this person is employed as {e.get('employment')}")
    key = idempotency_key("create_contractor_invoice", args, s)
    if (done := _already_done(key, s)) is not None:
        return done
    invoice = {"status": "created", "invoice_id": f"INV-{args.period}-{e['employee_id']}-{s.next_id():02d}",
               "contractor": e["name"], "period": args.period, "amount_usd": round(args.amount_usd, 2),
               "description": args.description, "issued": s.today.isoformat(), "idempotency_key": key}
    _write(s, invoice["invoice_id"], invoice)
    s.remember_done(key, invoice)
    return invoice


def submit_claim(args: ClaimArgs, s: Session) -> dict:
    """A request to HR on the person's behalf (time off, financial support, commuter benefit). A demo."""
    if args.date_from and args.date_to and args.date_to < args.date_from:
        raise ValueError("date_to is before date_from")
    key = idempotency_key("submit_claim", args, s)
    if (done := _already_done(key, s)) is not None:
        return done
    claim = {"status": "submitted", "claim_id": f"CLM-{s.next_id():04d}", "employee_id": s.employee["employee_id"],
             **args.model_dump(mode="json", exclude_none=True), "submitted": s.today.isoformat(),
             "idempotency_key": key}
    _write(s, claim["claim_id"], claim)
    s.remember_done(key, claim)
    return claim


def _write(s: Session, name: str, record: dict) -> None:
    if s.outbox is None:
        return
    s.outbox.mkdir(parents=True, exist_ok=True)
    (s.outbox / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- registry

ARGS: dict[str, type[Args]] = {
    "search_docs": SearchArgs, "calculate": CalcArgs, "days_between": DaysArgs, "business_days": BusinessDaysArgs,
    "convert_currency": ConvertArgs, "get_employee_profile": NoArgs, "draft_hr_letter": LetterArgs,
    "create_contractor_invoice": InvoiceArgs, "submit_claim": ClaimArgs,
}
FUNCS: dict[str, Callable[[Any, Session], dict]] = {
    "search_docs": search_docs, "calculate": calculate, "days_between": days_between, "business_days": business_days,
    "convert_currency": convert_currency, "get_employee_profile": get_employee_profile,
    "draft_hr_letter": draft_hr_letter, "create_contractor_invoice": create_contractor_invoice,
    "submit_claim": submit_claim,
}


# ---------------------------------------------------------------- what the tools answer (checked by loop.execute)

class Result(BaseModel):
    """The fields the agent relies on; anything else may come and go."""

    model_config = ConfigDict(extra="allow")


class SearchHitResult(Result):
    chunk_id: str
    title: str
    text: str


class SearchResult(Result):
    results: list[SearchHitResult]


class CalcResult(Result):
    expression: str
    result: float


class DaysResult(Result):
    date_from: str
    date_to: str
    days: int


class BusinessDaysResult(Result):
    weekdays: int
    holidays_excluded: list[str]
    business_days: int


class ConvertResult(Result):
    amount: float
    rate: float
    result: float


class ProfileResult(Result):
    employee_id: str
    name: str
    country: str
    position: str
    employment: str
    hire_date: str


class LetterResult(Result):
    status: str
    text: str


class InvoiceResult(Result):
    status: str
    invoice_id: str
    period: str
    amount_usd: float


class ClaimResult(Result):
    status: str
    claim_id: str
    claim_type: str


class DocumentResult(Result):
    doc_id: str
    title: str
    text: str


class AgentAnswerResult(Result):
    agent: str
    answer: str


RESULTS: dict[str, type[Result]] = {
    "search_docs": SearchResult, "calculate": CalcResult, "days_between": DaysResult,
    "business_days": BusinessDaysResult, "convert_currency": ConvertResult, "get_employee_profile": ProfileResult,
    "draft_hr_letter": LetterResult, "create_contractor_invoice": InvoiceResult, "submit_claim": ClaimResult,
    "read_document": DocumentResult,
}


def bind(session: Session, names: Iterable[str] | None = None) -> dict[str, Callable[[Any], dict]]:
    """{tool name: fn(args)} acting for `session`: what the executor runs."""
    names = list(FUNCS) if names is None else list(names)
    return {n: (lambda args, fn=FUNCS[n]: fn(args, session)) for n in names}
