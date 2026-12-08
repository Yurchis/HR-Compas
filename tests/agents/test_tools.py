from __future__ import annotations

import json
from datetime import date

import pytest

from hr_compass.agents import tools
from hr_compass.agents.tools import (
    BusinessDaysArgs,
    CalcArgs,
    ClaimArgs,
    ConvertArgs,
    DaysArgs,
    InvoiceArgs,
    LetterArgs,
    NoArgs,
    SearchArgs,
)
from hr_compass.knowledge.domain.retrieval import Hit
from tests.agents.scripted import CONTRACTOR, session
from tests.fakes import chunk


def test_calculate_caps_and_rounds_without_eval():
    assert tools.calculate(CalcArgs(expression="min(140, 120) + min(35, 30)"))["result"] == 150
    assert tools.calculate(CalcArgs(expression="2.62 * 30"))["result"] == 78.6
    with pytest.raises(ValueError, match="not allowed"):
        tools.calculate(CalcArgs(expression="__import__('os').getcwd()"))


def test_days_between_counts_calendar_days_either_way():
    assert tools.days_between(DaysArgs(date_from=date(2026, 3, 16), date_to=date(2026, 12, 1)))["days"] == 260
    assert tools.days_between(DaysArgs(date_from=date(2026, 12, 1), date_to=date(2026, 11, 30)))["days"] == -1


def test_business_days_skip_weekends_and_the_given_holidays_on_weekdays_only():
    week = tools.business_days(BusinessDaysArgs(date_from=date(2026, 11, 23), date_to=date(2026, 11, 29),
                                                holidays=[date(2026, 11, 26), date(2026, 11, 28)]))

    assert (week["weekdays"], week["business_days"], week["holidays_excluded"]) == (5, 4, ["2026-11-26"])
    with pytest.raises(ValueError):
        tools.business_days(BusinessDaysArgs(date_from=date(2026, 11, 27), date_to=date(2026, 11, 23)))


def test_convert_currency_uses_the_demo_rates_and_says_so():
    result = tools.convert_currency(ConvertArgs(amount=500, from_currency="USD", to_currency="UAH"), session())

    assert result["result"] == 20900.0 and "demo" in result["note"]
    with pytest.raises(ValueError, match="EUR"):
        tools.convert_currency(ConvertArgs(amount=1, from_currency="USD", to_currency="EUR"), session())


def test_the_profile_is_the_record_of_the_person_asking_without_their_access_groups():
    profile = tools.get_employee_profile(NoArgs(), session())

    assert profile["hire_date"] == "2026-03-16" and profile["position"] == "QA Engineer"
    assert "groups" not in profile


def test_search_docs_searches_with_the_session_groups_and_country():
    seen = []

    class Search:
        def search(self, text, groups, country=None, k=None):
            seen.append((text, list(groups), country, k))
            return [Hit(chunk("UA/vacation.pdf#0", "24 calendar days", country="UA"), 0.9)]

    result = tools.search_docs(SearchArgs(query="vacation days", k=3), session(search=Search()))

    assert seen == [("vacation days", ["all_employees"], "UA", 3)]
    assert result["results"][0]["chunk_id"] == "UA/vacation.pdf#0" and result["results"][0]["country"] == "UA"


def test_the_letter_is_a_draft_and_shows_the_salary_only_when_asked():
    plain = tools.draft_hr_letter(LetterArgs(letter_type="employment_verification", addressee="Demo Bank"), session())
    with_salary = tools.draft_hr_letter(LetterArgs(letter_type="employment_verification", include_salary=True),
                                        session())

    assert plain["status"] == "draft" and "Demo Bank" in plain["text"] and "QA Engineer" in plain["text"]
    assert "2000" not in plain["text"] and "2000 USD" in with_salary["text"]


def test_only_a_contractor_creates_an_invoice_and_it_lands_in_the_outbox(tmp_path):
    args = InvoiceArgs(period="2026-11", amount_usd=3100, description="consulting services")
    with pytest.raises(ValueError, match="only contractors"):
        tools.create_contractor_invoice(args, session())

    invoice = tools.create_contractor_invoice(args, session(CONTRACTOR, outbox=tmp_path))

    assert invoice["status"] == "created" and invoice["invoice_id"].startswith("INV-2026-11-CR-001")
    assert json.loads((tmp_path / f"{invoice['invoice_id']}.json").read_text(encoding="utf-8"))["amount_usd"] == 3100


def test_a_claim_is_filed_for_the_session_employee_and_checks_its_dates():
    claim = tools.submit_claim(ClaimArgs(claim_type="education_time_off", date_from=date(2027, 1, 15),
                                         description="QA conference"), session())

    assert claim["status"] == "submitted" and claim["employee_id"] == "UA-001" and claim["date_from"] == "2027-01-15"
    with pytest.raises(ValueError):
        tools.submit_claim(ClaimArgs(claim_type="floating_holiday", date_from=date(2027, 1, 2),
                                     date_to=date(2027, 1, 1), description="holiday"), session())


def test_every_tool_has_an_arguments_model_and_the_demo_data_loads():
    assert set(tools.ARGS) == set(tools.FUNCS) and set(tools.FUNCS) >= tools.SIDE_EFFECTS
    employees = tools.load_employees()
    assert {"UA-001", "US-001", "CR-001"} <= set(employees)
    assert all(e["country"] in ("UA", "USA", "Costa Rica") for e in employees.values())
    assert tools.load_fx_rates()["USD"] == 1.0
