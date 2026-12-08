from __future__ import annotations

import hashlib

import pytest

from hr_compass.ingestion.domain.dedup import (
    canonical,
    content_hash,
    exact_duplicates,
    jaccard,
    near_duplicates,
    shingles,
    superseded,
)

ARCHIVE = "/Archive/"

TEXT = "# Paid vacation\n\nEmployees get 24 calendar days a year."


@pytest.mark.parametrize("variant", [
    TEXT.replace("\n", "\r\n"),                      # Windows line endings
    TEXT.replace("\n", "\r"),                        # old Mac line endings
    "  " + TEXT.replace(" ", "   ") + " \n\n",       # extra and trailing spaces
    TEXT.replace(" ", "\t"),                         # tabs
    TEXT.replace("\n\n", "\n\n\n\n"),                # more blank lines
    TEXT.replace("Employees get", "Employees\nget"), # a line wrapped elsewhere
    TEXT.replace("\n\n", "\f"),                      # a page break
    "﻿" + TEXT.replace("24", "24​"),       # BOM and zero-width space
    TEXT.replace(" ", " "),                     # non-breaking spaces
    TEXT.replace("24", "２４"),                       # full-width digits (NFKC)
])
def test_same_content_gives_the_same_hash(variant):
    assert content_hash(variant) == content_hash(TEXT)


@pytest.mark.parametrize("other", [
    TEXT.replace("24", "25"),                        # a different number of days
    TEXT.lower(),                                    # case is content
    TEXT.replace("# Paid", "## Paid"),               # structure is content
    TEXT.replace("Employees get", "Employeesget"),   # removed space joins two words
])
def test_different_content_gives_a_different_hash(other):
    assert content_hash(other) != content_hash(TEXT)


def test_hash_is_sha256_of_the_canonical_form():
    assert canonical(" a\r\n\tb ") == "a b"
    assert content_hash(" a\r\n\tb ") == hashlib.sha256(b"a b").hexdigest()


# ---------------------------------------------------------------- near duplicates

POLICY = (
    "Employees are eligible for twenty four calendar days of paid annual leave. Vacation accrues "
    "proportionally throughout the calendar year and is calculated daily based on continuous employment. "
    "Requests are submitted in BambooHR at least two weeks before the planned start date. "
    "Unused vacation does not carry over to the following calendar year and is paid through payroll. "
    "Advance vacation requires approval from the direct manager and Human Resources."
)


def test_shingles_are_word_runs_ignoring_case_punctuation_and_markup():
    assert shingles("# One, two THREE four five six!") == {("one", "two", "three", "four", "five"),
                                                         ("two", "three", "four", "five", "six")}
    assert shingles("Too short") == {("too", "short")}
    assert shingles(" -- ") == set()


def test_jaccard():
    assert jaccard({1, 2, 3}, {2, 3, 4}) == 0.5
    assert jaccard(set(), set()) == 0.0


def test_a_new_version_of_a_document_is_a_near_duplicate_and_unrelated_ones_are_not():
    docs = {
        "policy_v1.pdf": POLICY,
        "policy_v2.docx": POLICY.replace("Human Resources.", "Human Resources. Approvals take one day."),
        "vpn.docx": "Install the VPN client from the Software Center and sign in with your company e-mail.",
    }

    [(a, b, score)] = near_duplicates(docs)

    assert (a, b) == ("policy_v1.pdf", "policy_v2.docx")
    assert 0.8 <= score < 1.0


def test_every_pair_is_compared_once_and_the_most_similar_comes_first():
    v2 = POLICY.replace("two weeks", "three weeks")
    v3 = v2.replace("calendar year and is paid", "year and is paid")
    pairs = near_duplicates([("v1", POLICY), ("v2", v2), ("v3", v3)], threshold=0.5)

    assert [(a, b) for a, b, _ in pairs] == [("v2", "v3"), ("v1", "v2"), ("v1", "v3")]
    assert [s for *_, s in pairs] == sorted((s for *_, s in pairs), reverse=True)


def test_exact_copies_score_one_and_empty_documents_never_match():
    pairs = near_duplicates({"a": POLICY, "a copy": POLICY.upper(), "scan1": "", "scan2": " "})

    assert pairs == [("a", "a copy", 1.0)]


# ---------------------------------------------------------------- exact duplicates: which copy is kept


def test_of_identical_documents_one_is_kept_and_the_others_point_to_it():
    hashes = {"HR/Policy/vacation.docx": "h1", "HR/Policy/Archive/vacation.docx": "h1", "HR/vacation.docx": "h1",
              "HR/remote.docx": "h2"}

    assert exact_duplicates(hashes, ARCHIVE) == {"HR/Policy/vacation.docx": "HR/vacation.docx",   # shorter path
                                                 "HR/Policy/Archive/vacation.docx": "HR/vacation.docx"}


def test_a_current_copy_is_kept_over_an_archived_one_whatever_the_path_length():
    hashes = {"a/Archive/x.pdf": "h", "a/long/folder/name/x.pdf": "h"}

    assert exact_duplicates(hashes, ARCHIVE) == {"a/Archive/x.pdf": "a/long/folder/name/x.pdf"}


def test_the_kept_copy_does_not_depend_on_the_input_order():
    one = exact_duplicates({"b/x.docx": "h", "a/x.docx": "h"}, ARCHIVE)
    two = exact_duplicates({"a/x.docx": "h", "b/x.docx": "h"}, ARCHIVE)

    assert one == two == {"b/x.docx": "a/x.docx"}


# ---------------------------------------------------------------- superseded versions

HANDBOOK = "Usa/Handbook (US) 2026.docx"
OLD_DOCX, OLD_PDF = "Usa/Archive/Handbook 2025.docx", "Usa/Archive/Handbook 2025.pdf"


def test_archived_versions_are_superseded_by_their_most_similar_current_version():
    pairs = [(OLD_DOCX, OLD_PDF, 0.94), (OLD_DOCX, HANDBOOK, 0.95), (OLD_PDF, HANDBOOK, 0.85),
             (OLD_DOCX, "Usa/Commuter.docx", 0.81)]
    sources = [HANDBOOK, OLD_DOCX, OLD_PDF, "Usa/Commuter.docx"]

    assert superseded(sources, pairs, ARCHIVE, {}) == {OLD_DOCX: HANDBOOK, OLD_PDF: HANDBOOK}


def test_an_archived_document_without_a_current_version_is_still_superseded():
    assert superseded(["Archive/old memo.docx", "vacation.docx"], [], ARCHIVE, {}) == {"Archive/old memo.docx": None}


def test_of_two_current_versions_the_one_with_the_older_effective_date_is_superseded():
    pairs = [("policy 1.1.25.pdf", "policy 1.1.26.pdf", 0.9)]
    effective = {"policy 1.1.25.pdf": "2025-01-01", "policy 1.1.26.pdf": "2026-01-01"}

    assert superseded(effective, pairs, ARCHIVE, effective) == {"policy 1.1.25.pdf": "policy 1.1.26.pdf"}


@pytest.mark.parametrize("effective", [
    {},                                                         # no dates: cannot tell which one is in force
    {"a.docx": "2026-01-01"},                                   # one date only
    {"a.docx": "2026-01-01", "b.docx": "2026-01-01"},           # the same date
])
def test_current_near_duplicates_that_cannot_be_ordered_are_both_kept(effective):
    assert superseded(["a.docx", "b.docx"], [("a.docx", "b.docx", 0.9)], ARCHIVE, effective) == {}


# ---------------------------------------------------------------- the audience: country and access come from the path

def test_copies_for_different_audiences_are_all_kept():
    hashes = {"UA/Forms/x.docx": "h", "Usa/Forms/x.docx": "h", "UA/Forms/copy/x.docx": "h"}
    audience = {"UA/Forms/x.docx": ("Ukraine", ("all",)), "Usa/Forms/x.docx": ("USA", ("all",)),
                "UA/Forms/copy/x.docx": ("Ukraine", ("all",))}

    assert exact_duplicates(hashes, ARCHIVE, audience) == {"UA/Forms/copy/x.docx": "UA/Forms/x.docx"}


def test_a_copy_readable_by_more_groups_is_not_dropped_for_a_narrower_one():
    hashes = {"hr/x.docx": "h", "all/staff/x.docx": "h"}
    audience = {"hr/x.docx": (None, ("hr",)), "all/staff/x.docx": (None, ("all", "hr"))}

    assert exact_duplicates(hashes, ARCHIVE, audience) == {}


def test_a_newer_version_for_another_audience_does_not_supersede():
    us, cr = "Usa/Handbook 2026.docx", "costa Rica/Handbook 2025.docx"
    effective = {us: "2026-01-01", cr: "2025-03-01"}
    audience = {us: ("USA", ("all",)), cr: ("Costa Rica", ("all",))}

    assert superseded([us, cr], [(us, cr, 0.9)], ARCHIVE, effective, audience) == {}


def test_an_archived_document_is_outdated_whatever_the_audience_of_its_successor():
    old, current = "Usa/Archive/Handbook 2025.docx", "Usa/Handbook 2026.docx"     # the archive is hr-only
    audience = {old: ("USA", ("hr",)), current: ("USA", ("all_employees",))}

    assert superseded([old, current], [(old, current, 0.95)], ARCHIVE, {}, audience) == {old: current}
