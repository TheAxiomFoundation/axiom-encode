from unittest.mock import patch

import pytest

from axiom_encode.harness import source_completeness as sc
from tests.test_nz_example_obligations import NZ, _analyze

RESERVATION = (
    "This section is subject to clause 7 (Whānau permit review) of Schedule 4."
)


def _pair_issues(result):
    return [
        issue
        for issue in result.issues
        if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


@pytest.mark.parametrize(
    "reference",
    [
        "clause 7 (Whānau permit review) of Schedule 4",
        "clause 7 (Ngāi Tahu permits) of Part 2 of Schedule 4",
        "clause 7 of Schedule 4 and clause 9 of Schedule 5",
        "clause 7 of Schedule 4, clause 9 of Schedule 5, or clause 2 of Schedule 6",
        "subsection 2 (Whānau permits) of section 18",
    ],
)
def test_external_nz_reservation_needs_no_paired_case(reference):
    source = f"This section is subject to {reference}."
    assert _pair_issues(_analyze(source, principal=True)) == []


def test_reservation_accepts_simple_main_proposition_prefix():
    source = "The section applies subject to clause 7 of Schedule 4."
    assert sc._nz_external_reference_reservation(source, corpus_citation_path=NZ)


def test_reservation_rejects_condition_bearing_prefix():
    source = "A resident applicant is eligible subject to clause 7 of Schedule 4."
    assert not sc._nz_external_reference_reservation(source, corpus_citation_path=NZ)


@pytest.mark.parametrize(
    "reference",
    [
        "clause 7 of Schedule 4 for a claimant who holds a permit",
        "clause 7 of Schedule 4 (for a claimant who holds a permit)",
        "clause 7 of Schedule 4 if the claimant holds a permit",
        "clause 7 (Whānau permit review)",
        "clause 7 of Schedule 4 and clause 9",
        "clause 7 of Part 2 of paragraph 4",
        "clause 7 (if the claimant holds a permit) of Schedule 4",
        "clause 7 (Permit review if the claimant holds a permit) of Schedule 4",
        "clause 7 (Permit review) (Renewals) of Schedule 4",
        "clause 7 of Schedule 4 months",
        pytest.param("clauses 7 of Schedule 4", id="plural-single-clause"),
    ],
)
def test_ambiguous_reservation_retains_paired_case(reference):
    source = f"This section is subject to {reference}."
    assert len(_pair_issues(_analyze(source, principal=True))) == 1


def test_non_nz_reservation_retains_paired_case():
    citation = NZ.replace("nz/", "uk/", 1)
    assert len(_pair_issues(_analyze(RESERVATION, citation, principal=True))) == 1


def test_reservation_cannot_cite_the_current_unit():
    clause = "This clause is subject to clause 7 of Schedule 4."
    assert _pair_issues(_analyze(clause, f"{NZ}/schedule/4/clause/7", principal=True))
    appendix = NZ.replace("/section/", "/appendix/4/section/")
    assert _pair_issues(_analyze(RESERVATION, appendix, principal=True))
    section = "This section is subject to subsection 2 (Whānau permits) of section 17."
    assert _pair_issues(_analyze(section, principal=True))
    opaque = NZ.rsplit("/", 1)[0] + "/opaque"
    assert _pair_issues(_analyze(section, opaque, principal=True))


def test_reservation_proof_leaves_unproven_number_line_demanded():
    source = f"37\n{RESERVATION}"
    result = _analyze(source, principal=True)
    assert 37 in result.source_numeric_occurrence_values
    assert _pair_issues(result) == []
    assert _pair_issues(_analyze(f"37 days\n{RESERVATION}", principal=True))


def test_reservation_can_follow_a_positive_ordinal_line():
    assert _pair_issues(_analyze(f"1\n{RESERVATION}", principal=True)) == []
    assert _pair_issues(_analyze(f"0\n{RESERVATION}", principal=True))


def test_reservation_discharge_accepts_a_whole_regulation():
    source = RESERVATION.replace("This section", "This regulation")
    regulation = "nz/regulation/regulation/public/2025/0101/regulation/17"
    appendix = regulation.replace("/regulation/17", "/appendix/4/regulation/17")
    assert _pair_issues(_analyze(source, regulation, principal=True)) == []
    assert _pair_issues(_analyze(source, appendix, principal=True))


def test_discharge_preserves_aggregate_source_key_and_other_condition():
    condition = "The permit is valid if the applicant lives here."
    source = f"{RESERVATION}\n{condition}"
    with patch.object(
        sc, "_nz_external_reference_reservation", return_value=False, create=True
    ):
        (baseline,) = _pair_issues(_analyze(source, principal=True))

    (actual,) = _pair_issues(_analyze(source, principal=True))
    assert actual.subject == baseline.subject
    assert actual.found == "1 condition(s) unpaired"
    assert actual.evidence == condition
    assert condition in actual
    assert RESERVATION not in actual


def test_reservation_preserves_structure_findings():
    source = f"(1) The permit is valid.\n(2) {RESERVATION}"
    actual = _analyze(source, principal=True)
    with patch.object(
        sc, "_nz_external_reference_reservation", return_value=False, create=True
    ):
        baseline = _analyze(source, principal=True)

    assert _pair_issues(baseline)
    assert _pair_issues(actual) == []
    assert any(
        issue.check == "complete-source-unit:structure/branch-unencoded"
        and issue.subject.branch == "2"
        for issue in baseline.issues
    )
    assert [issue for issue in actual.issues if issue not in _pair_issues(actual)] == [
        issue for issue in baseline.issues if issue not in _pair_issues(baseline)
    ]
