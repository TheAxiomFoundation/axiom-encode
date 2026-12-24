"""A printed date of a statute or regulation is a start only in a start form."""

from __future__ import annotations

from datetime import date

import pytest

from axiom_encode.harness.printed_date_role import needs_start_words
from axiom_encode.harness.start_date_evidence import (
    START_BASIS_PRINTED,
    available_start_bases_text,
    module_start_bases,
    text_prints_date,
)
from tests.test_start_date_basis import (
    SNAPSHOT_CHECK,
    WITHOUT,
    _candidate,
    _row,
    found,
    module,
)

STATUTE = "us/statute/8/1612/a/2/F"


def refused(tmp_path, start, text, *, unit=STATUTE):
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(unit, body=text)], unit
    )
    assert text_prints_date(body, date.fromisoformat(start))
    issues = found(module(start, cite=unit), ev, citation=unit, text=body)
    assert issues in ([], [(WITHOUT, start)])
    return bool(issues)


# Dates of the pinned release and of axiom-corpus#1189 that start nothing.
@pytest.mark.parametrize(
    ("start", "text"),
    [
        (
            "1996-08-22",
            "An alien who was lawfully residing in the United States on August 22, "
            "1996, and is blind or disabled is eligible.",
        ),
        ("1996-08-22", "It applies to convictions after August 22, 1996."),
        ("1996-08-22", "An alien who entered on or after August 22, 1996, waits."),
        (
            "2024-01-01",
            "(i) in the case of a vehicle placed in service after the date of the "
            "guidance and before January 1, 2024, 50 percent",
        ),
        (
            "2006-09-30",
            "If the Secretaries have not, by September 30, 2006, established "
            "standards, the code applies.",
        ),
        ("2005-01-01", "(a) Until January 1, 2005, each corporation gets a credit."),
        ("2026-06-30", "(b) This subsection is repealed, effective June 30, 2026."),
        ("2026-03-01", "The rate is no longer effective March 1, 2026."),
        (
            "1997-10-01",
            "coverage provided for periods beginning before October 1, 1997",
        ),
        (
            "1987-12-31",
            "For tax years ending on or after December 31, 1987, 5 percent.",
        ),
        ("1996-07-01", "The State plan in effect on July 1, 1996, applies."),
        ("2010-04-01", "The household is exempt. 13 DE Reg. 1335 (04/01/10)"),
        ("2025-10-01", "beginning no later than October 1, 2025, the family pays."),
        # A list item, or a clause inside a sentence, is no start of a sentence.
        ("2001-01-01", "who were born— (i) on or after January 1, 2001, or"),
        (
            "2008-08-05",
            "Subject to section 3, any organization that, as of August 5, 2008, "
            "owes taxes pays them.",
        ),
        (
            "1996-08-22",
            "Except for an alien who entered the United States, on or after August "
            "22, 1996, no alien is eligible.",
        ),
        ("1996-08-22", "The alien was absent for 90 days on or after August 22, 1996."),
        ("1996-08-22", "It counts for 3 months on or after August 22, 1996."),
        # An end after the date, or in the sentence before it.
        ("2027-01-01", "Effective January 1, 2027, this section is repealed."),
        ("2027-01-01", "Beginning January 1, 2027, the paragraph no longer applies."),
        ("2026-06-30", "(b) Repealed. Effective June 30, 2026."),
        ("2018-07-01", "(b) Repealed by P 100-5. Effective July 1, 2018."),
        ("2025-01-01", "Repeal: effective January 1, 2025."),
        ("2027-01-01", "On and after January 1, 2027, a credit shall not be allowed."),
        (
            "2006-01-01",
            "No credit is given for years beginning on or after January 1, 2006.",
        ),
        ("1996-08-22", "An alien who applies on or after August 22, 1996, waits."),
        ("2001-01-01", "(i) on or after January 1, 2001, a child of the member; or"),
        ("2020-01-01", "The credit is no longer allowed, effective January 1, 2020."),
        ("2020-01-01", "The rule is discontinued, effective January 1, 2020."),
        # A period of service, an amount that a person has, an example.
        ("1964-08-05", "served during the period August 5, 1964, through May 7, 1975"),
        ("1989-01-01", "The resources amounted to $2,000 on January 1, 1989."),
        ("2020-01-01", "Example 1. A has a year beginning January 1, 2020."),
        ("2009-01-01", "beginning before January 1, 2009, the rate is 5 percent."),
        # An event of a person's past, an event in an exclusion, a bare "after".
        ("2001-01-01", "a person who made a claim issued on or after January 1, 2001"),
        (
            "2001-01-01",
            "an alien whose application was filed on or after January 1, 2001",
        ),
        (
            "2024-01-01",
            "The term shall not include (A) any vehicle placed in service after "
            "December 31, 2023, or (B) a used vehicle sold before January 1, 2024.",
        ),
        ("2001-01-01", "Sales made after January 1, 2001, are exempt."),
        (
            "2001-01-01",
            "No credit is given for sales made on or after January 1, 2001.",
        ),
        ("2001-01-01", "a facility occupied on or after January 1, 2001"),
        # Forms that also select old bonds or one filing day: right starts are lost.
        (
            "2020-01-01",
            "(A) For sales made on or after January 1, 2020, but before "
            "January 1, 2026, the amount is 4 percent.",
        ),
        (
            "2004-01-01",
            "(4) For refunds issued on or after January 1, 2004, 3 percent.",
        ),
        (
            "2022-08-16",
            "rebates for energy retrofits begun on or after August 16, 2022",
        ),
        (
            "2021-12-01",
            "The amount is $5.25. (iv) On December 1, 2021, the support "
            "amount will be zero.",
        ),
        (
            "2011-06-30",
            "(4) Notwithstanding subsection (1) of this section, on June 30, "
            "2011, the treasurer shall deduct $200.",
        ),
        (
            "1980-05-01",
            "obligations of the State which are issued on or after May 1, 1980",
        ),
        (
            "2025-08-25",
            "(I) On August 25, 2025, if filing an abstract, the assessor shall "
            "also file a report.",
        ),
        ("1994-03-25", "(iii) On March 25, 1994, the State agency requires reports."),
        ("2021-12-01", "the amount that he owed on December 1, 2021, will be paid."),
        ("2021-12-01", "On December 1, 2021, the credit will expire."),
        ("2021-12-01", "On December 1, 2021, this section shall not apply."),
        (
            "1988-09-19",
            "within 180 days after September 19, 1988, and annually thereafter",
        ),
        (
            "2014-01-01",
            "Beginning January 1, 2014, this section does not apply to any sale.",
        ),
    ],
)
def test_a_date_that_starts_nothing_is_no_basis(tmp_path, start, text):
    assert refused(tmp_path, start, text)


@pytest.mark.parametrize(
    ("start", "text"),
    [
        ("2025-10-01", "Effective October 1, 2025, the deduction is $50."),
        ("2025-10-01", "The standard is as follows: HCUA effective date: 10/1/2025"),
        ("2022-07-01", "(d) This section shall become operative on July 1, 2022."),
        ("2008-08-29", "The credit is $5. (Source: P.A. 95-948, eff. 8-29-08.)"),
        ("2028-01-01", "(ii) Beginning on January 1, 2028, the agency checks."),
        ("2013-01-01", "For taxable years that begin on or after January 1, 2013, 5%."),
        (
            "2009-01-01",
            "For tax years commencing on or after January 1, 2003, but before "
            "January 1, 2006, and on or after January 1, 2009, 50 percent of the "
            "value; and for tax years commencing January 1, 2009, 5 percent.",
        ),
        (
            "2011-01-01",
            "(1) Except as provided in section 39-26-711.5, on and after January "
            "1, 2011, a tax is due.",
        ),
        ("2025-10-01", "The rule holds. As of October 1, 2025, the amount is $42."),
        (
            "1985-01-01",
            "shall be $2,250 prior to January 1, 1985, and shall be increased to "
            "$2,400 on January 1, 1985",
        ),
        ("2020-12-01", "(iii) From December 1, 2020 until November 30, 2021, $5.25."),
        ("2025-10-01", "This section applies on and after October 1, 2025."),
        ("2025-10-01", "Order No. 12 effective October 1, 2025. The rate is $5."),
        (
            "2014-07-01",
            "(1) Notwithstanding section 39-26-711.5, on and after July 1, 2014, "
            "sales are exempt.",
        ),
        (
            "2012-01-01",
            "(b) After 2008 and before January 1, 2012, 20%. (c) For tax years that "
            "begin after December 31, 2011, 6%.",
        ),
        (
            "2023-01-01",
            "(I) All sales of diapers purchased on and after January 1, 2023.",
        ),
        (
            "2025-01-01",
            "(b) For returns that must be filed on or after January 1, 2025, "
            "the director may set a period.",
        ),
        (
            "2018-01-01",
            "winnings (pursuant to lotteries occurring on or after January 1, 2018)",
        ),
        (
            "1989-07-01",
            "eligibility for medical assistance on or after\u2014 (I) July 1, "
            "1989, is 75 percent",
        ),
        (
            "2025-10-01",
            "and (C) on October 1, 2025, and on each October 1 thereafter, "
            "adjust the cost",
        ),
        (
            "2014-01-01",
            "(3) Beginning January 1, 2014, subsection (1) of this section "
            "does not apply to the district.",
        ),
        (
            "2017-07-01",
            "(I) If, as of the end of the state fiscal year commencing on "
            "July 1, 2017, the reserve is less than $5, it is raised.",
        ),
    ],
)
def test_a_start_form_is_a_basis(tmp_path, start, text):
    assert not refused(tmp_path, start, text)


def test_a_cut_text_is_no_start_of_a_paragraph(tmp_path):
    lead = "Notwithstanding ".ljust(400 - len(", on and after "), "a")
    lead += ", on and after "
    assert len(lead) == 400
    rule = f"{lead}January 1, 2011, a tax is due."
    assert not refused(tmp_path / "whole", "2011-01-01", rule)
    assert refused(tmp_path / "cut", "2011-01-01", f"the agency, {rule}")


def test_the_day_before_needs_the_printed_day_and_no_end(tmp_path):
    text = "For tax years that begin after December 31, 2011, 6 percent."
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(STATUTE, body=text)], STATUTE
    )
    issues = found(module("2012-01-01", cite=STATUTE), ev, citation=STATUTE, text=body)
    assert issues == [(WITHOUT, "2012-01-01")]
    ended = (
        "The credit before January 1, 2012, is repealed for years that begin after "
        "December 31, 2011."
    )
    assert refused(tmp_path / "ended", "2012-01-01", ended)


def test_the_prompt_names_the_start_words_only_where_they_count():
    from axiom_encode.harness.eval_prompt_surface import render_start_basis_guidance
    from axiom_encode.harness.printed_date_role import START_WORDS_TEXT

    dates = {"source_as_of": date(2026, 7, 17), "evidence_floor": date(2026, 8, 1)}
    text = render_start_basis_guidance(**dates, printed_start_words=START_WORDS_TEXT)
    assert f"a printed date is a start {START_WORDS_TEXT}" in text
    assert "residing on" not in render_start_basis_guidance(**dates)


def test_the_capture_day_stays_barred(tmp_path):
    """The other dates of the text still say that the unit is not silent."""

    text = "An alien who resided here on August 22, 1996, is eligible."
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(STATUTE, body=text)], STATUTE
    )
    issues = found(module("2026-08-01", cite=STATUTE), ev, citation=STATUTE, text=body)
    assert issues == [(SNAPSHOT_CHECK, "2026-08-01")]


def test_manuals_and_the_tariff_schedule_keep_the_old_rule(tmp_path):
    text = "An alien who resided here on August 22, 1996, is eligible."
    manual = "us-xx/manual/agency/snap/1/block-1"
    assert not refused(tmp_path / "m", "1996-08-22", text, unit=manual)
    tariff = "us/statute/hts/9903.02.22"
    assert not refused(tmp_path / "t", "1996-08-22", text, unit=tariff)
    assert needs_start_words(["us-co/regulation/10-ccr-2506-1/4.407.31"])
    assert not needs_start_words([])


def test_a_proof_text_from_outside_the_unit_needs_the_form_too(tmp_path):
    _release, _attestation, body, ev = _candidate(tmp_path, [_row(STATUTE)], STATUTE)

    def basis(quote):
        payload = module("1997-10-01", excerpt=quote, cite=STATUTE)
        return module_start_bases(payload, body, evidence=ev)[0].basis

    assert basis("Amendment effective October 1, 1997, see section 5.") == (
        START_BASIS_PRINTED
    )
    assert basis("An alien who resided here on October 1, 1997, stays.") is None


def test_the_refusal_says_which_printed_dates_count(tmp_path):
    _release, _attestation, body, ev = _candidate(tmp_path, [_row(STATUTE)], STATUTE)
    assert '"residing on"' in available_start_bases_text(ev, body)
    manual = "us-xx/manual/agency/snap/1/block-1"
    _release, _attestation, body, ev = _candidate(
        tmp_path / "m", [_row(manual)], manual
    )
    assert '"residing on"' not in available_start_bases_text(ev, body)


def two_versions(tmp_path, text, *starts):
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(STATUTE, body=text)], STATUTE
    )
    payload = module(starts[0], cite=STATUTE)
    payload["rules"][0]["versions"] = [
        {"effective_from": start, "formula": "0.10"} for start in starts
    ]
    issues = found(payload, ev, citation=STATUTE, text=body)
    assert {check for check, _start in issues} <= {WITHOUT}
    return [start for _check, start in issues]


ENDED = (
    "For tax years beginning on or after January 1, 2018, but before January 1, "
    "2026, a credit of 10 percent is allowed."
)


def test_the_end_of_a_version_starts_the_next_one_only(tmp_path):
    assert two_versions(tmp_path / "a", ENDED, "2018-01-01", "2026-01-01") == []
    assert two_versions(tmp_path / "b", ENDED, "2026-01-01") == ["2026-01-01"]
    # Another rule's earlier version, or a placeholder, is no earlier version.
    _release, _attestation, body, ev = _candidate(
        tmp_path / "c", [_row(STATUTE, body=ENDED)], STATUTE
    )
    rules = module("2018-01-01", "2026-01-01", cite=STATUTE)
    assert found(rules, ev, citation=STATUTE, text=body) == [(WITHOUT, "2026-01-01")]
    scaffold = two_versions(tmp_path / "d", ENDED, "0001-01-01", "2026-01-01")
    assert "2026-01-01" in scaffold


@pytest.mark.parametrize(
    "end",
    [
        "The agency must report by January 1, 2026.",
        "It waits for an alien who entered before January 1, 2026.",
        "The State plan in effect on January 1, 2026, applies.",
        "It applies to convictions after January 1, 2026.",
    ],
)
def test_a_later_version_still_needs_the_end_of_the_earlier_one(tmp_path, end):
    text = f"Effective January 1, 2018, the rate is 10 percent. {end}"
    assert two_versions(tmp_path, text, "2018-01-01", "2026-01-01") == ["2026-01-01"]
