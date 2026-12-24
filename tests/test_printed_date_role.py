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
        ("2023-07-01", "The quarters from July 1, 2023, through June 30, 2024, count."),
        (
            "2012-01-01",
            "(b) After 2008 and before January 1, 2012, 20%. (c) For tax years that "
            "begin after December 31, 2011, 6%.",
        ),
    ],
)
def test_a_start_form_is_a_basis(tmp_path, start, text):
    assert not refused(tmp_path, start, text)


def test_a_cut_text_is_no_start_of_a_paragraph(tmp_path):
    long = "for a household that applies in the State and pays rent " * 7
    text = f"The rule holds {long}"
    assert len(text) == 407
    text = f"{'x' * 7}{text[7:]} on and after January 1, 2011, a tax is due."
    assert refused(tmp_path, "2011-01-01", text)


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
