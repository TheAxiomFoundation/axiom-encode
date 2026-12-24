"""The capture day of a statute or regulation that prints only past, neutral dates."""

from __future__ import annotations

import pytest

from axiom_encode.harness.start_date_evidence import available_start_bases_text
from tests.test_start_date_basis import (
    SNAPSHOT_CHECK,
    _candidate,
    _row,
    found,
    module,
)

STATUTE = "us/statute/8/1612/a/2/F"
FLOOR = "2026-08-01"


def refused(tmp_path, text, *, unit=STATUTE, metadata=None):
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(unit, body=text, metadata=metadata)], unit
    )
    issues = found(module(FLOOR, cite=unit), ev, citation=unit, text=body)
    assert issues in ([], [(SNAPSHOT_CHECK, FLOOR)])
    return bool(issues)


@pytest.mark.parametrize(
    "text",
    [
        "An alien who was lawfully residing in the United States on August 22, 1996, "
        "and is blind or disabled is eligible.",
        "It applies to convictions after August 22, 1996.",
        "The State plan in effect on July 16, 1996, sets the standard.",
        "A person who was born on or after August 22, 1996, or who served on May 7, "
        "1975, is exempt.",
    ],
)
def test_past_dates_that_start_and_end_nothing_leave_the_capture_day(tmp_path, text):
    assert not refused(tmp_path, text)


@pytest.mark.parametrize(
    "text",
    [
        # An end or a deadline.
        "The credit is allowed until January 1, 2005.",
        "If the Secretaries have not, by September 30, 2006, set standards, it holds.",
        "The amount is available through September 30, 2009.",
        "In the case of a vehicle placed in service before January 1, 2024, 50 percent.",
        "The State applies no later than March 1, 1999.",
        "Not later than 180 days after September 19, 1988, the Secretary reports.",
        "The waiver expires on August 22, 1996.",
        "The waiver of August 22, 1996, sunsets after ten years.",
        "The credit ended on August 22, 1996.",
        "Repealed. The rule of August 22, 1996, applies to old cases.",
        # A later day, with or without a start word.
        "The rate is $5. On October 1, 2027, the rate is $6.",
        "The rate is $5 for a person who applied on July 18, 2026.",
        # A printed start: that day is the start.
        "Effective August 22, 1996, the rate is $5.",
        "This section applies to taxable years beginning after December 31, 2010.",
        # A date that is not read in full.
        "The rate of 1996 applies.",
        "The rate of August 1996 applies.",
        "The rate of 8/22/1996 applies.",
        "An alien who resided here on August 22, 1996, gets the rate of 2027.",
        "An alien who resided here on August 22, 1996, applies each October 1.",
        "An alien who resided here on February 30, 1996, is eligible.",
    ],
)
def test_every_other_date_still_bars_the_capture_day(tmp_path, text):
    assert refused(tmp_path, text)


NEUTRAL = "An alien who resided here on August 22, 1996, is eligible."


def test_manuals_and_the_tariff_schedule_are_out(tmp_path):
    assert refused(tmp_path / "m", NEUTRAL, unit="us-xx/manual/agency/snap/1/block-1")
    assert refused(tmp_path / "t", NEUTRAL, unit="us/statute/hts/9903.02.22")
    assert not refused(tmp_path / "r", NEUTRAL, unit="us/regulation/42/435/4/a")


def test_the_other_barriers_stay(tmp_path):
    assert refused(
        tmp_path / "field", NEUTRAL, metadata={"effective_date": "1997-08-05"}
    )
    assert refused(tmp_path / "note", NEUTRAL, metadata={"x": "from May 1, 2020"})


def test_the_offer_says_what_the_dates_do_not_do(tmp_path):
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(STATUTE, body=NEUTRAL)], STATUTE
    )
    text = available_start_bases_text(ev, body)
    assert "no date that starts, ends or changes this text" in text
