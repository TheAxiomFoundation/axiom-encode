"""The last day of something is no start (7 U.S.C. 2015(o)(7)(D))."""

from __future__ import annotations

from datetime import date

import pytest

from axiom_encode.harness import start_date_evidence as sde
from tests.test_start_date_basis import WITHOUT, _candidate, _row, found, module

UNIT = "us/statute/7/2015/o/7"
EXEMPTION = (
    "(D) Duration of exemption (i) In general An exemption granted under subparagraph "
    "(B) shall expire not later than December 31, 2028 , and may not be renewed "
    "beyond that date."
)


def refused(tmp_path, text, start, unit=UNIT):
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(unit, body=text)], unit
    )
    return [i[0] for i in found(module(start, cite=unit), ev, citation=unit, text=body)]


def test_the_end_of_the_exemption_is_no_start(tmp_path):
    assert refused(tmp_path, EXEMPTION, "2028-12-31") == [WITHOUT]


LAST = [
    (
        "shall remain available through September 30, 2009 , and any amounts",
        "2009-09-30",
    ),
    ("for the period January 1, 2024 through\nJune 15, 2024, the rate", "2024-06-15"),
    ("current thru and including May 31, 2020.", "2020-05-31"),
    ("This authority expires September 30, 2026.", "2026-09-30"),
    ("The waiver terminates on June 30, 2027.", "2027-06-30"),
    ("The section ceases to be effective on February 29, 2028.", "2028-02-29"),
    ("The pilot ends no later than 12/31/2027.", "2027-12-31"),
    ("It ends December 31, 2027. Until then, through December 31, 2027,", "2027-12-31"),
]
START = [
    # The first day of the next rule.
    ("For years beginning before January 1, 2026, 3 percent.", "2026-01-01"),
    ("This section expires July 1, 2025.", "2025-07-01"),
    ("The exemption expires on February 28, 2028.", "2028-02-28"),
    # A year that ends on a day, and what holds from then on.
    ("For tax years ending December 31, 1995 and thereafter, $5.", "1995-12-31"),
    ("For taxable years ending on or after December 31, 2021, $5.", "2021-12-31"),
    ("For tax years that end December 31, 1995 and thereafter, $5.", "1995-12-31"),
    ("for each year that ends on 12/31/1995 or later, $5.", "1995-12-31"),
    ("Years that end December 31, 1995 and all later tax years: $5.", "1995-12-31"),
    # A deadline, a start and a denied end.
    ("The Secretary shall, not later than September 30, 2006, act.", "2006-09-30"),
    ("beginning no later than October 31, 2015, a family", "2015-10-31"),
    ("This rule is effective December 31, 2028.", "2028-12-31"),
    ("The grant does not expire December 31, 2028.", "2028-12-31"),
    # One other place keeps the date.
    ("The old rule ends June 30, 2027. The new one: June 30, 2027.", "2027-06-30"),
]


@pytest.mark.parametrize(
    ("text", "start", "last"),
    [(*case, True) for case in LAST] + [(*case, False) for case in START],
)
def test_the_words_in_front_of_the_day(text, start, last):
    day = date.fromisoformat(start)
    assert sde.text_prints_date(text, day)
    assert sde._prints_last_days_only(text, day) is last
    assert sde._prints_start(text, day, prefixes=(), manual=False) is not last


def test_a_day_that_the_text_does_not_print_is_no_last_day():
    assert not sde._prints_last_days_only(EXEMPTION, date(2027, 12, 31))


def test_a_quote_of_a_last_day_proves_no_start(tmp_path):
    _release, _attestation, body, ev = _candidate(
        tmp_path, [_row(UNIT, body="The amount is $5.")], UNIT
    )
    for quote, basis in (
        ("The amount applies through September 30, 2009.", None),
        ("The amount applies from September 30, 2009.", "printed"),
    ):
        assert (
            sde.start_basis(
                ev, date(2009, 9, 30), source_text=body, proof_texts=[quote]
            )
            == basis
        )
