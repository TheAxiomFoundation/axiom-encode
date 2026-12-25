"""A printed date is a start only where the text says so (#2941).

Every text here is made up.
"""

from __future__ import annotations

from datetime import date

import pytest

from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.text_start_forms import FULL_DATE, text_prints_start
from tests.test_start_date_basis import WITHOUT, evidence, found, module

DAY = date(2024, 7, 1)
PRINTS = [
    "2024-07-01",
    "7/1/2024",
    "07-01-24",
    "July 1, 2024",
    "Jul. 1st, 2024",
    "1 July 2024",
    "1st day of July, 2024",
    "1 Jul 24",
]


def basis(text, day=DAY, **kwargs):
    return sde.start_basis(evidence(), day, source_text=text, **kwargs)


@pytest.mark.parametrize("printed", PRINTS)
def test_every_form_of_a_date_is_judged(printed):
    assert sde.text_prints_date(printed, DAY)
    assert FULL_DATE.fullmatch(printed)
    assert basis(f"The limit holds effective {printed}.") == "printed"
    assert basis(f"The person entered on {printed}.") is None


@pytest.mark.parametrize(
    "text",
    [
        "Effective July 1, 2024, the limit is $10.",
        "The change is effective on July 1, 2024.",
        "Effective Date: 07/01/2024",
        "Effective Date\n\n07/01/2024",
        "(eff. 7-1-24)",
        "The rule takes effect on July 1, 2024.",
        "in effect July 1, 2024",
        "for months beginning July 1, 2024",
        "The rate starts on July 1, 2024.",
        "commencing the 1st day of July, 2024",
        "payable on or after July 1, 2024",
        "payable on and after July 1, 2024",
        "from and after July 1, 2024",
        "ISSUE DATE 07/01/2024",
        "Revision Date: 07/01/2024",
        "Page 12. Revised 07/01/2024",
        "Rev. 7/1/2024",
        "Issued: July 1, 2024",
        "July 1, 2024 through June 30, 2025",
        "7/1/2024 - 6/30/2025",
        "From July 1, 2024, to June 30, 2025",
        "months of July 1, 2024 and after",
        "July 1, 2024, or later",
        "from July 1, 2024 onward",
        "Effective July 1, 2024. The limit begins on July 1, 2024.",
    ],
)
def test_a_text_that_says_start(text):
    assert basis(text) == "printed"


@pytest.mark.parametrize(
    "text",
    [
        # An example person, whose status also "begins" on the day.
        "A person entered on July 1, 2024 and is qualified, beginning July 1, 2024.",
        # The end of a rule, alone and beside the next rule.
        "For months prior to July 1, 2024, count the grant.",
        "Prior to July 1, 2024, count it. On or after July 1, 2024, do not.",
        "through July 1, 2024",
        "January 1, 2024 through July 1, 2024",
        "The rule is no longer effective July 1, 2024.",
        "The rule is not effective July 1, 2024.",
        # Another event.
        "Approved July 1, 2024.",
        "The Treasury acted on July 1, 2024.",
        "as revised July 1, 2024",
        "July 1, 2024",
        "July 1, 2024 to the end of the month",
        "The effective month is not July 1, 2024.",
    ],
)
def test_a_text_that_does_not(text):
    assert sde.text_prints_date(text, DAY)
    assert basis(text) is None
    [(check, start)] = found(module("2024-07-01"), evidence(), text=text)
    assert (check, start) == (WITHOUT, "2024-07-01")


def test_a_stamp_behind_the_window_does_not_open_a_clause():
    assert basis("x" * 60 + " revised July 1, 2024") is None
    text = "word" + " " * 46 + "revised July 1, 2024"
    assert basis("a" * 40 + "b revised" + " " * 38 + " July 1, 2024") is None
    assert basis(text) is None


def test_a_month_with_a_year_keeps_its_own_form():
    assert basis("Effective July 2024") == "printed"
    assert basis("in July 2024") is None


def test_a_date_that_the_form_reader_misses_is_no_start():
    def always(_text, _value):
        return True

    assert text_prints_start("no date", date(2024, 7, 2), always) is False


def test_another_basis_still_holds():
    text = "The Treasury acted on July 1, 2024."
    stated = sde.MetadataStartDates((("effective_date", DAY),))
    unit = evidence(stated_metadata=stated)
    assert sde.start_basis(unit, DAY, source_text=text) == "metadata"
    # An excerpt from outside the unit text keeps the earlier rule.
    assert basis("The rule.", proof_texts=(text,)) == "printed"


def test_the_message_says_what_is_missing():
    text = "The Treasury acted on July 1, 2024."
    unit = evidence()
    [issue] = sde.start_basis_issues(
        module("2024-07-01"),
        text,
        corpus_citation_path="us-zz/manual/agency/snap/block-3",
        evidence=unit,
    )
    assert "not printed in the unit text as a day on which something begins" in issue
    assert "a date that the unit text prints only as a start" in issue
