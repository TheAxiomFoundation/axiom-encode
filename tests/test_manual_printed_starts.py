"""In a manual, the words in front of a printed date can deny a start on it (#2941)."""

from __future__ import annotations

from datetime import date

import pytest

from axiom_encode.harness import start_date_evidence as sde
from tests.test_start_date_basis import (
    MANUAL,
    POLICY,
    REGULATION,
    STATUTE,
    WITHOUT,
    evidence,
    found,
    module,
)


@pytest.fixture(autouse=True)
def _read_as_main(monkeypatch):
    # These tests pin the reading of main. The start forms that a manual, policy or
    # guidance unit needs for a `printed` basis (#2941) are tested, with a guard
    # against any start that this reading refuses, in test_manual_start_forms.py.
    monkeypatch.setattr(sde, "needs_printed_start_form", lambda paths: False)


DAY = date(2024, 7, 1)


def basis(text, day=DAY, **kwargs):
    return sde.start_basis(evidence(), day, source_text=text, **kwargs)


# Shortened from three pages of the SSA manual: SI 00502.108, 01130.455 and 01130.680.
PERSON = (
    "For example, if an alien entered the U.S. on 5/16/80 in one of the categories, "
    "they are a qualified alien, beginning 5/16/80."
)
OLD_RULE = "For benefits payable prior to June 1, 2004, count any portion of grants."
TWO_RULES = (
    "Prior to July 1, 2004, interest earned is countable income. For SSI benefits "
    "payable on or after July 1, 2004, interest earned is excluded."
)


@pytest.mark.parametrize(
    ("text", "start"),
    [(PERSON, "1980-05-16"), (OLD_RULE, "2004-06-01"), (TWO_RULES, "2004-07-01")],
)
def test_the_three_pages_of_the_issue(text, start):
    day = date.fromisoformat(start)
    assert sde.text_prints_date(text, day)
    assert found(module(start), evidence(), text=text) == [(WITHOUT, start)]
    # The metadata still states a start, and so does a text from outside the page.
    stated = sde.MetadataStartDates((("effective_date", day),))
    unit = evidence(stated_metadata=stated)
    assert sde.start_basis(unit, day, source_text=text) == "metadata"
    assert basis("The rule.", day, proof_texts=(text,)) == "printed"
    # Only a manual is read this way; a unit with a manual page is one.
    for path in (STATUTE, REGULATION, POLICY, "us/guidance/usda/fns/cola"):
        for paths, expected in (((path,), "printed"), ((path, MANUAL), None)):
            unit = evidence(unit_citation_paths=paths)
            assert sde.start_basis(unit, day, source_text=text) == expected


@pytest.mark.parametrize(
    ("text", "start"),
    [
        # Page stamps of state manuals: Tennessee (with the ligature of the stored
        # text), Pennsylvania, Alabama and Arizona. The stamps of Missouri and North
        # Carolina do not say what their date is (test_start_date_title_line.py).
        ("E\ufb00ective Date: 12/01/2022 Date of Next Review", "2022-12-01"),
        ("Reissued March 1, 2012, replacing March 13, 2007", "2012-03-01"),
        ("[1] Revised 3-13-12", "2012-03-13"),
        ("Prior Policy\n\nlast revised 04/06/2026", "2026-04-06"),
        # The stamp or the word "effective" beside the old rule (North Carolina).
        (
            "Section 227 Change #1-2026 February 1, 2026\nApplication filed prior to "
            "02/01/2026 and pending as of 2/1/2026",
            "2026-02-01",
        ),
        (
            "Effective February 1, 2026, apply the new criteria. For applications "
            "received before February 1, 2026 but processed on or after February 1, "
            "2026, decide each month alone.",
            "2026-02-01",
        ),
        # A period that begins, beside the time before it (North Carolina).
        (
            "requested during the period of October 1, 2022, through September 30, "
            "2024. Loss requested prior to October 1, 2022 is not eligible.",
            "2022-10-01",
        ),
        # The last day before the start is the only date of such a page.
        ("For months beginning after September 30, 2008, it is $10.", "2008-09-30"),
        ("Beginning January 1, 1997, count none after January 1, 1997.", "1997-01-01"),
        # "Not before" a day is the first day (Illinois, Missouri, Oregon).
        ("Medical coverage may not start prior to January 1, 2014.", "2014-01-01"),
        ("The coverage will not begin prior to July 1, 2021 and", "2021-07-01"),
        ("Eligibility did not exist before July 1, 1988.", "1988-07-01"),
        ("No payment is made\nuntil the July 1, 2024 rate", "2024-07-01"),
        # The words "effective date" behind the day (Ohio).
        (
            "For requests filed before the August 1, 2016 effective date of this rule",
            "2016-08-01",
        ),
        ("Prior to 7/1/2024, the effective date, count it.", "2024-07-01"),
        # "Later than" is an end only with "no" or "not".
        ("The date is equal to or later than 7/1/88.", "1988-07-01"),
        # Known limits: nothing denies the start, whatever the date is for.
        ("Paid July 1, 2024.", "2024-07-01"),
        ("The person entered on July 1, 2024.", "2024-07-01"),
    ],
)
def test_a_date_that_no_word_denies_counts_as_before(text, start):
    assert basis(text, date.fromisoformat(start)) == "printed"


@pytest.mark.parametrize(
    "front",
    [
        "before",
        "before the",
        "prior to",
        "until",
        "through",
        "thru",
        "by",
        "no later than",
        "not later than",
        # The negation belongs to another clause, or to an end that isn't "before".
        "This is not income. Count it before",
        "This is not income; count it prior to",
        "It is not paid through",
        "1/1/2024 to",
        "January 1, 2024, to",
        "no longer effective",
        "not effective on",
        "It does not begin on",
        "It did not go into effect",
        "It will no longer be effective",
        "It may not become operative",
        "It never took effect",
        "This cannot start",
        "It ceases to be in force",
        "The rule did not come into force on",
    ],
)
def test_an_end_or_a_negated_beginning_denies_the_start(front):
    assert basis(f"{front} July 1, 2024") is None
    # Stored text wraps, but a blank line ends the sentence.
    assert basis(f"{front}\nJuly 1, 2024".replace(" ", "\n", 1)) is None
    assert basis(f"{front}\n\nJuly 1, 2024") == "printed"
    # A place in another form keeps the date. "After" and "starting" do not.
    assert basis(f"{front} July 1, 2024. Effective July 1, 2024") == "printed"
    assert basis(f"{front} July 1, 2024; on or after July 1, 2024") is None
    assert basis(f"{front} July 1, 2024; starting July 1, 2024") is None


@pytest.mark.parametrize("since", ["beginning", "starting", "commencing"])
def test_an_event_and_a_status_since_then_deny_the_start(since):
    assert basis(f"Limits {since} July 1, 2024") == "printed"
    assert basis(f"She entered on July 1, 2024, eligible {since} July 1, 2024") is None
    for word in ("on", "with", "from the"):
        text = f"She entered on July 1, 2024, eligible {since} {word} 1 July 2024"
        assert basis(text) is None
    # A capital opens the sentence of a rule.
    rule = f"{since.capitalize()} July 1, 2024, we count it. Paid on July 1, 2024."
    assert basis(rule) == "printed"


@pytest.mark.parametrize(
    ("text", "start"),
    [
        # Shortened from Alaska MC 18-01, SSA SI 00502.100 and Texas MEPD B-2600.
        (
            "Beginning January 1, 2011, we are making several changes. Clarifies "
            "that on January 1, 2011, the amount is indexed.",
            "2011-01-01",
        ),
        (
            "For claims filed on or after 8/22/96, only the following may be "
            "eligible: aliens who were receiving SSI on 8/22/96.",
            "1996-08-22",
        ),
        (
            "On March 1, 2005, Texas implemented the program. It covers services on "
            "or after March 1, 2005.",
            "2005-03-01",
        ),
        # Shortened from the Medicare claims manual, chapter 4, 20.6.16.
        (
            "On January 1, 2018, CMS established the modifier. Specifically, "
            "beginning January 1, 2018, hospitals report it.",
            "2018-01-01",
        ),
    ],
)
def test_an_event_beside_the_start_of_a_rule_denies_nothing(text, start):
    assert basis(text, date.fromisoformat(start)) == "printed"


@pytest.mark.parametrize(
    "word",
    [
        "effective",
        "operative",
        "in effect",
        "takes effect",
        "in force",
        "came into force",
        "begins",
        "began",
        "started",
        "commenced",
    ],
)
def test_a_beginning_on_the_day_is_no_event(word):
    text = f"It {word} on July 1, 2024, and beginning July 1, 2024 it is $10."
    assert basis(text) == "printed"


def test_the_message_names_the_words():
    issues = sde.start_basis_issues(
        module("2004-06-01"),
        OLD_RULE,
        corpus_citation_path=MANUAL,
        evidence=evidence(),
    )
    [issue] = map(str, issues)
    assert "with words that deny a start, such as `prior to`" in issue
    assert "in a manual none that only ends something" in issue
