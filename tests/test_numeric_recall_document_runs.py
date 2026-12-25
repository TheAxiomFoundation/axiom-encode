"""List numbers that only the neighbouring pages of the document prove."""

from __future__ import annotations

import pytest

from axiom_encode.harness import numeric_recall_document_runs as runs
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import running_header_witness as witness
from tests.test_numeric_recall_reference_numbers import _both_gates

DOCUMENT = "us-zz/manual/agency/handbook"
UNIT = f"{DOCUMENT}/page-5"
BEFORE = (
    "The worker does this. Sources of Income 1. Wages are counted. The gross amount "
    "counts. 2. Tips are counted in the same way."
)
# The label that opens a unit is released without this rule, so each text goes on.
OWN = (
    "The office asks for proof. 3. Support is counted when it is paid. "
    "4. Loans are not counted."
)
AFTER = "5. Gifts are not counted. The worker then decides."


def _demand(own: str = OWN, before=BEFORE, after=AFTER, *, unit: str = UNIT):
    pages = {5: own}
    if before is not None:
        pages[4] = before
    if after is not None:
        pages[6] = after
    return _demand_on(pages, unit)


def _demand_on(pages, unit: str = UNIT):
    own = pages[int(unit.rsplit("-", 1)[1])]
    with witness.document_pages_scope(lambda _path: pages):
        return _both_gates(own.strip(), unit)


def test_the_rule_is_registered():
    assert set(runs.DOCUMENT_RUN_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


def test_the_pages_beside_the_unit_prove_its_labels():
    assert _demand() == []
    # The same page alone proves nothing.
    assert _both_gates(OWN, UNIT) == [3.0, 4.0]
    assert _demand(before=None) == [3.0, 4.0]


def test_the_record_names_the_rule_and_the_label():
    with witness.document_pages_scope(lambda _path: {4: BEFORE, 5: OWN}):
        found = [
            item
            for item in labels.structural_label_discharges(
                OWN, corpus_citation_path=UNIT
            )
            if item.rule == runs.RULE_DOCUMENT_RUN
        ]
    assert [OWN[slice(*item.span)] for item in found] == ["3", "4"]
    assert [OWN[slice(*item.matched)] for item in found] == ["3.", "4."]


@pytest.mark.parametrize(
    ("before", "own", "after"),
    [
        # A nested list with its own 1 stands between two labels.
        (
            "Sources of Income 1. Wages are counted. 2. Tips are counted.",
            "3. Support is counted: 1. Paid to the office. 2. Sent by mail. "
            "3. Given in cash. 4. Loans are not counted.",
            None,
        ),
        # Labels with a bracket, and an item that ends in one.
        (
            "The worker does this: 1) Reads the form. 2) Signs it.",
            "3) Opens the case (see the handbook) 4) Sends a notice.",
            None,
        ),
        # The run ends on the next page, and starts on the unit's page.
        (
            None,
            "The worker does this: 1. Reads the form.",
            "2. Signs it. 3. Opens a case.",
        ),
    ],
)
def test_runs_over_pages(before, own, after):
    assert _demand(own, before, after) == []


def test_a_page_counter_that_counts_on_is_left_out():
    own = "3. Support is counted. 4. Loans are not counted."
    before = "Page | 11 " + BEFORE
    assert not {3.0, 4.0} & set(_demand("Page | 12 " + own, before))
    # The counter does not count on, so the label stands behind a number.
    assert {3.0, 4.0} <= set(_demand("Page | 14 " + own, before))


@pytest.mark.parametrize(
    ("before", "own", "after", "kept"),
    [
        # A page breaks inside a sentence: the number ends it.
        (
            "Sources of Income 1. Wages are counted. 2. Tips count for a group of",
            "3. Support is counted. 4. Loans are not counted.",
            None,
            [4.0],
        ),
        # A gap and a repeat void the list.
        (BEFORE, "Read on. 4. Loans are not counted. 5. Gifts are not.", None, [4, 5]),
        (BEFORE, "Read on. 2. Loans are not counted. 3. Gifts are not.", None, [2, 3]),
        # Two items are no series.
        (
            "Sources of Income 1. Wages are counted.",
            "Read on. 2. Tips are counted.",
            None,
            [2],
        ),
        # The numbers count, or they are the key of a schedule.
        (
            "Monthly Grant 1. Adult gets $10. 2. Adults get $20.",
            "Read on. 3. Adults get $30. 4. Adults get $40.",
            None,
            [3.0, 4.0, 30.0, 40.0],
        ),
        (
            "The household size is: 1. The grant is $10. 2. The grant is $20.",
            "Read on. 3. The grant is $30.",
            None,
            [3.0, 30.0],
        ),
        (
            "Sanctions apply. 1. Disqualify for a month. 2. Disqualify for a season.",
            "Read on. 3. Disqualify for good.",
            None,
            [3.0],
        ),
        (
            "Program Rules 1. First violation ends aid. 2. Second violation ends aid.",
            "Read on. 3. Third violation ends aid.",
            None,
            [3.0],
        ),
        # A number behind a word is no label, also when it fits the list.
        (
            BEFORE,
            "Aid is paid for a household size of 3. Bob asks for it. Loans end.",
            "4. Loans are not counted. 5. Gifts are not counted.",
            [3.0],
        ),
        # A later gap also voids the labels before it.
        (BEFORE, OWN, "6. Gifts are not counted. The worker decides.", [3, 4]),
        # A nested list ends where the outer list goes on.
        (
            BEFORE,
            "Read on. 3. Support is counted: 1. Paid early. 2. Sent by mail. "
            "3. Held back. 4. Left open. 5. Given away. 4. Loans are not counted. "
            "6. Gifts are not counted.",
            None,
            [3, 4, 6],
        ),
        # Label 1 behind a word opens no list.
        (
            "Read on. Ann lives in unit 1. Bob pays. 2. Rent is paid.",
            "Read on. 3. Heat is paid. 4. Water is paid.",
            None,
            [3, 4],
        ),
        # Items without a capital, and an item that opens with a counted word.
        (
            "Sources of Income 1. wages are counted. 2. tips are counted.",
            "Read on. 3. gifts are counted.",
            None,
            [3],
        ),
        (BEFORE, "Read on. 3. Children are counted. 4. Loans are not.", None, [3, 4]),
        # The lead-in names a quantity.
        (
            "The household size is: 1. Rent is paid. 2. Heat is paid.",
            "Read on. 3. Water is paid.",
            None,
            [3],
        ),
        # One text whose values change, and one word in two numbers.
        (
            "Office Rules 1. The grant is $10. 2. The grant is $20.",
            "Read on. 3. The grant is $30.",
            None,
            [3, 30],
        ),
        (
            "Office Rules 1. Rooms are paid. 2. Heat is paid.",
            "Read on. 3. Room is paid.",
            None,
            [3],
        ),
        # Amounts and periods inside an item stay demanded.
        (
            BEFORE,
            "Read on. 3. Support over $50 is counted for 12 months.",
            None,
            [12.0, 50.0],
        ),
    ],
)
def test_numbers_that_stay_demanded(before, own, after, kept):
    assert _demand(own, before, after) == kept


def test_a_missing_page_cuts_the_text():
    pages = {3: BEFORE, 5: OWN}
    assert _demand_on(pages) == [3.0, 4.0]
    assert _demand_on({**pages, 4: ""}) == [3.0, 4.0]
    opens = "Read on. The office rules follow. 1. Rent is paid. 2. Heat is paid."
    rest = "3. Water is paid. 4. Light is paid."
    assert _demand_on({5: opens, 6: rest}) == []
    assert _demand_on({5: opens, 7: rest}) == [1.0, 2.0]


def test_a_failing_provider_and_another_country_prove_nothing():
    def broken(_path):
        raise RuntimeError("no corpus")

    with witness.document_pages_scope(broken):
        assert _both_gates(OWN, UNIT) == [3.0, 4.0]
    with witness.document_pages_scope(lambda _path: {4: BEFORE, 5: OWN}):
        assert (
            labels.structural_label_discharges(
                OWN, corpus_citation_path="nz/manual/agency/handbook/page-5"
            )
            == ()
        )
        assert _both_gates(OWN, f"{DOCUMENT}/block-5") == [3.0, 4.0]
