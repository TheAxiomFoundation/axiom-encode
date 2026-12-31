"""The old amount of a printed increase leaves numeric recall; the new one stays.

All source text is synthetic. Every look-alike keeps both amounts demanded.
"""

from __future__ import annotations

import functools
import time

import pytest

from axiom_encode.harness import numeric_recall_old_amounts as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.test_numeric_recall_structural_labels import _typed, _view

UNIT = "us-zz/guidance/agency/letter-1/block-1"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _demanded(source: str, citation: str = UNIT) -> list[float]:
    """The demand of the legacy profile; both gates agree in each profile."""

    for profile in ("legacy", "en-US"):
        assert _typed(source, citation, profile) == set(
            _view(source, citation, profile)
        )
    return sorted(
        float(item.value)
        for item in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=citation, extract_numeric_occurrences=INVENTORY
        )
    )


def test_the_rule_is_registered():
    assert set(forms.OLD_AMOUNT_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


S = "The SUA amount increased from $63 to $86."
HAS_COSTS = (
    "A household that has heating and cooling costs separate from their rent or "
    "mortgage is eligible for the SUA."
)
TWO_UTILITIES = (
    "A household that does not qualify for the SUA but incurs expenses for at least two "
    "separate utilities other than heating and cooling, is eligible for the LUA."
)
TELEPHONE = (
    "A household that is not eligible for the SUA or LUA, but incurs a telephone "
    "expense, or an expense for an equivalent form of communication, is eligible for "
    "the TUA."
)
WITHOUT = "for households without an elderly or disabled member"


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (S, [86]),
        (f"\n {S} \n", [86]),
        (
            f"The SUA amount increased from $563 to $586 (Attachment I). {HAS_COSTS}",
            [586],
        ),
        (f"{HAS_COSTS}\n\nThe SUA amount increased from $563 to $586.", [586]),
        ("The LUA amount increased from $563 to $586 (ATTACHMENT IV).", [586]),
        (f"The LUA amount increased from $563 to $586. {TWO_UTILITIES}", [586]),
        (f"The TUA amount will increase from $19 to $21. {TELEPHONE}", [21]),
        ("The minimum benefit allotment amount increased from $13 to $15.", [15]),
        (
            "The maximum shelter deduction will increase from $1,512.50 to $1,644.",
            [1644],
        ),
        ("The maximum excess shelter deduction increased from $80 to $98.", [98]),
        (f"The maximum shelter deduction {WITHOUT} increased from $80 to $98.", [98]),
        (f"The maximum shelter deduction ({WITHOUT}) increased from $80 to $98.", [98]),
        (
            "The homeless shelter deduction increased from $80.30 to $98.99. (Attachment I)",
            [98.99],
        ),
        ("The homeless shelter allowance increased from $80.30 to $98.99.", [98.99]),
        (
            "The Standard Utility Allowance (SUA) of $66.00 will increase to $70.00.\n\n"
            "The Limited Utility Allowance (LUA) of $16 will increase to $17.00.\n\n"
            "The Telephone Utility Allowance (TUA) will increase from $6 to $7.",
            [7, 17, 70],
        ),
        # The old amount of one sentence is the new amount of another one.
        (S + " The LUA amount increased from $51 to $63.", [63, 86]),
        # Only the pair that goes up is read.
        (S + " The LUA amount increased from $51 to $42.", [42, 51, 86]),
    ],
)
def test_the_old_amount_of_an_increase_leaves_recall(source, kept):
    assert _demanded(source) == kept
    rules = {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=UNIT
        )
    }
    assert forms.RULE_OLD_AMOUNT in rules


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # A range, an increase by an amount, a decrease and a change.
        ("The SUA amount costs from $10 to $20 a month.", [10, 20]),
        ("The SUA amount ranges from $10 to $20.", [10, 20]),
        ("The SUA amount increased by $25.", [25]),
        ("The SUA amount increased by $25 to $88.", [25, 88]),
        ("The SUA amount decreased from $86 to $63.", [63, 86]),
        ("The SUA amount increased from $86 to $63.", [63, 86]),
        ("The SUA amount increased from $86 to $86.", [86, 86]),
        ("The Standard Utility Allowance (SUA) of $86 will increase to $63.", [63, 86]),
        # Another verb, or a word between the name and the verb.
        ("The SUA amount may increase from $63 to $86.", [63, 86]),
        ("The SUA amount increases from $63 to $86.", [63, 86]),
        ("The SUA amount of $63 increased to $86.", [63, 86]),
        ("The SUA amount has not increased from $63 to $86.", [63, 86]),
        ("The SUA amount for some homes increased from $63 to $86.", [63, 86]),
        # Another name: facts of a case, one group, a longer sentence.
        ("Her rent increased from $63 to $86.", [63, 86]),
        ("The standard rent amount increased from $63 to $86.", [63, 86]),
        ("The minimum benefit for elderly homes increased from $63 to $86.", [63, 86]),
        ("The home told that the SUA amount increased from $63 to $86.", [63, 86]),
        ("If The SUA amount increased from $63 to $86.", [63, 86]),
        ("New:The SUA amount increased from $63 to $86.", [63, 86]),
        # More is said about the amounts.
        ("The SUA amount increased from $63 to $86", [63, 86]),
        ("The SUA amount increased from $63 to $86 a month.", [63, 86]),
        (
            "The SUA amount increased from $63 to $86 (Attachment I) for a home.",
            [63, 86],
        ),
        ("The SUA amount increased from $63 to $86 (Attachment I)", [63, 86]),
        ("The SUA amount increased from $63 to $86 (Attachment).", [63, 86]),
        ("The SUA amount increased from $63 to $86 (see the table).", [63, 86]),
        ("The SUA amount increased from $63 a month to $86.", [63, 86]),
        ("The SUA amount increased from $63 to $86, then to $90.", [63, 86, 90]),
        ("The SUA amount increased from $63 to $86; the first is paid.", [63, 86]),
        ("The SUA amount increased from 63 to 86.", [63, 86]),
        ("The SUA amount increased from $63 to $86.5 it is.", [63, 86.5]),
        ("The SUA amount increased from $63.5 to $86.5.", [63.5, 86.5]),
        ("The SUA amount increased from $63 to $86 million.", [63, 86000000]),
        ("The SUA amount increased from $63 to $86.(b)", [63, 86]),
        (HAS_COSTS.replace(".", " of $5."), [5]),
    ],
)
def test_a_look_alike_keeps_both_amounts(source, kept):
    assert _demanded(source) == kept


@pytest.mark.parametrize(
    "text",
    [
        "Households certified before the change get the prior amount.",
        "Apply the new amount at the next redetermination.",
        "Active cases are not affected.",
        "Use last year's amount for past months.",
        "The increase was not approved.",
        "The first amount applied from Oct. 1, 2024 to Sept. 30, 2025.",
        "EFFECTIVE OCTOBER 1, 2024 AND OCTOBER 1, 2025.",
        "See the tables for Federal Fiscal Years 2025 and 2026.",
        "EFFECTIVE DATE: 10-1-24 AND 10-1-25.",
        "Effective dates: 2024-10-01 and 2025-10-01.",
        "For example, a household asks.",
        "FFY 2026 Standard Utility Allowance (SUA)",
        "It is new.",
        "and",
        "•",
        HAS_COSTS.replace("household", "certified household"),
        HAS_COSTS.replace("is eligible", "was eligible"),
        TWO_UTILITIES.replace("two", "three"),
        TELEPHONE.replace("the TUA.", "the TUA until May."),
    ],
)
def test_any_other_text_of_the_unit_keeps_both_amounts(text):
    """The text may stand in front of the increase, behind it or between two of them."""

    other = "The LUA amount increased from $51 to $72."
    for source in (f"{S} {text}", f"{text} {S}", f"{S}\n\n{text}\n\n{other}"):
        assert {63, 86} <= set(_demanded(source))
        assert not list(forms.old_amount_spans(source, corpus_citation_path=UNIT))


def test_an_amount_is_a_whole_printed_number():
    text = "The SUA amount increased from $1,50 to $2,50."
    assert not list(forms.old_amount_spans(text, corpus_citation_path=UNIT))


def test_only_units_of_the_united_states():
    text = "The SUA amount increased from $63 to $86."
    assert list(forms.old_amount_spans(text, corpus_citation_path="us/guidance/a/b"))
    assert not list(forms.old_amount_spans(text, corpus_citation_path="nz/act/a/b"))
    assert not list(forms.old_amount_spans(text, corpus_citation_path="usx/act/a/b"))


@pytest.mark.parametrize(
    "part",
    [
        "The ",
        "The SUA ",
        S + " ",
        "The Limited Utility Allowance (LUA) of $6 will increase to $7. ",
        "$1,",
        " ",
        HAS_COSTS + "\n",
    ],
)
def test_a_long_text_is_read_in_time(part):
    text = part * (400_000 // len(part))
    start = time.perf_counter()
    for source in (text, text + "x"):
        list(forms.old_amount_spans(source, corpus_citation_path=UNIT))
    assert time.perf_counter() - start < 3
