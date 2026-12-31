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


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (S, [86]),
        (
            "The SUA amount increased from $563 to $586 (Attachment I). It is one.",
            [586],
        ),
        ("The LUA amount increased from $563 to $586 (ATTACHMENT II).", [586]),
        ("The TUA amount will increase from $19 to $21 (Attachment X)", [21]),
        ("The minimum benefit allotment amount increased from $13 to $15.", [15]),
        (
            "The maximum shelter deduction will increase from $1,512.50 to $1,644.",
            [1644],
        ),
        ("The maximum excess shelter deduction increased from $80 to $98", [98]),
        (
            "The maximum shelter deduction for households without an elderly or "
            "disabled member increased from $80 to $98. (Attachment I)",
            [98],
        ),
        (
            "The maximum shelter deduction (for households without an elderly or "
            "disabled member) will increase from $80 to $98.",
            [98],
        ),
        ("The homeless shelter deduction increased from $80.30 to $98.99.", [98.99]),
        ("The homeless shelter allowance increased from $80.30 to $98.99.", [98.99]),
        (
            "The Standard Utility Allowance (SUA) of $66.00 will increase to $70.00.",
            [70],
        ),
        (
            "The Limited Utility Allowance (LUA) of $66.00 will increase to $70.00.",
            [70],
        ),
        ("The Telephone Utility Allowance (TUA) will increase from $6 to $7.", [7]),
        ("• " + S, [86]),
        ("New amounts\n" + S, [86]),
        ("(New) " + S, [86]),
        ("It is new. " + S, [86]),
        # Words that only look like a sign that the old amount stays in use.
        (S + " The limit remains at $900. Homes of older members ask.", [86, 900]),
        (S + " It may change no earlier than October 1, 2031.", [86]),
        ("FFY 2031 amounts\n" + S + " FFY 2031 limits follow.", [86]),
        ("The threshold is new. " + S, [86]),
        # The same old amount at another place keeps its demand.
        (S + " The fee is $63.", [63, 86]),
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
        ("The SUA amount has not increased from $63 to $86.", [63, 86]),
        ("The SUA amount for some homes increased from $63 to $86.", [63, 86]),
        # Another name: facts of a case, one group, a longer sentence.
        ("Her rent increased from $63 to $86.", [63, 86]),
        ("The standard rent amount increased from $63 to $86.", [63, 86]),
        ("The minimum benefit for elderly homes increased from $63 to $86.", [63, 86]),
        ("The home told that the SUA amount increased from $63 to $86.", [63, 86]),
        ("The bill failed and the SUA amount increased from $63 to $86.", [63, 86]),
        ("If The SUA amount increased from $63 to $86.", [63, 86]),
        ("See:The SUA amount increased from $63 to $86.", [63, 86]),
        # More is said about the amounts.
        ("The SUA amount increased from $63 to $86 a month.", [63, 86]),
        (
            "The SUA amount increased from $63 to $86 for a home (Attachment I).",
            [63, 86],
        ),
        (
            "The SUA amount increased from $63 to $86 (Attachment I) for a home.",
            [63, 86],
        ),
        (
            "The SUA amount increased from $63 to $86 (Attachment I) and to $90.",
            [63, 86, 90],
        ),
        ("The SUA amount increased from $63 to $86 (see the table).", [63, 86]),
        ("The SUA amount increased from $63 a month to $86.", [63, 86]),
        ("The SUA amount increased from $63 to $86, then to $90.", [63, 86, 90]),
        ("The SUA amount increased from $63 to $86; the first is paid.", [63, 86]),
        ("The SUA amount increased from 63 to 86.", [63, 86]),
        ("The SUA amount increased from $63 to $86.5 it is.", [63, 86.5]),
        ("The SUA amount increased from $63.5 to $86.5.", [63.5, 86.5]),
        ("The SUA amount increased from $63 to $86 million.", [63, 86000000]),
    ],
)
def test_a_look_alike_keeps_both_amounts(source, kept):
    assert _demanded(source) == kept


@pytest.mark.parametrize(
    "sentence",
    [
        "Homes that applied before noon get less.",
        "The prior amount is paid.",
        "The previous figure is paid.",
        "Use the former amount.",
        "The old standard is paid.",
        "Some homes get the lower one.",
        "The existing amount is paid.",
        "The earlier amount is paid.",
        "Ongoing homes get less.",
        "The first amount is still paid.",
        "Pay the first amount until noon.",
        "Pay the first amount through noon.",
        "This is only for some homes.",
        "They are for homes and farms, in that order.",
        "They are for homes and farms, respectively.",
        "It is paid no longer.",
        "Some homes keep less.",
        "The first amount is kept for some homes.",
        "The first amount stays.",
        "The first amounts remain.",
        "Some homes continue with less.",
        "Use the first amount for an overissuance.",
        "Use the first amount for an overpayment.",
        "Use the first amount for claims.",
        "The change is not retroactive.",
        "Restored benefits use the first amount.",
        "The first took effect at noon.",
        "It will take effect at noon.",
        "It takes effect at noon.",
        "It is for homes that ask on or after a day.",
        "Certified homes get less.",
        "It starts at the recertification.",
        "It is paid unless the home moves.",
        "It is for new households.",
        "It is for new applicants.",
        "It is for new cases.",
        "The current amount is paid.",
        "The current utility allowance is paid.",
        "The current shelter deduction is paid.",
        "The current allotment is paid.",
        "The current standard is paid.",
        "The current limit is used.",
        "The current benefit is paid.",
        "The current figure is paid.",
        "Current households get less.",
        "Current cases get less.",
        "The increase is temporary.",
        "The first is in effect at noon.",
        "The increase ended at noon.",
        "See the example.",
        "For instance, a home asks.",
        "A home asks, e.g. at noon.",
        "Scenario one.",
        "A sample home asks.",
        "See the illustration.",
        "Question one.",
        "Suppose that a home asks.",
        "Assume that a home asks.",
        "It was so in May.",
        "It was so on January 1, 2030.",
        "It was so on February 1, 2030.",
        "It was so on March 1, 2030.",
        "It was so on April 1, 2030.",
        "It was so on June 1, 2030.",
        "It was so on July 1, 2030.",
        "It was so on August 1, 2030.",
        "It was so on September 30, 2030.",
        "It was so on October 1,2030.",
        "It was so on November 1, 2030.",
        "It was so on December 1, 2030.",
        "It was so on 10/1/2030.",
        "See FFY 2030 and FFY 2031.",
        "See FY 2030 and FY 2031.",
        "See fiscal year 2030 and Fiscal Year 2031.",
    ],
)
def test_a_sign_that_the_old_amount_is_used_keeps_both_amounts(sentence):
    """The sign may stand in front of the increase or behind it."""

    for source in (f"{S} {sentence}", f"{sentence} {S}"):
        assert {63, 86} <= set(_demanded(source))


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
    ],
)
def test_a_long_text_is_read_in_time(part):
    text = part * (400_000 // len(part))
    start = time.perf_counter()
    list(forms.old_amount_spans(text, corpus_citation_path=UNIT))
    assert time.perf_counter() - start < 3
