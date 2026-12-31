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


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            "The SUA amount increased from $563 to $586 (Attachment I). It is one.",
            [586],
        ),
        ("The LUA amount increased from $563 to $586 (ATTACHMENT II).", [586]),
        ("The TUA amount increases from $19 to $21.", [21]),
        ("The minimum benefit allotment amount increased from $13 to $15.", [15]),
        (
            "The maximum shelter deduction will increase from $1,512.50 to $1,644.",
            [1644],
        ),
        ("The homeless shelter deduction has increased from $80.30 to $98.99", [98.99]),
        ("The Standard Deductions increased from $99 to $100.", [100]),
        (
            "The Limited Utility Allowance (LUA) of $66.00 will increase to $70.00.",
            [70],
        ),
        ("The Telephone Utility Allowance will increase from $6 to $7.", [7]),
        ("New.\n• The SUA amount increased from $63 to $86.", [86]),
        ("New amounts\nThe SUA amount increased from $63 to $86.", [86]),
        ("(New) The maximum limit increased from $63 to $86.", [86]),
        # The next amount in the unit keeps its own demand.
        (
            "The SUA amount increased from $63 to $86. The limit remains at $900.",
            [86, 900],
        ),
        (
            "The threshold amount is new. The SUA amount increased from $63 to $86.",
            [86],
        ),
        ("The maximum allotment increased from $63 to $86.", [86]),
        ("The maximum notable benefit increased from $63 to $86.", [86]),
        ("The maximum motif benefit increased from $63 to $86.", [86]),
        ("The maximum benefit increased from $63 to $86.", [86]),
        ("The Limited Utility Allowance increased from $63 to $86.", [86]),
        # The same old amount at another place keeps its demand.
        ("The SUA amount increased from $63 to $86. The fee is $63.", [63, 86]),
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
        ("The maximum allowance costs from $10 to $20 a month.", [10, 20]),
        ("The maximum benefit ranges from $10 to $20.", [10, 20]),
        ("The SUA amount increased by $25.", [25]),
        ("The SUA amount increased by $25 to $88.", [25, 88]),
        ("The SUA amount decreased from $86 to $63.", [63, 86]),
        ("The SUA amount increased from $86 to $63.", [63, 86]),
        ("The SUA amount increased from $86 to $86.", [86, 86]),
        ("The SUA of $86 will increase to $63.", [63, 86]),
        ("The SUA amount may increase from $63 to $86.", [63, 86]),
        # Not a plain statement of an increase.
        ("The SUA amount has not increased from $63 to $86.", [63, 86]),
        ("The SUA amount never increased from $63 to $86.", [63, 86]),
        ("The SUA amount not increased from $63 to $86.", [63, 86]),
        ("The SUA amount had increased from $63 to $86.", [63, 86]),
        ("The SUA amount would have increased from $63 to $86.", [63, 86]),
        ("The SUA amount may have increased from $63 to $86.", [63, 86]),
        ("The SUA amount should have increased from $63 to $86.", [63, 86]),
        ("The SUA amount if increased from $63 to $86.", [63, 86]),
        ("The SUA amount when increased from $63 to $86.", [63, 86]),
        # A word that only holds one of the closed words.
        ("The standardized rent amount increased from $63 to $86.", [63, 86]),
        ("The substandard rent amount increased from $63 to $86.", [63, 86]),
        ("The standard disallowance increased from $63 to $86.", [63, 86]),
        ("The standard limitation increased from $63 to $86.", [63, 86]),
        # Facts of a case.
        ("Her standard rent amount increased from $500 to $600.", [500, 600]),
        ("The standard amount of Ann's rent increased from $500 to $600.", [500, 600]),
        ("The rent amount increased from $500 to $600.", [500, 600]),
        ("The maximum rent increased from $500 to $600.", [500, 600]),
        ("Example: a home. The SUA amount increased from $63 to $86.", [63, 86]),
        ("For instance, a home. The SUA amount increased from $63 to $86.", [63, 86]),
        ("Ask, e.g. a home. The SUA amount increased from $63 to $86.", [63, 86]),
        ("Scenario one. The SUA amount increased from $63 to $86.", [63, 86]),
        # More is said about the amounts.
        ("The SUA amount increased from $63 to $86 a month.", [63, 86]),
        (
            "The SUA amount increased from $63 to $86 for a home (Attachment I).",
            [63, 86],
        ),
        ("The SUA amount increased from $63 to $86 (see the table).", [63, 86]),
        ("The SUA amount increased from $63 a month to $86.", [63, 86]),
        ("The SUA amount increased from $63 to $86, then to $90.", [63, 86, 90]),
        ("The SUA amount increased from $63 to $86; the old one is paid.", [63, 86]),
        ("The SUA amount increased from 63 to 86.", [63, 86]),
        ("The SUA amount increased from $63 to $86.5 it is.", [63, 86.5]),
        ("The SUA amount increased from $63.5 to $86.5.", [63.5, 86.5]),
        ("The SUA amount increased from $63 to $86 million.", [63, 86000000]),
        ("The SUA amount for homes of 3 increased from $63 to $86.", [3, 63, 86]),
        # The sentence starts with something else.
        ("If the SUA amount increased from $63 to $86, ask.", [63, 86]),
        ("If The SUA amount increased from $63 to $86.", [63, 86]),
        # The old amount stays in use.
        ("The SUA amount increased from $63 to $86. Use the prior amount.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Use the old allowance.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Use the old deduction.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Use the old allotment.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Pay it until May.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Homes remain on it.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Continue it.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Use the old amount.", [63, 86]),
        (
            "Some keep the prior utility allowance. The SUA increased from $63 to $86.",
            [63, 86],
        ),
        ("The SUA amount increased from $63 to $86. Use former limits.", [63, 86]),
        ("The SUA amount increased from $63 to $86. Use previous benefits.", [63, 86]),
        (
            "The SUA amount increased from $63 to $86. Use the current SUA amount.",
            [63, 86],
        ),
    ],
)
def test_a_look_alike_keeps_both_amounts(source, kept):
    assert _demanded(source) == kept


def test_an_amount_is_a_whole_printed_number():
    text = "The SUA amount increased from $1,50 to $2,50."
    assert not list(forms.old_amount_spans(text, corpus_citation_path=UNIT))


def test_only_units_of_the_united_states():
    text = "The SUA amount increased from $63 to $86."
    assert list(forms.old_amount_spans(text, corpus_citation_path="us/guidance/a/b"))
    assert not list(forms.old_amount_spans(text, corpus_citation_path="nz/act/a/b"))
    assert not list(forms.old_amount_spans(text, corpus_citation_path="usx/act/a/b"))


@pytest.mark.parametrize(
    "part", ["The ", "The SUA ", "The SUA amount increased from $6 ", "$1,"]
)
def test_a_long_text_is_read_in_time(part):
    text = part * (400_000 // len(part))
    start = time.perf_counter()
    list(forms.old_amount_spans(text, corpus_citation_path=UNIT))
    assert time.perf_counter() - start < 3
