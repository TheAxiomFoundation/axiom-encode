"""Amounts and ages of the case in a labelled worked example leave numeric recall.

All source text is synthetic. A number of the rule keeps its demand, also when the
page prints it in an example.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import numeric_recall_worked_examples as forms
from tests.test_numeric_recall_structural_labels import _typed, _view

UNIT = "us-zz/manual/agency/handbook/540-resources-540-3-countable/block-2"
RULE = "The household reports each change of its rent to the agency. "


def _demand(source: str, citation: str = UNIT) -> list[float]:
    for profile in ("legacy", "en-US"):
        assert _typed(source, citation, profile) == set(
            _view(source, citation, profile)
        )
    return sorted(set(_view(source, citation)))


@pytest.mark.parametrize(
    "example",
    [
        "Example: Ms. C reports rent of $175 per month and electricity of $54.",
        "EXAMPLE: A household receives $1,600.00 from a brother.",
        "Example 2: Clara applies in May and has $6,000.",
        "Example – Household B includes a mother (age 45) and her 20-year-old son.",
        "Example: A 17-year old and her 22-year old spouse live with an aunt.",
        "\n\nExample: The CAO finds that a TANF family was underpaid $50 a month.",
        "Example: A farmer has $900. The worker counts $300 of it. The $900 is his.",
        # The amount comes up as a fact, so it may stand in the calculation too.
        "Example: A farmer has $900 and pays $400. $900 - $400 = $500.",
        # The sentence of a rule repeats a fact that the case gave before.
        "Example: A household has $1,500. The $1,500 is excluded this year.",
    ],
)
def test_the_amounts_and_ages_of_the_case_leave_the_demand(example):
    assert _demand(RULE + example) == []


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # The number stands in the text of the rule too.
        (RULE + "Report $175. Example: Ms. C reports rent of $175.", 175.0),
        # No label, a label without a mark, a label inside a sentence.
        (RULE + "Ms. C reports rent of $175.", 175.0),
        (RULE + "In this example Ms. C reports rent of $175.", 175.0),
        (RULE + "Example Ms. C reports rent of $175.", 175.0),
        (RULE + "Example the household pays $175.", 175.0),
        (RULE + "This is an Example: Ms. C reports rent of $175.", 175.0),
        # The unit is only an example.
        ("Example: Ms. C reports rent of $175.", 175.0),
        ("Rent and moves: Example: Ms. C reports rent of $175.", 175.0),
        ("Rent changes Example: Ms. C reports rent of $175.", 175.0),
        # No case: the example talks of the rule.
        (RULE + "Example: The amount for rent is $175.", 175.0),
        (RULE + "Example: Rent of $175 is reported.", 175.0),
        # A sentence with a word of a rule.
        (RULE + "Example: Ms. C has less than the limit of $175.", 175.0),
        (RULE + "Example: Ms. C has rent. The standard is $175.", 175.0),
        (RULE + "Example: Ms. C has rent. She must pay $175.", 175.0),
        (RULE + "Example: Ms. C has a deduction of $175.", 175.0),
        (RULE + "Example: Ms. C has more than $175.", 175.0),
        (RULE + "Example: Ms. C has $175 or less.", 175.0),
        # The second part of a calculation that the case did not give.
        (
            RULE + "Example: A household has $900. $900 minus $465 is $435.",
            465.0,
        ),
        (RULE + "Example: A household has a car. The value less $465 is zero.", 465.0),
        (RULE + "Example: A household has a car. Subtract $465 from it.", 465.0),
        # The rule's number is known by one example, so the other one keeps it too.
        (
            RULE + "Example 1: A household has $900. $900 minus $465 is $435.\n\n"
            "Example 2: A household has a car. The benchmark is $465.",
            465.0,
        ),
        # Behind the example: a note, an exception, a list mark, a new paragraph.
        (RULE + "Example: A household has a car. NOTE: The amount is $175.", 175.0),
        (RULE + "Example: A household has a car. Exception: Count $175.", 175.0),
        (RULE + "Example: A household has a car. 2. Count $175.", 175.0),
        (RULE + "Example: A household has a car. b. Count $175.", 175.0),
        (RULE + "Example: A household has a car. • Count $175.", 175.0),
        (RULE + "Example: A household has a car.\n\nCount $175.", 175.0),
        # Not an amount or an age.
        (RULE + "Example: A household waits 30 days.", 30.0),
        (RULE + "Example: A household has 5 members.", 5.0),
        (RULE + "Example: A household pays 30 percent.", 0.3),
        (RULE + "Example: A household works 80 hours.", 80.0),
        (RULE + "Example: A household gets it on the 10th day.", 10.0),
        (RULE + "Example: A child is 18 years of age or older.", 18.0),
        (RULE + "Example: A household has a 60-year-old or older member.", 60.0),
    ],
)
def test_a_number_that_can_be_the_rules_keeps_its_demand(source, kept):
    assert kept in _demand(source)


@pytest.mark.parametrize(
    ("example", "kept"),
    [
        ("Example: The child receives $600.", []),
        (
            "Example: The child receives $600. The standard deduction is $300 for "
            "each unit.",
            [300.0],
        ),
        (
            "Example: The unit pays rent $600 The shelter cap is $300 for all units.",
            [300.0, 600.0],
        ),
        (
            "Example: The unit pays $40. If the unit reports within 10 days, allow $45.",
            [10.0, 45.0],
        ),
        ("Example: A fee of $600 Exception: a limit of $300", [300.0, 600.0]),
        ("Example: The unit pays $300/month.", []),
        ("Example: The members pay $50 each.", [50.0]),
        ("Example: The unit deducts up to $198.", [198.0]),
        ("Example: The worker earns $7.25 at a job.", []),
        ("Example: Use the 3-month base period for the unit.", [3.0]),
        ("Example: 3 persons share the cost.", [3.0]),
        ("EXAMPLE: The member is age 60 and pays $40.", [60.0]),
        ("For example, 3 persons share the $40 cost.", [3.0, 40.0]),
        (
            "Example: A child receives $600.\n\nThe maximum allotment for the unit is "
            "$535.",
            [535.0],
        ),
    ],
)
def test_the_acceptance_cases_of_the_page_roles_keep_the_rules_numbers(example, kept):
    assert _demand(RULE + example) == kept


def test_the_rule_is_registered_and_reads_only_units_of_the_united_states():
    source = RULE + "Example: Ms. C reports rent of $175."
    assert set(forms.WORKED_EXAMPLE_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)

    def rules(citation: str) -> set[str]:
        found = labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
        return {item.rule for item in found} & set(forms.WORKED_EXAMPLE_RULES)

    assert rules(UNIT) == set(forms.WORKED_EXAMPLE_RULES)
    assert rules("nz/statute/act-1/section-2") == set()


def test_only_the_number_is_discharged_and_the_example_is_its_proof():
    source = RULE + "Example: Ms. C reports rent of $175. She moves.\n\nThe end."
    [(rule, (start, end), (first, last))] = forms.worked_example_fact_spans(source)
    assert rule == forms.RULE_WORKED_EXAMPLE_FACT
    assert source[start:end] == "175"
    assert source[first:last] == "Example: Ms. C reports rent of $175. She moves."
