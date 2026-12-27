"""Three printed words whose hyphens join their parts and subtract nothing.

"The cost-of-living adjustment" names one amount. The sections, modules and cases are
made up.
"""

import json

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_printed_formula_names import matches

WORDS = ["cost-of-living", "Cost-of-Living", "out-of-pocket", "C-CPI-U"]
SECTION = "us/statute/99/7"
TEXT = (
    "(a) The allowance is $2,500.\n\n"
    "(b) The allowance shall be increased by an amount equal to such dollar amount "
    "multiplied by the cost-of-living adjustment for the year."
)
ALLOWANCE, RATE = "allowance", "cost_of_living_adjustment"


@pytest.mark.parametrize("word", WORDS)
def test_the_word_prints_no_expression(word):
    text = f"such dollar amount, multiplied by the {word} percentage for the year"
    assert sc._explicit_source_arithmetic_topology(text) is None


@pytest.mark.parametrize("word", WORDS)
def test_a_product_beside_the_word(word):
    text = f"such dollar amount, multiplied by the {word} percentage for the year"
    assert matches(text, "dollar_amount * percentage")
    for wrong in (
        "dollar_amount",
        "dollar_amount + percentage",
        "dollar_amount / percentage",
        "dollar_amount - percentage - other_amount",
    ):
        assert not matches(text, wrong), wrong


@pytest.mark.parametrize("word", WORDS)
def test_a_printed_expression_keeps_its_demand(word):
    """Before the word, after it, and with the word in the name of an operand."""
    for text, right, wrong in (
        (
            f"wages - credit * share, before the {word} change",
            "wages - credit * share",
            "(wages - credit) * share",
        ),
        (
            f"after the {word} change, wages - credit * share",
            "wages - credit * share",
            "wages * share - credit",
        ),
        (
            f"wages + credit * {word} factor",
            "wages + credit * factor",
            "(wages + credit) * factor",
        ),
    ):
        assert matches(text, right), text
        assert not matches(text, wrong), text


@pytest.mark.parametrize(
    "text,formula",
    [
        ("wages-credit-refund", "a - b - c"),
        ("cost - of - living", "a - b - c"),
        ("cost-of-service", "a - b - c"),
        ("month-to-month", "a - b - a"),
    ],
)
def test_every_other_hyphen_is_read_as_before(text, formula):
    expression = sc._formula_arithmetic_topology(formula, environment={})
    assert sc._explicit_source_arithmetic_topology(text) == expression


def findings(formula, result):
    rules = [
        {
            "name": ALLOWANCE,
            "kind": "parameter",
            "dtype": "Money",
            "source": "99 USC 7(a)",
            "versions": [{"effective_from": "2026-01-01", "formula": "2500"}],
        },
        {
            "name": "increase_of_the_allowance",
            "kind": "derived",
            "dtype": "Money",
            "entity": "Person",
            "period": "Year",
            "source": "99 USC 7(b)",
            "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        },
    ]
    rate = {"name": RATE, "dtype": "Rate", "entity": "Person", "period": "Year"}
    payload = {"format": "rulespec/v1", "inputs": [rate], "rules": rules}
    cases = [
        {
            "period": "2026",
            "input": {RATE: share},
            "output": {"increase_of_the_allowance": result(share)},
        }
        for share in (0.1, 0.02)
    ]
    issues = sc.analyze_complete_source_unit(
        json.dumps(payload),
        TEXT,
        corpus_citation_path=SECTION,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    return [
        issue
        for issue in issues
        if issue.check == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
        and "cost-of-living" in str(issue)
    ]


def test_a_module_that_multiplies():
    assert not findings(f"{ALLOWANCE} * {RATE}", lambda share: 2500 * share)


def test_a_module_that_adds():
    assert findings(f"{ALLOWANCE} + {RATE}", lambda share: 2500 + share)
