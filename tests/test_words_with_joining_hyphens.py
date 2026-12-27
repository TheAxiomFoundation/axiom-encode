"""Three printed words whose hyphens join their parts and subtract nothing.

"The cost-of-living adjustment" names one amount. The sections, modules and cases are
made up.
"""

import json

import pytest

from axiom_encode.harness import joining_hyphens as jh
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_printed_formula_names import matches

WORDS = [
    "cost-of-living",
    "Cost-of-Living",
    "COST-OF-LIVING",
    "out-of-pocket",
    "C-CPI-U",
]
# What the measure below puts in the place of a word.
ORDINARY = "index"

# Each clause has a place for the word. It never prints one product and nothing else.
CLAUSES = [
    "The amount is base + adjustment * {} + bonus.",
    "The amount is base + adjustment * {}.",
    "The amount is (base - {}) * rate.",
    "The amount is base - {} * rate - bonus.",
    "The amount is base minus {} minus bonus.",
    "The amount is {} + bonus.",
    "The amount is {} / base.",
    "base - rate * bonus, before the {} change",
    "after the {} change, base - rate * bonus",
    "base + rate * {} factor",
    "base * rate, before the {} change",
    "The base is increased by the {} percentage.",
    "The {} adjustment is the percentage by which the base exceeds the bonus.",
    "50 percent of the base, multiplied by the {} rate",
    "the base, multiplied by the {} rate, reduced by the bonus",
    "the base multiplied by the rate for each {} month",
    "The {}-adjusted base is base - rate - bonus.",
    "the base multiplied by one plus the {} rate",
    "the base, multiplied by the rate and multiplied by the {} factor",
    "the sum of the base and the {} bonus",
    "Half of the {} base",
]
FORMULAS = [
    "base",
    "base + word",
    "word + bonus",
    "base - word",
    "base * word",
    "word / base",
    "word * rate",
    "0.5 * base * rate",
    "base * rate * word",
    "base * rate - bonus",
    "base - rate * bonus",
    "base + rate * word",
    "base * (1 + rate)",
    "base + adjustment * word",
    "base + adjustment * word + bonus",
    "(base + adjustment) * word + bonus",
    "base + adjustment * word * word + bonus",
    "base + adjustment * word + bonus - word - word",
    "(base - word) * rate",
    "base - word * rate",
    "base - word * rate - bonus",
    "base - word - bonus",
    "base - word - word",
    "base * word - word - word",
]


@pytest.mark.parametrize("clause", CLAUSES)
def test_a_word_is_read_like_an_ordinary_one(clause):
    """The measure: the same answer to every formula, with the word and without it."""
    ordinary = [matches(clause.format(ORDINARY), formula) for formula in FORMULAS]
    assert any(ordinary)
    for word in WORDS:
        text = clause.format(word)
        assert [matches(text, formula) for formula in FORMULAS] == ordinary, word


# Clauses with one product and nothing else.
PRODUCTS = [
    "such dollar amount, multiplied by the {} adjustment",
    "$2,500, multiplied by the {} adjustment for the year",
    "(A) such dollar amount, multiplied by\n\n(B) the {} adjustment for the year.",
    "The base shall be increased by an amount equal to— “(i) such dollar amount, "
    "multiplied by— “(ii) the applicable {} adjustment.",
    "Multiply the base by the {} adjustment.",
    "The office adjusts the base by multiplying it by the {} adjustment.",
    "Multiply the {} adjustment by the base.",
    "the product of the base and the {} adjustment",
    "the product of the {} adjustment and the base",
    "the {} adjustment for the calendar year, multiplied by the base",
    "{} * base",
    "The amount is base × {}.",
]
THE_PRODUCT = [
    "{0} * word",
    "word * {0}",
    "{0} + {0} * word",
    "{0} * (1 + word)",
    "floor({0} * word / 50) * 50",
    "floor({0} * word / step + 0.5) * step",
    "ceil({0} * (1 + word))",
    "min({0} * word, limit)",
]
ANOTHER_FORMULA = [
    "{0}",
    "{0} + word",
    "{0} / word",
    "{0} * word * word",
    "word * {0} * word",
    "{0} * (word * word)",
    "floor({0} * word) * word",
    "{0} * word * 2",
    "{0} * word / 12",
    "{0} * word - fee",
    "{0} * word + fee",
    "{0} - {0} * word",
    "{0} * {0}",
    "floor({0} * word / 50) * 100",
    "{0} * word - word - word",
    "max({0} * word, {0} * word * word)",
]


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("clause", PRODUCTS)
def test_a_clause_with_one_product_needs_that_product(clause, word):
    text = clause.format(word)
    base = "2500" if "$2,500" in text else "base"
    for formula in THE_PRODUCT:
        assert matches(text, formula.format(base)), formula
        # Never more than with an ordinary word.
        assert matches(clause.format(ORDINARY), formula.format(base)), formula
    for formula in ANOTHER_FORMULA:
        assert not matches(text, formula.format(base)), formula


def test_a_lookup_is_an_operand():
    text = PRODUCTS[0].format("cost-of-living")
    assert matches(text, "amounts[status] * word")
    assert not matches(text, "amounts[status] * word * word")


DEFINED = ", where C is the charge, CPI is the credit and U is the unused balance."


@pytest.mark.parametrize("defined", [True, False])
def test_defined_symbols_are_subtracted(defined):
    text = f"The allowance is C-CPI-U + refund{DEFINED if defined else '.'}"
    assert matches(text, "c - cpi - u + refund") is True
    if defined:
        assert not matches(text, "c + refund")
        assert not matches(text, "word + refund")


@pytest.mark.parametrize(
    "elsewhere,symbols",
    [
        ("In this section, C is the charge.", True),
        ("The unused balance is U.", True),
        ("“U” means the unused balance.", True),
        ("(A) the charge; (B) the credit; (C) the balance.", False),
        ("See 26 U.S.C. 1(f)(3)(C) and the C-CPI-U for the U.S. city average.", False),
    ],
)
def test_symbols_count_in_the_whole_unit(elsewhere, symbols):
    """The other two words aren't concerned."""
    clause = "The amount is base + adjustment * {} + bonus."
    for word in WORDS:
        unit = f"{clause.format(word)}\n\n{elsewhere}"
        with sc._unit_reading_scopes("us/statute/99/7", unit):
            right = matches(clause.format(word), "base + adjustment * word + bonus")
        assert right is not (symbols and word == "C-CPI-U"), word


@pytest.mark.parametrize(
    "text,formula",
    [
        ("wages-credit-refund", "a - b - c"),
        ("cost - of - living", "a - b - c"),
        ("cost-of-service", "a - b - c"),
        ("month-to-month", "a - b - a"),
        ("c-cpi-u", "a - b - c"),
        ("cost–of–living", "a - b - c"),
    ],
)
def test_every_other_hyphen_is_read_as_before(text, formula):
    assert jh.joined(text) == text
    expression = sc._formula_arithmetic_topology(formula, environment={})
    assert sc._explicit_source_arithmetic_topology(text) == expression


def test_every_character_keeps_its_place():
    text = "A Cost-of-Living change, an out-of-pocket cost, and the C-CPI-U."
    joined = jh.joined(text)
    assert joined.replace("_", "-") == text
    assert joined.count("_") == 6


SECTION = "us/statute/99/7"
TEXT = (
    "(a) The allowance is $2,500.\n\n"
    "(b) The allowance shall be increased by an amount equal to such dollar amount "
    "multiplied by the {} adjustment for the year."
)
ALLOWANCE, RATE = "allowance", "yearly_adjustment"


def findings(formula, result, word="cost-of-living", more=""):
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
        TEXT.format(word) + more,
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
        and word in str(issue)
    ]


@pytest.mark.parametrize("word", WORDS)
def test_a_module_that_multiplies(word):
    assert not findings(f"{ALLOWANCE} * {RATE}", lambda share: 2500 * share, word)


@pytest.mark.parametrize(
    "formula,result",
    [
        (f"{ALLOWANCE} + {RATE}", lambda share: 2500 + share),
        (f"{ALLOWANCE} * {RATE} * {RATE}", lambda share: 2500 * share * share),
    ],
)
def test_a_module_with_another_formula(formula, result):
    assert findings(formula, result)


def test_a_module_whose_unit_defines_the_symbols():
    more = "\n\n(c) In this section, C is the charge and U is the unused balance."
    right = f"{ALLOWANCE} * {RATE}", lambda share: 2500 * share
    assert not findings(*right, "cost-of-living", more)
    assert findings(*right, "C-CPI-U", more)
