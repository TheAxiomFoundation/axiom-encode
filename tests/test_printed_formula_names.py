"""Printed formulas with names of several words and the sign "÷" (issue #2967).

The provisions, modules and cases are made up, except the formula of the issue.
"""

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_nz_label_operands import analyse, marks_of

PRINTED = "(amount A + amount B × (children − 3)) × weekly periods ÷ 52"
PLAIN = f"The abatement is calculated using the formula—\n{PRINTED}."
VALUES = (
    "\nIn the formula,—\n(a) amount A is $5,330;\n(b) amount B is $780;\n"
    "(c) children is the number of children."
)
RIGHT = "(amount_a + amount_b * (children - 3)) * weekly_periods / 52"
CONSTANTS = {"amount_a": 5330, "amount_b": 780}


def matches(text, formula, constants=None):
    extract = vp.extract_typed_numeric_inventory_occurrences_from_text
    return sc._formula_execution_matches_source_branch(
        sc._FormulaExecution((), formula, None, False, constants or {}),
        sc.SourceStructureBranch((), "formula-clause", "levy", text, 0, len(text)),
        interval=None,
        formula_environment={},
        source_text=text,
        extract_numeric_occurrences=extract,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )


@pytest.mark.parametrize(
    "text,constants", [(PLAIN, {}), (PLAIN + VALUES, CONSTANTS), (PRINTED, {})]
)
def test_right_formula(text, constants):
    assert matches(text, RIGHT, constants)
    # The names of a rule are its own.
    if not constants:
        assert matches(text, "(base + extra * (count - 3)) * periods / 52")


WRONG = {
    # The wrong formulas of the issue, and the fragment that was demanded.
    "no division": "(amount_a + amount_b * (children - 3)) * weekly_periods",
    "3 outside": "(amount_a + amount_b * children - 3) * weekly_periods / 52",
    "A and B exchanged": "(amount_b + amount_a * (children - 3)) * weekly_periods / 52",
    "adds first": "(amount_a + amount_b) * (children - 3) * weekly_periods / 52",
    "fragment": "amount_b * (children - 3)",
    # More: a missing step, an extra step, and a step that changed.
    "no A": "amount_b * (children - 3) * weekly_periods / 52",
    "no periods": "(amount_a + amount_b * (children - 3)) / 52",
    "no B": "(amount_a + (children - 3)) * weekly_periods / 52",
    "extra factor": f"{RIGHT} * 2",
    "extra addend": f"{RIGHT} + other_amount",
    "extra divisor": f"{RIGHT} / 12",
    "multiplies by 52": "(amount_a + amount_b * (children - 3)) * weekly_periods * 52",
    "adds 3": "(amount_a + amount_b * (children + 3)) * weekly_periods / 52",
    "subtracts": "(amount_a - amount_b * (children - 3)) * weekly_periods / 52",
    "divides one part": "amount_a + amount_b * (children - 3) * weekly_periods / 52",
    "divides by periods": "(amount_a + amount_b * (children - 3)) / weekly_periods * 52",
    "reversed difference": "(amount_a + amount_b * (3 - children)) * weekly_periods / 52",
    "one name twice": "(amount_a + amount_a * (children - 3)) * weekly_periods / 52",
    "floor on children": (
        "(amount_a + amount_b * max(0, children - 3)) * weekly_periods / 52"
    ),
}


@pytest.mark.parametrize("wrong", WRONG.values(), ids=WRONG)
@pytest.mark.parametrize("text,constants", [(PLAIN, {}), (PLAIN + VALUES, CONSTANTS)])
def test_wrong_formula(text, constants, wrong):
    assert not matches(text, wrong, constants)


@pytest.mark.parametrize("name", ["wrong name", "exchanged values", "other value"])
def test_named_constant_needs_the_value_of_its_place(name):
    text = PLAIN + VALUES
    formula = "(first + second * (children - 3)) * weekly_periods / 52"
    assert matches(text, formula, {"first": 5330, "second": 780})
    values = {
        "wrong name": {"first": 5330, "third": 780, "second": 5330},
        "exchanged values": {"first": 780, "second": 5330},
        "other value": {"first": 5330, "second": 700},
    }[name]
    assert not matches(text, formula, values)


@pytest.mark.parametrize(
    "statement",
    [
        "",
        "\n(b) if amount B is $780.",
        "\n(b) amount B is $780 or the prescribed amount.",
        "\n(b) amount B is $780.\n(c) amount B is $700.",
        "\n(b) amount B is $780.\n(c) amount B is increased.",
        "\n(b) amount B is $780%.",
        "\n(b) another amount B is $780.",
    ],
)
def test_value_must_be_certain(statement):
    assert not matches(PLAIN + statement, RIGHT, {"amount_b": 780})


# The parts of a text that hide a step. The formula without the step was refused
# before, and the reader mustn't take the printed formula as whole.
@pytest.mark.parametrize(
    "text",
    [
        PLAIN + " The result is reduced by any credit.",
        PLAIN + " The amount must not be more than the maximum.",
        PLAIN + "\n+ family credit",
        PLAIN[:-1] + "% of the base.",
        PLAIN[:-1] + " times the rate.",
        PLAIN.replace("amount B", "half amount B"),
        PLAIN.replace("weekly periods", "weekly periods x rate"),
        PLAIN.replace("weekly periods", "the lesser of periods and weeks"),
        PLAIN.replace("(amount", "rate (amount"),
        PLAIN.replace("(amount", "2 (amount"),
        PLAIN.replace("(amount", "√(amount"),
        PLAIN.replace("(amount", "floor(amount"),
        PLAIN + " The credit is amount C × 4.",
    ],
)
def test_hidden_step_is_not_read_as_whole(text):
    assert sc._whole_printed_formula(text) is None
    assert not matches(text, RIGHT)


@pytest.mark.parametrize(
    "text",
    [
        "The levy is weeks × rate ÷ weeks in the year.",
        "The levy is A × a ÷ 52.",
        "The levy is income - credit - rebate - 40-18-2.",
        "Levy amount A × 3 ÷ 52 + amount A.",
        "The levy is full levy × weeks flown.",
        "The levy is A × B × C : 52.",
        "The levy is (amount A + amount² × days) × weeks ÷ 52.",
        "The levy is (amount A + 5% × days) × weeks ÷ 52.",
    ],
)
def test_uncertain_text_is_not_read(text):
    assert sc._whole_printed_formula(text) is None


# A text that the older reader reads whole keeps exactly its older demand.
@pytest.mark.parametrize(
    "text",
    [
        "tax is (income - 500) * 0.04.",
        "The levy is A × 3 + A.",
        "The levy is (A + B × (C − 3)) × D / 52.",
        "Der Betrag ist (Einkommen − 1.200,50) mal 0,2.",
        "The amount is a plus b minus 40.",
        "The amount is base rate × days + extra.",
    ],
)
def test_formula_read_whole_before_keeps_its_check(text):
    assert sc._explicit_source_arithmetic_topology(text) is not None
    assert sc._whole_printed_formula(text) is None


def test_names_are_not_values_in_a_formula_read_whole_before():
    def shape(constants):
        return sc._formula_has_printed_arithmetic_shape(
            "a * 3 + b",
            constants,
            printed_text="The levy is A × 3 + B.",
            source_text="The levy is A × 3 + B. B is $780.",
        )

    assert shape({})
    assert not shape({"b": 780})


def test_division_sign_with_one_word_names():
    text = "The levy is A × (B ÷ C)."
    assert matches(text, "a * (b / c)")
    assert not matches(text, "a * b / c")
    assert not matches(text, "b * (a / c)")
    assert not matches(text, "a * (b / c) * 2")


@pytest.mark.parametrize("formula", [RIGHT, *WRONG.values()], ids=["right", *WRONG])
def test_module_with_stated_values(formula):
    body = (
        "1\nThe kite levy for a season is calculated using the formula—\n"
        f"{PRINTED}.\n2\nIn the formula,—\n(a) amount A is $5,330;\n"
        "(b) amount B is $780.\n"
    )
    environment = dict(CONSTANTS, children=5, weekly_periods=26, other_amount=10)
    given = {"children": 5, "weekly_periods": 26}
    if "other_amount" in formula:
        given["other_amount"] = 10
    expected = eval(formula, {"max": max}, environment)  # noqa: S307
    found = analyse(body, formula, [(given, expected)], marks_of(body), CONSTANTS)
    assert ("formula" in found) is (formula != RIGHT)
