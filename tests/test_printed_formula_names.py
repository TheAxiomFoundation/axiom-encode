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
    # Each name of the rule must state the printed name.
    if not constants:
        assert matches(text, RIGHT.replace("children", "number_of_children"))
        assert not matches(text, "(base + extra * (count - 3)) * periods / 52")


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
            raw_text="The levy is A × 3 + B.",
            source_text="The levy is A × 3 + B. B is $780.",
        )

    assert shape({})
    assert not shape({"b": 780})


def test_division_sign_with_one_word_names():
    text = "The levy is A × (B ÷ C)."
    assert matches(text, "a * (b / c)")
    # The same amount in another order.
    assert matches(text, "a * b / c")
    assert matches(text, "b * (a / c)")
    assert not matches(text, "a * (c / b)")
    assert not matches(text, "a / (b / c)")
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


FORMULA = "(amount_a + amount_b * (children - 3)) * weekly_periods"
UNDIVIDED = PLAIN.removesuffix(" ÷ 52.")


# An independent review found these wrong formulas passing in a first version
# that only looked for known words of an operation beside the formula.
@pytest.mark.parametrize(
    "text",
    [
        UNDIVIDED + "\n__________\nweeks in year",
        UNDIVIDED + "\nweeks in year.",
        UNDIVIDED + "\n⁄ total weeks",
        UNDIVIDED + ": total weeks",
        UNDIVIDED + "\nx tax rate.",
        UNDIVIDED + ", times tax rate.",
        UNDIVIDED + "\n⋅ tax rate",
        UNDIVIDED + "\n% of income",
        UNDIVIDED + "\n–family credit",
        UNDIVIDED + " — family credit",
        UNDIVIDED + ", charged at the basic rate.",
        UNDIVIDED + ".\nThe result is grossed up at the tax rate.",
        UNDIVIDED + ".\nIf the result is negative, the levy is zero.",
        UNDIVIDED + ", rounded down to the nearest dollar.",
        UNDIVIDED + ", all squared.",
        UNDIVIDED + "2",
        UNDIVIDED.replace("weekly periods", "weekly\nperiods\ntotal weeks"),
        UNDIVIDED.replace("(amount", "tax rate\n(amount"),
        UNDIVIDED.replace("(amount", "tax rate x\n(amount"),
        f"The levy consists of—\n(a) {PRINTED[:-5]}; and\n(b) the family credit.",
    ],
)
def test_step_beside_the_formula_is_not_missed(text):
    assert sc._whole_printed_formula(text) is None
    assert not matches(text, FORMULA)


@pytest.mark.parametrize(
    "printed",
    [
        "amount A × (children − 3) × (weekly periods\ntotal weeks)",
        "(income above threshold × (rate − 3)) × weekly periods",
        "two weekly rates × (days − 3) × weekly periods",
        "average weekly rate × (days − 3) × weekly periods",
        "amount A × (days − 3) × two",
    ],
)
def test_step_inside_a_name_is_not_missed(printed):
    assert sc._whole_printed_formula(f"The levy is {printed}.") is None


@pytest.mark.parametrize(
    "rest",
    [
        "(b) amount B is $780; or $900 if the child is under 3.",
        "(b) amount B is $780. For a couple, it is $900.",
        "(b) amount B is $780.\nAmount B for a couple is $900.",
        "(b) amount B is $780.\nThe amounts are increased on 1 April each year.",
        "(b) amount B is $780\n\nmultiplied by the index.",
        "Until 31 March 2027—\n(b) amount B is $780.",
        "Example: amount B is $780.",
        "In section 9, where amount B is $780.",
        "In the formula, amount B is $780.\nFor a couple the figure is $900.",
    ],
)
def test_one_value_of_several_is_no_constant(rest):
    def shape(source):
        return sc._formula_has_printed_arithmetic_shape(
            RIGHT,
            {"amount_b": 780},
            printed_text=PLAIN,
            raw_text=PLAIN,
            source_text=source,
        )

    assert shape(PLAIN + "\nIn the formula, amount B is $780.")
    assert not shape(PLAIN + "\n" + rest)


@pytest.mark.parametrize(
    "wrong",
    [
        "(credit_b + credit_a * (children - 3)) * weekly_periods / 52",
        "(amount_a + amount_b * (weeks - 3)) * number_of_children / 52",
        "(amount_a + amount_b * (periods - 3)) * children_count / 52",
        "(x + amount_a_or_b * (children - 3)) * weekly_periods / 52",
    ],
)
def test_name_that_points_to_another_place(wrong):
    assert not matches(PLAIN, wrong)


def test_clamp_that_the_text_asks_for_still_passes():
    text = "The levy is (total income − amount A) × tax rate, but not below zero."
    assert matches(text, "max(0, total_income - amount_a) * tax_rate")


# The second round of that review.
def test_definitions_give_no_other_name():
    text = (
        "The levy is A × (B − C) ÷ 52.\nwhere—\nA is the tax rate;\n"
        "B is the total income;\nC is the exemption."
    )
    assert matches(text, "a * (b - c) / 52")
    # The right rule with the defined words as names is refused, as before.
    assert not matches(text, "tax_rate * (total_income - exemption) / 52")
    assert not matches(text, "tax_rate * (exemption - total_income) / 52")
    assert not matches(text, "total_income * (tax_rate - exemption) / 52")
    assert not matches(text, "tax_rate * (x - y) / 52")


@pytest.mark.parametrize("wrapper", ["floor", "ceil"])
def test_rounding_that_the_text_does_not_ask_for(wrapper):
    assert not matches(PLAIN, f"{wrapper}({RIGHT})")


@pytest.mark.parametrize(
    "text",
    [
        f"The levy rounded up is {PRINTED}",
        f"The levy ignoring cents is {PRINTED}",
        f"The reciprocal of the levy is {PRINTED}",
        f"For a couple, the levy is {PRINTED}",
        f"{PRINTED} where amount B is amount A.",
        f"{PRINTED} where children is more than three.",
        f"{PRINTED} where children is the number of children beyond three.",
        f"{PRINTED} where amount B is the base credit squared.",
        PLAIN.replace("(amount", "(round amount"),
        PLAIN.replace("weekly periods", "whole weekly periods"),
        PLAIN.replace("weekly periods", "weekly rate percentage"),
        PLAIN.replace("weekly periods", "weekly periods n"),
        PLAIN.replace("(amount", "(rate) (amount"),
        "(Betrag A + Betrag B × (Kinder − 3)) × 1.200 ÷ 52",
        "The levy is (amount A × (children − 3)\n−\nweekly periods) × rate ÷ 52.",
    ],
)
def test_other_hidden_step_is_not_missed(text):
    assert sc._whole_printed_formula(text) is None


def test_two_amounts_of_sections_stay_two():
    text = (
        "The levy is calculated using the formula—\n"
        "(section 4 credit − section 5 credit) × (children − 3) ÷ 52."
    )
    assert not matches(text, "(credit - credit) * (children - 3) / 52")


# No shape was asked for here before, so these right formulas still pass.
@pytest.mark.parametrize("formula", ["amount_a", "base", "annual_or_weekly"])
def test_constant_still_passes_where_no_shape_was_asked(formula):
    text = "The levy is amount A × weekly periods ÷ 52."
    rule = f"{formula} * weekly_periods / 52"
    assert matches(text, rule, {formula: 5330})
    assert matches(text, f"{formula} * weekly_periods / year", {"year": 52})
    assert not matches(text, f"{rule} * 2", {formula: 5330})
    assert not matches(text, f"{formula} * 52 / weekly_periods", {formula: 5330})
    assert not matches(text, "weekly_periods * 52 / amount_a", {"amount_a": 5330})


@pytest.mark.parametrize(
    "formula,right",
    [
        ("a * (b - c) / 52", True),
        ("tax_rate * (total_income - exemption) / 52", False),
        ("tax_rate * (exemption - total_income) / 52", False),
        ("total_income * (tax_rate - exemption) / 52", False),
    ],
)
def test_module_with_definitions_in_the_next_subsection(formula, right):
    body = (
        "1\nThe kite levy for a season is calculated using the formula—\n"
        "A × (B − C) ÷ 52.\n2\nIn the formula,—\n(a) A is the tax rate;\n"
        "(b) B is the total income;\n(c) C is the exemption.\n"
    )
    given = {"tax_rate": 3, "total_income": 900, "exemption": 100}
    if right:
        given = {"a": 3, "b": 900, "c": 100}
    found = analyse(
        body, formula, [(given, eval(formula, {}, given))], marks_of(body), {}
    )  # noqa: S307
    assert ("formula" in found) is not right


# The outside review of the pull request.
@pytest.mark.parametrize(
    "printed,other",
    [
        ("weekly_periods", "monthly_periods"),
        ("weekly_periods", "periods"),
        ("children", "disabled_children"),
        ("amount_b", "amount_b_previous_year"),
        ("amount_b", "credit_b"),
    ],
)
def test_shared_word_does_not_make_the_same_name(printed, other):
    assert not matches(PLAIN, RIGHT.replace(printed, other))


LEVY = "The levy is full levy × weeks flown ÷ 52."
SHARE = "full_levy * weeks_flown / 52"


def levy_shape(rule, constants, definition=""):
    return sc._formula_has_printed_arithmetic_shape(
        rule,
        constants,
        printed_text=LEVY,
        raw_text=LEVY,
        source_text=LEVY + definition,
    )


@pytest.mark.parametrize("value", [52, 53, 780])
def test_stated_constant_counts_at_its_place(value):
    definition = f"\nIn the formula,—\n(a) full levy is ${value}."
    assert levy_shape(SHARE, {"full_levy": value}, definition)
    assert levy_shape(SHARE, {}, definition)
    # A name of its own is told by its value.
    own_name = "base * weeks_flown / 52"
    assert levy_shape(own_name, {"base": value}, definition)
    assert not levy_shape(SHARE, {"full_levy": 54}, definition)
    assert not levy_shape(own_name, {"base": 54}, definition)
    # Without a stated value, any constant may stand for the name, as before.
    assert levy_shape(SHARE, {"full_levy": value})
    assert levy_shape(own_name, {"base": value})


@pytest.mark.parametrize(
    "lead",
    [
        "The Reciprocal of the levy is",
        "The levy Squared is",
        "Rounded down the abatement is",
    ],
)
def test_capital_letter_does_not_hide_a_step(lead):
    assert not matches(f"{lead} {PRINTED}.", RIGHT)


@pytest.mark.parametrize(
    "rule",
    [
        "full_levy / 52 * weeks_flown",
        "weeks_flown / 52 * full_levy",
        "full_levy * (weeks_flown / 52)",
    ],
)
def test_order_of_factors_is_free(rule):
    assert matches(LEVY, rule)
    assert matches(
        PLAIN, RIGHT.replace(" * weekly_periods / 52", " / 52 * weekly_periods")
    )


@pytest.mark.parametrize(
    "rule",
    [
        "full_levy * weeks_flown * 52",
        "full_levy * 52 / weeks_flown",
        "52 * weeks_flown / full_levy",
        "full_levy / 52",
        "full_levy * weeks_flown / 52 * 2",
        "full_levy + weeks_flown / 52",
    ],
)
@pytest.mark.parametrize(
    "text", [LEVY, LEVY.replace("The levy", "The kite levy of a resident for a season")]
)
def test_wrong_place_of_a_factor(text, rule):
    assert matches(text, SHARE)
    assert not matches(text, rule)


def test_single_printed_division():
    text = "The weekly pay is annual salary ÷ 52."
    assert matches(text, "annual_salary / 52")
    assert matches(text, "pay_of_the_year / 52")
    assert not matches(text, "annual_salary * 52")
    assert not matches(text, "52 / annual_salary")


def test_equal_numbers_do_not_replace_a_step():
    # 2 × 2 is 2 + 2, but the text prints a product.
    text = "The levy is rate × 2 × 2 ÷ days."
    assert matches(text, "rate * 2 * 2 / days")
    assert not matches(text, "rate * (2 + 2) / days")


def test_many_stated_constants_take_one_comparison(monkeypatch):
    names = [chr(65 + index) for index in range(20)]
    printed = " + ".join(f"amount {name}" for name in names)
    text = f"The levy is ({printed} × (days − 3)) ÷ 52."
    source = f"{text}\nIn the formula,—\n" + ";\n".join(
        f"({name.lower()}) amount {name} is ${100 + index}"
        for index, name in enumerate(names)
    )
    constants = {f"amount_{n.lower()}": 100 + i for i, n in enumerate(names)}
    rule = f"({' + '.join(constants)} * (days - 3)) / 52"
    calls = []
    compare = sc._arithmetic_value

    def counted(node, symbols):
        calls.append(node)
        return compare(node, symbols)

    monkeypatch.setattr(sc, "_arithmetic_value", counted)
    options = {"printed_text": text, "raw_text": text, "source_text": source}
    assert sc._formula_has_printed_arithmetic_shape(rule, constants, **options)
    assert len(calls) < 200
    constants["amount_c"] = 7
    assert not sc._formula_has_printed_arithmetic_shape(rule, constants, **options)


# The second outside review.
@pytest.mark.parametrize(
    "text,formula",
    [
        ("The pay is annual salary ÷ 52.", "annual_salary[grade] / 52"),
        ("The pay is annual salary ÷ 52.", "pay_scale[grade] / 52"),
        (LEVY, "full_levy[band] * weeks_flown / 52"),
    ],
)
def test_table_lookup_counts_as_its_operand(text, formula):
    assert matches(text, formula)
    assert not matches(text, formula.replace("/ 52", "* 52"))
    assert not matches(text, f"{formula} * 2")


@pytest.mark.parametrize(
    "printed,other",
    [
        ("weekly_periods", "weekly_periods_2025"),
        ("children", "children_18"),
        ("amount_b", "amount_b_2020"),
        ("amount_b", "amount_2_b"),
    ],
)
def test_number_in_a_name_counts(printed, other):
    assert not matches(PLAIN, RIGHT.replace(printed, other))


def test_two_names_for_one_operand():
    text = "The levy is rate × days + days ÷ 52."
    assert matches(text, "rate * days + days / 52")
    assert not matches(text, "rate * days + number_of_days / 52")
    assert not matches(PLAIN, RIGHT.replace("3)", "3 + number_of_children - children)"))


def test_exact_name_comes_first():
    text = "The levy is A × (B − C) ÷ 52, where B is the C total."
    names = {"rate": "", "days": "the number of rates"}
    assert sc._linked_printed_names(names, ["rate"]) == {"rate": "rate"}
    assert sc._whole_printed_formula(text) is None


@pytest.mark.parametrize(
    "extra",
    [
        " * (children - 3) / (children - 3)",
        " * (3 - children) / (3 - children)",
        " * amount_a / amount_a",
        " / (1 / weekly_periods) / weekly_periods",
        " * (children - children) / (children - children)",
    ],
)
def test_new_divisor_could_be_zero(extra):
    assert not matches(PLAIN, RIGHT + extra)


def test_divisor_that_the_text_prints_stays_free():
    text = "The levy is A × (B − C) ÷ (D × E)."
    assert matches(text, "a / d * (b - c) / e")
    assert matches(text, "a * (b - c) / (e * d)")
    assert not matches(text, "a * (b - c) / (d * e) * b / b")
    # A constant that isn't zero can't make a new gap.
    assert matches(LEVY, "full_levy * weeks_flown / year", {"year": 52})


FACTORS = ("basic rate", "paid hours", "loading factor", "zone factor", "daily units")


def test_five_names_that_match_nothing_are_still_compared():
    text = f"The levy is {' × '.join(FACTORS)} ÷ 52."
    assert matches(text, "v * w * x * y * z / 52")
    for wrong in ("v*w*x*y*z*52", "v*w*x*y/z/52", "v*w*x*y*z/52*2", "v*w*x*y/52"):
        assert not matches(text, wrong)
    assert not matches(text, "u * v * w * x * y * z / 52")


def test_search_that_gets_too_large_does_what_it_did_before(monkeypatch):
    text = f"The levy is {' × '.join(FACTORS)} ÷ 52."
    monkeypatch.setattr(sc, "_PRINTED_BINDING_LIMIT", 100)
    assert matches(text, "v * w * x * y * z * 52")
    # Names that match leave little to search.
    named = " * ".join(name.replace(" ", "_") for name in FACTORS)
    assert not matches(text, f"{named} * 52")


def test_piece_that_the_older_reader_takes_from_elsewhere_keeps_its_demand():
    formula = "the levy is amount A × weekly periods × tax rate ÷ 52."
    assert sc._whole_printed_formula(f"Under rule 9, {formula}") is not None
    assert sc._whole_printed_formula(f"Under rule 40-18-2, {formula}") is None


@pytest.mark.parametrize(
    "text,rule,right",
    [
        # No new gap: B or C + D is zero only where the printed divisor is.
        ("The levy is A ÷ (B × C + B × D).", "a / (b * (c + d))", True),
        ("The levy is A ÷ (B × C + B × D).", "a * 2 / (2 * b * c + b * 2 * d)", True),
        ("The levy is A ÷ (B × C + B × D).", "a * c / (b * c * (c + d))", False),
        ("The levy is A × B ÷ C.", "a * c * b / (c * c)", True),
        ("The levy is A × B ÷ C.", "a * c * b / (-(c * c)) * (-1)", True),
        ("The levy is A × B ÷ C.", "a * (b / c / c) / (1 / c)", True),
        ("The levy is A × B ÷ C.", "a * b * b / (b * c)", False),
        ("The levy is A × B ÷ (C − D).", "-a * b / (d - c)", True),
        ("The levy is A × B ÷ C.", "a * b * (2 - 2) / (2 - 2) / c", False),
    ],
)
def test_divisor_is_zero_only_where_the_printed_one_is(text, rule, right):
    assert matches(text, rule) is right


@pytest.mark.parametrize("value", [0, 780])
def test_constant_that_is_zero_is_no_new_divisor(value):
    definition = f"\nIn the formula,—\n(a) full levy is ${value}."
    rule = f"{SHARE} * full_levy / full_levy"
    assert levy_shape(rule, {"full_levy": value}, definition) is (value != 0)


def test_table_lookup_is_refused_where_every_name_is_checked():
    # Nothing here compares a cell with the amount that the text states.
    assert not matches(PLAIN, RIGHT.replace("amount_b", "amount_b[band]"))


def test_more_names_than_places_need_no_search():
    # A search would take hours.
    options = [[(f"place {n}", n) for n in range(15)]] * 16
    assert list(sc._printed_bindings(options)) == []


def test_text_in_a_rule_is_no_operand():
    assert not matches(LEVY, f"{SHARE} * 'text'")


# The third outside review.
@pytest.mark.parametrize(
    "other",
    [
        "children_of_children",
        "child_of_child",
        "children_children",
        "number_of_number_of_children",
        "count_of_children",
        "total_children",
    ],
)
def test_nothing_else_is_taken_out_of_a_name(other):
    assert matches(PLAIN, RIGHT.replace("children", "number_of_children"))
    assert not matches(PLAIN, RIGHT.replace("children", other))
    assert not matches(PLAIN, RIGHT.replace("amount_b", "b_amount"))


@pytest.mark.parametrize(
    "text,formula",
    [
        ("The levy is (prior salary) ÷ salary.", "salary[prior] / salary[current]"),
        (
            "The levy is (prior salary − salary) ÷ 52.",
            "(salary[prior] - salary[current]) / 52",
        ),
        ("The levy is (prior salary) ÷ salary.", "salary[prior] / salary"),
    ],
)
def test_table_that_stands_twice_is_left_to_the_older_check(text, formula):
    assert matches(text, formula)


def test_known_gap_a_sentence_after_the_definitions_hides_a_stated_value():
    definition = "\nIn the formula,—\n(a) full levy is $780."
    assert not levy_shape(SHARE, {"full_levy": 53}, definition)
    # The reader doesn't know the last sentence, so it takes no value from the
    # source, and a constant may stand for any name, as before.
    more = f"{definition}\n3\nThe tax is payable annually."
    assert levy_shape(SHARE, {"full_levy": 53}, more)


def test_divisor_that_is_a_plain_number():
    text = "The pay is annual salary ÷ 52."
    assert matches(text, "annual_salary / 52 * (52 - 1) / (52 - 1)")
    assert matches(text, "annual_salary / year * (year - 1) / (year - 1)", {"year": 52})
    assert not matches(text, "annual_salary / 52 * (52 - 52) / (52 - 52)")


def test_older_piece_after_the_formula_keeps_its_demand():
    # The older reader takes "day-to-day" for two subtractions.
    text = (
        "The levy is amount A × weekly periods × tax rate ÷ 52 "
        "where tax rate is the {} rate."
    )
    assert sc._whole_printed_formula(text.format("daily")) is not None
    assert sc._whole_printed_formula(text.format("day-to-day")) is None


@pytest.mark.parametrize(
    "text",
    [
        "The doubled levy is A × B ÷ 52.",
        "The levy/charge is A × B ÷ 52.",
        "The levy ÷ 12 is A × B ÷ 52.",
        "The levy is weekly rate doubled × days ÷ 52.",
        "Der Betrag is Grundbetrag × doppelte Tage ÷ 52.",
        "The levy is A × weekly periods Kite levy rates ÷ 52.",
        "The levy is A × B ÷ 52 # credit",
        "The levy is − A × B ÷ 52.",
        "The levy is A × class ÷ 52.",
    ],
)
def test_operation_around_or_inside_a_name(text):
    assert sc._whole_printed_formula("The levy is A × B ÷ 52.") is not None
    assert sc._whole_printed_formula(text) is None


def test_printed_number_of_and_thousands():
    text = "The levy is number of children × 1,200 ÷ number of weeks."
    assert matches(text, "children * 1200 / weeks")
    assert not matches(text, "weeks * 1200 / children")
    text = "The levy is A × 1,200 ÷ (number of children + 1)."
    assert matches(text, "a * 1200 / (children + 1)")
    assert not matches(text, "a * 1.2 / (children + 1)")


# The fourth outside review.
@pytest.mark.parametrize(
    "rule,constants",
    [
        ("annual_salary / (weeks * year)", {"year": 52}),
        ("annual_salary / (weeks * 52)", {}),
        ("annual_salary / weeks / year", {"year": 52}),
    ],
)
def test_named_constant_in_a_mixed_divisor(rule, constants):
    text = "The levy is annual salary ÷ weeks ÷ 52."
    assert matches(text, rule, constants)
    assert not matches(text, f"{rule} * bonus / bonus", constants)
    assert not matches(text, rule.replace("weeks", "(weeks * weeks)"), constants)


@pytest.mark.parametrize(
    "text,right,wrong",
    [
        (
            "The levy is weekly rate ÷ weekly rates.",
            "weekly_rate / weekly_rates",
            "weekly_rates / weekly_rate",
        ),
        (
            "The levy is children ÷ number of children.",
            "children / number_of_children",
            "number_of_children / children",
        ),
    ],
)
def test_two_printed_names_that_look_alike(text, right, wrong):
    assert matches(text, right)
    assert not matches(text, wrong)


@pytest.mark.parametrize(
    "printed,other",
    [
        ("weekly_periods", "weeklys_periods"),
        ("weekly_periods", "weekly_period"),
        ("children", "childrens"),
        ("children", "child"),
        ("gas", "ga"),
    ],
)
def test_plural_is_another_name(printed, other):
    text = PLAIN.replace("children", "gas") if printed == "gas" else PLAIN
    rule = RIGHT.replace("children", "gas") if printed == "gas" else RIGHT
    assert matches(text, rule)
    assert not matches(text, rule.replace(printed, other))


@pytest.mark.parametrize(
    "lead,sentence",
    [
        (
            "The kite levy for a season is",
            "For 2027 only,\nthe kite levy must be rounded up to a whole dollar.",
        ),
        (
            "The result is",
            "The late fee is $5.\nThe result must be rounded up to a whole dollar.",
        ),
        ("The kite levy is", "The kite levy must be rounded up to a whole dollar."),
        ("The roundtrip levy is", ""),
    ],
)
@pytest.mark.parametrize("function", ["ceil", "floor"])
def test_rounded_formula_stays_refused_where_it_was(lead, sentence, function):
    text = f"{lead} {PRINTED}."
    options = {"printed_text": text, "raw_text": text}
    source = f"{text}\n{sentence}"
    shape = sc._formula_has_printed_arithmetic_shape
    assert shape(RIGHT, {}, **options, source_text=source)
    assert not shape(f"{function}({RIGHT})", {}, **options, source_text=source)
    # Where no shape was asked for, rounding is no matter of this check, as before.
    assert matches(LEVY, f"{function}({SHARE})")
    assert not matches(LEVY, f"{function}({SHARE} * 2)")


def test_formula_on_two_lines_inside_brackets():
    text = PLAIN.replace("amount A + ", "amount A +\n")
    assert text != PLAIN
    assert matches(text, RIGHT)
    assert not matches(text, WRONG["no division"])
    assert sc._whole_printed_formula("The levy is A × B +\nC ÷ 52.") is None


def test_boolean_is_no_number():
    text = "The levy is A × 1 ÷ days."
    options = {"printed_text": text, "raw_text": text, "source_text": text}
    shape = sc._formula_has_printed_arithmetic_shape
    assert shape("a * 1 / days", {}, **options)
    assert not shape("a * True / days", {}, **options)
