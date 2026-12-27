"""A rounding that depends on whether a calculated amount ends in cents.

"If 30% of the household's net income ends in cents, the value is rounded up" is
no condition on a fact: the cents follow from net income. The check asks for two
cases of the amount, one with cents and one in whole dollars, and refuses a rule
that rounds another amount, another way, or on the word of an input.
"""

from __future__ import annotations

import math
from decimal import Decimal

import pytest
import yaml

from axiom_encode.checks import ValidationIssue
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.cents_condition import (
    cents_rounding,
    forbids_rounding_a_share,
)
from tests.scaling import assert_linear_growth, lowest_work

ALLOTMENT = (
    "The household's monthly allotment will be equal to $546 reduced by 30% of the "
    "household's net monthly income."
)
IF_CENTS = (
    "If 30% of the household's net income ends in cents, the value is rounded up to "
    "the nearest dollar."
)
REGULATION = ("us-zz/regulation/title-9/chapter-3/3.03", "us-zz:regulations/9/3/3.03")
MANUAL = ("us-zz/manual/snap/allotment", "us-zz:policies/snap/allotment")
INCOMES = ("0", "100", "101", "99.99", "333.33", "900", "2000")
NET = "household_net_income"
SHARE = "net_income_share"
ROUNDED = "rounded_net_income_share"
AMOUNT = "household_monthly_allotment"


def _share(income: Decimal) -> Decimal:
    return income * Decimal("0.3")


def _up(value: Decimal) -> Decimal:
    return Decimal(math.ceil(value))


def _down(value: Decimal) -> Decimal:
    return Decimal(math.floor(value))


def _less(share: Decimal) -> Decimal:
    return max(Decimal(0), 546 - share)


def _number(value: object) -> object:
    if not isinstance(value, Decimal):
        return value
    return int(value) if value == int(value) else float(value)


def _findings(
    rules: dict[str, tuple[str, object]],
    *,
    source: str = f"{ALLOTMENT} {IF_CENTS}",
    page: tuple[str, str] = REGULATION,
    incomes: tuple[str, ...] = INCOMES,
    facts: dict[str, tuple[str, tuple[object, ...]]] | None = None,
    places: dict[str, str] | None = None,
) -> list[ValidationIssue]:
    """Findings on pairs and rounding; a rule is its formula and what it yields.

    `places` names the paragraph of a rule that stands below the page itself.
    """

    citation, module = page
    facts = facts or {}

    def rule(name: str, formula: str, **fields: object) -> dict[str, object]:
        return {
            "name": name,
            **fields,
            "source": citation + (places or {}).get(name, ""),
            "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        }

    derived = {"kind": "derived", "entity": "Household", "period": "Month"}
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {
                    "name": name,
                    "entity": "Household",
                    "period": "Month",
                    "dtype": dtype,
                }
                for name, dtype in {
                    NET: "Money",
                    **{name: dtype for name, (dtype, _values) in facts.items()},
                }.items()
            ],
            "rules": [
                rule("maximum_allotment", "546", kind="parameter", dtype="Money"),
                rule("share_rate", "0.30", kind="parameter", dtype="Rate"),
                *(
                    rule(
                        name,
                        formula,
                        **derived,
                        dtype="Judgment" if name.startswith("whether_") else "Money",
                    )
                    for name, (formula, _result) in rules.items()
                ),
            ],
        },
        sort_keys=False,
    )
    cases = []
    for index, income in enumerate(incomes):
        given = {name: values[index] for name, (_dtype, values) in facts.items()}
        cases.append(
            {
                "name": f"income {income} ({index})",
                "period": "2026-08",
                "input": {
                    f"{module}#input.{name}": value
                    for name, value in {
                        NET: _number(Decimal(income)),
                        **given,
                    }.items()
                },
                "output": {
                    f"{module}#{name}": _number(result(Decimal(income), **given))
                    for name, (_formula, result) in rules.items()
                },
            }
        )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    wanted = {
        sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id,
        sc.CHECK_TESTS_ROUNDING_FORMULA_ABSENT.id,
        sc.CHECK_TESTS_ROUNDING_UNWITNESSED.id,
    }
    return [
        issue
        for issue in analysis.issues
        if isinstance(issue, ValidationIssue) and issue.check in wanted
    ]


ALLOTMENT_RULE = (
    f"max(0, maximum_allotment - {ROUNDED})",
    lambda income, **_facts: _less(_up(_share(income))),
)
SHARE_RULE = (f"share_rate * {NET}", lambda income, **_facts: _share(income))
ROUNDED_AMOUNT = (lambda income, **_facts: _up(_share(income)),)
RIGHT = {
    "in the allotment": {
        AMOUNT: (
            f"max(0, maximum_allotment - ceil(share_rate * {NET}))",
            ALLOTMENT_RULE[1],
        )
    },
    "a rule of its own": {
        ROUNDED: (f"ceil(share_rate * {NET})", *ROUNDED_AMOUNT),
        AMOUNT: ALLOTMENT_RULE,
    },
    "the share as a rule": {
        SHARE: SHARE_RULE,
        ROUNDED: (f"ceil({SHARE})", *ROUNDED_AMOUNT),
        AMOUNT: ALLOTMENT_RULE,
    },
    "a comparison": {
        SHARE: SHARE_RULE,
        ROUNDED: (
            f"if {SHARE} > floor({SHARE}): ceil({SHARE}) else: {SHARE}",
            *ROUNDED_AMOUNT,
        ),
        AMOUNT: ALLOTMENT_RULE,
    },
    "a comparison as a yes/no rule": {
        SHARE: SHARE_RULE,
        "whether_the_share_has_cents": (
            f"{SHARE} > floor({SHARE})",
            lambda income, **_facts: _share(income) != _down(_share(income)),
        ),
        ROUNDED: (
            f"if whether_the_share_has_cents: ceil({SHARE}) else: {SHARE}",
            *ROUNDED_AMOUNT,
        ),
        AMOUNT: ALLOTMENT_RULE,
    },
}


def _two(formula: str, result) -> dict[str, tuple[str, object]]:
    return {
        ROUNDED: (formula, lambda income, **_facts: result(income)),
        AMOUNT: (ALLOTMENT_RULE[0], lambda income, **_facts: _less(result(income))),
    }


WRONG = {
    "not rounded": _two(SHARE_RULE[0], _share),
    "rounded down": _two(f"floor(share_rate * {NET})", lambda x: _down(_share(x))),
    "rounded to the nearest": _two(
        f"floor(share_rate * {NET} + 0.5)", lambda x: _down(_share(x) + Decimal("0.5"))
    ),
    "always a dollar more": _two(
        f"floor(share_rate * {NET}) + 1", lambda x: _down(_share(x)) + 1
    ),
    "income rounded up before the 30%": _two(
        f"share_rate * ceil({NET})", lambda x: _share(_up(x))
    ),
    "income rounded down before the 30%": _two(
        f"ceil(share_rate * floor({NET}))", lambda x: _up(_share(_down(x)))
    ),
    "income rounded down in a rule of its own": {
        "whole_net_income": (f"floor({NET})", lambda income, **_facts: _down(income)),
        **_two("ceil(share_rate * whole_net_income)", lambda x: _up(_share(_down(x)))),
    },
    "the allotment rounded up": {
        AMOUNT: (
            f"max(0, ceil(maximum_allotment - share_rate * {NET}))",
            lambda income, **_facts: max(Decimal(0), _up(546 - _share(income))),
        )
    },
    "the allotment with the cents beside the rounded share": {
        SHARE: SHARE_RULE,
        ROUNDED: (f"ceil({SHARE})", *ROUNDED_AMOUNT),
        AMOUNT: (
            f"max(0, maximum_allotment - {SHARE})",
            lambda income, **_facts: _less(_share(income)),
        ),
    },
}


@pytest.mark.parametrize("page", [REGULATION, MANUAL], ids=["regulation", "manual"])
@pytest.mark.parametrize("name", RIGHT)
def test_a_rule_that_rounds_the_share_up_is_accepted(name, page) -> None:
    assert _findings(RIGHT[name], page=page) == []


@pytest.mark.parametrize("name", WRONG)
def test_a_rule_that_rounds_anything_else_is_refused(name) -> None:
    assert _findings(WRONG[name])


@pytest.mark.parametrize(
    "name", [name for name in WRONG if "beside the rounded share" not in name]
)
def test_the_same_in_a_manual(name) -> None:
    assert _findings(WRONG[name], page=MANUAL)


@pytest.mark.parametrize("name", RIGHT)
@pytest.mark.parametrize(
    "incomes",
    [("0", "100", "900", "2000"), ("101", "99.99", "333.33")],
    ids=["whole dollars only", "cents only"],
)
def test_both_cases_are_needed(name, incomes) -> None:
    assert _findings(RIGHT[name], incomes=incomes)


@pytest.mark.parametrize("incomes", [("101", "2000"), ("100", "2000.01")])
def test_an_allotment_of_zero_shows_nothing_about_the_rounding(incomes) -> None:
    assert _findings(RIGHT["in the allotment"], incomes=incomes)


@pytest.mark.parametrize(
    ("dtype", "selector", "values"),
    [
        ("Judgment", "the_share_has_cents", (True, False, False, True)),
        ("Judgment", "the_share_has_cents", (True, True, False, True)),
        ("Judgment", "the_share_has_cents", (True, True, True, True)),
        ("Integer", "the_share_has_cents == 1", (1, 0, 0, 1)),
    ],
)
def test_no_input_says_whether_the_share_has_cents(dtype, selector, values) -> None:
    def rounded(income: Decimal, the_share_has_cents: object) -> Decimal:
        share = _share(income)
        return _up(share) if the_share_has_cents else share

    rules = {
        SHARE: SHARE_RULE,
        ROUNDED: (f"if {selector}: ceil({SHARE}) else: {SHARE}", rounded),
        AMOUNT: (
            ALLOTMENT_RULE[0],
            lambda income, **facts: _less(rounded(income, **facts)),
        ),
    }
    assert _findings(
        rules,
        incomes=("101", "101", "100", "333.33"),
        facts={"the_share_has_cents": (dtype, values)},
    )


# The other printed forms, each with what its rule has to be.
SHARE_UP = {
    "Multiply": (
        "Multiply the net monthly income by 30 percent. Round the product up to the "
        "next dollar if it ends in cents. Subtract the result from the maximum "
        "allotment for the household size."
    ),
    "After multiplying": (
        "The household's monthly allotment shall be equal to $546 reduced by thirty "
        "per cent of the household's net monthly income. After multiplying the net "
        "income by thirty per cent, the branch shall round the product up if it ends "
        "in cents prior to subtracting that amount from the thrifty food plan."
    ),
}
REST_DOWN = (
    f"{ALLOTMENT} If 30 percent of the household's net income ends in cents, the "
    "Agency will round the allotment down to the nearest lower dollar."
)
ALLOTMENT_DOWN = {
    AMOUNT: (
        f"max(0, floor(maximum_allotment - share_rate * {NET}))",
        lambda income, **_facts: max(Decimal(0), _down(546 - _share(income))),
    )
}


@pytest.mark.parametrize("source", SHARE_UP.values(), ids=SHARE_UP)
def test_the_product_is_rounded_up(source) -> None:
    assert _findings(RIGHT["a rule of its own"], source=source) == []
    for name in ("rounded down", "rounded to the nearest", "the allotment rounded up"):
        assert _findings(WRONG[name], source=source)


@pytest.mark.parametrize("page", [REGULATION, MANUAL], ids=["regulation", "manual"])
def test_the_allotment_is_rounded_down(page) -> None:
    outside = {
        AMOUNT: (
            f"floor(max(0, maximum_allotment - share_rate * {NET}))",
            ALLOTMENT_DOWN[AMOUNT][1],
        )
    }
    assert _findings(ALLOTMENT_DOWN, source=REST_DOWN, page=page) == []
    assert _findings(outside, source=REST_DOWN, page=page) == []
    for name in ("rounded down", "not rounded", "the allotment rounded up"):
        assert _findings(WRONG[name], source=REST_DOWN, page=page)


# 7 CFR 273.10(e)(2)(ii)(A): the State agency chooses.
EITHER = (
    "The household's monthly allotment shall be equal to the maximum SNAP allotment "
    "for the household's size reduced by 30 percent of the household's net monthly "
    "income. If 30 percent of the household's net income ends in cents, the State "
    "agency shall round in one of the following ways:\n\n"
    "(1) The State agency shall round the 30 percent of net income up to the nearest "
    "higher dollar; or\n\n"
    "(2) The State agency shall not round the 30 percent of net income at all. "
    "Instead, after subtracting the 30 percent of net income from the appropriate "
    "Thrifty Food Plan, the State agency shall round the allotment down to the "
    "nearest lower dollar."
)
FIRST = "allotment_with_the_share_rounded_up"
SECOND = "allotment_rounded_down"
CHOICE = "state_agency_rounds_the_share_up"


def _chosen(first, second, first_formula: str, second_formula: str):
    def allotment(income: Decimal, **facts: object) -> Decimal:
        return first(income) if facts[CHOICE] else second(income)

    return {
        SHARE: SHARE_RULE,
        FIRST: (first_formula, lambda income, **_facts: first(income)),
        SECOND: (second_formula, lambda income, **_facts: second(income)),
        AMOUNT: (f"if {CHOICE}: {FIRST} else: {SECOND}", allotment),
    }


UP_FIRST = f"max(0, maximum_allotment - ceil({SHARE}))"
DOWN_LAST = f"max(0, floor(maximum_allotment - {SHARE}))"


def _first(income: Decimal) -> Decimal:
    return _less(_up(_share(income)))


@pytest.mark.parametrize(
    ("rules", "accepted"),
    [
        (_chosen(_first, _first, UP_FIRST, DOWN_LAST), True),
        # The first way rounds the share down.
        (
            _chosen(
                lambda income: _less(_down(_share(income))),
                _first,
                f"max(0, maximum_allotment - floor({SHARE}))",
                DOWN_LAST,
            ),
            False,
        ),
        # The second way keeps the cents.
        (
            _chosen(
                _first,
                lambda income: _less(_share(income)),
                UP_FIRST,
                f"max(0, maximum_allotment - {SHARE})",
            ),
            False,
        ),
        # The second way rounds the allotment up.
        (
            _chosen(
                _first,
                lambda income: max(Decimal(0), _up(546 - _share(income))),
                UP_FIRST,
                f"max(0, ceil(maximum_allotment - {SHARE}))",
            ),
            False,
        ),
    ],
    ids=["right", "share down", "cents kept", "allotment up"],
)
def test_the_agency_chooses_one_of_two_ways(rules, accepted) -> None:
    page = ("us/regulation/7/273/10/e/2/ii/A", "us:regulations/7-cfr/273/10/e/2/ii/A")
    incomes = ("100", "101", "333.33", "900")
    found = _findings(
        rules,
        source=EITHER,
        page=page,
        incomes=(*incomes, *incomes),
        facts={CHOICE: ("Judgment", (True,) * 4 + (False,) * 4)},
        places={FIRST: "(1)", SECOND: "(2)"},
    )
    assert (found == []) is accepted


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ("The State agency shall not round the 30 percent of net income at all.", True),
        ("(2) The agency must not round the 30% of net income at all;", True),
        ("The State agency shall not round the allotment.", False),
        ("The State agency shall not round the 30 percent of net income up.", False),
        ("The State agency shall round the 30 percent of net income up.", False),
    ],
)
def test_a_share_that_is_not_rounded_states_no_rounding(clause, expected) -> None:
    assert forbids_rounding_a_share(clause) is expected


def test_a_condition_on_a_fact_keeps_its_pair() -> None:
    source = (
        f"{ALLOTMENT} If the household includes a child, the value is rounded up to "
        "the nearest dollar."
    )
    found = _findings(RIGHT["a rule of its own"], source=source)
    assert sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id in {item.check for item in found}


SAID = "If 30 percent of the household's net income ends in cents,"


@pytest.mark.parametrize(
    ("clause", "before", "percent", "target"),
    [
        (IF_CENTS, "", "30%", "share up"),
        (
            f"{SAID} the State agency shall round in one of the following ways:",
            "",
            "30 percent",
            "either",
        ),
        (
            f"{SAID} the agency will round the allotment down to the nearest lower "
            "dollar.",
            "",
            "30 percent",
            "rest down",
        ),
        (
            "When 25% of gross income is not a whole dollar amount, the agency shall "
            "round it up to the next whole dollar.",
            "",
            "25%",
            "share up",
        ),
        (
            "After multiplying the net income by thirty per cent, the branch shall "
            "round the product up if it ends in cents prior to subtracting that amount "
            "from the thrifty food plan.",
            "",
            "thirty per cent",
            "share up",
        ),
        (
            "ii. Round the product up to the next dollar if it ends in 1 through 99 "
            "cents;",
            "i. Multiply the net monthly income by 30 percent; then ",
            "30 percent",
            "share up",
        ),
    ],
)
def test_the_printed_forms(clause, before, percent, target) -> None:
    form = cents_rounding(clause, before)

    assert form is not None
    assert (form.percent, form.target) == (percent, target)


@pytest.mark.parametrize(
    ("clause", "before"),
    [
        ("If the household includes a child, the value is rounded up.", ""),
        (f"{SAID} the household is not eligible.", ""),
        (f"{SAID} the utility allowance is rounded up to the nearest dollar.", ""),
        (f"{SAID} the value is rounded to the nearest dollar.", ""),
        (f"{SAID} the value is rounded down to the nearest dollar.", ""),
        (
            f"{SAID} the value is rounded up to the nearest dollar unless the "
            "household is new.",
            "",
        ),
        (
            "If the household is new and 30% of its net income ends in cents, the "
            "value is rounded up to the nearest dollar.",
            "",
        ),
        (
            "If 30% of net income ends in 50 through 99 cents, the value is rounded "
            "up to the nearest dollar.",
            "",
        ),
        (
            "Round the product up to the next dollar if it ends in cents.",
            "Multiply the hours by the wage. ",
        ),
        (
            "Round the product up to the next dollar if it ends in cents.",
            "Multiply net income by 30 percent. Add the shelter costs. ",
        ),
    ],
)
def test_other_sentences_are_read_as_before(clause, before) -> None:
    assert cents_rounding(clause, before) is None


@pytest.mark.parametrize(
    "line",
    [
        lambda run: f"If 30% of {'net ' * len(run)}ends",
        lambda run: f"Round {'the ' * len(run)}",
        lambda run: f"After multiplying {'a ' * len(run)}",
        lambda run: f"If{run}30% of",
    ],
)
def test_a_long_text_takes_linear_work(line) -> None:
    def work(size: int):
        text = line(" " * size)

        def check(found):
            assert found == [None] * 4

        return lowest_work(
            lambda: [cents_rounding(text, text) for _ in range(4)], check
        )

    assert_linear_growth(work(500), work(8_000), input_ratio=16)
