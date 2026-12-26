"""How a formula uses the names it reads: kind, unit, whose record, direction."""

from __future__ import annotations

import pytest

from axiom_encode.program_formula_use import (
    MONEY,
    NUMBER,
    SAME,
    TURNED,
    UNCLEAR,
    YES_NO,
    Measure,
    asks_for_a_member,
    formula_uses,
    measure_of,
    misfit,
)

USD = Measure(MONEY, "USD")
KNOWN = {
    "limit": USD,
    "rate": Measure(NUMBER),
    "size": Measure(NUMBER),
    "table": USD,
}


def _uses(formula: str, result: Measure | None = USD):
    found = formula_uses(formula, result, KNOWN.get)
    assert found is not None
    return found


def _one(formula: str, result: Measure | None = USD):
    [use] = [use for use in _uses(formula, result) if use.name == "x"]
    return use


@pytest.mark.parametrize(
    ("formula", "result", "needs"),
    [
        ("x", USD, USD),
        ("x", Measure(YES_NO), Measure(YES_NO)),
        ("limit - x", None, USD),
        ("max(0, x - limit)", None, USD),
        ("if size > 3: x else: limit", USD, USD),
        ("x <= limit", Measure(YES_NO), USD),
        ("rate * x", USD, USD),
        ("limit * x", USD, Measure(NUMBER)),
        ("x / size", USD, USD),
        ("table[x]", USD, Measure(NUMBER)),
        ("if x: limit else: 0", USD, Measure(YES_NO)),
        ("not x", Measure(YES_NO), Measure(YES_NO)),
        ("x == true", Measure(YES_NO), Measure(YES_NO)),
        ("min(x, limit)", None, USD),
        ("sum(members.x)", USD, USD),
        ("sum_where(members, x, y)", USD, USD),
        # The formula does not show what the name is.
        ("rate * x", Measure(NUMBER), None),
        ("x > 0", Measure(YES_NO), None),
        ("other * x", USD, None),
    ],
)
def test_what_a_formula_needs(formula, result, needs) -> None:
    assert _one(formula, result).needs == needs


@pytest.mark.parametrize(
    ("formula", "members_of"),
    [
        ("x", None),
        ("count_where(members, x) > 0", "members"),
        ("sum(members.x)", "members"),
        ("sum_where(members, x, y)", "members"),
        ("if x: count_where(members, y) else: 0", None),
    ],
)
def test_whose_record_a_name_is_read_on(formula, members_of) -> None:
    assert _one(formula, None).members_of == members_of


@pytest.mark.parametrize(
    ("formula", "polarity"),
    [
        ("x and y", SAME),
        ("y or x", SAME),
        ("not x", TURNED),
        ("not (y and not x)", SAME),
        ("x == false", TURNED),
        ("x != true", TURNED),
        ("count_where(members, x) > 0", SAME),
        ("count_where(members, x) < 1", TURNED),
        ("0 == count_where(members, x)", UNCLEAR),
        ("if x: y else: false", SAME),
        ("if x: false else: y", TURNED),
        ("if x: y else: z", UNCLEAR),
        # A comment and a text are not code.
        ("x  # not x", SAME),
    ],
)
def test_the_direction_of_a_read(formula, polarity) -> None:
    assert _one(formula, Measure(YES_NO)).polarity == polarity


def test_a_formula_that_does_not_parse_has_no_answer() -> None:
    assert formula_uses("((", USD, KNOWN.get) is None
    assert formula_uses("", USD, KNOWN.get) is None


@pytest.mark.parametrize(
    ("needed", "found", "fits"),
    [
        (None, None, True),
        (USD, USD, True),
        (USD, Measure(MONEY, "EUR"), False),
        # An amount that states no unit could be cents.
        (USD, Measure(MONEY), False),
        (Measure(MONEY), USD, True),
        (USD, Measure(YES_NO), False),
        (USD, None, False),
        (Measure(NUMBER), Measure(NUMBER, "years"), True),
        (Measure(NUMBER, "months"), Measure(NUMBER, "years"), False),
        (Measure(NUMBER, "years"), Measure(NUMBER), True),
    ],
)
def test_whether_a_value_is_what_a_formula_needs(needed, found, fits) -> None:
    assert (misfit(needed, found) is None) is fits


def test_the_measure_of_a_declared_type() -> None:
    assert measure_of("Judgment", None) == Measure(YES_NO)
    assert measure_of("Boolean", None) == Measure(YES_NO)
    assert measure_of("Money", "USD") == USD
    assert measure_of("Rate", None) == measure_of("Count", None) == Measure(NUMBER)
    assert measure_of(None, "USD") is None


@pytest.mark.parametrize(
    ("formula", "asks"),
    [
        ("count_where(members, x) > 0", True),
        ("0 < count_where(members, x)", True),
        ("len(members) >= 1", True),
        ("y and count_where(members, x) > 0", True),
        ("y or count_where(members, x) > 0", False),
        ("count_where(members, x) == 0", False),
        ("count_where(members, x) >= 0", False),
        ("x", False),
        ("((", False),
    ],
)
def test_a_formula_that_says_no_about_nobody(formula, asks) -> None:
    assert asks_for_a_member(formula) is asks
