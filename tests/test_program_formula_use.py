"""How a formula uses the names it reads: kind, unit, whose record."""

from __future__ import annotations

import pytest

from axiom_encode.program_formula_use import (
    MONEY,
    NUMBER,
    YES_NO,
    Measure,
    formula_names,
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


def test_a_formula_that_does_not_parse_has_no_answer() -> None:
    assert formula_uses("((", USD, KNOWN.get) is None
    assert formula_uses("", USD, KNOWN.get) is None


@pytest.mark.parametrize(
    "deep",
    ["(" * 151 + "x" + ")" * 151, "-" * 21 + "x", "not " * 21 + "x"],
    ids=["brackets", "minus", "not"],
)
def test_a_formula_that_is_too_deep_has_no_answer(deep) -> None:
    assert formula_names(deep) is None
    assert formula_uses(deep, USD, KNOWN.get) is None


def test_the_deepest_formula_that_is_read() -> None:
    assert formula_names("(" * 150 + "x" + ")" * 150) == {"x"}
    assert formula_names("-" * 20 + "x") == {"x"}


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
    ("formula", "names"),
    [
        ("part + 1  # part (see page 3)", {"part"}),
        ("part + 1  # more (see page 3)", {"part"}),
        ('part == "more"', {"part"}),
        ("max(0, part) + max", {"part", "max"}),
        ("sum(members.pay) + len(others)", {"members", "pay", "others"}),
        ("len(members.pay) + part", {"members", "part"}),
        ("len(members.pay) + sum(members.pay)", {"members", "pay"}),
        ("count_where(members, passes) > least", {"members", "passes", "least"}),
        ("if yes: one else: table[two]", {"yes", "one", "table", "two"}),
        ("((", None),
    ],
)
def test_the_names_that_a_formula_reads(formula, names) -> None:
    assert formula_names(formula) == names


def test_a_formula_with_an_unknown_part_has_no_names() -> None:
    # A number that is too large for the tree is a part that nobody can read.
    formula = "asked + 1" + "0" * 400
    assert formula_names("asked + 1") == {"asked"}
    assert formula_names(formula) is None
