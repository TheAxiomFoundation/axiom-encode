"""A pair from an ended version counts only while the last version keeps its effect.

Made-up law and rules (#2840).
"""

from __future__ import annotations

import pytest

from tests.pair_cases import pair_finding

LAW = (
    "A resident is entitled to the supplement unless the resident is confined "
    "to a public institution."
)
CONFINED = "is_confined_to_public_institution"
RIGHT = f"if {CONFINED}: false else: is_resident"
SECOND = "2026-01-01"


def _versions(first, second, law=LAW, quote=None):
    return [("2020-01-01", first, law), (SECOND, second, quote or law)]


def _pair(day, output="entitled", values=(True, False)):
    return [
        (day, {"is_resident": True, CONFINED: confined}, {output: value})
        for confined, value in zip((False, True), values, strict=True)
    ]


@pytest.mark.parametrize(
    ("first", "second", "day", "refused"),
    [
        (RIGHT, RIGHT, "2021", False),
        (RIGHT, f"is_resident and not {CONFINED}", "2021", False),
        ("is_resident", RIGHT, "2026", False),
        (RIGHT, "is_resident", "2021", True),
        (RIGHT, f"if {CONFINED}: is_resident else: false", "2021", True),
    ],
)
def test_the_last_version_keeps_the_exception_of_the_pair(first, second, day, refused):
    finding = pair_finding(LAW, {"entitled": _versions(first, second)}, _pair(day))
    note = f"the same effect for it on {SECOND}"
    assert note in finding if refused else finding is None


CHANGE = "From 2026 every resident is entitled to the supplement."
UNTIL = LAW.replace("unless", "unless, before January 1, 2026,")


@pytest.mark.parametrize(
    ("law", "quote", "refused"),
    [
        (f"{LAW}\n\n{CHANGE}", CHANGE, False),
        (LAW, "A resident is entitled to the supplement", True),
        (UNTIL, UNTIL, False),
    ],
)  # fmt: skip
def test_a_dropped_exception_needs_a_text_that_drops_it(law, quote, refused):
    rules = {"entitled": _versions(RIGHT, "is_resident", law, quote)}
    assert bool(pair_finding(law, rules, _pair("2021"))) is refused


BAR = "confined_to_public_institution_bar"


KEEP = f"is_resident and not {BAR}"


@pytest.mark.parametrize(
    ("versions", "second", "refused"),
    [
        ([], "false", True),
        ([], CONFINED, False),
        # A helper's version after the main rule left the sentence says nothing.
        ([("2024-01-01", "is_resident", CHANGE)], "false", False),
    ],
)
def test_a_helper_that_drops_the_exception_is_refused(versions, second, refused):
    entitled = [("2020-01-01", KEEP, LAW), *versions]
    rules = {BAR: _versions(CONFINED, second), "entitled": entitled}
    cases = [
        (d, facts, {**out, BAR: facts[CONFINED]}) for d, facts, out in _pair("2021")
    ]
    assert bool(pair_finding(f"{LAW}\n\n{CHANGE}", rules, cases)) is refused


@pytest.mark.parametrize(
    ("confined", "other", "refused"), [(0, 60, False), (60, 60, True), (60, 0, True)]
)
def test_an_amount_keeps_its_exception(confined, other, refused):
    cases = _pair("2021", "supplement", (50, 0))
    second = f"if {CONFINED}: {confined} else: {other}"
    rules = {"supplement": _versions(f"if {CONFINED}: 0 else: 50", second)}
    assert bool(pair_finding(LAW, rules, cases)) is refused
    # The same amounts as parameters of a rule that has one version.
    rules = {
        "confined_amount": _versions("0", str(confined)),
        "other_amount": _versions("50", str(other)),
        "supplement": f"if {CONFINED}: confined_amount else: other_amount",
    }
    assert bool(pair_finding(LAW, rules, cases)) is refused


LIMIT = "The supplement is $50, except that it is zero if the income exceeds $1,000."


@pytest.mark.parametrize(
    ("second", "refused"),
    [
        ("if income > 1200: 0 else: 60", False),
        ("if income <= 1200: 60 else: 0", False),
        ("if income > 1000: 50 else: 50", True),
        ("if income > 1200: 50 else: 0", True),
    ],
)
def test_a_new_limit_keeps_the_pair_at_the_old_limit(second, refused):
    rules = {"supplement": _versions("if income > 1000: 0 else: 50", second, LIMIT)}
    cases = [
        ("2021", {"income": income}, {"supplement": amount})
        for income, amount in ((1000, 50), (1001, 0))
    ]
    assert bool(pair_finding(LIMIT, rules, cases)) is refused
