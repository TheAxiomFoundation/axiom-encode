"""A pair from an ended version counts only while the last version keeps its effect.

Made-up law and rules (#2840). A rule that drops an exception in its last
version passed on a pair of cases from the version before.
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
    "second",
    [
        "is_resident",
        "true",
        f"is_resident or {CONFINED}",
        f"if {CONFINED}: is_resident else: false",
    ],
)
def test_a_dropped_or_reversed_exception_is_refused(second):
    finding = pair_finding(LAW, {"entitled": _versions(RIGHT, second)}, _pair("2021"))
    assert f"switches `{CONFINED}` lies in an ended version" in finding
    assert f"the version from {SECOND}" in finding


@pytest.mark.parametrize(
    ("first", "second", "day"),
    [
        (RIGHT, RIGHT, "2021"),
        (RIGHT, f"is_resident and not {CONFINED}", "2021"),
        (RIGHT, RIGHT, "2026"),
        # The first version may have lacked the exception.
        ("is_resident", RIGHT, "2026"),
    ],
)
def test_a_pair_counts_while_the_last_version_keeps_the_exception(first, second, day):
    assert pair_finding(LAW, {"entitled": _versions(first, second)}, _pair(day)) is None


def test_a_last_version_that_quotes_another_sentence_leaves_the_old_pair():
    other = "From 2026 every resident is entitled to the supplement."
    rules = {"entitled": _versions(RIGHT, "is_resident", quote=other)}
    assert pair_finding(f"{LAW}\n\n{other}", rules, _pair("2021")) is None
    # Part of the same sentence is the same sentence.
    part = "A resident is entitled to the supplement"
    rules = {"entitled": _versions(RIGHT, "is_resident", quote=part)}
    assert pair_finding(LAW, rules, _pair("2021"))


@pytest.mark.parametrize(
    ("second", "refused"), [("false", True), (CONFINED, False), (f"not {CONFINED}", True)]
)  # fmt: skip
def test_a_helper_that_drops_the_exception_is_refused(second, refused):
    helper = "confined_to_public_institution_bar"
    rules = {
        helper: _versions(CONFINED, second),
        "entitled": f"is_resident and not {helper}",
    }
    cases = [
        (day, facts, {**out, helper: facts[CONFINED]})
        for day, facts, out in _pair("2021")
    ]
    assert bool(pair_finding(LAW, rules, cases)) is refused


@pytest.mark.parametrize(
    ("second", "refused"),
    [
        (f"if {CONFINED}: 0 else: 60", False),
        (f"if {CONFINED}: 60 else: 60", True),
        (f"if {CONFINED}: 60 else: 0", True),
    ],
)
def test_an_amount_keeps_its_exception(second, refused):
    rules = {"supplement": _versions(f"if {CONFINED}: 0 else: 50", second)}
    cases = _pair("2021", "supplement", (50, 0))
    assert bool(pair_finding(LAW, rules, cases)) is refused


@pytest.mark.parametrize(
    ("second", "refused"),
    [("not (income > 1200)", False), ("true", True), ("income > 1200", True)],
)
def test_a_new_limit_keeps_the_pair_at_the_old_limit(second, refused):
    law = "A person is entitled to the supplement unless the income of the person exceeds $1,000."
    rules = {"entitled": _versions("not (income > 1000)", second, law)}
    cases = [("2021", {"income": n}, {"entitled": n <= 1000}) for n in (1000, 1001)]
    assert bool(pair_finding(law, rules, cases)) is refused
