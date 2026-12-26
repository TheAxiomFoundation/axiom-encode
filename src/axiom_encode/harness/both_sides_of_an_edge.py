"""Ask for a case just across a printed edge, beside the one at the edge.

A case at exactly $500 shows what the rule gives there. It doesn't show that anything
changes: a rule with ``>`` where the law says "at least" passes if the expected value was
copied from it. The case across the edge has to come out differently, so the two together
hold the sign.

``missing_neighbour`` looks at an edge whose own case already counts
(``complete-source-unit:tests/boundary-unexercised``). It asks in one closed form and is
silent in every other case:

* the source prints the number with one phrase directly beside it
  (``edge_by_two_cases``), which says on which side the other case has to lie;
* a rule that the case at the edge asserts has one formula, and exactly one comparison in
  it reads the input: the plain input against a named amount or a number that is exactly
  the printed one on the date of the case;
* no case that asserts an output for this text gives the input a value on the other side
  at most one unit away;
* such a value can exist (``_can_exist``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

from . import edge_by_two_cases as two_cases
from . import formula_nodes as fn

#: "Just across" is at most one unit away: a dollar, a person, a day, a month. A
#: percentage given as a ratio (0.25) may be one percentage point away.
UNIT_STEP: Final = Fraction(1)
RATIO_STEP: Final = Fraction(1, 100)

_GROUP = (
    r"(?:household|family|assistance_unit|filing_unit|budget_unit|unit|group|couple)"
)
_PEOPLE = r"(?:members?|persons?|people|individuals?)"
#: A name that counts everybody in a household: nobody is in a household of 0.
_SIZE_OF_A_GROUP = re.compile(
    rf"(?:^|_)(?:{_GROUP}(?:_{_PEOPLE})?_(?:size|count|number)|"
    rf"(?:size|number)_(?:of_)?(?:{_PEOPLE}_)?(?:in_|of_)?(?:the_)?{_GROUP})(?:_|$)",
    re.IGNORECASE,
)
#: A year has 12 months, a day 24 hours: a 13th can be impossible.
_TIME_NAME = re.compile(
    r"(?:^|_)(?:hours?|days?|weeks?|months?|quarters?|years?)(?:_|$)", re.IGNORECASE
)
_FULL_TIMES: Final = frozenset(
    {4, 5, 7, 12, 24, 28, 29, 30, 31, 52, 53, 60, 90, 91, 92, 168, 360, 365, 366}
)


@dataclass(frozen=True)
class MissingNeighbour:
    """The input, its value at the edge and the side that no case tries."""

    rule_name: str
    input_name: str
    value: Fraction
    above: bool
    ratio: bool
    case_names: tuple[str, ...]

    def suggestion(self, dtype: str) -> str:
        """The nearest value across the edge that suits the input."""

        kind = dtype.strip().lower()
        if self.ratio:
            steps = (Fraction(1, 10_000),)
        elif kind == "money":
            steps = (Fraction(1, 100), UNIT_STEP)
        else:
            steps = (UNIT_STEP,)
        near = [
            self.value + step if self.above else self.value - step for step in steps
        ]
        return " or ".join(f"{float(value):.10g}" for value in near if value >= 0)


def _can_exist(name: str, number: Fraction, *, above: bool, ratio: bool) -> bool:
    """Whether the input can have a value just on that side of the number."""

    if above:
        # A share of more than 100 percent, a 13th month of a year.
        return not (
            (ratio and number >= 1)
            or (number in _FULL_TIMES and _TIME_NAME.search(name))
            or (number >= 1800 and _TIME_NAME.search(name))
        )
    if number <= 0 or (number >= 1800 and _TIME_NAME.search(name)):
        return False
    return ratio or number > 1 or _SIZE_OF_A_GROUP.search(name) is None


def _compared_input(
    rule: Mapping[str, Any],
    day: str,
    number: Fraction,
    rules: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """The one input that the rule compares with the number, if it has the form."""

    tree = two_cases._formula(rule)
    if tree is None:
        return None

    def is_limit(node: fn.Node) -> bool:
        if isinstance(node, fn.Num):
            return node.value == number
        if not isinstance(node, fn.Name):
            return False
        limit = rules.get(node.id, {})
        return (
            str(limit.get("kind") or "").strip() == "parameter"
            and two_cases._value_on(limit, day) == number
        )

    compares = [node for node in fn.walk(tree) if isinstance(node, fn.Compare)]
    found: list[str] = []
    for node in compares:
        sides = (node.left, *node.comparators)
        if not any(is_limit(side) for side in sides):
            continue
        plain = [side for side in sides if isinstance(side, fn.Name)]
        plain = [side for side in plain if side.id not in rules]
        if (
            len(sides) != 2
            or len(plain) != 1
            or node.ops[0] not in (">", ">=", "<", "<=")
        ):
            return None
        found.append(plain[0].id)
    if len(found) != 1:
        return None
    readers = sum(
        any(isinstance(part, fn.Name) and part.id == found[0] for part in fn.walk(node))
        for node in compares
    )
    return found[0] if readers == 1 else None


def missing_neighbour(
    text: str,
    start: int,
    value: float,
    *,
    at_edge: Iterable[tuple[str, Mapping[str, Any]]],
    cases: Sequence[Mapping[str, Any]],
    rules: Mapping[str, Mapping[str, Any]],
    key_names: Callable[[object], Collection[str]],
    day_of: Callable[[Mapping[str, Any]], str],
) -> MissingNeighbour | None:
    """The neighbour that no case tries, or ``None``.

    ``at_edge`` holds each rule and case that count at the edge printed at
    ``text[start:]``, ``cases`` every case that asserts an output for this text.
    """

    words = two_cases._sign_and_number(text, start)
    if words is None or words[1] != Fraction(str(value)):
        return None
    sign, number = words
    above = sign in (">", "<=")
    printed = two_cases._NUMBER.match(text, start)
    ratio = printed is not None and printed["percent"] is not None

    def values(case: Mapping[str, Any], name: str) -> list[Fraction]:
        inputs = case.get("input")
        if not isinstance(inputs, dict):
            return []
        return [
            Fraction(str(given))
            for key, given in inputs.items()
            if name in key_names(key)
            and two_cases._is_number(given)
            and math.isfinite(given)
        ]

    missing: dict[tuple[str, str], list[str]] = {}
    for rule_name, case in at_edge:
        name = _compared_input(rules.get(rule_name, {}), day_of(case), number, rules)
        if name is None:
            continue
        if values(case, name) != [number]:
            return None
        if not _can_exist(name, number, above=above, ratio=ratio):
            return None
        step = RATIO_STEP if ratio else UNIT_STEP
        for other in cases:
            for given in values(other, name):
                if 0 < (given - number if above else number - given) <= step:
                    return None
        missing.setdefault((rule_name, name), []).append(str(case.get("name") or ""))
    if not missing:
        return None
    (rule_name, name), names = min(missing.items())
    return MissingNeighbour(
        rule_name, name, number, above, ratio, tuple(dict.fromkeys(names))
    )


def finding_text(
    missing: Sequence[tuple[str, MissingNeighbour]],
    input_declarations: Mapping[str, Mapping[str, Any]],
    *,
    limit: int,
) -> str:
    """One sentence for each edge, and what to add."""

    parts = []
    for label, one in missing[:limit]:
        dtype = str((input_declarations.get(one.input_name) or {}).get("dtype") or "")
        cases = ", ".join(f"`{name}`" for name in one.case_names[:3])
        side = "above" if one.above else "below"
        parts.append(
            f"{label}: {cases} has `{one.input_name}` = {float(one.value):.10g}, and no "
            f"case that asserts an output for this text gives it a value just {side}, "
            f"such as {one.suggestion(dtype)}"
        )
    more = len(missing) - len(parts)
    if more > 0:
        parts.append(f"{more} more edge(s)")
    return (
        "; ".join(parts)
        + ". Add a case with the same period and the same other facts for "
        "each, and assert the same output with the amount that the source gives there."
    )
