"""Ask for a case just across a printed edge, beside the one at the edge.

A case at exactly $500 shows what the rule gives there. It doesn't show that anything
changes: a rule with ``>`` where the law says "at least" passes if the expected value was
copied from it. The case across the edge has to come out differently, so the two together
hold the sign.

``missing_neighbour`` looks at an edge whose own case already counts
(``complete-source-unit:tests/boundary-unexercised``). It gives no credit and changes no
other check. It asks in one closed form and is silent in every other case:

* the source prints the number in figures with one phrase directly beside it, and the
  companion check reads the same side from the sentence. A "not" doesn't matter: "more
  than $500" and "not more than $500" both need a case above;
* a rule that the case at the edge asserts has one formula, and exactly one comparison in
  it reads the input: the plain input against a named amount or a number that is exactly
  the printed one on the date of the case, with the number on the same side;
* no case that asserts an output for this text gives the input a value on the other side
  at most one unit away;
* such a value can exist (``_can_exist``), so the demand can be met.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

from . import formula_nodes as fn
from . import source_statement_checks as ss

#: "Just across" is at most one unit away: a dollar, a person, a day, a month. A
#: percentage given as a ratio (0.25) may be one percentage point away.
UNIT_STEP: Final = Fraction(1)
RATIO_STEP: Final = Fraction(1, 100)

# --------------------------------------------------------------------------
# The words
# --------------------------------------------------------------------------

_BEFORE: Final = re.compile(
    r"(?P<joined>\b(?:or|and|to|as)\s+|[/(-]\s*)?"
    r"\b(?P<phrase>more\s+than|greater\s+than|exceed(?:s|ing)?|less\s+than|at\s+least)"
    r"\s+[$£€]?$",
    re.IGNORECASE,
)
_NUMBER: Final = re.compile(
    r"[$£€]?(?P<figure>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\w]|[.,-]\d)"
    r"(?P<percent>\s?(?:%|per\s?cent(?:um)?\b))?"
)
_AFTER: Final = re.compile(r"\s+or\s+(?P<phrase>more|less)\b(?!\s+than)", re.IGNORECASE)
_WIDER: Final = re.compile(r"\s*,?\s*\(?(?:and/)?or\b", re.IGNORECASE)


@dataclass(frozen=True)
class _Printed:
    """A number with one phrase beside it. ``above``: the other side lies above it."""

    number: Fraction
    above: bool
    percent: bool
    after: str


def _printed(text: str, start: int) -> _Printed | None:
    number = _NUMBER.match(text, start)
    if number is None:
        return None
    before = _BEFORE.search(text[max(0, start - 40) : start])
    after = _AFTER.match(text, number.end())
    if (before is None) == (after is None):
        return None
    if before is not None:
        if before["joined"] or _WIDER.match(text, number.end()):
            return None
        above = before["phrase"].split()[0].lower() not in ("less", "at")
    else:
        above = after["phrase"].lower() == "less"
    value = Fraction(number["figure"].replace(",", ""))
    percent = number["percent"] is not None
    return _Printed(
        value / 100 if percent else value,
        above,
        percent,
        text[number.end() : number.end() + 30],
    )


def _side_of_interval(interval: Any, start: int, end: int) -> bool | None:
    """The other side as the companion check reads it; ``None`` if it isn't settled."""

    if interval is None:
        return None
    is_lower, is_upper = (
        bound is not None and (bound.start, bound.end) == (start, end)
        for bound in (interval.lower, interval.upper)
    )
    if is_lower == is_upper:
        return None
    return not interval.lower_inclusive if is_lower else interval.upper_inclusive


#: A day has 24 hours and a year 12 months: a 25th or a 13th may be impossible.
_FULL_TIMES: Final = {
    "hour": {24, 168},
    "day": {7, 28, 29, 30, 31, 90, 91, 92, 360, 365, 366},
    "week": {4, 5, 52, 53},
    "month": {12},
    "quarter": {4},
}


def _can_exist(name: str, printed: _Printed) -> bool:
    """Whether the input can have a value just on the other side of the number."""

    number = printed.number
    about = f"{name.replace('_', ' ')} {printed.after}".lower()
    if number >= 1800 and re.search(r"\byears?\b", about):
        return False  # a calendar year
    if not printed.above:
        # Nothing lies below zero, and nobody lives in a household of 0.
        return number > (0 if printed.percent else 1)
    if printed.percent:
        return number < 1  # a share of more than 100 percent
    return not any(
        number in full and re.search(rf"\b{unit}s?\b", about)
        for unit, full in _FULL_TIMES.items()
    )


# --------------------------------------------------------------------------
# The formula
# --------------------------------------------------------------------------

_ABOVE: Final = {">": True, "<=": True, ">=": False, "<": False}
_MIRRORED: Final = {">": "<", "<": ">", ">=": "<=", "<=": ">="}


def _tree(rule: Mapping[str, Any]) -> fn.Node | None:
    """The one formula of a rule, or ``None``."""

    versions = rule.get("versions")
    formulas = ss._rule_formulas(rule)
    if (
        not isinstance(versions, list)
        or len(versions) != 1
        or len(formulas) != 1
        or len(formulas[0][1]) > ss.MAX_FORMULA_CHARS
    ):
        return None
    try:
        return ss.formula_tree(formulas[0][1])
    except (ss._ParseExhausted, RecursionError):
        return None


def _value_on(rule: Mapping[str, Any], day: str) -> Fraction | None:
    """The number of a named amount on one day."""

    found: dict[str, str] = {}
    versions = rule.get("versions")
    for version in versions if isinstance(versions, list) else ():
        if not isinstance(version, Mapping) or version.get("formula") is None:
            return None
        first = str(version.get("effective_from") or "")[:10]
        last = str(version.get("effective_to") or "9999-12-31")[:10]
        if re.fullmatch(r"\d{4}-\d\d-\d\d", first) is None or first in found:
            return None
        if first <= day <= last:
            found[first] = str(version["formula"])
    return ss._parameter_value(found[max(found)]) if found else None


def _compared_input(
    rule: Mapping[str, Any],
    day: str,
    printed: _Printed,
    rules: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """The one input that the rule compares with the number, if it has the form."""

    tree = _tree(rule)
    if tree is None:
        return None

    def is_limit(node: fn.Node) -> bool:
        if isinstance(node, fn.Num):
            return node.value == printed.number
        limit = rules.get(node.id, {}) if isinstance(node, fn.Name) else {}
        return (
            str(limit.get("kind") or "").strip() == "parameter"
            and _value_on(limit, day) == printed.number
        )

    compares = [node for node in fn.walk(tree) if isinstance(node, fn.Compare)]
    found: list[str] = []
    for node in compares:
        if not any(is_limit(side) for side in (node.left, *node.comparators)):
            continue
        if len(node.ops) != 1 or node.ops[0] not in _ABOVE:
            return None
        left, right, sign = node.left, node.comparators[0], node.ops[0]
        if is_limit(left):
            left, right, sign = right, left, _MIRRORED[sign]
        if (
            not isinstance(left, fn.Name)
            or left.id in rules
            or not is_limit(right)
            or _ABOVE[sign] is not printed.above
        ):
            return None
        found.append(left.id)
    if len(found) != 1:
        return None
    readers = sum(
        any(isinstance(part, fn.Name) and part.id == found[0] for part in fn.walk(node))
        for node in compares
    )
    return found[0] if readers == 1 else None


# --------------------------------------------------------------------------
# The demand
# --------------------------------------------------------------------------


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

        if self.ratio:
            steps = (Fraction(1, 10_000),)
        elif dtype.strip().lower() == "money":
            steps = (Fraction(1, 100), UNIT_STEP)
        else:
            steps = (UNIT_STEP,)
        near = [
            self.value + step if self.above else self.value - step for step in steps
        ]
        return " or ".join(f"{float(value):.10g}" for value in near)


def missing_neighbour(
    text: str,
    boundary: Any,
    interval: Any,
    *,
    at_edge: Iterable[tuple[str, Mapping[str, Any]]],
    cases: Sequence[Mapping[str, Any]],
    rules: Mapping[str, Mapping[str, Any]],
    key_names: Callable[[object], Collection[str]],
    day_of: Callable[[Mapping[str, Any]], str],
) -> MissingNeighbour | None:
    """The neighbour that no case tries, or ``None``.

    ``boundary`` is the number in ``text`` and ``interval`` the range that the companion
    check reads around it. ``at_edge`` holds each rule and case that count at the edge,
    ``cases`` every case that asserts an output for this text.
    """

    printed = _printed(text, boundary.start)
    if (
        printed is None
        or float(printed.number) != float(boundary.value)
        or _side_of_interval(interval, boundary.start, boundary.end)
        is not printed.above
    ):
        return None

    def values(case: Mapping[str, Any], name: str) -> list[Fraction]:
        inputs = case.get("input")
        if not isinstance(inputs, dict):
            return []
        return [
            Fraction(str(given))
            for key, given in inputs.items()
            if name in key_names(key)
            and isinstance(given, (int, float))
            and not isinstance(given, bool)
            and math.isfinite(given)
        ]

    step = RATIO_STEP if printed.percent else UNIT_STEP
    compared: dict[tuple[str, str], str | None] = {}
    missing: dict[tuple[str, str], list[str]] = {}
    for rule_name, case in at_edge:
        key = rule_name, day_of(case)
        if key not in compared:
            compared[key] = _compared_input(
                rules.get(rule_name, {}), key[1], printed, rules
            )
        name = compared[key]
        if name is None:
            continue
        if values(case, name) != [printed.number] or not _can_exist(name, printed):
            return None
        if (rule_name, name) not in missing and any(
            0 < (given - printed.number) * (1 if printed.above else -1) <= step
            for other in cases
            for given in values(other, name)
        ):
            return None
        missing.setdefault((rule_name, name), []).append(str(case.get("name") or ""))
    if not missing:
        return None
    (rule_name, name), names = min(missing.items())
    return MissingNeighbour(
        rule_name,
        name,
        printed.number,
        printed.above,
        printed.percent,
        tuple(dict.fromkeys(names)),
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
        "each, and assert the same output with the amount that the source gives there. If "
        "that amount is the same on both sides, for example because it is 0 at the edge "
        "and an input of its own across it, put the comparison into a yes-or-no rule of "
        "its own and assert that rule in both cases."
    )
