"""Note a printed limit that the companion tests try on one side only.

A case at exactly $500 shows what the rule gives there. It doesn't show that anything
changes at $500. ``open_sides`` names the input, the limit and the side that no case tries,
for whoever judges the file. The note refuses nothing: a case on the other side may not
exist, and the file may be right without it.

It looks at a limit whose own case already counts
(``complete-source-unit:tests/boundary-unexercised``) and speaks in one closed form:

* the source prints the limit in figures, and the companion check reads from the sentence
  on which side of it the number itself lies, as in "more than $500";
* a rule that the case at the limit asserts has one formula, and exactly one comparison in
  it reads the input: the plain input against a named amount or a number that is exactly
  the printed one on the date of the case, with the limit on the same side;
* no case that asserts the same rule gives the input any value on the other side.

It is silent about a range with two ends, a calendar year and a percentage.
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

_NUMBER: Final = re.compile(
    r"(?P<currency>[$£€])?"
    r"(?P<figure>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\w]|[.,-]\d)"
    r"(?P<percent>\s?(?:%|per\s?cent))?",
    re.IGNORECASE,
)
_YEAR: Final = re.compile(r"(?:19|20)\d\d")


@dataclass(frozen=True)
class _Printed:
    """A printed limit. ``above``: the other side lies above it."""

    figure: str
    above: bool

    @property
    def number(self) -> Fraction:
        return Fraction(self.figure)


def _printed(text: str, boundary: Any, interval: Any) -> _Printed | None:
    """The limit, unless it is a percentage, a calendar year or one end of two."""

    number = _NUMBER.match(text, boundary.start)
    above = _other_side(interval, boundary.start, boundary.end)
    if number is None or number["percent"] or above is None:
        return None
    currency = number["currency"] or text[: boundary.start].endswith(("$", "£", "€"))
    if not currency and _YEAR.fullmatch(number["figure"]):
        return None
    printed = _Printed(number["figure"].replace(",", ""), above)
    return printed if float(printed.number) == float(boundary.value) else None


def _other_side(interval: Any, start: int, end: int) -> bool | None:
    """Whether the other side lies above, as the companion check reads the sentence.

    ``None`` if it reads no range, one with two ends, or the end of another number.
    """

    if interval is None or (interval.lower is None) == (interval.upper is None):
        return None
    bound = interval.upper if interval.lower is None else interval.lower
    if (bound.start, bound.end) != (start, end):
        return None
    if interval.lower is None:
        return interval.upper_inclusive
    return not interval.lower_inclusive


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
    """The one input that the rule compares with the limit, if it has the form."""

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


@dataclass(frozen=True)
class OpenSide:
    """An input that stands at a printed limit, and the side that no case tries."""

    input_name: str
    figure: str
    above: bool

    @property
    def side(self) -> str:
        return "above" if self.above else "below"


def open_sides(
    text: str,
    boundary: Any,
    interval: Any,
    *,
    at_edge: Iterable[tuple[str, Mapping[str, Any]]],
    cases_by_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    rules: Mapping[str, Mapping[str, Any]],
    key_names: Callable[[object], Collection[str]],
    day_of: Callable[[Mapping[str, Any]], str],
) -> dict[OpenSide, list[str]]:
    """Each open side of one printed limit, with the rules whose cases leave it open.

    ``boundary`` is the limit in ``text`` and ``interval`` the range that the companion
    check reads around it. ``at_edge`` holds each rule and case that count at the limit,
    ``cases_by_rule`` the cases that assert a rule.
    """

    printed = _printed(text, boundary, interval)
    if printed is None:
        return {}

    def values(case: Mapping[str, Any], name: str) -> list[Fraction]:
        inputs = case.get("input")
        return [
            Fraction(str(given))
            for key, given in (inputs.items() if isinstance(inputs, dict) else ())
            if isinstance(given, (int, float))
            and not isinstance(given, bool)
            and math.isfinite(given)
            and name in key_names(key)
        ]

    found: dict[OpenSide, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for rule_name, case in at_edge:
        rule_and_day = rule_name, day_of(case)
        if rule_and_day in seen:
            continue
        seen.add(rule_and_day)
        name = _compared_input(
            rules.get(rule_name, {}), rule_and_day[1], printed, rules
        )
        if name is None or values(case, name) != [printed.number]:
            continue
        if any(
            given != printed.number and (given > printed.number) is printed.above
            for other in cases_by_rule.get(rule_name, ())
            for given in values(other, name)
        ):
            continue
        names = found.setdefault(OpenSide(name, printed.figure, printed.above), [])
        if rule_name not in names:
            names.append(rule_name)
    return found


def note_text(found: Mapping[OpenSide, Sequence[str]], *, limit: int) -> str:
    """One sentence for each open side."""

    lines = [
        f"The tests of {', '.join(f'`{name}`' for name in names)} have "
        f"`{one.input_name}` = {one.figure} and nothing {one.side} it."
        for one, names in found.items()
    ]
    more = len(lines) - limit
    return " ".join(lines[:limit] + ([f"{more} more."] if more > 0 else []))
