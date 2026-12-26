"""Note a printed limit that the companion tests try on one side only.

A case at exactly $500 shows what the rule gives there. It doesn't show that anything
changes at $500. ``open_sides`` names the input, the limit and the side that no case tries,
for whoever judges the file. The note refuses nothing: a case on the other side may not
exist, and the file may be right without it.

It looks at a limit whose own case already counts
(``complete-source-unit:tests/boundary-unexercised``) and speaks in one closed form:

* the source prints the limit in figures, and the companion check reads from the sentence
  on which side of it the number itself lies, as in "more than $500";
* a rule whose case counts there has one formula, and exactly one comparison in it reads
  the input: the plain input against a named amount or a number that is the printed one;
* a case that asserts this rule gives the input the printed number, and none gives it a
  value on the other side.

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


def _compared_input(
    rule: Mapping[str, Any], number: Fraction, rules: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """The one input that the rule compares with the limit, if it has the form.

    The edge check has already settled that the sign fits the words and that a named
    amount has this number on the day of the case.
    """

    tree = _tree(rule)
    if tree is None:
        return None

    def is_limit(node: fn.Node) -> bool:
        if isinstance(node, fn.Num):
            return node.value == number
        limit = rules.get(node.id, {}) if isinstance(node, fn.Name) else {}
        return str(limit.get("kind") or "").strip() == "parameter" and any(
            ss._parameter_value(formula) == number
            for _path, formula in ss._rule_formulas(limit)
        )

    compares = [node for node in fn.walk(tree) if isinstance(node, fn.Compare)]
    found = {
        side.id
        for node in compares
        if len(node.ops) == 1
        for side, other in (
            (node.left, node.comparators[0]),
            (node.comparators[0], node.left),
        )
        if isinstance(side, fn.Name) and side.id not in rules and is_limit(other)
    }
    if len(found) != 1:
        return None
    (name,) = found
    readers = sum(
        any(isinstance(part, fn.Name) and part.id == name for part in fn.walk(node))
        for node in compares
    )
    return name if readers == 1 else None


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
    rule_names: Iterable[str],
    cases_by_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    rules: Mapping[str, Mapping[str, Any]],
    key_names: Callable[[object], Collection[str]],
) -> dict[OpenSide, list[str]]:
    """Each open side of one printed limit, with the rules whose cases leave it open.

    ``boundary`` is the limit in ``text`` and ``interval`` the range that the companion
    check reads around it. ``rule_names`` are the rules with a case that counts at the
    limit, ``cases_by_rule`` the cases that assert a rule.
    """

    printed = _printed(text, boundary, interval)
    found: dict[OpenSide, list[str]] = {}
    for rule_name in rule_names if printed is not None else ():
        name = _compared_input(rules.get(rule_name, {}), printed.number, rules)
        if name is None:
            continue
        given = {
            Fraction(str(value))
            for case in cases_by_rule.get(rule_name, ())
            if isinstance(case.get("input"), dict)
            for key, value in case["input"].items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and name in key_names(key)
        }
        if printed.number in given and not any(
            value > printed.number if printed.above else value < printed.number
            for value in given
        ):
            side = OpenSide(name, printed.figure, printed.above)
            found.setdefault(side, []).append(rule_name)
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
