"""Note a printed limit that the companion tests try on one side only.

A case at exactly $500 shows what the rule gives there. It doesn't show that anything
changes at $500. ``open_side`` names the input, the limit and the side that no case tries,
for a person who judges the file. The note refuses nothing: a case on the other side may
not exist, and the file may be right without it.

It guesses nothing. ``complete-source-unit:tests/boundary-unexercised`` accepts a case at
the limit when it finds the input there and a comparison that decides the result. The note
speaks of that input and that comparison (:class:`Tested`), and only if

* each case that counts at the limit has one such input and one such comparison, and all of
  them agree;
* the comparison is between the plain input and a named amount or a number that is the
  printed one, and its sign leaves the same side open as the words of the source;
* every case that asserts one of these rules gives the input one number, and none of the
  numbers lies on the open side.

Otherwise it is silent, and so it is about a range with two ends, a calendar year and a
percentage.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Final

_NUMBER: Final = re.compile(
    r"(?P<currency>[$£€])?"
    r"(?P<figure>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![\w]|[.,-]\d)"
    r"(?P<percent>\s?(?:%|per\s?cent))?",
    re.IGNORECASE,
)
_YEAR: Final = re.compile(r"(?:19|20)\d\d")

KeyNames = Callable[[object], Collection[str]]


@dataclass(frozen=True)
class Tested:
    """The input and the comparison with which one case counts at a limit.

    ``limits`` are the constants of the rule on the day of the case.
    """

    rule: str
    input_key: str
    comparison: ast.Compare
    limits: Mapping[str, Any]


@dataclass(frozen=True)
class OpenSide:
    """An input that stands at a printed limit, and the side that no case tries."""

    input_name: str
    figure: str
    above: bool

    @property
    def side(self) -> str:
        return "above" if self.above else "below"


def _number(value: Any) -> Fraction | None:
    """The exact number of a plain value, or ``None``."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float) and math.isfinite(value):
        return Fraction(str(value))
    return None


def _printed(text: str, boundary: Any) -> tuple[str, Fraction] | None:
    """The figure, unless it is a percentage or a calendar year."""

    found = _NUMBER.match(text, boundary.start)
    if found is None or found["percent"]:
        return None
    currency = found["currency"] or text[: boundary.start].endswith(("$", "£", "€"))
    if not currency and _YEAR.fullmatch(found["figure"]):
        return None
    figure = found["figure"].replace(",", "")
    return (
        (figure, Fraction(figure))
        if _number(boundary.value) == Fraction(figure)
        else None
    )


def _open_above(interval: Any, boundary: Any) -> bool | None:
    """Whether the source leaves the side above open, as the companion check reads it.

    ``None`` if it reads no range, one with two ends, or the end of another number.
    """

    if interval is None or (interval.lower is None) == (interval.upper is None):
        return None
    bound = interval.upper if interval.lower is None else interval.lower
    if (bound.start, bound.end) != (boundary.start, boundary.end):
        return None
    if interval.lower is None:
        return interval.upper_inclusive
    return not interval.lower_inclusive


def _compared(
    tested: Tested, number: Fraction, key_names: KeyNames
) -> tuple[str, bool] | None:
    """The input, and whether the result changes above the limit or below it."""

    node = tested.comparison
    if len(node.ops) != 1:
        return None
    left, right = node.left, node.comparators[0]
    names = key_names(tested.input_key)
    on_left = isinstance(left, ast.Name) and left.id in names
    if on_left == (isinstance(right, ast.Name) and right.id in names):
        return None
    side, limit = (left, right) if on_left else (right, left)
    if isinstance(limit, ast.Name):
        value = _number(tested.limits.get(limit.id))
    else:
        value = _number(limit.value) if isinstance(limit, ast.Constant) else None
    if value != number:
        return None
    # At the limit `>` and `<=` have the value that they have below it.
    if isinstance(node.ops[0], (ast.Gt, ast.LtE)):
        return side.id, on_left
    if isinstance(node.ops[0], (ast.GtE, ast.Lt)):
        return side.id, not on_left
    return None


def _given(case: Mapping[str, Any], name: str, key_names: KeyNames) -> Fraction | None:
    """The one number that a case gives the input, or ``None`` if that isn't certain."""

    found: list[Any] = []

    def collect(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if name in key_names(key):
                    found.append(item)
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    for part, value in case.items():
        if part != "output":
            collect(value)
    # A table with one row stands beside the plain case that is read from it.
    numbers = {_number(item) for item in found}
    return numbers.pop() if len(numbers) == 1 else None


def open_side(
    text: str,
    boundary: Any,
    interval: Any,
    *,
    tested: Sequence[Tested | None],
    cases_by_rule: Mapping[str, Sequence[Mapping[str, Any]]],
    key_names: KeyNames,
) -> tuple[OpenSide, list[str]] | None:
    """The open side of one printed limit, with the rules whose cases leave it open.

    ``boundary`` is the limit in ``text`` and ``interval`` the range that the companion
    check reads around it. ``tested`` has one entry for each case that counts at the
    limit, ``None`` where the input or the comparison isn't certain. ``cases_by_rule``
    are the cases that assert a rule, a table with one row read as a plain case.
    """

    printed = _printed(text, boundary)
    above = _open_above(interval, boundary)
    if printed is None or above is None or not tested or None in tested:
        return None
    figure, number = printed
    found = {_compared(one, number, key_names) for one in tested if one is not None}
    if len(found) != 1 or None in found:
        return None
    ((name, changes_above),) = found
    if changes_above != above:
        return None
    rules = sorted({one.rule for one in tested if one is not None})
    for rule in rules:
        for case in cases_by_rule.get(rule, ()):
            value = _given(case, name, key_names)
            if value is None or (value > number if above else value < number):
                return None
    return OpenSide(name, figure, above), rules


def note_text(found: Mapping[OpenSide, Iterable[str]], *, limit: int) -> str:
    """One sentence for each open side."""

    lines = [
        f"The tests of {', '.join(f'`{name}`' for name in names)} have "
        f"`{one.input_name}` = {one.figure} and nothing {one.side} it."
        for one, names in found.items()
    ]
    more = len(lines) - limit
    return " ".join(lines[:limit] + ([f"{more} more."] if more > 0 else []))
