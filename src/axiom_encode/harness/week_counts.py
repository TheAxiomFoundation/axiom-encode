"""Let a module that counts in weeks meet a count of weeks that a text prints.

The number reader turns "26 weeks" into 182 days, and it reads the printed 26 as
well, so numeric recall asks a module for both numbers. A module that counts the
weeks themselves has no 182. For that module alone the 182 is read as 26 here,
the way "26 months" already reads. Every other module is still asked for 182: one
that takes 26 as days, one that leaves the weeks out, and one that names 26 for
something else.

The module has to show it. ``_week_constants`` lists what counts: a constant whose
own name counts weeks and that the module's formulas use, never beside a name in
another unit of time.

The demand for 182 also catches a module that leaves a condition out, since one
constant of 26 meets every printed 26. So the module needs as many constants as
the text has places: one in weeks for each "26 weeks" (the number reader reports
those as one occurrence, with ``week_places``), and one for any other 26. Recall
never asks for a 1, so other places that print 1 are not counted.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from typing import Any

_WEEKS = frozenset({"week", "weeks"})
_TIME_UNITS = _WEEKS | {
    f"{unit}{ending}"
    for unit in ("minute", "hour", "day", "fortnight", "month", "year")
    for ending in ("", "s")
}
_COUNT_DTYPES = frozenset({"count", "integer", "decimal", "float"})
# "visits_per_week" and "days_in_week" don't count weeks.
_NOT_A_COUNT_BEFORE_WEEK = frozenset({"a", "each", "every", "in", "of", "per"})
_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*")
_FORMULA_WORDS = frozenset({"and", "else", "if", "match", "not", "or"})
_FORMULA_BREAK = re.compile(r"[()\[\]:]|=>|\b(?:and|or)\b")


def read_week_counts_as_printed(
    extract: Callable[[str], Sequence[Any]],
    *,
    payload: Any,
    source_text: str,
    named_scalars: Iterable[Any],
    named_values: Iterable[float],
) -> Callable[[Sequence[Any]], Sequence[Any]]:
    """Return the reading of extracted numbers that this module calls for.

    ``source_text`` is the whole text, so that every part of it is read alike.
    A module that also names the days (``named_values``) meets the demand
    without this, and its text is read as before.
    """
    named_scalars = tuple(named_scalars)
    constants = _week_constants(payload, named_scalars)
    values = (*named_values, *(item.value for item in named_scalars))
    named = Counter(value for _name, value in _names_and_values(named_scalars))
    occurrences = extract(source_text) if constants else ()
    printed = Counter(
        round(occurrence.value, 9)
        for occurrence in occurrences
        if not getattr(occurrence, "week_places", 0)
    )
    readable = {
        weeks
        for occurrence in occurrences
        if (places := getattr(occurrence, "week_places", 0))
        and constants[weeks := _weeks(occurrence)] >= places
        and (weeks == 1 or named[weeks] >= printed[weeks])
        and not any(math.isclose(value, occurrence.value) for value in values)
    }
    if not readable:
        return lambda occurrences: occurrences
    return lambda occurrences: [
        replace(
            occurrence,
            value=_weeks(occurrence),
            source_value=_weeks(occurrence),
            week_places=0,
        )
        if getattr(occurrence, "week_places", 0) and _weeks(occurrence) in readable
        else occurrence
        for occurrence in occurrences
    ]


def missing_week_count_note(occurrences: Iterable[Any], value: float) -> str:
    """Say what a missing number of days is in weeks, and how to name it."""
    places = max(
        (
            getattr(occurrence, "week_places", 0)
            for occurrence in occurrences
            if occurrence.value == value
        ),
        default=0,
    )
    if not places:
        return ""
    weeks = round(value / 7, 9)
    return (
        f" The text prints {weeks:g} week{'' if weeks == 1 else 's'}, which is "
        f"{value:g} days. A module that counts in weeks names {weeks:g} in a "
        "constant whose own name holds `weeks` and that a formula uses"
        + (f", one for each of the {places} places." if places > 1 else ".")
        + (
            f" Any other {weeks:g} in the text needs its own constant too."
            if weeks != 1
            else ""
        )
    )


def _weeks(occurrence: Any) -> float:
    return round(occurrence.value / 7, 9)


def _names_and_values(named_scalars: Iterable[Any]) -> set[tuple[str, float]]:
    return {(str(item.name), round(float(item.value), 9)) for item in named_scalars}


def _time_units(name: str) -> list[str]:
    return [word for word in re.split(r"[\W_]+", name.lower()) if word in _TIME_UNITS]


def _counts_weeks(name: str, value: float) -> bool:
    """Whether a constant's name says that its value is a number of weeks.

    The first unit is the one counted: "weeks_per_year" counts weeks and
    "days_in_two_weeks" counts days. A name in the singular counts one week.
    """
    units = _time_units(name)
    if not units or units[0] not in _WEEKS:
        return False
    if units[0] == "weeks":
        return True
    words = re.split(r"[\W_]+", name.lower())
    before = words[: words.index("week")]
    return (
        value == 1 and units == ["week"] and _NOT_A_COUNT_BEFORE_WEEK.isdisjoint(before)
    )


def _week_constants(payload: Any, named_scalars: Iterable[Any]) -> Counter[float]:
    """Count the constants that a module shows to be a number of weeks."""
    rules = payload.get("rules") if isinstance(payload, dict) else None
    named = {
        (name, value)
        for name, value in _names_and_values(named_scalars)
        if _counts_weeks(name, value)
    }
    if not named or not isinstance(rules, list):
        return Counter()
    by_name = {
        str(rule.get("name") or "").strip(): rule
        for rule in rules
        if isinstance(rule, dict)
    }
    return Counter(
        value
        for name, value in named
        if name in by_name
        and _is_a_count(by_name[name])
        and _is_used_as_weeks(name, by_name)
    )


def _is_a_count(rule: dict[str, Any]) -> bool:
    units = _time_units(str(rule.get("unit") or "weeks"))
    return (
        str(rule.get("dtype") or "").lower() in _COUNT_DTYPES
        and bool(units)
        and units[0] in _WEEKS
    )


def _is_used_as_weeks(constant: str, rules: dict[str, dict[str, Any]]) -> bool:
    """Whether the formulas use a constant, and never beside another unit.

    "days_paid <= maximum_weeks_paid" takes weeks for days. So does the same
    comparison through a rule that only passes the constant on. A module of
    constants alone has no formula to use them.
    """
    clauses = {
        name: [
            set(_IDENTIFIER.findall(clause)) - _FORMULA_WORDS
            for version in _versions(rule)
            for clause in _formula_clauses(str(version.get("formula") or ""))
        ]
        for name, rule in rules.items()
    }
    if not any(names for clause_names in clauses.values() for names in clause_names):
        return True
    carriers = {constant}
    while added := {
        name
        for name, clause_names in clauses.items()
        if name not in carriers
        and str(rules[name].get("dtype") or "").lower() in _COUNT_DTYPES
        and any(names & carriers for names in clause_names)
    }:
        carriers |= added
    beside = [
        names
        for clause_names in clauses.values()
        for names in clause_names
        if names & carriers
    ]
    return bool(beside) and not any(
        units and units[0] not in _WEEKS
        for names in beside
        for units in map(_time_units, names)
    )


def _versions(rule: dict[str, Any]) -> list[dict[str, Any]]:
    versions = rule.get("versions")
    return [
        version
        for version in (versions if isinstance(versions, list) else ())
        if isinstance(version, dict)
    ]


def _formula_clauses(formula: str) -> list[str]:
    """Split a formula into the conditions and results outside its brackets."""
    clauses, depth, start = [], 0, 0
    for match in _FORMULA_BREAK.finditer(formula):
        if match.group() in "([":
            depth += 1
        elif match.group() in ")]":
            depth -= 1
        elif depth == 0:
            clauses.append(formula[start : match.start()])
            start = match.end()
    return [*clauses, formula[start:]]
