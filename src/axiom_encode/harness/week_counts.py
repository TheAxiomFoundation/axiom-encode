"""Let a module that counts in weeks meet a count of weeks that a text prints.

The number reader turns "26 weeks" into 182 days, and it reads the printed 26 as
well, so numeric recall asks a module for both numbers. A module that counts the
weeks themselves has no 182. For that module alone the 182 is read as 26 here,
the way "26 months" already reads. Every other module is still asked for 182: one
that takes 26 as days, one that leaves the weeks out, and one that names 26 for
something else.

The module has to show it, by a constant whose own name counts weeks and that
the formulas use only as weeks. In doubt it doesn't count: a module can always say
weeks.

The demand for 182 also catches a module that leaves a condition out, since one
constant of 26 meets every printed 26. So the module needs as many constants as
the text has places: one in weeks for each "26 weeks" (the number reader reports
those as one occurrence, with ``week_places``), and one for any other 26. Recall
never asks for a 1, so other places that print 1 are not counted.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

_WEEKS = frozenset({"week", "weeks"})
_OTHER_TIME_UNITS = frozenset(
    f"{unit}{ending}"
    for unit in ("hour", "day", "fortnight", "month", "year")
    for ending in ("", "s")
)
_COUNT_DTYPES = frozenset({"count", "integer", "decimal", "float"})
_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*")
_BRACKET = re.compile(r"\(([^()]*)\)")
_CONDITION = re.compile(r"\bif\b([^:]*):")
_JOINT = re.compile(r"\b(?:and|or)\b")
_SIGN = re.compile(r"[*/<>]|[!=]=")
_PRODUCT = frozenset("*/")


def read_week_counts_as_printed(
    extract: Callable[[str], Sequence[Any]],
    *,
    payload: Any,
    source_text: str,
    named_scalars: Iterable[Any],
    named_values: Collection[float],
) -> Callable[[Sequence[Any]], Sequence[Any]]:
    """Return the reading of extracted numbers that this module calls for.

    ``source_text`` is the whole text, so that every part of it is read alike.
    A module that also names the days (``named_values``) meets the demand
    without this, and its text is read as before.
    """
    named_scalars = tuple(named_scalars)
    constants = _week_constants(payload, named_scalars)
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
        and not any(math.isclose(value, occurrence.value) for value in named_values)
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
        "constant whose own name says `weeks`"
        + (f", one for each of the {places} places" if places > 1 else "")
        + ". Its `dtype` is Count, Integer, Decimal or Float, and its `unit` is "
        "weeks or left out. A formula uses it, but never beside a name in another "
        "unit, such as `days_per_week`, and never in a rule in another unit. The "
        "name and the declared `unit` both count."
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


def _time_unit(text: str) -> str:
    """The first unit of time in a name or a `unit`: "weeks_per_year" is weeks."""
    words = re.split(r"[\W_]+", text.lower())
    return next((word for word in words if word in _WEEKS | _OTHER_TIME_UNITS), "")


def _other_units(name: str, units: Mapping[str, str]) -> set[str]:
    """The units other than weeks that a name says or is declared with."""
    unit = units.get(name, "")
    return {_time_unit(name), _time_unit(unit) or unit} - {"", *_WEEKS}


def _week_constants(payload: Any, named_scalars: Iterable[Any]) -> Counter[float]:
    """Count the constants that a module shows to be a number of weeks."""
    if not isinstance(payload, dict):
        return Counter()
    rules, inputs = (_by_name(payload.get(key)) for key in ("rules", "inputs"))
    units = {
        name: str(item.get("unit") or "") for name, item in (inputs | rules).items()
    }
    return Counter(
        value
        for name, value in _names_and_values(named_scalars)
        if _time_unit(name) == "weeks"
        and str(rules.get(name, {}).get("dtype")).lower() in _COUNT_DTYPES
        and not _other_units(name, units)
        and _is_used_as_weeks(name, rules, units)
    )


def _by_name(items: Any) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("name") or "").strip(): item
        for item in (items if isinstance(items, list) else ())
        if isinstance(item, dict)
    }


def _is_used_as_weeks(
    constant: str, rules: Mapping[str, dict[str, Any]], units: Mapping[str, str]
) -> bool:
    """Whether the formulas use a constant, and only as a number of weeks.

    "maximum_days := maximum_weeks" takes weeks for days. So does "days_paid <=
    maximum_weeks", also through a rule that hands the constant on. A rule beside
    the constant is as good as the names that its own formula adds up. A product
    may hold an amount or a number of people as well, but no other unit of time.
    A module of constants alone has no formula to use them.
    """
    clauses = [(name, *found) for name in rules for found in _clauses(rules[name])]
    if not any(names for _rule, names, _signs in clauses):
        return True
    behind: defaultdict[str, set[str]] = defaultdict(set)
    for rule, names, signs in clauses:
        if not (signs or units[rule]):
            behind[rule] |= names
    hands_on = [
        (rule, names)
        for rule, names, signs in clauses
        if signs <= _PRODUCT and not _other_units(rule, units)
    ]
    carriers = {constant}
    while added := {rule for rule, names in hands_on if names & carriers} - carriers:
        carriers |= added
    used = [clause for clause in clauses if clause[1] & carriers]
    for rule, names, signs in used:
        beside = names if signs else names | {rule}
        while more := set().union(*(behind[name] for name in beside)) - beside:
            beside = beside | more
        other = {unit for name in beside for unit in _other_units(name, units)}
        if signs & _PRODUCT:
            other &= _OTHER_TIME_UNITS
        if other or _other_units(rule, units) & _OTHER_TIME_UNITS:
            return False
    return bool(used)


def _clauses(rule: Mapping[str, Any]) -> list[tuple[set[str], set[str]]]:
    """The names, and the signs, in each condition and result of a rule.

    A bracket belongs to the clause around it, without the conditions in it. The
    arms of a ``match`` are one clause.
    """
    versions, clauses = rule.get("versions"), []
    for version in versions if isinstance(versions, list) else ():
        formula = str(version.get("formula") or "") if isinstance(version, dict) else ""
        while bracket := _BRACKET.search(formula):
            clauses += _CONDITION.findall(bracket[1])
            inner = _CONDITION.sub(" ", bracket[1]).replace(":", " ")
            formula = formula.replace(bracket[0], f" {inner} ", 1)
        clauses += formula.replace("=>", " ").split(":")
    return [
        (set(_IDENTIFIER.findall(part)), set(_SIGN.findall(part)))
        for clause in clauses
        for part in _JOINT.split(clause)
    ]
