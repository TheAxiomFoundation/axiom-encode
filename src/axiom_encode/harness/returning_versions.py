"""Refuse a rule in which an earlier version is in force again after a later one ended.

The engine runs the version that began last, of those whose dates hold the first day of
the period. A version without ``effective_to`` keeps holding. So its amount comes back
when a later version has ended.

Which versions a rule has, and from when to when, the engine says itself. The validator
has compiled the file by the time that it asks here, and the compiled program lists the
versions of each rule with their days. A file that doesn't compile is refused by that
step, and nothing is said here.

The engine joins the versions of one name, also when one of them stands in an imported
file. So a return is named only if both versions stand in the file's own rule, and the
days are read there as they are written.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

from .start_date_evidence import version_bound

_WHAT_TO_DO = (
    "Give the amount that came back its own version if the source says that it "
    "applies again; otherwise the earlier version needs its last day, as the law "
    "gives it. If the law gives none and a newer version replaces the amount, that's "
    "the day before the newer one begins. If nothing replaces it, stop and say so."
)
_YEAR_0 = re.compile(r"0000-\d{2}-\d{2}", re.ASCII)
_NONE = frozenset({"", "~", "null", "Null", "NULL"})

CHECK_OLDER_VERSION_RETURNS = declare_check(
    "rulespec:version/older-returns",
    title="An earlier version of a rule is in force again after a later one has ended",
    requires=(
        "On the day after a version ends, no version that began before it is in force."
    ),
    why=(
        "The engine runs the version that began last, of those whose dates hold the "
        "first day of the period. A version without an `effective_to` never stops "
        "holding, so the earlier amount answers again when the later version has ended."
    ),
    fix=_WHAT_TO_DO,
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/returning_versions.py:find_returning_version_issues",
)
CHECK_OTHER_DAY = declare_check(
    "rulespec:version/other-day",
    title="A day of a version that the engine reads and some checks can't",
    requires="Each first and last day of a version is written as YYYY-MM-DD.",
    why=(
        "The engine also takes a day with a short year, with a sign or with spaces. "
        "Some checks here can't read such a day, and leave the version out."
    ),
    fix="Write each first and last day as YYYY-MM-DD, as the source states it.",
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/returning_versions.py:find_returning_version_issues",
)


def _days(version: Mapping[str, Any]) -> tuple[str, str | None]:
    """The first and the last day as the engine writes them, such as 2027-01-31."""

    return version["effective_from"], version.get("effective_to")


def _order(day: str) -> tuple[int, ...]:
    """Days in their order, also ``0000-01-01`` and ``+10000-01-01``."""

    year, month, number = day.rsplit("-", 2)
    return int(year), int(month), int(number)


def _return(
    versions: Sequence[Mapping[str, Any]], own: set[str]
) -> tuple[str, str, str, str] | None:
    """The first time that an earlier version is in force again: its own first day, the
    day on which it's back, and the first and the last day of the version that ended.
    Both first days have to be among ``own``, those that the file itself writes."""

    days = [_days(version) for version in versions]

    def in_force(day: str) -> int | None:
        holding = [
            # Of two with one first day, the engine takes the one that it lists last.
            (_order(first), place)
            for place, (first, last) in enumerate(days)
            if _order(first) <= _order(day)
            and (last is None or _order(day) <= _order(last))
        ]
        return max(holding)[1] if holding else None

    for last_day in sorted({last for _first, last in days if last}, key=_order):
        try:
            day = (date.fromisoformat(last_day) + timedelta(days=1)).isoformat()
        except (OverflowError, ValueError):
            continue  # Python has no day after 9999-12-31, and no year 0.
        ended, back = in_force(last_day), in_force(day)
        if back is not None and back != ended and days[back][0] != day:
            if {days[back][0], days[ended][0]} <= own:
                return days[back][0], day, days[ended][0], last_day
    return None


def _written_days(content: str) -> dict[str, list[date | str]]:
    """Each first and last day in the file, by the name of its rule: a date, or the text
    if the checks of the validator can't read it as one.

    The loader leaves each scalar as the file writes it, also a name such as ``yes``.
    """

    rules = yaml.load(content, Loader=yaml.BaseLoader).get("rules")
    found: dict[str, list[date | str]] = {}
    for rule in rules if isinstance(rules, list) else ():
        versions = rule.get("versions") if isinstance(rule, Mapping) else None
        for dated in (rule, *(versions if isinstance(versions, list) else ())):
            if isinstance(dated, Mapping):
                days = (version_bound(dated, bound) for bound in ("from", "to"))
                found.setdefault(str(rule.get("name")), []).extend(
                    day for day in days if day is not None and day not in _NONE
                )
    return found


def find_returning_version_issues(
    compiled: Mapping[str, Any], content: str, address: str | None
) -> list[str]:
    """What is wrong with the versions of the file's own rules.

    ``compiled`` is the program that the engine made of the file. It has the rules of
    the imported files too. ``address`` is how those of this file begin
    (``us:statutes/1/2#``); ``None`` if the file is in no rules repository, where the
    engine writes no address. Only the first return of a rule is named: its earlier
    version is the one to change.
    """

    program = compiled.get("program") or {}
    rules = [
        rule
        for table in ("parameters", "derived")
        for rule in program.get(table) or ()
        if (
            str(rule.get("id")).startswith(address)
            if address
            else rule.get("id") is None
        )
    ]
    written = _written_days(content) if rules else {}
    issues: list[str] = []
    for rule in rules:
        name = str(rule.get("name"))
        days = written.get(name, ())
        others = (
            day for day in days if isinstance(day, str) and not _YEAR_0.match(day)
        )
        if other := next(others, None):
            issues.append(
                ValidationIssue(
                    f"[rulespec:version] Rule `{name}`: the file writes the day "
                    f"`{other}`. Write each first and last day as YYYY-MM-DD, as the "
                    "source states it.",
                    check=CHECK_OTHER_DAY,
                    subject=IssueSubject(rule=name),
                )
            )
        if found := _return(rule.get("versions") or (), set(map(str, days))):
            earlier, day, later, last_day = found
            issues.append(
                ValidationIssue(
                    f"[rulespec:version] Rule `{name}`: the version from {earlier} is "
                    f"in force again on {day}, after the version from {later} ended on "
                    f"{last_day}. {_WHAT_TO_DO}",
                    check=CHECK_OLDER_VERSION_RETURNS,
                    subject=IssueSubject(rule=name),
                )
            )
    return issues
