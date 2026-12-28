"""Refuse a rule in which an earlier version is in force again after a later one ended.

The engine runs the version that began last, of those whose dates hold the first day of
the period. A version without ``effective_to`` keeps holding. So its amount comes back
when a later version has ended.

Which versions a rule has, and from when to when, the engine says itself. The validator
has compiled the file by the time that it asks here, and the compiled program lists the
versions of each rule with their days. A file that doesn't compile is refused by that
step, and nothing is said here.

The engine joins the versions of one name, also when one of them stands in an imported
file. So a return is named only if the file's own rule writes both versions, each with
its first and its last day. A rule that takes the amounts of another one (``sets``) is
left out whole, also a second declaration of its name, which the engine keeps.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import date, timedelta
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

from .start_date_evidence import version_bound

_WHAT_TO_DO = (
    "If the source says that the earlier amount applies again, give it a version from "
    "the day that the source states. If that leaves days before it, the earlier "
    "version needs its last day too. If the source states no day, stop and say so. If "
    "the amount doesn't apply again, the earlier version needs its last day, as the "
    "law gives it. If the law gives none and a newer version replaces the amount, "
    "that's the day before the newer one begins. If nothing replaces it, stop and say "
    "so."
)
_HOW_A_DAY = (
    "Write each first and last day as YYYY-MM-DD, as the source states it. The checks "
    "read the years 0001 to 9999. Of the year 0, only the first day 0000-01-01 is "
    "allowed. If the source needs another day, stop and say so."
)
#: The one first day of the year 0 that a file may write. Python has no date for it.
_FIRST_DAY = "0000-01-01"
_NONE = frozenset({"", "~", "null", "Null", "NULL"})
#: The kinds of rules for which the engine makes versions.
_WITH_VERSIONS = frozenset({"parameter", "derived"})
_Versions = list[tuple[date | str | None, date | str | None]]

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
    fix=_HOW_A_DAY,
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
    versions: Sequence[Mapping[str, Any]], own: Collection[tuple[str, str | None]]
) -> tuple[str, str, str, str] | None:
    """The first time that an earlier version is in force again: its own first day, the
    day on which it's back, and the first and the last day of the version that ended.
    Both versions have to be among ``own``, those that the file itself writes."""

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
        if ended is None or back is None or not {days[ended], days[back]} <= set(own):
            continue
        if _order(days[back][0]) < _order(days[ended][0]):
            return days[back][0], day, days[ended][0], last_day
    return None


def _file_rules(content: str) -> list[Mapping[str, Any]]:
    """The rules of the file. The loader leaves each scalar as the file writes it, also
    a name such as ``yes``."""

    rules = yaml.load(content, Loader=yaml.BaseLoader).get("rules")
    listed = rules if isinstance(rules, list) else ()
    return [rule for rule in listed if isinstance(rule, Mapping)]


def _rows(version: Mapping[str, Any]) -> bool:
    values = version.get("values")
    return isinstance(values, Mapping) and bool(values)


def _written_versions(rules: Sequence[Mapping[str, Any]]) -> dict[str, _Versions]:
    """The first and the last day of each version in the file, by the name of its rule:
    a date, or the text if the checks of the validator can't read it as one."""

    found: dict[str, _Versions] = {}
    for rule in rules:
        if rule.get("kind") not in _WITH_VERSIONS:
            continue
        # The engine reads the days beside a formula only if the rule lists no versions.
        listed = rule.get("versions") or (rule,)
        # Of a table, it drops each version without a row.
        with_rows = [one for one in listed if isinstance(one, Mapping) and _rows(one)]
        for version in with_rows or listed:
            if isinstance(version, Mapping):
                first, last = (
                    None if (day := version_bound(version, bound)) in _NONE else day
                    for bound in ("from", "to")
                )
                found.setdefault(str(rule.get("name")), []).append((first, last))
    return found


def _set_by_another(rules: Sequence[Mapping[str, Any]]) -> set[str]:
    """The addresses of the rules that take the versions of another one."""

    found = set()
    for rule in rules:
        relation = rule.get("source_relation")
        if isinstance(relation, Mapping) and relation.get("type") == "sets":
            target, value = (
                str(relation.get(end)).strip() for end in ("target", "value")
            )
            if "#" in value and value != target:  # The engine passes over the others.
                found.add(target)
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
    in_file = _file_rules(content) if rules else []
    written, not_its_own = _written_versions(in_file), _set_by_another(in_file)
    issues: list[str] = []
    for rule in rules:
        if rule.get("id") in not_its_own:
            continue
        name = str(rule.get("name"))
        versions = written.get(name, ())
        others = (
            day
            for first, last in versions
            for day in (None if first == _FIRST_DAY else first, last)
            if isinstance(day, str)
        )
        if other := next(others, None):
            issues.append(
                ValidationIssue(
                    f"[rulespec:version] Rule `{name}`: the file writes the day "
                    f"`{other}`. {_HOW_A_DAY}",
                    check=CHECK_OTHER_DAY,
                    subject=IssueSubject(rule=name),
                )
            )
        own = [(str(first), last and str(last)) for first, last in versions]
        if found := _return(rule.get("versions") or (), own):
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
