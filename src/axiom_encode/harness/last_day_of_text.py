"""Refuse a rule that goes on after the last day of its text.

The corpus can state for a row the first and the last day of its text
(``effective_start`` and ``effective_end``): a table for one fiscal year, a
temporary rule, a replaced edition. A rule made from it without ``effective_to``
answers with the old amount for every later month.

The check reads these two fields of the unit's own row and the versions of the
module. It doesn't read the text, so it can't tell a yearly amount from an age or a
ratio on the same page: the last day holds for each rule. After it the rule gives no
answer until the next edition is encoded.

A plan for one year whose row states both days is read as any other text for one
year. A row that states only a last day is out of scope: nothing says from when.

A rule may stay open if the next year's document doesn't define it, and the reviewed
file of dated series of the same checkout lists it by name as carried forward
(:func:`carried_forward_rules`).

A reviewed repair is no new encode: a version that the signed module already has, with
the same start and the same end, is left alone (:func:`_carried_versions`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.dated_rule_join import SERIES_PATH, load_series

FIRST_DAY_FIELD = "effective_start"
LAST_DAY_FIELD = "effective_end"

_SITE = "axiom_encode/harness/last_day_of_text.py:last_day_issues"
_WHY = (
    "The engine runs a version until its `effective_to`. A version that goes on "
    "after the last day of its text answers with an old amount, and nothing says so."
)
_FIX = (
    "Set `effective_to` of the version to the `effective_end` of the unit's row. Do "
    "this for each rule of the module, also for one that looks lasting, such as an "
    "age or a ratio: the day holds for the whole text."
)

CHECK_NO_LAST_DAY = declare_check(
    "complete-source-unit:effective-date/no-last-day",
    title="A version has no last day, and the corpus states one for its text",
    requires=(
        "In a new candidate whose corpus row states `effective_start` and "
        "`effective_end`, each version of each rule has an `effective_to`. The newest "
        "version of a rule may be open if the checkout's file of dated series lists "
        "the rule as carried forward from this module on that last day. A version that "
        "a reviewed repair doesn't change is left alone."
    ),
    why=_WHY,
    fix=_FIX,
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)

CHECK_OTHER_LAST_DAY = declare_check(
    "complete-source-unit:effective-date/other-last-day",
    title="A rule ends on another day than its text",
    requires=(
        "In a new candidate whose corpus row states `effective_start` and "
        "`effective_end`, no version ends after `effective_end`, and the newest "
        "version of a rule ends on that day. A rule whose versions all ended before "
        "`effective_start` is left alone, and so is a version that a reviewed repair "
        "doesn't change."
    ),
    why=_WHY,
    fix=_FIX,
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)


@dataclass(frozen=True)
class TextPeriod:
    """The first and the last day that the corpus row states for its text."""

    first: date
    last: date


def _day(value: object) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def text_period(metadata: Mapping[str, Any] | None) -> TextPeriod | None:
    """The period of a row's text, or ``None`` when the row doesn't state one."""

    if not isinstance(metadata, Mapping):
        return None
    first, last = (
        _day(metadata.get(FIRST_DAY_FIELD)),
        _day(metadata.get(LAST_DAY_FIELD)),
    )
    if first is None or last is None or last < first:
        return None
    return TextPeriod(first, last)


def carried_forward_rules(checkout: Path, module: str, last: date) -> frozenset[str]:
    """The rules of ``module`` that a dated series carries on after ``last``.

    ``module`` is an import target such as ``us:policies/x``. The file of the series is
    ``.axiom/dated-rule-series.json`` of ``checkout``, the module's own repository. The
    period that lists the module must end on ``last``, and it gives a reason for each
    rule. A file that is missing, linked or not valid as a whole lists nothing.
    """

    path = Path(checkout) / SERIES_PATH
    if path.is_symlink() or path.parent.is_symlink():
        return frozenset()
    try:
        series = load_series(Path(checkout))
    except (OSError, ValueError, RecursionError):
        return frozenset()
    return frozenset(
        name
        for item in series
        for period in item.periods
        if module in period.modules and period.end == last
        for name in period.carried_forward
    )


def _may_stay_open(
    versions: list[tuple[str, str, object, object]], period: TextPeriod
) -> bool:
    """Whether only the newest version is open, and it began by the last day."""

    starts = [first for _, _, first, _ in versions]
    opened = [first for _, _, first, last in versions if last is None]
    return (
        all(isinstance(first, date) for first in starts)
        and len(opened) == 1
        and starts.count(opened[0]) == 1
        and opened[0] == max(starts)
        and opened[0] <= period.last
    )


def _carried_versions(
    content: str, predecessor: str | None
) -> frozenset[tuple[int, str]]:
    """The ``(rule index, field)`` places of the versions that a repair leaves as is.

    The start is carried (``carried_start_sites``), and the end is the same day, or
    both versions are open.
    """

    from .start_date_evidence import carried_start_sites, stated_periods

    sites = carried_start_sites(content, predecessor)
    if predecessor is None or not sites:
        return frozenset()
    before = {(item[0], item[2]): item[4] for item in stated_periods(predecessor)}
    return frozenset(
        (index, place)
        for index, _, place, _, last in stated_periods(content)
        if (index, place) in sites and before.get((index, place), "") == last
    )


def last_day_issues(
    content: str,
    period: TextPeriod | None,
    *,
    corpus_citation_path: str,
    carried_forward: frozenset[str] = frozenset(),
    predecessor: str | None = None,
) -> list[ValidationIssue]:
    """One issue for each check that a version of the module fails.

    ``carried_forward`` has the names from :func:`carried_forward_rules`.
    ``predecessor`` is the signed module that a reviewed repair changes.
    """

    from .start_date_evidence import stated_periods

    if period is None:
        return []
    rules: dict[int, list[tuple[str, str, object, object]]] = {}
    for index, name, place, first, last in stated_periods(content):
        rules.setdefault(index, []).append((name, place, first, last))
    open_places: list[str] = []
    other: list[tuple[str, str]] = []
    names = [versions[0][0] for versions in rules.values()]
    unchanged = _carried_versions(content, predecessor)
    for index, versions in rules.items():
        current = []
        carried = (
            versions[0][0] in carried_forward
            and names.count(versions[0][0]) == 1
            and _may_stay_open(versions, period)
        )
        for name, place, first, last in versions:
            where = f"`{name}` at `{place}`"
            if (index, place) in unchanged:
                continue
            if last is None:
                if not carried:
                    open_places.append(where)
            elif not isinstance(last, date) or last > period.last:
                other.append((where, str(last)))
            # A version that ran and ended before the text began is an amount
            # that the page prints again.
            elif isinstance(first, date) and not first <= last < period.first:
                current.append((first, last, where))
        # An open version may be the newest one, and an ended one before it is not
        # held to the last day. A version that begins after the text comes too late,
        # and one that ended before it hides nothing.
        starts = [first for _, _, first, _ in versions if isinstance(first, date)]
        begun = [
            first
            for _, _, first, last in versions
            if isinstance(first, date)
            and first <= period.last
            and not (isinstance(last, date) and first <= last < period.first)
        ]
        newest = max(begun or starts, default=None)
        other += [
            (where, str(last))
            for first, last, where in current
            if first >= newest and last != period.last
        ]
    text = (
        f"the corpus row states `{FIRST_DAY_FIELD}` `{period.first}` and "
        f"`{LAST_DAY_FIELD}` `{period.last}` for the whole text of this unit"
    )
    problems = []
    if open_places:
        reason = (
            f"{len(open_places)} version(s) have no `effective_to` "
            f"({_listed(open_places)}), but {text}. Set `effective_to: "
            f"'{period.last}'` on the newest version of each rule. An older version "
            "ends on the day before the next one starts, and no version starts after "
            "the last day"
        )
        problems.append((CHECK_NO_LAST_DAY, reason, "none"))
    if other:
        places = _listed([f"{where}: `{last}`" for where, last in other])
        reason = (
            f"{len(other)} version(s) end on another day ({places}), but {text}. "
            f"The newest version of a rule ends on `{period.last}`"
        )
        problems.append((CHECK_OTHER_LAST_DAY, reason, other[0][1]))
    return [
        ValidationIssue(
            f"[complete-source-unit:effective-date] {reason}.",
            check=check,
            subject=IssueSubject(
                citation=corpus_citation_path or None, field="versions[].effective_to"
            ),
            expected=period.last.isoformat(),
            found=seen,
        )
        for check, reason, seen in problems
    ]


def _listed(places: list[str]) -> str:
    more = f" and {len(places) - 5} more" if len(places) > 5 else ""
    return ", ".join(places[:5]) + more
