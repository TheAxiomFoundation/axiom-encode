"""Refuse a rule that goes on after the last day of its text.

The corpus can state for a row the first and the last day of its text
(``effective_start`` and ``effective_end``): a table for one fiscal year, a
temporary rule, a replaced edition. A rule made from it without ``effective_to``
answers with the old amount for every later month.

The check reads these two fields of the unit's own row and the versions of the
module. It doesn't read the text, so it can't tell a yearly amount from an age or a
ratio on the same page: the last day holds for each rule. After it the rule gives no
answer until the next edition is encoded.

A row that states only a last day is out of scope. In the corpus that's a plan or a
handbook for one year, and the day is the end of the plan year, not of a rule.

One rule may stay open: a rule that the next year's document doesn't define, and that
the reviewed file of dated series of the same checkout lists by name as carried
forward (:func:`carried_forward_rules`).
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
        "the rule as carried forward from this module on that last day."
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
        "`effective_start` is left alone."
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


def last_day_issues(
    content: str,
    period: TextPeriod | None,
    *,
    corpus_citation_path: str,
    carried_forward: frozenset[str] = frozenset(),
) -> list[ValidationIssue]:
    """One issue for each check that a version of the module fails.

    ``carried_forward`` has the names from :func:`carried_forward_rules`.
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
    for versions in rules.values():
        current = []
        carried = (
            versions[0][0] in carried_forward
            and names.count(versions[0][0]) == 1
            and _may_stay_open(versions, period)
        )
        for name, place, first, last in versions:
            where = f"`{name}` at `{place}`"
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
        # held to the last day. A version that begins after the text comes too late.
        starts = [first for _, _, first, _ in versions if isinstance(first, date)]
        begun = [first for first in starts if first <= period.last]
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
            f"'{period.last}'` on each of them"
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
