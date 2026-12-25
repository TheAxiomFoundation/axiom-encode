"""Name the test period to use when a case begins before its rule starts (#2940).

The engine selects one version of an output, the one in force on the first day
of the case's period. A rule that starts on 2026-04-02 has no version on
2026-04-01, so a case with ``period: 2026-04`` cannot run. The engine then says
only "no formula version at 2026-04-01". This module finds the same case from
the compiled program before the engine runs, and names the first full period of
the same length on which every asserted output is in force.

The finding refuses no case that could pass: it stands only where every version
of an asserted output starts after the first day of the period. There the engine
always refuses a derived output, and the runner a parameter. A case that begins in a gap between two
versions, after the last one, or before the start of a rule that the asserted
output only reads stays with the engine. Nothing is rewritten here.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from datetime import date, timedelta
from itertools import islice
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

CHECK_PERIOD_BEFORE_START = declare_check(
    "tests:period/before-start",
    title="A companion case begins before the rule that it asserts starts",
    requires=(
        "The first day of a companion case's period is on or after the first "
        "start of every output that the case asserts."
    ),
    why=(
        "The engine runs the version in force on the first day of the period. "
        "A rule that starts inside a month has no version on the first day of "
        "that month, so the case cannot run."
    ),
    fix=(
        "Set the case's `period` to the period that the issue names. Keep the "
        "start date of the rule: it rests on the source, not on the test."
    ),
    cause="encoder_output",
    gate="tests",
    site=("axiom_encode/harness/companion_period_start.py:period_before_start_issue"),
)

#: How many later periods are tried before none is named: 54 years of days.
_PERIODS_TRIED = 20_000


def _version_days(item: Mapping[str, Any]) -> list[tuple[date, date]] | None:
    """First and last day of each version, or ``None`` when one is unreadable."""

    versions = item.get("versions")
    if not isinstance(versions, list) or not versions:
        return None
    days: list[tuple[date, date]] = []
    for version in versions:
        if not isinstance(version, Mapping):
            return None
        end = version.get("effective_to")
        try:
            days.append(
                (
                    date.fromisoformat(str(version.get("effective_from"))),
                    date.max if end is None else date.fromisoformat(str(end)),
                )
            )
        except ValueError:
            return None
    return days


def starts_after(item: Mapping[str, Any], day: date) -> bool:
    """Whether every version of a compiled output starts after ``day``."""

    days = _version_days(item)
    return days is not None and day < min(first for first, _last in days)


def _add_months(day: date, months: int) -> date:
    index = day.year * 12 + day.month - 1 + months
    return date(index // 12, index % 12 + 1, 1)


def _next_start(start: date, after: date) -> date | None:
    """The first day of the period that follows ``start`` to the day before ``after``.

    ``None`` when the length has no rhythm to follow. Whole calendar months
    step by their own number of months, a day and a week by their days, and a
    year with another first day by a year.
    """

    months = (after.year - start.year) * 12 + after.month - start.month
    if start.day == after.day == 1:
        return _add_months(after, months)
    if (after - start).days in (1, 7):
        return after + (after - start)
    if months == 12 and start.day == after.day:
        return after.replace(year=after.year + 1)
    return None


def _later_periods(start: date, end: date) -> Iterator[tuple[date, date]]:
    """The periods of the same length and rhythm that follow this one."""

    after = end + timedelta(days=1)
    while (following := _next_start(start, after)) is not None:
        start, after = after, following
        yield start, after - timedelta(days=1)


def _written(written: object, period: Mapping[str, Any], start: date, end: date) -> str:
    """A period in the form in which the case writes its own."""

    if isinstance(written, Mapping):
        fields = {k: period[k] for k in ("period_kind", "name") if k in period}
        return yaml.safe_dump(
            {**fields, "start": start, "end": end},
            default_flow_style=True,
            sort_keys=False,
            width=10**9,
            default_style='"' if "\n" in str(fields.get("name")) else None,
        ).strip()
    return start.isoformat() if start == end else start.isoformat()[:7]



def period_before_start_issue(
    *,
    case_name: str,
    written: object,
    period: Mapping[str, Any],
    derived: Sequence[Mapping[str, Any]],
    parameters: Sequence[Mapping[str, Any]] = (),
) -> ValidationIssue | None:
    """The finding for a case that begins before an asserted output starts.

    ``written`` is the case's own ``period`` value and ``period`` its engine
    form. ``derived`` and ``parameters`` are the compiled items that the case
    asserts. The message keeps the engine's words "has no formula version at"
    for a derived output, because other code reads them.
    """

    try:
        start = date.fromisoformat(str(period["start"]))
        end = date.fromisoformat(str(period["end"]))
    except ValueError:
        # A timestamp, for example: the run of the case reports it.
        return None
    versions: list[list[tuple[date, date]]] = []
    late: list[tuple[date, str]] = []
    for kind, items in (("derived", derived), ("parameter", parameters)):
        for item in items:
            days = _version_days(item)
            if days is None:
                continue
            versions.append(days)
            if starts_after(item, start):
                first = min(day for day, _last in days)
                what = "formula version" if kind == "derived" else "version"
                late.append((first, f"{kind} `{item.get('name')}` has no {what}"))
    if not late:
        return None
    first = max(day for day, _output in late)
    outputs = " and ".join(output for _day, output in late)
    named: str | None = None
    if start <= end:
        # A date near the end of the calendar has no later period to name.
        with contextlib.suppress(ValueError, OverflowError):
            for begin, last in islice(_later_periods(start, end), _PERIODS_TRIED):
                if all(any(a <= begin <= b for a, b in days) for days in versions):
                    named = _written(written, period, begin, last)
                    break
    use = (
        f"use `{named}`, the first full period after the start"
        if named is not None
        else f"use a period that begins on or after `{first}`, while every "
        "asserted output is in force"
    )
    begins = _written(written, period, start, end)
    return ValidationIssue(
        f"Test case `{case_name}`: the period `{begins}` begins on {start}, before "
        f"the start {first}: {outputs} at {start}. In this case, {use}.",
        check=CHECK_PERIOD_BEFORE_START,
        subject=IssueSubject(test_case=case_name, field="period"),
        expected=named,
        found=begins,
    )
