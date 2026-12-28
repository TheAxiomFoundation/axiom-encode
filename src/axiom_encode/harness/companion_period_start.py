"""Name the test period to use when a case begins before its rule starts (#2940).

The engine selects one version of an output, the one in force on the first day
of the case's period. A rule that starts on 2026-04-02 has no version on
2026-04-01, so a case with ``period: 2026-04`` cannot run. The engine then says
only "no formula version at 2026-04-01". This module finds the same case from
the compiled program, and names the first full period of the same length on
which every asserted output is in force.

It refuses nothing and changes no message. The case runs, the engine refuses a
late derived output and the runner a late parameter, and their words stay as
they are: a waiver binds the exact text of a finding, so new words would change
the fingerprint of every waiver that holds it. The advice travels beside the
text, in ``expected`` and ``found`` of the typed finding, and the feedback for
the next try shows both with the fix of the check.

It speaks only where every version of an asserted output starts after the first
day of the period. A case that begins in a gap between two versions, after the
last one, or before the start of a rule that the asserted output only reads
stays with the engine.
"""

from __future__ import annotations

import contextlib
from calendar import monthrange
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.yaml_serialization import safe_dump_yaml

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
        "If the expected value names a period, set the case's `period` to it: it is "
        "the first full period after the start. Otherwise, choose a period that "
        "begins on or after the stated date, while every asserted output is in "
        "force. Keep the rule's source-based start date."
    ),
    cause="encoder_output",
    gate="tests",
    site=("axiom_encode/harness/companion_period_start.py:period_before_start"),
)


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


def first_month_from(day: date) -> str:
    """The first month that begins on or after ``day``, as a case writes it."""

    return _add_months(day, day.day > 1).isoformat()[:7]


def _period_at_or_after(
    start: date, end: date, target: date
) -> tuple[date, date] | None:
    """Round a version start up to a boundary of the original period."""
    after = end + timedelta(days=1)
    months = (after.year - start.year) * 12 + after.month - start.month
    if start.day == after.day == 1:
        offset = (target.year - start.year) * 12 + target.month - start.month
        steps = (offset + (target.day > 1) + months - 1) // months
        begin = _add_months(start, steps * months)
        last = _add_months(begin, months - 1)
        return begin, last.replace(day=monthrange(last.year, last.month)[1])
    length = (after - start).days
    if length in (1, 7):
        begin = target + timedelta(days=(start - target).days % length)
        return begin, begin + timedelta(days=length - 1)
    if months == 12 and start.day == after.day:
        begin = start.replace(year=target.year)
        if begin < target:
            begin = begin.replace(year=begin.year + 1)
        return begin, begin.replace(year=begin.year + 1) - timedelta(days=1)
    return None


def _written(written: object, period: Mapping[str, Any], start: date, end: date) -> str:
    """A period in the form in which the case writes its own."""

    if isinstance(written, Mapping):
        fields = {k: period[k] for k in ("period_kind", "name") if k in period}
        return safe_dump_yaml(
            {**fields, "start": start, "end": end},
            default_flow_style=True,
            sort_keys=False,
            width=10**9,
            default_style='"' if "\n" in str(fields.get("name")) else None,
        ).strip()
    return start.isoformat() if start == end else start.isoformat()[:7]


@dataclass(frozen=True)
class PeriodBeforeStart:
    """What to tell the next try about a case that begins before a start."""

    case_name: str
    start: date
    named: str | None  # the period to use, in the case's own form
    first: date  # the latest start among the late outputs
    found: str

    def typed(self, message: str) -> ValidationIssue:
        """``message``, letter for letter, with the advice in its typed fields."""

        return ValidationIssue(
            message,
            check=CHECK_PERIOD_BEFORE_START,
            subject=IssueSubject(test_case=self.case_name, field="period"),
            expected=self.named
            or f"a period that begins on or after {self.first}, while every "
            "asserted output is in force",
            found=self.found,
        )

    def of_refusal(self, message: str) -> str:
        """The advice with the engine's refusal of the case's first day.

        Any other failure of the run keeps its own form: the period does not
        explain it.
        """

        prefix = f"Test case `{self.case_name}` execution failed: derived `"
        refused = f"` has no formula version at {self.start}"
        if message.startswith(prefix) and message.endswith(refused):
            return self.typed(message)
        return message


def period_before_start(
    *,
    case_name: str,
    written: object,
    period: Mapping[str, Any],
    derived: Sequence[Mapping[str, Any]],
    parameters: Sequence[Mapping[str, Any]] = (),
) -> PeriodBeforeStart | None:
    """The advice for a case that begins before an asserted output starts.

    ``written`` is the case's own ``period`` value and ``period`` its engine
    form. ``derived`` and ``parameters`` are the compiled items that the case
    asserts.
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
    if start <= end and len(versions) == len(derived) + len(parameters):
        # A date near the end of the calendar has no later period to name.
        with contextlib.suppress(ValueError, OverflowError):
            # A new common window can only open when a version starts.
            for target in sorted(
                {a for days in versions for a, _ in days if a >= first}
            ):
                candidate = _period_at_or_after(start, end, target)
                if candidate is None:
                    break
                begin, last = candidate
                if all(any(a <= begin <= b for a, b in days) for days in versions):
                    named = _written(written, period, begin, last)
                    break
    begins = _written(written, period, start, end)
    return PeriodBeforeStart(
        case_name=case_name,
        start=start,
        named=named,
        first=first,
        found=f"{begins}, which begins on {start}, before the start {first}: "
        f"{outputs} at {start}",
    )
