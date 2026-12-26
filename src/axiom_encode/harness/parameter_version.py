"""The version of a compiled parameter that is in force on one day (#3138).

The engine reads one version of a parameter: of those whose dates hold the
first day of the case's period (``effective_to`` is the last day), the one that
starts last. It refuses a day that no version holds. The engine never sees a
companion case that asserts a parameter itself, because the test runners read
that value from the compiled program. They choose the version here, so that a
case passes only with the amount that the engine would use.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any


def version_in_force(parameter: Mapping[str, Any], start: object) -> Mapping[str, Any]:
    """The version for a period that begins on ``start``, or ``ValueError``.

    ``ParameterVersion::applies_at`` and ``version_at`` of the engine, over the
    ``versions`` that it wrote into the compiled program.
    """

    day = date.fromisoformat(str(start))
    chosen: tuple[date, Mapping[str, Any]] | None = None
    ends: list[date | None] = []
    for version in parameter.get("versions") or []:
        if not isinstance(version, Mapping):
            continue
        first = date.fromisoformat(str(version["effective_from"]))
        end = version.get("effective_to")
        last = None if end is None else date.fromisoformat(str(end))
        ends.append(last)
        if first <= day and (last is None or day <= last):
            if chosen is None or first >= chosen[0]:
                chosen = first, version
    if chosen is not None:
        return chosen[1]
    known = [last for last in ends if last is not None and last < day]
    ended = f"; it ended on {max(known)}" if known and len(known) == len(ends) else ""
    raise ValueError(
        f"parameter `{parameter.get('name')}` has no version at {day}{ended}"
    )
