"""Ask for a case just across a printed edge, beside the one at the edge.

A case at exactly $500 shows what the rule gives there. It doesn't show that anything
changes: a rule with ``>`` where the law says "at least" passes if the expected value was
copied from it. The case across the edge has to come out differently, so the two together
hold the sign.

``missing_neighbour`` looks at a case that already counts at the edge
(``complete-source-unit:tests/boundary-unexercised``) and at the other cases that assert
the same output. It returns ``None`` if one of them gives the same input a value just
across the edge, and also where no such value exists or it isn't certain which side is
the other one.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

#: "Just across" is at most one unit away: a dollar, a person, a day, a month. A
#: percentage given as a ratio (0.25) may be one percentage point away.
UNIT_STEP: Final = 1.0
RATIO_STEP: Final = 0.01
_TOLERANCE: Final = 1e-9

_WHOLE_NUMBER_TYPES: Final = frozenset({"integer", "int", "count"})
_GROUP = (
    r"(?:household|family|assistance_unit|filing_unit|budget_unit|unit|group|couple)"
)
_PEOPLE = r"(?:members?|persons?|people|individuals?)"
#: A name that counts everybody in a household: nobody is in a household of 0.
_SIZE_OF_A_GROUP = re.compile(
    rf"(?:^|_)(?:{_GROUP}(?:_{_PEOPLE})?_(?:size|count|number)|"
    rf"(?:size|number)_(?:of_)?(?:{_PEOPLE}_)?(?:in_|of_)?(?:the_)?{_GROUP})(?:_|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MissingNeighbour:
    """The input, its value at the edge and the side that no case tries."""

    rule_name: str
    input_name: str
    value: float
    above: bool
    ratio: bool
    case_names: tuple[str, ...]

    def suggestion(self, dtype: str) -> str:
        """The nearest value across the edge that suits the input."""

        kind = dtype.strip().lower()
        if kind in _WHOLE_NUMBER_TYPES:
            steps = (1.0,)
        elif self.ratio:
            steps = (0.0001,)
        elif kind == "money":
            steps = (0.01, 1.0)
        else:
            steps = (1.0,)
        sign = 1 if self.above else -1
        near = [self.value + sign * step for step in steps]
        return " or ".join(f"{round(value, 6):.10g}" for value in near if value >= 0)


def missing_neighbour(
    rule_name: str,
    *,
    at_edge: Iterable[tuple[str, str, float]],
    given: Mapping[str, Sequence[float]],
    above: bool,
    printed_percentage: float | None,
) -> MissingNeighbour | None:
    """The neighbour that no case of ``rule_name`` tries, or ``None``.

    ``at_edge`` holds, for each case that counts at the edge, its name, the input that is
    compared with the edge and the input's value. ``given`` holds every value that the
    cases of this rule give each of these inputs. ``printed_percentage`` is the edge as a
    ratio if the source prints a percentage.
    """

    found = tuple(at_edge)
    for _case, name, value in found:
        ratio = printed_percentage is not None and abs(value - printed_percentage) <= (
            _TOLERANCE
        )
        step = RATIO_STEP if ratio else UNIT_STEP
        if not above and (
            value <= _TOLERANCE  # below zero
            or (value <= 1 and not ratio and _SIZE_OF_A_GROUP.search(name))
        ):
            return None
        if any(
            _TOLERANCE
            < (other - value if above else value - other)
            <= step + _TOLERANCE
            for other in given.get(name, ())
        ):
            return None
    if not found:
        return None
    _case, name, value = found[0]
    return MissingNeighbour(
        rule_name=rule_name,
        input_name=name,
        value=value,
        above=above,
        ratio=printed_percentage is not None
        and abs(value - printed_percentage) <= _TOLERANCE,
        case_names=tuple(
            dict.fromkeys(case for case, other, _value in found if other == name)
        ),
    )


def finding_text(
    missing: Sequence[tuple[str, MissingNeighbour]],
    input_declarations: Mapping[str, Mapping[str, Any]],
    *,
    limit: int,
) -> str:
    """One sentence for each edge, and what to add."""

    parts = []
    for label, one in missing[:limit]:
        dtype = str((input_declarations.get(one.input_name) or {}).get("dtype") or "")
        cases = ", ".join(f"`{name}`" for name in one.case_names[:3])
        side = "above" if one.above else "below"
        parts.append(
            f"{label}: {cases} has `{one.input_name}` = {one.value:.10g}, and no case that "
            f"asserts `{one.rule_name}` gives it a value just {side}, such as "
            f"{one.suggestion(dtype)}"
        )
    more = len(missing) - len(parts)
    if more > 0:
        parts.append(f"{more} more edge(s)")
    return (
        "; ".join(parts)
        + ". Add a case with the same period and the same other facts for "
        "each, and assert the same output with the amount that the source gives there."
    )
