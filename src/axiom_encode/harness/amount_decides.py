"""Condition words that an amount decides by itself.

"The excess (if any) of A over B" is zero when B is the larger one, and "If the amount is
not a multiple of $50, such amount shall be rounded" asks the amount. No fact of its own
switches these words, so no pair of cases can. A reviewed entry with the reading
`amount_decides` settles one such place.

Which amounts, in which order and rounded which way is for the module's reviewer.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

_EXCESS = r"\bexcess\s*(?:\(\s*if\s+any\s*\)|,\s*if\s+any\s*,)\s*of\b"
_PART = r"(?:sentence|(?:sub)?(?:section|paragraph)|(?:sub)?clause)"
_PLACE = (
    rf"(?:(?:this|the\s+preceding)\s+{_PART}"
    rf"|{_PART}\s+(?:\([0-9A-Za-z]{{1,5}}\))+(?:\s+of\s+this\s+{_PART})?)"
)
_ROUNDING = (
    # The amount: which one, and what has been done to it.
    r"\bIf\s+(?:the\s+amount\s+of\s+)?(?:any|the)\s+"
    r"(?:(?:resulting|dollar|cost-of-living)\s+)*"
    r"(?P<noun>amount|increase|adjustment)(?:\s+so\s+determined)?"
    rf"(?:\s+(?:(?:(?:as\s+)?(?:increased|adjusted|determined)|after\s+adjustment)"
    rf"\s+under|in|under)\s+{_PLACE})*"
    rf"(?:,\s+after\s+being\s+(?:increased|adjusted)\s+under\s+{_PLACE},)?"
    r"\s+is\s+not\s+a\s+multiple\s+of\s+\$(?P<unit>[1-9][\d,]*),?"
    # The same amount is rounded to a multiple of the same unit.
    r"\s+(?:it|(?:such|the|that)\s+(?:dollar\s+)?(?P=noun)(?:\s+so\s+determined)?)"
    r"\s+(?:shall\s+be|is)\s+rounded\s+to\s+the\s+(?:nearest|next\s+(?:lowest|lower))"
    r"\s+multiple\s+of\s+\$(?P=unit)(?![\d,]*\d)"
)
_FORM = re.compile(rf"{_EXCESS}|{_ROUNDING}", re.IGNORECASE)
_ZERO_FIRST = re.compile(r"\s*0(?:\.0+)?\s*,")
_ZERO_LAST = re.compile(r",\s*0(?:\.0+)?\s*\Z")

ADVICE = (
    ", except at a place marked `the amount decides`: the amount itself decides its words, "
    "so no pair can switch them. Add no yes/no input there. The place needs a reviewed "
    "entry, which is no part of this module"
)
MARK = "the amount decides"


def is_form(words: str) -> bool:
    """Whether an entry's words are one of the two printed forms, and no more."""

    return _FORM.fullmatch(words) is not None


def decides_alone(text: str) -> bool:
    """Whether every condition word of a clause stands in such a form."""

    rest = _FORM.sub(" ", text)
    return rest != text and not sc._source_exception_or_applicability_matches(
        rest, branch_openers=True
    )


def has_sign(
    words: str, rules: Mapping[str, dict[str, Any]], cases: Sequence[dict[str, Any]]
) -> bool:
    """The least that rules of the place show; a necessary sign and no proof.

    For "(if any)", one of them holds a floor at zero, and cases assert it once at zero
    and once above. For a rounding, there is one.
    """

    if "multiple" in words:
        return bool(rules)
    for name, rule in rules.items():
        if any(
            _ZERO_FIRST.match(call) or _ZERO_LAST.search(call)
            for version in rule["versions"]
            for call in sc._balanced_call_operands(
                sc._mask_formula_comments(str(version.get("formula"))), "max"
            )
        ):
            values = [
                sc._rulespec_runtime_decimal(
                    sc._test_case_asserted_output_value(case, name)
                )
                for case in cases
            ]
            if 0 in values and any(value is not None and value > 0 for value in values):
                return True
    return False


def hint(words: str) -> str:
    """What the finding says of a place whose entry has no such rule yet."""

    if "multiple" in words:
        return f" The entry for `{words}` needs a rule that cites this clause."
    return (
        f" The entry for `{words}` needs one rule that cites this clause, holds a floor at "
        "zero, `max(0, ...)`, and is asserted in one case at 0 and in another above 0."
    )
