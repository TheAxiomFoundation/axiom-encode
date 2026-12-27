"""Condition words that an amount decides by itself.

"The excess (if any) of A over B" is zero when B is the larger one, "A (or, if greater,
the B)" is the larger one, and "If the amount is not a multiple of $50, such amount shall
be rounded" asks the amount. No fact of its own switches these words, so no pair of cases
can. A reviewed entry with the reading `amount_decides` settles one such place. How the
result is worked out is for the module's reviewer.
"""

from __future__ import annotations

import re
from typing import NamedTuple

_PART = r"(?:sentence|(?:sub)?(?:section|paragraph)|(?:sub)?clause)"
_PLACE = (
    rf"(?:(?:this|the\s+preceding)\s+{_PART}"
    rf"|{_PART}\s+(?:\([0-9A-Za-z]{{1,5}}\))+(?:\s+of\s+this\s+{_PART})?)"
)
# Plain words that name an amount, and no word that can state a condition.
_WORD = (
    r"(?!(?:and|are|except|if|is|not|only|or|provided|subject|that|unless|when|where|"
    r"which|who|whose|without)\b)[a-z]+(?:-[a-z]+)*"
)


class Form(NamedTuple):
    """One printed form, what its entry asks the reviewer, and what cases must show."""

    printed: re.Pattern[str]
    questions: tuple[str, ...]
    cue: str = ""
    # What one rule must be asserted at, in two cases. A rounding has other checks.
    asserted: str = ""


EXCESS = Form(
    re.compile(r"[Ee]xcess\s*(?:\(\s*if\s+any\s*\)|,\s*if\s+any\s*,)\s*of", re.ASCII),
    (
        "In which case is the second amount larger, and is the result 0 there?",
        "Is the result of this clause itself this difference, without a factor and "
        "without a second rule beside it?",
    ),
    r"if\s+any",
    "in one case at 0 and in another above 0",
)
GREATER = Form(
    re.compile(rf"\(or,\s+if\s+greater,\s+the(?:\s+{_WORD}){{1,8}}\)", re.ASCII),
    (
        "Name a case in which the second amount is the greater one and a case in which "
        "the first is. Work the result out by hand in both: is it the asserted one?",
        "Is the greater of the two amounts used at every place of the rule, and not the "
        "sum, the smaller one or only one of them?",
    ),
    r"if\s+greater",
    "in two cases at different values",
)
ROUNDING = Form(
    re.compile(
        # The amount: which one, and what has been done to it.
        r"[Ii]f\s+(?:the\s+amount\s+of\s+)?(?:any|the)\s+"
        r"(?:(?:resulting|dollar|cost-of-living)\s+)*"
        r"(?P<noun>amount|increase|adjustment)(?:\s+so\s+determined)?"
        rf"(?:\s+(?:(?:(?:as\s+)?(?:increased|adjusted|determined)|after\s+adjustment)"
        rf"\s+under|in|under)\s+{_PLACE})*"
        rf"(?:,\s+after\s+being\s+(?:increased|adjusted)\s+under\s+{_PLACE},)?"
        r"\s+is\s+not\s+a\s+multiple\s+of\s+\$(?P<unit>[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d*),?"
        # The same amount is rounded to a multiple of the same unit.
        r"\s+(?:it|(?:such|the|that)\s+(?:dollar\s+)?(?P=noun)(?:\s+so\s+determined)?)"
        r"\s+(?:shall\s+be|is)\s+rounded\s+to\s+the\s+(?:nearest|next\s+(?:lowest|lower))"
        r"\s+multiple\s+of\s+\$(?P=unit)",
        re.ASCII,
    ),
    ("Which unit, which direction, and what comes out just above the half?",),
)


def form(words: str) -> Form | None:
    """The printed form of an entry's words, and None for any other words."""

    return next(
        (f for f in (EXCESS, GREATER, ROUNDING) if f.printed.fullmatch(words)), None
    )


def is_whole(row, text: str) -> bool:
    """Whether the words of a rounding end where their sentence ends in the text."""

    end = row["physical_start"] + len(row["text"])
    return form(row["text"]) is not ROUNDING or bool(
        re.compile(r"\.(?!\S)").match(text, end)
    )


def is_shown(row, rules, cases) -> bool:
    """Whether two of the module's own cases assert one of the rules as the form asks.

    Both under the same version of that rule.
    """

    from . import source_completeness as sc

    printed = form(row["text"])
    if printed is ROUNDING:
        return True
    module = sc._rulespec_target_base(row["citation_path"])
    for name, rule in rules.items():
        values: dict[int | None, list] = {}
        for case in cases:
            value = sc._rulespec_runtime_decimal(
                sc._test_case_asserted_output_value(case, name)
            )
            if value is not None and sc._case_outputs_belong_to_local_module(
                case, {name: rule}, module
            ):
                version = sc._selected_rule_formula_version_index(rule, case)
                values.setdefault(version, []).append(value)
        values.pop(None, None)
        if any(
            0 in given and max(given) > 0 if printed is EXCESS else len(set(given)) > 1
            for given in values.values()
        ):
            return True
    return False


def leaves_a_condition(branch, text: str, settled) -> bool:
    """Whether a condition word of the clause stands outside the settled places."""

    from . import source_completeness as sc

    return any(
        branch.start <= cue.start()
        and cue.end() <= branch.end
        and not any(start <= cue.start() and cue.end() <= end for start, end in settled)
        for cue in sc._source_exception_or_applicability_matches(
            text, branch_openers=True
        )
    )
