""" "If the amount is not a multiple of $50, it shall be rounded": shown by two amounts.

The amount itself decides this "if". So no pair of cases can switch it alone, unless a
file adds a yes/no fact that can contradict the amount. The exception-pair check takes a
clause that is this one sentence and nothing else as shown by asserted values:

    If <an amount> is not a multiple of $N, <that amount> shall be rounded
    to the <nearest | next lowest | next lower> multiple of $N.

A rule of its path reads the amount before the rounding. Each case that asserts the rule
also states that amount, and the result is a multiple of $N, less than $N away from it.
In one case the amount is such a multiple already, so it stays, and in one it isn't.

Anything else stays as it was. The rounding checks read the sentence as before.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

from . import source_completeness as sc

_PART = r"(?:sentence|(?:sub)?(?:section|paragraph)|(?:sub)?clause)"
_PLACE = (
    rf"(?:(?:this|the\ preceding)\ {_PART}"
    rf"|{_PART}\ (?:\([0-9A-Za-z]{{1,5}}\))+(?:\ of\ this\ {_PART})?)"
)
_SENTENCE = re.compile(
    # The marker and the heading.
    r"(?:\([0-9A-Za-z]{1,5}\)\ )*"
    r"(?:(?:Rounding|In\ general|Disqualified\ income\ threshold\ amount)\.?[\ —])?"
    # The amount: which one, and what has been done to it.
    r"If\ (?:the\ amount\ of\ )?(?:any|the)\ (?:(?:resulting|dollar|cost-of-living)\ )*"
    r"(?P<noun>amount|increase|adjustment)(?:\ so\ determined)?"
    rf"(?:\ (?:(?:(?:as\ )?(?:increased|adjusted|determined)|after\ adjustment)\ under"
    rf"|in|under)\ {_PLACE})*"
    rf"(?:,\ after\ being\ (?:increased|adjusted)\ under\ {_PLACE},)?"
    r"\ is\ not\ a\ multiple\ of\ \$(?P<unit>[1-9][\d,]*),?"
    # The same amount is rounded to a multiple of the same unit.
    r"\ (?:it|(?:such|the|that)\ (?:dollar\ )?(?P=noun)(?:\ so\ determined)?)"
    r"\ (?:shall\ be|is)\ rounded\ to\ the\ (?:nearest|next\ (?:lowest|lower))"
    r"\ multiple\ of\ \$(?P=unit)\.?",
    re.IGNORECASE,
)
_NOTE = (
    " The amount decides `is not a multiple of`, so no pair can switch it alone: add no "
    "yes/no input for it. It is shown when a rule of its path reads the amount before the "
    "rounding, each case that asserts the rule also states that amount, and in one of "
    "them it is a multiple already and stays, in another it isn't and is rounded."
)


def roundings_left(
    missing: Sequence[Any],
    *,
    notes: dict[Any, str],
    principal_rules: Mapping[str, dict[str, Any]],
    principal_rule_paths: dict[str, set[tuple[str, ...]]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
) -> tuple[Any, ...]:
    """The conditions that still need a pair; such a sentence among them gets a note."""

    left = []
    for branch in missing:
        sentence = _SENTENCE.fullmatch(sc._collapse_text(branch.text))
        if sentence is not None:
            unit = int(sentence["unit"].replace(",", ""))
            if any(
                _shows_both(
                    name, principal_rules[name], unit, asserted_by_rule.get(name, ())
                )
                for name in sc._rules_covering_branch(branch, principal_rule_paths)
                if branch.required_principal_output in (None, name)
            ):
                continue
            notes[branch] = notes.get(branch, "") + _NOTE
        left.append(branch)
    return tuple(left)


def _shows_both(
    name: str, rule: dict[str, Any], unit: int, cases: Sequence[dict[str, Any]]
) -> bool:
    """Whether the cases round one amount that the rule reads, and keep a multiple."""

    formula = sc._mask_formula_comments(sc._rule_formula_text(rule))
    for amount in set(sc._FORMULA_IDENTIFIER.findall(formula)):
        was_multiple = set()
        for case in cases:
            before, after = _stated(case, amount), _stated(case, name)
            if before is None or after is None:
                break
            if after % unit or abs(after - before) >= unit:
                break
            was_multiple.add(before % unit == 0)
        else:
            if was_multiple == {True, False}:
                return True
    return False


def _stated(case: dict[str, Any], name: str) -> Fraction | None:
    """The amount that a case asserts for a name or gives as its input."""

    value = sc._rulespec_runtime_decimal(
        sc._test_case_asserted_output_value(case, name)
    )
    if value is None:
        inputs = sc._case_input_formula_environment(case) or {}
        value = sc._rulespec_runtime_decimal(inputs.get(name))
    return None if value is None else Fraction(value)
