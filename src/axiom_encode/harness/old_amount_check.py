"""Refuse a rule that states the old amount of a printed increase.

Numeric recall no longer asks for the old amount of ``The SUA amount increased from
$663 to $686`` (``numeric_recall_old_amounts``). A module that still states it can only
give it a start that the page does not print, or pay an amount that has ended. This
check refuses both, whatever start the version has.

The check reads the ``versions`` of each rule, or the rule itself when it has none: every number of a ``formula`` and every
number of ``values``. A number beside ``*`` or ``/`` is a factor and is not read. When
recall asks for the number of an old amount at another place of the unit, a rule must
state it: the check then says nothing about that number.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.harness.numeric_recall_old_amounts import RULE_OLD_AMOUNT

CHECK_OLD_AMOUNT_STATED = declare_check(
    "complete-source-unit:old-amount/stated",
    title="Rule states the old amount of an increase",
    requires=(
        "No rule version holds an amount that the source names only as the old "
        "amount of an increase from one amount to another."
    ),
    why=(
        "The source prints no period for the old amount, so a version that holds "
        "it has a wrong start or pays an amount that has ended."
    ),
    fix=(
        "Remove the old amount and every rule that reads it. State only the new "
        "amount, with a start that the effective-date checks accept."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/old_amount_check.py:old_amount_issues",
)

_FORMULA_NUMBER = re.compile(
    r"(?<![\w.])(?<![*/])(?<![*/] )[0-9][0-9_]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"(?![\w.])(?! ?[*/])"
)


#: In a longer formula a comma parts two arguments.
_WHOLE_AMOUNT = re.compile(r"\s*[0-9]+(?:,[0-9]+)+(?:\.[0-9]+)?\s*")
#: A quoted text is not an amount. A ``#`` inside it does not open a comment.
_NOT_FORMULA = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"|#.*")


def _numbers(node: Any) -> Iterator[float]:
    if isinstance(node, bool):
        return
    if isinstance(node, (int, float)):
        yield float(str(node))
    elif isinstance(node, str):
        if _WHOLE_AMOUNT.fullmatch(node):
            node = node.replace(",", "")
        for match in _FORMULA_NUMBER.finditer(_NOT_FORMULA.sub(" ", node)):
            yield float(match[0].replace("_", ""))
    elif isinstance(node, dict):
        for value in node.values():
            yield from _numbers(value)
    elif isinstance(node, list):
        for value in node:
            yield from _numbers(value)


def _stated(content: str) -> Iterator[tuple[str, float]]:
    """The name of each rule with each number that a version of it holds."""

    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError):
        return
    rules = payload.get("rules") if isinstance(payload, dict) else None
    for rule in rules if isinstance(rules, list) else ():
        if not isinstance(rule, dict):
            continue
        # The engine reads a rule without versions as its own only version.
        versions = rule.get("versions") or [rule]
        for version in versions if isinstance(versions, list) else ():
            if isinstance(version, dict):
                for number in _numbers([version.get("formula"), version.get("values")]):
                    yield str(rule.get("name")), number


def old_amount_issues(
    content: str,
    source_text: str,
    discharges: Iterable[Any],
    demanded_values: Iterable[float],
    *,
    corpus_citation_path: str,
) -> list[ValidationIssue]:
    """One issue per rule and old amount. ``demanded_values`` are the numbers of the
    unit that keep their demand."""

    demanded = {round(float(value), 2) for value in demanded_values}
    old = {
        round(float(source_text[slice(*item.span)].strip("$").replace(",", "")), 2)
        for item in discharges
        if item.rule == RULE_OLD_AMOUNT
    } - demanded
    if not old:
        return []
    return [
        ValidationIssue(
            f"[complete-source-unit:old-amount] Rule `{name}` states {value:g}, which "
            "the source names only as the old amount of an increase, without a "
            "period for it. Remove it and state only the new amount, "
            "with a start that the effective-date checks accept.",
            check=CHECK_OLD_AMOUNT_STATED,
            subject=IssueSubject(citation=corpus_citation_path),
            expected="the new amount only",
            found=f"`{name}` holds {value:g}",
        )
        for name, value in dict.fromkeys(
            (name, round(number, 2)) for name, number in _stated(content)
        )
        if value in old
    ]
