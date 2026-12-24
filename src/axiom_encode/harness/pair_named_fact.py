"""Refuse a pair on one shared word while a better named fact stands beside it.

A fact with a one- or two-word name counts for a condition when one of those
words occurs there (#2862). In a law about trusts, ``trust_is_revocable`` then
shows "if the trust is a covered trust", though the same formula reads
``covered_trust``, which no case switches. Words can't tell whether a name means
the same as the condition. But when another yes-or-no fact of the same formula
says every one of its words there, and more of them, and gives the same exception
by itself, the module names the fact that the condition turns on, and some pair has
to switch that one. A fact that the exception only mentions ("unless the surviving
spouse remarries") doesn't give it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc


def _words(name: str) -> tuple[str, ...]:
    return sc._source_selector_distinctive_tokens(sc._normalized_selector_name(name))


def _found(words: Sequence[str], text: str) -> set[str]:
    return {
        word
        for word in words
        if sc._source_selector_token_matches(text, word, selector_tokens=words)
    }


def _gives_the_exception(
    rule: dict[str, Any],
    fact: str,
    active: bool,
    ordinary: dict[str, Any],
    exception: dict[str, Any],
    *,
    known: dict[str, Any],
    formula_environment: dict[str, Any],
) -> bool:
    """Whether the fact alone turns the ordinary case into the exception's result."""

    if known.get(fact) is active:
        return False
    execution = sc._case_formula_execution_with_boolean_selector(
        rule,
        ordinary,
        selector_name=fact,
        selector_value=active,
        formula_environment=formula_environment,
        dependency_environment={
            name: value
            for name, value in known.items()
            if name not in sc._case_input_formula_environment(ordinary)
        },
    )
    if execution is None:
        return False
    return sc._formula_runtime_values_equal(
        sc._formula_execution_runtime_value(execution),
        sc._test_case_asserted_output_value(exception, str(rule.get("name"))),
    )


def better_named_fact(
    witness: Any,
    condition_text: str,
    *,
    principal_rules: dict[str, dict[str, Any]],
    asserted_cases: Sequence[Mapping[str, Any]],
    formula_environment: dict[str, Any],
) -> str | None:
    """The fact beside the switched one that the condition names in full."""

    if (
        witness.numeric_transition is not None
        or witness.calendar_attainment_age is not None
    ):
        return None
    # A result after the condition ("..., the credit is zero") names no fact.
    condition = sc._collapse_text(sc._condition_without_effect(condition_text)).lower()
    words = _words(witness.selector_name)
    found = _found(words, condition)
    if len(words) > 2 or len(found) == len(words):
        return None
    pair = [case for case in asserted_cases if id(case) in witness.case_pair_identity]
    if len(pair) != 2:
        return None
    rule = principal_rules[witness.rule_name]
    values = [
        {
            **(sc._case_input_formula_environment(case) or {}),
            **sc._case_dependency_environment(
                principal_rules,
                case,
                formula_environment=formula_environment,
                require_asserted_value=False,
            ),
        }
        for case in pair
    ]
    if values[0].get(witness.selector_name) is witness.active_value:
        pair, values = pair[::-1], values[::-1]
    formula = sc._rule_formula_text_for_case(rule, pair[0]) or ""
    for fact in sorted(sc._formula_read_names(formula) - {witness.selector_name}):
        other = _words(fact)
        if (
            isinstance(values[0].get(fact), bool)
            and found < (stated := _found(other, condition))
            and len(stated) == len(other)
            and _gives_the_exception(
                rule,
                fact,
                sc._source_exception_selector_active_value(condition, fact),
                *pair,
                known=values[0],
                formula_environment=formula_environment,
            )
        ):
            return fact
    return None


def drop_poorly_named_pairs(
    witnesses: set[Any],
    branch: Any,
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    *,
    switched: set[str],
    principal_rules: dict[str, dict[str, Any]],
    formula_environment: dict[str, Any],
    notes: dict[Any, str] | None,
) -> set[Any]:
    """Leave out the pairs that a better named fact should show, with a note."""

    condition = sc._source_exception_condition_text(branch.text)
    kept = set()
    for witness in sorted(witnesses, key=repr):
        fact = better_named_fact(
            witness,
            condition,
            principal_rules=principal_rules,
            asserted_cases=asserted_by_rule.get(witness.rule_name, ()),
            formula_environment=formula_environment,
        )
        # A pair of its own shows the named fact. Another exception may mention it.
        if fact is None or fact in switched:
            kept.add(witness)
        elif notes is not None:
            notes[branch] = (
                f" A pair switches `{witness.selector_name}`, but this condition's "
                f"words name `{fact}`, which `{witness.rule_name}` reads and no "
                "pair switches. Switch that fact in a pair of its own."
            )
    return kept
