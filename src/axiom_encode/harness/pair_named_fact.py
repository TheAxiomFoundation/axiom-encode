"""Refuse a pair on one shared word while a better named fact stands beside it.

A fact with a one- or two-word name counts for a condition when one of those
words occurs there (#2862). In a law about trusts, ``trust_is_revocable`` then
shows "if the trust is a covered trust", though the same formula reads
``covered_trust``, which no case switches. Words can't tell whether a name means
the same as the condition. But when another yes-or-no fact of the same formula
says every one of its words there, and more of them, the module itself names the
fact that the condition turns on, and the pair has to switch that one.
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


def _switches_too(
    rule: dict[str, Any],
    fact: str,
    pair: Sequence[dict[str, Any]],
    *,
    principal_rules: dict[str, dict[str, Any]],
    formula_environment: dict[str, Any],
) -> bool:
    """Whether the fact alone changes the result in one of the two cases."""

    for case in pair:
        dependencies = sc._case_dependency_environment(
            principal_rules,
            case,
            formula_environment=formula_environment,
            require_asserted_value=False,
        )
        values = []
        for value in (False, True):
            execution = sc._case_formula_execution_with_boolean_selector(
                rule,
                case,
                selector_name=fact,
                selector_value=value,
                formula_environment=formula_environment,
                dependency_environment=dependencies,
            )
            if execution is None:
                break
            values.append(sc._formula_execution_runtime_value(execution))
        if len(values) == 2 and sc._exception_effect_changes(*values):
            return True
    return False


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
    facts = {
        name
        for key, value in (pair[0].get("input") or {}).items()
        if sc._boolean_value(value) is not None
        for name in sc._input_key_names(key)
    }
    formula = sc._rule_formula_text_for_case(rule, pair[0]) or ""
    for fact in sorted(
        facts & sc._formula_read_names(formula) - {witness.selector_name}
    ):
        other = _words(fact)
        if (
            other
            and found < (stated := _found(other, condition))
            and len(stated) == len(other)
            and _switches_too(
                rule,
                fact,
                pair,
                principal_rules=principal_rules,
                formula_environment=formula_environment,
            )
        ):
            return fact
    return None


def drop_poorly_named_pairs(
    witnesses: set[Any],
    branch: Any,
    *,
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    formula_environment: dict[str, Any],
    notes: dict[Any, str],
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
        if fact is None:
            kept.add(witness)
        else:
            notes[branch] = (
                f" A pair switches `{witness.selector_name}`, but this condition's "
                f"words name `{fact}`, which `{witness.rule_name}` reads and that "
                "pair leaves alone. Switch that fact in a pair of its own."
            )
    return kept
