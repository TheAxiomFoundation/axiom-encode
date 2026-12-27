"""Refuse a pair on one shared word while a better named fact stands beside it.

A fact with a one- or two-word name counts for a condition when one of those
words occurs there (#2862). In a law about trusts, ``trust_is_revocable`` then
shows "if the trust is a covered trust", though the same rule reads
``covered_trust``, which no pair switches. Words can't tell whether a name means
the same as the condition. But the module itself names the fact that the condition
turns on when that fact

- has every word of its name in the condition, the switched fact's words there
  among them and more,
- gives the same exception by itself (in "unless the surviving spouse remarries",
  being a surviving spouse doesn't), and
- is switched by no pair of the module.
"""

from __future__ import annotations

import re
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


def _result(
    rule: dict[str, Any],
    case: dict[str, Any],
    fact: str,
    value: bool,
    *,
    principal_rules: dict[str, dict[str, Any]],
    formula_environment: dict[str, Any],
) -> Any:
    """The rule's result in the case with one input or rule result set."""

    keys = [key for key in case["input"] if fact in sc._input_key_names(key)]
    if keys:
        case = {**case, "input": {**case["input"], **dict.fromkeys(keys, value)}}
    known = sc._case_dependency_environment(
        principal_rules,
        case,
        formula_environment=formula_environment,
        require_asserted_value=False,
    )
    execution = sc._case_formula_execution(
        rule,
        case,
        formula_environment=formula_environment,
        dependency_environment=known if keys else {**known, fact: value},
    )
    return execution and sc._formula_execution_runtime_value(execution)


def better_named_fact(
    witness: Any,
    condition_text: str,
    *,
    switched: set[str],
    principal_rules: dict[str, dict[str, Any]],
    asserted_cases: Sequence[dict[str, Any]],
    formula_environment: dict[str, Any],
) -> str | None:
    """The unswitched fact beside the switched one that the condition names in full."""

    if (
        witness.numeric_transition is not None
        or witness.calendar_attainment_age is not None
    ):
        return None
    # A result after the condition ("..., the credit is zero") names no fact, nor
    # does what the condition leaves out ("a trust other than a foreign trust"). An
    # "except" that opens the condition is its own cue.
    condition = sc._collapse_text(sc._condition_without_effect(condition_text)).lower()
    condition = re.sub(
        r"(?<!^)\b(?:other than|except|excluding)\b[^,.;]*", "", condition
    )
    words = _words(witness.selector_name)
    if len(words) > 2:
        return None
    found = _found(words, condition)
    # Names first: working out the results takes far longer.
    name = witness.rule_name
    better = [
        fact
        for fact in sorted(sc._rule_transitive_read_names(name, principal_rules))
        if fact not in switched
        and (other := _words(fact))
        and found < set(other) == _found(other, condition)
    ]
    pair = [case for case in asserted_cases if id(case) in witness.case_pair_identity]
    if not better or len(pair) != 2:
        return None
    shared = {
        "principal_rules": principal_rules,
        "formula_environment": formula_environment,
    }
    facts = [
        {
            **sc._case_dependency_environment(
                **shared, case=case, require_asserted_value=False
            ),
            **(sc._case_input_formula_environment(case) or {}),
        }
        for case in pair
    ]
    if facts[0].get(witness.selector_name) is witness.active_value:
        pair, facts = pair[::-1], facts[::-1]
    ordinary, exception = pair
    wanted = sc._test_case_asserted_output_value(
        exception, name, principal_rules=principal_rules
    )
    for fact in better:
        active = sc._source_exception_selector_active_value(condition, fact)
        # Off in both cases, and by itself it gives the exception's result.
        if all(each.get(fact) is (not active) for each in facts) and (
            sc._formula_runtime_values_equal(
                _result(principal_rules[name], ordinary, fact, active, **shared),
                wanted,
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
            switched=switched,
            principal_rules=principal_rules,
            asserted_cases=asserted_by_rule.get(witness.rule_name, ()),
            formula_environment=formula_environment,
        )
        if fact is None:
            kept.add(witness)
        elif notes is not None:
            notes[branch] = (
                f" A pair switches `{witness.selector_name}`, but this condition's "
                f"words name `{fact}`, which `{witness.rule_name}` reads and no "
                "pair switches. Switch that fact in a pair of its own."
            )
    return kept
