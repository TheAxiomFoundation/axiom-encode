"""Whether a pair of cases still shows its condition in the last version (#2840).

A rule can drop a condition in its last version while an old pair, from a
version that has ended, still shows it. Such a pair counts only when the last
version that rests on the same text gives the two cases the same kind of effect.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

_NUMBER = re.compile(r"(?<![\w.])\d[\d_]*(?:\.\d+)?(?![\w.])")


def _formula_versions(rule: Mapping[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    versions = rule.get("versions")
    return [
        (index, version)
        for index, version in enumerate(versions if isinstance(versions, list) else ())
        if isinstance(version, dict) and version.get("formula") is not None
    ]


def _rests_on(rule: dict[str, Any], index: int, branch_text: str) -> bool:
    """Whether a version's formula proof quotes the clause, or quotes nothing."""

    clause = sc._collapse_text(branch_text)
    excerpts = [
        sc._collapse_text(excerpt)
        for path, _citation, excerpt in sc._rule_source_excerpt_atoms(rule)
        if sc._formula_proof_version_index(path) == index
    ]
    return not excerpts or any(
        excerpt and (excerpt in clause or clause in excerpt) for excerpt in excerpts
    )


def _last_start(
    names: Sequence[str],
    rules: Mapping[str, dict[str, Any]],
    branch_text: str,
    *,
    witness_rule: str,
) -> str:
    """The last day on which a version that the pair depends on begins."""

    return max(
        (
            start
            for name in names
            for index, version in _formula_versions(rules[name])
            if sc._is_iso_calendar_date(
                start := str(version.get("effective_from") or "").strip()
            )
            # A helper's proof can quote its own words; its versions all count.
            and (name != witness_rule or _rests_on(rules[name], index, branch_text))
        ),
        default="",
    )


def drop_ended_pairs(
    witnesses: set[Any],
    branch: Any,
    *,
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    formula_environment: dict[str, Any],
    ended: dict[Any, str],
) -> set[Any]:
    """Leave out pairs that the last version no longer shows, with a note."""

    kept = set()
    for witness in sorted(witnesses, key=repr):
        last = _ended_since(
            witness,
            branch_text=branch.text,
            principal_rules=principal_rules,
            asserted_cases=asserted_by_rule.get(witness.rule_name, ()),
            formula_environment=formula_environment,
        )
        if last is None:
            kept.add(witness)
        else:
            ended[branch] = (
                f" A pair for `{witness.rule_name}` that switches "
                f"`{witness.selector_name}` lies in an ended version, and the "
                f"version from {last} doesn't show the same effect for it. Check "
                "that version, or add a pair on or after that day."
            )
    return kept


def _ended_since(
    witness: Any,
    *,
    branch_text: str,
    principal_rules: dict[str, dict[str, Any]],
    asserted_cases: Sequence[dict[str, Any]],
    formula_environment: dict[str, Any],
) -> str | None:
    """The start of the last version when it no longer shows the pair's effect."""

    names = sorted(
        {witness.rule_name}
        | (
            sc._rule_transitive_read_names(witness.rule_name, principal_rules)
            & principal_rules.keys()
        )
    )
    if all(len(_formula_versions(principal_rules[name])) < 2 for name in names):
        return None
    by_id = {id(case): case for case in asserted_cases}
    pair = [by_id.get(identity) for identity in witness.case_pair_identity]
    if len(pair) != 2 or None in pair:
        return None
    day = sc._normalized_case_period(pair[0])
    last = _last_start(
        names, principal_rules, branch_text, witness_rule=witness.rule_name
    )
    if not sc._is_iso_calendar_date(day) or day >= last:
        return None

    later = [{**case, "period": last} for case in pair]
    texts = [
        tuple(
            sc._collapse_text(
                sc._rule_formula_text_for_case(principal_rules[name], case) or ""
            )
            for name in names
        )
        for case in (pair[0], later[0])
    ]
    if texts[0] == texts[1]:
        return None
    if (
        witness.numeric_transition is not None
        or witness.calendar_attainment_age is not None
        or witness.maximum_transitions
        or witness.relational_transitions
    ):
        # A new limit or a later day can move the pair to one side of the line.
        without_numbers = [
            [_NUMBER.sub("#", text) for text in version] for version in texts
        ]
        return None if without_numbers[0] == without_numbers[1] else last
    before = _effect(witness.rule_name, pair, principal_rules, formula_environment)
    after = _effect(witness.rule_name, later, principal_rules, formula_environment)
    return None if after is not None and before in (None, after) else last


def _effect(
    rule_name: str,
    pair: Sequence[dict[str, Any]],
    principal_rules: dict[str, dict[str, Any]],
    formula_environment: dict[str, Any],
) -> bool | None:
    """Whether the result falls from the first case to the second, or ``None``."""

    values = []
    for case in pair:
        execution = sc._case_formula_execution(
            principal_rules[rule_name],
            case,
            formula_environment=formula_environment,
            dependency_environment=sc._case_dependency_environment(
                principal_rules,
                case,
                formula_environment=formula_environment,
                require_asserted_value=False,
            ),
        )
        if execution is None:
            return None
        values.append(sc._formula_execution_runtime_value(execution))
    if not sc._exception_effect_changes(*values):
        return None
    return sc._exception_effect_is_blocking(*values)
