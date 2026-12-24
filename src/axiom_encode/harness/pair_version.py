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


def _starts(rule: dict[str, Any], branch_text: str | None) -> list[str]:
    """The days on which the rule's versions begin.

    With ``branch_text``, only versions whose formula proof quotes that clause,
    or quotes nothing.
    """

    clause = sc._collapse_text(branch_text or "")
    quotes: dict[int | None, list[str]] = {}
    for path, _citation, excerpt in sc._rule_source_excerpt_atoms(rule):
        index = sc._formula_proof_version_index(path)
        quotes.setdefault(index, []).append(sc._collapse_text(excerpt))
    versions = rule.get("versions")
    return [
        start
        for index, version in enumerate(versions if isinstance(versions, list) else ())
        if isinstance(version, dict)
        and version.get("formula") is not None
        and sc._is_iso_calendar_date(
            start := str(version.get("effective_from") or "").strip()
        )
        and (
            branch_text is None
            or index not in quotes
            or any(quote in clause or clause in quote for quote in quotes[index])
        )
    ]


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
    by_id = {id(case): case for case in asserted_cases}
    pair = [by_id.get(identity) for identity in witness.case_pair_identity]
    if len(pair) != 2 or None in pair:
        return None
    day = sc._normalized_case_period(pair[0])
    # A helper's proof can quote its own words, so all its versions count.
    last = max(_starts(principal_rules[witness.rule_name], branch_text), default="")
    for name in names:
        if name != witness.rule_name:
            last = max(last, *_starts(principal_rules[name], None), "")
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
    if any(
        (
            witness.numeric_transition is not None,
            witness.calendar_attainment_age is not None,
            witness.maximum_transitions,
            witness.relational_transitions,
        )
    ):
        # A new limit or a later day can move the pair to one side of the line.
        old, new = ([_NUMBER.sub("#", text) for text in version] for version in texts)
        return None if old == new else last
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
