"""Pair a condition that only another module answers, beside other conditions.

A case can't set another module's output. If a condition of the law is only such an
output, a rule of the module hands it on, the cases assert that rule, and a pair
switches the fact behind the import. With one condition in the unit such a pair
counts in `source_completeness`. With several, it counts only here.

A handed-on result is a yes-or-no rule that reads imported outputs and nothing else.
Both cases of a pair must assert every handed-on result of the module, and either

- the pair switches a fact of the other module, exactly one of these results differs,
  and the switched name is that result or reads it, or
- the pair switches a fact of this module, none of these results differs, and no rule
  between the fact and the switched name reads an import itself.

A rule that only repeats the result or the fact, or its opposite, shows nothing. Each
result and each fact shows one condition here, however many pairs switch it. These
pairs are worked out after all others and only for the conditions that the others
leave open. So they can add a match and never move one.

The check doesn't see whether the import is the right one for the condition: a result
can carry the condition's words and hand on something else. Nor does it ask for a pair
for each part of one condition. A reader has to look at both.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from . import source_completeness as sc
from .exception_fact_orientation import reversed_exceptions


def _shown_by(
    pair: Any,
    one: dict[str, Any],
    other: dict[str, Any],
    *,
    principal_rules: dict[str, dict[str, Any]],
    local_module: str | None,
) -> str | None:
    """The one handed-on result, or the one fact of the module, that the pair switches."""

    reads_of, handed_on, mixed = {}, set(), set()
    for name, rule in principal_rules.items():
        formula = sc._rule_formula_text_for_case(rule, one) or ""
        reads_of[name] = reads = sc._formula_read_names(formula)
        imported = reads & sc._rule_external_import_output_names(rule)
        if imported and imported == reads and rule.get("dtype") == "Judgment":
            handed_on.add(name)
        elif imported:
            mixed.add(name)
    values = {
        name: [
            sc._boolean_value(
                sc._test_case_asserted_output_value(
                    case, name, principal_rules=principal_rules
                )
            )
            for case in (one, other)
        ]
        for name in handed_on
    }
    if not values or any(None in value for value in values.values()):
        return None
    switched = [name for name, (left, right) in values.items() if left != right]
    selector = pair.selector_name
    reads = {selector, *sc._rule_transitive_read_names(selector, principal_rules)}
    fact = next(
        key
        for key, value in one["input"].items()
        if not sc._formula_runtime_values_equal(value, other["input"][key])
    )
    if str(fact).rpartition("#")[0] in {"", local_module}:
        shown = None if switched or mixed & reads else fact
        names = sc._input_key_names(fact)
    else:
        shown = switched[0] if len(switched) == 1 and switched[0] in reads else None
        names = {shown}
    # A rule that only says the same again, or its opposite, shows no effect.
    name = pair.rule_name
    for _ in reads_of:
        if name in names:
            return None
        if len(reads_of.get(name, ())) == 1:
            (name,) = reads_of[name]
    return shown


def pairs_beside_imports(
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: dict[str, list[dict[str, Any]]],
    *,
    local_module: str | None,
    **context: Any,
) -> dict[str, set[Any]]:
    """The pairs that count here, by the result or fact that they switch."""

    asserted = sc._asserted_cases_with_bound_formula_inputs(
        principal_rules, asserted_by_rule
    )
    cases = {id(case): case for group in asserted.values() for case in group}
    found: dict[str, set[Any]] = {}
    for pair in sc._boolean_selector_pair_witnesses(
        principal_rules,
        asserted_by_rule=asserted,
        allow_judgment_bridges=True,
        local_module=local_module,
        **context,
    ):
        name = _shown_by(
            pair,
            *(cases[identity] for identity in pair.case_pair_identity),
            principal_rules=principal_rules,
            local_module=local_module,
        )
        if name is not None:
            found.setdefault(name, set()).add(pair)
    return found


def still_open(
    missing: Sequence[Any],
    pairs_by_name: Mapping[str, set[Any]],
    witnesses_for: Callable[[Any, set[Any]], set[Any]],
    *,
    principal_rules: Mapping[str, dict[str, Any]],
) -> tuple[Any, ...]:
    """The conditions left when each result and each fact shows at most one."""

    shown: dict[Any, set[str]] = {branch: set() for branch in missing}
    for branch in missing:
        for name, pairs in pairs_by_name.items():
            found = {branch: witnesses_for(branch, pairs)}
            if found[branch] and not reversed_exceptions(
                found, (), principal_rules=principal_rules
            ):
                shown[branch].add(name)
    left = set(sc._unmatched_evidence_obligations(shown))
    return tuple(branch for branch in missing if branch in left)
