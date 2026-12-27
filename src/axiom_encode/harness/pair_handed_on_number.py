"""Take a pair of cases beside a number that a rule only hands on from another module.

A case can't set another module's output, so the check has no value for a sum that
holds an imported number, or for that number itself. A handed-on number is a rule
whose whole formula is one imported output. Here the rules are worked out a second
time with the asserted values of these numbers, and a pair of cases counts only if

- both cases assert every handed-on number, and every handed-on yes or no, of the module;
- the pair switches a fact of this module and none of them differs, or it switches a
  fact of the other module and exactly one of them differs;
- the second calculation gives the asserted result in both cases; and
- it gives the switched number in every case that states it. In one of these cases each
  handed-on number in it isn't zero, since at zero a wrong sign shows nothing.

Each pair of cases shows one condition here. These pairs are worked out after all
others and only for the conditions that the others leave open, as in
`pair_handed_on_result`.

The check doesn't see whether the import is the right one: a number can carry the right
words and hand on another amount or another year. A reader has to look at that.
"""

from __future__ import annotations

import functools
from typing import Any

from . import source_completeness as sc

_NUMBERS = {"Money", "Decimal", "Rate", "Count", "Integer"}
_UNKNOWN = sc._UNRESOLVED_CONDITION_VALUE


def number_pairs(
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: dict[str, list[dict[str, Any]]],
    *,
    known: set[Any],
    formula_environment: dict[str, Any],
    local_module: str | None,
) -> dict[str, set[Any]]:
    """The pairs that count here, by the two cases that make them."""

    asserted = sc._asserted_cases_with_bound_formula_inputs(
        principal_rules, asserted_by_rule
    )
    cases = {id(case): case for group in asserted.values() for case in group}
    place = {identity: f"{n:06}" for n, identity in enumerate(cases)}
    numbers = {n for n, r in principal_rules.items() if r.get("dtype") in _NUMBERS}

    @functools.cache
    def run(identity: int) -> tuple[dict[str, Any], dict[str, Any]]:
        """What a case states for the handed-on results, and what the rules then give."""

        case = cases[identity]
        handed_on = {
            name: sc._test_case_asserted_output_value(
                case, name, principal_rules=principal_rules
            )
            for name, rule in principal_rules.items()
            if (sc._rule_formula_text_for_case(rule, case) or "").strip()
            in sc._rule_external_import_output_names(rule)
        }
        if not handed_on or _UNKNOWN in handed_on.values():
            return {}, {}
        held = {name: handed_on[name] for name in handed_on.keys() & numbers}
        values = sc._case_dependency_environment(
            {name: r for name, r in principal_rules.items() if name not in held},
            case,
            formula_environment={**formula_environment, **held},
            require_asserted_value=False,
        )
        return handed_on, {**values, **held}

    def agrees(name: str, identity: int) -> bool:
        return sc._asserted_formula_runtime_values_equal(
            principal_rules[name],
            run(identity)[1].get(name),
            sc._test_case_asserted_output_value(
                cases[identity], name, principal_rules=principal_rules
            ),
        )

    @functools.cache
    def shown(name: str) -> bool:
        """Whether every case gives this number, one with each handed-on number in it."""

        stated = [id(case) for case in asserted[name] if run(id(case))[0]]
        reads = {name, *sc._rule_transitive_read_names(name, principal_rules)}
        return all(agrees(name, identity) for identity in stated) and all(
            any(run(identity)[0].get(number) for identity in stated)
            for number in reads & numbers & set().union(*(run(i)[0] for i in stated))
        )

    def replay(
        left: dict[str, Any], right: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        (before, first), (after, second) = run(id(left)), run(id(right))
        if not before or not after or not sc._cases_differ_by_one_input(left, right):
            return None
        differ = {
            name
            for name, value in before.items()
            if not sc._formula_runtime_values_equal(value, after.get(name))
        }
        fact = next(
            key
            for key, value in left["input"].items()
            if not sc._formula_runtime_values_equal(value, right["input"][key])
        )
        own_fact = str(fact).rpartition("#")[0] in {"", local_module}
        return (first, second) if len(differ) == (not own_fact) else None

    def confirmed(pairs: set[Any]) -> set[Any]:
        return {
            pair
            for pair in pairs
            if pair.selector_name in asserted
            and shown(pair.selector_name)
            and all(agrees(pair.rule_name, one) for one in pair.case_pair_identity)
        }

    counted = {(p.rule_name, p.selector_name, p.case_pair_identity) for p in known}
    pairs = confirmed(
        sc._numeric_selector_pair_witnesses(
            principal_rules,
            asserted_by_rule=asserted,
            formula_environment=formula_environment,
            allow_judgment_bridges=False,
            replay=replay,
        )
    )
    pairs |= confirmed(sc._composed_numeric_dependency_witnesses(known, pairs))
    found: dict[str, set[Any]] = {}
    for pair in pairs:
        both = pair.case_pair_identity
        if (pair.rule_name, pair.selector_name, both) not in counted:
            name = " ".join(sorted(place[identity] for identity in both))
            found.setdefault(name, set()).add(pair)
    return found
