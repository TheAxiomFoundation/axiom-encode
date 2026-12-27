"""Let an imported amount that a case asserts count for limits and pairs of cases.

A case can't set another module's output. The check on printed limits works a rule out
again with the next amount, and the check on pairs compares what one change does. An
imported amount had no value in either, also where every case asserts it.

A rule whose whole formula is one import hands that import on and works nothing out. The
engine checks the value that a case asserts for it. So here each such rule leaves the
module, and its asserted amount is added to the case as a given fact. The two checks then
ask what they ask of any other fact. Every other check reads the module as written, and
an imported yes or no is no fact here.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any, NamedTuple

from . import source_completeness as sc
from .imported_judgment_resolution import _VERSION_FIELDS

_NUMERIC_DTYPES = sc._NON_MONEY_NUMERIC_DTYPES | {"money", "rate"}


class AmountView(NamedTuple):
    """The rules and cases with the handed-on amounts as facts.

    ``pair_cases`` have the asserted values of all imports in place of what other
    modules are given: whatever that can change here then stands in the case.
    """

    rules: dict[str, dict[str, Any]]
    cases: dict[str, list[dict[str, Any]]]
    pair_cases: dict[str, list[dict[str, Any]]]
    originals: dict[int, int]


def _name(address: object) -> str:
    return str(address).rsplit("#", 1)[-1].strip()


def _own_names(payload: Mapping[str, Any]) -> tuple[Counter[str], set[str]]:
    """How often the file declares each name, and the names that a record sets."""

    rules = [r for r in payload.get("rules") or () if isinstance(r, Mapping)]
    inputs = [i for i in payload.get("inputs") or () if isinstance(i, Mapping)]
    records = [r.get("source_relation") for r in rules]
    return Counter(_name(item.get("name")) for item in (*rules, *inputs)), {
        _name(record.get("target"))
        for record in records
        if isinstance(record, Mapping) and record.get("type") == "sets"
    }


def _handed_on(rule: Mapping[str, Any], declared: Mapping[str, str]) -> str | None:
    """The one import whose bare name is the rule's formula in every version."""

    versions = rule.get("versions")
    if (
        not isinstance(versions, list)
        or not set(rule) <= sc.PLAIN_RULE_FIELDS
        or not all(isinstance(v, dict) and set(v) <= _VERSION_FIELDS for v in versions)
    ):
        return None
    formulas = {str(version.get("formula")).strip(" \n") for version in versions}
    named = {
        (output, target)
        for output, found in sc._rule_external_imports(dict(rule)).items()
        for target, _output, _digest in found
    }
    name = formulas.pop() if len(formulas) == 1 else ""
    return name if named == {(name, declared.get(name))} else None


def _keys(value: object) -> Iterator[object]:
    """Every key of a case's inputs, those of its rows too."""

    for item in value.values() if isinstance(value, Mapping) else value:
        if isinstance(item, Mapping | list):
            yield from _keys(item)
    if isinstance(value, Mapping):
        yield from value


def with_amounts_as_facts(
    rules: Mapping[str, dict[str, Any]],
    parameter_rules: Mapping[str, dict[str, Any]],
    payload: Mapping[str, Any],
    asserted_by_rule: Mapping[str, list[dict[str, Any]]],
    local_module: str | None,
) -> AmountView:
    """Leave out a case that doesn't assert every handed-on amount that it needs."""

    count, set_names = _own_names(payload)
    addresses = {str(item).strip() for item in payload.get("imports") or ()}
    declared = {_name(address): address for address in addresses if "#" in address}
    if local_module is None or len(declared) != len(addresses):
        return AmountView(dict(rules), {}, {}, {})
    # The engine reads these words as values.
    usable = {
        name: address
        for name, address in declared.items()
        if not count[name] and name not in {"true", "True", "false", "False"}
    }
    handing = {
        name: found
        for name, rule in rules.items()
        if count[name] == 1
        and (found := _handed_on(rule, usable))
        and not {name, found} & set_names
    }
    amounts = {
        name
        for name in handing
        if str(rules[name].get("dtype")).strip().lower() in _NUMERIC_DTYPES
    }
    kept = {name: rule for name, rule in rules.items() if name not in amounts}
    if not amounts:
        return AmountView(kept, {}, {}, {})
    reads = {name: sc._rule_transitive_read_names(name, kept) for name in kept}
    not_given = amounts | {handing[name] for name in amounts}
    all_reads = set().union(*reads.values())
    # A printed parameter of another module has one value on one day.
    to_assert = {
        name
        for name in declared
        if parameter_rules.get(name, {}).get("kind") != "parameter"
    }

    def view(
        case: dict[str, Any],
    ) -> tuple[set[str], dict[str, Any], dict[str, Any] | None] | None:
        inputs, asserted = case.get("input"), case.get("output")
        if (
            not isinstance(inputs, dict)
            or case.get("tables")
            or not sc._case_outputs_belong_to_local_module(case, rules, local_module)
            or type(sc._case_runtime_period_start(case)) is not date
            or any(sc._input_key_names(key) & not_given for key in _keys(inputs))
        ):
            return None
        values = {
            name: value
            for name in handing
            if (value := asserted.get(f"{local_module}#{name}")) is not None
            and not isinstance(value, list | dict)
        }
        facts = {n: values[n] for n in amounts & values.keys()}
        if not {int, float}.issuperset(map(type, facts.values())):
            return None
        stated = {f"{local_module}#input.{name}": v for name, v in facts.items()}
        known = {f"{handing[n]} (asserted)": values[n] for n in values.keys() - amounts}
        own = {
            key: value
            for key, value in inputs.items()
            if str(key).rpartition("#")[0] in ("", local_module)
            or any(sc._input_key_names(k) & all_reads for k in _keys({key: value}))
        }
        return (
            set(facts),
            {**case, "input": {**inputs, **stated}},
            {**case, "input": {**own, **known, **stated}}
            if to_assert <= {handing[name] for name in values}
            else None,
        )

    views = {
        id(case): view(case) for cases in asserted_by_rule.values() for case in cases
    }

    def cases_of(name: str, which: int) -> list[dict[str, Any]]:
        return [
            found[which]
            for case in asserted_by_rule.get(name, ())
            if (found := views[id(case)])
            and found[which]
            and reads[name] & amounts <= found[0]
        ]

    return AmountView(
        kept,
        {name: cases_of(name, 1) for name in kept},
        {name: cases_of(name, 2) for name in kept},
        {id(found[2]): case for case, found in views.items() if found},
    )


def _comparisons(
    name: str,
    case: dict[str, Any],
    view: AmountView,
    parameter_rules: Mapping[str, dict[str, Any]],
    formula_environment: dict[str, Any],
) -> dict[tuple[str, str], bool]:
    """How each comparison with a named amount comes out that the case reaches."""

    known = sc._case_dependency_environment(
        view.rules,
        case,
        formula_environment=formula_environment,
        require_asserted_value=True,
    )
    environment = {
        **sc._formula_environment_for_case(formula_environment, case),
        **known,
        **(sc._case_input_formula_environment(case) or {}),
    }
    found: dict[tuple[str, str], bool] = {}
    pending, seen = [name], set()
    while pending:
        current = pending.pop()
        seen.add(current)
        execution = sc._case_formula_execution(
            view.rules[current],
            case,
            formula_environment=formula_environment,
            dependency_environment={k: v for k, v in known.items() if k != current},
        )
        if execution is None:
            continue
        reached = sc._formula_execution_reached_names(
            execution, environment=environment
        )
        pending += (reached & view.rules.keys()) - seen
        for text in (
            execution.leaf,
            *(s for t in execution.trace for s in t.selectors),
        ):
            for node in ast.walk(sc._parse_formula_expression(text) or ast.Pass()):
                if not isinstance(node, ast.Compare) or len(node.ops) != 1:
                    continue
                sides = node.left, node.comparators[0]
                if not all(isinstance(s, ast.Name) and s.id in reached for s in sides):
                    continue
                left, right = (environment.get(side.id) for side in sides)
                if not {s.id for s in sides} & parameter_rules.keys():
                    continue
                with sc.contextlib.suppress(TypeError):
                    holds = {
                        ast.Lt: left < right,
                        ast.LtE: left <= right,
                        ast.Gt: left > right,
                        ast.GtE: left >= right,
                    }.get(type(node.ops[0]))
                    if holds is not None:
                        found[current, ast.unparse(node)] = holds
    return found


def amount_pairs(
    view: AmountView,
    *,
    parameter_rules: Mapping[str, dict[str, Any]],
    formula_environment: dict[str, Any],
) -> set[Any]:
    """Pairs of one day in which one value differs and a comparison turns."""

    cases = {id(c): c for found in view.pair_cases.values() for c in found}
    pairs = set()
    for pair in sc._toggled_formula_boolean_selectors(
        view.rules,
        asserted_by_rule=view.pair_cases,
        formula_environment=formula_environment,
    ):
        both = [cases[identity] for identity in pair.case_pair_identity]
        if (
            pair.relaxed_pair
            or len(both) != 2
            or not sc._cases_differ_by_one_input(*both)
            or not sc._cases_have_same_output_keys(*both)
            or len({sc._case_runtime_period_start(case) for case in both}) != 1
        ):
            continue
        first, second = (
            _comparisons(
                pair.rule_name, case, view, parameter_rules, formula_environment
            )
            for case in both
        )
        if any(second.get(key) is (not holds) for key, holds in first.items()):
            pairs.add(sc._original_row_pair(pair, view.originals))
    return pairs
