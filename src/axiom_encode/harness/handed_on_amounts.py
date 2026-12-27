"""Let an imported amount that a case asserts count for limits and pairs of cases.

A case can't set another module's output. The check on printed limits works a rule out
again with the next amount, and the check on pairs compares what one change does. An
imported amount had no value in either, also where every case asserts it.

A rule whose whole formula is one import hands that import on and works nothing out. The
engine checks the value that a case asserts for it. So here each such rule leaves the
module, and its asserted amount stands in the case as a given fact. The two checks then
ask what they ask of any other fact. Every other check reads the module as written, and
an imported yes or no is no fact here.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from datetime import date
from typing import Any, NamedTuple

from . import source_completeness as sc
from .imported_judgment_resolution import _VERSION_FIELDS

_COMPARISON = re.compile(r"([A-Za-z_]\w*)\s*[<>]=?\s*([A-Za-z_]\w*)")


class HandedOn(NamedTuple):
    """The rules and cases with the handed-on amounts as facts."""

    rules: dict[str, dict[str, Any]]
    cases: dict[str, list[dict[str, Any]]]
    originals: dict[int, int]


def _name(key: object) -> str:
    return str(key).rsplit("#", 1)[-1]


def _with_other_versions(listed_rules: Sequence[object]) -> set[str]:
    """Names that the list has twice, or that another entry sets."""

    listed = [rule for rule in listed_rules if isinstance(rule, Mapping)]
    names = Counter(str(rule.get("name") or "").strip() for rule in listed)
    return {name for name, count in names.items() if count > 1} | {
        _name(record.get("target")).strip()
        for rule in listed
        if isinstance(record := rule.get("source_relation"), Mapping)
        and record.get("type") == "sets"
    }


def _handed_on(rule: Mapping[str, Any], imports: set[str]) -> set[str]:
    """The imports whose bare names are the rule's formulas; empty for any other rule."""

    versions = rule.get("versions")
    if (
        not isinstance(versions, list)
        or not set(rule) <= sc.PLAIN_RULE_FIELDS
        or rule.get("dtype") == "Judgment"
        or not all(isinstance(v, dict) and set(v) <= _VERSION_FIELDS for v in versions)
    ):
        return set()
    names = {str(version.get("formula")).strip(" \n") for version in versions}
    # The engine reads these words as values.
    literals = {"true", "True", "false", "False"}
    return names if names <= imports - literals else set()


def _keys(value: object) -> Iterator[object]:
    """Every key of a case's inputs, those of its rows too."""

    for item in value.values() if isinstance(value, Mapping) else value:
        if isinstance(item, Mapping | list):
            yield from _keys(item)
    if isinstance(value, Mapping):
        yield from value


def with_amounts_as_facts(
    rules: Mapping[str, dict[str, Any]],
    listed_rules: Sequence[object],
    asserted_by_rule: Mapping[str, list[dict[str, Any]]],
    local_module: str | None,
) -> HandedOn:
    """Leave out a case that doesn't assert every handed-on amount that it needs."""

    unclear = _with_other_versions(listed_rules)
    handed_on = {
        name: imports
        for name, rule in rules.items()
        if name not in unclear
        and (
            imports := _handed_on(
                rule,
                sc._rule_external_import_output_names(rule) - rules.keys() - unclear,
            )
        )
    }
    kept = {name: rule for name, rule in rules.items() if name not in handed_on}
    if not handed_on:
        return HandedOn(kept, {}, {})
    not_given = handed_on.keys() | set().union(*handed_on.values())
    reads = {name: sc._rule_transitive_read_names(name, kept) for name in kept}
    all_reads = set().union(*reads.values())

    def view(case: dict[str, Any]) -> tuple[set[str], dict[str, Any]] | None:
        if not isinstance(
            case.get("input"), dict
        ) or not sc._case_outputs_belong_to_local_module(case, rules, local_module):
            return None
        facts = {
            key: value
            for key, value in case["output"].items()
            if _name(key) in handed_on
        }
        # Rows have a stricter check of their own.
        if case.get("tables") or not {int, float}.issuperset(map(type, facts.values())):
            return None
        if type(sc._case_runtime_period_start(case)) is not date or any(
            sc._input_key_names(key) & not_given for key in _keys(case["input"])
        ):
            return None
        inputs = {
            key: value
            for key, value in case["input"].items()
            if sc._input_key_names(key) & all_reads
        }
        stated = {str(key).replace("#", "#input."): v for key, v in facts.items()}
        output = {k: v for k, v in case["output"].items() if _name(k) in kept}
        return set(map(_name, facts)), {
            **case,
            "input": {**inputs, **stated},
            "output": output,
        }

    views = {
        id(case): view(case) for cases in asserted_by_rule.values() for case in cases
    }
    return HandedOn(
        kept,
        {
            name: [
                found[1]
                for case in asserted_by_rule.get(name, ())
                if (found := views[id(case)])
                and reads[name] & handed_on.keys() <= found[0]
            ]
            for name in kept
        },
        {id(found[1]): case for case, found in views.items() if found},
    )


def amount_pairs(
    handed_on: HandedOn,
    imports: set[str],
    *,
    parameter_rules: Mapping[str, dict[str, Any]],
    formula_environment: dict[str, Any],
) -> set[Any]:
    """Pairs of a rule that rests on a named amount compared with an imported one.

    The imported side may also be worked out from the import. Such a pair can show an
    open condition and never takes the place of another pair.
    """

    rules = handed_on.rules
    if not handed_on.originals:
        return set()
    reads = {
        name: {name, *sc._rule_transitive_read_names(name, rules)} for name in rules
    }
    comparing = {
        name
        for name, rule in rules.items()
        for left, right in _COMPARISON.findall(
            sc._mask_formula_comments(sc._rule_formula_text(rule))
        )
        if {left, right} & parameter_rules.keys()
        and imports & (reads.get(left, {left}) | reads.get(right, {right}))
    }
    return {
        sc.replace(sc._original_row_pair(pair, handed_on.originals), one_version=True)
        for pair in sc._toggled_formula_boolean_selectors(
            rules,
            asserted_by_rule=handed_on.cases,
            formula_environment=formula_environment,
        )
        if not pair.relaxed_pair and comparing & reads[pair.rule_name]
    }
