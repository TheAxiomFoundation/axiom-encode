"""Let an asserted import count as a fact for printed limits and pairs of cases.

A case can't set another module's output. The check on printed limits works a rule out
again with the next amount, and the check on pairs compares what one change does. An
imported amount had no value in either, also where every case asserts it.

A rule whose whole formula is one import hands that import on and works nothing out. The
engine checks the value that a case asserts for it. So here each such rule leaves the
module, and its asserted value stands in the case as a given fact. The two checks then ask
what they ask of any other fact. Every other check reads the module as written.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from . import source_completeness as sc

_COMPARISON = re.compile(r"([A-Za-z_]\w*)\s*[<>]=?\s*([A-Za-z_]\w*)")


class HandedOn(NamedTuple):
    """The rules and cases with the handed-on imports as facts."""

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


def with_imports_as_facts(
    rules: Mapping[str, dict[str, Any]],
    listed_rules: Sequence[object],
    asserted_by_rule: Mapping[str, list[dict[str, Any]]],
    local_module: str | None,
) -> HandedOn:
    """Leave out a case that doesn't assert every handed-on import that it needs."""

    unclear = _with_other_versions(listed_rules)
    kept = {
        name: rule
        for name, rule in rules.items()
        if name in unclear
        or not set(rule) <= sc.PLAIN_RULE_FIELDS
        or not {line.strip() for line in sc._rule_formula_text(rule).split("\n")}
        <= sc._rule_external_import_output_names(rule) - rules.keys()
    }
    if len(kept) == len(rules):
        return HandedOn(kept, {}, {})
    reads = {name: sc._rule_transitive_read_names(name, kept) for name in kept}
    all_reads = set().union(*reads.values())

    def view(case: dict[str, Any]) -> tuple[set[str], dict[str, Any]] | None:
        if not isinstance(
            case.get("input"), dict
        ) or not sc._case_outputs_belong_to_local_module(case, rules, local_module):
            return None
        facts = {
            key: {"holds": True, "not_holds": False}.get(value)
            if isinstance(value, str)
            else value
            for key, value in case["output"].items()
            if _name(key) in rules.keys() - kept.keys()
        }
        # Rows have a stricter check of their own, and an open answer is no fact.
        if case.get("tables") or any(
            isinstance(v, list | None) for v in facts.values()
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
                and reads[name] & (rules.keys() - kept.keys()) <= found[0]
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
