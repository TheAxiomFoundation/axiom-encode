"""Whether a pair of cases still shows its condition in the last version (#2840).

An old pair, from a version that has ended, counts only when the last version
that rests on the same text gives the two cases the same kind of effect.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

# The limit of a comparison, as a number or a name.
_LIMIT = re.compile(r"(?<=[<>=])(\s*)([A-Za-z_]\w*|\d[\d_]*(?:\.\d+)?)(?![\w.(])")


def _last_period(rule: dict[str, Any], branch_text: str) -> tuple[str, str] | None:
    """The first and last day of the rule's last version that rests on the clause.

    Its formula proof quotes the clause, or quotes nothing.
    """

    clause = sc._collapse_text(branch_text)
    quotes: dict[int | None, list[str]] = {}
    for path, _citation, excerpt in sc._rule_source_excerpt_atoms(rule):
        index = sc._formula_proof_version_index(path)
        quotes.setdefault(index, []).append(sc._collapse_text(excerpt))
    versions = rule.get("versions")
    periods = sorted(
        (str(version.get("effective_from") or ""), index, version)
        for index, version in enumerate(versions if isinstance(versions, list) else ())
        if isinstance(version, dict) and version.get("formula") is not None
    )
    for place in range(len(periods) - 1, -1, -1):
        start, index, version = periods[place]
        if index in quotes and not any(
            q in clause or clause in q for q in quotes[index]
        ):
            continue
        following = periods[place + 1][0] if place + 1 < len(periods) else "9999"
        end = str(version.get("effective_to") or "9999")
        return start, min(end, following)
    return None


def drop_ended_pairs(
    witnesses: set[Any],
    branch: Any,
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    *,
    principal_rules: dict[str, dict[str, Any]],
    formula_environment: dict[str, Any],
    notes: dict[Any, str] | None,
) -> set[Any]:
    """Leave out pairs that the last version no longer shows, with a note."""

    kept = set()
    for witness in sorted(witnesses, key=repr):
        cases = asserted_by_rule.get(witness.rule_name, ())
        pair = [case for case in cases if id(case) in witness.case_pair_identity]
        last = _ended_since(
            witness, pair, branch.text, principal_rules, formula_environment
        )
        if last is None:
            kept.add(witness)
        elif notes is not None:
            notes[branch] = (
                f" A pair for `{witness.rule_name}` that switches "
                f"`{witness.selector_name}` lies in an ended version, and the rule "
                f"doesn't show the same effect for it on {last}. Check that version. "
                "If it is right, add a pair on or after that day, or let its proof "
                "quote only the sentence that changed the law."
            )
    return kept


def _ended_since(
    witness: Any,
    pair: Sequence[dict[str, Any]],
    branch_text: str,
    principal_rules: dict[str, dict[str, Any]],
    environment: dict[str, Any],
) -> str | None:
    """The day on which the rule no longer shows the pair's effect."""

    name = witness.rule_name
    period = _last_period(principal_rules[name], branch_text)
    if len(pair) != 2 or period is None:
        return None
    day = sc._normalized_case_period(pair[0])
    reads = sc._rule_transitive_read_names(name, principal_rules)
    rules = {n: principal_rules[n] for n in {name} | (reads & principal_rules.keys())}
    starts = [
        str(version.get("effective_from") or "")
        for rule in rules.values()
        for version in rule.get("versions") or ()
        if isinstance(version, dict)
    ] + [
        str(start)
        for read in reads
        if isinstance(value := environment.get(read), sc._TemporalFormulaValue)
        for start, _end, _value in value.versions
    ]
    last = max((s for s in starts if period[0] <= s < period[1]), default=period[0])
    if not sc._is_iso_calendar_date(day) or not day < last:
        return None
    years = range(int(day[:4]) + 1, int(last[:4]) + 1)
    if any(re.search(rf"\b{y}\b", branch_text) for y in (*years, int(last[:4]) - 1)):
        # The sentence names the change itself: "until 2025", "from 2026".
        return None

    later = [{**case, "period": last} for case in pair]
    text = sc._rule_formula_text_for_case
    texts = [
        {n: text(rule, case) or "" for n, rule in rules.items()}
        for case in (pair[0], later[0])
    ]
    if witness.calendar_attainment_age is not None:
        # The same birth date has another age on the later day.
        same = [{n: _LIMIT.sub("#", t) for n, t in each.items()} for each in texts]
        return None if same[0] == same[1] else last
    if witness.numeric_transition is not None or witness.maximum_transitions:
        texts[1] = _with_old_limits(texts, pair[0], environment)
    rules = {
        **principal_rules,
        **{n: {**r, "versions": [{"formula": texts[1][n]}]} for n, r in rules.items()},
    }
    effect = _effect(name, later, rules, environment)
    if effect is None:
        # An import has no value here; then only the same words are the same.
        return None if texts[0] == texts[1] else last
    return None if effect == _effect(name, pair, principal_rules, environment) else last


def _with_old_limits(
    texts: Sequence[dict[str, str]], case: dict[str, Any], environment: dict[str, Any]
) -> dict[str, str]:
    """The new formulas with the old limits, which the old amounts lie beside."""

    known = sc._formula_environment_for_case(environment, case)
    result = {}
    for name, new in texts[1].items():
        old = [str(known.get(m[2], m[2])) for m in _LIMIT.finditer(texts[0][name])]
        if len(old) == len(_LIMIT.findall(new)):
            limits = iter(old)
            new = _LIMIT.sub(lambda match: f"{match[1]}{next(limits)}", new)
        result[name] = new
    return result


def _effect(
    rule_name: str,
    pair: Sequence[dict[str, Any]],
    rules: dict[str, dict[str, Any]],
    environment: dict[str, Any],
) -> str | None:
    """How the result moves from the first case to the second; ``None`` if unknown."""

    values = []
    for case in pair:
        known = sc._case_dependency_environment(
            rules, case, formula_environment=environment, require_asserted_value=False
        )
        execution = sc._case_formula_execution(
            rules[rule_name],
            case,
            formula_environment=environment,
            dependency_environment=known,
        )
        value = execution and sc._formula_execution_runtime_value(execution)
        if value is None or value is sc._UNRESOLVED_CONDITION_VALUE:
            return None
        values.append(value)
    if not sc._exception_effect_changes(*values):
        return "none"
    return "falls" if sc._exception_effect_is_blocking(*values) else "rises"
