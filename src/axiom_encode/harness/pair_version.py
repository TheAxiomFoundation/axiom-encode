"""Whether a pair of cases still shows its condition in the last version (#2840).

An old pair, from a version that has ended, counts only when the last version
that rests on the same text gives the two cases the same kind of effect.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

_VALUE = r"([A-Za-z_]\w*|\d[\d_]*(?:\.\d+)?)"
_COMPARISON = re.compile(rf"{_VALUE}\s*\)?\s*[<>=]=?\s*\(?\s*{_VALUE}(?![\w.(])")
# A year that isn't the number of a section or an Act.
_YEAR = re.compile(r"(?<!section )(?<!Act )(?<!Act, )\b((?:19|20)\d\d)\b", re.I)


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
                f" A pair on `{witness.selector_name}` lies in an ended version, and "
                f"`{witness.rule_name}` doesn't show the same effect for it on {last}. "
                "If that version is right, add a pair on or after that day, or let "
                "its proof quote only the sentence that changed the law."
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
    versions = [v for rule in rules.values() for v in rule.get("versions") or ()]
    starts = [
        str(v.get("effective_from") or "") for v in versions if isinstance(v, dict)
    ]
    for read in reads:
        if isinstance(value := environment.get(read), sc._TemporalFormulaValue):
            starts += [str(start) for start, _end, _value in value.versions]
    last = max((s for s in starts if period[0] <= s < period[1]), default=period[0])
    if not sc._is_iso_calendar_date(day) or not day < last:
        return None
    years = {int(year) for year in _YEAR.findall(branch_text)}
    if years & {int(last[:4]) - 1, *range(int(day[:4]) + 1, int(last[:4]) + 1)}:
        # The sentence names the change itself: "until 2025", "from 2026".
        return None

    later = [{**case, "period": last} for case in pair]
    text = sc._rule_formula_text_for_case
    texts = [
        {n: text(rule, case) or "" for n, rule in rules.items()}
        for case in (pair[0], later[0])
    ]
    aged = witness.calendar_attainment_age is not None
    if aged or witness.numeric_transition or witness.maximum_transitions:
        known = sc._formula_environment_for_case
        both = (known(environment, case) for case in (pair[0], later[0]))
        texts[1] = _with_old_limits(texts, *both)
    if aged:
        # The same birth date has another age on the later day.
        return None if texts[0] == texts[1] else last
    rules = {
        **principal_rules,
        **{n: {**r, "versions": [{"formula": texts[1][n]}]} for n, r in rules.items()},
    }
    effect = _effect(name, later, rules, environment)
    if effect is None:
        # An import has no value here; then only the same words are the same.
        return None if texts[0] == texts[1] else last
    return None if effect == _effect(name, pair, principal_rules, environment) else last


def _limits(text: str, known: dict[str, Any]) -> list[tuple[str, int, int]]:
    """Each compared name with the place of its limit, a number or a parameter."""
    found = []
    for match in _COMPARISON.finditer(text):
        for limit, tested in ((2, 1), (1, 2)):
            if match[limit][0].isdigit() or match[limit] in known:
                found.append((match[tested], *match.span(limit)))
                break
    return found


def _with_old_limits(
    texts: Sequence[dict[str, str]], known: dict[str, Any], later: dict[str, Any]
) -> dict[str, str]:
    """The new formulas with the old limits, which the old amounts lie beside."""
    result = {}
    for name, new in texts[1].items():
        old: dict[str, list[str]] = {}
        for tested, start, end in _limits(texts[0][name], known):
            limit = texts[0][name][start:end]
            old.setdefault(tested, []).append(str(known.get(limit, limit)))
        for tested, start, end in reversed(_limits(new, later)):
            if old.get(tested):
                new = f"{new[:start]}{old[tested].pop()}{new[end:]}"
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
        shared = {"formula_environment": environment}
        known = sc._case_dependency_environment(
            rules, case, require_asserted_value=False, **shared
        )
        execution = sc._case_formula_execution(
            rules[rule_name], case, dependency_environment=known, **shared
        )
        value = execution and sc._formula_execution_runtime_value(execution)
        if value is None or value is sc._UNRESOLVED_CONDITION_VALUE:
            return None
        values.append(value)
    if not sc._exception_effect_changes(*values):
        return "none"
    return "falls" if sc._exception_effect_is_blocking(*values) else "rises"
