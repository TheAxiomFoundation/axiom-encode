"""True names that the exception-pair check missed (#2968, #2944).

The check compares the name of the switched fact with the words of the
condition. Three kinds of true name say more, or something else, than those
words: a name that ends in the place that defines its term, a name for what a
paragraph says that the condition only cites, and the name of a helper rule
whose input is the fact the condition states. Each route asks for every
distinctive word of a short name (`_source_selector_relevance_matches`), so none
rests on one shared word.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

_UNIT = r"section|regulation|clause|schedule"
_DEFINING_PLACE = re.compile(
    rf"_(?:under|in|of)_(?P<unit>{_UNIT})_(?P<number>\d+[a-z]{{0,2}})$"
)
_CITED_CONDITION = re.compile(
    r"\bto\s+which\s+(?:subparagraph|paragraph|clause|subclause|subsection)\s+"
    r"(?P<labels>(?:\([a-z0-9]+\))+)\s+does\s+not\s+apply\b",
    re.IGNORECASE,
)


def _name_without_defining_place(name: str, condition: str) -> str | None:
    """Drop "under regulation 57" from a name, unless the text cites another."""

    normalized = sc._normalized_selector_name(name)
    place = _DEFINING_PLACE.search(normalized)
    if place is None:
        return None
    cited = {
        number.lower()
        for number in re.findall(
            rf"\b{place['unit']}s?\s+(\d+[a-z]{{0,2}})\b", condition, re.IGNORECASE
        )
    }
    if cited and place["number"] not in cited:
        return None
    return normalized[: place.start()]


def _cited_text(branch: Any, labels: Sequence[str], structure: Sequence[Any]) -> str:
    """The words of the nearest paragraph with these labels beside the clause."""

    for depth in range(len(branch.path) - 1, -1, -1):
        found = {
            candidate.text
            for candidate in structure
            if candidate.path == (*branch.path[:depth], *labels)
        }
        if found:
            return found.pop() if len(found) == 1 else ""
    return ""


def _switched_input(
    witness: Any, cases: Mapping[int, dict[str, Any]], rules: Mapping[str, Any]
) -> tuple[str, bool] | None:
    """The one yes-or-no input behind a helper, and its value in the exception."""

    pair = [cases.get(identity) for identity in witness.case_pair_identity]
    if len(pair) != 2 or None in pair:
        return None
    helper_values = [
        sc._boolean_value(
            sc._test_case_asserted_output_value(
                case, witness.selector_name, principal_rules=rules
            )
        )
        for case in pair
    ]
    if set(helper_values) != {True, False}:
        return None
    exception = helper_values.index(witness.active_value)
    left, right = (case["input"] for case in pair)
    changed = [
        key
        for key in left
        if not sc._formula_runtime_values_equal(left[key], right.get(key))
    ]
    value = sc._boolean_value(pair[exception]["input"][changed[0]])
    name = str(changed[0]).rsplit("#", 1)[-1].rsplit(".", 1)[-1]
    if (
        len(changed) != 1
        or value is None
        or name not in sc._rule_transitive_read_names(witness.selector_name, rules)
    ):
        return None
    return name, value


def named_witnesses(
    witnesses: set[Any],
    branch: Any,
    *,
    condition_text: str,
    requirement: str,
    source_text: str,
    corpus_citation_path: str,
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
) -> set[Any]:
    """The pairs of yes-or-no facts that one of the three routes connects."""

    cited = _CITED_CONDITION.search(sc._collapse_text(branch.text))
    cited_words, cited_requirement = "", requirement
    if cited is not None and re.match(r"does\s+not\s+apply\b", condition_text, re.I):
        cited_words = _cited_text(
            branch,
            re.findall(r"\(([a-z0-9]+)\)", cited["labels"].lower()),
            sc.recognize_source_structure(
                source_text, corpus_citation_path=corpus_citation_path
            ),
        )
        # Here "does not apply" is the condition, not the result.
        clause = sc._collapse_text(branch.text)
        cited_requirement = sc._source_exception_effect_requirement(
            f"{clause[: cited.start()]}if so{clause[cited.end() :]}"
        )

    def states(text: str, name: str, value: bool) -> bool:
        return (
            sc._source_selector_relevance_matches(text, name)
            and sc._source_exception_selector_active_value(text, name) == value
        )

    def connected(witness: Any) -> bool:
        name = sc._normalized_selector_name(witness.selector_name)
        if cited_words:
            return states(
                cited_words, name, not witness.active_value
            ) and sc._exception_witness_satisfies_requirement(
                witness, cited_requirement, rule=principal_rules[witness.rule_name]
            )
        if not sc._exception_witness_satisfies_requirement(
            witness, requirement, rule=principal_rules[witness.rule_name]
        ):
            return False
        short = _name_without_defining_place(name, condition_text)
        if short is not None and states(condition_text, short, witness.active_value):
            return True
        if witness.selector_name not in principal_rules:
            return False
        cases = {id(case): case for case in asserted_by_rule.get(witness.rule_name, ())}
        switched = _switched_input(witness, cases, principal_rules)
        return switched is not None and states(
            condition_text, sc._normalized_selector_name(switched[0]), switched[1]
        )

    return {
        witness
        for witness in witnesses
        if witness.numeric_transition is None
        and witness.calendar_attainment_age is None
        and connected(witness)
    }


def unconnected_names_note(witnesses: set[Any], branches: Sequence[Any]) -> str:
    """Name the switched facts that no missing condition is connected with."""

    conditions = [
        sc._source_exception_condition_text(branch.text) for branch in branches
    ]
    names = sorted(
        {
            witness.selector_name
            for witness in witnesses
            if witness.numeric_transition is None
            and witness.calendar_attainment_age is None
            and not any(
                sc._source_exception_selector_is_relevant(text, witness.selector_name)
                for text in conditions
            )
        }
    )
    if not names:
        return ""
    shown = ", ".join(f"`{name}`" for name in names[:6])
    more = f" and {len(names) - 6} more" if len(names) > 6 else ""
    return (
        f" The cases switch {shown}{more}, whose name isn't connected with the "
        "words of any listed condition."
    )
