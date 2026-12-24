"""True names that the exception-pair check missed (#2968, #2944).

The check compares the switched fact's name with the condition's words. Three
kinds of true name differ from them. Each route here asks for every distinctive
word of a short name, so none rests on one shared word.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

_DEFINING_PLACE = re.compile(
    r"_(?:under|in|of)_(?:section|regulation|clause|schedule)_\d+[a-z]{0,2}$"
)
# Any place that the condition itself names could be another one.
_NAMED_PLACE = re.compile(
    r"\b(?:(?:sub)?(?:section|regulation|clause|schedule|paragraph|part)s?|act|chapter|"
    r"title|code|(?:under|in|of)\s+(?:the\s+)?[a-z]+\.?\s*\d)|§",
    re.IGNORECASE,
)
_CITED_CONDITION = re.compile(
    r"\bto\s+which\s+(?:subparagraph|paragraph|clause|subclause|subsection)\s+"
    r"(?P<labels>(?:\([a-z0-9]+\))+)\s+does\s+not\s+apply\b",
    re.IGNORECASE,
)


def _name_without_defining_place(name: str, condition: str) -> str | None:
    """Drop "under regulation 57" from a name, unless the text names a place."""

    place = _DEFINING_PLACE.search(name)
    if place is None or _NAMED_PLACE.search(condition):
        return None
    return name[: place.start()]


def _plain_condition(text: str) -> str:
    """The one "if" or "when" that opens a sentence or follows a comma, else nothing.

    A text with an exception or a negation has none.
    """

    if re.search(r"\b(?:unless|except|other|not|no|neither|nor|ceas\w+)\b", text, re.I):
        return ""
    found = re.findall(r"(\S*)\s*\b((?:if|when)\b[^,.;:()]*)", text, re.I)
    if len(found) != 1 or found[0][0][-1:] not in {"", ",", ".", ")", "—"}:
        return ""
    return found[0][1]


def _switched_input(
    witness: Any, cases: Mapping[int, dict[str, Any]], rules: Mapping[str, Any]
) -> tuple[str, bool] | None:
    """The one yes-or-no input behind a helper, and its value in the exception."""

    helper = witness.selector_name
    pair = [cases[i] for i in witness.case_pair_identity if i in cases]
    held = [
        sc._boolean_value(
            sc._test_case_asserted_output_value(case, helper, principal_rules=rules)
        )
        for case in pair
    ]
    if set(held) != {True, False}:
        return None
    left, right = (case.get("input") or {} for case in pair)
    same = sc._formula_runtime_values_equal
    changed = [key for key in left if not same(left[key], right.get(key))]
    if len(changed) != 1:
        return None
    exception = pair[held.index(witness.active_value)]
    value = sc._boolean_value(exception["input"][changed[0]])
    name = str(changed[0]).rsplit("#", 1)[-1].rsplit(".", 1)[-1]
    if value is None or name not in sc._rule_transitive_read_names(helper, rules):
        return None
    return name, value


def named_witnesses(
    witnesses: set[Any],
    branch: Any,
    *,
    condition_text: str,
    numeric_interval: Any,
    requirement: str,
    source_text: str,
    corpus_citation_path: str,
    principal_rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
) -> set[Any]:
    """The pairs of yes-or-no facts that one of the three routes connects."""

    clause = sc._collapse_text(branch.text)
    cited = _CITED_CONDITION.search(clause)
    cited_words, cited_requirement = "", requirement
    if cited is not None and re.match(r"does\s+not\s+apply\b", condition_text, re.I):
        labels = re.findall(r"\(([a-z0-9]+)\)", cited["labels"].lower())
        structure = sc.recognize_source_structure(
            source_text, corpus_citation_path=corpus_citation_path
        )
        beside = (*branch.path[: -len(labels)], *labels)
        texts = [part.text for part in structure if part.path == beside]
        cited_words = _plain_condition(texts[0]) if len(texts) == 1 else ""
        rest = f"{clause[: cited.start()]}{clause[cited.end() :]}"
        if re.search(r"\b(?:unless|except|other|no|neither|nor)\b", rest, re.I):
            return set()
        # Here "does not apply" is the condition, not the result.
        cited_requirement = sc._source_exception_effect_requirement(
            f"{clause[: cited.start()]}if so{clause[cited.end() :]}"
        )

    def states(text: str, name: str, value: bool) -> bool:
        return (
            sc._source_selector_relevance_matches(text, name)
            and sc._source_exception_selector_active_value(text, name) == value
        )

    cases = {id(case): case for rows in asserted_by_rule.values() for case in rows}

    def connected(witness: Any) -> bool:
        if not sc._exception_witness_satisfies_requirement(
            witness,
            cited_requirement if cited_words else requirement,
            rule=principal_rules[witness.rule_name],
        ):
            return False
        name = sc._normalized_selector_name(witness.selector_name)
        if cited_words:
            if witness.boolean_effect and cited_requirement == "change":
                # The clause doesn't show which way its yes-or-no result goes.
                return False
            return states(cited_words, name, not witness.active_value)
        short = _name_without_defining_place(name, condition_text)
        if short is not None and states(condition_text, short, witness.active_value):
            return True
        switched = (
            _switched_input(witness, cases, principal_rules)
            if witness.selector_name in principal_rules
            else None
        )
        return switched is not None and states(
            condition_text, sc._normalized_selector_name(switched[0]), switched[1]
        )

    return {
        witness
        for witness in witnesses
        if witness.numeric_transition is None
        and witness.calendar_attainment_age is None
        and (
            numeric_interval is None
            or not sc._selector_targets_numeric_condition(
                condition_text, witness.selector_name, numeric_interval=numeric_interval
            )
        )
        and connected(witness)
    }
