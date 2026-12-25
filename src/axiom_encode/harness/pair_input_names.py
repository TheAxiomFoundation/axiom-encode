"""True names that the exception-pair check missed (#2968, #2944).

The check compares the switched fact's name with the condition's words. Three
kinds of true name differ from them. Each route here asks for every distinctive
word of a short name, so none rests on one shared word.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from . import source_completeness as sc
from .exception_fact_orientation import exception_part

_DEFINING_PLACE = re.compile(
    r"_(?:under|in|of)_(?P<unit>section|regulation|clause|schedule)_"
    r"(?P<number>\d+[a-z]{0,2})$"
)
# Any place that the condition itself names could be another one.
_NAMED_PLACE = re.compile(
    r"\b(?:(?:sub)?(?:section|regulation|clause|schedule|paragraph|part|rule|order|"
    r"division|item|act)s?|chapter|title|code)\b|§|"
    r"\b(?:under|in|of)\s+(?:the\s+)?[a-z]+\.?\s*\d",
    re.IGNORECASE,
)
_CITED_CONDITION = re.compile(
    r"\bto\s+which\s+(?:subparagraph|paragraph|clause|subclause|subsection)\s+"
    r"(?P<labels>(?:\([a-z0-9]+\))+)\s+does\s+not\s+apply\b",
    re.IGNORECASE,
)


def _name_without_defining_place(name: str, condition: str, law: str) -> str | None:
    """Drop "under regulation 57" from a name, unless the text names other places.

    The condition may name none. Where the law numbers places of that kind, the
    name's number must be one of them.
    """

    place = _DEFINING_PLACE.search(name)
    if place is None or _NAMED_PLACE.search(condition):
        return None
    numbered = re.findall(rf"\b{place['unit']}s?\s+(\d+[a-z]{{0,2}})\b", law, re.I)
    if numbered and place["number"] not in map(str.lower, numbered):
        return None
    return name[: place.start()]


def _plain_condition(text: str) -> str:
    """The one "if" or "when" of a one-sentence paragraph, else nothing.

    It opens or ends the sentence, and nothing else in the text limits it.
    """

    text = re.sub(r"^\s*(?:\([a-z0-9]+\)\s*)+", "", text, flags=re.I).strip()
    if re.search(r"[.;:]\s*\S", text) or re.search(
        r"\b(?:unless|except|other|not|no|neither|nor|without|lacks?|cannot|ceas\w+|"
        r"where|in the case of|provided|otherwise|else|instead|rather)\b",
        text,
        re.I,
    ):
        return ""
    found = list(re.finditer(r"\b(?:if|when)\b[^,()]*", text, re.I))
    if len(found) != 1:
        return ""
    opens = found[0].start() == 0
    # A general allowance or a change to an existing duration leaves a
    # baseline even when the opening condition is false.
    if opens and re.search(
        r"\band\s+(?:for\s+any\s+person,\s*\d+|(?:are\s+)?\d+\s+for\s+all\s+persons)\b"
        r"|\bthe\s+\d+\s+days\s+are\s+doubled\b",
        text[found[0].end() :],
        re.I,
    ):
        return ""
    ends = (
        found[0].end() == len(text)
        and text.count(",") == 1
        and text[: found[0].start()].rstrip().endswith(",")
        # In "90 or 120, if ..." the condition may govern only the second part.
        and not re.search(r"\b(?:or|and)\b", text[: found[0].start()], re.I)
    )
    return found[0][0].rstrip(".;:") if opens or ends else ""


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
    return sc._normalized_selector_name(name), value


def reversed_helper_pairs(
    witnesses: set[sc._ExceptionWitness],
    condition: str,
    rules: Mapping[str, dict[str, Any]],
) -> set[tuple[str, tuple[int, ...]]]:
    """An intermediate negation cannot prove that the final rule switches off."""

    reversed_pairs = set()
    for witness in witnesses:
        if not witness.boolean_effect or witness.selector_name not in rules:
            continue
        rule = rules[witness.rule_name]
        if sc._exception_witness_satisfies_requirement(witness, "exclude", rule=rule):
            continue
        # A conjunction gives the main condition as well as the exception.
        formula = sc._unambiguous_rule_formula_text(rule)
        result = sc._parse_formula_expression(formula or "")
        if not isinstance(result, ast.BoolOp) or not isinstance(result.op, ast.And):
            continue
        name, active = witness.selector_name, witness.active_value
        chain: set[str] = set()
        while name in rules and name not in chain:
            chain.add(name)
            formula = sc._unambiguous_rule_formula_text(rules[name])
            node = sc._parse_formula_expression(formula or "")
            while isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                active = not active
                node = node.operand
            if not isinstance(node, ast.Name):
                break
            name = node.id
        else:
            if name in rules:
                continue
            fact = sc._normalized_selector_name(name)
            expected = sc._source_exception_selector_active_value(condition, fact)
            if (
                len(sc._source_selector_distinctive_tokens(fact)) > 1
                and sc._source_selector_relevance_matches(condition, fact)
                and active == expected
            ):
                reversed_pairs.update(
                    (helper, witness.case_pair_identity) for helper in chain
                )
    return reversed_pairs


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
    part = exception_part(branch.text, requirement=requirement)
    if part is not None and part[1] != (requirement == "exclude"):
        return set()
    if re.search(r"\bbut\s+not\s+(?:if|when|where)\b", clause, re.I):
        # The later check of the direction doesn't read these words.
        return set()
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
        short = _name_without_defining_place(name, condition_text, source_text)
        if short is not None and states(condition_text, short, witness.active_value):
            return True
        if witness.selector_name not in principal_rules:
            return False
        name, value = _switched_input(witness, cases, principal_rules) or ("", False)
        # One telling word, such as "refused", could name another fact.
        return len(sc._source_selector_distinctive_tokens(name)) > 1 and states(
            condition_text, name, value
        )

    # Marked so that they add matches and never displace an older one.
    return {
        replace(witness, one_version=True)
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
