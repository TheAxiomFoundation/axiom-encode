"""Pin the count_where boundary witness and its refusals.

The sources and modules below are synthetic and test-made. They are not
policy text and not encoder outputs.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
PAIR = "complete-source-unit:tests/exception-pair-missing"
CITATION = "us-az/manual/des/faa5/synthetic-elderly/block-1"
PREFIX = "us-az:policies/des/faa5/synthetic-elderly/block-1"
SENTENCE = (
    "A household with at least one member who is age 60 or older qualifies for "
    "the higher asset limit."
)
SOURCE = f"Asset limits.\n\n{SENTENCE}\n"
HOUSEHOLD_RULE = "household_qualifies_for_higher_asset_limit"
PERSON_RULE = "person_is_age_60_or_older"
COUNT_FORMULA = (
    f"count_where(member_of_household, {PERSON_RULE}) >= elderly_member_minimum"
)
PERSON_FORMULA = "person_age >= elderly_age_threshold"


def _atom(kind: str) -> str:
    return f"""          - path: versions[0].formula
            kind: {kind}
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{SENTENCE}"
"""


def _parameter(name: str, value: int, dtype: str) -> str:
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    source: synthetic
    metadata:
      proof:
        atoms:
{_atom("parameter")}    versions:
      - effective_from: '2026-01-01'
        formula: '{value}'
"""


def _derived(name: str, entity: str, formula: str) -> str:
    return f"""  - name: {name}
    kind: derived
    entity: {entity}
    dtype: Judgment
    period: Month
    source: synthetic
    metadata:
      proof:
        atoms:
{_atom("condition")}    versions:
      - effective_from: '2026-08-01'
        formula: |-
          {formula}
"""


def _module(count_formula: str = COUNT_FORMULA, person_formula: str = PERSON_FORMULA):
    return (
        f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {CITATION}
  summary: synthetic
rules:
  - name: member_of_household
    kind: data_relation
    data_relation:
      predicate: member_of_household
      arity: 2
      arguments:
      - Person
      - Household
    source: synthetic
"""
        + _parameter("elderly_age_threshold", 60, "Integer")
        + _parameter("elderly_member_minimum", 1, "Count")
        + _derived(PERSON_RULE, "Person", person_formula)
        + _derived(HOUSEHOLD_RULE, "Household", count_formula)
    )


def _member(age, **extra):
    member = {f"{PREFIX}#input.person_age": age}
    member.update({f"{PREFIX}#input.{key}": value for key, value in extra.items()})
    return member


def _household(name, members, holds, **inputs):
    case_inputs = {f"{PREFIX}#relation.member_of_household": members}
    case_inputs.update(
        {f"{PREFIX}#input.{key}": value for key, value in inputs.items()}
    )
    return {
        "name": name,
        "period": "2026-08",
        "input": case_inputs,
        "output": {f"{PREFIX}#{HOUSEHOLD_RULE}": "holds" if holds else "not_holds"},
    }


def _person(name, age, holds):
    return {
        "name": name,
        "period": "2026-08",
        "input": {f"{PREFIX}#input.person_age": age},
        "output": {f"{PREFIX}#{PERSON_RULE}": "holds" if holds else "not_holds"},
    }


PERSON_CASES = [_person("age_59", 59, False), _person("age_60", 60, True)]
HOUSEHOLD_CASES = [
    _household("none", [_member(59), _member(30)], False),
    _household("one", [_member(60), _member(30)], True),
    _household("two", [_member(60), _member(61)], True),
]


def _checks(content, cases):
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        SOURCE,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    )
    return {issue.check for issue in analysis.issues}


@pytest.mark.parametrize(
    "count_formula",
    [
        COUNT_FORMULA,
        f"count_where(member_of_household, {PERSON_RULE}) >= 1",
        f"elderly_member_minimum <= count_where(member_of_household, {PERSON_RULE})",
    ],
)
def test_count_where_with_cases_at_and_across_the_count_is_witnessed(count_formula):
    assert not _checks(_module(count_formula), PERSON_CASES + HOUSEHOLD_CASES)


@pytest.mark.parametrize(
    ("label", "count_formula", "person_formula", "cases"),
    [
        (
            "no_case_at_the_count",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES + [HOUSEHOLD_CASES[0], HOUSEHOLD_CASES[2]],
        ),
        (
            "equal_outputs_at_and_across",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], True),
                _household("one", [_member(60), _member(30)], True),
            ],
        ),
        (
            "predicate_never_false",
            COUNT_FORMULA,
            PERSON_FORMULA,
            [_person("age_60", 60, True), _person("age_70", 70, True)]
            + HOUSEHOLD_CASES,
        ),
        (
            "predicate_cases_disagree_with_the_formula",
            COUNT_FORMULA,
            PERSON_FORMULA,
            [_person("age_59", 59, True), _person("age_60", 60, True)]
            + [_person("age_30", 30, False)]
            + HOUSEHOLD_CASES,
        ),
        # "at least one" read as "more than one": counts 0 and 1 both fail.
        (
            "wrong_operator",
            f"count_where(member_of_household, {PERSON_RULE}) > elderly_member_minimum",
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [_member(59), _member(30)], False),
                _household("one", [_member(60), _member(30)], False),
                _household("two", [_member(60), _member(61)], True),
            ],
        ),
        (
            "member_without_the_predicate_input",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [{}, _member(30)], False),
                _household("one", [_member(60), _member(30)], True),
            ],
        ),
        (
            "second_input_differs",
            COUNT_FORMULA,
            PERSON_FORMULA,
            PERSON_CASES
            + [
                _household("none", [_member(59)], False, household_size=1),
                _household("one", [_member(60)], True, household_size=2),
            ],
        ),
        (
            "predicate_reads_a_non_member_construct",
            COUNT_FORMULA,
            "max(person_age, 0) >= elderly_age_threshold",
            PERSON_CASES + HOUSEHOLD_CASES,
        ),
    ],
)
def test_count_where_that_does_not_resolve_stays_refused(
    label, count_formula, person_formula, cases
):
    checks = _checks(_module(count_formula, person_formula), cases)
    assert checks & {BOUNDARY, PAIR}, label
