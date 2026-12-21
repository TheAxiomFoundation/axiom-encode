"""Read "at least an average of N" as the bound "at least N".

The sources, modules and cases below are synthetic and test-made. They are
not policy text and not encoder outputs. Each must-pass case has a must-fail
twin: a pair on one side of the bound, a formula with another bound, a negated
phrase, and a phrase with a second noun.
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

PAIR = "complete-source-unit:tests/exception-pair-missing"
CITATION = "us-az/manual/des/faa5/synthetic-average/block-1"
PREFIX = "us-az:policies/des/faa5/synthetic-average/block-1"
HOURS = "weekly_work_hours"
TARGET = "work_rule_met"
EXTRACT = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
)


def _module(clause, minimum):
    return f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {CITATION}
  summary: synthetic
inputs:
  - name: {HOURS}
    entity: Household
    dtype: Decimal
    period: Month
rules:
  - name: work_hour_minimum
    kind: parameter
    dtype: Decimal
    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: parameter
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{clause}"
    versions:
      - effective_from: '2026-01-01'
        formula: '{minimum}'
  - name: {TARGET}
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: condition
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{clause}"
    versions:
      - effective_from: '2026-08-01'
        formula: |-
          {HOURS} >= work_hour_minimum
"""


def _cases(values, minimum):
    return [
        {
            "name": f"hours_{value}",
            "period": "2026-08",
            "input": {f"{PREFIX}#input.{HOURS}": value},
            "output": {
                f"{PREFIX}#{TARGET}": "holds" if value >= minimum else "not_holds"
            },
        }
        for value in values
    ]


def _checks(clause, values, minimum=20):
    profile = _numeric_profile_for_citation_path(CITATION)
    content = _module(clause, minimum)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        f"Work rule.\n\n{clause}\n",
        corpus_citation_path=CITATION,
        test_cases=_cases(values, minimum),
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


AVERAGE = "The work rule is met only if the member works at least an average of 20 hours a week."


@pytest.mark.parametrize(
    "clause",
    [
        AVERAGE,
        "The work rule is met if the member works at least an average of 20 hours a week.",
        # The order that main already read keeps its reading.
        "The work rule is met only if the member works an average of at least 20 hours a week.",
    ],
)
def test_an_average_bound_pair_is_a_witness(clause):
    assert PAIR not in _checks(clause, [19, 20])


def test_the_average_bound_needs_the_new_phrase(monkeypatch):
    """Mutant proof: without the average gap, the refusal returns."""

    monkeypatch.setattr(sc, "_STATED_BOUND_GAP", r"(?:the\s+)?")
    assert PAIR in _checks(AVERAGE, [19, 20])


def test_a_pair_on_one_side_of_the_average_bound_is_refused():
    assert PAIR in _checks(AVERAGE, [25, 30])


def test_a_formula_with_another_bound_is_refused():
    assert PAIR in _checks(AVERAGE, [20, 21], minimum=21)


@pytest.mark.parametrize(
    "clause",
    [
        "The work rule is met only if the member does not work at least an average of 20 hours a week.",
        "The work rule is met only if the member works at least an average weekly total of 20 hours.",
        "The work rule is met only if the member works at least an average or a total of 20 hours a week.",
    ],
)
def test_a_negated_or_other_average_phrase_is_refused(clause):
    assert PAIR in _checks(clause, [19, 20])


@pytest.mark.parametrize(
    ("text", "relation"),
    [
        ("works at least an average of 20 hours", ">="),
        ("works at least the average of 20 hours", ">="),
        ("earns more than an average of $500", ">"),
        ("works less than an average of 20 hours", "<"),
    ],
)
def test_stated_bounds_read_the_average_phrase(text, relation):
    bounds = sc._stated_bounds(text, extract_numeric_occurrences=EXTRACT)
    assert {bound[1] for bound in bounds} == {relation}


@pytest.mark.parametrize(
    "text",
    [
        "does not work at least an average of 20 hours",
        # The negation sits more than 32 characters before the number.
        "does not ever really work at least an average of 20 hours",
        "is not at least an average of 20 hours",
        "works at least an average weekly total of 20 hours",
        "works an average of 20 hours",
    ],
)
def test_stated_bounds_refuse_negated_and_unbounded_average_phrases(text):
    assert not sc._stated_bounds(text, extract_numeric_occurrences=EXTRACT)


@pytest.mark.parametrize(
    ("text", "lower", "upper"),
    [
        ("at least an average of 20 hours a week", 20.0, None),
        ("less than an average of 20 hours", None, 20.0),
    ],
)
def test_the_interval_reader_takes_the_average_noun(text, lower, upper):
    interval = sc._formula_interval_from_text(text, extract_numeric_occurrences=EXTRACT)
    assert interval is not None
    assert (interval.lower and interval.lower.value) == lower
    assert (interval.upper and interval.upper.value) == upper


@pytest.mark.parametrize(
    "text",
    [
        "at least an average weekly total of 20 hours",
        "at least an average amount of 20",
    ],
)
def test_the_interval_reader_takes_one_noun_only(text):
    assert (
        sc._formula_interval_from_text(text, extract_numeric_occurrences=EXTRACT)
        is None
    )
