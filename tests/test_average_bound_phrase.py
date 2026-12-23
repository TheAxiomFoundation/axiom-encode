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
    return _analyze(_module(clause, minimum), clause, _cases(values, minimum))


def _analyze(content, clause, cases):
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        f"Work rule.\n\n{clause}\n",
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
        ("works at least an average of 20 hours a week", ">="),
        ("earns more than an average of $500 per month", ">"),
        ("works less than an average of 20 hours weekly", "<"),
    ],
)
def test_stated_bounds_read_the_average_phrase(text, relation):
    bounds = sc._stated_bounds(text, extract_numeric_occurrences=EXTRACT)
    assert {bound[1] for bound in bounds} == {relation}


@pytest.mark.parametrize(
    "text",
    [
        "does not work at least an average of 20 hours a week",
        # The negation sits more than 32 characters before the number.
        "does not ever really work at least an average of 20 hours a week",
        "is not at least an average of 20 hours a week",
        "works at least an average weekly total of 20 hours",
        "works an average of 20 hours",
        # "The average of N items" is a mean over N items, not a mean of N.
        "works at least the average of 20 hours",
        "income exceeds the average of 3 prior years' income",
        "is more than the average of $500 and $700",
        "works at least average of 20 hours",
        # An average that is not a rate counts items ("3 prior months").
        "works at least an average of 3 prior months",
        "income over an average of 3 years",
        "at least an average of 3 prior years' income",
        "works at least an average of 20 hours",
        # The rate must end its phrase on the same line.
        "works at least an average of 20 hours\n\na week",
        "serves at least an average of 3 children a day care center",
    ],
)
def test_stated_bounds_refuse_negated_and_unbounded_average_phrases(text):
    assert not sc._stated_bounds(text, extract_numeric_occurrences=EXTRACT)


@pytest.mark.parametrize(
    ("text", "lower", "upper"),
    [
        ("at least an average of 20 hours a week", 20.0, None),
        ("less than an average of 20 hours per week", None, 20.0),
        ("more than an average of $500 a month", 500.0, None),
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
        "at least the average of 3 consecutive months of earnings",
        "income exceeds the average of 3 prior years' income",
        "at least average of 20 hours",
        "at least an average of the 20 hours",
        "at least an average of 3 prior years' income",
        "at least an average of 3 consecutive months",
        "at least an average of 20 hours",
        "at least an average of 20 hours\n\na week",
        "at least an average of 3 children a day care center",
    ],
)
def test_the_interval_reader_takes_one_noun_only(text):
    assert (
        sc._formula_interval_from_text(text, extract_numeric_occurrences=EXTRACT)
        is None
    )


THE_AVERAGE = (
    "The work rule is met only if the member works at least the average of 3 "
    "prior months."
)


def test_the_definite_average_gives_no_pair_credit_to_a_wrong_bound():
    assert PAIR in _checks(THE_AVERAGE, [2, 3], minimum=3)


def test_the_definite_average_adds_no_boundary_demand():
    content = _module(THE_AVERAGE, 3).replace(
        f"{HOURS} >= work_hour_minimum", f"{HOURS} >= prior_average_hours"
    )
    content = content.replace(
        "rules:\n",
        "  - name: prior_average_hours\n"
        "    entity: Household\n"
        "    dtype: Decimal\n"
        "    period: Month\n"
        "rules:\n",
        1,
    )
    cases = [
        {
            "name": f"hours_{hours}",
            "period": "2026-08",
            "input": {
                f"{PREFIX}#input.{HOURS}": hours,
                f"{PREFIX}#input.prior_average_hours": 20,
            },
            "output": {f"{PREFIX}#{TARGET}": "holds" if hours >= 20 else "not_holds"},
        }
        for hours in (19, 20)
    ]
    checks = _analyze(content, THE_AVERAGE, cases)
    assert "complete-source-unit:tests/boundary-unexercised" not in checks


def test_a_counting_average_gives_no_pair_credit_to_a_wrong_bound():
    clause = (
        "The work rule is met only if the member works at least an average of 3 "
        "prior months."
    )
    assert PAIR in _checks(clause, [2, 3], minimum=3)
