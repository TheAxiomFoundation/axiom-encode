"""Pin the resolved-threshold boundary witness and its refusals.

The sources, modules and imported modules below are synthetic and test-made.
They are not policy text and not encoder outputs.
"""

from __future__ import annotations

import functools
import hashlib

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
PAIR = "complete-source-unit:tests/exception-pair-missing"
CITATION = "us-az/manual/des/faa5/synthetic-first-month/block-1"
PREFIX = "us-az:policies/des/faa5/synthetic-first-month/block-1"
PROVIDER = "us-az:policies/des/faa5/synthetic-first-month/amounts"
OUTPUT = "first_month_benefit_withheld"
SENTENCE = "When the first-month allotment is less than $10, no benefit is issued for that month."
SOURCE = f"Benefits for the first month follow this rule.\n\n{SENTENCE}\n"


def _provider(threshold_formula: str = "'10'") -> str:
    return f"""format: rulespec/v1
module:
  summary: Synthetic provider of the first-month threshold.
rules:
  - name: first_month_no_issue_threshold
    kind: parameter
    dtype: Money
    versions:
      - effective_from: '2026-01-01'
        formula: {threshold_formula}
"""


def _record(content: str, name: str = "first_month_no_issue_threshold"):
    return ResolvedImportedExport(
        import_uri=f"{PROVIDER}#{name}",
        canonical_target=PROVIDER,
        export_name=name,
        resolved_path="synthetic/amounts.yaml",
        jurisdiction_root=None,
        content_sha256=hashlib.sha256(content.encode()).hexdigest(),
        content=content,
        consumer_imports=(f"{PROVIDER}#{name}",),
    )


def _module(formula: str, *, extra_inputs: str = "") -> str:
    return f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {CITATION}
  summary: Synthetic first-month rule.
imports:
  - {PROVIDER}#first_month_no_issue_threshold
inputs:
  - name: first_month_allotment
    entity: Household
    dtype: Money
    period: Month
{extra_inputs}rules:
  - name: {OUTPUT}
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    source: synthetic first month block 1
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: condition
            source:
              corpus_citation_path: {CITATION}
              excerpt: {SENTENCE}
    versions:
      - effective_from: '2026-08-01'
        formula: |-
          {formula}
"""


def _case(name, allotment, holds, **extra):
    inputs = {f"{PREFIX}#input.first_month_allotment": allotment}
    inputs.update({f"{PREFIX}#input.{key}": value for key, value in extra.items()})
    return {
        "name": name,
        "period": "2026-08",
        "input": inputs,
        "output": {f"{PREFIX}#{OUTPUT}": "holds" if holds else "not_holds"},
    }


def _checks(content, cases, records, *, source=SOURCE, citation=CITATION):
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        imported_symbol_contents=tuple((r.export_name, r.content) for r in records),
        imported_export_bindings=tuple(records),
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


LESS_THAN = "first_month_allotment < first_month_no_issue_threshold"
GOOD_CASES = [
    _case("below", 9, True),
    _case("at", 10, False),
    _case("above", 11, False),
]


def test_imported_threshold_with_cases_at_and_across_is_witnessed():
    assert BOUNDARY not in _checks(
        _module(LESS_THAN), GOOD_CASES, [_record(_provider())]
    )


@pytest.mark.parametrize(
    ("label", "formula", "cases", "records"),
    [
        (
            "no_case_at_the_number",
            LESS_THAN,
            [_case("below", 9, True), _case("above", 11, False)],
            "good",
        ),
        (
            "equal_outputs_at_and_across",
            LESS_THAN,
            [
                _case("below", 9, False),
                _case("at", 10, False),
                _case("above", 11, False),
            ],
            "good",
        ),
        ("import_not_resolved", LESS_THAN, GOOD_CASES, "none"),
        ("threshold_not_a_literal", LESS_THAN, GOOD_CASES, "derived"),
        ("threshold_is_another_number", LESS_THAN, GOOD_CASES, "eleven"),
        # "less than $10" read as "$10 or less": the case at 10 sits with the
        # inside side, so at and across agree and only the outside differs.
        (
            "wrong_operator",
            "first_month_allotment <= first_month_no_issue_threshold",
            [_case("below", 9, True), _case("at", 10, True), _case("above", 11, False)],
            "good",
        ),
    ],
)
def test_unresolved_or_unproven_threshold_stays_refused(label, formula, cases, records):
    record_sets = {
        "good": [_record(_provider())],
        "none": [],
        "derived": [_record(_provider("first_month_allotment_floor * 2"))],
        "eleven": [_record(_provider("'11'"))],
    }
    checks = _checks(_module(formula), cases, record_sets[records])
    assert checks & {BOUNDARY, PAIR}, label


def test_cases_that_differ_in_a_second_input_stay_refused():
    extra = """  - name: household_is_destitute
    entity: Household
    dtype: Boolean
    period: Month
"""
    formula = f"{LESS_THAN} and not household_is_destitute"
    cases = [
        _case("below", 9, True, household_is_destitute=False),
        _case("at", 10, False, household_is_destitute=True),
        _case("above", 11, False, household_is_destitute=True),
    ]
    assert BOUNDARY in _checks(
        _module(formula, extra_inputs=extra), cases, [_record(_provider())]
    )


CLAMP_CITATION = "us/guidance/usda/fns/synthetic-vehicle-chart/page-1"
CLAMP_PREFIX = "us:guidance/usda/fns/synthetic-vehicle-chart/page-1"
CLAMP_SENTENCE = "Exclude one vehicle up to $22,000 and count the value above it."
CLAMP_SOURCE = f"Vehicle rule.\n\n{CLAMP_SENTENCE}\n"
CLAMP_FORMULA = "max(0, excluded_vehicle_value - vehicle_exclusion_limit)"


def _clamp_module(limit: str, formula: str = CLAMP_FORMULA) -> str:
    return f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {CLAMP_CITATION}
  summary: Synthetic vehicle exclusion.
inputs:
  - name: excluded_vehicle_value
    entity: Household
    dtype: Money
    period: Month
rules:
  - name: vehicle_exclusion_limit
    kind: parameter
    dtype: Money
    source: synthetic vehicle chart page 1
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: parameter
            source:
              corpus_citation_path: {CLAMP_CITATION}
              excerpt: {CLAMP_SENTENCE}
    versions:
      - effective_from: '2026-06-01'
        formula: '{limit}'
  - name: counted_excess_vehicle_value
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    source: synthetic vehicle chart page 1
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: {CLAMP_CITATION}
              excerpt: {CLAMP_SENTENCE}
    versions:
      - effective_from: '2026-06-01'
        formula: |-
          {formula}
"""


def _clamp_cases(rows):
    return [
        {
            "name": f"value_{value}",
            "period": "2026-06",
            "input": {f"{CLAMP_PREFIX}#input.excluded_vehicle_value": value},
            "output": {f"{CLAMP_PREFIX}#counted_excess_vehicle_value": result},
        }
        for value, result in rows
    ]


def _clamp_checks(limit, rows, formula=CLAMP_FORMULA):
    return _checks(
        _clamp_module(limit, formula),
        _clamp_cases(rows),
        [],
        source=CLAMP_SOURCE,
        citation=CLAMP_CITATION,
    )


def test_clamp_with_cases_below_at_and_above_is_witnessed():
    rows = [(21000, 0), (22000, 0), (25000, 3000)]
    assert BOUNDARY not in _clamp_checks("22000", rows)


@pytest.mark.parametrize(
    ("label", "rows"),
    [
        ("no_case_above", [(21000, 0), (22000, 0)]),
        ("no_case_at", [(21000, 0), (25000, 3000)]),
    ],
)
def test_clamp_without_the_crossing_pair_stays_refused(label, rows):
    assert BOUNDARY in _clamp_checks("22000", rows), label


@pytest.mark.parametrize(
    ("label", "limit", "formula"),
    [
        ("limit_is_another_number", "21000", CLAMP_FORMULA),
        (
            "input_used_outside_the_clamp",
            "22000",
            CLAMP_FORMULA + " + excluded_vehicle_value - excluded_vehicle_value",
        ),
        (
            "limit_not_a_literal",
            "22000",
            "max(0, excluded_vehicle_value - vehicle_exclusion_limit * 1)",
        ),
    ],
)
def test_clamp_that_does_not_resolve_stays_refused(label, limit, formula):
    rows = [(21000, 0), (22000, 0), (25000, 3000)]
    assert BOUNDARY in _clamp_checks(limit, rows, formula), label
