"""The dash in a yearly memorandum's title is typography, not subtraction.

USDA's fiscal 2026 and 2027 SNAP memoranda open with `SUBJECT: SNAP – Fiscal Year
2027 Cost-of-Living Adjustments`. The recognizer read `SNAP – Fiscal` as a
subtraction, and then `Cost-of-Living` as the formula a witness must have. A US
guidance unit that prints no amount already reads word dashes as prose, so every
source here prints one. Without `SUBJECT:` the same words can be a real subtraction.
"""

import functools

import pytest

from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

COMPUTATION = "[complete-source-unit:formula-output] Explicit source computation"
GUIDANCE = "us/guidance/usda/fns/snap-fy2027-cola/page-1"
HEADING = (
    "DATE: August 21, 2026 SUBJECT: SNAP – Fiscal Year 2027 Cost-of-Living "
    "Adjustments TO: All State Agencies Supplemental Nutrition Assistance Program "
    "This memorandum provides the fiscal year (FY) 2027 Cost-of-Living Adjustments "
    "(COLA) to the Supplemental Nutrition Assistance Program (SNAP) maximum "
    "allotments, income eligibility standards, and deductions."
)


AMOUNT = " The minimum benefit is $25."


def _computations(source, citation):
    source += AMOUNT
    return [
        issue
        for issue in analyze_complete_source_unit(
            "format: rulespec/v1\nmodule:\n  summary: probe\nrules: []\n",
            source,
            corpus_citation_path=citation,
            test_cases=[],
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile="legacy"
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
        ).issues
        if issue.startswith(COMPUTATION)
    ]


@pytest.mark.parametrize(
    "source",
    (
        HEADING,
        "SUBJECT: SNAP – Fiscal Year 2026 Cost-of-Living Adjustments TO: All States.",
        "SUBJECT: TANF - FY 2027 Funding Levels TO: All States.",
    ),
)
def test_fiscal_year_title_dash_is_prose_in_us_guidance(source):
    assert not _computations(source, GUIDANCE)
    # Statutes keep the generic reading.
    assert _computations(source, "us/statute/7/2014")


@pytest.mark.parametrize(
    "source",
    (
        "The benefit is SNAP - Allotment.",
        "The benefit is Income - 2027.",
        "The benefit is ALLOTMENT - Contribution.",
        "The benefit is SNAP - Fiscal Year 2027.",
        "Benefit = SNAP - Fiscal Year 2027 Contribution.",
        "Net income is AGI - FY 2027 Standard Deduction.",
        "The benefit is MMA – Fiscal Year 2027 Net Income Share.",
        "SNAP – Fiscal Year 2027 Adjustments: the benefit is allotment minus income.",
        HEADING + " The benefit is 22 percent of the maximum allotment.",
    ),
)
def test_subtraction_beside_a_fiscal_year_stays_a_computation(source):
    assert _computations(source, GUIDANCE)
