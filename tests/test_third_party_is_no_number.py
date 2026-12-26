"""Synthetic verification rules for the formula witness check (#3217)."""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_occurrences_from_text,
)
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CHECK = "complete-source-unit:tests/formula-branch-unwitnessed"
PREFIX = "us:regulations/7-cfr/273/99"
START = (
    "If the household reports liquid resources that exceed 75% of the applicable "
    "resource limit, "
)


def findings(ending):
    source = START + ending
    candidate = f"""format: rulespec/v1
module:
  summary: Synthetic verification test.
  source_verification:
    corpus_citation_path: us/regulation/7/273/99
inputs:
  - name: reported_liquid_resources
    entity: Household
    dtype: Money
    period: Month
    unit: USD
  - name: applicable_resource_limit
    entity: Household
    dtype: Money
    period: Month
    unit: USD
rules:
  - name: verification_share
    kind: parameter
    dtype: Rate
    source: synthetic threshold
    versions:
      - effective_from: '2026-01-01'
        formula: 0.75
  - name: verification_required
    kind: derived
    entity: Household
    period: Month
    dtype: Judgment
    source: synthetic verification
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: formula
            source:
              corpus_citation_path: us/regulation/7/273/99
              excerpt: "{source}"
    versions:
      - effective_from: '2026-01-01'
        formula: reported_liquid_resources > applicable_resource_limit * verification_share
"""
    cases = [
        {
            "name": name,
            "period": "2026-05",
            "input": {
                f"{PREFIX}#input.reported_liquid_resources": resources,
                f"{PREFIX}#input.applicable_resource_limit": 1000,
            },
            "output": {f"{PREFIX}#verification_required": required},
        }
        for name, resources, required in (
            ("below", 749.99, False),
            ("equal", 750, False),
            ("above", 750.01, True),
        )
    ]
    result = replay_case(
        ReplayCase(
            case_id="verification",
            run_id="synthetic",
            citation="us/regulation/7/273/99",
            module_path="regulations/7-cfr/273/99.yaml",
            candidate=candidate,
            tests=yaml.safe_dump(cases),
            source=source,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert result["error"] is None, result
    return [issue for issue in result["issues"] if issue.check == CHECK]


@pytest.mark.parametrize(
    "ending",
    [
        "verification of a third of the resource limit is required.",
        "verification of one third of the income is required.",
        "verification of a third of the income is required.",
        "verification in the third month is required.",
        "verification for the third child is required.",
        "verification for the third and each further person is required.",
        "verification for the third person in the household is required.",
        "verification for each third person is required.",
        "verification for the second and third persons is required.",
        "verification for the third person and each additional person is required.",
        "verification for the third person or household member is required.",
        "verification for the third applicant is required.",
    ],
)
def test_missing_quantity_stays_refused(ending):
    assert findings(ending)


@pytest.mark.parametrize(
    "ending",
    [
        "third party verification is required.",
        "third-party verification is required.",
        "verification by a third party is required.",
        "a second opinion is required.",
        "written verification is required.",
        "verification by third parties is required.",
        "verification by a third person is required.",
        "verification by third persons is required.",
        "second opinions are required.",
    ],
)
def test_verification(ending):
    assert not findings(ending)


def test_household_position():
    text = "for the third person in the household, add $50"
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "clause", text, 0, len(text)
    )
    occurrences = sc._formula_branch_computation_occurrences(
        branch,
        interval=None,
        extract_numeric_occurrences=extract_typed_numeric_occurrences_from_text,
    )
    assert sorted(item.value for item in occurrences) == [3, 50]


def test_missing_number_feedback():
    (issue,) = findings("verification above $100 is required.")
    assert "No matching formula value for `100`" in issue
    assert "verification above $100 is required." in issue.split("No matching")[1]
    (issue,) = findings("verification in the third month is required.")
    assert "No matching formula value for `third` (3)" in issue
