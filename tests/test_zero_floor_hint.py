"""A refused floor of zero names the form that the check reads."""

import json

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITATION = "us/statute/26/synthetic"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
MAX_HINT = sc._ZERO_FLOOR_HINT
FLOOR = "The credit is reduced (but not below zero) by the excess income."
FLOOR_FORM = "if amount < 0: 0 else: amount"
FLOOR_RULES = {"credit_allowed": FLOOR_FORM, "amount": "credit - excess_income"}


def _floor_cases(*wages):
    return [
        (
            {"credit": credit, "excess_income": 3, **paid},
            {
                "credit_allowed": max(0, credit - 3)
                if paid != {"wages": 400}
                else credit,
                "reduced_credit": max(0, credit - 3),
                "amount": credit - 3,
            },
        )
        for paid in [{"wages": value} for value in wages] or [{}]
        for credit in (1, 3, 5)
    ]


def _findings(source, rules, cases):
    """Analyze a made-up module whose cases assert every rule it has."""

    cited = {"corpus_citation_path": CITATION, "excerpt": source}
    atoms = [
        {"path": "versions[0].formula", "kind": "formula", "source": cited},
        {"path": "source", "kind": "source", "source": cited},
    ]
    shape = {"entity": "Person", "period": "Year"}
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [{"name": name, "dtype": "Money", **shape} for name in cases[0][0]],
        "rules": [
            {
                "name": name,
                "kind": "derived",
                "dtype": "Money",
                "source": "synthetic",
                "versions": [{"effective_from": "2024-01-01", "formula": formula}],
                "metadata": {"proof": {"atoms": atoms}},
                **shape,
            }
            for name, formula in rules.items()
        ],
    }
    issues = sc.analyze_complete_source_unit(
        json.dumps(module),
        source,
        corpus_citation_path=CITATION,
        test_cases=[
            {
                "name": f"case_{number}",
                "period": "2025",
                "input": {f"input.{name}": value for name, value in given.items()},
                "output": {name: expected[name] for name in rules},
            }
            for number, (given, expected) in enumerate(cases)
        ],
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_numeric_grounding_occurrences=(
            vp.extract_typed_numeric_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    return {issue.check: issue for issue in issues}


@pytest.mark.parametrize(
    "source",
    [
        FLOOR,
        "The credit is reduced, but not less than zero, by the excess income.",
        "The credit less the excess income shall not be less than zero.",
    ],
)
def test_floor_hint_names_an_accepted_form(source):
    refused = {"credit_allowed": "max(0, credit - excess_income)"}
    findings = _findings(source, refused, _floor_cases())
    assert list(findings) == [BOUNDARY]
    assert findings[BOUNDARY].endswith(MAX_HINT)
    assert f"`{FLOOR_FORM}`" in MAX_HINT
    assert _findings(source, FLOOR_RULES, _floor_cases()) == {}


def test_no_floor_hint_when_only_another_boundary_is_missing():
    source = "If the wages exceed $500, the credit is reduced (but not below zero) by "
    rules = {
        "credit_allowed": "if wages > 500: reduced_credit else: max(credit, 0)",
        "reduced_credit": FLOOR_FORM,
        "amount": "credit - excess_income",
    }
    findings = _findings(source + "the excess income.", rules, _floor_cases(400, 600))
    assert "missing: source unit=500." in findings[BOUNDARY]
    assert MAX_HINT not in findings[BOUNDARY]


def test_no_hint_when_the_text_states_no_floor():
    text = "If the income is more than zero, the credit is the greater of the two."
    branch = sc.SourceStructureBranch(("A",), "", "(A)", text, 0, len(text))
    rules = {"credit": {"versions": [{"formula": "max(wages, rent)"}]}}
    given = {"principal_rules": rules, "principal_rule_paths": {"credit": {("A",)}}}
    assert sc._zero_floor_hint([branch], **given) == ""


def test_no_hint_from_a_rule_of_another_paragraph():
    branch = sc.SourceStructureBranch(("A",), "", "(A)", FLOOR, 0, len(FLOOR))
    rules = {
        name: {"versions": [{"formula": formula}]}
        for name, formula in (("own", "table_max(credit)"), ("other", "max(0, credit)"))
    }
    paths = {"own": {("A",)}, "other": {("B",)}}
    given = {"principal_rules": rules, "principal_rule_paths": paths}
    assert sc._zero_floor_hint([branch], **given) == ""
    paths["other"].add(("A",))
    assert sc._zero_floor_hint([branch], **given) == MAX_HINT


def test_floor_hint_reads_a_floor_broken_across_lines():
    text = FLOOR.replace("below zero", "below\nzero")
    branch = sc.SourceStructureBranch(("A",), "", "(A)", text, 0, len(text))
    rules = {"credit_allowed": {"versions": [{"formula": "max(0, credit)"}]}}
    given = {
        "principal_rules": rules,
        "principal_rule_paths": {"credit_allowed": {("A",)}},
    }
    assert sc._zero_floor_hint([branch], **given) == MAX_HINT
