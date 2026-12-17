"""Public North Dakota per-insured cap from contributor run 6d7c5fdd."""

from pathlib import Path

import pytest
import yaml

from axiom_encode.harness.validator_pipeline import find_source_scope_consistency_issues

FIXTURE = Path(__file__).parent / "fixtures" / "local-nd-insurance-cap-6d7c5fdd"
MODULE = (FIXTURE / "candidate.yaml").read_text()


def test_cap_is_applied_to_each_insured_before_the_tax_unit_sum():
    assert not find_source_scope_consistency_issues(MODULE)
    cases = yaml.safe_load((FIXTURE / "candidate.test.yaml").read_text())
    both = next(
        case for case in cases if case["name"] == "taxpayer_and_spouse_separate_caps"
    )
    premiums = [
        next(iter(item.values())) for item in next(iter(both["input"].values()))
    ]
    assert premiums == [400, 100]
    assert (
        sum(min(value, 250) for value in premiums)
        == next(iter(both["output"].values()))
        == 350
    )


def _expect_mismatch(module):
    issues = find_source_scope_consistency_issues(yaml.safe_dump(module))
    assert any("credit_per_insured" in issue and "TaxUnit" in issue for issue in issues)


@pytest.mark.parametrize(
    "change",
    [
        "no_cap_proof",
        "no_parameter_proof",
        "not_min",
        "unrelated_cap",
        "missing_sum",
        "different_relation",
        "wrong_entity",
        "wrong_relation_order",
        "mixed_versions",
        "wrong_aggregation",
        "non_money",
        "other_period_wrong_formula",
    ],
)
def test_scope_exception_requires_an_evidenced_cap_and_unit_sum(change):
    module = yaml.safe_load(MODULE)
    rules = {r["name"]: r for r in module["rules"]}
    amount = rules["credit_per_insured"]
    cap = rules["annual_credit_cap_per_insured"]
    total = rules["long_term_care_partnership_credit"]
    relation = rules["partnership_credit_taxpayer_or_spouse"]["data_relation"]
    amount_version = amount["versions"][0]
    total_version = total["versions"][0]
    if change == "no_cap_proof":
        amount["metadata"]["proof"]["atoms"].pop()
    elif change == "no_parameter_proof":
        del cap["metadata"]
    elif change == "not_min":
        amount_version["formula"] = amount_version["formula"].replace("min(", "max(")
    elif change == "unrelated_cap":
        amount_version["formula"] = amount_version["formula"].replace(
            cap["name"], "other_cap"
        )
    elif change == "missing_sum":
        module["rules"].remove(total)
    elif change == "different_relation":
        total_version["formula"] = "sum(unrelated.credit_per_insured)"
    elif change == "wrong_entity":
        total["entity"] = "Household"
    elif change == "wrong_relation_order":
        relation["arguments"] = ["TaxUnit", "Person"]
    elif change == "mixed_versions":
        amount["versions"].append({"formula": "0", "effective_from": "2027-01-01"})
    elif change == "wrong_aggregation":
        total_version["formula"] = total_version["formula"].replace("sum(", "max(")
    elif change == "non_money":
        amount["dtype"] = "Integer"
    elif change == "other_period_wrong_formula":
        total["versions"].append({"formula": "0", "effective_from": "2027-01-01"})
    _expect_mismatch(module)


@pytest.mark.parametrize(
    ("field", "wrong"),
    [("dtype", "Integer"), ("entity", "TaxUnit"), ("period", "Month")],
)
def test_cap_must_apply_to_a_person_amount_in_the_same_period(field, wrong):
    module = yaml.safe_load(MODULE)
    premium = next(
        item
        for item in module["inputs"]
        if item["name"].startswith("qualified_partnership_plan_premiums")
    )
    premium[field] = wrong
    _expect_mismatch(module)
