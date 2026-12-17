"""Source scope of limits for each person, including local run 6d7c5fdd."""

import json
import os
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.rules_engine_compat import run_rulespec_compile
from tests.real_engine import binding_receipt

FIXTURE = Path(__file__).parent / "fixtures" / "local-nd-insurance-cap-6d7c5fdd"
CAP = "The credit under this section for each insured individual may not exceed two hundred fifty dollars in any taxable year."
UNIT = "A taxpayer may claim a credit for the taxpayer's spouse."


def _corrected_candidate():
    # A test-only counterfactual. Preserve the original refusal byte-for-byte.
    payload = yaml.safe_load((FIXTURE / "candidate.yaml").read_text())
    per_person = next(
        rule for rule in payload["rules"] if rule["name"] == "credit_per_insured"
    )
    version = per_person["versions"][0]
    version["formula"] = (
        f"if qualified_long_term_care_partnership_plan: {version['formula']} else: 0"
    )
    return yaml.safe_dump(payload, sort_keys=False)


def test_qualified_plan_gate_and_per_insured_cap_are_accepted():
    content = _corrected_candidate()
    assert vp.find_source_scope_consistency_issues(content) == []
    payload = yaml.safe_load(content)
    per_person = next(
        rule for rule in payload["rules"] if rule["name"] == "credit_per_insured"
    )
    assert vp._rule_source_scope(per_person, "") is None
    # Without the separate per-person evidence the unit mismatch must return.
    per_person["metadata"]["proof"]["atoms"].pop()
    assert any(
        "credit_per_insured" in issue and "TaxUnit" in issue
        for issue in vp.find_source_scope_consistency_issues(yaml.safe_dump(payload))
    )


@pytest.mark.parametrize(
    "limit",
    [
        CAP,
        "The benefit for each eligible child shall not exceed $300.",
        "A deduction for each person is limited to $10.",
        "The allowance for each qualified claimant must not exceed 60 dollars.",
        "The payment for each participant may not exceed $15 per month.",
        "Credit for each applicant cannot exceed $100.",
    ],
)
def test_a_limit_per_person_is_positive_person_evidence(limit):
    assert vp._classify_source_scope(limit) == "person"
    assert vp._classify_source_scope(UNIT) == "unit"


@pytest.mark.parametrize(
    "text",
    [
        "The credit for each household may not exceed $100.",
        "The credit for each insured individual account may not exceed $100.",
        "The credit for each insured individual may be claimed by the household.",
        "The credit for each insured individual may not exceed $100. Households are eligible.",
        "The household benefit for each member shall not exceed $30.",
        "The credit for each child may not exceed the family income limit.",
        "The credit for each eligible person may not exceed $500 per family.",
        "The credit for each eligible person may not exceed $500; another rule applies.",
        "The credit for each person may not exceed $500 for the taxpayer and spouse.",
        "The credit for each applicant may not exceed $500 if the household is eligible.",
    ],
)
def test_unit_and_ambiguous_limits_do_not_supply_person_evidence(text):
    assert vp._classify_source_scope(text) != "person"


def test_corrected_candidate_checks_plan_before_applying_the_cap(real_engine, tmp_path):
    cases = {
        case["name"]: case
        for case in yaml.safe_load((FIXTURE / "candidate.test.yaml").read_text())
    }
    premium = cases["premiums_above_cap"]
    qualified = cases["younger_purchaser_compound_protection"]
    excluded = cases["federal_policy_category_missing"]
    output = next(iter(premium["output"]))
    checks = [
        dict(
            name=plan["name"],
            period=plan["period"],
            input=plan["input"] | premium["input"],
            output={output: expected},
        )
        for plan, expected in [(qualified, 250), (excluded, 0)]
    ]
    couple = cases["taxpayer_and_spouse_separate_caps"]
    for person in next(iter(couple["input"].values())):
        person.update(qualified["input"])
    checks.append(couple)
    checkout = tmp_path / "rulespec-us"
    country = checkout / "us-nd"
    program = country / "statutes/57/57-38-29/3.yaml"
    program.parent.mkdir(parents=True)
    program.write_text(_corrected_candidate())
    pin = binding_receipt(real_engine)["engine_commit"]
    config = checkout / ".axiom/toolchain.toml"
    config.parent.mkdir()
    config.write_text(f'[toolchain]\naxiom_rules_engine_ref = "{pin}"\n')
    artifact = tmp_path / "compiled.json"
    compiled = run_rulespec_compile(
        binary=real_engine.binary,
        program=program,
        rulespec_roots=[checkout],
        output=artifact,
        cwd=real_engine.root,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert compiled.returncode == 0, compiled.stderr or compiled.stdout
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=country,
        axiom_rules_path=real_engine.root,
        local_corpus_release=None,
        enable_oracles=False,
        max_workers=1,
        axiom_rules_engine_ref=pin,
    )
    assert (
        pipeline._run_rulespec_test_cases(
            rules_file=program,
            compiled_path=artifact,
            compiled_payload=json.loads(artifact.read_text()),
            cases=checks,
        )
        == []
    )
