"""Claims behind a reviewer refusal, checked through the real engine.

The stand-in executor of ``test_review_value_evidence.py`` proves the decision
rule. These tests prove that a claim compiles, reaches the engine with the
module's own input names and is compared as a companion test is. The module and
its source text are synthetic.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from axiom_encode import review_value_evidence as evidence
from axiom_encode.harness.validator_pipeline import (
    ValidationResult,
    ValidatorPipeline,
)

SOURCE = (
    "A blind person deducts $50 from earned income. No other person takes this "
    "deduction. A person may keep a guide dog when the person is blind."
)
MODULE = """format: rulespec/v1
module:
  summary: Synthetic deduction.
inputs:
- name: blind
  entity: Person
  dtype: Boolean
  period: Month
- name: earned_income
  entity: Person
  dtype: Money
  unit: USD
  period: Month
rules:
- name: blind_deduction_amount
  kind: parameter
  dtype: Money
  unit: USD
  source: Synthetic source
  versions:
  - effective_from: '2026-01-01'
    formula: '50'
- name: countable_income
  kind: derived
  entity: Person
  dtype: Money
  unit: USD
  period: Month
  source: Synthetic source
  versions:
  - effective_from: '2026-01-01'
    formula: 'if CONDITION: max(earned_income - blind_deduction_amount, 0) else: earned_income'
- name: may_keep_guide_dog
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: Synthetic source
  versions:
  - effective_from: '2026-01-01'
    formula: blind
"""


def _claim(rows, **changes):
    return {
        "issue": 1,
        "kind": "value",
        "other_claims": False,
        "source_quote": "A blind person deducts $50 from earned income.",
        "rule": "countable_income",
        "output": "countable_income",
        "period": "2026-02",
        "inputs": {"earned_income": 400.5},
        "condition_input": "blind",
        "cases": [
            {"condition_value": value, "module_gives": x, "source_requires": y}
            for value, x, y in rows
        ],
        **changes,
    }


@pytest.fixture
def judge(tmp_path, real_engine):
    def run(claim, *, issue=None, condition="blind", module=MODULE):
        root = tmp_path.resolve() / "rulespec-us"
        rules_file = root / "us/policies/example/deduction.yaml"
        rules_file.parent.mkdir(parents=True, exist_ok=True)
        rules_file.write_text(module.replace("CONDITION", condition))
        pipeline = ValidatorPipeline(
            policy_repo_path=root / "us",
            axiom_rules_path=real_engine.root,
            enable_oracles=False,
            local_corpus_release=None,
        )
        review = ValidationResult(
            "generalist-reviewer",
            passed=False,
            score=4.0,
            issues=[issue or f"`{claim['rule']}` is wrong."],
        )
        with (
            patch.object(
                ValidatorPipeline,
                "_axiom_rules_binary",
                return_value=real_engine.binary,
            ),
            patch(
                "axiom_encode.harness.validator_pipeline.run_claude_code",
                return_value=(json.dumps({"claims": [claim]}), 0),
            ),
        ):
            report = evidence.collect_review_value_evidence(
                pipeline, rules_file, review, source_text=SOURCE
            )
        assert report["status"] == "collected", report
        return report["claims"][0]

    return run


# Three modules with a real defect in one rule, seen through another output
# that gives the required value. Each claim misreads the later rule.
DOWNSTREAM = """format: rulespec/v1
module:
  summary: Synthetic deduction.
inputs:
- {name: blind, entity: Person, dtype: Boolean, period: Month}
- {name: elderly, entity: Person, dtype: Boolean, period: Month}
- {name: earned_income, entity: Person, dtype: Money, unit: USD, period: Month}
rules:
- name: amount
  kind: parameter
  dtype: Money
  unit: USD
  source: Synthetic source
  versions: [{effective_from: '2026-01-01', formula: '50'}]
- name: deduction
  kind: derived
  entity: Person
  dtype: Money
  unit: USD
  period: Month
  source: Synthetic source
  versions: [{effective_from: '2026-01-01', formula: 'if blind: amount else: 0'}]
- name: result
  kind: derived
  entity: Person
  dtype: Money
  unit: USD
  period: Month
  source: Synthetic source
  versions: [{effective_from: '2026-01-01', formula: 'FORMULA'}]
"""


@pytest.mark.parametrize(
    ("formula", "changes", "rows"),
    [
        (
            "max(earned_income - deduction, 0)",
            {
                "rule": "deduction",
                "inputs": {"blind": True},
                "condition_input": "earned_income",
            },
            [(30, -20, 0), (400, 350, 350)],
        ),
        (
            "if elderly: earned_income else: earned_income - deduction",
            {
                "rule": "deduction",
                "inputs": {"blind": True, "elderly": True},
                "condition_input": "earned_income",
            },
            [(30, 0, 30), (400, 350, 400)],
        ),
        (
            "if blind: min(earned_income, amount) else: 0",
            {"rule": "amount", "inputs": {"earned_income": 40}},
            [(True, 50, 40), (False, 0, 0)],
        ),
    ],
    ids=["masked-later", "never-reached", "masked-parameter"],
)
def test_a_defect_that_a_later_rule_hides_is_never_refuted(
    judge, formula, changes, rows
):
    record = judge(
        _claim(rows, output="result", **changes),
        module=DOWNSTREAM.replace("FORMULA", formula),
    )
    assert record["reason"] == "rule_is_not_the_output", record


def test_a_restatement_that_names_the_later_rule_is_not_refuted(judge):
    """The defect is in ``deduction``: it is not capped at the earned income.
    The second call names the later rule, whose value is right."""

    record = judge(
        _claim(
            [(30, -20, 0), (400, 350, 350)],
            rule="result",
            output="result",
            inputs={"blind": True},
            condition_input="earned_income",
        ),
        issue="`deduction` gives $50 to a person who earns $30.",
        module=DOWNSTREAM.replace("FORMULA", "max(earned_income - deduction, 0)"),
    )
    assert record["reason"] == "issue_does_not_name_the_rule", record


@pytest.mark.parametrize(
    ("formula", "issue"),
    [
        (
            "if blind: earned_income - amount else: "
            "(if elderly: earned_income + 1 else: earned_income)",
            "`result` adds $1 when `elderly` holds.",
        ),
        (
            "earned_income - deduction",
            "`result` has no $50 reduction for an elderly person.",
        ),
    ],
    ids=["another-branch", "never-read"],
)
def test_a_pair_on_another_input_than_the_issue_is_not_refuted(judge, formula, issue):
    module = (
        DOWNSTREAM.replace("FORMULA", formula)
        + """- name: senior_flag
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  source: Synthetic source
  versions: [{effective_from: '2026-01-01', formula: 'elderly'}]
"""
    )
    record = judge(
        _claim(
            [(True, 400, 350), (False, 400, 400)],
            rule="result",
            output="result",
            inputs={"earned_income": 400, "elderly": False},
        ),
        issue=issue,
        module=module,
    )
    assert [float(value) for value in record["actual"]] == [350, 400]
    assert record["reason"] == "issue_names_another_input", record


MISREAD = [(True, 400.5, 350.5), (False, 400.5, 400.5)]


def test_the_engine_refutes_a_misread_module(judge):
    record = judge(_claim(MISREAD))
    assert record["result"] == evidence.REFUTED, record


def test_the_engine_confirms_a_module_that_ignores_the_condition(judge):
    """The same claim about a module that has the defect. The condition is
    read, but in a way that can never hold."""

    record = judge(_claim(MISREAD), condition="blind and not blind")
    assert record["result"] == evidence.CONFIRMED, record


def test_a_module_that_never_reads_the_condition_gives_no_result(judge):
    record = judge(_claim(MISREAD), condition="earned_income < 0")
    assert record["reason"] == "condition_not_read_by_output"


def test_a_mistyped_fact_gives_no_result(judge):
    rows = [("true", 400.5, 350.5), ("false", 400.5, 400.5)]
    assert judge(_claim(rows))["reason"] == "case_did_not_run"


def test_the_engine_judges_a_judgment(judge):
    claim = _claim(
        [(True, "not_holds", "holds"), (False, "not_holds", "not_holds")],
        source_quote="A person may keep a guide dog",
        rule="may_keep_guide_dog",
        output="may_keep_guide_dog",
        inputs={},
    )
    record = judge(claim)
    assert record["result"] == evidence.REFUTED, record
    assert record["actual"] == ["holds", "not_holds"]
