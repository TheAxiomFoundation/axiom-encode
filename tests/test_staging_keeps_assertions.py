"""Staging keeps every assertion and formula the model wrote.

Removed staging steps (each changed or dropped model content without a record):
- the single-amount slice dropped `alternate` and annual `effective_date_boundary`
  cases, every non-numeric output of a case with more than one output, and
  rewrote annual periods;
- the Month `pre_effective` all-zero case was dropped;
- every output that names an `indexed_by` parameter was stripped (now the typed
  check `tests:table-cell/unevaluable` refuses an assertion the runner cannot
  evaluate);
- formula-local assignments were inlined and `elif`/`then:`/ternary formulas
  rewritten (the engine parses multi-line and `elif` conditionals itself).
"""

import json
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import evals as E
from axiom_encode.harness.validator_pipeline import (
    CHECK_TABLE_CELL_UNEVALUABLE,
    CHECK_TEST_OUTPUT_VALUE_NOT_SCALAR,
    ValidatorPipeline,
    find_indexed_table_output_issues,
)

MODULE = "us-xx:policies/agency/manual/1"

SINGLE_AMOUNT_RULES = """format: rulespec/v1
module:
  summary: Food - $9 a day.
rules:
- name: daily_food_rate
  kind: parameter
  dtype: Money
  period: Year
  versions:
  - effective_from: '2026-03-01'
    formula: 9
- name: food_claim_allowed
  kind: derived
  entity: Person
  dtype: Judgment
  period: Year
  versions:
  - effective_from: '2026-03-01'
    formula: claim_is_for_food
"""

SINGLE_AMOUNT_TESTS = f"""- name: base
  period: 2026
  input:
    {MODULE}#input.claim_is_for_food: true
  output:
    {MODULE}#daily_food_rate: 9
    {MODULE}#food_claim_allowed: holds
- name: alternate_not_food
  period: 2027
  input:
    {MODULE}#input.claim_is_for_food: false
  output:
    {MODULE}#food_claim_allowed: not_holds
- name: effective_date_boundary
  period: 2026
  input:
    {MODULE}#input.claim_is_for_food: true
  output:
    {MODULE}#daily_food_rate: '1,000'
"""


def _cases(text):
    return yaml.safe_load(text)


def test_single_amount_slice_keeps_every_case_output_and_period():
    staged = _cases(
        E._normalize_single_amount_row_test_content(
            SINGLE_AMOUNT_TESTS,
            rulespec_content=SINGLE_AMOUNT_RULES,
            source_text="Food - $9 a day.",
        )
    )
    assert [case["name"] for case in staged] == [
        "base",
        "alternate_not_food",
        "effective_date_boundary",
    ]
    assert staged[0]["output"] == {
        f"{MODULE}#daily_food_rate": 9,
        f"{MODULE}#food_claim_allowed": "holds",
    }
    assert staged[1]["output"] == {f"{MODULE}#food_claim_allowed": "not_holds"}
    # The model's periods are kept; the annual period is not moved to the
    # effective date.
    assert [case["period"] for case in staged] == [2026, 2027, 2026]


def test_single_amount_slice_still_normalizes_values():
    staged = _cases(
        E._normalize_single_amount_row_test_content(
            SINGLE_AMOUNT_TESTS, rulespec_content=SINGLE_AMOUNT_RULES
        )
    )
    assert staged[2]["output"][f"{MODULE}#daily_food_rate"] == 1000


def test_single_amount_slice_is_byte_identical_when_nothing_was_dropped():
    tests = f"""- name: base
  period: 2026
  input:
    {MODULE}#input.claim_is_for_food: true
  output:
    {MODULE}#daily_food_rate: 9
"""
    assert E._normalize_single_amount_row_test_content(tests) == tests


def test_pre_effective_zero_month_case_is_kept():
    rules = """format: rulespec/v1
rules:
- name: utility_allowance
  kind: derived
  entity: Household
  dtype: Money
  period: Month
  versions:
  - effective_from: '2026-10-01'
    formula: 450
"""
    tests = f"""- name: current
  period: 2026-10
  input: {{}}
  output:
    {MODULE}#utility_allowance: 450
- name: pre_effective_month_zero
  period: 2026-09
  input: {{}}
  output:
    {MODULE}#utility_allowance: 0
"""
    staged = _cases(
        E._normalize_test_periods_to_effective_dates(tests, rulespec_content=rules)
    )
    assert [case["name"] for case in staged] == ["current", "pre_effective_month_zero"]
    assert staged[1]["output"] == {f"{MODULE}#utility_allowance": 0}


TABLE_RULES = """format: rulespec/v1
rules:
- name: premium_by_children
  kind: parameter
  dtype: Money
  indexed_by: child_count
  versions:
  - effective_from: '2026-01-01'
    values:
      1: 0
      2: 0
- name: premium_by_band
  kind: parameter
  dtype: Money
  indexed_by: income_band
  versions:
  - effective_from: '2026-01-01'
    values:
      0: 10
      1: 20
- name: income_band
  kind: derived
  entity: Person
  dtype: Integer
  versions:
  - effective_from: '2026-01-01'
    formula: 'if income > 100: 1 else: 0'
"""


def _bundle(rules: str, tests: str) -> str:
    return "=== FILE: 1.yaml ===\n" + rules + "=== FILE: 1.test.yaml ===\n" + tests


def test_staging_keeps_table_parameter_outputs(tmp_path):
    tests = f"""- name: one_child
  period: 2026-06
  input:
    {MODULE}#input.child_count: 1
  output:
    {MODULE}#premium_by_children: 0
"""
    target = tmp_path / "policies" / "agency" / "manual" / "1.yaml"
    assert E._materialize_eval_artifact(_bundle(TABLE_RULES, tests), target)
    staged = _cases(target.with_name("1.test.yaml").read_text())
    assert staged[0]["output"] == {f"{MODULE}#premium_by_children": 0}


def test_table_cell_check_accepts_one_cell_at_an_assigned_index():
    cases = [
        {
            "name": "one_child",
            "period": "2026-06",
            "input": {f"{MODULE}#input.child_count": 1},
            "output": {f"{MODULE}#premium_by_children": 0},
        }
    ]
    assert find_indexed_table_output_issues(TABLE_RULES, cases) == []


@pytest.mark.parametrize(
    "index_key",
    [
        f"{MODULE}#input.child_count",
        f"{MODULE}#child_count",
        "dummy.child_count",
        "child_count",
    ],
)
def test_table_cell_check_accepts_every_key_form_the_runner_reads(index_key):
    """The check reads the index with the runner's own lookup, so it cannot
    refuse a cell that the runner evaluates."""
    cases = [
        {
            "name": "one_child",
            "period": "2026-06",
            "input": {index_key: 1},
            "output": {f"{MODULE}#premium_by_children": 0},
        }
    ]
    assert (
        ValidatorPipeline._rulespec_test_input_value({index_key: 1}, "child_count") == 1
    )
    assert find_indexed_table_output_issues(TABLE_RULES, cases) == []


def test_table_cell_check_names_each_index_of_a_list():
    rules = TABLE_RULES.replace(
        "indexed_by: child_count", "indexed_by: [child_count, adult_count]"
    )
    cases = [
        {
            "name": "two_indexes",
            "period": "2026-06",
            "input": {f"{MODULE}#input.child_count": 1},
            "output": {f"{MODULE}#premium_by_children": 0},
        }
    ]
    (issue,) = find_indexed_table_output_issues(rules, cases)
    assert "`child_count`, `adult_count`" in str(issue)
    assert "[" not in str(issue)


def test_table_cell_check_accepts_a_one_item_index_list():
    rules = TABLE_RULES.replace("indexed_by: child_count", "indexed_by: [child_count]")
    cases = [
        {
            "name": "one_child",
            "period": "2026-06",
            "input": {f"{MODULE}#input.child_count": 1},
            "output": {f"{MODULE}#premium_by_children": 0},
        }
    ]
    assert find_indexed_table_output_issues(rules, cases) == []


def test_a_mapping_expected_value_is_a_typed_refusal(tmp_path):
    """Without the static check, the runner used to raise an untyped error."""
    pipeline = ValidatorPipeline(
        policy_repo_path=tmp_path,
        axiom_rules_path=tmp_path,
        local_corpus_release=None,
        enable_oracles=False,
    )
    issue = pipeline._compare_rulespec_output(
        case_name="snapshot",
        output_name="premium_by_children",
        expected_value={1: 0, 2: 0},
        actual_output={"kind": "scalar", "value": {"kind": "integer", "value": 0}},
    )
    assert getattr(issue, "check", None) == CHECK_TEST_OUTPUT_VALUE_NOT_SCALAR.id
    assert "(a dict)" in str(issue)


def _pipeline(tmp_path):
    return ValidatorPipeline(
        policy_repo_path=tmp_path,
        axiom_rules_path=tmp_path,
        local_corpus_release=None,
        enable_oracles=False,
    )


def test_an_expected_null_names_its_type(tmp_path):
    issue = _pipeline(tmp_path)._compare_rulespec_output(
        case_name="nothing",
        output_name="amount",
        expected_value=None,
        actual_output={"kind": "scalar", "value": {"kind": "integer", "value": 0}},
    )
    assert getattr(issue, "check", None) == CHECK_TEST_OUTPUT_VALUE_NOT_SCALAR.id
    assert "(a NoneType)" in str(issue)
    assert "mapping" not in str(issue).split("not one")[0]


def test_a_typed_row_mismatch_keeps_its_type(tmp_path):
    issue = _pipeline(tmp_path)._compare_rulespec_output(
        case_name="rows",
        output_name="amount",
        expected_value=[0, {"a": 1}],
        actual_output=[
            {"kind": "scalar", "value": {"kind": "integer", "value": 0}},
            {"kind": "scalar", "value": {"kind": "integer", "value": 1}},
        ],
    )
    assert str(issue).endswith("(row #2)")
    assert getattr(issue, "check", None) == CHECK_TEST_OUTPUT_VALUE_NOT_SCALAR.id


def test_table_cell_check_refuses_a_whole_table():
    cases = [
        {
            "name": "snapshot",
            "period": "2026-06",
            "input": {f"{MODULE}#input.child_count": 1},
            "output": {f"{MODULE}#premium_by_children": {1: 0, 2: 0}},
        }
    ]
    (issue,) = find_indexed_table_output_issues(TABLE_RULES, cases)
    assert issue.check == CHECK_TABLE_CELL_UNEVALUABLE.id
    assert "whole table" in str(issue)


def test_table_cell_check_refuses_a_missing_index_input():
    cases = [
        {
            "name": "no_index",
            "period": "2026-06",
            "input": {f"{MODULE}#input.other_fact": 1},
            "output": {f"{MODULE}#premium_by_children": 0},
        }
    ]
    (issue,) = find_indexed_table_output_issues(TABLE_RULES, cases)
    assert "child_count" in str(issue)


def test_table_cell_check_refuses_a_derived_index():
    cases = [
        {
            "name": "derived_index",
            "period": "2026-06",
            "input": {f"{MODULE}#input.income": 200},
            "output": {f"{MODULE}#premium_by_band": 20},
        }
    ]
    (issue,) = find_indexed_table_output_issues(TABLE_RULES, cases)
    assert "income_band" in str(issue)
    assert "derived rule that reads the table" in str(issue)


def test_table_cell_check_ignores_other_outputs():
    cases = [
        {
            "name": "derived",
            "period": "2026-06",
            "input": {f"{MODULE}#input.income": 200},
            "output": {f"{MODULE}#income_band": 1},
        }
    ]
    assert find_indexed_table_output_issues(TABLE_RULES, cases) == []


def test_static_companion_checks_run_the_table_cell_check(tmp_path):
    pipeline = ValidatorPipeline(
        policy_repo_path=tmp_path,
        axiom_rules_path=tmp_path,
        local_corpus_release=None,
        enable_oracles=False,
    )
    cases = [
        {
            "name": "snapshot",
            "period": "2026-06",
            "input": {f"{MODULE}#input.child_count": 1},
            "output": {f"{MODULE}#premium_by_children": {1: 0}},
        }
    ]
    issues = pipeline._companion_test_payload_issues(
        TABLE_RULES,
        cases,
        rules_file=tmp_path / "1.yaml",
        strict_layout_checks=False,
        compiled_payload={},
    )
    assert any(
        getattr(issue, "check", None) == CHECK_TABLE_CELL_UNEVALUABLE.id
        for issue in issues
    )


def test_new_checks_are_registered_with_a_stage():
    root = Path(E.__file__).resolve().parents[1] / "data"
    registry = json.loads((root / "check_registry.json").read_text())
    stages = json.loads((root / "encodebench_check_stages.json").read_text())
    for check in (CHECK_TABLE_CELL_UNEVALUABLE, CHECK_TEST_OUTPUT_VALUE_NOT_SCALAR):
        assert check.id in {c["id"] for c in registry["checks"]}
        assert stages["checks"][check.id] == "tests"


FORMULAS = {
    "multi_line_if": (
        "if income_is_annualized:\n"
        "  net_income / annualization_months\n"
        "else:\n"
        "  net_income / months_covered"
    ),
    "else_if": ("if a:\n  1\nelse: if b:\n  2\nelse:\n  3"),
    "elif": "if a: 1\nelif b: 2\nelse: 3",
    "let_binding": "base = income - 100\nmax(0, base)",
    "python_ternary": "1 if eligible else 0",
    "then_form": "if eligible then: 1 else: 0",
}


def test_staging_keeps_the_model_formulas_as_written(tmp_path):
    rules = {
        "format": "rulespec/v1",
        "rules": [
            {
                "name": name,
                "kind": "derived",
                "entity": "Person",
                "dtype": "Decimal",
                "versions": [{"effective_from": "2026-01-01", "formula": formula}],
            }
            for name, formula in FORMULAS.items()
        ],
    }
    content = yaml.safe_dump(rules, sort_keys=False)
    target = tmp_path / "policies" / "agency" / "manual" / "1.yaml"
    staged = E._normalize_main_eval_content(
        content, target_path=target, single_amount_table_slice=False
    )
    staged_formulas = {
        rule["name"]: rule["versions"][0]["formula"]
        for rule in yaml.safe_load(staged)["rules"]
    }
    assert staged_formulas == FORMULAS
