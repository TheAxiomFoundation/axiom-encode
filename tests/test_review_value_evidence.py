"""Checkable evidence behind a refusal of the generalist reviewer.

The decision rule is tested against a stand-in for the executor that computes
the module in Python; ``test_review_value_evidence_real_engine.py`` runs the
same claims through the engine. All source texts and modules are synthetic.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import review_value_evidence as evidence
from axiom_encode.constants import REVIEWER_CLI_MODEL
from axiom_encode.harness.evals import evaluate_artifact
from axiom_encode.harness.validator_pipeline import (
    ValidationResult,
    ValidatorPipeline,
    _read_reviewer_verdict,
)
from axiom_encode.run_log_export import _gate_events_from_metrics
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _generated_rulespec_file_path,
    _write_test_corpus_provision,
)

SOURCE = (
    "A blind person deducts $50 from earned income.\n"
    "No other person takes   this deduction."
)
QUOTE = "A blind person deducts $50 from earned income."
TARGET = "us:policies/example/deduction"
MODULE = """format: rulespec/v1
inputs:
- name: blind
- name: earned_income
- name: elderly
rules:
- name: blind_deduction_amount
  kind: parameter
- name: blind_deduction
  kind: derived
- name: countable_income
  kind: derived
- name: may_deduct
  kind: derived
"""
JAN = "2026-01-01"


def _item(name, expr, *, period="Month", semantics="scalar", dtype="decimal", **extra):
    version = {"effective_from": JAN, "semantics": semantics, "expr": expr, **extra}
    return {
        "id": f"{TARGET}#{name}",
        "name": name,
        "entity": "Person",
        "dtype": dtype,
        "period": period,
        "semantics": semantics,
        "expr": expr,
        "versions": [version],
    }


def _input(name):
    return {"kind": "input", "name": name}


def _is(name):
    literal = {"kind": "literal", "value": {"kind": "bool", "value": True}}
    return {
        "kind": "comparison",
        "op": "eq",
        "left": _input(name),
        "right": literal,
    }


ZERO = {"kind": "literal", "value": {"kind": "integer", "value": 0}}


def _payload():
    lookup = {
        "kind": "parameter_lookup",
        "parameter": "blind_deduction_amount",
        "index": ZERO,
    }
    return {
        "artifact_format_version": 2,
        "engine_version": "0",
        "metadata": {},
        "program": {
            "relations": [],
            "parameters": [
                {
                    "id": f"{TARGET}#blind_deduction_amount",
                    "name": "blind_deduction_amount",
                    "versions": [
                        {
                            "effective_from": JAN,
                            "values": {"0": {"kind": "integer", "value": 50}},
                        }
                    ],
                }
            ],
            "derived": [
                _item(
                    "blind_deduction",
                    {
                        "kind": "if",
                        "condition": _is("blind"),
                        "then_expr": {
                            "kind": "min",
                            "items": [_input("earned_income"), lookup],
                        },
                        "else_expr": ZERO,
                    },
                ),
                _item(
                    "countable_income",
                    {
                        "kind": "sub",
                        "left": _input("earned_income"),
                        "right": {"kind": "derived", "name": "blind_deduction"},
                    },
                ),
                _item(
                    "may_deduct", _is("blind"), semantics="judgment", dtype="judgment"
                ),
            ],
        },
    }


def _module_value(output, facts):
    """What the module of ``_payload`` gives."""
    blind = facts["blind"] is True
    if output == "may_deduct":
        return {"kind": "judgment", "outcome": "holds" if blind else "not_holds"}
    deduction = min(facts["earned_income"], 50) if blind else 0
    value = (
        deduction
        if output == "blind_deduction"
        else (facts["earned_income"] - deduction)
    )
    return {"kind": "scalar", "value": {"kind": "decimal", "value": str(value)}}


class _Pipeline(ValidatorPipeline):
    """The real comparison and period code over a stand-in executor."""

    def __init__(self, compute=_module_value, issues=()):
        self.compute = compute
        self.case_issues = list(issues)
        self.cases = []
        self.policyengine_rule_hint = "some_hint"
        self.require_complete_source_unit = False
        self.policy_repo_path = Path("/nonexistent")

    def _run_rulespec_test_cases(self, *, cases, **_paths):
        (case,) = cases
        self.cases.append(copy.deepcopy(case))
        assert self.policyengine_rule_hint is None
        ((output, expected),) = case["output"].items()
        facts = {name.split("#input.")[1]: v for name, v in case["input"].items()}
        mismatch = self._compare_rulespec_output(
            case_name=case["name"],
            output_name=output,
            expected_value=expected,
            actual_output=self.compute(output.split("#")[1], facts),
            period=case["period"],
        )
        return [*self.case_issues, *([mismatch] if mismatch else [])]


def _claim(**changes):
    claim = {
        "issue": 1,
        "kind": "value",
        "other_claims": False,
        "source_quote": QUOTE,
        "rule": "countable_income",
        "output": "countable_income",
        "period": "2026-02",
        "inputs": {"earned_income": 400},
        "condition_input": "blind",
        # The reviewer misread the module: it says blindness has no effect.
        "cases": _cases((True, 400, 350), (False, 400, 400)),
    }
    claim.update(changes)
    return claim


def _cases(*rows):
    return [
        {"condition_value": value, "module_gives": gives, "source_requires": requires}
        for value, gives, requires in rows
    ]


def _verify(claim, *, issue=None, pipeline=None, payload=None):
    return evidence.verify_claim(
        claim,
        issue=issue or f"`{claim.get('rule')}` ignores that the person is blind.",
        pipeline=pipeline or _Pipeline(),
        rules_file=Path("module.yaml"),
        rulespec_content=MODULE,
        compiled_path=Path("compiled.json"),
        compiled_payload=payload or _payload(),
        source_text=SOURCE,
    )


def _reason(claim, **kwargs):
    record = _verify(claim, **kwargs)
    assert record["result"] == evidence.UNVERIFIABLE
    return record["reason"]


# The decision rule.


def test_a_misread_module_is_refuted():
    pipeline = _Pipeline()
    record = _verify(_claim(), pipeline=pipeline)
    assert record["result"] == evidence.REFUTED
    assert record["actual"] == ["350", "400"]
    assert "reason" not in record
    first, second = pipeline.cases
    condition = f"{TARGET}#input.blind"
    assert first["input"].pop(condition) is True
    assert second["input"].pop(condition) is False
    assert first["input"] == second["input"] == {f"{TARGET}#input.earned_income": 400}
    assert first["period"] == second["period"]


def test_a_real_defect_is_confirmed_when_the_module_ignores_the_condition():
    def ignores(output, facts):
        return _module_value(output, {**facts, "blind": False})

    record = _verify(_claim(), pipeline=_Pipeline(ignores))
    assert record["result"] == evidence.CONFIRMED


def test_a_real_defect_is_confirmed_when_the_module_reacts_to_a_wrong_fact():
    """The source requires one value in both cases and the module gives two."""

    record = _verify(_claim(cases=_cases((True, 350, 400), (False, 400, 400))))
    assert record["result"] == evidence.CONFIRMED


def test_a_confirmed_claim_may_make_another_claim():
    claim = _claim(other_claims=True, cases=_cases((True, 350, 400), (False, 400, 400)))
    assert _verify(claim)["result"] == evidence.CONFIRMED


def test_agreement_on_one_required_value_is_not_a_refutation():
    """The weak pair: the module gives the required value in both cases, but
    the source requires one value, so the pair does not show that the module
    reads the condition."""

    weak = _cases((True, 300, 350), (False, 350, 350))

    def constant(_output, _facts):
        return {"kind": "scalar", "value": {"kind": "decimal", "value": "350"}}

    assert (
        _reason(_claim(cases=weak), pipeline=_Pipeline(constant))
        == "pair_does_not_discriminate"
    )


def test_an_issue_with_another_claim_is_not_refuted():
    assert _reason(_claim(other_claims=True)) == "issue_makes_another_claim"


@pytest.mark.parametrize(
    "cases",
    [
        _cases((True, 400, 300), (False, 400, 400)),
        _cases((True, 400, 350), (False, 400, 390)),
        # The claimed module value holds in one case and the required value
        # in the other: neither reading of the module is right.
        _cases((True, 350, 300), (False, 390, 400)),
    ],
)
def test_a_value_that_neither_side_named_is_unverifiable(cases):
    assert _reason(_claim(cases=cases)) == "module_gives_another_value"


def test_a_claim_without_a_difference_is_unverifiable():
    same = _cases((True, 350, 350.0), (False, 400, 400))
    assert _reason(_claim(cases=same)) == "claim_names_no_difference"


def test_a_judgment_claim_is_refuted_and_confirmed():
    misread = _cases((True, "not_holds", "holds"), (False, "not_holds", "not_holds"))
    claim = _claim(rule="may_deduct", output="may_deduct", inputs={}, cases=misread)
    assert _verify(claim)["result"] == evidence.REFUTED
    defect = _cases((True, "holds", "not_holds"), (False, "not_holds", "not_holds"))
    assert _verify({**claim, "cases": defect})["result"] == evidence.CONFIRMED


@pytest.mark.parametrize("value", [True, "undetermined", "Holds", 1])
def test_a_judgment_value_outside_the_two_outcomes_is_unverifiable(value):
    claim = _claim(
        rule="may_deduct",
        output="may_deduct",
        inputs={},
        cases=_cases((True, value, "holds"), (False, "not_holds", "not_holds")),
    )
    assert _reason(claim) == "value_not_of_output_type"


@pytest.mark.parametrize("value", [True, "400"])
def test_a_claimed_value_must_have_the_type_of_the_output(value):
    """``true`` differs from every number by its type, which proves nothing."""

    cases = _cases((True, value, 350), (False, 400, 400))
    assert _reason(_claim(cases=cases)) == "value_not_of_output_type"


@pytest.mark.parametrize("rule", ["blind_deduction", "blind_deduction_amount"])
def test_a_rule_seen_through_another_output_is_never_refuted(rule):
    """A later step can hide a wrong value of the rule, or never read it. The
    same claim can still be confirmed: that is about the output alone."""

    assert _reason(_claim(rule=rule)) == "rule_is_not_the_output"
    defect = _cases((True, 350, 400), (False, 400, 400))
    assert _verify(_claim(rule=rule, cases=defect))["result"] == evidence.CONFIRMED


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        ("countable_income ignores blindness.", None),
        ("`countable_income` ignores blindness.", None),
        ("The income formula ignores blindness.", "issue_does_not_name_the_rule"),
        ("uncountable_income is wrong.", "issue_does_not_name_the_rule"),
        ("countable_income_total is wrong.", "issue_does_not_name_the_rule"),
        # The restatement names the output; the issue is about an earlier rule.
        ("`blind_deduction` has no cap.", "issue_does_not_name_the_rule"),
        (
            "`blind_deduction` has no cap, so countable_income is wrong.",
            "issue_names_another_rule",
        ),
        (
            "countable_income uses blind_deduction_amount for everyone.",
            "issue_names_another_rule",
        ),
        ("countable_income and `may_deduct` differ.", "issue_names_another_rule"),
        # The same rule in words of prose.
        ("Blind deduction has no cap in countable_income.", "issue_names_another_rule"),
        ("countable_income: no cap on blind-deductions.", "issue_names_another_rule"),
        # The pair varies ``blind``, but the issue is about another input.
        ("countable_income ignores `earned_income`.", "issue_names_another_input"),
        ("countable_income is wrong on Earned Income.", "issue_names_another_input"),
        # ``MODULE`` declares ``elderly``, and no rule reads it.
        ("countable_income ignores `elderly`.", "issue_names_another_input"),
        # Nothing in the module has these: the issue may say that it misses them.
        ("countable_income ignores `disabled`.", "issue_names_something_else"),
        ("countable_income ignores is_disabled.", "issue_names_something_else"),
    ],
)
def test_the_issue_itself_must_name_the_refuted_rule_and_no_other(issue, reason):
    record = _verify(_claim(), issue=issue)
    assert record.get("reason") == reason
    assert (record["result"] == evidence.REFUTED) is (reason is None)
    defect = _claim(cases=_cases((True, 350, 400), (False, 400, 400)))
    assert _verify(defect, issue=issue)["result"] == evidence.CONFIRMED


@pytest.mark.parametrize(
    ("issue", "rule", "fits"),
    [
        ("`result` has no cap.", "result", True),
        ("The result has no cap.", "result", False),
        ("tax_due has no cap.", "tax_due", True),
        ("tax_due is wrong as a result.", "tax_due", False),
        ("tax_due gives wrong Results.", "tax_due", False),
        ("tax_due ignores the elderly.", "tax_due", False),
        ("tax_due ignores disabilities.", "tax_due", False),
        ("tax_due ignores each household member.", "tax_due", False),
        ("tax_due ignores the boxes.", "tax_due", False),
        ("tax_due ignores independents and boxed goods.", "tax_due", True),
        ("tax_due ignores net losses.", "tax_due", False),
        ("tax_due ignores a net loss.", "tax_due", False),
        ("tax_due ignores filing statuses.", "tax_due", False),
        ("tax_due ignores work days.", "tax_due", False),
        ("tax_due ignores the household's members.", "tax_due", False),
        ("tax_due ignores the household\u2019s members.", "tax_due", False),
        ("tax_due ignores old-age.", "tax_due", False),
        ("tax_due ignores the HOUSEHOLD'S MEMBERS.", "tax_due", False),
        ("tax_due ignores the resident's interest.", "tax_due", False),
        ("tax_due ignores the state tax.", "tax_due", False),
        ("The tax_due cap is missing.", "tax_due", False),
        ("tax_due ignores tax_due_cap.", "tax_due", False),
        ("tax_due ignores any due_cap.", "tax_due", False),
    ],
)
def test_a_name_that_is_a_word_of_prose_never_helps_a_refutation(issue, rule, fits):
    def check():
        evidence._check_issue_fits_claim(
            issue,
            rule,
            "blind",
            rules=["result", "tax_due", "tax_due_cap"],
            inputs=[
                "blind",
                "elderly",
                "disability",
                "household_members",
                "box",
                "dependents",
                "net_loss",
                "filing_status",
                "work_day",
                "old-age",
                "resident_s_interest",
                "state_taxes",
                "due",
            ],
        )

    if fits:
        check()
    else:
        with pytest.raises(evidence._Unverifiable):
            check()


def test_a_date_output_is_not_judged():
    def dated(_output, _facts):
        return {"kind": "scalar", "value": {"kind": "date", "value": "2026-02-01"}}

    cases = _cases((True, "2026-02-02", "2026-02-01"), (False, "x", "y"))
    assert (
        _reason(_claim(cases=cases), pipeline=_Pipeline(dated))
        == "output_type_not_supported"
    )


# What the claim must assign and name.


def test_an_input_left_to_a_default_is_unverifiable():
    record = _verify(_claim(inputs={}))
    assert record["reason"] == "input_not_assigned"
    assert record["detail"] == "earned_income"


def test_an_input_of_the_branch_not_taken_must_be_assigned():
    payload = _payload()
    expr = {
        "kind": "if",
        "condition": _is("blind"),
        "then_expr": ZERO,
        "else_expr": _input("other_deduction"),
    }
    payload["program"]["derived"][0]["versions"][0]["expr"] = expr
    record = _verify(_claim(), payload=payload)
    assert (record["reason"], record["detail"]) == (
        "input_not_assigned",
        "other_deduction",
    )


def test_an_input_only_another_output_reads_is_left_out_and_named():
    pipeline = _Pipeline()
    claim = _claim(
        rule="may_deduct",
        output="may_deduct",
        inputs={"earned_income": 400},
        cases=_cases((True, "not_holds", "holds"), (False, "not_holds", "not_holds")),
    )
    record = _verify(claim, pipeline=pipeline)
    assert record["result"] == evidence.REFUTED
    assert record["inputs_left_out"] == ["earned_income"]
    assert all("earned_income" not in str(case) for case in pipeline.cases)
    assert "inputs_left_out" not in _verify(_claim())


def test_an_input_may_be_named_by_its_full_id():
    claim = _claim(
        inputs={f"{TARGET}#input.earned_income": 400},
        condition_input=f"{TARGET}#input.blind",
    )
    assert _verify(claim)["result"] == evidence.REFUTED


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"condition_input": None}, "no_input_for_condition"),
        ({"condition_input": "sighted"}, "unknown_input"),
        (
            {
                "output": "may_deduct",
                "rule": "may_deduct",
                "inputs": {"blind": True},
                "condition_input": "earned_income",
            },
            "condition_not_read_by_output",
        ),
        ({"inputs": {"earned_income": 400, "works_nights": True}}, "unknown_input"),
        (
            {"inputs": {"us:policies/other/x#input.earned_income": 400}},
            "unknown_input",
        ),
        ({"cases": _cases((True, 1, 2), (True, 3, 4))}, "cases_do_not_differ"),
        ({"cases": _cases((1, 1, 2), (1.0, 3, 4))}, "cases_do_not_differ"),
        # The companion runner reads the text "1" as the number 1.
        ({"cases": _cases((1, 1, 2), ("1", 3, 4))}, "cases_do_not_differ"),
        (
            {"inputs": {"earned_income": 1, f"{TARGET}#input.earned_income": 2}},
            "input_assigned_twice",
        ),
        ({"inputs": {"earned_income": 1, "blind": True}}, "input_assigned_twice"),
        ({"source_quote": "A blind person deducts $60"}, "quote_not_in_source"),
        ({"source_quote": "A blind person"}, "quote_too_short"),
        ({"condition_input": "us:policies/other/x#input.blind"}, "unknown_input"),
        ({"rule": "missing_rule"}, "rule_not_in_module"),
        ({"rule": "may_deduct"}, "output_does_not_read_rule"),
        ({"output": "missing_rule"}, "output_not_in_module"),
        ({"output": "blind_deduction_amount"}, "output_not_in_module"),
        ({"period": "2026"}, "period_invalid"),
        ({"period": "2026-13-01"}, "period_invalid"),
        ({"period": "2026-02-01"}, "period_kind_differs"),
        ({"period": "2025-12"}, "no_version_in_period"),
    ],
)
def test_a_claim_that_does_not_fit_the_module_is_unverifiable(changes, reason):
    assert _reason(_claim(**changes)) == reason


def test_the_quote_is_found_across_line_breaks_and_its_offset_is_recorded():
    claim = _claim(source_quote="earned income. No other person takes this")
    record = _verify(claim)
    assert record["result"] == evidence.REFUTED
    assert " ".join(SOURCE.split())[record["source_quote_offset"] :].startswith(
        "earned income. No other"
    )


@pytest.mark.parametrize(
    ("period", "declared", "fits"),
    [
        ("2026-02", "Month", True),
        ("2026-12", "Month", True),
        ("2026-02-03", "Day", True),
        ("2026-02", "Day", False),
        ("2026-02", "Year", False),
        ("2026-02", "Week", False),
        ("2026-02", None, False),
        (("tax_year", "2026-01-01", "2026-12-31"), "Year", True),
        (("tax_year", "2026-01-01", "2026-11-30"), "Year", False),
        (("tax_year", "2025-10-01", "2026-09-30"), "Year", True),
        (("custom", "2026-02-01", "2026-02-28"), "Month", False),
    ],
)
def test_the_period_must_have_the_declared_length(period, declared, fits):
    payload = _payload()
    for item in payload["program"]["derived"]:
        item["period"] = declared
        item["versions"][0]["effective_from"] = "2020-01-01"
    payload["program"]["parameters"][0]["versions"][0]["effective_from"] = "2020-01-01"
    if isinstance(period, tuple):
        kind, start, end = period
        period = {"period_kind": kind, "start": start, "end": end, "name": "p"}
    if not isinstance(declared, str):
        # An undeclared period is outside the strict-read subset only if the
        # key is missing; here it is present and null.
        assert not fits
    record = _verify(_claim(period=period), payload=payload)
    assert (record["result"] == evidence.REFUTED) is fits
    if not fits:
        assert record["reason"] == "period_kind_differs"


@pytest.mark.parametrize("collection", ["derived", "parameters"])
def test_a_version_that_changes_inside_the_period_is_unverifiable(collection):
    payload = _payload()
    versions = payload["program"][collection][0]["versions"]
    versions.append({**versions[0], "effective_from": "2026-02-02"})
    assert _reason(_claim(), payload=payload) == "version_changes_in_period"
    versions[-1]["effective_from"] = "2026-02-28"
    assert _reason(_claim(), payload=payload) == "version_changes_in_period"
    versions[-1]["effective_from"] = "2026-03-01"
    assert _verify(_claim(), payload=payload)["result"] == evidence.REFUTED


def test_two_versions_of_one_start_day_are_unverifiable():
    payload = _payload()
    versions = payload["program"]["derived"][0]["versions"]
    versions.append(dict(versions[0]))
    assert _reason(_claim(), payload=payload) == "no_version_in_period"


@pytest.mark.parametrize("collection", ["derived", "parameters"])
def test_a_version_that_ends_inside_the_period_is_unverifiable(collection):
    payload = _payload()
    payload["program"][collection][0]["versions"][0]["effective_to"] = "2026-02-27"
    assert _reason(_claim(), payload=payload) == "no_version_in_period"
    payload["program"][collection][0]["versions"][0]["effective_to"] = "2026-02-28"
    assert _verify(_claim(), payload=payload)["result"] == evidence.REFUTED


def test_the_inputs_are_those_of_the_version_that_is_live():
    """An older version read another input; the claim need not assign it."""

    payload = _payload()
    versions = payload["program"]["derived"][0]["versions"]
    versions.insert(
        0, {**versions[0], "effective_from": "2025-01-01", "expr": _input("old_fact")}
    )
    assert _verify(_claim(), payload=payload)["result"] == evidence.REFUTED
    assert _reason(_claim(period="2025-06"), payload=payload) == "no_version_in_period"


def test_an_output_that_reads_a_relation_is_unverifiable():
    payload = _payload()
    payload["program"]["relations"] = [
        {"name": "member", "arity": 2, "slot_entities": ["Household", "Person"]}
    ]
    count = {
        "kind": "count_related",
        "relation": "member",
        "current_slot": 0,
        "related_slot": 1,
        "where": None,
    }
    payload["program"]["derived"][0]["versions"][0]["expr"] = count
    assert _reason(_claim(), payload=payload) == "output_reads_a_relation"


def test_a_program_with_a_default_is_unverifiable():
    payload = _payload()
    payload["program"]["derived"][2]["expr"] = {
        "kind": "input_or_else",
        "name": "blind",
        "default": False,
    }
    assert _reason(_claim(), payload=payload) == "program_not_strict_read"


def test_two_rules_of_one_name_are_unverifiable():
    payload = _payload()
    twin = copy.deepcopy(payload["program"]["derived"][0])
    twin["id"] = "us:policies/other/module#blind_deduction"
    payload["program"]["derived"].append(twin)
    assert _reason(_claim(), payload=payload) == "ambiguous_name"


def test_an_issue_that_names_an_input_of_another_module_is_not_refuted():
    payload = _payload()
    other = _item("base_income", _input("sighted"))
    other["id"] = "us:policies/other/module#base_income"
    payload["program"]["derived"].append(other)
    issue = "countable_income ignores a sighted person."
    assert (
        _reason(_claim(), issue=issue, payload=payload) == "issue_names_another_input"
    )


def test_an_issue_that_names_a_rule_the_compiler_left_out_is_not_refuted():
    payload = _payload()
    payload["program"]["derived"].pop()
    issue = "countable_income ignores the may-deduct test."
    assert _reason(_claim(), issue=issue, payload=payload) == "issue_names_another_rule"


def test_an_issue_that_names_an_imported_parameter_is_not_refuted():
    payload = _payload()
    limit = copy.deepcopy(payload["program"]["parameters"][0])
    limit.update(id="us:policies/other/module#asset_limit", name="asset_limit")
    payload["program"]["parameters"].append(limit)
    issue = "countable_income ignores the asset limits."
    assert _reason(_claim(), issue=issue, payload=payload) == "issue_names_another_rule"


@pytest.mark.parametrize("read", [True, False])
def test_an_issue_that_names_an_imported_rule_is_not_refuted(read):
    """``MODULE`` does not declare the rule. The issue may say that the output
    uses it wrongly, or that the output should read it."""

    payload = _payload()
    base = _item("base_income", _input("earned_income"))
    base["id"] = "us:policies/other/module#base_income"
    derived = payload["program"]["derived"]
    derived.append(base)
    if read:
        formula = {"kind": "derived", "name": "base_income"}
        derived[1]["versions"][0]["expr"]["left"] = formula
    issue = "countable_income drops the base income."
    assert _reason(_claim(), issue=issue, payload=payload) == "issue_names_another_rule"
    assert _verify(_claim(), payload=payload)["result"] == evidence.REFUTED


def test_an_output_of_an_imported_module_is_unverifiable():
    """The review is about this module; its import is compiled beside it."""

    payload = _payload()
    imported = _item("imported_income", _input("earned_income"))
    imported["id"] = "us:policies/other/module#imported_income"
    payload["program"]["derived"].append(imported)
    claim = _claim(output="imported_income")
    assert _reason(claim, payload=payload) == "output_not_in_module"


def test_a_case_the_executor_reports_on_is_unverifiable():
    """A finding beside the right values still ends the claim."""

    pipeline = _Pipeline(issues=["Test case `claim_1` execution failed: boom"])
    record = _verify(_claim(), pipeline=pipeline)
    assert record["reason"] == "case_did_not_run"
    assert "boom" in record["detail"]


def test_an_error_of_the_verifier_is_unverifiable():
    def broken(_output, _facts):
        raise RuntimeError("no engine")

    assert _reason(_claim(), pipeline=_Pipeline(broken)) == "verifier_error"


def test_the_callers_pipeline_is_unchanged():
    pipeline = _Pipeline()
    _verify(_claim(), pipeline=pipeline)
    assert pipeline.policyengine_rule_hint == "some_hint"
    assert "_compare_rulespec_output" not in vars(pipeline)


# The shape of a claim.


@pytest.mark.parametrize(
    "changes",
    [
        {"extra": 1},
        {"kind": "Value"},
        {"other_claims": 0},
        {"source_quote": ""},
        {"rule": None},
        {"period": 2026},
        {"inputs": []},
        {"inputs": {"earned_income": [400]}},
        {"inputs": {"earned_income": None}},
        {"condition_input": 1},
        {"cases": _cases((True, 400, 350))},
        {"cases": _cases((True, 400, 350), (False, 400, 400), (False, 400, 400))},
        {"cases": _cases((True, [400], 350), (False, 400, 400))},
        {"cases": [{"condition_value": True}, {"condition_value": False}]},
    ],
)
def test_a_malformed_claim_is_unverifiable(changes):
    assert _reason(_claim(**changes)) == "malformed_claim"


@pytest.mark.parametrize("field", sorted(evidence._CLAIM_KEYS - {"issue", "kind"}))
def test_every_field_of_a_value_claim_is_required(field):
    claim = _claim()
    del claim[field]
    assert _reason(claim) == "malformed_claim"


def test_an_issue_that_is_not_about_a_value_is_unverifiable():
    assert _reason({"issue": 1, "kind": "other"}) == "not_a_value_claim"
    assert _reason({"issue": 1, "kind": "other", "x": 1}) == "malformed_claim"


def test_read_claims_reads_one_object_with_one_claim_per_issue():
    other = {"issue": 2, "kind": "other"}
    text = json.dumps({"claims": [_claim(), other]})
    assert evidence.read_claims(text, 2) == {1: _claim(), 2: other}
    assert evidence.read_claims(f"```json\n{text}\n```", 2)[2] == other
    for broken in (
        f"Here it is: {text}",
        json.dumps([_claim()]),
        json.dumps({"claims": [], "passed": True}),
        json.dumps({"claims": {}}),
        json.dumps({"claims": ["x"]}),
        json.dumps({"claims": [{"issue": 3, "kind": "other"}]}),
        json.dumps({"claims": [{"issue": 0, "kind": "other"}]}),
        json.dumps({"claims": [{"issue": True, "kind": "other"}]}),
        json.dumps({"claims": [{"kind": "other"}]}),
        json.dumps({"claims": [other, other]}),
        '{"claims": [{"issue": 1, "issue": 2, "kind": "other"}]}',
        '{"claims": [{"issue": 1, "kind": "other", "x": NaN}]}',
        "",
    ):
        with pytest.raises(ValueError):
            evidence.read_claims(broken, 2)


def test_the_blocking_issues_are_the_reviewers_own():
    issues = [
        "Wrong amount.",
        "[non-blocking] A name is long.",
        "[review call 2 of 3] A branch is missing.",
        "[review call 2 of 3] [non-blocking] Minor.",
        "reviewer_score_below_pass_threshold: score 6.0/10 is below 7.0",
    ]
    assert evidence.blocking_issue_texts(issues) == [
        "Wrong amount.",
        "A branch is missing.",
    ]


# The collector: a second call that leaves the verdict alone.


@pytest.fixture
def module_file(tmp_path):
    path = tmp_path / "module.yaml"
    path.write_text(MODULE)
    path.with_name("module.test.yaml").write_text("- name: companion_case\n")
    return path


class _CollectPipeline(_Pipeline):
    def _compile_rulespec_to_artifact(self, _rules_file, _output_path):
        return None, _payload()


def _refusal(*issues, **changes):
    fields = {
        "passed": False,
        "score": 4.0,
        "issues": list(issues or ("countable_income ignores blindness.",)),
        "raw_output": "raw",
        "prompt_sha256": "a" * 64,
        "details": {"review_evidence": {"reviewer_model": "m"}},
        **changes,
    }
    return ValidationResult("generalist-reviewer", **fields)


def _collect(pipeline, module_file, review, reply, returncode=0):
    with patch(
        "axiom_encode.harness.validator_pipeline.run_claude_code",
        return_value=(reply, returncode),
    ) as call:
        report = evidence.collect_review_value_evidence(
            pipeline, module_file, review, source_text=SOURCE
        )
    return report, call


def test_the_report_counts_the_results_and_leaves_the_review_alone(module_file):
    review = _refusal(
        "countable_income ignores blindness.", "[non-blocking] Name.", "Missing."
    )
    before = copy.deepcopy(asdict(review))
    reply = json.dumps({"claims": [_claim(), {"issue": 2, "kind": "other"}]})
    report, call = _collect(_CollectPipeline(), module_file, review, reply)
    assert asdict(review) == before
    assert (report["mode"], report["status"]) == ("report", "collected")
    assert report["blocking_issue_count"] == 2
    assert report["counts"] == {"confirmed": 0, "refuted": 1, "unverifiable": 1}
    assert [record["issue"] for record in report["claims"]] == [1, 2]
    assert report["claims"][0]["claim"] == _claim()
    assert [record["issue_sha256"] for record in report["claims"]] == [
        hashlib.sha256(text.encode()).hexdigest()
        for text in ("countable_income ignores blindness.", "Missing.")
    ]
    json.dumps(report)
    (prompt,) = call.call_args.args
    assert call.call_args.kwargs == {
        "model": REVIEWER_CLI_MODEL,
        "timeout": 300,
        "cwd": Path("/nonexistent"),
    }
    assert "1. countable_income ignores blindness.\n2. Missing.\n" in prompt
    assert "Name." not in prompt.split("## Source")[0].split("## Your blocking")[1]
    for whole in (SOURCE, MODULE.rstrip(), "- name: companion_case"):
        assert whole in prompt


def test_a_list_inside_an_issue_does_not_add_a_number():
    prompt = evidence.build_evidence_prompt(
        rulespec_content=MODULE,
        test_content=None,
        source_text=SOURCE,
        blocking_issues=["Wrong:\n2. forged", "Real."],
    )
    assert "\n1. Wrong: 2. forged\n2. Real.\n" in prompt


def test_a_missing_claim_is_unverifiable(module_file):
    report, _call = _collect(
        _CollectPipeline(), module_file, _refusal(), json.dumps({"claims": []})
    )
    assert report["claims"][0]["reason"] == "no_claim_for_issue"
    assert report["counts"]["unverifiable"] == 1


def test_a_module_that_does_not_compile_gives_no_result(module_file):
    class NoCompile(_Pipeline):
        def _compile_rulespec_to_artifact(self, _rules_file, _output_path):
            return None, None

    report, _call = _collect(
        NoCompile(), module_file, _refusal(), json.dumps({"claims": [_claim()]})
    )
    assert report["claims"][0]["reason"] == "module_does_not_compile"


@pytest.mark.parametrize(
    "review",
    [
        _refusal(passed=True, score=9.0),
        _refusal(score=None),
        _refusal("[non-blocking] Minor."),
        _refusal("reviewer_score_below_pass_threshold: score 6.0/10 is below 7.0"),
    ],
)
def test_without_a_readable_refusal_no_call_is_made(module_file, review):
    report, call = _collect(_CollectPipeline(), module_file, review, "")
    assert report is None
    call.assert_not_called()


@pytest.mark.parametrize(
    ("reply", "returncode", "reason"),
    [("no", 0, "reply_not_readable"), ("x", 1, "reviewer_call_failed")],
)
def test_a_failed_evidence_call_is_only_a_record(
    module_file, reply, returncode, reason
):
    report, _call = _collect(
        _CollectPipeline(), module_file, _refusal(), reply, returncode
    )
    assert (report["status"], report["reason"]) == ("not_collected", reason)
    assert len(report["prompt_sha256"]) == 64


def test_an_exception_of_the_call_is_only_a_record(module_file):
    with patch(
        "axiom_encode.harness.validator_pipeline.run_claude_code",
        side_effect=OSError("gone"),
    ):
        report = evidence.collect_review_value_evidence(
            _CollectPipeline(), module_file, _refusal(), source_text=SOURCE
        )
    assert (report["status"], report["reason"]) == ("not_collected", "collector_error")


def test_an_unreadable_review_object_is_only_a_record(module_file):
    report, call = _collect(_CollectPipeline(), module_file, _refusal(issues=None), "")
    assert report["reason"] == "collector_error"
    call.assert_not_called()


@pytest.mark.parametrize("value", [r'"\ud800"', "1e309"])
def test_a_reply_that_no_record_can_hold_is_not_kept(module_file, value):
    reply = '{"claims": [{"issue": 1, "kind": "other", "x": ' + value + "}]}"
    report, _call = _collect(_CollectPipeline(), module_file, _refusal(), reply)
    assert (report["status"], report["reason"]) == ("not_collected", "collector_error")
    json.dumps(report, allow_nan=False).encode("utf-8")


def test_a_prompt_that_no_call_can_carry_is_not_sent(module_file):
    module_file.write_text(MODULE + "# " + "x" * evidence.MAX_PROMPT_BYTES)
    report, call = _collect(_CollectPipeline(), module_file, _refusal(), "")
    assert report["reason"] == "prompt_too_large"
    call.assert_not_called()


def test_a_claims_reply_is_never_a_verdict():
    """The two readers share no shape: a reply of the evidence call cannot be
    read as a review, and a review cannot be read as claims."""

    reply = json.dumps({"claims": [_claim()]})
    with pytest.raises(ValueError):
        _read_reviewer_verdict(reply, "generalist-reviewer")
    with pytest.raises(ValueError):
        evidence.read_claims(json.dumps({"passed": True, "score": 9}), 1)


# The eval path.


def test_the_collection_is_off():
    assert evidence.COLLECT_REVIEW_VALUE_EVIDENCE is False


def _evaluate(tmp_path, review, **options):
    rulespec_file = _generated_rulespec_file_path(tmp_path, "statutes/24/a.yaml")
    rulespec_file.write_text(
        "format: rulespec/v1\n"
        "module:\n  summary: The amount is $1,000.\n"
        "rules:\n"
        "  - name: amount\n    kind: parameter\n    dtype: Money\n    unit: USD\n"
        "    versions:\n      - effective_from: '2018-01-01'\n        formula: 1000\n"
    )
    passed = {"passed": True}
    with (
        patch.object(
            ValidatorPipeline,
            "_run_compile_check",
            return_value=ValidationResult("compile", **passed),
        ),
        patch.object(
            ValidatorPipeline, "_run_ci", return_value=ValidationResult("ci", **passed)
        ),
        patch.object(ValidatorPipeline, "_run_reviewer", return_value=review),
    ):
        return evaluate_artifact(
            local_corpus_release=_write_test_corpus_provision(tmp_path / "release"),
            rulespec_file=rulespec_file,
            policy_repo_root=_canonical_rulespec_content_root(tmp_path, "us"),
            axiom_rules_path=Path("/nonexistent/axiom-rules-engine"),
            source_text="The amount is $1,000.",
            **options,
        )


def test_the_eval_path_makes_no_second_call_while_the_collection_is_off(tmp_path):
    with patch.object(evidence, "collect_review_value_evidence") as collect:
        metrics = _evaluate(tmp_path, _refusal())
    collect.assert_not_called()
    assert not hasattr(metrics, evidence.METRICS_ATTR)
    assert evidence.run_log_attrs(None) == {}


def test_a_report_changes_no_metric_and_no_persisted_shape(tmp_path, monkeypatch):
    base = asdict(_evaluate(tmp_path / "off", _refusal()))
    monkeypatch.setattr(evidence, "COLLECT_REVIEW_VALUE_EVIDENCE", True)
    report = {
        "status": "collected",
        "counts": {"confirmed": 0, "refuted": 1, "unverifiable": 0},
        "claims": [
            {
                "issue": 1,
                "issue_sha256": "b" * 64,
                "result": "refuted",
                "actual": ["350", "400"],
                "claim": {"source_quote": "words of the source"},
            }
        ],
    }
    seen = []

    def collect(pipeline, rules_file, review, *, source_text):
        # The staged module that the engine can resolve, not the candidate.
        assert rules_file.is_relative_to(pipeline.policy_repo_path)
        seen.append((review.score, source_text))
        return report

    monkeypatch.setattr(evidence, "collect_review_value_evidence", collect)
    metrics = _evaluate(tmp_path / "on", _refusal())
    assert seen == [(4.0, "The amount is $1,000.")]
    assert asdict(metrics) == base
    assert metrics.generalist_review_pass is False
    assert getattr(metrics, evidence.METRICS_ATTR) == report

    (event,) = [
        event
        for event in _gate_events_from_metrics(metrics)
        if event["stage"] == "gate.review"
    ]
    assert event["status"] == "failed"
    assert event["attrs"]["value_evidence"] == {
        "mode": "report",
        "status": "collected",
        "counts": report["counts"],
        "claims": [{"issue": 1, "issue_sha256": "b" * 64, "result": "refuted"}],
    }
    delattr(metrics, evidence.METRICS_ATTR)
    (event,) = [
        event
        for event in _gate_events_from_metrics(metrics)
        if event["stage"] == "gate.review"
    ]
    assert set(event["attrs"]) == {"score", "prompt_sha256"}
