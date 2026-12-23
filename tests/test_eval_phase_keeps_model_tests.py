"""The eval repair phase never writes a companion case that the model did not write.

A derived output that no case asserts, a Judgment that no case asserts as
`holds`, and a zero branch that no case asserts as zero used to get a
pipeline-written `auto_output_*`, `auto_positive_*` or `auto_zero_*` case. Such
a case was kept only when the rule already returned its expected value, so it
could not fail against the rule it was built from. Now the model's tests stay as
written and the validator's refusal names the uncovered output, which the model
sees in its retry feedback.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness.validator_pipeline import (
    ValidationResult,
    ValidatorPipeline,
    find_judgment_positive_companion_output_issues,
    find_missing_derived_companion_output_issues,
    find_zero_branch_test_coverage_issues,
)
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_provision,
)

_PERIOD = """  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
"""

KINDS = {
    "derived_output": {
        "module": """format: rulespec/v1
rules:
  - name: refugee_wait_years
    kind: derived
    dtype: Integer
    versions:
      - effective_from: '2026-01-01'
        formula: 0
  - name: asylee_wait_years
    kind: derived
    dtype: Integer
    versions:
      - effective_from: '2026-01-01'
        formula: 0
""",
        "tests": "- name: model_refugee_case\n"
        + _PERIOD
        + """  input: {}
  output:
    us-co:regulations/example#refugee_wait_years: 0
""",
        "uncovered": "us-co:regulations/example#asylee_wait_years",
        "hint": "Add a companion case whose `output` asserts "
        "`us-co:regulations/example#asylee_wait_years`",
    },
    "judgment_positive": {
        "module": """format: rulespec/v1
rules:
  - name: work_study_exemption
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2025-01-01'
        formula: enrolled_in_work_study
""",
        "tests": "- name: model_negative_case\n"
        + _PERIOD
        + """  input:
    us-co:regulations/example#input.enrolled_in_work_study: false
  output:
    us-co:regulations/example#work_study_exemption: not_holds
""",
        "uncovered": "us-co:regulations/example#work_study_exemption",
        "hint": "Add a companion case whose inputs meet the conditions that the "
        "source text states for `us-co:regulations/example#work_study_exemption`",
    },
    "zero_branch": {
        "module": """format: rulespec/v1
rules:
  - name: benefit_limit
    kind: parameter
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-01-01'
        formula: 100
  - name: benefit_amount
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-01-01'
        formula: 'if household_eligible: benefit_limit else: 0'
""",
        "tests": "- name: model_positive_case\n"
        + _PERIOD
        + """  input:
    us-co:regulations/example#input.household_eligible: true
  output:
    us-co:regulations/example#benefit_amount: 100
""",
        "uncovered": "benefit_amount",
        "hint": "Add a case for a situation in which the source text gives no "
        "amount for `benefit_amount`; take its inputs from that situation and "
        "assert 0.",
    },
}

# Another companion issue keeps the companion repair block reachable, so a
# coverage repair that is re-added without its marker is still exercised.
_OTHER_COMPANION_ISSUE = (
    "Test case `model_case` mixes derived output entities: "
    "`us-co:regulations/example#a` and `us-co:regulations/example#b`."
)


def _module(tmp_path: Path, kind: str) -> tuple[Path, Path, Path]:
    repo = _canonical_rulespec_content_root(tmp_path, "us-co")
    rulespec_file = repo / "regulations" / "example.yaml"
    rulespec_file.parent.mkdir(parents=True)
    rulespec_file.write_text(KINDS[kind]["module"])
    test_file = rulespec_file.with_name("example.test.yaml")
    test_file.write_text(KINDS[kind]["tests"])
    return repo, rulespec_file, test_file


def _validator_issues(kind: str, repo: Path, rulespec_file: Path) -> list[str]:
    content = rulespec_file.read_text()
    cases = yaml.safe_load(rulespec_file.with_name("example.test.yaml").read_text())
    if kind == "zero_branch":
        return find_zero_branch_test_coverage_issues(content, cases)
    finder = (
        find_missing_derived_companion_output_issues
        if kind == "derived_output"
        else find_judgment_positive_companion_output_issues
    )
    return finder(content, cases, rules_file=rulespec_file, policy_repo_path=repo)


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_refusal_names_the_uncovered_output_and_the_case_to_add(tmp_path, kind):
    repo, rulespec_file, _test_file = _module(tmp_path, kind)

    [issue] = _validator_issues(kind, repo, rulespec_file)

    assert f"`{KINDS[kind]['uncovered']}`" in issue
    assert KINDS[kind]["hint"] in issue
    # The retry prompt carries the message, so the model sees the hint.
    feedback = evals._format_validation_retry_feedback([issue])
    assert KINDS[kind]["hint"] in feedback


_KIND_PREFIX = {
    "derived_output": "Derived rule missing companion output coverage:",
    "judgment_positive": "Judgment rule missing positive companion output coverage:",
    "zero_branch": "Zero branch test coverage missing:",
}


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_the_validator_refuses_the_uncovered_obligation(tmp_path, kind):
    """The obligation is the validator's: its static companion checks refuse."""
    repo, rulespec_file, test_file = _module(tmp_path, kind)
    pipeline = ValidatorPipeline(
        policy_repo_path=repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        local_corpus_release=_write_test_corpus_provision(tmp_path / "release"),
    )

    # The canonical eval layout turns the companion coverage checks on.
    assert pipeline._strict_layout_checks(rulespec_file) is True
    issues = pipeline._companion_test_payload_issues(
        rulespec_file.read_text(),
        yaml.safe_load(test_file.read_text()),
        rules_file=rulespec_file,
        strict_layout_checks=pipeline._strict_layout_checks(rulespec_file),
    )

    [issue] = [str(i) for i in issues if str(i).startswith(_KIND_PREFIX[kind])]
    assert f"`{KINDS[kind]['uncovered']}`" in issue
    assert KINDS[kind]["hint"] in issue
    # The retry classifier still places the finding with the companion tests.
    assert evals.classify_validation_issue(issue) == "companion_coverage"


@pytest.mark.parametrize("with_other_companion_issue", [False, True])
@pytest.mark.parametrize("kind", sorted(KINDS))
def test_eval_repair_phase_keeps_the_model_tests(
    tmp_path, kind, with_other_companion_issue
):
    repo, rulespec_file, test_file = _module(tmp_path, kind)
    issues = _validator_issues(kind, repo, rulespec_file)
    if with_other_companion_issue:
        issues.append(_OTHER_COMPANION_ISSUE)
    before = test_file.read_bytes()
    module_before = rulespec_file.read_bytes()
    screened = []

    with patch(
        "axiom_encode.cli._rulespec_companion_test_failures",
        side_effect=lambda *args, **kwargs: screened.append(args) or [],
    ):
        repairs = evals._apply_generated_eval_repairs(
            rulespec_file=rulespec_file,
            policy_repo_root=repo,
            axiom_rules_path=tmp_path / "axiom-rules-engine",
            issues=issues,
            local_corpus_release=object(),
        )

    assert repairs == []
    assert screened == []
    assert test_file.read_bytes() == before
    assert rulespec_file.read_bytes() == module_before
    assert not any(
        str(case.get("name", "")).startswith("auto_")
        for case in yaml.safe_load(test_file.read_text())
    )


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_eval_refuses_with_the_validator_message_and_unchanged_tests(tmp_path, kind):
    repo, rulespec_file, test_file = _module(tmp_path, kind)
    [issue] = _validator_issues(kind, repo, rulespec_file)
    before = test_file.read_bytes()
    repair_log: list[str] = []

    with (
        patch.object(
            ValidatorPipeline,
            "_run_compile_check",
            return_value=ValidationResult("compile", passed=True),
        ),
        patch.object(
            ValidatorPipeline,
            "_run_ci",
            side_effect=[
                ValidationResult("ci", passed=False, issues=[issue]),
                ValidationResult("ci", passed=True, issues=[]),
            ],
        ) as mock_ci,
        patch(
            "axiom_encode.cli._rulespec_companion_test_failures",
            return_value=[],
        ),
    ):
        metrics = evals._evaluate_generated_artifact_with_repairs(
            local_corpus_release=_write_test_corpus_provision(
                tmp_path / "bound-release"
            ),
            rulespec_file=rulespec_file,
            policy_repo_root=repo,
            axiom_rules_path=tmp_path / "axiom-rules-engine",
            source_text="Source text.",
            skip_reviewers=True,
            repair_log=repair_log,
        )

    assert mock_ci.call_count == 1
    assert not metrics.ci_pass
    assert issue in metrics.ci_issues
    assert repair_log == []
    assert test_file.read_bytes() == before
