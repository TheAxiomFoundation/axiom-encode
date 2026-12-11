"""The two-call encode through the real `run_model_eval`.

Only the model call and the artifact evaluation are stand-ins. Everything
between them is the harness: the workspace, the prompts, materialization,
the read-only module check and the trace. The source is a synthetic line.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from axiom_encode.harness import evals
from axiom_encode.harness.evals import EvalPromptResponse, run_model_eval
from axiom_encode.harness.tests_second import TestsSecond
from tests.test_evals import _canonical_rulespec_content_root, _write_test_source_unit
from tests.test_source_binding_encode import CITATION, MODULE, TARGET, _metrics

CALL_1_TESTS = "- name: one\n  period: 2024-01\n  input: {}\n  output: {a: 1}\n"
CALL_2_TESTS = "- name: two\n  period: 2024-01\n  input: {}\n  output: {a: 1}\n"


def _run(tmp_path, second_answers: list[str], **extra):
    corpus_release, _source_unit = _write_test_source_unit(
        tmp_path, "Authoritative synthetic source.", citation_path=CITATION
    )
    policy_root = _canonical_rulespec_content_root(tmp_path, "us-nc")
    output_root = tmp_path / "out"
    prompts: list[str] = []
    validated: list[dict] = []

    def model(_runner, _workspace, prompt):
        prompts.append(str(prompt))
        if len(prompts) == 1:
            text = (
                f"=== FILE: unit.yaml ===\n{MODULE}"
                f"=== FILE: unit.test.yaml ===\n{CALL_1_TESTS}"
            )
        else:
            text = second_answers[min(len(prompts) - 2, len(second_answers) - 1)]
        return EvalPromptResponse(
            text=text,
            duration_ms=5,
            trace={"call": len(prompts)},
            estimated_cost_usd=1.0,
            actual_cost_usd=2.0,
        )

    def evaluate(**call):
        module_file = call["rulespec_file"]
        test_file = evals._rulespec_test_path(module_file)
        validated.append(
            {
                "module": module_file.read_text(encoding="utf-8"),
                "tests": test_file.read_text(encoding="utf-8")
                if test_file.exists()
                else None,
                "yaml_files": sorted(
                    path.name
                    for path in output_root.rglob("*.yaml")
                    if "_eval_workspaces" not in path.parts
                ),
            }
        )
        return _metrics()

    arm = TestsSecond()
    with (
        patch("axiom_encode.harness.evals._run_prompt_eval", side_effect=model),
        patch("axiom_encode.harness.evals.evaluate_artifact", side_effect=evaluate),
    ):
        results = arm.wrap(run_model_eval)(
            citations=[CITATION],
            runner_specs=["openai:model-a"],
            output_root=output_root,
            policy_path=policy_root,
            runtime_axiom_rules_path=tmp_path / "engine",
            corpus_release=corpus_release,
            mode="repo-augmented",
            target_relative_output=TARGET,
            bind_source_verification=True,
            include_tests=True,
            **extra,
        )
    return results, arm, prompts, validated, output_root


def test_two_calls_give_the_module_of_call_1_with_the_tests_of_call_2(tmp_path):
    results, arm, prompts, validated, output_root = _run(
        tmp_path, [f"=== FILE: unit.test.yaml ===\n{CALL_2_TESTS}"]
    )
    (final,) = results

    assert len(prompts) == 2
    assert final.success is True
    # Call 2 was a tests-second call and carried no finding.
    assert "Module to test (the first call of this encode wrote it):" in prompts[1]
    assert "Module to test" not in prompts[0]
    assert "Validation retry" not in prompts[1]
    # The module that call 2 validated is the module that call 1 left.
    assert validated[1]["module"] == validated[0]["module"]
    assert Path(final.output_file).read_text(encoding="utf-8") == validated[0]["module"]
    assert "name: one" in validated[0]["tests"]
    assert "name: two" in validated[1]["tests"]
    assert "name: one" not in validated[1]["tests"]
    final_tests = evals._rulespec_test_path(Path(final.output_file))
    assert "name: two" in final_tests.read_text(encoding="utf-8")
    # Validation of call 2 sees one module and one test file, no copy.
    assert validated[1]["yaml_files"] == validated[0]["yaml_files"]
    # Both calls are on the cost of the result.
    assert (final.estimated_cost_usd, final.actual_cost_usd) == (2.0, 4.0)
    (record,) = arm.records
    assert record.second_call == "ran"
    assert len(record.calls) == 2
    # The trace and module of call 1 are kept outside the runner tree.
    kept = sorted(
        path.name for path in (output_root / "tests-second-call-1").rglob("*.call-1")
    )
    assert "unit.yaml.call-1" in kept
    assert "unit.test.yaml.call-1" in kept
    assert any(name.endswith(".json.call-1") for name in kept)


def test_two_calls_in_complete_source_mode(tmp_path):
    results, arm, prompts, _validated, _root = _run(
        tmp_path,
        [f"=== FILE: unit.test.yaml ===\n{CALL_2_TESTS}"],
        require_complete_source_unit=True,
    )

    assert len(prompts) == 2
    assert results[0].success is True
    assert arm.records[0].second_call == "ran"


def test_a_call_2_answer_that_holds_a_module_is_not_accepted(tmp_path):
    """The harness re-prompts once for the test file; no finding is shown."""
    both = (
        f"=== FILE: unit.yaml ===\n{MODULE}=== FILE: unit.test.yaml ===\n{CALL_2_TESTS}"
    )
    results, _arm, prompts, _validated, _root = _run(
        tmp_path, [both, f"=== FILE: unit.test.yaml ===\n{CALL_2_TESTS}"]
    )

    assert len(prompts) == 3
    assert results[0].success is True
    assert "Validation retry" not in prompts[2]
    assert "[complete-source-unit" not in prompts[2]
