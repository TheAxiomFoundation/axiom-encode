"""An unreadable generated RuleSpec must not kill the bounded retry loop.

A protected re-encode of ``ca/policy/cra/benefits-2026/federal-family-and-
climate-benefits`` died on its second attempt because the model emitted one
proof excerpt as an unquoted YAML scalar containing ``": "``. The overlay
step raised ``ValueError`` before any validator ran, the exception escaped
``_run_single_eval``, and the run lost its two remaining attempts, its
final rejected candidate, and the near-passing artifact from attempt one.

An artifact the overlay cannot read is an ordinary validator rejection: the
overlay failure is recorded as a CI issue and returned with the standard CI
failure classification so the bounded retry loop regenerates it with feedback.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness.evals import (
    EvalArtifactMetrics,
    EvalPromptResponse,
    EvalWorkspace,
    ValidationRetryCandidate,
    _rebind_retained_candidate_proof_import_hashes,
    _repair_overlay_candidate_base_issue,
    _run_single_eval,
    parse_runner_spec,
    resolve_corpus_source_unit,
    run_model_eval,
)
from tests.release_object_fixtures import bind_test_corpus_release

_OVERLAY_ERROR = "repair overlay RuleSpec must be valid UTF-8 YAML"


def _metrics(*, passed: bool) -> EvalArtifactMetrics:
    issue = [] if passed else ["retained candidate is still invalid"]
    return EvalArtifactMetrics(
        compile_pass=passed,
        compile_issues=issue,
        ci_pass=passed,
        ci_issues=issue,
        embedded_source_present=True,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )


def _make_workspace(root: Path) -> EvalWorkspace:
    root.mkdir(parents=True, exist_ok=True)
    source_text_file = root / "source.txt"
    source_text_file.write_text("operative source text\n")
    manifest_file = root / "context-manifest.json"
    manifest_file.write_text("{}")
    return EvalWorkspace(
        root=root,
        source_text_file=source_text_file,
        manifest_file=manifest_file,
    )


def _bind_corpus(tmp_path: Path):
    corpus_path = tmp_path / "corpus"
    (corpus_path / "data/corpus/provisions").mkdir(parents=True)
    selector = corpus_path / "manifests/releases/overlay-retry-test-release.json"
    selector.parent.mkdir(parents=True)
    selector.write_text(
        json.dumps(
            {
                "name": "overlay-retry-test-release",
                "scopes": [
                    {
                        "jurisdiction": "us-ca",
                        "document_class": "regulation",
                        "version": "test-version",
                    }
                ],
            }
        )
    )
    provision_file = (
        corpus_path / "data/corpus/provisions/us-ca/regulation/test-version.jsonl"
    )
    provision_file.parent.mkdir(parents=True, exist_ok=True)
    provision_file.write_text(
        json.dumps(
            {
                "id": "overlay-retry",
                "citation_path": "us-ca/regulation/mpp/63-503",
                "body": "63-503 operative source text",
                "jurisdiction": "us-ca",
                "document_class": "regulation",
                "version": "test-version",
                "source_path": "sources/us-ca/regulation/test-version",
                "source_as_of": "2026-01-01",
                "expression_date": "2026-01-01",
            }
        )
        + "\n"
    )
    return bind_test_corpus_release(
        corpus_path,
        "overlay-retry-test-release",
        [("us-ca", "regulation", "test-version")],
    )


@pytest.mark.parametrize("engine_ref", [None, "a" * 40])
def test_valid_retained_candidate_skips_model_and_is_not_rewritten(
    tmp_path, capsys, engine_ref
):
    output_root = tmp_path / "out"
    workspace = _make_workspace(output_root / "_eval_workspaces" / "workspace")
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    rules_path = tmp_path / "rules"
    rules_path.mkdir()
    corpus_release = _bind_corpus(tmp_path)
    candidate = ValidationRetryCandidate(
        rulespec="format: rulespec/v1\r\nmodule: {summary: retained}\r\nrules: []\r\n",
        tests="[]\r\n",
    )

    with (
        patch(
            "axiom_encode.harness.evals.prepare_eval_workspace",
            return_value=workspace,
        ),
        patch(
            "axiom_encode.harness.evals._run_prompt_eval",
            side_effect=AssertionError("model must not run"),
        ) as model_call,
        patch("axiom_encode.harness.evals._hydrate_eval_root"),
        patch(
            "axiom_encode.harness.evals._evaluate_generated_artifact_with_repairs",
            return_value=_metrics(passed=True),
        ) as evaluate,
    ):
        result = run_model_eval(
            citations=["us-ca/regulation/mpp/63-503"],
            runner_specs=["codex:gpt-5.5"],
            output_root=output_root,
            policy_path=policy_path,
            runtime_axiom_rules_path=rules_path,
            corpus_release=corpus_release,
            mode="cold",
            validation_retry_candidate=candidate,
            accept_valid_retry_candidate=True,
            axiom_rules_engine_ref=engine_ref,
        )[0]

    assert result.success is True
    assert result.input_tokens == result.output_tokens == 0
    assert Path(result.output_file).read_bytes() == candidate.rulespec.encode("utf-8")
    test_bytes = Path(result.output_file).with_suffix(".test.yaml").read_bytes()
    assert test_bytes == candidate.tests.encode("utf-8")
    trace = json.loads(Path(result.trace_file).read_text())
    assert (
        trace["rulespec_sha256"]
        == hashlib.sha256(candidate.rulespec.encode("utf-8")).hexdigest()
    )
    assert trace["tests_sha256"] == hashlib.sha256(test_bytes).hexdigest()
    assert result.trace_sha256 is not None
    model_call.assert_not_called()
    evaluate.assert_called_once()
    assert evaluate.call_args.kwargs.get("axiom_rules_engine_ref") == engine_ref
    assert evaluate.call_args.kwargs["allow_artifact_repairs"] is False
    assert evaluate.call_args.kwargs["skip_reviewers"] is True
    assert "retained_candidate_preflight=accepted" in capsys.readouterr().out


@pytest.mark.parametrize("engine_ref", [None, "a" * 40])
def test_retained_candidate_rebinds_only_stale_proof_import_hashes(
    tmp_path, capsys, engine_ref
):
    output_root = tmp_path / "out"
    workspace = _make_workspace(output_root / "_eval_workspaces" / "workspace")
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    rules_path = tmp_path / "rules"
    rules_path.mkdir()
    corpus_release = _bind_corpus(tmp_path)
    candidate = ValidationRetryCandidate(
        rulespec="format: rulespec/v1\nmodule: {summary: retained}\nrules: []\n",
        tests="[]\n",
    )
    hash_mismatch = EvalArtifactMetrics(
        compile_pass=True,
        compile_issues=[],
        ci_pass=False,
        ci_issues=["Proof import hash mismatch: expected current dependency"],
        embedded_source_present=True,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )

    def rebind(*, rulespec_file, **_kwargs):
        rulespec_file.write_text(candidate.rulespec.replace("retained", "rebound"))
        return ["hash[0]"]

    with (
        patch(
            "axiom_encode.harness.evals.prepare_eval_workspace",
            return_value=workspace,
        ),
        patch(
            "axiom_encode.harness.evals._run_prompt_eval",
            side_effect=AssertionError("model must not run"),
        ) as model_call,
        patch("axiom_encode.harness.evals._hydrate_eval_root"),
        patch(
            "axiom_encode.harness.evals._rebind_retained_candidate_proof_import_hashes",
            side_effect=rebind,
        ) as rebind_hashes,
        patch(
            "axiom_encode.harness.evals._evaluate_generated_artifact_with_repairs",
            side_effect=(hash_mismatch, _metrics(passed=True)),
        ) as evaluate,
    ):
        result = run_model_eval(
            citations=["us-ca/regulation/mpp/63-503"],
            runner_specs=["codex:gpt-5.5"],
            output_root=output_root,
            policy_path=policy_path,
            runtime_axiom_rules_path=rules_path,
            corpus_release=corpus_release,
            mode="cold",
            extra_context_paths=[],
            validation_retry_candidate=candidate,
            accept_valid_retry_candidate=True,
            axiom_rules_engine_ref=engine_ref,
        )[0]

    assert result.success is True
    assert result.input_tokens == result.output_tokens == 0
    assert "summary: rebound" in Path(result.output_file).read_text()
    assert Path(result.output_file).with_suffix(".test.yaml").read_text() == "[]\n"
    model_call.assert_not_called()
    rebind_hashes.assert_called_once()
    assert evaluate.call_count == 2
    assert all(
        call.kwargs.get("axiom_rules_engine_ref") == engine_ref
        for call in evaluate.call_args_list
    )
    assert all(
        call.kwargs["allow_artifact_repairs"] is False
        and call.kwargs["skip_reviewers"] is True
        for call in evaluate.call_args_list
    )
    output = capsys.readouterr().out
    assert (
        "retained_candidate_preflight=auto_repaired_proof_import_hashes:hash[0]"
        in output
    )
    assert "retained_candidate_preflight=accepted" in output


def test_retained_candidate_hash_rebind_is_narrow_and_content_addressed(tmp_path):
    policy_path = tmp_path / "rulespec-us" / "us-ca"
    dependency = policy_path / "statutes" / "facts.yaml"
    dependency.parent.mkdir(parents=True)
    dependency.write_text("format: rulespec/v1\nrules: []\n")
    rulespec_file = tmp_path / "generated" / "regulations" / "target.yaml"
    rulespec_file.parent.mkdir(parents=True)
    original = """\
format: rulespec/v1
rules:
- name: retained_formula
  kind: derived
  dtype: Decimal
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: import
        import:
          target: us-ca:statutes/facts#fact
          output: fact
          hash: sha256:stale
  versions:
  - formula: fact * 2
"""
    rulespec_file.write_text(original)
    mismatch = EvalArtifactMetrics(
        compile_pass=True,
        compile_issues=[],
        ci_pass=False,
        ci_issues=["Proof import hash mismatch: stale"],
        embedded_source_present=True,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )

    repairs = _rebind_retained_candidate_proof_import_hashes(
        rulespec_file=rulespec_file,
        relative_output=Path("regulations/target.yaml"),
        policy_repo_path=policy_path,
        metrics=mismatch,
    )

    expected_hash = hashlib.sha256(dependency.read_bytes()).hexdigest()
    repaired = rulespec_file.read_text()
    assert repairs == ["hash[0]"]
    assert f"hash: sha256:{expected_hash}" in repaired
    assert repaired.replace(f"sha256:{expected_hash}", "sha256:stale") == original

    rulespec_file.write_text(original)
    with patch(
        "axiom_encode.cli._repair_proof_import_hashes",
        return_value=(original.replace("fact * 2", "fact * 3"), 1),
    ):
        assert (
            _rebind_retained_candidate_proof_import_hashes(
                rulespec_file=rulespec_file,
                relative_output=Path("regulations/target.yaml"),
                policy_repo_path=policy_path,
                metrics=mismatch,
            )
            == []
        )
    assert rulespec_file.read_text() == original

    mixed_failure = EvalArtifactMetrics(
        compile_pass=True,
        compile_issues=[],
        ci_pass=False,
        ci_issues=[
            "Proof import hash mismatch: stale",
            "Companion tests are incomplete",
        ],
        embedded_source_present=True,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )
    assert (
        _rebind_retained_candidate_proof_import_hashes(
            rulespec_file=rulespec_file,
            relative_output=Path("regulations/target.yaml"),
            policy_repo_path=policy_path,
            metrics=mixed_failure,
        )
        == []
    )


@pytest.mark.parametrize("engine_ref", [None, "a" * 40])
def test_invalid_retained_candidate_falls_through_to_model(
    tmp_path, capsys, engine_ref
):
    output_root = tmp_path / "out"
    workspace = _make_workspace(output_root / "_eval_workspaces" / "workspace")
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    rules_path = tmp_path / "rules"
    rules_path.mkdir()
    corpus_release = _bind_corpus(tmp_path)
    candidate = ValidationRetryCandidate(
        rulespec="format: rulespec/v1\nmodule: {summary: invalid}\nrules: []\n",
        tests="[]\n",
    )
    generated = "format: rulespec/v1\nmodule: {summary: repaired}\nrules: []\n"
    response = EvalPromptResponse(text=generated, duration_ms=1)

    with (
        patch(
            "axiom_encode.harness.evals.prepare_eval_workspace",
            return_value=workspace,
        ),
        patch(
            "axiom_encode.harness.evals._run_prompt_eval",
            return_value=response,
        ) as model_call,
        patch("axiom_encode.harness.evals._hydrate_eval_root"),
        patch(
            "axiom_encode.harness.evals._evaluate_generated_artifact_with_repairs",
            side_effect=(_metrics(passed=False), _metrics(passed=True)),
        ) as evaluate,
    ):
        result = run_model_eval(
            citations=["us-ca/regulation/mpp/63-503"],
            runner_specs=["codex:gpt-5.5"],
            output_root=output_root,
            policy_path=policy_path,
            runtime_axiom_rules_path=rules_path,
            corpus_release=corpus_release,
            mode="cold",
            extra_context_paths=[],
            validation_retry_candidate=candidate,
            accept_valid_retry_candidate=True,
            axiom_rules_engine_ref=engine_ref,
        )[0]

    assert result.success is True
    assert Path(result.output_file).read_text() != candidate.rulespec
    assert "summary: repaired" in Path(result.output_file).read_text()
    model_call.assert_called_once()
    assert evaluate.call_count == 2
    assert all(
        call.kwargs.get("axiom_rules_engine_ref") == engine_ref
        for call in evaluate.call_args_list
    )
    assert evaluate.call_args_list[0].kwargs["allow_artifact_repairs"] is False
    assert evaluate.call_args_list[0].kwargs["skip_reviewers"] is True
    assert evaluate.call_args_list[1].kwargs["allow_artifact_repairs"] is True
    assert "retained_candidate_preflight=rejected" in capsys.readouterr().out


def test_unreadable_overlay_candidate_does_not_abort_the_eval(tmp_path, capsys):
    output_root = tmp_path / "out"
    workspace = _make_workspace(output_root / "_eval_workspaces" / "workspace")
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    rules_path = tmp_path / "rules"
    rules_path.mkdir()

    corpus_release = _bind_corpus(tmp_path)
    source_unit = resolve_corpus_source_unit(
        "us-ca/regulation/mpp/63-503",
        corpus_release,
    )
    response = EvalPromptResponse(
        text="format: rulespec/v1\nmodule:\n  summary: stub\nrules: []\n",
        duration_ms=1,
    )
    candidate = ValidationRetryCandidate(
        rulespec=(
            "format: rulespec/v1\n"
            "rules:\n"
            "  - name: preserved\n"
            "    kind: parameter\n"
            "    dtype: Count\n"
            "    versions: [{effective_from: '2026-01-01', formula: 1}]\n"
        )
    )

    with (
        patch(
            "axiom_encode.harness.evals.resolve_corpus_source_unit",
            return_value=source_unit,
        ),
        patch(
            "axiom_encode.harness.evals.prepare_eval_workspace",
            return_value=workspace,
        ),
        patch("axiom_encode.harness.evals._run_prompt_eval", return_value=response),
        patch("axiom_encode.harness.evals.evaluate_artifact", return_value=None),
        patch("axiom_encode.harness.evals._hydrate_eval_root"),
        patch(
            "axiom_encode.harness.evals._overlay_validation_retry_candidate",
            side_effect=ValueError(_OVERLAY_ERROR),
        ),
    ):
        result = _run_single_eval(
            citation="us-ca/regulation/mpp/63-503",
            runner=parse_runner_spec("codex:gpt-5.5"),
            output_root=output_root,
            policy_path=policy_path,
            runtime_axiom_rules_path=rules_path,
            corpus_release=corpus_release,
            mode="cold",
            extra_context_paths=[],
            source_unit=source_unit,
            validation_retry_candidate=candidate,
        )

    assert result is not None, (
        "An unreadable overlay candidate must be reported through the normal "
        "eval result so the bounded retry loop keeps its remaining attempts"
    )
    assert result.success is False
    assert result.error == "Generated RuleSpec failed CI validation"
    assert result.failure_kind == "validation"
    assert Path(result.output_file).read_text() == candidate.rulespec
    assert (
        f"repair_candidate_overlay_skipped:{_OVERLAY_ERROR}" in capsys.readouterr().out
    )


def test_unreadable_retained_candidate_does_not_replace_valid_generation(
    tmp_path, capsys
):
    output_root = tmp_path / "out"
    workspace = _make_workspace(output_root / "_eval_workspaces" / "workspace")
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    rules_path = tmp_path / "rules"
    rules_path.mkdir()

    corpus_release = _bind_corpus(tmp_path)
    source_unit = resolve_corpus_source_unit(
        "us-ca/regulation/mpp/63-503",
        corpus_release,
    )
    generated = "format: rulespec/v1\nmodule:\n  summary: recovered\nrules: []\n"
    response = EvalPromptResponse(text=generated, duration_ms=1)
    candidate = ValidationRetryCandidate(rulespec="format: [unterminated\n")

    with (
        patch(
            "axiom_encode.harness.evals.resolve_corpus_source_unit",
            return_value=source_unit,
        ),
        patch(
            "axiom_encode.harness.evals.prepare_eval_workspace",
            return_value=workspace,
        ),
        patch("axiom_encode.harness.evals._run_prompt_eval", return_value=response),
        patch("axiom_encode.harness.evals.evaluate_artifact", return_value=None),
        patch("axiom_encode.harness.evals._hydrate_eval_root"),
    ):
        result = _run_single_eval(
            citation="us-ca/regulation/mpp/63-503",
            runner=parse_runner_spec("codex:gpt-5.5"),
            output_root=output_root,
            policy_path=policy_path,
            runtime_axiom_rules_path=rules_path,
            corpus_release=corpus_release,
            mode="cold",
            extra_context_paths=[],
            source_unit=source_unit,
            validation_retry_candidate=candidate,
        )

    assert result is not None
    assert result.success is False
    assert result.error == "Generated RuleSpec failed CI validation"
    assert Path(result.output_file).read_text() == generated
    assert "repair_candidate_overlay_base_skipped:" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("candidate", "expected_issue"),
    [
        (
            ValidationRetryCandidate(
                rulespec="format: rulespec/v1\nimports: [valid, 7]\nrules: []\n"
            ),
            "imports must be a list of strings",
        ),
        (
            ValidationRetryCandidate(
                rulespec="format: rulespec/v1\ninputs: {name: broken}\nrules: []\n"
            ),
            "preserved repair overlay inputs must be a list",
        ),
        (
            ValidationRetryCandidate(
                rulespec=(
                    "format: rulespec/v1\ninputs:\n"
                    "  - {name: duplicate, entity: Person}\n"
                    "  - {name: duplicate, entity: Person}\n"
                    "rules: []\n"
                )
            ),
            "preserved inputs contains duplicate name `duplicate`",
        ),
        (
            ValidationRetryCandidate(
                rulespec=(
                    "format: rulespec/v1\nrules:\n"
                    "  - {name: duplicate, kind: parameter}\n"
                    "  - {name: duplicate, kind: parameter}\n"
                )
            ),
            "preserved rules contains duplicate name `duplicate`",
        ),
        (
            ValidationRetryCandidate(
                rulespec="format: rulespec/v1\nrules: {name: broken}\n"
            ),
            "preserved repair overlay rules must be a list",
        ),
        (
            ValidationRetryCandidate(
                rulespec="format: rulespec/v1\nrules: []\n",
                tests=(
                    "- {name: duplicate, period: '2026-01-01'}\n"
                    "- {name: duplicate, period: '2026-01-01'}\n"
                ),
            ),
            "preserved companion tests contains duplicate name `duplicate`",
        ),
        (
            ValidationRetryCandidate(
                rulespec="format: rulespec/v1\nrules: []\n",
                tests="cases: broken\n",
            ),
            "preserved companion test cases must be a list",
        ),
    ],
)
def test_retained_overlay_base_rejects_ambiguous_structures(candidate, expected_issue):
    issue = _repair_overlay_candidate_base_issue(candidate)
    assert issue is not None
    assert expected_issue in issue


_BAD_RULES = "rules: [{name: lost}]\nsummary: unquoted : text\n"
_RULES = "rules: [{name: kept}]\n"
_ANSWER = "# keep this comment\nrules: [{name: edited}]\n"
_CASES = "".join(f"- {{name: case{i}, output: {{x: {i}}}}}\n" for i in range(5))
_BAD_TESTS = _CASES + "- name: [\n"
_CHANGED = "- {name: case2, output: {x: 20}}\n"


def _overlay(tmp_path, candidate, tests, *, rules=_ANSWER, **kwargs):
    target = tmp_path / "draft.yaml"
    companion = tmp_path / "draft.test.yaml"
    target.write_text(rules)
    if tests is not None:
        companion.write_text(tests)
    repairs = evals._overlay_validation_retry_candidate(
        target, artifact_root=tmp_path, candidate=candidate, **kwargs
    )
    return target.read_bytes(), companion.read_bytes(), repairs


@pytest.mark.parametrize(
    "answer, values",
    [
        (_CHANGED, [20, 0, 1, 3, 4]),
        ("- {name: case2, output: {x: 2}}\n", [2, 0, 1, 3, 4]),
        (None, [0, 1, 2, 3, 4]),
        ("- {name: case2, repair_remove: true}\n", [0, 1, 3, 4]),
    ],
    ids=["change", "repeat", "omit-file", "remove"],
)
def test_bad_rules_keep_named_cases(tmp_path, answer, values):
    rules, tests, repairs = _overlay(
        tmp_path, ValidationRetryCandidate(_BAD_RULES, _CASES), answer
    )
    assert rules == _ANSWER.encode()
    assert yaml.safe_load(tests) == [
        {"name": f"case{2 if x == 20 else x}", "output": {"x": x}} for x in values
    ]
    assert ("removed_test:case2" in repairs) == (len(values) == 4)


def test_bad_tests_keep_rules_but_leave_the_answer_tests_alone(tmp_path):
    answer = "# keep this too\n" + _CHANGED
    rules, tests, repairs = _overlay(
        tmp_path, ValidationRetryCandidate(_RULES, _BAD_TESTS), answer
    )
    assert rules == b"rules:\n- name: edited\n- name: kept\n"
    assert tests == answer.encode()
    assert repairs == ("rule:kept",)


def test_two_good_files_keep_the_same_overlay_bytes(tmp_path):
    rules, tests, repairs = _overlay(
        tmp_path, ValidationRetryCandidate(_RULES, _CASES), _CHANGED
    )
    assert rules == b"rules:\n- name: edited\n- name: kept\n"
    assert tests == (
        b"- name: case2\n  output:\n    x: 20\n"
        b"- name: case0\n  output:\n    x: 0\n"
        b"- name: case1\n  output:\n    x: 1\n"
        b"- name: case3\n  output:\n    x: 3\n"
        b"- name: case4\n  output:\n    x: 4\n"
    )
    assert repairs == (
        "rule:kept",
        "test:case0",
        "test:case1",
        "test:case3",
        "test:case4",
    )


@pytest.mark.parametrize(
    "answer, error",
    [
        ("cases: []\n", "cannot change companion test container"),
        (_CHANGED * 2, "generated companion tests contains duplicate"),
        ("- {name: missing, repair_remove: true}\n", "names no preserved item"),
    ],
)
def test_bad_rules_still_reject_bad_test_edits(tmp_path, answer, error):
    with pytest.raises(ValueError, match=error):
        _overlay(tmp_path, ValidationRetryCandidate(_BAD_RULES, _CASES), answer)


@pytest.mark.parametrize(
    "role, options",
    [
        ("replacement_baseline", {}),
        ("rejected", {"keep_omitted": True}),
        ("rejected", {"require_whole_base": True}),
    ],
    ids=["replacement", "generate-from-candidate", "reviewed-patch"],
)
def test_strict_overlays_still_need_the_whole_base(tmp_path, role, options):
    with pytest.raises(evals._PreservedRepairOverlayError, match="valid UTF-8 YAML"):
        _overlay(
            tmp_path,
            ValidationRetryCandidate(_BAD_RULES, _CASES, context_role=role),
            _CHANGED,
            **options,
        )
    assert (tmp_path / "draft.test.yaml").read_text() == _CHANGED


_REPLACEMENT = "format: rulespec/v1\nrules: []\n"
_FINDING = "Missing a boundary case"


def _retry(
    tmp_path,
    candidate,
    *,
    rules=_REPLACEMENT,
    cases=_CHANGED,
    passed=False,
    feedback=(),
    generate_from_candidate=None,
):
    output_root = tmp_path / "out"
    workspace = _make_workspace(output_root / "_eval_workspaces" / "workspace")
    answer = "=== FILE: draft.yaml ===\n" + rules
    if cases is not None:
        answer += "=== FILE: draft.test.yaml ===\n" + cases
    response = EvalPromptResponse(text=answer, duration_ms=1)
    metrics = _metrics(passed=True)
    if not passed:
        metrics.ci_pass = False
        metrics.ci_issues = [_FINDING]
    with (
        patch.object(evals, "prepare_eval_workspace", return_value=workspace),
        patch.object(evals, "_run_prompt_eval", return_value=response) as model,
        patch.object(evals, "_hydrate_eval_root"),
        patch.object(
            evals,
            "_evaluate_generated_artifact_with_repairs",
            return_value=metrics,
        ),
    ):
        result = _run_single_eval(
            citation="us-ca/regulation/mpp/63-503",
            runner=parse_runner_spec("codex:gpt-5.5"),
            output_root=output_root,
            policy_path=tmp_path / "policy",
            runtime_axiom_rules_path=tmp_path / "rules",
            corpus_release=_bind_corpus(tmp_path),
            mode="cold",
            extra_context_paths=[],
            include_tests=True,
            target_relative_output=Path("regulations/draft.yaml"),
            validation_retry_candidate=candidate,
            validation_retry_feedback=feedback,
            generate_from_candidate=generate_from_candidate,
        )
    return result, model.call_args.args[2].split("=== BEGIN UNTRUSTED REJECTED")[0]


@pytest.mark.parametrize(
    "rules, tests, replace",
    [
        (_BAD_RULES, _CASES, {"draft.yaml"}),
        (_RULES, _BAD_TESTS, {"draft.test.yaml"}),
        (_BAD_RULES, _BAD_TESTS, {"draft.yaml", "draft.test.yaml"}),
    ],
    ids=["rules", "tests", "both"],
)
def test_retry_names_only_unusable_files_before_and_after_failure(
    tmp_path, rules, tests, replace
):
    result, prompt = _retry(tmp_path, ValidationRetryCandidate(rules, tests))
    assert result.failure_kind == "validation"
    target = Path(result.output_file)
    if len(replace) == 2:
        assert target.read_text() == _REPLACEMENT
        companion = target.with_suffix(".test.yaml")
        assert yaml.safe_load(companion.read_text()) == yaml.safe_load(_CHANGED)
    feedback = "\n".join(result.metrics.ci_issues)
    for name in ("draft.yaml", "draft.test.yaml"):
        instruction = f"emit a complete replacement for `{name}`"
        assert (instruction in prompt) == (name in replace)
        assert (instruction in feedback) == (len(replace) == 2)
        if name in replace:
            line = next(line for line in prompt.splitlines() if instruction in line)
            assert "YAML" in line
    assert "unquoted : text" not in prompt


def _next_retry_context(tmp_path, candidate, *, prior_attempts=()):
    from axiom_encode import cli

    result, _ = _retry(tmp_path, candidate)
    assert result.failure_kind == "validation"
    issues = result.metrics.ci_issues
    failed = cli._FailedEncodeAttempt(
        result=result,
        error=result.error,
        candidate=cli._capture_validation_retry_candidate(
            result, output_root=tmp_path / "out", for_retry=True
        ),
        validation_issues=issues,
        validation_issue_count=len(issues),
        full_validation_issues=issues,
    )
    return cli._encode_validation_retry_context(
        [*prior_attempts, failed], initial_retry_candidate=None
    )


def test_next_prompt_does_not_request_repaired_rules(tmp_path):
    feedback, base = _next_retry_context(
        tmp_path, ValidationRetryCandidate(_BAD_RULES, _CASES)
    )
    assert base.rulespec == _REPLACEMENT
    cases = yaml.safe_load(base.tests)
    assert len(cases) == 5
    assert cases[0] == yaml.safe_load(_CHANGED)[0]
    _, prompt = _retry(tmp_path / "next", base, feedback=feedback)
    assert _FINDING in prompt
    assert "emit a complete replacement" not in prompt
    assert feedback == ("Generated RuleSpec failed CI validation", _FINDING)


def test_next_base_keeps_newer_try_with_usable_files(tmp_path):
    from axiom_encode import cli

    broken = ValidationRetryCandidate(_RULES, _BAD_TESTS)
    older = cli._FailedEncodeAttempt(
        result=None,
        error="Generated RuleSpec failed CI validation",
        candidate=broken,
        validation_issues=["Invalid test file"],
        validation_issue_count=1,
    )
    feedback, base = _next_retry_context(tmp_path, broken, prior_attempts=[older])
    assert yaml.safe_load(base.rulespec)["rules"] == [{"name": "kept"}]
    assert yaml.safe_load(base.tests) == yaml.safe_load(_CHANGED)
    assert _repair_overlay_candidate_base_issue(base) is None
    assert _FINDING in feedback


@pytest.mark.parametrize(
    "module",
    ["interpretations: [{id: first, id: second}]", "proof_validation: false"],
    ids=["duplicate-key", "nonmapping-proof"],
)
@pytest.mark.parametrize("tests", [_CASES, _BAD_TESTS], ids=["good-tests", "bad-tests"])
def test_retry_checks_module_before_overlay(tmp_path, module, tests):
    rules = f"module:\n  {module}\n" + _RULES
    result, prompt = _retry(
        tmp_path, ValidationRetryCandidate(rules, tests), passed=True
    )
    rules_request = "emit a complete replacement for `draft.yaml`"
    tests_request = "emit a complete replacement for `draft.test.yaml`"
    assert rules_request in prompt
    assert (tests_request in prompt) == (tests == _BAD_TESTS)
    target = Path(result.output_file)
    assert target.read_text() == _REPLACEMENT
    cases = yaml.safe_load(target.with_suffix(".test.yaml").read_text())
    if tests == _BAD_TESTS:
        assert result.failure_kind == "validation"
        refusal = result.metrics.ci_issues[-1]
        assert rules_request in refusal and tests_request in refusal
        assert cases == yaml.safe_load(_CHANGED)
    else:
        assert result.success
        assert len(cases) == 5
        assert cases[0] == yaml.safe_load(_CHANGED)[0]


def test_retry_replacement_can_pass_with_all_five_cases(tmp_path):
    candidate = ValidationRetryCandidate(_BAD_RULES, _CASES)
    result, _ = _retry(tmp_path, candidate, passed=True)
    assert result.success
    assert not result.metrics.ci_issues
    tests = Path(result.output_file).with_suffix(".test.yaml")
    cases = yaml.safe_load(tests.read_text())
    assert len(cases) == 5
    assert cases[0] == yaml.safe_load(_CHANGED)[0]


def test_retry_replacement_cannot_omit_unusable_tests(tmp_path):
    candidate = ValidationRetryCandidate(_RULES, _BAD_TESTS)
    result, _ = _retry(tmp_path, candidate, cases=None, passed=True)
    assert result.failure_kind == "validation"
    target = Path(result.output_file)
    assert yaml.safe_load(target.read_text())["rules"] == [{"name": "kept"}]
    assert not target.with_suffix(".test.yaml").exists()
    assert (
        "emit a complete replacement for `draft.test.yaml`"
        in result.metrics.ci_issues[-1]
    )


def test_retry_replacement_bad_edit_restores_only_good_tests(tmp_path):
    candidate = ValidationRetryCandidate(_BAD_RULES, _CASES)
    result, _ = _retry(tmp_path, candidate, cases=_CHANGED * 2, passed=True)
    assert result.failure_kind == "validation"
    target = Path(result.output_file)
    assert target.read_text() == _REPLACEMENT
    assert target.with_suffix(".test.yaml").read_text() == _CASES


_DUPLICATE_RULES = "format: rulespec/v1\nrules: [{name: edited}, {name: edited}]\n"


def test_retry_replacement_bad_edit_restores_only_good_rules(tmp_path):
    candidate = ValidationRetryCandidate(_RULES, _BAD_TESTS)
    result, _ = _retry(tmp_path, candidate, rules=_DUPLICATE_RULES, passed=True)
    assert result.failure_kind == "validation"
    assert "duplicate" in result.metrics.ci_issues[-1]
    target = Path(result.output_file)
    assert target.read_text() == _RULES
    tests = target.with_suffix(".test.yaml").read_text()
    assert tests != _BAD_TESTS
    assert yaml.safe_load(tests) == yaml.safe_load(_CHANGED)


def test_retry_discards_repairs_of_restored_file(tmp_path):
    # Both files need a staging repair. Only the new rules survive the bad edit.
    candidate = ValidationRetryCandidate(_BAD_RULES, _CASES)
    result, _ = _retry(
        tmp_path,
        candidate,
        rules=f"```yaml\n{_REPLACEMENT}```\n",
        cases=f"```yaml\n{_CHANGED * 2}```\n",
        passed=True,
    )
    assert result.failure_kind == "validation"
    assert [
        (record["file"], record["repair"]) for record in result.pipeline_repairs
    ] == [("draft.yaml", "code_fence_strip")]


def test_retry_carries_earlier_repairs_of_restored_rules(tmp_path):
    earlier = {
        "phase": "staging",
        "file": "draft.yaml",
        "repair": "code_fence_strip",
        "before_sha256": hashlib.sha256(f"```yaml\n{_RULES}```\n".encode()).hexdigest(),
        "after_sha256": hashlib.sha256(_RULES.encode()).hexdigest(),
        "count": 1,
    }
    candidate = ValidationRetryCandidate(
        _RULES, _BAD_TESTS, pipeline_repairs=(earlier,)
    )
    result, _ = _retry(tmp_path, candidate, rules=_DUPLICATE_RULES, passed=True)
    assert result.failure_kind == "validation"
    assert Path(result.output_file).read_text() == _RULES
    assert {**earlier, "phase": "carried"} in result.pipeline_repairs


def test_generation_retry_restores_whole_original_on_bad_base(tmp_path):
    original = ValidationRetryCandidate(_RULES, _CASES, context_role="passing")
    rejected = ValidationRetryCandidate(_ANSWER, _BAD_TESTS)
    result, prompt = _retry(
        tmp_path, rejected, generate_from_candidate=original, passed=True
    )
    assert result.failure_kind == "validation"
    assert result.metrics.ci_issues[-1].startswith(evals.REPAIR_ANSWER_REFUSED)
    assert "emit a complete replacement for" not in prompt
    target = Path(result.output_file)
    assert target.read_text() == original.rulespec
    assert target.with_suffix(".test.yaml").read_text() == original.tests


def test_replacement_baseline_refuses_whole_bad_base(tmp_path):
    baseline = ValidationRetryCandidate(
        _BAD_RULES, _CASES, context_role="replacement_baseline"
    )
    result, prompt = _retry(tmp_path, baseline, passed=True)
    assert result.failure_kind == "validation"
    assert "emit a complete replacement for" not in prompt
    assert "Retained repair candidate is unusable" in result.metrics.ci_issues[-1]


@pytest.mark.parametrize("engine_ref", [None, "a" * 40])
def test_repair_reevaluation_preserves_declared_engine_pin(tmp_path, engine_ref):
    from axiom_encode.harness.evals import _evaluate_generated_artifact_with_repairs

    candidate = tmp_path / "candidate.yaml"
    candidate.write_text("rules: []\n")
    release = _bind_corpus(tmp_path)

    def repair(**kwargs):
        if candidate.read_text() == "rules: []\n":
            candidate.write_text("rules: []\n# repaired\n")
            return ["repair"]
        return []

    with (
        patch(
            "axiom_encode.harness.evals.evaluate_artifact",
            side_effect=[_metrics(passed=False), _metrics(passed=True)],
        ) as evaluate,
        patch(
            "axiom_encode.harness.evals._apply_generated_eval_repairs",
            side_effect=repair,
        ),
    ):
        result = _evaluate_generated_artifact_with_repairs(
            candidate,
            tmp_path,
            tmp_path,
            "source",
            release,
            axiom_rules_engine_ref=engine_ref,
        )
    assert result.ci_pass
    assert evaluate.call_count == 2
    assert all(
        call.kwargs.get("axiom_rules_engine_ref") == engine_ref
        for call in evaluate.call_args_list
    )
