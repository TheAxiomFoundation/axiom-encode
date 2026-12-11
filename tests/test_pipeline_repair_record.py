"""Every deterministic pipeline step that changes the model's bytes is recorded.

Staging (`_materialize_eval_artifact`) and the eval repair phase
(`_apply_generated_eval_repairs`) append one record per step that changed the
module or test text: the step name, the phase, the file name, the sha256 of the
text before and after, and a count. The record goes into the eval result and
the encode outcome, and EncodeBench counts it per attempt. Recording changes no
byte and no decision.
"""

import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli
from axiom_encode.harness import evals
from axiom_encode.harness.encodebench_facts import (
    eval_result_fact,
    pipeline_repair_columns,
    queue_fact,
)
from axiom_encode.harness.encodebench_tags import compute_tags
from axiom_encode.harness.evals import EvalArtifactMetrics, EvalResult
from axiom_encode.harness.validator_pipeline import (
    ValidationResult,
    ValidatorPipeline,
)
from tests.test_encodebench import _queue_record
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_provision,
)


def _sha(text: str | bytes) -> str:
    raw = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(raw).hexdigest()


_MAIN = """format: rulespec/v1
rules:
  - name: benefit_amount
    kind: parameter
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-01-01'
        formula: 100
"""
_TESTS = """- name: model_case
  period: 2026-01
  input: {}
  output:
    benefit_amount: 100
"""


def _bundle(main: str, tests: str = _TESTS) -> str:
    return (
        f"=== FILE: example.yaml ===\n{main}\n=== FILE: example.test.yaml ===\n{tests}"
    )


def _stage(tmp_path: Path, response: str, *, record: bool):
    out = tmp_path / ("recorded" if record else "plain") / "example.yaml"
    out.parent.mkdir(parents=True)
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records) if record else None
    try:
        assert evals._materialize_eval_artifact(response, out, source_text="Text.")
    finally:
        if token is not None:
            evals._PIPELINE_REPAIRS.reset(token)
    return out.read_bytes(), out.with_name("example.test.yaml").read_bytes(), records


def test_staging_records_each_step_that_changed_the_text(tmp_path):
    fenced = "```yaml\n" + _MAIN.replace("formula: 100", "formula: 100 USD") + "```"
    main, tests, records = _stage(tmp_path, _bundle(fenced), record=True)

    by_name = {record["repair"]: record for record in records}
    assert set(by_name) == {"code_fence_strip", "currency_suffix_strip"}
    fence = by_name["code_fence_strip"]
    assert fence["phase"] == "staging" and fence["file"] == "example.yaml"
    assert fence["before_sha256"] != fence["after_sha256"]
    currency = by_name["currency_suffix_strip"]
    assert currency["count"] == 1
    assert currency["before_sha256"] == fence["after_sha256"]
    # The last step's output is the staged file.
    assert currency["after_sha256"] == _sha(main)
    assert b"USD" not in main and b"```" not in main
    assert tests == _TESTS.encode()


def test_staging_bytes_are_the_same_with_and_without_the_record(tmp_path):
    fenced = "```yaml\n" + _MAIN.replace("formula: 100", "formula: 100 USD") + "```"
    recorded = _stage(tmp_path, _bundle(fenced), record=True)
    plain = _stage(tmp_path, _bundle(fenced), record=False)
    assert recorded[:2] == plain[:2]
    assert plain[2] == []


def test_model_bytes_that_need_no_step_leave_no_record(tmp_path):
    main, tests, records = _stage(tmp_path, _bundle(_MAIN), record=True)
    assert records == []
    assert main == _MAIN.encode() and tests == _TESTS.encode()


def test_a_new_materialization_replaces_the_earlier_record(tmp_path):
    records: list[dict] = [{"phase": "eval", "repair": "unused_import"}]
    out = tmp_path / "example.yaml"
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        evals._materialize_eval_artifact(_bundle(_MAIN), out, source_text="Text.")
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert records == []


def _unused_import_module(tmp_path: Path) -> tuple[Path, Path]:
    repo = _canonical_rulespec_content_root(tmp_path, "us")
    rulespec_file = repo / "statutes" / "26" / "example.yaml"
    rulespec_file.parent.mkdir(parents=True)
    rulespec_file.write_text(
        """format: rulespec/v1
imports:
  - us:statutes/26/source#unused_rate
  - us:statutes/26/source#used_rate
rules:
  - name: copied_rate
    kind: derived
    dtype: Rate
    period: Year
    versions:
      - effective_from: '2025-01-01'
        formula: used_rate
"""
    )
    return repo, rulespec_file


_UNUSED_IMPORT_ISSUE = (
    "Unused import `us:statutes/26/source#unused_rate`: imported symbol "
    "`unused_rate` is not referenced by any formula or proof import."
)


@pytest.mark.parametrize("record", [True, False])
def test_eval_repair_phase_records_the_repair_and_its_digests(tmp_path, record):
    repo, rulespec_file = _unused_import_module(tmp_path)
    before = rulespec_file.read_bytes()
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records) if record else None
    try:
        repairs = evals._apply_generated_eval_repairs(
            rulespec_file=rulespec_file,
            policy_repo_root=repo,
            axiom_rules_path=tmp_path / "engine",
            issues=[_UNUSED_IMPORT_ISSUE],
            local_corpus_release=object(),
        )
    finally:
        if token is not None:
            evals._PIPELINE_REPAIRS.reset(token)

    assert repairs == ["unused_import:us:statutes/26/source#unused_rate"]
    after = rulespec_file.read_bytes()
    assert b"unused_rate" not in after
    if record:
        assert records == [
            {
                "phase": "eval",
                "repair": "unused_import",
                "file": "example.yaml",
                "before_sha256": _sha(before),
                "after_sha256": _sha(after),
                "count": 1,
            }
        ]
    else:
        assert records == []


def test_the_eval_loop_records_every_round(tmp_path):
    repo, rulespec_file = _unused_import_module(tmp_path)
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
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
                    ValidationResult("ci", passed=False, issues=[_UNUSED_IMPORT_ISSUE]),
                    ValidationResult("ci", passed=True, issues=[]),
                ],
            ),
        ):
            metrics = evals._evaluate_generated_artifact_with_repairs(
                local_corpus_release=_write_test_corpus_provision(tmp_path / "rel"),
                rulespec_file=rulespec_file,
                policy_repo_root=repo,
                axiom_rules_path=tmp_path / "engine",
                source_text="The copied rate uses the used rate.",
                skip_reviewers=True,
            )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert metrics.ci_pass
    assert [record["repair"] for record in records] == ["unused_import"]
    assert records[0]["after_sha256"] == _sha(rulespec_file.read_bytes())


def _eval_result(**overrides) -> EvalResult:
    values = dict(
        citation="us/statute/7/2017",
        runner="codex-test",
        backend="codex",
        model="test",
        mode="cold",
        output_file="candidate.yaml",
        trace_file="candidate.trace.json",
        context_manifest_file="candidate.context.json",
        generated_output_sha256="a" * 64,
        trace_sha256="b" * 64,
        context_manifest_sha256="c" * 64,
        duration_ms=0,
        success=True,
        error=None,
        input_tokens=0,
        output_tokens=0,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        reasoning_output_tokens=0,
        estimated_cost_usd=None,
        actual_cost_usd=None,
        retrieved_files=[],
        unexpected_accesses=[],
        metrics=EvalArtifactMetrics(
            compile_pass=True,
            compile_issues=[],
            ci_pass=True,
            ci_issues=[],
            embedded_source_present=False,
            grounded_numeric_count=0,
            ungrounded_numeric_count=0,
            grounding=[],
        ),
    )
    values.update(overrides)
    return EvalResult(**values)


_RECORD = {
    "phase": "eval",
    "repair": "unused_import",
    "file": "candidate.yaml",
    "before_sha256": "1" * 64,
    "after_sha256": "2" * 64,
    "count": 1,
}


def test_the_decorator_puts_the_record_on_the_result():
    @evals._records_pipeline_repairs
    def invocation():
        evals._record_pipeline_repair(
            "unused_import", phase="eval", target="x.yaml", before="a", after="b"
        )
        return _eval_result()

    result = invocation()
    assert [record["repair"] for record in result.pipeline_repairs] == ["unused_import"]
    assert evals._PIPELINE_REPAIRS.get() is None
    assert invocation().pipeline_repairs == result.pipeline_repairs


def test_result_json_keeps_old_bytes_and_round_trips_the_record():
    old = _eval_result().to_dict()
    assert "pipeline_repairs" not in old
    assert evals._eval_result_from_payload(old).pipeline_repairs is None

    empty = _eval_result(pipeline_repairs=[]).to_dict()
    assert empty["pipeline_repairs"] == []

    payload = _eval_result(pipeline_repairs=[_RECORD]).to_dict()
    assert payload["pipeline_repairs"] == [_RECORD]
    restored = evals._eval_result_from_payload(payload)
    assert restored.pipeline_repairs == [_RECORD]
    assert restored.to_dict() == payload


def test_the_encode_outcome_carries_the_record_and_its_count():
    outcome = cli._initial_encode_outcome(
        _eval_result(pipeline_repairs=[_RECORD]), apply_requested=False
    )
    assert outcome["pipeline_repair_count"] == 1
    assert outcome["pipeline_repairs"] == [_RECORD]

    clean = cli._initial_encode_outcome(
        _eval_result(pipeline_repairs=[]), apply_requested=False
    )
    assert clean["pipeline_repair_count"] == 0
    assert "pipeline_repairs" not in clean

    unrecorded = cli._initial_encode_outcome(_eval_result(), apply_requested=False)
    assert "pipeline_repair_count" not in unrecorded


def _tags(citation, _result=None):
    return compute_tags(citation, "Benefits are $10.", programs=["snap"])


def _fact(result: dict) -> dict:
    return eval_result_fact(
        result,
        _tags,
        run="r",
        input_name="eval-suite",
        encoder_version="0.0.0",
        encoder_commit="a" * 40,
        corpus_ref="c" * 40,
        skip_reviewers=True,
    )


def test_encodebench_counts_the_repairs_of_an_eval_result():
    row = _fact(_eval_result(pipeline_repairs=[_RECORD, _RECORD]).to_dict())
    assert row["pipeline_repair_count"] == 2
    assert row["pipeline_repairs"] == ["unused_import"]
    assert row["gate_pass"] is True

    assert _fact(_eval_result(pipeline_repairs=[]).to_dict())[
        "pipeline_repair_count"
    ] == (0)
    unrecorded = _fact(_eval_result().to_dict())
    assert unrecorded["pipeline_repair_count"] is None
    assert unrecorded["pipeline_repairs"] == []


def test_encodebench_reads_a_queue_record_count_when_present():
    record = _queue_record(pipeline_repair_count=3)
    assert queue_fact(record, _tags(record["citation"]))["pipeline_repair_count"] == 3
    absent = _queue_record()
    assert (
        queue_fact(absent, _tags(absent["citation"]))["pipeline_repair_count"] is None
    )


@pytest.mark.parametrize(
    "record",
    [
        {"pipeline_repairs": "unused_import"},
        {"pipeline_repairs": [{"phase": "eval"}]},
        {"pipeline_repairs": [_RECORD], "pipeline_repair_count": 2},
        {"pipeline_repair_count": -1},
        {"pipeline_repair_count": True},
    ],
)
def test_a_malformed_record_is_refused_not_counted(record):
    with pytest.raises(ValueError):
        pipeline_repair_columns(record)


def test_a_staged_test_file_step_is_recorded_on_the_test_file(tmp_path):
    quoted = _TESTS.replace("benefit_amount: 100", "benefit_amount: '100'")
    main, tests, records = _stage(tmp_path, _bundle(_MAIN, quoted), record=True)
    assert [(r["repair"], r["file"]) for r in records] == [
        ("test_case_normalization", "example.test.yaml")
    ]
    assert records[0]["after_sha256"] == _sha(tests)
    assert main == _MAIN.encode()


def test_both_eval_entry_points_record_their_invocation():
    for entry in (evals._run_single_eval, evals._run_single_source_eval):
        assert entry.__code__ is evals._records_pipeline_repairs(lambda: 0).__code__


def test_a_main_module_step_is_recorded_with_its_item_count(tmp_path):
    nested = _MAIN.replace(
        "rules:\n",
        "module:\n  inputs:\n    - name: household_size\n      dtype: Integer\n"
        "    - name: county\n      dtype: String\nrules:\n",
    )
    main, _tests, records = _stage(tmp_path, _bundle(nested), record=True)
    assert [(r["repair"], r["file"], r["count"]) for r in records] == [
        ("module_inputs_lift", "example.yaml", 2)
    ]
    assert records[0]["after_sha256"] == _sha(main)


def test_a_bundle_file_that_is_not_written_leaves_no_record(tmp_path):
    response = _bundle(_MAIN) + "\n=== FILE: notes.md ===\n```md\nnotes 5 USD\n```\n"
    _main, _tests, records = _stage(tmp_path, response, record=True)
    assert records == []


def test_a_module_that_staging_refuses_leaves_no_record(tmp_path):
    out = tmp_path / "example.yaml"
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        wrote = evals._materialize_eval_artifact(
            "=== FILE: example.yaml ===\n```yaml\nnot a rulespec 5 USD\n```\n",
            out,
            source_text="Text.",
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert not wrote
    assert records == []


def test_clearing_the_target_files_clears_their_record(tmp_path):
    out = tmp_path / "example.yaml"
    out.write_text(_MAIN)
    records: list[dict] = [dict(_RECORD)]
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        evals._clear_eval_target_artifacts(out, tmp_path)
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert records == [] and not out.exists()


def test_a_nested_invocation_keeps_its_own_record():
    @evals._records_pipeline_repairs
    def inner():
        evals._record_pipeline_repair(
            "inner", phase="eval", target="x.yaml", before="a", after="b"
        )
        return _eval_result()

    nested = []

    @evals._records_pipeline_repairs
    def outer():
        nested.append(inner())
        evals._record_pipeline_repair(
            "outer", phase="eval", target="x.yaml", before="a", after="b"
        )
        return _eval_result()

    result = outer()
    assert [r["repair"] for r in nested[0].pipeline_repairs] == ["inner"]
    assert [r["repair"] for r in result.pipeline_repairs] == ["outer"]


def test_a_malformed_persisted_record_is_refused():
    payload = _eval_result(pipeline_repairs=["unused_import"]).to_dict()
    with pytest.raises(ValueError, match="pipeline_repairs"):
        evals._eval_result_from_payload(payload)


# -- one test per recording site -------------------------------------------------


def _touch(path: Path, names: list[str]):
    """A fake repair helper: change the file and report its items."""

    def repair(*_args, **_kwargs):
        path.write_text(path.read_text() + "# repaired\n")
        return list(names)

    return repair


def _recorded_eval_repairs(tmp_path, monkeypatch, issue: str, patches) -> list[dict]:
    repo = _canonical_rulespec_content_root(tmp_path, "us")
    rulespec_file = repo / "statutes" / "26" / "example.yaml"
    rulespec_file.parent.mkdir(parents=True)
    rulespec_file.write_text(_MAIN)
    test_file = rulespec_file.with_name("example.test.yaml")
    test_file.write_text(_TESTS)
    for module, name, target in patches:
        monkeypatch.setattr(
            module,
            name,
            _touch(rulespec_file if target == "rules" else test_file, ["x"]),
        )
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        evals._apply_generated_eval_repairs(
            rulespec_file=rulespec_file,
            policy_repo_root=repo,
            axiom_rules_path=tmp_path / "engine",
            issues=[issue.replace("<rules>", rulespec_file.name)],
            local_corpus_release=object(),
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    return records


@pytest.mark.parametrize(
    ("repair", "issue", "patches"),
    [
        (
            "source_scalar_quote",
            "<rules> YAML parse failed: mapping values are not allowed here",
            [(cli, "_quote_unquoted_source_scalars", "rules")],
        ),
        (
            "proof_import",
            "Proof import not referenced: `x`",
            [(evals, "_remove_unreferenced_proof_import_atoms", "rules")],
        ),
        (
            "proof_excerpt",
            "Proof source evidence not found: `x`",
            [(cli, "_try_repair_generated_nonexact_proof_excerpts", "rules")],
        ),
        (
            "mixed_entity",
            "Test case `c` mixes derived output entities: `a` and `b`.",
            [(cli, "_repair_mixed_derived_entity_output_tests", "tests")],
        ),
    ],
)
def test_each_eval_repair_is_recorded(tmp_path, monkeypatch, repair, issue, patches):
    monkeypatch.setattr(cli, "_nonexact_proof_excerpt_targets", lambda issues: [])
    for helper in (
        "_append_generated_derived_output_tests_in_overlay",
        "_append_generated_judgment_positive_tests_in_overlay",
        "_append_generated_zero_branch_tests_if_missing",
    ):
        if hasattr(cli, helper):
            monkeypatch.setattr(cli, helper, lambda **kwargs: [])
    records = _recorded_eval_repairs(tmp_path, monkeypatch, issue, patches)
    file = "example.yaml" if patches[0][2] == "rules" else "example.test.yaml"
    assert [(r["phase"], r["repair"], r["file"]) for r in records] == [
        ("eval", repair, file)
    ]


def test_the_retained_proof_hash_rebind_is_recorded(tmp_path, monkeypatch):
    rulespec_file = tmp_path / "example.yaml"
    rulespec_file.write_text(_MAIN)
    monkeypatch.setattr(cli, "_repo_jurisdiction_prefix", lambda path: "us")
    monkeypatch.setattr(
        cli, "_relative_rulespec_import_target", lambda path: "statutes/26/example"
    )
    monkeypatch.setattr(
        cli,
        "_repair_proof_import_hashes",
        lambda original, **kwargs: (original + "# rebound\n", 2),
    )
    monkeypatch.setattr(
        evals, "_only_proof_import_hashes_changed", lambda *a, **k: True
    )
    metrics = EvalArtifactMetrics(
        compile_pass=True,
        compile_issues=[],
        ci_pass=False,
        ci_issues=["Proof import hash mismatch: `x`"],
        embedded_source_present=False,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        rebound = evals._rebind_retained_candidate_proof_import_hashes(
            rulespec_file=rulespec_file,
            relative_output=Path("statutes/26/example.yaml"),
            policy_repo_path=tmp_path,
            metrics=metrics,
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert rebound == ["hash[0]", "hash[1]"]
    assert [(r["phase"], r["repair"], r["count"]) for r in records] == [
        ("retained", "proof_import_hash", 2)
    ]
    assert records[0]["after_sha256"] == _sha(rulespec_file.read_bytes())


def test_the_retry_candidate_overlay_is_recorded(tmp_path, monkeypatch):
    rulespec_file = tmp_path / "example.yaml"
    rulespec_file.write_text(_MAIN)
    monkeypatch.setattr(
        evals,
        "_overlay_validation_retry_candidate",
        lambda path, **kwargs: _touch(path, ["restored_rule"])() and ("restored_rule",),
    )
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        evals._recorded_retry_candidate_overlay(
            rulespec_file,
            artifact_root=tmp_path,
            candidate=evals.ValidationRetryCandidate(_MAIN, _TESTS),
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert [(r["repair"], r["file"], r["count"]) for r in records] == [
        ("retry_candidate_overlay", "example.yaml", 1)
    ]


def _tests_only_retry(tmp_path, monkeypatch, candidate) -> tuple[list[dict], bool]:
    monkeypatch.setattr(evals, "_preserves_companion_test_cases", lambda *a: False)
    monkeypatch.setattr(
        evals,
        "_append_contract_test_fragment",
        lambda tests, content, contracts: content + "# kept contract case\n",
    )
    out = tmp_path / "example.yaml"
    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        wrote = evals._materialize_eval_artifact(
            f"=== FILE: example.test.yaml ===\n{_TESTS}",
            out,
            source_text="Text.",
            artifact_root=tmp_path,
            repair_candidate=candidate,
        )
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    return records, wrote


def test_the_contract_test_fragment_is_recorded(tmp_path, monkeypatch):
    candidate = evals.ValidationRetryCandidate(_MAIN, _TESTS)
    records, wrote = _tests_only_retry(tmp_path, monkeypatch, candidate)
    assert wrote
    assert [(r["phase"], r["repair"], r["file"]) for r in records] == [
        ("staging", "contract_test_fragment", "example.test.yaml")
    ]


def test_a_kept_module_carries_its_earlier_repairs(tmp_path, monkeypatch):
    candidate = evals.ValidationRetryCandidate(
        _MAIN, _TESTS, pipeline_repairs=(dict(_RECORD, file="example.yaml"),)
    )
    records, wrote = _tests_only_retry(tmp_path, monkeypatch, candidate)
    assert wrote
    assert [(r["phase"], r["repair"]) for r in records] == [
        ("carried", "unused_import"),
        ("staging", "contract_test_fragment"),
    ]
    # The carried records are not part of the candidate's identity.
    assert candidate == evals.ValidationRetryCandidate(_MAIN, _TESTS)


def test_the_captured_candidate_keeps_its_module_records(tmp_path):
    root = tmp_path / "out"
    module = root / "codex-test" / "statutes" / "26" / "example.yaml"
    module.parent.mkdir(parents=True)
    module.write_text(_MAIN)
    module.with_name("example.test.yaml").write_text(_TESTS)
    module_record = dict(_RECORD, file="example.yaml")
    test_record = dict(_RECORD, file="example.test.yaml")
    result = type(
        "Result",
        (),
        {
            "output_file": str(module),
            "runner": "codex-test",
            "pipeline_repairs": [module_record, test_record],
        },
    )()
    candidate = cli._capture_validation_retry_candidate(result, output_root=root)
    assert candidate.pipeline_repairs == (module_record,)


def test_staging_records_the_section_that_is_written(tmp_path):
    response = (
        "=== FILE: example.yaml ===\n```yaml\n"
        + _MAIN.replace("formula: 100", "formula: 100 USD")
        + "```\n"
        + "=== FILE: draft/example.yaml ===\n"
        + _MAIN
        + "=== FILE: example.test.yaml ===\n"
        + _TESTS
    )
    main, _tests, records = _stage(tmp_path, response, record=True)
    assert main == _MAIN.encode()
    assert records == []


# -- carried records on the production retry paths --------------------------------


def _retry_eval_fixture(tmp_path):
    from tests.test_repair_overlay_failure_is_retryable import (
        _bind_corpus,
        _make_workspace,
    )

    output_root = tmp_path / "out"
    workspace = _make_workspace(output_root / "_eval_workspaces" / "workspace")
    policy_path = tmp_path / "policy"
    policy_path.mkdir()
    rules_path = tmp_path / "rules"
    rules_path.mkdir()
    return output_root, workspace, policy_path, rules_path, _bind_corpus(tmp_path)


_KEPT_RECORD = dict(_RECORD, file="63-503.yaml")


def test_an_accepted_retained_candidate_carries_its_repairs(tmp_path):
    from tests.test_repair_overlay_failure_is_retryable import _metrics

    output_root, workspace, policy_path, rules_path, release = _retry_eval_fixture(
        tmp_path
    )
    candidate = evals.ValidationRetryCandidate(
        rulespec="format: rulespec/v1\nrules: []\n",
        tests="[]\n",
        pipeline_repairs=(_KEPT_RECORD,),
    )
    with (
        patch(
            "axiom_encode.harness.evals.prepare_eval_workspace", return_value=workspace
        ),
        patch(
            "axiom_encode.harness.evals._run_prompt_eval",
            side_effect=AssertionError("model must not run"),
        ),
        patch("axiom_encode.harness.evals._hydrate_eval_root"),
        patch(
            "axiom_encode.harness.evals._evaluate_generated_artifact_with_repairs",
            return_value=_metrics(passed=True),
        ),
    ):
        [result] = evals.run_model_eval(
            citations=["us-ca/regulation/mpp/63-503"],
            runner_specs=["codex:gpt-5.5"],
            output_root=output_root,
            policy_path=policy_path,
            runtime_axiom_rules_path=rules_path,
            corpus_release=release,
            mode="cold",
            validation_retry_candidate=candidate,
            accept_valid_retry_candidate=True,
        )
    assert result.success is True
    assert result.pipeline_repairs == [dict(_KEPT_RECORD, phase="carried")]


def test_a_restored_overlay_base_carries_its_repairs(tmp_path):
    output_root, workspace, policy_path, rules_path, release = _retry_eval_fixture(
        tmp_path
    )
    source_unit = evals.resolve_corpus_source_unit(
        "us-ca/regulation/mpp/63-503", release
    )
    candidate = evals.ValidationRetryCandidate(
        rulespec="format: rulespec/v1\nrules: []\n",
        pipeline_repairs=(_KEPT_RECORD,),
    )
    response = evals.EvalPromptResponse(
        text="format: rulespec/v1\nmodule:\n  summary: stub\nrules: []\n",
        duration_ms=1,
    )
    with (
        patch(
            "axiom_encode.harness.evals.resolve_corpus_source_unit",
            return_value=source_unit,
        ),
        patch(
            "axiom_encode.harness.evals.prepare_eval_workspace", return_value=workspace
        ),
        patch("axiom_encode.harness.evals._run_prompt_eval", return_value=response),
        patch("axiom_encode.harness.evals.evaluate_artifact", return_value=None),
        patch("axiom_encode.harness.evals._hydrate_eval_root"),
        patch(
            "axiom_encode.harness.evals._overlay_validation_retry_candidate",
            side_effect=ValueError("overlay failed"),
        ),
    ):
        result = evals._run_single_eval(
            citation="us-ca/regulation/mpp/63-503",
            runner=evals.parse_runner_spec("codex:gpt-5.5"),
            output_root=output_root,
            policy_path=policy_path,
            runtime_axiom_rules_path=rules_path,
            corpus_release=release,
            mode="cold",
            extra_context_paths=[],
            source_unit=source_unit,
            validation_retry_candidate=candidate,
        )
    assert Path(result.output_file).read_text() == candidate.rulespec
    assert dict(_KEPT_RECORD, phase="carried") in result.pipeline_repairs


def test_the_encode_retry_context_keeps_the_candidate_records():
    rejected = cli._FailedEncodeAttempt(
        result=object(),
        error="Generated RuleSpec failed CI validation",
        candidate=cli.ValidationRetryCandidate(
            rulespec="format: rulespec/v1\nrules: []\n",
            tests="[]\n",
            pipeline_repairs=(_KEPT_RECORD,),
        ),
        validation_issues=("issue",),
        validation_issue_count=1,
    )
    _feedback, candidate = cli._encode_validation_retry_context(
        [rejected],
        initial_retry_candidate=cli.ValidationRetryCandidate(
            "format: rulespec/v1\nrules: []\n", "[]\n"
        ),
    )
    assert candidate.pipeline_repairs == (_KEPT_RECORD,)


def test_a_candidate_from_an_earlier_command_has_unknown_repairs(tmp_path):
    root = tmp_path / "rejected"
    module = root / "statutes" / "26" / "example.yaml"
    module.parent.mkdir(parents=True)
    module.write_text(_MAIN)
    module.with_name("example.test.yaml").write_text(_TESTS)
    args = type(
        "Args",
        (),
        {
            "repair_candidate_root": str(root),
            "repair_candidate_path": "statutes/26/example.yaml",
            "repair_candidate_rulespec_sha256": _sha(_MAIN),
            "repair_candidate_tests_sha256": _sha(_TESTS),
        },
    )()
    candidate = cli._load_initial_validation_retry_candidate(args)
    assert candidate.pipeline_repairs is None

    records: list[dict] = []
    token = evals._PIPELINE_REPAIRS.set(records)
    try:
        evals._carry_candidate_pipeline_repairs(candidate)
    finally:
        evals._PIPELINE_REPAIRS.reset(token)
    assert [r["repair"] for r in records] == [evals.PIPELINE_REPAIRS_UNKNOWN]

    result = _eval_result(pipeline_repairs=records)
    assert (
        cli._initial_encode_outcome(result, apply_requested=False)[
            "pipeline_repair_count"
        ]
        is None
    )
    row = _fact(result.to_dict())
    assert row["pipeline_repair_count"] is None
    assert row["pipeline_repairs"] == [evals.PIPELINE_REPAIRS_UNKNOWN]
