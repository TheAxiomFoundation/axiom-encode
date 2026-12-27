"""Mandatory review findings cannot be satisfied by an unchanged apply pair."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode import __version__, cli
from axiom_encode.encode_apply_checks import review_finding_noop
from axiom_encode.generalist_review_record import (
    empty_deferred_companion_test,
    review_evidence_digests,
)
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.encoding_db import EncodingDB
from axiom_encode.harness.evals import (
    GENERALIST_REVIEW_EVIDENCE_ATTR,
    EvalArtifactMetrics,
    EvalResult,
    ValidationRetryCandidate,
    _overlay_validation_retry_candidate,
    parse_runner_spec,
)
from axiom_encode.signing_broker import SigningBroker
from tests.generalist_review_fixtures import whole_review_coverage
from tests.reviewed_entry_fixtures import entry, list_of, places
from tests.surrounding_context_fixtures import (
    ancestor_text_of,
    stub_surrounding_context,
)
from tests.test_cli import TEST_APPLY_SIGNING_BROKER, _bind_test_corpus_release

CITATION_PATH = "us/statute/26/1/j/2"
RELATIVE_OUTPUT = Path("statutes/26/1/j/2.yaml")
PREFIX = "[review-finding:unaddressed]"
BASE_RULESPEC = """\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/statute/26/1/j/2
    source_sha256: old-digest
rules:
  - name: sample_amount
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    versions:
      - effective_from: '2026-01-01'
        formula: '12'
  - name: secondary_amount
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    versions:
      - effective_from: '2026-01-01'
        formula: '8'
"""
BASE_CASES = """\
- name: sample
  period: 2026
  output:
    sample_amount: 12
- name: second_sample
  period: 2025
  output:
    sample_amount: 12
"""


def _review_evidence(rulespec, tests, source, *, passed):
    return {
        **review_evidence_digests(rulespec, tests),
        "reviewed_source_sha256": hashlib.sha256(source).hexdigest(),
        "rulespec_complete": True,
        "test_complete": True,
        "source_complete": True,
        "coverage": whole_review_coverage(rulespec, tests, source),
        "explicit_passed": passed,
        "reviewer_backend": "codex",
        "reviewer_model": "test-reviewer",
    }


def _validation_file_bindings(rulespec, companion, supplemental=None):
    return {
        "output": {"sha256": hashlib.sha256(rulespec).hexdigest()},
        "test": (
            {"exists": False}
            if companion is None
            else {"exists": True, "sha256": hashlib.sha256(companion).hexdigest()}
        ),
        "supplemental": [
            {
                "path": path.as_posix(),
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
            for path, text in (supplemental or {}).items()
        ],
    }


@pytest.fixture
def run_encode_apply(tmp_path, monkeypatch):
    """Use the actual overlay and retry loop with a synthetic generation."""

    def run(
        rulespec,
        tests,
        *,
        replaced_rulespec=None,
        replaced_tests=None,
        canonical_baseline=True,
        finding=True,
        finding_text="The sample formula must use the amended amount.\n",
        retry=False,
        apply_target_only=False,
        validate=None,
        setup=None,
        signed=False,
        require_review=False,
    ):
        checkout = tmp_path / "rulespec-us"
        policy_root = checkout / "us"
        policy_root.mkdir(parents=True)
        corpus_path = tmp_path / "axiom-corpus"
        engine = tmp_path / "axiom-rules-engine"
        engine.mkdir()
        release = _bind_test_corpus_release(
            checkout, corpus_path, citation_path=CITATION_PATH
        )
        monkeypatch.setattr(
            cli, "load_rulespec_local_corpus_release", Mock(return_value=release)
        )
        monkeypatch.setattr(cli, "codex_auth_error", Mock(return_value=None))
        target = policy_root / RELATIVE_OUTPUT
        if replaced_rulespec is not None:
            target.parent.mkdir(parents=True)
            target.write_text(replaced_rulespec, encoding="utf-8")
            if replaced_tests is not None:
                target.with_suffix(".test.yaml").write_text(
                    replaced_tests, encoding="utf-8"
                )
            if canonical_baseline:
                baseline = ValidationRetryCandidate(
                    replaced_rulespec,
                    replaced_tests,
                    context_role="replacement_baseline",
                )
                monkeypatch.setattr(
                    cli, "_canonical_replacement_baseline", Mock(return_value=baseline)
                )
        if setup is not None:
            setup(policy_root)

        findings = tmp_path / "finding.md"
        content = finding_text
        findings.write_text(content, encoding="utf-8")
        context_data = {
            "review_findings_files": [
                {
                    "content": content,
                    "sha256": hashlib.sha256(content.encode()).hexdigest(),
                }
            ]
            if finding
            else []
        }
        source_unit = (
            cli.resolve_corpus_source_unit(CITATION_PATH, release) if signed else None
        )
        args = SimpleNamespace(
            apply=True,
            apply_target_only=apply_target_only,
            skip_reviewers=not require_review,
            require_review=require_review,
            sync=False,
            backend="codex",
            model="first-model",
            escalation_model="escalated-model",
            escalate_after=1,
            escalation_enabled=retry,
            citation=CITATION_PATH,
            corpus_path=corpus_path,
            policy_repo_path=checkout,
            axiom_rules_path=engine,
            replace_rulespec_path=target.relative_to(checkout)
            if replaced_rulespec is not None
            else None,
            review_findings=[findings] if finding else [],
            output=tmp_path / "out",
            db=tmp_path / "encodings.db",
            allow_context=[],
            mode="repo-augmented",
        )

        def generate(**kwargs):
            runner = parse_runner_spec(kwargs["runner_specs"][0])
            artifact_root = args.output / runner.name
            output = artifact_root / (
                kwargs["target_relative_output"] or RELATIVE_OUTPUT
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rulespec, encoding="utf-8")
            if tests is not None:
                output.with_suffix(".test.yaml").write_text(tests, encoding="utf-8")
            candidate = kwargs["validation_retry_candidate"]
            if candidate is not None:
                _overlay_validation_retry_candidate(
                    output, artifact_root=artifact_root, candidate=candidate
                )
            trace_file, trace_sha256, attestation = "", None, None
            if source_unit is not None:
                source_file = artifact_root / "source.txt"
                source_file.write_bytes(source_unit.body.encode("utf-8"))
                attestation = {
                    **source_unit.source_attestation,
                    "generation_input_sha256": hashlib.sha256(
                        source_file.read_bytes()
                    ).hexdigest(),
                }
                context_data.update(
                    source_text_file=source_file.name,
                    source_metadata={"source_attestation": attestation},
                )
                trace = artifact_root / "trace.json"
                trace.write_text("{}\n", encoding="utf-8")
                trace_file = str(trace)
                trace_sha256 = hashlib.sha256(trace.read_bytes()).hexdigest()
            manifest = json.dumps(context_data)
            context = artifact_root / "context.json"
            context.write_text(manifest, encoding="utf-8")
            metrics = None
            if require_review:
                module = output.read_bytes()
                companion = output.with_suffix(".test.yaml")
                companion_bytes = (
                    companion.read_bytes()
                    if companion.is_file()
                    else empty_deferred_companion_test(module)
                )
                metrics = EvalArtifactMetrics(
                    compile_pass=True,
                    compile_issues=[],
                    ci_pass=True,
                    ci_issues=[],
                    embedded_source_present=True,
                    grounded_numeric_count=0,
                    ungrounded_numeric_count=0,
                    grounding=[],
                    generalist_review_pass=True,
                    generalist_review_score=9.0,
                    generalist_review_prompt_sha256="a" * 64,
                )
                setattr(
                    metrics,
                    GENERALIST_REVIEW_EVIDENCE_ATTR,
                    _review_evidence(
                        module,
                        companion_bytes,
                        source_unit.body.encode(),
                        passed=True,
                    ),
                )
            return [
                EvalResult(
                    citation=args.citation,
                    runner=runner.name,
                    backend=runner.backend,
                    model=runner.model,
                    mode=args.mode,
                    output_file=str(output),
                    trace_file=trace_file,
                    context_manifest_file=str(context),
                    generated_output_sha256=hashlib.sha256(
                        output.read_bytes()
                    ).hexdigest(),
                    trace_sha256=trace_sha256,
                    context_manifest_sha256=hashlib.sha256(
                        manifest.encode()
                    ).hexdigest(),
                    duration_ms=1,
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
                    metrics=metrics,
                    codex_cli_version="codex-cli 0.1.0" if signed else None,
                    codex_cli_sha256="c" * 64 if signed else None,
                    source_attestation=attestation,
                )
            ]

        def write(_result, *, signing_broker, **_kwargs):
            signing_broker.apply_ed25519_sign(b"synthetic test payload")
            return [target]

        signer = Mock(spec=SigningBroker)
        generation = Mock(side_effect=generate)
        apply = Mock(side_effect=write)
        monkeypatch.setattr(cli, "run_model_eval", generation)
        if signed:
            signer = TEST_APPLY_SIGNING_BROKER
            apply = Mock(wraps=cli._apply_generated_encoding_result)
            encoder_identity = {
                "kind": "git",
                "dirty": False,
                "path": "/repo/axiom-encode",
                "commit": "a" * 40,
                "version": __version__,
                "identity_source": "git",
                "origin_repository": "github.com/TheAxiomFoundation/axiom-encode",
            }
            monkeypatch.setattr(
                cli,
                "_apply_encoder_execution_identity",
                Mock(return_value=encoder_identity),
            )
            monkeypatch.setattr(
                cli,
                "_require_clean_axiom_encode_git_provenance",
                Mock(
                    return_value={
                        "root": encoder_identity["path"],
                        "commit": encoder_identity["commit"],
                        "version": __version__,
                        "version_commit": "a" * 40,
                        "identity_source": "git",
                        "dirty_tracked": False,
                    }
                ),
            )
            monkeypatch.setattr(
                cli,
                "_git_checkout_execution_identity",
                Mock(
                    return_value={
                        "kind": "git",
                        "dirty": False,
                        "path": str(engine),
                        "commit": "e" * 40,
                        "origin_repository": "github.com/TheAxiomFoundation/axiom-rules-engine",
                    }
                ),
            )
            monkeypatch.setattr(
                cli.ValidatorPipeline,
                "validate",
                Mock(
                    side_effect=validate,
                    return_value=SimpleNamespace(all_passed=True, results={}),
                ),
            )
        else:

            def validate_overlay(result, **kwargs):
                validation = validate(result, **kwargs) if validate else (True, [], {})
                if finding and validation[0]:
                    output = Path(result.output_file)
                    companion = output.with_suffix(".test.yaml")
                    setattr(
                        result,
                        cli._APPLY_VALIDATION_SNAPSHOT_ATTR,
                        _validation_file_bindings(
                            output.read_bytes(),
                            companion.read_bytes() if companion.is_file() else None,
                            validation[2],
                        ),
                    )
                return validation

            monkeypatch.setattr(
                cli,
                "_validate_generated_encoding_in_policy_overlay",
                validate_overlay,
            )
        monkeypatch.setattr(cli, "_apply_generated_encoding_result", apply)
        with pytest.raises(SystemExit) as exc:
            cli._cmd_encode_with_authoritative_rulespec_roots(
                args, apply_signing_broker=signer
            )
        return SimpleNamespace(
            exit_code=exc.value.code,
            run=EncodingDB(args.db).get_recent_runs(limit=1)[0],
            generate=generation,
            apply=apply,
            signer=signer,
            target=target,
            policy_root=policy_root,
        )

    return run


@pytest.mark.parametrize("generated_pair", ["restored", "format-and-stamps"])
def test_finding_blocks_a_noop_after_the_overlay(
    run_encode_apply, capsys, generated_pair
):
    if generated_pair == "restored":
        candidate = yaml.safe_load(BASE_RULESPEC)
        candidate["rules"] = candidate["rules"][1:]
        rulespec = yaml.safe_dump(candidate)
        tests = None
    else:
        candidate = yaml.safe_load(BASE_RULESPEC)
        candidate["module"]["source_verification"] = {
            "corpus_citation_path": "us/statute/26/1/j",
            "source_sha256": "new-digest",
        }
        rulespec = "# Same rules, different representation\n" + yaml.safe_dump(
            candidate
        )
        tests = yaml.safe_dump(list(reversed(yaml.safe_load(BASE_CASES))))

    attempt = run_encode_apply(
        rulespec, tests, replaced_rulespec=BASE_RULESPEC, replaced_tests=BASE_CASES
    )

    assert attempt.exit_code == 1
    outcome = attempt.run.outcome
    assert outcome["status"] == "apply_blocked_validation"
    assert outcome["final_success"] is False
    detail = outcome["apply_error"]
    assert detail.startswith(PREFIX)
    assert (
        outcome["validation_issues"]["issues"][0]["check"]
        == "review-finding:unaddressed"
    )
    assert "replaced module" in detail
    assert "mandatory" in detail
    assert "module.deferred_outputs" in detail
    assert cli._encode_attempt_was_validator_rejected(None, outcome)
    assert f"apply=blocked_validation:{detail}" in capsys.readouterr().out
    comparison = outcome["review_finding_noop"]
    assert comparison["baseline_sha256"] == comparison["candidate_sha256"]
    assert len(comparison["baseline_sha256"]) == 64
    assert comparison["added_deferred_output"] is False
    attempt.apply.assert_not_called()
    attempt.signer.apply_ed25519_sign.assert_not_called()
    assert attempt.target.read_text(encoding="utf-8") == BASE_RULESPEC


def test_plan_capture_failure_preserves_typed_final_findings(
    run_encode_apply, monkeypatch
):
    capture = Mock(
        side_effect=RuntimeError("The planned bytes changed after validation")
    )
    monkeypatch.setattr(cli, "_snapshot_bound_apply_plan", capture)

    def validate(result, *, validation_observer, **_kwargs):
        validation = SimpleNamespace(
            all_passed=True,
            results={
                "compile": SimpleNamespace(passed=True, details={"input_catalog": []})
            },
        )
        validation_observer([(Path(result.output_file), validation)])
        return True, [], {}

    rulespec = (
        BASE_RULESPEC
        + """\
inputs:
  - name: unread_flag
    entity: Person
    dtype: Judgment
    period: Year
"""
    )
    attempt = run_encode_apply(
        rulespec,
        BASE_CASES,
        replaced_rulespec=BASE_RULESPEC,
        replaced_tests=BASE_CASES,
        validate=validate,
    )

    assert attempt.exit_code == 1
    outcome = attempt.run.outcome
    assert outcome["status"] == "apply_blocked_validation"
    assert outcome["unread_inputs"] == ["unread_flag"]
    records = outcome["validation_issues"]["issues"]
    assert [record["check"] for record in records] == [
        "apply-plan:validation-binding",
        "rulespec:unread-input",
    ]
    assert records[0]["subject"]["module"] == RELATIVE_OUTPUT.as_posix()
    assert "The planned bytes changed after validation" in outcome["apply_error"]
    capture.assert_called_once()
    attempt.apply.assert_not_called()
    attempt.signer.apply_ed25519_sign.assert_not_called()


@pytest.mark.parametrize("change", ["formula", "deferred-output", "removed-case"])
def test_finding_allows_a_changed_pair(run_encode_apply, change):
    rulespec = BASE_RULESPEC
    tests = BASE_CASES
    if change == "formula":
        rulespec = rulespec.replace("formula: '12'", "formula: '14'")
    elif change == "deferred-output":
        candidate = yaml.safe_load(rulespec)
        candidate["module"]["deferred_outputs"] = [
            {
                "output": "us:statutes/26/1/j/2#unresolved_amount",
                "reason": "The cited source does not define the amount.",
            }
        ]
        rulespec = yaml.safe_dump(candidate)
    else:
        tests = "- name: sample\n  repair_remove: true\n"

    attempt = run_encode_apply(
        rulespec, tests, replaced_rulespec=BASE_RULESPEC, replaced_tests=BASE_CASES
    )

    assert attempt.exit_code == 0
    assert attempt.run.outcome["status"] == "apply_applied"
    comparison = attempt.run.outcome["review_finding_noop"]
    assert comparison["baseline_sha256"] != comparison["candidate_sha256"]
    assert comparison["added_deferred_output"] is (change == "deferred-output")
    attempt.apply.assert_called_once()


def test_finding_allows_deferred_reason_repair_with_commented_empty_companion(
    run_encode_apply,
):
    replaced = """\
format: rulespec/v1
module:
  status: deferred
  source_verification:
    corpus_citation_path: us/statute/26/1/j/2
  deferred_outputs:
    - output: us:statutes/26/1/j/2#sample_amount
      reason: A missing dependency prevents calculation.
rules: []
"""
    new_reason = "The cited source does not provide the amount."
    candidate = replaced.replace(
        "A missing dependency prevents calculation.", new_reason
    )

    def setup(policy_root):
        (policy_root / RELATIVE_OUTPUT).with_suffix(".test.yaml").chmod(0o444)

    def validate(path, *, skip_reviewers):
        companion = path.with_suffix(".test.yaml").read_bytes()
        assert yaml.safe_load(companion) == []
        ci = SimpleNamespace(
            companion_actuals=validator_pipeline.RuleSpecCompanionActuals(
                companion_sha256=hashlib.sha256(companion).hexdigest(),
                compare_output=Mock(),
            )
        )
        return SimpleNamespace(all_passed=True, results={"ci": ci})

    attempt = run_encode_apply(
        candidate,
        None,
        replaced_rulespec=replaced,
        replaced_tests="# The deferred module has no executable cases.\n[]\n",
        canonical_baseline=False,
        finding_text="Cite the actual reason for deferring the sample amount.\n",
        signed=True,
        setup=setup,
        validate=validate,
    )

    # A deferral-only module replaced by another deferral-only module is a new
    # signing of a zero-rule module: refused (owner decision 2026-12-09).
    assert attempt.exit_code == 1, attempt.run.outcome
    assert attempt.run.outcome["status"] == "apply_blocked_deferred_only"
    assert attempt.run.outcome["apply_error"].startswith(
        "[admission:zero-rule-module/deferred-only]"
    )
    assert attempt.target.read_text() == replaced
    # The reviewer-flagged module stays live: the finding is recorded as open.
    finding = attempt.run.outcome["open_finding"]
    assert finding["kind"] == "review-finding:zero-rule-replacement-refused"
    assert finding["module"] == RELATIVE_OUTPUT.as_posix()
    assert finding["refusal"] == attempt.run.outcome["apply_error"]
    assert finding["flagged_module_stays_live"] is True
    [record] = finding["review_findings"]
    assert record["text"] == (
        "Cite the actual reason for deferring the sample amount.\n"
    )
    assert record["truncated"] is False


@pytest.fixture
def fallback_deferred_replacement(tmp_path):
    candidate = yaml.safe_load(BASE_RULESPEC)
    candidate["module"].update(
        status="deferred",
        deferred_outputs=[
            {
                "output": f"us:{RELATIVE_OUTPUT.with_suffix('')}#{rule['name']}",
                "reason": "The cited source does not provide the amount.",
            }
            for rule in candidate["rules"]
        ],
    )
    candidate["rules"] = []
    retained_tests = """\
- name: sample
  period: {period_kind: tax_year, start: '2026-01-01', end: '2026-12-31'}
  output:
    sample_amount: 12
"""
    parameter = {
        "name": "sample_amount",
        "versions": [
            {
                "effective_from": "2026-01-01",
                "values": {"0": {"kind": "integer", "value": "12"}},
            }
        ],
    }
    pipeline = cli.ValidatorPipeline(
        policy_repo_path=tmp_path / "rulespec-us",
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )

    def validate(path, *, skip_reviewers, retained_output_resolves=True):
        cases = yaml.safe_load(path.with_suffix(".test.yaml").read_bytes())
        parameters = [parameter] if retained_output_resolves else []
        issues = pipeline._run_rulespec_test_cases(
            rules_file=path,
            compiled_path=path.with_suffix(".json"),
            compiled_payload={"program": {"parameters": parameters}},
            cases=cases,
        )
        ci = validator_pipeline.ValidationResult("ci", not issues, issues=issues)
        return SimpleNamespace(all_passed=ci.passed, results={"ci": ci})

    return SimpleNamespace(
        rulespec=yaml.safe_dump(candidate),
        tests=retained_tests,
        validate=validate,
        parameter_rule={"kind": "parameter", "dtype": "Money", **parameter},
    )


@pytest.mark.parametrize(
    ("generated_tests", "retained_output_resolves", "status"),
    [
        (None, False, "apply_blocked_validation"),
        # A replacement that leaves the module with zero rules does not land
        # (owner decision 2026-12-09).
        (None, True, "apply_blocked_deferred_only"),
        ("[]\n", False, "apply_blocked_deferred_only"),
    ],
    ids=["unresolved-case", "runnable-case", "explicit-empty-suite"],
)
def test_fallback_deferred_replacement_preserves_executable_companion(
    run_encode_apply,
    fallback_deferred_replacement,
    generated_tests,
    retained_output_resolves,
    status,
):
    replacement = fallback_deferred_replacement

    def validate(path, *, skip_reviewers):
        return replacement.validate(
            path,
            skip_reviewers=skip_reviewers,
            retained_output_resolves=retained_output_resolves,
        )

    attempt = run_encode_apply(
        replacement.rulespec,
        generated_tests,
        replaced_rulespec=BASE_RULESPEC,
        replaced_tests=replacement.tests,
        canonical_baseline=False,
        finding=not retained_output_resolves,
        signed=True,
        validate=validate,
    )

    outcome = attempt.run.outcome
    assert outcome["status"] == status, outcome
    assert attempt.target.with_suffix(".test.yaml").read_text() == replacement.tests
    if status == "apply_blocked_validation":
        assert "output `sample_amount` is not a compiled" in outcome["apply_error"]
    else:
        assert outcome["apply_error"].startswith(
            "[admission:zero-rule-module/deferred-only]"
        )
    if status == "apply_blocked_deferred_only" and not retained_output_resolves:
        # Refused with a reviewer finding: the finding stays open.
        assert outcome["open_finding"]["module"] == RELATIVE_OUTPUT.as_posix()
    else:
        # No reviewer finding (or not refused for zero rules): none recorded.
        assert "open_finding" not in outcome
    attempt.apply.assert_not_called()
    assert attempt.target.read_text() == BASE_RULESPEC


def test_retained_companion_changed_during_overlay_validation_blocks_signing(
    run_encode_apply, fallback_deferred_replacement, monkeypatch, tmp_path
):
    replacement = fallback_deferred_replacement
    live = (tmp_path / "rulespec-us" / "us" / RELATIVE_OUTPUT).with_suffix(".test.yaml")
    changed_tests = replacement.tests.replace("sample_amount: 12", "sample_amount: 13")

    def validate(path, *, skip_reviewers):
        live.write_text(changed_tests, encoding="utf-8")
        assert path.with_suffix(".test.yaml").read_text() == replacement.tests
        result = replacement.validate(path, skip_reviewers=skip_reviewers)
        assert result.all_passed
        return result

    sign = Mock(wraps=TEST_APPLY_SIGNING_BROKER.apply_ed25519_sign)
    monkeypatch.setattr(TEST_APPLY_SIGNING_BROKER, "apply_ed25519_sign", sign)
    attempt = run_encode_apply(
        replacement.rulespec,
        None,
        replaced_rulespec=BASE_RULESPEC,
        replaced_tests=replacement.tests,
        canonical_baseline=False,
        finding=False,
        signed=True,
        validate=validate,
    )

    sign.assert_not_called()
    assert attempt.exit_code == 1, attempt.run.outcome
    assert attempt.run.outcome["status"] == "apply_blocked_validation"
    assert "Retained companion test changed" in attempt.run.outcome["apply_error"]
    assert attempt.target.read_text() == BASE_RULESPEC
    assert live.read_text() == changed_tests


def test_required_review_binds_the_validated_retained_companion(
    run_encode_apply, fallback_deferred_replacement, monkeypatch
):
    # A candidate that keeps one rule (sample_amount, as a parameter) and
    # defers the other: it can land (a zero-rule fallback cannot).
    replacement = fallback_deferred_replacement
    candidate = yaml.safe_load(replacement.rulespec)
    candidate["rules"] = [replacement.parameter_rule]
    candidate["module"]["deferred_outputs"] = [
        record
        for record in candidate["module"]["deferred_outputs"]
        if not record["output"].endswith("#sample_amount")
    ]
    rulespec = yaml.safe_dump(candidate)
    validated = []
    reviewed = []

    def validate(path, *, skip_reviewers):
        validated.append(
            (path.read_bytes(), path.with_suffix(".test.yaml").read_bytes())
        )
        result = replacement.validate(path, skip_reviewers=skip_reviewers)
        assert result.all_passed
        return result

    def review(path, *, review_source, cwd):
        pair = (path.read_bytes(), path.with_suffix(".test.yaml").read_bytes())
        reviewed.append(pair)
        return validator_pipeline.ValidationResult(
            validator_name="generalist-reviewer",
            passed=True,
            score=9.0,
            prompt_sha256="b" * 64,
            details={
                "review_evidence": _review_evidence(
                    *pair, review_source.text.encode(), passed=True
                )
            },
        )

    monkeypatch.setattr(validator_pipeline, "run_generalist_review", review)
    monkeypatch.setattr(cli, "_target_admits_generalist_review_record", lambda _: True)
    attempt = run_encode_apply(
        rulespec,
        None,
        replaced_rulespec=BASE_RULESPEC,
        replaced_tests=replacement.tests,
        canonical_baseline=False,
        finding=False,
        signed=True,
        require_review=True,
        validate=validate,
    )

    outcome = attempt.run.outcome
    assert outcome["status"] == "apply_applied", outcome
    [(module, companion)] = reviewed
    assert reviewed == validated[-1:]
    assert module == attempt.target.read_bytes()
    live = attempt.target.with_suffix(".test.yaml")
    assert companion == replacement.tests.encode() == live.read_bytes()
    assert str(live) not in outcome["applied_files"]

    checkout = attempt.policy_root.parent
    relative = attempt.target.relative_to(checkout)
    manifest = json.loads(
        (
            checkout / ".axiom/encoding-manifests" / relative.with_suffix(".json")
        ).read_bytes()
    )
    record = outcome["generalist_review"]
    assert record == manifest["generalist_review"]
    assert record["status"] == "passed"
    assert record["required"] is True
    for field, raw in (("rulespec_sha256", module), ("test_sha256", companion)):
        assert record["reviewed"][field] == hashlib.sha256(raw).hexdigest()
        assert record["applied"][field] == record["reviewed"][field]
    assert {
        "path": live.relative_to(checkout).as_posix(),
        "sha256": record["applied"]["test_sha256"],
    } in manifest["applied_files"]


@pytest.mark.parametrize("change", ["human-ruling", "summary-only"])
def test_finding_allows_a_module_metadata_repair(run_encode_apply, change):
    replaced = yaml.safe_load(BASE_RULESPEC)
    if change == "human-ruling":
        replaced["module"]["interpretations"] = [
            {
                "id": "amount-definition",
                "question": "Which amount does the rule use?",
                "texts": [
                    {
                        "corpus_citation_path": CITATION_PATH,
                        "excerpt": "The sample amount is twelve.",
                    }
                ],
                "reading": "The amount is twelve.",
                "alternatives": [{"id": "other-amount", "reading": "Use eight."}],
                "basis": "The rule expressly states the amount.",
                "status": "open",
                "affects": ["sample_amount"],
            }
        ]
        ruling = {
            "by": "Example Review Board",
            "date": "2026-01-01",
            "record": "https://example.org/issues/12",
        }
        candidate = yaml.safe_load(yaml.safe_dump(replaced))
        candidate["module"]["interpretations"][0].update(status="ruled", ruling=ruling)
        finding = "Record the supplied human ruling.\n" + yaml.safe_dump(ruling)
    else:
        replaced["module"]["summary"] = "Calculates the monthly amount."
        candidate = yaml.safe_load(yaml.safe_dump(replaced))
        candidate["module"]["summary"] = "Calculates the annual amount."
        finding = "Correct the summary to say annual instead of monthly.\n"

    attempt = run_encode_apply(
        yaml.safe_dump(candidate),
        BASE_CASES,
        replaced_rulespec=yaml.safe_dump(replaced),
        replaced_tests=BASE_CASES,
        finding_text=finding,
    )

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")
    assert attempt.run.outcome["status"] == "apply_applied"
    comparison = attempt.run.outcome["review_finding_noop"]
    assert comparison["baseline_sha256"] != comparison["candidate_sha256"]
    assert comparison["added_deferred_output"] is False
    attempt.apply.assert_called_once()


@pytest.mark.parametrize(
    ("actual_value", "baseline", "candidate", "baseline_passes"),
    [
        (0.0, 0.0, -0.0, True),
        (12, 12, 12.0, True),
        (12, 12, "12.0", True),
        (0.3, 0.3, 0.30000000000000004, True),
        (0.0, 0.0, 1e-19, True),
        (2e-18, 0.0, 1e-18, False),
    ],
    ids=[
        "signed-zero",
        "integer-decimal",
        "quoted-decimal",
        "one-binary64-step",
        "decimal-residue",
        "decimal-residue-repair",
    ],
)
def test_finding_compares_numeric_expectations_to_validated_output(
    run_encode_apply,
    tmp_path,
    monkeypatch,
    actual_value,
    baseline,
    candidate,
    baseline_passes,
):
    pipeline = cli.ValidatorPipeline(
        policy_repo_path=tmp_path / "rulespec-us",
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )
    actual = {
        "kind": "scalar",
        "value": pipeline._rulespec_expected_scalar_value(actual_value),
    }
    rulespec = BASE_RULESPEC.replace("formula: '12'", f"formula: '{actual_value}'")

    def accepts(value):
        return (
            pipeline._compare_rulespec_output(
                case_name="sample",
                output_name="sample_amount",
                expected_value=value,
                actual_output=actual,
            )
            is None
        )

    assert accepts(baseline) is baseline_passes

    def validate(path, *, skip_reviewers):
        companion = path.with_suffix(".test.yaml").read_bytes()
        assert accepts(yaml.safe_load(companion)[0]["output"]["sample_amount"])
        ci = SimpleNamespace(
            companion_actuals=SimpleNamespace(
                companion_sha256=hashlib.sha256(companion).hexdigest(),
                compare_output=pipeline._compare_rulespec_output,
                outputs={(1, "sample_amount"): actual},
            ),
        )
        return SimpleNamespace(all_passed=True, results={"ci": ci})

    def cases(value):
        return yaml.safe_dump(
            [{"name": "sample", "period": 2026, "output": {"sample_amount": value}}]
        )

    sign = Mock(wraps=TEST_APPLY_SIGNING_BROKER.apply_ed25519_sign)
    monkeypatch.setattr(TEST_APPLY_SIGNING_BROKER, "apply_ed25519_sign", sign)
    attempt = run_encode_apply(
        rulespec,
        cases(candidate),
        replaced_rulespec=rulespec,
        replaced_tests=cases(baseline),
        signed=True,
        validate=validate,
    )

    assert attempt.exit_code == (1 if baseline_passes else 0), attempt.run.outcome
    comparison = attempt.run.outcome["review_finding_noop"]
    assert (comparison["baseline_sha256"] == comparison["candidate_sha256"]) is (
        baseline_passes
    )
    if baseline_passes:
        assert attempt.run.outcome["status"] == "apply_blocked_validation"
        assert attempt.run.outcome["apply_error"].startswith(PREFIX)
        attempt.apply.assert_not_called()
        sign.assert_not_called()
    else:
        assert attempt.run.outcome["status"] == "apply_applied"
        attempt.apply.assert_called_once()
        sign.assert_called_once()


@given(
    actual_units=st.integers(-100, 100),
    baseline_offset=st.integers(-20, 20),
    candidate_offset=st.integers(-9, 9),
    quoted=st.booleans(),
    table=st.booleans(),
)
@settings(max_examples=40, database=None)
def test_numeric_noop_follows_validation_of_the_baseline_expectation(
    actual_units, baseline_offset, candidate_offset, quoted, table
):
    pipeline = cli.ValidatorPipeline(
        policy_repo_path=Path("rulespec-us"),
        axiom_rules_path=Path("axiom-rules-engine"),
        local_corpus_release=None,
        enable_oracles=False,
    )
    scalar = {"kind": "decimal", "value": str(Decimal(actual_units).scaleb(-19))}
    actual = [scalar] if table else scalar

    def expectation(units):
        number = Decimal(units).scaleb(-19)
        value = format(number, "f") if quoted else float(number)
        return [value] if table else value

    def compare(value):
        return pipeline._compare_rulespec_output(
            case_name="sample",
            output_name="sample_amount",
            expected_value=value,
            actual_output=actual,
        )

    def cases(value):
        return yaml.safe_dump(
            [{"name": "sample", "period": 2026, "output": {"sample_amount": value}}]
        ).encode()

    baseline = expectation(actual_units + baseline_offset)
    candidate = expectation(actual_units + candidate_offset)
    assert compare(candidate) is None
    baseline_tests = cases(baseline)
    candidate_tests = cases(candidate)
    rulespec = BASE_RULESPEC.encode()
    actuals = validator_pipeline.RuleSpecCompanionActuals(
        companion_sha256=hashlib.sha256(candidate_tests).hexdigest(),
        compare_output=pipeline._compare_rulespec_output,
        outputs={(1, "sample_amount"): actual},
    )

    record, issue = review_finding_noop(
        (rulespec, baseline_tests),
        (rulespec, candidate_tests),
        module_path=RELATIVE_OUTPUT.as_posix(),
        companion_actuals=actuals,
    )

    both_pass = compare(baseline) is None
    assert (issue is not None) is both_pass
    assert (record["baseline_sha256"] == record["candidate_sha256"]) is both_pass


def test_final_ci_captures_typed_numeric_companion_output(real_engine, tmp_path):
    checkout = tmp_path.resolve() / "rulespec-us"
    policy_root = checkout / "us"
    module = policy_root / "policies/example/sample.yaml"
    module.parent.mkdir(parents=True)
    release = _bind_test_corpus_release(
        checkout,
        tmp_path / "axiom-corpus",
        citation_path=CITATION_PATH,
        body="The sample amount is 12.",
    )
    payload = yaml.safe_load(BASE_RULESPEC)
    payload["module"]["source_verification"].pop("source_sha256")
    payload["rules"] = [{**payload["rules"][0], "dtype": "Integer", "period": "Month"}]
    module.write_text(yaml.safe_dump(payload))
    output_name = "us:policies/example/sample#sample_amount"
    companion = module.with_suffix(".test.yaml")
    companion.write_text(
        yaml.safe_dump(
            [{"name": "sample", "period": "2026-01", "output": {output_name: "12.0"}}]
        )
    )
    pipeline = cli.ValidatorPipeline(
        policy_repo_path=policy_root,
        axiom_rules_path=real_engine.root,
        local_corpus_release=release,
        enable_oracles=False,
        enforce_repository_layout=False,
        capture_companion_actuals_for=module,
    )

    ci = pipeline._run_ci(module)

    assert ci.passed, ci.issues
    actuals = ci.companion_actuals
    assert (
        actuals.companion_sha256 == hashlib.sha256(companion.read_bytes()).hexdigest()
    )
    actual = actuals.outputs[1, output_name]
    assert actual["kind"] == "scalar"
    assert actual["value"]["kind"] in {"integer", "decimal"}
    assert Decimal(str(actual["value"]["value"])) == 12


@pytest.mark.parametrize("replacement", [False, True], ids=["fresh", "no-finding"])
def test_finding_check_requires_both_finding_and_replacement(
    run_encode_apply, replacement
):
    attempt = run_encode_apply(
        BASE_RULESPEC,
        BASE_CASES,
        replaced_rulespec=BASE_RULESPEC if replacement else None,
        replaced_tests=BASE_CASES if replacement else None,
        finding=not replacement,
    )

    assert attempt.exit_code == 0
    assert "review_finding_noop" not in attempt.run.outcome
    attempt.apply.assert_called_once()


@pytest.mark.parametrize(
    ("replaced_tests", "generated_tests"),
    [(None, "[]\n"), (BASE_CASES, BASE_CASES), (BASE_CASES, None)],
    ids=["missing-tests", "existing-tests", "retained-tests"],
)
def test_finding_compares_the_captured_unmanifested_replacement(
    run_encode_apply, replaced_tests, generated_tests
):
    def validate(_result, *, policy_repo_path, **_kwargs):
        # A later change to the live module cannot replace the initial comparison pair.
        (policy_repo_path / RELATIVE_OUTPUT).write_text(
            BASE_RULESPEC.replace("formula: '12'", "formula: '14'"), encoding="utf-8"
        )
        return True, [], {}

    attempt = run_encode_apply(
        BASE_RULESPEC,
        generated_tests,
        replaced_rulespec=BASE_RULESPEC,
        replaced_tests=replaced_tests,
        canonical_baseline=False,
        validate=validate,
    )

    assert attempt.generate.call_args.kwargs["validation_retry_candidate"] is None
    assert attempt.exit_code == 1
    assert attempt.run.outcome["apply_error"].startswith(PREFIX)
    attempt.apply.assert_not_called()


def test_finding_noop_feedback_survives_retries_until_exhaustion(run_encode_apply):
    attempt = run_encode_apply(
        BASE_RULESPEC,
        BASE_CASES,
        replaced_rulespec=BASE_RULESPEC,
        replaced_tests=BASE_CASES,
        retry=True,
    )

    assert attempt.exit_code == 1
    outcome = attempt.run.outcome
    assert outcome["status"] == "apply_blocked_validation"
    assert outcome["final_success"] is False
    detail = outcome["apply_error"]
    calls = [call.kwargs for call in attempt.generate.call_args_list]
    assert [call["runner_specs"][0] for call in calls] == [
        "codex:first-model",
        "codex:escalated-model",
        "codex:escalated-model",
    ]
    assert calls[0]["validation_retry_candidate"].context_role == "replacement_baseline"
    for call in calls[1:]:
        assert call["validation_retry_candidate"].context_role == "rejected"
        assert detail in call["validation_retry_feedback"]
    assert [iteration.success for iteration in attempt.run.iterations] == [
        False,
        False,
        False,
    ]
    attempt.apply.assert_not_called()
    attempt.signer.apply_ed25519_sign.assert_not_called()


def test_the_apply_review_reads_the_text_around_the_unit_and_its_entries(
    run_encode_apply, monkeypatch
):
    body = "authoritative test source"
    list_of(monkeypatch, entry(CITATION_PATH, body, "test source"))
    shown = []

    def review(path, *, review_source, cwd):
        shown.append(review_source)
        return validator_pipeline.ValidationResult(
            validator_name="generalist-reviewer", passed=False, score=3.0
        )

    monkeypatch.setattr(validator_pipeline, "run_generalist_review", review)
    with stub_surrounding_context():
        attempt = run_encode_apply(
            _rulespec_with_summary("One. Two.", changed=True),
            BASE_CASES,
            replaced_rulespec=_rulespec_with_summary("One.\n\nTwo."),
            replaced_tests=BASE_CASES,
            canonical_baseline=True,
            finding=True,
            signed=True,
            require_review=True,
        )
    assert attempt.run.outcome["summary_whitespace_restored"] is True
    [source] = shown
    text = ancestor_text_of(CITATION_PATH)
    assert text in source.single_call_context()
    assert text not in source.text
    [place] = places(source.single_call_context())
    assert place["reviewer_must_verify"] == [f"Is it a class of {CITATION_PATH}?"]


def _rulespec_with_summary(summary, *, changed=False):
    payload = yaml.safe_load(BASE_RULESPEC)
    if summary is not None:
        payload["module"]["summary"] = summary
    if changed:
        payload["rules"][0]["versions"][0]["formula"] = "14"
    return yaml.safe_dump(payload, sort_keys=False)


@pytest.mark.parametrize(
    ("baseline", "candidate", "canonical_baseline"),
    [
        (
            "First paragraph.\n\nSecond paragraph.",
            "First paragraph. Second paragraph.",
            True,
        ),
        (
            "First paragraph.\nSecond paragraph.",
            "First paragraph. Second paragraph.",
            False,
        ),
        (
            " \tFirst paragraph.\r\n\u00a0Second paragraph.\n",
            "First paragraph. Second paragraph.",
            True,
        ),
    ],
    ids=["blank-line", "single-newline-captured-pair", "mixed-whitespace"],
)
def test_replacement_restores_summary_whitespace(
    run_encode_apply, capsys, baseline, candidate, canonical_baseline
):
    attempt = run_encode_apply(
        _rulespec_with_summary(candidate, changed=True),
        BASE_CASES,
        replaced_rulespec=_rulespec_with_summary(baseline),
        replaced_tests=BASE_CASES,
        canonical_baseline=canonical_baseline,
        finding=canonical_baseline,
        signed=True,
    )

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")
    payload = yaml.safe_load(attempt.target.read_bytes())
    assert payload["module"]["summary"] == baseline
    assert payload["rules"][0]["versions"][0]["formula"] == "14"
    assert attempt.run.outcome["summary_whitespace_restored"] is True
    assert capsys.readouterr().out.count("  apply=summary_whitespace_restored\n") == 1


@pytest.mark.parametrize(
    ("replacement", "baseline", "candidate"),
    [
        (
            True,
            "First paragraph.\n\nSecond paragraph.",
            "First paragraph. New paragraph.",
        ),
        (False, None, "First paragraph. Second paragraph."),
        (True, None, "First paragraph. Second paragraph."),
        (True, "First paragraph.\nSecond paragraph.", None),
        (True, 42, "First paragraph. Second paragraph."),
        (True, "First paragraph.\nSecond paragraph.", 42),
        (
            True,
            "First paragraph. Second paragraph.",
            "First paragraph. Second paragraph.",
        ),
    ],
    ids=[
        "words-changed",
        "fresh",
        "baseline-missing",
        "candidate-missing",
        "baseline-non-string",
        "candidate-non-string",
        "identical",
    ],
)
def test_apply_leaves_other_summary_untouched(
    run_encode_apply, capsys, replacement, baseline, candidate
):
    attempt = run_encode_apply(
        _rulespec_with_summary(candidate, changed=True),
        BASE_CASES,
        replaced_rulespec=_rulespec_with_summary(baseline) if replacement else None,
        replaced_tests=BASE_CASES if replacement else None,
        finding=False,
        signed=True,
    )

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")
    module = yaml.safe_load(attempt.target.read_bytes())["module"]
    assert {key: module[key] for key in ("summary",) if key in module} == (
        {"summary": candidate} if candidate is not None else {}
    )
    assert attempt.run.outcome["summary_whitespace_restored"] is False
    assert "apply=summary_whitespace_restored" not in capsys.readouterr().out


def test_replacement_manifest_binds_the_restored_summary(run_encode_apply):
    baseline = "First paragraph.\n\nSecond paragraph."
    candidate = "First paragraph. Second paragraph."
    validated_summaries = []

    def validate(path, *, skip_reviewers):
        validated_summaries.append(
            yaml.safe_load(path.read_bytes())["module"]["summary"]
        )
        return SimpleNamespace(all_passed=True, results={})

    attempt = run_encode_apply(
        _rulespec_with_summary(candidate, changed=True),
        BASE_CASES,
        replaced_rulespec=_rulespec_with_summary(baseline),
        replaced_tests=BASE_CASES,
        finding=False,
        signed=True,
        validate=validate,
    )

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")
    written = attempt.target.read_bytes()
    checkout = attempt.policy_root.parent
    relative = attempt.target.relative_to(checkout)
    manifest = json.loads(
        (
            checkout / ".axiom/encoding-manifests" / relative.with_suffix(".json")
        ).read_bytes()
    )
    assert {
        "path": relative.as_posix(),
        "sha256": hashlib.sha256(written).hexdigest(),
    } in manifest["applied_files"]
    assert (
        cli._applied_encoding_manifest_signature_issue(manifest, attempt.signer) is None
    )
    assert yaml.safe_load(written)["module"]["summary"] == baseline
    assert validated_summaries == [candidate, baseline]


@pytest.mark.parametrize("passed", [True, False], ids=["passes", "fails"])
def test_required_review_binds_the_restored_summary(
    run_encode_apply, monkeypatch, passed
):
    baseline = "First paragraph.\n\nSecond paragraph."
    collapsed = "First paragraph. Second paragraph."
    reviewed = []

    def review(path, *, review_source, cwd):
        module, companion = (
            path.read_bytes(),
            path.with_suffix(".test.yaml").read_bytes(),
        )
        reviewed.append((module, companion))
        return validator_pipeline.ValidationResult(
            validator_name="generalist-reviewer",
            passed=passed,
            score=9.0 if passed else 3.0,
            prompt_sha256="b" * 64,
            details={
                "review_evidence": _review_evidence(
                    module, companion, review_source.text.encode(), passed=passed
                )
            },
        )

    monkeypatch.setattr(validator_pipeline, "run_generalist_review", review)
    attempt = run_encode_apply(
        _rulespec_with_summary(collapsed, changed=True),
        BASE_CASES,
        replaced_rulespec=_rulespec_with_summary(baseline),
        replaced_tests=BASE_CASES,
        signed=True,
        require_review=True,
    )

    outcome = attempt.run.outcome
    assert outcome["status"] == (
        "apply_applied" if passed else "apply_blocked_review"
    ), outcome
    assert outcome["generalist_review"]["status"] == ("passed" if passed else "failed")
    [(module, companion)] = reviewed
    payload = yaml.safe_load(module)
    assert payload["module"]["summary"] == baseline
    assert payload["rules"][0]["versions"][0]["formula"] == "14"
    if passed:
        attempt.apply.assert_called_once()
        assert attempt.target.read_bytes() == module
        assert attempt.target.with_suffix(".test.yaml").read_bytes() == companion
    else:
        attempt.apply.assert_not_called()


@pytest.mark.parametrize("companion", [False, True], ids=["module", "companion"])
def test_review_finding_refuses_bytes_swapped_during_plan_capture(
    run_encode_apply, monkeypatch, companion
):
    original_plan = cli._planned_apply_file_bytes
    captures = []

    def capture_plan(output_file, **kwargs):
        artifact = output_file.with_suffix(".test.yaml") if companion else output_file
        original = artifact.read_bytes()
        captures.append(original)
        if len(captures) > 1:
            return original_plan(output_file, **kwargs)
        payload = yaml.safe_load(original)
        if companion:
            payload[0]["output"]["sample_amount"] = 14
        else:
            payload["rules"][0]["versions"][0]["formula"] = "14"
        artifact.write_text(yaml.safe_dump(payload))
        try:
            return original_plan(output_file, **kwargs)
        finally:
            artifact.write_bytes(original)

    sign_manifest = Mock(wraps=cli._stage_signed_apply_manifest)
    monkeypatch.setattr(cli, "_planned_apply_file_bytes", capture_plan)
    monkeypatch.setattr(cli, "_stage_signed_apply_manifest", sign_manifest)
    attempt = run_encode_apply(
        BASE_RULESPEC,
        BASE_CASES,
        replaced_rulespec=BASE_RULESPEC,
        replaced_tests=BASE_CASES,
        signed=True,
    )

    assert captures
    assert attempt.exit_code == 1, attempt.run.outcome
    assert attempt.run.outcome["status"] == "apply_blocked_validation"
    assert "planned bytes do not match" in attempt.run.outcome["apply_error"]
    sign_manifest.assert_not_called()
    assert attempt.target.read_text() == BASE_RULESPEC


@given(companion=st.booleans(), suffix=st.binary(min_size=1))
def test_review_finding_plan_accepts_only_snapshot_bound_bytes(companion, suffix):
    output_path = RELATIVE_OUTPUT
    companion_path = output_path.with_suffix(".test.yaml")
    output, tests = BASE_RULESPEC.encode(), BASE_CASES.encode()
    result = SimpleNamespace()
    setattr(
        result,
        cli._APPLY_VALIDATION_SNAPSHOT_ATTR,
        _validation_file_bindings(output, tests),
    )
    plan = {output_path: output, companion_path: tests}
    with patch.object(cli, "_planned_apply_file_bytes", return_value=(plan, False)):
        kwargs = {
            "output_file": output_path,
            "relative_output": output_path,
            "supplemental_files": {},
        }
        bound, _ = cli._snapshot_bound_apply_plan(result, **kwargs)
        assert bound == plan

        plan[companion_path if companion else output_path] += suffix
        with pytest.raises(RuntimeError, match="planned bytes do not match"):
            cli._snapshot_bound_apply_plan(result, **kwargs)


def test_empty_companion_plan_uses_captured_rulespec_bytes(tmp_path, monkeypatch):
    output = tmp_path / "generated.yaml"
    output.write_text(BASE_RULESPEC)
    original_read_text = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == output:
            return "module: {status: deferred, deferred_outputs: [amount]}\nrules: []\n"
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    plan, wrote_empty = cli._planned_apply_file_bytes(
        output, relative_output=RELATIVE_OUTPUT, supplemental_files={}
    )

    assert plan == {RELATIVE_OUTPUT: BASE_RULESPEC.encode()}
    assert not wrote_empty


def test_review_finding_refuses_primary_swapped_during_overlay_staging(
    run_encode_apply, tmp_path, monkeypatch
):
    rulespec = BASE_RULESPEC.replace("formula: '12'", "formula: '0.0'")
    generated_root = tmp_path / "out"
    copy2 = cli.shutil.copy2
    staged_actuals = []

    def copy_with_transient_formula(source, destination, **kwargs):
        source = Path(source)
        if (
            not source.is_relative_to(generated_root)
            or source.name != RELATIVE_OUTPUT.name
        ):
            return copy2(source, destination, **kwargs)
        original = source.read_bytes()
        payload = yaml.safe_load(original)
        version = payload["rules"][0]["versions"][0]
        assert version["formula"] == "0.0"
        version["formula"] = "2e-18"
        source.write_text(yaml.safe_dump(payload))
        try:
            return copy2(source, destination, **kwargs)
        finally:
            source.write_bytes(original)

    pipeline = cli.ValidatorPipeline(
        policy_repo_path=tmp_path / "rulespec-us",
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )

    def validate(path, *, skip_reviewers):
        rule = yaml.safe_load(path.read_bytes())["rules"][0]
        value = float(rule["versions"][0]["formula"])
        staged_actuals.append(value)
        companion = path.with_suffix(".test.yaml").read_bytes()
        case = yaml.safe_load(companion)[0]
        actual = {
            "kind": "scalar",
            "value": pipeline._rulespec_expected_scalar_value(value),
        }
        assert (
            pipeline._compare_rulespec_output(
                case_name=case["name"],
                output_name="sample_amount",
                expected_value=case["output"]["sample_amount"],
                actual_output=actual,
            )
            is None
        )
        actuals = validator_pipeline.RuleSpecCompanionActuals(
            companion_sha256=hashlib.sha256(companion).hexdigest(),
            compare_output=pipeline._compare_rulespec_output,
            outputs={(1, "sample_amount"): actual},
        )
        return SimpleNamespace(
            all_passed=True, results={"ci": SimpleNamespace(companion_actuals=actuals)}
        )

    def cases(value):
        return yaml.safe_dump(
            [{"name": "sample", "period": 2026, "output": {"sample_amount": value}}]
        )

    sign_manifest = Mock(wraps=cli._stage_signed_apply_manifest)
    monkeypatch.setattr(cli.shutil, "copy2", copy_with_transient_formula)
    monkeypatch.setattr(cli, "_stage_signed_apply_manifest", sign_manifest)
    attempt = run_encode_apply(
        rulespec,
        cases(1e-18),
        replaced_rulespec=rulespec,
        replaced_tests=cases(0.0),
        signed=True,
        validate=validate,
    )

    assert staged_actuals == [2e-18]
    assert attempt.exit_code == 1, attempt.run.outcome
    assert attempt.run.outcome["status"] == "apply_blocked_validation"
    assert "planned bytes do not match" in attempt.run.outcome["apply_error"]
    sign_manifest.assert_not_called()
    attempt.apply.assert_not_called()
    assert attempt.target.read_text() == rulespec
    assert attempt.target.with_suffix(".test.yaml").read_text() == cases(0.0)


@pytest.mark.parametrize("final_deferred", [True, False], ids=["add", "omit"])
def test_empty_companion_plan_uses_snapshot_bound_supplemental_primary(
    tmp_path, final_deferred
):
    deferred = "module: {status: deferred, deferred_outputs: [amount]}\nrules: []\n"
    primary, transient = (
        (deferred, BASE_RULESPEC) if final_deferred else (BASE_RULESPEC, deferred)
    )
    output = tmp_path / "generated.yaml"
    output.write_text(transient)
    supplemental = {RELATIVE_OUTPUT: primary}
    snapshot = _validation_file_bindings(
        ("# before summary restoration\n" + primary).encode(), None, supplemental
    )
    result = SimpleNamespace()
    setattr(result, cli._APPLY_VALIDATION_SNAPSHOT_ATTR, snapshot)

    plan, wrote_empty = cli._snapshot_bound_apply_plan(
        result,
        output_file=output,
        relative_output=RELATIVE_OUTPUT,
        supplemental_files=supplemental,
    )

    expected = {RELATIVE_OUTPUT: primary.encode()}
    if final_deferred:
        expected[RELATIVE_OUTPUT.with_suffix(".test.yaml")] = (
            cli.EMPTY_DEFERRED_COMPANION_TEST
        )
    assert plan == expected
    assert wrote_empty is final_deferred
