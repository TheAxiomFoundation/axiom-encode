"""Encode apply uses the final compiled input catalog before signing."""

import shutil
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom_encode import cli
from axiom_encode.harness.validator_pipeline import (
    PipelineResult,
    ValidationResult,
    ValidatorPipeline,
)
from tests.test_encode_review_finding_apply import (
    CITATION_PATH,
)
from tests.test_encode_review_finding_apply import (
    run_encode_apply as _run_encode_apply,
)

RELATIVE_TARGET = Path("statutes/26/1/j/2.yaml")
RELATIVE_CONSUMER = Path("statutes/26/1/consumer.yaml")
ANCHOR = "us:statutes/26/1/j/2"
OLD_FUEL_REF = f"{ANCHOR}#input.old_fuel_flag"
PREFIX = "[rulespec:unread-input]"
run_encode_apply = _run_encode_apply


def _rulespec(formula, *, old_fuel=None):
    inputs = [
        {
            "name": "heat_requested",
            "entity": "Household",
            "dtype": "Judgment",
            "period": "Month",
            "description": "Whether the household asks for fuel in the month.",
        }
    ]
    if old_fuel == "declare":
        inputs.append({**inputs[0], "name": "old_fuel_flag"})
    if old_fuel == "remove":
        inputs.append({"name": "old_fuel_flag", "repair_remove": True})
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "source_verification": {"corpus_citation_path": CITATION_PATH},
            },
            "inputs": inputs,
            "rules": [
                {
                    "name": "fuel_allowance_eligible",
                    "kind": "derived",
                    "entity": "Household",
                    "dtype": "Judgment",
                    "period": "Month",
                    "versions": [{"effective_from": "2024-01-01", "formula": formula}],
                },
            ],
        }
    )


def _tests(*, old_fuel=False):
    inputs = {f"{ANCHOR}#input.heat_requested": False}
    if old_fuel:
        inputs[OLD_FUEL_REF] = True
    return yaml.safe_dump(
        [
            {
                "name": "heat_not_requested",
                "period": "2026-01",
                "input": inputs,
                "output": {f"{ANCHOR}#fuel_allowance_eligible": False},
            }
        ]
    )


def _catalog_entry(name, anchor=ANCHOR):
    request_name = f"{anchor}#input.{name}"
    return {
        "slot": name,
        "canonical_request_name": request_name,
        "request_names": [request_name],
    }


def _validation(catalog):
    compile_result = ValidationResult(
        "compile", True, details={"input_catalog": catalog}
    )
    return PipelineResult({"compile": compile_result}, 0, True)


def _compiled_overlay(*, extra_entries=(), repair_test=False):
    def validate(result, **kwargs):
        output = Path(result.output_file)
        if observer := kwargs.get("validation_observer"):
            catalog = [_catalog_entry("heat_requested"), *extra_entries]
            observer([(output, _validation(catalog))])
        if repair_test and OLD_FUEL_REF in output.with_suffix(".test.yaml").read_text():
            return (
                False,
                [f"input `{OLD_FUEL_REF}` does not resolve to an input slot"],
                {},
            )
        return True, [], {}

    return validate


def _assert_blocked(result):
    assert result.exit_code == 1, result.run.outcome
    assert result.run.outcome["status"] == "apply_blocked_validation"
    assert result.run.outcome["final_success"] is False
    assert result.run.outcome.get("unread_inputs") == ["old_fuel_flag"], (
        result.run.outcome
    )
    result.apply.assert_not_called()
    result.signer.apply_ed25519_sign.assert_not_called()


@pytest.mark.parametrize("replacement", [True, False], ids=["replacement", "fresh"])
def test_unread_input_blocks_generated_apply(run_encode_apply, capsys, replacement):
    result = run_encode_apply(
        _rulespec("heat_requested", old_fuel=None if replacement else "declare"),
        _tests(),
        replaced_rulespec=(
            _rulespec("heat_requested and old_fuel_flag", old_fuel="declare")
            if replacement
            else None
        ),
        replaced_tests=_tests(old_fuel=True) if replacement else None,
        finding=False,
        validate=_compiled_overlay(),
    )

    _assert_blocked(result)
    detail = result.run.outcome["apply_error"]
    assert detail.startswith(PREFIX)
    for text in ("old_fuel_flag", "repair_remove: true", "companion", "read"):
        assert text in detail
    assert f"apply=blocked_validation:{PREFIX}" in capsys.readouterr().out


def test_declared_unread_input_still_blocks_after_case_repair(run_encode_apply):
    result = run_encode_apply(
        _rulespec("heat_requested"),
        _tests(old_fuel=True),
        replaced_rulespec=_rulespec(
            "heat_requested and old_fuel_flag", old_fuel="declare"
        ),
        replaced_tests=_tests(old_fuel=True),
        finding=False,
        validate=_compiled_overlay(repair_test=True),
    )

    assert result.run.outcome["auto_repaired_invalid_test_inputs"] == [OLD_FUEL_REF]
    _assert_blocked(result)


def test_unread_input_gate_reads_the_final_overlay_pair(run_encode_apply, tmp_path):
    final_rulespec = _rulespec("heat_requested", old_fuel="declare")
    staged_target = tmp_path / "overlay" / "rulespec-us" / "us" / RELATIVE_TARGET
    staged_target.parent.mkdir(parents=True)
    staged_target.write_text(final_rulespec)

    def validate(_result, **kwargs):
        if observer := kwargs.get("validation_observer"):
            observer([(staged_target, _validation([_catalog_entry("heat_requested")]))])
        return True, [], {RELATIVE_TARGET: final_rulespec}

    result = run_encode_apply(
        _rulespec("heat_requested"), _tests(), finding=False, validate=validate
    )

    _assert_blocked(result)


@pytest.mark.parametrize("remove", [True, False], ids=["repair-remove", "all-read"])
def test_apply_with_all_declared_inputs_in_catalog(run_encode_apply, remove):
    baseline = _rulespec("heat_requested and old_fuel_flag", old_fuel="declare")
    result = run_encode_apply(
        _rulespec("heat_requested", old_fuel="remove") if remove else baseline,
        _tests() if remove else _tests(old_fuel=True),
        replaced_rulespec=baseline,
        replaced_tests=_tests(old_fuel=True),
        finding=False,
        validate=_compiled_overlay(
            extra_entries=() if remove else (_catalog_entry("old_fuel_flag"),)
        ),
    )

    assert result.exit_code == 0
    assert result.run.outcome["status"] == "apply_applied"
    assert result.run.outcome["unread_inputs"] == []
    result.apply.assert_called_once()


def test_slot_owned_by_another_module_does_not_cover_the_local_input(run_encode_apply):
    result = run_encode_apply(
        _rulespec("heat_requested", old_fuel="declare"),
        _tests(),
        finding=False,
        validate=_compiled_overlay(
            extra_entries=(_catalog_entry("old_fuel_flag", "us:statutes/other"),)
        ),
    )

    _assert_blocked(result)


def _add_consumer(checkout, jurisdiction, formula="old_fuel_flag", *, input_value=True):
    dependent = checkout / jurisdiction / RELATIVE_CONSUMER
    dependent_anchor = f"{jurisdiction}:{RELATIVE_CONSUMER.with_suffix('').as_posix()}"
    dependent.parent.mkdir(parents=True, exist_ok=True)
    dependent.write_text(
        f"""\
format: rulespec/v1
imports: [{ANCHOR}]
rules:
  - name: uses_fuel_flag
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2024-01-01'
        formula: {formula!r}
"""
    )
    dependent.with_suffix(".test.yaml").write_text(
        yaml.safe_dump(
            [
                {
                    "name": "uses_imported_declaration",
                    "period": "2026-01",
                    "input": {f"{dependent_anchor}#input.old_fuel_flag": input_value},
                    "output": {f"{dependent_anchor}#uses_fuel_flag": True},
                }
            ]
        )
    )


@pytest.mark.parametrize(
    "jurisdiction, apply_target_only",
    [("us", False), ("us-ca", True)],
    ids=["validated-dependent", "target-only-across-jurisdictions"],
)
def test_dependent_can_use_an_imported_input_declaration(
    run_encode_apply, tmp_path, monkeypatch, jurisdiction, apply_target_only
):
    dependent_anchor = f"{jurisdiction}:{RELATIVE_CONSUMER.with_suffix('').as_posix()}"

    def setup(policy_root):
        _add_consumer(policy_root.parent, jurisdiction)

    def validate(result, **kwargs):
        assert kwargs["validate_dependents"] is not apply_target_only
        if observer := kwargs.get("validation_observer"):
            output = Path(result.output_file)
            policy_root = kwargs["policy_repo_path"]
            staged_checkout = tmp_path / "overlay" / policy_root.parent.name
            shutil.copytree(policy_root.parent, staged_checkout)
            staged_root = staged_checkout / policy_root.name
            target = staged_root / RELATIVE_TARGET
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output, target)
            target_input = _catalog_entry("heat_requested")
            dependent = staged_checkout / jurisdiction / RELATIVE_CONSUMER
            dependent_input = _catalog_entry("old_fuel_flag", dependent_anchor)
            dependent_validation = _validation([target_input, dependent_input])
            validations = [(target, _validation([target_input]))]
            if not apply_target_only:
                validations.append((dependent, dependent_validation))

            def compile_check(self, path):
                assert path == dependent
                return dependent_validation.results["compile"]

            monkeypatch.setattr(ValidatorPipeline, "_run_compile_check", compile_check)
            pipeline = ValidatorPipeline(
                policy_repo_path=staged_root,
                axiom_rules_path=kwargs["axiom_rules_path"],
                local_corpus_release=None,
                enable_oracles=False,
            )
            observer(validations, pipeline)
        return True, [], {}

    result = run_encode_apply(
        _rulespec("heat_requested", old_fuel="declare"),
        _tests(),
        finding=False,
        apply_target_only=apply_target_only,
        validate=validate,
        setup=setup,
    )

    assert result.exit_code == 0
    assert result.run.outcome["unread_inputs"] == []
    result.apply.assert_called_once()


@settings(max_examples=20, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(value=st.one_of(st.booleans(), st.none(), st.binary(max_size=8)))
def test_companion_witness_requires_encodable_input(tmp_path, value):
    checkout = tmp_path / "rulespec-us"
    root = checkout / "us"
    target = root / RELATIVE_TARGET
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_rulespec("heat_requested", old_fuel="declare"))
    _add_consumer(checkout, "us", input_value=value)
    dependent = root / RELATIVE_CONSUMER
    dependent_anchor = f"us:{RELATIVE_CONSUMER.with_suffix('').as_posix()}"
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "unused-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )

    witnesses = cli._encode_apply_externally_bound_inputs(
        {"old_fuel_flag"},
        target_file=target,
        target_anchor=ANCHOR,
        validations=[
            (target, _validation([_catalog_entry("heat_requested")])),
            (
                dependent,
                _validation([_catalog_entry("old_fuel_flag", dependent_anchor)]),
            ),
        ],
        overlay_pipeline=pipeline,
    )

    assert witnesses == ({"old_fuel_flag"} if isinstance(value, bool) else set())


@pytest.mark.parametrize(
    "witness", ["compiled", "decoy", "excluded-from-overlay", "null"]
)
def test_target_only_companion_witness(
    run_encode_apply, real_engine, monkeypatch, witness
):
    excluded = witness == "excluded-from-overlay"
    source_checkout = None
    compiled_files = []

    def setup(policy_root):
        nonlocal source_checkout
        source_checkout = policy_root.parent
        formula = "true" if witness == "decoy" else "old_fuel_flag"
        input_value = None if witness == "null" else True
        _add_consumer(source_checkout, "us-ca", formula, input_value=input_value)

    original_compile = ValidatorPipeline._run_compile_check

    def compile_check(self, path):
        compiled = original_compile(self, path)
        compiled_files.append(path)
        assert compiled.passed, compiled.error
        return compiled

    def validate(self, path, *, skip_reviewers):
        assert path.name != RELATIVE_CONSUMER.name
        compiled = self._run_compile_check(path)
        return PipelineResult({"compile": compiled}, 0, True)

    def validate_overlay(result, **kwargs):
        assert not kwargs["validate_dependents"]
        kwargs["axiom_rules_path"] = real_engine.root
        return cli._validate_generated_encoding_in_policy_overlay_with_release(
            result, **kwargs
        )

    monkeypatch.setattr(ValidatorPipeline, "_run_compile_check", compile_check)
    monkeypatch.setattr(ValidatorPipeline, "validate", validate)
    # The test supplies unsigned generation and replaces the apply writer.
    monkeypatch.setattr(
        cli, "_stamp_generated_source_attestation_for_apply", lambda *_args: None
    )
    monkeypatch.setattr(
        cli, "_record_successful_apply_validation", lambda *_args, **_kwargs: None
    )
    result = run_encode_apply(
        _rulespec("heat_requested", old_fuel="declare"),
        _tests(),
        replaced_rulespec=(
            _rulespec("heat_requested and old_fuel_flag", old_fuel="declare")
            if excluded
            else None
        ),
        replaced_tests=_tests(old_fuel=True) if excluded else None,
        finding=False,
        apply_target_only=True,
        validate=validate_overlay,
        setup=setup,
    )

    if witness == "compiled":
        assert result.exit_code == 0, result.run.outcome
        assert result.run.outcome["status"] == "apply_applied"
        assert result.run.outcome["unread_inputs"] == []
        result.apply.assert_called_once()
    else:
        _assert_blocked(result)

    assert all(not path.is_relative_to(source_checkout) for path in compiled_files)
    assert sum(path.name == RELATIVE_CONSUMER.name for path in compiled_files) == (
        0 if excluded else 1
    )


@pytest.mark.parametrize("finding", [False, True], ids=["unread", "with-noop"])
def test_unread_input_feedback_survives_bounded_retries(run_encode_apply, finding):
    baseline = _rulespec("heat_requested", old_fuel="declare")
    result = run_encode_apply(
        baseline,
        _tests(),
        replaced_rulespec=baseline,
        replaced_tests=_tests(),
        finding=finding,
        retry=True,
        validate=_compiled_overlay(),
    )

    _assert_blocked(result)
    calls = result.generate.call_args_list
    assert len(calls) > 1
    assert not calls[0].kwargs["validation_retry_feedback"]
    for call in calls[1:]:
        feedback = call.kwargs["validation_retry_feedback"]
        assert any(
            PREFIX in issue
            and "old_fuel_flag" in issue
            and "repair_remove: true" in issue
            for issue in feedback
        )
        assert (
            any("[review-finding:unaddressed]" in issue for issue in feedback)
            is finding
        )
    assert calls[0].kwargs["runner_specs"] == ["codex:first-model"]
    assert calls[-1].kwargs["runner_specs"] == ["codex:escalated-model"]
    assert result.run.outcome["generation_escalation"]["escalated"] is True


def test_real_compile_check_exposes_read_inputs_with_canonical_owner(
    real_engine, tmp_path
):
    policy_root = tmp_path / "rulespec-us" / "us"
    rules = policy_root / RELATIVE_TARGET
    rules.parent.mkdir(parents=True)
    rules.write_text(_rulespec("heat_requested", old_fuel="declare"))
    pipeline = ValidatorPipeline(
        policy_repo_path=policy_root,
        axiom_rules_path=real_engine.root,
        local_corpus_release=None,
        enable_oracles=False,
    )

    result = pipeline._run_compile_check(rules)

    assert result.passed, result.error
    assert result.details["input_catalog"] == [_catalog_entry("heat_requested")]
