"""A replacement may not drop the strict-proof requirement of the module.

Without ``module.proof_validation.required: true`` the test-input check and the
proof checks of the module's own repository pass over the module. Each path
that installs a replacement is covered: encode, legacy replacement and the
reviewed replacement writer.
"""

from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.encode_apply_checks import (
    proof_requirement_preservation_issues,
    with_proof_requirement,
)
from tests.test_encode_review_finding_apply import (
    BASE_CASES,
    BASE_RULESPEC,
    run_encode_apply,
)
from tests.test_evals import _write_test_corpus_release
from tests.test_execution_overlay_origin import (
    BODY,
    CITATION,
    PIN,
    REL,
    commit,
    replacement_contract,
    staged,
)
from tests.test_reviewed_replacement_promotion import PRIMARY, Writer, git
from tests.test_reviewed_replacement_promotion import module as reviewed_module

__all__ = ["run_encode_apply", "staged"]

DROPPED = "Generated RuleSpec dropped `module.proof_validation.required: true`"
ABSENT = object()
REQUIRED = {"required": True}
WEAKER = [ABSENT, {}, {"required": False}, {"required": "true"}, {"required": 1}, None]


def rulespec(proof=ABSENT, *, formula="12"):
    payload = yaml.safe_load(BASE_RULESPEC)
    if proof is not ABSENT:
        payload["module"]["proof_validation"] = proof
    payload["rules"][0]["versions"][0]["formula"] = formula
    return yaml.safe_dump(payload, sort_keys=False)


def encode(run_encode_apply, base, generated, **kwargs):
    kwargs = {"canonical_baseline": False, "finding": False, "signed": True, **kwargs}
    return run_encode_apply(
        generated,
        BASE_CASES,
        replaced_rulespec=base,
        replaced_tests=BASE_CASES if base is not None else None,
        **kwargs,
    )


@pytest.mark.parametrize("proof", WEAKER)
def test_encode_refuses_a_replacement_without_the_requirement(run_encode_apply, proof):
    base = rulespec(REQUIRED)
    attempt = encode(run_encode_apply, base, rulespec(proof, formula="14"))

    assert attempt.exit_code == 1
    assert DROPPED in attempt.run.outcome["apply_error"]
    attempt.apply.assert_not_called()
    assert attempt.target.read_text() == base


def test_the_refusal_also_reports_every_other_defect(run_encode_apply):
    # A refusal before validation hid these. The attempt then looked like the
    # one with the fewest defects, and the retries started from it.
    seen = []

    def validate(path, **_kwargs):
        seen.append(yaml.safe_load(path.read_text())["module"]["proof_validation"])
        issues = ["first defect", "second defect"]
        ci = SimpleNamespace(
            validator_name="ci", issues=issues, error=issues[0], passed=False
        )
        return SimpleNamespace(all_passed=False, results={"ci": ci})

    attempt = encode(
        run_encode_apply,
        rulespec(REQUIRED),
        rulespec(formula="14"),
        retry=True,
        validate=validate,
    )

    assert attempt.exit_code == 1
    # The other findings are those of the module with the requirement.
    assert seen and all(proof == REQUIRED for proof in seen)
    feedback = attempt.generate.call_args_list[1].kwargs["validation_retry_feedback"]
    for expected in (DROPPED, "first defect", "second defect"):
        assert any(expected in issue for issue in feedback)


def test_the_next_attempt_is_told_what_is_missing(run_encode_apply):
    attempt = encode(
        run_encode_apply, rulespec(REQUIRED), rulespec(formula="14"), retry=True
    )

    assert attempt.exit_code == 1
    calls = [call.kwargs for call in attempt.generate.call_args_list]
    assert len(calls) > 1
    for call in calls[1:]:
        assert any(DROPPED in issue for issue in call["validation_retry_feedback"])


def test_encode_installs_a_replacement_that_keeps_the_requirement(run_encode_apply):
    attempt = encode(
        run_encode_apply, rulespec(REQUIRED), rulespec(REQUIRED, formula="14")
    )

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")
    installed = yaml.safe_load(attempt.target.read_bytes())
    assert installed["module"]["proof_validation"] == REQUIRED


def test_the_repair_overlay_still_restores_an_omitted_requirement(run_encode_apply):
    attempt = encode(
        run_encode_apply,
        rulespec(REQUIRED),
        rulespec(formula="14"),
        canonical_baseline=True,
    )

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")
    installed = yaml.safe_load(attempt.target.read_bytes())
    assert installed["module"]["proof_validation"] == REQUIRED


@pytest.mark.parametrize("base_proof", [ABSENT, {}, {"required": False}])
def test_a_base_without_the_requirement_adds_none(run_encode_apply, base_proof):
    attempt = encode(run_encode_apply, rulespec(base_proof), rulespec(formula="14"))

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")


def test_a_new_module_without_the_requirement_is_unchanged(run_encode_apply):
    attempt = encode(run_encode_apply, None, rulespec(formula="14"))

    assert attempt.exit_code == 0, attempt.run.outcome.get("apply_error")


def test_a_replacement_without_rules_keeps_its_own_refusal(run_encode_apply):
    payload = yaml.safe_load(rulespec())
    payload["module"]["status"] = "deferred"
    payload["module"]["deferred_outputs"] = [
        {"output": "sample_amount", "reason": "The rate is set elsewhere."}
    ]
    payload["rules"] = []
    attempt = encode(
        run_encode_apply, rulespec(REQUIRED), yaml.safe_dump(payload, sort_keys=False)
    )

    assert attempt.exit_code == 1
    assert attempt.run.outcome["status"] == "apply_blocked_deferred_only"
    attempt.apply.assert_not_called()


@pytest.mark.parametrize("generated", ["module: [", "", "- a", "only prose"])
def test_a_generated_file_that_is_no_module_keeps_its_own_error(generated):
    assert proof_requirement_preservation_issues(rulespec(REQUIRED), generated) == []
    assert with_proof_requirement(generated) == generated


@pytest.mark.parametrize("generated", ["", "- a", "only prose"])
def test_encode_still_reports_the_defect_of_such_a_file(run_encode_apply, generated):
    ci = SimpleNamespace(
        validator_name="ci", issues=["no module"], error="no module", passed=False
    )
    attempt = encode(
        run_encode_apply,
        rulespec(REQUIRED),
        generated,
        validate=lambda *_a, **_k: SimpleNamespace(
            all_passed=False, results={"ci": ci}
        ),
    )

    assert attempt.exit_code == 1
    assert "no module" in attempt.run.outcome["apply_error"]


@pytest.mark.parametrize("proof", [ABSENT, REQUIRED])
def test_legacy_replacement_reads_the_deleted_module(staged, monkeypatch, proof):
    old = yaml.safe_load(staged.target.read_text())
    old["module"]["proof_validation"] = REQUIRED
    staged.target.write_text(yaml.safe_dump(old))
    commit(staged.source)
    generated = staged.tmp / "output" / "codex-test-model" / REL
    generated.parent.mkdir(parents=True)
    new = yaml.safe_load(staged.target.read_text())
    new["module"] = {"source_verification": {"corpus_citation_path": CITATION}}
    if proof is not ABSENT:
        new["module"]["proof_validation"] = proof
    generated.write_text(yaml.safe_dump(new))
    generated.with_name("consumer.test.yaml").write_text("[]\n")
    result = SimpleNamespace(output_file=str(generated), runner="codex-test-model")
    setattr(result, cli._LEGACY_REPLACEMENT_ATTR, replacement_contract(staged))
    # The stamp and the engine binding need signing evidence; nothing is signed.
    monkeypatch.setattr(
        cli, "_stamp_generated_source_attestation_for_apply", lambda *a: None
    )
    monkeypatch.setattr(cli, "_generated_result_source_metadata", lambda *a: None)
    monkeypatch.setattr(cli, "_pinned_apply_engine_binding", lambda *a: None)
    reached = []

    def validate(_pipeline, *, overlay_target, **_kwargs):
        reached.append(overlay_target)
        return [(overlay_target, SimpleNamespace(all_passed=True, results={}))]

    monkeypatch.setattr(cli, "_validate_overlay_files", validate)
    if proof is ABSENT:
        # A check that runs after the validators pass is reported as well.
        monkeypatch.setattr(
            cli,
            "_required_deferred_output_contract_issues",
            lambda *a, **k: ["missing contract output"],
        )
    ok, issues, _ = (
        cli._validate_generated_encoding_candidate_in_policy_overlay_with_release(
            result,
            output_root=staged.tmp / "output",
            policy_repo_path=staged.source / "ca",
            axiom_rules_path=staged.tmp / "engine",
            axiom_rules_engine_ref=PIN,
            local_corpus_release=_write_test_corpus_release(
                staged.tmp, [{"citation_path": CITATION, "body": BODY}]
            ),
            validate_dependents=False,
        )
    )
    if proof is ABSENT:
        assert not ok and reached
        assert len(issues) == 2 and DROPPED in issues[0]
        assert "missing contract output" in issues[1]
        assert issues[0].check == "rulespec:proof-requirement-dropped"
    else:
        assert ok, issues
        assert reached


def test_the_reviewed_replacement_writer_refuses_before_validation(
    tmp_path, monkeypatch
):
    run = Writer(tmp_path, "v1-manual")
    git(run.repo, "checkout", "-q", "-B", "main", run.base)
    strict = reviewed_module("old").replace(
        b"module:\n", b"module:\n  proof_validation:\n    required: true\n"
    )
    run.write(PRIMARY, strict)
    run.base = run.commit("base with the requirement")
    run.write(PRIMARY, reviewed_module("new"))
    run.head = run.commit("candidate drops it")
    run.record = run.admission_record()
    run.admitted = run.live_record = run.record
    run.args.reviewed_rulespec_ref = run.head

    with pytest.raises(ValueError, match="dropped `module.proof_validation.required"):
        run.run(monkeypatch)
    run.assert_untouched()
