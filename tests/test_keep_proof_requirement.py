"""A replacement may not drop the strict-proof requirement of the module.

Without ``module.proof_validation.required: true`` the test-input check skips the
module, and the default proof validation of its repository no longer asks for a
proof on each policy rule. It still checks the proofs that are there. Each path
that installs a replacement is covered: encode, legacy replacement and the
reviewed replacement writer.
"""

import hashlib
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.encode_apply_checks import (
    proof_requirement_preservation_issues,
    with_proof_requirement,
)
from axiom_encode.harness.admission import issue_category
from axiom_encode.legacy_replacement import (
    DESTINATION_PREDECESSOR_CANONICALIZED_UNOWNED_DUPLICATE,
    LegacyReplacementFile,
)
from tests.test_encode_review_finding_apply import (
    BASE_CASES,
    BASE_RULESPEC,
    RELATIVE_OUTPUT,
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
from tests.test_reviewed_replacement_promotion import (
    PRIMARY,
    Writer,
    _claimed_review,
    git,
)
from tests.test_reviewed_replacement_promotion import module as reviewed_module

__all__ = ["run_encode_apply", "staged"]

DROPPED = "Generated RuleSpec dropped `module.proof_validation.required: true`"
ABSENT = object()
REQUIRED = {"required": True}
NOT_REQUIRED = {"required": False}
RELATION = {
    "name": "authority_link",
    "kind": "source_relation",
    "source_relation": {"type": "sets", "target": "us:statutes/26/2#other"},
}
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


def test_the_finding_names_the_file_and_its_check(run_encode_apply, monkeypatch):
    name = "_validate_generated_encoding_candidate_in_policy_overlay_with_release"
    real = getattr(cli, name)
    results = []

    def record(*args, **kwargs):
        results.append(real(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(cli, name, record)
    encode(run_encode_apply, rulespec(REQUIRED), rulespec(formula="14"))

    ((ok, (issue,), _),) = results
    assert not ok
    assert issue.startswith(f"{RELATIVE_OUTPUT}: {DROPPED}")
    assert issue.check == "rulespec:proof-requirement-dropped"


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


@pytest.fixture
def legacy_overlay(staged, monkeypatch):
    """Run the real overlay for a legacy replacement, with stubbed validators."""

    def run(
        old_proof, new_proof, *, destination_proof=None, relation=False, new_text=None
    ):
        old = yaml.safe_load(staged.target.read_text())
        new = yaml.safe_load(staged.target.read_text())
        old["module"]["proof_validation"] = old_proof
        if relation:
            old["rules"].append(RELATION)
        staged.target.write_text(yaml.safe_dump(old))
        commit(staged.source)
        contract = replacement_contract(staged)
        if destination_proof is not None:
            old["module"]["proof_validation"] = destination_proof
            raw = yaml.safe_dump(old).encode()
            staged.target.write_bytes(raw)
            commit(staged.source)
            contract = contract._replace(
                destination_predecessor_class=DESTINATION_PREDECESSOR_CANONICALIZED_UNOWNED_DUPLICATE,
                destination_predecessor_files=(
                    LegacyReplacementFile(
                        contract.destination, hashlib.sha256(raw).hexdigest(), raw
                    ),
                ),
            )
        generated = staged.tmp / "output" / "codex-test-model" / REL
        generated.parent.mkdir(parents=True)
        new["module"] = {"source_verification": {"corpus_citation_path": CITATION}}
        if new_proof is not ABSENT:
            new["module"]["proof_validation"] = new_proof
        text = yaml.safe_dump(new)
        generated.write_text(text.replace(*new_text) if new_text else text)
        generated.with_name("consumer.test.yaml").write_text("[]\n")
        result = SimpleNamespace(output_file=str(generated), runner="codex-test-model")
        setattr(result, cli._LEGACY_REPLACEMENT_ATTR, contract)
        # The stamp and the engine binding need signing evidence; nothing is signed.
        for name in (
            "_stamp_generated_source_attestation_for_apply",
            "_generated_result_source_metadata",
            "_pinned_apply_engine_binding",
        ):
            monkeypatch.setattr(cli, name, lambda *a: None)
        monkeypatch.setattr(
            cli,
            "_validate_overlay_files",
            lambda _pipeline, *, overlay_target, **_kwargs: [
                (overlay_target, SimpleNamespace(all_passed=True, results={}))
            ],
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
        return ok, issues

    return run


def test_legacy_replacement_reads_the_deleted_module(legacy_overlay, monkeypatch):
    # A check that runs after the validators pass is reported as well.
    monkeypatch.setattr(
        cli,
        "_required_deferred_output_contract_issues",
        lambda *a, **k: ["missing contract output"],
    )
    ok, issues = legacy_overlay(REQUIRED, ABSENT)
    assert not ok and len(issues) == 2
    assert issues[0].startswith(f"{REL}: {DROPPED}")
    assert issues[0].check == "rulespec:proof-requirement-dropped"
    assert "missing contract output" in issues[1]


def test_legacy_replacement_that_keeps_the_requirement_passes(legacy_overlay):
    ok, issues = legacy_overlay(REQUIRED, REQUIRED)
    assert ok, issues


@pytest.mark.parametrize(
    ("old_proof", "destination_proof"),
    [(REQUIRED, NOT_REQUIRED), (NOT_REQUIRED, REQUIRED)],
)
def test_legacy_replacement_reads_the_module_and_its_destination(
    legacy_overlay, old_proof, destination_proof
):
    ok, issues = legacy_overlay(old_proof, ABSENT, destination_proof=destination_proof)
    assert not ok
    assert [DROPPED in issue for issue in issues] == [True]


def test_legacy_replacement_reports_a_dropped_relation_beside_it(legacy_overlay):
    ok, issues = legacy_overlay(REQUIRED, ABSENT, relation=True)
    assert not ok and len(issues) == 2
    assert "dropped existing source_relation" in issues[0]
    assert DROPPED in issues[1]
    assert issues[1].check == "rulespec:proof-requirement-dropped"


def test_encode_reports_a_dropped_relation_beside_it(run_encode_apply):
    base = yaml.safe_load(rulespec(REQUIRED))
    base["rules"].append(RELATION)
    attempt = encode(
        run_encode_apply,
        yaml.safe_dump(base, sort_keys=False),
        rulespec(formula="14"),
        retry=True,
    )
    feedback = attempt.generate.call_args_list[1].kwargs["validation_retry_feedback"]
    for expected in ("dropped existing source_relation", DROPPED):
        assert any(expected in issue for issue in feedback)


@pytest.mark.parametrize(
    "content",
    [
        "module: {summary: a, summary: b}\nrules: [1]\n",
        "module: [proof_validation]\nrules: [1]\n",
        "module: {proof_validation: {required: false, note: 0x" + "f" * 5000 + "}}\n",
    ],
    ids=["repeated-key", "module-list", "unwritable-number"],
)
def test_a_module_that_cannot_be_rewritten_is_left_as_it_is(content):
    assert with_proof_requirement(content) == content


@pytest.mark.parametrize("proof", ["true", "[]", "{required: false}"])
def test_the_rewrite_sets_only_the_requirement(proof):
    content = f"module: {{summary: a, proof_validation: {proof}}}\nrules: [1]\n"
    assert yaml.safe_load(with_proof_requirement(content)) == {
        "module": {"summary": "a", "proof_validation": REQUIRED},
        "rules": [1],
    }
    kept = "module: {proof_validation: {required: false, note: b}}\n"
    assert yaml.safe_load(with_proof_requirement(kept)) == {
        "module": {"proof_validation": {"required": True, "note": "b"}}
    }


def test_a_module_that_cannot_be_rewritten_is_still_refused(legacy_overlay):
    # The YAML loads, but Python refuses to print the number again.
    ok, issues = legacy_overlay(
        REQUIRED,
        NOT_REQUIRED,
        new_text=("required: false", "required: false\n    note: 0x" + "f" * 5000),
    )
    assert not ok
    assert [DROPPED in issue for issue in issues] == [True]


@pytest.mark.parametrize(
    "base",
    [
        "module: [",
        "",
        "- a",
        "module: []\nrules: []\n",
        "module: [proof_validation]\nrules: []\n",
        "module: {proof_validation: [required]}\nrules: []\n",
    ],
)
def test_a_base_that_is_no_strict_module_asks_for_nothing(base):
    assert proof_requirement_preservation_issues(base, rulespec()) == []


@pytest.mark.parametrize(
    "module", ["[proof_validation]", "{proof_validation: [required]}"]
)
def test_a_module_or_block_that_is_no_mapping_is_a_dropped_requirement(module):
    generated = f"module: {module}\nrules: [1]\n"
    (issue,) = proof_requirement_preservation_issues(rulespec(REQUIRED), generated)
    assert DROPPED in issue


def test_admission_scoring_knows_the_refusal():
    (issue,) = proof_requirement_preservation_issues(rulespec(REQUIRED), rulespec())
    for text in (issue, f"{REL}: {issue}"):
        assert issue_category(text) == "overlay_proof_requirement_dropped"


STRICT = b"module:\n  proof_validation:\n    required: true\n"


def reviewed_writer(tmp_path, base, candidate):
    run = Writer(tmp_path, "v1-manual")
    git(run.repo, "checkout", "-q", "-B", "main", run.base)
    run.write(PRIMARY, base)
    run.base = run.commit("base")
    run.write(PRIMARY, candidate)
    run.head = run.commit("candidate")
    run.record = run.admission_record()
    run.admitted = run.live_record = run.record
    run.args.reviewed_rulespec_ref = run.head
    return run


def test_the_reviewed_replacement_writer_refuses_before_validation(
    tmp_path, monkeypatch
):
    strict = reviewed_module("old").replace(b"module:\n", STRICT)
    run = reviewed_writer(tmp_path, strict, reviewed_module("new"))

    with pytest.raises(ValueError, match="dropped `module.proof_validation.required"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_the_reviewed_replacement_writer_still_keeps_relations(tmp_path, monkeypatch):
    strict = reviewed_module("old").replace(b"module:\n", STRICT)
    base = yaml.safe_load(strict)
    base["rules"].append(RELATION)
    run = reviewed_writer(tmp_path, yaml.safe_dump(base).encode(), strict)
    # The local review step refuses these bytes too, so the review is claimed.
    _claimed_review(run, tmp_path)

    with pytest.raises(ValueError, match="dropped existing source_relation") as refused:
        run.run(monkeypatch)
    assert DROPPED not in str(refused.value)
    run.assert_untouched()
