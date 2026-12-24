"""The promotion's validation, run before the production-signing approval.

``promote-reviewed-candidate --validate-only`` and the unprotected
``candidate_validation`` job of ``targeted-signed-reencode.yml`` that runs it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import axiom_encode.cli as cli
from axiom_encode import candidate_prevalidation as prevalidation
from axiom_encode import signing_broker, toolchain
from axiom_encode.checks import ValidationIssue, get_check, load_checks
from tests.test_multi_unit_promotion_cli import (
    NAMES,
    candidate,
    citation,
    manifest_of,
    primary,
)
from tests.test_signing_app_token import evaluate

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/targeted-signed-reencode.yml"
LEAD_IN = "complete-source-unit:list/lead-in-unjoined"
KEYS = {
    "corpus": "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE=",
    "apply": "AgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgI=",
}


def _issue(check_id: str, text: str = "text") -> ValidationIssue:
    load_checks()
    check = get_check(check_id)
    assert check is not None, check_id
    return ValidationIssue(f"[{check.category}] {text}", check=check)


class Only:
    """One --validate-only run over a synthetic candidate checkout."""

    def __init__(self, tmp_path, monkeypatch, *, names=("a",), imports=None):
        self.repo, self.head = candidate(tmp_path, imports)
        for name in ("engine", "corpus"):
            (tmp_path / name).mkdir()
        self.args = SimpleNamespace(
            repo=self.repo,
            rulespec_path=primary("a"),
            citation=citation("a"),
            reviewed_rulespec_ref=self.head,
            axiom_rules_path=tmp_path / "engine",
            axiom_compose_path=None,
            corpus_path=tmp_path / "corpus",
            rulespec_dependency_root=[],
            batch_unit=[citation(name) for name in names] if len(names) > 1 else [],
            corpus_release_public_key=KEYS["corpus"],
            corpus_release_retired_public_key=[],
            apply_public_key=KEYS["apply"],
            eval_public_key=None,
        )
        self.calls: list[dict] = []
        self.errors: dict[str, Exception] = {}
        self.trust: list[bool] = []
        monkeypatch.setattr(signing_broker, "_active_broker", None)
        monkeypatch.setattr(
            signing_broker, "_trusted_subprocess_base_environment", None
        )
        monkeypatch.delenv("AXIOM_ENCODE_TRUSTED_RUNTIME", raising=False)
        monkeypatch.setattr(
            cli, "load_rulespec_local_corpus_release", lambda *_args: "release"
        )
        monkeypatch.setattr(cli, "_validate_reviewed_candidate_unit", self._validate)
        monkeypatch.setattr(
            cli,
            "_isolated_apply_manifest_signer",
            lambda **_kwargs: pytest.fail("validate-only asked for the signer"),
        )

    def _validate(self, **kwargs):
        self.calls.append(kwargs)
        self.trust.append(toolchain.local_verification_active())
        error = self.errors.get(kwargs["citation"])
        if error is not None:
            raise error
        return {}, {}, ""

    def run(self) -> int:
        return prevalidation.cmd_validate_reviewed_candidate(self.args)


def _refusal(*issues, unjudged=False):
    return cli._reviewed_candidate_refusal(
        "failed: " + "; ".join(issues), issues, unjudged=unjudged
    )


def test_a_passing_candidate_is_validated_as_the_promotion_does(
    tmp_path, monkeypatch, capsys
):
    only = Only(tmp_path, monkeypatch)
    assert only.run() == prevalidation.EXIT_ACCEPTED
    [call] = only.calls
    before = {
        Path(primary("a")): (only.repo / primary("a")).read_bytes(),
        Path("us/statutes/7/2015/a.test.yaml"): (
            only.repo / "us/statutes/7/2015/a.test.yaml"
        ).read_bytes(),
    }
    assert call["before"] == before
    assert call["isolate_from"] == ()
    assert call["local_corpus_release"] == "release"
    assert only.trust == [True]
    assert "PASS unit us/statute/7/2015/a" in capsys.readouterr().out
    assert not manifest_of(only.repo, "a").exists()


def test_every_unit_of_a_batch_is_validated_without_and_with_its_siblings(
    tmp_path, monkeypatch
):
    only = Only(tmp_path, monkeypatch, names=NAMES)
    assert only.run() == prevalidation.EXIT_ACCEPTED
    assert [call["citation"] for call in only.calls] == [citation(n) for n in NAMES]
    # The same argument as the promotion's: the two passes are in the shared
    # function, which runs the second one when this is not empty.
    for name, call in zip(NAMES, only.calls):
        hidden = {path.as_posix() for path in call["isolate_from"]}
        assert primary(name) not in hidden
        assert {primary(other) for other in NAMES if other != name} <= hidden


def test_a_refused_candidate_names_the_check_and_the_next_step(
    tmp_path, monkeypatch, capsys
):
    only = Only(tmp_path, monkeypatch, names=NAMES)
    only.errors[citation("b")] = _refusal(_issue(LEAD_IN, "::error::x\n::error::y"))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert only.run() == prevalidation.EXIT_REFUSED
    captured = capsys.readouterr()
    assert f"unit {citation('b')} ({primary('b')}): check {LEAD_IN}." in captured.err
    assert "re-encode needed, no attempt spent" in captured.err
    # Only this command starts a workflow command; candidate text never does.
    commands = [
        line
        for line in (captured.out + captured.err).splitlines()
        if line.lstrip().startswith("::")
    ]
    assert len(commands) == 1 and LEAD_IN in commands[0]


def test_an_issue_without_a_check_id_is_still_a_refusal(tmp_path, monkeypatch, capsys):
    only = Only(tmp_path, monkeypatch)
    only.errors[citation("a")] = _refusal("plain text")
    assert only.run() == prevalidation.EXIT_REFUSED
    assert "a check without an id" in capsys.readouterr().err


@pytest.mark.parametrize(
    "error",
    [
        _refusal(_issue("compile:rules-engine/crashed")),
        _refusal(_issue("apply-plan:validation-binding")),
        # A test case that timed out is a plain text; the pipeline marks it.
        _refusal("ci: test case timed out after 60 seconds", unjudged=True),
        RuntimeError("no execution provenance"),
        ValueError("wrong corpus"),
        KeyError("unexpected"),
    ],
)
def test_a_failure_of_the_tools_is_no_verdict(tmp_path, monkeypatch, capsys, error):
    only = Only(tmp_path, monkeypatch)
    only.errors[citation("a")] = error
    assert only.run() == prevalidation.EXIT_NO_VERDICT
    message = capsys.readouterr().err
    assert "no verdict on the candidate, no attempt spent" in message
    assert "re-encode" not in message


def test_a_finding_beside_a_tool_failure_is_a_refusal(tmp_path, monkeypatch):
    only = Only(tmp_path, monkeypatch)
    only.errors[citation("a")] = _refusal(
        _issue("compile:rules-engine/crashed"),
        "ci: test case timed out",
        _issue(LEAD_IN),
        unjudged=True,
    )
    assert only.run() == prevalidation.EXIT_REFUSED


@pytest.mark.parametrize(
    "change",
    [
        lambda only: setattr(only.args, "reviewed_rulespec_ref", "0" * 40),
        lambda only: setattr(only.args, "rulespec_path", primary("b")),
        lambda only: setattr(only.args, "corpus_release_public_key", None),
        lambda only: setattr(only.args, "require_review", True),
        lambda only: setattr(only.args, "require_review_record", Path("/r")),
        lambda only: setattr(only.args, "replace", True),
        lambda only: setattr(only.args, "batch_unit", [citation("b")]),
        lambda only: setattr(only.args, "batch_unit", [citation("a")] * 2),
        lambda only: (only.repo / "stray").write_text("x"),
    ],
)
def test_wrong_inputs_give_no_verdict_and_run_no_validation(
    tmp_path, monkeypatch, change
):
    only = Only(tmp_path, monkeypatch)
    change(only)
    assert only.run() == prevalidation.EXIT_NO_VERDICT
    assert only.calls == []


def test_a_batch_with_an_internal_import_gives_no_verdict(tmp_path, monkeypatch):
    only = Only(
        tmp_path, monkeypatch, names=NAMES, imports={"b": ("us:statutes/7/2015/a",)}
    )
    assert only.run() == prevalidation.EXIT_NO_VERDICT
    assert only.calls == []


@pytest.mark.parametrize("signal", ["broker", "base", "marker"])
def test_the_signing_runtime_is_refused(tmp_path, monkeypatch, signal):
    only = Only(tmp_path, monkeypatch)
    if signal == "broker":
        monkeypatch.setattr(signing_broker, "_active_broker", object())
    elif signal == "base":
        monkeypatch.setattr(signing_broker, "_trusted_subprocess_base_environment", {})
    else:
        monkeypatch.setenv("AXIOM_ENCODE_TRUSTED_RUNTIME", "1")
    assert only.run() == prevalidation.EXIT_NO_VERDICT
    assert only.calls == []


def test_a_composition_without_the_composer_is_left_to_the_signing_job(
    tmp_path, monkeypatch, capsys
):
    only = Only(tmp_path, monkeypatch)
    monkeypatch.setattr(prevalidation, "_is_composition", lambda *_args: True)
    assert only.run() == prevalidation.EXIT_ACCEPTED
    assert only.calls == []
    assert "NOT JUDGED" in capsys.readouterr().out


def test_only_a_composition_module_is_a_composition():
    yes = b"format: rulespec/v1\nmodule:\n  kind: composition\n"
    assert prevalidation._is_composition(cli, yes)
    assert not prevalidation._is_composition(cli, b"module: {}\n")
    assert not prevalidation._is_composition(cli, b"module: [\n")


def test_the_promotion_error_keeps_its_type_and_message():
    error = cli._reviewed_candidate_refusal("message", ("one", "two"))
    assert type(error) is RuntimeError and str(error) == "message"
    assert error.validation_issues == ("one", "two")


def test_a_signing_promotion_refuses_the_options_of_this_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(
        cli,
        "cmd_promote_reviewed_candidate",
        lambda _args: pytest.fail("the promotion started"),
    )
    base = ["axiom-encode", "promote-reviewed-candidate"]
    for flag in (
        "repo",
        "rulespec-path",
        "citation",
        "reviewed-rulespec-ref",
        "axiom-rules-engine-path",
        "corpus-path",
    ):
        base += [f"--{flag}", "x"]
    for extra in (
        ["--corpus-release-public-key", KEYS["corpus"]],
        ["--batch-unit", "us/statute/1/1"],
    ):
        monkeypatch.setattr(sys, "argv", [*base, *extra])
        with pytest.raises(ValueError, match="requires --validate-only"):
            cli.main()


# --- the script --------------------------------------------------------------


def _script():
    path = ROOT / "scripts/validate_promotion_candidate.py"
    spec = importlib.util.spec_from_file_location("_validate_promotion", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _dispatch(bundle) -> dict[str, str]:
    return {
        "SOURCE_BUNDLE_JSON": bundle if isinstance(bundle, str) else json.dumps(bundle),
        "COUNTRY": "us",
        "RULESPEC_REF": "a" * 40,
        "REPLACE_RULESPEC_PATH": primary("a"),
        "CITATION": citation("a"),
        "GITHUB_WORKSPACE": "/w",
        "TRUST_CORPUS_RELEASE_ROOT": KEYS["corpus"],
        "TRUST_RETIRED_CORPUS_RELEASE_ROOT": "",
        "TRUST_APPLY_ROOT": KEYS["apply"],
    }


PROMOTION = {"schema": "axiom-encode/reviewed-pr-promotion/v1"}
V5 = {"schema": "axiom-encode/atomic-source-transaction/v5"}


@pytest.mark.parametrize(
    "bundle,expected",
    [
        (PROMOTION, "true"),
        ({**V5, "reviewed_candidate_promotion": True}, "true"),
        ({**V5, "reviewed_candidate_promotion": False}, "false"),
        (V5, "false"),
        ("[]", "false"),
        ("", "false"),
        ({"schema": "x", "reviewed_candidate_promotion": True}, "false"),
    ],
)
def test_decide_finds_every_promotion_form(bundle, expected):
    line = _script().decide(_dispatch(bundle))
    assert line == f"reviewed_candidate_promotion={expected}"


def test_run_builds_the_validate_only_call():
    command = _script().validation_command(
        _dispatch({**PROMOTION, "units": [citation("a"), citation("b")]})
    )
    assert command[:3] == [
        "/w/axiom-encode/.venv/bin/axiom-encode",
        "promote-reviewed-candidate",
        "--validate-only",
    ]
    options = list(zip(command[3::2], command[4::2]))
    assert options == [
        ("--repo", "/w/rulespec-us"),
        ("--rulespec-path", primary("a")),
        ("--citation", citation("a")),
        ("--reviewed-rulespec-ref", "a" * 40),
        ("--axiom-rules-engine-path", "/w/axiom-rules-engine"),
        ("--corpus-path", "/w/axiom-corpus"),
        ("--batch-unit", citation("a")),
        ("--batch-unit", citation("b")),
        ("--corpus-release-public-key", KEYS["corpus"]),
        ("--apply-public-key", KEYS["apply"]),
    ]
    plain = _script().validation_command(
        _dispatch({**V5, "reviewed_candidate_promotion": True})
    )
    assert "--batch-unit" not in plain and "--validate-only" in plain
    with pytest.raises(ValueError, match="not a reviewed-candidate promotion"):
        _script().validation_command(_dispatch("[]"))


def test_a_call_that_cannot_be_built_is_not_a_refusal(monkeypatch, capsys):
    for name, value in _dispatch({**PROMOTION}).items():
        monkeypatch.setenv(name, value)
    for name in ("ATOMIC_SOURCE_JSON_FILE", "ATOMIC_SOURCE_JSON_SHA256"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RULESPEC_REF", "main")
    assert _script().main(["run"]) == prevalidation.EXIT_NO_VERDICT
    assert "no verdict on the candidate" in capsys.readouterr().err


# --- the workflow ------------------------------------------------------------


def _jobs() -> dict:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def _names(job: dict) -> list[str]:
    return [step["name"] for step in job["steps"]]


def test_the_job_is_unprotected_and_the_encode_job_waits_for_it():
    jobs = _jobs()
    job = jobs["candidate_validation"]
    assert "environment" not in job
    assert "continue-on-error" not in job
    assert job["permissions"] == {"contents": "read"}
    assert job["needs"] == "attempt_budget"
    assert jobs["encode"]["needs"] == ["attempt_budget", "candidate_validation"]
    for step in job["steps"]:
        assert "if" not in step and "continue-on-error" not in step, step["name"]


def test_the_job_holds_only_the_corpus_read_pair_and_only_in_the_fetch_step():
    job = _jobs()["candidate_validation"]
    holders = [step["name"] for step in job["steps"] if "secrets" in json.dumps(step)]
    assert holders == ["Fetch the pinned corpus provisions for candidate validation"]
    assert "secrets" not in json.dumps({k: v for k, v in job.items() if k != "steps"})
    names = _names(job)
    fetch = names.index(holders[0])
    # The fetch runs corpus code, so the commit is proven merged before it, and
    # nothing of the engine runs until the credential is gone.
    assert names.index("Require merged corpus and engine commits") < fetch
    assert fetch < names.index(
        "Build and bind the rules engine for candidate validation"
    )
    require = job["steps"][names.index("Require merged corpus and engine commits")]
    for checkout in ("axiom-corpus", "axiom-rules-engine"):
        assert (
            f"git -C {checkout} merge-base --is-ancestor HEAD "
            "refs/remotes/origin/main" in require["run"]
        )


def test_the_job_shares_the_corpus_steps_of_the_encode_job():
    jobs = _jobs()
    encode = {step.get("name"): step for step in jobs["encode"]["steps"]}
    mine = {step["name"]: step for step in jobs["candidate_validation"]["steps"]}
    provisions = encode["Fetch pinned corpus provision objects"]
    fetch = mine["Fetch the pinned corpus provisions for candidate validation"]
    assert (fetch["run"], fetch["env"]) == (provisions["run"], provisions["env"])
    release = mine["Fetch the pinned corpus release object for candidate validation"]
    assert release["run"] == encode["Fetch pinned signed corpus release object"]["run"]
    assert release["id"] == "pinned_corpus_release"


def test_the_job_runs_the_encoder_commit_that_will_sign():
    job = _jobs()["candidate_validation"]
    step = job["steps"][1]
    assert step["env"] == {
        "ENCODER_COMMIT": "${{ needs.attempt_budget.outputs.encoder_commit }}"
    }
    assert 'checkout --quiet --detach "$ENCODER_COMMIT"' in step["run"]
    # A re-run signs from the head only: refuse before the approval.
    guard = '[ "$GITHUB_RUN_ATTEMPT" != "1" ] && [ "$ENCODER_COMMIT" != "$GITHUB_SHA" ]'
    assert step["run"].index(guard) < step["run"].index("checkout --quiet")
    assert job["steps"][0]["with"]["fetch-depth"] == 0
    assert job["steps"][-1]["run"].strip() == (
        'python3 -I "$GITHUB_WORKSPACE/axiom-encode/scripts/'
        'validate_promotion_candidate.py" run'
    )


def _starts(job: dict, *, budget: str, promotion: str, validation: str, queue=""):
    expression = job["if"].replace("!cancelled()", "not_cancelled")
    expression = expression.replace("run_attempt == 1", "run_attempt == '1'")
    return bool(
        evaluate(
            expression,
            {
                "not_cancelled": True,
                "needs.attempt_budget.result": budget,
                "needs.attempt_budget.outputs.reviewed_candidate_promotion": promotion,
                "needs.candidate_validation.result": validation,
                "github.event_name": "workflow_dispatch",
                "github.ref": "refs/heads/main",
                "github.actor": "github-actions[bot]" if queue else "person",
                "github.run_attempt": "1",
                "inputs.queue_id": queue,
            },
        )
    )


def test_a_promotion_reaches_the_approval_only_after_a_successful_validation():
    encode = _jobs()["encode"]
    for budget in ("success", "failure", "cancelled"):
        for promotion in ("true", "false", ""):
            for validation in ("success", "failure", "cancelled", "skipped"):
                expected = budget == "success" and (
                    validation == "success"
                    or (validation == "skipped" and promotion == "false")
                )
                assert (
                    _starts(
                        encode,
                        budget=budget,
                        promotion=promotion,
                        validation=validation,
                    )
                    is expected
                ), (budget, promotion, validation)
    # A queue run skips both jobs, as it skipped the budget job before.
    assert _starts(
        encode, budget="skipped", promotion="", validation="skipped", queue="q"
    )


def test_the_validation_runs_only_for_an_admitted_promotion():
    job = _jobs()["candidate_validation"]
    assert _starts(job, budget="success", promotion="true", validation="")
    assert not _starts(job, budget="success", promotion="false", validation="")
    assert not _starts(job, budget="failure", promotion="true", validation="")
    assert not _starts(
        job, budget="success", promotion="true", validation="", queue="q"
    )


def test_the_later_check_of_the_signing_job_stays():
    runs = "\n".join(step.get("run", "") for step in _jobs()["encode"]["steps"])
    assert "--validate-only" not in runs
    assert "promote-reviewed-candidate" in runs
