"""``encode --generate-from-repair-candidate`` (issue #2371).

A repair candidate that passes the checks used to come back unchanged, and the
review findings had no effect. With the switch the model works them in. A
stand-in returns fixed text here; no test starts a model.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.harness import evals
from axiom_encode.harness.evals import (
    REPAIR_ANSWER_REFUSED,
    EvalArtifactMetrics,
    EvalPromptResponse,
    ValidationRetryCandidate,
    _format_validation_retry_candidate,
    _repair_candidate_changes,
)
from tests import test_cli as cli_fixtures
from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY

FINDING = "The rate in second_rule must be 7, not 5."
SOURCE_SHA256 = hashlib.sha256(b"authoritative test source").hexdigest()
MODULE = f"""\
format: rulespec/v1
module:
  summary: Made-up module.
  source_verification:
    corpus_citation_path: us/statute/26/1/j/2
    source_sha256: {SOURCE_SHA256}
inputs:
- name: income
  entity: Person
  dtype: Money
rules:
- name: first_rule
  kind: parameter
  dtype: Rate
  versions:
  - effective_from: '2026-01-01'
    formula: 3
- name: second_rule
  kind: parameter
  dtype: Rate
  versions:
  - effective_from: '2026-01-01'
    formula: 5
"""
TESTS = """\
- name: base case
  period: 2026-01
  input: {}
  output:
    us:statutes/26/1/j/2#second_rule: 5
"""
# The model leaves the pin out, as its prompt says, and the encoder writes it.
MODULE_HEAD = MODULE.split("    source_sha256:")[0]
CHANGED = (
    MODULE_HEAD
    + """\
rules:
- name: second_rule
  kind: parameter
  dtype: Rate
  versions:
  - effective_from: '2026-01-01'
    formula: 7
"""
)
UNREADABLE = MODULE_HEAD + "rules:\n- name: second_rule\n  note: broken: scalar\n"
# The keywords of the call on main before the switch existed.
SIGNING_RUN_KEYWORDS = {
    "accept_valid_retry_candidate",
    "axiom_compose_path",
    "bind_source_verification",
    "citations",
    "codex_reasoning_effort",
    "corpus_release",
    "extra_context_paths",
    "include_tests",
    "legacy_replacement",
    "mode",
    "output_root",
    "policy_path",
    "policyengine_rule_hint",
    "repair_candidate_tests_only",
    "replacement_overlay_scope",
    "require_complete_source_unit",
    "required_deferred_output_contracts",
    "required_import_paths",
    "required_import_targets",
    "required_test_case_contracts",
    "review_findings_paths",
    "reviewers_require_deterministic_pass",
    "rulespec_dependency_roots",
    "runner_specs",
    "runtime_axiom_rules_path",
    "skip_reviewers",
    "target_relative_output",
    "validation_retry_candidate",
    "validation_retry_feedback",
}
WORKFLOW = Path(__file__).parents[1] / ".github/workflows/targeted-signed-reencode.yml"


def _answer(module: str, tests: str = "[]\n") -> str:
    return f"=== FILE: 2.yaml ===\n{module}=== FILE: 2.test.yaml ===\n{tests}"


def _metrics(*issues: str) -> EvalArtifactMetrics:
    return EvalArtifactMetrics(
        compile_pass=True,
        compile_issues=[],
        ci_pass=not issues,
        ci_issues=list(issues),
        embedded_source_present=True,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )


def _args(tmp_path, *, module: str = MODULE, tests: str = TESTS, **overrides):
    root = tmp_path / "candidate"
    target = root / "statutes/26/1/j/2.yaml"
    target.parent.mkdir(parents=True)
    target.write_text(module)
    target.with_suffix(".test.yaml").write_text(tests)
    findings = tmp_path / "findings.txt"
    findings.write_text(FINDING + "\n")
    switch = overrides.pop("generate_from_repair_candidate", True)
    options = {
        "citation": "us/statute/26/1/j/2",
        "model": None,
        "backend": "openai",
        "sync": False,
        "escalation_enabled": True,
        "review_findings": [str(findings)],
        "repair_candidate_root": root,
        "repair_candidate_path": Path("statutes/26/1/j/2.yaml"),
        "repair_candidate_rulespec_sha256": hashlib.sha256(module.encode()).hexdigest(),
        "repair_candidate_tests_sha256": hashlib.sha256(tests.encode()).hexdigest(),
        **overrides,
    }
    args = cli_fixtures.TestCmdEncode()._make_args(tmp_path, **options)
    args.generate_from_repair_candidate = switch
    return args


def _encode(args, answers, validations=()):
    """Run the whole command; return its exit code, prompts and staged pair."""

    prompts: list[str] = []
    staged: list[tuple[str, str]] = []
    answers = list(answers)
    validations = list(validations)

    def model(runner, workspace, prompt, **_kwargs):
        prompts.append(prompt)
        return EvalPromptResponse(text=answers.pop(0), duration_ms=1)

    def validate(*, rulespec_file, bind_source, **_kwargs):
        staged.append(
            (
                rulespec_file.read_text(),
                rulespec_file.with_suffix(".test.yaml").read_text(),
            )
        )
        assert bind_source() is None  # as the real step does: writes the source pin
        outcome = validations.pop(0) if validations else ()
        if callable(outcome):
            outcome = outcome(rulespec_file)
        return _metrics(*outcome)

    with (
        patch.object(evals, "_run_prompt_eval", side_effect=model),
        patch.object(
            evals, "_evaluate_generated_artifact_with_repairs", side_effect=validate
        ),
        patch.dict(
            os.environ,
            {"AXIOM_CORPUS_RELEASE_PUBLIC_KEY": TEST_RELEASE_PUBLIC_KEY},
            clear=True,
        ),
        pytest.raises(SystemExit) as stopped,
    ):
        cli.cmd_encode(args)
    assert not answers
    return stopped.value.code, prompts, staged


def _formulas(module: str) -> dict[str, object]:
    return {
        rule["name"]: rule["versions"][0]["formula"]
        for rule in yaml.safe_load(module)["rules"]
    }


# Without the switch


def test_without_the_switch_the_candidate_returns_and_the_log_says_so(tmp_path, capsys):
    args = _args(tmp_path, generate_from_repair_candidate=False)
    code, prompts, staged = _encode(args, [])
    assert (code, prompts, staged) == (0, [], [(MODULE, TESTS)])
    lines = [
        line
        for line in capsys.readouterr().out.splitlines()
        if "review_findings=no_effect" in line
    ]
    assert len(lines) == 1
    assert "--generate-from-repair-candidate" in lines[0]


def test_without_findings_an_accepted_candidate_prints_no_such_line(tmp_path, capsys):
    args = _args(tmp_path, generate_from_repair_candidate=False, review_findings=[])
    assert _encode(args, [])[0] == 0
    output = capsys.readouterr().out
    assert "retained_candidate_preflight=accepted" in output
    assert "review_findings=no_effect" not in output


# Refusals


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"review_findings": []}, "requires --repair-candidate-root"),
        (
            {
                "repair_candidate_root": None,
                "repair_candidate_path": None,
                "repair_candidate_rulespec_sha256": None,
                "repair_candidate_tests_sha256": None,
            },
            "requires --repair-candidate-root",
        ),
        ({"repair_candidate_tests_sha256": None}, "must be supplied together"),
        ({"apply": True}, "cannot be used with --apply"),
        (
            {"repair_candidate_tests_only": True},
            "cannot be used with --repair-candidate-tests-only",
        ),
        (
            {"replace_rulespec_path": Path("us/statutes/26/1/j/2.yaml")},
            "cannot be used with --replace-rulespec-path",
        ),
    ],
)
def test_the_switch_is_refused_before_the_model(tmp_path, changes, message):
    args = _args(tmp_path)
    for name, value in changes.items():
        setattr(args, name, value)
    with pytest.raises(ValueError, match=message):
        cli._candidate_to_generate_from(
            args, cli._load_initial_validation_retry_candidate(args)
        )
    if "apply" not in changes:
        with (
            patch("axiom_encode.cli.run_model_eval") as run,
            patch.dict(
                os.environ,
                {"AXIOM_CORPUS_RELEASE_PUBLIC_KEY": TEST_RELEASE_PUBLIC_KEY},
                clear=True,
            ),
            pytest.raises(ValueError),
        ):
            cli.cmd_encode(args)
        run.assert_not_called()


def test_a_candidate_that_takes_no_overlay_is_refused_before_the_model(tmp_path):
    module = MODULE.replace("inputs:\n- name: income", "inputs:\n- label: income")
    with (
        patch.object(evals, "_run_prompt_eval") as model,
        patch.dict(
            os.environ,
            {"AXIOM_CORPUS_RELEASE_PUBLIC_KEY": TEST_RELEASE_PUBLIC_KEY},
            clear=True,
        ),
        pytest.raises(ValueError, match="No answer can be laid over this repair"),
    ):
        cli.cmd_encode(_args(tmp_path, module=module))
    model.assert_not_called()


# With the switch


def test_one_changed_rule_is_kept_and_named_in_the_log(tmp_path, capsys):
    tests = TESTS.replace("second_rule: 5", "second_rule: 7")
    code, prompts, staged = _encode(_args(tmp_path), [_answer(CHANGED, tests)])
    assert code == 0
    assert len(prompts) == len(staged) == 1
    module, companion = staged[0]
    assert _formulas(module) == {"first_rule": 3, "second_rule": 7}
    assert yaml.safe_load(module)["inputs"] == yaml.safe_load(MODULE)["inputs"]
    assert "second_rule: 7" in companion
    output = capsys.readouterr().out
    assert (
        "repair_candidate_changes:changed_rule:second_rule,changed_test:base case\n"
        in output
    )
    assert "retained_candidate_preflight" not in output


def test_the_first_prompt_holds_the_candidate_and_says_that_it_passes(tmp_path):
    _code, prompts, _staged = _encode(_args(tmp_path), [_answer(CHANGED)])
    prompt = " ".join(prompts[0].split())
    for words in (
        "The two files below pass the deterministic checks.",
        "The mandatory review findings in this prompt name what is wrong with them.",
        "Everything the findings do not name stays word for word",
        "An answer that equals these files is refused.",
        FINDING,
        " ".join(MODULE.split()),
        " ".join(TESTS.split()),
    ):
        assert words in prompt
    assert "failed deterministic validation" not in prompt
    assert "REJECTED CANDIDATE" not in prompt
    assert "rejected candidate" not in prompt


def test_the_rejected_prompt_is_unchanged():
    text = _format_validation_retry_candidate(
        ValidationRetryCandidate(MODULE, TESTS), target_file_name="2.yaml"
    )
    assert "untrusted generated data that failed deterministic" in text
    assert "BEGIN UNTRUSTED REJECTED CANDIDATE RULESPEC" in text
    assert "from this rejected candidate" in " ".join(text.split())
    assert "pass the deterministic checks" not in text


def test_an_older_refusal_of_the_candidate_is_not_in_the_prompt(tmp_path):
    with patch.object(
        cli, "_load_initial_validation_retry_feedback", return_value=("old refusal",)
    ):
        _code, prompts, _staged = _encode(_args(tmp_path), [_answer(CHANGED)])
    assert "old refusal" not in prompts[0]


@pytest.mark.parametrize(
    "same",
    [
        pytest.param(_answer(MODULE, TESTS), id="whole files"),
        pytest.param(_answer(MODULE_HEAD + "rules: []\n"), id="all left out"),
        pytest.param(
            _answer(CHANGED.replace("formula: 7", "formula: 5")), id="same rule again"
        ),
    ],
)
def test_an_equal_answer_is_refused_and_the_next_try_starts_from_the_candidate(
    tmp_path, capsys, same
):
    code, prompts, staged = _encode(_args(tmp_path), [same, _answer(CHANGED)])
    assert code == 0
    assert _formulas(staged[1][0]) == {"first_rule": 3, "second_rule": 7}
    output = capsys.readouterr().out
    assert "repair_candidate_changes:none\n" in output
    assert "repair_candidate_changes:changed_rule:second_rule\n" in output
    second = " ".join(prompts[1].split())
    assert f"{REPAIR_ANSWER_REFUSED}it equals the repair candidate" in second
    assert "The previous answer was refused" in second
    assert "The two files below pass the deterministic checks." in second
    assert " ".join(MODULE.split()) in second


def test_equal_answers_on_every_try_never_succeed(tmp_path):
    args = _args(tmp_path, escalation_enabled=False)
    assert _encode(args, [_answer(MODULE, TESTS)])[0] == 1
    same = [_answer(MODULE, TESTS)] * 4  # the first try and three more
    (tmp_path / "again").mkdir()
    assert _encode(_args(tmp_path / "again"), same)[0] == 1


def test_a_change_that_the_encoder_takes_back_is_no_answer(tmp_path, capsys):
    def undo(rulespec_file):
        rulespec_file.write_text(MODULE.replace("Made-up", "Bound"))
        return ()

    args = _args(tmp_path, escalation_enabled=False)
    assert _encode(args, [_answer(CHANGED)], [undo])[0] == 1
    assert "repair_candidate_changes:changed_module.summary\n" in (
        capsys.readouterr().out
    )


def test_a_try_after_an_answer_that_was_not_laid_over_starts_from_the_candidate(
    tmp_path, capsys
):
    code, prompts, staged = _encode(
        _args(tmp_path), [_answer(UNREADABLE), _answer(CHANGED)]
    )
    assert code == 0
    assert staged[0] == (MODULE, TESTS)
    assert _formulas(staged[1][0]) == {"first_rule": 3, "second_rule": 7}
    second = " ".join(prompts[1].split())
    assert "it could not be laid over the repair candidate" in second
    assert " ".join(MODULE.split()) in second
    assert "The two files below pass the deterministic checks." in second
    assert "repair_candidate_overlay_skipped:" in capsys.readouterr().out


def test_a_later_overlay_failure_goes_back_to_the_candidate_not_to_the_draft(tmp_path):
    draft = _answer(CHANGED.replace("formula: 7", "formula: 6"))
    code, prompts, staged = _encode(
        _args(tmp_path),
        [draft, _answer(UNREADABLE), _answer(CHANGED)],
        [("the rate is not 6",)],
    )
    assert code == 0
    assert "the rate is not 6" in prompts[1]
    assert "formula: 6" in prompts[1]
    assert "REJECTED CANDIDATE RULESPEC" in prompts[1]
    assert staged[1] == (MODULE, TESTS)
    assert "formula: 6" not in prompts[2]
    assert " ".join(MODULE.split()) in " ".join(prompts[2].split())
    assert _formulas(staged[2][0]) == {"first_rule": 3, "second_rule": 7}


def test_an_unusable_draft_never_replaces_the_candidate(tmp_path):
    draft = _answer(CHANGED.replace("formula: 7", "formula: 6"))
    short = _answer(MODULE_HEAD + "rules: []\n")
    overlay = evals._overlay_validation_retry_candidate
    calls = []

    def second_base_is_unusable(*args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise evals._PreservedRepairOverlayError("the draft takes no overlay")
        return overlay(*args, **kwargs)

    with patch.object(
        evals,
        "_overlay_validation_retry_candidate",
        side_effect=second_base_is_unusable,
    ):
        _code, prompts, staged = _encode(
            _args(tmp_path), [draft, short, _answer(CHANGED)], [("the rate is not 6",)]
        )
    assert staged[1] == (MODULE, TESTS)
    assert " ".join(MODULE.split()) in " ".join(prompts[2].split())


def test_a_refused_answer_does_not_outrank_a_later_draft(tmp_path):
    draft = _answer(CHANGED.replace("formula: 7", "formula: 6"))
    _code, prompts, _staged = _encode(
        _args(tmp_path),
        [_answer(MODULE, TESTS), draft, _answer(CHANGED)],
        [(), ("the rate is not 6", "and it has no case")],
    )
    assert "the rate is not 6" in prompts[2]
    assert "formula: 6" in prompts[2]


def test_a_candidate_that_the_checks_refuse_is_not_called_passing_again(tmp_path):
    _code, prompts, _staged = _encode(
        _args(tmp_path),
        [_answer(MODULE, TESTS), _answer(CHANGED)],
        [("the candidate itself fails",)],
    )
    assert "the candidate itself fails" in prompts[1]
    assert "pass the deterministic checks" not in prompts[1]
    assert "REJECTED CANDIDATE RULESPEC" in prompts[1]


# The comparison


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("formula: 5", "formula: 5.0", ("changed_rule:second_rule",)),
        ("formula: 5", "formula: 1", ("changed_rule:second_rule",)),
        ("dtype: Money", "dtype: Count", ("changed_input:income",)),
        ("name: income", "name: wages", ("removed_input:income", "added_input:wages")),
        ("Made-up module.", "Other.", ("changed_module.summary",)),
        ("format: rulespec/v1", "format: rulespec/v1 # note", ()),
        (
            "inputs:",
            "imports: ['us:a#b']\ninputs:",
            ("added_import:us:a#b",),
        ),
    ],
)
def test_the_comparison_names_what_differs(tmp_path, old, new, expected):
    target = tmp_path / "2.yaml"
    target.write_text(MODULE.replace(old, new))
    target.with_suffix(".test.yaml").write_text(TESTS)
    candidate = ValidationRetryCandidate(MODULE, TESTS)
    assert _repair_candidate_changes(target, candidate) == expected


def test_true_and_one_differ(tmp_path):
    target = tmp_path / "2.yaml"
    target.write_text(MODULE.replace("formula: 5", "formula: true"))
    target.with_suffix(".test.yaml").write_text(TESTS)
    candidate = ValidationRetryCandidate(
        MODULE.replace("formula: 5", "formula: 1"), TESTS
    )
    assert _repair_candidate_changes(target, candidate) == ("changed_rule:second_rule",)


# The hosted signing run


def test_the_signing_run_gets_the_same_call_as_before(tmp_path, monkeypatch):
    """Its options leave the switch off, and the call holds nothing new."""

    encode_call = WORKFLOW.read_text().split("local -a args=(", 1)[1]
    encode_call = encode_call.split('args+=("$citation")', 1)[0]
    assert "/opt/axiom-verification/axiom-encode encode" in encode_call
    options = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]+", encode_call))
    assert {
        "--apply",
        "--review-findings",
        "--repair-candidate-root",
        "--repair-candidate-tests-only",
    } <= options
    assert "--generate-from-repair-candidate" not in options
    argv = ["axiom-encode", "encode", "us/statute/26/1/j/2", "--apply"]
    for option in (
        "--corpus-path",
        "--axiom-rules-engine-path",
        "--policy-repo-path",
        "--review-findings",
        "--repair-candidate-root",
        "--repair-candidate-path",
        "--repair-candidate-rulespec-sha256",
        "--repair-candidate-tests-sha256",
    ):
        argv += [option, "x"]
    with (
        patch("sys.argv", argv),
        patch("axiom_encode.cli.cmd_encode") as command,
    ):
        cli.main()
    parsed = command.call_args.args[0]
    assert parsed.generate_from_repair_candidate is False

    cli_fixtures.install_test_eval_evidence_keys(
        monkeypatch,
        apply_private_key=cli_fixtures.TEST_APPLY_PRIVATE_KEY_B64,
        apply_public_key=cli_fixtures.TEST_APPLY_PUBLIC_KEY_B64,
    )
    args = _args(
        tmp_path,
        apply=True,
        generate_from_repair_candidate=parsed.generate_from_repair_candidate,
    )
    code, _generated, _validated, run, _validate, _apply = (
        cli_fixtures.TestCmdEncode()._run_validator_escalation_case(
            args, [(False, ["first try refused"]), (True, [])]
        )
    )
    assert code == 0
    first, second = (call.kwargs for call in run.call_args_list)
    assert set(first) == set(second) == SIGNING_RUN_KEYWORDS
    assert first["accept_valid_retry_candidate"] is True
    assert second["accept_valid_retry_candidate"] is False
    assert first["validation_retry_candidate"].rulespec == MODULE
    assert "rejected-attempt-1" in second["validation_retry_candidate"].rulespec
    for call in (first, second):
        assert call["validation_retry_candidate"].context_role == "rejected"
    assert second["validation_retry_feedback"] == ("first try refused",)
