"""`encode --write-candidate-review-record`: the encode's own review, kept.

The encode runs for real: the retry loop, the eval, the source binding and the
reviewer code. Stand-ins: the generating model (``GENERATED``), the engine
compile, the CI stage and the reviewer CLI. The record is then given to the
checks of the signing side: ``review-record verify`` and
``promote-reviewed-candidate --require-review-record``.
"""

from __future__ import annotations

import copy
import getpass
import hashlib
import json
import re
import subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import auto_promotion_gate as gate
from axiom_encode import candidate_review_record as crr
from axiom_encode import candidate_review_status as crs
from axiom_encode import cli
from axiom_encode import encode_review_record as err
from axiom_encode.checks import ValidationIssue
from axiom_encode.harness.evals import EvalPromptResponse
from axiom_encode.harness.validator_pipeline import ValidationResult
from tests import test_candidate_review_status as status_cases
from tests.test_candidate_review_record import CLEAN, FAIL, PASS, scripted
from tests.test_check_enforcement import GATES
from tests.test_cli import (
    TestCmdEncode as _CmdEncode,
)
from tests.test_cli import (
    _reviewed_candidate_binding,
    _write_reviewed_rulespec_records,
)
from tests.test_generalist_review_promotion import _Promotion
from tests.test_review_record_promotion import run_cli, write_document

CITATION = "us/statute/7/2015/f"
MODULE_PATH = "us/statutes/7/2015/f.yaml"
SOURCE = "A household is eligible unless a member is disqualified."
GENERATED = (
    "format: rulespec/v1\n"
    "module:\n"
    "  source_verification:\n"
    f"    corpus_citation_path: {CITATION}\n"
    "rules:\n"
    "  - name: probe_value\n"
)
COMPANION = "[]\n"
LINE = "  candidate_review_record="


class Encode:
    """One non-apply encode of the synthetic unit, every model scripted."""

    def __init__(self, tmp_path: Path):
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.root = tmp_path
        self.file = tmp_path / "record.json"
        self.raw = tmp_path / "record.json.raw.txt"
        self.args = _CmdEncode()._make_args(
            tmp_path, citation=CITATION, sync=False, corpus_body=SOURCE
        )
        self.args.write_candidate_review_record = self.file
        self.args.axiom_compose_path = None
        self.args.require_complete_source_unit = False
        self.args.replacement_trial = False
        self.generated: list[tuple[str, str]] = []
        self.prompts: list[str] = []
        self.generation_prompts: list[str] = []

    @property
    def module(self) -> Path:
        return self.root / "out/codex-test-model/statutes/7/2015/f.yaml"

    @property
    def companion(self) -> Path:
        return self.module.with_name("f.test.yaml")

    def run(self, review=PASS, *, ci=(), files=None, extra=(), after=None) -> int:
        """Encode; ``ci`` holds the CI result of each evaluation, then passes."""

        files = list(files or [(GENERATED, COMPANION)])
        ci = list(ci)
        reviewer = scripted(review)

        def generate(**call):
            self.generation_prompts.append(call["prompt"])
            module, companion = files.pop(0) if len(files) > 1 else files[0]
            output = call["output_file"]
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(module)
            test = output.with_name(output.stem + ".test.yaml")
            test.write_text(companion)
            return (
                EvalPromptResponse(text="generated", duration_ms=1),
                True,
                0,
                frozenset({output, test}),
            )

        def review_call(prompt, **kwargs):
            self.prompts.append(prompt)
            return reviewer(prompt, **kwargs)

        def ci_stage(_pipeline, _path):
            return ci.pop(0) if ci else ValidationResult("ci", True)

        pipeline = "axiom_encode.harness.validator_pipeline."
        real_outcome = cli._record_encode_outcome

        def record_outcome(**kwargs):
            manifest = real_outcome(**kwargs)
            if after is not None:
                after(self)
            return manifest

        with ExitStack() as stack:
            for target, kwargs in {
                "axiom_encode.cli.codex_auth_error": {"return_value": None},
                "axiom_encode.harness.evals."
                "_run_prompt_eval_with_empty_artifact_retry": {"side_effect": generate},
                "axiom_encode.cli._record_encode_outcome": {
                    "side_effect": record_outcome
                },
                pipeline + "run_claude_code": {"side_effect": review_call},
                pipeline + "ValidatorPipeline._run_compile_check": {
                    "new": lambda _self, _path: ValidationResult("compile", True)
                },
                pipeline + "ValidatorPipeline._run_ci": {"new": ci_stage},
            }.items():
                stack.enter_context(patch(target, **kwargs))
            for context in extra:
                stack.enter_context(context)
            with pytest.raises(SystemExit) as exit_info:
                cli.cmd_encode(self.args)
        return exit_info.value.code


def said(capsys) -> str:
    """The one line that the run printed about the record."""

    (line,) = [
        line for line in capsys.readouterr().out.splitlines() if line.startswith(LINE)
    ]
    return line[len(LINE) :]


def _written(encode: Encode, status: str = "passed", advisory: int = 0) -> str:
    return f"written status={status} advisory_findings={advisory} file={encode.file}"


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def signing_side(tmp_path: Path, encode: Encode) -> _Promotion:
    """A candidate commit that holds exactly the files the encode left."""

    promotion = _Promotion(tmp_path)
    promotion.rule.write_bytes(encode.module.read_bytes())
    promotion.companion.write_bytes(encode.companion.read_bytes())
    commit(promotion)
    return promotion


def commit(promotion: _Promotion) -> None:
    git = ["git", "-C", str(promotion.repo)]
    subprocess.run([*git, "commit", "-am", "x"], check=True, capture_output=True)
    promotion.ref = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True)
    promotion.ref = promotion.ref.strip()
    promotion.args.reviewed_rulespec_ref = promotion.ref
    promotion.record_root = _write_reviewed_rulespec_records(
        promotion.repo.parent / f"refs-{promotion.ref[:8]}",
        (
            "us",
            promotion.ref,
            _reviewed_candidate_binding(promotion.rule, promotion.companion),
        ),
    )


# --- The record of a clean candidate --------------------------------------------


def test_the_signing_side_admits_the_record_unchanged(tmp_path, capsys):
    encode = Encode(tmp_path / "e")
    assert encode.run() == 0
    assert said(capsys) == _written(encode)
    record = json.loads(encode.file.read_text())
    promotion = signing_side(tmp_path / "p", encode)
    arguments = ("--repo", str(promotion.repo), "--citation", CITATION)
    assert run_cli("verify", *arguments, "--record-file", str(encode.file)) == 0
    # Through the candidate pull request body, as it travels.
    body = tmp_path / "body.md"
    assert run_cli("render", "--record-file", str(encode.file), "--out", str(body)) == 0
    assert crr.extract_records(body.read_text()) == [record]
    promotion.args.require_review_record = write_document(
        tmp_path, [record], promotion.ref
    )
    promotion.run()
    assert promotion.order == ["validate", "sign"]
    assert promotion.prompts == []


@pytest.mark.parametrize("changed", ["rule", "companion"])
def test_the_signing_side_refuses_bytes_changed_after_the_review(
    tmp_path, capsys, changed
):
    encode = Encode(tmp_path / "e")
    assert encode.run() == 0
    record = json.loads(encode.file.read_text())
    promotion = signing_side(tmp_path / "p", encode)
    path = getattr(promotion, changed)
    path.write_text(path.read_text() + "# later edit\n")
    commit(promotion)
    arguments = ("--repo", str(promotion.repo), "--citation", CITATION)
    assert run_cli("verify", *arguments, "--record-file", str(encode.file)) == 1
    assert "changed after the review" in capsys.readouterr().out
    promotion.args.require_review_record = write_document(
        tmp_path, [record], promotion.ref
    )
    with pytest.raises(RuntimeError, match="changed after the review"):
        promotion.run()
    assert promotion.signed == []


def test_the_record_holds_what_the_reviewer_read(tmp_path):
    encode = Encode(tmp_path)
    assert encode.run() == 0
    record = json.loads(encode.file.read_text())
    (prompt,) = encode.prompts
    digest = sha(prompt.encode())
    assert record["reviewers"][0]["prompt_sha256"] == digest
    assert record["calls"] == [
        {
            "index": 1,
            "total": 1,
            "status": "passed",
            "score": 9.0,
            "prompt_sha256": digest,
        }
    ]
    assert encode.raw.read_text() == PASS
    assert record["raw_output_sha256"] == sha(PASS.encode())
    assert [item["text"] for item in record["findings"]] == [
        "The test names are terse."
    ]
    assert record["reviewed"] == {
        "rulespec_sha256": sha(encode.module.read_bytes()),
        "companion_sha256": sha(encode.companion.read_bytes()),
        "commit": None,
    }
    embedded = record["generalist_review"]
    assert embedded["reviewed"]["source_sha256"] == sha(SOURCE.encode())
    assert record["encoder"]["version"] == cli.__version__
    assert record["run"]["id"].startswith("local:")
    assert record["run"]["attempt"] == 1
    # The binder wrote the pin before the review, so the reviewer read it.
    assert "source_sha256: " in encode.module.read_text()
    assert encode.module.read_text() in prompt
    # Nothing of this machine.
    text = encode.file.read_text()
    assert str(tmp_path) not in text and str(Path.home()) not in text


def test_a_chunked_review_lists_every_call(tmp_path, capsys):
    encode = Encode(tmp_path)
    rules = "".join(
        f"  - name: probe_{n}\n    note: {'text ' * 150}\n" for n in range(40)
    )
    module = GENERATED + rules
    assert encode.run(CLEAN, files=[(module, COMPANION)]) == 0
    assert said(capsys) == _written(encode)
    record = json.loads(encode.file.read_text())
    assert len(encode.prompts) > 1
    assert [call["prompt_sha256"] for call in record["calls"]] == [
        sha(prompt.encode()) for prompt in encode.prompts
    ]
    assert encode.raw.read_text() == "\n".join([CLEAN] * len(encode.prompts))


# --- No change of what a model reads --------------------------------------------


def _advisory() -> ValidationResult:
    issue = ValidationIssue("[complete-source-unit] Two gates.", check=GATES)
    return ValidationResult("ci", True, advisory_issues=[issue])


@pytest.mark.parametrize("ci", [[], [_advisory]], ids=["plain", "advisory"])
def test_the_model_calls_are_the_same_with_and_without_the_option(tmp_path, capsys, ci):
    outcomes = []
    for target in (Path("record.json"), None):
        encode = Encode(tmp_path / str(target))
        if target is None:
            encode.args.write_candidate_review_record = None
        code = encode.run(ci=[make() for make in ci])
        printed = capsys.readouterr().out
        assert (LINE in printed) is (target is not None)
        assert encode.file.exists() is encode.raw.exists() is (target is not None)
        # The generation prompt names its own workspace directory.
        prompts = [
            text.replace(str(encode.root), "ROOT") for text in encode.generation_prompts
        ]
        outcomes.append((code, encode.prompts, prompts, encode.module.read_bytes()))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0] == 0 and len(outcomes[0][1]) == len(outcomes[0][2]) == 1


def test_the_prompt_is_the_one_of_review_record_create(tmp_path):
    """Without an advisory finding the two reviews read the same text."""

    encode = Encode(tmp_path / "e")
    assert encode.run() == 0
    record = json.loads(encode.file.read_text())
    promotion = signing_side(tmp_path / "p", encode)
    prompts = []

    def reviewer(prompt, **_kwargs):
        prompts.append(prompt)
        return PASS, 0

    release = encode.args.corpus_release
    with (
        patch(
            "axiom_encode.cli.load_rulespec_local_corpus_release", return_value=release
        ),
        patch(
            "axiom_encode.harness.validator_pipeline.run_claude_code",
            side_effect=reviewer,
        ),
    ):
        out = tmp_path / "created.json"
        assert (
            run_cli(
                "create",
                *("--repo", str(promotion.repo), "--citation", CITATION),
                *("--corpus-path", str(encode.args.corpus_path), "--out", str(out)),
                *("--run-id", record["run"]["id"]),
            )
            == 0
        )
    assert prompts == encode.prompts
    created = json.loads(out.read_text())
    # The two records differ only in the commit and in the time.
    assert created["reviewed"].pop("commit") == promotion.ref
    assert record["reviewed"].pop("commit") is None
    assert created.pop("created_at") and record.pop("created_at")
    assert created == record


# --- No record ------------------------------------------------------------------


def _not_written(capsys, encode: Encode, reason: str, status: str = "none") -> None:
    line = said(capsys)
    head, found = line.split(" reason=", 1)
    assert head == f"not_written status={status} advisory_findings=0"
    assert reason in found
    assert not encode.file.exists() and not encode.raw.exists()


@pytest.mark.parametrize(
    "review,reason",
    [
        ("not JSON", "reviewer_error"),
        ((("no login", 1),), "reviewer_error"),
        # A score without the reviewer's own ``passed`` is no verdict.
        ('{"score": 9.0, "blocking_issues": []}', "unreadable_review_result"),
    ],
    ids=["not-json", "refused", "no-explicit-pass"],
)
def test_a_review_without_a_verdict_leaves_no_record(tmp_path, capsys, review, reason):
    encode = Encode(tmp_path)
    # The review does not decide the encode, and the option changes nothing.
    assert encode.run(list(review) if isinstance(review, tuple) else review) == 0
    _not_written(
        capsys, encode, f"no verdict for the bytes on disk ({reason}", "unavailable"
    )


def test_a_candidate_that_failed_a_gate_leaves_no_record(tmp_path, capsys):
    encode = Encode(tmp_path)
    failed = ValidationResult("ci", False, issues=["refused"], error="refused")
    assert encode.run(ci=[failed, copy.deepcopy(failed)]) == 1
    assert encode.prompts == []
    _not_written(capsys, encode, "the candidate is not clean (standalone_failed)")


def test_a_candidate_refused_after_its_review_leaves_no_record(tmp_path, capsys):
    """The numeric checks of the eval run after the reviewer."""

    encode = Encode(tmp_path)
    late = patch(
        "axiom_encode.harness.evals.find_admin_agency_aggregate_entity_issues",
        return_value=["late refusal"],
    )
    assert encode.run(extra=[late]) == 1
    assert len(encode.prompts) == 1
    _not_written(
        capsys, encode, "the candidate is not clean (standalone_failed)", "passed"
    )


@pytest.mark.parametrize("name", ["module", "companion"])
@pytest.mark.parametrize(
    "edit",
    [
        lambda text: text.replace("probe_value", "other_value") + "- {}\n",
        # The same loaded value: the content digest of the v2 record is equal,
        # so only the byte digests of the reviewer call refuse it.
        lambda text: text + "# a comment\n",
    ],
    ids=["value", "comment"],
)
@pytest.mark.parametrize("review", [PASS, FAIL], ids=["passed", "failed"])
def test_bytes_changed_after_the_review_leave_no_record(
    tmp_path, capsys, name, edit, review
):
    encode = Encode(tmp_path)

    def change(run):
        path = getattr(run, name)
        path.write_text(edit(path.read_text()))

    assert encode.run(review, after=change) == 0
    line = said(capsys)
    assert line.startswith("not_written ")
    assert "reviewed_content_not_applied" in line or "changed after the review" in line
    assert not encode.file.exists() and not encode.raw.exists()


def test_a_repair_after_the_review_gets_the_record_of_the_second_review(
    tmp_path, capsys
):
    """The first review read other bytes; its verdict is not the record."""

    encode = Encode(tmp_path)
    issues = [["late refusal"], []]

    def repair(*, rulespec_file, issues, **_kwargs):
        if not issues:
            return []
        text = rulespec_file.read_text()
        rulespec_file.write_text(text.replace("probe_value", "repaired_value"))
        return ["synthetic_repair"]

    extra = [
        patch(
            "axiom_encode.harness.evals.find_admin_agency_aggregate_entity_issues",
            side_effect=lambda *_a, **_k: issues.pop(0),
        ),
        patch(
            "axiom_encode.harness.evals._apply_generated_eval_repairs",
            side_effect=repair,
        ),
    ]
    assert encode.run([PASS, CLEAN], extra=extra) == 0
    assert said(capsys) == _written(encode)
    record = json.loads(encode.file.read_text())
    first, second = encode.prompts
    assert "probe_value" in first and "repaired_value" in second
    assert record["generalist_review"]["prompt_sha256"] == sha(second.encode())
    assert record["reviewed"]["rulespec_sha256"] == sha(encode.module.read_bytes())
    assert record["run"]["attempt"] == 2
    assert encode.raw.read_text() == CLEAN


def test_a_retry_gets_the_record_of_the_last_try(tmp_path, capsys):
    encode = Encode(tmp_path)
    encode.args.escalation_enabled = True
    encode.args.escalation_model = encode.args.model
    encode.args.escalate_after = 2
    issues = [["late refusal"], []]
    late = patch(
        "axiom_encode.harness.evals.find_admin_agency_aggregate_entity_issues",
        side_effect=lambda *_a, **_k: issues.pop(0),
    )
    files = [
        (GENERATED, COMPANION),
        (GENERATED.replace("probe_value", "retried_value"), COMPANION),
    ]
    no_repair = patch(
        "axiom_encode.harness.evals._apply_generated_eval_repairs", return_value=[]
    )
    assert encode.run([FAIL, CLEAN], files=files, extra=[late, no_repair]) == 0
    assert said(capsys) == _written(encode)
    record = json.loads(encode.file.read_text())
    assert "retried_value" in encode.prompts[-1]
    assert record["generalist_review"]["prompt_sha256"] == sha(
        encode.prompts[-1].encode()
    )
    assert record["reviewed"]["rulespec_sha256"] == sha(encode.module.read_bytes())
    assert record["run"]["attempt"] == 2


def test_a_review_before_a_round_without_one_is_counted(tmp_path, capsys):
    """Try 1 is reviewed, repaired and then refused by the CI stage without a
    second review; the review of try 2 is the second one of the run."""

    encode = Encode(tmp_path)
    encode.args.escalation_enabled = True
    encode.args.escalation_model = encode.args.model
    encode.args.escalate_after = 2
    late, repairs = [["late refusal"]], [["synthetic_repair"]]

    def repair(*, rulespec_file, **_kwargs):
        if not repairs:
            return []
        text = rulespec_file.read_text()
        rulespec_file.write_text(text.replace("probe_value", "broken_value"))
        return repairs.pop(0)

    extra = [
        patch(
            "axiom_encode.harness.evals.find_admin_agency_aggregate_entity_issues",
            side_effect=lambda *_a, **_k: late.pop(0) if late else [],
        ),
        patch(
            "axiom_encode.harness.evals._apply_generated_eval_repairs",
            side_effect=repair,
        ),
    ]
    refused = ValidationResult("ci", False, issues=["refused"], error="refused")
    ci = [ValidationResult("ci", True), refused]
    assert encode.run([FAIL, CLEAN], ci=ci, extra=extra) == 0
    assert said(capsys) == _written(encode)
    assert len(encode.prompts) == 2 and len(encode.generation_prompts) == 2
    assert json.loads(encode.file.read_text())["run"]["attempt"] == 2


def test_a_module_with_zero_rules_leaves_no_record(tmp_path, capsys):
    encode = Encode(tmp_path)
    empty = GENERATED.replace("rules:\n  - name: probe_value\n", "rules: []\n")
    assert encode.run(files=[(empty, COMPANION)]) == 0
    assert len(encode.prompts) == 1
    _not_written(capsys, encode, "[admission:non-computational-module]", "unbound")


def _replay(encode: Encode, capsys, *, outcome=(), result=()) -> None:
    """Run a clean encode, then ask for its record with changed facts."""

    calls = []
    name = "axiom_encode.cli.write_encode_review_record"
    capture = patch(name, side_effect=lambda *a, **k: calls.append((a, k)))
    exit_status = encode.run(extra=[capture])
    assert exit_status == 0
    ((args, target, final, final_outcome), kwargs) = calls[0]
    for field, value in dict(result).items():
        setattr(final, field, value)
    capsys.readouterr()
    changed = {**final_outcome, **dict(outcome)}
    err.write_encode_review_record(args, target, final, changed, **kwargs)


def test_the_replay_of_a_clean_encode_writes_the_record(tmp_path, capsys):
    encode = Encode(tmp_path)
    _replay(encode, capsys)
    assert said(capsys) == _written(encode)


@pytest.mark.parametrize(
    "outcome",
    [{"final_success": False}, {"status": "replacement_trial"}],
    ids=["not-final", "other-status"],
)
def test_an_outcome_that_is_not_clean_leaves_no_record(tmp_path, capsys, outcome):
    encode = Encode(tmp_path)
    _replay(encode, capsys, outcome=outcome)
    _not_written(capsys, encode, "the candidate is not clean", "passed")


def test_a_candidate_at_another_path_leaves_no_record(tmp_path, capsys):
    encode = Encode(tmp_path)
    _replay(encode, capsys, result={"citation": "us/statute/7/2015/e"})
    reason = "not at the RuleSpec path of us/statute/7/2015/e"
    _not_written(capsys, encode, reason, "unbound")


def test_a_candidate_that_no_reviewer_read_leaves_no_record(tmp_path, capsys):
    encode = Encode(tmp_path)
    encode.args.skip_reviewers = True
    # Past the check of the request: a skipped reviewer has no result to keep.
    allowed = patch("axiom_encode.cli.check_encode_review_record_request")
    assert encode.run(extra=[allowed]) == 0
    assert encode.prompts == []
    _not_written(capsys, encode, "no reviewer ran on the final candidate")


def _finding(text: str) -> str:
    reply = {"score": 9.0, "passed": True, "blocking_issues": []}
    return json.dumps({**reply, "non_blocking_issues": [text]})


@pytest.mark.parametrize(
    "finding,reason",
    [
        ("See /Users/someone/checkout/f.yaml.", "a machine-local path"),
        # In the JSON text a letter or a digit stands before these two paths.
        ("See:\n/Users/someone/checkout/f.yaml", "a machine-local path"),
        ("dash\u2014/Users/someone/x", "a machine-local path"),
        ("See /Volumes/disk/x.", "a machine-local path"),
        ("Ask someone@example.org.", "an e-mail address"),
        ("See /data/{login}/f.yaml.", "the login name"),
        ("See /data/{LOGIN}/f.yaml.", "the login name"),
        ("Ask {login}@workstation.", "the login name"),
    ],
)
def test_a_finding_with_a_local_detail_leaves_no_record(
    tmp_path, capsys, finding, reason
):
    encode = Encode(tmp_path)
    login = getpass.getuser()
    text = finding.format(login=login.lower(), LOGIN=login.upper())
    assert encode.run(_finding(text)) == 0
    _not_written(capsys, encode, f"findings cannot be recorded: {reason}", "passed")


@pytest.mark.parametrize(
    "name", ["output", "policy_repo_path", "corpus_path", "axiom_rules_path", "home"]
)
def test_the_directories_of_the_run_are_local_wherever_they_are(tmp_path, capsys, name):
    """Also when no usual start of a local path gives them away."""

    encode = Encode(tmp_path / "e")
    home = tmp_path / "h"
    path = home if name == "home" else getattr(encode.args, name)
    extra = [
        patch.object(err, "_LOCAL_PATH", re.compile(r"(?!)")),
        patch.object(err.getpass, "getuser", return_value="nobody-here"),
        patch.object(err.Path, "home", return_value=home),
    ]
    assert encode.run(_finding(f"See {path}/f.yaml."), extra=extra) == 0
    _not_written(capsys, encode, "cannot be recorded: a machine-local path", "passed")


@pytest.mark.parametrize("login", ["max", "will", "admin", "axiom", "root"])
def test_ordinary_words_are_no_local_detail(tmp_path, capsys, login):
    """A login name that is a word, and a version pin, refuse nothing."""

    encode = Encode(tmp_path)
    text = (
        "The min/max benefit will need an admin check at the root; "
        "policyengine-us@1.2.3 differs, see us:statutes/7/2015@2026-01.x."
    )
    login_name = patch("getpass.getuser", return_value=login)
    assert encode.run(_finding(text), extra=[login_name]) == 0
    assert said(capsys) == _written(encode)


# --- A review that did not pass ---------------------------------------------------


@pytest.mark.parametrize("clean", [True, False], ids=["clean", "not-clean"])
def test_a_failed_review_is_recorded_and_admits_nothing(tmp_path, capsys, clean):
    encode = Encode(tmp_path)
    late = patch(
        "axiom_encode.harness.evals.find_admin_agency_aggregate_entity_issues",
        return_value=[] if clean else ["late refusal"],
    )
    assert encode.run(FAIL, extra=[late]) == (0 if clean else 1)
    assert said(capsys) == _written(encode, "failed")
    assert encode.raw.read_text() == FAIL
    record = crr.load_record_file_text(encode.file.read_text())
    assert record["status"] == "failed" and crr.record_issues(record) == []
    digests = [sha(path.read_bytes()) for path in (encode.module, encode.companion)]
    assert record["reviewed"] == dict(
        zip(("rulespec_sha256", "companion_sha256", "commit"), (*digests, None))
    )
    with pytest.raises(crr.ReviewRecordError, match="status is failed, not passed"):
        crr.require_passed_unit_records(
            [record],
            [(CITATION, MODULE_PATH, *digests)],
            encoder_version=cli.__version__,
        )


def test_a_record_that_the_signing_side_refuses_is_not_written(tmp_path, capsys):
    encode = Encode(tmp_path)
    refusal = crr.ReviewRecordError("the signing side refuses")
    refuses = patch.object(err, "require_passed_unit_records", side_effect=refusal)
    assert encode.run(extra=[refuses]) == 0
    _not_written(capsys, encode, "the signing side refuses", "passed")


def test_a_second_review_of_bytes_that_failed_is_not_published(tmp_path, monkeypatch):
    """The publisher counts the failed record that the encode wrote, and then
    refuses a passed one for the same bytes."""

    failed, second = Encode(tmp_path / "a"), Encode(tmp_path / "b")
    assert failed.run(FAIL) == 0 and second.run(PASS) == 0
    assert failed.module.read_bytes() == second.module.read_bytes()
    promotion = signing_side(tmp_path / "p", second)

    def publish(encode, **changes):
        shown = [crr.load_record_file_text(encode.file.read_text())]
        body = crr.render_blocks(shown)
        api = status_cases.scripted_api(promotion.ref, body=body)
        return status_cases.script.publish(
            repository=status_cases.REPOSITORY,
            pull_request=3556,
            head=promotion.ref,
            repo=promotion.repo,
            record_files=[encode.file],
            ledger_path=tmp_path / "ledger.json",
            api=api,
            **changes,
        )

    # Nobody is enrolled: nothing is published, and the review still counts.
    with pytest.raises(crs.PublishRefused, match="not an enrolled"):
        publish(failed, new_ledger=True)
    ledger = json.loads((tmp_path / "ledger.json").read_text())
    assert [entry["status"] for entry in ledger["entries"]] == ["failed"]
    trusted = {status_cases.PUBLISHER_ID: status_cases.PUBLISHER}
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", trusted)
    with pytest.raises(crs.PublishRefused, match="these bytes were already reviewed"):
        publish(second)
    assert publish(failed)["state"] == "failure"


@pytest.mark.parametrize(
    "issues,withheld",
    [
        (["See /private/tmp/secret/f.yaml."], "a machine-local path"),
        (["Ask secret@example.org."], "an e-mail address"),
        ([f"secret {n}" for n in range(65)], "more than 64 findings"),
    ],
    ids=["path", "e-mail", "too-many"],
)
def test_a_failed_review_stays_known_when_its_findings_are_withheld(
    tmp_path, capsys, issues, withheld
):
    encode, second = Encode(tmp_path / "a"), Encode(tmp_path / "b")
    reply = {"score": 3.0, "passed": False, "blocking_issues": issues}
    assert encode.run(json.dumps(reply)) == 0
    assert said(capsys) == _written(encode, "error")
    text = encode.file.read_text()
    assert "secret" not in text and "/private" not in text
    record = crr.load_record_file_text(text)
    assert crr.record_issues(record) == [] and record["findings"] == []
    assert record["error"] == (
        f"the review failed; its findings are withheld: {withheld}"
    )
    assert record["generalist_review"]["status"] == "failed"
    assert record["raw_output_sha256"] == sha(encode.raw.read_bytes())
    (prompt,) = encode.prompts
    (call,) = record["calls"]
    assert (call["status"], call["prompt_sha256"]) == ("failed", sha(prompt.encode()))
    digests = [sha(path.read_bytes()) for path in (encode.module, encode.companion)]
    unit = (CITATION, MODULE_PATH, *digests)
    with pytest.raises(crr.ReviewRecordError, match="not passed"):
        crr.require_passed_unit_records(
            [record], [unit], encoder_version=cli.__version__
        )
    # The publisher counts it, and refuses a later pass of the same bytes.
    assert second.run(PASS) == 0
    passed = crr.load_record_file_text(second.file.read_text())
    ledger = crs.count_reviews(crs.empty_ledger(), [record])
    assert [entry["status"] for entry in ledger["entries"]] == ["error"]
    with pytest.raises(crs.PublishRefused, match="these bytes were already reviewed"):
        crs._ledger_step(ledger, passed)


@pytest.mark.parametrize("passed", [False, True], ids=["failed", "passed"])
@pytest.mark.parametrize(
    "detail,withheld",
    [
        ("secretname@example.org", "an e-mail address"),
        ("/Users/secretname/checkout/f.yaml", "a machine-local path"),
    ],
    ids=["e-mail", "path"],
)
def test_a_local_detail_across_the_cut_of_a_finding_is_found(
    tmp_path, capsys, detail, withheld, passed
):
    """A finding text is cut at 1,000 characters; the rest is not in a record."""

    encode = Encode(tmp_path)
    # The cut leaves "secretname" of the address and "/Use" of the path.
    kept = 10 if "@" in detail else 4
    text = "x" * (crr.DEFAULT_MAX_FINDING_CHARS - kept - 1) + " " + detail
    reply = {"score": 9.0 if passed else 3.0, "passed": passed}
    reply["blocking_issues"] = [] if passed else [text]
    reply["non_blocking_issues"] = [text] if passed else []
    assert encode.run(json.dumps(reply)) == 0
    if passed:
        reason = f"findings cannot be recorded: {withheld}"
        _not_written(capsys, encode, reason, "passed")
        return
    assert said(capsys) == _written(encode, "error")
    record = crr.load_record_file_text(encode.file.read_text())
    assert record["error"].endswith(f"findings are withheld: {withheld}")
    assert record["findings"] == [] and "secret" not in encode.file.read_text()


def test_a_failed_review_that_forms_no_record_stays_known(tmp_path, capsys):
    encode = Encode(tmp_path)
    refusal = crr.ReviewRecordError("a reason that quotes a finding")
    refuses = patch.object(err, "build_candidate_review_record", side_effect=refusal)
    assert encode.run(FAIL, extra=[refuses]) == 0
    assert said(capsys) == _written(encode, "error")
    record = crr.load_record_file_text(encode.file.read_text())
    assert record["error"].endswith("withheld: they do not form a valid record")


def test_a_passed_review_with_too_many_findings_leaves_no_record(tmp_path, capsys):
    encode = Encode(tmp_path)
    reply = {"score": 9.0, "passed": True, "blocking_issues": []}
    reply["non_blocking_issues"] = [f"note {n}" for n in range(65)]
    assert encode.run(json.dumps(reply)) == 0
    _not_written(capsys, encode, "more than 64 findings", "passed")


def test_the_signing_side_takes_no_side_between_two_records(tmp_path):
    """Two records of one unit refuse it, whatever each of them says."""

    encode = Encode(tmp_path)
    assert encode.run() == 0
    record = json.loads(encode.file.read_text())
    digests = [sha(path.read_bytes()) for path in (encode.module, encode.companion)]
    unit = (CITATION, MODULE_PATH, *digests)
    crr.require_passed_unit_records([record], [unit], encoder_version=cli.__version__)
    for other in (record, {**record, "created_at": "2026-01-01T00:00:00Z"}):
        with pytest.raises(crr.ReviewRecordError, match="exactly one is required"):
            crr.require_passed_unit_records(
                [record, other], [unit], encoder_version=cli.__version__
            )


def test_the_line_counts_the_advisory_findings_of_the_review(tmp_path, capsys):
    encode = Encode(tmp_path)
    assert encode.run(ci=[_advisory()]) == 0
    assert said(capsys) == _written(encode, advisory=1)
    assert "complete-source-unit" in encode.prompts[0]


# --- A write that fails ---------------------------------------------------------


@pytest.mark.parametrize("review,status", [(PASS, "passed"), (FAIL, "failed")])
def test_a_write_failure_is_visible_and_changes_nothing(
    tmp_path, capsys, review, status
):
    encode = Encode(tmp_path)
    full = patch.object(err, "write_record_files", side_effect=OSError("disk full"))
    assert encode.run(review, extra=[full]) == 0
    _not_written(capsys, encode, "OSError: disk full", status)


@pytest.mark.parametrize("name", ["record.json", "record.json.raw.txt"])
def test_a_file_made_during_the_run_is_kept(tmp_path, capsys, name):
    encode = Encode(tmp_path)
    file = tmp_path / name
    assert encode.run(after=lambda _run: file.write_text("earlier")) == 0
    assert f"reason=the file already exists: {name}" in said(capsys)
    assert file.read_text() == "earlier"
    assert encode.file.exists() is (name == "record.json")


def test_a_record_that_cannot_be_written_whole_leaves_no_file(tmp_path):
    target = tmp_path / "record.json"
    with pytest.raises(UnicodeEncodeError):
        err.write_record_files(target, "\ud800", "raw", checkout=tmp_path / "repo")
    assert list(tmp_path.iterdir()) == []


# --- The request ----------------------------------------------------------------


def _refused_before_the_run(encode: Encode, reason: str) -> None:
    with (
        patch("axiom_encode.cli._cmd_encode_under_current_trust") as started,
        pytest.raises(ValueError, match=reason),
    ):
        cli.cmd_encode(encode.args)
    started.assert_not_called()


@pytest.mark.parametrize(
    "flag,value,reason",
    [
        ("apply", True, "cannot be used with --apply"),
        ("skip_reviewers", True, "cannot be used with --skip-reviewers"),
        ("replace_rulespec_path", MODULE_PATH, "cannot be used for a replacement"),
        ("replacement_trial", True, "cannot be used for a replacement"),
    ],
)
def test_a_contradictory_request_is_refused_before_any_model_call(
    tmp_path, flag, value, reason
):
    encode = Encode(tmp_path)
    err.check_encode_review_record_request(encode.args)
    setattr(encode.args, flag, value)
    # The hosted lane's own refusals of --apply come first in ``cmd_encode``.
    with pytest.raises(ValueError, match=reason):
        err.check_encode_review_record_request(encode.args)
    _refused_before_the_run(encode, reason)


def test_a_file_that_cannot_be_written_is_refused_before_any_model_call(tmp_path):
    encode = Encode(tmp_path / "e")
    checkout = encode.args.policy_repo_path
    link = tmp_path / "link"
    link.symlink_to(checkout / "us", target_is_directory=True)
    for target, reason in (
        (tmp_path / "absent" / "r.json", "directory of the record file does not exist"),
        (checkout / "r.json", "outside the RuleSpec checkout"),
        (link / "r.json", "outside the RuleSpec checkout"),
    ):
        encode.args.write_candidate_review_record = target
        _refused_before_the_run(encode, reason)
        assert not target.exists()
    encode.args.write_candidate_review_record = encode.file
    for file in (encode.file, encode.raw):
        file.write_text("earlier")
        _refused_before_the_run(encode, f"the file already exists: {file.name}")
        assert file.read_text() == "earlier"
        file.unlink()


def test_the_encoder_commit_is_the_one_at_the_start_of_the_run(tmp_path):
    commits = ["a" * 40]
    encode = Encode(tmp_path)
    head = patch(
        "axiom_encode.cli._review_record_encoder_commit",
        side_effect=lambda: commits[0],
    )
    assert encode.run(extra=[head], after=lambda _r: commits.insert(0, "b" * 40)) == 0
    record = json.loads(encode.file.read_text())
    assert commits[0] == "b" * 40 and record["encoder"]["commit"] == "a" * 40


def test_the_option_is_off_unless_given(tmp_path):
    seen = []
    base = ["axiom-encode", "encode", CITATION]
    for argument in (
        "--corpus-path",
        "--axiom-rules-engine-path",
        "--policy-repo-path",
    ):
        base += [argument, str(tmp_path)]
    for extra in ([], ["--write-candidate-review-record", "r.json"]):
        with (
            patch("sys.argv", [*base, *extra]),
            patch("axiom_encode.cli.cmd_encode", side_effect=seen.append),
        ):
            cli.main()
    assert [args.write_candidate_review_record for args in seen] == [
        None,
        Path("r.json"),
    ]
    assert [err.requested_record_file(args) for args in seen] == [None, Path("r.json")]
