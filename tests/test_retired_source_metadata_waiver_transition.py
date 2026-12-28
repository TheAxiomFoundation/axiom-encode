"""Waiver ledger transition of a metadata-only migration (plan schema v3).

A v3 plan may carry ``waiver_transition``: one ``retire``, ``reduce`` or
``consume`` operation per waived file that the migration changes. The tool
computes the ledger and the toolchain digest; the receipt binds every
operation; the guard and the audit admit the ledger only as the exact
recomputed postimage, in the change that introduces the receipt. Each
known-bad case below must stay refused.
"""

from __future__ import annotations

import concurrent.futures
import copy
import dataclasses
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

import axiom_encode.cli as cli
import axiom_encode.retired_source_metadata_workflow as publication_slice
from axiom_encode import validation_waiver_migration as transition_rules
from axiom_encode.checks import ValidationIssue
from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA_V2,
    RetiredSourceMetadataError,
    load_plan_bytes,
)
from axiom_encode.validation_waivers import (
    WaiverTransitionError,
    canonicalize_outcome,
    load_validation_waivers_bytes,
    protected_base_transition_issues,
)
from tests.test_retired_source_metadata_cli import git, repository_bytes
from tests.test_retired_source_metadata_legacy_owner import (
    IMPORTER,
    PRIMARY,
    build_checkout,
    migrate,
)

LEDGER = "known-validation-gaps.yaml"
TOOLCHAIN = ".axiom/toolchain.toml"
OTHER = "us/statutes/26/99.yaml"
# A waived module that imports the primary and has no proof pin of it: the
# migration does not change its bytes, and its observed outcome can change.
READER = "us/statutes/26/98.yaml"
READER_TEXT = "format: rulespec/v1\nimports:\n  - us:statutes/26/25A\nrules: []\n"
EXPIRES = (date.today() + timedelta(days=60)).isoformat()
LOAD_FAILURE = "Axiom rules engine compile failed: retired field `values`"
KEPT = "Proof source evidence not found: rule `example_rate` proof atom 0"
ALSO_KEPT = "Source scope mismatch: `example_rate`"


def outcome(findings: list[str], *, validators: tuple[str, ...] = ("ci",)) -> dict:
    """A canonical failing outcome with the given finding texts."""

    validate = {
        "passed": False,
        "validators": {
            name: {"passed": False, "error": findings[0], "issues": list(findings)}
            for name in validators
        },
    }
    companion = {"present": True, "passed": True, "path": "x.test.yaml", "cases": 1}
    return json.loads(canonicalize_outcome(validate, companion))


BASE_OUTCOME = outcome([LOAD_FAILURE, KEPT, ALSO_KEPT])
POST_OUTCOME = outcome([KEPT, ALSO_KEPT])
BASE_FP = transition_rules.outcome_fingerprint(BASE_OUTCOME)
POST_FP = transition_rules.outcome_fingerprint(POST_OUTCOME)
IMPORTER_FP = "sha256:" + "1" * 64
OTHER_FP = "sha256:" + "2" * 64
PENDING_FP = "sha256:" + "3" * 64
# The validation engine that the base commit pins; the lane must measure with it.
ENGINE_PIN = "a" * 40
ENGINE_PIN_FILE = ".axiom/workflow-toolchain.toml"


def engine_at(commit: str | None, *, dirty: bool = False):
    """A stand-in for the Git identity of the engine checkout."""

    def identity(path, **_):
        if commit is None:
            return {"kind": "tree", "sha256": "0" * 64}
        return {"kind": "git", "path": str(path), "commit": commit, "dirty": dirty}

    return identity


def record(state: str, fingerprint: str, *, owner="@Owner", expires=EXPIRES) -> str:
    return (
        f"    {state}:\n"
        f'      fingerprint: "{fingerprint}"\n'
        f'      owner: "{owner}"\n'
        '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
        f'      expires: "{expires}"\n'
    )


def ledger_text(entries: dict[str, str]) -> str:
    body = "".join(f'  "{path}":\n{block}' for path, block in entries.items())
    return (
        "# Modules that fail validation.\nvalidate_failures:  # burn-down list\n" + body
    )


def default_entries() -> dict[str, str]:
    return {
        IMPORTER: record("active", IMPORTER_FP),
        PRIMARY: record("active", BASE_FP),
        OTHER: record("active", OTHER_FP),
    }


def reduce_operation(**changes) -> dict:
    operation = {
        "path": PRIMARY,
        "operation": "reduce",
        "base_fingerprint": BASE_FP,
        "post_fingerprint": POST_FP,
        "base_outcome": copy.deepcopy(BASE_OUTCOME),
        "post_outcome": copy.deepcopy(POST_OUTCOME),
        "removed_findings": [{"validator": "ci", "finding": LOAD_FAILURE}],
    }
    operation.update(changes)
    return operation


def plain_operation(path: str, kind: str, base: str, post: str | None = None) -> dict:
    return {
        "path": path,
        "operation": kind,
        "base_fingerprint": base,
        "post_fingerprint": post,
        "base_outcome": None,
        "post_outcome": None,
        "removed_findings": [],
    }


def default_operations() -> list[dict]:
    return [plain_operation(IMPORTER, "retire", IMPORTER_FP), reduce_operation()]


def measured(
    results: dict[str, str | None], *, crashed: dict[str, list[str]] | None = None
):
    """A stand-in for validation: ``None`` passes, a fingerprint fails.

    ``crashed`` names the validators that raised, per path; a row lists them
    only when the caller asks for the crash report, as the real function does.
    """

    def fingerprint(modules, *, root, report_crashed_validators=False, **_):
        # The real function takes repository-relative module paths.
        assert all(not Path(module).is_absolute() for module in modules)
        rows = []
        for module in modules:
            path = Path(module).as_posix()
            row = {
                "path": path,
                "passed": results[path] is None,
                "fingerprint": results[path] or "sha256:" + "0" * 64,
            }
            if report_crashed_validators:
                row["crashed_validators"] = list((crashed or {}).get(path, []))
            rows.append(row)
        return rows

    return fingerprint


def waiver_checkout(
    tmp_path,
    monkeypatch,
    *,
    entries: dict[str, str] | None = None,
    operations: list[dict] | None = None,
    measurements: dict[str, str | None] | None = None,
    schema: str | None = None,
    importers: list[str] | None = None,
    reader: bool = False,
    engine_pin: str | None = ENGINE_PIN,
):
    """A PR B checkout whose base holds a real ledger and a plan transition.

    ``reader`` adds the unchanged waived importer ``READER`` to the base tree.
    """

    checkout = build_checkout(tmp_path, monkeypatch)
    repo = checkout.repo
    raw = ledger_text(entries if entries is not None else default_entries()).encode()
    (repo / LEDGER).write_bytes(raw)
    # A waived module that the migration does not touch.
    (repo / OTHER).write_text("format: rulespec/v1\nrules: []\n")
    if reader:
        (repo / READER).write_text(READER_TEXT)
    toolchain = repo / TOOLCHAIN
    toolchain.write_bytes(
        transition_rules.toolchain_postimage(toolchain.read_bytes(), raw)
    )
    if engine_pin is not None:
        (repo / ENGINE_PIN_FILE).write_text(
            f'[workflow_toolchain]\naxiom_rules_engine_ref = "{engine_pin}"\n'
        )
    monkeypatch.setattr(cli, "_git_checkout_execution_identity", engine_at(ENGINE_PIN))
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "base with waivers")
    checkout.base = git(repo, "rev-parse", "HEAD")
    checkout.base_ledger = raw
    plan = json.loads(checkout.args.plan.read_text())
    plan["base_commit"] = checkout.base
    if schema is not None:
        plan["schema_version"] = schema
    plan["waiver_transition"] = {
        "schema": transition_rules.TRANSITION_SCHEMA,
        "base_ledger_sha256": hashlib.sha256(raw).hexdigest(),
        "operations": operations if operations is not None else default_operations(),
    }
    if importers is not None:
        plan["waiver_transition"]["importers"] = importers
    checkout.args.plan.write_text(json.dumps(plan))
    checkout.args.axiom_rules_path = tmp_path / "engine"
    # The fixture pins one waiver digest; here the ledger is real and changes.
    monkeypatch.setattr(
        cli,
        "verify_rulespec_validation_waiver_set",
        lambda root: hashlib.sha256((Path(root) / LEDGER).read_bytes()).hexdigest(),
    )
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured(
            measurements
            if measurements is not None
            else {PRIMARY: POST_FP, IMPORTER: None}
        ),
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    cli._RETIRED_SOURCE_METADATA_BASE_BLOB_CACHE.clear()
    return checkout


def set_operations(checkout, operations: list[dict]) -> None:
    plan = json.loads(checkout.args.plan.read_text())
    plan["waiver_transition"]["operations"] = operations
    checkout.args.plan.write_text(json.dumps(plan))


def refused(checkout, match: str) -> None:
    """The lane refuses the whole plan and leaves every byte as it was."""

    before = repository_bytes(checkout.repo)
    with pytest.raises((SystemExit, RuntimeError), match=match):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert repository_bytes(checkout.repo) == before


def changed(report) -> list[str]:
    return sorted(
        [
            report["receipt_path"],
            *report["manifest_paths"],
            *report["deleted_owner_paths"],
            *report["waiver_paths"],
            *(item["path"] for item in report["files"]),
        ]
    )


def guard(checkout, paths, **kwargs):
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    return cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=paths,
        base_ref=checkout.base,
        **kwargs,
    )


def audit(checkout, tmp_path, paths) -> list[str] | None:
    protected = tmp_path / "protected-base-ledger.yaml"
    protected.write_bytes(checkout.base_ledger)
    return cli._audit_migration_waiver_transition_issues(
        checkout.repo,
        changed_paths=set(paths),
        protected_base_file=protected,
        waiver_file=checkout.repo / LEDGER,
    )


def entries_of(raw: bytes):
    return load_validation_waivers_bytes(
        raw, allow_expired=True, require_paths=False
    ).entries


# --- the admitted transaction -------------------------------------------------


def test_retire_and_reduce_install_the_computed_ledger_and_bind_it(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    repo = checkout.repo

    assert report["waiver_paths"] == [TOOLCHAIN, LEDGER]
    ledger = (repo / LEDGER).read_bytes()
    # Exactly: one entry removed, one fingerprint line changed, nothing else.
    expected = ledger_text(
        {PRIMARY: record("active", POST_FP), OTHER: record("active", OTHER_FP)}
    ).encode()
    assert ledger == expected
    digest = hashlib.sha256(ledger).hexdigest()
    assert (
        f'validation_waiver_set_sha256 = "{digest}"' in (repo / TOOLCHAIN).read_text()
    )

    # The receipt binds each operation, both fingerprints and the removed findings.
    receipt = json.loads((repo / report["receipt_path"]).read_text())
    bound = receipt["plan"]["waiver_transition"]
    assert (
        bound["base_ledger_sha256"] == hashlib.sha256(checkout.base_ledger).hexdigest()
    )
    assert [(item["path"], item["operation"]) for item in bound["operations"]] == [
        (IMPORTER, "retire"),
        (PRIMARY, "reduce"),
    ]
    assert bound["operations"][1]["base_fingerprint"] == BASE_FP
    assert bound["operations"][1]["post_fingerprint"] == POST_FP
    assert bound["operations"][1]["removed_findings"] == [
        {"validator": "ci", "finding": LOAD_FAILURE}
    ]
    # Every manifest binds the post-migration ledger digest.
    for manifest_path in report["manifest_paths"]:
        manifest = json.loads((repo / manifest_path).read_text())
        assert manifest["validation_waiver_set_sha256"] == digest

    assert guard(checkout, changed(report)) == []
    assert audit(checkout, tmp_path, changed(report)) == []
    # The audit needs the migrated files in the same change as the receipt.
    without_module = [path for path in changed(report) if path != PRIMARY]
    assert audit(checkout, tmp_path, without_module)


def test_consume_activates_the_exact_base_pending_record(tmp_path, monkeypatch, capsys):
    entries = default_entries()
    entries[PRIMARY] = record("active", BASE_FP) + record(
        "pending", PENDING_FP, owner="@Approver"
    )
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        entries=entries,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            plain_operation(PRIMARY, "consume", BASE_FP, PENDING_FP),
        ],
        measurements={PRIMARY: PENDING_FP, IMPORTER: None},
    )
    report = migrate(checkout, capsys)
    assert (checkout.repo / LEDGER).read_bytes() == ledger_text(
        {
            PRIMARY: record("active", PENDING_FP, owner="@Approver"),
            OTHER: record("active", OTHER_FP),
        }
    ).encode()
    assert guard(checkout, changed(report)) == []
    assert audit(checkout, tmp_path, changed(report)) == []


def test_a_plan_without_a_transition_still_leaves_the_ledger_alone(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    plan = json.loads(checkout.args.plan.read_text())
    del plan["waiver_transition"]
    checkout.args.plan.write_text(json.dumps(plan))
    report = migrate(checkout, capsys)
    assert report["waiver_paths"] == []
    assert (checkout.repo / LEDGER).read_bytes() == checkout.base_ledger
    assert audit(checkout, tmp_path, changed(report)) is None


# --- known-bad cases: each must refuse ----------------------------------------


def test_a_post_finding_that_is_not_in_the_base_outcome_is_refused(
    tmp_path, monkeypatch
):
    """A new failure must not ride under the old waiver."""

    new_post = outcome([KEPT, "Ungrounded generated numeric literal: 21"])
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(
                post_outcome=new_post,
                post_fingerprint=transition_rules.outcome_fingerprint(new_post),
                removed_findings=[
                    {"validator": "ci", "finding": LOAD_FAILURE},
                    {"validator": "ci", "finding": ALSO_KEPT},
                ],
            ),
        ],
    )
    refused(checkout, "the active waiver does not cover")


def test_the_same_finding_with_a_changed_value_is_refused(tmp_path, monkeypatch):
    """The NY import-hash case: same rule, another expected hash value."""

    base = outcome([LOAD_FAILURE, "Proof import hash mismatch: expected sha256:aaa"])
    post = outcome(["Proof import hash mismatch: expected sha256:bbb"])
    entries = default_entries()
    entries[PRIMARY] = record("active", transition_rules.outcome_fingerprint(base))
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        entries=entries,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(
                base_outcome=base,
                base_fingerprint=transition_rules.outcome_fingerprint(base),
                post_outcome=post,
                post_fingerprint=transition_rules.outcome_fingerprint(post),
            ),
        ],
    )
    refused(checkout, "the active waiver does not cover")


def test_a_new_failing_validator_is_refused(tmp_path, monkeypatch):
    post = outcome([KEPT], validators=("ci", "review"))
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(
                post_outcome=post,
                post_fingerprint=transition_rules.outcome_fingerprint(post),
            ),
        ],
    )
    refused(checkout, "did not fail on the protected base")


FAILURE_A = {"case": "a", "file": "x.test.yaml", "message": "wrong"}
FAILURE_B = {"case": "b", "file": "x.test.yaml", "message": "also wrong"}


def with_companion(base: dict, **companion) -> dict:
    changed = copy.deepcopy(base)
    changed["companion"].update(companion)
    return changed


def subset_refusal(base: dict, post: dict) -> str:
    with pytest.raises(WaiverTransitionError) as refusal:
        transition_rules.removed_findings(base, post, path=PRIMARY)
    return str(refusal.value)


def test_a_new_companion_failure_is_refused():
    """The base companion fails already, so only the new failure can refuse."""

    base = with_companion(BASE_OUTCOME, passed=False, failures=[FAILURE_A])
    post = with_companion(POST_OUTCOME, passed=False, failures=[FAILURE_A, FAILURE_B])
    assert subset_refusal(base, post) == (
        f"{PRIMARY}: a companion test fails after the migration that did not "
        "fail on the protected base"
    )
    # The same failure on both sides is no new failure; one that goes is removed.
    same = with_companion(POST_OUTCOME, passed=False, failures=[FAILURE_A])
    assert transition_rules.removed_findings(base, same, path=PRIMARY) == (
        {"validator": "ci", "finding": LOAD_FAILURE},
    )
    both = with_companion(BASE_OUTCOME, passed=False, failures=[FAILURE_A, FAILURE_B])
    assert {
        "validator": "companion",
        "finding": json.dumps(FAILURE_B, sort_keys=True, separators=(",", ":")),
    } in transition_rules.removed_findings(both, same, path=PRIMARY)


def test_a_companion_that_passed_and_now_fails_is_refused():
    post = with_companion(POST_OUTCOME, passed=False, failures=[FAILURE_A])
    assert subset_refusal(BASE_OUTCOME, post) == (
        f"{PRIMARY}: the companion passed on the protected base and does not "
        "pass after the migration"
    )


def test_a_companion_at_another_path_is_refused():
    post = with_companion(POST_OUTCOME, path="y.test.yaml")
    assert (
        subset_refusal(BASE_OUTCOME, post) == f"{PRIMARY}: the companion file changed"
    )


def test_a_companion_that_runs_fewer_cases_is_refused():
    base = with_companion(BASE_OUTCOME, cases=3)
    assert subset_refusal(base, with_companion(POST_OUTCOME, cases=2)) == (
        f"{PRIMARY}: the companion ran 3 case(s) on the protected base and 2 "
        "after the migration; a case that no longer runs is not a removed finding"
    )
    # More cases is the real shape: a module that did not load ran none.
    loaded = with_companion(BASE_OUTCOME, cases=0, passed=False, failures=[FAILURE_A])
    assert transition_rules.removed_findings(
        loaded, with_companion(POST_OUTCOME, cases=6), path=PRIMARY
    )


def _with_validator(base: dict, validator: str, error, issues: list[str]) -> dict:
    changed = copy.deepcopy(base)
    changed["validate"]["validators"][validator] = {
        "error": error,
        "issues": list(issues),
    }
    return json.loads(
        canonicalize_outcome(
            {"passed": False, "validators": changed["validate"]["validators"]},
            changed["companion"],
        )
    )


NOT_MEASURED = (
    f"{PRIMARY}: validator `ci` reports an error after the migration that is "
    "not one of its listed findings; an errored validator is not a measured "
    "subset: "
)


@pytest.mark.parametrize(
    "error",
    ["A new error.", KEPT, LOAD_FAILURE],
    ids=["new-text", "a-base-issue", "the-base-error"],
)
@pytest.mark.parametrize("issues", [[], [ALSO_KEPT]], ids=["no-issue", "one-issue"])
def test_a_post_error_that_is_not_a_listed_post_finding_is_refused(error, issues):
    """Known bad: `{error: a, issues: []}` against the base issues [a, b].

    The measured outcome of a failing validator names one of its own findings
    as the error. A validator that gives an error and not its findings did
    not measure, so its outcome proves no subset, whatever the error says.
    """

    post = _with_validator(POST_OUTCOME, "ci", error, issues)
    assert subset_refusal(BASE_OUTCOME, post) == NOT_MEASURED + error


def test_a_post_error_that_is_a_listed_post_finding_is_the_measured_shape():
    for error in (KEPT, ALSO_KEPT):
        post = _with_validator(POST_OUTCOME, "ci", error, [KEPT, ALSO_KEPT])
        assert transition_rules.removed_findings(BASE_OUTCOME, post, path=PRIMARY) == (
            {"validator": "ci", "finding": LOAD_FAILURE},
        )


def test_a_base_error_that_is_no_listed_finding_and_is_gone_is_a_removed_finding():
    """Known bad: the error of the base vanished and no record named it."""

    base = _with_validator(BASE_OUTCOME, "ci", "The base error.", [KEPT, ALSO_KEPT])
    assert transition_rules.removed_findings(base, POST_OUTCOME, path=PRIMARY) == (
        {"validator": "ci", "finding": "The base error."},
    )
    # A validator that had only an error and no longer fails.
    base = _with_validator(BASE_OUTCOME, "review", "The review did not run.", [])
    assert transition_rules.removed_findings(base, BASE_OUTCOME, path=PRIMARY) == (
        {"validator": "review", "finding": "The review did not run."},
    )
    # The base error is counted once when it is also a listed finding.
    assert transition_rules.removed_findings(
        BASE_OUTCOME, POST_OUTCOME, path=PRIMARY
    ) == ({"validator": "ci", "finding": LOAD_FAILURE},)
    # An error of the post side that the base holds only as its error.
    post = _with_validator(POST_OUTCOME, "ci", "The base error.", ["The base error."])
    base = _with_validator(BASE_OUTCOME, "ci", "The base error.", [KEPT])
    assert transition_rules.removed_findings(base, post, path=PRIMARY) == (
        {"validator": "ci", "finding": KEPT},
    )


def test_a_finding_that_the_post_outcome_holds_more_often_is_refused():
    """Mutation: findings are counted; base [a] does not cover post [a, a]."""

    assert subset_refusal(outcome([KEPT]), outcome([KEPT, KEPT])) == (
        f"{PRIMARY}: validator `ci` reports a finding after the migration "
        f"that the active waiver does not cover: {KEPT}"
    )
    assert transition_rules.removed_findings(
        outcome([KEPT, KEPT]), outcome([KEPT]), path=PRIMARY
    ) == ({"validator": "ci", "finding": KEPT},)


def test_a_reduce_with_equal_findings_and_another_fingerprint_is_refused(
    tmp_path, monkeypatch
):
    """Mutation: the companion runs one more case; no finding is removed."""

    post = with_companion(BASE_OUTCOME, cases=2)
    assert transition_rules.removed_findings(BASE_OUTCOME, post, path=PRIMARY) == ()
    assert transition_rules.outcome_fingerprint(post) != BASE_FP
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(
                post_outcome=post,
                post_fingerprint=transition_rules.outcome_fingerprint(post),
                removed_findings=[],
            ),
        ],
    )
    refused(checkout, "reduce removes no finding and still changes the fingerprint")


def _emptied(base: dict, validator: str = "ci") -> dict:
    changed = copy.deepcopy(base)
    changed["validate"]["validators"][validator] = {"error": None, "issues": []}
    return changed


def _no_validators(base: dict) -> dict:
    changed = copy.deepcopy(base)
    changed["validate"]["validators"] = {}
    return changed


def _passing_validate_with_validators(base: dict) -> dict:
    changed = copy.deepcopy(base)
    changed["validate"]["passed"] = True
    return changed


ABSENT = {"present": False, "passed": True, "cases": 0, "failures": []}


@pytest.mark.parametrize(
    ("side", "build", "message"),
    [
        ("post", _emptied, "validator `ci` fails with no error and no finding"),
        ("base", _emptied, "validator `ci` fails with no error and no finding"),
        (
            "post",
            _no_validators,
            "outcome validate result disagrees with its validators",
        ),
        (
            "base",
            _no_validators,
            "outcome validate result disagrees with its validators",
        ),
        (
            "post",
            _passing_validate_with_validators,
            "outcome validate result disagrees with its validators",
        ),
        (
            "post",
            lambda base: with_companion(base, passed=False, failures=[]),
            "the companion result disagrees with its failures",
        ),
        (
            "base",
            lambda base: with_companion(base, passed=False, failures=[]),
            "the companion result disagrees with its failures",
        ),
        (
            "post",
            lambda base: with_companion(base, passed=True, failures=[FAILURE_A]),
            "the companion result disagrees with its failures",
        ),
        (
            "post",
            lambda base: with_companion(base, **{**ABSENT, "passed": False}),
            "an absent companion has a result",
        ),
        (
            "post",
            lambda base: with_companion(base, **{**ABSENT, "cases": 2}),
            "an absent companion has a result",
        ),
        (
            "post",
            lambda base: with_companion(base, **{**ABSENT, "failures": [FAILURE_A]}),
            "an absent companion has a result",
        ),
        (
            "post",
            lambda base: with_companion(base, cases=True),
            "companion cases must be a non-negative integer",
        ),
        (
            "post",
            lambda base: with_companion(base, cases=-1),
            "companion cases must be a non-negative integer",
        ),
        (
            "post",
            lambda base: with_companion(base, cases=None),
            "companion cases must be a non-negative integer",
        ),
    ],
)
def test_an_outcome_that_the_producer_cannot_emit_is_refused(side, build, message):
    """A failure with no finding to compare is not read as "no finding"."""

    base = build(BASE_OUTCOME) if side == "base" else BASE_OUTCOME
    post = build(POST_OUTCOME) if side == "post" else POST_OUTCOME
    assert subset_refusal(base, post) == f"{PRIMARY} {side}: {message}" + (
        " (a failed validation names each failing validator, and a passed one "
        "names none)"
        if "validate result" in message
        else " (a companion that does not pass lists each failure, and one that "
        "passes lists none)"
        if "disagrees with its failures" in message
        else " (it passes with no case and no failure)"
        if "absent companion" in message
        else ""
    )


def test_a_companion_without_failures_cannot_fail_from_an_absent_one():
    """ "Present, not passed, no failure" is refused whatever the base holds."""

    base = with_companion(BASE_OUTCOME, **ABSENT)
    post = with_companion(POST_OUTCOME, present=True, passed=False, failures=[])
    assert "post: the companion result disagrees with its failures" in (
        subset_refusal(base, post)
    )
    # The real shapes of an absent companion are admitted.
    assert transition_rules.removed_findings(
        base, with_companion(POST_OUTCOME, **ABSENT), path=PRIMARY
    )


def test_the_fixture_outcomes_have_the_shape_of_the_producer():
    """What ``canonicalize_outcome`` writes passes the shape rule."""

    absent = json.loads(
        canonicalize_outcome(
            {"passed": True, "validators": {}},
            {**ABSENT, "path": "x.test.yaml"},
        )
    )
    for produced in (BASE_OUTCOME, POST_OUTCOME, absent):
        transition_rules._require_producer_shape(produced, label="x")


def test_a_reduce_whose_post_outcome_passes_must_be_a_retire():
    passing = json.loads(
        canonicalize_outcome(
            {"passed": True, "validators": {}},
            {"present": True, "passed": True, "path": "x.test.yaml", "cases": 1},
        )
    )
    section = {
        "schema": transition_rules.TRANSITION_SCHEMA,
        "base_ledger_sha256": "0" * 64,
        "operations": [
            reduce_operation(
                post_outcome=passing,
                post_fingerprint=transition_rules.outcome_fingerprint(passing),
                removed_findings=[
                    {"validator": "ci", "finding": text}
                    for text in sorted([LOAD_FAILURE, KEPT, ALSO_KEPT])
                ],
            )
        ],
    }
    with pytest.raises(WaiverTransitionError) as refusal:
        transition_rules.load_waiver_transition(section)
    assert str(refusal.value) == (
        f"{PRIMARY}: the post outcome passes; the operation must be retire"
    )


def test_a_base_outcome_that_does_not_hash_to_the_active_fingerprint_is_refused(
    tmp_path, monkeypatch
):
    """A stale ledger or a verifier text drift: restate first, then migrate."""

    drifted = outcome([LOAD_FAILURE + " (reworded)", KEPT, ALSO_KEPT])
    # 1. The bound outcome does not hash to the stated base fingerprint.
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(base_outcome=drifted),
        ],
    )
    refused(checkout, "does not hash to the base fingerprint")
    # 2. The outcome hashes to its fingerprint, but the ledger holds another.
    set_operations(
        checkout,
        [
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(
                base_outcome=drifted,
                base_fingerprint=transition_rules.outcome_fingerprint(drifted),
                removed_findings=[
                    {"validator": "ci", "finding": LOAD_FAILURE + " (reworded)"}
                ],
            ),
        ],
    )
    refused(checkout, "differs from the protected base's active record")


def test_a_post_outcome_that_does_not_hash_to_the_post_fingerprint_is_refused(
    tmp_path, monkeypatch
):
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(post_fingerprint=PENDING_FP),
        ],
    )
    refused(checkout, "does not hash to the post fingerprint")


def test_a_removed_findings_list_that_is_not_the_real_difference_is_refused(
    tmp_path, monkeypatch
):
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(removed_findings=[]),
        ],
    )
    refused(checkout, "removed_findings does not equal")


@pytest.mark.parametrize(
    ("primary_block", "operation", "match"),
    [
        # No pending record on the protected base.
        (
            record("active", BASE_FP),
            plain_operation(PRIMARY, "consume", BASE_FP, PENDING_FP),
            "consume needs a pending record",
        ),
        # The pending record names another fingerprint.
        (
            record("active", BASE_FP) + record("pending", OTHER_FP),
            plain_operation(PRIMARY, "consume", BASE_FP, PENDING_FP),
            "differs from the protected base's pending record",
        ),
        # The approval expired.
        (
            record("active", BASE_FP)
            + record("pending", PENDING_FP, expires="2026-01-01"),
            plain_operation(PRIMARY, "consume", BASE_FP, PENDING_FP),
            "pending approval expired",
        ),
    ],
)
def test_a_consume_without_a_matching_live_pending_record_is_refused(
    tmp_path, monkeypatch, primary_block, operation, match
):
    entries = default_entries()
    entries[PRIMARY] = primary_block
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        entries=entries,
        operations=[plain_operation(IMPORTER, "retire", IMPORTER_FP), operation],
        measurements={PRIMARY: PENDING_FP, IMPORTER: None},
    )
    refused(checkout, match)


def test_a_retired_record_for_a_file_that_still_fails_is_refused(tmp_path, monkeypatch):
    """The lane measures the installed tree and rolls the transaction back."""

    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        measurements={PRIMARY: POST_FP, IMPORTER: IMPORTER_FP},
    )
    refused(checkout, "holds no active waiver for it")


def test_a_retire_of_an_entry_with_a_pending_record_is_refused(tmp_path, monkeypatch):
    entries = default_entries()
    entries[IMPORTER] = record("active", IMPORTER_FP) + record("pending", PENDING_FP)
    checkout = waiver_checkout(tmp_path, monkeypatch, entries=entries)
    refused(checkout, "retire can remove only an entry that has an active record")


def test_a_reduce_whose_fingerprint_is_not_the_observed_failure_is_refused(
    tmp_path, monkeypatch
):
    checkout = waiver_checkout(
        tmp_path, monkeypatch, measurements={PRIMARY: OTHER_FP, IMPORTER: None}
    )
    refused(checkout, "differs from the computed ledger's active record")


def test_a_reduce_for_a_file_that_now_passes_is_refused(tmp_path, monkeypatch):
    checkout = waiver_checkout(
        tmp_path, monkeypatch, measurements={PRIMARY: None, IMPORTER: None}
    )
    refused(checkout, "its waiver must be retired")


def test_a_waived_file_that_the_plan_does_not_name_is_refused(tmp_path, monkeypatch):
    """Its failure changed, the ledger did not: the measurement refuses."""

    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[reduce_operation()],
        measurements={PRIMARY: POST_FP, IMPORTER: None},
    )
    refused(checkout, "its waiver must be retired")


def test_a_reduce_cannot_change_owner_issue_or_expiry(tmp_path, monkeypatch, capsys):
    # The plan schema has no field for them.
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(owner="@Somebody"),
        ],
    )
    refused(checkout, "must contain exactly")
    # And a hand edit after the install is not the recomputed postimage.
    set_operations(checkout, default_operations())
    report = migrate(checkout, capsys)
    for old, new in (
        ('owner: "@Owner"', 'owner: "@Somebody"'),
        ("issues/1", "issues/2"),
        (EXPIRES, (date.today() + timedelta(days=80)).isoformat()),
    ):
        ledger = checkout.repo / LEDGER
        good = ledger.read_bytes()
        text = good.decode()
        start = text.index(f'"{PRIMARY}"')
        edited = text[:start] + text[start:].replace(old, new, 1)
        assert edited != text
        ledger.write_text(edited)
        toolchain = checkout.repo / TOOLCHAIN
        good_toolchain = toolchain.read_bytes()
        toolchain.write_bytes(
            transition_rules.toolchain_postimage(good_toolchain, edited.encode())
        )
        assert guard(checkout, changed(report))
        assert audit(checkout, tmp_path, changed(report))
        ledger.write_bytes(good)
        toolchain.write_bytes(good_toolchain)
    assert guard(checkout, changed(report)) == []


def test_a_ledger_line_for_a_path_outside_the_receipt_is_refused(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    ledger = checkout.repo / LEDGER
    toolchain = checkout.repo / TOOLCHAIN
    good, good_toolchain = ledger.read_bytes(), toolchain.read_bytes()
    variants = {
        "changed fingerprint": good.replace(OTHER_FP.encode(), PENDING_FP.encode()),
        "removed entry": ledger_text({PRIMARY: record("active", POST_FP)}).encode(),
        "added entry": good
        + f'  "us/policies/new.yaml":\n{record("active", PENDING_FP)}'.encode(),
        "added pending": good + record("pending", PENDING_FP).encode(),
    }
    for label, raw in variants.items():
        assert raw != good, label
        ledger.write_bytes(raw)
        toolchain.write_bytes(transition_rules.toolchain_postimage(good_toolchain, raw))
        assert guard(checkout, changed(report)), label
        assert audit(checkout, tmp_path, changed(report)), label
    ledger.write_bytes(good)
    toolchain.write_bytes(good_toolchain)
    assert guard(checkout, changed(report)) == []


def test_the_ledger_cannot_change_without_the_toolchain_digest(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    partial = [path for path in changed(report) if path != TOOLCHAIN]
    assert guard(checkout, partial)
    without_ledger = [path for path in changed(report) if path != LEDGER]
    assert guard(checkout, without_ledger)


def test_a_landed_receipt_cannot_authorize_a_second_ledger_change(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    repo = checkout.repo
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "landed")
    landed = git(repo, "rev-parse", "HEAD")
    landed_ledger = (repo / LEDGER).read_bytes()

    # A second change edits the ledger again and points at the settled receipt.
    second = landed_ledger.replace(POST_FP.encode(), PENDING_FP.encode())
    (repo / LEDGER).write_bytes(second)
    toolchain = repo / TOOLCHAIN
    toolchain.write_bytes(
        transition_rules.toolchain_postimage(toolchain.read_bytes(), second)
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = cli.guard_generated_change_issues(
        repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=[LEDGER, TOOLCHAIN, report["receipt_path"]],
        base_ref=landed,
    )
    assert issues
    # The audit: the receipt binds the sha256 of the ledger it applies to.
    protected = tmp_path / "landed-ledger.yaml"
    protected.write_bytes(landed_ledger)
    assert cli._audit_migration_waiver_transition_issues(
        repo,
        changed_paths={LEDGER, TOOLCHAIN, report["receipt_path"]},
        protected_base_file=protected,
        waiver_file=repo / LEDGER,
    )
    # Without the receipt in the change the ordinary rules decide, and refuse.
    assert (
        cli._audit_migration_waiver_transition_issues(
            repo,
            changed_paths={LEDGER, TOOLCHAIN},
            protected_base_file=protected,
            waiver_file=repo / LEDGER,
        )
        is None
    )
    assert protected_base_transition_issues(
        load_validation_waivers_bytes(landed_ledger, require_paths=False),
        load_validation_waivers_bytes(second, require_paths=False),
        changed_paths={LEDGER, TOOLCHAIN},
    )


def test_a_landed_receipt_introduces_no_transition(tmp_path, monkeypatch, capsys):
    """A receipt that the protected base holds is skipped, not replayed."""

    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    repo = checkout.repo
    receipt = report["receipt_path"]
    # In the change that introduces it, the receipt carries one transition.
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    (introduced,) = cli._retired_source_metadata_introduced_transitions(
        repo, changed(report), base_ref=checkout.base
    )
    assert introduced.paths == {IMPORTER, PRIMARY}
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "landed")
    landed = git(repo, "rev-parse", "HEAD")
    replayed = []
    real = cli._retired_source_metadata_replay
    monkeypatch.setattr(
        cli,
        "_retired_source_metadata_replay",
        lambda *a, **k: replayed.append(a) or real(*a, **k),
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    assert (
        cli._retired_source_metadata_introduced_transitions(
            repo, [LEDGER, TOOLCHAIN, receipt], base_ref=landed
        )
        == []
    )
    assert replayed == []
    # So the transition rules do not decide: the ordinary rules do.
    assert (
        cli._guard_migration_waiver_transition_issues(
            repo,
            base_ref=landed,
            changed=[LEDGER, TOOLCHAIN, receipt],
            base_bytes=(repo / LEDGER).read_bytes(),
        )
        is None
    )


def test_a_receipt_of_another_base_commit_introduces_no_transition(
    tmp_path, monkeypatch, capsys
):
    """The receipt's base commit must be the protected base of the change."""

    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    repo = checkout.repo
    other_base = git(repo, "rev-parse", checkout.base + "~1")
    assert other_base != checkout.base
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    with pytest.raises(RetiredSourceMetadataError) as refusal:
        cli._retired_source_metadata_introduced_transitions(
            repo, changed(report), base_ref=other_base
        )
    assert str(refusal.value) == (
        "migration receipt base_commit does not match the protected base"
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = cli._guard_migration_waiver_transition_issues(
        repo,
        base_ref=other_base,
        changed=changed(report),
        base_bytes=checkout.base_ledger,
    )
    assert issues == [
        "cannot replay a migration receipt of this change: migration receipt "
        "base_commit does not match the protected base"
    ]
    assert typed(issues, transition_rules.GUARD_TRANSITION_CHECK)


def test_one_change_may_introduce_only_one_transition(tmp_path, monkeypatch, capsys):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    (transition,) = cli._retired_source_metadata_introduced_transitions(
        checkout.repo, changed(report), base_ref=checkout.base
    )

    def decide(transitions):
        monkeypatch.setattr(
            cli,
            "_retired_source_metadata_introduced_transitions",
            lambda *_, **__: list(transitions),
        )
        return cli._guard_migration_waiver_transition_issues(
            checkout.repo,
            base_ref=checkout.base,
            changed=changed(report),
            base_bytes=checkout.base_ledger,
        )

    # One transition whose ledger is the installed one is admitted. Two are
    # refused, also when both compute the installed ledger.
    assert decide([transition]) == []
    assert decide([transition, transition]) == [
        "one change may introduce only one migration waiver transition"
    ]
    assert typed(
        decide([transition, transition]), transition_rules.GUARD_TRANSITION_CHECK
    )
    assert decide([]) is None


def test_the_audit_admits_only_one_transition_in_one_change(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    paths = changed(report)
    assert audit(checkout, tmp_path, paths) == []
    # A second receipt with the same plan beside the first one.
    receipt = checkout.repo / report["receipt_path"]
    second = receipt.with_name("second-" + receipt.name)
    second.write_bytes(receipt.read_bytes())
    issues = audit(
        checkout, tmp_path, [*paths, second.relative_to(checkout.repo).as_posix()]
    )
    assert issues == [
        "migration waiver transition is invalid: one change may introduce only "
        "one waiver transition"
    ]
    assert typed(issues, transition_rules.AUDIT_TRANSITION_CHECK)


def test_a_transition_for_a_path_the_migration_does_not_change_is_refused(
    tmp_path, monkeypatch
):
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[*default_operations(), plain_operation(OTHER, "retire", OTHER_FP)],
    )
    refused(checkout, "names a path that the migration does not change")


def test_a_transition_bound_to_another_base_ledger_is_refused(tmp_path, monkeypatch):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    plan = json.loads(checkout.args.plan.read_text())
    plan["waiver_transition"]["base_ledger_sha256"] = "f" * 64
    checkout.args.plan.write_text(json.dumps(plan))
    refused(checkout, "differs from the protected-base ledger")


def test_the_lane_needs_the_engine_to_measure(tmp_path, monkeypatch):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    checkout.args.axiom_rules_path = None
    refused(checkout, "needs --axiom-rules-engine-path")


@pytest.mark.parametrize(
    ("pin", "identity", "message"),
    [
        (ENGINE_PIN, engine_at("b" * 40), "is not the pinned engine: the base pins"),
        (ENGINE_PIN, engine_at(None), "is at no Git commit"),
        (ENGINE_PIN, engine_at(ENGINE_PIN, dirty=True), "with working-tree changes"),
        (None, engine_at(ENGINE_PIN), "the base has no such pin"),
        ("main", engine_at("main"), "the base has no such pin"),
    ],
    ids=["other-commit", "no-checkout", "dirty", "no-pin", "pin-is-no-commit"],
)
def test_the_lane_measures_only_with_the_pinned_engine(
    tmp_path, monkeypatch, pin, identity, message
):
    """The audit runs on the pinned engine; another engine proves nothing."""

    checkout = waiver_checkout(tmp_path, monkeypatch, engine_pin=pin)
    monkeypatch.setattr(cli, "_git_checkout_execution_identity", identity)
    measured_modules = []
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        lambda modules, **_: measured_modules.append(modules) or [],
    )
    refused(checkout, message)
    assert measured_modules == []
    migration_issues = cli._retired_source_metadata_measurement_engine_issues(
        checkout.repo, checkout.base, checkout.args.axiom_rules_path
    )
    assert typed(migration_issues, transition_rules.LANE_MEASUREMENT_CHECK)


def test_the_lane_measurement_takes_the_inputs_of_the_audit(
    tmp_path, monkeypatch, capsys
):
    """Engine, composer and dependency roots: the same as the audit command."""

    checkout = waiver_checkout(tmp_path, monkeypatch)
    composer = tmp_path / "axiom-compose"
    composer.write_text("#!/bin/sh\n")
    composer.chmod(0o755)
    roots = [tmp_path / "rulespec-us-ca", tmp_path / "rulespec-us-ny"]
    checkout.args.axiom_compose_path = composer
    checkout.args.rulespec_dependency_root = [str(root) for root in roots]
    seen = {}
    stand_in = measured({PRIMARY: POST_FP, IMPORTER: None})

    def fingerprint(modules, **inputs):
        seen.update(inputs)
        return stand_in(modules, **inputs)

    monkeypatch.setattr(cli, "_fingerprint_validation_waiver_modules", fingerprint)
    identities = []
    monkeypatch.setattr(
        cli,
        "_git_checkout_execution_identity",
        lambda path, **_: identities.append(Path(path)) or engine_at(ENGINE_PIN)(path),
    )
    migrate(checkout, capsys)
    # One worker is the audit's one-process path: a shared setup, with a
    # start line, a heartbeat and an end line for every module.
    assert isinstance(seen.pop("progress"), cli._waiver_partition.WaiverAuditProgress)
    assert seen == {
        "root": checkout.repo,
        "corpus_path": Path(checkout.args.corpus_path),
        "axiom_rules_path": Path(checkout.args.axiom_rules_path),
        "axiom_compose_path": composer.resolve(),
        "rulespec_dependency_roots": tuple(roots),
        "report_crashed_validators": True,
        "log_timings": True,
    }
    # The pin is compared for the engine that measures, and for no other path.
    assert set(identities) == {Path(checkout.args.axiom_rules_path)}
    # The command line has both options of the audit.
    parsed = []
    monkeypatch.setattr(cli, "cmd_migrate_retired_source_metadata", parsed.append)
    monkeypatch.setattr(
        "sys.argv",
        [
            "axiom-encode",
            "migrate-retired-source-metadata",
            "--plan",
            "plan.json",
            "--policy-repo-path",
            "repo",
            "--corpus-path",
            "corpus",
            "--axiom-compose-path",
            str(composer),
            "--rulespec-dependency-root",
            str(roots[0]),
        ],
    )
    try:
        cli.main()
    except SystemExit as stop:
        assert stop.code in (0, None)
    (args,) = parsed
    assert args.axiom_compose_path == composer
    assert cli._rulespec_dependency_roots_from_args(args) == (roots[0],)
    assert args.waiver_measurement_workers == 1


@pytest.mark.parametrize(
    "raw", ["0", "5", "-1", "two", "1.5", "", "+3", " 3", "3 ", "\uff13", "04"]
)
def test_the_measurement_worker_count_is_one_to_four(raw, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "axiom-encode",
            "migrate-retired-source-metadata",
            "--plan",
            "plan.json",
            "--policy-repo-path",
            "repo",
            "--corpus-path",
            "corpus",
            "--waiver-measurement-workers",
            raw,
        ],
    )
    monkeypatch.setattr(cli, "cmd_migrate_retired_source_metadata", pytest.fail)
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 2
    assert "--waiver-measurement-workers" in capsys.readouterr().err


class _InProcessPool(concurrent.futures.ThreadPoolExecutor):
    """The worker pool, run in threads so the stand-ins measure each task.

    Each task still enters through the worker entrypoint
    (``_fingerprint_waiver_task``) with the arguments a process would get.
    """

    sizes: list[int] = []

    def __init__(self, max_workers, **_):
        type(self).sizes.append(max_workers)
        super().__init__(max_workers=max_workers)


def _measured_in_workers(monkeypatch, checkout, workers):
    """Measure with ``--waiver-measurement-workers`` in the in-process pool."""
    _InProcessPool.sizes = []
    monkeypatch.setattr(cli.concurrent.futures, "ProcessPoolExecutor", _InProcessPool)
    checkout.args.waiver_measurement_workers = workers


@pytest.mark.parametrize("workers", [2, 4])
def test_a_crashed_validator_in_a_worker_still_refuses_the_reduce(
    tmp_path, monkeypatch, workers
):
    checkout = _crash_reduce_checkout(tmp_path, monkeypatch, crashed={PRIMARY: ["ci"]})
    _measured_in_workers(monkeypatch, checkout, workers)
    refused(checkout, "validator\\(s\\) `ci` crashed after the migration")
    # Two modules are measured, so the pool never has more workers than that.
    assert _InProcessPool.sizes == [min(workers, 2)]


@pytest.mark.parametrize("workers", [2, 4])
def test_workers_admit_the_same_reduce_with_the_same_report(
    tmp_path, monkeypatch, capsys, workers
):
    (tmp_path / "one").mkdir()
    (tmp_path / "many").mkdir()
    one = _crash_reduce_checkout(tmp_path / "one", monkeypatch, crashed={})
    serial = migrate(one, capsys)
    many = _crash_reduce_checkout(tmp_path / "many", monkeypatch, crashed={})
    _measured_in_workers(monkeypatch, many, workers)
    parallel = migrate(many, capsys)
    assert _InProcessPool.sizes == [min(workers, 2)]
    # The two checkouts are separate commits, so compare what the measurement
    # decides: the ledger operations and the files they write.
    assert parallel["waiver_operations"] == serial["waiver_operations"]
    assert parallel["waiver_paths"] == serial["waiver_paths"]
    assert (many.repo / LEDGER).read_bytes() == (one.repo / LEDGER).read_bytes()


def test_earlier_plan_schemas_cannot_carry_a_transition(tmp_path, monkeypatch):
    checkout = waiver_checkout(tmp_path, monkeypatch, schema=PLAN_SCHEMA_V2)
    refused(checkout, "only a v3 migration plan may carry waiver_transition")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda section: section.update(extra=1),
        lambda section: section.update(schema="other"),
        lambda section: section.update(operations=[]),
        lambda section: section["operations"].reverse(),
        lambda section: section["operations"].append(section["operations"][-1]),
        lambda section: section["operations"][0].update(operation="restate"),
        lambda section: section["operations"][0].update(post_fingerprint=POST_FP),
        lambda section: section["operations"][0].update(base_outcome=BASE_OUTCOME),
    ],
)
def test_the_plan_section_has_one_exact_schema(mutate):
    section = {
        "schema": transition_rules.TRANSITION_SCHEMA,
        "base_ledger_sha256": "0" * 64,
        "operations": default_operations(),
    }
    transition_rules.load_waiver_transition(copy.deepcopy(section))
    mutate(section)
    with pytest.raises(WaiverTransitionError):
        transition_rules.load_waiver_transition(section)
    plan = {
        "schema_version": "axiom-encode/retired-source-metadata-migration-plan/v3",
        "base_commit": "a" * 40,
        "modules": [PRIMARY],
        "waiver_transition": section,
    }
    with pytest.raises(RetiredSourceMetadataError, match="waiver_transition"):
        load_plan_bytes(json.dumps(plan).encode())


# --- the ledger edit ----------------------------------------------------------


def test_the_ledger_edit_changes_only_the_named_entries():
    entries = {
        IMPORTER: record("active", IMPORTER_FP),
        PRIMARY: record("active", BASE_FP) + record("pending", PENDING_FP),
        OTHER: record("active", BASE_FP),
    }
    raw = ledger_text(entries).encode()
    transition = transition_rules.load_waiver_transition(
        {
            "schema": transition_rules.TRANSITION_SCHEMA,
            "base_ledger_sha256": hashlib.sha256(raw).hexdigest(),
            "operations": default_operations(),
        }
    )
    after = transition_rules.waiver_ledger_postimage(raw, transition)
    # The pending record stays; the other entry with the same fingerprint stays.
    assert (
        after
        == ledger_text(
            {
                PRIMARY: record("active", POST_FP) + record("pending", PENDING_FP),
                OTHER: record("active", BASE_FP),
            }
        ).encode()
    )
    assert entries_of(after)[OTHER] == entries_of(raw)[OTHER]


@pytest.mark.parametrize(
    "after_block",
    ["\n", "    # The next entry waits for the corpus re-pin.\n", "\n    # note\n\n"],
    ids=["blank-line", "indented-comment", "both"],
)
@pytest.mark.parametrize("kind", ["retire", "reduce", "consume"])
def test_an_operation_keeps_the_lines_after_the_entry_block(after_block, kind):
    """A blank line or a comment after an entry is not a line of the entry."""

    primary = record("active", BASE_FP) + (
        record("pending", PENDING_FP) if kind == "consume" else ""
    )
    other = f'  "{OTHER}":\n' + record("active", OTHER_FP)
    head = "# Modules that fail validation.\nvalidate_failures:\n"
    raw = (head + f'  "{PRIMARY}":\n' + primary + after_block + other).encode()
    operation = {
        "retire": plain_operation(PRIMARY, "retire", BASE_FP),
        "reduce": reduce_operation(),
        "consume": plain_operation(PRIMARY, "consume", BASE_FP, PENDING_FP),
    }[kind]
    transition = transition_rules.load_waiver_transition(
        {
            "schema": transition_rules.TRANSITION_SCHEMA,
            "base_ledger_sha256": hashlib.sha256(raw).hexdigest(),
            "operations": [operation],
        }
    )
    kept = {
        "retire": "",
        "reduce": f'  "{PRIMARY}":\n' + record("active", POST_FP),
        "consume": f'  "{PRIMARY}":\n' + record("active", PENDING_FP),
    }[kind]
    assert (
        transition_rules.waiver_ledger_postimage(raw, transition)
        == (head + kept + after_block + other).encode()
    )


def test_a_retire_of_the_last_entry_keeps_the_trailing_lines():
    tail = "\n    # end of the list\n"
    head = "validate_failures:\n"
    other = f'  "{OTHER}":\n' + record("active", OTHER_FP)
    raw = (
        head + other + f'  "{PRIMARY}":\n' + record("active", BASE_FP) + tail
    ).encode()
    transition = transition_rules.load_waiver_transition(
        {
            "schema": transition_rules.TRANSITION_SCHEMA,
            "base_ledger_sha256": hashlib.sha256(raw).hexdigest(),
            "operations": [plain_operation(PRIMARY, "retire", BASE_FP)],
        }
    )
    assert (
        transition_rules.waiver_ledger_postimage(raw, transition)
        == (head + other + tail).encode()
    )


def test_build_waiver_transition_classifies_measured_results():
    raw = ledger_text(default_entries()).encode()
    section = transition_rules.build_waiver_transition(
        raw,
        base_results={PRIMARY: {"fingerprint": BASE_FP, "outcome": BASE_OUTCOME}},
        post_results={
            PRIMARY: {"passed": False, "fingerprint": POST_FP, "outcome": POST_OUTCOME},
            IMPORTER: {"passed": True},
            "us/policies/unwaived.yaml": {"passed": True},
        },
    )
    assert [(item["path"], item["operation"]) for item in section["operations"]] == [
        (IMPORTER, "retire"),
        (PRIMARY, "reduce"),
    ]
    with pytest.raises(WaiverTransitionError, match="has no waiver"):
        transition_rules.build_waiver_transition(
            raw,
            base_results={},
            post_results={"us/policies/unwaived.yaml": {"passed": False}},
        )
    with pytest.raises(WaiverTransitionError, match="restate the ledger"):
        transition_rules.build_waiver_transition(
            raw,
            base_results={PRIMARY: {"fingerprint": OTHER_FP, "outcome": BASE_OUTCOME}},
            post_results={
                PRIMARY: {
                    "passed": False,
                    "fingerprint": POST_FP,
                    "outcome": POST_OUTCOME,
                }
            },
        )


# --- the stack below: typed issues, the rebuilt plan, the publication slice ---


def typed(issues, check) -> bool:
    """Every issue is a ``ValidationIssue`` of exactly this declared check."""

    return bool(issues) and all(
        isinstance(issue, ValidationIssue) and issue.check == check.id
        for issue in issues
    )


def test_every_guard_and_audit_refusal_names_its_declared_check(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    repo = checkout.repo
    paths = changed(report)
    ledger = (repo / LEDGER).read_bytes()
    # One foreign line: the ledger is no longer the computed postimage.
    (repo / LEDGER).write_bytes(ledger.replace(OTHER_FP.encode(), IMPORTER_FP.encode()))

    found = cli._guard_migration_waiver_transition_issues(
        repo, base_ref=checkout.base, changed=paths, base_bytes=checkout.base_ledger
    )
    assert typed(found, transition_rules.GUARD_TRANSITION_CHECK)
    assert typed(
        audit(checkout, tmp_path, paths), transition_rules.AUDIT_TRANSITION_CHECK
    )
    # The audit's other refusal: an operation for a file outside the change.
    (repo / LEDGER).write_bytes(ledger)
    assert typed(
        audit(checkout, tmp_path, [path for path in paths if path != PRIMARY]),
        transition_rules.AUDIT_TRANSITION_CHECK,
    )
    # An unreadable receipt is refused by the audit with the same check.
    (repo / report["receipt_path"]).write_text("{")
    assert typed(
        audit(checkout, tmp_path, paths), transition_rules.AUDIT_TRANSITION_CHECK
    )


@pytest.mark.parametrize(
    "measurements",
    [
        {PRIMARY: POST_FP, IMPORTER: IMPORTER_FP},
        {PRIMARY: None, IMPORTER: None},
        {PRIMARY: OTHER_FP, IMPORTER: None},
        {IMPORTER: None},
    ],
    ids=["still-fails", "now-passes", "other-failure", "no-measurement"],
)
def test_every_measurement_refusal_names_its_declared_check(
    tmp_path, monkeypatch, capsys, measurements
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    receipt = Path(report["receipt_path"])
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    migration, _ = cli._retired_source_metadata_replay(checkout.repo, receipt)

    def fingerprint(modules, **_):
        return [
            {
                "path": Path(module).as_posix(),
                "passed": measurements[Path(module).as_posix()] is None,
                "fingerprint": measurements[Path(module).as_posix()],
                "crashed_validators": [],
            }
            for module in modules
            if Path(module).as_posix() in measurements
        ]

    monkeypatch.setattr(cli, "_fingerprint_validation_waiver_modules", fingerprint)
    found = cli._retired_source_metadata_waiver_measurement_issues(
        checkout.repo,
        migration,
        corpus_path=checkout.args.corpus_path,
        axiom_rules_path=checkout.args.axiom_rules_path,
    )
    assert typed(found, transition_rules.LANE_MEASUREMENT_CHECK)


def test_the_plan_rebuilt_for_the_corpus_binding_still_installs_the_ledger(
    tmp_path, monkeypatch, capsys
):
    """The signed command builds the plan again after it binds the primaries."""

    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_text())
    assert "corpus_binding" in receipt
    assert (checkout.repo / LEDGER).read_bytes() != checkout.base_ledger
    assert report["waiver_paths"] == [TOOLCHAIN, LEDGER]


def test_the_publication_slice_lists_the_ledger_and_its_digest_as_modified(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    repo = checkout.repo
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    inventory = publication_slice.migration_changes(
        repo, checkout.base, request=checkout.args.plan
    )
    by_path = {item["path"]: item for item in inventory["changes"]}
    for relative in (LEDGER, TOOLCHAIN):
        assert by_path[relative] == {
            "path": relative,
            "status": "M",
            "sha256": hashlib.sha256((repo / relative).read_bytes()).hexdigest(),
        }
    assert sorted(by_path) == changed(report)

    # A ledger that Git reports as added is not a change of the base ledger.
    statuses = publication_slice._statuses(repo, checkout.base)
    monkeypatch.setattr(
        publication_slice, "_statuses", lambda *_: {**statuses, LEDGER: "A"}
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    with pytest.raises(ValueError, match="waiver postimage must modify a base file"):
        publication_slice.migration_changes(
            repo, checkout.base, request=checkout.args.plan
        )


# --- waived importers that the migration does not change ---------------------


def reader_entries(**changes) -> dict[str, str]:
    entries = default_entries()
    entries[READER] = record("active", BASE_FP)
    entries.update(changes)
    return dict(sorted(entries.items()))


def reader_checkout(tmp_path, monkeypatch, *, reader_operation, observed, **kwargs):
    """The default plan, the unchanged importer READER, and what it measures as."""

    operations = default_operations()
    if reader_operation is not None:
        operations.append(reader_operation)
    kwargs.setdefault("entries", reader_entries())
    kwargs.setdefault("importers", [READER] if reader_operation is not None else None)
    return waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=operations,
        measurements={PRIMARY: POST_FP, IMPORTER: None, READER: observed},
        reader=True,
        **kwargs,
    )


def test_an_importer_that_now_passes_is_retired_without_a_byte_change(
    tmp_path, monkeypatch, capsys
):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=plain_operation(READER, "retire", BASE_FP),
        observed=None,
    )
    report = migrate(checkout, capsys)
    repo = checkout.repo
    assert READER not in entries_of((repo / LEDGER).read_bytes())
    assert (repo / READER).read_text() == READER_TEXT
    assert READER not in changed(report)
    receipt = json.loads((repo / report["receipt_path"]).read_text())
    assert receipt["plan"]["waiver_transition"]["importers"] == [READER]
    assert guard(checkout, changed(report)) == []
    assert audit(checkout, tmp_path, changed(report)) == []


def test_an_importer_that_loses_findings_is_reduced(tmp_path, monkeypatch, capsys):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=reduce_operation(path=READER),
        observed=POST_FP,
    )
    report = migrate(checkout, capsys)
    entries = entries_of((checkout.repo / LEDGER).read_bytes())
    before = entries_of(checkout.base_ledger)
    assert entries[READER].active.fingerprint == POST_FP
    assert entries[READER].active.owner == before[READER].active.owner
    assert entries[READER].active.expires == before[READER].active.expires
    assert guard(checkout, changed(report)) == []
    assert audit(checkout, tmp_path, changed(report)) == []


def test_an_unnamed_importer_that_keeps_its_outcome_needs_no_operation(
    tmp_path, monkeypatch, capsys
):
    checkout = reader_checkout(
        tmp_path, monkeypatch, reader_operation=None, observed=BASE_FP
    )
    migrate(checkout, capsys)
    after = entries_of((checkout.repo / LEDGER).read_bytes())
    assert after[READER] == entries_of(checkout.base_ledger)[READER]


HIDDEN = "Zero branch test coverage missing: `example_rate` can be zero"
NEW_BREAK = "Test case `example` input invalid: conflicting relation aliases"
# What the load failure hid: the importer now runs and shows one more finding.
HIDDEN_OUTCOME = outcome([KEPT, ALSO_KEPT, HIDDEN])
HIDDEN_FP = transition_rules.outcome_fingerprint(HIDDEN_OUTCOME)
# The same, plus a finding that the owner did not approve.
BROKEN_OUTCOME = outcome([KEPT, ALSO_KEPT, HIDDEN, NEW_BREAK])
BROKEN_FP = transition_rules.outcome_fingerprint(BROKEN_OUTCOME)


def importer_consume(**changes) -> dict:
    """READER consumes its pending record for the findings the load failure hid."""

    operation = {
        "path": READER,
        "operation": "consume",
        "base_fingerprint": BASE_FP,
        "post_fingerprint": HIDDEN_FP,
        "base_outcome": copy.deepcopy(BASE_OUTCOME),
        "post_outcome": copy.deepcopy(HIDDEN_OUTCOME),
        "removed_findings": [{"validator": "ci", "finding": LOAD_FAILURE}],
    }
    operation.update(changes)
    return operation


def with_pending(fingerprint: str, **kwargs) -> str:
    return record("active", BASE_FP) + record("pending", fingerprint, **kwargs)


def test_an_importer_consumes_its_exact_pending_record(tmp_path, monkeypatch, capsys):
    """Findings that a load failure hid: the owner staged the exact outcome."""

    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=importer_consume(),
        observed=HIDDEN_FP,
        entries=reader_entries(**{READER: with_pending(HIDDEN_FP, owner="@Approver")}),
    )
    report = migrate(checkout, capsys)
    entries = entries_of((checkout.repo / LEDGER).read_bytes())
    assert entries[READER].active.fingerprint == HIDDEN_FP
    assert entries[READER].active.owner == "@Approver"
    assert entries[READER].pending is None
    assert (checkout.repo / READER).read_text() == READER_TEXT
    assert READER not in changed(report)
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_text())
    bound = receipt["plan"]["waiver_transition"]
    assert bound["importers"] == [READER]
    [operation] = [item for item in bound["operations"] if item["path"] == READER]
    assert operation["post_outcome"] == HIDDEN_OUTCOME
    assert guard(checkout, changed(report)) == []
    assert audit(checkout, tmp_path, changed(report)) == []


@pytest.mark.parametrize(
    ("reader_block", "observed", "match"),
    [
        pytest.param(
            record("active", BASE_FP),
            HIDDEN_FP,
            "consume needs a pending record",
            id="no-pending-record",
        ),
        pytest.param(
            with_pending(OTHER_FP),
            HIDDEN_FP,
            "post fingerprint differs from the protected base's pending record",
            id="owner-approved-another-outcome",
        ),
        pytest.param(
            # The migration breaks the importer in a new way while a pending
            # record exists for the hidden finding only.
            with_pending(HIDDEN_FP),
            BROKEN_FP,
            "a waived importer.*differs from the computed ledger",
            id="new-break-beside-the-approved-finding",
        ),
        pytest.param(
            with_pending(HIDDEN_FP, expires=date.today().isoformat()),
            HIDDEN_FP,
            "pending approval expired",
            id="stale-pending-record",
        ),
        pytest.param(
            # A record that a first plan consumed is active now; a second plan
            # stated against the old base finds no pending record to reuse.
            record("active", HIDDEN_FP),
            HIDDEN_FP,
            "consume needs a pending record",
            id="record-already-consumed",
        ),
    ],
)
def test_an_importer_consume_needs_its_exact_live_pending_record(
    tmp_path, monkeypatch, reader_block, observed, match
):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=importer_consume(),
        observed=observed,
        entries=reader_entries(**{READER: reader_block}),
    )
    refused(checkout, match)


def test_a_pending_record_of_another_module_is_not_consumed(tmp_path, monkeypatch):
    entries = reader_entries()
    entries[OTHER] = record("active", OTHER_FP) + record("pending", HIDDEN_FP)
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=importer_consume(),
        observed=HIDDEN_FP,
        entries=entries,
    )
    refused(checkout, "consume needs a pending record")


def test_an_importer_consume_against_a_moved_base_ledger_is_refused(
    tmp_path, monkeypatch
):
    """A plan stated for another protected base binds another ledger digest."""

    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=importer_consume(),
        observed=HIDDEN_FP,
        entries=reader_entries(**{READER: with_pending(HIDDEN_FP)}),
    )
    plan = json.loads(checkout.args.plan.read_text())
    plan["waiver_transition"]["base_ledger_sha256"] = "f" * 64
    checkout.args.plan.write_text(json.dumps(plan))
    refused(checkout, "base_ledger_sha256 differs from the protected-base")


@pytest.mark.parametrize(
    ("changes", "pending", "match"),
    [
        pytest.param(
            {"base_outcome": None, "post_outcome": None, "removed_findings": []},
            HIDDEN_FP,
            "an importer consume needs the base outcome and the post outcome",
            id="unbound-outcomes",
        ),
        pytest.param(
            {"post_outcome": copy.deepcopy(BROKEN_OUTCOME)},
            HIDDEN_FP,
            "bound post outcome does not hash to the post fingerprint",
            id="post-outcome-hides-a-finding",
        ),
        pytest.param(
            {"base_outcome": copy.deepcopy(POST_OUTCOME)},
            HIDDEN_FP,
            "bound base outcome does not hash to the base fingerprint",
            id="base-outcome-is-not-the-active-record",
        ),
        pytest.param(
            {
                "post_fingerprint": POST_FP,
                "post_outcome": copy.deepcopy(POST_OUTCOME),
            },
            POST_FP,
            "adds no finding; an outcome that only loses findings is a reduce",
            id="consume-without-an-added-finding",
        ),
        pytest.param(
            {"removed_findings": []},
            HIDDEN_FP,
            "removed_findings does not equal the difference",
            id="removal-not-declared",
        ),
        pytest.param(
            {
                "removed_findings": [
                    {"validator": "ci", "finding": KEPT},
                    {"validator": "ci", "finding": LOAD_FAILURE},
                ]
            },
            HIDDEN_FP,
            "removed_findings does not equal the difference",
            id="removal-overstated",
        ),
    ],
)
def test_an_importer_consume_binds_its_exact_outcomes(
    tmp_path, monkeypatch, changes, pending, match
):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=importer_consume(**changes),
        observed=pending,
        entries=reader_entries(**{READER: with_pending(pending)}),
    )
    refused(checkout, match)


def test_a_changed_file_consume_still_binds_no_outcomes(tmp_path, monkeypatch):
    """The outcome-bound consume form is for importers only."""

    entries = default_entries()
    entries[PRIMARY] = record("active", BASE_FP) + record("pending", POST_FP)
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        entries=entries,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(operation="consume"),
        ],
        measurements={PRIMARY: POST_FP, IMPORTER: None},
    )
    refused(checkout, "only reduce and an importer consume bind outcomes")


def test_a_matching_pending_record_is_never_consumed_implicitly(tmp_path, monkeypatch):
    """An importer that the plan does not name keeps its active record."""

    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=None,
        observed=HIDDEN_FP,
        entries=reader_entries(**{READER: with_pending(HIDDEN_FP)}),
    )
    refused(checkout, "a waived importer.*differs from the computed ledger")


def test_a_head_ledger_that_keeps_the_consumed_pending_record_is_refused(
    tmp_path, monkeypatch, capsys
):
    """The replays admit only the ledger that the bound operations compute."""

    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=importer_consume(),
        observed=HIDDEN_FP,
        entries=reader_entries(**{READER: with_pending(HIDDEN_FP)}),
    )
    report = migrate(checkout, capsys)
    ledger = checkout.repo / LEDGER
    computed = ledger.read_text()
    block = record("active", HIDDEN_FP)
    assert block in computed
    ledger.write_text(computed.replace(block, block + record("pending", HIDDEN_FP), 1))
    found = guard(checkout, changed(report))
    assert any(
        f"prior owner verification context differs from base: {LEDGER}" in str(issue)
        for issue in found
    ), found
    issues = audit(checkout, tmp_path, changed(report))
    assert any(
        f"{LEDGER} differs from the ledger that the receipt's operations compute"
        in str(issue)
        for issue in issues or []
    ), issues


def test_an_importer_without_a_pending_record_that_gains_a_finding_still_refuses(
    tmp_path, monkeypatch
):
    """The intent of the importer rule stays: no record, no added finding."""

    checkout = reader_checkout(
        tmp_path, monkeypatch, reader_operation=None, observed=HIDDEN_FP
    )
    refused(checkout, "a waived importer.*differs from the computed ledger")


def test_an_importer_outside_the_import_closure_is_refused(tmp_path, monkeypatch):
    """The plan only names an importer; the closure is read from the base tree."""

    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[*default_operations(), plain_operation(OTHER, "retire", OTHER_FP)],
        importers=[OTHER],
    )
    refused(checkout, "does not reach a file that the migration changes")


def test_a_changed_file_cannot_be_listed_as_an_importer(tmp_path, monkeypatch):
    checkout = waiver_checkout(tmp_path, monkeypatch, importers=[PRIMARY])
    refused(checkout, "lists a file that the migration changes as an importer")


def test_an_importer_reduce_with_a_new_finding_is_refused(tmp_path, monkeypatch):
    gained = outcome([KEPT, ALSO_KEPT, "Zero branch test coverage missing: `x`"])
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=reduce_operation(
            path=READER,
            post_outcome=gained,
            post_fingerprint=transition_rules.outcome_fingerprint(gained),
        ),
        observed=transition_rules.outcome_fingerprint(gained),
    )
    refused(checkout, "a finding after the migration that the active waiver does not")


RENAMED = outcome(
    ["Axiom rules engine compile failed: another module is plural", KEPT, ALSO_KEPT]
)


@pytest.mark.parametrize(
    ("observed", "match"),
    [
        # The 16: the load failure stays and names another module.
        (transition_rules.outcome_fingerprint(RENAMED), "observed failure"),
        # A finding that the load failure hid.
        (OTHER_FP, "observed failure"),
        (None, "its waiver must be retired"),
    ],
    ids=["text-changes", "new-finding", "passes-unnamed"],
)
def test_an_unnamed_importer_whose_outcome_changes_refuses_the_whole_plan(
    tmp_path, monkeypatch, observed, match
):
    checkout = reader_checkout(
        tmp_path, monkeypatch, reader_operation=None, observed=observed
    )
    refused(checkout, "a waived importer that the migration does not change.*" + match)


def test_an_importer_reduce_cannot_restate_a_changed_failure_text(
    tmp_path, monkeypatch
):
    """The same count of findings with one new text is not a sub-multiset."""

    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=reduce_operation(
            path=READER,
            post_outcome=RENAMED,
            post_fingerprint=transition_rules.outcome_fingerprint(RENAMED),
        ),
        observed=transition_rules.outcome_fingerprint(RENAMED),
    )
    refused(checkout, "that the active waiver does not cover")


def test_an_importer_retire_of_a_module_that_still_fails_is_refused(
    tmp_path, monkeypatch
):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=plain_operation(READER, "retire", BASE_FP),
        observed=BASE_FP,
    )
    refused(checkout, "a waived importer.*holds no active waiver for it")


def test_an_importer_reduce_must_be_the_observed_failure(tmp_path, monkeypatch):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=reduce_operation(path=READER),
        observed=OTHER_FP,
    )
    refused(checkout, "a waived importer.*differs from the computed ledger")


def test_every_importer_refusal_of_the_lane_names_its_declared_check(
    tmp_path, monkeypatch, capsys
):
    checkout = reader_checkout(
        tmp_path, monkeypatch, reader_operation=None, observed=BASE_FP
    )
    report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    migration, _ = cli._retired_source_metadata_replay(
        checkout.repo, Path(report["receipt_path"])
    )
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured({PRIMARY: POST_FP, IMPORTER: None, READER: OTHER_FP}),
    )
    found = cli._retired_source_metadata_waiver_measurement_issues(
        checkout.repo,
        migration,
        corpus_path=checkout.args.corpus_path,
        axiom_rules_path=checkout.args.axiom_rules_path,
    )
    assert len(found) == 1 and READER in found[0]
    assert typed(found, transition_rules.IMPORTER_OUTCOME_CHECK)


def test_a_foreign_ledger_line_beside_an_importer_operation_is_refused(
    tmp_path, monkeypatch, capsys
):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=plain_operation(READER, "retire", BASE_FP),
        observed=None,
    )
    report = migrate(checkout, capsys)
    repo = checkout.repo
    ledger = (repo / LEDGER).read_bytes()
    (repo / LEDGER).write_bytes(ledger.replace(OTHER_FP.encode(), IMPORTER_FP.encode()))
    assert guard(checkout, changed(report))
    assert typed(
        audit(checkout, tmp_path, changed(report)),
        transition_rules.AUDIT_TRANSITION_CHECK,
    )


def test_an_importer_that_the_change_modifies_is_refused(tmp_path, monkeypatch, capsys):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=plain_operation(READER, "retire", BASE_FP),
        observed=None,
    )
    report = migrate(checkout, capsys)
    (checkout.repo / READER).write_text(READER_TEXT + "# edited\n")
    paths = sorted([*changed(report), READER])
    assert guard(checkout, paths)
    found = audit(checkout, tmp_path, paths)
    assert typed(found, transition_rules.AUDIT_TRANSITION_CHECK)
    assert "importers that this change modifies" in found[0]


@pytest.mark.parametrize(
    "importers",
    [[], [READER, READER], [READER, OTHER], "us/statutes/26/98.yaml", [OTHER]],
    ids=["empty", "duplicate", "unsorted", "not-a-list", "no-operation"],
)
def test_the_importers_list_has_one_exact_form(importers):
    section = {
        "schema": transition_rules.TRANSITION_SCHEMA,
        "base_ledger_sha256": "0" * 64,
        "operations": [plain_operation(READER, "retire", BASE_FP)],
        "importers": importers,
    }
    with pytest.raises(WaiverTransitionError, match="importers must"):
        transition_rules.load_waiver_transition(section)


def test_waived_importers_are_read_from_the_tree_and_the_ledger():
    files = {
        PRIMARY: b"format: rulespec/v1\nrules: []\n",
        READER: READER_TEXT.encode(),
        OTHER: b"format: rulespec/v1\nrules: []\n",
        "us/statutes/26/97.yaml": READER_TEXT.encode(),
    }
    waivers = load_validation_waivers_bytes(
        ledger_text(reader_entries()).encode(),
        allow_expired=True,
        require_paths=False,
    )
    # 97 imports the primary and has no waiver; OTHER has a waiver and no import.
    assert transition_rules.waived_importers(
        waivers, base_files=files, changed_paths=[PRIMARY]
    ) == (READER,)
    assert (
        transition_rules.waived_importers(
            waivers, base_files=files, changed_paths=[OTHER]
        )
        == ()
    )
    # A changed file that imports another changed file is not an importer.
    assert (
        transition_rules.waived_importers(
            waivers, base_files=files, changed_paths=[PRIMARY, READER]
        )
        == ()
    )


UNREADABLE = b"format: rulespec/v1\nimports: [unclosed\n"


def test_one_unreadable_waived_module_refuses_no_plan_by_itself():
    """A waived module that does not parse is measured, not raised."""

    from axiom_encode.reviewed_replacement_pin_cascade import PinCascadeError

    files = {
        PRIMARY: b"format: rulespec/v1\nrules: []\n",
        READER: READER_TEXT.encode(),
        OTHER: UNREADABLE,
        IMPORTER: b"format: rulespec/v1\nrules: []\n",
    }
    from axiom_encode.reviewed_replacement_pin_cascade import _Tree

    with pytest.raises(PinCascadeError):
        _Tree(files).decoded(OTHER)
    waivers = load_validation_waivers_bytes(
        ledger_text(reader_entries()).encode(),
        allow_expired=True,
        require_paths=False,
    )
    # Its imports cannot be followed, so it counts as a reader of every
    # changed file: the lane measures it, and its outcome decides.
    assert transition_rules.waived_importers(
        waivers, base_files=files, changed_paths=[PRIMARY]
    ) == (READER, OTHER)
    assert transition_rules.waived_importers(
        waivers, base_files=files, changed_paths=[IMPORTER]
    ) == (OTHER,)
    # A module that reaches an unreadable module is treated the same way.
    files[READER] = b"format: rulespec/v1\nimports:\n  - us:statutes/26/99\nrules: []\n"
    assert transition_rules.waived_importers(
        waivers, base_files=files, changed_paths=[IMPORTER]
    ) == (READER, OTHER)
    # A plan may name it as an importer; the measurement decides the rest.
    transition = transition_rules.WaiverTransition(
        "0" * 64, (), importers=frozenset({OTHER})
    )
    transition_rules.require_importers_reach_changed_files(
        transition, base_files=files, changed_paths=[PRIMARY]
    )


def test_an_unreadable_waived_module_that_keeps_its_outcome_refuses_nothing(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        measurements={PRIMARY: POST_FP, IMPORTER: None, OTHER: OTHER_FP},
    )
    repo = checkout.repo
    (repo / OTHER).write_bytes(UNREADABLE)
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "an unreadable waived module")
    checkout.base = git(repo, "rev-parse", "HEAD")
    plan = json.loads(checkout.args.plan.read_text())
    plan["base_commit"] = checkout.base
    checkout.args.plan.write_text(json.dumps(plan))
    cli._RETIRED_SOURCE_METADATA_BASE_BLOB_CACHE.clear()
    report = migrate(checkout, capsys)
    assert LEDGER in report["waiver_paths"]


def test_the_plan_builder_classifies_importers_and_consumes_an_exact_pending_record():
    entries = reader_entries(
        **{READER: record("active", BASE_FP) + record("pending", POST_FP)}
    )
    raw = ledger_text(entries).encode()
    base_results = {
        PRIMARY: {"fingerprint": BASE_FP, "outcome": BASE_OUTCOME},
        READER: {"fingerprint": BASE_FP, "outcome": BASE_OUTCOME},
    }
    post = {
        PRIMARY: {"passed": False, "fingerprint": POST_FP, "outcome": POST_OUTCOME},
        IMPORTER: {"passed": True},
        READER: {"passed": False, "fingerprint": POST_FP, "outcome": POST_OUTCOME},
    }
    section = transition_rules.build_waiver_transition(
        raw, base_results=base_results, post_results=post, importers=[READER]
    )
    assert section["importers"] == [READER]
    # The pending record has the post fingerprint, but the importer only loses
    # findings: a reduce, and the pending record stays.
    by_path = {item["path"]: item["operation"] for item in section["operations"]}
    assert by_path == {IMPORTER: "retire", PRIMARY: "reduce", READER: "reduce"}
    # The load failure hid a finding, and the owner staged that exact outcome:
    # the importer consumes it and binds both outcomes.
    hidden = ledger_text(reader_entries(**{READER: with_pending(HIDDEN_FP)})).encode()
    revealed = {
        **post,
        READER: {"passed": False, "fingerprint": HIDDEN_FP, "outcome": HIDDEN_OUTCOME},
    }
    section = transition_rules.build_waiver_transition(
        hidden, base_results=base_results, post_results=revealed, importers=[READER]
    )
    [operation] = [item for item in section["operations"] if item["path"] == READER]
    assert operation == importer_consume()
    # Without the record, the same revealed finding refuses the plan.
    with pytest.raises(WaiverTransitionError, match="does not cover"):
        transition_rules.build_waiver_transition(
            ledger_text(reader_entries()).encode(),
            base_results=base_results,
            post_results=revealed,
            importers=[READER],
        )
    post[READER] = {
        "passed": False,
        "fingerprint": transition_rules.outcome_fingerprint(RENAMED),
        "outcome": RENAMED,
    }
    with pytest.raises(WaiverTransitionError, match="does not cover"):
        transition_rules.build_waiver_transition(
            raw, base_results=base_results, post_results=post, importers=[READER]
        )
    with pytest.raises(WaiverTransitionError, match="importers have no measurement"):
        transition_rules.build_waiver_transition(
            raw, base_results=base_results, post_results=post, importers=[OTHER]
        )


def test_a_reduce_to_the_same_fingerprint_is_refused(tmp_path, monkeypatch):
    """Mutation: the refusal names the unchanged fingerprint, not the findings."""

    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(
                post_outcome=copy.deepcopy(BASE_OUTCOME),
                post_fingerprint=BASE_FP,
                removed_findings=[],
            ),
        ],
    )
    refused(checkout, "reduce does not change the fingerprint")


# --- a crashed validator cannot carry a reduce -------------------------------

CI_CRASH = "the CI step raised before it gave its findings"
CRASH_BASE_OUTCOME = outcome([LOAD_FAILURE, KEPT], validators=("compile",))
CRASH_POST_OUTCOME = outcome([KEPT], validators=("compile",))
for _crash_outcome in (CRASH_BASE_OUTCOME, CRASH_POST_OUTCOME):
    # The same CI crash on both sides: ``error == issues == [text]``, the shape
    # of one measured CI finding.
    _crash_outcome["validate"]["validators"]["ci"] = {
        "error": CI_CRASH,
        "issues": [CI_CRASH],
    }
CRASH_BASE_FP = transition_rules.outcome_fingerprint(CRASH_BASE_OUTCOME)
CRASH_POST_FP = transition_rules.outcome_fingerprint(CRASH_POST_OUTCOME)


def test_the_bound_outcome_cannot_tell_a_ci_crash_from_a_ci_finding():
    """Residual of the subset proof, pinned: it reads only the bound outcome.

    A CI crash with the same text on both sides reads as one unchanged CI
    finding, so a reduce that only removes a compile finding passes the
    proof. The lane measurement refuses it (the tests below); the proof alone
    cannot, because the crash marker is no part of the fingerprinted outcome.
    """

    assert transition_rules.removed_findings(
        CRASH_BASE_OUTCOME, CRASH_POST_OUTCOME, path=PRIMARY
    ) == ({"validator": "compile", "finding": LOAD_FAILURE},)


def _crash_reduce_checkout(tmp_path, monkeypatch, *, crashed):
    """A reduce that removes a compile finding beside the same CI crash text."""

    entries = default_entries()
    entries[PRIMARY] = record("active", CRASH_BASE_FP)
    checkout = waiver_checkout(
        tmp_path,
        monkeypatch,
        entries=entries,
        operations=[
            plain_operation(IMPORTER, "retire", IMPORTER_FP),
            reduce_operation(
                base_fingerprint=CRASH_BASE_FP,
                post_fingerprint=CRASH_POST_FP,
                base_outcome=copy.deepcopy(CRASH_BASE_OUTCOME),
                post_outcome=copy.deepcopy(CRASH_POST_OUTCOME),
                removed_findings=[{"validator": "compile", "finding": LOAD_FAILURE}],
            ),
        ],
    )
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured({PRIMARY: CRASH_POST_FP, IMPORTER: None}, crashed=crashed),
    )
    return checkout


def test_a_reduce_whose_post_measurement_has_a_crashed_validator_is_refused(
    tmp_path, monkeypatch
):
    checkout = _crash_reduce_checkout(tmp_path, monkeypatch, crashed={PRIMARY: ["ci"]})
    refused(checkout, "validator\\(s\\) `ci` crashed after the migration")


def test_the_same_reduce_is_admitted_when_no_validator_crashed(
    tmp_path, monkeypatch, capsys
):
    """The refusal above is the crash report, not the outcome shape."""

    checkout = _crash_reduce_checkout(tmp_path, monkeypatch, crashed={})
    report = migrate(checkout, capsys)
    assert [
        (operation["path"], operation["operation"])
        for operation in report["waiver_operations"]
    ] == [(IMPORTER, "retire"), (PRIMARY, "reduce")]


def test_a_reduce_without_a_crash_report_is_refused(tmp_path, monkeypatch):
    checkout = waiver_checkout(tmp_path, monkeypatch)

    def fingerprint(modules, **inputs):
        rows = measured({PRIMARY: POST_FP, IMPORTER: None})(modules, **inputs)
        for row in rows:
            row.pop("crashed_validators", None)
        return rows

    monkeypatch.setattr(cli, "_fingerprint_validation_waiver_modules", fingerprint)
    refused(checkout, "does not report crashed validators")


def test_a_crash_refusal_of_the_lane_names_its_declared_check(
    tmp_path, monkeypatch, capsys
):
    checkout = waiver_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    migration, _ = cli._retired_source_metadata_replay(
        checkout.repo, Path(report["receipt_path"])
    )
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured({PRIMARY: POST_FP, IMPORTER: None}, crashed={PRIMARY: ["ci"]}),
    )
    found = cli._retired_source_metadata_waiver_measurement_issues(
        checkout.repo,
        migration,
        corpus_path=checkout.args.corpus_path,
        axiom_rules_path=checkout.args.axiom_rules_path,
    )
    assert len(found) == 1 and "`ci` crashed" in found[0]
    assert typed(found, transition_rules.LANE_MEASUREMENT_CHECK)


def test_an_importer_reduce_with_a_crashed_validator_is_refused(
    tmp_path, monkeypatch, capsys
):
    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=reduce_operation(path=READER),
        observed=POST_FP,
    )
    report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    migration, _ = cli._retired_source_metadata_replay(
        checkout.repo, Path(report["receipt_path"])
    )
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured(
            {PRIMARY: POST_FP, IMPORTER: None, READER: POST_FP},
            crashed={READER: ["ci"]},
        ),
    )
    found = cli._retired_source_metadata_waiver_measurement_issues(
        checkout.repo,
        migration,
        corpus_path=checkout.args.corpus_path,
        axiom_rules_path=checkout.args.axiom_rules_path,
    )
    assert len(found) == 1 and READER in found[0] and "`ci` crashed" in found[0]
    assert typed(found, transition_rules.IMPORTER_OUTCOME_CHECK)


def test_an_importer_consume_with_a_crashed_validator_is_refused(
    tmp_path, monkeypatch, capsys
):
    """A crash text is no measured finding, even when the owner staged it."""

    checkout = reader_checkout(
        tmp_path,
        monkeypatch,
        reader_operation=importer_consume(),
        observed=HIDDEN_FP,
        entries=reader_entries(**{READER: with_pending(HIDDEN_FP)}),
    )
    report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    migration, _ = cli._retired_source_metadata_replay(
        checkout.repo, Path(report["receipt_path"])
    )
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured(
            {PRIMARY: POST_FP, IMPORTER: None, READER: HIDDEN_FP},
            crashed={READER: ["ci"]},
        ),
    )
    found = cli._retired_source_metadata_waiver_measurement_issues(
        checkout.repo,
        migration,
        corpus_path=checkout.args.corpus_path,
        axiom_rules_path=checkout.args.axiom_rules_path,
    )
    assert len(found) == 1 and READER in found[0] and "`ci` crashed" in found[0]
    assert "importer consume is refused" in found[0]


def _amendment_timing_outcome(issues: list[str]) -> dict:
    """The shape the pipeline gives ``amendment_timing``: every issue, joined."""

    built = outcome([KEPT])
    built["validate"]["validators"]["amendment_timing"] = {
        "error": "\n".join(issues),
        "issues": sorted(issues),
    }
    return built


def test_amendment_timing_with_two_issues_on_the_post_side_is_refused_today():
    """Pinned limit: ``amendment_timing`` joins its issues into ``error``.

    With two or more issues the error is no listed finding, so the post side
    reads as an errored validator and the reduce is refused, also when the
    findings are a subset. That is the strict direction. Today no waiver
    outcome holds ``amendment_timing``: ``validation-waivers fingerprint``
    builds its pipeline with no amendment documents, and the check runs only
    with them (the fake pipeline of ``test_validation_waiver_audit_cli`` takes
    no such argument). A producer that adds them must change this rule first.
    """

    two = ["amendment timing: first", "amendment timing: second"]
    base = _amendment_timing_outcome(two)
    base["validate"]["validators"]["ci"]["issues"].append(LOAD_FAILURE)
    with pytest.raises(
        transition_rules.WaiverTransitionError,
        match="`amendment_timing` reports an error after the migration",
    ):
        transition_rules.removed_findings(
            base, _amendment_timing_outcome(two), path=PRIMARY
        )
    # One issue: the joined error is that issue, a measured finding.
    one = ["amendment timing: first"]
    assert (
        transition_rules.removed_findings(
            _amendment_timing_outcome(one), _amendment_timing_outcome(one), path=PRIMARY
        )
        == ()
    )


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_only_workers_start_the_modules_longest_first(
    tmp_path, monkeypatch, capsys, workers
):
    checkout = _crash_reduce_checkout(tmp_path, monkeypatch, crashed={})
    _measured_in_workers(monkeypatch, checkout, workers)
    seen = []
    parallel = cli._fingerprint_validation_waiver_modules_parallel

    def recorded(modules, **kwargs):
        seen.append(kwargs["costs"])
        return parallel(modules, **kwargs)

    monkeypatch.setattr(
        cli, "_fingerprint_validation_waiver_modules_parallel", recorded
    )
    migrate(checkout, capsys)
    (costs,) = seen
    if workers == 1:
        assert costs is None
    else:
        assert costs.proxy
        assert costs.source == "distinct modules each companion test references"
        assert set(costs.module_milliseconds) == {PRIMARY, IMPORTER}


def test_the_start_order_changes_no_result(tmp_path, monkeypatch, capsys):
    """Either start order gives the same rows and the same ledger operations."""

    reports = []
    for name, reverse in (("forward", False), ("reverse", True)):
        (tmp_path / name).mkdir()
        checkout = _crash_reduce_checkout(tmp_path / name, monkeypatch, crashed={})
        _measured_in_workers(monkeypatch, checkout, 2)
        ranks = {PRIMARY: 2, IMPORTER: 1} if reverse else {PRIMARY: 1, IMPORTER: 2}
        original = cli._waiver_partition.companion_reference_costs

        def ranked(root, paths, ranks=ranks, original=original):
            costs = original(root, paths)
            return dataclasses.replace(costs, module_milliseconds=ranks)

        monkeypatch.setattr(cli._waiver_partition, "companion_reference_costs", ranked)
        starts = []
        write = cli._waiver_partition.write_audit_line
        monkeypatch.setattr(
            cli._waiver_partition,
            "write_audit_line",
            lambda line, write=write: starts.append(line) or write(line),
        )
        report = migrate(checkout, capsys)
        started = [line.rsplit(" ", 1)[-1] for line in starts if " start: " in line]
        assert started == sorted(ranks, key=lambda path: -ranks[path])
        reports.append((report, (checkout.repo / LEDGER).read_bytes()))
        monkeypatch.setattr(
            cli._waiver_partition, "companion_reference_costs", original
        )
        monkeypatch.setattr(cli._waiver_partition, "write_audit_line", write)
    (forward, forward_ledger), (reverse, reverse_ledger) = reports
    assert forward["waiver_operations"] == reverse["waiver_operations"]
    assert forward["waiver_paths"] == reverse["waiver_paths"]
    assert forward_ledger == reverse_ledger


@pytest.mark.parametrize("workers", [2, 4])
def test_a_worker_that_raises_refuses_the_plan(tmp_path, monkeypatch, workers):
    checkout = _crash_reduce_checkout(tmp_path, monkeypatch, crashed={})
    _measured_in_workers(monkeypatch, checkout, workers)
    measured = cli._fingerprint_validation_waiver_modules

    def failing(modules, **kwargs):
        if any(Path(module).as_posix() == IMPORTER for module in modules):
            raise RuntimeError("worker failed on purpose")
        return measured(modules, **kwargs)

    monkeypatch.setattr(cli, "_fingerprint_validation_waiver_modules", failing)
    refused(checkout, "worker failed on purpose")


def test_the_worker_count_is_capped_by_the_available_cpus(
    tmp_path, monkeypatch, capsys
):
    checkout = _crash_reduce_checkout(tmp_path, monkeypatch, crashed={})
    _measured_in_workers(monkeypatch, checkout, 4)
    monkeypatch.setattr(cli, "_available_cpu_count", lambda: 1)
    read = []
    monkeypatch.setattr(
        cli._waiver_partition,
        "companion_reference_costs",
        lambda *args: read.append(args),
    )
    migrate(checkout, capsys)
    # No proxy is read for a run that has one process.
    assert read == []
    # One CPU: the one-process path, with no pool at all.
    assert _InProcessPool.sizes == []
