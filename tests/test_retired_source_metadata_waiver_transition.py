"""Waiver ledger transition of a metadata-only migration (plan schema v3).

A v3 plan may carry ``waiver_transition``: one ``retire``, ``reduce`` or
``consume`` operation per waived file that the migration changes. The tool
computes the ledger and the toolchain digest; the receipt binds every
operation; the guard and the audit admit the ledger only as the exact
recomputed postimage, in the change that introduces the receipt. Each
known-bad case below must stay refused.
"""

from __future__ import annotations

import copy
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


def measured(results: dict[str, str | None]):
    """A stand-in for validation: ``None`` passes, a fingerprint fails."""

    def fingerprint(modules, *, root, **_):
        # The real function takes repository-relative module paths.
        assert all(not Path(module).is_absolute() for module in modules)
        return [
            {
                "path": Path(module).as_posix(),
                "passed": results[Path(module).as_posix()] is None,
                "fingerprint": results[Path(module).as_posix()] or "sha256:" + "0" * 64,
            }
            for module in modules
        ]

    return fingerprint


def waiver_checkout(
    tmp_path,
    monkeypatch,
    *,
    entries: dict[str, str] | None = None,
    operations: list[dict] | None = None,
    measurements: dict[str, str | None] | None = None,
    schema: str | None = None,
):
    """A PR B checkout whose base holds a real ledger and a plan transition."""

    checkout = build_checkout(tmp_path, monkeypatch)
    repo = checkout.repo
    raw = ledger_text(entries if entries is not None else default_entries()).encode()
    (repo / LEDGER).write_bytes(raw)
    # A waived module that the migration does not touch.
    (repo / OTHER).write_text("format: rulespec/v1\nrules: []\n")
    toolchain = repo / TOOLCHAIN
    toolchain.write_bytes(
        transition_rules.toolchain_postimage(toolchain.read_bytes(), raw)
    )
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


def test_a_new_companion_failure_is_refused():
    post = copy.deepcopy(POST_OUTCOME)
    post["companion"]["passed"] = False
    post["companion"]["failures"] = [{"case": "a", "file": None, "message": "wrong"}]
    with pytest.raises(WaiverTransitionError, match="companion"):
        transition_rules.removed_findings(BASE_OUTCOME, post, path=PRIMARY)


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
