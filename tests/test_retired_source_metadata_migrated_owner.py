"""After a metadata migration lands: what may change a migrated module.

A module that a v3 plan migrated with a non-generator owner kind keeps the
lock of a v1-owned module. Its migration manifest is a valid predecessor only
for another metadata migration. The publication slice admits exactly the
owner-record deletions that the receipt binds.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

import axiom_encode.cli as cli
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.retired_source_metadata import RetiredSourceMetadataError
from axiom_encode.retired_source_metadata_workflow import (
    migration_changes,
    stage_inventory,
    verify_committed_inventory,
)
from tests.test_cli import TestGuardGenerated as _GuardFixtures
from tests.test_retired_source_metadata_cli import BROKER, git
from tests.test_retired_source_metadata_legacy_owner import (
    COMPANION,
    HISTORICAL_ROOT_OWNER,
    IMPORTER,
    PLAN_SCHEMA,
    PLAN_SCHEMA_V2,
    PRIMARY,
    SECOND_PRIMARY,
    build_checkout,
    changed,
    guard,
    migrate,
    owner_path,
    rebase_plan,
    refused,
)

NOT_GENERATED = "is covered only by non-generator apply manifest(s)"


def land(checkout) -> str:
    """Commit the installed migration; the new commit is the protected base."""

    git(checkout.repo, "add", "-A")
    git(checkout.repo, "commit", "-m", "landed")
    checkout.base = git(checkout.repo, "rev-parse", "HEAD")
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    return checkout.base


def generator_manifest(checkout, files: list[str]) -> bytes:
    """A verified v5 generator manifest for the live bytes of ``files``."""

    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )
    fixtures = _GuardFixtures()
    fixtures.source_attestation = resolve_corpus_source_unit(
        "us/statute/26/1", release
    ).source_attestation
    fixtures.source_attestation["generation_input_sha256"] = (
        fixtures.source_attestation["resolved_text_sha256"]
    )
    fixtures.source_attestation["rulespec_root"] = "rulespec-us/us"
    payload = fixtures._model_manifest(
        [
            {
                "path": path,
                "sha256": hashlib.sha256(
                    (checkout.repo / path).read_bytes()
                ).hexdigest(),
            }
            for path in files
        ]
    )
    # Signed now, so it is later than the migration manifest it displaces.
    payload.pop("signature", None)
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    cli._sign_applied_encoding_manifest(payload, BROKER)
    return (json.dumps(payload) + "\n").encode()


# ---- S5: the migration manifest keeps the lock of a v1 owner ----


def test_a_generator_manifest_is_a_valid_owner_of_these_files_on_a_free_module(
    tmp_path, monkeypatch
):
    """Control: the swapped-in manifest of the next tests verifies by itself."""

    checkout = build_checkout(tmp_path, monkeypatch, primary_owner="absent")
    owner = checkout.repo / owner_path(PRIMARY)
    owner.parent.mkdir(parents=True, exist_ok=True)
    owner.write_bytes(generator_manifest(checkout, [PRIMARY, COMPANION]))
    payload, _, _, issues = cli._load_verified_applied_encoding_manifest_payload(
        checkout.repo, owner_path(PRIMARY).as_posix()
    )
    assert payload is not None and issues == []
    assert cli._applied_manifest_counts_as_generated(payload) is True


def test_a_manifest_only_swap_of_a_migrated_module_is_refused(
    tmp_path, monkeypatch, capsys
):
    """No ordinary head manifest may take the place of a migration manifest
    of a module that had a v1 owner."""

    checkout = build_checkout(tmp_path, monkeypatch, primary_owner="legacy")
    migrate(checkout, capsys)
    land(checkout)
    owner = owner_path(PRIMARY).as_posix()
    # The unchanged migration manifest, named as a changed path, is not locked
    # out of the tree.
    assert not any(
        "owner record of a metadata migration" in issue
        for issue in guard(checkout, [owner])
    )
    (checkout.repo / owner).write_bytes(
        generator_manifest(checkout, [PRIMARY, COMPANION])
    )
    issues = guard(checkout, [owner])
    assert any(
        f"{owner} at the immutable base is the owner record of a metadata "
        "migration for a module without a generator owner" in issue
        for issue in issues
    ), issues


def test_a_plain_re_encode_of_a_migrated_module_is_refused(
    tmp_path, monkeypatch, capsys
):
    """New rule bytes with a generator manifest: refused, as for a v1 owner."""

    checkout = build_checkout(tmp_path, monkeypatch)
    migrate(checkout, capsys)
    land(checkout)
    primary = checkout.repo / PRIMARY
    primary.write_text(primary.read_text().replace("'0.20'", "'0.21'"))
    owner = owner_path(PRIMARY).as_posix()
    (checkout.repo / owner).write_bytes(
        generator_manifest(checkout, [PRIMARY, COMPANION])
    )
    issues = guard(checkout, [PRIMARY, owner])
    assert any(
        f"{owner} at the immutable base is the owner record of a metadata "
        "migration for a module without a generator owner" in issue
        for issue in issues
    ), issues


def test_a_later_migration_manifest_must_name_the_exact_base_manifest_bytes(
    tmp_path, monkeypatch, capsys
):
    """The claim holds without the replay: it compares the base digest itself.

    The replay check is switched off here, so the digest comparison of the
    claim is the only thing that can refuse the forged manifest.
    """

    # The importer has a v1 owner, so its migration manifest is locked.
    checkout = build_checkout(
        tmp_path, monkeypatch, second_primary=True, importer_owner="legacy"
    )
    migrate(checkout, capsys)
    rebase_plan(checkout, [SECOND_PRIMARY])
    second = migrate(checkout, capsys)
    assert guard(checkout, changed(second)) == []
    target = checkout.repo / owner_path(IMPORTER)
    manifest = json.loads(target.read_bytes())
    assert manifest["prior_manifest"]["kind"] == "migrated"
    manifest["prior_manifest"]["sha256"] = "0" * 64
    manifest.pop("signature")
    cli._sign_applied_encoding_manifest(manifest, BROKER)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    monkeypatch.setattr(
        cli, "_retired_source_metadata_manifest_issues", lambda *_, **__: []
    )
    monkeypatch.setattr(
        cli, "_retired_source_metadata_change_set_issues", lambda *_, **__: []
    )
    issues = guard(checkout, changed(second))
    assert any(
        f"{owner_path(IMPORTER).as_posix()} at the immutable base is the owner "
        "record of a metadata migration" in issue
        for issue in issues
    ), issues


@pytest.mark.parametrize(
    ("primary_owner", "old_layout", "before"),
    [
        ("legacy", (), 1),
        ("legacy", ("historical-root",), 2),
        ("absent", ("historical-root",), 1),
        ("absent", (), 0),
    ],
)
def test_the_replacement_lane_finds_the_owner_of_a_migrated_module(
    tmp_path, monkeypatch, capsys, primary_owner, old_layout, before
):
    """After the migration exactly one owner record exists: the canonical one."""

    checkout = build_checkout(
        tmp_path, monkeypatch, primary_owner=primary_owner, old_layout=old_layout
    )

    def lookup():
        return cli._legacy_replacement_base_manifest_path(
            checkout.repo, checkout.base, Path(PRIMARY)
        )

    if before == 1:
        assert lookup().as_posix() in {
            owner_path(PRIMARY).as_posix(),
            HISTORICAL_ROOT_OWNER,
        }
    else:
        with pytest.raises(RuntimeError, match="exactly one historical ownership"):
            lookup()
    migrate(checkout, capsys)
    land(checkout)
    assert lookup() == owner_path(PRIMARY)


# ---- S6: one test for each check that no test covered ----


def test_a_settled_receipt_admits_nothing_when_its_paths_are_named_again(
    tmp_path, monkeypatch, capsys
):
    """The admission is for the change that introduces the receipt only."""

    checkout = build_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    paths = changed(report)
    assert guard(checkout, paths) == []
    assert cli._retired_source_metadata_admitted_manifests(
        checkout.repo, paths, base_ref=checkout.base
    ) == frozenset(report["manifest_paths"])
    landed = land(checkout)
    assert (
        cli._retired_source_metadata_admitted_manifests(
            checkout.repo, paths, base_ref=landed
        )
        == frozenset()
    )
    # Named again after landing, the same paths are refused.
    assert guard(checkout, paths)


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
def test_an_earlier_plan_schema_names_the_generator_rule_for_a_migrated_owner(
    tmp_path, monkeypatch, capsys, schema
):
    """The owner lookup itself refuses, with the generator-owner message."""

    checkout = build_checkout(tmp_path, monkeypatch, second_primary=True)
    migrate(checkout, capsys)
    # The second module has a generator owner, so only the importer's owner
    # (the manifest of the first migration, kind ``absent``) is in question.
    second_owner = checkout.repo / owner_path(SECOND_PRIMARY)
    second_owner.parent.mkdir(parents=True, exist_ok=True)
    second_owner.write_bytes(generator_manifest(checkout, [SECOND_PRIMARY]))
    rebase_plan(checkout, [SECOND_PRIMARY])
    plan = json.loads(checkout.args.plan.read_text())
    plan["schema_version"] = schema
    checkout.args.plan.write_text(json.dumps(plan))
    refused(
        checkout,
        monkeypatch,
        f"{IMPORTER} prior owner is not a verified v5 generator owner",
    )


def test_the_ownership_scan_reads_every_string_of_a_kind_bearing_wrapper(
    tmp_path, monkeypatch, capsys
):
    """A wrapper with ``kind`` gets no receipt treatment: the scan reads it all.

    Only the exact three-field wrapper of a generator lineage is read as a
    receipt wrapper. A wrapper with ``kind`` or ``superseded`` is scanned like
    any other value, so none of its strings is left out.
    """

    checkout = build_checkout(
        tmp_path, monkeypatch, second_primary=True, old_layout=("historical-root",)
    )
    migrate(checkout, capsys)
    primary = json.loads((checkout.repo / owner_path(PRIMARY)).read_bytes())
    assert set(primary["prior_manifest"]) == {
        "path",
        "sha256",
        "manifest",
        "kind",
        "superseded",
    }
    strings, _ = cli._unreceipted_retirement_manifest_strings(primary)
    nested, _ = cli._unreceipted_retirement_manifest_strings(
        {"anything": primary["prior_manifest"]}
    )
    assert nested <= strings
    assert {"legacy", "historical-root", HISTORICAL_ROOT_OWNER} <= strings
    rebase_plan(checkout, [SECOND_PRIMARY])
    migrate(checkout, capsys)
    importer = json.loads((checkout.repo / owner_path(IMPORTER)).read_bytes())
    assert importer["prior_manifest"]["kind"] == "migrated"
    strings, _ = cli._unreceipted_retirement_manifest_strings(importer)
    nested, _ = cli._unreceipted_retirement_manifest_strings(
        {"anything": importer["prior_manifest"]}
    )
    assert nested <= strings and "migrated" in strings and "absent" in strings


# ---- B1: the publication slice admits exactly the bound deletions ----


@pytest.fixture
def published(tmp_path, monkeypatch, capsys):
    checkout = build_checkout(
        tmp_path,
        monkeypatch,
        primary_owner="absent",
        old_layout=("historical-root",),
    )
    checkout.record = (checkout.repo / HISTORICAL_ROOT_OWNER).read_bytes()
    checkout.report = migrate(checkout, capsys)
    checkout.request = checkout.args.plan
    return checkout


def test_the_slice_admits_a_deletion_that_the_receipt_binds(published, tmp_path):
    repo = published.repo
    receipt = json.loads((repo / published.report["receipt_path"]).read_bytes())
    (bound,) = [
        record
        for item in receipt["files"]
        for record in item["prior_manifest"].get("superseded", [])
    ]
    assert bound == {
        "layout": "historical-root",
        "path": HISTORICAL_ROOT_OWNER,
        "sha256": hashlib.sha256(published.record).hexdigest(),
        "size": len(published.record),
    }
    inventory = migration_changes(repo, published.base, request=published.request)
    assert [item for item in inventory["changes"] if item["status"] == "D"] == [
        {"path": HISTORICAL_ROOT_OWNER, "status": "D", "sha256": bound["sha256"]}
    ]
    assert sorted(item["path"] for item in inventory["changes"]) == changed(
        published.report
    )
    packaged = tmp_path / "inventory.json"
    packaged.write_text(json.dumps(inventory))
    stage_inventory(repo, request=published.request, inventory=packaged)
    git(repo, "commit", "-m", "migration")
    verify_committed_inventory(repo, request=published.request, inventory=packaged)
    assert git(repo, "ls-tree", "HEAD", "--", HISTORICAL_ROOT_OWNER) == ""


def test_the_slice_refuses_a_deletion_that_the_receipt_does_not_bind(published):
    (published.repo / COMPANION).unlink()
    with pytest.raises(ValueError, match="unexpected=\\['" + COMPANION):
        migration_changes(published.repo, published.base, request=published.request)


def test_the_slice_refuses_a_rename_of_the_bound_record(published):
    """A rename is one deletion and one addition; the addition is not bound."""

    renamed = published.repo / HISTORICAL_ROOT_OWNER.replace("25A", "25A-kept")
    renamed.write_bytes(published.record)
    with pytest.raises(ValueError, match="unexpected=.*25A-kept"):
        migration_changes(published.repo, published.base, request=published.request)


def test_the_slice_refuses_a_rename_of_a_migrated_module(published):
    repo = published.repo
    (repo / PRIMARY).rename(repo / PRIMARY.replace("25A", "25Z"))
    with pytest.raises(ValueError):
        migration_changes(repo, published.base, request=published.request)


def test_the_slice_refuses_a_bound_record_that_was_not_deleted(published):
    restored = published.repo / HISTORICAL_ROOT_OWNER
    restored.parent.mkdir(parents=True, exist_ok=True)
    restored.write_bytes(published.record)
    with pytest.raises(RetiredSourceMetadataError, match="did not delete"):
        migration_changes(published.repo, published.base, request=published.request)


def _evidence(published):
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    return cli.retired_source_metadata_change_set(
        published.repo, Path(published.report["receipt_path"])
    )


def test_the_slice_needs_status_deleted_for_a_bound_record(published, monkeypatch):
    """The slice checks the Git status itself, not only the change set."""

    evidence = _evidence(published)
    restored = published.repo / HISTORICAL_ROOT_OWNER
    restored.parent.mkdir(parents=True, exist_ok=True)
    restored.write_bytes(published.record + b"\n")
    monkeypatch.setattr(cli, "retired_source_metadata_change_set", lambda *_: evidence)
    with pytest.raises(ValueError, match="must delete the owner record"):
        migration_changes(published.repo, published.base, request=published.request)


@pytest.mark.parametrize(
    "change",
    [
        lambda record: record.update(sha256="0" * 64),
        lambda record: record.update(size=record["size"] + 1),
    ],
    ids=["digest", "size"],
)
def test_the_slice_compares_the_deleted_base_bytes_with_the_receipt(
    published, monkeypatch, change
):
    evidence = _evidence(published)
    change(evidence["deleted_owners"][0])
    monkeypatch.setattr(cli, "retired_source_metadata_change_set", lambda *_: evidence)
    with pytest.raises(ValueError, match="deletes bytes that its receipt does not"):
        migration_changes(published.repo, published.base, request=published.request)


def test_the_slice_refuses_an_unbound_deletion_even_when_evidence_names_it(
    published, monkeypatch
):
    """A path in the change set that is not a bound record may not be deleted."""

    evidence = _evidence(published)
    (published.repo / PRIMARY).unlink()
    monkeypatch.setattr(cli, "retired_source_metadata_change_set", lambda *_: evidence)
    with pytest.raises(ValueError, match="may not delete a file its receipt does"):
        migration_changes(published.repo, published.base, request=published.request)


def test_the_committed_tree_may_not_keep_a_deleted_record(published, tmp_path):
    repo = published.repo
    inventory = migration_changes(repo, published.base, request=published.request)
    packaged = tmp_path / "inventory.json"
    packaged.write_text(json.dumps(inventory))
    stage_inventory(repo, request=published.request, inventory=packaged)
    git(repo, "commit", "-m", "migration")
    verified = dict(inventory)
    from axiom_encode import retired_source_metadata_workflow as workflow

    original = workflow._git

    def kept(repo_path, *args):
        if args[:1] == ("ls-tree",) and "HEAD" in args:
            return b"100644 blob " + b"0" * 40 + b"\tkept\0"
        return original(repo_path, *args)

    workflow_verify = workflow.verify_inventory
    try:
        workflow.verify_inventory = lambda *_, **__: verified
        workflow._git = kept
        with pytest.raises(ValueError, match="kept a deleted owner record"):
            verify_committed_inventory(
                repo, request=published.request, inventory=packaged
            )
    finally:
        workflow._git = original
        workflow.verify_inventory = workflow_verify


# ---- B2 (owner decision pending): the two variants of the lock ----

ALL_KINDS = frozenset({"legacy", "old-layout", "absent"})
LEGACY_ONLY = frozenset({"legacy"})
LOCKED = "owner record of a metadata migration"


def test_the_default_locks_only_a_module_that_had_a_v1_owner():
    """Owner decision of 2026-12-16."""

    assert cli.RETIRED_SOURCE_METADATA_LOCKED_FIRST_OWNER_KINDS == LEGACY_ONLY


def _plain_re_encode(checkout, delete=()):
    """New rule bytes without the retired field, with a fresh generator owner."""

    primary = checkout.repo / PRIMARY
    text = primary.read_text().replace("'0.20'", "'0.21'")
    text = text.replace("    values:\n      example_rate: 0.2\n", "")
    assert text != primary.read_text()
    primary.write_text(text)
    owner = owner_path(PRIMARY).as_posix()
    (checkout.repo / owner).parent.mkdir(parents=True, exist_ok=True)
    (checkout.repo / owner).write_bytes(
        generator_manifest(checkout, [PRIMARY, COMPANION])
    )
    for path in delete:
        (checkout.repo / path).unlink()
    return guard(checkout, [PRIMARY, owner, *delete])


@pytest.mark.parametrize(
    ("primary_owner", "old_layout", "admitted"),
    [
        ("absent", (), True),
        ("absent", ("historical-root",), True),
        ("legacy", (), False),
    ],
    ids=["absent", "old-layout", "legacy"],
)
@pytest.mark.parametrize("migrated", [False, True], ids=["before", "after"])
def test_a_plain_re_encode_has_the_same_answer_before_and_after_a_migration(
    tmp_path, monkeypatch, capsys, primary_owner, old_layout, admitted, migrated
):
    """The migration changes what a module may do in no row of the matrix.

    ``absent``: a plain signed re-encode is admitted. ``old-layout``: admitted
    with the deletion of the stale record before the migration; the migration
    deletes the record, so a plain re-encode is admitted after it. ``legacy``:
    refused before (the v1 owner) and after (the lock).
    """

    checkout = build_checkout(
        tmp_path, monkeypatch, primary_owner=primary_owner, old_layout=old_layout
    )
    if migrated:
        migrate(checkout, capsys)
        land(checkout)
    issues = _plain_re_encode(
        checkout,
        delete=[HISTORICAL_ROOT_OWNER] if old_layout and not migrated else [],
    )
    if admitted:
        assert issues == []
    elif migrated:
        assert any(LOCKED in issue for issue in issues), issues
    else:
        assert any("is not an encoder apply manifest" in issue for issue in issues)


@pytest.mark.parametrize(
    ("variant", "primary_owner", "old_layout", "kind", "locked"),
    [
        (ALL_KINDS, "legacy", (), "legacy", True),
        (ALL_KINDS, "absent", (), "absent", True),
        (ALL_KINDS, "absent", ("historical-root",), "old-layout", True),
        (LEGACY_ONLY, "legacy", (), "legacy", True),
        (LEGACY_ONLY, "absent", (), "absent", False),
        (LEGACY_ONLY, "absent", ("historical-root",), "old-layout", False),
    ],
)
def test_each_variant_of_the_lock_on_a_manifest_swap(
    tmp_path, monkeypatch, capsys, variant, primary_owner, old_layout, kind, locked
):
    """With the lock, a generator manifest is refused; without it, admitted."""

    monkeypatch.setattr(
        cli, "RETIRED_SOURCE_METADATA_LOCKED_FIRST_OWNER_KINDS", variant
    )
    checkout = build_checkout(
        tmp_path, monkeypatch, primary_owner=primary_owner, old_layout=old_layout
    )
    migrate(checkout, capsys)
    owner = owner_path(PRIMARY).as_posix()
    migrated = json.loads((checkout.repo / owner).read_bytes())
    assert migrated["prior_manifest"]["kind"] == kind
    land(checkout)
    (checkout.repo / owner).write_bytes(
        generator_manifest(checkout, [PRIMARY, COMPANION])
    )
    issues = guard(checkout, [owner])
    assert any(LOCKED in issue for issue in issues) is locked, issues
    if not locked:
        # The module takes a generator owner, as it may before the migration.
        assert issues == []


@pytest.mark.parametrize(
    ("variant", "first", "locked"),
    [
        (ALL_KINDS, "legacy", True),
        (ALL_KINDS, "absent", True),
        (LEGACY_ONLY, "legacy", True),
        (LEGACY_ONLY, "absent", False),
        (LEGACY_ONLY, "old-layout", False),
        (LEGACY_ONLY, "unknown-kind", True),
        (LEGACY_ONLY, None, True),
    ],
)
def test_a_chain_of_migrations_takes_the_lock_of_its_first_owner_kind(
    monkeypatch, variant, first, locked
):
    """Kind ``migrated`` follows the chain; a malformed chain stays locked."""

    monkeypatch.setattr(
        cli, "RETIRED_SOURCE_METADATA_LOCKED_FIRST_OWNER_KINDS", variant
    )
    tool = cli.RETIRED_SOURCE_METADATA_TOOL
    root = {"tool": tool, "prior_manifest": {"path": "p", "kind": first}}
    if first is None:
        root = {"tool": tool, "prior_manifest": "not a mapping"}
    middle = {
        "tool": tool,
        "prior_manifest": {"path": "p", "kind": "migrated", "manifest": root},
    }
    head = {
        "tool": tool,
        "prior_manifest": {"path": "p", "kind": "migrated", "manifest": middle},
    }
    issue = cli._retired_source_metadata_locked_base_issue(
        json.dumps(head).encode(), manifest_path="m.json"
    )
    assert (issue is not None) is locked
    # A manifest with a generator lineage (no kind) is never locked here.
    assert (
        cli._retired_source_metadata_locked_base_issue(
            json.dumps({"tool": tool, "prior_manifest": {"path": "p"}}).encode(),
            manifest_path="m.json",
        )
        is None
    )
