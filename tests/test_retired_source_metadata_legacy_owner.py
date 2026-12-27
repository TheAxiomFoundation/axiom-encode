"""Plan schema v3: a metadata-only migration of a module no v5 generator owns.

A v3 plan may migrate a module whose only owner records are historical v1
manifests (kind ``legacy``: at the canonical position, at an old-layout
position that the migration deletes, or both) or that has no owner record
(kind ``absent``). The receipt and the signed manifest record the kind; neither
kind makes the module generator-owned; the guard admits the files only in the
change that lands the receipt; every other owner state stays refused.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import axiom_encode.cli as cli
from axiom_encode import reviewed_replacement_pin_cascade as pin_cascade
from axiom_encode.checks import ValidationIssue
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.owner_checks import (
    LEGACY_V1_OWNER_SHAPE_CHECK,
    RETIRED_SOURCE_METADATA_RECEIPT_CHECK,
)
from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_V2,
    PLAN_SCHEMA_V3,
    RECEIPT_SCHEMA_V3,
    RETIRED_LAYOUT_FINDINGS,
    RetiredSourceMetadataError,
    legacy_owner_manifest_issues,
)
from tests.test_cli import TestGuardGenerated as _GuardFixtures
from tests.test_cli import _bind_test_corpus_release
from tests.test_retired_source_metadata_cli import (
    BROKER,
    ENCODER,
    PRIVATE,
    PROVENANCE,
    WAIVER,
    git,
    repository_bytes,
)

PRIMARY = "us/statutes/26/25A.yaml"
COMPANION = "us/statutes/26/25A.test.yaml"
IMPORTER = "us/policies/importer.yaml"
SECOND_PRIMARY = "us/statutes/26/25B.yaml"
RULES = """rules:
  - name: example_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2025-01-01'
        formula: '0.20'
"""


def owner_path(relative: str) -> Path:
    return cli._applied_encoding_manifest_path(Path(relative))


def legacy_manual_manifest(repo: Path, files: list[str]) -> dict[str, object]:
    """The manual v1 shape that ``sign-applied-files`` wrote (HMAC, untrusted)."""

    return {
        "schema_version": "axiom-encode/applied-rulespec/v1",
        "tool": "axiom-encode sign-applied-files",
        "backend": "manual",
        "runner": "manual-attestation",
        "model": "",
        "axiom_encode_version": "0.2.1200",
        "generated_at": "2026-08-04T13:37:30+00:00",
        "applied_files": [
            {
                "path": path,
                "sha256": hashlib.sha256((repo / path).read_bytes()).hexdigest(),
            }
            for path in files
        ],
        "signature": {"algorithm": "hmac-sha256", "key_id": "legacy", "value": "0"},
    }


def write_owner(repo: Path, relative: str, files: list[str], kind: str, fixtures):
    """Write one base owner of the named kind; ``absent`` writes nothing."""

    target = repo / owner_path(relative)
    if kind == "absent":
        return
    if kind == "generator":
        payload = fixtures._model_manifest(
            [
                {
                    "path": path,
                    "sha256": hashlib.sha256((repo / path).read_bytes()).hexdigest(),
                }
                for path in files
            ]
        )
        cli._sign_applied_encoding_manifest(payload, BROKER)
    else:
        payload = legacy_manual_manifest(repo, files)
        if kind == "legacy_stale_hash":
            payload["applied_files"][0]["sha256"] = "0" * 64
        elif kind == "legacy_deterministic":
            payload["tool"] = "axiom-encode repair-proof-import-hashes"
            payload["backend"] = "deterministic"
            payload["runner"] = "deterministic-repair"
        elif kind == "legacy_generated_backend":
            payload["tool"] = "axiom-encode encode --apply"
            payload["backend"] = "codex"
            payload["runner"] = "codex-gpt-5.5"
        elif kind == "legacy_claims_lineage":
            payload["replacement_manifest"] = {"backend": "codex"}
        elif kind == "legacy_v5_signature_label":
            payload["signature"] = {
                "algorithm": "ed25519-domain-v1",
                "key_id": "k",
                "value": "0",
            }
        elif kind == "legacy_no_tool":
            del payload["tool"]
        elif kind == "legacy_deleted_entry":
            payload["applied_files"][-1]["deleted"] = True
        elif kind == "legacy_partial_scope":
            payload["applied_files"] = payload["applied_files"][:1]
        elif kind == "legacy_extra_file":
            payload["applied_files"].append(
                {"path": "us/policies/other.yaml", "sha256": "1" * 64}
            )
        elif kind == "legacy_duplicate_key":
            target.parent.mkdir(parents=True, exist_ok=True)
            raw = json.dumps(payload)
            target.write_text(raw[:-1] + ', "tool": "axiom-encode other"}\n')
            return
        else:
            assert kind == "legacy"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload) + "\n")


HISTORICAL_ROOT_OWNER = ".axiom/encoding-manifests/statutes/26/25A.json"
JURISDICTION_OWNER = "us/.axiom/encoding-manifests/statutes/26/25A.json"
IMPORTER_JURISDICTION_OWNER = "us/.axiom/encoding-manifests/policies/importer.json"


def write_old_layout_owner(repo: Path, spec: str) -> None:
    """Write one v1 owner record at an old-layout position of the primary."""

    relative = ["statutes/26/25A.yaml", "statutes/26/25A.test.yaml"]
    payload = legacy_manual_manifest(repo, [PRIMARY, COMPANION])
    payload["tool"] = "axiom-encode deterministic/manual repair"
    payload["backend"] = "deterministic"
    for entry, path in zip(payload["applied_files"], relative, strict=True):
        entry["path"] = path
    target = repo / HISTORICAL_ROOT_OWNER
    if spec == "historical-root-stale":
        payload["applied_files"][0]["sha256"] = "2" * 64
    elif spec == "jurisdiction":
        target = repo / JURISDICTION_OWNER
    elif spec == "importer-jurisdiction":
        target = repo / IMPORTER_JURISDICTION_OWNER
        payload["applied_files"] = [
            {
                "path": "policies/importer.yaml",
                "sha256": hashlib.sha256((repo / IMPORTER).read_bytes()).hexdigest(),
            }
        ]
    elif spec == "historical-root-other-file":
        payload["applied_files"].append(
            {"path": "statutes/26/1.yaml", "sha256": "3" * 64}
        )
    elif spec == "historical-root-v5-label":
        payload["schema_version"] = cli.APPLIED_ENCODING_MANIFEST_SCHEMA
    else:
        assert spec == "historical-root"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload) + "\n")


def build_checkout(
    tmp_path,
    monkeypatch,
    *,
    primary_owner: str = "legacy",
    importer_owner: str = "absent",
    schema: str = PLAN_SCHEMA_V3,
    values: str = "      example_rate: 0.2\n",
    citation_block: str | None = None,
    extra_owner: bool = False,
    old_layout: tuple[str, ...] = (),
    second_primary: bool = False,
    rules: str = RULES,
    body: str = "test source\n",
):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.name", "Migration test")
    git(repo, "config", "user.email", "migration@example.com")
    corpus = tmp_path / "axiom-corpus"
    release = _bind_test_corpus_release(repo, corpus, body=body)
    fixtures = _GuardFixtures()
    fixtures.source_attestation = resolve_corpus_source_unit(
        "us/statute/26/1", release
    ).source_attestation
    fixtures.source_attestation["generation_input_sha256"] = (
        fixtures.source_attestation["resolved_text_sha256"]
    )
    fixtures.source_attestation["rulespec_root"] = "rulespec-us/us"
    source_sha256 = fixtures.source_attestation["source_sha256"]
    source = repo / PRIMARY
    source.parent.mkdir(parents=True)
    block = citation_block or (
        "    corpus_citation_path: us/statute/26/1\n"
        f"    source_sha256: {source_sha256}\n    values:\n" + values
    )
    source.write_text(
        "format: rulespec/v1\nmodule:\n  source_verification:\n" + block + rules
    )
    (repo / COMPANION).write_text("tests: []\n")
    importer = repo / IMPORTER
    importer.parent.mkdir(parents=True)
    importer.write_text(f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us/statute/26/1
    source_sha256: {source_sha256}
rules:
  - name: imported
    metadata:
      proof:
        atoms:
          - kind: import
            import:
              target: us:statutes/26/25A#example_rate
              hash: sha256:{hashlib.sha256(source.read_bytes()).hexdigest()}
""")
    if second_primary:
        # A second module with a retired field that the importer also pins.
        second = repo / SECOND_PRIMARY
        second.write_text(
            "format: rulespec/v1\nmodule:\n  source_verification:\n"
            "    corpus_citation_path: us/statute/26/1\n"
            f"    source_sha256: {source_sha256}\n    values:\n"
            "      example_rate: 0.2\n" + RULES
        )
        importer.write_text(
            importer.read_text()
            + f"""          - kind: import
            import:
              target: us:statutes/26/25B#example_rate
              hash: sha256:{hashlib.sha256(second.read_bytes()).hexdigest()}
"""
        )
    write_owner(repo, PRIMARY, [PRIMARY, COMPANION], primary_owner, fixtures)
    write_owner(repo, IMPORTER, [IMPORTER], importer_owner, fixtures)
    if extra_owner:
        # A second manifest, at a non-canonical path, that also claims the primary.
        duplicate = repo / owner_path("us/policies/duplicate.yaml")
        duplicate.parent.mkdir(parents=True, exist_ok=True)
        duplicate.write_text(
            json.dumps(legacy_manual_manifest(repo, [PRIMARY, COMPANION])) + "\n"
        )
    for spec in old_layout:
        write_old_layout_owner(repo, spec)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {"schema_version": schema, "base_commit": base, "modules": [PRIMARY]}
        )
    )
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: release)
    monkeypatch.setattr(cli, "verify_rulespec_validation_waiver_set", lambda *_: WAIVER)
    monkeypatch.setattr(
        cli, "_require_applied_encoding_manifest_signer", lambda: BROKER
    )
    monkeypatch.setattr(
        cli, "_applied_encoding_manifest_verifier", lambda: PRIVATE.public_key()
    )
    monkeypatch.setattr(
        cli, "_current_guard_encoder_execution_identity", lambda: ENCODER
    )
    monkeypatch.setattr(
        cli, "_read_only_guard_encoder_execution_identity", lambda *_: ENCODER
    )
    monkeypatch.setattr(
        cli, "_require_clean_axiom_encode_git_provenance", lambda: PROVENANCE
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    return SimpleNamespace(
        repo=repo,
        base=base,
        args=SimpleNamespace(
            policy_repo_path=repo, corpus_path=corpus, plan=plan, dry_run=False
        ),
    )


def changed(report):
    return sorted(
        [
            report["receipt_path"],
            *report["manifest_paths"],
            *report["deleted_owner_paths"],
            *(item["path"] for item in report["files"]),
        ]
    )


def migrate(checkout, capsys):
    cli.cmd_migrate_retired_source_metadata(checkout.args)
    return json.loads(capsys.readouterr().out)


def guard(checkout, paths, **kwargs):
    return cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=paths,
        base_ref=checkout.base,
        **kwargs,
    )


def refused(checkout, monkeypatch, match: str):
    """The command refuses before any write and never asks for the signer."""

    before = repository_bytes(checkout.repo)
    requests = []

    def signer():
        requests.append(True)
        return BROKER

    monkeypatch.setattr(cli, "_require_applied_encoding_manifest_signer", signer)
    for dry_run in (True, False):
        checkout.args.dry_run = dry_run
        with pytest.raises(SystemExit, match=match):
            cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert requests == []
    assert repository_bytes(checkout.repo) == before


@pytest.mark.parametrize(
    ("primary_owner", "importer_owner"),
    [
        ("legacy", "absent"),
        ("absent", "legacy"),
        ("legacy", "generator"),
        ("legacy_deterministic", "absent"),
        ("legacy_generated_backend", "absent"),
    ],
)
def test_legacy_and_absent_owners_migrate_and_bind_their_kind(
    tmp_path, monkeypatch, capsys, primary_owner, importer_owner
):
    checkout = build_checkout(
        tmp_path,
        monkeypatch,
        primary_owner=primary_owner,
        importer_owner=importer_owner,
    )
    base_owner_bytes = {
        relative: (
            (checkout.repo / owner_path(relative)).read_bytes()
            if (checkout.repo / owner_path(relative)).exists()
            else None
        )
        for relative in (PRIMARY, IMPORTER)
    }
    report = migrate(checkout, capsys)
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_bytes())
    assert receipt["schema_version"] == RECEIPT_SCHEMA_V3
    kinds = {
        PRIMARY: "legacy" if primary_owner.startswith("legacy") else primary_owner,
        IMPORTER: importer_owner,
    }
    for item in receipt["files"]:
        relative = item["path"]
        target = owner_path(relative)
        raw = base_owner_bytes[relative]
        manifest = json.loads((checkout.repo / target).read_bytes())
        if kinds[relative] == "absent":
            binding = {"path": target.as_posix(), "kind": "absent"}
            assert manifest["prior_manifest"] == binding
        else:
            binding = {
                "path": target.as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            if kinds[relative] == "legacy":
                binding["kind"] = "legacy"
            assert manifest["prior_manifest"] == {
                **binding,
                "manifest": json.loads(raw),
            }
        assert item["prior_manifest"] == binding
        # Lineage only: a legacy or absent prior owner never makes the
        # migrated module generator-owned; a generator owner keeps its class.
        expected_generated = kinds[relative] == "generator"
        assert cli._applied_manifest_counts_as_generated(manifest) is expected_generated
        assert (
            pin_cascade._payload_owner_class(manifest, depth=0)
            == pin_cascade.OWNER_GENERATED
        ) is expected_generated
    # The signed transaction replays, and its exact change set is admitted.
    inventory = cli.retired_source_metadata_change_set(
        checkout.repo, Path(report["receipt_path"])
    )
    assert inventory["changed_paths"] == changed(report)
    assert (
        cli._retired_source_metadata_change_set_issues(
            checkout.repo, changed(report), base_ref=checkout.base
        )
        == []
    )
    # The companion bytes did not change and stay covered by the new owner.
    assert (checkout.repo / COMPANION).read_text() == "tests: []\n"
    primary_manifest = json.loads((checkout.repo / owner_path(PRIMARY)).read_bytes())
    assert {entry["path"] for entry in primary_manifest["applied_files"]} == {
        PRIMARY,
        COMPANION,
    }


def test_guard_admits_only_the_landing_change_and_never_generator_ownership(
    tmp_path, monkeypatch, capsys
):
    """Admitted in the change that lands the receipt; refused as before after."""

    checkout = build_checkout(tmp_path, monkeypatch)
    base_issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
        base_ref=checkout.base,
    )
    # On the base the manual v1 owner is not an admitted manifest at all.
    assert base_issues == [
        f"{owner_path(PRIMARY).as_posix()} is not an encoder apply manifest",
        f"{IMPORTER} is missing a matching .axiom/encoding-manifests manifest",
        *(
            f"{owner_path(PRIMARY).as_posix()} could not be verified, so {path} "
            "has no verified manifest"
            for path in (COMPANION, PRIMARY)
        ),
    ]
    report = migrate(checkout, capsys)
    assert guard(checkout, changed(report)) == []
    # The census keeps these files apart: signed, but by no encoder-lane owner.
    census = cli._manifest_census(
        checkout.repo,
        roots=tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS)),
        local_corpus_release=cli.load_rulespec_local_corpus_release(
            checkout.repo, checkout.args.corpus_path
        ),
    )
    assert (census["total"], census["encoder"]) == (3, 0)
    assert census["unmanifested"] == census["unmanifested_with_other_owner"] == 3
    # Without the receipt in the change set nothing is admitted.
    partial = [path for path in changed(report) if path != report["receipt_path"]]
    assert guard(checkout, partial)
    # After landing, the receipt is settled history: the files are refused
    # again, as files that no generator owns.
    git(checkout.repo, "add", "-A")
    git(checkout.repo, "commit", "-m", "landed")
    landed = git(checkout.repo, "rev-parse", "HEAD")
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    # Repository CI on the landing change: --all against the protected
    # pre-migration base still sees the receipt as new and admits it.
    assert (
        cli.guard_generated_change_issues(
            checkout.repo,
            corpus_path=checkout.args.corpus_path,
            all_files=True,
            base_ref=checkout.base,
        )
        == []
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        all_files=True,
        base_ref=landed,
    )
    assert sorted(issue.split(" ", 1)[0] for issue in issues) == [
        IMPORTER,
        COMPANION,
        PRIMARY,
    ]
    assert all(
        "is covered only by non-generator apply manifest(s)" in issue
        for issue in issues
    )
    # A later edit of a migrated file needs a real generator owner.
    primary = checkout.repo / PRIMARY
    primary.write_text(primary.read_text().replace("'0.20'", "'0.21'"))
    later = cli.guard_generated_change_issues(
        checkout.repo,
        corpus_path=checkout.args.corpus_path,
        changed_files=[PRIMARY],
        base_ref=landed,
    )
    assert later


def test_the_admission_needs_a_non_generator_prior_kind_in_the_signed_manifest(
    tmp_path, monkeypatch, capsys
):
    """A gate record without a legacy or absent kind is never admitted."""

    checkout = build_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )
    manifests = report["manifest_paths"]
    kwargs = dict(
        protected=[PRIMARY, COMPANION, IMPORTER],
        surviving_manifest_paths=manifests,
        roots=tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS)),
        local_corpus_release=release,
        expected_encoder_identity=ENCODER,
        expected_waiver_set_sha256=WAIVER,
        expected_legacy_replacement_waiver_set_sha256=WAIVER,
        path_migration_receipt_proof_cache={},
    )
    assert len(cli._generated_provenance_gate_issues(checkout.repo, **kwargs)) == 3
    assert (
        cli._generated_provenance_gate_issues(
            checkout.repo,
            admitted_metadata_migration_manifests=frozenset(manifests),
            **kwargs,
        )
        == []
    )
    # Only the named manifests are admitted.
    assert (
        len(
            cli._generated_provenance_gate_issues(
                checkout.repo,
                admitted_metadata_migration_manifests=frozenset(
                    {owner_path(IMPORTER).as_posix()}
                ),
                **kwargs,
            )
        )
        == 2
    )


def test_a_legacy_claim_with_another_base_digest_does_not_authenticate_the_owner(
    tmp_path, monkeypatch, capsys
):
    """The head manifest must name the exact base bytes of the v1 owner."""

    checkout = build_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    target = checkout.repo / owner_path(PRIMARY)
    manifest = json.loads(target.read_bytes())
    manifest["prior_manifest"]["sha256"] = "0" * 64
    manifest.pop("signature")
    cli._sign_applied_encoding_manifest(manifest, BROKER)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = guard(checkout, changed(report))
    assert any("migration manifest differs from replay" in issue for issue in issues)


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
@pytest.mark.parametrize(
    ("primary_owner", "importer_owner"),
    [("legacy", "generator"), ("absent", "generator"), ("generator", "absent")],
)
def test_earlier_plan_schemas_still_require_a_generator_owner(
    tmp_path, monkeypatch, schema, primary_owner, importer_owner
):
    checkout = build_checkout(
        tmp_path,
        monkeypatch,
        schema=schema,
        primary_owner=primary_owner,
        importer_owner=importer_owner,
    )
    refused(checkout, monkeypatch, "Cannot preserve migration manifest ownership")


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("legacy_stale_hash", "does not bind the exact base bytes"),
        ("legacy_partial_scope", "exactly one generator owner|exact base bytes"),
        ("legacy_extra_file", "does not bind the exact base bytes"),
        ("legacy_deleted_entry", "exactly one generator owner|is malformed"),
        ("legacy_claims_lineage", "claims signed-lane lineage"),
        ("legacy_v5_signature_label", "does not have the v1 signature shape"),
        ("legacy_no_tool", "names no tool"),
        ("legacy_duplicate_key", "is not strict JSON"),
    ],
)
def test_a_legacy_owner_that_fails_verification_is_refused(
    tmp_path, monkeypatch, kind, message
):
    checkout = build_checkout(tmp_path, monkeypatch, primary_owner=kind)
    refused(checkout, monkeypatch, message)


def test_a_v1_owner_that_names_a_model_backend_is_never_generator_owned(
    tmp_path, monkeypatch, capsys
):
    """The known-bad case of #1909: a v1 ``codex`` label must buy nothing."""

    checkout = build_checkout(
        tmp_path, monkeypatch, primary_owner="legacy_generated_backend"
    )
    migrate(checkout, capsys)
    manifest = json.loads((checkout.repo / owner_path(PRIMARY)).read_bytes())
    assert manifest["prior_manifest"]["manifest"]["backend"] == "codex"
    assert manifest["prior_manifest"]["kind"] == "legacy"
    assert cli._applied_manifest_counts_as_generated(manifest) is False
    assert (
        pin_cascade._payload_owner_class(manifest, depth=0)
        == pin_cascade.OWNER_NOT_GENERATED
    )
    # The same payload without the bound kind would count as generated:
    # the kind is what the receipt replay and the signature protect.
    del manifest["prior_manifest"]["kind"]
    assert cli._applied_manifest_counts_as_generated(manifest) is True


@pytest.mark.parametrize(
    ("primary_owner", "old_layout", "deleted", "kind"),
    [
        ("absent", ("historical-root",), [HISTORICAL_ROOT_OWNER], "old-layout"),
        ("absent", ("jurisdiction",), [JURISDICTION_OWNER], "old-layout"),
        ("legacy", ("historical-root-stale",), [HISTORICAL_ROOT_OWNER], "legacy"),
        (
            "legacy",
            ("historical-root", "jurisdiction", "importer-jurisdiction"),
            [
                HISTORICAL_ROOT_OWNER,
                IMPORTER_JURISDICTION_OWNER,
                JURISDICTION_OWNER,
            ],
            "legacy",
        ),
    ],
)
def test_old_layout_owner_records_are_bound_and_deleted_in_the_same_change(
    tmp_path, monkeypatch, capsys, primary_owner, old_layout, deleted, kind
):
    checkout = build_checkout(
        tmp_path, monkeypatch, primary_owner=primary_owner, old_layout=old_layout
    )
    base_bytes = {path: (checkout.repo / path).read_bytes() for path in deleted}
    report = migrate(checkout, capsys)
    assert report["deleted_owner_paths"] == sorted(deleted)
    for path in deleted:
        assert not (checkout.repo / path).exists()
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_bytes())
    bound = {
        record["path"]: record["sha256"]
        for item in receipt["files"]
        for record in item["prior_manifest"].get("superseded", [])
    }
    assert bound == {
        path: hashlib.sha256(raw).hexdigest() for path, raw in base_bytes.items()
    }
    primary_binding = next(
        item["prior_manifest"] for item in receipt["files"] if item["path"] == PRIMARY
    )
    assert primary_binding["kind"] == kind
    assert ("sha256" in primary_binding) is (primary_owner == "legacy")
    manifest = json.loads((checkout.repo / owner_path(PRIMARY)).read_bytes())
    assert cli._applied_manifest_counts_as_generated(manifest) is False
    assert guard(checkout, changed(report)) == []
    # A transaction that keeps a superseded record is not the receipt's.
    restored = checkout.repo / deleted[0]
    restored.parent.mkdir(parents=True, exist_ok=True)
    restored.write_bytes(base_bytes[deleted[0]])
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = cli._retired_source_metadata_change_set_issues(
        checkout.repo,
        [path for path in changed(report) if path != deleted[0]],
        base_ref=checkout.base,
    )
    assert any("did not delete the superseded" in issue for issue in issues)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("historical-root-other-file", "also names files outside this module"),
        ("historical-root-v5-label", "is not schema v1"),
    ],
)
def test_an_old_layout_owner_that_cannot_be_superseded_is_refused(
    tmp_path, monkeypatch, spec, message
):
    checkout = build_checkout(tmp_path, monkeypatch, old_layout=(spec,))
    refused(checkout, monkeypatch, message)


def test_a_generator_owner_beside_an_old_layout_record_is_not_this_route(
    tmp_path, monkeypatch
):
    checkout = build_checkout(
        tmp_path,
        monkeypatch,
        primary_owner="generator",
        importer_owner="generator",
        old_layout=("historical-root",),
    )
    refused(checkout, monkeypatch, "verified v5 owner and an old-layout owner")


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
def test_earlier_plan_schemas_never_delete_an_old_layout_owner(
    tmp_path, monkeypatch, capsys, schema
):
    checkout = build_checkout(
        tmp_path,
        monkeypatch,
        schema=schema,
        primary_owner="generator",
        importer_owner="generator",
        old_layout=("historical-root",),
        values="      rate: 0.2\n",
    )
    report = migrate(checkout, capsys)
    assert report["deleted_owner_paths"] == []
    assert (checkout.repo / HISTORICAL_ROOT_OWNER).exists()


def test_two_manifests_that_claim_one_file_are_refused(tmp_path, monkeypatch):
    checkout = build_checkout(tmp_path, monkeypatch, extra_owner=True)
    refused(checkout, monkeypatch, "must have exactly one generator owner")


def test_a_claim_from_a_non_canonical_manifest_is_not_an_absent_owner(
    tmp_path, monkeypatch
):
    checkout = build_checkout(
        tmp_path, monkeypatch, primary_owner="absent", extra_owner=True
    )
    refused(checkout, monkeypatch, "must have exactly one generator owner")


def rebase_plan(checkout, modules):
    git(checkout.repo, "add", "-A")
    git(checkout.repo, "commit", "-m", "landed")
    checkout.base = git(checkout.repo, "rev-parse", "HEAD")
    checkout.args.plan.write_text(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA_V3,
                "base_commit": checkout.base,
                "modules": modules,
            }
        )
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()


def test_a_second_plan_continues_the_non_generator_lineage_of_an_importer(
    tmp_path, monkeypatch, capsys
):
    """An importer of two plans: its second owner is kind ``migrated``."""

    checkout = build_checkout(tmp_path, monkeypatch, second_primary=True)
    first = migrate(checkout, capsys)
    assert {item["path"] for item in first["files"]} == {PRIMARY, IMPORTER}
    first_owner = (checkout.repo / owner_path(IMPORTER)).read_bytes()
    rebase_plan(checkout, [SECOND_PRIMARY])
    second = migrate(checkout, capsys)
    assert {item["path"] for item in second["files"]} == {SECOND_PRIMARY, IMPORTER}
    binding = next(
        item["prior_manifest"] for item in second["files"] if item["path"] == IMPORTER
    )
    assert binding == {
        "path": owner_path(IMPORTER).as_posix(),
        "sha256": hashlib.sha256(first_owner).hexdigest(),
        "kind": "migrated",
    }
    manifest = json.loads((checkout.repo / owner_path(IMPORTER)).read_bytes())
    assert manifest["prior_manifest"]["manifest"] == json.loads(first_owner)
    assert cli._applied_manifest_counts_as_generated(manifest) is False
    assert (
        pin_cascade._payload_owner_class(manifest, depth=0)
        == pin_cascade.OWNER_NOT_GENERATED
    )
    assert guard(checkout, changed(second)) == []


def test_a_second_plan_keeps_a_generator_lineage_of_an_importer(
    tmp_path, monkeypatch, capsys
):
    """The same chain for a generator-owned importer: still generator-owned."""

    checkout = build_checkout(
        tmp_path,
        monkeypatch,
        primary_owner="generator",
        importer_owner="generator",
        second_primary=True,
    )
    migrate(checkout, capsys)
    first_owner = (checkout.repo / owner_path(IMPORTER)).read_bytes()
    rebase_plan(checkout, [SECOND_PRIMARY])
    second = migrate(checkout, capsys)
    bindings = {item["path"]: item["prior_manifest"] for item in second["files"]}
    assert bindings[IMPORTER] == {
        "path": owner_path(IMPORTER).as_posix(),
        "sha256": hashlib.sha256(first_owner).hexdigest(),
    }
    assert bindings[SECOND_PRIMARY] == {
        "path": owner_path(SECOND_PRIMARY).as_posix(),
        "kind": "absent",
    }
    manifest = json.loads((checkout.repo / owner_path(IMPORTER)).read_bytes())
    assert cli._applied_manifest_counts_as_generated(manifest) is True
    assert guard(checkout, changed(second)) == []


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
def test_earlier_plan_schemas_refuse_a_migrated_non_generator_owner(
    tmp_path, monkeypatch, capsys, schema
):
    checkout = build_checkout(tmp_path, monkeypatch, second_primary=True)
    migrate(checkout, capsys)
    rebase_plan(checkout, [SECOND_PRIMARY])
    plan = json.loads(checkout.args.plan.read_text())
    plan["schema_version"] = schema
    checkout.args.plan.write_text(json.dumps(plan))
    refused(checkout, monkeypatch, "Cannot preserve migration manifest ownership")


def test_an_owner_whose_bytes_no_longer_match_the_module_is_refused(
    tmp_path, monkeypatch, capsys
):
    """A hand edit after a migration: the v5 owner fails, and it is not v1."""

    checkout = build_checkout(tmp_path, monkeypatch, second_primary=True)
    migrate(checkout, capsys)
    importer = checkout.repo / IMPORTER
    importer.write_text(importer.read_text() + "# edited by hand\n")
    rebase_plan(checkout, [SECOND_PRIMARY])
    refused(checkout, monkeypatch, "Cannot preserve migration manifest ownership")


def test_a_removed_number_without_an_equal_parameter_is_refused(tmp_path, monkeypatch):
    checkout = build_checkout(
        tmp_path, monkeypatch, values="      example_rate: 0.25\n"
    )
    refused(checkout, monkeypatch, "differs from the latest version")


# The validator's finding for a number when it can read no module source text.
NUMERIC_FINDING = (
    "Numeric source required: RuleSpec defines policy numeric literals "
    "but does not provide `source_verification.corpus_citation_path` text. "
    "`module.summary` is not accepted as source text for numeric grounding."
)


def plural_checkout(tmp_path, monkeypatch, first: str, rate: str = "0", **options):
    """A module with a plural list whose rules cite the first listed path."""

    return build_checkout(
        tmp_path,
        monkeypatch,
        citation_block=(
            f"    corpus_citation_paths:\n      - {first}\n      - us/statute/26/2\n"
        ),
        # The default rate needs no grounding: the corpus text of the fixture
        # states no number, and the signed path refuses a migration that
        # changes the module's validator findings.
        rules=RULES.replace("formula: '0.20'", f"formula: '{rate}'")
        + "    metadata:\n      proof:\n        atoms:\n          - source:\n"
        f"              corpus_citation_path: {first}\n",
        **options,
    )


def test_a_plural_module_with_a_grounded_nonzero_number_is_refused_today(
    tmp_path, monkeypatch
):
    """Known refusal, on purpose: the strict rule for a finding that goes.

    The rate 0.20 is stated in the text of the first listed unit. On the base
    bytes the validator reads no module source text from a plural list, so it
    reports the number as ungrounded. With the primary it reads the text and
    the finding goes. The command cannot tell "the text now answers the
    question" from "the check no longer asks it", so a finding that goes
    without an explanation of the retired layout refuses the plan. Accepting
    this case is an owner decision; until then the refusal is the contract.
    """

    checkout = plural_checkout(
        tmp_path,
        monkeypatch,
        "us/statute/26/1",
        rate="0.20",
        body="The rate of the credit is 0.20 of the base amount.\n",
    )
    before = repository_bytes(checkout.repo)
    checkout.args.dry_run = False
    with pytest.raises(SystemExit) as refusal:
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert str(refusal.value) == (
        "Cannot bind migrated citations to the corpus release: "
        f"{PRIMARY}: the migration changes the module's validator findings: "
        "0 gained, 1 gone that the retired layout does not explain "
        "(checks: untyped; first: " + NUMERIC_FINDING + "); the module needs a "
        "reviewed decision (a repair, or a waiver)"
    )
    assert repository_bytes(checkout.repo) == before
    # The same module with the number absent from the text is refused too, by
    # the earlier numeric check: no plural module with a non-zero number
    # passes the signed path today.


PLURAL_LAYOUT_FINDING = RETIRED_LAYOUT_FINDINGS[0]
OWN_UNIT_RULES = """rules:
  - name: example_rate
    kind: parameter
    dtype: Rate
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            source:
              corpus_citation_path: us/statute/26/1
              table:
                header: Rate of the credit
    versions:
      - effective_from: '2025-01-01'
        formula: '0.20'
  - name: example_floor
    kind: parameter
    dtype: Money
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            source:
              corpus_citation_path: us/statute/26/1
    versions:
      - effective_from: '2025-01-01'
        formula: '35'
"""


def own_unit_checkout(tmp_path, monkeypatch, rules: str = OWN_UNIT_RULES):
    return build_checkout(
        tmp_path,
        monkeypatch,
        citation_block=(
            "    corpus_citation_paths:\n      - us/statute/26/1\n"
            "      - us/statute/26/2\n"
        ),
        rules=rules,
        body="The rate of the credit is 0.20 of the base amount, at least $35.\n",
    )


def test_a_plural_module_whose_own_unit_states_the_number_migrates(
    tmp_path, monkeypatch, capsys
):
    """Owner decision of 2026-12-17: the number is checked against the unit
    that its own rule cites.

    The atom of the rate has a table cell, so on the base bytes (no module
    source text for a plural list) the validator reports 0.20. After the
    migration the primary states it and the finding goes. The unit that the
    atom at the number's own path cites is a listed unit and states 0.20, so
    the command accepts that and prints it.
    """

    checkout = own_unit_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    (module_changes,) = [
        entry
        for entry in report["validator_finding_changes"]
        if entry["path"] == PRIMARY
    ]
    gone = [
        (finding["message"], finding["reason"])
        for finding in module_changes["removed_findings"]
    ]
    assert (
        "Ungrounded generated numeric literal: 0.20 (0.2) does not appear "
        "as a substantive numeric value in the source text.",
        "own-unit-grounding",
    ) in gone
    assert (PLURAL_LAYOUT_FINDING, "retired-layout") in gone
    assert {reason for _, reason in gone} == {"own-unit-grounding", "retired-layout"}
    assert guard(checkout, changed(report)) == []


def test_the_ci_stage_reads_listed_units_only_for_a_module_that_the_migration_wrote(
    tmp_path, monkeypatch, capsys
):
    """``validate``, the encoder CI gate and the waiver audit share this stage.

    The rule has one entry: ``plural_history_unit_paths``. For the module
    before the migration, and for the importer, it gives no unit, and the
    stage's findings are the ones of a validator with the rule taken out.
    """

    from axiom_encode.harness import validator_pipeline

    checkout = own_unit_checkout(tmp_path, monkeypatch)
    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )

    def stage(relative: str):
        return cli.static_ci_findings(
            checkout.repo / relative,
            policy_repo_path=checkout.repo / "us",
            local_corpus_release=release,
        )

    real = validator_pipeline.plural_history_unit_paths
    answers = []

    def spy(payload):
        answers.append(real(payload))
        return answers[-1]

    monkeypatch.setattr(validator_pipeline, "plural_history_unit_paths", spy)
    with_rule = {path: stage(path) for path in (PRIMARY, IMPORTER)}
    assert answers and set(answers) == {frozenset()}
    monkeypatch.setattr(
        validator_pipeline, "plural_history_unit_paths", lambda _: frozenset()
    )
    assert {path: stage(path) for path in (PRIMARY, IMPORTER)} == with_rule
    # The module that the migration writes is the one that the rule reads.
    monkeypatch.setattr(validator_pipeline, "plural_history_unit_paths", spy)
    migrate(checkout, capsys)
    answers.clear()
    stage(PRIMARY)
    assert set(answers) == {frozenset({"us/statute/26/1", "us/statute/26/2"})}
    answers.clear()
    stage(IMPORTER)
    # (The importer has no number, so the check does not ask at all.)
    assert set(answers) <= {frozenset()}
    # No other code of the validator asks for the listed units.
    source = Path(validator_pipeline.__file__).read_text()
    assert source.count("plural_history_unit_paths(") == 3
    assert source.count("listed_unit_paths=listed_unit_paths") == 2
    for module in ("evals.py", "../cli.py", "../validation_waivers.py"):
        other = Path(validator_pipeline.__file__).parent / module
        assert "plural_history_unit_paths" not in other.read_text()


def test_the_same_module_is_refused_when_no_atom_is_at_the_path_of_the_number(
    tmp_path, monkeypatch
):
    """The atom names another path of the rule: it is not the number's atom."""

    rules = OWN_UNIT_RULES.replace(
        "          - path: versions[0].formula\n            source:\n"
        "              corpus_citation_path: us/statute/26/1\n"
        "              table:",
        "          - path: versions[0].effective_from\n            source:\n"
        "              corpus_citation_path: us/statute/26/1\n"
        "              table:",
    )
    assert rules != OWN_UNIT_RULES
    checkout = own_unit_checkout(tmp_path, monkeypatch, rules)
    before = repository_bytes(checkout.repo)
    checkout.args.dry_run = False
    with pytest.raises(SystemExit) as refusal:
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert (
        "0 gained, 1 gone that the retired layout does not explain "
        "(checks: untyped; first: Ungrounded generated numeric literal: 0.20 (0.2)"
        in str(refusal.value)
    )
    assert repository_bytes(checkout.repo) == before


def test_a_plural_module_with_an_ungrounded_nonzero_number_is_refused(
    tmp_path, monkeypatch
):
    checkout = plural_checkout(tmp_path, monkeypatch, "us/statute/26/1", rate="0.20")
    before = repository_bytes(checkout.repo)
    checkout.args.dry_run = False
    with pytest.raises(SystemExit) as refusal:
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert str(refusal.value) == (
        "Cannot bind migrated citations to the corpus release: "
        f"{PRIMARY}: the migration changes the module's validator findings: "
        "1 gained, 1 gone that the retired layout does not explain "
        "(checks: untyped; first: Ungrounded generated numeric literal: 0.20 "
        "(0.2) does not appear as a substantive numeric value in the source "
        "text.); the module needs a reviewed decision (a repair, or a waiver)"
    )
    assert repository_bytes(checkout.repo) == before


@pytest.mark.parametrize("first", ["us/statute/26/999999", "us/statute/26/1/a"])
def test_a_first_plural_path_without_an_exact_corpus_row_is_refused(
    tmp_path, monkeypatch, first
):
    """No row at all, and a path that only the parent row ``26/1`` contains."""

    checkout = plural_checkout(tmp_path, monkeypatch, first)
    before = repository_bytes(checkout.repo)
    # The dry run needs no corpus; the signed install must bind the primary.
    checkout.args.dry_run = False
    with pytest.raises(SystemExit, match="Cannot bind migrated citations"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)
    assert repository_bytes(checkout.repo) == before


@pytest.mark.parametrize("primary_owner", ["legacy", "absent"])
def test_a_signed_plural_migration_binds_the_primary_to_its_exact_corpus_row(
    tmp_path, monkeypatch, capsys, primary_owner
):
    """The whole signed path of a plural list on a module no generator owns."""

    checkout = plural_checkout(
        tmp_path, monkeypatch, "us/statute/26/1", primary_owner=primary_owner
    )
    release = cli.load_rulespec_local_corpus_release(
        checkout.repo, checkout.args.corpus_path
    )
    report = migrate(checkout, capsys)
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_bytes())
    row = cli.resolve_local_corpus_source("us/statute/26/1", release)
    assert receipt["corpus_binding"] == {
        "release_name": release.name,
        "release_content_sha256": release.content_sha256,
        "release_selector_sha256": release.selector_sha256,
        "primaries": [
            {
                "path": PRIMARY,
                "corpus_citation_path": "us/statute/26/1",
                "resolved_corpus_citation_path": "us/statute/26/1",
                "record_id": row.row.record_id,
                "source_sha256": row.stored_body_sha256,
            }
        ],
    }
    (primary,) = receipt["primaries"]
    assert primary["rule_cited_paths"] == ["us/statute/26/1"]
    assert guard(checkout, changed(report)) == []
    # A receipt with another row for the primary is not the replayed one.
    receipt_path = checkout.repo / report["receipt_path"]
    receipt["corpus_binding"]["primaries"][0]["record_id"] = "another-row"
    receipt_path.write_bytes(
        cli.retired_source_metadata_canonical_bytes(receipt) + b"\n"
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    assert guard(checkout, changed(report))


def test_a_path_outside_the_plan_cannot_join_the_transaction(
    tmp_path, monkeypatch, capsys
):
    checkout = build_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    stray = checkout.repo / "us/policies/stray.yaml"
    stray.write_text("format: rulespec/v1\nrules: []\n")
    issues = cli._retired_source_metadata_change_set_issues(
        checkout.repo,
        [*changed(report), "us/policies/stray.yaml"],
        base_ref=checkout.base,
    )
    assert any("exact change set" in issue for issue in issues)


def test_a_change_outside_source_verification_breaks_the_replay(
    tmp_path, monkeypatch, capsys
):
    """One changed rule in a legacy-owned module: the transaction is refused."""

    checkout = build_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    primary = checkout.repo / PRIMARY
    primary.write_text(primary.read_text().replace("'0.20'", "'0.21'"))
    issues = cli._retired_source_metadata_change_set_issues(
        checkout.repo, changed(report), base_ref=checkout.base
    )
    assert any("live postimage differs from replay" in issue for issue in issues)


@pytest.mark.parametrize(
    "tamper", ["absent_to_legacy", "legacy_to_absent", "drop_kind"]
)
def test_a_receipt_whose_owner_kind_differs_from_the_base_is_refused(
    tmp_path, monkeypatch, capsys, tamper
):
    checkout = build_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    receipt_path = checkout.repo / report["receipt_path"]
    receipt = json.loads(receipt_path.read_bytes())
    for item in receipt["files"]:
        binding = item["prior_manifest"]
        if tamper == "absent_to_legacy" and binding.get("kind") == "absent":
            binding["kind"] = "legacy"
            binding["sha256"] = "0" * 64
        elif tamper == "legacy_to_absent" and binding.get("kind") == "legacy":
            item["prior_manifest"] = {"path": binding["path"], "kind": "absent"}
        elif tamper == "drop_kind" and binding.get("kind") == "legacy":
            del binding["kind"]
    receipt_path.write_bytes(
        cli.retired_source_metadata_canonical_bytes(receipt) + b"\n"
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = cli._retired_source_metadata_change_set_issues(
        checkout.repo, changed(report), base_ref=checkout.base
    )
    assert issues and all("change set is invalid" in issue for issue in issues)


def test_a_manifest_that_claims_a_generator_prior_for_a_legacy_base_is_refused(
    tmp_path, monkeypatch, capsys
):
    """Dropping ``kind`` from the signed manifest cannot buy generator status."""

    checkout = build_checkout(tmp_path, monkeypatch)
    report = migrate(checkout, capsys)
    target = checkout.repo / owner_path(PRIMARY)
    manifest = json.loads(target.read_bytes())
    del manifest["prior_manifest"]["kind"]
    manifest.pop("signature")
    cli._sign_applied_encoding_manifest(manifest, BROKER)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = cli._retired_source_metadata_change_set_issues(
        checkout.repo, changed(report), base_ref=checkout.base
    )
    assert any("migration manifest differs from replay" in issue for issue in issues)
    assert cli._applied_manifest_counts_as_generated(manifest) is False


def test_an_owner_state_that_changes_between_plan_and_install_is_refused(
    tmp_path, monkeypatch, capsys
):
    """The importer gains an owner after the dry run: the base moved, refuse."""

    checkout = build_checkout(tmp_path, monkeypatch)
    checkout.args.dry_run = True
    migrate(checkout, capsys)
    target = checkout.repo / owner_path(IMPORTER)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(legacy_manual_manifest(checkout.repo, [IMPORTER])) + "\n"
    )
    git(checkout.repo, "add", ".")
    git(checkout.repo, "commit", "-m", "importer gains an owner")
    checkout.args.dry_run = False
    with pytest.raises(SystemExit, match="base_commit does not match RuleSpec HEAD"):
        cli.cmd_migrate_retired_source_metadata(checkout.args)


# ---- the v1 owner shape check keeps its check id up to the guard output ----

LEGACY_SHAPE_CHECK = "guard:owner/legacy-v1-shape"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b'{"schema_version": 1, "schema_version": 2}', "is not strict JSON"),
        (b"\xff", "is not strict JSON"),
        (b"[]", "is not a JSON object"),
        (b"{}", "is not schema v1"),
    ],
)
def test_every_v1_owner_shape_issue_is_typed_with_its_check(raw, message):
    """No shape message is a bare string, the two early returns included."""

    payload, issues = legacy_owner_manifest_issues(raw, expected_files=None)
    assert payload is None and message in issues[0]
    assert [type(issue) for issue in issues] == [ValidationIssue] * len(issues)
    assert {issue.check for issue in issues} == {LEGACY_SHAPE_CHECK}
    assert issues[0].definition() is LEGACY_V1_OWNER_SHAPE_CHECK


def test_a_refusal_carries_only_the_typed_issues_of_its_check():
    typed = ValidationIssue("shape", check=LEGACY_V1_OWNER_SHAPE_CHECK)
    error = RetiredSourceMetadataError("refused: shape", issues=["plain", typed])
    assert str(error) == "refused: shape" and error.issues == (typed,)
    assert RetiredSourceMetadataError("refused").issues == ()
    message = "owner.json retired source metadata replay failed: refused: shape"
    issue = cli._retired_source_metadata_refusal_issue(message, error)
    assert type(issue) is ValidationIssue and issue == message
    assert issue.check == LEGACY_SHAPE_CHECK
    # A refusal that wraps a typed one keeps the check; a plain one has none.
    try:
        raise RuntimeError("outer") from error
    except RuntimeError as outer:
        assert (
            cli._retired_source_metadata_refusal_issue("outer", outer).check
            == LEGACY_SHAPE_CHECK
        )
    # A refusal with no typed cause is an issue of the receipt check itself.
    for cause in (ValueError("x"), RetiredSourceMetadataError("refused")):
        plain = cli._retired_source_metadata_refusal_issue("m", cause)
        assert type(plain) is ValidationIssue and plain == "m"
        assert plain.check == "guard:migration/retired-source-metadata-receipt"
        assert plain.definition() is RETIRED_SOURCE_METADATA_RECEIPT_CHECK


@pytest.mark.parametrize(
    ("build", "message"),
    [
        ({"primary_owner": "legacy_no_tool"}, "names no tool"),
        ({"old_layout": ("historical-root-v5-label",)}, "is not schema v1"),
    ],
    ids=["legacy-owner", "old-layout-owner"],
)
def test_the_guard_output_names_the_v1_owner_shape_check(
    tmp_path, monkeypatch, capsys, build, message
):
    """A landed migration over a v1 owner of the wrong shape, at the guard.

    The command refuses such an owner, so the shape check is switched off for
    the install only. The guard then replays the receipt against the base
    owner and must report the refusal as a typed issue of the declared check.
    """

    checkout = build_checkout(tmp_path, monkeypatch, **build)
    with monkeypatch.context() as patch:
        patch.setattr(
            cli,
            "retired_source_metadata_legacy_owner_issues",
            lambda raw, *, expected_files: (json.loads(raw), []),
        )
        report = migrate(checkout, capsys)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = guard(checkout, changed(report))
    typed = [issue for issue in issues if getattr(issue, "check", None)]
    shaped = [issue for issue in typed if issue.check == LEGACY_SHAPE_CHECK]
    assert shaped, issues
    assert all(type(issue) is ValidationIssue for issue in shaped)
    assert all(message in issue for issue in shaped)
    assert any("retired source metadata" in issue for issue in shaped)
    # The manifest replay of the guard reports the same refusal, typed too.
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    manifest_label = owner_path(PRIMARY).as_posix()
    replayed = cli._retired_source_metadata_manifest_issues(
        json.loads((checkout.repo / manifest_label).read_bytes()),
        repo_path=checkout.repo,
        manifest_label=manifest_label,
    )
    assert [type(issue) for issue in replayed] == [ValidationIssue]
    assert replayed[0].check == LEGACY_SHAPE_CHECK
    assert "replay failed" in replayed[0] and message in replayed[0]
    # The guard's own document keeps the check id of each of them.
    records = cli.typed_issue_document([("guard-generated", shaped)])
    assert LEGACY_SHAPE_CHECK in json.dumps(records)
