"""Two reader repairs of the reviewed replacement lane (the writer stays off).

1. The review binding of a replacement manifest must agree with the receipt of
   the same manifest, value for value (``receipt_problems``).
2. The guard's reader of base owners knows the owner that a pin refresh wrote,
   while the refresh's own proof holds at the base. A pin refresh changes no
   rule, so it changes nothing about who may change the module next.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import axiom_encode.cli as cli
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_pin_cascade as pc
from axiom_encode import reviewed_replacement_receipt as receipt
from axiom_encode import reviewed_replacement_review as review
from axiom_encode.retired_source_metadata import PLAN_SCHEMA, PLAN_SCHEMA_V2
from tests import test_reviewed_replacement_receipt as receipts
from tests.test_retired_source_metadata_cli import BROKER, PRIVATE, PROVENANCE, git
from tests.test_retired_source_metadata_legacy_owner import (
    IMPORTER,
    IMPORTER_JURISDICTION_OWNER,
    PRIMARY,
    SECOND_PRIMARY,
    WAIVER,
    build_checkout,
    changed,
    guard,
    migrate,
    owner_path,
    rebase_plan,
    refused,
)
from tests.test_retired_source_metadata_migrated_owner import generator_manifest, land

ROOTS = tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS))


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# --- 1. The review binding against the receipt of its manifest ----------------


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    """A signed replacement manifest whose review fits its receipt."""

    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    case = receipts.Replacement(tmp_path, "verified-v5")
    binding = case.binding(declared_changes_sha256="4" * 64)
    return SimpleNamespace(case=case, payload=case.payload(binding))


def schema_issues(payload) -> list[str]:
    return cli._applied_manifest_exact_schema_issues(
        payload, manifest_label="m.json", admit_v6=True
    )


def with_review(payload, change) -> dict:
    """The manifest with a changed review binding, signed again."""

    payload = json.loads(json.dumps(payload))
    change(payload[cli.REPLACEMENT_REVIEW_FIELD])
    cli._sign_applied_encoding_manifest(payload, receipts.TEST_APPLY_SIGNING_BROKER)
    return payload


def test_a_review_that_fits_its_receipt_passes(manifest):
    assert schema_issues(manifest.payload) == []


OTHER = "f" * 64
COMPARED = {
    "module path": lambda b: b.update(rulespec_path="us-az/policies/des/other.yaml"),
    "base commit": lambda b: b.update(base_commit="f" * 40),
    "old module digest": lambda b: b["old"].update(rulespec_sha256=OTHER),
    "old companion digest": lambda b: b["old"].update(companion_sha256=OTHER),
    "new module digest": lambda b: b["new"].update(rulespec_sha256=OTHER),
    "new companion digest": lambda b: b["new"].update(companion_sha256=OTHER),
    "behaviour-change record": lambda b: b.update(behavior_change_record_sha256=OTHER),
    "generator": lambda b: b.update(generator_sha256=OTHER),
}


@pytest.mark.parametrize("field", COMPARED)
def test_each_compared_field_refuses_when_only_it_differs(manifest, field):
    payload = with_review(manifest.payload, COMPARED[field])
    issues = schema_issues(payload)
    assert [str(issue) for issue in issues] == [
        f"m.json replacement_review {field} differs from the receipt of its manifest"
    ]
    assert issues[0].check == receipt.CHECK_RECEIPT_SHAPE.id


NULLED = {
    "module path": lambda b: b.update(rulespec_path=None),
    "base commit": lambda b: b.update(base_commit=None),
    "old module digest": lambda b: b["old"].update(rulespec_sha256=None),
    "old companion digest": lambda b: b["old"].update(companion_sha256=None),
    "new module digest": lambda b: b["new"].update(rulespec_sha256=None),
    "new companion digest": lambda b: b["new"].update(companion_sha256=None),
    "behaviour-change record": lambda b: b.update(behavior_change_record_sha256=None),
    "generator": lambda b: b.update(generator_sha256=None),
}


@pytest.mark.parametrize("field", NULLED)
def test_a_null_never_stands_for_a_stated_value(manifest, field):
    issues = schema_issues(with_review(manifest.payload, NULLED[field]))
    assert [str(issue) for issue in issues] == [
        f"m.json replacement_review {field} differs from the receipt of its manifest"
    ]


@pytest.mark.parametrize(
    "key", ["replacement_check_sha256", "context_sha256", "generalist_review_sha256"]
)
@pytest.mark.parametrize("value", [None, "", "f" * 63, "F" * 64, 0])
def test_a_digest_that_no_receipt_field_confirms_is_a_digest(manifest, key, value):
    issues = schema_issues(
        with_review(manifest.payload, lambda b: b.update({key: value}))
    )
    assert [str(issue) for issue in issues] == [
        f"m.json replacement_review {key} is not a digest"
    ]


def test_another_context_schema_refuses(manifest):
    payload = with_review(
        manifest.payload, lambda b: b.update(context_schema="other/v1")
    )
    assert any("context schema is not" in issue for issue in schema_issues(payload))


@pytest.mark.parametrize("field", sorted(review.BINDING_FIELDS))
def test_a_missing_field_refuses(manifest, field):
    payload = with_review(manifest.payload, lambda b: b.pop(field))
    assert any("is not an exact" in issue for issue in schema_issues(payload))


@pytest.mark.parametrize("side", ["old", "new"])
@pytest.mark.parametrize(
    "change", [lambda pair: pair.pop("companion_sha256"), lambda pair: pair.update(x=1)]
)
def test_a_pair_with_other_fields_refuses(manifest, side, change):
    payload = with_review(manifest.payload, lambda b: change(b[side]))
    assert any(f"{side} pair is malformed" in issue for issue in schema_issues(payload))


def test_the_receipt_of_another_manifest_refuses(manifest):
    """A true review and a true receipt, of two replacements."""

    payload = json.loads(json.dumps(manifest.payload))
    other = payload[receipt.BINDING_FIELD]
    other["rulespec_path"] = "us-az/policies/des/faa5/benefit.yaml"
    other["predecessor"]["primary_sha256"] = "5" * 64
    other["candidate"]["primary_sha256"] = "6" * 64
    cli._sign_applied_encoding_manifest(payload, receipts.TEST_APPLY_SIGNING_BROKER)
    refused_fields = {
        str(issue).split("replacement_review ")[1].split(" differs")[0]
        for issue in schema_issues(payload)
    }
    assert refused_fields == {"module path", "old module digest", "new module digest"}


@pytest.mark.parametrize(
    "drop",
    [
        lambda r: r.pop("rulespec_path"),
        lambda r: r.pop("generator"),
        lambda r: r["predecessor"].pop("companion_sha256"),
        lambda r: r["replacement_check"].pop("declared_changes_sha256"),
        lambda r: r.update(predecessor=None),
    ],
)
def test_a_receipt_that_does_not_state_a_value_equals_nothing(manifest, drop):
    """Also when the binding holds null there: the reader of base owners does
    not check the receipt's own shape."""

    payload = json.loads(json.dumps(manifest.payload))
    drop(payload[receipt.BINDING_FIELD])
    binding = payload[cli.REPLACEMENT_REVIEW_FIELD]
    binding["old"]["companion_sha256"] = None
    binding["behavior_change_record_sha256"] = None
    assert review.receipt_problems(binding, payload[receipt.BINDING_FIELD])
    for foreign in (None, [], "x"):
        assert review.receipt_problems(binding, foreign)


def test_no_companion_and_no_record_are_null_on_both_sides(manifest):
    payload = json.loads(json.dumps(manifest.payload))
    payload[receipt.BINDING_FIELD]["predecessor"]["companion_sha256"] = None
    payload[receipt.BINDING_FIELD]["replacement_check"]["declared_changes_sha256"] = (
        None
    )
    payload = with_review(
        payload,
        lambda b: (
            b["old"].update(companion_sha256=None),
            b.update(behavior_change_record_sha256=None),
        ),
    )
    assert schema_issues(payload) == []


def test_the_loader_refuses_a_review_of_other_bytes(manifest, monkeypatch):
    """Through the verified loader, on a signed manifest in a checkout."""

    case = manifest.case
    monkeypatch.setattr(cli, "load_rulespec_toolchain", MagicMock())

    def differs(payload):
        case.install(payload)
        *_rest, issues = cli._load_verified_applied_encoding_manifest_payload(
            case.repo,
            receipts.CANONICAL,
            signing_broker=receipts.TEST_APPLY_SIGNING_BROKER,
            expected_encoder_identity={},
            expected_waiver_set_sha256="c" * 64,
            local_corpus_release=object(),
        )
        return [i for i in issues if "differs from the receipt of its manifest" in i]

    assert differs(manifest.payload) == []
    payload = with_review(manifest.payload, COMPARED["new module digest"])
    assert len(differs(payload)) == 1


# --- 2. A landed pin refresh is an owner at the base ---------------------------

OWNER = owner_path(IMPORTER).as_posix()
LOCKED = "is the owner record of a pin refresh of a module that a plain re-encode"


def without_the_retired_field(raw: bytes) -> bytes:
    new = raw.replace(b"    values:\n      example_rate: 0.2\n", b"")
    assert new != raw
    return new


def refresh_payload(checkout, replace) -> dict:
    """The refresh of the importer's pin of the second module, unsigned.

    ``replace`` gives the second module's new bytes. The payload has the
    writer's fields; the cascade and the binding come from the lane's own
    functions.
    """

    repo = checkout.repo
    files = {
        path: (repo / path).read_bytes() for path in (PRIMARY, SECOND_PRIMARY, IMPORTER)
    }
    new = replace(files[SECOND_PRIMARY])
    superseded = [
        {
            "path": path,
            "sha256": sha((repo / path).read_bytes()),
            "layout": layout,
            "evidence": receipt.evidence_label((repo / path).read_bytes()),
            "owner_class": pc.owner_class((repo / path).read_bytes()),
        }
        for path, layout in zip(
            receipt.owner_layout_paths(IMPORTER), receipt.LAYOUTS, strict=True
        )
        if (repo / path).exists()
    ]
    with pytest.MonkeyPatch.context() as switch:
        # Only the writer's functions need the lane's last switch.
        switch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
        cascade = pc.derive_cascade(files, SECOND_PRIMARY, new)
        (pinner,) = cascade.pinners
        binding = pc.build_pin_refresh_binding(
            repository="TheAxiomFoundation/rulespec-us",
            pr=7,
            base_commit=checkout.base,
            candidate_commit="c" * 40,
            replacement_path=SECOND_PRIMARY,
            pinner=pinner.record(),
            companion_sha256=None,
            superseded_manifests=superseded,
            ignored_at_position=[],
            axiom_encode_version=PROVENANCE["version"],
            axiom_encode_commit=PROVENANCE["commit"],
        )
    checkout.replacement, checkout.refreshed = new, pinner.after
    return {
        "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
        "generated_at": (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat(),
        "tool": cli.APPLIED_ENCODING_PIN_REFRESH_TOOL,
        "axiom_encode_version": PROVENANCE["version"],
        "axiom_encode_git": PROVENANCE,
        "run_id": "77",
        cli.VALIDATION_WAIVER_SET_SHA256_FIELD: WAIVER,
        "applied_files": [{"path": IMPORTER, "sha256": pinner.after_sha256}],
        pc.PIN_REFRESH_FIELD: binding,
    }


def land_refresh(
    checkout, change=None, *, sign=True, replace=without_the_retired_field
) -> None:
    """Commit a replacement of the second module with its pin refresh.

    ``change(checkout, payload)`` breaks the refresh before it is signed. The
    commit becomes the protected base, and the plan of the next migration.
    """

    repo = checkout.repo
    payload = refresh_payload(checkout, replace)
    if change is not None:
        change(checkout, payload)
    cli._sign_applied_encoding_manifest(payload, BROKER)
    if not sign:
        payload["run_id"] = "78"
    (repo / SECOND_PRIMARY).write_bytes(checkout.replacement)
    (repo / IMPORTER).write_bytes(checkout.refreshed)
    for owner in payload[pc.PIN_REFRESH_FIELD]["superseded_manifests"]:
        (repo / owner["path"]).unlink(missing_ok=True)
    (repo / OWNER).parent.mkdir(parents=True, exist_ok=True)
    (repo / OWNER).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    rebase_plan(checkout, [PRIMARY])


def base_owner(checkout) -> tuple[set[str], list[str]]:
    """The guard's reader of the importer's owner at the protected base."""

    raw = (checkout.repo / OWNER).read_bytes()
    return cli._guard_base_manifest_claims(
        raw,
        repo_path=checkout.repo,
        manifest_path=OWNER,
        historical_head_ref="HEAD",
        retrospective=False,
        roots=ROOTS,
        signing_broker=PRIVATE.public_key(),
        snapshot_commit=checkout.base,
    )


def promote(checkout, *, delete=()) -> list[str]:
    """A reviewed promotion of the importer with a new rule; the guard's answer."""

    path = checkout.repo / IMPORTER
    path.write_text(
        path.read_text()
        + "  - name: added\n    kind: parameter\n    dtype: Rate\n    versions:\n"
        "      - effective_from: '2025-01-01'\n        formula: '0.30'\n"
    )
    model = json.loads(generator_manifest(checkout, [IMPORTER]))
    promotion = {
        key: model[key]
        for key in cli._REVIEWED_CANDIDATE_MANIFEST_FIELDS & set(model)
        if key != "signature"
    } | {
        "tool": cli.APPLIED_ENCODING_REVIEWED_CANDIDATE_TOOL,
        "citation": "us/statute/26/1",
        "run_id": "79",
        "reviewed_rulespec_ref": "d" * 40,
    }
    cli._sign_applied_encoding_manifest(promotion, BROKER)
    (checkout.repo / OWNER).parent.mkdir(parents=True, exist_ok=True)
    (checkout.repo / OWNER).write_text(json.dumps(promotion) + "\n")
    for item in delete:
        (checkout.repo / item).unlink()
    return guard(checkout, [IMPORTER, OWNER, *delete])


def checkout_with(tmp_path, monkeypatch, owner: str):
    """A base whose importer has the named owner before any refresh."""

    old_layout = ("importer-jurisdiction",) if owner == "old-layout" else ()
    return build_checkout(
        tmp_path,
        monkeypatch,
        primary_owner="absent",
        importer_owner="absent" if owner == "old-layout" else owner,
        old_layout=old_layout,
        second_primary=True,
    )


OWNERS = {
    # owner before the refresh: may an ordinary promotion replace it?
    "generator": True,
    "absent": True,
    "old-layout": True,
    "legacy": False,
    "legacy_generated_backend": False,
}


@pytest.mark.parametrize("owner", OWNERS)
def test_a_landed_refresh_is_a_verified_base_owner(tmp_path, monkeypatch, owner):
    checkout = checkout_with(tmp_path, monkeypatch, owner)
    land_refresh(checkout)
    assert base_owner(checkout) == ({IMPORTER}, [])


@pytest.mark.parametrize("owner", OWNERS)
def test_a_metadata_migration_after_a_refresh_passes(
    tmp_path, monkeypatch, capsys, owner
):
    """The migration of another module rewrites the refreshed importer too."""

    checkout = checkout_with(tmp_path, monkeypatch, owner)
    land_refresh(checkout)
    refresh = (checkout.repo / OWNER).read_bytes()
    report = migrate(checkout, capsys)
    assert {item["path"] for item in report["files"]} == {PRIMARY, IMPORTER}
    assert guard(checkout, changed(report)) == []
    migrated = json.loads((checkout.repo / OWNER).read_bytes())
    assert migrated["prior_manifest"] == {
        "path": OWNER,
        "sha256": sha(refresh),
        "manifest": json.loads(refresh),
        "kind": "migrated",
    }
    # The refresh re-encoded nothing: the module gets no generator owner by it.
    assert cli._applied_manifest_counts_as_generated(migrated) is False


@pytest.mark.parametrize("state", ["before", "refreshed", "refreshed-and-migrated"])
@pytest.mark.parametrize("owner", OWNERS)
def test_a_promotion_has_the_same_answer_before_and_after_a_refresh(
    tmp_path, monkeypatch, capsys, owner, state
):
    """A refresh frees no module and locks none (nor does a migration after it)."""

    checkout = checkout_with(tmp_path, monkeypatch, owner)
    if state != "before":
        land_refresh(checkout)
    if state == "refreshed-and-migrated":
        migrate(checkout, capsys)
        land(checkout)
    stale = owner == "old-layout" and state == "before"
    issues = promote(checkout, delete=[IMPORTER_JURISDICTION_OWNER] if stale else [])
    if OWNERS[owner]:
        assert issues == []
    elif state == "before":
        assert any("is not an encoder apply manifest" in issue for issue in issues)
    else:
        assert any(LOCKED in issue for issue in issues), issues


@pytest.mark.parametrize("owner", ["generator", "legacy"])
def test_a_second_refresh_keeps_the_answer_of_the_first(tmp_path, monkeypatch, owner):
    """The canonical owner that a refresh superseded may be a refresh itself."""

    checkout = checkout_with(tmp_path, monkeypatch, owner)
    land_refresh(checkout)
    first = (checkout.repo / OWNER).read_bytes()
    land_refresh(checkout, replace=lambda raw: raw + b"# again\n")
    binding = json.loads((checkout.repo / OWNER).read_bytes())[pc.PIN_REFRESH_FIELD]
    assert [item["sha256"] for item in binding["superseded_manifests"]] == [sha(first)]
    assert base_owner(checkout) == ({IMPORTER}, [])
    issues = promote(checkout)
    if OWNERS[owner]:
        assert issues == []
    else:
        assert any(LOCKED in issue for issue in issues), issues


# --- What still refuses ---------------------------------------------------------


def _binding(payload) -> dict:
    return payload[pc.PIN_REFRESH_FIELD]


def _other_old_hash(_checkout, payload):
    _binding(payload)["rewrites"][0]["old_hash"] = "sha256:" + "1" * 64


def _no_exact_binding(_checkout, payload):
    _binding(payload)["extra"] = 1


def _an_owner_that_was_not_there(_checkout, payload):
    (owner,) = _binding(payload)["superseded_manifests"]
    owner["sha256"] = "1" * 64


def _an_owner_left_out(_checkout, payload):
    _binding(payload)["superseded_manifests"] = []
    _binding(payload)["prior_owner_class"] = pc.OWNER_NONE


def _another_owner_class(_checkout, payload):
    (owner,) = _binding(payload)["superseded_manifests"]
    owner["owner_class"] = pc.OWNER_NOT_GENERATED
    _binding(payload)["prior_owner_class"] = pc.OWNER_NOT_GENERATED


def _law_text_changed(checkout, payload):
    """New rule bytes under true digests: only the replay can tell."""

    changed_text = checkout.refreshed.replace(b"name: imported", b"name: imported_two")
    assert changed_text != checkout.refreshed
    checkout.refreshed = changed_text
    _binding(payload)["after_sha256"] = sha(changed_text)
    payload["applied_files"][0]["sha256"] = sha(changed_text)


def _the_module_changed_later(checkout, _payload):
    """The bytes at the base are no longer the ones the refresh signed."""

    checkout.refreshed += b"# changed\n"


BROKEN = {
    "a rewrite of another hash": (_other_old_hash, "does not name exactly one"),
    "a binding with another field": (_no_exact_binding, "exact fields"),
    "an old owner that was not at its base": (
        _an_owner_that_was_not_there,
        "superseded owners differ from the base census",
    ),
    "an old owner that it does not name": (
        _an_owner_left_out,
        "superseded owners differ from the base census",
    ),
    "another class of the old owner": (_another_owner_class, "records owner class"),
    "a changed rule": (_law_text_changed, "do not replay to the signed digest"),
    "a module that changed later": (
        _the_module_changed_later,
        "differs from its signed pin refresh",
    ),
}


@pytest.mark.parametrize("name", BROKEN)
def test_a_refresh_whose_proof_fails_is_no_owner(tmp_path, monkeypatch, name):
    """Neither a migration nor a promotion may follow it."""

    change, message = BROKEN[name]
    checkout = checkout_with(tmp_path, monkeypatch, "generator")
    land_refresh(checkout, change)
    claims, issues = base_owner(checkout)
    assert any(message in issue for issue in issues), issues
    # A migration stops before it writes anything.
    refused(checkout, monkeypatch, "importer.yaml prior owner is neither a verified")
    after = promote(checkout)
    assert any(message in issue for issue in after), after
    assert any("cannot be verified" in issue for issue in after), after


def test_a_refresh_with_a_broken_signature_is_no_owner(tmp_path, monkeypatch):
    checkout = checkout_with(tmp_path, monkeypatch, "generator")
    land_refresh(checkout, sign=False)
    _claims, issues = base_owner(checkout)
    assert issues and all("signature" in issue for issue in issues)
    refused(checkout, monkeypatch, "importer.yaml prior owner is neither a verified")
    assert promote(checkout)


@pytest.mark.parametrize("switch", ["PIN_CASCADE_ENABLED", "RECEIPT"])
def test_with_a_reader_switch_off_the_tool_stays_unknown(tmp_path, monkeypatch, switch):
    checkout = checkout_with(tmp_path, monkeypatch, "absent")
    land_refresh(checkout)
    if switch == "RECEIPT":
        monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", False)
    else:
        monkeypatch.setattr(pc, switch, False)
    claims, issues = base_owner(checkout)
    assert claims == set()
    assert len(issues) == 1 and "no allowlisted tool/backend contract" in issues[0]


def test_a_refresh_is_never_read_without_its_base_commit(tmp_path, monkeypatch):
    """No fallback to the working tree, which the change under review holds."""

    checkout = checkout_with(tmp_path, monkeypatch, "absent")
    land_refresh(checkout)
    checkout.base = None
    claims, issues = base_owner(checkout)
    assert claims == set()
    assert any("no base commit" in issue for issue in issues)


@pytest.mark.parametrize("schema", [PLAN_SCHEMA, PLAN_SCHEMA_V2])
def test_an_earlier_plan_schema_still_needs_a_generator_owner(
    tmp_path, monkeypatch, schema
):
    checkout = checkout_with(tmp_path, monkeypatch, "generator")
    (checkout.repo / owner_path(PRIMARY)).parent.mkdir(parents=True, exist_ok=True)
    (checkout.repo / owner_path(PRIMARY)).write_bytes(
        generator_manifest(checkout, [PRIMARY, PRIMARY.replace(".yaml", ".test.yaml")])
    )
    git(checkout.repo, "add", "-A")
    git(checkout.repo, "commit", "-m", "an owner of the primary")
    checkout.base = git(checkout.repo, "rev-parse", "HEAD")
    land_refresh(checkout)
    plan = json.loads(checkout.args.plan.read_text())
    plan["schema_version"] = schema
    checkout.args.plan.write_text(json.dumps(plan))
    refused(
        checkout,
        monkeypatch,
        f"{IMPORTER} prior owner is not a verified v5 generator owner",
    )


def test_a_promotion_older_than_the_refresh_refuses(tmp_path, monkeypatch):
    """The refresh is an ordering authority: an earlier owner cannot return."""

    checkout = checkout_with(tmp_path, monkeypatch, "generator")
    earlier = (checkout.repo / OWNER).read_bytes()
    before = (checkout.repo / IMPORTER).read_bytes()
    land_refresh(checkout)
    (checkout.repo / OWNER).write_bytes(earlier)
    (checkout.repo / IMPORTER).write_bytes(before)
    issues = guard(checkout, [IMPORTER, OWNER])
    assert any("does not supersede the verified base owner" in i for i in issues)
