"""The publication of a signed pin cascade (switched off on main).

What a hosted run may stage, commit and package for a replacement whose
receipt has a ``pin_cascade``: exactly the owner manifests the receipt names,
on a candidate that changes exactly the modules it names. A synthetic
rulespec-us checkout, real Git, throwaway test keys, no engine, no network.
Every test that needs the lane on sets the switch constants inside the test.
"""

from __future__ import annotations

import ast
import base64
import copy
import dataclasses
import hashlib
import json
from pathlib import Path, PurePosixPath

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import axiom_encode.cli as cli
from axiom_encode import prepare_signed_backfill as helper
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_pin_cascade as pc
from axiom_encode import reviewed_replacement_receipt as receipt
from axiom_encode import reviewed_replacement_universe as universe
from tests import test_reviewed_replacement_hosted as hosted
from tests import test_reviewed_replacement_pin_cascade as pc_case
from tests import test_reviewed_replacement_receipt as receipt_case
from tests.signing_broker_fixtures import SigningBrokerFixture
from tests.test_cli import TEST_APPLY_SIGNING_BROKER

SOURCE = Path(pc.__file__).parent
ROOTS = tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS))
git = receipt_case.git
sha = pc_case.sha

PRIMARY = hosted.PRIMARY
COMPANION = hosted.COMPANION
CANONICAL, JURISDICTION, _HISTORICAL = receipt.owner_layout_paths(PRIMARY)
US = "us/statutes/7/2015/g.yaml"
DEEP = "us/statutes/7/2015/h.yaml"
NY = "us-ny/regulations/18-nycrr/387/12.yaml"
CO = "us-co/regulations/10-ccr-2506-1/4.207.3.yaml"
US_COMPANION = "us/statutes/7/2015/g.test.yaml"
IMPORTED = "us/statutes/7/2012/j.yaml"
OTHER_OWNER = receipt.owner_layout_paths(IMPORTED)[0]
TOOLCHAIN = ".axiom/workflow-toolchain.toml"
INDEX = admission.INDEX_PATH
ENGINE = "1" * 40

# {pinner: (its rule, the module it pins, the name it imports, its owners at
# the base as {layout index: backend})}, each after the module it pins.
TABLE_NAME = "snap_standard_deduction"
ONE = {CO: ("co_amount", PRIMARY, TABLE_NAME, {1: "manual"})}
THREE = {
    US: ("us_amount", PRIMARY, TABLE_NAME, {0: "openai"}),
    NY: ("ny_amount", PRIMARY, TABLE_NAME, {1: "manual"}),
    CO: ("co_amount", PRIMARY, TABLE_NAME, {2: "openai"}),
    DEEP: ("deep_amount", US, "us_amount", {0: "openai", 1: "manual"}),
}
SWITCHES = (
    (pc, "PIN_CASCADE_ENABLED"),
    (receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED"),
    (admission, "REVIEWED_REPLACEMENT_ENABLED"),
    (universe, "UNIVERSE_VALIDATION_ENABLED"),
)
F5 = (pc, "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER")


@pytest.fixture
def lane_on(monkeypatch):
    """The four lane switches and the owner decision F5, in this test only."""
    for switch in (*SWITCHES, F5):
        monkeypatch.setattr(*switch, True)


def owner(module: str, backend: str) -> bytes:
    return receipt_case.owner_bytes(
        {
            "schema_version": "axiom-encode/applied-rulespec/v1",
            "backend": backend,
            "applied_files": [{"path": module}],
        }
    )


def canonical(module: str) -> str:
    return receipt.owner_layout_paths(module)[0]


def reference(module: str) -> str:
    jurisdiction, _slash, rest = module.removesuffix(".yaml").partition("/")
    return f"{jurisdiction}:{rest}"


class Landing(receipt_case.Replacement):
    """A checkout after the signing run installed a replacement with a cascade.

    The base holds the old primary, its pinners and every owner; the
    candidate commit holds the new primary, companion and the refreshed
    pinners; the working tree holds the signed owner manifests, with each
    other superseded owner deleted. ``extra`` changes candidate files after
    the cascade is derived (None deletes), and ``edit`` appends bytes to a
    refreshed pinner and signs them, as a faulty writer would.
    """

    def __init__(self, tmp_path, pinners, *, extra=None, edit=None):
        self.repo = tmp_path / "rulespec-us"
        self.repo.mkdir()
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "Test User")
        files = {
            PRIMARY: pc_case.primary(),
            COMPANION: b"[]  # old\n",
            IMPORTED: pc_case.module([("snap_j", [])]),
            US_COMPANION: b"[]\n",
            OTHER_OWNER: owner(IMPORTED, "openai"),
            INDEX: b"{}\n",
            TOOLCHAIN: (
                f'[workflow_toolchain]\naxiom_rules_engine_ref = "{ENGINE}"\n'
            ).encode(),
        }
        self.owners = {
            CANONICAL: owner(PRIMARY, "openai"),
            JURISDICTION: owner(PRIMARY, "manual"),
        }
        self.pinner_owners = {}
        for path, (rule, target, name, layouts) in pinners.items():
            files[path] = pc_case.module(
                [
                    (
                        rule,
                        [(f"{reference(target)}#{name}", pc_case.pin(files[target]))],
                    )
                ],
                imports=[reference(target)],
            )
            self.pinner_owners[path] = {
                receipt.owner_layout_paths(path)[index]: owner(path, backend)
                for index, backend in layouts.items()
            }
        files.update(self.owners)
        for owners in self.pinner_owners.values():
            files.update(owners)
        for path, raw in files.items():
            self.write(path, raw)
        self.files = files
        self.base = self.commit("base")

        modules = {path: raw for path, raw in files.items() if pc.is_module_path(path)}
        new = pc_case.metadata_only()
        self.cascade, self.guarded = pc.admit_cascade(modules, PRIMARY, new)
        assert {item.path for item in self.cascade.pinners} == set(pinners)
        if edit is not None:
            self.cascade = dataclasses.replace(
                self.cascade,
                pinners=tuple(
                    dataclasses.replace(
                        item,
                        after=item.after + edit[item.path],
                        after_sha256=sha(item.after + edit[item.path]),
                    )
                    if item.path in edit
                    else item
                    for item in self.cascade.pinners
                ),
            )
        self.new = {PRIMARY: new, COMPANION: b"[]  # new\n"}
        changes = {**self.new, **{p.path: p.after for p in self.cascade.pinners}}
        for path, raw in {**changes, **(extra or {})}.items():
            if raw is None:
                (self.repo / path).unlink()
            else:
                self.write(path, raw)
        self.candidate = self.commit("candidate")

        self.receipt = self.sign(
            {
                "citation": hosted.CITATION,
                "reviewed_rulespec_ref": self.candidate,
                receipt.BINDING_FIELD: self.binding(),
            },
            tool=receipt.TOOL,
            files={path: sha(raw) for path, raw in self.new.items()},
        )
        self.refreshes = {path: self.refresh(path) for path in pinners}
        self.install()

    # --- What the writer signs ---

    def install_paths(self) -> frozenset:
        """As the receipt binds them: every owner written or deleted."""
        paths = set(self.owners) | {CANONICAL}
        for path, owners in self.pinner_owners.items():
            paths |= {canonical(path), *owners}
        return frozenset(paths)

    def _owner_entry(self, path: str) -> dict:
        companion = self.files.get(receipt.companion_path(path))
        layouts = receipt.owner_layout_paths(path)
        return pc.owner_entry(
            path,
            companion_sha256=None if companion is None else sha(companion),
            superseded_manifests=[
                {
                    "path": item,
                    "sha256": sha(raw),
                    "layout": receipt.LAYOUTS[layouts.index(item)],
                    "evidence": receipt.evidence_label(raw),
                    "owner_class": pc.owner_class(raw),
                }
                for item, raw in self.pinner_owners[path].items()
            ],
            ignored_at_position=[],
        )

    def binding(self, **overrides) -> dict:
        digest = "a" * 64
        importers = sorted({item.importer_path for item in self.guarded})
        record = pc.cascade_record(
            self.cascade,
            self.guarded,
            owners=[self._owner_entry(path) for path in self.pinner_owners],
            neutral=[
                {
                    "path": item.path,
                    "outcome": "artifact:" + digest,
                    "unrelated_stale_pins": 0,
                }
                for item in self.cascade.pinners
            ],
            engine_gate={
                "validation_engine_commit": ENGINE,
                "stub_steps": list(pc.base_stub(self.files[PRIMARY], PRIMARY)[1]),
                "environment": [],
                "importers": [
                    {
                        "path": path,
                        "candidate_sha256": digest,
                        "base_stub_sha256": digest,
                        "identical": True,
                    }
                    for path in importers
                ],
            },
        )
        layouts = receipt.owner_layout_paths(PRIMARY)
        values = dict(
            repository="TheAxiomFoundation/rulespec-us",
            pr=42,
            base_commit=self.base,
            candidate_commit=self.candidate,
            rulespec_path=PRIMARY,
            old_primary_sha256=sha(self.files[PRIMARY]),
            old_companion_sha256=sha(self.files[COMPANION]),
            new_primary_sha256=sha(self.new[PRIMARY]),
            new_companion_sha256=sha(self.new[COMPANION]),
            superseded_manifests=[
                {
                    "path": path,
                    "sha256": sha(raw),
                    "layout": receipt.LAYOUTS[layouts.index(path)],
                    "evidence": receipt.evidence_label(raw),
                }
                for path, raw in self.owners.items()
            ],
            admission_record_sha256="1" * 64,
            replacement_check_report_sha256="2" * 64,
            declared_changes_sha256=None,
            removed_exports=[],
            cross_jurisdiction=self.whole_tree(),
            generator={"identity": "codex:gpt-5", "evidence_sha256": "3" * 64},
            axiom_encode_version="0.2.9999",
            axiom_encode_commit="b" * 40,
            pin_cascade=record,
        )
        values.update(overrides)
        return receipt.build_binding(**values)

    def sign(self, fields, *, tool, files, broker=TEST_APPLY_SIGNING_BROKER) -> dict:
        payload = {
            "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
            "generated_at": "2026-01-02T03:04:05+00:00",
            "tool": tool,
            "axiom_encode_version": "0.2.9999",
            "axiom_encode_git": {
                "root": "/opt/axiom-verification",
                "commit": "b" * 40,
                "dirty_tracked": False,
                "version": "0.2.9999",
                "version_commit": "b" * 40,
                "identity_source": "trusted-runtime-attestation",
            },
            "run_id": "12345",
            "validation_waiver_set_sha256": "c" * 64,
            "applied_files": [
                {"path": path, "sha256": digest} for path, digest in files.items()
            ],
            **fields,
        }
        cli._sign_applied_encoding_manifest(payload, broker)
        return payload

    def refresh(
        self, path: str, *, broker=TEST_APPLY_SIGNING_BROKER, evidence=None
    ) -> dict:
        """The signed pin-refresh manifest of one pinner."""
        entry = self._owner_entry(path)
        if evidence is not None:
            entry["superseded_manifests"][0]["evidence"] = evidence
        pinner = self.cascade.pinner(path)
        files = {path: pinner.after_sha256}
        if entry["companion_sha256"] is not None:
            files[receipt.companion_path(path)] = entry["companion_sha256"]
        binding = pc.build_pin_refresh_binding(
            repository="TheAxiomFoundation/rulespec-us",
            pr=42,
            base_commit=self.base,
            candidate_commit=self.candidate,
            replacement_path=PRIMARY,
            pinner=pinner.record(),
            companion_sha256=entry["companion_sha256"],
            superseded_manifests=entry["superseded_manifests"],
            ignored_at_position=entry["ignored_at_position"],
            axiom_encode_version="0.2.9999",
            axiom_encode_commit="b" * 40,
        )
        return self.sign(
            {pc.PIN_REFRESH_FIELD: binding},
            tool=pc.PIN_REFRESH_TOOL,
            files=files,
            broker=broker,
        )

    def put(self, path: str, payload: dict) -> None:
        self.write(path, receipt_case.owner_bytes(payload))

    def install(self) -> None:
        self.put(CANONICAL, self.receipt)
        (self.repo / JURISDICTION).unlink()
        for path, owners in self.pinner_owners.items():
            for item in owners.keys() - {canonical(path)}:
                (self.repo / item).unlink()
            self.put(canonical(path), self.refreshes[path])

    # --- What the hosted run does with it ---

    def verify(self, **changes) -> pc.Publication:
        arguments = {
            "candidate_commit": self.candidate,
            "rulespec_path": PRIMARY,
            **changes,
        }
        return helper.verify_cascade_publication(
            self.repo, PurePosixPath(CANONICAL), **arguments
        )

    def staged(self) -> dict[str, str]:
        listing = git(self.repo, "diff", "--cached", "--name-status", "--no-renames")
        return {
            path: status
            for status, _tab, path in (
                line.partition("\t") for line in listing.splitlines()
            )
        }

    def refused(self, match: str, **changes) -> None:
        """Both consumers refuse, and nothing is staged."""
        with pytest.raises(ValueError, match=match):
            self.verify(**changes)
        with pytest.raises(ValueError):
            helper.stage_authorized_changes(self.repo)
        assert self.staged() == {}


# --- Known good ------------------------------------------------------------------


def one_installed() -> dict[str, str]:
    return {
        CANONICAL: "M",
        JURISDICTION: "D",
        canonical(CO): "A",
        "us-co/.axiom/encoding-manifests/regulations/10-ccr-2506-1/4.207.3.json": "D",
    }


def three_installed() -> dict[str, str]:
    return {
        CANONICAL: "M",
        JURISDICTION: "D",
        # A canonical owner is rewritten in place.
        canonical(US): "M",
        # An owner in the jurisdiction layout.
        canonical(NY): "A",
        "us-ny/.axiom/encoding-manifests/regulations/18-nycrr/387/12.json": "D",
        # An owner in the historical layout, without a jurisdiction.
        canonical(CO): "A",
        ".axiom/encoding-manifests/regulations/10-ccr-2506-1/4.207.3.json": "D",
        # The pinner of a pinner, with two owners.
        canonical(DEEP): "M",
        "us/.axiom/encoding-manifests/statutes/7/2015/h.json": "D",
    }


@pytest.mark.parametrize(
    ("pinners", "installed"),
    [(ONE, one_installed()), (THREE, three_installed())],
    ids=["one-pinner-in-another-jurisdiction", "three-trees-and-a-pinner-of-a-pinner"],
)
def test_a_cascade_publishes_exactly_what_its_receipt_names(
    tmp_path, lane_on, pinners, installed
):
    landing = Landing(tmp_path, pinners)
    publication = landing.verify()
    assert publication.receipt_path == CANONICAL
    assert dict(publication.installed) == installed
    assert set(publication.installed) == receipt.install_paths(
        landing.receipt[receipt.BINDING_FIELD]
    )
    assert dict(publication.candidate) == {
        PRIMARY: "M",
        COMPANION: "M",
        **{path: "M" for path in pinners},
    }
    assert dict(publication.owners) == {path: canonical(path) for path in pinners}
    # The guard accepts the same checkout, against the reviewed base.
    assert (
        cli._guard_reviewed_replacement_issues(
            landing.repo,
            changed=sorted({*publication.installed, *publication.candidate}),
            base_ref=landing.base,
            head_ref="HEAD",
            base_tree_cache={},
            roots=ROOTS,
        )
        == []
    )
    helper.stage_authorized_changes(landing.repo)
    assert landing.staged() == installed
    # The packaging step reads the same publication after the commit.
    landing.commit("signed")
    assert landing.verify() == publication


def test_a_generated_pinner_owner_publishes_with_the_owner_decision_off(
    tmp_path, lane_on, monkeypatch
):
    landing = Landing(tmp_path, {US: THREE[US]})
    monkeypatch.setattr(*F5, False)
    assert landing.verify().installed[canonical(US)] == "M"


# --- Known bad: the checkout differs from the receipt ------------------------------


def _write(path: str, raw: bytes):
    return lambda landing: landing.write(path, raw)


def _unlink(path: str):
    return lambda landing: (landing.repo / path).unlink()


def _restore(landing) -> None:
    path = "us-co/.axiom/encoding-manifests/regulations/10-ccr-2506-1/4.207.3.json"
    landing.write(path, landing.files[path])


def _symlink(landing) -> None:
    target = landing.repo / canonical(CO)
    moved = landing.repo.parent / "moved.json"
    target.rename(moved)
    target.symlink_to(moved)


UNNAMED = "which the signed receipt does not name"
INSTALL_DEFECTS = {
    "a module the receipt does not name is changed": (
        _write(IMPORTED, b"format: rulespec/v1\nrules: []\n"),
        f"{IMPORTED} changed, {UNNAMED}",
    ),
    "a module is added": (
        _write("us/statutes/7/2016/a.yaml", b"format: rulespec/v1\nrules: []\n"),
        f"us/statutes/7/2016/a.yaml added, {UNNAMED}",
    ),
    "a module is deleted": (_unlink(IMPORTED), f"{IMPORTED} deleted, {UNNAMED}"),
    "a refreshed pinner is edited after signing": (
        lambda landing: landing.write(CO, landing.read(CO) + b"# edited\n"),
        f"{CO} changed, {UNNAMED}",
    ),
    "an owner path that is not in the receipt is added": (
        lambda landing: landing.put(
            ".axiom/encoding-manifests/us/statutes/7/2016/a.json",
            landing.refreshes[CO],
        ),
        f"us/statutes/7/2016/a.json added, {UNNAMED}",
    ),
    "an owner that the receipt does not supersede is deleted": (
        _unlink(OTHER_OWNER),
        f"{OTHER_OWNER} deleted, {UNNAMED}",
    ),
    "a pinner has no owner manifest": (
        _unlink(canonical(CO)),
        f"does not have {canonical(CO)} added",
    ),
    "a superseded pinner owner is still there": (
        _restore,
        "does not have us-co/.*4.207.3.json deleted",
    ),
    "a superseded owner is still there as an edited file": (
        _write(JURISDICTION, b"{}\n"),
        f"{JURISDICTION} changed, but the signed receipt names it deleted",
    ),
    "an executable owner manifest": (
        lambda landing: (landing.repo / CANONICAL).chmod(0o755),
        f"cannot read {CANONICAL}",
    ),
    "an owner manifest that is a symlink": (_symlink, f"cannot read {canonical(CO)}"),
}


@pytest.mark.parametrize("defect", sorted(INSTALL_DEFECTS))
def test_a_checkout_that_differs_from_the_receipt_refuses(tmp_path, lane_on, defect):
    change, match = INSTALL_DEFECTS[defect]
    landing = Landing(tmp_path, ONE)
    change(landing)
    landing.refused(match)


# --- Known bad: the candidate differs from the receipt -----------------------------


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({IMPORTED: b"format: rulespec/v1\nrules: []\n"}, f"{IMPORTED} changed"),
        ({"us/statutes/7/2016/a.yaml": b"rules: []\n"}, "2016/a.yaml added"),
        ({IMPORTED: None}, f"{IMPORTED} deleted"),
        # The admission lets a candidate carry the derived index, but the
        # receipt does not name it, so a cascade does not publish it.
        ({INDEX: b'{"a": 1}\n'}, f"{INDEX} changed"),
    ],
    ids=["changed-module", "added-module", "deleted-module", "derived-index"],
)
def test_a_candidate_with_an_unnamed_change_refuses(tmp_path, lane_on, extra, match):
    """The receipt's read sets are over this candidate; only the path set sees it."""
    landing = Landing(tmp_path, ONE, extra=extra)
    landing.refused(f"the candidate has .*{match}, {UNNAMED}")


def test_a_candidate_without_a_named_pinner_refuses(tmp_path, lane_on):
    base = Landing(tmp_path, ONE).files[CO]
    second = tmp_path / "second"
    second.mkdir()
    landing = Landing(second, ONE, extra={CO: base})
    landing.refused(f"the candidate does not have {CO} changed")


def test_a_pinner_changed_outside_its_hash_span_refuses(tmp_path, lane_on):
    """The candidate, both digests and the receipt agree on the edited bytes:
    only the replay of the recorded rewrites from the base bytes sees them."""
    landing = Landing(tmp_path, ONE, edit={CO: b"# not a hash\n"})
    with pytest.raises(pc.PinCascadeError) as refusal:
        landing.verify()
    assert [str(issue) for issue in refusal.value.issues] == [
        f"{canonical(CO)} {CO} base bytes and rewrites do not replay to the "
        "signed digest"
    ]
    landing.refused("do not replay")


# --- Known bad: the receipt or a refresh is for something else ----------------------


def test_a_receipt_for_another_primary_refuses(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE)
    with pytest.raises(ValueError, match="replaces another module than us/statutes/9"):
        landing.verify(rulespec_path="us/statutes/9/1.yaml")


def test_a_receipt_for_another_candidate_commit_refuses(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE)
    git(landing.repo, "commit", "--allow-empty", "-q", "-m", "another head")
    head = git(landing.repo, "rev-parse", "HEAD")
    landing.refused(f"for another candidate than {head}", candidate_commit=head)


def test_a_refresh_manifest_for_another_path_refuses(tmp_path, lane_on):
    landing = Landing(tmp_path, THREE)
    landing.put(canonical(CO), landing.refreshes[NY])
    landing.refused(f"not at the canonical owner path of {NY}")


def test_a_refresh_with_another_owner_census_than_the_receipt_refuses(
    tmp_path, lane_on
):
    landing = Landing(tmp_path, ONE)
    landing.put(canonical(CO), landing.refresh(CO, evidence="another label"))
    landing.refused("owner census or validator differs from the receipt")


def test_refresh_manifests_without_their_receipt_do_not_stage(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE)
    landing.write(CANONICAL, landing.files[CANONICAL])
    with pytest.raises(ValueError, match="exactly one replacement receipt"):
        helper.stage_authorized_changes(landing.repo)


def test_a_receipt_that_names_an_owner_path_for_two_modules_refuses(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE)
    binding = copy.deepcopy(landing.receipt[receipt.BINDING_FIELD])
    binding["predecessor"]["superseded_manifests"][1]["path"] = canonical(CO)
    with pytest.raises(pc.PinCascadeError, match="for two modules"):
        pc.publication_set(binding)
    kept = copy.deepcopy(landing.receipt[receipt.BINDING_FIELD])
    kept["predecessor"]["ignored_at_position"] = [
        {"path": canonical(CO), "sha256": "0" * 64}
    ]
    with pytest.raises(pc.PinCascadeError, match="contradict each other"):
        pc.publication_set(kept)
    del kept["pin_cascade"]
    with pytest.raises(pc.PinCascadeError, match="holds no pin cascade"):
        pc.publication_set(kept)


def _another_broker() -> SigningBrokerFixture:
    key = Ed25519PrivateKey.generate()
    raw = serialization.Encoding.Raw
    private = key.private_bytes(
        raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    )
    public = key.public_key().public_bytes(raw, serialization.PublicFormat.Raw)
    return SigningBrokerFixture(
        apply_private_key=base64.b64encode(private).decode(),
        apply_public_key=base64.b64encode(public).decode(),
    )


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("unsigned", "is missing an encoder apply manifest signature"),
        ("another-identity", "uses an unknown encoder apply manifest signing key"),
        ("changed-after-signing", "signature"),
    ],
)
def test_the_guard_refuses_a_refresh_manifest_it_did_not_see_signed(
    tmp_path, lane_on, defect, message
):
    """The publication check verifies no signature; the guard, which runs
    before staging and again before packaging, does it for a pin refresh."""
    landing = Landing(tmp_path, ONE)
    path = canonical(CO)
    payload = landing.refreshes[CO]
    assert not cli._applied_encoding_manifest_signature_issue(
        payload, TEST_APPLY_SIGNING_BROKER
    )
    if defect == "unsigned":
        payload = {key: value for key, value in payload.items() if key != "signature"}
    elif defect == "another-identity":
        payload = landing.refresh(CO, broker=_another_broker())
    else:
        payload = {**payload, "run_id": "54321"}
    landing.put(path, payload)
    loaded, _prefix, _digest, issues = (
        cli._load_verified_applied_encoding_manifest_payload(
            landing.repo,
            path,
            roots=ROOTS,
            signing_broker=TEST_APPLY_SIGNING_BROKER,
            expected_waiver_set_sha256="c" * 64,
        )
    )
    assert loaded is None
    assert len(issues) == 1 and message in issues[0], issues


# --- The switches ------------------------------------------------------------------


@pytest.mark.parametrize("switch", SWITCHES, ids=[name for _module, name in SWITCHES])
def test_a_signed_cascade_refuses_while_a_switch_is_off(
    tmp_path, lane_on, monkeypatch, switch
):
    landing = Landing(tmp_path, ONE)
    monkeypatch.setattr(*switch, False)
    landing.refused("switched off")
    with pytest.raises(ValueError, match="switched off"):
        helper.stage_authorized_changes(landing.repo)


def test_switched_off_the_publication_check_reads_nothing(tmp_path, monkeypatch):
    for switch in SWITCHES:
        monkeypatch.setattr(*switch, False)

    def read(*_arguments, **_options):
        raise AssertionError("a read before the switch")

    monkeypatch.setattr(helper, "_publication_git", read)
    monkeypatch.setattr(helper, "_read_bounded_regular", read)
    with pytest.raises(ValueError, match="switched off"):
        helper.verify_cascade_publication(
            tmp_path, PurePosixPath(CANONICAL), candidate_commit="a" * 40
        )


def test_a_not_generated_pinner_owner_refuses_while_f5_is_off(
    tmp_path, lane_on, monkeypatch
):
    landing = Landing(tmp_path, ONE)
    monkeypatch.setattr(*F5, False)
    landing.refused(f"pinner {CO} owner class is not-generated")


@pytest.mark.parametrize(
    "payload",
    [
        {"tool": "axiom-encode encode --apply", "backend": "openai"},
        {"tool": receipt.TOOL, "reviewed_rulespec_ref": "a" * 40},
        # A replacement whose primary nothing pins.
        {"tool": receipt.TOOL, receipt.BINDING_FIELD: {"rulespec_path": PRIMARY}},
    ],
)
def test_a_change_without_a_cascade_takes_todays_path(tmp_path, payload):
    assert (
        helper._authorized_cascade_paths(tmp_path, {PurePosixPath(CANONICAL): payload})
        is None
    )


# --- The writer ------------------------------------------------------------------


_FIELD_NAMES = {"PIN_REFRESH_FIELD", "_PIN_REFRESH_FIELD_NAME"}
_TOOL_NAMES = {"PIN_REFRESH_TOOL", "APPLIED_ENCODING_PIN_REFRESH_TOOL"}


def _names(node: ast.AST | None, names: set[str], literal: str) -> bool:
    if isinstance(node, ast.Constant):
        return node.value == literal
    return getattr(node, "id", None) in names or getattr(node, "attr", None) in names


def _refresh_record_writes() -> list[tuple[str, str]]:
    """(file, function) of each statement that makes a pin-refresh record."""
    found = []
    for path in sorted(SOURCE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        for scope in [*functions, None]:
            nodes = (
                ast.walk(scope)
                if scope is not None
                else (
                    child
                    for statement in tree.body
                    if not isinstance(statement, ast.FunctionDef)
                    for child in ast.walk(statement)
                )
            )
            for node in nodes:
                writes = (
                    isinstance(node, ast.Subscript)
                    and isinstance(node.ctx, ast.Store)
                    and _names(node.slice, _FIELD_NAMES, pc.PIN_REFRESH_FIELD)
                ) or (
                    isinstance(node, ast.Dict)
                    and any(
                        _names(key, _FIELD_NAMES, pc.PIN_REFRESH_FIELD)
                        or (
                            isinstance(key, ast.Constant)
                            and key.value == "tool"
                            and _names(value, _TOOL_NAMES, pc.PIN_REFRESH_TOOL)
                        )
                        for key, value in zip(node.keys, node.values, strict=True)
                    )
                )
                if writes:
                    found.append((path.name, getattr(scope, "name", "<module>")))
    return found


def test_only_the_gated_writer_makes_a_pin_refresh_record():
    writer = ("cli.py", cli._cmd_promote_reviewed_replacement.__name__)
    assert _refresh_record_writes() == [writer, writer]


def test_no_pin_refresh_record_is_written_while_the_writer_switch_is_off(
    tmp_path, lane_on, monkeypatch
):
    landing = Landing(tmp_path, ONE)
    before = git(landing.repo, "status", "--porcelain")
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", False)
    with pytest.raises(pc.PinCascadeError, match="switched off"):
        landing.refresh(CO)

    class Arguments:
        def __getattr__(self, name):
            raise AssertionError(f"the writer read --{name} before its switch")

    with pytest.raises(ValueError) as refusal:
        cli._cmd_promote_reviewed_replacement(Arguments())
    assert str(refusal.value) == cli.REVIEWED_REPLACEMENT_SWITCHED_OFF
    assert git(landing.repo, "status", "--porcelain") == before


# --- The workflow's packaging step ---------------------------------------------------


CASCADE_ON = (
    "from axiom_encode import reviewed_replacement_pin_cascade as p\n"
    "from axiom_encode import reviewed_replacement_universe as u\n"
    "p.PIN_CASCADE_ENABLED = True\n"
    "u.UNIVERSE_VALIDATION_ENABLED = True\n"
)
F5_ON = "p.PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER = True\n"


class CascadePackaging(hosted.Packaging):
    """The packaging code over a landing that the checkpoint committed."""

    def __init__(self, tmp_path: Path, landing: Landing):
        self.tmp_path = tmp_path
        self.rulespec = landing.repo
        self.ref = landing.candidate
        (tmp_path / "source-bundle.json").write_text("[]\n")
        (tmp_path / "canonical-refresh-bundle.json").write_text("[]\n")
        self.artifact = tmp_path / "artifact"
        self.artifact.mkdir()


def test_the_packaging_step_records_every_pin_refresh(tmp_path, lane_on, monkeypatch):
    landing = Landing(tmp_path, THREE)
    helper.stage_authorized_changes(landing.repo)
    git(landing.repo, "commit", "-q", "-m", "signed")
    packaging = CascadePackaging(tmp_path, landing)
    monkeypatch.setattr(hosted, "LANE_ON", hosted.LANE_ON + CASCADE_ON + F5_ON)
    completed = packaging.run()
    assert completed.returncode == 0, completed.stderr

    def digest(path: str) -> str:
        return hashlib.sha256(landing.read(path)).hexdigest()

    refreshes = [
        {
            "path": canonical(path),
            "pin_refresh_of": path,
            "sha256": digest(canonical(path)),
        }
        for path in sorted(THREE)
    ]
    inventory = json.loads((packaging.artifact / "apply-manifests.json").read_text())
    # One item has the unit's citation, as the queue's consumers require.
    assert inventory["items"] == [
        {"citation": hosted.CITATION, "path": CANONICAL, "sha256": digest(CANONICAL)},
        *refreshes,
    ]
    evidence = json.loads((packaging.artifact / "context-manifest.json").read_text())
    assert evidence == {
        "schema": "axiom-encode/reviewed-candidate-promotion-evidence/v1",
        "citation": hosted.CITATION,
        "rulespec_path": PRIMARY,
        "pin_cascade": {
            "deleted_owners": sorted(
                path for path, how in three_installed().items() if how == "D"
            ),
            "pin_refreshes": refreshes,
        },
    }


@pytest.mark.parametrize(
    ("switches", "change", "reason"),
    [
        ("", None, "switched off"),
        (CASCADE_ON, None, "owner class is not-generated"),
        (CASCADE_ON + F5_ON, _write(IMPORTED, b"rules: []\n"), UNNAMED),
        (CASCADE_ON + F5_ON, _unlink(canonical(CO)), "does not have"),
    ],
    ids=["cascade-switch-off", "f5-off", "extra-changed-module", "missing-owner"],
)
def test_the_packaging_step_refuses_another_cascade_publication(
    tmp_path, lane_on, monkeypatch, switches, change, reason
):
    landing = Landing(tmp_path, ONE)
    if change is not None:
        change(landing)
    packaging = CascadePackaging(tmp_path, landing)
    monkeypatch.setattr(hosted, "LANE_ON", hosted.LANE_ON + switches)
    completed = packaging.run()
    assert completed.returncode != 0
    assert hosted.REPLACEMENT_REFUSAL in completed.stderr, completed.stderr
    assert reason in completed.stderr, completed.stderr
    assert not (packaging.artifact / "apply-manifests.json").exists()
