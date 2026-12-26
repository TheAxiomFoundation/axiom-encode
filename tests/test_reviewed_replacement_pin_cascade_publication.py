"""The publication of a signed replacement (the writer is off on main).

What a hosted run may stage, commit and package for a replacement, with a
``pin_cascade`` in its receipt and without one: exactly the owner manifests
the receipt names, on a candidate that changes exactly the modules it names
(without a cascade also the derived index). A synthetic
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
from hypothesis import example, given, settings
from hypothesis import strategies as st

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
BYSTANDER = "us/statutes/7/2091/a.yaml"
OTHER_OWNER = receipt.owner_layout_paths(IMPORTED)[0]
TOOLCHAIN = ".axiom/workflow-toolchain.toml"
INDEX = admission.INDEX_PATH
ENGINE = "1" * 40
STALE_NAME = "snap_homeless_shelter_deduction"
STALE_HASH = "sha256:" + "7" * 64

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


def owner(module: str, backend: str, layout: int = 0) -> bytes:
    """A v1 owner; an older layout lists the module without its jurisdiction."""
    return receipt_case.owner_bytes(
        {
            "schema_version": "axiom-encode/applied-rulespec/v1",
            "backend": backend,
            "applied_files": [{"path": module.split("/", 1)[1] if layout else module}],
        }
    )


def edited(item: pc.Pinner, after: bytes, **changes) -> pc.Pinner:
    """A pinner whose signed new digest is the one of ``after``."""
    return dataclasses.replace(item, after=after, after_sha256=sha(after), **changes)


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
    the cascade is derived (None deletes). The other options make a writer
    that signs a fault consistently: ``edit`` changes a derived pinner,
    ``kept`` records an owner as another module's and leaves it, ``classes``
    records another owner class, ``unrelated`` gives the candidate no parent,
    ``executable`` is a file that the candidate makes executable. ``stale``
    adds to each pinner a pin of the primary that is stale on the base,
    ``second`` one that is fresh. ``late`` are base files that the writer's
    cascade derivation does not see.
    """

    def __init__(
        self,
        tmp_path,
        pinners,
        *,
        extra=None,
        edit=None,
        kept=(),
        classes=None,
        unrelated=False,
        executable=None,
        stale=False,
        second=False,
        late=None,
    ):
        self.kept = frozenset(kept)
        self.classes = classes or {}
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
            JURISDICTION: owner(PRIMARY, "manual", 1),
        }
        self.pinner_owners = {}
        for path, (rule, target, name, layouts) in pinners.items():
            pins = [(f"{reference(target)}#{name}", pc_case.pin(files[target]))]
            if stale:
                pins.append((f"{reference(PRIMARY)}#{STALE_NAME}", STALE_HASH))
            if second:
                fresh = pc_case.pin(files[PRIMARY])
                pins.append((f"{reference(PRIMARY)}#{STALE_NAME}", fresh))
            files[path] = pc_case.module([(rule, pins)], imports=[reference(target)])
            self.pinner_owners[path] = {
                receipt.owner_layout_paths(path)[index]: owner(path, backend, index)
                for index, backend in layouts.items()
            }
        files.update(late or {})
        files.update(self.owners)
        for owners in self.pinner_owners.values():
            files.update(owners)
        for path, raw in files.items():
            self.write(path, raw)
        self.files = files
        self.base = self.commit("base")

        modules = {
            path: raw
            for path, raw in files.items()
            if pc.is_module_path(path) and path not in (late or {})
        }
        new = pc_case.metadata_only()
        self.cascade, self.guarded = pc.admit_cascade(modules, PRIMARY, new)
        assert {item.path for item in self.cascade.pinners} == set(pinners)
        if edit is not None:
            self.cascade = dataclasses.replace(
                self.cascade,
                pinners=tuple(
                    edit[item.path](item) if item.path in edit else item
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
        if executable is not None:
            (self.repo / executable).chmod(0o755)
        self.candidate = self.commit("candidate")
        if unrelated:
            tree = git(self.repo, "rev-parse", "HEAD^{tree}")
            self.candidate = git(self.repo, "commit-tree", tree, "-m", "no parent")
            git(self.repo, "update-ref", "HEAD", self.candidate)

        self.receipt = self.sign_receipt(self.binding())
        self.refreshes = {path: self.refresh(path) for path in pinners}
        self.install()

    # --- What the writer signs ---

    def install_paths(self) -> frozenset:
        """As the receipt binds them: every owner written or deleted."""
        paths = set(self.owners) | {CANONICAL}
        for path, owners in self.pinner_owners.items():
            paths |= {canonical(path), *owners}
        return frozenset(paths) - self.kept

    def _ignored(self, owners: dict) -> list[dict]:
        return [
            {"path": path, "sha256": sha(raw)}
            for path, raw in owners.items()
            if path in self.kept
        ]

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
                    "owner_class": self.classes.get(item, pc.owner_class(raw)),
                }
                for item, raw in self.pinner_owners[path].items()
                if item not in self.kept
            ],
            ignored_at_position=self._ignored(self.pinner_owners[path]),
        )

    def _cascade_record(self) -> dict:
        digest = "a" * 64
        importers = sorted({item.importer_path for item in self.guarded})
        return pc.cascade_record(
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

    def binding(self, **overrides) -> dict:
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
                if path not in self.kept
            ],
            ignored_at_position=self._ignored(self.owners),
            admission_record_sha256="1" * 64,
            replacement_check_report_sha256="2" * 64,
            declared_changes_sha256=None,
            removed_exports=[],
            cross_jurisdiction=self.whole_tree(),
            generator={"identity": "codex:gpt-5", "evidence_sha256": "3" * 64},
            axiom_encode_version="0.2.9999",
            axiom_encode_commit="b" * 40,
            pin_cascade=self._cascade_record(),
        )
        values.update(overrides)
        return receipt.build_binding(**values)

    def sign_receipt(self, binding: dict) -> dict:
        return self.sign(
            {
                "citation": hosted.CITATION,
                "reviewed_rulespec_ref": self.candidate,
                receipt.BINDING_FIELD: binding,
            },
            tool=receipt.TOOL,
            files={path: sha(raw) for path, raw in self.new.items()},
        )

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
        self, path: str, *, broker=TEST_APPLY_SIGNING_BROKER, evidence=None, pr=42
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
            pr=pr,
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
        for path in {JURISDICTION} - self.kept:
            (self.repo / path).unlink()
        for path, owners in self.pinner_owners.items():
            for item in owners.keys() - {canonical(path)} - self.kept:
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

    def issues(self) -> list[str]:
        """Every issue that the publication check itself finds."""
        with pytest.raises(pc.PinCascadeError) as refusal:
            self.verify()
        return [str(issue) for issue in refusal.value.issues]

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
        # The receipt does not name the derived index; the admission refuses
        # it for a cascade too.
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
    landing = Landing(
        tmp_path,
        ONE,
        edit={CO: lambda item: edited(item, item.after + b"# not a hash\n")},
    )
    assert landing.issues() == [
        f"{canonical(CO)} {CO} base bytes and rewrites do not replay to the "
        "signed digest"
    ]
    landing.refused("do not replay")


def _rewrite(landing) -> dict:
    """The one rewrite of the one pinner, in the receipt to be signed."""
    record = landing.receipt[receipt.BINDING_FIELD]["pin_cascade"]
    return record["pinners"][0]["rewrites"][0]


REWRITE_DEFECTS = {
    "another new hash": (
        {"new_hash": "sha256:" + "9" * 64},
        f"new hash is not the hash of the new bytes of {PRIMARY}",
    ),
    "a pin that was stale on the base": (
        {"old_hash": STALE_HASH},
        f"old hash is not the hash of the old bytes of {PRIMARY}",
    ),
    "a pin of a module that does not change": (
        {"target": f"{reference(IMPORTED)}#snap_j", "target_path": IMPORTED},
        f"rewrites a pin of {IMPORTED}, which the replacement does not change",
    ),
}


@pytest.mark.parametrize("defect", sorted(REWRITE_DEFECTS))
def test_a_rewrite_that_is_not_of_a_changed_module_refuses(tmp_path, lane_on, defect):
    change, message = REWRITE_DEFECTS[defect]
    landing = Landing(tmp_path, ONE)
    rewrite = _rewrite(landing)
    rewrite.update(change)
    landing.put(CANONICAL, landing.sign_receipt(landing.receipt[receipt.BINDING_FIELD]))
    expected = (
        f"{CANONICAL} reviewed_replacement pinner {CO} line {rewrite['line']} {message}"
    )
    assert landing.issues() == [expected]
    # The guard reads the receipt through the same function, in every mode.
    assert expected in cli._guard_reviewed_replacement_issues(
        landing.repo,
        changed=[],
        base_ref=None,
        head_ref="HEAD",
        base_tree_cache={},
        roots=ROOTS,
    )


def test_a_consistently_signed_wrong_new_hash_refuses(tmp_path, lane_on, monkeypatch):
    """The candidate bytes, both digests, the replay and the pin refresh all
    agree on the wrong hash: only the comparison with the pinned file sees it."""
    wrong = "sha256:" + "9" * 64

    def edit(item: pc.Pinner) -> pc.Pinner:
        (rewrite,) = item.rewrites
        return edited(
            item,
            item.after.replace(rewrite.new_hash.encode(), wrong.encode()),
            rewrites=(dataclasses.replace(rewrite, new_hash=wrong),),
        )

    with monkeypatch.context() as writer:
        # A writer without the comparison: it refuses to sign this too.
        writer.setattr(pc, "rewrite_target_issues", lambda *_a, **_k: [])
        landing = Landing(tmp_path, ONE, edit={CO: edit})
        assert landing.verify().installed == one_installed()
    (issue,) = landing.issues()
    assert issue.endswith(f"new hash is not the hash of the new bytes of {PRIMARY}")
    with pytest.raises(receipt.ReceiptError, match="new hash is not the hash"):
        landing.binding()


def test_a_pin_that_stays_stale_is_not_a_rewrite(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE, stale=True)
    record = landing.receipt[receipt.BINDING_FIELD]["pin_cascade"]
    assert [
        (item["importer_path"], item["target_path"], item["declared_hash"])
        for item in record["preexisting_stale"]
    ] == [(CO, PRIMARY, STALE_HASH)]
    assert len(record["pinners"][0]["rewrites"]) == 1
    assert STALE_HASH.encode() in landing.read(CO)
    assert landing.verify().installed == one_installed()


def test_a_pinner_with_two_fresh_pins_publishes_both(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE, second=True)
    record = landing.receipt[receipt.BINDING_FIELD]["pin_cascade"]
    assert len(record["pinners"][0]["rewrites"]) == 2
    assert landing.verify().installed == one_installed()


def test_an_omitted_pin_of_a_changed_module_refuses(tmp_path, lane_on):
    """The writer refreshes and signs one pin of two: receipt, candidate, replay
    and pin refresh agree, and the second pin would land stale."""

    def edit(item: pc.Pinner) -> pc.Pinner:
        kept = item.rewrites[:1]
        after = pc.replay_pin_refresh(before[0], [kept[0].record()])
        return edited(item, after, rewrites=kept)

    first = tmp_path / "first"
    first.mkdir()
    before = [Landing(first, ONE, second=True).files[CO]]
    second = tmp_path / "second"
    second.mkdir()
    landing = Landing(second, ONE, second=True, edit={CO: edit})
    (issue,) = landing.issues()
    assert issue == f"{CO} still pins the old bytes of {PRIMARY}"


def _bystander(pins, comment: str = "") -> bytes:
    """A module that the receipt does not name."""
    return pc_case.module([("snap_bystander", pins)]) + comment.encode()


@pytest.mark.parametrize("kind", ["import", "formula"])
def test_a_pinner_that_the_receipt_omits_refuses(tmp_path, lane_on, kind):
    """The writer lost a whole pinner: nothing in the receipt shows it. The
    exact scanner does not read the pin of a ``formula`` atom."""
    old = pc_case.pin(pc_case.primary())
    raw = _bystander([(f"{reference(PRIMARY)}#{STALE_NAME}", old)])
    if kind != "import":
        assert raw.count(b"kind: import\n") == 1
        raw = raw.replace(b"kind: import\n", b"kind: formula\n")
        assert pc._exact_pins(raw, BYSTANDER) == []
    landing = Landing(tmp_path, ONE, late={BYSTANDER: raw})
    assert landing.issues() == [f"{BYSTANDER} still pins the old bytes of {PRIMARY}"]


def test_an_old_hash_that_is_no_pin_of_a_changed_module_publishes(tmp_path, lane_on):
    """A comment, and a fresh pin of another module with equal bytes."""
    old = pc_case.pin(pc_case.primary())
    twin = "us/statutes/7/2090/twin.yaml"
    pins = [(f"{reference(twin)}#{STALE_NAME}", old)]
    landing = Landing(
        tmp_path,
        ONE,
        late={twin: pc_case.primary(), BYSTANDER: _bystander(pins, f"# was {old}\n")},
    )
    assert landing.verify().installed == one_installed()


@pytest.mark.parametrize(
    "change",
    [{"base_target_hash": "sha256:" + "9" * 64}, {"target_path": IMPORTED}],
)
def test_a_stale_record_that_is_not_of_a_changed_module_refuses(
    tmp_path, lane_on, change
):
    landing = Landing(tmp_path, ONE, stale=True)
    record = landing.receipt[receipt.BINDING_FIELD]["pin_cascade"]
    (stale,) = record["preexisting_stale"]
    stale.update(change)
    landing.put(CANONICAL, landing.sign_receipt(landing.receipt[receipt.BINDING_FIELD]))
    assert landing.issues() == [
        f"{CANONICAL} reviewed_replacement preexisting_stale {CO} line "
        f"{stale['line']} does not name a changed module with the hash of its old "
        "bytes"
    ]


# --- Known bad: only one of the reused checks sees it --------------------------------
#
# Each receipt below names exactly the changes of the checkout and passes every
# other check, so the one issue is the one of the named check.


def test_a_base_that_is_not_an_ancestor_refuses(tmp_path, lane_on):
    """``base_issues``: the candidate has the right tree but not the base."""
    landing = Landing(tmp_path, ONE, unrelated=True)
    assert landing.issues() == [
        f"{CANONICAL} reviewed_replacement base is stale: the recorded base is "
        "not an ancestor of this change's base"
    ]


def test_a_receipt_with_another_predecessor_refuses(tmp_path, lane_on):
    """``base_issues``: the old companion digest is not the one at the base."""
    landing = Landing(tmp_path, ONE)
    landing.put(
        CANONICAL,
        landing.sign_receipt(landing.binding(old_companion_sha256="e" * 64)),
    )
    assert landing.issues() == [
        f"{CANONICAL} reviewed_replacement predecessor companion digest differs "
        f"from the bytes of {COMPANION} at the base"
    ]


def test_a_second_owner_of_the_primary_refuses(tmp_path, lane_on):
    """``persistent_issues``: the receipt calls it another module's manifest."""
    landing = Landing(tmp_path, ONE, kept={JURISDICTION})
    assert landing.issues() == [
        f"{CANONICAL} reviewed_replacement manifest {JURISDICTION} at an owner "
        "position now names this module or cannot be read"
    ]


def test_a_receipt_for_another_validated_tree_refuses(tmp_path, lane_on):
    """``installation_issues``: validation read another candidate tree."""
    landing = Landing(tmp_path, ONE)
    whole = landing.whole_tree(
        candidate_read_set={**landing.read_set(landing.candidate), "sha256": "e" * 64}
    )
    landing.put(
        CANONICAL, landing.sign_receipt(landing.binding(cross_jurisdiction=whole))
    )
    assert landing.issues() == [
        f"{CANONICAL} reviewed_replacement head differs from the validated "
        "candidate tree outside the install paths"
    ]


def test_a_relabelled_pinner_owner_refuses_while_f5_is_off(
    tmp_path, lane_on, monkeypatch
):
    """``pin_refresh_base_issues``: the receipt and the refresh both call the
    manual owner generated, which would pass the owner decision."""
    path = receipt.owner_layout_paths(CO)[1]
    landing = Landing(tmp_path, ONE, classes={path: pc.OWNER_GENERATED})
    monkeypatch.setattr(*F5, False)
    assert landing.issues() == [
        f"{canonical(CO)} pin refresh records owner class generated for {path}, "
        "whose base bytes are not-generated"
    ]


def test_a_second_owner_of_a_pinner_refuses(tmp_path, lane_on):
    """``pin_refresh_persistent_issues``: the kept manifest names the pinner."""
    kept = receipt.owner_layout_paths(US)[1]
    pinners = {US: (*THREE[US][:3], {0: "openai", 1: "manual"})}
    landing = Landing(tmp_path, pinners, kept={kept})
    assert landing.issues() == [
        f"{canonical(US)} pin refresh leaves owner {kept} of {US} in the head"
    ]


def test_a_refresh_of_another_pull_request_refuses(tmp_path, lane_on):
    """``pin_refresh_receipt_issues``: signed, and right but for the PR."""
    landing = Landing(tmp_path, ONE)
    landing.put(canonical(CO), landing.refresh(CO, pr=43))
    assert landing.issues() == [
        f"{canonical(CO)} pin refresh is not listed, with the same digests and "
        f"rewrites, in the replacement receipt at {CANONICAL}"
    ]


def test_a_pinner_outside_the_rulespec_roots_refuses(tmp_path, lane_on):
    """The path rule that every ordinary promotion has."""
    path = "us/notes/7/pinner.yaml"
    landing = Landing(tmp_path, {path: ONE[CO]})
    landing.refused(f"cascade path {path} is not a canonical RuleSpec YAML path")


# --- Known bad: a change that is not one of a regular file ----------------------------


def test_a_mode_change_of_an_unnamed_file_refuses(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE)
    (landing.repo / IMPORTED).chmod(0o755)
    landing.refused(
        f"cascade publication changes {IMPORTED} as something else than a file"
    )


def test_a_mode_change_in_the_candidate_refuses(tmp_path, lane_on):
    landing = Landing(tmp_path, ONE, executable=IMPORTED)
    landing.refused(
        f"cascade candidate changes {IMPORTED} as something else than a file"
    )


@pytest.mark.parametrize(
    ("old", "new", "status"),
    [
        ("100644", "100755", "M"),
        ("100755", "100644", "M"),
        ("100644", "120000", "T"),
        ("000000", "120000", "A"),
        ("000000", "100755", "A"),
        ("000000", "160000", "A"),
        ("100755", "000000", "D"),
        ("120000", "000000", "D"),
        ("000000", "000000", "U"),
    ],
)
def test_the_change_set_holds_regular_files_only(old, new, status):
    def raw(*change: str) -> bytes:
        before, after, how = change
        return f":{before} {after} {'a' * 40} {'b' * 40} {how}\0a/b.json\0".encode()

    assert helper._regular_change_set(raw("100644", "100644", "M"), label="x") == {
        "a/b.json": "M"
    }
    with pytest.raises(ValueError, match="x changes a/b.json as something else"):
        helper._regular_change_set(raw(old, new, status), label="x")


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
    # Without the field there is no pinner; an empty field is not a cascade.
    plain = {**landing.receipt[receipt.BINDING_FIELD], "pin_cascade": None}
    with pytest.raises(pc.PinCascadeError, match="holds no pin cascade"):
        pc.publication_set(plain)
    del plain["pin_cascade"]
    publication = pc.publication_set(plain)
    assert publication.installed == {CANONICAL: "M", JURISDICTION: "D"}
    assert publication.candidate == {PRIMARY: "M", COMPANION: "M"}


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
        ("changed-after-signing", "has an invalid encoder apply manifest signature"),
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
    assert issues == [f"{path} {message}"]


def _reader_values(monkeypatch, *, owner_decision: bool) -> None:
    """The shipped readers with the writer off; F5 with either value."""
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", False)
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    monkeypatch.setattr(pc, "PIN_CASCADE_ENABLED", True)
    monkeypatch.setattr(*F5, owner_decision)


@pytest.mark.parametrize("owner_decision", [True, False])
@pytest.mark.parametrize(
    ("defect", "message"),
    [
        (None, None),
        ("unsigned", "is missing an encoder apply manifest signature"),
        ("another-identity", "uses an unknown encoder apply manifest signing key"),
        ("changed-after-signing", "has an invalid encoder apply manifest signature"),
        ("another-path", f"not at the canonical owner path of {CO}"),
    ],
)
def test_with_the_writer_off_the_readers_admit_only_a_signed_refresh_at_its_path(
    tmp_path, lane_on, monkeypatch, defect, message, owner_decision
):
    """The values that this encoder ships: readers on, writer off."""
    landing = Landing(tmp_path, ONE)
    path, payload = canonical(CO), landing.refreshes[CO]
    if defect == "unsigned":
        payload = {key: value for key, value in payload.items() if key != "signature"}
    elif defect == "another-identity":
        payload = landing.refresh(CO, broker=_another_broker())
    elif defect == "changed-after-signing":
        payload = {**payload, "run_id": "54321"}
    elif defect == "another-path":
        path = canonical(IMPORTED)
    landing.put(path, payload)
    _reader_values(monkeypatch, owner_decision=owner_decision)
    # The fixture's encoder commit is in no history; another test's subject.
    monkeypatch.setattr(cli, "_encoder_producer_admission_issue", lambda *_a: None)
    loaded, _prefix, _digest, issues = (
        cli._load_verified_applied_encoding_manifest_payload(
            landing.repo,
            path,
            roots=ROOTS,
            signing_broker=TEST_APPLY_SIGNING_BROKER,
            expected_waiver_set_sha256="c" * 64,
        )
    )
    if message is None:
        assert loaded == payload and issues == []
    else:
        assert loaded is None
        assert any(message in str(issue) for issue in issues), issues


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
    ],
)
def test_a_change_without_a_receipt_takes_todays_path(tmp_path, payload):
    assert (
        helper._authorized_cascade_paths(tmp_path, {PurePosixPath(CANONICAL): payload})
        is None
    )


# --- A replacement without a cascade ------------------------------------------------
#
# Nothing pins the primary, so its receipt has no ``pin_cascade``. The paths are real
# files of rulespec-us, one for each set of places where the owner manifest of a signed
# file stands today; every byte is made up.

COLORADO = "us-co/regulations/10-ccr-2506-1/4.407.5.yaml"
# Another module, with an owner in each of the three layouts.
OTHER = "us-co/regulations/10-ccr-2506-1/4.401.yaml"
OTHER_OWNERS = receipt.owner_layout_paths(OTHER)
REAL_PLACES = {
    "canonical": ("us-wa/policies/cms/washington-chip-eligibility.yaml", (0,)),
    "jurisdiction": (COLORADO, (1,)),
    "historical-root": ("us/statutes/26/3134/b.yaml", (2,)),
    "canonical-and-jurisdiction": (
        "us-in/policies/fssa/medicaid-policy-manual/chapter-5000/5005/05/00.yaml",
        (0, 1),
    ),
    "canonical-and-historical-root": ("us/statutes/26/21.yaml", (0, 2)),
    "jurisdiction-and-historical-root": ("us/statutes/26/32/c/2.yaml", (1, 2)),
    "no-owner": ("us/policies/usitc/us-tariff-duty/lines/generated/ch32.yaml", ()),
}


class Plain(receipt_case.Replacement):
    """A checkout after the signing run installed a replacement that nothing pins.

    The base holds ``module`` with an owner in each of ``layouts``, and ``OTHER``
    with one in every layout. ``base`` and ``extra`` are further files of the base
    and of the candidate (None deletes one). The shared receipt fixture reads its
    module from constants, which are set here for the one test.
    """

    def __init__(
        self,
        tmp_path,
        monkeypatch,
        module=COLORADO,
        layouts=(1,),
        *,
        base=None,
        extra=None,
    ):
        self.module, companion = module, receipt.companion_path(module)
        self.places = receipt.owner_layout_paths(module)
        for name, value in {
            "PRIMARY": module,
            "COMPANION": companion,
            "CANONICAL": self.places[0],
        }.items():
            monkeypatch.setattr(receipt_case, name, value)
        self.repo = tmp_path / "rulespec-us"
        self.repo.mkdir()
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "Test User")
        self.owners = {
            self.places[index]: owner(module, "manual", index) for index in layouts
        }
        self.old = {module: pc_case.primary(), companion: b"[]  # old\n"}
        self.new = {module: pc_case.metadata_only(), companion: b"[]  # new\n"}
        self.files = {
            **self.old,
            **self.owners,
            OTHER: b"format: rulespec/v1\nrules: []\n",
            **{
                path: owner(OTHER, "manual", index)
                for index, path in enumerate(OTHER_OWNERS)
            },
            **(base or {}),
        }
        self.write_all(self.files)
        self.base = self.commit("base")
        self.write_all({**self.new, **(extra or {})})
        self.candidate = self.commit("candidate")

    def write_all(self, files: dict) -> None:
        for path, raw in files.items():
            if raw is None:
                (self.repo / path).unlink()
            else:
                self.write(path, raw)

    def put(self, path: str, payload: dict) -> None:
        self.write(path, receipt_case.owner_bytes(payload))

    def ordinary(self) -> dict:
        """The manifest of an ordinary promotion of the same two files."""
        payload = self.payload()
        for field in (receipt.BINDING_FIELD, cli.REPLACEMENT_REVIEW_FIELD):
            del payload[field]
        return payload

    def installed(self) -> dict[str, str]:
        """What the receipt lets the signing run change."""
        others = self.owners.keys() - {self.places[0]}
        return {
            self.places[0]: "M" if self.places[0] in self.owners else "A",
            **dict.fromkeys(others, "D"),
        }

    staged = Landing.staged

    def refused(self, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            helper.stage_authorized_changes(self.repo)
        assert self.staged() == {}


@pytest.mark.parametrize("place", REAL_PLACES)
def test_a_replacement_publishes_its_owners_in_every_real_place(
    tmp_path, monkeypatch, lane_on, place
):
    module, layouts = REAL_PLACES[place]
    case = Plain(tmp_path, monkeypatch, module, layouts)
    case.install(case.payload())
    # The guard, which runs first, accepts the same checkout.
    assert case.guard() == []
    publication = helper.verify_cascade_publication(
        case.repo,
        PurePosixPath(case.places[0]),
        candidate_commit=case.candidate,
        rulespec_path=module,
    )
    assert dict(publication.installed) == case.installed()
    assert dict(publication.candidate) == dict.fromkeys(case.new, "M")
    assert dict(publication.owners) == {}
    helper.stage_authorized_changes(case.repo)
    assert case.staged() == case.installed()


@pytest.mark.parametrize("place", REAL_PLACES)
def test_any_receipt_refuses_while_a_switch_is_off(
    tmp_path, monkeypatch, lane_on, place
):
    case = Plain(tmp_path, monkeypatch, *REAL_PLACES[place])
    case.install(case.payload())
    for switch in SWITCHES:
        with monkeypatch.context() as off:
            off.setattr(*switch, False)
            case.refused("switched off")


@pytest.mark.parametrize("layouts", [(0,), (1,)], ids=["canonical", "jurisdiction"])
def test_two_receipts_refuse(tmp_path, monkeypatch, lane_on, layouts):
    case = Plain(tmp_path, monkeypatch, layouts=layouts)
    case.install(case.payload())
    case.put(OTHER_OWNERS[0], case.payload())
    case.refused("exactly one replacement receipt")


@pytest.mark.parametrize("path", OTHER_OWNERS, ids=receipt.LAYOUTS)
def test_a_deleted_owner_of_another_module_refuses(
    tmp_path, monkeypatch, lane_on, path
):
    case = Plain(tmp_path, monkeypatch)
    case.install(case.payload())
    (case.repo / path).unlink()
    case.refused(f"the publication has {path} deleted, {UNNAMED}")


def test_a_deleted_owner_that_the_receipt_leaves_out_refuses(
    tmp_path, monkeypatch, lane_on
):
    """The receipt names one of the two old owners; the run deleted both."""
    case = Plain(tmp_path, monkeypatch, layouts=(1, 2))
    census = case.binding()["predecessor"]["superseded_manifests"]
    named = [item for item in census if item["path"] == case.places[1]]
    assert len(census) == 2 and len(named) == 1
    case.install(case.payload(case.binding(superseded_manifests=named)))
    case.refused(f"the publication has {case.places[2]} deleted, {UNNAMED}")


@pytest.mark.parametrize(
    "place",
    [name for name, (_, layouts) in REAL_PLACES.items() if max(layouts, default=0)],
)
def test_a_named_owner_that_is_still_there_refuses(
    tmp_path, monkeypatch, lane_on, place
):
    case = Plain(tmp_path, monkeypatch, *REAL_PLACES[place])
    case.install(case.payload())
    for path in case.owners.keys() - {case.places[0]}:
        case.write(path, case.owners[path])
        case.refused(f"the publication does not have {path} deleted")
        case.put(path, case.ordinary())
        case.refused(f"{path} changed, but the signed receipt names it deleted")
        (case.repo / path).unlink()
    helper.stage_authorized_changes(case.repo)


@pytest.mark.parametrize("path", OTHER_OWNERS, ids=receipt.LAYOUTS)
def test_a_deleted_owner_next_to_an_ordinary_promotion_refuses(
    tmp_path, monkeypatch, lane_on, path
):
    case = Plain(tmp_path, monkeypatch, layouts=())
    case.put(case.places[0], case.ordinary())
    assert helper.authorized_changed_paths(case.repo) == {PurePosixPath(case.places[0])}
    (case.repo / path).unlink()
    case.refused("deleted manifests require exactly one receipt-linked legacy")


def test_an_ordinary_promotion_next_to_a_replacement_refuses(
    tmp_path, monkeypatch, lane_on
):
    case = Plain(tmp_path, monkeypatch)
    case.install(case.payload())
    case.put(OTHER_OWNERS[0], case.ordinary())
    case.refused(f"the publication has {OTHER_OWNERS[0]} changed, {UNNAMED}")


PLAIN_DEFECTS = {
    "a module is changed": (_write(OTHER, b"rules: []\n"), f"{OTHER} changed"),
    "a file is added": (_write("notes.txt", b"x\n"), "notes.txt added"),
    "the primary is edited after signing": (
        lambda case: case.write(COLORADO, case.read(COLORADO) + b"# edited\n"),
        f"{COLORADO} changed",
    ),
    "the derived index is changed after signing": (
        _write(INDEX, b'{"a": 1}\n'),
        f"{INDEX} changed",
    ),
}


@pytest.mark.parametrize("defect", PLAIN_DEFECTS)
def test_a_checkout_that_differs_from_a_plain_receipt_refuses(
    tmp_path, monkeypatch, lane_on, defect
):
    change, match = PLAIN_DEFECTS[defect]
    case = Plain(tmp_path, monkeypatch, base={INDEX: b"{}\n"})
    case.install(case.payload())
    change(case)
    case.refused(f"the publication has {match}, {UNNAMED}")


@pytest.mark.parametrize("before", [None, b"{}\n"], ids=["added", "modified"])
def test_a_candidate_without_a_cascade_may_change_the_derived_index(
    tmp_path, monkeypatch, lane_on, before
):
    """The admission permits it, and the receipt binds the bytes: a refusal here
    would come only after the signature."""
    base = {} if before is None else {INDEX: before}
    case = Plain(tmp_path, monkeypatch, base=base, extra={INDEX: b'{"a": 1}\n'})
    case.install(case.payload())
    helper.stage_authorized_changes(case.repo)
    assert case.staged() == case.installed()


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({INDEX: None}, f"{INDEX} deleted"),
        ({OTHER: b"rules: []\n"}, f"{OTHER} changed"),
        ({OTHER_OWNERS[1]: None}, f"{OTHER_OWNERS[1]} deleted"),
    ],
    ids=["deleted-index", "changed-module", "deleted-owner"],
)
def test_a_candidate_with_an_unnamed_change_and_a_plain_receipt_refuses(
    tmp_path, monkeypatch, lane_on, extra, match
):
    case = Plain(tmp_path, monkeypatch, base={INDEX: b"{}\n"}, extra=extra)
    case.install(case.payload())
    case.refused(f"the candidate has {match}, {UNNAMED}")


def test_a_pin_of_the_old_bytes_refuses_a_plain_receipt(tmp_path, monkeypatch, lane_on):
    pins = [(f"{reference(COLORADO)}#{STALE_NAME}", pc_case.pin(pc_case.primary()))]
    case = Plain(tmp_path, monkeypatch, base={BYSTANDER: _bystander(pins)})
    case.install(case.payload())
    case.refused(f"{BYSTANDER} still pins the old bytes of {COLORADO}")


@pytest.mark.parametrize("value", [None, [], {}, {"pin_cascade": None}])
def test_a_malformed_receipt_never_takes_the_ordinary_path(
    tmp_path, monkeypatch, lane_on, value
):
    case = Plain(tmp_path, monkeypatch, layouts=(0,))
    case.put(case.places[0], {**case.ordinary(), receipt.BINDING_FIELD: value})
    case.refused("reviewed_replacement")


def test_a_receipt_on_another_tool_refuses(tmp_path, monkeypatch, lane_on):
    case = Plain(tmp_path, monkeypatch, layouts=(0,))
    tool = {"tool": helper.MODEL_APPLY_TOOL, "backend": "codex"}
    case.install({**case.payload(), **tool})
    case.refused("reviewed_replacement is on another tool")


def test_a_plain_receipt_for_another_candidate_commit_refuses(
    tmp_path, monkeypatch, lane_on
):
    case = Plain(tmp_path, monkeypatch)
    git(case.repo, "commit", "--allow-empty", "-q", "-m", "another head")
    case.install(case.payload())
    case.refused("the receipt is for another candidate than")


# An ordinary promotion of one module: its manifest, its owners that are deleted and
# whether it is edited after that.
ORDINARY_MANIFESTS = {
    "none": None,
    "reviewed-candidate": {"tool": helper.REVIEWED_CANDIDATE_TOOL},
    "another-head": {
        "tool": helper.REVIEWED_CANDIDATE_TOOL,
        "reviewed_rulespec_ref": "d" * 40,
    },
    "model": {"tool": helper.MODEL_APPLY_TOOL, "backend": "codex"},
    "unknown-backend": {"tool": helper.MODEL_APPLY_TOOL, "backend": "manual"},
    "legacy-replacement": {"tool": helper.LEGACY_REPLACEMENT_TOOL},
    "nested-receipt": {
        "tool": helper.REVIEWED_CANDIDATE_TOOL,
        "prior_manifest": {receipt.BINDING_FIELD: {"rulespec_path": PRIMARY}},
    },
    "older-schema": {"schema_version": "axiom-encode/applied-rulespec/v1"},
}
ORDINARY = st.fixed_dictionaries(
    {
        "manifest": st.sampled_from(sorted(ORDINARY_MANIFESTS)),
        "deleted": st.sets(st.integers(0, 2), max_size=1),
        "edited": st.booleans(),
    }
)


@pytest.fixture(scope="module")
def ordinary_repo(tmp_path_factory):
    """A checkout of three modules, each with an owner in the two older layouts."""
    repo = tmp_path_factory.mktemp("ordinary") / "rulespec-us"
    for module in (COLORADO, OTHER, IMPORTED):
        for path, raw in {
            module: b"format: rulespec/v1\nrules: []\n",
            **{
                path: owner(module, "manual", index)
                for index, path in enumerate(receipt.owner_layout_paths(module))
                if index
            },
        }.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_bytes(raw)
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", "-A")
    git(
        repo,
        "-c",
        "user.email=t@example.com",
        "-c",
        "user.name=T",
        "commit",
        "-qm",
        "c",
    )
    return repo


@settings(max_examples=40, deadline=None)
@given(
    changes=st.lists(ORDINARY, min_size=1, max_size=3),
    untracked=st.booleans(),
    lane=st.booleans(),
)
@example(
    changes=[{"manifest": "reviewed-candidate", "deleted": set(), "edited": False}],
    untracked=False,
    lane=True,
)
@example(
    changes=[{"manifest": "model", "deleted": {1}, "edited": True}],
    untracked=False,
    lane=True,
)
def test_without_a_receipt_nothing_changes(ordinary_repo, changes, untracked, lane):
    """With and without the receipt check, a change set that holds no receipt and no
    pin refresh gives the same paths or the same refusal, with the lane on or off."""
    repo = ordinary_repo
    git(repo, "reset", "-q", "--hard")
    git(repo, "clean", "-fdq")
    head = git(repo, "rev-parse", "HEAD")
    for module, change in zip((COLORADO, OTHER, IMPORTED), changes, strict=False):
        places = receipt.owner_layout_paths(module)
        if change["edited"]:
            (repo / module).write_bytes(b"format: rulespec/v1\nrules: []\n# new\n")
        manifest = ORDINARY_MANIFESTS[change["manifest"]]
        if manifest is not None:
            applied = {"path": module, "sha256": sha((repo / module).read_bytes())}
            payload = {
                "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
                "reviewed_rulespec_ref": head,
                "applied_files": [applied],
                **manifest,
            }
            (repo / places[0]).parent.mkdir(parents=True, exist_ok=True)
            (repo / places[0]).write_bytes(receipt_case.owner_bytes(payload))
        for index in change["deleted"]:
            (repo / places[index]).unlink(missing_ok=True)
    if untracked:
        (repo / "notes.txt").write_text("x\n")

    def outcome():
        try:
            return helper.authorized_changed_paths(repo)
        except ValueError as refusal:
            return str(refusal)

    with pytest.MonkeyPatch.context() as patch:
        for switch in SWITCHES:
            patch.setattr(*switch, lane)
        with_check = outcome()
        patch.setattr(helper, "_authorized_cascade_paths", lambda *_arguments: None)
        assert with_check == outcome()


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
CASCADE_OFF = CASCADE_ON.replace(
    "PIN_CASCADE_ENABLED = True", "PIN_CASCADE_ENABLED = False"
)
F5_OFF = F5_ON.replace("True", "False")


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
        (CASCADE_OFF + F5_ON, None, "switched off"),
        (CASCADE_ON + F5_OFF, None, "owner class is not-generated"),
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
