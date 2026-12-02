"""The signed receipt of a reviewed same-path replacement and its readers.

Slice 3 of the reviewed replacement lane. The receipt is a signed field of
the reviewed-candidate v5 manifest; ``REVIEWED_REPLACEMENT_RECEIPT_ENABLED``
is off, and with it off every reader result is the one it gives today.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

import axiom_encode.cli as cli
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_receipt as receipt
from tests.test_cli import TEST_APPLY_SIGNING_BROKER

PRIMARY = "us-az/policies/des/faa5/expanded.yaml"
COMPANION = "us-az/policies/des/faa5/expanded.test.yaml"
CANONICAL, JURISDICTION, HISTORICAL = receipt.owner_layout_paths(PRIMARY)
DEPENDENT = "us-az/policies/des/faa5/benefit.yaml"
ROOTS = tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS))
GIT_ENV = {
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
}

# Owner manifests of every predecessor class the census must treat as
# evidence. Their content is never trusted, only bound by digest.
V5_OWNER = {
    "schema_version": "axiom-encode/applied-rulespec/v5",
    "tool": "axiom-encode promote-reviewed-candidate",
    "signature": {"algorithm": "ed25519-domain-v1", "value": "x"},
}
V1_MANUAL = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "tool": "axiom-encode sign-applied-files",
    "backend": "manual",
    "runner": "manual-attestation",
}
V1_GENERATED = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "tool": "axiom-encode encode --apply",
    "backend": "openai",
}
DETERMINISTIC_REPAIR = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "runner": "deterministic-repair",
}
SITUATIONS = {
    "verified-v5": {CANONICAL: V5_OWNER},
    "v1-manual": {JURISDICTION: V1_MANUAL},
    "v1-generated": {CANONICAL: V1_GENERATED},
    "deterministic-repair": {HISTORICAL: DETERMINISTIC_REPAIR},
    "two-owners": {CANONICAL: V1_GENERATED, JURISDICTION: V1_MANUAL},
    "no-owner": {},
}


@pytest.fixture
def switch_on(monkeypatch):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **GIT_ENV},
    ).stdout.strip()


def dependent_module(*names: str, rules: str = "rules: []\n") -> bytes:
    """A module that imports the primary (whole, or the named rules)."""
    target = "us-az:policies/des/faa5/expanded"
    imports = [f"{target}#{name}" for name in names] or [target]
    return (
        "format: rulespec/v1\nimports:\n"
        + "".join(f"  - {item}\n" for item in imports)
        + rules
    ).encode()


def owner_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


class Replacement:
    """A rulespec-us repository: a base on main and a replacement head.

    The base holds the old primary, companion, a dependent and the owner
    manifests of one situation. The candidate commit changes the primary and
    the companion. The working tree then holds what the signing run installs:
    the new canonical manifest with its receipt, and every other superseded
    owner deleted.
    """

    def __init__(self, tmp_path: Path, situation: str, extra_base: dict | None = None):
        self.repo = tmp_path / "rulespec-us"
        self.repo.mkdir()
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "Test User")
        self.owners = {
            path: owner_bytes(payload)
            for path, payload in SITUATIONS[situation].items()
        }
        self.write(PRIMARY, b"format: rulespec/v1\nrules: []\n# old\n")
        self.write(COMPANION, b"[]  # old\n")
        self.write(DEPENDENT, dependent_module())
        for path, raw in self.owners.items():
            self.write(path, raw)
        for path, raw in (extra_base or {}).items():
            self.write(path, raw)
        self.base = self.commit("base")
        self.old = {PRIMARY: self.read(PRIMARY), COMPANION: self.read(COMPANION)}
        self.write(PRIMARY, b"format: rulespec/v1\nrules: []\n# new\n")
        self.write(COMPANION, b"[]  # new\n")
        self.candidate = self.commit("candidate")
        self.new = {PRIMARY: self.read(PRIMARY), COMPANION: self.read(COMPANION)}

    def write(self, path: str, raw: bytes) -> None:
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        target.chmod(0o644)

    def read(self, path: str) -> bytes:
        return (self.repo / path).read_bytes()

    def commit(self, message: str) -> str:
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", message)
        return git(self.repo, "rev-parse", "HEAD")

    def binding(self, **overrides) -> dict:
        values = dict(
            repository="TheAxiomFoundation/rulespec-us",
            pr=42,
            base_commit=self.base,
            candidate_commit=self.candidate,
            rulespec_path=PRIMARY,
            old_primary_sha256=sha(self.old[PRIMARY]),
            old_companion_sha256=sha(self.old[COMPANION]),
            new_primary_sha256=sha(self.new[PRIMARY]),
            new_companion_sha256=sha(self.new[COMPANION]),
            superseded_manifests=[
                {
                    "path": path,
                    "sha256": sha(raw),
                    "layout": receipt.LAYOUTS[
                        receipt.owner_layout_paths(PRIMARY).index(path)
                    ],
                    "evidence": receipt.evidence_label(raw),
                }
                for path, raw in self.owners.items()
            ],
            admission_record_sha256="1" * 64,
            replacement_check_report_sha256="2" * 64,
            declared_changes_sha256=None,
            removed_exports=[],
            dependents=[
                {
                    "path": DEPENDENT,
                    "sha256": sha(self.read(DEPENDENT)),
                    "kind": "importer",
                    "companion_sha256": None,
                }
            ],
            generator={"identity": "codex:gpt-5", "evidence_sha256": "3" * 64},
            axiom_encode_version="0.2.9999",
            axiom_encode_commit="b" * 40,
        )
        values.update(overrides)
        return receipt.build_binding(**values)

    def payload(self, binding: dict | None = None) -> dict:
        payload = {
            "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
            "generated_at": "2026-01-02T03:04:05+00:00",
            "tool": cli.APPLIED_ENCODING_REVIEWED_CANDIDATE_TOOL,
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
            "citation": "us-az/manual/des/faa5/block-4",
            "reviewed_rulespec_ref": self.candidate,
            "validation_waiver_set_sha256": "c" * 64,
            "applied_files": [
                {"path": PRIMARY, "sha256": sha(self.new[PRIMARY])},
                {"path": COMPANION, "sha256": sha(self.new[COMPANION])},
            ],
            "source_attestation": {},
            "validation_execution": {},
            receipt.BINDING_FIELD: binding if binding is not None else self.binding(),
        }
        cli._sign_applied_encoding_manifest(payload, TEST_APPLY_SIGNING_BROKER)
        return payload

    def install(self, payload: dict, *, keep: tuple[str, ...] = ()) -> None:
        """What the signing run installs: the manifest, owners deleted."""
        for path in self.owners:
            if path != CANONICAL and path not in keep:
                (self.repo / path).unlink()
        self.write(CANONICAL, owner_bytes(payload))

    def changed(self) -> list[str]:
        return sorted(
            {PRIMARY, COMPANION, CANONICAL}
            | {path for path in self.owners if path != CANONICAL}
        )

    def guard(self, base_ref: str | None = None) -> list[str]:
        return cli._guard_reviewed_replacement_issues(
            self.repo,
            changed=self.changed(),
            base_ref=self.base if base_ref is None else base_ref,
            head_ref="HEAD",
            base_tree_cache={},
            roots=ROOTS,
        )


# --- The switch ---------------------------------------------------------------


def test_the_switch_is_off_and_pinned():
    assert receipt.REVIEWED_REPLACEMENT_RECEIPT_ENABLED is False
    assert receipt.enabled() is False
    with pytest.raises(receipt.ReceiptError, match="switched off"):
        receipt.binding_issues({}, manifest_label="m", manifest_path="m")


@pytest.mark.parametrize("value", [1, "True", None, False])
def test_only_exact_true_turns_it_on(monkeypatch, value):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", value)
    assert receipt.enabled() is False


def test_tool_and_layouts_equal_the_existing_readers():
    assert receipt.TOOL == cli.APPLIED_ENCODING_REVIEWED_CANDIDATE_TOOL
    assert receipt.MANIFEST_DIR == cli.APPLIED_ENCODING_MANIFEST_DIR.as_posix()
    for primary in (PRIMARY, "us/statutes/7/2015/f.yaml", "nz/acts/a/b/c.yaml"):
        assert receipt.owner_layout_paths(
            primary
        ) == admission._owner_manifest_candidates(primary)
        assert receipt.owner_layout_paths(primary)[0] == (
            cli._applied_encoding_manifest_path(Path(primary)).as_posix()
        )


# --- Readers with the switch off: today's result -----------------------------


def test_switch_off_schema_refuses_with_the_existing_error(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    receipt.REVIEWED_REPLACEMENT_RECEIPT_ENABLED = False  # monkeypatch restores
    off = cli._applied_manifest_exact_schema_issues(payload, manifest_label="m")
    other = dict(payload)
    other["unrelated_field"] = other.pop(receipt.BINDING_FIELD)
    baseline = cli._applied_manifest_exact_schema_issues(other, manifest_label="m")
    assert off == [
        issue.replace("unrelated_field", receipt.BINDING_FIELD) for issue in baseline
    ]
    assert "unsupported reviewed_replacement" in off[0]


def test_switch_on_schema_admits_the_field(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    assert cli._applied_manifest_exact_schema_issues(payload, manifest_label="m") == []
    without = dict(payload)
    del without[receipt.BINDING_FIELD]
    assert cli._applied_manifest_exact_schema_issues(without, manifest_label="m") == []
    # The field is admitted only on the reviewed-candidate contract.
    model = dict(payload, backend="openai", tool=cli.APPLIED_ENCODING_MODEL_TOOL)
    assert cli._applied_manifest_exact_schema_issues(model, manifest_label="m")


def test_signature_covers_the_receipt(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    assert cli._applied_manifest_exact_schema_issues(payload, manifest_label="m") == []
    assert not cli._applied_encoding_manifest_signature_issue(
        payload, TEST_APPLY_SIGNING_BROKER
    )
    tampered = copy.deepcopy(payload)
    tampered[receipt.BINDING_FIELD]["predecessor"]["superseded_manifests"] = []
    assert cli._applied_encoding_manifest_signature_issue(
        tampered, TEST_APPLY_SIGNING_BROKER
    )


# --- The guard: valid replacement for every predecessor situation ------------


@pytest.mark.parametrize("situation", sorted(SITUATIONS))
def test_valid_replacement_passes_for_every_predecessor(tmp_path, switch_on, situation):
    case = Replacement(tmp_path, situation)
    case.install(case.payload())
    assert case.guard() == []
    # Full-tree mode on protected main: no base, no changed paths. The
    # receipt is found in the manifest inventory and its persistent
    # invariants hold.
    assert (
        cli._guard_reviewed_replacement_issues(
            case.repo,
            changed=[],
            base_ref=None,
            head_ref="HEAD",
            base_tree_cache={},
            roots=ROOTS,
        )
        == []
    )


def test_owner_left_behind_in_another_layout_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "two-owners")
    case.install(case.payload(), keep=(JURISDICTION,))
    issues = case.guard()
    assert any(f"leaves superseded owner {JURISDICTION}" in i for i in issues), issues
    # Even when that owner is not among the changed paths (PR-mode blind spot).
    issues = cli._guard_reviewed_replacement_issues(
        case.repo,
        changed=[PRIMARY, COMPANION, CANONICAL],
        base_ref=case.base,
        head_ref="HEAD",
        base_tree_cache={},
        roots=ROOTS,
    )
    assert any(f"leaves superseded owner {JURISDICTION}" in i for i in issues), issues


def test_unrecorded_owner_at_base_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "two-owners")
    binding = case.binding()
    binding["predecessor"]["superseded_manifests"] = [
        owner
        for owner in binding["predecessor"]["superseded_manifests"]
        if owner["path"] == CANONICAL
    ]
    case.install(case.payload(binding))
    issues = case.guard()
    assert any(f"unrecorded {JURISDICTION}" in i for i in issues), issues


def test_new_owner_layout_added_in_head_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "no-owner")
    case.install(case.payload())
    case.write(HISTORICAL, b"{}\n")
    assert any("leaves superseded owner" in i for i in case.guard())


@pytest.mark.parametrize("which", ["primary", "companion", "owner"])
def test_wrong_predecessor_digest_refuses(tmp_path, switch_on, which):
    case = Replacement(tmp_path, "v1-manual")
    binding = case.binding()
    if which == "owner":
        binding["predecessor"]["superseded_manifests"][0]["sha256"] = "9" * 64
        expected = "changed " + JURISDICTION
    else:
        binding["predecessor"][f"{which}_sha256"] = "9" * 64
        expected = f"predecessor {which} digest differs"
    case.install(case.payload(binding))
    assert any(expected in issue for issue in case.guard())


def test_companion_absence_is_bound_too(tmp_path, switch_on):
    case = Replacement(tmp_path, "no-owner")
    # A null old companion digest says the companion is new; the base has one.
    case.install(case.payload(case.binding(old_companion_sha256=None)))
    assert any("predecessor companion digest differs" in i for i in case.guard())


def test_stale_base_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    # A base that is not an ancestor of the guard's base: a side branch.
    git(case.repo, "checkout", "-q", "-b", "side", case.base)
    case.write("us-az/other.txt", b"x\n")
    side = case.commit("side")
    git(case.repo, "checkout", "-q", "main")
    case.install(case.payload(case.binding(base_commit=side)))
    assert any("base is stale" in issue for issue in case.guard())


def test_main_moved_without_touching_the_predecessor_passes(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    git(case.repo, "checkout", "-q", "-b", "queue", case.base)
    case.write("us-az/unrelated.txt", b"x\n")
    moved = case.commit("unrelated main change")
    git(case.repo, "checkout", "-q", "main")
    case.install(case.payload())
    assert case.guard(base_ref=moved) == []


def test_main_moved_and_changed_the_predecessor_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    git(case.repo, "checkout", "-q", "-b", "queue", case.base)
    case.write(PRIMARY, b"format: rulespec/v1\nrules: []\n# other\n")
    moved = case.commit("another change of the predecessor")
    git(case.repo, "checkout", "-q", "main")
    case.install(case.payload())
    assert any("predecessor primary" in i for i in case.guard(base_ref=moved))


@pytest.mark.parametrize("which", [PRIMARY, COMPANION])
def test_candidate_modified_after_admission_refuses(tmp_path, switch_on, which):
    case = Replacement(tmp_path, "v1-manual")
    binding = case.binding()
    key = "primary_sha256" if which == PRIMARY else "companion_sha256"
    binding["candidate"][key] = "8" * 64
    case.install(case.payload(binding))
    issues = case.guard()
    assert any("candidate digests differ from its applied files" in i for i in issues)


def test_dependent_changed_after_validation_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.write(DEPENDENT, b"format: rulespec/v1\nrules: []\n")
    assert any(f"dependent {DEPENDENT} changed" in i for i in case.guard())


def test_receipt_candidate_other_than_reviewed_ref_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    payload["reviewed_rulespec_ref"] = "f" * 40
    cli._sign_applied_encoding_manifest(payload, TEST_APPLY_SIGNING_BROKER)
    case.install(payload)
    assert any("differs from reviewed_rulespec_ref" in i for i in case.guard())


def test_receipt_off_the_canonical_path_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    assert receipt.binding_issues(
        payload, manifest_label="m", manifest_path=JURISDICTION
    ) == ["m reviewed_replacement is not at the canonical owner path of " + PRIMARY]


def test_validator_identity_must_be_the_signer(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    payload["axiom_encode_git"] = dict(payload["axiom_encode_git"], commit="a" * 40)
    assert any(
        "validator identity differs" in i
        for i in receipt.binding_issues(
            payload, manifest_label="m", manifest_path=CANONICAL
        )
    )
    with pytest.raises(receipt.ReceiptError, match="generator names the central"):
        case.binding(
            generator={"identity": "axiom-encode", "evidence_sha256": "3" * 64}
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: b.update(schema="other"),
        lambda b: b.update(extra=1),
        lambda b: b.update(pr=0),
        lambda b: b.update(base_commit="x"),
        lambda b: b["predecessor"].update(
            primary_sha256=b["candidate"]["primary_sha256"]
        ),
        lambda b: b["predecessor"]["superseded_manifests"].append(
            {
                "path": "elsewhere.json",
                "sha256": "1" * 64,
                "layout": "canonical",
                "evidence": "x",
            }
        ),
        lambda b: b["predecessor"]["superseded_manifests"].__setitem__(
            0, {**b["predecessor"]["superseded_manifests"][0], "layout": "canonical"}
        ),
        lambda b: b["replacement_check"].update(form="split_or_move"),
        lambda b: b["dependents"].append(dict(b["dependents"][0])),
        lambda b: b["dependents"][0].update(kind="other"),
    ],
)
def test_malformed_receipt_refuses(tmp_path, switch_on, mutate):
    case = Replacement(tmp_path, "v1-manual")
    binding = case.binding()
    mutate(binding)
    payload = case.payload(binding)
    assert receipt.binding_issues(payload, manifest_label="m", manifest_path=CANONICAL)


def test_superseded_claims_need_the_recorded_digest(tmp_path, switch_on):
    case = Replacement(tmp_path, "two-owners")
    payload = case.payload()
    owners = {
        o["path"]: o["sha256"]
        for o in payload[receipt.BINDING_FIELD]["predecessor"]["superseded_manifests"]
    }
    bases = {path: (digest, ["fails"]) for path, digest in owners.items()}
    assert receipt.superseded_claims(payload, bases) == sorted(owners)
    bases[JURISDICTION] = ("0" * 64, ["fails"])
    assert receipt.superseded_claims(payload, bases) == [CANONICAL]
    other_tool = dict(payload, tool=cli.APPLIED_ENCODING_MODEL_TOOL)
    assert receipt.superseded_claims(other_tool, bases) == []


# --- The guard entry points: switch off is today's behaviour -----------------


def _coverage(case: Replacement, payload: dict) -> list[str]:
    """``_guard_changed_manifest_coverage_issues`` with its heavy readers stubbed.

    Every base owner fails current verification (a replacement base); the
    head manifest verifies. Only the claimant table decides the result.
    """

    def verify(_repo, path, **_kwargs):
        assert path == CANONICAL
        return payload, "", sha(owner_bytes(payload)), []

    with (
        patch.object(
            cli,
            "_applied_encoding_manifest_verifier",
            return_value=TEST_APPLY_SIGNING_BROKER,
        ),
        patch.object(
            cli,
            "_guard_base_manifest_claims",
            return_value=(set(), ["base owner is not a v5 receipt"]),
        ),
        patch.object(
            cli, "_guard_head_manifest_inventory", return_value=([CANONICAL], [])
        ),
        patch.object(
            cli, "_load_verified_applied_encoding_manifest_payload", side_effect=verify
        ),
        patch.object(
            cli,
            "_load_applied_encoding_manifest_entries",
            return_value=(
                {
                    PRIMARY: {sha(case.new[PRIMARY])},
                    COMPANION: {sha(case.new[COMPANION])},
                },
                [],
            ),
        ),
        patch.object(cli, "_generated_provenance_gate_issues", return_value=[]),
    ):
        return cli._guard_changed_manifest_coverage_issues(
            case.repo,
            changed=case.changed(),
            base_ref=case.base,
            head_ref="HEAD",
            all_files=False,
            historical_verification=False,
            historical_head_ref="HEAD",
            retrospective=False,
            base_tree_cache={},
            roots=ROOTS,
            local_corpus_release=object(),
            expected_encoder_identity={},
            expected_waiver_set_sha256="c" * 64,
            expected_legacy_replacement_waiver_set_sha256="c" * 64,
            path_migration_receipt_proof_cache={},
        )


# A canonical-layout base owner that fails verification is a replacement base
# of the coverage reader; owners in the other layouts are not seen there at
# all (the receipt's base census and head check cover them).
@pytest.mark.parametrize("situation", ["v1-generated", "two-owners"])
def test_claimant_table_authenticates_superseded_owners_only_when_on(
    tmp_path, monkeypatch, situation
):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    case = Replacement(tmp_path, situation)
    payload = case.payload()
    case.install(payload)
    assert _coverage(case, payload) == []
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", False)
    off = _coverage(case, payload)
    assert off and set(off) == {"base owner is not a v5 receipt"}


def _gated_by_switch() -> list[str]:
    """Every use of the receipt module in ``cli`` outside its own functions.

    Returns the uses that are not inside an ``if`` (or the left operand of
    an ``and``) that calls ``_replacement_receipt.enabled()``. With the
    switch off none of them runs, so every reader result is today's.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(cli))
    own = {
        "_guard_reviewed_replacement_issues",
        "_cmd_promote_reviewed_replacement",
        "_materialize_reviewed_replacement_base",
    }
    ungated = []

    def calls_enabled(node) -> bool:
        return any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "enabled"
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "_replacement_receipt"
            for sub in ast.walk(node)
        )

    def visit(node, gated: bool, function: str | None):
        if isinstance(node, ast.FunctionDef) and function is None:
            function = node.name  # the outermost function
        if isinstance(node, ast.If) and calls_enabled(node.test):
            for child in node.body:
                visit(child, True, function)
            for child in node.orelse:
                visit(child, gated, function)
            visit(node.test, True, function)
            return
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "_replacement_receipt"
            and not gated
            and function not in own
        ):
            ungated.append(f"{function}:{node.lineno}")
        for child in ast.iter_child_nodes(node):
            visit(child, gated, function)

    visit(tree, False, None)
    return ungated


def test_every_cli_reader_change_is_behind_the_switch():
    assert _gated_by_switch() == []


def test_plain_reviewed_candidate_manifest_is_not_a_replacement(tmp_path, switch_on):
    case = Replacement(tmp_path, "no-owner")
    payload = case.payload()
    del payload[receipt.BINDING_FIELD]
    case.install(payload)
    assert case.guard() == []


# --- Review round 1: closure, persistent invariants, strict JSON -------------


def full_tree(case: Replacement) -> list[str]:
    """``guard-generated --all``: no base, no changed paths."""
    return cli._guard_reviewed_replacement_issues(
        case.repo,
        changed=[],
        base_ref=None,
        head_ref="HEAD",
        base_tree_cache={},
        roots=ROOTS,
    )


def test_full_tree_finds_a_restored_superseded_owner(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.commit("replacement merged")
    case.write(JURISDICTION, case.owners[JURISDICTION])
    assert any(f"leaves superseded owner {JURISDICTION}" in i for i in full_tree(case))


def test_full_tree_checks_the_signed_digests(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.write(PRIMARY, b"format: rulespec/v1\nrules: []\n# later\n")
    assert any(
        f"{PRIMARY} differs from its signed digest" in i for i in full_tree(case)
    )


def test_dependent_added_in_the_same_change_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.write("us-az/policies/des/faa5/other.yaml", dependent_module())
    issues = case.guard()
    assert any(
        "unrecorded us-az/policies/des/faa5/other.yaml (importer)" in i for i in issues
    ), issues


def test_transitive_dependent_is_part_of_the_closure(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.write(
        "us-tn/policies/r.yaml",
        b"format: rulespec/v1\nimports:\n  - us-az:policies/des/faa5/benefit\nrules: []\n",
    )
    issues = case.guard()
    assert any("unrecorded us-tn/policies/r.yaml (importer)" in i for i in issues)


def test_later_dependent_update_is_not_refused(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.commit("replacement merged")
    # A later reviewed change of the dependent: installation assertions do
    # not run for an unchanged receipt, and the persistent ones still hold.
    case.write(DEPENDENT, dependent_module(rules="rules: []\n# later\n"))
    assert full_tree(case) == []
    assert (
        cli._guard_reviewed_replacement_issues(
            case.repo,
            changed=[DEPENDENT],
            base_ref=case.commit("dependent update"),
            head_ref="HEAD",
            base_tree_cache={},
            roots=ROOTS,
        )
        == []
    )


def test_reader_of_a_removed_export_refuses_at_any_time(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload(case.binding(removed_exports=["limit"])))
    assert case.guard() == []
    case.commit("replacement merged")
    later = "us-az/policies/des/faa5/later.yaml"
    case.write(later, dependent_module("limit"))
    issues = full_tree(case)
    assert any(f"removed export limit, which {later} still read" in i for i in issues)
    # A whole-module import whose formula names it counts too.
    case.write(
        later,
        dependent_module(
            rules=(
                "rules:\n  - name: x\n    kind: derived\n    dtype: Rate\n"
                "    versions:\n      - effective_from: '0001-01-01'\n"
                "        formula: limit * 2\n"
            )
        ),
    )
    assert any("removed export limit" in i for i in full_tree(case))


def test_removed_export_defined_again_is_not_a_violation(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload(case.binding(removed_exports=["limit"])))
    case.commit("replacement merged")
    later = "us-az/policies/des/faa5/later.yaml"
    case.write(later, dependent_module("limit"))
    readers = receipt.export_readers(case.repo, PRIMARY)
    assert readers == {"limit": {later}}
    case.write(
        PRIMARY,
        b"format: rulespec/v1\nrules:\n  - name: limit\n    kind: parameter\n"
        b"    dtype: Rate\n    versions:\n      - effective_from: '0001-01-01'\n"
        b"        formula: '1'\n",
    )
    assert receipt.export_readers(case.repo, PRIMARY) == {}


def test_closure_kinds_and_jurisdictions(tmp_path):
    case = Replacement(tmp_path, "no-owner")
    case.write(
        "us-tn/policies/r.yaml",
        b"format: rulespec/v1\nimports:\n  - us-az:policies/des/faa5/benefit\nrules: []\n",
    )
    case.write(
        "programs/us-az/p.yaml",
        b"program: us-az/p\nscope:\n  state:\n    - policies/des/faa5/benefit\n",
    )
    closure = receipt.dependent_closure(case.repo, PRIMARY)
    assert closure == [
        {"path": DEPENDENT, "kind": "importer", "jurisdiction": "us-az"},
        {"path": "us-tn/policies/r.yaml", "kind": "importer", "jurisdiction": "us-tn"},
        {"path": "programs/us-az/p.yaml", "kind": "program", "jurisdiction": "us-az"},
    ]
    assert receipt.foreign_dependents(PRIMARY, closure) == [
        "us-tn/policies/r.yaml (importer, us-tn)"
    ]


@pytest.mark.parametrize(
    "prefix", [b'"reviewed_replacement": NaN, ', b'"tool": "x", ', b'"a": 1e400, ']
)
def test_receipt_manifest_must_be_strict_json(tmp_path, switch_on, prefix):
    case = Replacement(tmp_path, "v1-manual")
    raw = owner_bytes(case.payload())
    case.install(case.payload())
    case.write(CANONICAL, b"{" + prefix + raw.lstrip()[1:])
    assert any("is not strict JSON" in i for i in case.guard())
    with pytest.raises(ValueError):
        receipt.strict_loads(case.read(CANONICAL))


def test_loader_refuses_a_duplicate_key_only_when_switched_on(tmp_path, monkeypatch):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    case = Replacement(tmp_path, "v1-manual")
    raw = owner_bytes(case.payload())
    case.install(case.payload())
    case.write(CANONICAL, b'{"reviewed_replacement": NaN, ' + raw.lstrip()[1:])

    from unittest.mock import MagicMock

    monkeypatch.setattr(cli, "load_rulespec_toolchain", MagicMock())

    def load():
        _payload, _prefix, _digest, issues = (
            cli._load_verified_applied_encoding_manifest_payload(
                case.repo,
                CANONICAL,
                signing_broker=TEST_APPLY_SIGNING_BROKER,
                expected_waiver_set_sha256="c" * 64,
                expected_encoder_identity={},
                local_corpus_release=object(),
            )
        )
        return [str(issue) for issue in issues]

    assert any("is not strict JSON" in issue for issue in load())
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", False)
    assert not any("is not strict JSON" in issue for issue in load())


# --- Review round 2 ------------------------------------------------------------


def escaped(raw: bytes) -> bytes:
    """The same JSON with the receipt key spelled with a unicode escape."""
    return raw.replace(b'"reviewed_replacement"', b'"\\u0072eviewed_replacement"')


def test_escaped_receipt_key_is_still_a_receipt(tmp_path, switch_on):
    case = Replacement(tmp_path, "two-owners")
    case.install(case.payload(), keep=(JURISDICTION,))
    case.write(CANONICAL, escaped(case.read(CANONICAL)))
    assert b'"reviewed_replacement"' not in case.read(CANONICAL)
    assert any("leaves superseded owner" in i for i in case.guard())  # PR mode
    assert any("leaves superseded owner" in i for i in full_tree(case))  # --all


def test_escaped_receipt_on_another_tool_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    payload = case.payload()
    payload["tool"] = cli.APPLIED_ENCODING_MODEL_TOOL
    case.install(payload)
    case.write(CANONICAL, escaped(case.read(CANONICAL)))
    assert any("receipt on another tool" in i for i in full_tree(case))


def scoped(case: Replacement, *members: str) -> None:
    case.write(
        "programs/us-az/p.yaml",
        (
            "program: us-az/p\nscope:\n  state:\n"
            + "".join(f"    - {m}\n" for m in members)
        ).encode(),
    )


CO_SCOPED = "us-az/policies/des/faa5/other.yaml"
RULE_X = (
    "rules:\n  - name: x\n    kind: parameter\n    dtype: Rate\n"
    "    versions:\n      - effective_from: '0001-01-01'\n        formula: '1'\n"
)


PROGRAM = "programs/us-az/p.yaml"
PROGRAM_BYTES = (
    b"program: us-az/p\nscope:\n  state:\n"
    b"    - policies/des/faa5/expanded\n    - policies/des/faa5/other\n"
)


def test_co_scoped_module_is_bound_and_its_change_refuses(tmp_path, switch_on):
    case = Replacement(
        tmp_path,
        "v1-manual",
        {CO_SCOPED: b"format: rulespec/v1\nrules: []\n", PROGRAM: PROGRAM_BYTES},
    )
    closure = receipt.dependent_closure(case.repo, PRIMARY)
    assert {"path": CO_SCOPED, "kind": "co-scoped", "jurisdiction": "us-az"} in closure
    binding = case.binding(
        added_exports=["x"],
        dependents=[
            {
                "path": item["path"],
                "sha256": sha(case.read(item["path"])),
                "kind": item["kind"],
                "companion_sha256": None,
            }
            for item in closure
        ],
    )
    # The candidate primary adds x; main meanwhile gives the co-scoped Q an x.
    case.install(case.payload(binding))
    assert case.guard() == []
    case.write(CO_SCOPED, ("format: rulespec/v1\n" + RULE_X).encode())
    issues = case.guard()
    assert any(f"dependent {CO_SCOPED} changed" in i for i in issues), issues
    assert any("added export x" in i for i in issues), issues
    assert any("added export x" in i for i in full_tree(case))


def test_co_scoped_reader_of_a_removed_export_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload(case.binding(removed_exports=["limit"])))
    case.commit("replacement merged")
    case.write(
        CO_SCOPED,
        (
            "format: rulespec/v1\nrules:\n  - name: y\n    kind: derived\n"
            "    dtype: Rate\n    versions:\n      - effective_from: '0001-01-01'\n"
            "        formula: limit * 2\n"
        ).encode(),
    )
    scoped(case, "policies/des/faa5/expanded", "policies/des/faa5/other")
    assert any("removed export limit" in i and CO_SCOPED in i for i in full_tree(case))


def test_ignored_manifest_at_an_owner_position(tmp_path, switch_on):
    other = json.dumps(
        {"applied_files": [{"path": "us-tn/policies/des/faa5/expanded.yaml"}]}
    ).encode()
    case = Replacement(tmp_path, "no-owner", {HISTORICAL: other})
    binding = case.binding(
        ignored_at_position=[{"path": HISTORICAL, "sha256": sha(other)}],
    )
    case.install(case.payload(binding))
    assert case.guard() == []
    # Changed in the installing change: refused.
    case.write(HISTORICAL, other + b" ")
    assert any("ignored manifest" in i for i in case.guard())
    case.write(HISTORICAL, other)
    case.commit("replacement merged")
    # Later it may change, but never to name this module.
    case.write(
        HISTORICAL,
        json.dumps({"applied_files": [{"path": PRIMARY}]}).encode(),
    )
    assert any("now names this module" in i for i in full_tree(case))


def _public_guard(case: Replacement, changed: list[str], base: str) -> list[str]:
    """The public guard entry point, with the toolchain/corpus loaders stubbed."""
    from unittest.mock import MagicMock

    with (
        patch.object(cli, "load_rulespec_toolchain", MagicMock()),
        patch.object(
            cli, "verify_rulespec_validation_waiver_set", return_value="c" * 64
        ),
        patch.object(cli, "load_rulespec_local_corpus_release", return_value=object()),
    ):
        return cli.guard_generated_change_issues(
            case.repo,
            corpus_path=case.repo,
            base_ref=base,
            changed_files=changed,
        )


@pytest.mark.parametrize("change", ["restored-owner", "program-reader"])
def test_unprotected_change_reaches_the_persistent_checks(
    tmp_path, monkeypatch, change
):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload(case.binding(removed_exports=["limit"])))
    merged = case.commit("replacement merged")
    if change == "restored-owner":
        case.write(JURISDICTION, case.owners[JURISDICTION])
        changed, expected = [JURISDICTION], "leaves superseded owner"
    else:
        case.write(
            "programs/us-az/p.yaml",
            b"program: us-az/p\noutputs: [limit]\nscope:\n  state:\n"
            b"    - policies/des/faa5/expanded\n",
        )
        changed, expected = ["programs/us-az/p.yaml"], "removed export limit"
    assert any(expected in i for i in _public_guard(case, changed, merged))
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", False)
    assert _public_guard(case, changed, merged) == []


def test_co_scoped_module_elsewhere_is_not_foreign():
    closure = [
        {
            "path": "us/statutes/7/2015/f.yaml",
            "kind": "co-scoped",
            "jurisdiction": "us",
        },
        {"path": "us/statutes/7/2015/g.yaml", "kind": "importer", "jurisdiction": "us"},
    ]
    assert receipt.foreign_dependents(PRIMARY, closure) == [
        "us/statutes/7/2015/g.yaml (importer, us)"
    ]


def test_program_transformation_names_are_taken(tmp_path):
    case = Replacement(
        tmp_path,
        "no-owner",
        {
            PROGRAM: b"program: us-az/p\ntransformations:\n  - name: x\n    formula: '1'\n"
            b"scope:\n  state:\n    - policies/des/faa5/expanded\n"
        },
    )
    assert receipt.co_scope_names(case.repo, PRIMARY) == {"x": {PROGRAM}}


# --- Review round 3 ------------------------------------------------------------


Q_PATH = "us-az/policies/des/faa5/q.yaml"
R_PATH = "us-az/policies/des/faa5/r.yaml"


def module_text(*, imports: tuple[str, ...] = (), rules: str = "rules: []\n") -> bytes:
    return (
        "format: rulespec/v1\n"
        + (
            "imports:\n" + "".join(f"  - {item}\n" for item in imports)
            if imports
            else ""
        )
        + rules
    ).encode()


def bound(case: Replacement, **overrides) -> dict:
    """A binding whose dependents are the closure the base tree resolves."""
    closure = receipt.dependent_closure(case.repo, PRIMARY)
    dependents = []
    for item in closure:
        companion = case.repo / receipt.companion_path(item["path"])
        dependents.append(
            {
                "path": item["path"],
                "sha256": sha(case.read(item["path"])),
                "kind": item["kind"],
                "companion_sha256": None
                if item["kind"] == "program" or not companion.exists()
                else sha(companion.read_bytes()),
            }
        )
    return case.binding(dependents=dependents, **overrides)


@pytest.mark.parametrize("variant", ["scoped-module-imports-r", "importer-is-scoped"])
def test_module_reached_through_a_program_scope_is_bound(tmp_path, switch_on, variant):
    program = "programs/us-az/s.yaml"
    if variant == "scoped-module-imports-r":
        # Program scopes P and Q; Q imports R.
        files = {
            Q_PATH: module_text(imports=("us-az:policies/des/faa5/r",)),
            R_PATH: module_text(),
            program: b"program: us-az/s\nscope:\n  state:\n"
            b"    - policies/des/faa5/expanded\n    - policies/des/faa5/q\n",
        }
    else:
        # Program scopes Q and R; Q imports P.
        files = {
            Q_PATH: module_text(imports=("us-az:policies/des/faa5/expanded",)),
            R_PATH: module_text(),
            program: b"program: us-az/s\nscope:\n  state:\n"
            b"    - policies/des/faa5/q\n    - policies/des/faa5/r\n",
        }
    case = Replacement(tmp_path, "v1-manual", files)
    closure = {
        item["path"]: item["kind"]
        for item in receipt.dependent_closure(case.repo, PRIMARY)
    }
    assert closure[R_PATH] == "co-scoped" and closure[program] == "program"
    case.install(case.payload(bound(case, added_exports=["x"])))
    assert case.guard() == []
    # Main gives R an x: the composer would refuse P' and R in one program.
    case.write(R_PATH, module_text(rules=RULE_X))
    issues = case.guard()
    assert any(f"dependent {R_PATH} changed" in i for i in issues), issues
    assert any("added export x" in i and R_PATH in i for i in issues), issues
    case.commit("merged anyway")
    assert any("added export x" in i for i in full_tree(case))


def test_reader_reached_through_a_program_scope_is_a_reader(tmp_path, switch_on):
    program = "programs/us-az/s.yaml"
    case = Replacement(
        tmp_path,
        "v1-manual",
        {
            Q_PATH: module_text(imports=("us-az:policies/des/faa5/r",)),
            R_PATH: module_text(),
            program: b"program: us-az/s\nscope:\n  state:\n"
            b"    - policies/des/faa5/expanded\n    - policies/des/faa5/q\n",
        },
    )
    case.install(case.payload(bound(case, removed_exports=["limit"])))
    case.commit("replacement merged")
    case.write(
        R_PATH,
        module_text(
            rules=(
                "rules:\n  - name: y\n    kind: derived\n    dtype: Rate\n"
                "    versions:\n      - effective_from: '0001-01-01'\n"
                "        formula: limit * 2\n"
            )
        ),
    )
    assert any("removed export limit" in i and R_PATH in i for i in full_tree(case))


def test_dependent_companion_is_bound_at_installation_only(tmp_path, switch_on):
    companion = receipt.companion_path(DEPENDENT)
    case = Replacement(tmp_path, "v1-manual", {companion: b"[]  # q tests\n"})
    binding = bound(case)
    assert {
        item["path"]: item["companion_sha256"] for item in binding["dependents"]
    } == {DEPENDENT: sha(b"[]  # q tests\n")}
    case.install(case.payload(binding))
    assert case.guard() == []
    # Main adds a Q test case after signing: it never ran against P'.
    case.write(companion, b"[]  # q tests\n# a 2027 case\n")
    assert any(f"dependent companion {companion} changed" in i for i in case.guard())
    (case.repo / companion).unlink()
    assert any(f"dependent companion {companion} changed" in i for i in case.guard())
    case.write(companion, b"[]  # q tests\n")
    case.commit("replacement merged")
    # A later reviewed change of the companion is legitimate.
    case.write(companion, b"[]  # q tests\n# later\n")
    assert full_tree(case) == []


# --- Review round 4: fail closed ------------------------------------------------


def test_program_without_explicit_scope_refuses(tmp_path, switch_on):
    case = Replacement(
        tmp_path,
        "v1-manual",
        {"programs/us-az/s.yaml": b"program: us-az/s\noutputs: [p, q]\n"},
    )
    with pytest.raises(ValueError, match="has no explicit scope"):
        receipt.dependent_closure(case.repo, PRIMARY)
    case.install(case.payload())
    assert any("cannot recompute its dependents" in i for i in case.guard())
    # A program of another country cannot include it.
    (tmp_path / "other").mkdir()
    other = Replacement(
        tmp_path / "other",
        "v1-manual",
        {"programs/nz/s.yaml": b"program: nz/s\noutputs: [p]\n"},
    )
    assert receipt.dependent_closure(other.repo, PRIMARY) == [
        {"path": DEPENDENT, "kind": "importer", "jurisdiction": "us-az"}
    ]


def test_short_jurisdiction_is_traversed(tmp_path, switch_on):
    """Q imports us-x:statutes/1/a; A imports R. The composer loads all."""
    case = Replacement(
        tmp_path,
        "v1-manual",
        {
            Q_PATH: module_text(imports=("us-x:statutes/1/a",)),
            "us-x/statutes/1/a.yaml": module_text(
                imports=("us-az:policies/des/faa5/r",)
            ),
            R_PATH: module_text(),
            "programs/us-az/s.yaml": b"program: us-az/s\nscope:\n  state:\n"
            b"    - policies/des/faa5/expanded\n    - policies/des/faa5/q\n",
        },
    )
    closure = {
        item["path"]: item["kind"]
        for item in receipt.dependent_closure(case.repo, PRIMARY)
    }
    assert closure["us-x/statutes/1/a.yaml"] == "co-scoped"
    assert closure[R_PATH] == "co-scoped"
    assert receipt.is_jurisdiction("us-x") and not receipt.is_jurisdiction("u-x")


@pytest.mark.parametrize(
    "target", ["us-az:policies/des/faa5/missing", "u_s:statutes/1/a"]
)
def test_unresolved_import_refuses_instead_of_no_imports(tmp_path, switch_on, target):
    case = Replacement(
        tmp_path,
        "v1-manual",
        {
            Q_PATH: module_text(imports=(target,)),
            "programs/us-az/s.yaml": b"program: us-az/s\nscope:\n  state:\n"
            b"    - policies/des/faa5/expanded\n    - policies/des/faa5/q\n",
        },
    )
    with pytest.raises(ValueError):
        receipt.dependent_closure(case.repo, PRIMARY)


def test_program_transformation_through_a_co_scoped_importer_refuses(tmp_path):
    """S scopes only Q (which imports P) and its transformation reads p."""
    case = Replacement(
        tmp_path,
        "v1-manual",
        {
            Q_PATH: module_text(imports=("us-az:policies/des/faa5/expanded",)),
            "programs/us-az/s.yaml": b"program: us-az/s\ntransformations:\n"
            b"  - name: r\n    formula: p + 1\n"
            b"scope:\n  state:\n    - policies/des/faa5/q\n",
        },
    )
    assert receipt.unsupported_program_dependencies(case.repo, PRIMARY, {"p"}) == [
        "programs/us-az/s.yaml reads p"
    ]
    assert receipt.unsupported_program_dependencies(case.repo, PRIMARY, {"z"}) == []


def test_co_scoped_bare_name_reader_is_unsupported(tmp_path):
    case = Replacement(
        tmp_path,
        "v1-manual",
        {
            Q_PATH: module_text(
                rules=(
                    "rules:\n  - name: q\n    kind: derived\n    dtype: Rate\n"
                    "    versions:\n      - effective_from: '0001-01-01'\n"
                    "        formula: p * 2\n"
                )
            ),
            "programs/us-az/s.yaml": b"program: us-az/s\nscope:\n  state:\n"
            b"    - policies/des/faa5/expanded\n    - policies/des/faa5/q\n",
        },
    )
    assert receipt.unsupported_program_dependencies(case.repo, PRIMARY, {"p"}) == [
        f"{Q_PATH} (via programs/us-az/s.yaml) reads p by bare name"
    ]


def test_importer_in_a_short_jurisdiction_is_in_the_closure(tmp_path):
    case = Replacement(
        tmp_path,
        "v1-manual",
        {
            "us-x/statutes/1/a.yaml": module_text(
                imports=("us-az:policies/des/faa5/expanded",)
            )
        },
    )
    assert {
        "path": "us-x/statutes/1/a.yaml",
        "kind": "importer",
        "jurisdiction": "us-x",
    } in receipt.dependent_closure(case.repo, PRIMARY)


def test_unrecognized_import_anywhere_in_the_inventory_refuses(tmp_path):
    """An import with an unrecognized jurisdiction cannot be ruled out as an
    import of the primary, so it refuses even outside every program scope."""
    case = Replacement(
        tmp_path, "v1-manual", {Q_PATH: module_text(imports=("u_s:statutes/1/a",))}
    )
    with pytest.raises(ValueError, match="not recognized"):
        receipt.dependent_closure(case.repo, PRIMARY)
