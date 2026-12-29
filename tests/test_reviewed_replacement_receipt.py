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
from axiom_encode import reviewed_replacement_review as replacement_review
from tests.environment_assertions import Names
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
# A pre-monorepo owner at the historical-root position: its applied_files
# name the module without the jurisdiction (gap D1). Admission supersedes it.
PRE_MONOREPO = {
    **V1_GENERATED,
    "citation": "us-az/manual/des/faa5/block-4",
    "applied_files": [
        {"path": PRIMARY.split("/", 1)[1]},
        {"path": COMPANION.split("/", 1)[1]},
    ],
}
SITUATIONS = {
    "pre-monorepo-v1": {HISTORICAL: PRE_MONOREPO},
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
        env=Names({"PATH": os.environ.get("PATH", os.defpath), **GIT_ENV}),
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


def review_of(binding: dict) -> dict:
    """A replacement-review binding that fits this receipt.

    The three digests that the receipt does not state are placeholders: only
    the writer can check them.
    """
    return {
        "schema": replacement_review.BINDING_SCHEMA,
        "rulespec_path": binding["rulespec_path"],
        "base_commit": binding["base_commit"],
        "old": {
            "rulespec_sha256": binding["predecessor"]["primary_sha256"],
            "companion_sha256": binding["predecessor"]["companion_sha256"],
        },
        "new": {
            "rulespec_sha256": binding["candidate"]["primary_sha256"],
            "companion_sha256": binding["candidate"]["companion_sha256"],
        },
        "replacement_check_sha256": "d" * 64,
        "behavior_change_record_sha256": binding["replacement_check"][
            "declared_changes_sha256"
        ],
        "generator_sha256": replacement_review.canonical_sha256(binding["generator"]),
        "context_schema": replacement_review.CONTEXT_SCHEMA,
        "context_sha256": "e" * 64,
        "generalist_review_sha256": "f" * 64,
    }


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
            cross_jurisdiction=self.whole_tree(),
            generator={"identity": "codex:gpt-5", "evidence_sha256": "3" * 64},
            axiom_encode_version="0.2.9999",
            axiom_encode_commit="b" * 40,
        )
        values.update(overrides)
        return receipt.build_binding(**values)

    def read_set(self, commit: str) -> dict:
        listing = subprocess.run(
            [
                "git",
                "-C",
                str(self.repo),
                "ls-tree",
                "-r",
                "-l",
                "-z",
                "--full-tree",
                commit,
            ],
            check=True,
            capture_output=True,
            env=Names({"PATH": os.environ.get("PATH", os.defpath), **GIT_ENV}),
        ).stdout
        return receipt.read_set(listing, self.install_paths())

    def install_paths(self) -> frozenset:
        """The canonical owner and every superseded owner of this case."""
        return frozenset({CANONICAL, *self.owners})

    def whole_tree(self, **overrides) -> dict:
        """The cross_jurisdiction field, read sets from the real commits."""
        value = {
            "schema": receipt.WHOLE_TREE_SCHEMA,
            "base_read_set": self.read_set(self.base),
            "candidate_read_set": self.read_set(self.candidate),
            "tools": {
                "validation_engine": {"commit": "1" * 40, "sha256": "4" * 64},
                "program_engine": {"commit": "2" * 40, "sha256": "5" * 64},
                "composer": {
                    "commit": "3" * 40,
                    "package_tree_sha256": "6" * 64,
                    "launcher_sha256": "7" * 64,
                },
            },
            "report_sha256": "8" * 64,
            "units": 3,
            "declared_names": [],
            "dependents": [
                {
                    "path": DEPENDENT,
                    "kind": "module",
                    "status": "identical",
                    "base_artifact_sha256": "9" * 64,
                    "candidate_artifact_sha256": "9" * 64,
                }
            ],
            "preexisting_failures": {"count": 0, "sha256": "a" * 64},
            "accepted_composed_compile_failures": [],
            "unowned_composition_modules": [],
            "composition_owners": [],
            "companion_tests": {
                "mode": "affected",
                "runs": 2,
                "skipped": 1,
                "skipped_sha256": "b" * 64,
            },
        }
        value.update(overrides)
        return value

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
        payload[cli.REPLACEMENT_REVIEW_FIELD] = review_of(
            payload[receipt.BINDING_FIELD]
        )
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


def test_the_switch_is_on_and_pinned():
    """The one pin of the shipped value."""
    source = Path(receipt.__file__).read_text(encoding="utf-8")
    assert receipt.REVIEWED_REPLACEMENT_RECEIPT_ENABLED is True
    assert "\nREVIEWED_REPLACEMENT_RECEIPT_ENABLED: Final[bool] = True\n" in source
    assert "os.environ" not in source and "getenv" not in source
    assert receipt.enabled() is True


def test_switched_off_the_readers_refuse(monkeypatch):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", False)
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
    del payload[cli.REPLACEMENT_REVIEW_FIELD]  # one unknown field is enough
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
    del without[receipt.BINDING_FIELD], without[cli.REPLACEMENT_REVIEW_FIELD]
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


INSTALLATION_BASE_DIFFERS = "installation base differs from the validated base tree"


@pytest.mark.parametrize(
    "path,raw",
    [
        ("us-az/unrelated.txt", b"x\n"),
        # Review round 1 of #2424, finding 6: main changes a program after
        # signing; installing the candidate would revert it.
        ("programs/us-az/p.yaml", b"program: us-az/p\noutputs: [out]\n"),
    ],
)
def test_main_moved_after_validation_refuses(tmp_path, switch_on, path, raw):
    case = Replacement(tmp_path, "v1-manual")
    git(case.repo, "checkout", "-q", "-b", "queue", case.base)
    case.write(path, raw)
    moved = case.commit("main change after signing")
    git(case.repo, "checkout", "-q", "main")
    case.install(case.payload())
    assert any(INSTALLATION_BASE_DIFFERS in i for i in case.guard(base_ref=moved))


def test_installing_onto_the_validated_base_passes(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    assert case.guard(base_ref=case.base) == []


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


HEAD_DIFFERS = "head differs from the validated candidate tree"


def test_dependent_changed_after_validation_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.write(DEPENDENT, b"format: rulespec/v1\nrules: []\n")
    case.commit("installing change")
    assert any(HEAD_DIFFERS in i for i in case.guard())


@pytest.mark.parametrize(
    "path",
    [
        "us-tn/policies/r.yaml",
        "programs/us-az/p.yaml",
        "tools/anything.txt",
        "README.md",
        ".axiom/index/provisions_to_rules.json",
        ".axiom/workflow-toolchain.toml",
        "us-az/.axiom/other/x.json",
    ],
)
def test_any_file_added_after_validation_refuses(tmp_path, switch_on, path):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.write(path, b"anything\n")
    case.commit("installing change")
    assert any(HEAD_DIFFERS in i for i in case.guard())


def test_the_install_itself_is_outside_the_read_set(tmp_path, switch_on):
    case = Replacement(tmp_path, "two-owners")
    case.install(case.payload())
    case.commit("installing change")
    assert case.guard() == []


def test_a_mode_change_after_validation_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    (case.repo / DEPENDENT).chmod(0o755)
    case.commit("installing change")
    assert any(HEAD_DIFFERS in i for i in case.guard())


def test_a_base_read_set_other_than_the_base_commit_refuses(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    other = dict(case.read_set(case.base), count=999)
    case.install(
        case.payload(
            case.binding(cross_jurisdiction=case.whole_tree(base_read_set=other))
        )
    )
    assert any(INSTALLATION_BASE_DIFFERS in i for i in case.guard())


def test_read_set_leaves_out_only_the_exact_install_paths():
    def entry(path: str, oid: str = "a" * 40) -> bytes:
        return b"100644 blob " + oid.encode() + b"       1\t" + path.encode() + b"\0"

    install = frozenset(
        {".axiom/encoding-manifests/us/x.json", "us/.axiom/encoding-manifests/x.json"}
    )
    base = entry("us/x.yaml") + entry("programs/p.yaml")
    for path in install:
        assert receipt.read_set(base + entry(path), install) == receipt.read_set(
            base, install
        )
    # Review round 1 of #2424, finding 4: everything else is bound, also
    # other files in the owner manifest directories.
    for path in (
        ".axiom/encoding-manifests/poison.yaml",
        ".axiom/encoding-manifests/us/other.json",
        "us/.axiom/encoding-manifests/y.json",
        ".AXIOM/encoding-manifests/x.json",
        "us/.axiom/other/x.json",
        ".axiom/repository-structure.yaml",
    ):
        assert receipt.read_set(base + entry(path), install) != receipt.read_set(
            base, install
        ), path
    assert receipt.read_set(base, install) != receipt.read_set(
        entry("us/x.yaml", "b" * 40) + entry("programs/p.yaml"), install
    )
    assert receipt.read_set(base, install) == receipt.read_set(
        entry("programs/p.yaml") + entry("us/x.yaml"), install
    )


def test_a_poison_file_beside_the_manifests_after_validation_refuses(
    tmp_path, switch_on
):
    case = Replacement(tmp_path, "v1-manual")
    case.install(case.payload())
    case.write(".axiom/encoding-manifests/poison.yaml", b"[\n")
    case.commit("installing change")
    assert any(HEAD_DIFFERS in i for i in case.guard())


def test_install_paths_are_the_canonical_and_superseded_owners(tmp_path, switch_on):
    case = Replacement(tmp_path, "two-owners")
    assert receipt.install_paths(case.binding()) == case.install_paths()


def test_every_receipt_finding_keeps_its_check_id(tmp_path, switch_on):
    case = Replacement(tmp_path, "v1-manual")
    binding = case.binding()
    binding["schema"] = "wrong"
    payload = case.payload(binding)
    findings = receipt.binding_issues(
        payload, manifest_label=CANONICAL, manifest_path=CANONICAL
    )
    assert findings and all(
        getattr(finding, "check", None) == receipt.CHECK_RECEIPT_SHAPE.id
        for finding in findings
    )
    case.install(case.payload())
    case.write(JURISDICTION, case.owners.get(JURISDICTION, b"{}"))
    case.write(DEPENDENT, b"format: rulespec/v1\nrules: []\n# moved\n")
    case.commit("installing change")
    guard = case.guard()
    assert guard and all(getattr(finding, "check", None) for finding in guard), guard


@pytest.mark.parametrize(
    "listing",
    [
        b"",
        b"100644 blob x\tpath\0",
        b"no tab\0",
        b"100644 blob " + b"a" * 40 + b" 1\t\xff\0",
    ],
)
def test_read_set_refuses_a_malformed_listing(listing):
    with pytest.raises(ValueError):
        receipt.read_set(listing, frozenset())


def test_read_set_refuses_a_duplicated_path():
    entry = b"100644 blob " + b"a" * 40 + b" 1\tus/x.yaml\0"
    with pytest.raises(ValueError, match="twice"):
        receipt.read_set(entry + entry, frozenset())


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
    "digest",
    [
        "0" * 64,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ],
)
def test_a_placeholder_generator_evidence_is_never_signed_or_read(
    tmp_path, switch_on, digest
):
    case = Replacement(tmp_path, "v1-manual")
    with pytest.raises(receipt.ReceiptError, match="placeholder digest"):
        case.binding(generator={"identity": "codex:gpt-5", "evidence_sha256": digest})
    # A signed manifest that carries one is refused by the reader too.
    binding = case.binding()
    binding["generator"]["evidence_sha256"] = digest
    assert any(
        "generator evidence is a placeholder digest" in str(issue)
        for issue in receipt._shape_issues(binding)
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
        lambda b: b["cross_jurisdiction"]["dependents"].append(
            dict(b["cross_jurisdiction"]["dependents"][0])
        ),
        lambda b: b["cross_jurisdiction"]["dependents"][0].update(kind="other"),
        lambda b: b["cross_jurisdiction"]["dependents"][0].update(status="regression"),
        lambda b: b["cross_jurisdiction"]["dependents"][0].update(
            base_artifact_sha256=None
        ),
        lambda b: b["cross_jurisdiction"]["dependents"][0].update(path="/abs.yaml"),
        lambda b: b["cross_jurisdiction"].update(schema="other"),
        lambda b: b["cross_jurisdiction"].update(extra=1),
        lambda b: b["cross_jurisdiction"].pop("tools"),
        lambda b: b["cross_jurisdiction"]["tools"]["composer"].pop("launcher_sha256"),
        lambda b: b["cross_jurisdiction"]["tools"]["program_engine"].update(commit="x"),
        lambda b: b["cross_jurisdiction"]["base_read_set"].update(count=0),
        lambda b: b["cross_jurisdiction"]["base_read_set"].update(extra=1),
        lambda b: b["cross_jurisdiction"]["candidate_read_set"].pop("count"),
        lambda b: b["cross_jurisdiction"]["candidate_read_set"].update(sha256="x"),
        lambda b: b["cross_jurisdiction"].update(units=0),
        lambda b: b["cross_jurisdiction"].update(units=True),
        lambda b: b["cross_jurisdiction"].update(report_sha256=None),
        lambda b: b["cross_jurisdiction"].update(declared_names=["b", "a"]),
        lambda b: b["cross_jurisdiction"].update(declared_names=["not a name"]),
        lambda b: b["cross_jurisdiction"]["preexisting_failures"].update(count=-1),
        lambda b: b["cross_jurisdiction"].update(preexisting_failures=[]),
        lambda b: b["cross_jurisdiction"].pop("accepted_composed_compile_failures"),
        lambda b: b["cross_jurisdiction"].pop("unowned_composition_modules"),
        lambda b: b["cross_jurisdiction"].pop("composition_owners"),
        lambda b: b["cross_jurisdiction"].pop("companion_tests"),
        lambda b: b["cross_jurisdiction"]["companion_tests"].update(mode="some"),
        lambda b: b["cross_jurisdiction"]["companion_tests"].update(mode=["all"]),
        lambda b: b["cross_jurisdiction"]["companion_tests"].update(
            mode="all", skipped=1
        ),
        lambda b: b["cross_jurisdiction"]["companion_tests"].update(runs=-1),
        lambda b: b["cross_jurisdiction"]["companion_tests"].update(skipped=True),
        lambda b: b["cross_jurisdiction"]["companion_tests"].update(skipped_sha256="x"),
        lambda b: b["cross_jurisdiction"]["companion_tests"].update(extra=1),
        lambda b: b["cross_jurisdiction"].update(
            unowned_composition_modules=["us/b.yaml", "us/a.yaml"]
        ),
        lambda b: b["cross_jurisdiction"].update(unowned_composition_modules=["/x"]),
        lambda b: b["cross_jurisdiction"].update(
            composition_owners=[{"path": "us/a.yaml", "owners": []}]
        ),
        lambda b: b["cross_jurisdiction"].update(
            composition_owners=[
                {"path": "us/a.yaml", "owners": ["programs/b.yaml", "programs/a.yaml"]}
            ]
        ),
        lambda b: b["cross_jurisdiction"].update(
            accepted_composed_compile_failures=[
                {"path": "us/a.yaml", "owner": "../p", "diagnostic_sha256": "a" * 64}
            ]
        ),
        lambda b: b["cross_jurisdiction"].update(
            accepted_composed_compile_failures=[{"path": "us/x.yaml"}]
        ),
        lambda b: b["cross_jurisdiction"].update(
            accepted_composed_compile_failures=[
                {"path": "us/b.yaml", "diagnostic_sha256": "a" * 64},
                {"path": "us/a.yaml", "diagnostic_sha256": "a" * 64},
            ]
        ),
        lambda b: b["cross_jurisdiction"].update(
            accepted_composed_compile_failures=[
                {"path": "../x.yaml", "diagnostic_sha256": "a" * 64}
            ]
        ),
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
        # The pin cascade's own cli helpers: every call of them is behind
        # ``_pin_cascade.enabled()``, which needs this switch too
        # (``test_every_cli_pin_cascade_use_is_behind_its_switch``).
        *PIN_CASCADE_CLI_HELPERS,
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


#: ``cli`` functions that only the pin cascade calls.
PIN_CASCADE_CLI_HELPERS = frozenset(
    {
        "_pin_refresh_receipt_binding",
        "_pin_refresh_manifest_issues",
        "_guard_pin_refresh_issues",
        "_pin_refresh_lock_issue",
        "_reviewed_replacement_full_cascade",
        "_pin_refresh_owner_satisfies_provenance",
    }
)


def test_every_cli_pin_cascade_use_is_behind_its_switch():
    """Every use of the pin cascade module or its helpers in ``cli`` is gated.

    Outside module-level constants (field names, tool string), the replacement
    writer and guard (which refuse or run only with the receipt switch on) and
    the helpers themselves, each use sits inside an ``if`` (or the right side
    of an ``and``) that calls ``_pin_cascade.enabled()``. Switched off, no
    reader result changes.
    """
    import ast
    import inspect

    from axiom_encode import reviewed_replacement_pin_cascade as pc

    tree = ast.parse(inspect.getsource(cli))
    own = {
        "_guard_reviewed_replacement_issues",
        "_cmd_promote_reviewed_replacement",
        *PIN_CASCADE_CLI_HELPERS,
    }
    ungated = []

    def calls_enabled(node) -> bool:
        return any(
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr in {"enabled", "readers_enabled"}
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "_pin_cascade"
            for sub in ast.walk(node)
        )

    def visit(node, gated: bool, function: str | None):
        if isinstance(node, ast.FunctionDef) and function is None:
            function = node.name
        if isinstance(node, ast.If) and calls_enabled(node.test):
            for child in node.body:
                visit(child, True, function)
            for child in node.orelse:
                visit(child, gated, function)
            return
        uses_module = (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "_pin_cascade"
            and node.attr not in {"enabled", "readers_enabled"}
        )
        calls_helper = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in PIN_CASCADE_CLI_HELPERS
        )
        if (
            (uses_module or calls_helper)
            and not gated
            and function is not None
            and function not in own
        ):
            ungated.append(f"{function}:{node.lineno}")
        for child in ast.iter_child_nodes(node):
            visit(child, gated, function)

    visit(tree, False, None)
    assert ungated == []
    # The writer reaches the cascade only through a v3 record, which needs
    # the switch.
    writer = inspect.getsource(cli._cmd_promote_reviewed_replacement)
    assert "and _pin_cascade.enabled()" in writer.split("cascade_mode = (", 1)[1][:400]
    assert pc.PIN_REFRESH_TOOL == cli.APPLIED_ENCODING_PIN_REFRESH_TOOL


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
    case.commit("installing change")
    assert any(HEAD_DIFFERS in i for i in case.guard())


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


@pytest.mark.parametrize("change", ["restored-owner"])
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


def test_dependent_companion_changed_before_installation_refuses(tmp_path, switch_on):
    companion = receipt.companion_path(DEPENDENT)
    case = Replacement(tmp_path, "v1-manual", {companion: b"[]  # q tests\n"})
    case.install(case.payload())
    assert case.guard() == []
    # Main adds a Q test case after signing: it never ran against P'.
    case.write(companion, b"[]  # q tests\n# a 2027 case\n")
    case.commit("installing change")
    assert any(HEAD_DIFFERS in i for i in case.guard())


def test_later_changes_are_not_receipt_claims(tmp_path, switch_on):
    companion = receipt.companion_path(DEPENDENT)
    case = Replacement(tmp_path, "v1-manual", {companion: b"[]  # q tests\n"})
    case.install(case.payload())
    case.commit("replacement merged")
    # Later reviewed changes, also of a reader of a removed export, go through
    # rulespec-us CI, not through this receipt.
    case.write(companion, b"[]  # q tests\n# later\n")
    case.write("programs/us-az/p.yaml", b"program: us-az/p\noutputs: [limit]\n")
    case.commit("later change")
    assert full_tree(case) == []


def test_r2_5_a_head_read_error_keeps_its_check_id(tmp_path, switch_on):
    # Review round 2 of #2424, finding 5: the read-error path of the
    # installation check returned a plain string, so check and cause were lost.
    case = Replacement(tmp_path, "v1-manual")
    binding = case.binding()

    def unreadable():
        raise ValueError("cannot list the tree of HEAD")

    issues = receipt.installation_issues(
        binding,
        manifest_label="m.json",
        read_head=lambda path: (None, []),
        head_read_set=unreadable,
    )
    assert [str(issue) for issue in issues] == [
        "m.json reviewed_replacement cannot read the head tree: "
        "cannot list the tree of HEAD"
    ]
    assert [issue.check for issue in issues] == [receipt.CHECK_RECEIPT_INSTALLATION.id]


@pytest.mark.parametrize(
    "binding,check",
    [
        ({"schema": "x"}, "CHECK_RECEIPT_SHAPE"),
    ],
)
def test_r2_5_shape_refusals_keep_their_check_id(binding, check):
    issues = receipt._shape_issues(binding)
    assert issues and all(issue.check == getattr(receipt, check).id for issue in issues)
    issues = receipt._whole_tree_issues({"schema": "x"})
    assert issues and all(
        issue.check == receipt.CHECK_RECEIPT_SHAPE.id for issue in issues
    )


# --- A pre-monorepo owner (gap D1) ---------------------------------------------


def old_layout_guard(case: Replacement) -> list[str]:
    return [
        str(issue)
        for issue in cli._guard_old_layout_owner_issues(
            case.repo,
            changed=case.changed(),
            roots=ROOTS,
            base_ref=case.base,
            base_tree_cache={},
        )
    ]


def test_pre_monorepo_owner_superseded_passes_both_guards(tmp_path, switch_on):
    case = Replacement(tmp_path, "pre-monorepo-v1")
    case.install(case.payload())
    assert not (case.repo / HISTORICAL).exists()
    assert case.guard() == []
    assert old_layout_guard(case) == []


def test_pre_monorepo_owner_left_in_place_refuses_in_both_guards(tmp_path, switch_on):
    """Keeping it is not an option: the merge guard's old-layout owner check
    counts it as a second owner of the module, so a receipt that recorded it
    as ignored could never land."""
    case = Replacement(tmp_path, "pre-monorepo-v1")
    case.install(case.payload(), keep=(HISTORICAL,))
    assert any(f"leaves superseded owner {HISTORICAL}" in i for i in case.guard())
    assert any(
        f"second owner manifest {HISTORICAL}" in i for i in old_layout_guard(case)
    )
    # Recorded as ignored instead of superseded: the persistent check reads
    # the relative paths too and refuses.
    (tmp_path / "ignored").mkdir()
    case = Replacement(
        tmp_path / "ignored", "no-owner", {HISTORICAL: owner_bytes(PRE_MONOREPO)}
    )
    raw = case.read(HISTORICAL)
    binding = case.binding(
        ignored_at_position=[{"path": HISTORICAL, "sha256": sha(raw)}]
    )
    case.install(case.payload(binding))
    assert any("now names this module" in i for i in case.guard())
    assert any(
        f"second owner manifest {HISTORICAL}" in i for i in old_layout_guard(case)
    )


@pytest.mark.parametrize(
    "entries,names",
    [
        (["policies/des/faa5/expanded.yaml"], True),
        (["policies/des/faa5/expanded.test.yaml"], True),
        ([PRIMARY], True),
        (["us-tn/policies/des/faa5/expanded.yaml"], False),
        (["policies/des/faa5/other.yaml"], False),
    ],
)
def test_covers_pair_reads_a_historical_root_manifest_both_ways(entries, names):
    raw = json.dumps({"applied_files": [{"path": p} for p in entries]}).encode()
    assert receipt.covers_pair(raw, path=HISTORICAL, primary=PRIMARY) is names
    # The canonical position lists repository paths only.
    assert receipt.covers_pair(raw, path=CANONICAL, primary=PRIMARY) is (
        entries == [PRIMARY]
    )
