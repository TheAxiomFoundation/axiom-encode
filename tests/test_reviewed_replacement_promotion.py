"""The reviewed replacement writer: promote-reviewed-candidate --replace.

Slice 4 of the reviewed replacement lane. Switched off; with the switches on
(tests only) it signs one receipt manifest and installs it in one journaled
transaction that supersedes every owner manifest of the path.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import axiom_encode.cli as cli
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_receipt as receipt
from tests.test_cli import AXIOM_ENCODE_TEST_VERSION, TEST_APPLY_SIGNING_BROKER

CITATION = "us/statute/7/2015/f"
PRIMARY = "us/statutes/7/2015/f.yaml"
COMPANION = "us/statutes/7/2015/f.test.yaml"
IMPORTER = "us/statutes/7/2015/g.yaml"
CANONICAL, JURISDICTION, HISTORICAL = receipt.owner_layout_paths(PRIMARY)
GIT_ENV = {
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
}
V5 = {"schema_version": "axiom-encode/applied-rulespec/v5", "tool": receipt.TOOL}
V1_MANUAL = {"schema_version": "axiom-encode/applied-rulespec/v1", "backend": "manual"}
V1_GENERATED = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "backend": "openai",
}
REPAIR = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "runner": "deterministic-repair",
}
SITUATIONS = {
    "verified-v5": {CANONICAL: V5},
    "v1-manual": {JURISDICTION: V1_MANUAL},
    "v1-generated": {CANONICAL: V1_GENERATED},
    "deterministic-repair": {HISTORICAL: REPAIR},
    "two-owners": {CANONICAL: V1_GENERATED, JURISDICTION: V1_MANUAL},
    "no-owner": {},
}


def sha(raw: bytes | None) -> str | None:
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **GIT_ENV},
    ).stdout.strip()


def module(comment: str, *, rules: str = "rules: []\n") -> bytes:
    return (
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        f"    corpus_citation_path: {CITATION}\n"
        f"    source_sha256: {'a' * 64}\n" + rules + f"# {comment}\n"
    ).encode()


class Writer:
    """A candidate checkout and one replacement promotion run, stubbed outside."""

    def __init__(self, tmp_path: Path, situation: str, *, importer: bool = False):
        self.tmp_path = tmp_path
        self.repo = tmp_path / "rulespec-us"
        self.repo.mkdir()
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.email", "test@example.com")
        git(self.repo, "config", "user.name", "Test User")
        self.owners = {
            path: (json.dumps(payload, sort_keys=True) + "\n").encode()
            for path, payload in SITUATIONS[situation].items()
        }
        self.write(PRIMARY, module("old"))
        self.write(COMPANION, b"[]  # old\n")
        if importer:
            self.write(
                IMPORTER,
                b"format: rulespec/v1\nimports:\n  - us:statutes/7/2015/f\nrules: []\n",
            )
        for path, raw in self.owners.items():
            self.write(path, raw)
        self.base = self.commit("base")
        self.write(PRIMARY, module("new"))
        self.write(COMPANION, b"[]  # new\n")
        self.head = self.commit("candidate")
        self.record = self.admission_record()
        self.live_record = self.record
        self.verifications = 0
        self.signed = 0
        self.validated: list[object] = []
        self.fail_post_install = False
        self.args = SimpleNamespace(
            repo=self.repo,
            axiom_rules_path=tmp_path / "axiom-rules-engine",
            corpus_path=tmp_path / "axiom-corpus",
            rulespec_dependency_root=[],
            rulespec_path=PRIMARY,
            citation=CITATION,
            reviewed_rulespec_ref=self.head,
            run_id="12345",
            replace=True,
        )
        for directory in (self.args.axiom_rules_path, self.args.corpus_path):
            directory.mkdir(exist_ok=True)
        self.behavior_change_record = None
        self.generator = {"identity": "codex:gpt-5", "evidence_sha256": "3" * 64}

    def write(self, path: str, raw: bytes) -> None:
        target = self.repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)

    def commit(self, message: str) -> str:
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", message)
        return git(self.repo, "rev-parse", "HEAD")

    def blob(self, commit: str, path: str) -> bytes | None:
        try:
            return subprocess.run(
                ["git", "-C", str(self.repo), "show", f"{commit}:{path}"],
                check=True,
                capture_output=True,
            ).stdout
        except subprocess.CalledProcessError:
            return None

    def admission_record(self) -> dict:
        owner = sorted(self.owners)[0] if self.owners else None
        return {
            "authorizes_signing": False,
            "base_commit": self.base,
            "candidate_commit": self.head,
            "citation": CITATION,
            "companion": {
                "new_sha256": sha(self.blob(self.head, COMPANION)),
                "old_sha256": sha(self.blob(self.base, COMPANION)),
            },
            "pr": 42,
            "predecessor": None
            if owner is None
            else {
                "class": "v1-manual",
                "path": owner,
                "sha256": sha(self.owners[owner]),
                "signature_verified": False,
            },
            "primary": {
                "new_sha256": sha(self.blob(self.head, PRIMARY)),
                "old_sha256": sha(self.blob(self.base, PRIMARY)),
            },
            "repository": "TheAxiomFoundation/rulespec-us",
            "rulespec_path": PRIMARY,
            "schema": admission.RECORD_SCHEMA,
        }

    def _verify_candidate(self, selector):
        assert selector.head == self.head and selector.rulespec_path == PRIMARY
        self.verifications += 1
        return self.live_record if self.verifications > 1 else self.record

    def _validate(self, result, **_kwargs):
        self.validated.append(vars(result).get(cli._REVIEWED_REPLACEMENT_BASELINE_ATTR))
        setattr(
            result,
            cli._APPLY_VALIDATION_SNAPSHOT_ATTR,
            {
                "manifest_validation_execution": {
                    "schema": "axiom-encode/apply-validation-execution/v2"
                }
            },
        )
        return True, [], {}

    def _sign(self, payload, broker):
        self.signed += 1
        return self._real_sign(payload, broker)

    def _verify_installed(self, repo, relative, **_kwargs):
        if self.fail_post_install:
            return None, "", "d" * 64, ["signature mismatch"]
        return {}, "", "d" * 64, []

    def run(self, monkeypatch, *, receipt_on=True, admission_on=True):
        monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", receipt_on)
        monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", admission_on)
        runtime = self.tmp_path / "runtime-attestation.json"
        runtime.write_text(
            json.dumps(
                {
                    "reviewed_replacement_admission": {
                        "workflow_commit": "e" * 40,
                        "selector": {
                            "country": "us",
                            "pr": 42,
                            "head": self.head,
                            "citation": CITATION,
                            "rulespec_path": PRIMARY,
                            "branch": "codex/candidate",
                            "run_id": "12345",
                        },
                        "record": self.record,
                        "generator": self.generator,
                        "behavior_change_record": self.behavior_change_record,
                    }
                }
            )
        )
        monkeypatch.setenv(cli._TRUSTED_RUNTIME_ENV, "1")
        self._real_sign = cli._sign_applied_encoding_manifest
        stubs = {
            "_load_trusted_runtime_attestation": {
                "return_value": {"path": str(runtime), "commit": "e" * 40}
            },
            "_recover_apply_transaction": {},
            "load_rulespec_local_corpus_release": {"return_value": object()},
            "_manifest_primary_source_verifications": {
                "return_value": ([], "rulespec-us/us")
            },
            "resolve_corpus_source_unit": {
                "return_value": SimpleNamespace(
                    body="source\n",
                    amendment_documents=(),
                    source_attestation={"requested_corpus_citation_path": CITATION},
                )
            },
            "_run_generated_encoding_overlay_validation": {
                "side_effect": self._validate
            },
            "_require_clean_axiom_encode_git_provenance": {
                "return_value": {
                    "root": "/opt/axiom-verification",
                    "commit": "b" * 40,
                    "dirty_tracked": False,
                    "version": AXIOM_ENCODE_TEST_VERSION,
                    "version_commit": "b" * 40,
                    "identity_source": "trusted-runtime-attestation",
                }
            },
            "verify_rulespec_validation_waiver_set": {"return_value": "c" * 64},
            "_target_uses_per_file_waiver_bindings": {"return_value": False},
            "_current_guard_encoder_execution_identity": {"return_value": {}},
            "_load_verified_applied_encoding_manifest_payload": {
                "side_effect": self._verify_installed
            },
            "_sign_applied_encoding_manifest": {"side_effect": self._sign},
        }
        with contextlib.ExitStack() as stack:
            for name, kwargs in stubs.items():
                stack.enter_context(patch(f"axiom_encode.cli.{name}", **kwargs))
            stack.enter_context(
                patch.object(
                    admission,
                    "verify_replacement_candidate",
                    side_effect=self._verify_candidate,
                )
            )
            signer = stack.enter_context(
                patch("axiom_encode.cli._isolated_apply_manifest_signer")
            )
            signer.return_value.__enter__.return_value = TEST_APPLY_SIGNING_BROKER
            cli.cmd_promote_reviewed_candidate(self.args)

    def status(self) -> set[str]:
        return set(
            subprocess.run(
                ["git", "-C", str(self.repo), "status", "--porcelain=v1", "-uall"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
        )

    def assert_untouched(self):
        assert self.status() == set()
        assert self.signed == 0


@pytest.mark.parametrize("situation", sorted(SITUATIONS))
def test_replacement_supersedes_every_owner(tmp_path, monkeypatch, situation):
    run = Writer(tmp_path, situation)
    run.run(monkeypatch)
    payload = json.loads((run.repo / CANONICAL).read_text())
    binding = payload[receipt.BINDING_FIELD]
    assert payload["tool"] == cli.APPLIED_ENCODING_REVIEWED_CANDIDATE_TOOL
    assert binding["base_commit"] == run.base
    assert binding["candidate_commit"] == run.head
    assert binding["predecessor"]["primary_sha256"] == sha(run.blob(run.base, PRIMARY))
    assert {
        o["path"]: o["sha256"] for o in binding["predecessor"]["superseded_manifests"]
    } == {path: sha(raw) for path, raw in run.owners.items()}
    assert binding["admission_record_sha256"] == receipt.canonical_json_sha256(
        run.record
    )
    assert binding["generator"] == run.generator
    assert binding["validator"]["axiom_encode_commit"] == "b" * 40
    assert not cli._applied_encoding_manifest_signature_issue(
        payload, TEST_APPLY_SIGNING_BROKER
    )
    expected = {(" M " if CANONICAL in run.owners else "?? ") + CANONICAL} | {
        " D " + path for path in run.owners if path != CANONICAL
    }
    assert run.status() == expected
    # The dependents baseline is the base tree's jurisdiction, not the checkout.
    assert len(run.validated) == 1
    baseline = run.validated[0]
    assert baseline.name == "us" and baseline.parent.name == "rulespec-us"
    assert baseline.parent != run.repo
    assert run.verifications == 2 and run.signed == 1
    # The downstream guard check accepts what was installed.
    assert (
        cli._guard_reviewed_replacement_issues(
            run.repo,
            changed=[CANONICAL, PRIMARY, COMPANION, *run.owners],
            base_ref=run.base,
            head_ref="HEAD",
            base_tree_cache={},
            roots=tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS)),
        )
        == []
    )


def test_importer_is_bound_as_a_dependent(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual", importer=True)
    run.run(monkeypatch)
    binding = json.loads((run.repo / CANONICAL).read_text())[receipt.BINDING_FIELD]
    assert binding["dependents"] == [
        {
            "path": IMPORTER,
            "sha256": sha((run.repo / IMPORTER).read_bytes()),
            "kind": "importer",
        }
    ]


@pytest.mark.parametrize(
    ("receipt_on", "admission_on"), [(False, False), (False, True), (True, False)]
)
def test_switches_off_refuse_before_anything(
    tmp_path, monkeypatch, receipt_on, admission_on
):
    run = Writer(tmp_path, "v1-manual")
    with pytest.raises(ValueError, match="switched off"):
        run.run(monkeypatch, receipt_on=receipt_on, admission_on=admission_on)
    run.assert_untouched()
    assert run.verifications == 0


def test_without_replace_the_new_module_branch_runs(tmp_path, monkeypatch):
    run = Writer(tmp_path, "no-owner")
    run.args.replace = False
    with patch.object(cli, "_cmd_promote_reviewed_replacement") as writer:
        with pytest.raises(ValueError):
            run.run(monkeypatch)
    writer.assert_not_called()


def test_unadmitted_head_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.record = dict(run.record, candidate_commit="f" * 40)
    with pytest.raises(ValueError, match="does not match this operation"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_admission_that_moved_before_signing_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.live_record = dict(run.record, pr=43)
    with pytest.raises(ValueError, match="no longer current"):
        run.run(monkeypatch)
    run.assert_untouched()


@pytest.mark.parametrize("which", ["primary", "companion"])
def test_candidate_bytes_other_than_admitted_refuse(tmp_path, monkeypatch, which):
    run = Writer(tmp_path, "v1-manual")
    run.record = json.loads(json.dumps(run.record))
    run.record[which]["new_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="differ from its admission record"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_wrong_predecessor_digest_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.record = json.loads(json.dumps(run.record))
    run.record["primary"]["old_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="differ from its admission record"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_stale_base_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    git(run.repo, "checkout", "-q", "-b", "side", run.base)
    run.write("us/other.txt", b"x\n")
    side = run.commit("side")
    git(run.repo, "checkout", "-q", "main")
    run.record = dict(run.record, base_commit=side)
    with pytest.raises(ValueError, match="not an ancestor"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_admitted_owner_missing_from_census_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "no-owner")
    run.record = dict(
        run.record,
        predecessor={"class": "v1-manual", "path": JURISDICTION, "sha256": "1" * 64},
    )
    with pytest.raises(ValueError, match="not in the base census"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_no_predecessor_with_owner_at_base_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.record = dict(run.record, predecessor=None)
    with pytest.raises(ValueError, match="names no predecessor owner"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_undeclared_rule_removal_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    git(run.repo, "checkout", "-q", run.base)
    git(run.repo, "checkout", "-q", "-B", "main")
    rule = (
        "rules:\n  - name: limit\n    kind: parameter\n    dtype: Rate\n"
        "    versions:\n      - effective_from: '0001-01-01'\n        formula: '1'\n"
    )
    run.write(PRIMARY, module("old", rules=rule))
    run.base = run.commit("base with a rule")
    run.owners = {JURISDICTION: run.blob(run.base, JURISDICTION)}
    run.write(PRIMARY, module("new"))
    run.head = run.commit("candidate removes the rule")
    run.record = run.admission_record()
    run.live_record = run.record
    run.args.reviewed_rulespec_ref = run.head
    with pytest.raises(ValueError, match="replacement_check refused"):
        run.run(monkeypatch)
    run.assert_untouched()
    # Declared, with no reader: admitted.
    run.behavior_change_record = {
        "schema": "axiom-encode/replacement-behavior-change/v1",
        "replaced": PRIMARY,
        "source_change": {"citation": CITATION},
        "removed_exports": [{"name": "limit", "reason": "repealed"}],
    }
    run.verifications = 0
    run.run(monkeypatch)
    binding = json.loads((run.repo / CANONICAL).read_text())[receipt.BINDING_FIELD]
    assert binding["replacement_check"]["declared_changes_sha256"] == (
        receipt.canonical_json_sha256(run.behavior_change_record)
    )


def test_failed_post_install_check_rolls_back(tmp_path, monkeypatch):
    run = Writer(tmp_path, "two-owners")
    run.fail_post_install = True
    with pytest.raises(RuntimeError, match="failed verification"):
        run.run(monkeypatch)
    assert run.status() == set()
    for path, raw in run.owners.items():
        assert (run.repo / path).read_bytes() == raw


def test_generator_named_as_validator_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.generator = {"identity": "axiom-encode", "evidence_sha256": "3" * 64}
    with pytest.raises(receipt.ReceiptError, match="generator names the central"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_review_is_not_supported_yet(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.args.require_review = True
    with pytest.raises(ValueError, match="generalist review"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_candidate_that_changes_an_owner_manifest_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.write(JURISDICTION, b"{}\n")
    run.head = run.commit("candidate also edits the owner")
    run.record = run.admission_record()
    run.record["predecessor"]["sha256"] = sha(run.owners[JURISDICTION])
    run.live_record = run.record
    run.args.reviewed_rulespec_ref = run.head
    with pytest.raises(ValueError, match="changes owner manifest"):
        run.run(monkeypatch)
    run.assert_untouched()


@pytest.mark.parametrize("value", ["yes", 1])
def test_only_exact_true_selects_the_replacement_mode(tmp_path, monkeypatch, value):
    run = Writer(tmp_path, "no-owner")
    run.args.replace = value
    with patch.object(cli, "_cmd_promote_reviewed_replacement") as writer:
        with pytest.raises(ValueError):
            run.run(monkeypatch)
    writer.assert_not_called()
