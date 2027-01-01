"""The reviewed replacement writer: promote-reviewed-candidate --replace.

Slice 4 of the reviewed replacement lane. Switched off; with the switches on
(tests only) it signs one receipt manifest and installs it in one journaled
transaction that supersedes every owner manifest of the path.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import axiom_encode.cli as cli
from axiom_encode import candidate_review_status as review_status
from axiom_encode import reviewed_replacement_admission as admission
from axiom_encode import reviewed_replacement_receipt as receipt
from axiom_encode import reviewed_replacement_review as replacement_review
from axiom_encode import reviewed_replacement_run as run_binding
from axiom_encode import reviewed_replacement_universe as universe
from axiom_encode.reviewed_pr_admission import AdmissionError
from tests.environment_assertions import (
    Names,
    environment_variable,
    hides_environment,
    raising,
)
from tests.surrounding_context_fixtures import (
    ancestor_text_of,
    stub_surrounding_context,
)
from tests.test_cli import AXIOM_ENCODE_TEST_VERSION, TEST_APPLY_SIGNING_BROKER

# Test Git calls use the real binary by absolute path: the trusted wrapper
# that some tests put on PATH admits only the writer's own commands.
GIT = shutil.which("git")
REAL_VERIFY = admission.verify_replacement_candidate
ROOT = "/repos/TheAxiomFoundation/rulespec-us"
PR_PATH = ROOT + "/pulls/42"
CITATION = "us/statute/7/2015/f"
PRIMARY = "us/statutes/7/2015/f.yaml"
COMPANION = "us/statutes/7/2015/f.test.yaml"
IMPORTER = "us/statutes/7/2015/g.yaml"
CANONICAL, JURISDICTION, HISTORICAL = receipt.owner_layout_paths(PRIMARY)
GIT_ENV = {
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
}
PAIR = [{"path": PRIMARY}, {"path": COMPANION}]
# The same pair, as a jurisdiction-layout manifest lists it (relative).
PAIR_IN_JURISDICTION = [
    {"path": PRIMARY.split("/", 1)[1]},
    {"path": COMPANION.split("/", 1)[1]},
]
V5 = {
    "schema_version": "axiom-encode/applied-rulespec/v5",
    "tool": receipt.TOOL,
    "applied_files": PAIR,
}
V1_MANUAL = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "backend": "manual",
    "applied_files": PAIR_IN_JURISDICTION,
}
V1_GENERATED = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "backend": "openai",
    "applied_files": PAIR,
}
REPAIR = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "runner": "deterministic-repair",
    "applied_files": PAIR,
}
# A manifest of another module that only stands at an owner position.
OTHER_MODULE = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "backend": "manual",
    "applied_files": [{"path": "us-tn/statutes/7/2015/f.yaml"}],
}
# A pre-monorepo owner at the historical-root position (shape of
# .axiom/encoding-manifests/statutes/7/2014/a.json): paths without the
# jurisdiction, the unit as citation. Admission supersedes it (gap D1).
PRE_MONOREPO = {
    "schema_version": "axiom-encode/applied-rulespec/v1",
    "backend": "codex",
    "tool": "axiom-encode encode --apply",
    "citation": CITATION,
    "applied_files": PAIR_IN_JURISDICTION,
}
SITUATIONS = {
    "pre-monorepo-v1": {HISTORICAL: PRE_MONOREPO},
    "verified-v5": {CANONICAL: V5},
    "v1-manual": {JURISDICTION: V1_MANUAL},
    "v1-generated": {CANONICAL: V1_GENERATED},
    "deterministic-repair": {HISTORICAL: REPAIR},
    "two-owners": {CANONICAL: V1_GENERATED, JURISDICTION: V1_MANUAL},
    "ignored-at-position": {JURISDICTION: V1_MANUAL, HISTORICAL: OTHER_MODULE},
    "no-owner": {},
}


def sha(raw: bytes | None) -> str | None:
    return None if raw is None else hashlib.sha256(raw).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [GIT, "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=Names({"PATH": os.environ.get("PATH", os.defpath), **GIT_ENV}),
    ).stdout.strip()


# One rule: a module that encodes nothing is a non_computational unit, which
# promotion refuses before any validation.
STAND_IN_RULES = (
    "rules:\n"
    "  - name: probe_flag\n"
    "    kind: parameter\n"
    "    dtype: Judgment\n"
    "    versions:\n"
    "      - effective_from: '2020-01-01'\n"
    "        formula: 'true'\n"
)


def module(comment: str, *, rules: str = STAND_IN_RULES) -> bytes:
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
        self.admitted = self.record
        self.live_record = self.record
        self.verifications = 0
        self.real_verifications = 0
        # The writer's live GitHub reads (the PR and the two refs); every
        # other read of its re-verification comes from the checkout.
        self.live_reads: list[str] = []
        # Run the real verifier even when a test changed the attested record.
        self.force_real = False
        self.wrapper = False
        self.signed = 0
        self.validated: list[object] = []
        self.validation_kwargs: list[dict] = []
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
            require_review=False,
            require_review_record=None,
        )
        for directory in (self.args.axiom_rules_path, self.args.corpus_path):
            directory.mkdir(exist_ok=True)
        # Reviews the writer asked for: it makes none (``_no_review``).
        self.reviews: list[Path] = []
        # The locally made review the writer verifies: its record document
        # (``args.require_review_record``) and its binding, which the trusted
        # admission carries. ``run`` makes them as the local step does, unless
        # the test did (``_bound_review``) or gives none (``arm_review``).
        self.arm_review = True
        self.review_binding: dict | None = None
        # The member is present and holds null (``None`` above omits it).
        self.null_binding = False
        # The trusted review status the root provisioner admitted (the run
        # admission member ``review_status``); ``_bound_review`` makes it name
        # the digest of the record and binding it builds.
        self.review_status: object = {
            "creator_id": 424242,
            "creator_login": "review-machine",
            "description": review_status.REPLACEMENT_DESCRIPTION_PREFIX + "8" * 64,
        }
        # The run admission the root provisioner attests next to the writer
        # member; ``run_admission`` overrides it, ``revoked`` makes the live
        # run revalidation refuse, ``events`` orders it against the signature.
        self.run_admission: dict | None = None
        self.omit_run_admission = False
        self.revoked: Exception | None = None
        self.events: list[str] = []
        self.revalidated: list[dict] = []
        self.behavior_change_record = None
        self.generator = {"identity": "codex:gpt-5", "evidence_sha256": "3" * 64}
        # The real tools of whole-tree validation (the ``tools`` fixture);
        # a test that reaches that stage without them fails.
        self.tools: universe.Tools | None = None
        self.tool_requests: list[dict] = []

    @hides_environment
    def _tools(self, **kwargs):
        self.tool_requests.append(kwargs)
        if self.tools is None:
            raise ValueError("this test supplies no whole-tree validation tools")
        return self.tools

    def read_set(self, commit: str) -> dict:
        listing = subprocess.run(
            [
                GIT,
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
        ).stdout
        ignored = {
            item["path"] for item in self.record["predecessor"]["ignored_at_position"]
        }
        install = frozenset({CANONICAL, *(p for p in self.owners if p not in ignored)})
        return receipt.read_set(listing, install)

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
                [GIT, "-C", str(self.repo), "show", f"{commit}:{path}"],
                check=True,
                capture_output=True,
            ).stdout
        except subprocess.CalledProcessError:
            return None

    def github(self) -> dict:
        """GitHub's JSON for PR 42 (base -> head), served from the local Git."""

        def tree(commit: str) -> dict:
            listing = subprocess.run(
                [GIT, "-C", str(self.repo), "ls-tree", "-r", "-t", "-z", commit],
                check=True,
                capture_output=True,
            ).stdout
            entries = []
            for record in filter(None, listing.split(b"\0")):
                meta, _tab, path = record.partition(b"\t")
                mode, kind, oid = meta.decode().split()
                entries.append(
                    {"path": path.decode(), "mode": mode, "type": kind, "sha": oid}
                )
            return {"truncated": False, "tree": entries}

        names = subprocess.run(
            [
                GIT,
                "-C",
                str(self.repo),
                "diff",
                "--name-status",
                "-z",
                self.base,
                self.head,
            ],
            check=True,
            capture_output=True,
        ).stdout.split(b"\0")
        status = {"M": "modified", "A": "added", "D": "removed"}
        changed = [
            {"filename": names[i + 1].decode(), "status": status[names[i].decode()]}
            for i in range(0, len(names) - 1, 2)
        ]
        identity = {
            "number": 42,
            "state": "open",
            "merged": False,
            "changed_files": len(changed),
            "head": {
                "sha": self.head,
                "ref": "codex/candidate",
                "repo": {"full_name": "TheAxiomFoundation/rulespec-us"},
            },
            "base": {
                "sha": self.base,
                "ref": "main",
                "repo": {"full_name": "TheAxiomFoundation/rulespec-us"},
            },
            "user": {"id": 110687043},
        }
        api = {
            PR_PATH: identity,
            ROOT + "/git/ref/heads/main": {"object": {"sha": self.base}},
            ROOT + f"/compare/{self.base}...{self.head}": {
                "status": "ahead",
                "merge_base_commit": {"sha": self.base},
                "files": changed,
            },
            ROOT + "/git/ref/heads/codex%2Fcandidate": {"object": {"sha": self.head}},
            PR_PATH + "/files?per_page=100&page=1": changed,
        }
        for commit in (self.base, self.head):
            listed = tree(commit)
            api[ROOT + f"/git/trees/{commit}?recursive=1"] = listed
            for item in listed["tree"]:
                if item["type"] != "blob":
                    continue
                raw = subprocess.run(
                    [GIT, "-C", str(self.repo), "cat-file", "blob", item["sha"]],
                    check=True,
                    capture_output=True,
                ).stdout
                api[ROOT + f"/git/blobs/{item['sha']}"] = {
                    "sha": item["sha"],
                    "size": len(raw),
                    "encoding": "base64",
                    "content": base64.b64encode(raw).decode(),
                    "node_id": "x",
                    "url": "x",
                }
        return api

    def fetch(self, path: str):
        return json.loads(json.dumps(self.api[path]))

    def live(self, path: str):
        self.live_reads.append(path)
        return self.fetch(path)

    def admission_record(self) -> dict:
        """What the real slice 1-2 verifier admits, read from fake GitHub."""
        self.api = self.github()
        with pytest.MonkeyPatch.context() as switch:
            switch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
            return REAL_VERIFY(self.selector(), fetch=self.fetch)

    def selector(self):
        return admission.ReplacementSelector(
            "us", 42, self.head, CITATION, PRIMARY, "codex/candidate"
        )

    def builder_record(self) -> dict:
        """The record of the real slice 1-2 builder, census from the base."""
        with pytest.MonkeyPatch.context() as switch:
            switch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
            expected_files = {PRIMARY: sha(self.blob(self.base, PRIMARY))}
            if self.blob(self.base, COMPANION) is not None:
                expected_files[COMPANION] = sha(self.blob(self.base, COMPANION))
            owners = []
            for layout, path in zip(
                admission.LAYOUTS, (CANONICAL, JURISDICTION, HISTORICAL)
            ):
                raw = self.blob(self.base, path)
                if raw is None:
                    continue
                evidence = admission.owner_evidence(
                    raw,
                    expected_files=expected_files,
                    primary=PRIMARY,
                    citation=CITATION,
                    layout=layout,
                )
                owners.append(
                    {
                        "path": path,
                        "layout": layout,
                        "blob_sha": admission._git_blob_sha(raw),
                        "sha256": sha(raw),
                        "size": len(raw),
                        "evidence": evidence["label"],
                        "reasons": evidence["reasons"],
                        "signature_verified": False,
                        "binds_current_bytes": evidence["binds_current_bytes"],
                        "coverage": "exact",
                    }
                )
            return admission.replacement_admission_record(
                repository="TheAxiomFoundation/rulespec-us",
                pr=42,
                base_commit=self.base,
                candidate_commit=self.head,
                citation=CITATION,
                rulespec_path=PRIMARY,
                old_primary_sha256=sha(self.blob(self.base, PRIMARY)),
                new_primary_sha256=sha(self.blob(self.head, PRIMARY)),
                old_companion_sha256=sha(self.blob(self.base, COMPANION)),
                new_companion_sha256=sha(self.blob(self.head, COMPANION)),
                owners=owners,
            )

    def _verify_candidate(self, selector, *, fetch):
        assert selector.head == self.head and selector.rulespec_path == PRIMARY
        self.verifications += 1
        if self.force_real or (
            self.record is self.admitted and self.live_record is self.record
        ):
            # The real verifier, on the writer's reader: what GitHub serves
            # now for the PR and the refs (``live``), the checkout otherwise.
            self.real_verifications += 1
            return REAL_VERIFY(selector, fetch=fetch)
        # A test that tampers with the attested record reaches the writer's
        # own checks only when the live re-verification agrees with it.
        return self.live_record if self.verifications > 1 else self.record

    @hides_environment
    def _validate(self, result, **_kwargs):
        self.validated.append(vars(result).get(cli._REVIEWED_REPLACEMENT_BASELINE_ATTR))
        self.validation_kwargs.append(_kwargs)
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

    @hides_environment
    def _no_review(self, relative_path, *_args, **_kwargs):
        self.reviews.append(relative_path)
        raise AssertionError("the replacement writer never calls a reviewer")

    def _revalidate_run(self, expected):
        self.events.append("revalidate")
        self.revalidated.append(expected)
        if self.revoked is not None:
            raise self.revoked
        return expected

    def _sign(self, payload, broker):
        self.events.append("sign")
        self.signed += 1
        return self._real_sign(payload, broker)

    @hides_environment
    def _verify_installed(self, repo, relative, **_kwargs):
        if self.fail_post_install:
            return None, "", "d" * 64, ["signature mismatch"]
        return {}, "", "d" * 64, []

    def run(self, monkeypatch, *, receipt_on=True, admission_on=True):
        if (
            self.arm_review
            and self.args.replace is True
            and self.args.require_review_record is None
        ):
            _bound_review(self, self.tmp_path)
        monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", receipt_on)
        monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", admission_on)
        monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)
        runtime = self.tmp_path / "runtime-attestation.json"
        bound = (
            {}
            if self.review_binding is None
            else {cli.REPLACEMENT_REVIEW_BINDING_MEMBER: self.review_binding}
        )
        if self.null_binding:
            bound = {cli.REPLACEMENT_REVIEW_BINDING_MEMBER: None}
        selector = {
            "country": "us",
            "pr": 42,
            "head": self.head,
            "citation": CITATION,
            "rulespec_path": PRIMARY,
            "branch": "codex/candidate",
            "run_id": "12345",
        }
        run_admission = (
            self.run_admission
            if self.run_admission is not None
            else {
                "workflow_commit": "e" * 40,
                "selector": selector,
                "record": self.record,
                "review_status": self.review_status,
            }
        )
        runtime.write_text(
            json.dumps(
                {
                    "reviewed_replacement_admission": {
                        **bound,
                        "workflow_commit": "e" * 40,
                        "selector": selector,
                        "record": self.record,
                        "generator": self.generator,
                        "behavior_change_record": self.behavior_change_record,
                    },
                    **(
                        {}
                        if self.omit_run_admission
                        else {"reviewed_replacement_run": run_admission}
                    ),
                }
            )
        )
        monkeypatch.setenv(cli._TRUSTED_RUNTIME_ENV, "1")
        if self.wrapper:
            # The provisioned trusted Git wrapper, with its real argument
            # policy, is the only `git` the writer finds.
            from scripts.provision_verification_supervisor import (
                _install_trusted_git_wrapper,
            )

            tools = self.tmp_path / "trusted-tools"
            tools.mkdir(exist_ok=True)
            if not (tools / "git").exists():
                _install_trusted_git_wrapper(tools, Path(sys.executable), Path(GIT))
            monkeypatch.setenv(
                "PATH", f"{tools}{os.pathsep}{environment_variable('PATH')}"
            )
        self._real_sign = cli._sign_applied_encoding_manifest
        stubs = {
            "_load_trusted_runtime_attestation": {
                "return_value": {"path": str(runtime), "commit": "e" * 40}
            },
            # The replacement admission takes the runtime and its document
            # from one bounded read.
            "_load_trusted_runtime_attestation_document": {
                "side_effect": lambda: (
                    {"path": str(runtime), "commit": "e" * 40},
                    json.loads(runtime.read_text()),
                )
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
            "_review_staged_rulespec_pair": {"side_effect": self._no_review},
            # Only where the tools are; whole-tree validation runs for real.
            "_reviewed_replacement_universe_tools": {"side_effect": self._tools},
        }
        with contextlib.ExitStack() as stack:
            stack.enter_context(stub_surrounding_context())
            for name, kwargs in stubs.items():
                stack.enter_context(patch(f"axiom_encode.cli.{name}", **kwargs))
            stack.enter_context(
                patch.object(
                    admission,
                    "verify_replacement_candidate",
                    side_effect=self._verify_candidate,
                )
            )
            # The writer's default GitHub reader.
            stack.enter_context(
                patch.object(admission, "github_json", side_effect=self.live)
            )
            stack.enter_context(
                patch.object(
                    run_binding,
                    "revalidate_replacement_run",
                    side_effect=self._revalidate_run,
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
                [GIT, "-C", str(self.repo), "status", "--porcelain=v1", "-uall"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
        )

    def assert_untouched(self):
        assert self.status() == set()
        assert self.signed == 0


@pytest.fixture
def tools(real_engine, real_program_tools, monkeypatch) -> universe.Tools:
    """The real validation engine, program engine and composer."""
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)
    composer = real_program_tools.composer
    return universe.Tools(
        validation_engine=real_engine.binary,
        program_engine=real_program_tools.program_engine,
        composer=composer,
        identities={
            "validation_engine": universe.validation_engine_identity(
                real_engine.binary
            ),
            "program_engine": universe.program_engine_identity(
                real_program_tools.program_engine,
                real_program_tools.program_engine_commit,
            ),
            # The CI composer has no provisioned runtime attestation.
            "composer": {
                "commit": os.environ.get("AXIOM_COMPOSE_REF") or "0" * 40,
                "package_tree_sha256": "0" * 64,
                "launcher_sha256": sha(composer.read_bytes()),
            },
        },
        validation_engine_checkout=real_engine.root,
    )


@pytest.mark.parametrize("situation", sorted(SITUATIONS))
def test_replacement_supersedes_every_owner(tmp_path, monkeypatch, situation, tools):
    run = Writer(tmp_path, situation)
    run.tools = tools
    run.run(monkeypatch)
    payload = json.loads((run.repo / CANONICAL).read_text())
    binding = payload[receipt.BINDING_FIELD]
    assert payload["tool"] == cli.APPLIED_ENCODING_REVIEWED_CANDIDATE_TOOL
    assert binding["base_commit"] == run.base
    assert binding["candidate_commit"] == run.head
    assert binding["predecessor"]["primary_sha256"] == sha(run.blob(run.base, PRIMARY))
    ignored = {
        item["path"] for item in run.record["predecessor"]["ignored_at_position"]
    }
    superseded = {p: raw for p, raw in run.owners.items() if p not in ignored}
    assert {
        o["path"]: o["sha256"] for o in binding["predecessor"]["superseded_manifests"]
    } == {path: sha(raw) for path, raw in superseded.items()}
    assert binding["predecessor"]["ignored_at_position"] == [
        {"path": path, "sha256": sha(run.owners[path])} for path in sorted(ignored)
    ]
    assert (situation == "ignored-at-position") == bool(ignored)
    assert {
        o["path"]: o["evidence"] for o in binding["predecessor"]["superseded_manifests"]
    } == {o["path"]: o["evidence"] for o in run.record["predecessor"]["owners"]}
    assert run.record["schema"] == admission.RECORD_SCHEMA
    assert binding["admission_record_sha256"] == receipt.canonical_json_sha256(
        run.record
    )
    assert binding["generator"] == run.generator
    assert binding["validator"]["axiom_encode_commit"] == "b" * 40
    assert not cli._applied_encoding_manifest_signature_issue(
        payload, TEST_APPLY_SIGNING_BROKER
    )
    expected = {(" M " if CANONICAL in run.owners else "?? ") + CANONICAL} | {
        " D " + path for path in superseded if path != CANONICAL
    }
    assert run.status() == expected
    # The dependents baseline is the base tree's jurisdiction, not the checkout.
    assert len(run.validated) == 1
    # A reviewed replacement is a new encode: no start is carried from the
    # replaced module, so its validation gets no repair predecessor.
    assert all(
        "repair_predecessor_rulespec" not in kwargs for kwargs in run.validation_kwargs
    )
    baseline = run.validated[0]
    assert baseline.name == "us" and baseline.parent.name == "rulespec-us"
    assert baseline.parent != run.repo
    assert run.verifications == 2 and run.signed == 1
    assert run.real_verifications == 2  # the real slice 1-2 verifier, twice
    # The whole-tree validation that ran is bound: real read sets of both
    # commits, the tool identities, every unit, and no resolver output.
    whole = binding["cross_jurisdiction"]
    assert whole["base_read_set"] == run.read_set(run.base)
    assert whole["candidate_read_set"] == run.read_set(run.head)
    assert whole["tools"] == {k: dict(v) for k, v in tools.identities.items()}
    assert whole["units"] == 1
    assert whole["dependents"] == []
    assert run.tool_requests == [
        {
            "repo_path": run.repo.resolve(),
            "jurisdiction": "us",
            "axiom_rules_path": run.args.axiom_rules_path.resolve(),
            "axiom_compose_path": None,
        }
    ]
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


@pytest.mark.parametrize("writer_on", [True, False])
def test_the_replaced_module_reaches_validation_and_the_start_writer(
    tmp_path, monkeypatch, writer_on
):
    """Its base bytes, and only while the manifest can label a carried start.

    Whole-tree validation is stubbed, so this needs no engine. The run stops
    in the writer, or at the receipt when the writer is off.
    """

    from axiom_encode import start_basis_manifest
    from axiom_encode.harness.start_date_evidence import ReplacedModule

    class Stop(Exception):
        pass

    run = Writer(tmp_path, "v1-manual")
    run.tools = SimpleNamespace(identities={})
    seen = {}
    validate = run._validate

    def validated(result, **kwargs):
        seen["validation"] = vars(result).get(cli._REPLACED_MODULE_ATTR)
        return validate(result, **kwargs)

    writer = Mock(side_effect=raising(Stop))
    monkeypatch.setattr(run, "_validate", validated)
    monkeypatch.setattr(receipt, "build_binding", Mock(side_effect=raising(Stop)))
    monkeypatch.setattr(start_basis_manifest, "START_BASIS_WRITER_ENABLED", writer_on)
    monkeypatch.setattr(start_basis_manifest, "promotion_start_basis", writer)
    monkeypatch.setattr(
        universe, "validate_replacement", lambda *_a, **_k: {"passed": True}
    )
    monkeypatch.setattr(universe, "binding_field", lambda *_a, **_k: {})
    with pytest.raises(Stop):
        run.run(monkeypatch)
    if writer_on:
        seen["writer"] = writer.call_args.kwargs["replaced_module"]
    assert writer.called is writer_on
    base = ReplacedModule(PRIMARY, run.blob(run.base, PRIMARY).decode())
    assert base.content != run.blob(run.head, PRIMARY).decode()
    assert seen == (
        {"validation": base, "writer": base} if writer_on else {"validation": None}
    )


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


def test_admission_that_moved_before_signing_refuses(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "v1-manual")
    run.tools = tools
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


def _owner(path: str, raw: bytes) -> dict:
    layout = receipt.LAYOUTS[receipt.owner_layout_paths(PRIMARY).index(path)]
    return {
        "path": path,
        "layout": layout,
        "blob_sha": admission._git_blob_sha(raw),
        "sha256": sha(raw),
        "size": len(raw),
        "evidence": "other",
        "reasons": [],
        "signature_verified": False,
        "binds_current_bytes": False,
    }


@pytest.mark.parametrize(
    "defect", ["owner-dropped", "owner-added", "owner-digest", "owner-layout", "base"]
)
def test_census_other_than_admitted_refuses(tmp_path, monkeypatch, defect):
    run = Writer(tmp_path, "two-owners")
    run.record = json.loads(json.dumps(run.record))
    owners = run.record["predecessor"]["owners"]
    if defect == "owner-dropped":
        owners.pop()
        match = "owner census differs"
    elif defect == "owner-added":
        owners.append(_owner(HISTORICAL, b"{}\n"))
        match = "owner census differs"
    elif defect == "owner-digest":
        owners[0]["sha256"] = "9" * 64
        match = "owner census differs"
    elif defect == "owner-layout":
        owners[0]["layout"] = "historical-root"
        match = "owner census differs"
    else:
        run.record["predecessor"]["base_commit"] = run.head
        match = "predecessor differs from the bytes at the base"
    with pytest.raises(ValueError, match=match):
        run.run(monkeypatch)
    run.assert_untouched()


@pytest.mark.parametrize("which", ["primary_sha256", "companion_sha256"])
def test_predecessor_digest_other_than_base_refuses(tmp_path, monkeypatch, which):
    run = Writer(tmp_path, "v1-manual")
    run.record = json.loads(json.dumps(run.record))
    run.record["predecessor"][which] = "9" * 64
    with pytest.raises(ValueError, match="predecessor differs"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_v1_admission_record_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    owner = run.record["predecessor"]["owners"][0]
    run.record = dict(
        run.record,
        schema="axiom-encode/reviewed-rulespec-replacement-admission/v1",
        predecessor={
            "class": "v1-manual",
            "path": owner["path"],
            "sha256": owner["sha256"],
            "signature_verified": False,
        },
    )
    with pytest.raises(
        ValueError,
        match="is not axiom-encode/reviewed-rulespec-replacement-admission/v2",
    ):
        run.run(monkeypatch)
    run.assert_untouched()


def test_undeclared_rule_removal_refuses(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "v1-manual")
    run.tools = tools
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
    run.admitted = run.live_record = run.record
    run.args.reviewed_rulespec_ref = run.head
    # The local step refuses these bytes, so no review of them can exist. The
    # writer does not rely on that: a review that claims them does not help.
    with pytest.raises(ValueError, match="replacement_check did not pass"):
        _bound_review(run, tmp_path)
    _claimed_review(run, tmp_path)
    with pytest.raises(ValueError, match="replacement_check refused"):
        run.run(monkeypatch)
    run.assert_untouched()
    # Declared, with no reader: admitted.
    run.behavior_change_record = {
        "schema": "axiom-encode/replacement-behavior-change/v1",
        "replaced": PRIMARY,
        "source_change": {"citation": CITATION},
        # Characters that only the review binding's canonical form escapes: a
        # reader compares the receipt's digest of this record with the binding's.
        "removed_exports": [{"name": "limit", "reason": "`limit` <repealed> & gone"}],
    }
    run.verifications = 0
    _bound_review(run, tmp_path)
    run.run(monkeypatch)
    binding = json.loads((run.repo / CANONICAL).read_text())[receipt.BINDING_FIELD]
    assert binding["replacement_check"]["removed_exports"] == ["limit"]
    assert binding["replacement_check"]["declared_changes_sha256"] == (
        replacement_review.canonical_sha256(run.behavior_change_record)
    )


def test_failed_post_install_check_rolls_back(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "two-owners")
    run.tools = tools
    run.fail_post_install = True
    with pytest.raises(RuntimeError, match="failed verification"):
        run.run(monkeypatch)
    assert run.status() == set()
    for path, raw in run.owners.items():
        assert (run.repo / path).read_bytes() == raw


def test_generator_named_as_validator_refuses(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "v1-manual")
    run.tools = tools
    named = {"identity": "axiom-encode", "evidence_sha256": "3" * 64}
    # The local step refuses this generator; the binding is made without it,
    # so the review verifies and the receipt itself must refuse.
    _bound_review(run, tmp_path, generator=named)
    run.generator = named
    with pytest.raises(receipt.ReceiptError, match="generator names the central"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_the_review_reads_the_predecessor_and_is_bound(tmp_path):
    """The local step: what the reviewer reads, and what its binding names."""
    from tests.test_candidate_review_record import PASS

    run = Writer(tmp_path, "no-owner")
    made = _local_step(run, tmp_path, output=PASS)
    assert made["exit_status"] == 0 and len(made["seen"]) == 1
    seen = made["seen"][0]
    new_primary = run.blob(run.head, PRIMARY)
    new_companion = run.blob(run.head, COMPANION)
    old_primary = run.blob(run.base, PRIMARY)
    old_companion = run.blob(run.base, COMPANION)
    assert new_primary != old_primary and new_companion != old_companion
    # The reviewer reads the candidate bytes the manifest signs ...
    assert seen["rulespec"] == new_primary and seen["companion"] == new_companion
    # ... with the predecessor pair as context, and the text around the unit.
    context = seen["advisory_context"]
    assert replacement_review.CONTEXT_SCHEMA in context
    assert old_primary.decode() in context
    assert old_companion.decode() in context
    assert ancestor_text_of(CITATION) in seen["surrounding_context"].text
    # All of it is in the prompt the reviewer model gets, not only in the
    # arguments of the call.
    assert len(made["prompts"]) == 1
    prompt = made["prompts"][0]
    for part in (new_primary, new_companion, old_primary, old_companion):
        assert part.decode().strip() in prompt
    assert replacement_review.CONTEXT_SCHEMA in prompt
    assert ancestor_text_of(CITATION) in prompt

    record, binding = made["record"], made["binding"]
    assert record["status"] == "passed"
    inputs = _local_inputs(run, tmp_path)
    assert inputs["report"]["form"] == receipt.FORM_SAME_PATH
    assert context == inputs["context"]
    assert (
        replacement_review.binding_problems(
            binding,
            rulespec_path=PRIMARY,
            base_commit=run.base,
            old_rulespec=old_primary,
            old_companion=old_companion,
            new_rulespec=new_primary,
            new_companion=new_companion,
            check_report=inputs["report"],
            behavior_change_record=run.behavior_change_record,
            generator=run.generator,
            review_record=record[cli.GENERALIST_REVIEW_FIELD],
        )
        == []
    )
    # The writer's check admits exactly this record and binding. The signed
    # manifest: test_the_real_local_step_feeds_the_hosted_writer.
    made = _provision_review(run, tmp_path, record, binding, inputs)
    assert _bound_review_call(run, made, run.review_status) == binding


def test_a_failed_review_records_no_binding_and_does_not_admit(tmp_path):
    from tests.test_candidate_review_record import FAIL

    run = Writer(tmp_path, "no-owner")
    made = _local_step(run, tmp_path, output=FAIL)
    assert made["exit_status"] == 1 and len(made["seen"]) == 1
    record = made["record"]
    assert record["status"] == "failed"
    assert made["binding"] is None and not made["binding_file"].exists()
    # Its record cannot sign, not even beside the binding of a passed review
    # of the same bytes and the status that names both.
    passed = _bound_review(run, tmp_path)
    forged = _provision_review(
        run, tmp_path, record, passed["binding"], passed["inputs"]
    )
    with pytest.raises(RuntimeError, match="Nothing was signed"):
        _bound_review_call(run, forged, run.review_status)


def test_a_review_of_other_bytes_records_no_binding_and_does_not_admit(tmp_path):
    # The reviewer's evidence names bytes other than the candidate: the v2
    # record does not pass, so the local step binds nothing.
    from tests.test_candidate_review_record import PASS

    run = Writer(tmp_path, "no-owner")
    # Other content, not only another comment: the record binds the parsed
    # content as well as the raw bytes.
    made = _local_step(
        run, tmp_path, output=PASS, reads=b"reviewed_other_content: true\n"
    )
    assert made["exit_status"] == 1 and len(made["seen"]) == 1
    record = made["record"]
    assert record["status"] != "passed"
    assert made["binding"] is None and not made["binding_file"].exists()
    passed = _bound_review(run, tmp_path)
    forged = _provision_review(
        run, tmp_path, record, passed["binding"], passed["inputs"]
    )
    with pytest.raises(RuntimeError, match="Nothing was signed"):
        _bound_review_call(run, forged, run.review_status)


def test_candidate_that_changes_an_owner_manifest_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.write(JURISDICTION, b"{}\n")
    run.head = run.commit("candidate also edits the owner")
    run.record = run.builder_record()  # the real verifier refuses it first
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


# --- Review round 1 ------------------------------------------------------------


@pytest.mark.parametrize(
    "situation", ["two-owners", "no-owner", "deterministic-repair"]
)
def test_writer_runs_under_the_trusted_git_wrapper(
    tmp_path, monkeypatch, situation, tools
):
    run = Writer(tmp_path, situation, importer=True)
    run.tools = tools
    run.wrapper = True
    run.run(monkeypatch)
    assert (run.repo / CANONICAL).is_file()
    assert run.real_verifications == 2


def test_wrapper_refuses_the_commands_the_writer_no_longer_uses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "no-owner")
    run.wrapper = True
    with pytest.raises(ValueError):  # anything: we only want PATH set up
        run.run(monkeypatch)
    wrapper = str(tmp_path / "trusted-tools" / "git")
    for arguments in (
        ["archive", "--format=tar", run.base],
        ["cat-file", "blob", f"{run.base}:{PRIMARY}"],
    ):
        refused = subprocess.run(
            [wrapper, "-C", str(run.repo), *arguments], capture_output=True
        )
        assert refused.returncode == 126, arguments


def test_stray_change_during_the_run_rolls_back(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "two-owners")
    run.tools = tools
    validate = run._validate

    def stray(result, **kwargs):
        (run.repo / "stray.txt").write_text("left by validation\n")
        return validate(result, **kwargs)

    run._validate = stray
    with pytest.raises(RuntimeError, match="changed paths other than"):
        run.run(monkeypatch)
    # Rolled back: the owners are back, no receipt, only the stray file.
    assert run.status() == {"?? stray.txt"}
    for path, raw in run.owners.items():
        assert (run.repo / path).read_bytes() == raw


def test_head_moved_after_admission_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    run.write("us/other.yaml", b"format: rulespec/v1\nrules: []\n")
    run.commit("HEAD moves past the admitted candidate")
    with pytest.raises(ValueError, match="does not match its exact ref"):
        run.run(monkeypatch)
    assert run.signed == 0 and not (run.repo / CANONICAL).exists()


def _help(monkeypatch) -> str:
    import io

    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.setattr(
        sys, "argv", ["axiom-encode", "promote-reviewed-candidate", "--help"]
    )
    out = io.StringIO()
    with contextlib.redirect_stdout(out), pytest.raises(SystemExit):
        cli.main()
    return out.getvalue()


def test_switched_off_help_is_mains(monkeypatch):
    pinned = (
        Path(__file__).parent
        / "fixtures/reviewed_replacement/promote_reviewed_candidate_help_main.txt"
    ).read_text()
    assert _help(monkeypatch) == pinned
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    assert _help(monkeypatch) == pinned  # the admission switch is still off
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    assert "--replace" in _help(monkeypatch)


@pytest.mark.parametrize("receipt_on", [True, False])
def test_switched_off_replace_is_an_unrecognized_argument(tmp_path, receipt_on):
    """Admission off: no `--replace`. Receipt off too: the parser of main,
    without an import of the admission module."""
    code = (
        "import sys\n"
        "import axiom_encode.cli as cli\n"
        "from axiom_encode import reviewed_replacement_receipt as receipt\n"
        f"receipt.REVIEWED_REPLACEMENT_RECEIPT_ENABLED = {receipt_on}\n"
        "sys.argv = ['axiom-encode', 'promote-reviewed-candidate', '--repo', 'r',"
        " '--rulespec-path', 'p', '--citation', 'c', '--reviewed-rulespec-ref', 'x',"
        " '--axiom-rules-engine-path', 'e', '--corpus-path', 'k', '--replace']\n"
        "try:\n"
        "    cli.main()\n"
        "except SystemExit as exit:\n"
        "    print('exit', exit.code)\n"
        "print('admission imported',"
        " 'axiom_encode.reviewed_replacement_admission' in sys.modules)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path
    )
    assert "unrecognized arguments: --replace" in done.stderr
    assert "exit 2" in done.stdout
    assert f"admission imported {receipt_on}" in done.stdout


CTC_BASE = (
    b"format: rulespec/v1\nrules:\n  - name: ctc_phaseout_increment\n"
    b"    kind: parameter\n    dtype: Money\n    unit: USD\n    period: Year\n"
    b"    versions:\n      - effective_from: '2018-01-01'\n        formula: '1000'\n"
)


def test_existing_target_contract_comes_from_the_protected_base(tmp_path):
    """The reviewer's case: a registry-mapped export removed by the candidate."""
    from axiom_encode.harness.evals import (
        _build_existing_target_oracle_contract_for_file as contract_of,
    )

    checkout = tmp_path / "checkout" / "us"
    base = tmp_path / "base" / "us"
    relative = Path("statutes/26/24.yaml")
    for root, raw in (
        (checkout, b"format: rulespec/v1\nrules: []\n"),
        (base, CTC_BASE),
    ):
        (root / relative).parent.mkdir(parents=True)
        (root / relative).write_bytes(raw)
    plain = SimpleNamespace()
    replacement = SimpleNamespace()
    setattr(replacement, cli._REVIEWED_REPLACEMENT_BASELINE_ATTR, base)
    assert cli._reviewed_replacement_baseline_root(plain, checkout) == checkout
    assert cli._reviewed_replacement_baseline_root(replacement, checkout) == base
    target = "us:statutes/26/24"
    from_base = contract_of(
        cli._reviewed_replacement_baseline_root(replacement, checkout) / relative,
        target=target,
    )
    assert [surface.name for surface in from_base.surfaces] == [
        "ctc_phaseout_increment"
    ]
    # The candidate checkout alone gives no contract: nothing to preserve.
    assert contract_of(checkout / relative, target=target) is None


def test_overlay_validation_reads_both_baselines_through_the_helper():
    """The existing target and the dependent baseline both use the base root."""
    import ast
    import inspect

    source = inspect.getsource(
        cli._validate_generated_encoding_candidate_in_policy_overlay_with_release
    )
    tree = ast.parse(source)
    assigned = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {
                "existing_output",
                "dependent_baseline_root",
            }:
                assigned[target.id] = ast.unparse(node.value)
    assert (
        "_reviewed_replacement_baseline_root(result, policy_content_root)"
        in (assigned["existing_output"])
    )
    assert assigned["dependent_baseline_root"] == (
        "_reviewed_replacement_baseline_root(result, policy_content_root)"
    )
    assert "baseline_root=dependent_baseline_root" in source
    assert "policy_repo_path=dependent_baseline_root" in source


@pytest.mark.parametrize("entry", ["symlink", "gitlink"])
def test_base_with_an_unsafe_entry_is_not_materialized(tmp_path, entry):
    run = Writer(tmp_path, "no-owner")
    if entry == "symlink":
        (run.repo / "us/link.yaml").symlink_to("statutes/7/2015/f.yaml")
        git(run.repo, "add", "us/link.yaml")
        git(run.repo, "commit", "-q", "-m", "unsafe entry")
    else:
        git(
            run.repo,
            "update-index",
            "--add",
            "--cacheinfo",
            f"160000,{run.base},us/vendored",
        )
        git(run.repo, "commit", "-q", "-m", "unsafe entry")
    commit = git(run.repo, "rev-parse", "HEAD")
    with pytest.raises(ValueError, match="not a regular file"):
        cli._materialize_reviewed_replacement_base(
            run.repo, commit, tmp_path / "materialized"
        )
    # Outside the selected roots an unsafe entry is skipped, not written.
    assert (
        cli._materialize_reviewed_replacement_base(
            run.repo, run.base, tmp_path / "base"
        )
        is None
    )
    assert (tmp_path / "base" / PRIMARY).read_bytes() == run.blob(run.base, PRIMARY)


def test_canonical_position_holding_another_module_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "verified-v5")
    run.record = json.loads(json.dumps(run.record))
    predecessor = run.record["predecessor"]
    owner = predecessor["owners"].pop()
    predecessor["ignored_at_position"] = [
        {key: owner[key] for key in ("path", "layout", "blob_sha", "sha256", "size")}
        | {"coverage": "unrelated"}
    ]
    with pytest.raises(ValueError, match="canonical owner position holds"):
        run.run(monkeypatch)
    run.assert_untouched()


def _rebase(run: Writer, files: dict, candidate_rules: str = STAND_IN_RULES) -> None:
    """Rebuild main with ``files`` and the candidate on top; re-admit it."""
    git(run.repo, "checkout", "-q", run.base)
    git(run.repo, "checkout", "-q", "-B", "main")
    for path, raw in files.items():
        run.write(path, raw)
    run.base = run.commit("base")
    run.write(PRIMARY, module("new", rules=candidate_rules))
    run.write(COMPANION, b"[]  # new\n")
    run.head = run.commit("candidate")
    run.args.reviewed_rulespec_ref = run.head
    run.record = run.admitted = run.live_record = run.admission_record()


def test_base_with_an_undecodable_name_is_not_materialized(tmp_path):
    run = Writer(tmp_path, "no-owner")
    blob = (
        subprocess.run(
            [GIT, "-C", str(run.repo), "hash-object", "-w", "--stdin"],
            input=b"x\n",
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .strip()
    )
    subprocess.run(
        [
            GIT,
            "-C",
            str(run.repo),
            "update-index",
            "--add",
            "--cacheinfo",
            f"100644,{blob},".encode() + b"us/\xff.yaml",
        ],
        check=True,
        capture_output=True,
    )
    git(run.repo, "commit", "-q", "-m", "undecodable name")
    with pytest.raises(ValueError, match="unsafe"):
        cli._materialize_reviewed_replacement_base(
            run.repo, git(run.repo, "rev-parse", "HEAD"), tmp_path / "out"
        )
    # Valid UTF-8 names (main has an en dash) are materialized.
    run.write("us/.axiom/encoding-manifests/statutes/42/1437c–1.json", b"{}\n")
    commit = run.commit("en dash")
    cli._materialize_reviewed_replacement_base(run.repo, commit, tmp_path / "ok")
    assert (
        tmp_path / "ok/us/.axiom/encoding-manifests/statutes/42/1437c–1.json"
    ).read_bytes() == b"{}\n"


# --- Executed whole-tree validation through the writer ------------------------------

LIMIT = (
    "rules:\n  - name: limit\n    kind: parameter\n    dtype: Rate\n"
    "    versions:\n      - effective_from: '0001-01-01'\n        formula: '{value}'\n"
)
TN_MODULE = """\
format: rulespec/v1
module:
  summary: Tennessee amount, reading the federal limit.
imports:
  - us:statutes/7/2015/f
rules:
  - name: tn_amount
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: demo_income * limit
"""
TN_TEST = """\
- name: amount_of_1000
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input:
    us-tn:statutes/1/tn#input.demo_income: 1000
  output:
    us-tn:statutes/1/tn#tn_amount: {value}
"""
TN_PROGRAM = """\
program: us-tn/demo
period: '2026'
outputs:
  - tn_amount
scope:
  state:
    - statutes/1/tn
"""
LIMIT_CHANGE = {
    "schema": "axiom-encode/replacement-behavior-change/v1",
    "replaced": PRIMARY,
    "source_change": {"citation": CITATION},
    "changes": [
        {"output": "limit", "effective_from": "0001-01-01", "reason": "amended"}
    ],
}


def _federal_writer(tmp_path, tools, *, tn_expected: str) -> Writer:
    """A federal primary read by a Tennessee module and a Tennessee program."""
    run = Writer(tmp_path, "v1-manual")
    run.tools = tools
    git(run.repo, "checkout", "-q", run.base)
    git(run.repo, "checkout", "-q", "-B", "main")
    run.write(PRIMARY, module("old", rules=LIMIT.format(value="1")))
    run.write("us-tn/statutes/1/tn.yaml", TN_MODULE.encode())
    run.write(
        "us-tn/statutes/1/tn.test.yaml", TN_TEST.format(value=tn_expected).encode()
    )
    run.write("programs/us-tn/demo/fy-2026.yaml", TN_PROGRAM.encode())
    run.base = run.commit("base with a federal limit and a Tennessee reader")
    run.owners = {JURISDICTION: run.blob(run.base, JURISDICTION)}
    run.write(PRIMARY, module("new", rules=LIMIT.format(value="2")))
    run.head = run.commit("candidate raises the limit")
    run.record = run.admission_record()
    run.admitted = run.live_record = run.record
    run.args.reviewed_rulespec_ref = run.head
    run.behavior_change_record = LIMIT_CHANGE
    return run


def test_foreign_importer_and_program_are_validated_and_bound(
    tmp_path, monkeypatch, tools
):
    # The Tennessee case expects the candidate's value (1000 * 2): it fails
    # on the base and passes on the candidate, which is not worse.
    run = _federal_writer(tmp_path, tools, tn_expected="2000")
    run.run(monkeypatch)
    binding = json.loads((run.repo / CANONICAL).read_text())[receipt.BINDING_FIELD]
    whole = binding["cross_jurisdiction"]
    assert {
        item["path"]: (item["kind"], item["status"]) for item in whole["dependents"]
    } == {
        "us-tn/statutes/1/tn.yaml": ("module", "changed"),
        "programs/us-tn/demo/fy-2026.yaml": ("program", "changed"),
    }
    assert whole["declared_names"] == ["limit"]
    assert whole["units"] == 3
    for item in whole["dependents"]:
        assert item["base_artifact_sha256"] != item["candidate_artifact_sha256"]


def test_a_foreign_companion_case_that_fails_refuses_the_writer(
    tmp_path, monkeypatch, tools
):
    run = _federal_writer(tmp_path, tools, tn_expected="1000")
    with pytest.raises(ValueError, match="whole-tree validation refused") as caught:
        run.run(monkeypatch)
    assert "us-tn/statutes/1/tn.yaml: companion case amount_of_1000 fails on C" in str(
        caught.value
    )
    run.assert_untouched()


def test_an_undeclared_foreign_program_change_refuses_the_writer(
    tmp_path, monkeypatch, tools
):
    run = _federal_writer(tmp_path, tools, tn_expected="2000")
    # replacement_check sees the change too; the record declares it, but the
    # whole-tree comparison is given no declaration of it.
    monkeypatch.setattr(
        "axiom_encode.reviewed_replacement_universe.declared_changes",
        lambda report: {},
    )
    with pytest.raises(ValueError, match="whole-tree validation refused") as caught:
        run.run(monkeypatch)
    assert "programs/us-tn/demo/fy-2026.yaml: primary entry" in str(caught.value)
    run.assert_untouched()


def test_whole_tree_validation_without_tools_refuses_the_writer(tmp_path, monkeypatch):
    run = Writer(tmp_path, "v1-manual")
    with pytest.raises(ValueError, match="supplies no whole-tree validation tools"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_both_trees_are_materialized_in_full(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "v1-manual")
    run.tools = tools
    # The local step materializes the base too; only the writer is measured.
    _bound_review(run, tmp_path)
    real = cli._materialize_reviewed_replacement_base
    calls = []

    def spy(repo_path, commit, destination, **kwargs):
        calls.append((commit, kwargs))
        return real(repo_path, commit, destination, **kwargs)

    monkeypatch.setattr(cli, "_materialize_reviewed_replacement_base", spy)
    run.run(monkeypatch)
    assert calls == [(run.base, {"full_tree": True}), (run.head, {"full_tree": True})]


def test_a_materialized_candidate_other_than_the_reviewed_bytes_refuses(
    tmp_path, monkeypatch, tools
):
    run = Writer(tmp_path, "v1-manual")
    run.tools = tools
    real = cli._materialize_reviewed_replacement_base

    def tampered(repo_path, commit, destination, **kwargs):
        real(repo_path, commit, destination, **kwargs)
        if commit == run.head:
            (destination / PRIMARY).write_bytes(b"format: rulespec/v1\nrules: []\n")

    monkeypatch.setattr(cli, "_materialize_reviewed_replacement_base", tampered)
    with pytest.raises(ValueError, match="materialized candidate differs"):
        run.run(monkeypatch)
    run.assert_untouched()


@pytest.mark.parametrize("situation", sorted(SITUATIONS))
def test_r2_1_the_validated_candidate_is_the_installed_layout(
    tmp_path, monkeypatch, situation, tools
):
    # Review round 2 of #2424, finding 1: validation runs on the tree that
    # installation produces. Superseded owners are gone and the canonical
    # owner holds a placeholder (its signed bytes exist only after signing);
    # the base tree keeps every owner it has.
    run = Writer(tmp_path, situation)
    run.tools = tools
    real = universe.validate_replacement
    seen = {}

    def spy(tools_, base_tree, candidate_tree, **kwargs):
        ignored = {
            item["path"] for item in run.record["predecessor"]["ignored_at_position"]
        }
        seen["candidate"] = {
            path: (candidate_tree / path).read_bytes()
            if (candidate_tree / path).exists()
            else None
            for path in {*run.owners, CANONICAL}
        }
        seen["base"] = {path: (base_tree / path).read_bytes() for path in run.owners}
        seen["ignored"] = ignored
        return real(tools_, base_tree, candidate_tree, **kwargs)

    monkeypatch.setattr(universe, "validate_replacement", spy)
    run.run(monkeypatch)
    assert seen["base"] == run.owners
    for path, raw in seen["candidate"].items():
        if path == CANONICAL:
            assert raw == cli._REVIEWED_REPLACEMENT_INSTALL_PLACEHOLDER
        elif path in seen["ignored"]:
            assert raw == run.owners[path]
        else:
            assert raw is None, path


def _tools_checkout(tmp_path: Path, program_commit: str, compose_commit) -> Path:
    repo = tmp_path / "rulespec-us"
    (repo / "us").mkdir(parents=True)
    (repo / ".axiom").mkdir()
    lines = [
        "[workflow_toolchain]",
        f'axiom_artifact_rules_engine_ref = "{program_commit}"',
    ]
    if compose_commit is not None:
        lines.append(f'axiom_compose_ref = "{compose_commit}"')
    (repo / ".axiom" / "workflow-toolchain.toml").write_text("\n".join(lines) + "\n")
    return repo


def _attested_launcher(tmp_path: Path, source: Path, commit: str) -> Path:
    directory = tmp_path / "compose-runtime"
    directory.mkdir()
    launcher = directory / "axiom-compose"
    launcher.write_bytes(source.read_bytes())
    launcher.chmod(0o755)
    (directory / universe.COMPOSER_ATTESTATION).write_text(
        json.dumps(
            {
                "schema": universe.COMPOSER_ATTESTATION_SCHEMA,
                "commit": commit,
                "package_tree_sha256": "a" * 64,
            }
        )
    )
    return launcher


def test_the_universe_tools_helper_binds_the_three_tools(
    tmp_path, monkeypatch, real_engine, real_program_tools
):
    # Executes cli._reviewed_replacement_universe_tools (the writer tests
    # stub it). The only stand-in is the trusted runtime's program-engine
    # attestation, which exists only in the signing runtime: it returns the
    # real program engine binary.
    from axiom_encode import program_engine

    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)
    compose_commit = "c" * 40
    program_commit = real_program_tools.program_engine_commit
    repo = _tools_checkout(tmp_path, program_commit, compose_commit)
    launcher = _attested_launcher(tmp_path, real_program_tools.composer, compose_commit)
    requested = []
    monkeypatch.setattr(
        program_engine,
        "trusted_program_rules_engine",
        lambda commit: requested.append(commit) or real_program_tools.program_engine,
    )
    tools = cli._reviewed_replacement_universe_tools(
        repo_path=repo,
        jurisdiction="us",
        axiom_rules_path=real_engine.root,
        axiom_compose_path=launcher,
    )
    assert requested == [program_commit]
    assert Path(tools.validation_engine).resolve() == real_engine.binary.resolve()
    assert tools.program_engine == real_program_tools.program_engine
    assert tools.composer == launcher
    assert tools.validation_engine_checkout == real_engine.root
    assert tools.identities["validation_engine"]["sha256"] == real_engine.sha256
    assert tools.identities["program_engine"] == {
        "commit": program_commit,
        "sha256": hashlib.sha256(
            real_program_tools.program_engine.read_bytes()
        ).hexdigest(),
    }
    assert tools.identities["composer"] == {
        "commit": compose_commit,
        "package_tree_sha256": "a" * 64,
        "launcher_sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
    }


def test_the_universe_tools_helper_refuses_without_composer_or_pin(
    tmp_path, monkeypatch, real_engine, real_program_tools
):
    from axiom_encode import program_engine

    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)
    monkeypatch.setattr(
        program_engine,
        "trusted_program_rules_engine",
        lambda commit: real_program_tools.program_engine,
    )
    program_commit = real_program_tools.program_engine_commit
    repo = _tools_checkout(tmp_path, program_commit, None)
    with pytest.raises(ValueError, match="requires --axiom-compose-path"):
        cli._reviewed_replacement_universe_tools(
            repo_path=repo,
            jurisdiction="us",
            axiom_rules_path=real_engine.root,
            axiom_compose_path=None,
        )
    launcher = _attested_launcher(tmp_path, real_program_tools.composer, "c" * 40)
    with pytest.raises(ValueError, match="pins no axiom_compose_ref"):
        cli._reviewed_replacement_universe_tools(
            repo_path=repo,
            jurisdiction="us",
            axiom_rules_path=real_engine.root,
            axiom_compose_path=launcher,
        )


# --- The locally made review, verified by the hosted writer (--require-review-record).


def _local_inputs(run, tmp_path) -> dict:
    """What the local step reads for the unit: predecessor, report, context."""
    admission_file = tmp_path / "replacement-admission.json"
    admission_file.write_text(
        json.dumps(
            {
                "generator": run.generator,
                "behavior_change_record": run.behavior_change_record,
            }
        )
    )
    return cli._review_record_replacement_inputs(
        run.repo,
        run.base,
        Path(PRIMARY),
        run.blob(run.head, PRIMARY),
        run.blob(run.head, COMPANION),
        admission_file,
    )


def _provision_review(run, tmp_path, record, binding, inputs) -> dict:
    """Give the run a review: the read document, the binding and the status."""
    from axiom_encode import candidate_review_record as crr

    document = crr.build_read_document(
        rulespec_pr=42,
        head_sha=run.head,
        body="body",
        records=[record],
        run_id="12345",
        run_attempt=1,
    )
    read_file = tmp_path / "review-record-read.json"
    read_file.write_text(crr.canonical_json(document))
    run.args.require_review_record = read_file
    run.review_binding = binding
    if binding is not None:
        # What the enrolled publisher's status names for this record and
        # binding (``publish_candidate_review.py --replacement-binding``).
        run.review_status = {
            **run.review_status,
            "description": review_status.REPLACEMENT_DESCRIPTION_PREFIX
            + review_status.replacement_review_digest(record, binding),
        }
    return {
        "record": record,
        "binding": binding,
        "inputs": inputs,
        "document": document,
    }


def _review_record(run, tmp_path, **overrides) -> dict:
    """The candidate review record of the head's pair, reviewer scripted."""
    from tests.test_candidate_review_record import make_record

    reviewer_dir = tmp_path / "local-review"
    reviewer_dir.mkdir(exist_ok=True)
    return make_record(
        reviewer_dir,
        **{
            "citation": CITATION,
            "rulespec_path": PRIMARY,
            "rule": run.blob(run.head, PRIMARY),
            "companion": run.blob(run.head, COMPANION),
            **overrides,
        },
    )


def _bound_review(run, tmp_path, *, generator=None, rule=None, behavior=None) -> dict:
    """Make the review record and binding as the local step does; arm the run."""

    record = _review_record(run, tmp_path, **({} if rule is None else {"rule": rule}))
    inputs = _local_inputs(run, tmp_path)
    binding = None
    if record["status"] == "passed" and rule is None:
        binding = replacement_review.build_binding(
            rulespec_path=PRIMARY,
            base_commit=run.base,
            old_rulespec=inputs["old_rulespec"],
            old_companion=inputs["old_companion"],
            new_rulespec=run.blob(run.head, PRIMARY),
            new_companion=run.blob(run.head, COMPANION),
            check_report=inputs["report"],
            behavior_change_record=(
                run.behavior_change_record if behavior is None else behavior
            ),
            generator=run.generator if generator is None else generator,
            review_record=record["generalist_review"],
        )
    return _provision_review(run, tmp_path, record, binding, inputs)


def _claimed_review(run, tmp_path) -> None:
    """A passed record of bytes the local step refuses, and a hand-made binding."""
    _provision_review(
        run,
        tmp_path,
        _review_record(run, tmp_path),
        {"schema": replacement_review.BINDING_SCHEMA},
        None,
    )


def _local_step(run, tmp_path, *, output, reads: bytes = b"") -> dict:
    """Run ``review-record create --replacement-base`` with a scripted model.

    ``reads`` is appended to the module the reviewer is given: a reviewer that
    read other bytes than the candidate's.
    """
    from tests.test_candidate_review_record import scripted

    _local_inputs(run, tmp_path)  # writes the admission file
    corpus = tmp_path / "local-corpus"
    corpus.mkdir()
    out = tmp_path / "local" / "record.json"
    out.parent.mkdir()
    args = SimpleNamespace(
        repo=run.repo,
        corpus_path=corpus,
        out=out,
        run_id="local:run-7",
        attempt=1,
        max_finding_chars=None,
        citation=CITATION,
        replacement_base=run.base,
        replacement_admission_file=tmp_path / "replacement-admission.json",
    )
    seen: list[dict] = []
    prompts: list[str] = []
    real_review = cli._review_staged_rulespec_pair
    model = scripted(output)

    def reviewer(
        relative_path,
        rulespec,
        companion,
        *,
        source_text,
        cwd,
        advisory_context,
        surrounding_context,
        reviewed_unit,
    ):
        seen.append(
            {
                "rulespec": rulespec,
                "companion": companion,
                "advisory_context": advisory_context,
                "surrounding_context": surrounding_context,
                "reviewed_unit": reviewed_unit,
            }
        )
        return real_review(
            relative_path,
            rulespec + reads,
            companion,
            source_text=source_text,
            cwd=cwd,
            advisory_context=advisory_context,
            surrounding_context=surrounding_context,
            reviewed_unit=reviewed_unit,
        )

    def prompted(prompt, **_kwargs):
        prompts.append(prompt)
        return model(prompt)

    with contextlib.ExitStack() as stack:
        stack.enter_context(stub_surrounding_context())
        for name, kwargs in {
            "cli.load_rulespec_local_corpus_release": {"return_value": object()},
            "cli.resolve_corpus_source_unit": {
                "return_value": SimpleNamespace(
                    body="source\n",
                    source_attestation={"requested_corpus_citation_path": CITATION},
                )
            },
            "cli._review_staged_rulespec_pair": {"side_effect": reviewer},
            "harness.validator_pipeline.run_claude_code": {"side_effect": prompted},
        }.items():
            stack.enter_context(patch(f"axiom_encode.{name}", **kwargs))
        exit_status = cli._create_review_record(args)
    binding_file = out.with_name(out.name + ".replacement-binding.json")
    return {
        "exit_status": exit_status,
        "seen": seen,
        "prompts": prompts,
        "record": json.loads(out.read_text()),
        "binding_file": binding_file,
        "binding": (
            json.loads(binding_file.read_text()) if binding_file.exists() else None
        ),
    }


def test_a_locally_made_bound_review_admits_without_a_model_call(
    tmp_path, monkeypatch, tools
):
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    made = _bound_review(run, tmp_path)
    assert made["binding"] is not None
    run.run(monkeypatch)
    assert run.reviews == []  # the hosted writer called no reviewer
    payload = json.loads((run.repo / CANONICAL).read_text())
    assert payload[cli.REPLACEMENT_REVIEW_FIELD] == made["binding"]
    assert run.signed == 1
    # The writer's own post-install verifier (mocked in this fixture) and the
    # guard admit the manifest with its review binding.
    assert cli._applied_manifest_exact_schema_issues(payload, manifest_label="m") == []


@pytest.mark.parametrize(
    "defect",
    [
        "null-binding",
        "failed-review",
        "other-generator",
        "other-behavior-record",
        "other-head",
        "no-record",
        "other-base",
        "other-predecessor",
        "other-review-record",
        "status-of-another-digest",
        "no-status",
    ],
)
def test_a_bound_review_that_does_not_match_refuses(
    tmp_path, monkeypatch, tools, defect
):
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    if defect == "other-generator":
        _bound_review(
            run,
            tmp_path,
            generator={"identity": "codex:other", "evidence_sha256": "4" * 64},
        )
    elif defect == "other-behavior-record":
        _bound_review(
            run,
            tmp_path,
            behavior={
                "schema": "axiom-encode/behavior-change-record/v1",
                "changes": [],
            },
        )
    else:
        _bound_review(run, tmp_path)
    if defect == "null-binding":
        run.null_binding = True
    if defect == "failed-review":
        from tests.test_candidate_review_record import FAIL

        failed = _review_record(run, tmp_path, output=FAIL)
        assert failed["status"] == "failed"
        _provision_review(run, tmp_path, failed, run.review_binding, None)
    if defect == "other-base":
        run.review_binding = {**run.review_binding, "base_commit": "f" * 40}
    if defect == "other-predecessor":
        run.review_binding = {
            **run.review_binding,
            "old": {**run.review_binding["old"], "rulespec_sha256": "0" * 64},
        }
    if defect == "other-review-record":
        run.review_binding = {
            **run.review_binding,
            "generalist_review_sha256": "0" * 64,
        }
    if defect == "status-of-another-digest":
        run.review_status = {
            **run.review_status,
            "description": review_status.REPLACEMENT_DESCRIPTION_PREFIX + "9" * 64,
        }
    if defect == "no-status":
        run.review_status = None
    if defect == "no-record":
        from axiom_encode import candidate_review_record as crr

        document = json.loads(run.args.require_review_record.read_text())
        document["records"] = []
        run.args.require_review_record.write_text(crr.canonical_json(document))
    if defect == "other-head":
        from axiom_encode import candidate_review_record as crr

        document = json.loads(run.args.require_review_record.read_text())
        document["head_sha"] = "f" * 40
        run.args.require_review_record.write_text(crr.canonical_json(document))
    with pytest.raises(RuntimeError, match="Nothing was signed"):
        run.run(monkeypatch)
    run.assert_untouched()


def test_a_record_of_other_bytes_refuses(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    made = _bound_review(
        run,
        tmp_path,
        rule=run.blob(run.head, PRIMARY) + b"reviewed_other_content: true\n",
    )
    assert made["binding"] is None
    # Even a binding made for the signed bytes cannot lift a stale record.
    run.review_binding = {"schema": replacement_review.BINDING_SCHEMA}
    with pytest.raises(RuntimeError, match="Nothing was signed"):
        run.run(monkeypatch)
    run.assert_untouched()


def _bound_review_call(run, made, status):
    """The writer's check of a locally made review, called directly (no engine)."""
    primary, companion = Path(PRIMARY), Path(COMPANION)
    return cli._reviewed_replacement_bound_review(
        document=json.loads(json.dumps(made["document"])),
        binding=made["binding"],
        citation=CITATION,
        primary=primary,
        companion=companion,
        base=run.base,
        reviewed_ref=run.head,
        old={
            primary: made["inputs"]["old_rulespec"],
            companion: made["inputs"]["old_companion"],
        },
        new={
            primary: run.blob(run.head, PRIMARY),
            companion: run.blob(run.head, COMPANION),
        },
        report=made["inputs"]["report"],
        behavior_record=run.behavior_change_record,
        generator=run.generator,
        review_status=status,
    )


def test_the_bound_review_admits_the_status_of_this_record_and_binding(tmp_path):
    run = Writer(tmp_path, "no-owner")
    made = _bound_review(run, tmp_path)
    assert _bound_review_call(run, made, run.review_status) == made["binding"]


@pytest.mark.parametrize(
    "defect",
    [
        "none",
        "malformed",
        "another-binding",
        "another-record",
        "new-module-digest",
        "another-prefix",
    ],
)
def test_the_bound_review_refuses_a_status_of_anything_else(tmp_path, defect):
    """The record and the binding verify; only the trusted status is wrong."""
    run = Writer(tmp_path, "no-owner")
    made = _bound_review(run, tmp_path)
    record, binding = made["record"], made["binding"]
    digest = review_status.replacement_review_digest
    prefix = review_status.REPLACEMENT_DESCRIPTION_PREFIX
    status: object = dict(run.review_status)
    if defect == "none":
        status = None
    elif defect == "malformed":
        status = {"description": run.review_status["description"]}
    elif defect == "another-binding":
        status["description"] = prefix + digest(
            record, {**binding, "context_sha256": "0" * 64}
        )
    elif defect == "another-record":
        status["description"] = prefix + digest({**record, "score": 1}, binding)
    elif defect == "new-module-digest":
        # The status a new-module review of the same record would carry.
        from axiom_encode import auto_promotion_gate as gate

        status["description"] = gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest(
            [record]
        )
    elif defect == "another-prefix":
        status["description"] = gate_prefix = "records-sha256:" + digest(
            record, binding
        )
        assert gate_prefix != run.review_status["description"]
    with pytest.raises(RuntimeError, match="Nothing was signed"):
        _bound_review_call(run, made, status)


def test_an_admission_without_a_binding_refuses(tmp_path, monkeypatch):
    """The live admission must carry the binding member; the writer refuses
    before it reads the candidate, and its review check refuses a null one."""
    run = Writer(tmp_path, "no-owner")
    made = _bound_review(run, tmp_path)
    run.review_binding = None
    with pytest.raises(ValueError, match="carries no replacement-review binding"):
        run.run(monkeypatch)
    assert run.reviews == [] and run.verifications == 0
    run.assert_untouched()
    with pytest.raises(RuntimeError, match="carries no replacement-review binding"):
        _bound_review_call(run, {**made, "binding": None}, run.review_status)


def test_a_provisioned_binding_refuses_a_review_made_in_the_writer(
    tmp_path, monkeypatch
):
    """The trusted status names the digest of the locally made review; a new
    review in the writer (--require-review) is not the one the status names.
    Everything else of the run is in place, and it still signs nothing."""
    run = Writer(tmp_path, "no-owner")
    made = _bound_review(run, tmp_path)
    run.arm_review = False
    run.args.require_review = True
    run.args.require_review_record = None
    assert run.review_binding == made["binding"]
    with pytest.raises(ValueError, match="refuses --require-review"):
        run.run(monkeypatch)
    assert run.reviews == [] and run.verifications == 0
    run.assert_untouched()


@pytest.mark.parametrize("flags", ["both", "neither", "only-require-review"])
def test_only_the_review_record_form_is_accepted(tmp_path, monkeypatch, flags):
    run = Writer(tmp_path, "v1-manual")
    run.arm_review = False
    run.args.require_review = flags != "neither"
    if flags == "both":
        run.args.require_review_record = tmp_path / "read.json"
    # Before any read: neither the checkout nor the read document exists.
    run.args.repo = tmp_path / "absent"
    with pytest.raises(ValueError, match="requires --require-review-record"):
        run.run(monkeypatch)
    run.assert_untouched()
    assert run.verifications == 0 and run.reviews == []


@pytest.mark.parametrize("option", ["review_record_file", "run_attempt"])
def test_the_writer_refuses_the_options_of_a_review_it_makes(
    tmp_path, monkeypatch, option
):
    """--review-record-file and --run-attempt record a review the promotion
    makes; a replacement makes none, so they refuse and no file is written."""
    run = Writer(tmp_path, "v1-manual")
    run.arm_review = False
    run.args.require_review_record = tmp_path / "read.json"
    record_file = tmp_path / "review-record.json"
    setattr(run.args, option, record_file if option == "review_record_file" else "1")
    run.args.repo = tmp_path / "absent"
    with pytest.raises(ValueError, match="makes no review to record"):
        run.run(monkeypatch)
    run.assert_untouched()
    assert not record_file.exists()
    assert run.verifications == 0 and run.reviews == []


def test_the_local_and_hosted_reports_agree(tmp_path, monkeypatch, tools):
    # The binding digests the check report: the report the local step computes
    # must be the report the hosted writer computes for the same bytes.
    from axiom_encode import replacement_check

    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    made = _bound_review(run, tmp_path)
    reports: list[dict] = []
    real_check = replacement_check.check_replacement

    def spy(*args, **kwargs):
        reports.append(real_check(*args, **kwargs))
        return reports[-1]

    monkeypatch.setattr(replacement_check, "check_replacement", spy)
    run.run(monkeypatch)
    assert reports == [made["inputs"]["report"]]


def test_the_local_step_needs_both_replacement_options(tmp_path):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    args = SimpleNamespace(
        repo=repo,
        corpus_path=corpus,
        out=tmp_path / "record.json",
        run_id=None,
        attempt=1,
        max_finding_chars=None,
        citation=CITATION,
        replacement_base="a" * 40,
        replacement_admission_file=None,
    )
    with pytest.raises(ValueError, match="go together"):
        cli._create_review_record(args)
    assert not (tmp_path / "record.json").exists()


def test_the_local_step_refuses_an_admission_file_with_other_members(tmp_path):
    run = Writer(tmp_path, "no-owner")
    admission_file = tmp_path / "replacement-admission.json"
    admission_file.write_text(json.dumps({"generator": run.generator}))
    with pytest.raises(ValueError, match="exactly generator and"):
        cli._review_record_replacement_inputs(
            run.repo,
            run.base,
            Path(PRIMARY),
            run.blob(run.head, PRIMARY),
            run.blob(run.head, COMPANION),
            admission_file,
        )


def test_the_local_step_refuses_a_placeholder_generator_evidence(tmp_path):
    run = Writer(tmp_path, "no-owner")
    admission_file = tmp_path / "replacement-admission.json"
    admission_file.write_text(
        json.dumps(
            {
                "generator": {"identity": "codex:gpt-5", "evidence_sha256": "0" * 64},
                "behavior_change_record": run.behavior_change_record,
            }
        )
    )
    with pytest.raises(ValueError, match="placeholder digest"):
        cli._review_record_replacement_inputs(
            run.repo,
            run.base,
            Path(PRIMARY),
            run.blob(run.head, PRIMARY),
            run.blob(run.head, COMPANION),
            admission_file,
        )


def test_the_real_local_step_feeds_the_hosted_writer(tmp_path, monkeypatch, tools):
    # End to end: `review-record create --replacement-base` (reviewer scripted)
    # writes the record and the binding; the hosted writer admits exactly them.
    from tests.test_candidate_review_record import PASS

    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    made = _local_step(run, tmp_path, output=PASS)
    assert made["exit_status"] == 0 and len(made["seen"]) == 1
    context = made["seen"][0]["advisory_context"]
    assert replacement_review.CONTEXT_SCHEMA in context
    assert run.blob(run.base, PRIMARY).decode() in context
    assert ancestor_text_of(CITATION) in made["seen"][0]["surrounding_context"].text
    record, binding = made["record"], made["binding"]
    assert record["status"] == "passed"
    _provision_review(run, tmp_path, record, binding, None)
    run.run(monkeypatch)
    payload = json.loads((run.repo / CANONICAL).read_text())
    assert payload[cli.REPLACEMENT_REVIEW_FIELD] == binding
    assert not cli._applied_encoding_manifest_signature_issue(
        payload, TEST_APPLY_SIGNING_BROKER
    )
    assert run.reviews == [] and run.signed == 1


@pytest.mark.parametrize("value", [None, {}, {"schema": "other"}, "binding"])
def test_a_manifest_with_a_malformed_review_binding_is_refused(
    tmp_path, monkeypatch, value
):
    from tests.test_reviewed_replacement_receipt import Replacement

    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    payload = Replacement(tmp_path, "v1-manual").payload()
    assert cli._applied_manifest_exact_schema_issues(payload, manifest_label="m") == []
    payload[cli.REPLACEMENT_REVIEW_FIELD] = value
    issues = cli._applied_manifest_exact_schema_issues(payload, manifest_label="m")
    assert any(replacement_review.BINDING_SCHEMA in str(issue) for issue in issues)


def test_a_replacement_manifest_without_a_review_binding_is_refused(
    tmp_path, monkeypatch
):
    """No writer makes this form any more, so no reader admits it."""
    from tests.test_reviewed_replacement_receipt import Replacement

    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    payload = Replacement(tmp_path, "v1-manual").payload()
    del payload[cli.REPLACEMENT_REVIEW_FIELD]
    issues = cli._applied_manifest_exact_schema_issues(payload, manifest_label="m")
    assert any("without replacement_review" in str(issue) for issue in issues)


def test_a_review_binding_without_a_receipt_is_refused(tmp_path, monkeypatch):
    from tests.test_reviewed_replacement_receipt import Replacement

    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    payload = Replacement(tmp_path, "v1-manual").payload()
    del payload[receipt.BINDING_FIELD]
    payload[cli.REPLACEMENT_REVIEW_FIELD] = {}
    issues = cli._applied_manifest_exact_schema_issues(payload, manifest_label="m")
    assert any(f"unsupported {cli.REPLACEMENT_REVIEW_FIELD}" in i for i in issues)


def test_the_run_authorization_is_rechecked_once_before_signing(
    tmp_path, monkeypatch, tools
):
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    run.run(monkeypatch)
    assert run.signed == 1
    assert run.events == ["revalidate", "sign"]
    # The attested run admission, as the provisioner wrote it.
    attested = json.loads((tmp_path / "runtime-attestation.json").read_text())
    assert run.revalidated == [attested["reviewed_replacement_run"]]


def test_an_authorization_revoked_before_signing_refuses(tmp_path, monkeypatch, tools):
    # The preflight admitted the run; between it and the signature an
    # approval was dismissed (or main moved, or the run was cancelled).
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    run.revoked = AdmissionError("protected run changed after provisioning")
    with pytest.raises(ValueError, match="run authorization is no longer current"):
        run.run(monkeypatch)
    assert run.events == ["revalidate"]
    run.assert_untouched()


def test_a_failed_authorization_read_signs_nothing(tmp_path, monkeypatch, tools):
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    run.revoked = OSError("GitHub unreachable")
    with pytest.raises(OSError, match="GitHub unreachable"):
        run.run(monkeypatch)
    assert run.events == ["revalidate"]
    run.assert_untouched()


@pytest.mark.parametrize("defect", ["missing", "other-record", "other-selector"])
def test_a_missing_or_foreign_run_admission_refuses(
    tmp_path, monkeypatch, tools, defect
):
    run = Writer(tmp_path, "no-owner")
    run.tools = tools
    if defect == "missing":
        run.omit_run_admission = True
    else:
        run.run_admission = {
            "workflow_commit": "e" * 40,
            "selector": {"run_id": "12345"}
            if defect == "other-selector"
            else {
                "country": "us",
                "pr": 42,
                "head": run.head,
                "citation": CITATION,
                "rulespec_path": PRIMARY,
                "branch": "codex/candidate",
                "run_id": "12345",
            },
            "record": {**run.record, "pr": 43}
            if defect == "other-record"
            else run.record,
        }
    with pytest.raises(ValueError, match="no reviewed replacement run admission"):
        run.run(monkeypatch)
    assert run.events == []
    run.assert_untouched()


# --- The writer's re-verification reads live only what can change ------------

MAIN_PATH = ROOT + "/git/ref/heads/main"
TIP_PATH = ROOT + "/git/ref/heads/codex%2Fcandidate"
MUTABLE_READS = [PR_PATH, MAIN_PATH, TIP_PATH, PR_PATH]


def _reverify(run: Writer, monkeypatch, record: dict | None = None):
    """The real re-verification on the writer's checkout; GitHub is ``run.api``."""
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    reads: list[str] = []

    def live(path: str):
        reads.append(path)
        return run.fetch(path)

    result = admission.reverify_replacement_candidate(
        run.selector(),
        run.record if record is None else record,
        checkout=run.repo,
        fetch=live,
    )
    return result, reads


def _reader(run: Writer, monkeypatch, *, base: str | None = None, pr: int = 42):
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    return admission.local_immutable_reader(
        run.repo,
        repository="TheAxiomFoundation/rulespec-us",
        pr=pr,
        base=run.base if base is None else base,
        head=run.head,
    )


@pytest.mark.parametrize("situation", sorted(SITUATIONS))
def test_the_re_verification_reads_only_the_pr_and_the_refs_live(
    tmp_path, monkeypatch, situation
):
    run = Writer(tmp_path, situation, importer=True)
    result, reads = _reverify(run, monkeypatch)
    assert result == run.record
    assert reads == MUTABLE_READS
    # The measured count is the constant of the read budget.
    assert len(reads) == admission.LIVE_REREADS == run_binding.CANDIDATE_REREADS


@pytest.mark.parametrize("situation", ["two-owners", "ignored-at-position", "no-owner"])
def test_the_checkout_serves_what_github_serves(tmp_path, monkeypatch, situation):
    run = Writer(tmp_path, situation, importer=True)
    local = _reader(run, monkeypatch)
    immutable = [path for path in run.api if path not in set(MUTABLE_READS)]
    assert sum("/git/trees/" in path for path in immutable) == 2
    assert sum("/compare/" in path for path in immutable) == 1
    assert sum("/files?" in path for path in immutable) == 1

    def entries(tree: dict) -> list:
        return sorted(
            (item["path"], item["mode"], item["type"], item["sha"])
            for item in tree["tree"]
        )

    for path in immutable:
        github, served = run.fetch(path), local(path)
        if "/git/trees/" in path:
            assert served["truncated"] is False
            assert entries(served) == entries(github)
        elif "/git/blobs/" in path:
            for key in ("sha", "size", "encoding"):
                assert served[key] == github[key]
            assert base64.b64decode(served["content"]) == base64.b64decode(
                github["content"]
            )
        else:
            assert served == github, path


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("tip", "candidate branch moved"),
        ("main", "PR base is not the current main head"),
        ("pr-head", "candidate PR identity"),
        ("pr-closed", "candidate PR identity"),
        ("pr-file-count", "file count differs"),
    ],
)
def test_a_moved_ref_or_a_changed_pr_refuses(tmp_path, monkeypatch, defect, message):
    run = Writer(tmp_path, "two-owners")
    other = "f" * 40
    pr = run.api[PR_PATH]
    if defect == "tip":
        run.api[TIP_PATH] = {"object": {"sha": other}}
    elif defect == "main":
        run.api[MAIN_PATH] = {"object": {"sha": other}}
    elif defect == "pr-head":
        pr["head"]["sha"] = other
    elif defect == "pr-closed":
        pr["state"] = "closed"
    else:
        pr["changed_files"] += 1
    with pytest.raises(AdmissionError, match=message):
        _reverify(run, monkeypatch)


def test_a_pr_that_changes_during_the_re_verification_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "two-owners")
    first = json.loads(json.dumps(run.api[PR_PATH]))
    later = json.loads(json.dumps(first))
    later["user"]["id"] += 1
    answers = iter([first, later])
    fetch = run.fetch
    run.fetch = lambda path: next(answers) if path == PR_PATH else fetch(path)
    with pytest.raises(AdmissionError, match="moved during admission"):
        _reverify(run, monkeypatch)


def test_a_moved_base_is_not_served_from_the_checkout(tmp_path, monkeypatch):
    # Main and the PR base both move to a new commit: the comparison of the
    # new base is not an object of the attested admission.
    run = Writer(tmp_path, "two-owners")
    git(run.repo, "checkout", "-q", "-b", "next", run.base)
    run.write("us/other.yaml", b"format: rulespec/v1\nrules: []\n")
    moved = run.commit("main moves")
    git(run.repo, "checkout", "-q", "main")
    run.api[MAIN_PATH] = {"object": {"sha": moved}}
    run.api[PR_PATH]["base"]["sha"] = moved
    with pytest.raises(AdmissionError, match="reads no such immutable object"):
        _reverify(run, monkeypatch)


@pytest.mark.parametrize(
    "field",
    [
        ("primary", "new_sha256"),
        ("primary", "old_sha256"),
        ("companion", "new_sha256"),
        ("companion", "old_sha256"),
        ("predecessor", "owners", 0, "sha256"),
        ("predecessor", "ignored_at_position", 0, "sha256"),
    ],
)
def test_an_attested_digest_other_than_the_checkout_bytes_refuses(
    tmp_path, monkeypatch, field
):
    situation = (
        "ignored-at-position" if "ignored_at_position" in field else "two-owners"
    )
    run = Writer(tmp_path, situation)
    record = json.loads(json.dumps(run.record))
    target = record
    for key in field[:-1]:
        target = target[key]
    assert re.fullmatch(r"[0-9a-f]{64}", target[field[-1]])
    target[field[-1]] = "9" * 64
    with pytest.raises(AdmissionError, match="no longer current"):
        _reverify(run, monkeypatch, record)


def test_the_checkout_reader_serves_only_this_admission(tmp_path, monkeypatch):
    run = Writer(tmp_path, "two-owners")
    run.write("us/other.yaml", b"format: rulespec/v1\nrules: []\n")
    other = run.commit("not part of the admission")
    stray = git(run.repo, "rev-parse", f"{other}:us/other.yaml")
    local = _reader(run, monkeypatch)
    for path in (
        PR_PATH,
        MAIN_PATH,
        TIP_PATH,
        ROOT + f"/git/trees/{other}?recursive=1",
        ROOT + f"/git/trees/{run.base}",
        ROOT + f"/compare/{run.head}...{run.base}",
        ROOT + f"/compare/{run.base}...{other}",
        ROOT + "/pulls/43/files?per_page=100&page=1",
        PR_PATH + "/files?per_page=50&page=1",
        ROOT + f"/git/blobs/{stray}",
        "/repos/TheAxiomFoundation/rulespec-tn" + f"/git/trees/{run.base}?recursive=1",
    ):
        with pytest.raises(AdmissionError):
            local(path)


def test_a_base_that_is_not_an_ancestor_is_not_ahead(tmp_path, monkeypatch):
    run = Writer(tmp_path, "two-owners")
    run.write("us/other.yaml", b"format: rulespec/v1\nrules: []\n")
    later = run.commit("a child of the head")
    local = _reader(run, monkeypatch, base=later)
    answer = local(ROOT + f"/compare/{later}...{run.head}")
    assert answer["status"] != "ahead"


def test_a_commit_missing_from_the_checkout_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "two-owners")
    local = _reader(run, monkeypatch, base="f" * 40)
    with pytest.raises(AdmissionError, match="cannot list the tree"):
        local(ROOT + f"/git/trees/{'f' * 40}?recursive=1")


def test_the_trusted_git_wrapper_admits_the_checkout_reads(tmp_path, monkeypatch):
    from scripts.provision_verification_supervisor import _install_trusted_git_wrapper

    run = Writer(tmp_path, "two-owners", importer=True)
    tools = tmp_path / "trusted-tools"
    tools.mkdir()
    _install_trusted_git_wrapper(tools, Path(sys.executable), Path(GIT))
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{environment_variable('PATH')}")
    assert shutil.which("git") == str(tools / "git")
    result, reads = _reverify(run, monkeypatch)
    assert result == run.record and reads == MUTABLE_READS


@pytest.mark.parametrize(
    ("defect", "message"),
    [
        ("tip", "candidate branch moved"),
        ("main", "PR base is not the current main head"),
        ("pr", "candidate PR identity"),
        ("digest", "no longer current"),
    ],
)
def test_the_writer_refuses_before_anything_when_the_live_state_moved(
    tmp_path, monkeypatch, defect, message
):
    run = Writer(tmp_path, "two-owners")
    if defect == "tip":
        run.api[TIP_PATH] = {"object": {"sha": "f" * 40}}
    elif defect == "main":
        run.api[MAIN_PATH] = {"object": {"sha": "f" * 40}}
    elif defect == "pr":
        run.api[PR_PATH]["head"]["sha"] = "f" * 40
    else:
        # The attested record names other bytes than the checkout holds; the
        # real verifier runs on it.
        run.force_real = True
        run.record = json.loads(json.dumps(run.record))
        run.record["predecessor"]["owners"][0]["sha256"] = "9" * 64
    with pytest.raises(ValueError, match=message):
        run.run(monkeypatch)
    run.assert_untouched()
    assert run.real_verifications == 1
    assert run.live_reads and set(run.live_reads) <= set(MUTABLE_READS)


def test_the_provisioner_candidate_reads_are_the_measured_worst_case(
    tmp_path, monkeypatch
):
    # Every owner position filled and a changed companion: each blob the
    # verifier can read without a pin cascade.
    monkeypatch.setitem(
        SITUATIONS,
        "three-owners",
        {CANONICAL: V1_GENERATED, JURISDICTION: V1_MANUAL, HISTORICAL: OTHER_MODULE},
    )
    run = Writer(tmp_path, "three-owners")
    reads: list[str] = []

    def counted(path: str):
        reads.append(path)
        return run.fetch(path)

    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    assert REAL_VERIFY(run.selector(), fetch=counted) == run.record
    assert len(run.record["predecessor"]["owners"]) == 2
    assert len(run.record["predecessor"]["ignored_at_position"]) == 1
    assert len(reads) == run_binding.CANDIDATE_READS


def test_the_read_budget_after_the_preflight_is_the_measured_sum():
    # Provisioner (run, PR, reviews twice and one candidate verification),
    # two writer re-verifications, the writer's run revalidation, the
    # publication recheck and the review record read.
    assert run_binding.reads_after_preflight() == (
        (4 + run_binding.CANDIDATE_READS + run_binding.STATUS_READS)
        + 2 * run_binding.CANDIDATE_REREADS
        + (4 + run_binding.STATUS_READS)
        + (4 + run_binding.STATUS_READS)
        + 1
    )
    assert run_binding.reads_after_preflight() == 39


def _plain_reader(repo: Path, monkeypatch, base: str, head: str):
    monkeypatch.setattr(admission, "REVIEWED_REPLACEMENT_ENABLED", True)
    return admission.local_immutable_reader(
        repo, repository="TheAxiomFoundation/rulespec-us", pr=42, base=base, head=head
    )


def test_the_checkout_reader_keeps_modes_kinds_and_sizes(tmp_path, monkeypatch):
    # An executable file, a symlink and a gitlink in the base; the head makes
    # a mode-only change, moves the gitlink and adds a file. Expected values
    # are written out here, not taken from another Git listing.
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "config", "user.name", "Test User")
    (repo / "a.yaml").write_bytes(b"rules: []\n")
    (repo / "bin").mkdir()
    (repo / "bin" / "run.sh").write_bytes(b"#!/bin/sh\n")
    (repo / "bin" / "run.sh").chmod(0o755)
    os.symlink("a.yaml", repo / "link")
    git(repo, "add", "-A")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{'1' * 40},vendor/sub")
    git(repo, "commit", "-q", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    (repo / "a.yaml").chmod(0o755)
    (repo / "c.yaml").write_bytes(b"rules: [] # c\n")
    git(repo, "add", "a.yaml", "c.yaml")
    git(repo, "update-index", "--cacheinfo", f"160000,{'2' * 40},vendor/sub")
    git(repo, "commit", "-q", "-m", "head")
    head = git(repo, "rev-parse", "HEAD")

    def oid(commit: str, path: str) -> str:
        return git(repo, "rev-parse", f"{commit}:{path}")

    local = _plain_reader(repo, monkeypatch, base, head)
    listed = local(ROOT + f"/git/trees/{base}?recursive=1")
    assert listed["sha"] == base and listed["truncated"] is False
    assert sorted(listed["tree"], key=lambda entry: entry["path"]) == [
        {
            "path": "a.yaml",
            "mode": "100644",
            "type": "blob",
            "sha": oid(base, "a.yaml"),
            "size": 10,
        },
        {"path": "bin", "mode": "040000", "type": "tree", "sha": oid(base, "bin")},
        {
            "path": "bin/run.sh",
            "mode": "100755",
            "type": "blob",
            "sha": oid(base, "bin/run.sh"),
            "size": 10,
        },
        {
            "path": "link",
            "mode": "120000",
            "type": "blob",
            "sha": oid(base, "link"),
            "size": 6,
        },
        {
            "path": "vendor",
            "mode": "040000",
            "type": "tree",
            "sha": oid(base, "vendor"),
        },
        {"path": "vendor/sub", "mode": "160000", "type": "commit", "sha": "1" * 40},
    ]
    changed = [
        {"filename": "a.yaml", "status": "modified"},
        {"filename": "c.yaml", "status": "added"},
        {"filename": "vendor/sub", "status": "modified"},
    ]
    assert local(ROOT + f"/compare/{base}...{head}") == {
        "status": "ahead",
        "merge_base_commit": {"sha": base},
        "files": changed,
    }
    assert local(PR_PATH + "/files?per_page=100&page=1") == changed
    assert local(PR_PATH + "/files?per_page=100&page=2") == []
    link = local(ROOT + f"/git/blobs/{oid(base, 'link')}")
    assert base64.b64decode(link["content"]) == b"a.yaml" and link["size"] == 6
    # A gitlink names a commit, not a blob of this admission.
    with pytest.raises(AdmissionError, match="not in a tree of this admission"):
        local(ROOT + f"/git/blobs/{'1' * 40}")


def test_a_git_command_that_does_not_finish_refuses(tmp_path, monkeypatch):
    run = Writer(tmp_path, "two-owners")
    local = _reader(run, monkeypatch)
    seen = []

    # Named arguments only: the reader passes no environment of its own.
    def stuck(command, *, capture_output, check, timeout):
        seen.append(timeout)
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(admission.subprocess, "run", stuck)
    with pytest.raises(AdmissionError, match="cannot run git ls-tree: TimeoutExpired"):
        local(ROOT + f"/git/trees/{run.base}?recursive=1")
    assert seen == [admission._LOCAL_GIT_SECONDS]


def test_inventory_and_admission_name_the_same_pre_monorepo_owner(tmp_path):
    """Gap D1: the inventory tool called the historical-root manifest the
    predecessor while the admission left it as ``unrelated``. With this one
    owner both now name it, and the admission supersedes it. (The inventory
    still needs exactly one manifest at an owner position.)"""
    from axiom_encode import reviewed_replacement

    run = Writer(tmp_path, "pre-monorepo-v1")
    (entry,) = reviewed_replacement.inventory(run.repo, run.base, run.head)[
        "replacements"
    ]
    (owner,) = run.record["predecessor"]["owners"]
    assert entry["predecessor_manifest"] == {
        "path": owner["path"],
        "sha256": owner["sha256"],
    }
    assert owner["path"] == HISTORICAL and owner["coverage"] == "exact"
    assert run.record["predecessor"]["ignored_at_position"] == []
