"""The post-signing provenance step on a reviewed replacement.

The step "Verify generated provenance" of ``targeted-signed-reencode.yml``
runs here with its own script. Recorders stand in for the protected binaries;
the arguments the step gives the guard are read with the CLI's own parser and
the guard's receipt check (not the whole guard) then runs on those refs. A
replacement needs its reviewed base commit there: at the candidate head the
predecessor's bytes are already gone, so every valid receipt would refuse.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import axiom_encode.cli as cli
from axiom_encode import reviewed_replacement_receipt as receipt
from scripts import provision_verification_supervisor as provisioner
from tests.environment_assertions import Names
from tests.test_reviewed_replacement_hosted import (
    ACTOR,
    BINDING,
    GENERATOR,
    ROOT,
    RUN_ID,
    WORKFLOW_COMMIT,
    record,
    step,
)
from tests.test_reviewed_replacement_receipt import (
    CANONICAL,
    COMPANION,
    PRIMARY,
    ROOTS,
    SITUATIONS,
    Replacement,
)

STEP = "Verify generated provenance"
PROTECTED_GUARD = "/opt/axiom-verification/axiom-encode-signing-supervisor"
PROTECTED_PYTHON = "/opt/axiom-verification/python/bin/python -I"
READER = "load_reviewed_replacement_admission()"
CITATION = "us-az/manual/des/faa5/block-4"


@pytest.fixture
def receipts_on(monkeypatch):
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)


def attest(tmp_path: Path, *, base: str, head: str) -> Path:
    """The runtime attestation of a replacement run, as provisioned."""
    selector = {
        "country": "us",
        "pr": 42,
        "head": head,
        "citation": CITATION,
        "rulespec_path": PRIMARY,
        "branch": "codex/candidate",
        "actor": ACTOR,
        "run_id": RUN_ID,
    }
    admitted = record(
        base_commit=base,
        candidate_commit=head,
        citation=CITATION,
        rulespec_path=PRIMARY,
    )
    shared = {
        "workflow_commit": WORKFLOW_COMMIT,
        "selector": selector,
        "record": admitted,
    }
    member = {
        **shared,
        "generator": GENERATOR,
        "behavior_change_record": None,
        "replacement_review_binding": BINDING,
    }
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    return provisioner._publish_runtime_attestation(
        runtime,
        "github.com/TheAxiomFoundation/axiom-encode",
        "a" * 40,
        "9.9.9",
        "b" * 64,
        workflow_commit=WORKFLOW_COMMIT,
        reviewed_replacement=(member, shared),
    )


def bash_version() -> tuple[int, ...]:
    shown = subprocess.run(
        ["bash", "-c", 'echo "${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"'],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return tuple(int(part) for part in shown.split())


def run_step(
    tmp_path: Path,
    case: Replacement,
    *,
    replacement: str,
    attestation: Path | None,
) -> tuple[subprocess.CompletedProcess, list[str] | None]:
    """Run the step's script; return its result and the guard's arguments."""
    recorder = tmp_path / "guard-recorder"
    recorded = tmp_path / "guard-arguments"
    recorder.write_text(
        "#!/usr/bin/env bash\n"
        f"printf '%s\\0' \"$@\" > '{recorded}'\n"
        'printf \'{"issues": [], "passed": true, "repo": "x"}\\n\'\n'
    )
    recorder.chmod(0o755)
    body = step(STEP)["run"]
    for protected, count in ((PROTECTED_GUARD, 1), (PROTECTED_PYTHON, 2), (READER, 1)):
        assert body.count(protected) == count, protected
    # The test reads its own attestation file instead of the protected one.
    body = (
        body.replace(PROTECTED_GUARD, str(recorder))
        .replace(PROTECTED_PYTHON, f"'{sys.executable}'")
        .replace(READER, READER[:-1] + 'os.environ["TEST_ATTESTATION"])')
    )
    if bash_version() < (4, 4):
        # The hosted runner has bash 5. An older bash refuses an empty array
        # under ``set -u``, so its two expansions take the guarded spelling.
        for array in ("preservation_args", "guidance_guard_args"):
            plain = f'"${{{array}[@]}}"'
            assert body.count(plain) == 1
            body = body.replace(plain, f"${{{array}[@]+{plain}}}")
    script = tmp_path / "step.sh"
    script.write_text(body)
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    completed = subprocess.run(
        ["bash", str(script)],
        check=False,
        capture_output=True,
        text=True,
        env=Names(
            {
                "PATH": os.environ.get("PATH", os.defpath),
                "PYTHONPATH": str(ROOT / "src"),
                "PYTHONDONTWRITEBYTECODE": "1",
                "GITHUB_WORKSPACE": str(tmp_path),
                "RUNNER_TEMP": str(runner_temp),
                "TEST_ATTESTATION": str(attestation or tmp_path / "absent.json"),
                "RULESPEC_CHECKOUT": str(case.repo),
                "RULESPEC_REF": case.candidate,
                "REVIEWED_REPLACEMENT": replacement,
                "PRESERVE_REPAIR_COMPANION": "",
                "REVIEW_FINDING": "",
                "CITATION": CITATION,
                "REPAIR_CANDIDATE_RULESPEC_SHA256": "",
                "REPAIR_CANDIDATE_TESTS_SHA256": "",
            }
        ),
    )
    if not recorded.exists():
        return completed, None
    arguments = recorded.read_text().split("\0")[:-1]
    return completed, arguments[arguments.index("--") + 2 :]


def guard_arguments(arguments: list[str]):
    """The step's guard command, read by the CLI's own argument parser."""
    with (
        patch.object(cli, "cmd_guard_generated") as command,
        patch.object(sys, "argv", ["axiom-encode", *arguments]),
    ):
        cli.main()
    return command.call_args.args[0]


def receipt_issues(arguments: list[str]) -> list[str]:
    """The receipt check on the refs and changed files the step asks for."""
    args = guard_arguments(arguments)
    changed = cli._git_guard_changed_files(
        args.repo, base_ref=args.base_ref, head_ref=args.head_ref
    )
    assert CANONICAL in changed
    return cli._guard_reviewed_replacement_issues(
        args.repo,
        changed=changed,
        base_ref=args.base_ref,
        head_ref=args.head_ref,
        base_tree_cache={},
        roots=ROOTS,
    )


def signed(tmp_path: Path, situation: str, **binding) -> Replacement:
    """A checkout after the signing step: installed and committed."""
    case = Replacement(tmp_path, situation)
    case.install(case.payload(case.binding(**binding)))
    case.commit("checkpoint of the signed replacement")
    return case


@pytest.mark.parametrize("situation", sorted(SITUATIONS))
def test_a_valid_replacement_passes_the_step(tmp_path, receipts_on, situation):
    case = signed(tmp_path, situation)
    completed, arguments = run_step(
        tmp_path,
        case,
        replacement="true",
        attestation=attest(tmp_path, base=case.base, head=case.candidate),
    )
    assert completed.returncode == 0, completed.stderr
    assert guard_arguments(arguments).base_ref == case.base
    assert receipt_issues(arguments) == []


@pytest.mark.parametrize("situation", sorted(SITUATIONS))
def test_the_candidate_head_as_base_refuses_a_valid_replacement(
    tmp_path, receipts_on, situation
):
    """Why the step needs the reviewed base: the arguments it had before."""
    case = signed(tmp_path, situation)
    completed, arguments = run_step(
        tmp_path, case, replacement="false", attestation=None
    )
    assert completed.returncode == 0, completed.stderr
    assert guard_arguments(arguments).base_ref == case.candidate
    issues = receipt_issues(arguments)
    for path in (PRIMARY, COMPANION):
        assert any(f"bytes of {path} at the base" in issue for issue in issues), issues


@pytest.mark.parametrize(
    "field, path",
    [("old_primary_sha256", PRIMARY), ("old_companion_sha256", COMPANION)],
)
def test_a_wrong_predecessor_digest_still_refuses(tmp_path, receipts_on, field, path):
    case = signed(tmp_path, "v1-manual", **{field: "9" * 64})
    completed, arguments = run_step(
        tmp_path,
        case,
        replacement="true",
        attestation=attest(tmp_path, base=case.base, head=case.candidate),
    )
    assert completed.returncode == 0, completed.stderr
    issues = receipt_issues(arguments)
    assert any(f"bytes of {path} at the base" in issue for issue in issues), issues


@pytest.mark.parametrize("replacement", ["", "false"])
def test_every_other_run_keeps_the_dispatched_ref(tmp_path, receipts_on, replacement):
    case = signed(tmp_path, "v1-manual")
    completed, arguments = run_step(
        tmp_path, case, replacement=replacement, attestation=None
    )
    assert completed.returncode == 0, completed.stderr
    assert guard_arguments(arguments).base_ref == case.candidate


@pytest.mark.parametrize(
    "defect, message",
    [
        ("no-attestation", "absent.json"),
        ("other-candidate", "names no reviewed base for this candidate"),
        ("base-is-head", "names no reviewed base for this candidate"),
        ("not-an-ancestor", "not an ancestor of the candidate"),
    ],
)
def test_a_replacement_without_its_reviewed_base_stops_the_step(
    tmp_path, receipts_on, defect, message
):
    case = signed(tmp_path, "v1-manual")
    base, head = case.base, case.candidate
    if defect == "other-candidate":
        head = "d" * 40
    elif defect == "base-is-head":
        base = head
    elif defect == "not-an-ancestor":
        # The commit after the candidate: present, and not below it.
        base = subprocess.run(
            ["git", "-C", str(case.repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    attestation = (
        None if defect == "no-attestation" else attest(tmp_path, base=base, head=head)
    )
    completed, arguments = run_step(
        tmp_path, case, replacement="true", attestation=attestation
    )
    assert completed.returncode != 0
    assert message in completed.stderr, completed.stderr
    assert arguments is None  # the guard never ran on another base


def test_the_step_reads_the_admission_of_this_run():
    assert (
        step(STEP)["env"]["REVIEWED_REPLACEMENT"]
        == "${{ steps.reviewed_pr_admission.outputs.replacement }}"
    )
    assert json.dumps(step(STEP)["run"]).count('--base-ref \\"$guard_base_ref\\"') == 1
