"""The failure package of a signed run takes the guard's carry report (#3060).

The reports come from the real ``guard-generated`` command on a repository
whose protected base has the switch. The step's own script checks them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from tests.environment_assertions import Names
from tests.eval_evidence_fixtures import (
    TEST_APPLY_PRIVATE_KEY_B64,
    TEST_APPLY_PUBLIC_KEY_B64,
    install_test_eval_evidence_keys,
)
from tests.test_corpus_attestation_carry_guard import (
    TestGuardEndToEnd as _GuardWorld,
)
from tests.test_guidance_failure_diagnostics import record as guidance_record

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/targeted-signed-reencode.yml"


@pytest.fixture
def test_keys(monkeypatch):
    """The keys of the test fixtures, as in the guard's own end-to-end tests."""

    install_test_eval_evidence_keys(
        monkeypatch,
        apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
        apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
    )
    monkeypatch.setenv(
        "AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY", TEST_APPLY_PUBLIC_KEY_B64
    )
    monkeypatch.setattr(
        cli,
        "canonical_rulespec_root_identity",
        lambda path: f"rulespec-{Path(path).name.split('-', 1)[0]}/{Path(path).name}",
    )


def guard_report(monkeypatch, capsys, repo, corpus, base, **changes) -> dict:
    """What ``guard-generated --json`` prints for this checkout."""

    monkeypatch.setattr(
        cli, "_resolve_canonical_rulespec_checkout", lambda *a, **k: repo
    )
    args = {
        "repo": repo,
        "corpus_path": corpus,
        "base_ref": base,
        "head_ref": "HEAD",
        "json": True,
        "all": True,
    }
    with pytest.raises(SystemExit):
        cli.cmd_guard_generated(SimpleNamespace(**{**args, **changes}))
    return json.loads(capsys.readouterr().out)


def package(tmp_path: Path, guard: object):
    """Run the packaging step on ``guard``; its process and its archive."""

    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["encode"]["steps"]
    (step,) = [
        step
        for step in steps
        if step.get("name") == "Package failed re-encode diagnostics"
    ]
    command = (
        step["run"]
        .replace("/opt/axiom-verification/python/bin/python", sys.executable)
        .replace("/usr/bin/python3", sys.executable)
    )
    runner = tmp_path / "runner"
    (runner / "generated").mkdir(parents=True)
    raw = (json.dumps(guard, indent=2) + "\n").encode()
    (runner / "guard-generated.json").write_bytes(raw)
    result = subprocess.run(
        ["bash", "-c", command],
        capture_output=True,
        text=True,
        env=Names(
            {
                **os.environ,
                "CITATION": "us/statute/26/1",
                "CORPUS_REF": "corpus-ref",
                "COUNTRY": "us",
                "GITHUB_RUN_ATTEMPT": "1",
                "GITHUB_RUN_ID": "1234",
                "GITHUB_SHA": "c" * 40,
                "RULES_ENGINE_REF": "engine-ref",
                "RULESPEC_REF": "rulespec-ref",
                "RUNNER_TEMP": str(runner),
                "VERIFY_GENERATED_PROVENANCE_CONCLUSION": "failure",
                "VERIFY_GENERATED_PROVENANCE_OUTCOME": "failure",
            }
        ),
    )
    return result, runner / "targeted-reencode-failure.tar", raw


def assert_kept(tmp_path: Path, guard: object) -> None:
    result, archive, raw = package(tmp_path, guard)
    assert result.returncode == 0, result.stderr
    with tarfile.open(archive) as bundle:
        assert bundle.extractfile("./guards/guard-generated.json").read() == raw


def assert_refused(tmp_path: Path, guard: object) -> None:
    result, archive, _raw = package(tmp_path, guard)
    assert result.returncode != 0
    assert "guard diagnostics have invalid shape" in result.stderr
    assert not archive.exists()


def edit_rule(repo: Path) -> None:
    rule = repo / "us/statutes/26/1.yaml"
    rule.write_text(rule.read_text() + "# edited\n")


@pytest.mark.usefixtures("test_keys")
@pytest.mark.parametrize("case", ["encoded_file", "carried", "refused", "unreadable"])
def test_the_real_report_with_the_switch_on_is_kept(
    tmp_path, monkeypatch, capsys, case
):
    build = {
        # What a signed encode does: the change is not only the corpus pin.
        "encoded_file": {"with_pin": edit_rule},
        "carried": {},
        "refused": {"new_body": "other words"},
        "unreadable": {},
    }[case]
    repo, corpus, base = _GuardWorld()._build(tmp_path, switch=True, **build)
    if case == "unreadable":
        real = cli._rulespec_migration_git_bytes

        def refuse(repo_path, *arguments):
            if "ls-tree" in arguments:
                raise RuntimeError("refused")
            return real(repo_path, *arguments)

        monkeypatch.setattr(cli, "_rulespec_migration_git_bytes", refuse)
    guard = guard_report(monkeypatch, capsys, repo, corpus, base)
    carry = guard["attestation_carry"]
    assert carry["active"] is (case in {"carried", "refused"})
    assert bool(carry.get("carried")) is (case == "carried")
    assert bool(carry.get("refused")) is (case == "refused")
    assert carry.get("cannot_inspect", False) is (case == "unreadable")
    assert_kept(tmp_path, guard)


def test_the_optional_fields_of_the_report_are_kept(tmp_path):
    # Fields that the guard adds for an earlier release or a moved file.
    assert_kept(
        tmp_path,
        {
            **PLAIN,
            "attestation_carry": {
                **CARRY,
                "refused_reason": {"b.json": "why"},
                "earlier_refused": {"rel-0@0123456789ab": "why"},
                "earlier_releases": {
                    "rel-0@0123456789ab": {
                        "release": "rel-0",
                        "content_sha256": "a" * 64,
                        "lineage": ["rel-a", "rel-0"],
                    }
                },
                "carried_from_earlier_release": {"a.json": "rel-0"},
                "carried_from_successor_file": {"a.json": "new.jsonl"},
                "ledger_transition": "admitted",
            },
        },
    )


PLAIN = {"repo": "/runner/rulespec-us", "passed": False, "issues": ["failed"]}
CARRY = {"switch": "verified-carry", "active": False, "reason": "why"}


@pytest.mark.parametrize(
    "carry",
    [
        None,
        True,
        "verified-carry",
        [],
        {},
        {"switch": "verified-carry"},
        {"active": False},
        {**CARRY, "switch": "on"},
        {**CARRY, "switch": ["verified-carry"]},
        {**CARRY, "active": 1},
        {**CARRY, "reason": None},
        {**CARRY, "unknown": True},
        {**CARRY, "carried": "a.json"},
        {**CARRY, "carried": [1]},
        {**CARRY, "refused": ["a.json"]},
        {**CARRY, "refused": {"a.json": {}}},
        {**CARRY, "earlier_releases": {"rel-0": "rel-0"}},
        {**CARRY, "earlier_releases": {"rel-0": {"release": "rel-0"}}},
        {
            **CARRY,
            "earlier_releases": {
                "rel-0": {"release": "r", "content_sha256": "a", "lineage": [1]}
            },
        },
    ],
)
def test_another_shape_of_the_report_is_refused(tmp_path, carry):
    assert_refused(tmp_path, {**PLAIN, "attestation_carry": carry})


def test_no_other_new_key_is_accepted(tmp_path):
    assert_refused(
        tmp_path, {**PLAIN, "attestation_carry": CARRY, "attestation_carry_2": CARRY}
    )


def test_a_carry_report_beside_guidance_is_refused(tmp_path):
    # The guard never opens the carry for a guidance request.
    guard = {**PLAIN, "passed": True, "issues": []}
    guard["producer_review_guidance"] = guidance_record()
    guard["attestation_carry"] = CARRY
    assert_refused(tmp_path, guard)


@pytest.mark.usefixtures("test_keys")
def test_the_checkpoint_guard_has_no_carry_report(tmp_path, monkeypatch, capsys):
    # The checkpoint of the signing step allows three keys only. It gives the
    # guard no base, and without a base the guard writes no carry report.
    text = WORKFLOW.read_text()
    checkpoint = text[text.index("checkpoint_signed_changes() {") :]
    checkpoint = checkpoint[: checkpoint.index("checkpoint provenance guard")]
    assert 'keys == ["issues", "passed", "repo"]' in checkpoint
    assert "--base-ref" not in checkpoint
    repo, corpus, _base = _GuardWorld()._build(tmp_path, switch=True)
    guard = guard_report(monkeypatch, capsys, repo, corpus, None, all=False)
    assert set(guard) == {"repo", "passed", "issues"}
