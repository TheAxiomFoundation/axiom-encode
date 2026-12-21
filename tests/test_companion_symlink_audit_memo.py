"""The companion executor reuses a passed checkout symlink audit across cases.

Each case resolves its input declarations through the program's import
closure, and each resolution audits the whole checkout for symlinks. Without
an enclosing resolution cache (the waiver fingerprint runs companions so) the
audit was a full walk per resolution, per case. The case loop now runs inside
``_symlink_audit_memo_scope``: a passed audit is reused only while every
walked directory keeps its lstat stamp, and a failed audit is never kept.
These tests hold the outcome equal to the unmemoized run, including the
symlink refusals before and between cases.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.scan_memo import SCAN_CACHE_ENVIRONMENT_VARIABLE
from tests.environment_assertions import hides_environment

CASES = 3


def _checkout(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "rulespec-us"
    folder = root / "us" / "policies" / "example"
    folder.mkdir(parents=True)
    for index in range(4):
        (root / "us" / "statutes" / f"s{index}").mkdir(parents=True)
        (root / "us" / "statutes" / f"s{index}" / "a.yaml").write_text("rules: []\n")
    (folder / "person-facts.yaml").write_text(
        """format: rulespec/v1
inputs:
  - name: person_is_eligible
    entity: Person
    dtype: Boolean
rules: []
"""
    )
    (folder / "household-facts.yaml").write_text(
        """format: rulespec/v1
imports:
  - us:policies/example/person-facts
inputs:
  - name: household_size
    entity: Household
    dtype: Integer
rules: []
"""
    )
    module = folder / "consumer.yaml"
    module.write_text(
        """format: rulespec/v1
imports:
  - us:policies/example/household-facts
rules:
  - name: claimant_eligible
    kind: derived
    entity: Person
    dtype: Judgment
    versions:
      - effective_from: '2026-01-01'
        formula: person_is_eligible
"""
    )
    cases = [
        {
            "name": f"case_{index}",
            "period": "2026-01",
            "input": {
                "us:policies/example/person-facts#input.person_is_eligible": True,
                "person_is_eligible": True,
            },
            "output": {"us:policies/example/consumer#claimant_eligible": "holds"},
        }
        for index in range(CASES)
    ]
    test_file = module.with_suffix(".test.yaml")
    test_file.write_text(json.dumps(cases))
    # Age every directory, so that a symlink added later always moves its
    # directory's mtime, also with a coarse filesystem clock.
    for directory in (root, *(path for path in root.rglob("*") if path.is_dir())):
        os.utime(directory, (0, 0))
    artifact = tmp_path / "compiled.json"
    artifact.write_text(
        json.dumps(
            {
                "program": {
                    "derived": [
                        {
                            "id": "us:policies/example/consumer#claimant_eligible",
                            "entity": "Person",
                            "dtype": "Judgment",
                        }
                    ]
                }
            }
        )
    )
    return root, module, test_file


class _Engine:
    """A stand-in for ``run-compiled`` that records each case's request."""

    def __init__(self, after_case=None):
        self.requests: list[dict] = []
        self.after_case = after_case

    @hides_environment
    def __call__(self, command, *, input, **kwargs):
        assert command[1] == "run-compiled"
        self.requests.append(json.loads(input))
        if self.after_case is not None:
            self.after_case(len(self.requests))
        return cli.subprocess.CompletedProcess(command, 1, "", "engine refused")


def _run(tmp_path, monkeypatch, *, memo: bool, after_case=None, planted=None):
    root, module, test_file = _checkout(tmp_path)
    if planted is not None:
        (root / planted).symlink_to(tmp_path / "elsewhere.yaml")
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "1" if memo else "0")
    walks: list[str] = []
    original_walk = vp.os.walk

    def counting_walk(top, *args, **kwargs):
        walks.append(str(top))
        return original_walk(top, *args, **kwargs)

    monkeypatch.setattr(vp.os, "walk", counting_walk)
    engine = _Engine(after_case)
    monkeypatch.setattr(cli.subprocess, "run", engine)
    artifact = tmp_path / "compiled.json"
    result = cli._execute_rulespec_test_file(
        test_file,
        binary=Path("axiom-rules-engine"),
        axiom_rules_path=tmp_path / "no-engine-checkout",
        env={},
        rulespec_roots=[root],
        tmp_path=tmp_path,
        compiled_cache={module: (artifact, json.loads(artifact.read_text()))},
        policy_repo_path=root / "us",
    )
    assert vp._SYMLINK_AUDIT_MEMO.get() is None
    return result, walks, engine.requests, root


def _relative(result, root: Path):
    return json.loads(json.dumps(result).replace(str(root), "<root>"))


def test_cases_reuse_one_passed_audit_with_an_equal_outcome(tmp_path, monkeypatch):
    plain, plain_walks, plain_requests, plain_root = _run(
        tmp_path / "plain", monkeypatch, memo=False
    )
    memo, memo_walks, memo_requests, memo_root = _run(
        tmp_path / "memo", monkeypatch, memo=True
    )
    assert plain["cases"] == memo["cases"] == CASES
    assert _relative(memo, memo_root) == _relative(plain, plain_root)
    assert len(memo_requests) == len(plain_requests) == CASES
    assert [json.dumps(r, sort_keys=True) for r in memo_requests] == [
        json.dumps(r, sort_keys=True) for r in plain_requests
    ]
    # Unmemoized, every resolution in every case walks the checkout again.
    assert len(plain_walks) >= 2 * CASES
    # Memoized, each distinct checkout is walked once for the whole file.
    assert len(memo_walks) == len(set(memo_walks))
    assert len(memo_walks) < len(plain_walks)


@pytest.mark.parametrize("memo", [False, True])
def test_a_symlink_present_before_the_run_is_rejected_in_every_case(
    tmp_path, monkeypatch, memo
):
    result, _walks, requests, _root = _run(
        tmp_path, monkeypatch, memo=memo, planted="us/statutes/s2/link.yaml"
    )
    assert requests == []
    assert [failure["case"] for failure in result["failures"]] == [
        f"case_{index}" for index in range(CASES)
    ]
    for failure in result["failures"]:
        assert "contains a symlink" in failure["message"]
        assert "link.yaml" in failure["message"]


@pytest.mark.parametrize("memo", [False, True])
def test_a_symlink_added_between_cases_is_rejected_at_the_next_case(
    tmp_path, monkeypatch, memo
):
    link = tmp_path / "rulespec-us" / "us" / "statutes" / "s3" / "link.yaml"

    def after_case(count):
        if count == 1:
            link.symlink_to(tmp_path / "elsewhere.yaml")

    result, _walks, requests, _root = _run(
        tmp_path, monkeypatch, memo=memo, after_case=after_case
    )
    assert len(requests) == 1
    by_case = {failure["case"]: failure["message"] for failure in result["failures"]}
    assert "contains a symlink" not in by_case["case_0"]
    for index in range(1, CASES):
        assert "contains a symlink" in by_case[f"case_{index}"]
        assert "link.yaml" in by_case[f"case_{index}"]
