"""The pinned engine reads only the overlay it is given (#2301, item 4).

A multi-unit promotion validates each unit in a temporary copy of the checkout
from which the files of the other units are removed. That isolates a unit only
if the engine does not find a removed file by another route: a checkout above
or beside the overlay, the environment, or the working directory. The validator
itself clears the root variables and sets the working directory, so those two
routes are tried on the engine directly.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from tests.environment_assertions import Names, hides_environment
from tests.process_limits import HANG_TIMEOUT_SECONDS

IMPORTED = Path("us-xx/policies/agency/manual/block-1.yaml")
IMPORTER = Path("us-xx/policies/agency/manual/block-2.yaml")
IMPORTED_TEXT = """\
format: rulespec/v1
rules:
- name: base_amount
  kind: parameter
  dtype: Money
  unit: USD
  versions:
  - effective_from: '2026-01-01'
    formula: '10'
"""
IMPORTER_TEXT = """\
format: rulespec/v1
imports:
- us-xx:policies/agency/manual/block-1#base_amount
rules:
- name: doubled_amount
  kind: derived
  entity: Household
  dtype: Money
  period: Month
  unit: USD
  versions:
  - effective_from: '2026-01-01'
    formula: base_amount * 2
"""


def checkout(parent: Path) -> Path:
    repo = parent / "rulespec-us"
    for relative, text in ((IMPORTED, IMPORTED_TEXT), (IMPORTER, IMPORTER_TEXT)):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return repo


ABSENT = "module source has no module for `us-xx:policies/agency/manual/block-1`"


def validate_importer(overlay: Path, engine) -> tuple[bool, str]:
    """The validator's own compile step."""
    pipeline = ValidatorPipeline(
        policy_repo_path=overlay / "us-xx",
        axiom_rules_path=engine.root,
        local_corpus_release=None,
        enable_oracles=False,
    )
    result = pipeline._run_rulespec_compile_check(overlay / IMPORTER)
    return result.passed, "\n".join(map(str, result.issues))


NO_ENVIRONMENT = Names({})


@hides_environment
def run_engine(
    overlay: Path, engine, *, cwd: Path, env=NO_ENVIRONMENT
) -> tuple[bool, str]:
    """The engine alone, with exactly the given environment."""
    result = subprocess.run(
        [
            str(engine.binary),
            "compile",
            "--program",
            str(overlay / IMPORTER),
            "--rulespec-root",
            str(overlay),
            "--output",
            str(overlay.parent / "compiled.json"),
        ],
        cwd=cwd,
        env=Names(env),
        capture_output=True,
        text=True,
        timeout=HANG_TIMEOUT_SECONDS,
        check=False,
    )
    return result.returncode == 0, result.stderr + result.stdout


@pytest.fixture
def trees(tmp_path) -> tuple[Path, Path]:
    """A complete checkout, and an equal overlay."""
    full = checkout(tmp_path / "candidate")
    overlay = tmp_path / "work" / "overlay" / "rulespec-us"
    overlay.parent.mkdir(parents=True)
    shutil.copytree(full, overlay)
    return full, overlay


# Relative to the folder that holds the overlay.
DECOYS = {
    "none": (),
    "above": ("../rulespec-us", "../_axiom/rulespec-us"),
    "beside": ("rulespec-us-xx", "_axiom/rulespec-us"),
    "inside": ("rulespec-us/_axiom/rulespec-us",),
}


@pytest.mark.parametrize("decoy", DECOYS)
def test_the_validator_does_not_find_a_module_that_the_overlay_lacks(
    trees, real_engine, decoy
):
    full, overlay = trees
    # Control: with the module in the overlay the importer compiles, so the
    # refusal below is about the missing module.
    assert validate_importer(overlay, real_engine) == (True, "")

    cli._isolate_promotion_batch_overlay(overlay, [IMPORTED])
    for relative in DECOYS[decoy]:
        shutil.copytree(full, overlay.parent / relative)

    passed, message = validate_importer(overlay, real_engine)
    assert not passed
    assert ABSENT in message


def test_the_engine_takes_no_root_from_the_environment_or_working_directory(
    trees, real_engine
):
    full, overlay = trees
    passed, message = run_engine(overlay, real_engine, cwd=overlay)
    assert passed, message

    cli._isolate_promotion_batch_overlay(overlay, [IMPORTED])
    for root in (full, full.parent):
        named = {
            "AXIOM_RULESPEC_REPO_ROOTS": str(root),
            "AXIOM_RULESPEC_REPO_ROOTS_EXCLUSIVE": str(root),
        }
        for cwd, env in ((overlay, named), (root, {}), (root, named)):
            passed, message = run_engine(overlay, real_engine, cwd=cwd, env=env)
            assert not passed
            assert ABSENT in message
