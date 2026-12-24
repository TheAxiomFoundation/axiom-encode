"""The pinned engine reads only the overlay it is given (#2301, item 4).

A multi-unit promotion validates each unit in a temporary copy of the checkout
from which the files of the other units are removed. That isolates a unit only
if the engine does not find a removed file by another route: the environment,
the working directory, a folder above it, or a checkout beside the overlay.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.harness.validator_pipeline import ValidatorPipeline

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


def compile_importer(overlay: Path, engine):
    pipeline = ValidatorPipeline(
        policy_repo_path=overlay / "us-xx",
        axiom_rules_path=engine.root,
        local_corpus_release=None,
        enable_oracles=False,
    )
    return pipeline._run_rulespec_compile_check(overlay / IMPORTER)


@pytest.mark.parametrize(
    "decoy", ["none", "environment", "working-directory", "above", "beside"]
)
def test_the_engine_does_not_find_a_module_that_the_overlay_lacks(
    tmp_path, monkeypatch, real_engine, decoy
):
    full = checkout(tmp_path / "candidate")
    overlay = tmp_path / "work" / "overlay" / "rulespec-us"
    overlay.parent.mkdir(parents=True)
    shutil.copytree(full, overlay)

    # Control: with the module in the overlay the importer compiles, so the
    # refusals below are about the missing module.
    result = compile_importer(overlay, real_engine)
    assert result.passed, result.issues

    cli._isolate_promotion_batch_overlay(overlay, [IMPORTED])
    if decoy == "environment":
        for name in (
            "AXIOM_RULESPEC_REPO_ROOTS",
            "AXIOM_RULESPEC_REPO_ROOTS_EXCLUSIVE",
        ):
            monkeypatch.setenv(name, str(full))
    elif decoy == "working-directory":
        monkeypatch.chdir(full)
    elif decoy == "above":
        shutil.copytree(full, tmp_path / "work" / "rulespec-us")
        shutil.copytree(full, tmp_path / "work" / "_axiom" / "rulespec-us")
    elif decoy == "beside":
        shutil.copytree(full, overlay.parent / "rulespec-us-xx")
        shutil.copytree(full, overlay.parent / "_axiom" / "rulespec-us")

    result = compile_importer(overlay, real_engine)
    assert not result.passed
    assert "us-xx:policies/agency/manual/block-1" in result.issues[0]
