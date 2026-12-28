"""Preparing a workspace walks a checkout for symlinks once, not once an import.

Every import of a context file is resolved through its RuleSpec checkout, and
every resolution refuses a checkout that holds a symlink anywhere. A passed
walk is used again only while nothing has been added to, removed from or
renamed in any directory of the checkout.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from axiom_encode.harness import evals, validator_pipeline
from axiom_encode.harness.dependency_stubs import UnsafeRulespecContextPath
from axiom_encode.harness.import_load_guard import LoadProbe
from axiom_encode.scan_memo import SCAN_CACHE_ENVIRONMENT_VARIABLE

CITATION = "us-ga/manual/dfcs/snap/3720/block-2"
DIRECTORY = Path("policies/dfcs/snap/3720")
IMPORT = f"us-ga:{DIRECTORY.as_posix()}/block-"
ORIGIN = "https://github.com/TheAxiomFoundation/rulespec-us.git"


@pytest.fixture(autouse=True)
def _scan_cache_at_its_default(monkeypatch):
    monkeypatch.delenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, raising=False)


def _module(name: str, imports: list[str]) -> str:
    listed = "".join(f"  - {item}\n" for item in imports)
    return (
        "format: rulespec/v1\n"
        + (f"imports:\n{listed}" if imports else "")
        + f"rules:\n  - name: {name}\n    kind: derived\n    entity: Household\n"
        "    dtype: Judgment\n    period: Month\n"
        "    versions:\n      - effective_from: '2026-01-01'\n        formula: 'true'\n"
    )


def _checkout(base: Path, imports: int) -> Path:
    """A checkout whose target has a module already, with this many imports."""

    checkout = base / "rulespec-us"
    directory = checkout / "us-ga" / DIRECTORY
    directory.mkdir(parents=True)
    (checkout / "us" / "statutes" / "7").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    subprocess.run(["git", "remote", "add", "origin", ORIGIN], cwd=checkout, check=True)
    numbers = range(10, 10 + imports)
    for number in numbers:
        (directory / f"block-{number}.yaml").write_text(
            _module(f"block_{number}_outcome", [])
        )
    (directory / "block-2.yaml").write_text(
        _module("block_2_outcome", [f"{IMPORT}{number}" for number in numbers])
    )
    return checkout


def _plant_link(checkout: Path, tmp_path: Path) -> Path:
    """A link out of the checkout, in a directory that no import names."""

    link = checkout / "us" / "statutes" / "7" / "link.yaml"
    link.symlink_to(tmp_path / "outside.yaml")
    return link


def _workspace(checkout: Path, output: Path, **options):
    return evals.prepare_eval_workspace(
        citation=CITATION,
        runner=evals.parse_runner_spec("openai:gpt-5.5"),
        output_root=output,
        source_text="A household reports substantial winnings.",
        axiom_rules_path=checkout / "us-ga",
        mode="repo-augmented",
        extra_context_paths=[],
        **options,
    )


def _prompt(workspace) -> str:
    return evals._build_eval_prompt(
        CITATION,
        "repo-augmented",
        workspace,
        workspace.context_files,
        target_file_name="block-2.yaml",
        target_ref_prefix=f"{IMPORT}2",
        include_tests=True,
        runner_backend="openai",
    )


@pytest.fixture
def walks(monkeypatch) -> list[Path]:
    """The tops of all ``os.walk`` calls of the validator module's ``os``."""

    tops: list[Path] = []
    original = validator_pipeline.os.walk

    def counting(top, *args, **kwargs):
        tops.append(Path(top))
        return original(top, *args, **kwargs)

    monkeypatch.setattr(validator_pipeline.os, "walk", counting)
    return tops


def _walk_counts(base: Path, imports: int, walks: list[Path]) -> tuple[int, int]:
    """Walks of the checkout: for the workspace, then for the prompt."""

    checkout = _checkout(base, imports)
    walks.clear()
    workspace = _workspace(checkout, base / "out")
    assert "existing_target" in {item.kind for item in workspace.context_files}
    for_workspace = walks.count(checkout)
    walks.clear()
    _prompt(workspace)
    return for_workspace, walks.count(checkout)


def test_walks_do_not_grow_with_the_imports(tmp_path, walks):
    few = _walk_counts(tmp_path / "few", 1, walks)
    many = _walk_counts(tmp_path / "many", 6, walks)
    assert many == few
    assert min(few) > 0


def test_the_scan_cache_switch_turns_the_memory_off(tmp_path, monkeypatch, walks):
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "0")
    few = _walk_counts(tmp_path / "few", 1, walks)
    many = _walk_counts(tmp_path / "many", 6, walks)
    assert many[0] >= few[0] + 5
    assert many[1] >= few[1] + 5


def test_the_prompt_and_the_files_are_the_same_byte_for_byte(tmp_path, monkeypatch):
    checkout = _checkout(tmp_path, 4)
    output = tmp_path / "out"

    def prepared():
        workspace = _workspace(checkout, output)
        files = {
            path.relative_to(output): path.read_bytes()
            for path in sorted(output.rglob("*"))
            if path.is_file()
        }
        return _prompt(workspace), files

    prompt, files = prepared()
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "0")
    assert (prompt, files) == prepared()
    for number in range(10, 14):
        assert f"{IMPORT}{number}" in prompt
        assert any(path.name == f"block-{number}.yaml" for path in files)


@pytest.mark.parametrize("scan_cache", ["1", "0"])
def test_a_link_that_appears_meanwhile_is_refused(tmp_path, monkeypatch, scan_cache):
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, scan_cache)
    checkout = _checkout(tmp_path, 3)
    original = evals._resolve_context_imports
    resolved: list[int] = []

    def planting(source_path, policy_root):
        dependencies = original(source_path, policy_root)
        if dependencies:
            if not resolved:
                _plant_link(checkout, tmp_path)
            resolved.append(len(dependencies))
        return dependencies

    monkeypatch.setattr(evals, "_resolve_context_imports", planting)
    with pytest.raises(UnsafeRulespecContextPath, match="contains a symlink"):
        _workspace(checkout, tmp_path / "out")
    assert resolved == [3]


@pytest.mark.parametrize("scan_cache", ["1", "0"])
def test_the_check_of_a_copied_target_sees_a_new_link(
    tmp_path, monkeypatch, scan_cache
):
    """A refused checkout ends this check without a finding, as without the memory."""

    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, scan_cache)
    checkout = _checkout(tmp_path, 3)
    context_files = _workspace(checkout, tmp_path / "out").context_files
    (checkout / "us-ga" / DIRECTORY / "block-10.yaml").unlink()
    guidance = evals._format_existing_target_validation_guidance
    assert f"`{IMPORT}10` does not resolve" in guidance(context_files)

    original = evals._first_existing_context_import_file
    asked: list[str] = []

    def planting(import_path, policy_repo_root):
        found = original(import_path, policy_repo_root)
        if not asked:
            _plant_link(checkout, tmp_path)
        asked.append(import_path)
        return found

    monkeypatch.setattr(evals, "_first_existing_context_import_file", planting)
    assert "does not resolve" not in guidance(context_files)
    assert asked == [f"{IMPORT}10"]


def test_a_refusal_is_never_kept(tmp_path):
    checkout = _checkout(tmp_path, 3)
    link = _plant_link(checkout, tmp_path)
    with validator_pipeline._symlink_audit_memo_scope():
        with pytest.raises(UnsafeRulespecContextPath, match="contains a symlink"):
            _workspace(checkout, tmp_path / "out")
        assert validator_pipeline._SYMLINK_AUDIT_MEMO.get() == {}
        link.unlink()
        assert _workspace(checkout, tmp_path / "out").context_files


def test_the_import_guard_runs_without_the_memory(tmp_path, walks):
    checkout = _checkout(tmp_path, 2)
    seen: list[tuple[object, list[Path]]] = []

    def probe(path: Path) -> LoadProbe:
        walks.clear()
        for _ in range(2):
            validator_pipeline._reject_rulespec_checkout_symlinks(checkout, label="x")
        seen.append((validator_pipeline._SYMLINK_AUDIT_MEMO.get(), list(walks)))
        return LoadProbe(True)

    assert _workspace(checkout, tmp_path / "out", context_import_probe=probe)
    assert seen
    assert all(item == (None, [checkout, checkout]) for item in seen)


def test_whatever_runs_after_the_workspace_walks_again(tmp_path, walks):
    checkout = _checkout(tmp_path, 3)
    _prompt(_workspace(checkout, tmp_path / "out"))
    assert validator_pipeline._SYMLINK_AUDIT_MEMO.get() is None
    walks.clear()
    for _ in range(2):
        validator_pipeline._reject_rulespec_checkout_symlinks(checkout, label="x")
    assert walks == [checkout, checkout]
