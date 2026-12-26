"""Preparing a workspace asks Git for a checkout's identity once, not once a module.

The prompt lists the rule names of every other module in the target's
directory. For each of them the content root was looked up several times, and
each look-up started two Git processes. In a directory with hundreds of
modules that took minutes before every model call.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from axiom_encode import repo_routing
from axiom_encode.harness import evals
from axiom_encode.repo_routing import inspect_canonical_rulespec_checkout
from axiom_encode.scan_memo import SCAN_CACHE_ENVIRONMENT_VARIABLE

CITATION = "us-ga/manual/dfcs/snap/3720/block-2"
DIRECTORY = Path("policies/dfcs/snap/3720")
ORIGIN = "https://github.com/TheAxiomFoundation/rulespec-us.git"
OTHER_ORIGIN = "https://github.com/TheAxiomFoundation/other.git"


@pytest.fixture(autouse=True)
def _scan_cache_at_its_default(monkeypatch):
    monkeypatch.delenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, raising=False)


def _checkout(base: Path, modules: int) -> Path:
    checkout = base / "rulespec-us"
    directory = checkout / "us-ga" / DIRECTORY
    directory.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    subprocess.run(["git", "remote", "add", "origin", ORIGIN], cwd=checkout, check=True)
    for index in range(3, 3 + modules):
        (directory / f"block-{index}.yaml").write_text(
            "format: rulespec/v1\nrules:\n"
            f"  - name: block_{index}_outcome\n"
            "    kind: derived\n    entity: Household\n"
            "    dtype: Judgment\n    period: Month\n"
        )
    return checkout


def _prompt(checkout: Path, output: Path) -> str:
    workspace = evals.prepare_eval_workspace(
        citation=CITATION,
        runner=evals.parse_runner_spec("openai:gpt-5.5"),
        output_root=output,
        source_text="A household reports substantial winnings.",
        axiom_rules_path=checkout / "us-ga",
        mode="repo-augmented",
        extra_context_paths=[],
    )
    return evals._build_eval_prompt(
        CITATION,
        "repo-augmented",
        workspace,
        workspace.context_files,
        target_file_name="block-2.yaml",
        target_ref_prefix="us-ga:policies/dfcs/snap/3720/block-2",
        include_tests=True,
        runner_backend="openai",
    )


@pytest.fixture
def git_calls(monkeypatch) -> list[tuple[str, ...]]:
    calls: list[tuple[str, ...]] = []
    original = repo_routing._run_git_probe

    def counting(command):
        calls.append(tuple(command))
        return original(command)

    monkeypatch.setattr(repo_routing, "_run_git_probe", counting)
    return calls


def _workspace_git_calls(checkout: Path, output: Path, calls: list) -> int:
    calls.clear()
    evals.prepare_eval_workspace(
        citation=CITATION,
        runner=evals.parse_runner_spec("openai:gpt-5.5"),
        output_root=output,
        source_text="A household reports substantial winnings.",
        axiom_rules_path=checkout / "us-ga",
        mode="repo-augmented",
        extra_context_paths=[],
    )
    return len(calls)


def test_git_calls_do_not_grow_with_the_modules_of_the_directory(tmp_path, git_calls):
    few = _checkout(tmp_path / "few", 8)
    many = _checkout(tmp_path / "many", 24)
    with_few = _workspace_git_calls(few, tmp_path / "out-1", git_calls)
    with_many = _workspace_git_calls(many, tmp_path / "out-2", git_calls)
    assert 0 < with_many == with_few <= 20


def test_the_list_of_names_looks_its_directory_up_once(
    tmp_path, git_calls, monkeypatch
):
    """Also without the memory: a look-up checks many files, not only Git."""

    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "0")
    counts = []
    for modules in (1, 24):
        root = _checkout(tmp_path / str(modules), modules) / "us-ga"
        git_calls.clear()
        listed = evals._same_directory_sibling_rule_names(
            DIRECTORY / "block-2.yaml", root
        )
        assert len(listed) == modules
        counts.append(len(git_calls))
    assert 0 < counts[0] == counts[1]


def test_the_prompt_is_the_same_byte_for_byte(tmp_path, monkeypatch):
    checkout = _checkout(tmp_path, 12)
    output = tmp_path / "out"
    prompt = _prompt(checkout, output)
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "0")
    assert prompt == _prompt(checkout, output)
    for index in range(3, 15):
        assert f"`us-ga:policies/dfcs/snap/3720/block-{index}`" in prompt
        assert f"`block_{index}_outcome`" in prompt


def test_whatever_runs_after_the_workspace_asks_git_again(tmp_path, git_calls):
    checkout = _checkout(tmp_path, 8)
    _workspace_git_calls(checkout, tmp_path / "out", git_calls)
    git_calls.clear()
    assert inspect_canonical_rulespec_checkout(checkout).name == "rulespec-us"
    assert inspect_canonical_rulespec_checkout(checkout).name == "rulespec-us"
    assert len(git_calls) == 4
    assert repo_routing._CHECKOUT_IDENTITY_MEMO.get() is None


def test_the_scan_cache_switch_turns_the_memory_off(monkeypatch):
    with evals._workspace_checkout_identity_scope():
        assert repo_routing._CHECKOUT_IDENTITY_MEMO.get() == {}
    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, "0")
    with evals._workspace_checkout_identity_scope():
        assert repo_routing._CHECKOUT_IDENTITY_MEMO.get() is None


@pytest.mark.parametrize("scan_cache", ["1", "0"])
def test_a_checkout_that_changes_meanwhile_is_seen(tmp_path, monkeypatch, scan_cache):
    """An answer from before the change isn't used after it."""

    monkeypatch.setenv(SCAN_CACHE_ENVIRONMENT_VARIABLE, scan_cache)
    checkout = _checkout(tmp_path, 8)
    root = checkout / "us-ga"
    original = evals._rulespec_rule_names_from_file
    read: list[Path] = []

    def changing(path):
        read.append(path)
        if len(read) == 5:
            subprocess.run(
                ["git", "remote", "set-url", "origin", OTHER_ORIGIN],
                cwd=checkout,
                check=True,
            )
        return original(path)

    def listed():
        inventory = evals._same_directory_sibling_rule_names(
            DIRECTORY / "block-2.yaml", root
        )
        return {item.import_path.rsplit("/", 1)[0] for item in inventory}

    with evals._workspace_checkout_identity_scope():
        assert listed() == {"us-ga:policies/dfcs/snap/3720"}
        monkeypatch.setattr(evals, "_rulespec_rule_names_from_file", changing)
        # The origin names another repository now, so this isn't a RuleSpec
        # checkout any more and its modules have no import path.
        assert listed() == {"external"}
    assert len(read) == 8
