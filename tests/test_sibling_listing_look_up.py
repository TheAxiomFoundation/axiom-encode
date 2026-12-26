"""The list of sibling rule names looks its directory up once.

The prompt lists the rule names of every other module in the target's
directory. For each module the content root was looked up five times, and each
look-up starts two Git processes. In a directory with hundreds of modules that
took minutes before every model call. The modules share one directory, so one
look-up gives the import path of each. ``_one_by_one`` keeps the old way, module
by module, as the reference.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from axiom_encode import repo_routing
from axiom_encode.harness import evals
from axiom_encode.harness.dependency_stubs import (
    UnsafeRulespecContextPath,
    validate_rulespec_context_directory,
)

CITATION = "us-ga/manual/dfcs/snap/3720/block-2"
DIRECTORY = Path("policies/dfcs/snap/3720")
TARGET = DIRECTORY / "block-2.yaml"
MODULES = f"us-ga:{DIRECTORY.as_posix()}"
ORIGIN = "https://github.com/TheAxiomFoundation/rulespec-us.git"
OTHER_ORIGIN = "https://github.com/TheAxiomFoundation/other.git"


@pytest.fixture(autouse=True)
def _git_reads_no_configuration_of_the_host(tmp_path_factory, monkeypatch):
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _git(checkout: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=checkout, check=True)


def _module(*names: str) -> str:
    return "format: rulespec/v1\nrules:\n" + "".join(
        f"  - name: {name}\n    kind: derived\n    entity: Household\n"
        "    dtype: Judgment\n    period: Month\n"
        for name in names
    )


def _checkout(
    base: Path,
    modules: int,
    *,
    name: str = "rulespec-us",
    origin: str | None = ORIGIN,
    directory: Path = DIRECTORY,
) -> Path:
    """Make a checkout with this many modules beside the target; return its root."""

    checkout = base / name
    root = checkout / "us-ga"
    (root / directory).mkdir(parents=True)
    if origin is not None:
        _git(checkout, "init", "-q")
        _git(checkout, "remote", "add", "origin", origin)
    for index in range(3, 3 + modules):
        (root / directory / f"block-{index}.yaml").write_text(
            _module(f"block_{index}_outcome", "shared_name")
        )
    return root


def _one_by_one(target_rel: Path, policy_root: Path):
    """The list as it was made before: five look-ups for each module."""

    target_path = policy_root / target_rel
    parent = validate_rulespec_context_directory(target_path.parent, policy_root)
    key = evals._natural_file_name_key
    modules = sorted(
        (
            sibling
            for sibling in parent.glob("*.yaml")
            if not sibling.name.endswith(".test.yaml")
            and sibling.name != target_path.name
        ),
        key=lambda sibling: (key(sibling.name), sibling.name),
    )
    before = sum(1 for sibling in modules if key(sibling.name) < key(target_path.name))
    by_distance = sorted(
        enumerate(modules),
        key=lambda item: (
            before - item[0] if item[0] < before else item[0] - before + 1,
            item[0],
        ),
    )
    inventory = []
    for _position, sibling in by_distance:
        if sibling.is_symlink() or not sibling.is_file():
            continue
        names = tuple(
            sorted(
                name
                for name in evals._rulespec_rule_names_from_file(sibling)
                if evals._SIBLING_RULE_NAME_PATTERN.fullmatch(name)
            )
        )
        if not names:
            continue
        try:
            import_path = evals._context_import_target(
                sibling, evals._context_import_relative_target(sibling, policy_root)
            )
        except UnsafeRulespecContextPath:
            continue
        if not evals._SIBLING_IMPORT_PATH_PATTERN.fullmatch(import_path):
            continue
        inventory.append(
            evals.SiblingModuleRuleNames(import_path=import_path, names=names)
        )
    return tuple(inventory)


def _odd_files(tmp_path: Path) -> Path:
    root = _checkout(tmp_path, 3)
    directory = root / DIRECTORY
    outside = tmp_path / "outside.yaml"
    outside.write_text(_module("outside_rule"))
    (directory / "link.yaml").symlink_to(outside)
    (directory / "folder.yaml").mkdir()
    (directory / "block-2.yaml").write_text(_module("target_rule"))
    (directory / "block-3.test.yaml").write_text(_module("test_rule"))
    (directory / "no-rules.yaml").write_text("format: rulespec/v1\nrules: []\n")
    (directory / "broken.yaml").write_text("rules: [")
    (directory / "odd-name.yaml").write_text(_module("'two words'", "good"))
    for name in ("a.b.yaml", ".yaml", ".hidden.yaml", "two words.yaml", "ü.yaml"):
        (directory / name).write_text(_module("some_rule"))
    return root


CHECKOUTS = {
    "ordinary": lambda base: _checkout(base, 12),
    "no Git": lambda base: _checkout(base, 3, origin=None),
    "origin of another repository": lambda base: _checkout(
        base, 3, origin=OTHER_ORIGIN
    ),
    "folder with another name": lambda base: _checkout(base, 3, name="checkout"),
    "odd files": _odd_files,
}


@pytest.mark.parametrize("make", CHECKOUTS.values(), ids=CHECKOUTS)
def test_the_list_is_the_same_as_one_by_one(tmp_path, make):
    root = make(tmp_path)
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert listed == _one_by_one(TARGET, root)
    assert len(listed) >= 3


@pytest.mark.parametrize("directory", [Path(), Path("programs/snap"), Path("statutes")])
def test_the_list_is_the_same_in_other_directories(tmp_path, directory):
    root = _checkout(tmp_path, 3, directory=directory)
    target = directory / "block-2.yaml"
    listed = evals._same_directory_sibling_rule_names(target, root)
    assert listed == _one_by_one(target, root)
    assert len(listed) == (0 if directory.parts[:1] == ("programs",) else 3)


def test_the_prompt_is_the_same_byte_for_byte(tmp_path, monkeypatch):
    root = _checkout(tmp_path, 12)

    def prompt() -> str:
        workspace = evals.prepare_eval_workspace(
            citation=CITATION,
            runner=evals.parse_runner_spec("openai:gpt-5.5"),
            output_root=tmp_path / "out",
            source_text="A household reports substantial winnings.",
            axiom_rules_path=root,
            mode="repo-augmented",
            extra_context_paths=[],
        )
        return evals._build_eval_prompt(
            CITATION,
            "repo-augmented",
            workspace,
            workspace.context_files,
            target_file_name="block-2.yaml",
            target_ref_prefix=f"{MODULES}/block-2",
            include_tests=True,
            runner_backend="openai",
        )

    new = prompt()
    monkeypatch.setattr(evals, "_same_directory_sibling_rule_names", _one_by_one)
    assert new == prompt()
    for index in range(3, 15):
        assert f"`{MODULES}/block-{index}`" in new


def test_git_is_asked_once_for_the_directory(tmp_path, monkeypatch):
    calls: list[list[str]] = []
    original = repo_routing._run_git_probe

    def counting(command):
        calls.append(command)
        return original(command)

    monkeypatch.setattr(repo_routing, "_run_git_probe", counting)
    counts = []
    for modules in (1, 24):
        root = _checkout(tmp_path / str(modules), modules)
        calls.clear()
        listed = evals._same_directory_sibling_rule_names(TARGET, root)
        assert len(listed) == modules
        counts.append(len(calls))
    assert counts == [2, 2]
    calls.clear()
    _one_by_one(TARGET, root)
    assert len(calls) == 24 * 10


def _while_reading(monkeypatch, position: int, change) -> list[str]:
    """Call ``change`` when the module at this position is about to be read."""

    original = evals._rulespec_rule_names_from_file
    read: list[str] = []

    def reading(path):
        read.append(path.name)
        if len(read) == position:
            change(path.parent / read[0])
        return original(path)

    monkeypatch.setattr(evals, "_rulespec_rule_names_from_file", reading)
    return read


@pytest.mark.parametrize("how", ["link", "folder", "gone"])
def test_a_module_that_is_replaced_meanwhile_is_left_out(tmp_path, monkeypatch, how):
    """Its neighbours keep their own import paths."""

    root = _checkout(tmp_path, 4)
    outside = tmp_path / "other.yaml"
    outside.write_text(_module("outside_rule"))

    def replace(first: Path) -> None:
        first.unlink()
        if how == "link":
            first.symlink_to(outside)
        elif how == "folder":
            first.mkdir()

    read = _while_reading(monkeypatch, 3, replace)
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert read == [f"block-{index}.yaml" for index in range(3, 7)]
    assert [item.import_path for item in listed] == [
        f"{MODULES}/block-{index}" for index in range(4, 7)
    ]


def test_an_origin_that_changes_while_the_modules_are_read(tmp_path, monkeypatch):
    """One look-up after the reading decides for the whole list.

    One by one, the modules read before the change kept the canonical path and
    the later ones lost it.
    """

    def set_origin(url: str):
        return lambda _first: _git(root.parent, "remote", "set-url", "origin", url)

    root = _checkout(tmp_path, 4)
    with monkeypatch.context() as patch:
        _while_reading(patch, 3, set_origin(OTHER_ORIGIN))
        old = _one_by_one(TARGET, root)
    assert [item.import_path for item in old] == [
        f"{MODULES}/block-3",
        f"{MODULES}/block-4",
        "external/block-5",
        "external/block-6",
    ]
    set_origin(ORIGIN)(None)
    with monkeypatch.context() as patch:
        _while_reading(patch, 3, set_origin(OTHER_ORIGIN))
        new = evals._same_directory_sibling_rule_names(TARGET, root)
    assert [item.import_path for item in new] == [
        f"external/block-{index}" for index in range(3, 7)
    ]
    assert [item.names for item in new] == [item.names for item in old]


def test_a_directory_that_becomes_a_link_has_no_canonical_path(tmp_path, monkeypatch):
    root = _checkout(tmp_path, 4)
    directory = root / DIRECTORY
    moved = tmp_path / "moved"

    def link(_first: Path) -> None:
        directory.rename(moved)
        directory.symlink_to(moved, target_is_directory=True)

    _while_reading(monkeypatch, 3, link)
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert {item.import_path.rsplit("/", 1)[0] for item in listed} == {"external"}
