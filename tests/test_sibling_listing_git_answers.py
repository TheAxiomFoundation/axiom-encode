"""The list of sibling rule names asks Git once for the checkout.

The prompt lists the rule names of every other module in the target's
directory. For each module the content root is looked up five times, and each
look-up asks Git for the checkout's top level and its origin. Within one list
both answers are kept as long as neither call fails. The reference is the same
list with nothing kept.
"""

from __future__ import annotations

import contextvars
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from axiom_encode import repo_routing
from axiom_encode.harness import evals
from tests.environment_assertions import hides_environment

DIRECTORY = Path("policies/dfcs/snap/3720")
TARGET = DIRECTORY / "block-2.yaml"
MODULES = f"us-ga:{DIRECTORY.as_posix()}"
ORIGIN = "https://github.com/TheAxiomFoundation/rulespec-us.git"
OTHER_ORIGIN = "https://github.com/TheAxiomFoundation/other.git"
IDENTITY = "rulespec-us/us-ga"


@pytest.fixture(autouse=True)
def _git_reads_no_configuration_of_the_host(tmp_path_factory, monkeypatch):
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name, raising=False)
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
    modules: int = 4,
    *,
    name: str = "rulespec-us",
    origin: str | None = ORIGIN,
    directory: Path = DIRECTORY,
    content: str = "us-ga",
) -> Path:
    """Make a checkout with this many modules beside the target; return its root."""

    checkout = base / name
    root = checkout / content
    (root / directory).mkdir(parents=True)
    _git(checkout, "init", "-q")
    if origin is not None:
        _git(checkout, "remote", "add", "origin", origin)
    for index in range(3, 3 + modules):
        (root / directory / f"block-{index}.yaml").write_text(
            _module(f"block_{index}_outcome", "shared_name")
        )
    return root


def _listed(root: Path, target: Path = TARGET, *, kept: bool = True):
    with pytest.MonkeyPatch.context() as patch:
        if not kept:
            patch.setattr(
                repo_routing,
                "_ask_git",
                lambda command: repo_routing._run_git_probe(command),
            )
        return evals._same_directory_sibling_rule_names(target, root)


@pytest.fixture
def calls(monkeypatch) -> list[str]:
    """Git's part of each call: "rev-parse" or "remote"."""

    original = repo_routing._run_git_probe
    made: list[str] = []

    def counting(command):
        made.append(command[3])
        return original(command)

    monkeypatch.setattr(repo_routing, "_run_git_probe", counting)
    return made


def test_git_is_asked_once_for_the_checkout(tmp_path, calls):
    for modules in (1, 24):
        root = _checkout(tmp_path / str(modules), modules)
        calls.clear()
        assert len(_listed(root)) == modules
        assert calls == ["rev-parse", "remote"]
        calls.clear()
        assert len(_listed(root, kept=False)) == modules
        assert calls == ["rev-parse", "remote"] * 5 * modules


def test_outside_a_list_git_is_asked_each_time(tmp_path, calls):
    root = _checkout(tmp_path)
    for _ in range(2):
        assert repo_routing.canonical_rulespec_root_identity(root) == IDENTITY
    assert calls == ["rev-parse", "remote"] * 2


def test_each_checkout_has_its_own_answers(tmp_path, calls):
    """The inner checkout's origin doesn't fit, so the outer one decides."""

    root = _checkout(tmp_path)
    folder = _checkout(
        root / "policies", name="rulespec-uk", origin=OTHER_ORIGIN, content="uk"
    )
    target = folder.relative_to(root) / TARGET
    calls.clear()
    listed = _listed(root, target)
    assert calls == ["rev-parse", "remote"] * 2
    assert listed == _listed(root, target, kept=False)
    assert [item.import_path for item in listed] == [
        f"us-ga:policies/rulespec-uk/uk/{DIRECTORY.as_posix()}/block-{index}"
        for index in range(3, 7)
    ]


def _odd_files(base: Path) -> Path:
    root = _checkout(base)
    directory = root / DIRECTORY
    (base / "outside.yaml").write_text(_module("outside_rule"))
    (directory / "link.yaml").symlink_to(base / "outside.yaml")
    (directory / "folder.yaml").mkdir()
    (directory / "broken.yaml").write_text("rules: [")
    for name in ("a.b.yaml", ".hidden.yaml", "two words.yaml"):
        (directory / name).write_text(_module("some_rule"))
    return root


CHECKOUTS: dict[str, Callable[[Path], Path]] = {
    "ordinary": _checkout,
    "no origin": lambda base: _checkout(base, origin=None),
    "origin of another repository": lambda base: _checkout(base, origin=OTHER_ORIGIN),
    "folder with another name": lambda base: _checkout(base, name="checkout"),
    "odd files": _odd_files,
}


@pytest.mark.parametrize("make", CHECKOUTS.values(), ids=CHECKOUTS)
def test_the_list_is_the_same(tmp_path, make):
    root = make(tmp_path)
    assert _listed(root) == _listed(root, kept=False)
    assert len(_listed(root)) >= 4


def _fail(monkeypatch, failing: set[int], *, raises: bool) -> list[int]:
    """Let these calls to Git fail; return the counter of the calls."""

    original = repo_routing._run_git_probe
    number = [0]

    def sometimes_failing(command):
        number[0] += 1
        if number[0] not in failing:
            return original(command)
        if raises:
            raise subprocess.TimeoutExpired("git", 1)
        return subprocess.CompletedProcess(command, 128, "", "fatal: once")

    monkeypatch.setattr(repo_routing, "_run_git_probe", sometimes_failing)
    return number


def test_program_specs_stay_out(tmp_path):
    root = _checkout(tmp_path, directory=Path("programs/snap"))
    assert _listed(root, Path("programs/snap/new.yaml")) == ()


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("directory", [DIRECTORY, Path("programs/snap")])
@pytest.mark.parametrize("origin", [ORIGIN, OTHER_ORIGIN])
@pytest.mark.parametrize(
    ("failing", "made"),
    [({1}, 3), ({2}, 4), ({1, 2}, 4), ({1, 3}, 5), ({2, 4}, 6), ({1, 2, 3}, 5)],
)
def test_after_a_failed_call_both_are_made_again(
    tmp_path, monkeypatch, failing, made, origin, directory, raises
):
    root = _checkout(tmp_path, origin=origin, directory=directory)
    number = _fail(monkeypatch, failing, raises=raises)
    kept = _listed(root, directory / "block-2.yaml")
    assert number == [made]
    number[0] = 0
    assert kept == _listed(root, directory / "block-2.yaml", kept=False)


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("directory", [DIRECTORY, Path("programs/snap")])
@pytest.mark.parametrize("failing", [set(), {3}, {4}, {5}, {7, 8}])
def test_without_an_origin_every_call_is_made(
    tmp_path, monkeypatch, failing, directory, raises
):
    root = _checkout(tmp_path, 1, origin=None, directory=directory)
    number = _fail(monkeypatch, failing, raises=raises)
    kept = _listed(root, directory / "block-2.yaml")
    made = number[0]
    assert made > 2
    number[0] = 0
    assert kept == _listed(root, directory / "block-2.yaml", kept=False)
    assert number == [made]


def _while_reading(monkeypatch, position: int, change: Callable[[], object]) -> None:
    """Call ``change`` when the module at this position is about to be read."""

    original = evals._rulespec_rule_names_from_file
    read = 0

    @hides_environment
    def reading(path):
        nonlocal read
        read += 1
        if read == position:
            change()
        return original(path)

    monkeypatch.setattr(evals, "_rulespec_rule_names_from_file", reading)


def _outside(root: Path) -> Path:
    folder = root.parents[1] / "outside"
    folder.mkdir()
    for index in range(3, 7):
        (folder / f"block-{index}.yaml").write_text(_module("away"))
    return folder


def _first_module_goes(root: Path) -> None:
    (root / DIRECTORY / "block-3.yaml").unlink()


def _last_module_becomes_a_link(root: Path) -> None:
    (root / DIRECTORY / "block-6.yaml").unlink()
    (root / DIRECTORY / "block-6.yaml").symlink_to(_outside(root) / "block-6.yaml")


def _directory_becomes_a_link(root: Path) -> None:
    (root / DIRECTORY).rename(root.parents[1] / "moved")
    (root / DIRECTORY).symlink_to(_outside(root))


def _directory_is_exchanged(root: Path) -> None:
    (root / DIRECTORY).rename(root.parents[1] / "moved")
    _outside(root).rename(root / DIRECTORY)


def _content_root_becomes_a_link(root: Path) -> None:
    root.rename(root.parent / "us-ca")
    root.symlink_to(root.parent / "us-ca")


def _git_folder_goes(root: Path) -> None:
    (root.parent / ".git").rename(root.parents[1] / "git")


def _another_source_root_appears(root: Path) -> None:
    (root.parent / "statutes").mkdir()


@pytest.mark.parametrize("position", [1, 3])
@pytest.mark.parametrize(
    "change",
    [
        _first_module_goes,
        _last_module_becomes_a_link,
        _directory_becomes_a_link,
        _directory_is_exchanged,
        _content_root_becomes_a_link,
        _git_folder_goes,
        _another_source_root_appears,
    ],
)
def test_a_change_of_files_or_folders_is_seen_as_before(tmp_path, change, position):
    """Only Git's answers are kept: each check of a path runs for each module."""

    lists = []
    for kept in (True, False):
        root = _checkout(tmp_path / str(kept))
        with pytest.MonkeyPatch.context() as patch:
            _while_reading(patch, position, lambda root=root: change(root))
            lists.append(_listed(root, kept=kept))
    assert lists[0] == lists[1]


def _set_other_origin(root: Path) -> None:
    _git(root.parent, "remote", "set-url", "origin", OTHER_ORIGIN)


def test_a_new_origin_is_seen_by_the_next_list(tmp_path, monkeypatch):
    root = _checkout(tmp_path)
    with monkeypatch.context() as patch:
        _while_reading(patch, 3, lambda: _set_other_origin(root))
        during = _listed(root)
    assert [item.import_path for item in during] == [
        f"{MODULES}/block-{index}" for index in range(3, 7)
    ]
    assert repo_routing._GIT_ANSWERS.get() is None
    assert [item.import_path for item in _listed(root)] == [
        f"external/block-{index}" for index in range(3, 7)
    ]


@pytest.mark.parametrize(
    "scope",
    [
        repo_routing._rulespec_routing_cache_scope,
        repo_routing._checkout_identity_memo_scope,
    ],
)
def test_the_older_memories_get_no_kept_answer(tmp_path, monkeypatch, scope):
    root = _checkout(tmp_path)
    with scope():
        with monkeypatch.context() as patch:
            _while_reading(patch, 3, lambda: _set_other_origin(root))
            during = _listed(root)
        assert repo_routing.canonical_rulespec_root_identity(root) is None
    assert [item.import_path for item in during] == [
        f"{MODULES}/block-3",
        f"{MODULES}/block-4",
        "external/block-5",
        "external/block-6",
    ]


def test_nothing_is_kept_after_an_error(tmp_path, monkeypatch):
    root = _checkout(tmp_path)
    (root / DIRECTORY / "block-4.yaml").write_bytes(b"rules: caf\xe9\n")
    with pytest.raises(UnicodeDecodeError):
        _listed(root)
    assert repo_routing._GIT_ANSWERS.get() is None


@pytest.mark.parametrize("fails", [False, True])
def test_a_task_from_inside_the_list_asks_git_itself(tmp_path, monkeypatch, fails):
    """A task or thread that starts during the list inherits its context."""

    root = _checkout(tmp_path)
    if fails:
        (root / DIRECTORY / "block-6.yaml").write_bytes(b"rules: caf\xe9\n")
    inherited: list[contextvars.Context] = []
    with monkeypatch.context() as patch:
        _while_reading(patch, 3, lambda: inherited.append(contextvars.copy_context()))
        if fails:
            with pytest.raises(UnicodeDecodeError):
                _listed(root)
        else:
            assert len(_listed(root)) == 4
    (context,) = inherited
    identity = repo_routing.canonical_rulespec_root_identity
    assert context.run(identity, root) == IDENTITY
    _set_other_origin(root)
    assert context.run(identity, root) is None
