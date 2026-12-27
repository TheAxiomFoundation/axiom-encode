"""The list of sibling rule names looks its directory up once in the plain case.

The prompt lists the rule names of every other module in the target's
directory. One by one, each module costs five look-ups of the content root, and
each look-up starts two Git processes. In a directory with hundreds of modules
that took minutes before every model call.

``_plain_sibling_rule_names`` needs one look-up for the whole directory. It
gives up at the first link, change or error, and the modules are then listed one
by one. The reference here is that same code with the fast way switched off.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from axiom_encode import repo_routing
from axiom_encode.harness import evals
from tests.environment_assertions import hides_environment

CITATION = "us-ga/manual/dfcs/snap/3720/block-2"
DIRECTORY = Path("policies/dfcs/snap/3720")
TARGET = DIRECTORY / "block-2.yaml"
MODULES = f"us-ga:{DIRECTORY.as_posix()}"
ORIGIN = "https://github.com/TheAxiomFoundation/rulespec-us.git"
OTHER_ORIGIN = "https://github.com/TheAxiomFoundation/other.git"


@pytest.fixture(autouse=True)
def _git_reads_no_configuration_of_the_host(tmp_path_factory, monkeypatch):
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name, raising=False)
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.fixture
def tries(monkeypatch) -> list[str]:
    """What became of each try of the fast way: "plain" or "given up"."""

    original = evals._plain_sibling_rule_names
    seen: list[str] = []

    def watching(*arguments):
        seen.append("given up")
        listed = original(*arguments)
        seen[-1] = "plain"
        return listed

    monkeypatch.setattr(evals, "_plain_sibling_rule_names", watching)
    return seen


def _refuse(*_arguments):
    raise ValueError("switched off")


def _one_by_one(
    root: Path,
    target: Path = TARGET,
    change: Callable[[Path], object] = lambda _root: None,
):
    """The list without the fast way; ``change`` comes where that would run."""

    def change_and_refuse(*_arguments):
        change(root)
        _refuse()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(evals, "_plain_sibling_rule_names", change_and_refuse)
        return evals._same_directory_sibling_rule_names(target, root)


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


# --- the plain case ---------------------------------------------------------


@pytest.mark.parametrize("directory", [DIRECTORY, Path(), Path("statutes")])
def test_the_plain_case_gives_the_same_list(tmp_path, tries, directory):
    root = _checkout(tmp_path, 12, directory=directory)
    target = directory / "block-2.yaml"
    listed = evals._same_directory_sibling_rule_names(target, root)
    assert tries == ["plain"]
    assert listed == _one_by_one(root, target)
    assert len(listed) == 12


def test_odd_regular_files_give_the_same_list(tmp_path, tries):
    root = _checkout(tmp_path)
    directory = root / DIRECTORY
    (directory / "block-2.yaml").write_text(_module("target_rule"))
    (directory / "block-3.test.yaml").write_text(_module("test_rule"))
    (directory / "empty.yaml").write_text("")
    (directory / "list.yaml").write_text("- name: no_module\n")
    (directory / "no-rules.yaml").write_text("format: rulespec/v1\nrules: []\n")
    (directory / "rules-text.yaml").write_text("rules: some text\n")
    (directory / "broken.yaml").write_text("rules: [")
    (directory / "bad-date.yaml").write_text("rules: [{name: 2026-13-45}]\n")
    (directory / "numbers.yaml").write_text("rules: [{name: 7}, {name: }, 3]\n")
    (directory / "odd-names.yaml").write_text(_module("'two words'", "' spaced '"))
    (directory / "lines.yaml").write_bytes(
        _module("windows_rule").replace("\n", "\r\n").encode()
    )
    for name in ("a.b.yaml", ".yaml", ".hidden.yaml", "two words.yaml", "ü.yaml"):
        (directory / name).write_text(_module("some_rule"))
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["plain"]
    assert listed == _one_by_one(root)
    assert {"spaced", "windows_rule", "some_rule"} <= {
        name for item in listed for name in item.names
    }


def test_the_prompt_is_the_same_byte_for_byte(tmp_path, tries, monkeypatch):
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
    assert tries == ["plain"]
    monkeypatch.setattr(evals, "_plain_sibling_rule_names", _refuse)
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
    for modules in (0, 1, 24):
        root = _checkout(tmp_path / str(modules), modules)
        calls.clear()
        listed = evals._same_directory_sibling_rule_names(TARGET, root)
        assert len(listed) == modules
        counts.append(len(calls))
    assert counts == [0, 2, 2]
    calls.clear()
    _one_by_one(root)
    assert len(calls) == 24 * 10


def test_a_changed_module_is_read_again(tmp_path, tries):
    """Also when its size and its modification time stay the same."""

    root = _checkout(tmp_path, 1)
    module = root / DIRECTORY / "block-3.yaml"
    before = module.stat()
    evals._same_directory_sibling_rule_names(TARGET, root)
    module.write_text(module.read_text().replace("block_3_outcome", "block_3_renamed"))
    os.utime(module, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert module.stat().st_size == before.st_size
    (listed,) = evals._same_directory_sibling_rule_names(TARGET, root)
    assert listed.names == ("block_3_renamed", "shared_name")
    assert tries == ["plain", "plain"]


# --- anything else is listed one by one -------------------------------------


def _outside(root: Path) -> Path:
    """A module and a folder of modules outside the checkout."""

    folder = root.parents[1] / "outside"
    if not folder.exists():
        folder.mkdir()
        for index in range(3, 7):
            (folder / f"block-{index}.yaml").write_text(_module("away"))
    return folder


def _first(root: Path) -> Path:
    return root / DIRECTORY / "block-3.yaml"


def _module_becomes_a_link(root: Path) -> None:
    _first(root).unlink()
    _first(root).symlink_to(_outside(root) / "block-3.yaml")


def _module_becomes_a_folder(root: Path) -> None:
    _first(root).unlink()
    _first(root).mkdir()


def _module_becomes_a_pipe(root: Path) -> None:
    _first(root).unlink()
    os.mkfifo(_first(root))


def _module_goes(root: Path) -> None:
    _first(root).unlink()


def _module_changes(root: Path) -> None:
    _first(root).write_text(_module("changed_rule"))


def _origin_changes(root: Path) -> None:
    _git(root.parent, "remote", "set-url", "origin", OTHER_ORIGIN)


def _origin_goes(root: Path) -> None:
    _git(root.parent, "remote", "remove", "origin")


def _git_goes(root: Path) -> None:
    (root.parent / ".git").rename(root.parents[1] / "git")


def _directory_becomes_a_link(root: Path) -> None:
    (root / DIRECTORY).rename(root.parents[1] / "moved")
    (root / DIRECTORY).symlink_to(root.parents[1] / "moved")


def _directory_is_exchanged(root: Path) -> None:
    (root / DIRECTORY).rename(root.parents[1] / "moved")
    _outside(root).rename(root / DIRECTORY)


def _parent_becomes_a_link(root: Path) -> None:
    other = root.parent / "us-ca" / "policies"
    other.parent.mkdir()
    (root / "policies").rename(other)
    (root / "policies").symlink_to(other)


UNUSUAL = [
    _module_becomes_a_link,
    _module_becomes_a_folder,
    _module_becomes_a_pipe,
    _origin_changes,
]


@pytest.mark.parametrize("change", UNUSUAL)
def test_an_unusual_directory_gives_the_same_list(tmp_path, tries, change):
    root = _checkout(tmp_path)
    change(root)
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["given up"]
    assert listed == _one_by_one(root)
    assert len(listed) >= 3


@pytest.mark.parametrize("change", [_origin_goes, _git_goes])
def test_a_checkout_without_an_origin_gives_the_same_list(tmp_path, tries, change):
    """Its folder's name decides, so this is the plain case."""

    root = _checkout(tmp_path)
    change(root)
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["plain"]
    assert listed == _one_by_one(root)
    assert len(listed) == 4


def test_a_checkout_with_another_name_gives_the_same_list(tmp_path, tries):
    root = _checkout(tmp_path, name="checkout")
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["given up"]
    assert listed == _one_by_one(root)
    assert {item.import_path.split("/")[0] for item in listed} == {"external"}


@pytest.mark.parametrize("a_look_up_fails", [False, True])
def test_program_specs_are_left_out(tmp_path, tries, monkeypatch, a_look_up_fails):
    directory = Path("programs/snap")
    root = _checkout(tmp_path, directory=directory)
    if a_look_up_fails:
        _fail_the_first_look_up(monkeypatch)
    assert evals._same_directory_sibling_rule_names(directory / "new.yaml", root) == ()
    assert tries == ["given up"]


def test_a_module_that_is_no_text_raises_as_before(tmp_path, tries):
    root = _checkout(tmp_path)
    _first(root).write_bytes(b"rules: caf\xe9\n")
    with pytest.raises(UnicodeDecodeError):
        _one_by_one(root)
    with pytest.raises(UnicodeDecodeError):
        evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["given up"]


def test_without_the_memory_of_texts_the_list_is_the_same(tmp_path, tries, monkeypatch):
    root = _checkout(tmp_path)
    monkeypatch.setenv("AXIOM_ENCODE_SCAN_CACHE", "0")
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["given up"]
    assert listed == _one_by_one(root)
    assert len(listed) == 4


# --- something changes while the list is made -------------------------------


def _at(monkeypatch, name: str, number: int, change: Callable[[], object]) -> None:
    """Call ``change`` right before this call of the function in ``evals``."""

    original = getattr(evals, name)
    calls = 0

    @hides_environment
    def watching(*arguments, **options):
        nonlocal calls
        calls += 1
        if calls == number:
            change()
        return original(*arguments, **options)

    monkeypatch.setattr(evals, name, watching)


def _fail_the_first_look_up(monkeypatch) -> None:
    original = repo_routing._run_git_probe
    failed: list[list[str]] = []

    def failing(command):
        if not failed:
            failed.append(command)
            return subprocess.CompletedProcess(command, 128, "", "fatal: once")
        return original(command)

    monkeypatch.setattr(repo_routing, "_run_git_probe", failing)


OPENING = ("_open_secure_eval_parent", 1)
READING = ("text_facts", 3)
LOOKING_UP = ("find_policy_repo_root", 1)
LAST_CHECK = ("_open_secure_eval_parent", 2)
CHANGES = [
    *((READING, change) for change in UNUSUAL),
    (READING, _module_goes),
    (READING, _module_changes),
    (LOOKING_UP, _module_becomes_a_link),
    (LOOKING_UP, _module_changes),
    *(
        (moment, change)
        for moment in (OPENING, READING, LOOKING_UP, LAST_CHECK)
        for change in (
            _directory_becomes_a_link,
            _directory_is_exchanged,
            _parent_becomes_a_link,
        )
    ),
]


@pytest.mark.parametrize(
    ("moment", "change"),
    CHANGES,
    ids=lambda value: value.__name__ if callable(value) else value[0].strip("_"),
)
def test_after_a_change_the_modules_are_listed_one_by_one(
    tmp_path, tries, monkeypatch, moment, change
):
    reference = _one_by_one(_checkout(tmp_path / "reference"), change=change)
    root = _checkout(tmp_path / "changed")
    _at(monkeypatch, *moment, lambda: change(root))
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["given up"] or (moment, change) == (
        OPENING,
        _directory_is_exchanged,
    )
    assert listed == reference


def test_a_module_that_is_a_link_for_a_moment_brings_nothing_in(
    tmp_path, tries, monkeypatch
):
    root = _checkout(tmp_path)
    expected = _one_by_one(root)
    module = root / DIRECTORY / "block-5.yaml"
    kept = tmp_path / "kept.yaml"

    def link() -> None:
        module.rename(kept)
        module.symlink_to(_outside(root) / "block-5.yaml")

    def restore() -> None:
        module.unlink()
        kept.rename(module)

    _at(monkeypatch, "text_facts", 2, link)
    _at(monkeypatch, "_rulespec_rule_names_from_file", 1, restore)
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["given up"]
    assert not kept.exists()
    assert listed == expected


def test_a_directory_that_is_another_for_a_moment_brings_nothing_in(
    tmp_path, tries, monkeypatch
):
    root = _checkout(tmp_path)
    expected = _one_by_one(root)
    outside = _outside(root)

    def restore() -> None:
        (root / DIRECTORY).rename(outside)
        (tmp_path / "moved").rename(root / DIRECTORY)

    _at(monkeypatch, *OPENING, lambda: _directory_is_exchanged(root))
    _at(monkeypatch, "text_facts", 1, restore)
    listed = evals._same_directory_sibling_rule_names(TARGET, root)
    assert tries == ["given up"]
    assert listed == expected


def test_a_look_up_that_fails_once_changes_nothing(tmp_path, tries, monkeypatch):
    root = _checkout(tmp_path)
    expected = _one_by_one(root)
    _fail_the_first_look_up(monkeypatch)
    assert evals._same_directory_sibling_rule_names(TARGET, root) == expected
    assert tries == ["given up"]


@pytest.mark.parametrize("change", [None, _module_becomes_a_link, _origin_changes])
def test_no_file_stays_open(tmp_path, change):
    root = _checkout(tmp_path)
    if change is not None:
        change(root)
    before = len(os.listdir("/dev/fd"))
    evals._same_directory_sibling_rule_names(TARGET, root)
    assert len(os.listdir("/dev/fd")) == before
