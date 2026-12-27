"""Which look-ups of a checkout's identity may be kept.

Two memories keep a passed look-up while its fingerprint stays the same: the
routing cache of one operation and the identity memo of one scan. Both keep it
only if the Git files that the fingerprint holds are ordinary ones and no
setting or variable points Git elsewhere. Otherwise Git is asked each time.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from axiom_encode import repo_routing
from axiom_encode.repo_routing import inspect_canonical_rulespec_checkout

ORIGIN = "https://github.com/TheAxiomFoundation/rulespec-us.git"
REWRITE = f'[url "https://example.com/not-us.git"]\n\tinsteadOf = {ORIGIN}\n'
SCOPES = {
    "routing cache": repo_routing._rulespec_routing_cache_scope,
    "identity memo": repo_routing._checkout_identity_memo_scope,
}


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    for name in [name for name in os.environ if name.startswith("GIT_")]:
        monkeypatch.delenv(name, raising=False)
    directory = tmp_path / "home"
    directory.mkdir()
    monkeypatch.setenv("HOME", str(directory))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(directory / ".config"))
    return directory


def _repository(path: Path) -> Path:
    path.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "remote", "add", "origin", ORIGIN], cwd=path, check=True)
    return path


@pytest.fixture
def checkout(tmp_path, home) -> Path:
    return _repository(tmp_path / "rulespec-us")


@pytest.fixture(params=SCOPES.values(), ids=SCOPES)
def memory(request):
    """One of the two memories, open; call it for the number of kept answers."""

    def kept() -> int:
        cache = repo_routing._RULESPEC_ROUTING_CACHE.get()
        if cache is not None:
            return len(cache.checkout_inspections)
        return len(repo_routing._CHECKOUT_IDENTITY_MEMO.get())

    with request.param():
        yield kept


def _name(checkout: Path) -> str | None:
    """The look-up's answer, which has to be the one without a memory."""

    answer = inspect_canonical_rulespec_checkout(checkout)
    assert answer == repo_routing._inspect_canonical_rulespec_checkout_uncached(
        checkout
    )
    return answer.name


def _add_to_config(checkout: Path, text: str | bytes) -> None:
    with (checkout / ".git" / "config").open("ab") as handle:
        handle.write(text if isinstance(text, bytes) else text.encode())


def test_an_ordinary_checkout_is_kept(checkout, home, memory):
    (home / ".gitconfig").write_text("[user]\n\tname = Somebody\n")
    # The word alone is no worktree setting.
    _add_to_config(
        checkout,
        '[extensions]\n\tworktreeConfig = true\n[branch "worktree"]\n'
        "\tmerge = refs/heads/worktree\n# worktree = nothing\n",
    )
    assert _name(checkout) == "rulespec-us"
    assert memory() == 1


@pytest.mark.parametrize("location", [".gitconfig", ".config/git/config"])
def test_a_linked_user_configuration_is_not_kept(
    checkout, home, memory, tmp_path, location
):
    target = tmp_path / "shared-settings"
    target.write_text("# nothing yet\n")
    (home / location).parent.mkdir(parents=True, exist_ok=True)
    (home / location).symlink_to(target)
    assert _name(checkout) == "rulespec-us"
    assert memory() == 0
    target.write_text(REWRITE)
    assert _name(checkout) is None


def test_a_configuration_that_becomes_a_link_is_not_kept(checkout, memory, tmp_path):
    config = checkout / ".git" / "config"
    assert _name(checkout) == "rulespec-us"
    assert memory() == 1
    target = config.rename(tmp_path / "moved-config")
    config.symlink_to(target)
    assert _name(checkout) == "rulespec-us"
    assert memory() == 0


@pytest.mark.parametrize(
    "setting",
    [
        "[core]\n\tworktree = {}\n",
        "[core] worktree = {}\n",
        "[CORE]\r\n  WorkTree={}\r\n",
    ],
)
def test_a_checkout_with_core_worktree_is_not_kept(checkout, memory, tmp_path, setting):
    link = tmp_path / "link"
    link.symlink_to(checkout, target_is_directory=True)
    _add_to_config(checkout, setting.format(link))
    assert _name(checkout) == "rulespec-us"
    assert memory() == 0
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link.unlink()
    link.symlink_to(elsewhere, target_is_directory=True)
    assert _name(checkout) is None


def _supervisor_environment(monkeypatch) -> None:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


@pytest.mark.parametrize("supervisor", [False, True])
@pytest.mark.parametrize(
    "variables",
    [
        {"GIT_DIR": "{0}/.git"},
        {"GIT_COMMON_DIR": "{0}/.git"},
        {"GIT_WORK_TREE": "{0}"},
        {"GIT_CONFIG": "{0}/.git/config"},
        {"GIT_CONFIG_PARAMETERS": "'include.path=/nowhere'"},
        {
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": "{0}",
            "GIT_CONFIG_KEY_1": "Include.Path",
            "GIT_CONFIG_VALUE_1": "/nowhere",
        },
    ],
    ids=lambda variables: list(variables)[0],
)
def test_a_place_from_the_environment_is_not_kept(
    checkout, memory, monkeypatch, variables, supervisor
):
    if supervisor:
        _supervisor_environment(monkeypatch)
    for name, value in variables.items():
        monkeypatch.setenv(name, value.format(checkout))
    assert _name(checkout) == "rulespec-us"
    assert memory() == 0


def test_a_setting_from_the_environment_is_kept(checkout, monkeypatch):
    _supervisor_environment(monkeypatch)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "safe.directory")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(checkout))
    with repo_routing._checkout_identity_memo_scope():
        assert _name(checkout) == "rulespec-us"
        assert len(repo_routing._CHECKOUT_IDENTITY_MEMO.get()) == 1


def test_a_change_in_the_repository_that_git_dir_names_is_seen(
    checkout, memory, monkeypatch, tmp_path
):
    other = _repository(tmp_path / "other")
    _supervisor_environment(monkeypatch)
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    assert _name(checkout) == "rulespec-us"
    _add_to_config(other, REWRITE)
    assert _name(checkout) is None


def test_an_empty_xdg_config_home_means_the_usual_folder(
    checkout, home, memory, monkeypatch
):
    monkeypatch.setenv("XDG_CONFIG_HOME", "")
    assert _name(checkout) == "rulespec-us"
    assert memory() == 1
    (home / ".config" / "git").mkdir(parents=True)
    (home / ".config" / "git" / "config").write_text(REWRITE)
    assert _name(checkout) is None


@pytest.mark.parametrize(
    ("name", "text", "plain"),
    [
        ("config", "[core]\n\tbare = false\n", True),
        ("config", "\n" * 9 + "[core]\n\n \t worktree \t= /x\n", False),
        ("config", "[core]\n\tworktree\n", False),
        ("config", "[core]\n\tworktree\r\n", False),
        ("config", None, False),
        ("HEAD", "ref: refs/heads/main\n", True),
        ("HEAD", "ref: refs/heads/.invalid\n", False),
    ],
)
def test_the_files_are_read_before_an_answer_is_kept(checkout, name, text, plain):
    path = checkout / ".git" / name
    fingerprint = repo_routing._checkout_mutation_fingerprint(
        checkout, git_config_inputs=()
    )
    if text is None:
        path.unlink()
    else:
        path.write_text(text, newline="")
    assert repo_routing._has_only_plain_git_inputs(fingerprint) is plain


def test_a_setting_that_cannot_be_decoded_is_no_error(checkout, memory):
    _add_to_config(checkout, b"[user]\n\tname = caf\xe9\n")
    assert _name(checkout) == "rulespec-us"
    assert memory() == 0


def test_a_setting_that_becomes_undecodable_meanwhile_is_no_error(
    checkout, memory, monkeypatch
):
    original = repo_routing._git_origin_repo_name

    def then_change(root: str) -> str | None:
        name = original(root)
        _add_to_config(checkout, b"[user]\n\tname = caf\xe9\n")
        return name

    monkeypatch.setattr(repo_routing, "_git_origin_repo_name", then_change)
    assert inspect_canonical_rulespec_checkout(checkout).name == "rulespec-us"
    assert memory() == 0


@pytest.mark.parametrize("setting", ["none", "link", "core.worktree", "variable"])
def test_the_look_up_compares_its_inputs_before_and_after(
    checkout, home, monkeypatch, tmp_path, setting
):
    if setting == "link":
        (tmp_path / "shared-settings").write_text("# nothing yet\n")
        (home / ".gitconfig").symlink_to(tmp_path / "shared-settings")
    elif setting == "core.worktree":
        _add_to_config(checkout, f"[core]\n\tworktree = {checkout}\n")
    elif setting == "variable":
        monkeypatch.setenv("GIT_WORK_TREE", str(checkout))
    original = repo_routing._git_origin_repo_name
    changes: list[Path] = []

    def then_change(root: str) -> str | None:
        name = original(root)
        if not changes:
            changes.append(
                tmp_path / "shared-settings"
                if setting == "link"
                else checkout / ".git" / "config"
            )
            with changes[0].open("a") as handle:
                handle.write(REWRITE)
        return name

    monkeypatch.setattr(repo_routing, "_git_origin_repo_name", then_change)
    with repo_routing._rulespec_routing_cache_scope():
        assert inspect_canonical_rulespec_checkout(checkout) == (
            None,
            "git-origin-name-mismatch",
        )
