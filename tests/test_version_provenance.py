import base64
import functools
import hashlib
import importlib.util
import inspect
import os
import random
import re
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from axiom_encode import cli, version_provenance
from axiom_encode.ci_parity import encoder_version_at_pin
from axiom_encode.cli import _latest_axiom_encode_version_commit
from tests.environment_assertions import (
    Names,
    changed_names,
    environment_variable,
    hides_environment,
)

SCRIPT = Path(version_provenance.__file__)
ROOT = Path(__file__).parents[1]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=True, text=True
    ).stdout.strip()


def _write_version(repo: Path, version: str) -> None:
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "axiom-encode"\nversion = "{version}"\n'
    )
    (repo / "src/axiom_encode/__init__.py").write_text(f'__version__ = "{version}"\n')
    (repo / "uv.lock").write_text(
        f'[[package]]\nname = "axiom-encode"\nversion = "{version}"\n'
        'source = { editable = "." }\n'
    )


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "axiom-encode"
    (repo / "src/axiom_encode").mkdir(parents=True)
    (repo / "changelog.d").mkdir()
    (repo / "changelog.d/.gitkeep").write_text("")
    (repo / "CHANGELOG.md").write_text("## 0.2.10\n\n- Older entry.\n")
    (repo / "src/axiom_encode/cli.py").write_text("MARKER = 0\n")
    _write_version(repo, "0.2.10")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "commit.gpgsign", "false")
    _commit(repo, "init")
    return repo


def _change_encoder(repo: Path, marker: int) -> str:
    (repo / "src/axiom_encode/cli.py").write_text(f"MARKER = {marker}\n")
    return _commit(repo, f"encoder change {marker}")


def _run_script(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True
    )


def test_next_version_increases_the_last_component():
    assert version_provenance.next_version("0.2.2298") == "0.2.2299"
    assert version_provenance.next_version("1.9") == "1.10"
    with pytest.raises(ValueError):
        version_provenance.next_version("0.2.dev1")


def test_encoder_change_after_the_bump_is_unversioned(repo: Path):
    _change_encoder(repo, 1)

    assert version_provenance.unversioned_changes(repo) == ["src/axiom_encode/cli.py"]
    refused = _run_script("check", "--repo", str(repo))
    assert refused.returncode == 1
    assert "src/axiom_encode/cli.py" in refused.stderr


def test_non_encoder_change_needs_no_bump(repo: Path):
    (repo / "README.md").write_text("docs\n")
    _commit(repo, "docs")

    assert version_provenance.unversioned_changes(repo) == []
    assert _run_script("check", "--repo", str(repo)).returncode == 0


def test_bump_covers_the_change_and_writes_all_version_files(repo: Path):
    _change_encoder(repo, 1)
    _change_encoder(repo, 2)

    assert version_provenance.bump(repo) == "0.2.11"
    _commit(repo, "Bump encoder version to 0.2.11")

    assert version_provenance.versions_at(repo, "HEAD") == {
        "pyproject": "0.2.11",
        "package": "0.2.11",
        "lock": "0.2.11",
    }
    assert version_provenance.unversioned_changes(repo) == []
    assert (repo / "CHANGELOG.md").read_text() == (
        "## 0.2.11\n\n- encoder change 2\n- encoder change 1\n\n"
        "## 0.2.10\n\n- Older entry.\n"
    )


def test_bump_leaves_towncrier_fragments_alone(repo: Path):
    # changelog.d/ holds towncrier fragments that CI checks with
    # `towncrier build --draft` and that nothing compiles yet.
    fragment = repo / "changelog.d/1120.added.md"
    fragment.write_text("Add a runner.\n")
    _commit(repo, "fragment")
    _change_encoder(repo, 1)

    version_provenance.bump(repo)

    assert fragment.read_text() == "Add a runner.\n"
    assert _git(repo, "status", "--porcelain", "--", "changelog.d") == ""
    assert "Add a runner." not in (repo / "CHANGELOG.md").read_text()


def test_github_output_mode_reports_instead_of_failing(repo: Path, tmp_path: Path):
    output = tmp_path / "github_output"
    assert (
        _run_script(
            "check", "--repo", str(repo), "--github-output", str(output)
        ).returncode
        == 0
    )
    _change_encoder(repo, 1)
    assert (
        _run_script(
            "check", "--repo", str(repo), "--github-output", str(output)
        ).returncode
        == 0
    )

    assert output.read_text() == "needs_bump=false\nneeds_bump=true\n"


def test_inconsistent_version_files_are_refused(repo: Path):
    (repo / "uv.lock").write_text('[[package]]\nname = "axiom-encode"\nversion = "9"\n')
    _commit(repo, "drift")

    with pytest.raises(ValueError, match="inconsistent"):
        version_provenance.unversioned_changes(repo)
    assert _run_script("check", "--repo", str(repo)).returncode == 1


def test_latest_version_commit_matches_the_apply_guard(repo: Path):
    # A feature branch bumps and changes the encoder while main bumps lower;
    # the merge must resolve to the feature's bump, as the --apply guard does.
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-qb", "feature", base)
    _write_version(repo, "0.2.12")
    (repo / "src/axiom_encode/cli.py").write_text("MARKER = 'feature'\n")
    feature = _commit(repo, "feature bump")
    _git(repo, "checkout", "-q", "main")
    _write_version(repo, "0.2.11")
    main = _commit(repo, "main bump")
    tree = _git(repo, "rev-parse", f"{feature}^{{tree}}")
    merge = _git(repo, "commit-tree", tree, "-p", main, "-p", feature, "-m", "merge")
    _git(repo, "checkout", "-q", "--detach", merge)

    for ref in (merge, main, feature):
        _git(repo, "checkout", "-q", "--detach", ref)
        assert version_provenance.latest_version_commit(repo, "HEAD") == (
            _latest_axiom_encode_version_commit(repo)
        )
    assert version_provenance.latest_version_commit(repo, merge) == feature


def test_ci_parity_refuses_a_pin_newer_than_its_version(repo: Path):
    versioned = _git(repo, "rev-parse", "HEAD")
    unversioned = _change_encoder(repo, 1)

    assert encoder_version_at_pin(repo, versioned) == "0.2.10"
    with pytest.raises(ValueError, match="after its version bump"):
        encoder_version_at_pin(repo, unversioned)


def test_ambient_git_dir_does_not_hide_an_unversioned_pin(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    unversioned = _change_encoder(repo, 1)
    # In the copy the pin is grafted into a root commit, which reads as a bump.
    copy = tmp_path / "copy"
    shutil.copytree(repo, copy)
    _git(copy, "replace", "--graft", unversioned)
    monkeypatch.setenv("GIT_DIR", str(copy / ".git"))

    with pytest.raises(ValueError, match="after its version bump"):
        encoder_version_at_pin(repo, unversioned)


@pytest.mark.parametrize("rewrite", ["replace-graft", "replace-object", "grafts-file"])
def test_history_rewrites_in_the_same_repo_do_not_hide_an_unversioned_pin(
    repo: Path, rewrite: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bump = _git(repo, "rev-parse", "HEAD")
    unversioned = _change_encoder(repo, 1)
    if rewrite == "replace-graft":
        # The pin loses its parents, so it reads as its own initial bump.
        _git(repo, "replace", "--graft", unversioned)
    elif rewrite == "replace-object":
        # The pin's object is swapped for the versioned bump commit.
        _git(repo, "replace", unversioned, bump)
    else:
        (repo / ".git/info").mkdir(exist_ok=True)
        (repo / ".git/info/grafts").write_text(f"{unversioned}\n")

    with pytest.raises(ValueError, match="after its version bump"):
        encoder_version_at_pin(repo, unversioned)
    assert version_provenance.unversioned_changes(repo, unversioned)
    # The --apply guard and the provisioner see through the rewrite too.
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_replaced_versioned_pin_reports_its_stored_version(repo: Path):
    older_bump = _git(repo, "rev-parse", "HEAD")
    (repo / "src/axiom_encode/cli.py").write_text("MARKER = 1\n")
    _write_version(repo, "0.2.11")
    pin = _commit(repo, "encoder change under a bump")
    # The pin's object is swapped for a commit that carries another version.
    _git(repo, "replace", pin, older_bump)

    assert encoder_version_at_pin(repo, pin) == "0.2.11"


_PROVISIONER_SPEC = importlib.util.spec_from_file_location(
    "provision_verification_supervisor_for_provenance",
    Path(__file__).parents[1] / "scripts" / "provision_verification_supervisor.py",
)
provisioner = importlib.util.module_from_spec(_PROVISIONER_SPEC)
sys.modules[_PROVISIONER_SPEC.name] = provisioner
_PROVISIONER_SPEC.loader.exec_module(provisioner)


def _verdicts(repo: Path, monkeypatch: pytest.MonkeyPatch, home: Path) -> set[bool]:
    """Whether each copy of the rule refuses HEAD: version_provenance, cli and
    the provisioner. One rule gives one verdict."""
    monkeypatch.setattr(
        cli, "__version__", version_provenance.versions_at(repo, "HEAD")["pyproject"]
    )
    provenance = bool(version_provenance.unversioned_changes(repo))
    try:
        cli._require_axiom_encode_version_provenance(repo)
        cli_refuses = False
    except RuntimeError:
        cli_refuses = True
    try:
        provisioner._require_snapshot_version_bump(
            Path(shutil.which("git")),
            repo / ".git",
            home,
            _git(repo, "rev-parse", "HEAD"),
        )
        provisioner_refuses = False
    except SystemExit:
        provisioner_refuses = True
    return {provenance, cli_refuses, provisioner_refuses}


@pytest.mark.parametrize(
    "change",
    ["delete", "move-out", "non-ascii-name"],
)
def test_deleted_moved_and_quoted_encoder_paths_need_a_bump(
    repo: Path, change: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    (repo / "src/axiom_encode/validator.py").write_text("RULE = 1\n")
    _write_version(repo, "0.2.11")
    _commit(repo, "add validator under a bump")
    if change == "delete":
        (repo / "src/axiom_encode/validator.py").unlink()
    elif change == "move-out":
        (repo / "scripts").mkdir()
        _git(repo, "mv", "src/axiom_encode/validator.py", "scripts/validator.py")
    else:
        (repo / "src/axiom_encode/données.py").write_text("RULE = 2\n")
    _commit(repo, change)

    assert version_provenance.unversioned_changes(repo)
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_shallow_clone_is_refused(repo: Path, tmp_path: Path):
    _write_version(repo, "0.2.11")
    _commit(repo, "bump")
    _change_encoder(repo, 1)
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow))

    with pytest.raises(ValueError, match="shallow"):
        version_provenance.unversioned_changes(shallow)
    assert _run_script("check", "--repo", str(shallow)).returncode == 1


def test_changelog_uses_pull_request_titles_and_skips_bump_merges(repo: Path):
    def merge_pr(number: int, branch: str, title: str, change) -> None:
        base = _git(repo, "rev-parse", "HEAD")
        _git(repo, "checkout", "-qb", branch, base)
        change()
        _commit(repo, f"work on {branch}")
        _git(repo, "checkout", "-q", "main")
        _git(
            repo,
            "merge",
            "-q",
            "--no-ff",
            branch,
            "-m",
            f"Merge pull request #{number} from org/{branch}",
            "-m",
            title,
        )

    def bump_files() -> None:
        _write_version(repo, "0.2.11")

    merge_pr(101, "automation/encoder-version-0.2.11-abc", "Bump", bump_files)

    def encoder_files(marker: int):
        return lambda: (repo / "src/axiom_encode/cli.py").write_text(
            f"MARKER = {marker}\n"
        )

    merge_pr(102, "feature-a", "Type the SNAP checks", encoder_files(1))
    merge_pr(103, "feature-b", "Fix the corpus pin", encoder_files(2))

    version_provenance.bump(repo)

    assert (
        (repo / "CHANGELOG.md")
        .read_text()
        .startswith(
            "## 0.2.12\n\n- Fix the corpus pin (#103)\n- Type the SNAP checks (#102)\n\n"
        )
    )


def test_the_three_copies_of_the_rule_agree_on_random_histories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Linear histories and merged feature branches with random bumps, encoder
    # changes, deletions and non-encoder changes. Each copy of the rule must give
    # the same verdict at every head.
    for seed in range(6):
        rng = random.Random(seed)
        root = tmp_path / f"history-{seed}"
        root.mkdir()
        repo = root / "axiom-encode"
        (repo / "src/axiom_encode").mkdir(parents=True)
        (repo / "CHANGELOG.md").write_text("")
        (repo / "src/axiom_encode/cli.py").write_text("MARKER = 0\n")
        version = 10
        _write_version(repo, f"0.2.{version}")
        _git(repo.parent, "init", "-q", "-b", "main", str(repo))
        _git(repo, "config", "user.email", "test@example.com")
        _git(repo, "config", "user.name", "Test")
        _git(repo, "config", "commit.gpgsign", "false")
        _commit(repo, "init")
        files = ["src/axiom_encode/cli.py"]
        for step in range(8):
            action = rng.choice(["bump", "encoder", "delete", "docs", "merge"])
            if action == "bump":
                version += 1
                _write_version(repo, f"0.2.{version}")
            elif action == "encoder":
                name = f"src/axiom_encode/m{step}.py"
                (repo / name).write_text(f"STEP = {step}\n")
                files.append(name)
            elif action == "delete" and len(files) > 1:
                (repo / files.pop()).unlink()
            elif action == "merge":
                base = _git(repo, "rev-parse", "HEAD")
                _git(repo, "checkout", "-qb", f"feature-{step}", base)
                version += 1
                _write_version(repo, f"0.2.{version}")
                (repo / f"src/axiom_encode/f{step}.py").write_text("F = 1\n")
                _commit(repo, f"feature {step}")
                _git(repo, "checkout", "-q", "main")
                # Main moves on while the feature branch is open.
                if rng.random() < 0.5:
                    (repo / f"src/axiom_encode/main{step}.py").write_text("M = 1\n")
                else:
                    (repo / f"docs-main-{step}.md").write_text("docs\n")
                _commit(repo, f"main {step}")
                _git(repo, "merge", "-q", "--no-ff", f"feature-{step}", "-m", "merge")
            else:
                (repo / f"docs-{step}.md").write_text("docs\n")
            if _git(repo, "status", "--porcelain"):
                _commit(repo, f"{action} {step}")
            verdicts = _verdicts(repo, monkeypatch, root / "home")
            assert len(verdicts) == 1, (seed, step, action, verdicts)


# --- axiom-encode#2051 review round 5: the tests from the review -------------
def _encoder_and_dependency_change(repo: Path) -> str:
    (repo / "src/axiom_encode/cli.py").write_text("MARKER = 1\n")
    with (repo / "pyproject.toml").open("a") as pyproject:
        pyproject.write('dependencies = ["requests"]\n')
    return _commit(repo, "encoder and dependency change, no bump")


@pytest.mark.parametrize("rewrite", ["replace-graft", "grafts-file"])
def test_rewrite_of_an_unversioned_commit_that_edits_a_version_file(
    repo: Path, rewrite: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    unversioned = _encoder_and_dependency_change(repo)
    if rewrite == "replace-graft":
        _git(repo, "replace", "--graft", unversioned)
    else:
        (repo / ".git/info").mkdir(exist_ok=True)
        (repo / ".git/info/grafts").write_text(f"{unversioned}\n")
    assert version_provenance.unversioned_changes(repo, unversioned)
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_replace_graft_does_not_make_the_guard_take_a_commit_as_its_bump(
    repo: Path,
):
    # Rule 2 refuses this head in every copy anyway, so read the guard's bump
    # lookup directly: grafted to a root, the unversioned commit has no parent
    # and would read as a bump.
    bump = _git(repo, "rev-parse", "HEAD")
    unversioned = _encoder_and_dependency_change(repo)
    _git(repo, "replace", "--graft", unversioned)
    assert _git(repo, "rev-list", "--parents", "-n", "1", unversioned) == unversioned
    assert _latest_axiom_encode_version_commit(repo) == bump
    assert version_provenance.latest_version_commit(repo) == bump


def test_ambient_git_dir_does_not_change_the_apply_guard(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    unversioned = _encoder_and_dependency_change(repo)
    copy = tmp_path / "copy"
    shutil.copytree(repo, copy)
    _git(copy, "replace", "--graft", unversioned)
    monkeypatch.setenv("GIT_DIR", str(copy / ".git"))
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_the_apply_guard_refuses_a_shallow_clone(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _write_version(repo, "0.2.11")
    _commit(repo, "bump")
    _change_encoder(repo, 1)
    shallow = tmp_path / "shallow"
    _git(tmp_path, "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow))
    with pytest.raises(ValueError, match="shallow"):
        version_provenance.unversioned_changes(shallow)
    monkeypatch.setattr(cli, "__version__", "0.2.11")
    with pytest.raises(RuntimeError):
        cli._require_axiom_encode_version_provenance(shallow)


def test_a_lowered_version_never_reissues_a_used_number(repo: Path):
    base = _git(repo, "rev-parse", "HEAD")
    # A PR opened before the change, with its own hand bump to 0.2.11.
    _git(repo, "checkout", "-qb", "pr-x", base)
    (repo / "src/axiom_encode/x.py").write_text("X = 1\n")
    _write_version(repo, "0.2.11")
    _commit(repo, "PR X: encoder change and hand bump to 0.2.11")
    _git(repo, "checkout", "-q", "main")
    # The change lands at 0.2.11, an encoder PR lands with no bump, the bot bumps.
    (repo / "src/axiom_encode/v.py").write_text("V = 1\n")
    _write_version(repo, "0.2.11")
    _commit(repo, "hand bump to 0.2.11")
    (repo / "src/axiom_encode/d.py").write_text("D = 1\n")
    _commit(repo, "PR D lands with no bump")
    assert version_provenance.bump(repo) == "0.2.12"
    _commit(repo, "Bump encoder version to 0.2.12")
    # PR X merges main, keeps its own version lines, and lands.
    _git(repo, "checkout", "-q", "pr-x")
    _git(repo, "merge", "-q", "-X", "ours", "--no-edit", "main")
    _git(repo, "checkout", "-q", "main")
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "pr-x",
        "-m",
        "Merge pull request #9 from org/pr-x",
    )
    assert version_provenance.versions_at(repo, "HEAD")["pyproject"] == "0.2.11"
    assert version_provenance.bump(repo) not in {"0.2.11", "0.2.12"}


def test_two_encoder_trees_never_share_a_version(repo: Path):
    (repo / "src/axiom_encode/d.py").write_text("D = 1\n")
    unversioned = _commit(repo, "PR D lands with no bump")
    # A PR branched from the unversioned main bumps by hand and adds a dependency.
    _git(repo, "checkout", "-qb", "pr-x", unversioned)
    (repo / "src/axiom_encode/x.py").write_text("X = 1\n")
    _write_version(repo, "0.2.11")
    with (repo / "uv.lock").open("a") as lock:
        lock.write('\n[[package]]\nname = "requests"\nversion = "2.32.5"\n')
    _commit(repo, "PR X: encoder change, dependency and hand bump to 0.2.11")
    _git(repo, "checkout", "-q", "main")
    assert version_provenance.bump(repo) == "0.2.11"
    bot = _commit(repo, "Bump encoder version to 0.2.11")
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "pr-x",
        "-m",
        "Merge pull request #9 from org/pr-x",
    )
    landed = _git(repo, "rev-parse", "HEAD")
    assert version_provenance.versions_at(repo, landed)["pyproject"] == "0.2.11"
    assert _git(repo, "rev-parse", f"{bot}:src/axiom_encode") != _git(
        repo, "rev-parse", f"{landed}:src/axiom_encode"
    )
    assert version_provenance.unversioned_changes(repo, landed)


def test_a_version_file_edit_that_keeps_the_version_is_not_a_bump(repo: Path):
    _encoder_and_dependency_change(repo)
    assert version_provenance.unversioned_changes(repo) == [
        "pyproject.toml",
        "src/axiom_encode/cli.py",
    ]


def test_ambient_git_dir_cannot_move_head(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    versioned = _git(repo, "rev-parse", "HEAD")
    _change_encoder(repo, 1)
    copy = tmp_path / "copy"
    shutil.copytree(repo, copy)
    _git(copy, "checkout", "-q", "--detach", versioned)
    monkeypatch.setenv("GIT_DIR", str(copy / ".git"))
    assert version_provenance.unversioned_changes(repo) == ["src/axiom_encode/cli.py"]


# --- The pull-request check: only the bump App picks versions ----------------


def _bump_workflow_on(repo: Path) -> str:
    (repo / ".github/workflows").mkdir(parents=True, exist_ok=True)
    (repo / version_provenance.BUMP_WORKFLOW).write_text("name: bump\n")
    return _commit(repo, "add the bump workflow")


def _hand_bump(repo: Path, base: str, version: str) -> str:
    _git(repo, "checkout", "-qb", f"hand-{version}", base)
    (repo / "src/axiom_encode/x.py").write_text("X = 1\n")
    _write_version(repo, version)
    return _commit(repo, f"hand bump to {version}")


def _reason(repo: Path, base: str, ref: str, author: str, head_repo: str = "o/r"):
    return version_provenance.hand_picked_version(
        repo, base, ref, author=author, head_repository=head_repo, repository="o/r"
    )


def test_a_hand_bump_is_refused_once_the_bump_workflow_is_on_main(repo: Path):
    base = _bump_workflow_on(repo)
    head = _hand_bump(repo, base, "0.2.11")
    assert "assigned after merge" in _reason(repo, base, head, "someone")
    # A fork's pull request is never the App's, whatever its author name says.
    assert _reason(repo, base, head, version_provenance.BUMP_APP_LOGIN, "fork/r")
    assert _reason(repo, base, head, version_provenance.BUMP_APP_LOGIN) is None


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        ("src/axiom_encode/__init__.py", '"0.2.10"', '"0.2.11"'),
        ("uv.lock", 'version = "0.2.10"', 'version = "0.2.11"'),
        ("pyproject.toml", 'version = "0.2.10"', 'version = "0.2.11"'),
    ],
)
def test_a_hand_bump_of_any_one_version_file_is_refused(
    repo: Path, path: str, old: str, new: str
):
    base = _bump_workflow_on(repo)
    _git(repo, "checkout", "-qb", "one-file", base)
    target = repo / path
    target.write_text(target.read_text().replace(old, new, 1))
    head = _commit(repo, f"hand bump of {path} alone")
    assert "assigned after merge" in _reason(repo, base, head, "someone")


def test_the_apps_login_as_github_reports_it_is_the_app(repo: Path):
    # A pull request's user.login for a GitHub App is "<slug>[bot]"; gh prints
    # "app/<slug>" and GraphQL the bare slug, and neither is the event's login.
    base = _bump_workflow_on(repo)
    head = _hand_bump(repo, base, "0.2.11")
    assert _reason(repo, base, head, "axiom-encoder-version-bump[bot]") is None
    for other in ("app/axiom-encoder-version-bump", "axiom-encoder-version-bump"):
        assert _reason(repo, base, head, other)


def test_a_pull_request_that_keeps_the_version_passes(repo: Path):
    base = _bump_workflow_on(repo)
    _git(repo, "checkout", "-qb", "feature", base)
    (repo / "src/axiom_encode/x.py").write_text("X = 1\n")
    head = _commit(repo, "encoder change, no bump")
    assert _reason(repo, base, head, "someone") is None


def test_hand_bumps_still_pass_before_the_bump_workflow_lands(repo: Path):
    base = _git(repo, "rev-parse", "HEAD")
    head = _hand_bump(repo, base, "0.2.11")
    assert _reason(repo, base, head, "someone") is None


def test_the_pull_request_command_exits_1_on_a_hand_bump(repo: Path):
    base = _bump_workflow_on(repo)
    head = _hand_bump(repo, base, "0.2.11")
    common = ["--repo", str(repo), "--base", base, "--ref", head, "--repository", "o/r"]
    refused = _run_script(
        "pull-request", *common, "--author", "someone", "--head-repository", "o/r"
    )
    assert refused.returncode == 1
    assert "assigned after merge" in refused.stderr
    allowed = _run_script(
        "pull-request",
        *common,
        "--author",
        version_provenance.BUMP_APP_LOGIN,
        "--head-repository",
        "o/r",
    )
    assert allowed.returncode == 0, allowed.stderr


def test_ci_runs_the_pull_request_check_in_a_required_job():
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    lint = workflow["jobs"]["lint"]
    assert lint["steps"][0]["with"]["fetch-depth"] == 2
    step = next(
        s
        for s in lint["steps"]
        if s.get("name") == "Refuse a hand-picked encoder version"
    )
    assert step["if"] == "github.event_name == 'pull_request'"
    assert "version_provenance.py pull-request" in step["run"]
    assert "--base HEAD^1" in step["run"]
    assert step["env"]["PR_AUTHOR"] == "${{ github.event.pull_request.user.login }}"


def _lint_step_checkout(repo: Path) -> Path:
    """A pull_request checkout: HEAD merges a hand bump into a base whose main
    has the bump workflow, with the step's ``.venv/bin/python`` in place."""
    base = _bump_workflow_on(repo)
    branch = _hand_bump(repo, base, "0.2.11")
    _git(repo, "checkout", "-q", "--detach", base)
    _git(repo, "merge", "-q", "--no-ff", branch, "-m", f"Merge {branch} into {base}")
    (repo / "src/axiom_encode/version_provenance.py").write_text(SCRIPT.read_text())
    venv = repo / ".venv/bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(sys.executable)
    return repo


def _github_expression(value: str, context: dict) -> str:
    """The value of an env entry that is one ``${{ a.b.c }}`` property lookup."""
    match = re.fullmatch(r"\$\{\{\s*([A-Za-z_][\w.]*)\s*\}\}", value)
    assert match, f"not a plain property lookup: {value}"
    for part in match.group(1).split("."):
        context = context[part]
    return context


@pytest.mark.parametrize(
    ("author", "head_repository", "refused"),
    [
        ("someone", "o/r", True),
        ("axiom-encoder-version-bump[bot]", "o/r", False),
        # A fork's pull request whose author reads as the App's login.
        ("axiom-encoder-version-bump[bot]", "mallory/r", True),
    ],
)
def test_the_lint_step_refuses_a_hand_bump_as_github_runs_it(
    repo: Path, author: str, head_repository: str, refused: bool
):
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    step = next(
        s
        for s in workflow["jobs"]["lint"]["steps"]
        if s.get("name") == "Refuse a hand-picked encoder version"
    )
    lint = workflow["jobs"]["lint"]
    assert "shell" not in step and "defaults" not in lint
    assert "defaults" not in workflow
    # A failing step that may fail would let the required job pass.
    assert "continue-on-error" not in step and "continue-on-error" not in lint
    checkout = _lint_step_checkout(repo)
    context = {
        "github": {
            "repository": "o/r",
            "event": {
                "pull_request": {
                    "user": {"login": author},
                    "head": {"repo": {"full_name": head_repository}},
                    "base": {"repo": {"full_name": "o/r"}},
                }
            },
        }
    }
    env = {name: _github_expression(v, context) for name, v in step["env"].items()}
    # With no `shell`, GitHub runs a step on Linux as `bash -e {0}`.
    result = subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=checkout,
        env={"PATH": environment_variable("PATH"), "GITHUB_REPOSITORY": "o/r", **env},
        capture_output=True,
        text=True,
    )
    assert (result.returncode != 0) is refused, result.stderr
    if refused:
        assert "encoder version provenance" in result.stderr


def test_history_rewrites_are_off_in_every_copy_of_the_rule():
    # No test forges a commit-graph file, so pin the settings that turn the
    # commit graph, replace refs and grafts off.
    environment = version_provenance._git_environment()
    keys = {
        environment[f"GIT_CONFIG_KEY_{i}"]: environment[f"GIT_CONFIG_VALUE_{i}"]
        for i in range(int(environment["GIT_CONFIG_COUNT"]))
    }
    assert keys["core.commitGraph"] == "false"
    assert environment["GIT_NO_REPLACE_OBJECTS"] == "1"
    assert environment["GIT_GRAFT_FILE"] == os.devnull
    flags = provisioner._HARDENED_GIT_FLAGS
    assert "core.commitGraph=false" in flags
    assert (
        provisioner._hardened_git_environment(Path("/nonexistent"))["GIT_GRAFT_FILE"]
        == os.devnull
    )


# --- All three copies apply the two first-parent rules ------------------------


def _land_lowered_version(repo: Path) -> None:
    """Main bumps to 0.2.12; a merge then keeps a branch's hand bump to 0.2.11."""
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-qb", "pr-x", base)
    (repo / "src/axiom_encode/x.py").write_text("X = 1\n")
    _write_version(repo, "0.2.11")
    _commit(repo, "PR X: encoder change and hand bump to 0.2.11")
    _git(repo, "checkout", "-q", "main")
    _write_version(repo, "0.2.12")
    _commit(repo, "main bumps to 0.2.12")
    _git(repo, "merge", "-q", "-X", "theirs", "--no-ff", "pr-x", "-m", "merge pr-x")


def test_a_head_below_a_version_main_declared_needs_a_bump_in_every_copy(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _land_lowered_version(repo)
    head = _git(repo, "rev-parse", "HEAD")
    assert version_provenance.versions_at(repo, head)["pyproject"] == "0.2.11"
    # Only rule 1 decides here: the merge is where main reached 0.2.11 and
    # no encoder file changed after the branch's own bump.
    bump = version_provenance.latest_version_commit(repo, head)
    assert version_provenance._changed_since(repo, bump, head) == []
    history = version_provenance.first_parent_versions(repo, head)
    assert version_provenance._first_parent_arrival(history, "0.2.11") == head
    assert version_provenance.unversioned_changes(repo) == sorted(
        version_provenance.VERSION_FILES
    )
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}
    assert version_provenance.bump(repo) == "0.2.13"


def test_two_encoder_trees_on_one_version_need_a_bump_in_every_copy(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    (repo / "src/axiom_encode/d.py").write_text("D = 1\n")
    unversioned = _commit(repo, "PR D lands with no bump")
    _git(repo, "checkout", "-qb", "pr-x", unversioned)
    (repo / "src/axiom_encode/x.py").write_text("X = 1\n")
    _write_version(repo, "0.2.11")
    with (repo / "uv.lock").open("a") as lock:
        lock.write('\n[[package]]\nname = "requests"\nversion = "2.32.5"\n')
    _commit(repo, "PR X: encoder change, dependency and hand bump to 0.2.11")
    _git(repo, "checkout", "-q", "main")
    version_provenance.bump(repo)
    _commit(repo, "Bump encoder version to 0.2.11")
    _git(repo, "merge", "-q", "--no-ff", "pr-x", "-m", "merge pr-x")

    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


# --- A bump that lands behind another pull request ------------------------------


def _write_file(path: str, text: str):
    def write(repo: Path) -> None:
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)

    return write


def _nothing(_repo: Path) -> None:
    return None


def _publish(repo: Path, commit: str = "HEAD", branch: str = "main") -> str:
    """``commit`` becomes main on GitHub, which is a local repository here."""
    github = repo.parent / "github.git"
    _git(repo, "init", "-q", "--bare", str(github))
    _git(repo, "push", "-q", "-f", str(github), f"{commit}:refs/heads/{branch}")
    return _git(repo, "rev-parse", commit)


@pytest.fixture(autouse=True)
def github(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """No test here reads the real GitHub."""
    path = tmp_path / "github.git"
    monkeypatch.setattr(version_provenance, "PUBLISHED_REPOSITORY", str(path))
    monkeypatch.setattr(provisioner, "_PUBLISHED_REPOSITORY", str(path))
    return path


APP, GITHUB = (
    identity.decode().split(" ", 1)[1]
    for identity in version_provenance._BUMP_MERGE_IDENTITIES
)
PERSON = "T <t@example.com>"


@functools.cache
def _signing_key(name: str) -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


@pytest.fixture(autouse=True)
def github_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both copies pin a test key in GitHub's place, so tests can sign."""
    modulus = _signing_key("github").public_key().public_numbers().n
    for copy in (version_provenance, provisioner):
        monkeypatch.setattr(copy, "_GITHUB_KEY_MODULUS", modulus)


def _signature(payload: bytes, key: str, **crafted) -> str:
    """A gpgsig header over the raw commit ``payload``, in GitHub's form.
    ``crafted`` changes one part of it."""
    form = crafted.get("form", b"\x04\x00\x01\x08")
    hashed = form + b"\x00\x06\x05\x02\x00\x00\x00\x01"
    signed = payload + hashed + b"\x04\xff" + len(hashed).to_bytes(4, "big")
    private = _signing_key(key)
    if "encoded" in crafted:  # the raw RSA operation on any padded block
        numbers = private.private_numbers()
        block = crafted["encoded"](hashlib.sha256(signed).digest())
        number = pow(int.from_bytes(block, "big"), numbers.d, numbers.public_numbers.n)
        value = number.to_bytes(256, "big")
    else:
        value = private.sign(
            signed,
            crafted.get("padding", padding.PKCS1v15()),
            crafted.get("algorithm", hashes.SHA256()),
        )
    value = crafted.get("value", value)
    bits = int.from_bytes(value, "big").bit_length()
    body = hashed + b"\x00\x00" + b"\x00\x00" + bits.to_bytes(2, "big") + value
    body = body[: crafted.get("length", len(body))]
    length = max(len(body) - 192, 0)
    packet = bytes([0xC2, 192 + (length >> 8), length & 0xFF]) + body
    armor = textwrap.wrap(base64.b64encode(packet).decode(), 64)
    lines = ["-----BEGIN PGP SIGNATURE-----", "", *armor]
    lines += ["=AAAA", "-----END PGP SIGNATURE-----", ""]
    return "gpgsig " + "\n ".join(lines)


def _land(
    repo: Path,
    *parents: str,
    author: str = APP,
    committer: str = GITHUB,
    key: str | None = "github",
    header: str | None = None,
) -> str:
    """Remake HEAD's merge as GitHub lands a bump pull request: with the App as
    author, and signed. ``header`` replaces the signature."""
    date = _git(repo, "show", "-s", "--format=%ct", "HEAD") + " +0000"
    parents = parents or tuple(_git(repo, "show", "-s", "--format=%P", "HEAD").split())
    lines = [
        f"tree {_git(repo, 'rev-parse', 'HEAD^{tree}')}",
        *(f"parent {parent}" for parent in parents),
        f"author {author} {date}",
        f"committer {committer} {date}",
    ]
    message = "\n\nmerge\n"
    if header is None and key is not None:
        header = _signature(("\n".join(lines) + message).encode(), key)
    if header is not None:
        lines.append(header)
    commit = subprocess.run(
        ["git", "-C", str(repo), "hash-object"]
        # Also a commit that git itself would not write.
        + ["--literally", "-t", "commit", "-w", "--stdin"],
        input=("\n".join(lines) + message).encode(),
        check=True,
        capture_output=True,
    ).stdout.decode()
    _git(repo, "reset", "-q", "--hard", commit.strip())
    return _publish(repo)


def _late_bump(
    repo: Path,
    *,
    between=_write_file("src/axiom_encode/ahead.py", "AHEAD = 1\n"),
    in_bump=_nothing,
    second_commit=None,
    in_merge=_nothing,
) -> tuple[str, str]:
    """The bump workflow bumps main; ``between`` lands first; the bump merges.

    Returns the bump commit and its merge on main.
    """
    _change_encoder(repo, 1)
    _git(repo, "checkout", "-qb", "bump")
    version_provenance.bump(repo)
    in_bump(repo)
    _commit(repo, "Bump encoder version to 0.2.11")
    if second_commit is not None:
        second_commit(repo)
        _commit(repo, "one more commit")
    bump = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "checkout", "-qb", "ahead")
    between(repo)
    _commit(repo, "a pull request ahead of the bump")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "ahead", "-m", "merge ahead")
    _git(repo, "merge", "-q", "--no-ff", "bump", "-m", "merge bump")
    in_merge(repo)
    if _git(repo, "status", "--porcelain"):
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "--amend", "--no-edit")
    return bump, _land(repo)


def test_a_bump_that_lands_behind_a_pull_request_covers_it_in_every_copy(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bump, merge = _late_bump(repo)
    # The pull request is newer than the bump's own commit, and part of the
    # state that main's first commit at this version holds.
    assert version_provenance._changed_since(repo, bump, merge) == [
        "src/axiom_encode/ahead.py"
    ]
    assert version_provenance.latest_version_commit(repo) == bump
    assert version_provenance.counted_from(repo, "HEAD", bump, "0.2.11") == merge
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {False}
    # The next bump lists the pull request, which this one does not name.
    (repo / "docs.md").write_text("docs\n")
    _commit(repo, "docs")
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {False}


@pytest.mark.parametrize(
    "path", ["src/axiom_encode/ahead.py", "src/axiom_encode/later.py", "uv.lock"]
)
def test_an_encoder_change_after_the_bumps_merge_needs_a_new_bump(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str
):
    _late_bump(repo)
    with (repo / path).open("a") as changed:
        changed.write("# later\n")
    _commit(repo, "an encoder change after the merge")
    assert version_provenance.unversioned_changes(repo) == [path]
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def _executable(repo: Path) -> None:
    (repo / "uv.lock").chmod(0o755)


_POSING_BUMPS = {
    "the merge adds an encoder change": {
        "in_merge": _write_file("src/axiom_encode/evil.py", "EVIL = 1\n")
    },
    "the merge adds a script": {"in_merge": _write_file("scripts/evil.py", "x\n")},
    "the merge changes the changelog": {
        "in_merge": _write_file("CHANGELOG.md", "other text\n")
    },
    "the bump commit adds an encoder change": {
        "in_bump": _write_file("src/axiom_encode/evil.py", "EVIL = 1\n")
    },
    "the bump commit adds a document": {"in_bump": _write_file("docs.md", "docs\n")},
    "the bump commit leaves the changelog": {
        "in_bump": lambda repo: _git(repo, "checkout", "HEAD", "--", "CHANGELOG.md")
    },
    "the bump commit adds a dependency": {
        "in_bump": lambda repo: (repo / "uv.lock").write_text(
            (repo / "uv.lock").read_text()
            + '\n[[package]]\nname = "requests"\nversion = "2.32.5"\n'
        )
    },
    "the bump commit makes a file executable": {"in_bump": _executable},
    "the bump commit adds a project dependency": {
        "in_bump": lambda repo: (repo / "pyproject.toml").write_text(
            (repo / "pyproject.toml").read_text() + 'dependencies = ["requests"]\n'
        )
    },
    "the bump commit adds code beside the version": {
        "in_bump": lambda repo: (repo / "src/axiom_encode/__init__.py").write_text(
            (repo / "src/axiom_encode/__init__.py").read_text() + "EVIL = 1\n"
        )
    },
    "the branch has a second commit": {
        "second_commit": _write_file("docs.md", "docs\n")
    },
}


@pytest.mark.parametrize("case", _POSING_BUMPS)
def test_a_merge_that_is_not_exactly_a_bump_counts_from_its_commit(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
):
    _bump, merge = _late_bump(repo, **_POSING_BUMPS[case])
    commit = version_provenance.latest_version_commit(repo)
    assert version_provenance.counted_from(repo, merge, commit, "0.2.11") == commit
    assert "src/axiom_encode/ahead.py" in version_provenance.unversioned_changes(repo)
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


@pytest.mark.parametrize("work", ["by-merge", "plain"])
@pytest.mark.parametrize("main", ["current", "behind", "unreadable"])
def test_a_private_branch_gets_no_version_from_the_bump_it_merges(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, work: str, main: str
):
    """The merge has the exact shape of a landing, but a person made it, so the
    private work under it stays unversioned, whatever the checkout's origin/main
    names."""
    bump, landed = _late_bump(repo)
    if main == "behind":
        _publish(repo, f"{landed}^1")
    elif main == "unreadable":
        shutil.rmtree(repo.parent / "github.git")
    _git(repo, "checkout", "-qb", "private", f"{bump}^")
    if work == "by-merge":
        _git(repo, "checkout", "-qb", "topic")
    (repo / "src/axiom_encode/private.py").write_text("PRIVATE = 1\n")
    _commit(repo, "private encoder work")
    if work == "by-merge":
        _git(repo, "checkout", "-q", "private")
        _git(repo, "merge", "-q", "--no-ff", "topic", "-m", "merge topic")
    _git(repo, "merge", "-q", "--no-ff", bump, "-m", "merge the bump")
    merge = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/origin/main", merge)
    assert version_provenance._bump_landing_refusal(repo, merge) is None
    assert version_provenance.counted_from(repo, merge, bump, "0.2.11") == bump
    assert version_provenance.unversioned_changes(repo) == [
        "src/axiom_encode/private.py"
    ]
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}
    # The landing itself has its version only when GitHub's main holds it.
    _git(repo, "checkout", "-q", landed)
    _git(repo, "update-ref", "refs/remotes/origin/main", landed)
    refused = main != "current"
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {refused}


def _ignores_letter_case(directory: Path) -> bool:
    (directory / "case").touch()
    return (directory / "CASE").exists()


@pytest.mark.parametrize("candidate_ref", ["fetched", "moved"])
def test_a_queue_candidate_that_never_landed_gets_no_version(
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    github: Path,
    candidate_ref: str,
):
    """GitHub signs the candidate too, so only its main tells it from a landing.
    Where file names ignore letter case, fetching a branch named ``Main`` writes
    the candidate over the checkout's origin/main."""
    bump, candidate = _late_bump(repo)
    base = _git(repo, "rev-parse", f"{bump}^")
    _publish(repo, base)
    _git(repo, "remote", "add", "origin", str(github))
    _git(repo, "fetch", "-q", "origin")
    if candidate_ref == "moved" or not _ignores_letter_case(tmp_path):
        _git(repo, "update-ref", "refs/remotes/origin/main", candidate)
    else:
        # A server that keeps both names, as GitHub does: packed, not as files.
        _publish(repo, candidate, "candidate")
        (github / "packed-refs").write_text(
            f"# pack-refs with: peeled fully-peeled sorted \n"
            f"{candidate} refs/heads/Main\n{base} refs/heads/main\n"
        )
        shutil.rmtree(github / "refs/heads")
        (github / "refs/heads").mkdir()
        _git(repo, "fetch", "-q", "origin")
    assert _git(repo, "rev-parse", "refs/remotes/origin/main") == candidate
    assert version_provenance._is_the_apps_landing(repo, candidate)
    assert version_provenance._bump_landing_refusal(repo, candidate) is None
    assert not version_provenance._is_published(candidate)
    assert version_provenance._is_published(base)
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_the_checkouts_settings_do_not_redirect_the_read_of_main(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, github: Path
):
    """A checkout whose settings send GitHub's address to a fork."""
    _bump, candidate = _late_bump(repo)
    _publish(repo, f"{candidate}^1")
    fork = tmp_path / "fork.git"
    _git(repo, "init", "-q", "--bare", str(fork))
    _git(repo, "push", "-q", str(fork), f"{candidate}:refs/heads/main")
    _git(repo, "config", f"url.{fork}.insteadOf", str(github))
    seen = _git(repo, "ls-remote", str(github), "refs/heads/main").split()[0]
    assert seen == candidate
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_read_of_main_that_stalls_is_a_failed_read(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _late_bump(repo)
    merge = _git(repo, "rev-parse", "HEAD")
    wrapper = tmp_path / "stalling-git"
    wrapper.write_text(
        "#!/bin/bash\n"
        'case " $* " in *" fetch "*) exec sleep 60;; esac\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    wrapper.chmod(0o755)
    monkeypatch.setattr(version_provenance, "PUBLISHED_READ_SECONDS", 0.2)
    monkeypatch.setattr(provisioner, "_PUBLISHED_READ_SECONDS", 0.2)
    monkeypatch.setattr(version_provenance, "_git_binary", lambda: str(wrapper))
    assert not version_provenance._is_published(merge)
    assert not provisioner._is_published(wrapper, tmp_path / "home", merge)


def test_both_copies_read_main_in_the_same_way():
    assert provisioner._FETCH_PUBLISHED_MAIN == version_provenance._FETCH_PUBLISHED_MAIN
    seconds = provisioner._PUBLISHED_READ_SECONDS
    assert seconds == version_provenance.PUBLISHED_READ_SECONDS
    source = Path(provisioner.__file__).read_text(), SCRIPT.read_text()
    address = 'PUBLISHED_REPOSITORY = "https://github.com/TheAxiomFoundation/'
    assert all(text.count(address + 'axiom-encode"\n') == 1 for text in source)


def test_an_ordinary_bump_needs_no_read_of_github(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Nothing landed ahead of it, so both starts give the same verdict."""
    _late_bump(repo, between=_write_file("docs.md", "docs\n"))
    monkeypatch.setattr(version_provenance, "_is_published", None)
    monkeypatch.setattr(provisioner, "_is_published", None)
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {False}


@pytest.mark.parametrize(
    "forged",
    [
        {"key": None},
        {"key": "a local key"},
        {"author": PERSON},
        {"author": GITHUB},
        {"author": APP.replace("353372766", "1")},
        # A signed commit with two author lines: one is checked, one is shown.
        {"author": f"{APP} 1 +0000\nauthor {PERSON}"},
        {"author": f"{PERSON} 1 +0000\nauthor {APP}"},
        {"committer": PERSON},
    ],
    ids=[
        "unsigned",
        "another-key",
        "person",
        "github",
        "another-id",
        "app-then-person",
        "person-then-app",
        "person-commits",
    ],
)
def test_a_merge_with_forged_fields_is_no_landing(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, forged: dict[str, str]
):
    """Name and e-mail of author and committer are text that anyone can set.
    Also on origin/main and in the exact shape, only GitHub's signature on the
    App's merge counts."""
    bump, _merge = _late_bump(repo)
    merge = _land(repo, **forged)
    assert version_provenance._is_published(merge)
    assert version_provenance._bump_landing_refusal(repo, merge) is None
    assert version_provenance.counted_from(repo, merge, bump, "0.2.11") == bump
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_private_merge_with_the_four_fields_in_its_environment_is_no_landing(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bump, landed = _late_bump(repo)
    _git(repo, "checkout", "-qb", "private", f"{bump}^")
    (repo / "src/axiom_encode/private.py").write_text("PRIVATE = 1\n")
    _commit(repo, "private encoder work")
    for role, identity in (("AUTHOR", APP), ("COMMITTER", GITHUB)):
        name, _, email = identity.partition(" <")
        monkeypatch.setenv(f"GIT_{role}_NAME", name)
        monkeypatch.setenv(f"GIT_{role}_EMAIL", email.removesuffix(">"))
    _git(repo, "merge", "-q", "--no-ff", bump, "-m", "merge the bump")
    merge = _publish(repo)
    fields = _git(repo, "show", "-s", "--format=%an <%ae>%n%cn <%ce>", merge)
    assert fields.splitlines() == [APP, GITHUB]
    assert version_provenance.counted_from(repo, merge, bump, "0.2.11") == bump
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_signature_does_not_move_to_another_merge(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A private merge takes the signature of the real landing."""
    bump, landed = _late_bump(repo)
    raw = version_provenance._object_bytes(repo, "commit", landed).decode()
    header = "gpgsig " + raw.split("\n\n")[0].split("\ngpgsig ")[1]
    (repo / "src/axiom_encode/private.py").write_text("PRIVATE = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--amend", "--no-edit")
    _land(repo, header=header)
    assert version_provenance.counted_from(repo, "HEAD", bump, "0.2.11") == bump
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


# The merge of #2934 on main, byte for byte, with GitHub's real signature.
REAL_LANDING = base64.b64decode(
    """
dHJlZSAzNjRkODJmZWFmNDQwNzlhMzZjZTRkNzc3NmQ3ZWNjZWVlNmE4NTlhCnBhcmVudCAwY2U2
YTE4ZDc2MzUxYTYyMGIxMDRiOTIyZWMzNzA1MzQxMjAwMmVlCnBhcmVudCA3M2UwZDZlMGFmZGU4
M2MzMzhiMWYyMGFlNWJhMTlhZTc1OTVjZGJkCmF1dGhvciBheGlvbS1lbmNvZGVyLXZlcnNpb24t
YnVtcFtib3RdIDwzNTMzNzI3NjYrYXhpb20tZW5jb2Rlci12ZXJzaW9uLWJ1bXBbYm90XUB1c2Vy
cy5ub3JlcGx5LmdpdGh1Yi5jb20+IDE3OTgwOTAxNzYgKzAwMDAKY29tbWl0dGVyIEdpdEh1YiA8
bm9yZXBseUBnaXRodWIuY29tPiAxNzk4MDkwMTc2ICswMDAwCmdwZ3NpZyAtLS0tLUJFR0lOIFBH
UCBTSUdOQVRVUkUtLS0tLQogCiB3c0ZjQkFBQkNBQVFCUUpyTEszQUNSQzFhUTd1dTVVaGxBQUFx
cVlRQURxSDN6eXlIODVDbHdsdWNmdFc3Mk5MCiBJV3NwQ0VxT1dGVkdpMGd6YVl4OXN2WHZTWDcv
VjNYVjU1RDBTTVZFQzRJeW1veDU3NFJmS2lUdnMrcFEwdEdSCiB2OUNmUUZyblBrazZQTmVTWkpL
d3VaYmJsbHhSd2hobERoUjh1UU5ubUdNeWNSWXROaWtaTVBTM2dVci9LRUpPCiB6Ym4rZXpaaVF6
czQzaWpKdGZqcFJacFprS1BSTG8zQUFPSjlteno2dWF1ZkhXRjdLa2FCSzAxRG9VN2J0cGo2CiBH
ZFNBVlVtN2l4WUptSnVDN1BVN21heXArR1lTSlFyOXlrUE42dlFTMHFodSt1SkZ5YTRZL1BDRlg1
Qk8rT1FlCiBnWFVmNWtIWnd3czkwZitLbEJabFVTR2dUamlLTHE0TVY0OXBGY3k0MSsrczNaZGVQ
VFFQSXEwVk5MTjZsNk81CiAzSVZwNERoUHlNYWJnemw0cW85eDhLZlgyWnpwd1hYWFkzMlhsclQ5
SEgybWJTdnI0REREZU9LTVFIalpBRmxMCiBwNTJFVjJPMDNMWkVPcDQxV2ZwMFp5ZWY2cjZBQUxw
Y0RrZTUzM0wvS1JVdjkzaHZJeENwb0haTnVzMVdLWDBYCiBTTGhEVU9kK2V0OG5aTzhjWUFSejJW
NkZybG9KKzdMQXBNK0I0cEoxSkU0UGRzb2hoeHF1TTdqKzZQbDJGNWVNCiBwcFNxTnNZS21lTmZp
UFVZcDJ2RTRDYjE0MWFwWDlvSjIwZ0F4Rk9ackZaQnZuRVVJMDc1UHZrbzNNSGlVLzcvCiBWYlB1
U2dUc0VjVitkbmJ4bEVpVVllRFFrcG1ncEtUa2E2VUdSTnhIM2wwWFUrREwra2ZERXBEVEZDeTFT
aS9mCiBkeWRRQlZsLzNRVnhKbjJlYkU2WAogPU1PQWUKIC0tLS0tRU5EIFBHUCBTSUdOQVRVUkUt
LS0tLQogCgpNZXJnZSBwdWxsIHJlcXVlc3QgIzI5MzQgZnJvbSBUaGVBeGlvbUZvdW5kYXRpb24v
YXV0b21hdGlvbi9lbmNvZGVyLXZlcnNpb24tMC4yLjI1MjItMmFjYzZjNTNhZjY0CgpCdW1wIGVu
Y29kZXIgdmVyc2lvbiB0byAwLjIuMjUyMgo=
    """
)
REAL_MODULUS = version_provenance._GITHUB_KEY_MODULUS


@pytest.mark.parametrize("copy", [version_provenance, provisioner])
def test_githubs_real_signature_verifies_and_no_changed_commit_does(
    monkeypatch: pytest.MonkeyPatch, copy
):
    monkeypatch.setattr(copy, "_GITHUB_KEY_MODULUS", REAL_MODULUS)
    signed = copy._signed_by_github
    assert signed(REAL_LANDING)
    # Every changed byte refuses, but for the parts of the armor and the packet
    # that no signature covers: its headers, checksum and the unhashed data.
    header, _, message = REAL_LANDING.partition(b"\n\n")
    start = header.index(b"gpgsig")
    for index in [*range(start), *range(len(header) + 2, len(REAL_LANDING))]:
        changed = bytearray(REAL_LANDING)
        changed[index] ^= 1
        assert not signed(bytes(changed)), index
    lines = header[start:].split(b"\n")
    for bad in (
        REAL_LANDING.replace(header[start:], b"gpgsig x"),
        REAL_LANDING.replace(header[start:], header[start:] + b"\n" + header[start:]),
        REAL_LANDING.replace(b"gpgsig ", b"gpgsig-sha256 ", 1),
        REAL_LANDING.replace(lines[4], lines[5]),
        REAL_LANDING.replace(lines[5] + b"\n", b""),
        REAL_LANDING.replace(b"\n" + header[start:], b""),
        header[:start] + b"\n\n" + header[start:] + message,
        b"",
        b"\n\n",
        bytes(range(256)),
    ):
        assert bad != REAL_LANDING and not signed(bad)
    monkeypatch.setattr(copy, "_GITHUB_KEY_MODULUS", REAL_MODULUS + 2)
    assert not signed(REAL_LANDING)


def test_a_landing_that_main_holds_only_on_a_second_parent_does_not_count(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """main never had that state as its head, so no version names it."""
    bump, inner = _late_bump(repo)
    _git(repo, "checkout", "-q", "main")
    _git(repo, "reset", "-q", "--hard", f"{inner}^1")
    _git(repo, "merge", "-q", "--no-ff", inner, "-m", "a pull request with it")
    _publish(repo)
    _git(repo, "checkout", "-q", inner)
    assert version_provenance.counted_from(repo, inner, bump, "0.2.11") == bump
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


_DIGEST_INFO = version_provenance._SHA256_DIGEST_INFO


def _padded(start: bytes, fill: int, end: bytes = b""):
    """PKCS#1 v1.5 with ``fill`` bytes of padding (202 is right for this key)."""
    return lambda digest: start + b"\xff" * fill + b"\x00" + _DIGEST_INFO + digest + end


_CRAFTED_SIGNATURES = {
    "sha512 signed and declared": {
        "form": b"\x04\x00\x01\x0a",
        "algorithm": hashes.SHA512(),
    },
    "sha512 signed, sha256 declared": {"algorithm": hashes.SHA512()},
    "sha1 declared": {"form": b"\x04\x00\x01\x02"},
    "version 3": {"form": b"\x03\x00\x01\x08"},
    "a text document": {"form": b"\x04\x01\x01\x08"},
    "another key algorithm": {"form": b"\x04\x00\x11\x08"},
    "pss padding": {
        "padding": padding.PSS(padding.MGF1(hashes.SHA256()), salt_length=32)
    },
    "short padding, bytes after the digest": {
        "encoded": _padded(b"\x00\x01", 100, b"\x00" * 102)
    },
    "one padding byte less": {"encoded": _padded(b"\x00\x00\x01", 201)},
    "padding type 2": {"encoded": _padded(b"\x00\x02", 202)},
    "another byte inside the padding": {
        "encoded": lambda digest: _padded(b"\x00\x01" + b"\xff" * 99 + b"\xfe", 102)(
            digest
        )
    },
    "no digest info": {
        "encoded": lambda digest: b"\x00\x01" + b"\xff" * 221 + b"\x00" + digest
    },
    "zero": {"value": b"\x00" * 256},
    "one": {"value": b"\x00" * 255 + b"\x01"},
    "larger than the modulus": {"value": b"\xff" * 256},
}


@pytest.mark.parametrize("copy", [version_provenance, provisioner])
def test_only_the_exact_signature_form_verifies(copy):
    payload = b"tree 1\nauthor a <a> 1 +0000\ncommitter c <c> 1 +0000"
    message = b"\n\nmessage\n"

    def verifies(**crafted) -> bool:
        header = _signature(payload + message, "github", **crafted).encode()
        return copy._signed_by_github(payload + b"\n" + header + message)

    assert verifies()
    # The helper's raw RSA block is the library's when the padding is right.
    assert verifies(encoded=_padded(b"\x00\x01", 202))
    for name, crafted in _CRAFTED_SIGNATURES.items():
        assert not verifies(**crafted), name
    for length in range(274):  # a body cut at every length
        assert not verifies(length=length), length
    whole = _signature(payload + message, "github").encode()
    for length in range(len(whole) - 40):  # the header text cut at every length
        cut = payload + b"\n" + whole[:length] + message
        assert not copy._signed_by_github(cut), length
    assert not copy._signed_by_github(payload + b"\n" + whole + b"\n\nother\n")


def test_the_pinned_modulus_is_the_key_of_the_published_fingerprint():
    """OpenPGP version 4: SHA-1 over the public key packet. The fingerprint is
    the one that a person compares with https://github.com/web-flow.gpg."""
    created = 1_705_428_342  # 2024-01-16, from the published key
    packet = b"\x04" + created.to_bytes(4, "big") + b"\x01"
    for number in (REAL_MODULUS, 65537):
        size = (number.bit_length() + 7) // 8
        packet += number.bit_length().to_bytes(2, "big") + number.to_bytes(size, "big")
    fingerprint = hashlib.sha1(b"\x99" + len(packet).to_bytes(2, "big") + packet)
    assert fingerprint.hexdigest().upper() == "968479A1AFF927E37D1A566BB5690EEEBB952194"


def test_the_library_agrees_on_githubs_real_signature():
    """The same key and bytes through ``cryptography``, which the scripts that
    run before any install cannot import."""
    header, _, message = REAL_LANDING.partition(b"\n\n")
    start = header.index(b"\ngpgsig ")
    armor = header[start:].split(b"\n \n")[1].split(b"\n =")[0]
    body = base64.b64decode(armor.replace(b"\n", b"").replace(b" ", b""))[3:]
    end = 6 + int.from_bytes(body[4:6], "big")
    value = body[end + 2 + int.from_bytes(body[end : end + 2], "big") + 4 :]
    trailer = body[:end] + b"\x04\xff" + end.to_bytes(4, "big")
    key = rsa.RSAPublicNumbers(65537, REAL_MODULUS).public_key()
    signed = header[:start] + b"\n\n" + message + trailer
    key.verify(value, signed, padding.PKCS1v15(), hashes.SHA256())


def test_both_copies_know_the_same_landing_identities():
    for name in (
        "_BUMP_MERGE_IDENTITIES",
        "_SHA256_DIGEST_INFO",
        "_GITHUB_KEY_MODULUS",
    ):
        assert getattr(version_provenance, name) == getattr(provisioner, name)
    assert REAL_MODULUS.bit_length() == 4096
    source = inspect.getsource(version_provenance._signed_by_github)
    assert source == inspect.getsource(provisioner._signed_by_github)
    assert APP.startswith(f"{version_provenance.BUMP_APP_LOGIN} <")


def test_a_bump_written_on_a_commit_beside_main_counts_from_its_commit(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Its parent reached main through a merge, so it never was a main head."""
    _git(repo, "checkout", "-qb", "feature")
    _change_encoder(repo, 1)
    _git(repo, "checkout", "-qb", "bump")
    version_provenance.bump(repo)
    bump = _commit(repo, "bump on the feature branch")
    _git(repo, "checkout", "-q", "main")
    _encoder_merge(repo, "ahead")
    _git(repo, "merge", "-q", "--no-ff", "feature", "-X", "ours", "-m", "merge feature")
    _git(repo, "merge", "-q", "--no-ff", "bump", "-m", "merge bump")
    _land(repo)
    assert version_provenance.counted_from(repo, "HEAD", bump, "0.2.11") == bump
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_dependency_that_lands_ahead_of_the_bump_makes_its_merge_the_bump(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """The merge then writes version files that neither parent has, so git lists
    the merge itself as the commit that increased main's version."""

    def dependency(repo: Path) -> None:
        with (repo / "uv.lock").open("a") as lock:
            lock.write('\n\n[[package]]\nname = "requests"\nversion = "2.32.5"\n')

    _bump, merge = _late_bump(repo, between=dependency)
    assert version_provenance.latest_version_commit(repo) == merge
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {False}


def test_an_octopus_or_a_swapped_merge_counts_from_the_bumps_commit(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    bump, merge = _late_bump(repo)
    base = _git(repo, "rev-parse", f"{merge}^1")
    side = _git(repo, "rev-parse", "ahead")
    for parents in ((base, bump, side), (base, side, bump)):
        octopus = _land(repo, *parents)
        assert version_provenance.counted_from(repo, octopus, bump, "0.2.11") == bump
        assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}
    swapped = _land(repo, bump, base)
    assert version_provenance.counted_from(repo, swapped, bump, "0.2.11") == bump
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_path_that_is_not_utf8_gets_one_verdict(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A pull request with its own version and such a path lands as before."""
    base = _git(repo, "rev-parse", "HEAD")
    _write_version(repo, "0.2.11")
    _git(repo, "add", "-A")
    blob = _git(repo, "rev-parse", "HEAD:CHANGELOG.md")
    subprocess.run(
        ["git", "-C", str(repo), "update-index", "-z", "--index-info"],
        input=f"100644 {blob}\t".encode() + b"docs/\xff.md\0",
        check=True,
        capture_output=True,
    )
    _git(repo, "commit", "-qm", "version and an odd path")
    # No checkout: some file systems cannot hold a file of that name.
    merge = _git(
        repo, "commit-tree", "HEAD^{tree}", "-p", base, "-p", "HEAD", "-m", "merge"
    )
    _git(repo, "update-ref", "refs/heads/main", merge)
    _publish(repo)
    assert version_provenance.unversioned_changes(repo, merge) == []
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {False}


def test_a_missing_blob_in_the_version_history_is_a_failure(repo: Path, tmp_path: Path):
    """Not "declares no version", which would hide an earlier declaration."""
    first = _git(repo, "rev-parse", "HEAD")
    _late_bump(repo)
    blob = _git(repo, "rev-parse", f"{first}:pyproject.toml")
    (repo / ".git/objects" / blob[:2] / blob[2:]).unlink()
    with pytest.raises(subprocess.CalledProcessError):
        version_provenance.first_parent_versions(repo)
    with pytest.raises(provisioner._HardenedGitFailure):
        provisioner._first_parent_pyproject_versions(
            Path(shutil.which("git")), repo / ".git", tmp_path / "home", "HEAD"
        )


@pytest.mark.parametrize(
    "command",
    [
        "init",
        "rev-list --first-parent",
        "cat-file commit",
        "diff --raw",
        "blob",
    ],
)
def test_a_git_failure_while_proving_the_landing_is_never_an_answer(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str
):
    bump, merge = _late_bump(repo)
    wrapper = tmp_path / "failing-git"
    wrapper.write_text(
        "#!/bin/bash\n"
        f'case " $* " in *" {command} "*) '
        'echo "fatal: simulated I/O error" >&2; exit 128;; esac\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    wrapper.chmod(0o755)
    with pytest.raises(provisioner._HardenedGitFailure, match="simulated I/O"):
        provisioner._version_counted_from(
            wrapper, repo / ".git", tmp_path / "home", merge, bump
        )
    monkeypatch.setattr(version_provenance, "_git_binary", lambda: str(wrapper))
    with pytest.raises(subprocess.CalledProcessError):
        version_provenance.counted_from(repo, merge, bump, "0.2.11")


def test_the_apply_guard_counts_in_its_own_environment(
    repo: Path, monkeypatch: pytest.MonkeyPatch
):
    _late_bump(repo)
    monkeypatch.setattr(cli, "__version__", "0.2.11")
    monkeypatch.setenv("CANARY_SECRET", "x")
    seen: list[Mapping[str, str] | None] = []
    real = version_provenance.counted_from

    @hides_environment
    def spy(*args, environment=None, **kwargs):
        seen.append(environment)
        return real(*args, environment=environment, **kwargs)

    monkeypatch.setattr(version_provenance, "counted_from", spy)
    cli._require_axiom_encode_version_provenance(repo)
    assert len(seen) == 1 and seen[0] is not None
    changed = changed_names(cli._read_only_git_environment(), seen[0])
    assert changed == []


def test_counting_from_the_merge_reads_in_the_callers_environment(
    repo: Path, monkeypatch: pytest.MonkeyPatch
):
    bump, merge = _late_bump(repo)
    environment = Names(version_provenance._git_environment())
    # A read that built its own environment would fail here.
    monkeypatch.setattr(version_provenance, "_git_environment", None)
    assert (
        version_provenance.counted_from(
            repo, "HEAD", bump, "0.2.11", environment=environment
        )
        == merge
    )


def test_cat_file_output_after_a_non_blob_is_still_read(repo: Path):
    # pyproject.toml as a directory at one commit: its tree content must be
    # skipped, so the next commit's version still reads right.
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "pyproject.toml").unlink()
    (repo / "pyproject.toml").mkdir()
    (repo / "pyproject.toml/x").write_text("x\n")
    odd = _commit(repo, "pyproject.toml as a directory")
    _git(repo, "rm", "-rq", "pyproject.toml")
    without = _commit(repo, "no pyproject.toml")
    read = version_provenance._pyproject_versions
    assert read(repo, [odd, first, without, first]) == [None, "0.2.10", None, "0.2.10"]
    # A commit that the repository lacks is a failure, not "no version".
    with pytest.raises(subprocess.CalledProcessError):
        read(repo, [first, "f" * 40])


def test_a_tree_named_pyproject_toml_declares_no_version_in_either_copy(
    repo: Path, tmp_path: Path
):
    # A tree's raw entries hold its names. One name carries a version line, so
    # reading the tree as text would find "99.0"; both copies must skip it.
    (repo / "pyproject.toml").unlink()
    (repo / "pyproject.toml").mkdir()
    (repo / "pyproject.toml" / 'x\nversion = "99.0"\n').write_text("x\n")
    odd = _commit(repo, "pyproject.toml as a directory with a version-line name")
    shutil.rmtree(repo / "pyproject.toml")
    _write_version(repo, "0.2.10")
    head = _commit(repo, "pyproject.toml back as a file")
    raw = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "tree", f"{odd}:pyproject.toml"],
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8", "replace")
    assert version_provenance._first(version_provenance._PYPROJECT_VERSION, raw)
    expected = [(head, "0.2.10"), (odd, None)]
    assert version_provenance.first_parent_versions(repo, head)[:2] == expected
    history = provisioner._first_parent_pyproject_versions(
        Path(shutil.which("git")), repo / ".git", tmp_path / "home", head
    )
    assert history[:2] == expected


# --- axiom-encode#2051 approving review: the follow-up findings --------------


def test_a_non_numeric_head_gets_one_verdict(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _write_version(repo, "0.2.11rc1")
    _commit(repo, "bump to a pre-release")
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_version_main_left_and_declared_again_needs_a_bump(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    (repo / "src/axiom_encode/x.py").write_text("X = 1\n")
    _commit(repo, "encoder change")
    _write_version(repo, "0.2.9")
    _commit(repo, "lower the version")
    _write_version(repo, "0.2.10")
    _commit(repo, "hand bump back to 0.2.10")
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {True}


def test_a_merge_that_restores_an_older_bumps_files_gets_one_verdict(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # Main: A (0.2.10), B bumps to 0.2.11, D adds a dependency. A side branch
    # from A bumps by hand to 0.2.12 with a later date, so `git log` lists it
    # before B. The merge keeps 0.2.11 and drops D's dependency: every copy
    # takes B, the bump to the head's version, and sees no change.
    a = _git(repo, "rev-parse", "HEAD")

    def dated(day: int) -> None:
        stamp = f"2030-01-0{day}T00:00:00+00:00"
        monkeypatch.setenv("GIT_AUTHOR_DATE", stamp)
        monkeypatch.setenv("GIT_COMMITTER_DATE", stamp)

    dated(1)
    _write_version(repo, "0.2.11")
    b = _commit(repo, "B: bump to 0.2.11")
    dated(2)
    with (repo / "uv.lock").open("a") as lock:
        lock.write('\n[[package]]\nname = "requests"\nversion = "2.32.5"\n')
    _commit(repo, "D: add a dependency")
    dated(3)
    _git(repo, "checkout", "-qb", "side", a)
    _write_version(repo, "0.2.12")
    side = _commit(repo, "side: hand bump to 0.2.12")
    _git(repo, "checkout", "-q", "main")
    dated(4)
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "-s", "ours", "side")
    _git(repo, "checkout", b, "--", "uv.lock")
    _commit(repo, "merge side, keep 0.2.11, drop D's dependency")
    listed = _git(
        repo, "log", "--format=%H", "--", *version_provenance.VERSION_FILES
    ).split()
    assert listed.index(side) < listed.index(b)
    assert version_provenance.latest_version_commit(repo) == b
    assert _verdicts(repo, monkeypatch, tmp_path / "home") == {False}


def test_a_version_file_edit_that_keeps_the_version_is_not_the_latest_bump(
    repo: Path,
):
    bump = _git(repo, "rev-parse", "HEAD")
    _encoder_and_dependency_change(repo)
    assert version_provenance.latest_version_commit(repo) == bump


@pytest.mark.parametrize("base", ["HEAD^3", "f" * 40, "--all"])
def test_a_base_that_does_not_resolve_is_refused(repo: Path, base: str):
    _bump_workflow_on(repo)
    head = _hand_bump(repo, _git(repo, "rev-parse", "HEAD"), "0.2.11")
    with pytest.raises(ValueError, match="does not name a commit"):
        _reason(repo, base, head, "someone")
    result = _run_script(
        "pull-request",
        "--repo",
        str(repo),
        f"--base={base}",
        "--ref",
        head,
        "--author",
        "someone",
        "--head-repository",
        "o/r",
        "--repository",
        "o/r",
    )
    assert result.returncode == 1
    assert "does not name a commit" in result.stderr


@pytest.mark.parametrize("ref", ["HEAD^3", "f" * 40, "--all"])
def test_a_ref_that_does_not_resolve_is_refused(repo: Path, ref: str):
    # Before the bump workflow is on the base, and for the App's own pull
    # request, the check reads no version at all, so only resolving the ref
    # keeps a head that names no commit from passing.
    before = _git(repo, "rev-parse", "HEAD")
    after = _bump_workflow_on(repo)
    for base, author in (
        (before, "someone"),
        (after, version_provenance.BUMP_APP_LOGIN),
        (after, "someone"),
    ):
        with pytest.raises(ValueError, match="does not name a commit"):
            _reason(repo, base, ref, author)
    result = _run_script(
        "pull-request",
        "--repo",
        str(repo),
        "--base",
        before,
        f"--ref={ref}",
        "--author",
        "someone",
        "--head-repository",
        "o/r",
        "--repository",
        "o/r",
    )
    assert result.returncode == 1
    assert "does not name a commit" in result.stderr


def test_the_apply_guard_reads_main_history_in_its_own_environment(
    repo: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(cli, "__version__", "0.2.10")
    monkeypatch.setenv("CANARY_SECRET", "x")
    seen: list[Mapping[str, str] | None] = []
    real = version_provenance.main_history_changes

    @hides_environment
    def spy(*args, environment=None, **kwargs):
        seen.append(environment)
        return real(*args, environment=environment, **kwargs)

    monkeypatch.setattr(version_provenance, "main_history_changes", spy)
    cli._require_axiom_encode_version_provenance(repo)
    assert seen and seen[0] is not None
    changed = changed_names(cli._read_only_git_environment(), seen[0])
    assert changed == []


def test_every_history_read_runs_under_the_callers_environment(
    repo: Path, tmp_path: Path
):
    # The guard passes its own scrubbed environment. Point that environment's
    # GIT_DIR at a clone with more history: each read must see the clone, so
    # every git call took the environment it was given.
    first = _git(repo, "rev-parse", "HEAD")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(repo), str(clone))
    for key, value in (
        ("user.email", "test@example.com"),
        ("user.name", "Test"),
        ("commit.gpgsign", "false"),
    ):
        _git(clone, "config", key, value)
    _write_version(clone, "0.2.11")
    bump = _commit(clone, "bump to 0.2.11")
    _change_encoder(clone, 1)
    git_settings = {
        name: setting
        for name, setting in cli._read_only_git_environment().items()
        if name.startswith("GIT_")
    }
    environment = Names(
        {
            **git_settings,
            "PATH": os.environ.get("PATH", ""),
            "GIT_DIR": str(clone / ".git"),
        }
    )

    versions = version_provenance.first_parent_versions(repo, "HEAD", environment)
    assert versions == [(bump, "0.2.11"), (first, "0.2.10")]
    changed = version_provenance._changed_since(repo, bump, "HEAD", environment)
    assert set(changed) == {"src/axiom_encode/cli.py"}
    # Main reached 0.2.11 at `bump`, not at `first`: rule 2 reads the clone.
    changes = version_provenance.main_history_changes(
        repo, "HEAD", first, "0.2.11", environment=environment
    )
    assert changes == {"src/axiom_encode/cli.py"}
    assert (
        version_provenance.main_history_changes(repo, "HEAD", first, "0.2.10") == set()
    )


def test_a_first_parent_commit_that_deletes_pyproject_toml_declares_no_version(
    repo: Path, tmp_path: Path
):
    # `git log -- pyproject.toml` lists the deletion, and cat-file reports the
    # file missing there. Both history readers must read that as no version.
    first = _git(repo, "rev-parse", "HEAD")
    (repo / "pyproject.toml").unlink()
    deleted = _commit(repo, "delete pyproject.toml")
    _write_version(repo, "0.2.10")
    restored = _commit(repo, "restore pyproject.toml")
    expected = [(restored, "0.2.10"), (deleted, None), (first, "0.2.10")]
    assert version_provenance.first_parent_versions(repo, restored) == expected
    history = provisioner._first_parent_pyproject_versions(
        Path(shutil.which("git")), repo / ".git", tmp_path / "home", restored
    )
    assert history == expected


def test_signatures_stay_off_in_every_copy_of_the_rule():
    for environment in (
        version_provenance._git_environment(),
        cli._read_only_git_environment(),
    ):
        keys = {
            environment[f"GIT_CONFIG_KEY_{i}"]: environment[f"GIT_CONFIG_VALUE_{i}"]
            for i in range(int(environment["GIT_CONFIG_COUNT"]))
        }
        assert keys["log.showSignature"] == "false"
    assert "log.showSignature=false" in provisioner._HARDENED_GIT_FLAGS


def test_a_git_failure_in_main_history_is_the_guards_refusal(
    repo: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(cli, "__version__", "0.2.10")

    @hides_environment
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(128, ["git", "log"])

    monkeypatch.setattr(version_provenance, "main_history_changes", fail)
    with pytest.raises(RuntimeError, match="first-parent encoder version history"):
        cli._require_axiom_encode_version_provenance(repo)


# --- Signing from the newest versioned main commit ---------------------------
# A merge that no bump covers yet need not close signing: a run at main head H
# may execute the newest versioned commit C of H's first-parent history, when
# only versioned and inert files differ, every commit from C to H is a merge,
# and the bump is not stalled. version_provenance picks C in the workflow; the
# provisioner proves the choice again from root-owned history.

WORKFLOW = version_provenance.SIGNING_WORKFLOW


def _merge(repo: Path, branch: str, write) -> str:
    """Merge a one-commit feature branch with --no-ff, as the merge queue does."""
    _git(repo, "checkout", "-qb", branch)
    write()
    _commit(repo, f"{branch} change")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", branch, "-m", f"Merge {branch}")
    return _git(repo, "rev-parse", "HEAD")


def _write(repo: Path, path: str, text: str):
    def write():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)

    return write


def _encoder_merge(repo: Path, branch: str) -> str:
    return _merge(
        repo, branch, _write(repo, "src/axiom_encode/cli.py", f"MARKER = '{branch}'\n")
    )


def _signing_repo(repo: Path) -> str:
    """The fixture plus the signing workflow, then a bump merged as main is."""
    (repo / WORKFLOW).parent.mkdir(parents=True)
    (repo / WORKFLOW).write_text("name: signing\n")
    _commit(repo, "add the signing workflow")
    return _merge(repo, "bump", lambda: _write_version(repo, "0.2.11"))


def _opened_at(repo: Path, encoder: str, head: str) -> int:
    """Commit time of the first first-parent commit after ``encoder``."""
    chain = _git(repo, "rev-list", "--first-parent", head).split()
    return int(
        _git(repo, "show", "-s", "--format=%ct", chain[chain.index(encoder) - 1])
    )


def _provisioner_accepts(
    repo: Path, home: Path, workflow: str, encoder: str, now: float | None = None
) -> bool:
    home.mkdir(parents=True, exist_ok=True)
    try:
        provisioner._require_newest_versioned_commit(
            Path(shutil.which("git")), repo / ".git", home, workflow, encoder, now
        )
    except SystemExit:
        return False
    return True


def test_signing_constants_match_the_provisioner():
    assert provisioner._SIGNING_WORKFLOW == version_provenance.SIGNING_WORKFLOW
    assert provisioner._SIGNING_MAX_BEHIND == version_provenance.SIGNING_MAX_BEHIND == 5
    assert (
        provisioner._SIGNING_MAX_AGE_SECONDS
        == version_provenance.SIGNING_MAX_AGE_SECONDS
        == 4 * 3600
    )
    assert (
        provisioner._SIGNING_INERT_PREFIXES
        == version_provenance.SIGNING_INERT_PREFIXES
        == ("tests/", "docs/", "changelog.d/")
    )
    assert (
        provisioner._SIGNING_INERT_FILES
        == version_provenance.SIGNING_INERT_FILES
        == {"CHANGELOG.md", "README.md", "PROGRESS.md"}
    )
    assert (
        provisioner._SIGNING_LANE_PREFIXES
        == version_provenance.SIGNING_LANE_PREFIXES
        == ("src/axiom_encode/notary/",)
    )
    assert (
        provisioner._SIGNING_LANE_FILES
        == version_provenance.SIGNING_LANE_FILES
        == {
            "src/axiom_encode/version_provenance.py",
            "src/axiom_encode/reviewed_pr_admission.py",
            "src/axiom_encode/prepare_signed_backfill.py",
            "src/axiom_encode/reviewed_replacement_pin_cascade.py",
            "src/axiom_encode/reviewed_replacement_receipt.py",
            "src/axiom_encode/reviewed_replacement_admission.py",
            "src/axiom_encode/reviewed_replacement_run.py",
            "src/axiom_encode/stated_day.py",
            "src/axiom_encode/signing_broker.py",
            "src/axiom_encode/_trusted_signing_bootstrap.py",
        }
    )
    # Every lane path is a versioned path that exists in this repository.
    for path in version_provenance.SIGNING_LANE_FILES:
        assert version_provenance.is_versioned_path(path)
        assert (ROOT / path).is_file(), path
    for prefix in version_provenance.SIGNING_LANE_PREFIXES:
        assert version_provenance.is_versioned_path(prefix + "x.py")
        assert (ROOT / prefix).is_dir(), prefix
    assert (ROOT / version_provenance.SIGNING_WORKFLOW).is_file()


@pytest.mark.parametrize(
    "path",
    [
        "src/axiom_encode/version_provenance.py",
        "src/axiom_encode/reviewed_pr_admission.py",
        "src/axiom_encode/prepare_signed_backfill.py",
        "src/axiom_encode/reviewed_replacement_pin_cascade.py",
        "src/axiom_encode/stated_day.py",
        "src/axiom_encode/signing_broker.py",
        "src/axiom_encode/_trusted_signing_bootstrap.py",
        "src/axiom_encode/notary/signer.py",
        "src/axiom_encode/notary/new_module.py",
    ],
)
def test_a_pending_signing_lane_change_waits_for_the_bump(
    repo: Path, tmp_path: Path, path: str
):
    # The run would execute the older commit's copy of the lane. A pending
    # change there may be a fix to the lane, so nothing signs until its bump.
    bump = _signing_repo(repo)
    head = _merge(repo, "lane", _write(repo, path, "CHANGED = 1\n"))
    assert version_provenance.unversioned_changes(repo, head) == [path]

    with pytest.raises(ValueError, match="signing-lane files changed after it"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, bump)
    # A later merge of other encoder source does not reopen signing.
    later = _encoder_merge(repo, "encoder")
    with pytest.raises(ValueError, match=re.escape(path)):
        version_provenance.signing_commit(repo, later)
    assert not _provisioner_accepts(repo, tmp_path / "home2", later, bump)


def test_a_deleted_signing_lane_file_waits_for_the_bump(repo: Path, tmp_path: Path):
    lane = "src/axiom_encode/notary/signer.py"
    _write(repo, lane, "SIGNER = 1\n")()
    _commit(repo, "a lane module")
    bump = _signing_repo(repo)
    head = _merge(repo, "drop-lane", lambda: (repo / lane).unlink())

    with pytest.raises(ValueError, match="signing-lane files changed after it"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, bump)


def test_the_bump_of_a_signing_lane_change_reopens_signing(repo: Path, tmp_path: Path):
    _signing_repo(repo)
    _merge(
        repo,
        "lane",
        _write(repo, "src/axiom_encode/reviewed_pr_admission.py", "FIXED = 1\n"),
    )
    bump = _merge(repo, "bump-2", lambda: _write_version(repo, "0.2.12"))
    assert version_provenance.signing_commit(repo, bump) == bump
    head = _encoder_merge(repo, "encoder")

    assert version_provenance.signing_commit(repo, head) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump)


def test_a_versioned_head_signs_from_itself(repo: Path, tmp_path: Path):
    head = _signing_repo(repo)

    assert version_provenance.signing_commit(repo) == head
    assert version_provenance.signing_commit(repo, head_only=True) == head
    assert _provisioner_accepts(repo, tmp_path / "home", head, head)


def test_an_unversioned_head_signs_from_the_latest_bump(repo: Path, tmp_path: Path):
    bump = _signing_repo(repo)
    head = _encoder_merge(repo, "encoder")
    assert version_provenance.unversioned_changes(repo, head)

    assert version_provenance.signing_commit(repo, head) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump)
    # The provisioner refuses the unversioned head itself.
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, head)

    completed = _run_script("signing-commit", "--repo", str(repo), "--ref", head)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == bump


def test_a_run_signs_from_the_merge_of_a_bump_that_landed_late(
    repo: Path, tmp_path: Path
):
    _signing_repo(repo)
    _encoder_merge(repo, "first")
    _git(repo, "checkout", "-qb", "bump-2")
    assert version_provenance.bump(repo) == "0.2.12"
    bump = _commit(repo, "Bump encoder version to 0.2.12")
    _git(repo, "checkout", "-q", "main")
    ahead = _encoder_merge(repo, "ahead")
    _git(repo, "merge", "-q", "--no-ff", "bump-2", "-m", "Merge bump-2")
    merge = _land(repo)
    head = _encoder_merge(repo, "behind")

    assert version_provenance.signing_commit(repo, merge) == merge
    assert version_provenance.signing_commit(repo, head) == merge
    assert _provisioner_accepts(repo, tmp_path / "home", head, merge)
    # Never from the bump's own commit, nor from the merge ahead of it.
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, bump)
    assert not _provisioner_accepts(repo, tmp_path / "home3", head, ahead)


def test_head_only_refuses_an_unversioned_head(repo: Path):
    _signing_repo(repo)
    head = _encoder_merge(repo, "encoder")

    with pytest.raises(ValueError, match="signs only from the dispatched head"):
        version_provenance.signing_commit(repo, head, head_only=True)
    refused = _run_script(
        "signing-commit", "--repo", str(repo), "--ref", head, "--head-only"
    )
    assert refused.returncode == 1
    assert refused.stdout == ""
    assert "signs only from the dispatched head" in refused.stderr


def test_the_newest_versioned_commit_wins_over_the_bump(repo: Path, tmp_path: Path):
    bump = _signing_repo(repo)
    docs = _merge(repo, "docs", _write(repo, "docs/guide.md", "guide\n"))
    head = _encoder_merge(repo, "encoder")

    assert version_provenance.signing_commit(repo, head) == docs
    assert _provisioner_accepts(repo, tmp_path / "home", head, docs)
    # An older versioned commit is never accepted.
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, bump)


@pytest.mark.parametrize(
    "path",
    [
        "tests/test_new.py",
        "docs/new.md",
        "changelog.d/1.added.md",
        "CHANGELOG.md",
        "README.md",
        "PROGRESS.md",
        "pyproject.toml",
        "src/axiom_encode/new_module.py",
    ],
)
def test_versioned_and_inert_changes_keep_signing_open(
    repo: Path, tmp_path: Path, path: str
):
    bump = _signing_repo(repo)
    _encoder_merge(repo, "encoder")
    if path == "pyproject.toml":
        writer = _write(
            repo,
            path,
            (repo / path).read_text() + "[tool.example]\nkey = 1\n",
        )
    else:
        writer = _write(repo, path, "changed\n")
    head = _merge(repo, "other", writer)

    assert version_provenance.signing_commit(repo, head) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump)


@pytest.mark.parametrize(
    "path",
    [
        "scripts/provision.py",
        "cmd/axiom-encode-apply-signer/main.go",
        "go.mod",
        "go.sum",
        "data/reviewed-rulespec-refs/us/record.json",
        "review-guidance/guide.md",
        "reviewed-repair-patches/patch.json",
        ".github/workflows/ci.yml",
        WORKFLOW,
        "AGENTS.md",
        "CLAUDE.md",
        "benchmarks/suite.yaml",
        "deploy/run.sh",
        "migrations/001.sql",
        "unknown-top-level-file",
        "testsuite/not-tests.py",
        "docsite/not-docs.md",
    ],
)
def test_any_other_change_waits_for_the_bump(repo: Path, tmp_path: Path, path: str):
    bump = _signing_repo(repo)
    _encoder_merge(repo, "encoder")
    head = _merge(repo, "other", _write(repo, path, "changed\n"))

    with pytest.raises(ValueError, match="cannot sign"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, bump)


def test_a_deleted_script_waits_for_the_bump(repo: Path, tmp_path: Path):
    _write(repo, "scripts/old.py", "OLD = 1\n")()
    _commit(repo, "a script")
    bump = _signing_repo(repo)
    _encoder_merge(repo, "encoder")
    head = _merge(repo, "drop", lambda: (repo / "scripts/old.py").unlink())

    with pytest.raises(ValueError, match="scripts/old.py"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, bump)


def test_a_rebase_merged_intermediate_commit_never_signs(repo: Path, tmp_path: Path):
    # A rebase merge puts a pull request's own commits on main's first-parent
    # history. The first one is versioned here, but it never was a main head
    # that the queue tested.
    _signing_repo(repo)
    _write(repo, "docs/step.md", "step one\n")()
    intermediate = _commit(repo, "rebased commit 1")
    (repo / "src/axiom_encode/cli.py").write_text("MARKER = 'rebased'\n")
    head = _commit(repo, "rebased commit 2")
    assert not version_provenance.unversioned_changes(repo, intermediate)

    with pytest.raises(ValueError, match="not a two-parent merge"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, intermediate)


def test_a_fast_forwarded_feature_history_never_signs(repo: Path, tmp_path: Path):
    # "Merge main into the feature, then fast-forward main": the feature's own
    # commits land on main's first-parent history below a two-parent head.
    bump = _signing_repo(repo)
    _git(repo, "checkout", "-qb", "feature")
    _write(repo, "docs/feature.md", "feature\n")()
    feature_commit = _commit(repo, "feature docs")
    (repo / "src/axiom_encode/cli.py").write_text("MARKER = 'feature'\n")
    _commit(repo, "feature encoder change")
    _git(repo, "checkout", "-q", "main")
    _merge(repo, "meanwhile", _write(repo, "docs/main.md", "main\n"))
    _git(repo, "checkout", "-q", "feature")
    _git(repo, "merge", "-q", "--no-ff", "main", "-m", "Merge main into feature")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--ff-only", "feature")
    chain = _git(repo, "rev-list", "--first-parent", head).split()
    assert feature_commit in chain and bump in chain

    with pytest.raises(ValueError, match="not a two-parent merge"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, feature_commit)
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, bump)


def test_at_most_five_merges_may_wait_for_a_bump(repo: Path, tmp_path: Path):
    bump = _signing_repo(repo)
    for number in range(1, 6):
        head = _encoder_merge(repo, f"encoder-{number}")
    assert version_provenance.signing_commit(repo, head) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump)

    head = _encoder_merge(repo, "encoder-6")
    with pytest.raises(ValueError, match="at most 5 merges"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, bump)


def test_a_stalled_bump_closes_signing(repo: Path, tmp_path: Path):
    bump = _signing_repo(repo)
    _encoder_merge(repo, "encoder-1")
    head = _encoder_merge(repo, "encoder-2")
    opened = _opened_at(repo, bump, head)
    limit = version_provenance.SIGNING_MAX_AGE_SECONDS

    assert version_provenance.signing_commit(repo, head, now=opened + limit) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump, opened + limit)
    with pytest.raises(ValueError, match="looks stalled"):
        version_provenance.signing_commit(repo, head, now=opened + limit + 1)
    assert not _provisioner_accepts(
        repo, tmp_path / "home2", head, bump, opened + limit + 1
    )


def test_a_newer_commit_with_inconsistent_versions_is_unversioned(
    repo: Path, tmp_path: Path
):
    # pyproject.toml moves to a new number without the package and the lock:
    # that commit names no single version, so it never signs.
    bump = _signing_repo(repo)
    head = _merge(
        repo,
        "lopsided",
        _write(
            repo,
            "pyproject.toml",
            '[project]\nname = "axiom-encode"\nversion = "0.2.99"\n',
        ),
    )
    with pytest.raises(ValueError):
        version_provenance.unversioned_changes(repo, head)

    assert version_provenance.signing_commit(repo, head) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump)
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, head)


def test_the_provisioner_refuses_a_commit_off_the_first_parent_chain(
    repo: Path, tmp_path: Path
):
    _signing_repo(repo)
    _git(repo, "checkout", "-qb", "side")
    _write(repo, "docs/side.md", "side\n")()
    side = _commit(repo, "side commit")
    _git(repo, "checkout", "-q", "main")
    head = _encoder_merge(repo, "encoder")
    _git(repo, "merge", "-q", "--no-ff", "side", "-m", "Merge side")
    head = _git(repo, "rev-parse", "HEAD")

    assert version_provenance.signing_commit(repo, head) != side
    assert not _provisioner_accepts(repo, tmp_path / "home", head, side)


def test_the_provisioner_refuses_a_malformed_or_unknown_workflow_commit(
    repo: Path, tmp_path: Path
):
    head = _signing_repo(repo)

    assert not _provisioner_accepts(repo, tmp_path / "home", "HEAD", head)
    assert not _provisioner_accepts(repo, tmp_path / "home2", "0" * 40, head)


def test_a_missing_signing_workflow_refuses(repo: Path):
    with pytest.raises(ValueError, match="is absent"):
        version_provenance.signing_commit(repo)


def test_signing_commit_refuses_a_shallow_clone(repo: Path, tmp_path: Path):
    _signing_repo(repo)
    _encoder_merge(repo, "encoder")
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(shallow)],
        check=True,
    )

    with pytest.raises(ValueError, match="shallow"):
        version_provenance.signing_commit(shallow)


def test_signing_commit_ignores_history_rewrites(repo: Path):
    # A replace ref that makes the unversioned head look like the bump must not
    # turn the head itself into the signing commit.
    bump = _signing_repo(repo)
    head = _encoder_merge(repo, "encoder")
    _git(repo, "replace", head, bump)

    assert version_provenance.signing_commit(repo, head) == bump
    with pytest.raises(ValueError):
        version_provenance.signing_commit(repo, head, head_only=True)


def test_a_versioned_commit_that_is_not_a_merge_never_signs(repo: Path, tmp_path: Path):
    # C itself must have been a queue merge, not only the commits after it.
    (repo / WORKFLOW).parent.mkdir(parents=True)
    (repo / WORKFLOW).write_text("name: signing\n")
    _commit(repo, "add the signing workflow")
    _write_version(repo, "0.2.11")
    direct = _commit(repo, "Bump encoder version to 0.2.11 without a merge")
    head = _encoder_merge(repo, "encoder")

    with pytest.raises(ValueError, match="not a two-parent merge"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, direct)


def test_a_script_moved_into_tests_waits_for_the_bump(repo: Path, tmp_path: Path):
    # Rename detection would report only tests/moved.py; the old path counts.
    _write(repo, "scripts/moved.py", "MOVED = 1\n")()
    _commit(repo, "a script")
    bump = _signing_repo(repo)
    _encoder_merge(repo, "encoder")

    def move():
        (repo / "tests").mkdir(exist_ok=True)
        (repo / "scripts/moved.py").rename(repo / "tests/moved.py")

    head = _merge(repo, "move", move)

    with pytest.raises(ValueError, match="scripts/moved.py"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, bump)


def test_a_hidden_submodule_change_waits_for_the_bump(repo: Path, tmp_path: Path):
    # A gitlink outside the inert list, with the repository told to ignore
    # submodules in diffs.
    bump = _signing_repo(repo)
    _encoder_merge(repo, "encoder")
    _git(repo, "checkout", "-qb", "vendor")
    _git(
        repo,
        "update-index",
        "--add",
        "--cacheinfo",
        f"160000,{bump},vendor/tool",
    )
    _git(repo, "commit", "-qm", "vendor a tool")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "vendor", "-m", "Merge vendor")
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "config", "diff.ignoreSubmodules", "all")
    _git(repo, "config", "diff.relative", "true")

    with pytest.raises(ValueError, match="vendor/tool"):
        version_provenance.signing_commit(repo, head)
    assert not _provisioner_accepts(repo, tmp_path / "home", head, bump)


def test_a_merge_dated_in_the_future_refuses(repo: Path, tmp_path: Path):
    bump = _signing_repo(repo)
    head = _encoder_merge(repo, "encoder")
    opened = _opened_at(repo, bump, head)

    assert version_provenance.signing_commit(repo, head, now=opened) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump, opened)
    with pytest.raises(ValueError, match="dated in the future"):
        version_provenance.signing_commit(repo, head, now=opened - 1)
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, bump, opened - 1)


def _git_failing_for(tmp_path: Path, argument: str) -> Path:
    """A git that fails, as on an I/O error, for one object and is git otherwise."""
    wrapper = tmp_path / "failing-git"
    wrapper.write_text(
        "#!/bin/bash\n"
        f'for a in "$@"; do if [ "$a" = "{argument}" ]; then '
        'echo "fatal: simulated I/O error" >&2; exit 128; fi; done\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    wrapper.chmod(0o755)
    return wrapper


def _newer_versioned_history(repo: Path) -> tuple[str, str, str]:
    """(bump, a newer versioned docs merge, an unversioned head)."""
    bump = _signing_repo(repo)
    newer = _merge(repo, "docs", _write(repo, "docs/x.md", "x\n"))
    head = _encoder_merge(repo, "encoder")
    return bump, newer, head


@pytest.mark.parametrize(
    "unreadable", ["pyproject.toml", "src/axiom_encode/__init__.py", "uv.lock"]
)
def test_an_unreadable_version_file_never_lets_an_older_commit_sign(
    repo: Path, tmp_path: Path, monkeypatch, unreadable: str
):
    # git cannot read one version file of the newest versioned commit. That
    # is not "the file is absent": the commit must not look unversioned, so
    # neither the selector nor the provisioner falls back to the older bump.
    bump, newer, head = _newer_versioned_history(repo)
    assert version_provenance.signing_commit(repo, head) == newer
    git = _git_failing_for(tmp_path, f"{newer}:{unreadable}")
    for number, encoder in enumerate((bump, newer)):
        home = tmp_path / f"home-{number}"
        home.mkdir()
        with pytest.raises(provisioner._HardenedGitFailure, match="simulated I/O"):
            provisioner._require_newest_versioned_commit(
                git, repo / ".git", home, head, encoder
            )

    monkeypatch.setattr(version_provenance, "_git_binary", lambda: str(git))
    with pytest.raises(subprocess.CalledProcessError):
        version_provenance.signing_commit(repo, head)
    assert version_provenance.main(["signing-commit", "--repo", str(repo)]) == 1


def test_an_unreadable_tree_never_lets_an_older_commit_sign(
    repo: Path, tmp_path: Path, monkeypatch
):
    # The same when git cannot list the commit's tree at all.
    bump, newer, head = _newer_versioned_history(repo)

    wrapper = tmp_path / "failing-git"
    wrapper.write_text(
        "#!/bin/bash\n"
        f'case " $* " in *" ls-tree "*" {newer} "*) '
        'echo "fatal: simulated I/O error" >&2; exit 128;; esac\n'
        f'exec {shutil.which("git")} "$@"\n'
    )
    wrapper.chmod(0o755)
    (tmp_path / "home").mkdir()
    with pytest.raises(provisioner._HardenedGitFailure, match="simulated I/O"):
        provisioner._require_newest_versioned_commit(
            wrapper, repo / ".git", tmp_path / "home", head, bump
        )
    monkeypatch.setattr(version_provenance, "_git_binary", lambda: str(wrapper))
    with pytest.raises(subprocess.CalledProcessError):
        version_provenance.signing_commit(repo, head)


def test_an_absent_version_file_is_still_a_normal_answer(repo: Path, tmp_path: Path):
    bump = _signing_repo(repo)
    head = _merge(repo, "no-lock", lambda: (repo / "uv.lock").unlink())
    assert version_provenance.versions_at(repo, head)["lock"] is None
    assert version_provenance.show_file(repo, head, "uv.lock") is None
    assert version_provenance.show_file(repo, "0" * 40, "uv.lock") is None

    assert version_provenance.signing_commit(repo, head) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump)
    assert not _provisioner_accepts(repo, tmp_path / "home2", head, head)


def test_a_different_workflow_file_refuses_on_its_own(
    repo: Path, tmp_path: Path, monkeypatch
):
    # The scope rule already refuses any .github/ change. The separate blob
    # comparison must refuse too: prove it with a workflow path that the
    # scope rule lets through.
    inert = "docs/signing-workflow.yml"
    _write(repo, inert, "name: signing\n")()
    _commit(repo, "a workflow at an inert path")
    bump = _signing_repo(repo)
    _encoder_merge(repo, "encoder")
    head = _merge(repo, "workflow", _write(repo, inert, "name: changed\n"))
    assert version_provenance.signing_commit(repo, head) == bump
    assert _provisioner_accepts(repo, tmp_path / "home", head, bump)

    with pytest.raises(ValueError, match=f"{inert} differs"):
        version_provenance.signing_commit(repo, head, workflow=inert)
    monkeypatch.setattr(provisioner, "_SIGNING_WORKFLOW", inert)
    (tmp_path / "home2").mkdir()
    with pytest.raises(SystemExit, match=f"{inert} differs"):
        provisioner._require_newest_versioned_commit(
            Path(shutil.which("git")), repo / ".git", tmp_path / "home2", head, bump
        )
