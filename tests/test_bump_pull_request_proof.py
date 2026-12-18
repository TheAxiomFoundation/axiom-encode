"""The proof that lets CI skip the second full suite on a version bump pull request.

``version_provenance.bump_pull_request_refusal`` decides from the commits alone
whether a pull request merge commit is exactly the bump workflow's output. Each
known-bad case below must be refused; a refusal means CI runs the full suite.
"""

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from axiom_encode import version_provenance
from tests.environment_assertions import environment_variable

ROOT = Path(__file__).parents[1]
SCRIPT = Path(version_provenance.__file__)
DEPENDENCY = (
    '\n[[package]]\nname = "requests"\nversion = "2.31.0"\n'
    'source = { registry = "https://pypi.org/simple" }\n'
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=True, text=True
    ).stdout.strip()


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--allow-empty", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _write(repo: Path, path: str, text: str) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)


def _replace(repo: Path, path: str, old: str, new: str) -> None:
    text = (repo / path).read_text()
    assert old in text, (path, old)
    (repo / path).write_text(text.replace(old, new, 1))


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """main with a bump at 0.2.10, then an encoder merge that needs a bump."""
    repo = tmp_path / "axiom-encode"
    (repo / "src/axiom_encode").mkdir(parents=True)
    _write(repo, "CHANGELOG.md", "## 0.2.10\n\n- Older entry.\n")
    _write(repo, "src/axiom_encode/cli.py", "MARKER = 0\n")
    # The real rule, so the CI step can read the base's copy with cat-file.
    shutil.copy(SCRIPT, repo / "src/axiom_encode/version_provenance.py")
    _write(
        repo,
        "pyproject.toml",
        '[project]\nname = "axiom-encode"\nversion = "0.2.10"\n'
        'dependencies = ["requests==2.31.0"]\n',
    )
    _write(repo, "src/axiom_encode/__init__.py", '__version__ = "0.2.10"\n')
    _write(
        repo,
        "uv.lock",
        'version = 1\n\n[[package]]\nname = "axiom-encode"\nversion = "0.2.10"\n'
        'source = { editable = "." }\ndependencies = [\n'
        '    { name = "requests" },\n]\n' + DEPENDENCY,
    )
    _write(repo, "README.md", "readme\n")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "commit.gpgsign", "false")
    _commit(repo, "init")
    _git(repo, "checkout", "-q", "-b", "feature")
    _write(repo, "src/axiom_encode/cli.py", "MARKER = 1\n")
    _commit(repo, "encoder change")
    _git(repo, "checkout", "-q", "main")
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #7 from TheAxiomFoundation/feature",
        "feature",
    )
    return repo


def _bump_pull_request(
    repo: Path,
    edit: Callable[[Path], None] | None = None,
    main_after: Callable[[Path], None] | None = None,
    start: str = "main",
) -> str:
    """The merge commit actions/checkout makes for a bump pull request: the
    base (first parent) merging the bump workflow's commit (second parent)."""
    _git(repo, "checkout", "-q", "-b", "automation/encoder-version-bump", start)
    version_provenance.bump(repo)
    if edit is not None:
        edit(repo)
    _commit(repo, "Bump encoder version")
    _git(repo, "checkout", "-q", "main")
    if main_after is not None:
        main_after(repo)
        _commit(repo, "main moved on")
    _git(repo, "checkout", "-q", "--detach", "main")
    _git(
        repo, "merge", "-q", "--no-ff", "-m", "merge", "automation/encoder-version-bump"
    )
    return _git(repo, "rev-parse", "HEAD")


def _refusal(repo: Path, merge: str) -> str | None:
    return version_provenance.bump_pull_request_refusal(repo, merge)


def test_the_bump_tools_own_pull_request_is_proven(repo: Path):
    merge = _bump_pull_request(repo)

    assert _refusal(repo, merge) is None
    assert version_provenance.versions_at(repo, merge)["lock"] == "0.2.11"


def test_a_base_that_moved_on_outside_the_bump_files_is_still_proven(repo: Path):
    merge = _bump_pull_request(
        repo, main_after=lambda r: _write(r, "docs/guide.md", "guide\n")
    )

    assert _refusal(repo, merge) is None


def _extra(path: str, text: str = "changed\n") -> Callable[[Path], None]:
    return lambda r: _write(r, path, text)


@pytest.mark.parametrize(
    "path",
    [
        "README.md",
        "scripts/provision.py",
        "src/axiom_encode/cli.py",
        "src/axiom_encode/version_provenance.py",
        ".github/workflows/ci.yml",
        ".github/workflows/encoder-version-bump.yml",
        "tests/test_cli.py",
        "tests/conftest.py",
        "changelog.d/1.added.md",
        "uv.lock.orig",
        "go.mod",
    ],
)
def test_any_other_file_in_the_pull_request_is_refused(repo: Path, path: str):
    merge = _bump_pull_request(repo, edit=_extra(path))

    assert "does not change exactly" in _refusal(repo, merge)


@pytest.mark.parametrize(
    "edit,reason",
    [
        # A dependency upgrade in the lock beside the version bump.
        (
            lambda r: _replace(
                r, "uv.lock", 'version = "2.31.0"', 'version = "2.32.0"'
            ),
            "uv.lock changes more than the encoder version",
        ),
        # A new dependency in the project's own lock entry.
        (
            lambda r: _replace(
                r,
                "uv.lock",
                '    { name = "requests" },\n',
                '    { name = "requests" },\n    { name = "evil" },\n',
            ),
            "uv.lock changes more than the encoder version",
        ),
        # The project's own entry pointed at another source.
        (
            lambda r: _replace(
                r,
                "uv.lock",
                'source = { editable = "." }',
                'source = { git = "https://example.invalid/x" }',
            ),
            "uv.lock changes more than the encoder version",
        ),
        # A lock-file option outside any package entry.
        (
            lambda r: _replace(
                r,
                "uv.lock",
                "version = 1\n",
                'version = 1\nrequires-python = ">=3.9"\n',
            ),
            "uv.lock changes more than the encoder version",
        ),
        (
            lambda r: _replace(
                r, "pyproject.toml", "requests==2.31.0", "requests==2.32.0"
            ),
            "pyproject.toml changes more than the encoder version",
        ),
        (
            lambda r: _replace(
                r, "src/axiom_encode/__init__.py", "\n", "\nimport os  # noqa\n"
            ),
            "src/axiom_encode/__init__.py changes more than the encoder version",
        ),
        # The version files agree but name another number than the tool's.
        (
            lambda r: [
                _replace(r, path, "0.2.11", "0.2.12")
                for path in (
                    "pyproject.toml",
                    "src/axiom_encode/__init__.py",
                    "uv.lock",
                    "CHANGELOG.md",
                )
            ],
            "the bump tool assigns 0.2.11, the pull request 0.2.12",
        ),
        # A changelog that is not the tool's.
        (
            lambda r: _replace(
                r,
                "CHANGELOG.md",
                "## 0.2.11\n\n",
                "## 0.2.11\n\n- hidden change\n",
            ),
            "CHANGELOG.md is not byte for byte the bump tool's output",
        ),
        (
            lambda r: (r / "CHANGELOG.md").write_bytes(
                (r / "CHANGELOG.md").read_bytes().replace(b"\n", b"\r\n")
            ),
            "CHANGELOG.md is not byte for byte the bump tool's output",
        ),
    ],
)
def test_a_change_beyond_the_tools_output_is_refused(repo: Path, edit, reason: str):
    merge = _bump_pull_request(repo, edit=edit)

    assert _refusal(repo, merge) == reason


@pytest.mark.parametrize(
    "edit",
    [
        # The changelog is not bumped.
        lambda r: _git(r, "checkout", "main", "--", "CHANGELOG.md"),
        # One version file is not bumped.
        lambda r: _git(r, "checkout", "main", "--", "src/axiom_encode/__init__.py"),
        # A bump file deleted.
        lambda r: (r / "CHANGELOG.md").unlink(),
    ],
)
def test_a_pull_request_without_all_four_bumped_files_is_refused(repo: Path, edit):
    merge = _bump_pull_request(repo, edit=edit)

    reason = _refusal(repo, merge)
    assert (
        "does not change exactly" in reason
        or "is not a modified regular file" in reason
    )


def test_a_symlinked_bump_file_is_refused(repo: Path):
    def symlink(r: Path) -> None:
        content = (r / "CHANGELOG.md").read_bytes()
        (r / "notes.txt").write_bytes(content)
        (r / "CHANGELOG.md").unlink()
        os.symlink("README.md", r / "CHANGELOG.md")
        (r / "notes.txt").unlink()

    merge = _bump_pull_request(repo, edit=symlink)

    assert _refusal(repo, merge) == (
        "CHANGELOG.md is not a modified regular file (100644 -> 120000, status T)"
    )


def test_an_executable_bump_file_is_refused(repo: Path):
    merge = _bump_pull_request(repo, edit=lambda r: (r / "uv.lock").chmod(0o755))

    assert _refusal(repo, merge) == (
        "uv.lock is not a modified regular file (100644 -> 100755, status M)"
    )


def test_a_second_commit_on_the_bump_branch_is_refused(repo: Path):
    def second_commit(r: Path) -> None:
        _commit(r, "Bump encoder version")
        _write(r, "README.md", "readme\n")  # unchanged content, a new commit

    merge = _bump_pull_request(repo, edit=second_commit)

    assert _refusal(repo, merge) == (
        "the pull request head's parent is not an ancestor of its base"
    )


def test_a_bump_on_a_commit_outside_main_is_refused(repo: Path):
    _git(repo, "checkout", "-q", "-b", "side", "main")
    _write(repo, "docs/side.md", "side\n")
    _commit(repo, "side commit")
    _git(repo, "checkout", "-q", "main")

    merge = _bump_pull_request(repo, start="side")

    assert _refusal(repo, merge) == (
        "the pull request head's parent is not an ancestor of its base"
    )


def test_a_base_that_changed_a_bump_file_is_refused(repo: Path):
    merge = _bump_pull_request(
        repo,
        main_after=lambda r: (
            _replace(r, "README.md", "readme", "readme2")
            or _write(r, "CHANGELOG.md", (r / "CHANGELOG.md").read_text() + "- tail\n")
        ),
    )

    assert _refusal(repo, merge) == (
        "the base changed a bump file after the pull request's parent"
    )


def test_a_base_with_a_newer_encoder_change_leaves_it_unversioned(repo: Path):
    merge = _bump_pull_request(
        repo, main_after=lambda r: _write(r, "src/axiom_encode/cli.py", "MARKER = 2\n")
    )

    reason = _refusal(repo, merge)
    assert reason.startswith("encoder changes at ")
    assert "src/axiom_encode/cli.py" in reason


def test_a_merge_commit_that_adds_its_own_change_is_refused(repo: Path):
    _bump_pull_request(repo)
    _write(repo, "scripts/evil.py", "print('x')\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--amend", "--no-edit")
    merge = _git(repo, "rev-parse", "HEAD")

    assert _refusal(repo, merge) == (
        "the merge commit changes the base by more than the bump's files"
    )


def test_a_ref_that_is_not_a_pull_request_merge_is_refused(repo: Path):
    merge = _bump_pull_request(repo)

    assert _refusal(repo, f"{merge}^2") == (
        f"{merge}^2 is not a two-parent pull request merge commit"
    )
    assert _refusal(repo, "no-such-ref") == "no-such-ref does not name a commit"


def test_a_shallow_clone_is_refused(repo: Path, tmp_path: Path):
    merge = _bump_pull_request(repo)
    shallow = tmp_path / "shallow"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "2", f"file://{repo}", str(shallow)],
        check=True,
    )
    _git(shallow, "fetch", "-q", "--depth", "2", "origin", merge)

    assert "shallow clone" in version_provenance.bump_pull_request_refusal(
        shallow, merge
    )


def _cli(repo: Path, ref: str, output: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "bump-pull-request",
            "--repo",
            str(repo),
            "--ref",
            ref,
            "--github-output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )


def test_the_command_writes_true_only_for_a_proven_bump(repo: Path, tmp_path: Path):
    merge = _bump_pull_request(repo)
    output = tmp_path / "output"

    proven = _cli(repo, merge, output)
    assert proven.returncode == 0, proven.stderr
    assert output.read_text() == "short=true\n"

    output.unlink()
    refused = _cli(repo, f"{merge}^2", output)
    assert refused.returncode == 0
    assert output.read_text() == "short=false\n"
    assert "the full suite runs" in refused.stderr


def test_the_command_writes_false_when_the_proof_raises(
    repo: Path, tmp_path: Path, monkeypatch
):
    merge = _bump_pull_request(repo)
    output = tmp_path / "output"

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(128, ["git"], stderr="boom")

    monkeypatch.setattr(version_provenance, "bump_pull_request_refusal", fail)
    assert (
        version_provenance.main(
            [
                "bump-pull-request",
                "--repo",
                str(repo),
                "--ref",
                merge,
                "--github-output",
                str(output),
            ]
        )
        == 0
    )
    assert output.read_text() == "short=false\n"


def _proof_step() -> dict:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    (step,) = [
        step
        for step in workflow["jobs"]["bump-proof"]["steps"]
        if step.get("id") == "proof"
    ]
    return step


def _run_proof_step(repo: Path, tmp_path: Path) -> str:
    output = tmp_path / "github-output"
    output.write_text("")
    runner_temp = tmp_path / "runner-temp"
    runner_temp.mkdir(exist_ok=True)
    result = subprocess.run(
        ["bash", "-e", "-c", _proof_step()["run"]],
        cwd=repo,
        env={
            "PATH": environment_variable("PATH"),
            "GITHUB_OUTPUT": str(output),
            "RUNNER_TEMP": str(runner_temp),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return output.read_text()


def test_the_ci_step_proves_the_checked_out_merge_with_the_bases_rule(
    repo: Path, tmp_path: Path
):
    _bump_pull_request(repo)

    assert _run_proof_step(repo, tmp_path) == "short=true\n"


def test_the_ci_step_ignores_a_rule_that_the_pull_request_changes(
    repo: Path, tmp_path: Path
):
    # A pull request that replaces the rule with one that always proves is
    # refused by the base's copy, which is the one the step runs.
    def always_proven(r: Path) -> None:
        path = r / "src/axiom_encode/version_provenance.py"
        path.write_text(
            path.read_text().replace(
                'def bump_pull_request_refusal(repo: Path, ref: str = "HEAD") -> str | None:\n',
                'def bump_pull_request_refusal(repo: Path, ref: str = "HEAD") -> str | None:\n'
                "    return None\n",
            )
        )

    _bump_pull_request(repo, edit=always_proven)

    assert _run_proof_step(repo, tmp_path) == "short=false\n"


def test_the_proof_step_reads_the_rule_from_the_base_with_cat_file():
    assert _proof_step()["run"] == (
        "set -euo pipefail\n"
        'checker="$RUNNER_TEMP/version_provenance.py"\n'
        "git cat-file blob 'HEAD^1:src/axiom_encode/version_provenance.py' > \"$checker\"\n"
        'python3 -I "$checker" bump-pull-request --repo . --ref HEAD \\\n'
        '  --github-output "$GITHUB_OUTPUT"\n'
    )


def test_a_path_with_a_newline_cannot_start_a_workflow_command(
    repo: Path, tmp_path: Path
):
    merge = _bump_pull_request(
        repo, edit=_extra("x\n::set-output name=short::true\n::warning ::y")
    )
    output = tmp_path / "output"

    refused = _cli(repo, merge, output)

    assert output.read_text() == "short=false\n"
    assert not any(line.startswith("::") for line in refused.stderr.splitlines())


def test_a_gitlink_in_the_pull_request_is_refused(repo: Path):
    def gitlink(r: Path) -> None:
        # A nested repository: `git add -A` records it as a gitlink (160000).
        sub = r / "vendor/sub"
        sub.mkdir(parents=True)
        _git(sub, "init", "-q")
        _git(sub, "config", "user.email", "test@example.com")
        _git(sub, "config", "user.name", "Test")
        _git(sub, "commit", "-q", "--allow-empty", "-m", "sub")

    merge = _bump_pull_request(repo, edit=gitlink)

    assert _git(repo, "ls-tree", "-r", merge, "vendor/").startswith("160000 commit")
    assert "does not change exactly" in _refusal(repo, merge)


def test_a_merge_commit_as_the_pull_request_head_is_refused(repo: Path):
    start = _git(repo, "rev-parse", "main")
    _git(repo, "checkout", "-q", "-b", "other", "main")
    _write(repo, "docs/other.md", "other\n")
    _commit(repo, "other")
    # The head merges another main-based branch into the bump commit.
    _git(repo, "checkout", "-q", "-b", "automation/encoder-version-bump", start)
    version_provenance.bump(repo)
    _commit(repo, "Bump encoder version")
    _git(repo, "merge", "-q", "--no-ff", "-m", "merge other", "other")
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "-m", "Merge other", "other")
    _git(repo, "checkout", "-q", "--detach", "main")
    _git(
        repo, "merge", "-q", "--no-ff", "-m", "merge", "automation/encoder-version-bump"
    )
    merge = _git(repo, "rev-parse", "HEAD")

    assert (
        len(_git(repo, "rev-list", "--parents", "-n", "1", f"{merge}^2").split()) == 3
    )
    assert _refusal(repo, merge) == (
        "the pull request head is not one commit on a single parent"
    )


def test_an_octopus_merge_is_refused(repo: Path):
    _bump_pull_request(repo)
    _git(repo, "checkout", "-q", "-b", "third", "main")
    _write(repo, "docs/third.md", "third\n")
    _commit(repo, "third")
    _git(repo, "checkout", "-q", "--detach", "main")
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "octopus",
        "automation/encoder-version-bump",
        "third",
    )
    merge = _git(repo, "rev-parse", "HEAD")

    assert _refusal(repo, merge) == (
        f"{merge} is not a two-parent pull request merge commit"
    )
