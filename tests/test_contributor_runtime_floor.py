"""The contributor runtime floor check (scripts/contributor_runtime_floor.py).

Every test builds a throwaway main with git and passes the pull request bodies
in, so nothing reads GitHub.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "contributor_runtime_floor", ROOT / "scripts/contributor_runtime_floor.py"
)
floor = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = floor
_SPEC.loader.exec_module(floor)

LOOSEN = "Validation effect: loosen\nChanged checks: a/b\n"
TIGHTEN = "Validation effect: tighten\nChanged checks: a/b\n"
NONE = "Validation effect: none\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=True, text=True
    ).stdout.strip()


def _write(repo: Path, path: str, text: str) -> None:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text)


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


def _set_floor(repo: Path, version: str) -> None:
    _write(
        repo,
        floor.FLOOR_FILE,
        f'"""The kit."""\n\nCONTRIBUTOR_RUNTIME_FLOOR = "{version}"\n',
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "axiom-encode"
    repo.mkdir()
    _write(
        repo, "pyproject.toml", '[project]\nname = "axiom-encode"\nversion = "0.2.10"\n'
    )
    _write(repo, "src/axiom_encode/__init__.py", '__version__ = "0.2.10"\n')
    _write(
        repo,
        "uv.lock",
        '[[package]]\nname = "axiom-encode"\nversion = "0.2.10"\n'
        'source = { editable = "." }\n',
    )
    _write(repo, "CHANGELOG.md", "## 0.2.10\n\n- Older entry.\n")
    _write(repo, "src/axiom_encode/checks.py", "CHECK = 0\n")
    _set_floor(repo, "0.2.10")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "commit.gpgsign", "false")
    _commit(repo, "init")
    return repo


def _pull_request(repo: Path, number: int, *files: tuple[str, str]) -> str:
    """A pull request that writes ``files``, merged to main as GitHub does."""
    _git(repo, "checkout", "-qb", f"pr-{number}")
    for path, text in files:
        _write(repo, path, text)
    _commit(repo, f"change {number}")
    _git(repo, "checkout", "-q", "main")
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        f"pr-{number}",
        "-m",
        f"Merge pull request #{number} from o/pr-{number}",
    )
    return _git(repo, "rev-parse", "HEAD")


def _bump(repo: Path, number: int, ahead: tuple[int, str] | None = None) -> str:
    """The bump App's pull request; ``ahead`` (number, path) merges first, between
    the bump's base and its merge. Returns the version."""
    _git(repo, "checkout", "-qb", f"bump-{number}")
    version = floor.vp.bump(repo)
    _commit(repo, f"Bump encoder version to {version}")
    _git(repo, "checkout", "-q", "main")
    if ahead is not None:
        _pull_request(repo, ahead[0], (ahead[1], f"AHEAD = {ahead[0]}\n"))
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        f"bump-{number}",
        "-m",
        f"Merge pull request #{number} from o/automation/encoder-version-{version}",
    )
    return version


def _merged_numbers(repo: Path) -> list[int]:
    subjects = _git(repo, "log", "--first-parent", "--format=%s").splitlines()
    return [
        int(match.group(1))
        for subject in subjects
        if (match := floor._PULL_REQUEST.match(subject))
    ]


def _check(repo: Path, bodies: dict[int, str], **kwargs):
    """``bodies`` for the pull requests a test cares about; every other merged
    pull request (the bumps, for example) declares no effect."""
    kwargs.setdefault("landing_rule_merge", None)
    every = {number: NONE for number in _merged_numbers(repo)} | bodies
    return floor.check(repo, "HEAD", bodies=every, **kwargs)


def test_a_loosen_after_the_floor_needs_a_raise_to_the_bump_that_carries_it(
    repo: Path,
) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    assert _bump(repo, 2) == "0.2.11"
    verdict = _check(repo, {1: LOOSEN})
    assert verdict.floor == "0.2.10"
    assert verdict.raise_to == "0.2.11"
    assert [(c.number, c.reason) for c in verdict.changes] == [
        (1, "Validation effect: loosen")
    ]
    assert verdict.pending == verdict.skipped == ()
    assert "Raise the floor to 0.2.11" in floor.report(verdict)
    # The commit to raise with it: the bump's merge, main's first commit at
    # 0.2.11, not the bump's own commit.
    merge = _git(repo, "log", "-1", "--first-parent", "--format=%H")
    assert verdict.raise_to_merge == merge
    assert _git(repo, "rev-list", "--parents", "-n", "1", merge).count(" ") == 2
    assert f'CONTRIBUTOR_RUNTIME_FLOOR_COMMIT = "{merge}"' in floor.report(verdict)


def test_a_kit_or_runner_only_change_needs_no_raise(repo: Path) -> None:
    _pull_request(
        repo,
        1,
        (
            floor.FLOOR_FILE,
            '"""The kit, changed."""\n\nCONTRIBUTOR_RUNTIME_FLOOR = "0.2.10"\n',
        ),
        ("scripts/local_encode_runner/runner.py", "RUNNER = 1\n"),
    )
    # An encoder change with no validation effect outside the encode input.
    _pull_request(repo, 3, ("src/axiom_encode/cli.py", "CLI = 1\n"))
    _bump(repo, 2)
    verdict = _check(repo, {1: TIGHTEN, 3: NONE})
    assert verdict.raise_to is None
    assert verdict.changes == verdict.pending == ()
    assert "The floor is current." in floor.report(verdict)


def test_a_bump_that_cannot_be_installed_is_skipped(repo: Path) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    # #3 merges between the bump's base and its merge: the provisioner at that
    # merge counts from the bump's own commit and refuses 0.2.11.
    assert _bump(repo, 2, ahead=(3, "src/axiom_encode/ahead.py")) == "0.2.11"
    _pull_request(repo, 4, ("docs.md", "docs\n"))
    assert _bump(repo, 5) == "0.2.12"
    verdict = _check(repo, {1: LOOSEN, 3: NONE})
    assert verdict.raise_to == "0.2.12"
    assert [r.version for r in verdict.skipped] == ["0.2.11"]
    assert "src/axiom_encode/ahead.py" in verdict.skipped[0].reason
    assert verdict.carried[verdict.changes[0].commit] == "0.2.11"


def test_after_the_landing_rule_the_bumps_landing_can_be_installed(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rule = _git(repo, "rev-parse", "HEAD")  # the provisioner knows landings
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    _bump(repo, 2, ahead=(3, "src/axiom_encode/ahead.py"))
    _bump(repo, 5)
    # GitHub's signature on the App's landing and main on GitHub, as the
    # provisioner reads them.
    monkeypatch.setattr(floor.vp, "_is_the_apps_landing", lambda *a, **k: True)
    monkeypatch.setattr(floor.vp, "_is_published", lambda *a, **k: True)
    verdict = _check(repo, {1: LOOSEN, 3: NONE}, landing_rule_merge=rule)
    assert verdict.raise_to == "0.2.11"
    assert verdict.skipped == ()


def test_a_current_floor_reports_nothing(repo: Path) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    _bump(repo, 2)
    assert _check(repo, {1: LOOSEN}).raise_to == "0.2.11"
    _git(repo, "checkout", "-qb", "floor")
    _set_floor(repo, "0.2.11")
    _commit(repo, "raise the floor")
    _git(repo, "checkout", "-q", "main")
    _git(
        repo,
        "merge",
        "-q",
        "--no-ff",
        "floor",
        "-m",
        "Merge pull request #6 from o/floor",
    )
    verdict = _check(repo, {1: LOOSEN, 6: NONE})
    assert verdict.floor == "0.2.11"
    assert verdict.raise_to is None
    assert verdict.changes == verdict.pending == verdict.skipped == ()


def test_a_change_that_no_bump_carries_yet_waits(repo: Path) -> None:
    _bump(repo, 2)
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    verdict = _check(repo, {1: TIGHTEN})
    assert verdict.raise_to is None
    assert [c.number for c in verdict.pending] == [1]
    assert verdict.carried[verdict.pending[0].commit] == ""
    assert "Waiting for an installable version bump: #1" in floor.report(verdict)


def test_an_encode_input_change_needs_a_raise_without_a_validation_effect(
    repo: Path,
) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/harness/evals.py", "PROMPT = 1\n"))
    _bump(repo, 2)
    verdict = _check(repo, {1: NONE})
    assert verdict.raise_to == "0.2.11"
    assert verdict.changes[0].reason == (
        "changes the encode input (src/axiom_encode/harness/evals.py)"
    )


@pytest.mark.parametrize(
    ("body", "raised"),
    [
        (LOOSEN + "Contributor floor: none\n", False),
        (NONE + "Contributor floor: raise\n", True),
        (NONE + "<!-- Contributor floor: raise -->\n", False),
        (NONE + "```\nContributor floor: raise\n```\n", False),
    ],
)
def test_a_declared_contributor_floor_overrides_the_inference(
    repo: Path, body: str, raised: bool
) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/cli.py", "CLI = 1\n"))
    _bump(repo, 2)
    assert (_check(repo, {1: body}).raise_to == "0.2.11") is raised


@pytest.mark.parametrize(
    ("body", "declared", "written"),
    [
        ("Contributor floor: `Raise`\n", "raise", "raise"),
        ("Contributor floor: raise (security fix)\n", "raise", "raise"),
        ("**Contributor floor:** raise\n", "raise", "raise"),
        ("- Contributor floor: raise\n", "raise", "raise"),
        ("## Contributor floor: raise\n", "raise", "raise"),
        ("Contributor-floor: raise\n", "raise", "raise"),
        ("Contributor floor: raise.\n", "raise", "raise"),
        ("  * _Contributor  floor_: None\n", "none", "none"),
        ("Contributor floor: maybe\n", "raise", "maybe"),
        ("Contributor floor:\n", "raise", "(empty)"),
        ("Contributor floor: none\nContributor floor: raise\n", "raise", "none, raise"),
        ("Contributor floor: none\nContributor floor: none\n", "none", "none, none"),
        ("No declaration.\n", None, ""),
    ],
)
def test_a_contributor_floor_declaration_is_read_leniently(
    body: str, declared: str | None, written: str
) -> None:
    assert floor.declared_floor(body) == (declared, written)


def test_an_unknown_contributor_floor_value_raises_with_a_note(repo: Path) -> None:
    _pull_request(repo, 1, ("docs.md", "docs\n"))
    _bump(repo, 2)
    verdict = _check(repo, {1: NONE + "Contributor floor: maybe\n"})
    assert verdict.raise_to == "0.2.11"
    assert "'Contributor floor: maybe' (read as raise" in floor.report(verdict)


@pytest.mark.parametrize(
    "path",
    [
        "uv.lock",
        "cmd/axiom-encode-signing-supervisor/main.go",
        "go.sum",
        "scripts/provision_verification_supervisor.py",
    ],
)
def test_an_explicit_raise_counts_on_a_runtime_change_outside_the_package(
    repo: Path, path: str
) -> None:
    text = (repo / path).read_text() + "# more\n" if (repo / path).exists() else "x\n"
    _pull_request(repo, 1, (path, text))
    _bump(repo, 2)
    assert floor.runtime_paths([path], bump_merge=False) == [path]
    assert _check(repo, {1: NONE}).raise_to is None
    verdict = _check(repo, {1: NONE + "Contributor floor: raise\n"})
    assert verdict.raise_to == "0.2.11"
    assert verdict.changes[0].reason == "declares 'Contributor floor: raise'"


def test_the_version_files_are_runtime_paths_except_in_a_bump_merge() -> None:
    files = list(floor.vp.VERSION_FILES)
    assert floor.runtime_paths(files, bump_merge=False) == files
    assert floor.runtime_paths(files, bump_merge=True) == []
    assert floor.runtime_paths(["CHANGELOG.md", "docs/x.md"], bump_merge=False) == []


def test_the_pull_request_template_declares_no_contributor_floor() -> None:
    template = (ROOT / ".github/pull_request_template.md").read_text()
    assert "Contributor floor" in template
    assert floor.declared_floor(template) == (None, "")


def test_a_runtime_change_outside_a_pull_request_is_raised_for_a_person(
    repo: Path,
) -> None:
    _write(repo, "src/axiom_encode/cli.py", "CLI = 1\n")
    _commit(repo, "a direct push")
    _bump(repo, 2)
    verdict = _check(repo, {})
    assert verdict.raise_to == "0.2.11"
    assert verdict.changes[0].number is None
    assert "judge it by hand" in verdict.changes[0].reason


def test_a_missing_body_is_an_error(repo: Path) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    _bump(repo, 2)
    with pytest.raises(ValueError, match="#1"):
        floor.check(repo, bodies={2: NONE}, landing_rule_merge=None)
    # The bump's body is read too: an override can stand in any merge.
    with pytest.raises(ValueError, match="#2"):
        floor.check(repo, bodies={1: LOOSEN}, landing_rule_merge=None)


def test_the_command_fails_naming_the_version_and_passes_when_current(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    _bump(repo, 2)
    bodies = tmp_path / "bodies.json"
    bodies.write_text(json.dumps({"1": LOOSEN, "2": NONE}))
    summary = tmp_path / "summary.md"
    args = ["--repo", str(repo), "--pr-bodies", str(bodies), "--summary", str(summary)]
    assert floor.main(args) == 1
    out = capsys.readouterr().out
    assert (
        "::error::the contributor runtime floor 0.2.10 is behind; raise it to 0.2.11"
        in out
    )
    assert "Raise the floor to 0.2.11" in summary.read_text()
    assert floor.main([*args, "--floor", "0.2.11"]) == 0
    assert floor.main([*args, "--floor", "0.2.9"]) == 2


def test_warn_only_names_the_version_and_the_changes_and_succeeds(
    repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    _bump(repo, 2)
    _pull_request(repo, 3, ("src/axiom_encode/checks.py", "CHECK = 3\n"))
    bodies = tmp_path / "bodies.json"
    bodies.write_text(json.dumps({"1": LOOSEN, "2": NONE, "3": TIGHTEN}))
    args = ["--repo", str(repo), "--pr-bodies", str(bodies), "--warn-only"]
    assert floor.main(args) == 0
    out = capsys.readouterr().out
    warnings = [line for line in out.splitlines() if line.startswith("::")]
    # #3 waits for a bump, so the raise names only #1.
    assert warnings == [
        "::warning::the contributor runtime floor 0.2.10 is behind; "
        "raise it to 0.2.11 for #1"
    ]
    # An error warns too: a push to main never turns main red.
    assert floor.main([*args, "--floor", "0.2.9"]) == 0
    assert capsys.readouterr().out.startswith(
        "::warning::contributor runtime floor check failed"
    )


def test_the_workflow_reports_with_a_read_only_token() -> None:
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/contributor-runtime-floor.yml").read_text()
    )
    assert workflow["permissions"] == {"contents": "read", "pull-requests": "read"}
    triggers = workflow[True] if True in workflow else workflow["on"]
    assert triggers["push"]["branches"] == ["main"]
    assert floor.FLOOR_FILE in triggers["push"]["paths"]
    (job,) = workflow["jobs"].values()
    text = yaml.safe_dump(job)
    assert "secrets." not in text
    assert "python3 -I scripts/contributor_runtime_floor.py" in text
    # Only a push warns instead of failing.
    (step,) = [s for s in job["steps"] if "run" in s]
    assert step["env"]["EVENT_NAME"] == "${{ github.event_name }}"
    assert '[ "$EVENT_NAME" = "push" ]' in step["run"]
    assert "warn=(--warn-only)" in step["run"]
    assert "continue-on-error" not in job
    assert job["timeout-minutes"] > step["timeout-minutes"]
    assert step["continue-on-error"] == "${{ github.event_name == 'push' }}"
    concurrency = workflow["concurrency"]
    assert "github.run_id" in concurrency["group"]
    assert concurrency["cancel-in-progress"] == (
        "${{ github.event_name == 'workflow_dispatch' }}"
    )
    checkout = job["steps"][0]["with"]
    assert checkout["fetch-depth"] == 0
    assert checkout["persist-credentials"] is False


def test_one_run_applies_each_provisioners_rule_around_the_landing_rule(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(floor.vp, "_is_the_apps_landing", lambda *a, **k: True)
    monkeypatch.setattr(floor.vp, "_is_published", lambda *a, **k: True)
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    # Before the landing rule: a pull request ahead of the bump makes 0.2.11
    # impossible to install.
    assert _bump(repo, 2, ahead=(3, "src/axiom_encode/ahead.py")) == "0.2.11"
    rule = _pull_request(repo, 4, ("docs.md", "the landing rule\n"))
    _pull_request(repo, 5, ("src/axiom_encode/checks.py", "CHECK = 5\n"))
    # After it: the same shape of bump can be installed.
    assert _bump(repo, 6, ahead=(7, "src/axiom_encode/later.py")) == "0.2.12"
    bodies = {1: LOOSEN, 5: TIGHTEN}
    verdict = _check(repo, bodies, landing_rule_merge=rule)
    assert verdict.raise_to == "0.2.12"
    assert [r.version for r in verdict.skipped] == ["0.2.11"]
    # Without the rule anywhere, neither version can be installed.
    verdict = _check(repo, bodies)
    assert verdict.raise_to is None
    assert [c.number for c in verdict.pending] == [1, 5]


class _Response:
    def __init__(self, payload: dict) -> None:
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def read(self, *args) -> bytes:
        return self.payload


def _answer(monkeypatch: pytest.MonkeyPatch, payload: dict) -> list:
    sent = []

    def urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return _Response(payload)

    monkeypatch.setattr(floor.urllib.request, "urlopen", urlopen)
    return sent


def test_fetch_bodies_reads_a_null_body_as_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = {"p1": {"number": 1, "body": None}, "p2": {"number": 2, "body": "B"}}
    sent = _answer(monkeypatch, {"data": {"repository": data}})
    assert floor.fetch_bodies([1, 2], "o/r", "token") == {1: "", 2: "B"}
    assert sent[0]["variables"] == {"owner": "o", "name": "r"}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"errors": [{"message": "bad"}], "data": None}, "refused"),
        ({"data": None}, "no pull request body"),
        ({"data": {"repository": {"p1": None}}}, "no pull request body"),
    ],
)
def test_fetch_bodies_refuses_errors_and_missing_data(
    monkeypatch: pytest.MonkeyPatch, payload: dict, message: str
) -> None:
    _answer(monkeypatch, payload)
    with pytest.raises(ValueError, match=message):
        floor.fetch_bodies([1], "o/r", "token")


def test_warn_only_turns_any_exception_into_a_warning_and_a_summary(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    def broken(*args, **kwargs):
        raise KeyError("unexpected")

    monkeypatch.setattr(floor, "check", broken)
    summary = tmp_path / "summary.md"
    args = ["--repo", str(repo), "--summary", str(summary)]
    assert floor.main([*args, "--warn-only"]) == 0
    assert capsys.readouterr().out.startswith(
        "::warning::contributor runtime floor check failed: 'unexpected'"
    )
    assert "check failed" in summary.read_text()
    # A manual run lets an unexpected error fail loudly.
    with pytest.raises(KeyError):
        floor.main(args)


def test_warn_only_survives_a_data_null_answer_from_github(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _pull_request(repo, 1, ("src/axiom_encode/checks.py", "CHECK = 1\n"))
    _bump(repo, 2)
    _answer(monkeypatch, {"data": None})
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    summary = tmp_path / "summary.md"
    args = ["--repo", str(repo), "--summary", str(summary)]
    assert floor.main([*args, "--warn-only"]) == 0
    assert (
        "::warning::contributor runtime floor check failed" in capsys.readouterr().out
    )
    assert floor.main(args) == 2
    assert "no pull request body" in summary.read_text()
