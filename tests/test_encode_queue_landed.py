"""The modules on RuleSpec main as attempts of the central queue.

``scripts/landed_attempts.py`` reads one RuleSpec commit with git only and
writes a runner results file; ``queue attempts publish`` then blocks every
landed citation, the units above it and the units below it, for every
encoder version. Known-bad: main has no landed import, so a unit whose
module landed after the last build is still handed out.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from axiom_encode.encode_queue import landed, model
from axiom_encode.encode_queue.cli import read_results_file
from tests import test_encode_queue as base

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

clock = base.clock
github = base.github
store = base.store
make_queue, seed, claim, git = base.make_queue, base.seed, base.claim, base.git
V1, V2 = base.V1, base.V2

FED = "us/regulation/7/273/9"


def module(citation: str | None = None, *, plural: list[str] | None = None) -> str:
    verification = ""
    if citation is not None:
        verification += f"    corpus_citation_path: {citation}\n"
    if plural == []:
        verification += "    corpus_citation_paths: []\n"
    elif plural is not None:
        verification += "    corpus_citation_paths:\n" + "".join(
            f"      - {c}\n" for c in plural
        )
    head = "format: rulespec/v1\nmodule:\n"
    if verification:
        head += "  source_verification:\n" + verification
    # A rule's own source citation names text that it uses: never read.
    return head + (
        "rules:\n  - name: x\n    versions:\n      - formula: 1\n"
        "        source:\n          corpus_citation_path: us-zz/statute/1/2\n"
    )


def rulespec_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    git(repo, "init", "--quiet", "-b", "main")
    for path, text in files.items():
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "--quiet", "-m", "modules")
    return repo


def standard_files() -> dict[str, str]:
    return {
        "us/regulation/7/273/9/d.yaml": module(f"{FED}/d"),
        "us/policies/snap/pipeline.yaml": module(
            plural=[f"{FED}/c/1", "us/regulation/7/273/10"]
        ),
        "us/regulation/7/273/9/d.test.yaml": module("us-zz/statute/9/9"),
        ".axiom/index/x.yaml": module("us-zz/statute/8/8"),
        "us/notes/readme.yaml": "title: not a module\n",
        "us-nh/manual/a.yaml": module("us-nh/manual/dhhs/fam/600", plural=[]),
    }


def test_the_import_reads_singular_and_plural_citations_with_git_only(
    tmp_path, capsys, monkeypatch: pytest.MonkeyPatch
):
    repo = rulespec_repo(tmp_path, standard_files())
    head = git(repo, "rev-parse", "HEAD")
    # A caller's GIT_DIR does not redirect the read.
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    output = tmp_path / "out" / "landed.jsonl"
    argv = ["--rulespec", str(repo), "--ref", "main", "--output", str(output)]
    assert landed.main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rulespec_commit"] == head
    assert summary["counts"]["modules"] == 3
    assert summary["counts"]["citations"] == 4
    lines = [json.loads(x) for x in output.read_text().splitlines()]
    assert [x["citation"] for x in lines] == [
        "us-nh/manual/dhhs/fam/600",
        "us/regulation/7/273/10",
        f"{FED}/c/1",
        f"{FED}/d",
    ]
    assert {x["outcome"] for x in lines} == {"already_cited_on_main"}
    assert all("encoder_version" not in x for x in lines)
    assert lines[2]["modules"] == ["us/policies/snap/pipeline.yaml"]
    # The publish reads it as blocked attempts with no version.
    rows, counts = read_results_file(output, "rulespec-main")
    assert counts["rows"] == 4 and counts["unmapped"] == 0
    assert {(r["outcome"], r["encoder_version"]) for r in rows} == {
        (model.ATTEMPT_BLOCKED, "")
    }


def test_a_landed_module_blocks_its_unit_the_tree_and_every_version(
    tmp_path, store, capsys
):
    """Known-bad: main has no import, so the units a module landed for
    after the last build are claimed."""

    repo = rulespec_repo(tmp_path, standard_files())
    output = tmp_path / "landed.jsonl"
    argv = ["--rulespec", str(repo), "--ref", "main", "--output", str(output)]
    assert landed.main(argv) == 0
    capsys.readouterr()
    queue = make_queue(store)
    free = "us/regulation/7/273/11"
    seed(queue, {"snap-us": [f"{FED}/d/1", FED, f"{FED}/c/1", free]})
    rows, _ = read_results_file(output, "rulespec-main")
    result = queue.publish_attempts(
        {"rulespec-main": {"kind": "local-runner"}}, rows, person="alice"
    )
    assert result["attempts"] == 2  # FED/d and FED/c/1 touch members
    for version in (V1, V2):
        claimed = claim(queue, count=4, encoder_version=version)
        assert [x["citation"] for x in claimed] == [free]
        queue.release(free, claimed[0]["lease_id"], machine="m1", person="alice")


def test_a_dry_run_prints_counts_and_writes_nothing(tmp_path, capsys):
    repo = rulespec_repo(tmp_path, standard_files())
    before = sorted(p.name for p in tmp_path.iterdir())
    assert landed.main(["--rulespec", str(repo), "--dry-run"]) == 1
    assert "origin/main" in capsys.readouterr().err  # no such ref here
    assert landed.main(["--rulespec", str(repo), "--ref", "main", "--dry-run"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["written"] is None
    counts = summary["counts"]
    # us-nh/manual/a.yaml has both fields, the plural one empty.
    assert (counts["modules_singular"], counts["modules_plural"]) == (1, 1)
    assert counts["modules_both"] == 1
    assert summary["citations_per_jurisdiction"] == {"us": 3, "us-nh": 1}
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    with pytest.raises(SystemExit):
        landed.main(["--rulespec", str(repo), "--ref", "main"])  # no action


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("format: rulespec/v1\nmodule: [\n", "not valid YAML"),
        (module("not a citation"), "invalid corpus citation"),
        (module(plural=["us/x"]), "invalid corpus citation"),
        (
            "format: rulespec/v1\nmodule:\n  source_verification:\n"
            "    corpus_citation_paths: us/statute/1/2\n",
            "corpus_citation_paths is not a list",
        ),
    ],
)
def test_a_bad_module_refuses_the_whole_import(tmp_path, capsys, text, message):
    files = {**standard_files(), "us-tx/manual/bad.yaml": text}
    repo = rulespec_repo(tmp_path, files)
    output = tmp_path / "landed.jsonl"
    argv = ["--rulespec", str(repo), "--ref", "main", "--output", str(output)]
    assert landed.main(argv) == 1
    err = capsys.readouterr().err
    assert message in err and "us-tx/manual/bad.yaml" in err
    assert not output.exists()


def test_a_ref_that_looks_like_an_option_is_refused(tmp_path, capsys):
    repo = rulespec_repo(tmp_path, standard_files())
    for ref in ("--all", "-h"):
        argv = ["--rulespec", str(repo), "--ref=" + ref, "--dry-run"]
        assert landed.main(argv) == 1
        assert "invalid ref" in capsys.readouterr().err


def test_the_time_is_the_commit_time_so_a_rerun_is_the_same_file(tmp_path, capsys):
    repo = rulespec_repo(tmp_path, standard_files())
    one, two = tmp_path / "1.jsonl", tmp_path / "2.jsonl"
    for out in (one, two):
        assert (
            landed.main(
                ["--rulespec", str(repo), "--ref", "main", "--output", str(out)]
            )
            == 0
        )
    capsys.readouterr()
    assert one.read_bytes() == two.read_bytes()
    stamp = git(repo, "log", "-1", "--format=%ct")
    expected = model.format_time(datetime.fromtimestamp(int(stamp), UTC))
    assert {json.loads(x)["ended_utc"] for x in one.read_text().splitlines()} == {
        expected
    }


# ------------------------------------------------------- second review


def test_an_uncited_module_refuses_the_run_unless_named(tmp_path, capsys):
    """Known-bad: the first head counted a module with no module-level
    citation and went on, so its unit stayed free for every party."""

    files = {
        **standard_files(),
        "us/statutes/42/1437l.yaml": module(),
        "us/statutes/42/empty.yaml": module(plural=[]),
    }
    repo = rulespec_repo(tmp_path, files)
    base_argv = ["--rulespec", str(repo), "--ref", "main", "--dry-run"]
    assert landed.main(base_argv) == 1
    err = capsys.readouterr().err
    assert "2 module(s) name no module-level corpus citation" in err
    assert "us/statutes/42/1437l.yaml" in err and "us/statutes/42/empty.yaml" in err
    one = ["--allow-uncited", "us/statutes/42/1437l.yaml"]
    assert landed.main([*base_argv, *one]) == 1
    assert "us/statutes/42/empty.yaml" in capsys.readouterr().err
    both = [*one, "--allow-uncited", "us/statutes/42/empty.yaml"]
    assert landed.main([*base_argv, *both]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["accepted_uncited"] == [
        "us/statutes/42/1437l.yaml",
        "us/statutes/42/empty.yaml",
    ]
    # 1437l has no field; empty.yaml has `corpus_citation_paths: []` only.
    assert summary["counts"]["modules_none"] == 1
    assert summary["counts"]["modules_plural"] == 2
    # A name that is not an uncited module is refused, not ignored.
    wrong = [*both, "--allow-uncited", "us/regulation/7/273/9/d.yaml"]
    assert landed.main([*base_argv, *wrong]) == 1
    assert "names no uncited module" in capsys.readouterr().err


def test_a_module_file_that_is_not_a_regular_file_refuses_the_run(tmp_path, capsys):
    """Known-bad: the first head skipped such a file without a word."""

    import os

    repo = rulespec_repo(tmp_path, standard_files())
    (repo / "us/regulation/7/273/9/d.yaml").chmod(0o755)
    git(repo, "add", "-A")
    git(repo, "commit", "--quiet", "-m", "executable")
    argv = ["--rulespec", str(repo), "--ref", "main", "--dry-run"]
    assert landed.main(argv) == 1
    assert "has mode 100755, not a regular file" in capsys.readouterr().err
    (repo / "us/regulation/7/273/9/d.yaml").chmod(0o644)
    # Only modules by their format line are checked: a link (its blob is
    # the target path) and an executable that is not a module are skipped.
    os.symlink("d.yaml", repo / "us/regulation/7/273/9/e.yaml")
    tool = repo / "us/notes/run.yaml"
    tool.write_text("steps: []\n")
    tool.chmod(0o755)
    git(repo, "add", "-A")
    git(repo, "commit", "--quiet", "-m", "link")
    assert landed.main(argv) == 0
    counts = json.loads(capsys.readouterr().out)["counts"]
    # d, pipeline and a are modules; e (a link) and run (no format) are not.
    assert (counts["modules"], counts["yaml_files"]) == (3, 6)


def test_a_quoted_format_is_a_module(tmp_path, capsys):
    """Known-bad: ``format: "rulespec/v1"`` was not read as a module."""

    quoted = module("us/regulation/7/273/11").replace(
        "format: rulespec/v1", 'format: "rulespec/v1"'
    )
    single = module("us/regulation/7/273/12").replace(
        "format: rulespec/v1", "format: 'rulespec/v1'"
    )
    repo = rulespec_repo(tmp_path, {"us/a.yaml": quoted, "us/b.yaml": single})
    output = tmp_path / "landed.jsonl"
    argv = ["--rulespec", str(repo), "--ref", "main", "--output", str(output)]
    assert landed.main(argv) == 0
    capsys.readouterr()
    assert [json.loads(x)["citation"] for x in output.read_text().splitlines()] == [
        "us/regulation/7/273/11",
        "us/regulation/7/273/12",
    ]


def _dated(repo: Path, seconds: int, *argv: str) -> None:
    """Run git in ``repo`` with both commit times set to ``seconds``.

    The launch gets only the variables it needs, read by name, and a HOME of
    its own, so neither the user's git config nor the rest of the
    environment reaches it.
    """

    import os
    import subprocess

    home = repo.parent / "git-home"
    home.mkdir(exist_ok=True)
    stamp = f"{seconds} +0000"
    launch = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_COMMITTER_DATE": stamp,
        "GIT_AUTHOR_DATE": stamp,
    }
    subprocess.run(  # noqa: S603 - fixed argv in a test
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com",
         "-c", "commit.gpgsign=false", *argv],  # noqa: S607
        check=True, capture_output=True, env=launch,
    )  # fmt: skip


def test_each_line_has_the_time_its_module_last_landed(tmp_path, capsys, clock):
    """Known-bad: the first head gave every line the time of the ref, so
    every landing rewrote every line of the published list."""

    repo = rulespec_repo(tmp_path, standard_files())
    first = int(git(repo, "log", "-1", "--format=%ct"))
    new = repo / "us/regulation/7/273/13.yaml"
    new.write_text(module("us/regulation/7/273/13"))
    git(repo, "add", "-A")
    _dated(repo, first + 86400, "commit", "--quiet", "-m", "land 13")
    output = tmp_path / "landed.jsonl"
    argv = ["--rulespec", str(repo), "--ref", "main", "--output", str(output)]
    assert landed.main(argv) == 0
    capsys.readouterr()
    times = {
        json.loads(x)["citation"]: json.loads(x)["ended_utc"]
        for x in output.read_text().splitlines()
    }
    old = model.format_time(datetime.fromtimestamp(first, UTC))
    later = model.format_time(datetime.fromtimestamp(first + 86400, UTC))
    assert times.pop("us/regulation/7/273/13") == later
    assert set(times.values()) == {old}


# -------------------------------------------------------- third review


def test_landing_times_follow_merges_and_renames(tmp_path, capsys, monkeypatch):
    """A module that came in with a merge has the merge time (its landing on
    the first-parent line), not the time of the feature commit; a renamed
    module has the time of the rename. A ``log.showSignature`` in the
    repository's config changes nothing."""

    t0 = 1_780_000_000
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    git(repo, "init", "--quiet", "-b", "main")
    git(repo, "config", "log.showSignature", "true")
    (repo / "us").mkdir()
    (repo / "us/a.yaml").write_text(module("us/regulation/7/273/20"))
    git(repo, "add", "-A")
    _dated(repo, t0, "commit", "--quiet", "-m", "a")
    git(repo, "switch", "--quiet", "-c", "feature")
    (repo / "us/b.yaml").write_text(module("us/regulation/7/273/21"))
    git(repo, "add", "-A")
    _dated(repo, t0 + 100, "commit", "--quiet", "-m", "b on a branch")
    git(repo, "switch", "--quiet", "main")
    _dated(repo, t0 + 200, "merge", "--quiet", "--no-ff", "-m", "land b", "feature")
    _dated(repo, t0 + 300, "mv", "us/a.yaml", "us/c.yaml")
    _dated(repo, t0 + 300, "commit", "--quiet", "-m", "rename a to c")
    calls = []
    real = landed._git

    def spy(repo_path, *argv, **kwargs):
        calls.append((argv, kwargs.get("config", ())))
        return real(repo_path, *argv, **kwargs)

    monkeypatch.setattr(landed, "_git", spy)
    result = landed.landed(repo, "main")
    at = {n: model.format_time(datetime.fromtimestamp(t0 + n, UTC)) for n in (200, 300)}
    assert result["times"] == {
        "us/regulation/7/273/20": at[300],
        "us/regulation/7/273/21": at[200],
    }
    assert result["citations"]["us/regulation/7/273/20"] == ["us/c.yaml"]
    log = next((a, c) for a, c in calls if a[0] == "log")
    assert "--no-show-signature" in log[0] and "log.showSignature=false" in log[1]
    capsys.readouterr()


def test_a_block_style_format_is_a_module(tmp_path, capsys):
    """Known-bad: ``format:`` with its value on the next line was not read."""

    body = module("us/regulation/7/273/30")
    files = {
        "us/a.yaml": body.replace("format: rulespec/v1", "format:\n  rulespec/v1"),
        "us/b.yaml": module("us/regulation/7/273/31").replace(
            "format: rulespec/v1", "format: >-\n  rulespec/v1"
        ),
        "us/c.yaml": module("us/regulation/7/273/32").replace(
            "format: rulespec/v1", 'format:\n  "rulespec/v1"'
        ),
        "us/d.yaml": "format:\n  other/v1\nmodule: {}\n",
    }
    repo = rulespec_repo(tmp_path, files)
    result = landed.landed(repo, "main")
    assert sorted(result["citations"]) == [
        "us/regulation/7/273/30",
        "us/regulation/7/273/31",
        "us/regulation/7/273/32",
    ]
    assert result["counts"]["modules"] == 3
