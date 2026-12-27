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
    if plural is not None:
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
    # An empty plural field is no field: us-nh/manual/a.yaml is singular.
    assert (counts["modules_singular"], counts["modules_plural"]) == (2, 1)
    assert "modules_both" not in counts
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
