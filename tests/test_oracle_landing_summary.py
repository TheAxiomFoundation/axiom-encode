"""Tests for the report-only oracle classification summary of one landing."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.oracles.policyengine import landing_summary
from axiom_encode.oracles.policyengine.landing_summary import (
    COMPARABLE_TESTED,
    COMPARABLE_UNTESTED,
    SCHEMA,
    LandingSummaryError,
    build_landing_summary,
    changed_paths_from_git,
    format_landing_summary,
    landing_modules,
    main,
    module_path_for,
    summarize_landing,
)

MODULE = "uk/statutes/ukpga/9999/1/1.yaml"
OTHER_MODULE = "uk/statutes/ukpga/9999/1/2.yaml"
UNMAPPED_ID = "uk:statutes/ukpga/9999/1/1#landing_summary_unmapped_output"
OTHER_ID = "uk:statutes/ukpga/9999/1/2#landing_summary_second_output"


def _item(file: str, status: str, *, tested: bool = False) -> dict:
    return {"file": file, "status": status, "tested": tested}


# --- which paths are modules ------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("us-vt/policies/dcf/block-1.yaml", "us-vt/policies/dcf/block-1.yaml"),
        ("us-vt/policies/dcf/block-1.test.yaml", "us-vt/policies/dcf/block-1.yaml"),
        ("us-vt/policies/dcf/block-1.yml", "us-vt/policies/dcf/block-1.yml"),
        ("uk/statutes/ukpga/1/1.yaml", "uk/statutes/ukpga/1/1.yaml"),
        ("bulk/worklist.yaml", None),
        ("docs/x.yaml", None),
        ("us-vt/_axiom/x.yaml", None),
        ("US/statutes/x.yaml", None),
        ("programs/us-az/snap/fy-2026.yaml", "programs/us-az/snap/fy-2026.yaml"),
        ("  us/statutes/7/2014.yaml\n", "us/statutes/7/2014.yaml"),
        ("oracle-coverage-pending.yaml", None),
        ("known-validation-gaps.yaml", None),
        (".axiom/encoding-manifests/us-vt/policies/dcf/block-1.json", None),
        (".axiom/index/x.yaml", None),
        ("us-vt/.hidden/x.yaml", None),
        (".github/workflows/repository-checks.yml", None),
        ("us-vt/policies/dcf/README.md", None),
        ("", None),
    ],
)
def test_module_path_for(path, expected):
    assert module_path_for(path) == expected


@pytest.mark.parametrize("path", ["/etc/x.yaml", "us/../../x.yaml", "../x/y.yaml"])
def test_module_path_for_refuses_paths_outside_the_checkout(path):
    with pytest.raises(LandingSummaryError):
        module_path_for(path)


def test_landing_modules_maps_tests_dedupes_and_skips_missing(tmp_path):
    (tmp_path / "us-vt/policies").mkdir(parents=True)
    (tmp_path / "us-vt/policies/a.yaml").write_text("format: rulespec/v1\n")
    paths = [
        "us-vt/policies/a.test.yaml",
        "us-vt/policies/a.yaml",
        "us-vt/policies/gone.test.yaml",
        "oracle-coverage-pending.yaml",
    ]
    assert landing_modules(tmp_path, paths) == ["us-vt/policies/a.yaml"]
    with pytest.raises(LandingSummaryError, match="gone.test.yaml"):
        landing_modules(tmp_path, paths, strict=True)


# --- counting ---------------------------------------------------------------


def test_summarize_counts_only_the_landing_modules():
    report = {
        "items": [
            _item("a.yaml", "pending_classification", tested=True),
            _item("a.yaml", "pending_classification"),
            _item("a.yaml", "known_not_comparable", tested=True),
            _item("b.yaml", "comparable", tested=True),
            _item("b.yaml", "comparable"),
            _item("b.yaml", "unmapped"),
            _item("c.yaml", "incomplete_comparable"),
            _item("not-in-landing.yaml", "comparable", tested=True),
            _item("not-in-landing.yaml", "unmapped"),
        ]
    }
    summary = summarize_landing(report, ["b.yaml", "a.yaml", "c.yaml", "empty.yaml"])

    assert summary["schema"] == SCHEMA
    assert summary["comparison_executed"] is False
    assert summary["module_count"] == 4
    assert summary["output_count"] == 7
    assert summary["classes"] == {
        COMPARABLE_TESTED: 1,
        COMPARABLE_UNTESTED: 1,
        "pending_classification": 2,
        "known_not_comparable": 1,
        "unmapped": 1,
        "incomplete_comparable": 1,
    }
    assert summary["modules_without_outputs"] == ["empty.yaml"]
    assert summary["modules_with_comparable_output"] == 1
    assert [row["file"] for row in summary["modules"]] == [
        "a.yaml",
        "b.yaml",
        "c.yaml",
        "empty.yaml",
    ]
    assert summary["modules"][0]["outputs"] == 3
    assert summary["modules"][0]["classes"]["pending_classification"] == 2


def test_summarize_all_pending_landing_reports_zero_comparable():
    """The case this report exists for: the gate passes, nothing is comparable."""
    report = {
        "items": [
            _item("a.yaml", "pending_classification", tested=True),
            _item("b.yaml", "known_not_comparable", tested=True),
        ]
    }
    summary = summarize_landing(report, ["a.yaml", "b.yaml"])
    assert summary["classes"][COMPARABLE_TESTED] == 0
    assert summary["classes"][COMPARABLE_UNTESTED] == 0
    assert summary["modules_with_comparable_output"] == 0
    text = format_landing_summary({**summary, "root": "/x/rulespec-us"})
    assert "no PolicyEngine comparison was run" in text
    assert "Modules with at least one output that could be compared: 0 of 2" in text
    assert "compared (not compared here)" in text


def test_summarize_empty_landing():
    summary = summarize_landing({"items": [_item("a.yaml", "unmapped")]}, [])
    assert summary["module_count"] == 0
    assert summary["output_count"] == 0
    assert set(summary["classes"].values()) == {0}
    text = format_landing_summary({**summary, "root": "/x/rulespec-us"})
    assert "No RuleSpec module is part of this landing." in text


_STATUSES = st.sampled_from(
    [
        "comparable",
        "known_not_comparable",
        "pending_classification",
        "unmapped",
        "incomplete_comparable",
        "a_future_status",
    ]
)
_FILES = st.sampled_from(["a.yaml", "b.yaml", "c.yaml", "d.yaml"])


@settings(max_examples=200, deadline=None)
@given(
    items=st.lists(
        st.builds(
            lambda file, status, tested: _item(file, status, tested=tested),
            _FILES,
            _STATUSES,
            st.booleans(),
        ),
        max_size=40,
    ),
    modules=st.lists(_FILES, max_size=6),
)
def test_property_counts_partition_the_landing_outputs(items, modules):
    summary = summarize_landing({"items": items}, modules)
    wanted = set(modules)
    in_landing = [item for item in items if item["file"] in wanted]

    assert summary["output_count"] == len(in_landing)
    assert sum(summary["classes"].values()) == len(in_landing)
    assert sum(row["outputs"] for row in summary["modules"]) == len(in_landing)
    assert summary["module_count"] == len(wanted)
    for row in summary["modules"]:
        assert sum(row["classes"].values()) == row["outputs"]
    comparable = [item for item in in_landing if item["status"] == "comparable"]
    assert summary["classes"][COMPARABLE_TESTED] == sum(
        1 for item in comparable if item["tested"]
    )
    assert summary["classes"][COMPARABLE_UNTESTED] == sum(
        1 for item in comparable if not item["tested"]
    )
    assert summary["modules_with_comparable_output"] == len(
        {item["file"] for item in comparable}
    )
    assert summary["classes"].get("a_future_status", 0) == sum(
        1 for item in in_landing if item["status"] == "a_future_status"
    )


# --- real classifier over a checkout -----------------------------------------


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _module_text(rule_name: str) -> str:
    return f"""format: rulespec/v1
rules:
  - name: {rule_name}
    kind: derived
    versions:
      - effective_from: '2025-01-01'
        formula: some_input
"""


def _checkout(tmp_path: Path) -> Path:
    """A rulespec-uk checkout: one declared-pending output, one undeclared."""
    root = tmp_path / "rulespec-uk"
    _write(root / MODULE, _module_text("landing_summary_unmapped_output"))
    _write(root / OTHER_MODULE, _module_text("landing_summary_second_output"))
    _write(
        root / "oracle-coverage-pending.yaml",
        f"""version: 1
entries:
  - legal_id: {UNMAPPED_ID}
    source: bulk
    since: 2026-07-07
""",
    )
    return root


def test_build_uses_the_real_classifier_and_the_pending_file(tmp_path):
    root = _checkout(tmp_path)
    summary = build_landing_summary(root, changed_paths=[MODULE, OTHER_MODULE])
    assert summary["root"] == str(root.resolve())
    assert summary["module_count"] == 2
    assert summary["output_count"] == 2
    assert summary["classes"]["pending_classification"] == 1
    assert summary["classes"]["unmapped"] == 1
    assert summary["base"] is None and summary["head"] is None

    only_first = build_landing_summary(root, changed_paths=[MODULE])
    assert only_first["output_count"] == 1
    assert only_first["classes"]["pending_classification"] == 1
    assert only_first["classes"]["unmapped"] == 0


def test_build_refuses_wrong_inputs(tmp_path):
    root = _checkout(tmp_path)
    with pytest.raises(LandingSummaryError, match="exactly one"):
        build_landing_summary(root)
    with pytest.raises(LandingSummaryError, match="exactly one"):
        build_landing_summary(root, base="HEAD", changed_paths=[MODULE])
    with pytest.raises(LandingSummaryError, match="canonical"):
        build_landing_summary(tmp_path, changed_paths=[MODULE])
    with pytest.raises(LandingSummaryError, match="canonical"):
        build_landing_summary(tmp_path / "rulespec-zz-missing", changed_paths=[MODULE])
    with pytest.raises(LandingSummaryError, match="no RuleSpec module"):
        build_landing_summary(root, changed_paths=["uk/statutes/none.yaml"])


def test_build_reports_a_broken_pending_file(tmp_path):
    root = _checkout(tmp_path)
    _write(root / "oracle-coverage-pending.yaml", "version: 99\nentries: []\n")
    with pytest.raises(LandingSummaryError, match="oracle-coverage-pending"):
        build_landing_summary(root, changed_paths=[MODULE])


# --- git selection -----------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.invalid",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.invalid",
        }
    )
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


def _git_checkout(tmp_path: Path) -> tuple[Path, str]:
    """Main holds one module; the landing branch adds one and edits a test.

    Main then moves on with an unrelated module, which the landing must not
    count.
    """
    root = tmp_path / "rulespec-uk"
    _write(root / MODULE, _module_text("landing_summary_unmapped_output"))
    _write(root / "uk/statutes/ukpga/9999/1/old.yaml", _module_text("old_output"))
    _write(root / "uk/statutes/ukpga/9999/1/base.yaml", _module_text("base_output"))
    _write(root / "uk/statutes/ukpga/9999/1/kept.yaml", _module_text("kept_output"))
    _write(root / "uk/statutes/ukpga/9999/1/kept.test.yaml", "[]\n")
    _write(root / "oracle-coverage-pending.yaml", "version: 1\nentries: []\n")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    _git(root, "checkout", "-q", "-b", "landing")
    _write(root / OTHER_MODULE, _module_text("landing_summary_second_output"))
    _write(root / "uk/statutes/ukpga/9999/1/1.test.yaml", "[]\n")
    _git(root, "rm", "-q", "uk/statutes/ukpga/9999/1/old.yaml")
    _git(root, "rm", "-q", "uk/statutes/ukpga/9999/1/kept.test.yaml")
    _write(
        root / "oracle-coverage-pending.yaml",
        f"""version: 1
entries:
  - legal_id: {OTHER_ID}
    source: bulk
    since: 2026-07-07
""",
    )
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "landing")
    _git(root, "checkout", "-q", "main")
    _write(root / "uk/statutes/ukpga/9999/1/later.yaml", _module_text("later_output"))
    # Main also edits an existing module: a diff from main's tip, not from the
    # merge base, would count it as part of the landing.
    _write(root / "uk/statutes/ukpga/9999/1/base.yaml", _module_text("base_v2"))
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "main moves on")
    _git(root, "checkout", "-q", "landing")
    return root, _git(root, "rev-parse", "HEAD")


def test_changed_paths_from_git_start_at_the_merge_base(tmp_path):
    root, head = _git_checkout(tmp_path)
    paths, merge_base, reported_head = changed_paths_from_git(root, "main")
    assert reported_head == head
    assert merge_base == _git(root, "merge-base", "main", "HEAD")
    assert sorted(paths) == [
        "oracle-coverage-pending.yaml",
        "uk/statutes/ukpga/9999/1/1.test.yaml",
        OTHER_MODULE,
        "uk/statutes/ukpga/9999/1/kept.test.yaml",
        "uk/statutes/ukpga/9999/1/old.yaml",
    ]


def test_git_selection_ignores_caller_git_environment(tmp_path, monkeypatch):
    root, head = _git_checkout(tmp_path)
    other = tmp_path / "elsewhere"
    other.mkdir()
    _git(other, "init", "-q", "-b", "main")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    _, _, reported_head = changed_paths_from_git(root, "main")
    assert reported_head == head


def test_build_from_git_base(tmp_path):
    root, head = _git_checkout(tmp_path)
    summary = build_landing_summary(root, base="main")
    assert summary["head"] == head
    assert summary["base"] == _git(root, "merge-base", "main", "HEAD")
    assert summary["worktree_clean"] is True
    # The deleted companion test brings its module in; the deleted module and
    # main's later edits stay out.
    assert [row["file"] for row in summary["modules"]] == [
        MODULE,
        OTHER_MODULE,
        "uk/statutes/ukpga/9999/1/kept.yaml",
    ]
    assert summary["modules_not_classified"] == []
    assert summary["classes"]["unmapped"] == 2
    assert summary["classes"]["pending_classification"] == 1

    # A tracked, uncommitted edit makes the tree dirty; so does an untracked file.
    _write(root / MODULE, _module_text("landing_summary_unmapped_output") + "\n")
    dirty = build_landing_summary(root, base="main")
    assert dirty["worktree_clean"] is False
    text = format_landing_summary(dirty)
    assert "working tree differs" in text
    assert "uncommitted modules are not counted" in text
    _git(root, "checkout", "-q", "--", MODULE)
    assert build_landing_summary(root, base="main")["worktree_clean"] is True
    _write(root / "uk/statutes/ukpga/9999/1/untracked.yaml", _module_text("x"))
    assert build_landing_summary(root, base="main")["worktree_clean"] is False


def test_empty_landing_from_git_says_so(tmp_path):
    root, _ = _git_checkout(tmp_path)
    summary = build_landing_summary(root, base="HEAD")
    assert summary["module_count"] == 0
    assert "No RuleSpec module is part of this landing." in format_landing_summary(
        summary
    )


def test_module_with_rules_but_no_classified_output_is_named(tmp_path):
    """The classifier keeps one file per legal ID; the other must not look empty."""
    root = _checkout(tmp_path)
    twin = MODULE[: -len(".yaml")] + ".yml"
    _write(root / twin, _module_text("landing_summary_unmapped_output"))
    _write(root / "uk/statutes/ukpga/9999/1/norules.yaml", "format: rulespec/v1\n")
    summary = build_landing_summary(
        root,
        changed_paths=[MODULE, twin, "uk/statutes/ukpga/9999/1/norules.yaml"],
    )
    assert summary["output_count"] == 1
    assert len(summary["modules_without_outputs"]) == 2
    assert len(summary["modules_not_classified"]) == 1
    assert summary["modules_not_classified"][0] in {MODULE, twin}
    assert "Warning: not classified" in format_landing_summary(summary)


def test_git_errors_are_input_errors(tmp_path):
    root, _ = _git_checkout(tmp_path)
    with pytest.raises(LandingSummaryError, match="git"):
        changed_paths_from_git(root, "no-such-ref")
    _git(root, "checkout", "-q", "--orphan", "unrelated")
    _git(root, "commit", "-q", "--allow-empty", "-m", "unrelated")
    _git(root, "checkout", "-q", "-f", "landing")
    with pytest.raises(LandingSummaryError, match="no common commit"):
        changed_paths_from_git(root, "unrelated")
    with pytest.raises(LandingSummaryError, match="must not start"):
        changed_paths_from_git(root, "--output=/tmp/x")
    nested = root / "uk"
    with pytest.raises(LandingSummaryError, match="top of its git checkout"):
        changed_paths_from_git(nested, "main")


# --- command -------------------------------------------------------------------


def test_main_never_fails_on_a_classification(tmp_path, capsys):
    root = _checkout(tmp_path)
    listing = tmp_path / "files.txt"
    listing.write_text(f"{MODULE}\n{OTHER_MODULE}\n\n", encoding="utf-8")

    assert main(["--root", str(root), "--files-from", str(listing)]) == 0
    text = capsys.readouterr().out
    assert "report only; no PolicyEngine comparison was run" in text
    assert "  unmapped: 1" in text
    assert "pending classification (declared debt): 1" in text

    assert main(["--root", str(root), "--files-from", str(listing), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == SCHEMA
    assert payload["comparison_executed"] is False
    assert payload["classes"]["unmapped"] == 1


def test_main_input_errors_exit_2(tmp_path, capsys):
    root = _checkout(tmp_path)
    missing = tmp_path / "missing.txt"
    assert main(["--root", str(root), "--files-from", str(missing)]) == 2
    assert "Cannot read --files-from" in capsys.readouterr().err
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"\xff\xfe\n")
    assert main(["--root", str(root), "--files-from", str(binary)]) == 2
    assert "Cannot read --files-from" in capsys.readouterr().err
    assert main(["--root", str(root), "--base", "main"]) == 2
    assert "oracle landing summary error" in capsys.readouterr().err
    with pytest.raises(SystemExit) as usage:
        main(["--root", str(root)])
    assert usage.value.code == 2


def test_module_runs_as_a_script(tmp_path):
    root = _checkout(tmp_path)
    listing = tmp_path / "files.txt"
    listing.write_text(f"{MODULE}\n", encoding="utf-8")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            landing_summary.__name__,
            "--root",
            str(root),
            "--files-from",
            str(listing),
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)["output_count"] == 1
