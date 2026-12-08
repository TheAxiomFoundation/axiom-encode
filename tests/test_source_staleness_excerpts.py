"""Excerpt-drift report mode of ``check-source-staleness``.

Modules without a ``source_sha256`` pin are checked by their proof-atom
excerpts against the pinned release, with the validator's own excerpt test.
"""

import json
from pathlib import Path

import pytest

from axiom_encode.source_hash import (
    EXCERPT_FOUND,
    EXCERPT_NOT_FOUND,
    EXCERPT_UNRESOLVED,
    check_excerpt_drift,
    iter_scanned_modules_keep_going,
    nearest_source_text,
    run_check_source_staleness,
    source_text_sha256,
)
from tests.test_source_hash import (
    CITATION_PATH,
    _local_release,
    _write_corpus,
    _write_module,
)

CURRENT_TEXT = (
    "Eligibility exists when all of the following apply.\n"
    "Gross income does not exceed 200% of the poverty level.\n"
    "The household does not meet the basic test."
)


def _proof_rule(name: str, excerpt: str, citation_path: str = CITATION_PATH) -> str:
    quoted = json.dumps(excerpt)
    return (
        f"  - name: {name}\n"
        "    kind: parameter\n"
        "    dtype: Rate\n"
        "    metadata:\n"
        "      proof:\n"
        "        atoms:\n"
        "          - path: versions[0].formula\n"
        "            kind: parameter\n"
        "            source:\n"
        f"              corpus_citation_path: {citation_path}\n"
        f"              excerpt: {quoted}\n"
        "    versions:\n"
        "      - effective_from: '0001-01-01'\n"
        "        formula: '1.85'\n"
    )


def _write_unpinned_module(
    tmp_path: Path,
    rules: str,
    *,
    relative: str = "statutes/7/2014/e.yaml",
    extra_module: str = "",
) -> tuple[Path, Path]:
    """Write an unpinned module; returns (jurisdiction root, module path)."""
    pinned_template = _write_module(tmp_path, source_text_sha256(CURRENT_TEXT))
    root = pinned_template.parents[3]
    pinned_template.unlink()
    module_path = root / relative
    module_path.parent.mkdir(parents=True, exist_ok=True)
    module_path.write_text(
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        f"    corpus_citation_path: {CITATION_PATH}\n"
        f"{extra_module}"
        "rules:\n" + rules,
        encoding="utf-8",
    )
    return root, module_path


def _checks(root: Path, corpus_root: Path):
    scanned = [
        result.scanned
        for result in iter_scanned_modules_keep_going(root)
        if result.scanned is not None
    ]
    return check_excerpt_drift(scanned, _local_release(corpus_root))


def test_changed_number_is_not_found_with_nearest_current_text(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, module_path = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185% of the poverty level"),
    )

    [check] = _checks(root, corpus_root)

    assert check.module_path == module_path
    assert check.status == EXCERPT_NOT_FOUND
    assert check.rule == "limit"
    assert check.citation_path == CITATION_PATH
    assert check.nearest_text is not None
    assert "200%" in check.nearest_text
    assert "185%" not in check.nearest_text


def test_unchanged_excerpt_across_a_line_wrap_is_found(tmp_path):
    # The validator collapses a single line wrap to a space, so the report
    # does too: re-wrapped text is not drift.
    corpus_root = _write_corpus(
        tmp_path,
        body="Gross income does not exceed\n200% of the poverty level.",
    )
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross  income does not exceed 200% of the poverty level"),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_FOUND
    assert check.nearest_text is None


def test_excerpt_split_by_a_paragraph_gap_is_not_found(tmp_path):
    # A blank line is a boundary the validator's excerpt test does not
    # cross, so a re-segmentation into two paragraphs is reported.
    corpus_root = _write_corpus(
        tmp_path,
        body="Gross income does not exceed\n\n200% of the poverty level.",
    )
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 200% of the poverty level"),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_NOT_FOUND


def test_unresolvable_citation_path_has_its_own_status(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income", citation_path="us/statute/7/2014/z"),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_UNRESOLVED
    assert check.nearest_text is None
    assert check.resolution_error


def test_pinned_modules_are_left_to_the_hash_check(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185%"),
        extra_module=f"    source_sha256: {'0' * 64}\n",
    )

    assert _checks(root, corpus_root) == []


def test_nearest_source_text_is_bounded_and_deterministic():
    text = "Alpha beta. " + " ".join(f"w{index}" for index in range(200)) + "."
    nearest = nearest_source_text("w10 w11 w12", text)
    assert nearest is not None
    assert len(nearest.split()) <= 40
    assert nearest == nearest_source_text("w10 w11 w12", text)
    assert nearest_source_text("   ", text) is None


def _cli(root: Path, corpus_root: Path, *extra: str) -> int:
    return run_check_source_staleness(
        [
            "--rulespec-root",
            str(root),
            "--corpus-path",
            str(corpus_root),
            "--excerpts",
            *extra,
        ]
    )


def test_report_mode_exits_zero_with_findings_and_writes_json(tmp_path, capsys):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185% of the poverty level")
        + _proof_rule("basic", "The household does not meet the basic test"),
    )
    report_path = tmp_path / "report.json"

    assert _cli(root, corpus_root, "--report-json", str(report_path)) == 0

    output = capsys.readouterr().out
    assert "DRIFT statutes/7/2014/e.yaml us/statute/7/2014/e" in output
    assert "1 of 1 unpinned module(s) with excerpts" in output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "axiom.source_staleness.report/v1"
    assert report["summary"]["excerpts_by_status"] == {
        "found": 1,
        "not_found": 1,
        "unresolved": 0,
    }
    assert report["summary"]["unpinned_modules_with_drift"] == 1
    [finding] = report["excerpt_findings"]
    assert finding["module"] == "statutes/7/2014/e.yaml"
    assert finding["status"] == "not_found"
    assert "200%" in finding["nearest_text"]


def test_report_mode_strict_exits_one_on_findings(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185% of the poverty level"),
    )

    assert _cli(root, corpus_root, "--strict") == 1


def test_report_mode_strict_exits_zero_when_clean(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 200% of the poverty level"),
    )

    assert _cli(root, corpus_root, "--strict") == 0


def test_report_mode_keeps_going_past_a_refused_file(tmp_path, capsys):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185% of the poverty level"),
    )
    refused = root / "statutes" / "7" / "2014" / "retired.yaml"
    refused.write_text(
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        "    corpus_citation_paths: [us/statute/7/2014/e]\n",
        encoding="utf-8",
    )
    report_path = tmp_path / "report.json"

    assert _cli(root, corpus_root, "--report-json", str(report_path)) == 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["modules_refused_by_scan"] == 1
    assert report["scan_refusals"][0]["module"] == "statutes/7/2014/retired.yaml"
    assert report["summary"]["unpinned_modules_with_drift"] == 1
    assert "REFUSED statutes/7/2014/retired.yaml" in capsys.readouterr().out


@pytest.mark.parametrize("flag", [["--strict"], ["--report-json", "out.json"]])
def test_report_flags_require_excerpt_mode(tmp_path, flag):
    with pytest.raises(SystemExit) as excinfo:
        run_check_source_staleness(
            [
                "--rulespec-root",
                str(tmp_path),
                "--corpus-path",
                str(tmp_path),
                *flag,
            ]
        )
    assert excinfo.value.code == 2


def test_report_mode_binds_with_a_verification_only_public_key(tmp_path, monkeypatch):
    from axiom_encode import signing_broker
    from tests.release_object_fixtures import TEST_RELEASE_PUBLIC_KEY

    # No broker: the release must verify through the given public key alone.
    monkeypatch.setattr(signing_broker, "_active_broker", None)
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185% of the poverty level"),
    )

    assert (
        _cli(
            root,
            corpus_root,
            "--strict",
            "--corpus-release-public-key",
            TEST_RELEASE_PUBLIC_KEY,
        )
        == 1
    )


def test_report_mode_rejects_a_malformed_public_key(tmp_path, capsys):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(tmp_path, _proof_rule("limit", "Gross income"))

    assert _cli(root, corpus_root, "--corpus-release-public-key", "not-base64") == 2
    assert "ERROR corpus release key" in capsys.readouterr().out


def test_retired_key_requires_a_current_key(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        _cli(
            tmp_path,
            tmp_path,
            "--corpus-release-retired-public-key",
            "AAAA",
        )
    assert excinfo.value.code == 2
