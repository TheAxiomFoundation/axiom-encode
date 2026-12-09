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
    NearestTextIndex,
    check_excerpt_drift,
    excerpt_loose_match,
    iter_scanned_modules_keep_going,
    nearest_source_text,
    run_check_source_staleness,
    source_text_sha256,
)
from axiom_encode.source_numbers import (
    SourceNumberIndex,
    compare_excerpt_numbers,
    number_tokens,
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
    assert "NUMBER statutes/7/2014/e.yaml us/statute/7/2014/e" in output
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


def test_changed_number_sets_number_changed(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185% of the poverty level"),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_NOT_FOUND
    assert check.number_changed is True
    assert check.loose_match is False


def test_same_numbers_with_different_words_is_not_number_changed(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 200% of the median wage"),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_NOT_FOUND
    assert check.number_changed is False


@pytest.mark.parametrize(
    ("excerpt", "expected"),
    [
        ("the household\u2019s income is counted", True),
        ("The Household's Income Is Counted", True),
        ("the household's income ... before the deduction", True),
        ("\u201cthe household's income is counted\u201d.", True),
        ("the household's income is excluded", False),
        ("before the deduction ... the household's income", False),
    ],
)
def test_excerpt_loose_match_separates_quoting_from_missing_text(excerpt, expected):
    source = "Then the household's income is counted\n\nbefore the deduction applies."
    assert excerpt_loose_match(excerpt, source) is expected


def test_quoting_difference_is_not_found_with_loose_match(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("basic", "the household ... does not meet the BASIC test"),
    )

    [check] = _checks(root, corpus_root)

    # The validator's verdict is unchanged; the flag only labels it.
    assert check.status == EXCERPT_NOT_FOUND
    assert check.loose_match is True
    assert check.number_changed is False


def test_found_excerpt_reports_a_later_limit_with_the_same_words(tmp_path):
    corpus_root = _write_corpus(
        tmp_path,
        body=(
            "Before March 2026, gross income does not exceed 185% of the poverty "
            "level. From March 2026, gross income does not exceed 200% of the "
            "poverty level."
        ),
    )
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "gross income does not exceed 185% of the poverty level"),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_FOUND
    assert check.other_amounts == (("185%", "200%"),)


def test_found_excerpt_without_a_variant_has_no_other_number(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 200% of the poverty level"),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_FOUND
    assert check.other_amounts == ()
    assert check.following_number is None


def test_excerpt_that_stops_before_the_number_reports_the_following_number(
    tmp_path,
):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path, _proof_rule("limit", "Gross income does not exceed")
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_FOUND
    assert check.following_number == "200%"


def test_nearest_text_uses_a_window_inside_a_long_sentence():
    filler = " ".join(f"filler{index}" for index in range(60))
    text = f"{filler} gross income does not exceed 200% of the poverty level {filler}."
    nearest = nearest_source_text(
        "gross income does not exceed 185% of the poverty level", text
    )
    assert nearest is not None
    assert "200%" in nearest
    assert len(nearest.split()) <= 12


def test_nearest_text_with_a_cached_index_matches_uncached():
    excerpt = "Gross income does not exceed 185% of the poverty level"
    assert nearest_source_text(
        excerpt, CURRENT_TEXT, index=NearestTextIndex.from_text(CURRENT_TEXT)
    ) == nearest_source_text(excerpt, CURRENT_TEXT)


def test_strict_counts_a_scan_refusal_as_a_finding(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 200% of the poverty level"),
    )
    (root / "statutes" / "7" / "2014" / "retired.yaml").write_text(
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        "    corpus_citation_paths: [us/statute/7/2014/e]\n",
        encoding="utf-8",
    )

    assert _cli(root, corpus_root) == 0
    assert _cli(root, corpus_root, "--strict") == 1


def test_report_json_keeps_unresolved_and_number_changed_rows(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule("limit", "Gross income does not exceed 185% of the poverty level")
        + _proof_rule("gone", "Gross income", citation_path="us/statute/7/2014/z"),
    )
    report_path = tmp_path / "report.json"

    assert _cli(root, corpus_root, "--report-json", str(report_path)) == 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    by_rule = {finding["rule"]: finding for finding in report["excerpt_findings"]}
    assert by_rule["gone"]["status"] == "unresolved"
    assert by_rule["gone"]["resolution_error"]
    assert by_rule["limit"]["number_changed"] is True
    summary = report["summary"]
    assert summary["excerpts_by_status"]["unresolved"] == 1
    assert summary["not_found_number_changed"] == 1
    assert summary["unpinned_modules_with_number_changed"] == 1
    assert summary["unpinned_modules_with_unresolved"] == 1


def _numbers(excerpt: str, source: str):
    return compare_excerpt_numbers(excerpt, SourceNumberIndex([source]))


# (excerpt, source, changed, low_confidence). Each pair runs in both
# directions below; a locator change must never flag either way.
NUMBER_CASES = [
    # A changed amount, as a percent sign, the word "percent", or money.
    (
        "Gross income does not exceed 185% of the poverty level",
        "Gross income does not exceed 200% of the poverty level",
        True,
        False,
    ),
    (
        "Gross income does not exceed 185% of the poverty level",
        "Gross income does not exceed 200 percent of the poverty level",
        True,
        False,
    ),
    (
        "The asset limit is $6,000 for a needs group of two",
        "The asset limit is $3,000 for a needs group of two",
        True,
        False,
    ),
    # A leading label the source prints elsewhere.
    (
        "MSA: The personal needs allowance is $132.",
        "The personal needs allowance is $104.",
        True,
        False,
    ),
    # PDF line numbers inside the source sentence.
    (
        "married taxpayer filing a separate return, $15,000.00",
        "married taxpayer filing a 219 separate return, $12,000.00",
        True,
        False,
    ),
    # A "..." gap: flagged, at low confidence.
    (
        "Gross income ... does not exceed 185% of the poverty level",
        "Gross income for the unit does not exceed 200% of the poverty level",
        True,
        True,
    ),
    # Locators and dates are never compared.
    (
        "as defined in 7 CFR 273.9 for the household",
        "as defined in 7 CFR 273.10 for the household",
        False,
        False,
    ),
    (
        "(1) the household must report income",
        "(2) the household must report income",
        False,
        False,
    ),
    (
        "subject to the limits of section 3211(a) of the code",
        "subject to the limits of section 3201(a) of the code",
        False,
        False,
    ),
    (
        "on or after January 1, 2026 the amount applies",
        "on or after January 1, 2018 the amount applies",
        False,
        False,
    ),
    (
        "headings 9903.01.34 and 9903.02.01 apply to goods",
        "headings 9903.01.35 and 9903.02.01 apply to goods",
        False,
        False,
    ),
    # Same amounts, different words: nothing aligns.
    (
        "Gross income does not exceed 200% of the median wage",
        "Gross income does not exceed 200% of the poverty level",
        False,
        False,
    ),
]


@pytest.mark.parametrize(("excerpt", "source", "changed", "low"), NUMBER_CASES)
@pytest.mark.parametrize("swap", [False, True])
def test_typed_number_comparison(excerpt, source, changed, low, swap):
    if swap:
        excerpt, source = source, excerpt
        # A "..." gap only exists on the excerpt side; the swapped excerpt's
        # words are not contiguous in the swapped source. A label on the
        # source side does not stop the alignment.
        if "..." in source:
            changed, low = False, False
    result = _numbers(excerpt, source)
    assert (result.changed, result.low_confidence) == (changed, low)


@pytest.mark.parametrize(
    "source",
    [
        "the allowance1 is $132 per month",
        "the allowance is 1 $132 per month",
        "the allowance is $132.00 per month",
        "the allowance is $ 132 per month.",
    ],
)
def test_footnote_marks_and_formatting_are_not_a_number_change(source):
    assert _numbers("the allowance is $132 per month", source).changed is False


def test_number_changes_pair_the_printed_amounts():
    result = _numbers(
        "The asset limit is $6,000 for a needs group of two",
        "The asset limit is $3,000 for a needs group of two",
    )
    assert result.changes == (("$6,000", "$3,000"),)


def test_an_alignment_that_repeats_the_amount_wins():
    source = (
        "The asset limit is $3,000 for a needs group of two. "
        "The asset limit is $6,000 for a needs group of two."
    )
    assert (
        _numbers("The asset limit is $6,000 for a needs group of two", source).changed
        is False
    )


def test_low_confidence_flag_is_reported_separately(tmp_path):
    corpus_root = _write_corpus(tmp_path, body=CURRENT_TEXT)
    root, _ = _write_unpinned_module(
        tmp_path,
        _proof_rule(
            "limit", "Gross income ... does not exceed 185% of the poverty level"
        ),
    )

    [check] = _checks(root, corpus_root)

    assert check.status == EXCERPT_NOT_FOUND
    assert check.number_changed is False
    assert check.number_changed_low_confidence is True
    assert check.number_changes == (("185%", "200%"),)


@pytest.mark.parametrize(
    ("excerpt", "expected"),
    [
        (f"the household{mark}s income is counted", True)
        for mark in "\u2018\u2019\u201a\u201b"
    ]
    + [
        (f"{open_}the household's income is counted{close}", True)
        for open_, close in (("\u201c", "\u201d"), ("\u201e", "\u201f"))
    ],
)
def test_every_quote_form_is_a_loose_match(excerpt, expected):
    source = "Then the household's income is counted before the deduction."
    assert excerpt_loose_match(excerpt, source) is expected


def test_nearest_text_search_is_bounded_on_a_long_paragraph():
    import time

    words = [f"w{index % 997}" for index in range(30_000)]
    words[15_000:15_009] = "gross income does not exceed 200% of the level".split()
    text = " ".join(words)
    index = NearestTextIndex.from_text(text)
    started = time.perf_counter()
    nearest = nearest_source_text(
        "gross income does not exceed 185% of the level", text, index=index
    )
    assert time.perf_counter() - started < 2.0
    assert nearest is not None and "200%" in nearest


# Shapes of the triaged report mismatches (synthetic text, same structure).


def test_bare_table_cells_compare_with_money_amounts():
    source = (
        "Number of persons | Monthly grant\n"
        "1 .......... | $ 410\n"
        "2 .......... | 620\n"
        "3 .......... | 755\n"
        "Grant for two persons in the home | 620"
    )
    assert _numbers("Monthly grant: 1 $410; 2 $620; 3 $755", source).changed is False
    assert _numbers("Grant for two persons in the home $620", source).changed is False
    changed = _numbers("Grant for two persons in the home $640", source)
    assert changed.changed is True
    assert changed.changes == (("$640", "620"),)


def test_semicolon_joined_excerpt_is_checked_piece_by_piece():
    source = (
        "Over $10,000 but not over $40,000 | $210 plus 2.5% of excess over $10,000 "
        "| Over $40,000 | $960 plus 2.9% of excess over $40,000"
    )
    joined = (
        "$210 plus 2.5% of excess over $10,000; $960 plus 2.9% of excess over $40,000"
    )
    assert _numbers(joined, source).changed is False
    result = _numbers(
        "$210 plus 2.5% of excess over $10,000; $960 plus 3.1% of excess over $40,000",
        source,
    )
    assert result.changed is True
    assert result.changes == (("3.1%", "2.9%"),)


def test_semicolon_joined_table_blocks_do_not_borrow_the_next_cell():
    source = (
        "Maximum care payment $ 410 (I) $ 820 (C) $ 410 (I) $ 820 (C) "
        "Federal benefit share $ 190.20 (I) $ 380.40 (C)"
    )
    excerpt = "Maximum care payment $410 (I) $820 (C); $190.20 (I) $380.40 (C)"
    assert _numbers(excerpt, source).changed is False


@pytest.mark.parametrize(
    "text",
    ["Fee Level 6 (L6)", "FEE LEVEL 7 (L7)", "Code U-5", "class B-2", "Tier 3"],
)
def test_label_and_code_digits_are_not_amounts(text):
    assert all(
        token.kind not in {"money", "percent", "quantity"}
        for token in number_tokens(text)
    )


def test_fee_level_labels_are_not_compared():
    source = "Family Size Fee Level 1 (L1) Income Maximum Fee Level 2 (L2)"
    excerpt = "Family Size ... Fee Level 6 (L6) ... FEE LEVEL 7 (L7)"
    assert _numbers(excerpt, source).changed is False


def test_any_occurrence_with_the_amount_wins_over_an_earlier_one():
    source = (
        "1. A single person whose income is less than $9,100 for taxable years "
        "before the change. 2. A single person whose income is less than $9,400 "
        "for taxable years after the change."
    )
    excerpt = "A single person whose income is less than $9,400 for taxable years"
    assert _numbers(excerpt, source).changed is False


def test_gap_pieces_are_not_tied_to_the_first_occurrence_of_their_words():
    source = (
        "(1) disregard a difference not less than $15 in duty; and "
        "(2) admit articles free of duty when the value is not less than "
        "(A) $90 for gifts, or (B) $180 for returning residents."
    )
    excerpt = "not less than (A) $90 ... (B) $180 for returning residents"
    assert _numbers(excerpt, source).changed is False


def test_a_changed_amount_is_absent_from_every_occurrence():
    source = (
        "The standard is $500 for one person. Later: The standard is $520 "
        "for one person."
    )
    result = _numbers("The standard is $540 for one person", source)
    assert result.changed is True
    assert result.changes == (("$540", "$500"),)


def test_alignment_does_not_cross_table_columns():
    source = (
        "Family Size 100% Guideline 85% Median 1 $1,010.00 $3,600.00 "
        "2 $1,360.00 $4,700.00 8 $3,460.00 $9,600.00 "
        "Each Additional person $350.00 $210.00"
    )
    result = _numbers(
        "Family Size ... 8 $3,990.00; Each Additional person $405.00", source
    )
    assert result.changed is True
    assert result.low_confidence is True
    assert result.changes == (("$405.00", "$350.00"),)


def test_edge_readings_take_only_the_adjacent_column():
    index = SourceNumberIndex(
        ["Size $3,460.00 $9,600.00 Each Additional person $350.00 $210.00 end"]
    )
    [(segment, start)] = list(index.occurrences(("each", "additional", "person")))
    after = index.gap_amounts(segment, start, 2, 3)
    before = index.gap_amounts(segment, start, -1, 3)
    assert [token.text for token in after] == ["$350.00"]
    assert [token.text for token in before] == ["$9,600.00"]


@pytest.mark.parametrize(
    ("excerpt", "source", "change"),
    [
        # The old amount is still another household size's value.
        (
            "The personal needs allowance is $140",
            "The personal needs allowance is $110. A household of two gets $140.",
            ("$140", "$110"),
        ),
        # The old percent survives in a history sentence.
        (
            "Gross income does not exceed 185% of the poverty level",
            "Gross income does not exceed 200% of the poverty level. "
            "Before March the limit was 185%.",
            ("185%", "200%"),
        ),
        # The old gross limit equals another limit in the same unit.
        (
            "The gross income limit is 130% of poverty",
            "The gross income limit is 165% of poverty. "
            "The net income limit is 130% of poverty.",
            ("130%", "165%"),
        ),
    ],
)
def test_an_amount_printed_elsewhere_in_the_unit_does_not_hide_a_change(
    excerpt, source, change
):
    result = _numbers(excerpt, source)
    assert result.changed is True
    assert result.changes == (change,)


def test_trailing_amounts_are_read_in_order():
    source = "Maximum care payment $ 410 (I) $ 820 (C) then more text"
    assert _numbers("Maximum care payment $410 (I) $820 (C)", source).changed is False
    result = _numbers("Maximum care payment $410 (I) $860 (C)", source)
    assert result.changes == (("$860", "$ 820"),)


def test_a_year_is_a_locator_not_an_amount():
    assert [token.kind for token in number_tokens("for 2026 only")] == [
        "word",
        "locator",
        "word",
    ]
    source = "The standard amount for 2025 is $500 per person"
    assert (
        _numbers("The standard amount for 2026 is $500 per person", source).changed
        is False
    )


def test_money_and_a_plain_number_outside_a_cell_are_not_compared():
    source = "Grant for two persons is 620 dollars"
    assert _numbers("Grant for two persons is $640 dollars", source).changed is False


def test_nearest_text_falls_back_when_the_rarest_words_are_elsewhere():
    text = (
        "Qqq. Rrr. Sss. "
        + "The cat sat on the mat today. " * 5
        + "A dog ran past the cat."
    )
    nearest = nearest_source_text("qqq rrr sss the cat sat on the mat", text)
    assert nearest is not None
    assert "cat sat on the mat" in nearest


def test_a_row_with_several_year_columns_holds_the_excerpt_amount():
    source = (
        "Type 2023 2024 2025 2026 Couple, one eligible (C1) $1,300 $1,320 "
        "$1,350 $1,380 Couple, both eligible (C2) $1,800 $1,830 $1,860 $1,900"
    )
    assert _numbers("Couple, one eligible (C1) $1,380", source).changed is False
    result = _numbers("Couple, one eligible (C1) $1,395", source)
    assert result.changed is True
    assert result.changes == (("$1,395", "$1,300"),)
