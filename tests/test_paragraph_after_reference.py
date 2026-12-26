"""Sentence boundaries in flattened US outlines (#3216)."""

import pytest

from axiom_encode.harness import source_completeness as completeness
from axiom_encode.harness.source_completeness import recognize_source_structure
from tests.test_source_completeness_us_structure import (
    _analyze,
    _module,
    _structure_issues,
)

PATH = "us/regulation/7/273/4"
ROWS = ["AB", "12", "ab"]


def _paths(text):
    return [
        branch.path
        for branch in recognize_source_structure(text, corpus_citation_path=PATH)
    ]


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize(
    "duty", ["report hours", "file notice", "keep records", "verify wages"]
)
def test_omitted_duty(row, duty):
    first, second = row
    source = f"({first}) One rule applies. ({second}) The agency must {duty}."
    candidate = _module(PATH, f"7 CFR 273.4({first})")
    issues = _structure_issues(_analyze(candidate, source, PATH))
    assert any(
        f"({second})".lower() in issue.lower()
        and "neither encoded nor precisely deferred" in issue
        for issue in issues
    ), issues


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize(
    "tail", ["", " in accordance with 7 CFR 273.7", " in accordance with the act"]
)
def test_next_paragraph(row, tail):
    first, second = row
    text = f"({first}) One rule applies{tail}. ({second}) A term means hours."
    assert _paths(text) == [(first.lower(),), (second.lower(),)]


@pytest.mark.parametrize(
    "citation",
    [
        "See 106 CMR 362.310(C)(8)",
        "7 CFR 273.7 (b) applies",
        "under section 12. (b) of the act",
        "Pub. L. No. 104-193, Sec. 115. (a)",
    ],
)
def test_citation(citation):
    assert _paths(f"(a) One rule applies {citation}.") == [("a",)]


@pytest.mark.parametrize(
    "abbr", ["Sec.", "No.", "Stat.", "U.S.C.", "C.F.R.", "Mass.", "cf.", "e.g."]
)
def test_abbreviation(abbr):
    assert _paths(f"(A) See {abbr} (B) for details.") == [("a",)]


@pytest.mark.parametrize(
    "text",
    [
        "(A) Apply under the act. (D) Other terms.",
        "Heading. (1) Apply under the act. (2) Other terms.",
        "(A) First. (D) Apply under the act. (E) Other terms.",
    ],
)
def test_unproven_marker_stays_filtered(text):
    # Later root checks can hide a spurious marker in a two-paragraph sample.
    accepted, _ = completeness._filter_inline_outline_markers(
        text,
        tuple(completeness._PARENTHESIZED_OUTLINE_MARKER.finditer(text)),
        tuple(completeness._INLINE_PARENTHESIZED_OUTLINE_MARKER.finditer(text)),
    )
    assert all(match.start("marker") != text.rindex("(") for match in accepted)


def test_unproven_inline_root():
    assert _paths("Heading. (1) Apply under the act. (2) File.") == []


def test_gap_cannot_start_a_row():
    text = "(A) First. (D) Apply under the act. (E) Last."
    assert _paths(text) == [("a",)]


def test_child_and_parent_rows():
    text = (
        "(a)(1) Apply under the act. (2) Report hours under the act. (b) File notices."
    )
    assert _paths(text) == [("a",), ("a", "1"), ("a", "2"), ("b",)]


def test_previous_child_row_is_closed():
    text = "(a)(1) First. (b) Apply under the act. (2) Imported condition."
    assert _paths(text) == [("a",), ("a", "1"), ("b",)]


def test_gap():
    assert _paths(
        "(A) One rule applies in accordance with 7 CFR 273.7. (D) Other terms."
    ) == [("a",)]


def test_flat_page():
    text = (
        "(A) Apply the rule under the act. (B) Count hours. (C) File reports. "
        "(D) Give notice in accordance with 7 CFR 273.7. (E) Send copies. "
        "(F) Record dates. (G) Pay according to the schedule. (H) Keep receipts."
    )
    assert _paths(text) == [(letter,) for letter in "abcdefgh"]


def test_public_law_continues():
    text = "(A) See Pub. L. No. 104-193, Sec. 115. (B) for the terms."
    assert _paths(text) == [("a",)]


def test_reference_colon():
    assert _paths("(A) See the act: (B) for details.") == [("a",)]


def test_direct_reference():
    assert _paths("(A) See paragraph. (B) for details.") == [("a",)]


def test_recovered_duty():
    source = "(A) Apply the rule under the act. (B) The agency must verify wages."
    issues = _structure_issues(_analyze(_module(PATH, "7 CFR 273.4(A)"), source, PATH))
    assert any(
        "(B)" in issue and "neither encoded nor precisely deferred" in issue
        for issue in issues
    ), issues


def test_statute_continues():
    assert _paths("(a) See section 25. (b) of the reporting act for details.") == [
        ("a",)
    ]


@pytest.mark.parametrize("row", ROWS)
@pytest.mark.parametrize(
    "duty", ["report hours", "file notice", "keep records", "verify wages"]
)
def test_missing_line_paragraph(row, duty):
    first, second = row
    source = (
        f"({first}) Apply the rule under the act.\n({second}) The agency must {duty}."
    )
    candidate = _module(PATH, f"7 CFR 273.4({first})")
    issues = _structure_issues(_analyze(candidate, source, PATH))
    assert any(
        f"({second})".lower() in issue.lower()
        and "neither encoded nor precisely deferred" in issue
        for issue in issues
    ), issues
