"""Subparagraphs directly under a U.S. Code paragraph's address.

``us/statute/20/9999/z/1`` holds paragraph (1) only, so its list can only be
subparagraphs, and the labels after (A) its clauses, subclauses and items. The
rule opens when the unit's first two labels are (A) and (i). All text is made up.
"""

from __future__ import annotations

import re

import pytest

from axiom_encode.harness import source_completeness
from axiom_encode.harness.leaf_paragraph_roman import leaf_paragraph_roman_items
from axiom_encode.harness.source_completeness import (
    analyze_complete_source_unit,
    recognize_source_structure,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNIT = "us/statute/20/9999/z/1"
UNITS = [
    UNIT,
    "us/statute/20/9999/zz/12",
    # Paragraphs directly under the section.
    "us/statute/38/9999/4",
    # The stored rows write such a section number with an en dash.
    "us/statute/42/9999w\u20134/b/3",
]
LABELS = (
    "(A)",
    "(i)",
    "(I)",
    "(II)",
    "(aa)",
    "(bb)",
    "(ii)",
    "(B)",
    "(i)",
    "(ii)",
    "(C)",
)
PATHS = [
    "a",
    "a/i",
    "a/i/i",
    "a/i/ii",
    "a/i/ii/aa",
    "a/i/ii/bb",
    "a/ii",
    "b",
    "b/i",
    "b/ii",
    "c",
]


def _text(*labels: str) -> str:
    return "\n".join(f"{label} The plan covers case {label}." for label in labels)


def _items(text: str, unit: str = UNIT) -> list[str]:
    return ["/".join(item.path) for item in leaf_paragraph_roman_items(text, unit)]


def _paths(text: str, unit: str = UNIT) -> list[str]:
    return [
        "/".join(branch.path)
        for branch in recognize_source_structure(text, corpus_citation_path=unit)
    ]


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("separator", ["\n", "\n\n"])
def test_each_part_gets_its_place(unit, separator):
    text = _text(*LABELS).replace("\n", separator)
    assert _paths(text, unit) == PATHS


def test_each_part_holds_its_own_text():
    text = "For this section, a plan is open if—\n" + _text(*LABELS)
    branches = recognize_source_structure(text, corpus_citation_path=UNIT)
    assert ["/".join(branch.path) for branch in branches] == PATHS
    assert [branch.label for branch in branches] == list(LABELS)
    assert [branch.text for branch in branches] == text.splitlines()[1:]


def test_a_finding_cites_each_part_by_its_full_address():
    result = analyze_complete_source_unit(
        "format: rulespec/v1\nmodule: {}\nrules: []\n",
        _text(*LABELS),
        corpus_citation_path=UNIT,
        test_cases=None,
        extract_numeric_occurrences=extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=(),
        artifact_numeric_bindings=(),
    )
    cited = [
        match.group("levels")
        for issue in result.issues
        if str(issue).startswith("[complete-source-unit:structure]")
        and (match := re.search(r"`20 U\.S\.C\. 9999(?P<levels>[^`]*)`", str(issue)))
    ]
    assert cited == [
        "(z)(1)" + "".join(f"({part})" for part in path.split("/")) for path in PATHS
    ]


@pytest.mark.parametrize(
    "unit",
    [
        "",
        "us/statute/20/9999",
        "us/statute/20/9999/z",
        "us/statute/20/9999/z/1/A",
        "us/statute/20/9999/zy/1",
        "us/statute/20/9999/Z/1",
        "us/statute/20/9999/z/01",
        "us/statute/20/9999/z/1/block-1",
        "us/statute/public-law/119/21/1",
        "us/regulation/20/99/9/z/1",
        "us-oh/statute/20/9999/z/1",
        "us/guidance/20/9999/z/1",
    ],
)
def test_no_other_address_opens_the_rule(unit):
    assert _items(_text(*LABELS)) == PATHS
    assert _items(_text(*LABELS), unit) == []


@pytest.mark.parametrize(
    "labels",
    [
        # The unit opens otherwise.
        ("(1)", *LABELS),
        ("(i)", "(ii)", "(A)", "(B)"),
        ("(a)", "(i)", "(ii)", "(b)"),
        ("(B)", "(i)", "(ii)", "(C)"),
        # No clause opens under (A).
        ("(A)", "(B)", "(i)", "(ii)", "(I)", "(II)"),
        ("(A)", "(I)", "(II)", "(B)"),
        ("(A)", "(1)", "(2)", "(B)"),
        ("(A)", "(ii)", "(iii)", "(B)"),
        # The subparagraphs are not in order, or there is only one.
        ("(A)", "(i)", "(ii)", "(C)"),
        ("(A)", "(i)", "(ii)", "(B)", "(B)"),
        ("(A)", "(i)", "(ii)"),
        # A label below them has no place, or its list has one entry.
        ("(A)", "(i)", "(iii)", "(B)"),
        ("(A)", "(i)", "(B)"),
        ("(A)", "(i)", "(I)", "(ii)", "(B)"),
        ("(A)", "(i)", "(ii)", "(aa)", "(bb)", "(B)"),
        ("(A)", "(i)", "(ii)", "(B)", "(1)", "(2)"),
        # Two labels stand on one line.
        ("(A)(i)", "(ii)", "(B)"),
        ("(A)", "(i)(I)", "(II)", "(ii)", "(B)"),
        ("(A)", "(i)", "(ii)", "[(B)", "(C)"),
    ],
)
def test_a_text_that_does_not_fit_opens_nothing(labels, monkeypatch):
    text = _text(*labels)
    assert _items(text) == []
    here = _paths(text)
    monkeypatch.setattr(
        source_completeness, "leaf_paragraph_roman_items", lambda *_, **__: ()
    )
    assert _paths(text) == here


def test_a_label_with_two_possible_places_opens_nothing():
    # After (H) and its clauses, (I) is the next subparagraph or a subclause.
    capitals = [f"({chr(code)})" for code in range(ord("B"), ord("I"))]
    known = ("(A)", "(i)", "(ii)", *capitals)
    assert _items(_text(*known))[-1] == "h"
    assert _items(_text(*known, "(I)"))[-1] == "i"
    assert _items(_text(*known, "(i)", "(ii)", "(I)", "(II)")) == []


def test_a_wrapped_reference_opens_nothing():
    text = _text("(A)", "(i)", "(ii)", "(B)") + " It follows subparagraph\n(C) of this."
    assert _items(text) == []


def test_an_indent_that_moves_opens_nothing():
    text = _text("(A)", "(i)", "(ii)", "(B)")
    assert _items(text) == ["a", "a/i", "a/ii", "b"]
    assert _items(text.replace("(B)", "  (B)", 1)) == []


def test_an_outline_that_the_text_proves_goes_first(monkeypatch):
    text = _text("(A)", "(i)", "(ii)", "(B)", "(i)", "(ii)")
    assert _items(text) == ["a", "a/i", "a/ii", "b", "b/i", "b/ii"]
    here = [
        (branch.path, branch.start, branch.end, branch.kind)
        for branch in recognize_source_structure(text, corpus_citation_path=UNIT)
    ]
    monkeypatch.setattr(
        source_completeness, "leaf_paragraph_roman_items", lambda *_, **__: ()
    )
    assert here == [
        (branch.path, branch.start, branch.end, branch.kind)
        for branch in recognize_source_structure(text, corpus_citation_path=UNIT)
    ]
