"""Regressions from the public Utah earned income credit, local run e551d1f4."""

from __future__ import annotations

import functools
from pathlib import Path

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

FIXTURE = Path(__file__).parent / "fixtures" / "local-ut-earned-income-credit-e551d1f4"
UNIT = "us-ut/statute/59-10-1044"
SOURCE = (FIXTURE / "source.txt").read_text()
INVENTORY = functools.partial(
    vp.extract_typed_numeric_inventory_occurrences_from_text,
    profile=vp._numeric_profile_for_citation_path(UNIT),
)


def test_absolute_subsections_match_the_xml_paths_and_keep_source_offsets():
    branches = sc.recognize_source_structure(SOURCE, corpus_citation_path=UNIT)
    assert [b.path for b in branches] == [
        ("1",),
        ("1", "a"),
        ("1", "b"),
        ("1", "b", "i"),
        ("1", "b", "ii"),
        ("2",),
        ("2", "a"),
        ("2", "b"),
        ("3",),
    ]
    for branch in branches:
        assert SOURCE[branch.start : branch.end].strip() == branch.text
        assert branch.text.startswith("".join(f"({part})" for part in branch.path))


def test_relative_numeric_child_is_still_required():
    text = "(1) Scope.\n(a) Branch.\n(1) Child.\n(b) Next.\n(2) Second.\n(3) Third."
    paths = [
        b.path for b in sc.recognize_source_structure(text, corpus_citation_path=UNIT)
    ]
    assert ("1", "a", "1") in paths


@pytest.mark.parametrize(
    "text,expected",
    [
        (SOURCE, [0.2]),
        ("W-2 form plus $2 and 2%.", [0.02, 2]),
        ("W-2 forms each cost 2 dollars.", [2]),
        ("W-2", [2]),
        ("W-20 form", [20]),
        ("2 forms", [2]),
    ],
)
def test_form_suffix_masks_only_the_identifier(text, expected):
    occurrences = sc.complete_source_numeric_recall_occurrences(
        text, corpus_citation_path=UNIT, extract_numeric_occurrences=INVENTORY
    )
    assert sorted(o.value for o in occurrences) == sorted(expected)


@pytest.mark.parametrize(
    "other",
    ["us-ut/regulation/59-10-1044", "us-nd/statute/59-10-1044", "us/statute/26/32"],
)
def test_absolute_roots_are_limited_to_utah_statutes(other):
    paths = [
        b.path
        for b in sc.recognize_source_structure(SOURCE, corpus_citation_path=other)
    ]
    assert ("1", "b", "1") in paths


def test_inline_numeric_paths_are_not_restarted():
    text = "(1) First.\n(a) Parent. (1)(b) Inline child.\n(2) Last."
    assert sc._qualified_parenthesized_legal_outline_markers(
        text, absolute_numeric_roots=True
    ) == sc._qualified_parenthesized_legal_outline_markers(text)


@pytest.mark.parametrize(
    "text", ["(1) One.\n(1)(a) Two.", "(1) One.\n(1)(a) Two.\n(3) Gap."]
)
def test_repeated_numeric_root_does_not_prove_a_sequence(text):
    assert not sc._qualified_parenthesized_legal_outline_markers(
        text, absolute_numeric_roots=True
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("W-2 Form and $42", [42]),
        ("W-2 form, $2 and 2 months", [2, 2]),
        ("W-2 format", [2]),
        ("W-2\nform", [2]),
        ("W-2 form and W-2 forms", []),
    ],
)
def test_only_a_complete_form_name_releases_the_number(text, expected):
    occurrences = sc.complete_source_numeric_recall_occurrences(
        text, corpus_citation_path=UNIT, extract_numeric_occurrences=INVENTORY
    )
    assert sorted(o.value for o in occurrences) == expected
