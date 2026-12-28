"""A proven running header line is not a computation.

A unit that is one page of the Virginia SNAP manual opens with the line that
the manual prints at the top of every page (`10/24 VOLUME V, PART II, PAGE
12`). Its `10/24` is a revision month and year, not a division. When numeric
recall's `running-header/document-page-line` rule proves the line for the
whole unit, the arithmetic recognizer reads it as typography, so the unit gets
no formula clause over the header. Every look-alike below keeps its reading.

All source text here is synthetic.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import coverage_index
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

PAGE = "us-va/manual/dss/snap/full-manual/page-40"
SECTION = "us-va/manual/dss/snap/full-manual/part-2"
OTHER_DOCUMENT = "us-ar/manual/dhs/snap/certification-manual/page-40"
FORMULA_OUTPUT = "complete-source-unit:formula-output/branch-without-output"

TITLE = "STATE DEPARTMENT OF SOCIAL SERVICES INCOME"
HEADER = "10/24 VOLUME V, PART II, PAGE 12"
DUTY = (
    "the household reports the change to the local agency.\n\n"
    "The worker records the change in the case record."
)
DIVISION = "The worker counts 10/24 of the annual payment as monthly income."


def _analysis_checks(source: str, citation: str) -> list[str]:
    candidate = yaml.safe_dump(
        {"format": "rulespec/v1", "module": {"summary": "x"}, "rules": []}
    )
    analysis = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return [str(getattr(issue, "check", "")) for issue in analysis.issues]


def _formula_coordinates(source: str, citation: str) -> int:
    index = coverage_index.format_coverage_index(source, citation)
    marker = "formula_coordinates="
    start = index.index(marker) + len(marker)
    return int(index[start:].split(";", 1)[0])


def _readings(source: str, citation: str) -> tuple[bool, int, int]:
    """Whole-unit computation, prompt formula rows, validator formula findings."""

    with sc._proven_running_header_scope(citation, source):
        states = sc.source_states_explicit_computation(
            source, corpus_citation_path=citation
        )
    return (
        states,
        _formula_coordinates(source, citation),
        _analysis_checks(source, citation).count(FORMULA_OUTPUT),
    )


@pytest.fixture
def switched_off(monkeypatch):
    """The readings with the header mask switched off."""

    def readings(source: str, citation: str):
        with monkeypatch.context() as patch:
            patch.setattr(sc, "_proven_running_header_line_spans", lambda _text: [])
            return _readings(source, citation)

    return readings


RELEASED = [
    pytest.param(f"{TITLE}\n\n{HEADER}\n\n{DUTY}", id="title-then-header"),
    pytest.param(
        f"{TITLE}\n\n07/23 VOLUME V, PART XXIV, APPENDIX II, PAGE 3\n\n{DUTY}",
        id="appendix",
    ),
    pytest.param(f"11/22 VOLUME V, PAGE iv\n\n{DUTY}", id="header-opens-the-unit"),
]


@pytest.mark.parametrize("source", RELEASED)
def test_proven_header_line_is_not_a_computation(switched_off, source):
    assert switched_off(source, PAGE) == (True, 1, 1)
    assert _readings(source, PAGE) == (False, 0, 0)


def test_body_division_keeps_its_demand_beside_a_proven_header(switched_off):
    """`10/24` in body text is still a division; only the header line goes."""

    source = f"{TITLE}\n\n{HEADER}\n\n{DIVISION}\n\n{DUTY}"
    states, coordinates, findings = _readings(source, PAGE)
    assert states is True
    assert coordinates >= 1 and findings >= 1
    assert sc.source_states_explicit_computation(DIVISION)
    with sc._proven_running_header_scope(PAGE, source):
        assert sc.source_states_explicit_computation(DIVISION)
        assert not sc.source_states_explicit_computation(f"{TITLE}\n\n{HEADER}\n")


# (source, citation): no line is proven, so every reading stays.
KEPT = [
    pytest.param(f"{TITLE}\n\n{DIVISION}\n\n{DUTY}", PAGE, id="division-no-header"),
    pytest.param(
        f"{TITLE}\n\n{HEADER}\n\n{DUTY}\n\n10/24 VOLUME V, PART II, PAGE 13",
        PAGE,
        id="second-header-line",
    ),
    pytest.param(
        f"{TITLE}\n\n{HEADER}\n\nSee {HEADER} for the rule.\n\n{DUTY}",
        PAGE,
        id="header-text-repeated-inside-a-sentence",
    ),
    pytest.param(
        f"{TITLE}\n\nSee {HEADER} for the rule.\n\n{DUTY}",
        PAGE,
        id="header-form-inside-a-sentence",
    ),
    pytest.param(
        f"{TITLE}\n\n{HEADER}, 30 days\n\n{DUTY}",
        PAGE,
        id="line-that-goes-on-after-the-page",
    ),
    pytest.param(
        f"{TITLE}\n\n{DUTY}\n\nThe office decides.\n\n{HEADER}\n\n{DUTY}",
        PAGE,
        id="header-line-in-the-middle-of-the-unit",
    ),
    pytest.param(f"{TITLE}\n\n{HEADER}\n\n{DUTY}", SECTION, id="unit-not-a-page"),
    pytest.param(
        f"{TITLE}\n\n{HEADER}\n\n{DUTY}",
        OTHER_DOCUMENT,
        id="grammar-of-another-document",
    ),
]


@pytest.mark.parametrize(("source", "citation"), KEPT)
def test_look_alike_keeps_its_computation_reading(switched_off, source, citation):
    on = _readings(source, citation)
    assert on == switched_off(source, citation)
    assert on[0] is True and on[1] >= 1 and on[2] >= 1


def test_mask_needs_the_scope_and_a_whole_line():
    source = f"{TITLE}\n\n{HEADER}\n\n{DUTY}"
    # Outside an analysis of the unit nothing is proven.
    assert sc._proven_running_header_line_spans(source) == []
    with sc._proven_running_header_scope(PAGE, source):
        start = source.index(HEADER)
        assert sc._proven_running_header_line_spans(source) == [
            (start, start + len(HEADER))
        ]
        # A clause that holds the header text, but not as a whole line.
        assert sc._proven_running_header_line_spans(f"See {HEADER}.") == []
    assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()


def test_header_text_found_twice_proves_nothing():
    """A repeat of the header text, even inside a sentence, voids the proof."""

    source = f"{TITLE}\n\n{HEADER}\n\nSee {HEADER} for the rule.\n\n{DUTY}"
    with sc._proven_running_header_scope(PAGE, source):
        assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()
        assert sc._proven_running_header_line_spans(f"{TITLE}\n\n{HEADER}\n") == []


def test_header_after_three_text_lines_proves_nothing(switched_off):
    """Two lines of text may stand before the header; a third keeps it strict."""

    two = f"{TITLE}\nPART TITLE\n\n{HEADER}\n\n{DUTY}"
    three = f"{TITLE}\nPART TITLE\nSUBTITLE\n\n{HEADER}\n\n{DUTY}"
    assert _readings(two, PAGE) == (False, 0, 0)
    assert _readings(three, PAGE) == switched_off(three, PAGE) == (True, 1, 1)


def test_crlf_unit_keeps_its_reading(switched_off):
    source = f"{TITLE}\r\n\r\n{HEADER}\r\n\r\n{DUTY}"
    with sc._proven_running_header_scope(PAGE, source):
        assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()
    assert _readings(source, PAGE) == switched_off(source, PAGE)


def test_nested_scope_restores_the_outer_proof():
    outer = f"{TITLE}\n\n{HEADER}\n\n{DUTY}"
    inner = f"{TITLE}\n\n{DIVISION}"
    with sc._proven_running_header_scope(PAGE, outer):
        with sc._proven_running_header_scope(PAGE, inner):
            assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ()
            assert sc.source_states_explicit_computation(f"{TITLE}\n\n{HEADER}\n")
        assert sc._PROVEN_RUNNING_HEADER_ITEMS.get() == ((HEADER, "line"),)
        assert not sc.source_states_explicit_computation(f"{TITLE}\n\n{HEADER}\n")


def test_topology_reading_blanks_the_header_before_the_recall_rewrite():
    """The page-label rewrite would hide the header from the masker."""

    source = f"{TITLE}\n\n{HEADER}\n\n{DUTY}"
    rewritten = sc.authoritative_numeric_recall_text(source)
    with sc._proven_running_header_scope(PAGE, source):
        assert HEADER not in rewritten
        assert sc._proven_running_header_line_spans(rewritten) == []
        blanked = sc._without_proven_running_header_line(source)
        assert len(blanked) == len(source)
        assert "10/24" not in blanked and DUTY in blanked
    assert sc._without_proven_running_header_line(source) == source
