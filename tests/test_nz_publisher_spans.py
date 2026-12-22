"""Compare the two complete-source views with literal, stored-body containment."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import (
    corpus_publisher_spans,
    parse_publisher_spans,
)
from tests.test_evals import _write_test_corpus_release

NZ = "nz/statute/kites/section/8"
CONTENT = "format: rulespec/v1\nmodule: {}\nrules: []\n"
KINDS = ("label", "citation", "intref", "extref", "leg-title")
EXTRACT = vp.extract_typed_numeric_inventory_occurrences_from_text


def _demand(body, marks):
    options = dict(
        corpus_citation_path=NZ,
        publisher_spans=marks,
        extract_numeric_occurrences=EXTRACT,
    )
    return (
        sc.complete_source_numeric_recall_occurrences(body, **options),
        sc.analyze_complete_source_unit(
            CONTENT,
            body,
            test_cases=[],
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
            **options,
        ),
    )


def _check(body, spans):
    # Check against every original triple, with no interval projection or
    # binary search. Convert the occurrence back to stored coordinates.
    lead = len(body) - len(body.lstrip())
    expected = tuple(
        item
        for item in EXTRACT(body.strip())
        if not any(
            kind in KINDS and start <= lead + item.start and lead + item.end <= end
            for start, end, kind in spans
        )
    )
    marks = parse_publisher_spans(spans, body=body, citation_path=NZ)
    occurrences, analysis = _demand(body, marks)
    assert occurrences == expected
    assert analysis.source_numeric_occurrence_values == tuple(o.value for o in expected)
    assert analysis.missing_source_numeric_occurrence_count == len(expected)
    return [o.value for o in occurrences]


@st.composite
def _marked_bodies(draw):
    pad = draw(st.sampled_from(["", " ", "\r\n\t", "\u2003 \n"]))
    body = pad + "🪁 Kōtare 731 flew.\r\n"
    first = body.index("731")
    # This tight mark ensures a one-code-point shift always has a witness.
    spans = [[first, first + 3, draw(st.sampled_from(KINDS))]]
    for number, kind, cut, nested in draw(
        st.lists(
            st.tuples(
                st.integers(10, 699),
                st.sampled_from((*KINDS, "heading", None)),
                st.sampled_from(["left", "right", "neither"]),
                st.booleans(),
            ),
            min_size=1,
            max_size=6,
        )
    ):
        left = len(body)
        body += draw(st.sampled_from(["🌊 Pool ", "Kākā ", "e\u0301 Count "]))
        start = len(body)
        body += str(number)
        end = len(body)
        body += " tokens.\r\n"
        if nested:
            spans.append([left, len(body) - 2, "heading"])
        if kind:
            spans.append([start + (cut == "left"), end - (cut == "right"), kind])
    return body, spans


@settings(max_examples=50, deadline=None)
@given(_marked_bodies())
def test_whole_occurrence_containment_and_one_point_shift(case):
    body, spans = case
    before = _check(body, spans)
    after = _check(body, [[a + 1, b + 1, k] for a, b, k in spans])
    assert 731 not in before and 731 in after


@pytest.mark.parametrize("kind", KINDS)
def test_nested_reference_and_heading_amount_with_equal_digits(kind):
    body = "🪁 Tag 7 costs 7 tokens."
    start = body.index("7")
    assert _check(body, [[0, len(body), "heading"], [start, start + 1, kind]]) == [7]


def test_adjacent_marks_and_one_sided_overlaps_do_not_cover_a_number():
    body = "Tokens 123 and 456 and 789."
    spans = [
        [7, 8, "label"],
        [8, 10, "intref"],
        [15, 17, "citation"],
        [24, 26, "extref"],
    ]
    assert _check(body, spans) == [123, 456, 789]


def test_containing_reference_still_counts_after_inner_span_ends():
    body = "Tag 83 and 91."
    assert (
        _check(body, [[0, 6, "heading"], [0, len(body), "intref"], [4, 6, "label"]])
        == []
    )


def test_checked_empty_list_replaces_both_mask_and_word_list():
    body = "Choose clause 64 of Schedule 8. Use section MK 37."
    original, analysis = _demand(body, None)
    assert not {64, 37}.intersection(item.value for item in original)
    assert analysis.missing_source_numeric_occurrence_count == 0
    assert {64, 37} <= set(_check(body, []))


@pytest.mark.parametrize(
    "invalid, reason",
    [
        (None, "expected a list"),
        ({"start": 0}, "expected a list"),
        ([[0, 1]], "three-element"),
        (["123"], "three-element"),
        ([[False, 1, "label"]], "integers"),
        ([[0, True, "label"]], "integers"),
        ([[0.0, 1, "label"]], "integers"),
        ([[0, 1.0, "label"]], "integers"),
        ([[0, "1", "label"]], "integers"),
        ([[0, 1, []]], "unknown kind"),
        ([[0, 1, "title"]], "unknown kind"),
        ([[1, 1, "label"]], "empty"),
        ([[2, 1, "label"]], "reversed"),
        ([[-1, 2, "label"]], "out-of-range"),
        ([[0, 500, "label"]], "out-of-range"),
        ([[2, 3, "label"], [0, 1, "label"]], "unsorted"),
        ([[0, 10, "heading"], [2, 4, "label"], [5, 12, "intref"]], "crossing"),
    ],
)
def test_refused_list_keeps_main_demand(tmp_path, caplog, invalid, reason):
    body = "7 tokens. Use section MK 37."
    if isinstance(invalid, list):
        # No valid prefix may survive a later refusal.
        invalid = [[0, 1, "label"], *invalid]
    release = _write_test_corpus_release(
        tmp_path,
        [{"citation_path": NZ, "body": body, "metadata": {"publisher_spans": invalid}}],
    )
    marks = corpus_publisher_spans(NZ, release)
    assert reason in caplog.text
    assert marks is None
    occurrences, analysis = _demand(body, marks)
    assert [item.value for item in occurrences] == [7]
    assert analysis.missing_source_numeric_occurrence_count == 1


@pytest.mark.parametrize("metadata", [{}, {"publisher_spans_refused": "unmapped XML"}])
def test_missing_key_is_unchecked(tmp_path, caplog, metadata):
    body = "Kite 83 uses section MK 37."
    release = _write_test_corpus_release(
        tmp_path, [{"citation_path": NZ, "body": body, "metadata": metadata}]
    )
    marks = corpus_publisher_spans(NZ, release)
    assert marks is None
    assert ("unmapped XML" in caplog.text) == bool(metadata)
    occurrences, analysis = _demand(body, marks)
    assert [item.value for item in occurrences] == [83]
    assert analysis.missing_source_numeric_occurrence_count == 1
