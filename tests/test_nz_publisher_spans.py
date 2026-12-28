"""Publisher marks add evidence to complete-source recall, in both entry points."""

import re
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness import evals, student_loan_schedule_evidence
from axiom_encode.harness import numeric_recall_structural_labels as structural_labels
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


def _spans(body, *marks):
    """Mark the first place of each (text, kind)."""

    return sorted(
        [body.index(text), body.index(text) + len(text), kind] for text, kind in marks
    )


def _labels(body, *names):
    """Mark each line that holds only the label."""

    return [
        [match.start(), match.end(), "label"]
        for match in re.finditer(r"(?m)^\w+$", body)
        if match.group() in names
    ]


def _demanded(body, spans):
    """Occurrences demanded of a marked body, after checking both entry points."""

    marks = parse_publisher_spans(spans, body=body, citation_path=NZ)
    occurrences, analysis = _demand(body, marks)
    values = sorted(item.value for item in occurrences)
    assert sorted(analysis.source_numeric_occurrence_values) == values
    assert analysis.missing_source_numeric_occurrence_count == len(values)
    return occurrences


def _values(body, spans):
    return sorted(item.value for item in _demanded(body, spans))


def _check(body, spans):
    # For bodies in which only the marks excuse a number. Check against every
    # original triple, with no interval projection or binary search. Convert
    # the occurrence back to stored coordinates.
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


def test_unmarked_references_stay_excused_beside_an_unmarked_amount():
    # The publisher leaves some references unmarked, so an empty list proves
    # nothing about them.
    body = "Choose clause 64 of Schedule 8. Use section MK 37. Pay 51 tokens."
    assert _values(body, []) == [51]


def test_reference_inside_the_heading_of_another_reference_stays_demanded():
    body = (
        "See clause 47 (Fees under clause 83 of Schedule 9, as applied) "
        "of Part 7 of Schedule 4 of the Act."
    )
    values = _values(body, [])
    assert 83 in values and 47 not in values


def test_worked_example_numbers_are_excused_in_both_entry_points():
    body = (
        "1\nThe authority must pay $41.\nExample\nThe claimant receives $61.\n"
        "2\nThe authority must pay $43."
    )
    assert _values(body, _labels(body, "1", "2")) == [41, 43]
    # Without marks only validation excuses them.
    occurrences, analysis = _demand(body, None)
    assert 61 in [item.value for item in occurrences]
    assert 61 not in analysis.source_numeric_occurrence_values


def test_unlabelled_text_after_a_worked_example_is_read_as_the_example():
    body = (
        "1\nThe authority must pay $41.\nExample\nThe claimant receives $61.\n"
        "The authority must pay $43."
    )
    assert _values(body, _labels(body, "1")) == [41]
    occurrences, analysis = _demand(body, None)
    assert 43 in [item.value for item in occurrences]
    assert 43 not in analysis.source_numeric_occurrence_values


def test_temporal_preface_year_stays_excused():
    body = (
        "1\nFor tax years beginning after 2031, the credit is $41 "
        "multiplied by the number of children."
    )
    assert _values(body, _labels(body, "1")) == [41]


@pytest.mark.parametrize("gap", ["\n", "\r\n", "\n  "])
@pytest.mark.parametrize("word", ["An", "AN"])
def test_label_joined_to_an_on_the_next_line_is_excused(gap, word):
    # The extractor reads "1", a line break and "An" as twelve months.
    body = f"1{gap}{word} operator pays 40 tokens."
    assert _values(body, [[0, 1, "label"]]) == [40]


def test_only_a_label_mark_at_a_line_break_excuses_a_number_read_with_an():
    same_line = "Pay 20 an hour."
    assert 240 in _values(same_line, _spans(same_line, ("20", "label")))
    reference = "Kite 20\nAn operator waits."
    assert 240 in _values(reference, _spans(reference, ("20", "intref")))


def test_reference_read_with_an_on_its_line_stays_demanded():
    body = "This applies if there is in force under section 20 an order about kites."
    assert 240 in _values(body, _spans(body, ("section 20", "intref")))
    # Without marks evaluation demands it too, and validation, which removes
    # the reference before it reads the numbers, does not.
    occurrences, analysis = _demand(body, None)
    assert 240 in [item.value for item in occurrences]
    assert 240 not in analysis.source_numeric_occurrence_values


@pytest.mark.parametrize("later", ["", "\n5\nThe notice period is four weeks."])
def test_label_joined_to_week_stays_demanded(later):
    # Only the body without a later period proves that the label keeps its
    # demand: the second look would find the later four weeks in any case.
    body = "4\nWeek means a run of days." + later
    assert 28 in _values(body, _labels(body, "4", "5"))


def test_label_does_not_excuse_the_number_that_starts_the_next_line():
    body = "x\n8462 kites"
    # The extractor reports the number twice here, with marks or without.
    assert set(_values(body, _labels(body, "x"))) == {8462}


@pytest.mark.parametrize(
    "title, operative, value",
    [
        ("Kite (10% Levy) Act 2020", "The levy is 10% of the price.", 0.1),
        ("Kite (Four Weeks Leave) Act 2020", "The leave is four weeks.", 28),
    ],
)
def test_marked_title_cannot_hide_the_same_rate_or_period(title, operative, value):
    # The extractor reports each of these values only at its first place.
    body = f"Under the {title} a rule applies.\n{operative}"
    found = [
        item.start
        for item in _demanded(body, _spans(body, (title, "leg-title")))
        if item.value == value
    ]
    assert len(found) == 1 and found[0] >= body.index(operative)


def test_worked_example_cannot_hide_the_same_operative_rate():
    body = (
        "1\nA levy applies.\nExample\nThe levy of 10% is $61.\n"
        "2\nThe levy is 10% of the price."
    )
    (rate,) = _demanded(body, _labels(body, "1", "2"))
    assert (rate.value, rate.start) == (0.1, body.rindex("10%"))


@pytest.mark.parametrize("extra, expected", [(-1, []), (1, [0.1])])
def test_rate_stays_demanded_when_the_reading_bound_is_reached(extra, expected):
    lines = sc._PUBLISHER_RECALL_READINGS + extra
    body = "1\nA levy applies.\nExample" + "\nThe levy of 10% is $61." * lines
    assert _values(body, _labels(body, "1")) == expected


def test_reading_made_by_blanking_is_no_demand_and_hides_nothing():
    body = "Kite 4 weeks. Pool 4 5 weeks. Rest 4 weeks."

    def extract(text):
        # Like the package's extractor: every number, and each period once.
        found = [
            SimpleNamespace(value=int(m[0]), start=m.start(), end=m.end())
            for m in re.finditer(r"\d+", text)
        ]
        periods = {}
        for m in re.finditer(r"(\d+) +weeks", text):
            periods.setdefault(
                int(m[1]) * 7,
                SimpleNamespace(value=int(m[1]) * 7, start=m.start(), end=m.end()),
            )
        return (*found, *periods.values())

    spans = _spans(body, ("4 weeks", "leg-title"), ("5", "label"))
    marks = parse_publisher_spans(spans, body=body, citation_path=NZ)
    # Blanking the marked 5 joins "4" to its "weeks". That reading is dropped,
    # and the real four weeks after it is still found.
    assert [
        (item.value, body[item.start : item.end], item.start)
        for item in sc._publisher_recall_view(body, marks, extract)
    ] == [(4, "4", 19), (4, "4", 35), (35, "5 weeks", 21), (28, "4 weeks", 35)]


def test_represented_numbers_keep_the_evidence_of_the_whole_body(monkeypatch):
    # Blanking the represented 8 opens the reference to clause 64, and blanking
    # the label 2 would extend the example over the last amount.
    body = (
        "1\nThe authority must pay $41 under clause 64 of Schedule 8.\n"
        "Example\nThe claimant receives $61.\n2\nThe authority must pay $43."
    )
    represented = {
        (start, end)
        for start, end, _kind in _spans(
            body, ("41", "label"), ("8", "label"), ("2", "label")
        )
    }
    assert {body[start - 1 : end] for start, end in represented} == {"$41", " 8", "\n2"}
    monkeypatch.setattr(
        student_loan_schedule_evidence,
        "_student_loan_context",
        lambda *_args: SimpleNamespace(numeric_spans=lambda: represented),
    )
    marks = parse_publisher_spans(_labels(body, "1", "2"), body=body, citation_path=NZ)
    _occurrences, analysis = _demand(body, marks)
    assert sorted(analysis.source_numeric_occurrence_values) == [41, 43]
    assert analysis.missing_source_numeric_occurrence_count == 1
    recall = [str(i) for i in analysis.issues if "numeric-recall]" in str(i)]
    assert len(recall) == 1 and "value 43 " in recall[0]


def test_half_up_exemption_uses_stored_positions_beside_marks():
    body = " \n1\nIf the 3rd digit is 5 or more, increase the 2nd digit by 1. Pay $41."
    increment = body.index("by 1") + 3
    exempt = vp.source_backed_half_up_increment_spans(body)
    assert exempt == ((increment, increment + 1),)

    def places(**options):
        return {
            item.start
            for item in sc.complete_source_numeric_recall_occurrences(
                body,
                corpus_citation_path=NZ,
                publisher_spans=parse_publisher_spans(
                    [[2, 3, "label"]], body=body, citation_path=NZ
                ),
                extract_numeric_occurrences=EXTRACT,
                **options,
            )
        }

    lead = len(body) - len(body.lstrip())
    kept = places(exempt_source_spans=exempt)
    assert body.index("41") - lead in kept
    assert places() - kept == {increment - lead}


def test_dash_between_digits_is_recorded_only_for_a_demanded_number():
    body = "Kite route 40-73 is open. Pay 52-61 tokens."
    marks = parse_publisher_spans(
        _spans(body, ("40-73", "intref")), body=body, citation_path=NZ
    )
    records = []
    sc.complete_source_numeric_recall_occurrences(
        body,
        corpus_citation_path=NZ,
        publisher_spans=marks,
        extract_numeric_occurrences=EXTRACT,
        discharge_records=records,
    )
    _occurrences, analysis = _demand(body, marks)
    assert _values(body, _spans(body, ("40-73", "intref"))) == [52, 61]
    start = body.index("61")
    assert records == [
        {
            "rule": structural_labels.RULE_DIGIT_JOINER,
            "span": [start, start + 2],
            "matched": [start - 3, start + 2],
            "text": "52-61",
        }
    ]
    assert list(analysis.numeric_recall_discharges) == records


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


@pytest.mark.parametrize("with_list", [False, True])
@pytest.mark.parametrize(
    "refusal, reason",
    [
        ("unmapped XML", "unmapped XML"),
        ("", "no reason given"),
        (" ", "no reason given"),
        (None, "no reason given"),
    ],
)
def test_stated_refusal_is_logged_and_overrides_a_list(
    tmp_path, caplog, refusal, reason, with_list
):
    body = "Kite 83 uses section MK 37."
    metadata = {"publisher_spans_refused": refusal}
    if with_list:
        metadata["publisher_spans"] = _spans(body, ("83", "label"))
    release = _write_test_corpus_release(
        tmp_path, [{"citation_path": NZ, "body": body, "metadata": metadata}]
    )
    marks = corpus_publisher_spans(NZ, release)
    assert marks is None
    assert f"Refused publisher_spans for {NZ}: {reason}" in caplog.text
    occurrences, analysis = _demand(body, marks)
    assert [item.value for item in occurrences] == [83]
    assert analysis.missing_source_numeric_occurrence_count == 1


def test_marks_and_refusals_never_enter_the_prompt_metadata(tmp_path):
    rendered = []
    for name, extra in (
        ("unmarked", {}),
        ("marked", {"publisher_spans": [[0, 4, "label"]] * 200}),
        ("refused", {"publisher_spans_refused": "unmapped XML"}),
    ):
        release = _write_test_corpus_release(
            tmp_path / name,
            [
                {
                    "citation_path": NZ,
                    "body": "Kite 83 flew.",
                    "metadata": {**extra, "source_note": "Invented note."},
                }
            ],
        )
        source_unit = evals.resolve_corpus_source_unit(NZ, release)
        rendered.append(
            evals._render_provision_metadata(source_unit.provision_metadata)
        )
    assert "Invented note." in rendered[0]
    assert rendered[1:] == rendered[:1] * 2
