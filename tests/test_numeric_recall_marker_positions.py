"""Numbers whose position proves them markers leave complete-source numeric recall.

All source text here is synthetic. Each rule has shapes that are released (the
marker is not demanded, every value around it still is) and look-alikes that
keep their demand: one other number in the structure voids the release.
"""

from __future__ import annotations

import functools
import re
from collections import Counter

import pytest
import yaml

from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

MANUAL = "us/manual/agency/supplement-guide/block-7"
REG = "us-zz/regulation/agency/chapter-9/block-4"
DE = "us-de/regulation/title-16/9000-food-stamp-program/9046"
NON_US = "nz/regulation/agency/chapter-9/block-4"
PROFILES = ("legacy", "en-US")
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"


def _view(source: str, citation: str, profile: str = "legacy") -> list[float]:
    """The numbers the encode eval's occurrence count demands."""

    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile=profile
            ),
        )
    )


def _typed(source: str, citation: str, profile: str = "legacy") -> set[float]:
    """The values `analyze_complete_source_unit` demands a named scalar for."""

    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    analysis = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in analysis.issues
        if getattr(issue, "check", None) == VALUE_UNNAMED
    }


def _rules(source: str, citation: str) -> list[str]:
    return [
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    ]


#: The rules of this file, by id (literal, so the readings with them off do
#: not depend on this module's names).
MARKER_RULES = frozenset(
    {
        "footnote/table-cell-marker",
        "footnote/definition-label",
        "list-ordinal/sentence-enumeration",
        "caption/chart-table-label",
        "form-code/split-token",
    }
)


@pytest.fixture
def readings(monkeypatch):
    """The two gates' demands of a source, with the marker rules on or off."""

    original = sc.structural_label_discharges

    def without_marker_rules(*args, **kwargs):
        return tuple(
            item for item in original(*args, **kwargs) if item.rule not in MARKER_RULES
        )

    def read(source: str, citation: str, profile: str, *, on: bool):
        with monkeypatch.context() as patch:
            if not on:
                patch.setattr(sc, "structural_label_discharges", without_marker_rules)
            return (
                Counter(_view(source, citation, profile)),
                _typed(source, citation, profile),
            )

    return read


def _assert_released(readings, source, citation, released, demanded) -> None:
    """With the marker rules off the legacy gates demand `released`; with them
    on no gate does, and nothing else changes."""

    for profile in PROFILES:
        off_view, off_typed = readings(source, citation, profile, on=False)
        on_view, on_typed = readings(source, citation, profile, on=True)
        if profile == "legacy":
            assert set(released) <= set(off_view) and set(released) <= off_typed
            assert set(demanded) <= set(on_view), (profile, on_view)
            assert set(demanded) <= on_typed, (profile, on_typed)
        assert not set(released) & set(on_view), (profile, on_view)
        assert not set(released) & on_typed, (profile, on_typed)
        assert on_view <= off_view and set(off_view - on_view) <= set(released)
        assert on_typed == off_typed - set(released), profile


def _assert_kept(readings, source, citation, kept) -> None:
    """The legacy gates demand `kept`, and the marker rules change no demand."""

    for profile in PROFILES:
        off = readings(source, citation, profile, on=False)
        on = readings(source, citation, profile, on=True)
        assert on == off, profile
        if profile == "legacy":
            assert set(kept) <= set(on[0]) and set(kept) <= on[1], on


# -- A: footnote markers of a flattened table ------------------------------------

TABLE = (
    "Code Category Base Supplement Total A All 812.50 101.25 913.75 "
    "B All 540.10 1 0.00 540.10 C All 45.00 2 120.30 165.30"
)
FOOTNOTES = (
    "\n\n1 Not the base; the amount is the base less the offset."
    "\n\n2 Not the base; the amount is a cap with a $7 fee for a Title XIX home."
)


def test_footnote_markers_and_labels_are_released(readings):
    source = TABLE + FOOTNOTES
    _assert_released(
        readings,
        source,
        MANUAL,
        released={1.0, 2.0},
        demanded={812.5, 540.1, 45.0, 7.0},
    )
    rules = _rules(source, MANUAL)
    assert rules.count(labels.RULE_FOOTNOTE_MARKER) == 2
    assert rules.count(labels.RULE_FOOTNOTE_DEFINITION) == 2


def test_footnote_records_name_the_cell_and_the_paragraph():
    source = TABLE + FOOTNOTES
    records = [
        item.record(source) for item in labels.footnote_marker_discharges(source)
    ]
    assert [record["text"] for record in records[:2]] == [
        "540.10 1 0.00",
        "45.00 2 120.30",
    ]
    assert records[2]["text"].startswith("1 Not the base;")
    assert records[3]["text"].startswith("2 Not the base;")


def test_a_number_in_footnote_text_keeps_its_demand():
    source = TABLE + FOOTNOTES + "\n\nNOTE: Some homes add a $1 monthly payment."
    for profile in PROFILES:
        view = _view(source, MANUAL, profile)
        assert view.count(1.0) == 1 and view.count(2.0) == 0, view
        assert {1.0, 7.0} <= _typed(source, MANUAL, profile)


def test_an_interleaved_key_column_voids_every_marker(readings):
    # A household-size column between amounts: 9 is no footnote, so neither
    # 1 nor 2 is proven a marker.
    source = (
        "Size Need Size Limit 24.00 1 298.00 9 2,007.00 2 546.00 "
        "Max 310.00 320.00 330.00 2,849.00"
        "\n\n1 Not the base; the amount is the base less the offset."
        "\n\n2 Not the base; the amount is a cap."
    )
    _assert_kept(readings, source, MANUAL, {1.0, 2.0})
    assert labels.footnote_marker_discharges(source) == ()


@pytest.mark.parametrize(
    "source",
    [
        # Footnote labels with a gap.
        TABLE + "\n\n1 Not the base; less the offset.\n\n3 Not the base; a cap.",
        # Footnote labels out of order.
        TABLE + "\n\n2 Not the base; a cap.\n\n1 Not the base; less the offset.",
        # A footnote with no marker in the table.
        TABLE + FOOTNOTES + "\n\n3 Not the base; a cap.",
        # Two spaces around a bare integer between amounts.
        TABLE.replace("45.00 2 120.30", "45.00  2 120.30") + FOOTNOTES,
        # A bare integer between amounts after the first footnote.
        TABLE + "\n\n1 Not the base; 12.00 2 14.00 less the offset."
        "\n\n2 Not the base; a cap.",
        # No footnote paragraphs at all.
        TABLE,
        # Labels that open lines, not paragraphs.
        TABLE + "\n1 Not the base; less the offset.\n2 Not the base; a cap.",
    ],
    ids=[
        "label-gap",
        "label-order",
        "unmarked-footnote",
        "two-spaces",
        "after-first-footnote",
        "no-footnotes",
        "not-paragraph-start",
    ],
)
def test_markers_without_the_whole_shape_keep_their_demand(readings, source):
    _assert_kept(readings, source, MANUAL, {1.0, 2.0})
    assert labels.footnote_marker_discharges(source) == ()


@pytest.mark.parametrize(
    "source",
    [
        # A rate, a count of units and their product: a column, not a marker.
        "Service Rate Units Total A 45.00 1 45.00 B 30.00 2 60.00"
        "\n\n1 One visit.\n\n2 Two visits.",
        "Code Amount Months Total A 540.10 1 540.10 B 45.00 2 90.00"
        "\n\n1 Paid once a year.\n\n2 Paid twice a year.",
        # The same with an unmarked row: the product alone refuses.
        "Service Rate Units Total A 45.00 1 45.00 B 30.00 2 60.00 C 12.00 13.00"
        "\n\n1 Office visit.\n\n2 Home visit.",
        # Every row has its integer: no unmarked row proves an extra cell.
        "Service Rate Units Total A 45.00 1 50.00 B 30.00 2 70.00"
        "\n\n1 Office visit.\n\n2 Home visit.",
        # A total row is shorter than the marked rows: no unmarked row of
        # their width proves an extra cell.
        "Service Rate Units Discount Total A 45.00 1 0.00 45.00 "
        "B 30.00 2 5.00 55.00 Total 5.00 100.00"
        "\n\n1 Office visit.\n\n2 Home visit.",
        "Service Rate Units Discount Total A 45.00 1 0.00 45.00 Total 0.00 45.00"
        "\n\n1 Office visit.",
        # A data row shorter than the marked rows.
        "Service Rate Units Discount Total A 45.00 1 0.00 45.00 "
        "B 30.00 2 5.00 55.00 C 5.00 100.00"
        "\n\n1 Office visit.\n\n2 Home visit.",
        # A total row of the marked rows' width is no data row.
        "Size Need Size Limit 24.00 1 298.00 2 546.00 Total 310.00 320.00 2,849.00"
        "\n\n1 Not the base; the amount is the base less the offset."
        "\n\n2 Not the base; the amount is a cap.",
        "Service Rate Units Total A 45.00 1 50.00 B 30.00 2 70.00 Total 75.00 120.00"
        "\n\n1 One visit.\n\n2 Two visits.",
        "Service Rate Units Total A 45.00 1 50.00 B 30.00 2 70.00 Total 75.00 120.00"
        "\n\n1 Office visit.\n\n2 Home visit.",
        # A row with no key word before it is no data row.
        "45.00 1 50.00 B 30.00 2 70.00\n75.00 120.00"
        "\n\n1 Office visit.\n\n2 Home visit.",
    ],
    ids=[
        "rate-units-total",
        "amount-months-total",
        "product",
        "every-row-marked",
        "short-total-row",
        "short-total-row-one-footnote",
        "short-data-row",
        "same-width-total-row",
        "same-width-total-row-number-words",
        "same-width-total-row-rates",
        "keyless-row",
    ],
)
def test_a_count_column_is_no_marker(readings, source):
    # `_assert_kept` also checks that the marker rules change no demand.
    _assert_kept(readings, source, MANUAL, {1.0})
    assert labels.footnote_marker_discharges(source) == ()


@pytest.mark.parametrize(
    "source",
    [
        "A 540.10 1 0.00 540.10 B 45.00 2 120.30 165.30"
        "\n\n1 Person households receive $291.\n\n2 Persons receive $535.",
        # With an unmarked row: the count word alone refuses.
        TABLE + "\n\n1 Person households receive $291.\n\n2 Persons receive $535.",
        # A count word among the first three words.
        TABLE + "\n\n1 Additional person adds $150.\n\n2 Additional people add $280.",
        TABLE
        + "\n\n1 Dependent households receive $291.\n\n2 Dependents receive $535.",
        # A number word as the first word.
        TABLE + "\n\n1 One visit is paid.\n\n2 Two or more visits are paid.",
    ],
    ids=[
        "household-sizes",
        "household-sizes-unmarked-row",
        "additional-person",
        "dependent-households",
        "number-word",
    ],
)
def test_a_label_that_counts_is_no_footnote(readings, source):
    _assert_kept(readings, source, MANUAL, {1.0, 2.0})
    assert labels.footnote_marker_discharges(source) == ()


def test_no_footnote_marker_outside_the_us():
    assert _rules(TABLE + FOOTNOTES, NON_US) == []


# -- B: enumerations whose items are sentences -----------------------------------


@pytest.mark.parametrize(
    "citation, source, released",
    [
        (
            REG,
            "When either condition exists, the manual procedure must be used: "
            "1) The papers presented are doubtful. 2) The office accepts papers "
            "from another agency within 10 days.",
            {1.0, 2.0},
        ),
        (
            DE,
            "1) Report the changes under DSSM 9085. 2) Process the change "
            "within 10 days. 3) Adjust the cases under DSSM 9086.",
            {1.0},
        ),
    ],
    ids=["lead-in", "section-label-stop"],
)
def test_sentence_enumeration_labels_are_released(readings, citation, source, released):
    _assert_released(readings, source, citation, released=released, demanded={10.0})
    # Every label of the run is discharged, also those that other readings
    # release already.
    ordinals = re.findall(r"(?<![\w(])[1-9]\)", source)
    assert _rules(source, citation).count(labels.RULE_SENTENCE_ENUMERATION) == len(
        ordinals
    )


def test_the_parenthesized_form_is_a_sentence_enumeration():
    source = (
        "When either condition exists, the manual procedure must be used: "
        "(1) The papers presented are doubtful. (2) The office accepts papers."
    )
    found = labels.sentence_enumeration_discharges(source, section_labels=())
    assert [item.record(source)["text"] for item in found] == ["(1)", "(2)"]


def test_a_full_stop_after_a_section_label_ends_a_sentence():
    source = (
        "1) Report the changes under DSSM 9085. 2) Process the change within 10 days."
    )
    sections = labels.section_label_discharges(source, corpus_citation_path=DE)
    assert [
        item.rule
        for item in labels.sentence_enumeration_discharges(
            source, section_labels=sections
        )
    ] == [labels.RULE_SENTENCE_ENUMERATION] * 2
    # Without the proven section label, `9085.` ends no sentence.
    assert labels.sentence_enumeration_discharges(source, section_labels=()) == ()


@pytest.mark.parametrize(
    "source, kept",
    [
        # A member after a quantity and a full stop: no list position.
        (
            "Apply these steps: 1) Ann reports the change. 2) Ben has a household "
            "size of 2. 3) Bob reports the change.",
            {1.0, 2.0, 3.0},
        ),
        # A gap.
        (
            "Apply these steps: 1) Ann reports the change. 2) Ben reports the "
            "change. 4) Bob reports the change.",
            {1.0, 4.0},
        ),
        # One label is no run.
        ("Apply this step: 1) Ann reports the change.", {1.0}),
        # The numbers count the items.
        ("Use these labels: 1) Adult. 2) Adults.", {1.0, 2.0}),
        # A lower case item.
        (
            "Apply these steps: 1) ann reports the change. 2) Ben reports it.",
            {1.0, 2.0},
        ),
        # One template: the items differ only in their numbers.
        (
            "Apply these steps: 1) Ann reports the change. 2) Ann reports the change.",
            {1.0, 2.0},
        ),
        # A lead-in that names a quantity.
        ("Household size: 1) The applicant. 2) The spouse.", {1.0, 2.0}),
        # A member after an abbreviation.
        (
            "Apply these steps: 1) Ann reports the change. 2) Ben reads pp. "
            "3) Bob reports.",
            {1.0, 2.0, 3.0},
        ),
        # Label 1 after the end of a sentence, with no lead-in.
        ("The office acts. 1) The applicant. 2) The spouse.", {1.0, 2.0}),
    ],
    ids=[
        "household-size-stop",
        "gap",
        "single",
        "count-series",
        "lower-case",
        "one-template",
        "quantity-lead-in",
        "abbreviation",
        "first-in-sentence",
    ],
)
def test_enumeration_look_alikes_keep_their_demand(readings, source, kept):
    _assert_kept(readings, source, REG, kept)
    assert labels.RULE_SENTENCE_ENUMERATION not in _rules(source, REG)


@pytest.mark.parametrize(
    "source",
    [
        "The grant pays: 1) Child gets $10 a month. 2) Children get $20 a month. "
        "3) Children get $30 a month.",
        # A count noun as the first word of an item.
        "Apply these rules: 1) Households report the change. 2) The office keeps "
        "the record.",
        # Number agreement with an irregular plural.
        "Use these labels: 1) Woman. 2) Women.",
    ],
    ids=["child-children", "count-noun-first", "irregular-agreement"],
)
def test_items_that_count_void_the_enumeration(readings, source):
    _assert_kept(readings, source, REG, {1.0, 2.0})
    assert labels.RULE_SENTENCE_ENUMERATION not in _rules(source, REG)


def test_a_count_series_is_refused_even_in_sentence_positions():
    source = "Use these labels: 1) Adult. 2) Adults."
    tokens = labels._enumeration_tokens(
        source, labels._LIST_FORMS["close"], frozenset()
    )
    assert [token.position for token in tokens] == ["lead", "sentence"]
    assert labels._enumeration_counts_its_items(tokens)


def test_the_dot_form_is_never_read_as_a_sentence_enumeration():
    source = (
        "Apply these steps: 1. The office reports the change. 2. The office "
        "keeps the record."
    )
    assert labels.sentence_enumeration_discharges(source, section_labels=()) == ()


# -- C: chart and table captions -------------------------------------------------

PIPE_TABLE = "Household Size | 1 to 3 | 4 | 5 or more\nFFY 2026 | $209 | $233 | $261"


def test_a_caption_paragraph_above_a_pipe_table_is_released(readings):
    source = "Chart 7\n\nStandard Deduction\n\n" + PIPE_TABLE
    _assert_released(
        readings, source, REG, released={7.0}, demanded={209.0, 233.0, 261.0}
    )
    assert _rules(source, REG) == [labels.RULE_CAPTION_LABEL]
    # An upper case cue and a letter suffix (released here by other readings
    # too).
    source = "TABLE 12B\n\n" + PIPE_TABLE
    assert _rules(source, REG) == [labels.RULE_CAPTION_LABEL]
    assert 12.0 not in _view(source, REG)


@pytest.mark.parametrize(
    "source",
    [
        # A reference inside a sentence.
        "The deduction is shown in Chart 7.\n\n" + PIPE_TABLE,
        # A caption paragraph with any other word.
        "Chart 7 Standard Deduction\n\n" + PIPE_TABLE,
        # No pipe table in the next two paragraphs.
        "Chart 7\n\nStandard Deduction\n\nThe amounts follow.\n\n" + PIPE_TABLE,
        "Chart 7\n\nThe deduction is $209 for every household.",
    ],
    ids=["in-sentence", "extra-words", "no-table-after-prose", "no-table"],
)
def test_caption_look_alikes_keep_their_demand(readings, source):
    _assert_kept(readings, source, REG, {7.0})
    assert labels.RULE_CAPTION_LABEL not in _rules(source, REG)


# -- D: form codes split after their dash ---------------------------------------


@pytest.mark.parametrize(
    "source, released",
    [
        (
            "Secondary checks use Form (INS) G- 845, submitted with a copy of "
            "the papers within 10 days.",
            845.0,
        ),
        ("Give the person Form I- 862. Act within 10 days.", 862.0),
    ],
    ids=["acronym", "plain"],
)
def test_a_split_form_code_is_released(readings, source, released):
    _assert_released(readings, source, REG, released={released}, demanded={10.0})
    assert _rules(source, REG) == [labels.RULE_FORM_SPLIT_TOKEN]


@pytest.mark.parametrize(
    "source, kept",
    [
        ("Use G- 845 for the check.", 845.0),
        ("Form G- 845 days apply.", 845.0),
        ("Form G- 8.45 is the rate.", 8.45),
        ("Form G-  845 is the notice.", 845.0),
        ("Form G- 845% is the rate.", 8.45),
        ("Form Gx- 845 is the notice.", 845.0),
    ],
    ids=["no-cue", "unit-word", "decimal", "two-spaces", "percent", "long-prefix"],
)
def test_form_code_look_alikes_keep_their_demand(readings, source, kept):
    _assert_kept(readings, source, REG, {kept})
    assert labels.RULE_FORM_SPLIT_TOKEN not in _rules(source, REG)


# -- quantities in prose stay demanded -------------------------------------------


@pytest.mark.parametrize(
    "source, kept",
    [
        (
            "A person who left foster care on the date of attaining 18 years of "
            "age is eligible.",
            18.0,
        ),
        (
            "A resident who does not meet the five-year residency requirement "
            "is not eligible.",
            5.0,
        ),
    ],
    ids=["age", "word-number"],
)
def test_quantities_in_prose_keep_their_demand(readings, source, kept):
    _assert_kept(readings, source, REG, {kept})
    assert _rules(source, REG) == []
