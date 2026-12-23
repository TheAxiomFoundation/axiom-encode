"""The History block of a New Jersey rule (`register-history/annotation-block`).

The stored body of a New Jersey Administrative Code section ends with one
`History HISTORY:` marker and the adoption notes of the section. The notes
leave complete-source numeric recall only when every sentence from the marker
to the end of the unit parses as a note form. Text before the marker is never
released, and one sentence that does not parse keeps every demand.

All source text here is synthetic.
"""

from __future__ import annotations

import functools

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

RULE_UNIT = "us-nj/regulation/njac/title-99/chapter-9/99-9-1.1"
OTHER_STATE = "us-zz/regulation/code/title-99/chapter-9/99-9-1.1"
MANUAL = "us-nj/manual/agency/handbook/page-3"
PROFILES = ("legacy", "en-US")
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
BLOCK = labels.RULE_HISTORY_BLOCK

ADOPTION = "Amended by R.1999 d.44, effective March 1, 1999."
SEE = "See: 30 N.J.R. 100(a), 31 New Jersey Register 200(b)."
RULE_TEXT = "The household reports a change within 15 days."
MARKER = "History HISTORY:"


def _view(source: str, citation: str, profile: str) -> list[float]:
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


def _typed(source: str, citation: str, profile: str) -> set[float]:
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


def _readings(source: str, citation: str, profile: str):
    return _view(source, citation, profile), _typed(source, citation, profile)


@pytest.fixture
def switched_off(monkeypatch):
    """The readings of a source with the History block rule switched off."""

    def readings(source: str, citation: str, profile: str):
        with monkeypatch.context() as patch:
            patch.setattr(labels, "history_block_discharges", lambda *a, **k: ())
            return _readings(source, citation, profile)

    return readings


def _block_spans(source: str, citation: str) -> list[str]:
    return [
        source[item.span[0] : item.span[1]]
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
        if item.rule == BLOCK
    ]


# (source, the discharged spans, the values that stay demanded).
RELEASED = [
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE}",
        [ADOPTION, SEE],
        [15.0],
        id="adoption-note-and-both-register-forms",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} New Rule, R.1999 d.44, effective March 1, 1999 "
        f"(operative April 2, 1999). {SEE} Recodified from N.J.A.C. 99:9-1.4 and "
        "amended by R.2004 d.18, effective May 3, 2004. See: 36 N.J.R. 28(a).",
        [
            "New Rule, R.1999 d.44, effective March 1, 1999 (operative April 2, 1999).",
            SEE,
            "Recodified from N.J.A.C. 99:9-1.4 and amended by R.2004 d.18, "
            "effective May 3, 2004.",
            "See: 36 N.J.R. 28(a).",
        ],
        [15.0],
        id="operative-date-and-recodification",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE} "
        'In (a)2, substituted "30 days" for "10 days". Rewrote the section. '
        "Former N.J.A.C. 99:9-1.6, Reports, recodified to N.J.A.C. 99:9-1.5.",
        [ADOPTION, SEE, "(a)2", "N.J.A.C. 99:9-1.6", "N.J.A.C. 99:9-1.5"],
        [10.0, 15.0, 30.0],
        id="editorial-note-keeps-the-quantities-it-quotes",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE} "
        "Text formerly codified at 98:76-1.7, deleted and replaced. The rules "
        "on hearings were deleted.",
        [ADOPTION, SEE, "98:76-1.7"],
        [15.0],
        id="sentences-that-name-a-section-or-hold-no-digit",
    ),
    pytest.param(
        f"{ADOPTION} {SEE} Substantially amended.",
        [ADOPTION, SEE],
        [],
        id="unit-that-is-its-history-block-alone",
    ),
]


@pytest.mark.parametrize(("source", "spans", "demanded"), RELEASED)
def test_parsed_block_releases_its_notes(switched_off, source, spans, demanded):
    assert _block_spans(source, RULE_UNIT) == spans
    for profile in PROFILES:
        off_view, off_typed = switched_off(source, RULE_UNIT, profile)
        on_view, on_typed = _readings(source, RULE_UNIT, profile)
        assert on_view == demanded, (profile, on_view)
        assert on_typed == set(demanded), (profile, on_typed)
        assert len(off_view) > len(on_view) and off_typed > on_typed, profile


# (source, citation): nothing is released, so the rule changes no reading.
KEPT = [
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} The household reports within 10 days. {SEE}",
        RULE_UNIT,
        id="one-sentence-that-does-not-parse",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE} The fee is $25.",
        RULE_UNIT,
        id="rule-text-after-the-notes",
    ),
    pytest.param(
        f'{RULE_TEXT} {MARKER} {ADOPTION} (a) "18" was "20" percent. {SEE}',
        RULE_UNIT,
        id="note-that-states-a-changed-rate",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} {MARKER} {SEE}",
        RULE_UNIT,
        id="two-markers",
    ),
    pytest.param(
        f"The office keeps the History HISTORY: {ADOPTION} {SEE}",
        RULE_UNIT,
        id="marker-inside-a-sentence",
    ),
    pytest.param(
        f"{RULE_TEXT} {ADOPTION} {SEE}",
        RULE_UNIT,
        id="notes-with-no-marker-after-rule-text",
    ),
    pytest.param(
        f"{ADOPTION} {SEE} The household reports within 10 days.",
        RULE_UNIT,
        id="unit-that-opens-with-a-note-and-states-a-rule",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} Rewrote the section in 2 parts.",
        RULE_UNIT,
        id="block-with-no-register-note",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} See: 30 households of 100(a) members.",
        RULE_UNIT,
        id="see-note-with-no-register",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE}",
        OTHER_STATE,
        id="another-state",
    ),
    pytest.param(
        f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE}",
        MANUAL,
        id="unit-that-is-not-a-regulation",
    ),
]


@pytest.mark.parametrize(("source", "citation"), KEPT)
def test_unparsed_block_keeps_every_demand(switched_off, source, citation):
    assert _block_spans(source, citation) == []
    for profile in PROFILES:
        assert _readings(source, citation, profile) == switched_off(
            source, citation, profile
        )


def test_value_before_the_marker_keeps_its_demand(switched_off):
    """`31` is a register volume in the block and a rule quantity before it."""

    source = f"The household reports a change within 31 days. {MARKER} {ADOPTION} {SEE}"
    for profile in PROFILES:
        off_view, _ = switched_off(source, RULE_UNIT, profile)
        on_view, on_typed = _readings(source, RULE_UNIT, profile)
        assert off_view.count(31.0) == 2
        assert on_view == [31.0] and on_typed == {31.0}


def test_note_that_does_not_parse_as_an_adoption_keeps_its_numbers():
    """An editorial sentence releases code designators only."""

    source = f"{RULE_TEXT} {MARKER} Amended to take effect within 45 days. {SEE}"
    assert _block_spans(source, RULE_UNIT) == [SEE]
    for profile in PROFILES:
        on_view, on_typed = _readings(source, RULE_UNIT, profile)
        assert on_view == [15.0, 45.0] and on_typed == {15.0, 45.0}


# Review round 1. (the sentence after the notes, the released spans, the values
# that stay demanded). A designator must end its clause; a number that a word
# follows is a quantity. A note with a tail that is no note form is no note.
QUANTITIES = [
    pytest.param(
        "Amended the rate, which was originally 12.5 percent, to 15 percent.",
        [ADOPTION, SEE],
        [12.5, 0.125],
        id="was-originally-a-rate",
    ),
    pytest.param(
        "Amended the multiplier, recodified to 1.5 times the limit.",
        [ADOPTION, SEE],
        [1.5],
        id="recodified-to-a-multiplier",
    ),
    pytest.param(
        "Added income of (b)5 dollars.",
        [ADOPTION, SEE],
        [5.0],
        id="paragraph-letter-before-an-amount",
    ),
    pytest.param(
        "Deleted office hours 10:30-4.30 daily.",
        [ADOPTION, SEE],
        [4.3],
        id="time-range-in-the-form-of-a-section-code",
    ),
    pytest.param(
        "Amended by R.1989 d.121, effective when the fee reaches $500.",
        [ADOPTION, SEE],
        [500.0],
        id="adoption-note-with-a-tail-that-is-no-date",
    ),
    pytest.param(
        "Amended by R.1989 d.121, effective February 21, 1989 for a fee of $500.",
        [ADOPTION, SEE],
        [500.0],
        id="adoption-note-that-goes-on-after-the-date",
    ),
    pytest.param(
        "Substituted (a)2 units for (a)12 units.",
        [ADOPTION, SEE],
        [2.0, 12.0],
        id="paragraph-form-before-a-word",
    ),
]


@pytest.mark.parametrize(("sentence", "spans", "demanded"), QUANTITIES)
def test_quantity_in_an_editorial_note_keeps_its_demand(sentence, spans, demanded):
    source = f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE} {sentence}"
    assert _block_spans(source, RULE_UNIT) == spans
    for profile in PROFILES:
        view, typed = _readings(source, RULE_UNIT, profile)
        # Every value that the sentence demands with no History block before it.
        alone_view, alone_typed = _readings(
            f"{RULE_TEXT} {sentence}", RULE_UNIT, profile
        )
        assert set(alone_view) <= set(view) and alone_typed <= typed, (profile, view)
        assert set(demanded) & set(view), (profile, view)


# Review round 1: a sentence of this kind voids the whole block.
VOIDING = [
    pytest.param(
        "See: 30 N.J.R. 100(a) and the resource limit of $3,000.",
        id="see-note-with-a-tail",
    ),
    pytest.param(
        "See: 30 N.J.R. 100(a), 31 N.J.R. 200(b), and $3,000.",
        id="see-note-with-an-amount-in-its-list",
    ),
    pytest.param("Staffing at 1:20-25 is kept.", id="ratio-and-range"),
    pytest.param(
        "The limit under 98:76-1.7 is 3 vehicles.",
        id="section-name-and-a-quantity",
    ),
    pytest.param("The household has 2 months to respond", id="unterminated-tail"),
]


@pytest.mark.parametrize("sentence", VOIDING)
def test_sentence_that_is_no_note_voids_the_block(switched_off, sentence):
    source = f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE} {sentence}"
    assert _block_spans(source, RULE_UNIT) == []
    for profile in PROFILES:
        assert _readings(source, RULE_UNIT, profile) == switched_off(
            source, RULE_UNIT, profile
        )


def test_text_before_the_marker_is_not_read(switched_off):
    """A note form before the marker, and a lower-case marker, release nothing."""

    before = f"{ADOPTION} {RULE_TEXT} {MARKER} {SEE}"
    assert _block_spans(before, RULE_UNIT) == [SEE]
    lower = f"{RULE_TEXT} history HISTORY: {ADOPTION} {SEE}"
    assert _block_spans(lower, RULE_UNIT) == []
    two = f"{RULE_TEXT} HISTORY: {ADOPTION} {MARKER} {SEE}"
    assert _block_spans(two, RULE_UNIT) == []
    no_note = f"{RULE_TEXT} {MARKER} Rewrote (a)2. Former N.J.A.C. 99:9-1.6, repealed."
    assert _block_spans(no_note, RULE_UNIT) == []
    opens_with_prose = f"Rewrote (a)2. {ADOPTION} {SEE}"
    assert _block_spans(opens_with_prose, RULE_UNIT) == []


def test_discharge_records_name_the_rule_and_the_note():
    source = f"{RULE_TEXT} {MARKER} {ADOPTION} {SEE}"
    records: list[dict] = []
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=RULE_UNIT,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        discharge_records=records,
    )
    block = [record for record in records if record["rule"] == BLOCK]
    assert [record["text"] for record in block] == [SEE]
    assert BLOCK in labels.STRUCTURAL_LABEL_RULES
