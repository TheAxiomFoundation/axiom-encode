"""The running header of a document's pages (`running-header/document-page-line`).

A unit that is one page of the Virginia SNAP manual holds the line that the
manual prints at the top of every page: the revision month and year, the
volume, the part, an optional appendix and the page. The line leaves
complete-source numeric recall only as one whole line at the top of a page unit
of that document. Every look-alike below keeps its demand.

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

PAGE = "us-va/manual/dss/snap/full-manual/page-40"
SECTION = "us-va/manual/dss/snap/full-manual/part-2"
OTHER_DOCUMENT = "us-va/manual/dss/tanf/full-manual/page-40"
PROFILES = ("legacy", "en-US")
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
HEADER = labels.RULE_RUNNING_HEADER

TITLE = "STATE DEPARTMENT OF SOCIAL SERVICES INCOME"
BODY = "The household reports a change within 15 days."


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
    """The readings of a source with the running header rule switched off."""

    def readings(source: str, citation: str, profile: str):
        with monkeypatch.context() as patch:
            patch.setattr(labels, "running_header_discharges", lambda *a, **k: ())
            return _readings(source, citation, profile)

    return readings


def _header_spans(source: str, citation: str) -> list[str]:
    return [
        source[item.span[0] : item.span[1]]
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
        if item.rule == HEADER
    ]


# (source, the header line, the values that stay demanded).
RELEASED = [
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME V, PART II, PAGE 12\n\n{BODY}",
        "10/24 VOLUME V, PART II, PAGE 12",
        [15.0],
        id="volume-part-page",
    ),
    pytest.param(
        f"{TITLE}\n\n07/23 VOLUME V, PART XXIV, APPENDIX II, PAGE 3\n\n{BODY}",
        "07/23 VOLUME V, PART XXIV, APPENDIX II, PAGE 3",
        [15.0],
        id="appendix",
    ),
    pytest.param(
        f"11/22 VOLUME V, PAGE iv\n\n{BODY}",
        "11/22 VOLUME V, PAGE iv",
        [15.0],
        id="front-matter-page-that-opens-the-unit",
    ),
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME V, PART II, PAGE 12\n\n"
        "The household reports within 10 days. The limit applies for 24 months.",
        "10/24 VOLUME V, PART II, PAGE 12",
        [10.0, 24.0],
        id="same-values-in-the-body-stay",
    ),
]


@pytest.mark.parametrize(("source", "header", "demanded"), RELEASED)
def test_header_line_is_released(switched_off, source, header, demanded):
    assert _header_spans(source, PAGE) == [header]
    for profile in PROFILES:
        off_view, off_typed = switched_off(source, PAGE, profile)
        on_view, on_typed = _readings(source, PAGE, profile)
        assert on_view == demanded, (profile, on_view)
        assert on_typed == set(demanded), (profile, on_typed)
        assert len(off_view) > len(on_view), (profile, off_view)


# (source, citation): nothing is released, so the rule changes no reading.
KEPT = [
    pytest.param(
        f"{TITLE}\n\nThe limit applies for 10/24 months.\n\n{BODY}",
        PAGE,
        id="fraction-in-body-text",
    ),
    pytest.param(
        f"{TITLE}\n\nSee 10/24 VOLUME V, PART II, PAGE 12 for the limit.\n\n{BODY}",
        PAGE,
        id="header-form-inside-a-sentence",
    ),
    pytest.param(
        f"{TITLE} 10/24 VOLUME V, PART II, PAGE 12 {BODY}",
        PAGE,
        id="header-form-that-is-not-a-whole-line",
    ),
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME V, PART II, PAGE 12, 30 days\n\n{BODY}",
        PAGE,
        id="line-that-goes-on-after-the-page",
    ),
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME 5, PART 2, PAGE 12\n\n{BODY}",
        PAGE,
        id="volume-that-is-not-a-roman-numeral",
    ),
    pytest.param(
        f"{TITLE}\n\n13/24 VOLUME V, PART II, PAGE 12\n\n{BODY}",
        PAGE,
        id="month-that-is-no-month",
    ),
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME V\n\n{BODY}",
        PAGE,
        id="header-with-no-page",
    ),
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME V, PART II, PAGE 12\n\n{BODY}\n\n"
        "10/24 VOLUME V, PART II, PAGE 13",
        PAGE,
        id="two-header-lines",
    ),
    pytest.param(
        f"{TITLE}\n\n{BODY}\n\nThe office decides.\n\n"
        "10/24 VOLUME V, PART II, PAGE 12\n\nThe fee is $25.",
        PAGE,
        id="header-line-that-is-not-at-the-top",
    ),
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME V, PART II, PAGE 12\n\n{BODY}",
        SECTION,
        id="unit-that-is-not-a-page",
    ),
    pytest.param(
        f"{TITLE}\n\n10/24 VOLUME V, PART II, PAGE 12\n\n{BODY}",
        OTHER_DOCUMENT,
        id="document-with-no-recorded-header",
    ),
]


@pytest.mark.parametrize(("source", "citation"), KEPT)
def test_look_alike_keeps_every_demand(switched_off, source, citation):
    assert _header_spans(source, citation) == []
    for profile in PROFILES:
        assert _readings(source, citation, profile) == switched_off(
            source, citation, profile
        )


def test_look_alikes_hold_a_demanded_header_number(switched_off):
    """The look-alike sources still demand the month or the year."""

    source = f"{TITLE}\n\nThe limit applies for 10/24 months.\n\n{BODY}"
    view, typed = _readings(source, PAGE, "legacy")
    assert {10.0, 24.0} & set(view) and {10.0, 24.0} & typed


def test_discharge_record_names_the_rule_and_the_line():
    header = "10/24 VOLUME V, PART II, PAGE 12"
    source = f"{TITLE}\n\n{header}\n\n{BODY}"
    records: list[dict] = []
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=PAGE,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        discharge_records=records,
    )
    assert [r["text"] for r in records if r["rule"] == HEADER] == [header]
    assert HEADER in labels.STRUCTURAL_LABEL_RULES
