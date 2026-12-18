"""Marked example spans (`example-span/marked-illustration`).

A manual marks a worked example (`EXAMPLE:`, `EXAMPLE 2:`). The amounts of the
example are facts of an invented case. They leave complete-source numeric
recall only inside a span that opens with the marker, ends at the next
structural boundary and holds no proof excerpt of any rule of the module.
Every look-alike below keeps its demand.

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

UNIT = "us-zz/manual/agency/food-manual/page-12"
NON_US = "nz/manual/agency/food-manual/page-12"
PROFILES = ("legacy", "en-US")
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
EXAMPLE = labels.RULE_EXAMPLE_SPAN

RULE_TEXT = "The office excludes a vehicle worth less than $4,650."
CASE = "EXAMPLE: A household owns a car worth $7,050. Only $2,400 is counted."


def _module(*excerpts: str, citation: str = UNIT) -> str:
    """A module whose rules quote ``excerpts`` as proof."""

    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {},
            "rules": [
                {
                    "name": f"rule_{index}",
                    "kind": "derived",
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "source": {
                                    "corpus_citation_path": citation,
                                    "excerpt": excerpt,
                                },
                            }
                        ]
                    },
                }
                for index, excerpt in enumerate(excerpts)
            ],
        }
    )


def _view(source: str, citation: str, profile: str, content: str | None):
    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile=profile
            ),
            content=content,
        )
    )


def _typed(source: str, citation: str, profile: str, content: str) -> set[float]:
    analysis = sc.analyze_complete_source_unit(
        content,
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


def _readings(source: str, citation: str, profile: str, content: str):
    return (
        _view(source, citation, profile, content),
        _typed(source, citation, profile, content),
    )


@pytest.fixture
def switched_off(monkeypatch):
    """The readings of a source with the example span rule switched off."""

    def readings(source: str, citation: str, profile: str, content: str):
        with monkeypatch.context() as patch:
            patch.setattr(labels, "example_span_discharges", lambda *a, **k: ())
            return _readings(source, citation, profile, content)

    return readings


def _spans(source: str, citation: str, content: str | None) -> list[str]:
    proof_spans = sc._module_proof_excerpt_spans(
        content, source, corpus_citation_path=citation
    )
    return [
        source[item.span[0] : item.span[1]]
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation, proof_spans=proof_spans
        )
        if item.rule == EXAMPLE
    ]


# (source, the proof excerpts of the module, the released spans, the values
# that stay demanded).
RELEASED = [
    pytest.param(
        f"{RULE_TEXT} {CASE}",
        [RULE_TEXT],
        [CASE],
        [4650.0],
        id="example-after-the-rule",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE 2: A household owns a car worth $7,050. Only "
        "$2,400 is counted. EXAMPLE 3: A household owns a boat worth $1,000.",
        [RULE_TEXT],
        [
            "EXAMPLE 2: A household owns a car worth $7,050. Only $2,400 is counted.",
            "EXAMPLE 3: A household owns a boat worth $1,000.",
        ],
        [4650.0],
        id="numbered-examples",
    ),
    pytest.param(
        f"{RULE_TEXT}\n\nExample: A household owns a car worth $7,050.\n\n"
        "The office counts a boat worth more than $900.",
        [RULE_TEXT],
        ["Example: A household owns a car worth $7,050."],
        [900.0, 4650.0],
        id="span-ends-at-the-paragraph-break",
    ),
    pytest.param(
        f"{RULE_TEXT} {CASE} NOTE: The office counts a boat worth more than $900.",
        [RULE_TEXT],
        [CASE],
        [900.0, 4650.0],
        id="span-ends-at-the-next-capital-label",
    ),
    pytest.param(
        f"{RULE_TEXT} {CASE} 4520 Boats FOOD Manual 07/01/98 The office counts "
        "a boat worth more than $900.",
        [RULE_TEXT],
        [CASE],
        [900.0, 4650.0],
        id="span-ends-before-a-stamped-section-heading",
    ),
    pytest.param(
        f"{RULE_TEXT} {CASE} NOTE: A second car worth $7,050 is counted in full.",
        [RULE_TEXT],
        [CASE],
        [4650.0, 7050.0],
        id="same-value-outside-the-span-stays",
    ),
]


@pytest.mark.parametrize(("source", "excerpts", "spans", "demanded"), RELEASED)
def test_marked_example_span_is_released(
    switched_off, source, excerpts, spans, demanded
):
    content = _module(*excerpts)
    assert _spans(source, UNIT, content) == spans
    for profile in PROFILES:
        off_view, off_typed = switched_off(source, UNIT, profile, content)
        on_view, on_typed = _readings(source, UNIT, profile, content)
        assert set(demanded) <= set(on_view) and set(demanded) <= on_typed
        assert len(on_view) < len(off_view), (profile, on_view, off_view)
        assert on_typed <= off_typed and set(on_view) <= set(off_view)
        assert 2400.0 not in on_view and 2400.0 not in on_typed
        assert 1000.0 not in on_view and 1000.0 not in on_typed


# (source, the proof excerpts of the module, citation): nothing is released.
KEPT = [
    pytest.param(
        f"{RULE_TEXT} {CASE}",
        [RULE_TEXT, "Only $2,400 is counted."],
        UNIT,
        id="proof-atom-quotes-the-example",
    ),
    pytest.param(
        f"{RULE_TEXT} {CASE}",
        [f"{RULE_TEXT} EXAMPLE: A household owns a car"],
        UNIT,
        id="proof-atom-runs-into-the-example",
    ),
    pytest.param(
        f"{RULE_TEXT} {CASE}",
        [RULE_TEXT, "The office counts every boat."],
        UNIT,
        id="proof-atom-that-the-source-does-not-hold",
    ),
    pytest.param(
        f"{RULE_TEXT} Examples: A car worth $7,050. A boat worth $2,400.",
        [RULE_TEXT],
        UNIT,
        id="plural-opens-a-list-of-cases",
    ),
    pytest.param(
        f"{RULE_TEXT} For example, a car worth $7,050 is counted at $2,400.",
        [RULE_TEXT],
        UNIT,
        id="for-example-in-a-sentence",
    ),
    pytest.param(
        f"{RULE_TEXT} The office follows the EXAMPLE: a car worth $7,050 is "
        "counted at $2,400.",
        [RULE_TEXT],
        UNIT,
        id="marker-inside-a-sentence",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE A household owns a car worth $7,050.",
        [RULE_TEXT],
        UNIT,
        id="marker-with-no-colon",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A household owns a car worth $7,050. "
        + "The household reports the car to the office. " * 20
        + "Only $2,400 is counted.",
        [RULE_TEXT],
        UNIT,
        id="span-with-no-proven-end",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: 4520 Boats FOOD Manual 07/01/98 The office counts "
        "a boat worth more than $900.",
        [RULE_TEXT],
        UNIT,
        id="marker-directly-before-a-section-heading",
    ),
    pytest.param(
        f"{RULE_TEXT} {CASE}",
        [RULE_TEXT],
        NON_US,
        id="unit-outside-the-us",
    ),
]


@pytest.mark.parametrize(("source", "excerpts", "citation"), KEPT)
def test_look_alike_keeps_every_demand(switched_off, source, excerpts, citation):
    content = _module(*excerpts, citation=citation)
    assert _spans(source, citation, content) == []
    for profile in PROFILES:
        assert _readings(source, citation, profile, content) == switched_off(
            source, citation, profile, content
        )


def test_threshold_before_the_marker_keeps_its_demand():
    source = f"{RULE_TEXT} {CASE}"
    for profile in PROFILES:
        view, typed = _readings(source, UNIT, profile, _module(RULE_TEXT))
        assert view == [4650.0] and typed == {4650.0}


def test_quoted_example_keeps_its_amounts():
    """A rule that quotes the example encodes it: its amounts stay demanded."""

    source = f"{RULE_TEXT} {CASE}"
    content = _module(RULE_TEXT, "Only $2,400 is counted.")
    for profile in PROFILES:
        view, typed = _readings(source, UNIT, profile, content)
        assert {2400.0, 4650.0, 7050.0} <= set(view)
        assert {2400.0, 4650.0, 7050.0} <= typed


def test_occurrence_view_without_the_module_releases_nothing():
    source = f"{RULE_TEXT} {CASE}"
    assert _spans(source, UNIT, None) == []
    for profile in PROFILES:
        assert {2400.0, 4650.0, 7050.0} <= set(_view(source, UNIT, profile, None))


def test_module_that_quotes_nothing_of_the_unit_releases_nothing():
    source = f"{RULE_TEXT} {CASE}"
    for content in (
        _module(),
        _module(RULE_TEXT, citation="us-zz/manual/other/page-1"),
    ):
        assert _spans(source, UNIT, content) == []
        for profile in PROFILES:
            view, typed = _readings(source, UNIT, profile, content)
            assert {2400.0, 4650.0, 7050.0} <= set(view)
            assert {2400.0, 4650.0, 7050.0} <= typed


def test_module_that_does_not_parse_releases_nothing():
    source = f"{RULE_TEXT} {CASE}"
    assert (
        sc._module_proof_excerpt_spans("rules: [", source, corpus_citation_path=UNIT)
        is None
    )
    assert (
        sc._module_proof_excerpt_spans(
            "format: rulespec/v1", source, corpus_citation_path=UNIT
        )
        is None
    )


def test_discharge_record_names_the_rule_and_the_span():
    source = f"{RULE_TEXT} {CASE}"
    records: list[dict] = []
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=UNIT,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        discharge_records=records,
        content=_module(RULE_TEXT),
    )
    assert {r["text"] for r in records if r["rule"] == EXAMPLE} == {CASE}
    assert EXAMPLE in labels.STRUCTURAL_LABEL_RULES


TRAILING_RULE = (
    "Count it. Example: The child receives $600. The standard deduction is "
    "$300 for each unit."
)


def test_rule_sentence_that_the_module_quotes_voids_the_example_span():
    """A rule sentence that follows the example in its paragraph, and that a
    rule quotes, keeps the whole span demanded."""

    content = _module("Count it.", "The standard deduction is $300 for each unit.")
    assert _spans(TRAILING_RULE, UNIT, content) == []
    for profile in PROFILES:
        view, typed = _readings(TRAILING_RULE, UNIT, profile, content)
        assert view == [300.0, 600.0] and typed == {300.0, 600.0}


def test_documented_residual_unquoted_sentence_before_the_next_boundary():
    """Documents current behaviour: the span runs to the next structural
    boundary. A sentence that follows the example in the same paragraph, and
    that no rule quotes, is inside the span (PR body, residual for review)."""

    content = _module("Count it.")
    assert _spans(TRAILING_RULE, UNIT, content) == [
        "Example: The child receives $600. The standard deduction is $300 for "
        "each unit."
    ]
    for profile in PROFILES:
        view, typed = _readings(TRAILING_RULE, UNIT, profile, content)
        assert view == [] and typed == set()
