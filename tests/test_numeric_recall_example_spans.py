"""Marked example spans (`example-span/marked-illustration`).

A manual marks a worked example (`EXAMPLE:`, `EXAMPLE 2:`). The amounts of the
example are facts of an invented case. They leave complete-source numeric
recall only inside a span that directly follows proof evidence (``excerpt`` or
``quote``) of the unit, opens with the marker, ends at the first sentence stop
or an earlier boundary, and holds no proof evidence of any rule of the module.
Every look-alike below, and all rule text after the example, keeps its demand.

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
CASE = "EXAMPLE: A household owns a car worth $7,050 and only $2,400 is counted."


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
    proof_evidence = sc._module_proof_evidence_spans(
        content, source, corpus_citation_path=citation
    )
    return [
        source[item.span[0] : item.span[1]]
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation, proof_evidence=proof_evidence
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
        f"{RULE_TEXT} EXAMPLE 2: A household owns a car worth $7,050 and only "
        "$2,400 is counted. EXAMPLE 3: A household owns a boat worth $1,000.",
        [RULE_TEXT],
        # The second example follows the first, not encoded rule text.
        [
            "EXAMPLE 2: A household owns a car worth $7,050 and only $2,400 is "
            "counted.",
        ],
        [1000.0, 4650.0],
        id="numbered-examples",
    ),
    pytest.param(
        f"{RULE_TEXT} Example: A household owns a car worth $7,050.\n\n"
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
    pytest.param(
        f"{RULE_TEXT} Example B: A household owns a car worth $7,050 and only "
        "$2,400\nis counted. The office counts a boat worth more than $900.",
        [RULE_TEXT],
        ["Example B: A household owns a car worth $7,050 and only $2,400"],
        [900.0, 4650.0],
        id="letter-label-span-ends-at-the-line-end",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A household pays $2,400.50 a year for a car worth "
        "$7,050. The office counts a boat worth more than $900.",
        [RULE_TEXT],
        ["EXAMPLE: A household pays $2,400.50 a year for a car worth $7,050."],
        [900.0, 4650.0],
        id="decimal-point-is-no-sentence-stop",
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
        for value in (2400.0, 2400.5, 1000.0, 7050.0):
            if value not in demanded:
                assert value not in on_view and value not in on_typed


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
        f"{RULE_TEXT} EXAMPLE: A household owns a car worth $7,050"
        + " and reports the car to the office" * 30
        + " and only $2,400 is counted.",
        [RULE_TEXT],
        UNIT,
        id="sentence-longer-than-the-window",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A household owns a car worth $7,050 and only "
        "$2,400 is counted",
        [RULE_TEXT],
        UNIT,
        id="span-reaches-the-end-of-the-unit-without-a-stop",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A household owns a car worth $7,050 4520 Boats "
        "FOOD Manual 07/01/98 The office counts a boat worth more than $900.",
        [RULE_TEXT],
        UNIT,
        id="stamped-section-heading-inside-the-sentence",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE:\tA household owns a car worth $7,050.",
        [RULE_TEXT],
        UNIT,
        id="tab-after-the-marker-leaves-no-span",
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
    pytest.param(
        # A lost sentence stop: rule text runs on after the example amount.
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050 The office counts boats over $900.",
        [RULE_TEXT],
        UNIT,
        id="capitalised-word-after-an-amount-without-a-stop",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A household owns a car Sally bought for $7,050.",
        [RULE_TEXT],
        UNIT,
        id="proper-noun-mid-sentence-costs-the-release",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: Income limit 1 person $1,000 2 persons $1,500 3 "
        "persons $2,000.",
        [RULE_TEXT],
        UNIT,
        id="table-row-of-amounts",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050 $2,400 counted.",
        [RULE_TEXT],
        UNIT,
        id="amount-after-an-amount",
    ),
    *(
        pytest.param(
            # A lost sentence stop that no lower-case-then-capital test sees.
            f"{RULE_TEXT} EXAMPLE: {tail}",
            [RULE_TEXT],
            UNIT,
            id=f"lost-stop-{label}",
        )
        for tail, label in (
            ("A car worth $7,050 A boat over $900 is counted.", "article"),
            ("A car worth $7,050 I count boats over $900.", "pronoun-i"),
            ("A car worth $7,050 SNAP counts boats over $900.", "initialism"),
            (
                "A car worth $7,050 USD The office counts boats over $900.",
                "currency-code",
            ),
            (
                "A car worth $7,050 (market value) The office counts boats over $900.",
                "after-a-parenthesis",
            ),
            (
                'A car is "worth $7,050" The office counts boats over $900.',
                "after-a-closing-quote",
            ),
        )
    ),
    pytest.param(
        # `(` before the marker: an open parenthetical is no marker.
        f"{RULE_TEXT} (Example: A household owns a car worth $7,050.)",
        [RULE_TEXT],
        UNIT,
        id="marker-inside-a-parenthetical",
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
        sc._module_proof_evidence_spans("rules: [", source, corpus_citation_path=UNIT)
        is None
    )
    assert (
        sc._module_proof_evidence_spans(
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


def test_quoted_rule_sentence_after_the_example_keeps_its_demand():
    """A rule sentence that follows the example in its paragraph, and that a
    rule quotes, is outside the span and keeps its demand."""

    content = _module("Count it.", "The standard deduction is $300 for each unit.")
    assert _spans(TRAILING_RULE, UNIT, content) == ["Example: The child receives $600."]
    for profile in PROFILES:
        view, typed = _readings(TRAILING_RULE, UNIT, profile, content)
        assert view == [300.0] and typed == {300.0}


def test_unquoted_rule_sentence_after_the_example_keeps_its_demand():
    """A rule sentence that follows the example in its paragraph, and that no
    rule quotes, is outside the span: only the example sentence is released."""

    content = _module("Count it.")
    assert _spans(TRAILING_RULE, UNIT, content) == ["Example: The child receives $600."]
    for profile in PROFILES:
        view, typed = _readings(TRAILING_RULE, UNIT, profile, content)
        assert view == [300.0] and typed == {300.0}


# (source, the values that rule text after the example keeps demanded). The
# module quotes only the rule sentence before the example.
AFTER_THE_EXAMPLE = [
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050. Note: The office counts boats "
        "over $900.",
        [900.0],
        id="mixed-case-label",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050 note: boats over $900 count.",
        [900.0],
        id="lower-case-label-without-a-stop",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050.  NOTE: Boats over $900 count.",
        [900.0],
        id="two-spaces-before-the-label",
    ),
    pytest.param(
        f'{RULE_TEXT} EXAMPLE: The worker said "a car worth $7,050." NOTE: Boats '
        "over $900 count.",
        [900.0],
        id="label-after-a-closing-quote",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: Is a car worth $7,050 counted? NOTE: Boats over "
        "$900 count.",
        [900.0],
        id="label-after-a-question-mark",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050 is counted! NOTE: Boats over "
        "$900 count.",
        [900.0],
        id="label-after-an-exclamation-mark",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: The car counts as follows: NOTE: Boats over $900 count.",
        [900.0],
        id="label-after-a-colon",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050.\n2. The office counts boats "
        "over $900.",
        [900.0],
        id="list-ordinal-after-a-single-newline",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050\n2. The office counts boats "
        "over $900.",
        [900.0],
        id="list-ordinal-after-a-newline-without-a-stop",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050\nBoats\nThe office counts "
        "boats over $900.",
        [900.0],
        id="unstamped-heading-after-a-newline",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050; the office counts boats over $900.",
        [900.0],
        id="semicolon",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050 (b) The office counts boats "
        "over $900.",
        [900.0],
        id="inline-list-label",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050    The office counts boats "
        "over $900.",
        [900.0],
        id="column-gap",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050 \u2022 The office counts boats "
        "over $900.",
        [900.0],
        id="bullet",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050\u2014the office counts boats "
        "over $900.",
        [900.0],
        id="em-dash",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050\u2010the office counts boats "
        "over $900.",
        [900.0],
        id="hyphen-u2010",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050\u2011the office counts boats "
        "over $900.",
        [900.0],
        id="non-breaking-hyphen-u2011",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A car worth $7,050--the office counts boats over $900.",
        [900.0],
        id="double-hyphen",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A household owns a car worth $7,050. Only $2,400 "
        "is counted.",
        [2400.0],
        id="second-sentence-of-the-example",
    ),
    pytest.param(
        f"{RULE_TEXT} EXAMPLE: A U.S. citizen owns a car worth $7,050.",
        [7050.0],
        id="abbreviation-ends-the-span-early",
    ),
]


@pytest.mark.parametrize(("source", "demanded"), AFTER_THE_EXAMPLE)
def test_text_after_the_example_sentence_keeps_its_demand(
    switched_off, source, demanded
):
    content = _module(RULE_TEXT)
    for profile in PROFILES:
        off_view, off_typed = switched_off(source, UNIT, profile, content)
        on_view, on_typed = _readings(source, UNIT, profile, content)
        assert {4650.0, *demanded} <= set(on_view), (profile, on_view)
        assert {4650.0, *demanded} <= on_typed, (profile, on_typed)
        assert on_typed <= off_typed and set(on_view) <= set(off_view)


# -- proof evidence of the module: `excerpt` and `quote` ----------------------


def _atom(text: str | None = None, *, field: str = "excerpt", **extra) -> dict:
    source = {"corpus_citation_path": UNIT}
    if text is not None:
        source[field] = text
    source.update(extra.pop("source", {}))
    return {"path": "versions[0].formula", "source": source, **extra}


def _atoms_module(*rules) -> str:
    """A module of ``rules``: each is a list of atoms or a raw rule value."""

    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {},
            "rules": [
                {"name": f"rule_{index}", "proof": {"atoms": rule}}
                if isinstance(rule, list)
                else rule
                for index, rule in enumerate(rules)
            ],
        },
        allow_unicode=True,
    )


INSIDE = "only $2,400 is counted"
SOURCE = f"{RULE_TEXT} {CASE}"

# Modules whose proof evidence touches the example span: nothing is released.
EVIDENCE_IN_THE_SPAN = [
    pytest.param(
        _atoms_module([_atom(RULE_TEXT)], [_atom(INSIDE, field="quote")]),
        id="quote-only-atom-inside-the-span",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT, source={"quote": INSIDE})],
        ),
        id="excerpt-outside-and-quote-inside",
    ),
    pytest.param(
        _atoms_module(
            [_atom(INSIDE, source={"quote": RULE_TEXT})],
        ),
        id="excerpt-inside-and-quote-outside",
    ),
    pytest.param(
        _atoms_module(
            [
                _atom(RULE_TEXT),
                {"path": "", "source": {"corpus_citation_path": UNIT, "quote": INSIDE}},
            ],
        ),
        id="atom-with-an-empty-path",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT)],
            [_atom(INSIDE, source={"corpus_citation_path": f"{UNIT}/a"})],
        ),
        id="child-path-citation-inside-the-span",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT)],
            [_atom(INSIDE, source={"corpus_citation_path": "us-zz/other/page-3"})],
        ),
        id="other-unit-citation-whose-text-is-inside-the-span",
    ),
    pytest.param(
        _atoms_module(
            {
                "name": "rule_meta",
                "metadata": {"proof": {"atoms": [_atom(INSIDE, field="quote")]}},
                "proof": {"atoms": [_atom(RULE_TEXT)]},
            },
        ),
        id="metadata-proof-quote-inside-the-span",
    ),
    pytest.param(
        _atoms_module(
            {
                "name": "rule_version",
                "proof": {"atoms": [_atom(RULE_TEXT)]},
                "versions": [{"proof": {"atoms": [_atom(INSIDE)]}}],
            },
        ),
        id="version-proof-inside-the-span",
    ),
    pytest.param(
        _atoms_module(
            {
                "name": "rule_version",
                "proof": {"atoms": [_atom(RULE_TEXT)]},
                "versions": [
                    {},
                    {"metadata": {"proof": {"atoms": [_atom(INSIDE, field="quote")]}}},
                ],
            },
        ),
        id="version-metadata-proof-inside-the-span",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT)],
            [
                _atom(
                    "Only $2,400 is counted",
                    source={"corpus_citation_path": "us-zz/other/page-3"},
                )
            ],
        ),
        id="typographic-variant-inside-the-span",
    ),
]


@pytest.mark.parametrize("content", EVIDENCE_IN_THE_SPAN)
def test_proof_evidence_in_the_span_keeps_every_demand(switched_off, content):
    evidence = sc._module_proof_evidence_spans(
        content, SOURCE, corpus_citation_path=UNIT
    )
    assert evidence is not None and evidence.of_unit
    assert _spans(SOURCE, UNIT, content) == []
    for profile in PROFILES:
        view, typed = _readings(SOURCE, UNIT, profile, content)
        assert {2400.0, 4650.0, 7050.0} <= set(view)
        assert (view, typed) == switched_off(SOURCE, UNIT, profile, content)


# Modules whose proof evidence positions are not known: ``None``.
EVIDENCE_UNKNOWN = [
    pytest.param(
        _atoms_module([_atom(RULE_TEXT)], "not a rule"),
        id="non-dict-rule",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT)],
            [
                _atom(
                    "The office counts every boat.",
                    source={"corpus_citation_path": f"{UNIT}/a"},
                )
            ],
        ),
        id="child-path-citation-whose-text-is-absent",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT, source={"quote": "The office counts every boat."})]
        ),
        id="quote-of-this-unit-that-is-absent",
    ),
    pytest.param(
        _atoms_module(
            [
                _atom(RULE_TEXT),
                {"source": {"excerpt": "The office counts every boat."}},
            ]
        ),
        id="atom-without-a-citation-whose-text-is-absent",
    ),
    pytest.param(
        _atoms_module([_atom(RULE_TEXT), "not an atom"]),
        id="non-dict-atom",
    ),
    pytest.param(
        _atoms_module([_atom(RULE_TEXT), {"source": "not a source"}]),
        id="non-dict-source",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT)], {"name": "rule_x", "proof": {"atoms": "none"}}
        ),
        id="atoms-that-are-no-list",
    ),
    pytest.param(
        _atoms_module([_atom(RULE_TEXT)], {"name": "rule_x", "proof": "none"}),
        id="proof-that-is-no-mapping",
    ),
    pytest.param(
        _atoms_module(
            [_atom(RULE_TEXT), _atom(RULE_TEXT, source={"corpus_citation_path": 7})]
        ),
        id="citation-path-that-is-a-number",
    ),
    pytest.param(
        _atoms_module(
            [
                _atom(RULE_TEXT),
                _atom(RULE_TEXT, source={"corpus_citation_path": [UNIT]}),
            ]
        ),
        id="citation-path-that-is-a-list",
    ),
    pytest.param(
        _atoms_module(
            {
                "name": "rule_version",
                "proof": {"atoms": [_atom(RULE_TEXT)]},
                "versions": {"proof": {"atoms": [_atom(RULE_TEXT)]}},
            }
        ),
        id="versions-that-are-no-list",
    ),
    pytest.param(
        _atoms_module(
            {
                "name": "rule_version",
                "proof": {"atoms": [_atom(RULE_TEXT)]},
                "versions": ["not a version"],
            }
        ),
        id="version-that-is-no-mapping",
    ),
    pytest.param(
        _atoms_module(
            {
                "name": "rule_version",
                "proof": {"atoms": [_atom(RULE_TEXT)]},
                "versions": [
                    {"proof": {"atoms": [_atom("The office counts every boat.")]}}
                ],
            }
        ),
        id="version-proof-text-that-is-absent",
    ),
    pytest.param(
        _atoms_module([_atom(RULE_TEXT), _atom("Only $2,400 is counted")]),
        id="typographic-only-match-of-this-unit",
    ),
]


@pytest.mark.parametrize("content", EVIDENCE_UNKNOWN)
def test_unknown_proof_evidence_releases_nothing(switched_off, content):
    assert (
        sc._module_proof_evidence_spans(content, SOURCE, corpus_citation_path=UNIT)
        is None
    )
    assert _spans(SOURCE, UNIT, content) == []
    for profile in PROFILES:
        assert _readings(SOURCE, UNIT, profile, content) == switched_off(
            SOURCE, UNIT, profile, content
        )


def test_excerpt_that_occurs_twice_counts_both_occurrences(switched_off):
    """An excerpt found both before the example and inside it touches the
    span through its second occurrence."""

    source = (
        f"{RULE_TEXT} EXAMPLE: A household owns a vehicle worth less than "
        "$4,650 and a car worth $7,050."
    )
    excerpt = "a vehicle worth less than $4,650"
    content = _atoms_module([_atom(excerpt)])
    spans = sc._module_proof_evidence_spans(content, source, corpus_citation_path=UNIT)
    assert spans is not None and len(spans.located) == len(spans.of_unit) == 2
    assert _spans(source, UNIT, content) == []
    for profile in PROFILES:
        view, typed = _readings(source, UNIT, profile, content)
        assert 7050.0 in view and 7050.0 in typed
        assert (view, typed) == switched_off(source, UNIT, profile, content)


def test_evidence_outside_the_span_still_releases_it():
    """The control for the cases above: the same atom shapes, with every
    evidence text outside the span, release the example sentence."""

    for content in (
        _atoms_module([_atom(RULE_TEXT)], [_atom(RULE_TEXT, field="quote")]),
        _atoms_module([_atom(RULE_TEXT, source={"quote": RULE_TEXT})]),
        _atoms_module(
            [{"path": "", "source": {"corpus_citation_path": UNIT, "quote": RULE_TEXT}}]
        ),
    ):
        assert _spans(SOURCE, UNIT, content) == [CASE]


# -- the example must directly follow rule text that the module encodes -------

#: One-sentence rules under an example label: each states a real rule value.
LABELLED_RULES = [
    ("Example: Households with income over $2,000 are ineligible.", [2000.0]),
    ("EXAMPLE: The resource limit is $2,000 for each household.", [2000.0]),
    ("EXAMPLE: If income exceeds $2,000, the household is ineligible.", [2000.0]),
    (
        "EXAMPLE: A car worth $7,050 and the office counts boats over $900.",
        [900.0, 7050.0],
    ),
    (
        "EXAMPLE: A car worth $7,050 The office counts boats over $900.",
        [900.0, 7050.0],
    ),
]
#: Where the labelled sentence stands, and what the module quotes.
PLACEMENTS = [
    ("{rule}", (), "module-quotes-nothing"),
    ("{rule}", (RULE_TEXT,), "start-of-unit-quote-absent"),
    ("{rule} " + RULE_TEXT, (RULE_TEXT,), "start-of-unit-quote-after"),
    ("{rule}\n" + RULE_TEXT, (RULE_TEXT,), "start-of-unit-quote-next-line"),
    (RULE_TEXT + "\n{rule}", (RULE_TEXT,), "start-of-line-after-the-quote"),
    (RULE_TEXT + "\n\n{rule}", (RULE_TEXT,), "start-of-paragraph"),
    (RULE_TEXT + "\n  {rule}", (RULE_TEXT,), "indented-line-after-the-quote"),
    (
        RULE_TEXT + " The office reviews each case. {rule}",
        (RULE_TEXT,),
        "unquoted-sentence-between",
    ),
    (RULE_TEXT + "\n{rule}", ("The office excludes",), "quote-ends-a-line-up"),
]


@pytest.mark.parametrize(
    ("source", "excerpts", "demanded"),
    [
        pytest.param(
            placement.format(rule=rule),
            list(excerpts),
            demanded,
            id=f"{label}-{index}",
        )
        for index, (rule, demanded) in enumerate(LABELLED_RULES)
        for placement, excerpts, label in PLACEMENTS
    ],
)
def test_labelled_rule_that_follows_no_encoded_text_keeps_its_demand(
    switched_off, source, excerpts, demanded
):
    content = _module(*excerpts) if excerpts else _module()
    evidence = sc._module_proof_evidence_spans(
        content, source, corpus_citation_path=UNIT
    )
    if excerpts and RULE_TEXT not in source:
        assert evidence is None
    assert _spans(source, UNIT, content) == []
    for profile in PROFILES:
        view, typed = _readings(source, UNIT, profile, content)
        assert set(demanded) <= set(view) and set(demanded) <= typed
        assert (view, typed) == switched_off(source, UNIT, profile, content)


def test_evidence_of_another_unit_does_not_anchor_the_example(switched_off):
    """Rule text before the marker that only an atom of another unit quotes
    proves nothing about this module's encoding of this unit."""

    source = f"{RULE_TEXT} {CASE}\nThe office counts every boat."
    content = _atoms_module(
        [_atom(RULE_TEXT, source={"corpus_citation_path": "us-zz/other/page-3"})],
        [_atom("The office counts every boat.")],
    )
    evidence = sc._module_proof_evidence_spans(
        content, source, corpus_citation_path=UNIT
    )
    assert evidence is not None and evidence.of_unit
    assert _spans(source, UNIT, content) == []
    for profile in PROFILES:
        assert _readings(source, UNIT, profile, content) == switched_off(
            source, UNIT, profile, content
        )


def test_quote_that_ends_before_the_marker_anchors_the_example():
    content = _atoms_module(
        [_atom("excludes a vehicle", field="quote")], [_atom(RULE_TEXT, field="quote")]
    )
    assert _spans(SOURCE, UNIT, content) == [CASE]
    assert _spans(SOURCE, UNIT, _atoms_module([_atom("excludes a vehicle")])) == []


def test_labelled_one_sentence_rule_after_quoted_rule_text_is_released():
    """Accepted by design: the document labels the sentence as an example, and
    it directly follows rule text that the module quotes, on the same line. The
    label is the document's statement that the sentence illustrates the rule.
    The same sentence at the start of a line or of the unit keeps its demand
    (`test_labelled_rule_that_follows_no_encoded_text_keeps_its_demand`)."""

    sentence = "Example: Households with income over $2,000 are ineligible."
    source = f"{RULE_TEXT} {sentence}"
    content = _module(RULE_TEXT)
    assert _spans(source, UNIT, content) == [sentence]
    for profile in PROFILES:
        view, typed = _readings(source, UNIT, profile, content)
        assert view == [4650.0] and typed == {4650.0}


def test_parenthetical_close_before_the_marker_anchors_the_example():
    """`)` in the anchor gap: the quoted rule sentence ends with a parenthetical
    whose closing bracket the quote leaves out."""

    source = f"The office excludes a vehicle (see 4520) {CASE}"
    assert _spans(source, UNIT, _module("The office excludes a vehicle (see 4520")) == [
        CASE
    ]


def test_citation_of_the_unit_compares_case_sensitively():
    """Proof validation resolves citations case-sensitively: a citation that
    differs from the unit only in case is another unit. Its text neither
    anchors an example nor must be found here."""

    other_case = UNIT.upper()
    anchor_elsewhere = _atoms_module(
        [_atom(RULE_TEXT, source={"corpus_citation_path": other_case})]
    )
    evidence = sc._module_proof_evidence_spans(
        anchor_elsewhere, SOURCE, corpus_citation_path=UNIT
    )
    assert evidence is not None and evidence.located and not evidence.of_unit
    assert _spans(SOURCE, UNIT, anchor_elsewhere) == []
    absent_elsewhere = _atoms_module(
        [_atom(RULE_TEXT)],
        [
            _atom(
                "The office counts every boat.",
                source={"corpus_citation_path": other_case},
            )
        ],
    )
    assert _spans(SOURCE, UNIT, absent_elsewhere) == [CASE]


def test_version_proof_anchors_the_example():
    content = _atoms_module(
        {"name": "rule_version", "versions": [{"proof": {"atoms": [_atom(RULE_TEXT)]}}]}
    )
    assert _spans(SOURCE, UNIT, content) == [CASE]
