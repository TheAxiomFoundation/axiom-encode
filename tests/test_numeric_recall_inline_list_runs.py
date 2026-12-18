"""Labels of a list that is flattened into running text (`list-ordinal/inline-run`).

The corpus stores the body of a manual page as running text, so the items of
a numbered list stand on one line. A label leaves complete-source numeric
recall only inside a proven run: labels `N.` in strict sequence, each in a
list position, with an opening proof. Every look-alike below keeps its demand.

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

PAGE = "us-zz/manual/agency/food-manual/page-12"
BLOCK = "us-zz/regulation/agency/chapter-9/block-4"
NON_US = "nz/regulation/agency/chapter-9/block-4"
PROFILES = ("legacy", "en-US")
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
INLINE = labels.RULE_INLINE_LIST_ORDINAL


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
    """The values typed numeric recall demands of a module without scalars."""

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
    """The readings of a source with the inline run rule switched off."""

    def readings(source: str, citation: str, profile: str):
        with monkeypatch.context() as patch:
            patch.setattr(labels, "inline_list_ordinal_discharges", lambda *a, **k: ())
            return _readings(source, citation, profile)

    return readings


def _inline_labels(source: str, citation: str) -> list[str]:
    return [
        source[item.span[0] : item.span[1]]
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
        if item.rule == INLINE
    ]


RELEASED = [
    pytest.param(
        "The office checks the following: 1. Identity of the applicant. "
        "2. Residence of the household. 3. Income of each member.",
        BLOCK,
        [1.0, 2.0, 3.0],
        [],
        id="lead-in-run",
    ),
    pytest.param(
        "A household is exempt in these cases: 1. Every member is elderly. "
        "2. Every member is disabled.",
        BLOCK,
        [1.0, 2.0],
        [],
        id="lead-in-run-of-two",
    ),
    pytest.param(
        "The office checks the following: 1. Identity of the applicant. "
        "2. Residence for the last 30 days. 3. Income of each member.",
        BLOCK,
        [1.0, 2.0, 3.0],
        [30.0],
        id="a-value-inside-an-item-stays",
    ),
    pytest.param(
        "Medical Deductions ABC Manual 01/01/2021 1. Ambulance costs. "
        "2. Braces for limbs. 3. Crutches.",
        BLOCK,
        [1.0, 2.0, 3.0],
        [],
        id="run-that-opens-a-section-body",
    ),
    pytest.param(
        "Examples of payments include the following payments. 1. Tax refunds, "
        "rebates, or credits. 2. Child support from a tax refund. Other support "
        "is income. 3. Loans of 250 dollars or more.",
        BLOCK,
        [1.0, 2.0, 3.0],
        [250.0],
        id="sentence-run-of-three",
    ),
    pytest.param(
        "and the applicant signs the form. 4. Verify the address. 5. Record "
        "the date. 6. Close the case after 10 days.",
        PAGE,
        [4.0, 5.0, 6.0],
        [10.0],
        id="page-that-continues-a-run",
    ),
]


@pytest.mark.parametrize(("source", "citation", "released", "demanded"), RELEASED)
def test_inline_run_releases_its_labels(
    switched_off, source, citation, released, demanded
):
    for profile in PROFILES:
        off_view, off_typed = switched_off(source, citation, profile)
        on_view, on_typed = _readings(source, citation, profile)
        assert set(released) <= set(off_view) and set(released) <= off_typed
        assert not set(on_view) & set(released), (profile, on_view)
        assert on_typed == off_typed - set(released), (profile, on_typed)
        assert set(demanded) <= set(on_view) and set(demanded) <= on_typed
        assert set(on_view) <= set(off_view), profile
    assert _inline_labels(source, citation) == [f"{value:g}" for value in released]


KEPT = [
    # Review round 1: the number counts or keys the item (structural test).
    pytest.param(
        "Shelter cap by bedrooms: 1. Bedroom units are capped at $500. "
        "2. Bedroom units are capped at $700.",
        BLOCK,
        [1.0, 2.0, 500.0, 700.0],
        id="schedule-keyed-by-the-number",
    ),
    pytest.param(
        "Penalty by violation: 1. Violation ends the benefit for one month. "
        "2. Violations end it for three months. 3. Violations end it for good.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="number-agrees-with-the-first-noun",
    ),
    # Review round 2: a continued run in which every number counts the same
    # plural word.
    pytest.param(
        "2. Violations end the benefit for three months. 3. Violations end it "
        "for one year. 4. Violations end it for good.",
        PAGE,
        [3.0, 4.0],
        id="continued-run-that-counts-one-plural-word",
    ),
    # Review round 1: a continued run must open with the first `N.` token of
    # the page, whether or not that token is a label.
    pytest.param(
        "Households of size 1. Receive $291. 2. Receive $535. 3. Receive $766. "
        "4. Receive $900.",
        PAGE,
        [1.0, 2.0, 3.0, 4.0, 291.0],
        id="allotments-after-a-size-that-is-no-label",
    ),
    pytest.param(
        "Households of size 1. Receive the base. 2. Verify the address. "
        "3. Record the date. 4. Close the case.",
        PAGE,
        [1.0, 2.0, 3.0, 4.0],
        id="continued-run-after-an-earlier-number-token",
    ),
    # Review round 1: each refusal guard has a case that no other guard keeps.
    pytest.param(
        "The applicable rates: 1. Other rates apply to boats. 2. Verify it.",
        BLOCK,
        [1.0, 2.0],
        id="lead-in-that-names-a-rate",
    ),
    pytest.param(
        "Certification terms: 1. Longer terms need approval. 2. Verify it.",
        BLOCK,
        [1.0, 2.0],
        id="lead-in-that-names-a-term",
    ),
    pytest.param(
        "See pp. 1. Ask the unit. 2. Verify it. 3. Record it.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="number-after-a-page-abbreviation",
    ),
    pytest.param(
        "The office uses Form No. 1. Ask the unit. 2. Verify it. 3. Record it.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="number-after-a-number-abbreviation",
    ),
    pytest.param(
        "The office checks: 1. Identity of the applicant. Members who must "
        "sign: 2. Other members may sign too.",
        BLOCK,
        [1.0, 2.0],
        id="later-member-after-a-new-colon",
    ),
    pytest.param(
        "The steps are listed below. 1. Ask the unit. 2. Verify it. Members "
        "who must sign: 3. Other members may sign.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="third-member-after-a-new-colon",
    ),
    pytest.param(
        "The office checks: 1. Identity of the applicant. 4520 Boats FOOD "
        "Manual 07/01/98 2. Other boats count as resources.",
        BLOCK,
        [1.0, 2.0],
        id="later-member-after-a-heading-stamp",
    ),
    pytest.param(
        "Children aged 2. The household applies at the office.",
        BLOCK,
        [2.0],
        id="age-that-ends-a-sentence",
    ),
    pytest.param(
        "The following applies: Children aged 1. The household applies. "
        "Children aged 2. The office decides.",
        BLOCK,
        [1.0, 2.0],
        id="ages-after-a-lead-in",
    ),
    pytest.param(
        "The notice period is 30. Days are counted from the mailing.",
        BLOCK,
        [30.0],
        id="quantity-before-a-unit-word",
    ),
    pytest.param(
        "The limits are as follows: 1. Apply in person. 2. Days are counted. "
        "3. Report it.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="unit-word-after-a-member",
    ),
    pytest.param(
        "The office checks the following: 1. Identity. 2. Residence. 4. Income.",
        BLOCK,
        [1.0, 2.0, 4.0],
        id="run-with-a-gap",
    ),
    pytest.param(
        "The office checks the following: 1. Identity of the applicant.",
        BLOCK,
        [1.0],
        id="single-label",
    ),
    pytest.param(
        "The office decides. 5. Identity of the applicant is checked.",
        PAGE,
        [5.0],
        id="single-label-on-a-page",
    ),
    pytest.param(
        "See the list below. 1. Ask the office. 2. Verify it.",
        BLOCK,
        [1.0, 2.0],
        id="sentence-run-of-two",
    ),
    pytest.param(
        "Minimum household size: 1. Larger households use the table. 2. Verify "
        "it. 3. Record it.",
        BLOCK,
        [1.0],
        id="lead-in-that-names-a-quantity",
    ),
    pytest.param(
        "The maximum number of vehicles: 1. Other vehicles count. 2. Verify it.",
        BLOCK,
        [1.0, 2.0],
        id="lead-in-that-names-a-number",
    ),
    pytest.param(
        "Examples: 1. Ann lives alone 2. Bob lives with one son 3. Carl applies",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="members-directly-after-words",
    ),
    pytest.param(
        "Sizes are as follows: 1. Ann lives alone and her size is 2. Bob has a "
        "son and his size is 3. Each household applies.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="sentence-final-quantities-after-a-lead-in",
    ),
    pytest.param(
        "How many? 1. Then what? 2. And next? 3. Done.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="answers-after-questions",
    ),
    pytest.param(
        "Allotments are as follows: 1. Person gets the base. 2. Persons get "
        "more. 3. Persons get the most.",
        BLOCK,
        [1.0, 2.0, 3.0],
        id="series-of-one-count-noun",
    ),
    pytest.param(
        "and the applicant signs the form. 4. Verify the address. 5. Record "
        "the date. 6. Close the case.",
        BLOCK,
        [4.0, 5.0, 6.0],
        id="continued-run-outside-a-page-unit",
    ),
    pytest.param(
        "The form is filed. 9. Ask the unit. Then the office decides. 4. Verify "
        "the address. 5. Record the date. 6. Close the case.",
        PAGE,
        [4.0, 5.0, 6.0, 9.0],
        id="continued-run-that-is-not-the-first-label",
    ),
    pytest.param(
        "and the applicant signs the form. 4. Verify the address. 5. Record it.",
        PAGE,
        [4.0, 5.0],
        id="continued-run-of-two",
    ),
    pytest.param(
        "The rates are as follows: 1. 130 percent of the standard. 2. 165 "
        "percent for elderly members.",
        BLOCK,
        [1.0, 2.0],
        id="items-that-start-with-a-number",
    ),
    pytest.param(
        "The office checks the following: 1. identity of the applicant. "
        "2. residence of the household.",
        BLOCK,
        [1.0, 2.0],
        id="items-without-a-capital",
    ),
]


@pytest.mark.parametrize(("source", "citation", "kept"), KEPT)
def test_look_alike_keeps_its_demand(switched_off, source, citation, kept):
    for profile in PROFILES:
        off = switched_off(source, citation, profile)
        on_view, on_typed = _readings(source, citation, profile)
        assert (on_view, on_typed) == off, (profile, off)
        assert set(kept) <= set(on_view) and set(kept) <= on_typed, profile
    assert _inline_labels(source, citation) == []


def test_a_label_value_stated_as_a_quantity_elsewhere_keeps_that_demand():
    source = (
        "The office checks the following: 1. Identity of the applicant. "
        "2. Residence of the household. 3. Income of each member. A household "
        "of 2 members files one form."
    )
    assert _inline_labels(source, BLOCK) == ["1", "2", "3"]
    for profile in PROFILES:
        view, typed = _readings(source, BLOCK, profile)
        assert view.count(2.0) == 1 and 2.0 in typed
        assert 1.0 not in view and 3.0 not in view


def test_a_member_beyond_the_window_ends_the_run():
    filler = "The office keeps the record. " * 45
    assert len(filler) > labels.INLINE_RUN_WINDOW
    source = (
        "The office checks the following: 1. Identity of the applicant. "
        f"2. Residence. {filler}3. Income of each member."
    )
    assert _inline_labels(source, BLOCK) == ["1", "2"]
    assert 3.0 in _view(source, BLOCK) and 3.0 in _typed(source, BLOCK)


def test_no_inline_run_outside_the_us():
    source = RELEASED[0].values[0]
    assert _inline_labels(source, NON_US) == []
    assert {1.0, 2.0, 3.0} <= set(_view(source, NON_US))


def test_each_inline_discharge_is_recorded():
    source = RELEASED[0].values[0]
    records: list[dict] = []
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=BLOCK,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        discharge_records=records,
    )
    inline = [record for record in records if record["rule"] == INLINE]
    assert [record["text"] for record in inline] == ["1.", "2.", "3."]
    assert all(
        source[record["span"][0] : record["span"][1]] == record["text"][:-1]
        for record in inline
    )
    assert INLINE in labels.STRUCTURAL_LABEL_RULES
