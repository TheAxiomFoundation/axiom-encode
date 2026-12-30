"""Labels of a list that is flattened into running text (`list-ordinal/inline-run`
and `list-ordinal/whole-run`).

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
WHOLE = labels.RULE_WHOLE_LIST_ORDINAL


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
    """The readings of a source with both flattened run rules switched off.

    The rules of ``numeric_recall_document_labels`` release some of the same labels on
    another proof, so they are off in both readings of a test that uses this fixture.
    """

    monkeypatch.setattr(sc, "document_label_discharges", lambda *a, **k: ())

    def readings(source: str, citation: str, profile: str):
        with monkeypatch.context() as patch:
            patch.setattr(labels, "inline_list_ordinal_discharges", lambda *a, **k: ())
            patch.setattr(labels, "whole_run_ordinal_discharges", lambda *a, **k: ())
            return _readings(source, citation, profile)

    return readings


def _inline_labels(
    source: str, citation: str, rules: tuple[str, ...] = (INLINE, WHOLE)
) -> list[str]:
    return [
        source[item.span[0] : item.span[1]]
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
        if item.rule in rules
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


def test_a_member_beyond_the_longer_window_ends_the_run():
    filler = "The office keeps the record. " * 420
    assert len(filler) > labels.LONG_RUN_WINDOW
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


# -- whole runs ------------------------------------------------------------------
#
# The lists that the inline run rule does not read: an item without a full stop, a
# list that opens the body of a heading, a lead-in that ends in a conjunction or a
# modal verb after a quantity word. The whole run 1..k (k >= 3) is proven or none.

WHOLE_RELEASED = [
    pytest.param(
        "The office reviews these resources: 1. Cash on hand. 2. Money in a bank. "
        "3. Shares 4. Bonds 5. Savings notes (cash value). 6. Vacation pay.",
        6,
        [],
        id="items-without-a-full-stop",
    ),
    pytest.param(
        "The office reviews these resources: 1. Cash. 2. Shares, notes, etc. "
        "3. Winnings of $4500 or more.",
        3,
        [4500.0],
        id="item-that-ends-in-etc",
    ),
    pytest.param(
        "Disqualifications due to: 1. Intentional Program Violation (IPV) 2. A felony "
        "conviction. 3. Fleeing felons.",
        3,
        [],
        id="item-that-ends-in-a-bracket",
    ),
    pytest.param(
        "Status is shown by: 1. A card marked “Resident” 2. A travel document. "
        "3. A court order.",
        3,
        [],
        id="item-that-ends-in-a-quote",
    ),
    pytest.param(
        "The notice states: 1. The reason for the action. 2. The benefits of the "
        "remaining applicants and 3. The action that ends it.",
        3,
        [],
        id="last-item-after-a-conjunction",
    ),
    pytest.param(
        "The rules changed in May. Reporting Requirements 1. All applicants report a "
        "change. 2. An applicant who works 20 hours reports a drop. 3. The office "
        "records it.",
        3,
        [20.0],
        id="heading-run",
    ),
    pytest.param(
        "Verification of Residency 1. The office checks the address. 2. A lease is "
        "proof. 3. The worker records it.",
        3,
        [],
        id="heading-that-opens-the-unit",
    ),
    pytest.param(
        "The center gives the resident a card, PIN number and: 1. His allotment. "
        "2. A change form. 3. The address of the office.",
        3,
        [],
        id="lead-in-that-ends-in-a-conjunction",
    ),
    pytest.param(
        "Applicants with periods of more than one month shall: 1. Receive the first "
        "issuance. 2. Be told of the proof. 3. Be told of the deadline.",
        3,
        [],
        id="lead-in-that-ends-in-a-modal-verb",
    ),
    pytest.param(
        "Reporting Requirements 1. The office asks; 2. The applicant answers; and 3. "
        "The worker records it.",
        3,
        [],
        id="heading-run-with-semicolons",
    ),
    pytest.param(
        "May the office ask? Reporting Requirements 1. The office asks. 2. The "
        "applicant answers. 3. The worker records it.",
        3,
        [],
        id="heading-after-a-question",
    ),
    pytest.param(
        "The office reviews: 1. Shares, notes, bonds 2. Cash. 3. Savings.",
        3,
        [],
        id="fragment-with-commas",
    ),
    pytest.param(
        "The rest of the rules apply to those with a longer period, who for one month should: 1. "
        "Receive a form. 2. Be told of the proof. 3. Be told of the deadline.",
        3,
        [],
        id="lead-in-that-ends-in-should",
    ),
    pytest.param(
        "Applicants with periods of more than one month will: 1. Receive a form. 2. "
        "Be told of the proof. 3. Be told of the deadline.",
        3,
        [],
        id="lead-in-that-ends-in-will",
    ),
]


@pytest.mark.parametrize(("source", "size", "demanded"), WHOLE_RELEASED)
def test_whole_run_releases_every_label(switched_off, source, size, demanded):
    released = [float(value) for value in range(1, size + 1)]
    for profile in PROFILES:
        off_view, off_typed = switched_off(source, BLOCK, profile)
        on_view, on_typed = _readings(source, BLOCK, profile)
        assert set(released) <= set(off_view) and set(released) <= off_typed
        # Exactly one occurrence of each label goes; nothing else does.
        assert sorted([*on_view, *released]) == off_view, (profile, on_view)
        assert set(demanded) <= set(on_view) and set(demanded) <= on_typed
    # The inline run rule can record the first labels; it never proves them all.
    assert _inline_labels(source, BLOCK, (WHOLE,))
    assert sorted(map(int, _inline_labels(source, BLOCK))) == released


WHOLE_KEPT = [
    pytest.param(
        "Reporting Requirements 1. All applicants report. 2. The office records it. "
        "4. The unit files it.",
        id="heading-run-with-a-gap",
    ),
    pytest.param(
        "Reporting Requirements 1. All applicants report. 2. The office records it. "
        "3. The unit files it. 5. The unit closes it.",
        id="gap-after-three-members",
    ),
    pytest.param(
        "Reporting Requirements 1. All applicants report. 2. The office records it. "
        "3. The unit files it. The applicant is under the age of 3. The unit closes it.",
        id="another-number-token-after-the-run",
    ),
    pytest.param(
        "Reporting Requirements 1. All applicants report. The child is under the age "
        "of 6. The office records it. 2. A form is filed. 3. The unit closes it.",
        id="another-number-token-inside-the-run",
    ),
    pytest.param(
        "Reporting Requirements 1. All applicants report. 2. The office records it.",
        id="heading-run-of-two",
    ),
    pytest.param(
        "The office reviews: 1. Cash 2. Shares.",
        id="fragment-run-of-two",
    ),
    pytest.param(
        "The office reviews: 1. Cash 2. Shares 3. Bonds",
        id="fragment-run-with-no-ended-member",
    ),
    pytest.param(
        "Office Rules 1. 5 percent of income. 2. Shares count. 3. Bonds count.",
        id="item-that-starts-with-an-amount",
    ),
    pytest.param(
        "Income Standards 1.5 percent of income. 2.5 percent of shares. 3.5 percent "
        "of bonds.",
        id="decimals",
    ),
    pytest.param(
        "See Sections 273.1. Cash counts. Section 273.2. Shares count. Section 273.3. "
        "Bonds count.",
        id="section-numbers",
    ),
    pytest.param(
        "Office Rules 1. First violation ends it for a year. 2. Second violation ends it "
        "for longer. 3. Third violation ends it for good.",
        id="penalty-steps-by-ordinal",
    ),
    pytest.param(
        "Office Rules 1. One year without benefits. 2. Two years without benefits. "
        "3. Permanent loss.",
        id="penalty-steps-by-number-word",
    ),
    pytest.param(
        "Office Rules 1. Disqualify for a year. 2. Disqualify for a longer time. "
        "3. Disqualify for good and close the case.",
        id="penalty-steps-by-one-word",
    ),
    pytest.param(
        "Office Rules 1. The fee is $5. 2. The fee is $7. 3. The fee is $9.",
        id="schedule-of-one-sentence",
    ),
    pytest.param(
        "Office Rules 1. Receives the base. 2. Days are counted. 3. The unit files it.",
        id="unit-word-after-a-member",
    ),
    pytest.param(
        "Office Rules 1. Violation ends it. 2. Violations end it for longer. "
        "3. Violations end it for good.",
        id="number-agrees-with-the-first-noun",
    ),
    pytest.param(
        "Household Size 1. The base applies. 2. The office adds more. 3. A table "
        "applies.",
        id="heading-that-names-a-quantity",
    ),
    pytest.param(
        "The rule changed. Children Under Age 1. The base applies. 2. The office adds "
        "more. 3. A table applies.",
        id="heading-that-names-an-age",
    ),
    pytest.param(
        "Rules in Chapter 1. The base applies. 2. The office adds more. 3. A table "
        "applies.",
        id="cross-reference-that-is-no-heading",
    ),
    pytest.param(
        "Ann lives alone 1. The base applies. 2. The office adds more. 3. A table "
        "applies.",
        id="sentence-that-is-no-heading",
    ),
    pytest.param(
        "the Local Office 1. The base applies. 2. The office adds more. 3. A table "
        "applies.",
        id="phrase-that-starts-lower-case",
    ),
    pytest.param(
        "Ann lives With Bob 1. The base applies. 2. The office adds more. 3. A table "
        "applies.",
        id="phrase-with-a-lower-case-word",
    ),
    pytest.param(
        "Reporting Rule B2 1. The base applies. 2. The office adds more. 3. A table "
        "applies.",
        id="phrase-with-a-number",
    ),
    pytest.param(
        "Reporting Requirements 2. The base applies. 3. The office adds more. 4. A "
        "table applies.",
        id="heading-run-that-starts-at-two",
    ),
    pytest.param(
        "Rules And Tables For the 1. The base applies. 2. The office adds more. 3. A "
        "table applies.",
        id="phrase-that-ends-in-a-small-word",
    ),
    pytest.param(
        "Ann Bob Carl Dan Eve Fay Gus Hal Ida Jon Kim 1. The base applies. 2. The "
        "office adds more. 3. A table applies.",
        id="phrase-of-eleven-words",
    ),
    pytest.param(
        "Reporting Requirements 1. All applicants report. 2. Cash on hand 3. The "
        "unit files it.",
        id="heading-run-with-a-member-after-a-word",
    ),
    pytest.param(
        "Examples: 1. Ann is alone 2. The base applies. 3. A table applies.",
        id="fragment-that-is-a-clause",
    ),
    pytest.param(
        "Examples: 1. Ann on her own in one large rented house 2. The base applies. "
        "3. A table applies.",
        id="fragment-of-more-than-six-words",
    ),
    pytest.param(
        "Examples: 1. Homes of size 2. The base applies. 3. A table applies.",
        id="fragment-that-ends-in-a-quantity-word",
    ),
    pytest.param(
        "Examples: 1. Costs above $20 2. The base applies. 3. A table applies.",
        id="fragment-that-ends-in-an-amount",
    ),
    pytest.param(
        "Examples: 1. Monthly amount 2. The base applies. 3. A table applies.",
        id="fragment-that-ends-in-a-unit-word",
    ),
    pytest.param(
        "Examples: 1. Local rates 2. The base applies. 3. A table applies.",
        id="fragment-that-ends-in-a-rate",
    ),
    pytest.param(
        "Examples: 1. Homes with two 2. The base applies. 3. A table applies.",
        id="fragment-that-ends-in-a-number-word",
    ),
    pytest.param(
        "Examples: 1. Ann with a household of 2. The base applies. 3. A table applies.",
        id="fragment-that-ends-in-a-preposition",
    ),
    pytest.param(
        "Examples: 1. A form for a home (size) 2. The base applies. 3. A table applies.",
        id="bracket-that-ends-in-a-quantity-word",
    ),
    pytest.param(
        "Examples: 1. A home of size (total) 2. The base applies. 3. A table applies.",
        id="bracket-after-a-quantity-word",
    ),
    pytest.param(
        "Examples: 1. The office adds a home size and 2. The base applies. 3. A table "
        "applies.",
        id="conjunction-after-a-quantity-word",
    ),
    pytest.param(
        "Examples: 1. Homes with 2. Children in school. 3. A table applies.",
        id="fragment-before-a-counted-word",
    ),
    pytest.param(
        "Examples: 1. A cabin 2. Children in school. 3. A table applies.",
        id="counted-word-after-a-fragment",
    ),
    pytest.param(
        "Units: 1. A cabin sleeps 2. A lodge sleeps 3. A tent. 4. A van.",
        id="one-word-before-every-number",
    ),
    pytest.param(
        "Household size: 1. A cabin 2. A lodge. 3. A tent.",
        id="lead-in-that-names-a-quantity",
    ),
    pytest.param(
        "Reporting Requirements 1. See the list on pp. 2. A lodge counts. 3. A tent "
        "counts.",
        id="number-after-an-abbreviation",
    ),
    pytest.param(
        "The office reviews: 1. Cash\non hand 2. Shares. 3. Bonds.",
        id="fragment-over-two-lines",
    ),
    # Review round 1: each witness was released by the first version of the rule.
    pytest.param(
        "Office Rules 1. The first violation ends it for a year. 2. The second violation ends it for longer. 3. The third violation ends it for good.",
        id="penalty-steps-after-an-article",
    ),
    pytest.param(
        "Office Rules 1. Upon the first violation, the unit warns. 2. After the second violation, it suspends. 3. On the third violation, it closes the case.",
        id="penalty-steps-after-a-preposition",
    ),
    pytest.param(
        "Number of Children 1. Full fee. 2. Half fee. 3. No fee.",
        id="heading-that-counts-children",
    ),
    pytest.param(
        "Age of Child 1. Infant formula. 2. Whole milk. 3. Reduced fat milk.",
        id="heading-that-names-an-age-first",
    ),
    pytest.param(
        "Year of Receipt 1. Full disregard. 2. Half of the disregard. 3. No disregard.",
        id="heading-that-names-a-year",
    ),
    pytest.param(
        "Prior Violations 1. Loss of benefits. 2. A longer loss. 3. Permanent loss.",
        id="heading-that-names-violations",
    ),
    pytest.param(
        "Income Tiers 1. Full benefit. 2. Half benefit. 3. No benefit.",
        id="heading-that-names-tiers",
    ),
    pytest.param(
        "Offense: 1. Warning letter 2. Suspension of benefits. 3. Permanent loss.",
        id="lead-in-that-names-an-offense",
    ),
    pytest.param(
        "Payment Standard 1. Child receives $100. 2. Children receive $180. 3. The rest receive $240.",
        id="irregular-plural",
    ),
    pytest.param(
        "Child Care Rules 1. The parent works. 2. The parent studies. A child qualifies until the age of\n3. The office reviews the case.",
        id="age-that-opens-a-wrapped-line",
    ),
    pytest.param(
        "Examples: 1. Cash counts. 2. Shares count. The unit has a mother, a father and 3. The table applies.",
        id="count-after-a-conjunction-in-a-new-sentence",
    ),
    pytest.param(
        "Set the household size to: 1. Ann lives alone. 2. Ann and Bob buy food. 3. The couple has a child.",
        id="lead-in-that-sets-a-size",
    ),
    # Review round 2.
    pytest.param(
        "Work Sanctions 1. No benefits for a month. 2. A longer loss. 3. Permanent "
        "loss.",
        id="heading-that-names-sanctions",
    ),
    pytest.param(
        "Office Rules 1. The worker signs. 2. The worker files form No.\n3. The unit "
        "closes it.",
        id="form-number-on-a-wrapped-line",
    ),
    pytest.param(
        "Household size, May: 1. Base pay. 2. Double pay. 3. Triple pay.",
        id="lead-in-that-ends-in-a-month",
    ),
    pytest.param(
        "Reporting Requirements 1. Cash on hand 2. Shares are listed. 3. The unit "
        "files it.",
        id="heading-run-with-a-phrase-item",
    ),
    pytest.param(
        "The office reviews: 1. Program Violation (IPV) 2. A Court Order (CO) 3. Bonds",
        id="closed-brackets-with-no-ended-member",
    ),
    # Review round 3.
    pytest.param(
        "The program serves the following: 1. Pregnant women. 2. Children ages birth "
        "through 3. The office refers other families to the school.",
        id="age-after-the-last-ended-label",
    ),
    pytest.param(
        "The program serves the following: 1. Pregnant women. 2. Children turning "
        "3. The office refers other families to the school.",
        id="age-after-a-verb-after-the-last-ended-label",
    ),
    pytest.param(
        "Failure to Comply and Disqualification 1. Ineligible for a year. 2. "
        "Ineligible for longer. 3. Permanently ineligible.",
        id="heading-that-names-a-disqualification",
    ),
    pytest.param(
        "Prior O\N{LATIN SMALL LIGATURE FF}enses 1. Loss of benefits. 2. A longer "
        "loss. 3. Permanent loss.",
        id="heading-with-a-ligature",
    ),
    pytest.param(
        "Prior O\N{LATIN SMALL LIGATURE FF}enses: 1. Warning letter 2. A longer loss. "
        "3. Permanent loss.",
        id="lead-in-with-a-ligature",
    ),
    pytest.param(
        "Office Rules 1. The \N{LATIN SMALL LIGATURE FI}rst violation ends it for a "
        "year. 2. The next violation ends it for longer. 3. A later violation ends it.",
        id="ordinal-with-a-ligature",
    ),
    pytest.param(
        "Examples: 1. Forms by of\N{LATIN SMALL LIGATURE FI}ce \N{LATIN SMALL LIGATURE FI}"
        "gure 2. The base applies. 3. A table applies.",
        id="fragment-with-a-ligature",
    ),
    pytest.param(
        "Office Rules 1. The worker signs. 2. The worker files form No.\n            3. "
        "The unit closes it.",
        id="form-number-on-an-indented-line",
    ),
    # Review round 4.
    pytest.param(
        "The program serves: 1. Pregnant women. 2. Families with children between birth "
        "and 3. The office refers other families.",
        id="range-after-the-last-ended-label",
    ),
    pytest.param(
        "The worker applies: 1. The gross income test. 2. The deductions in section "
        "273.9 (d) 3. The office records the result.",
        id="paragraph-designator-before-a-number",
    ),
    pytest.param(
        "The worker applies: 1. The gross income test. 2. The steps in paragraphs (b) "
        "and 3. The office records the result.",
        id="designator-and-a-conjunction-before-a-number",
    ),
    pytest.param(
        "The unit includes: 1. A single adult. 2. Children who are two (2) or 3. The "
        "office counts no others.",
        id="number-in-parentheses-before-a-conjunction",
    ),
    pytest.param(
        "Reporting Requirements 1. The worker signs. 2. The worker completes the form "
        "in App. 3. The unit closes it.",
        id="appendix-abbreviation",
    ),
    pytest.param(
        "Program Strikes 1. Warning letter. 2. A suspension. 3. Termination.",
        id="heading-that-names-strikes",
    ),
    # Review round 5.
    pytest.param(
        "Office Rules 1. Thirty days. 2. Sixty days. 3. Permanent.",
        id="number-words-above-twelve",
    ),
    pytest.param(
        "Office Rules 1. The worker asks for proof. 2. The interview is completed on "
        "Feb. 3. The office acts.",
        id="date-with-an-abbreviated-month",
    ),
    pytest.param(
        "The worker does this: 1. Read the form. 2. Complete lines 2 (if it applies) "
        "and 3. Enter the amount.",
        id="line-number-before-a-bracket-and-a-conjunction",
    ),
    pytest.param(
        "Reporting Requirements 1. all applicants report. 2. the office records it. "
        "3. the unit files it.",
        id="items-without-a-capital",
    ),
]


@pytest.mark.parametrize("source", WHOLE_KEPT)
def test_whole_run_look_alike_keeps_its_demand(switched_off, monkeypatch, source):
    assert _inline_labels(source, BLOCK, (WHOLE,)) == []
    # The inline run rule reads some of these by its own proof; without it the
    # source keeps every demand.
    monkeypatch.setattr(labels, "inline_list_ordinal_discharges", lambda *a, **k: ())
    for profile in PROFILES:
        off = switched_off(source, BLOCK, profile)
        assert _readings(source, BLOCK, profile) == off, profile
    assert not _inline_labels(source, BLOCK)


#: `document_label_discharges` proves the label 3 of these by the label 2 before it.
READ_ONE_BY_ONE = (
    "gap-after-three-members",
    "another-number-token-inside-the-run",
    "another-number-token-after-the-run",
)


@pytest.mark.parametrize(
    "source", [param for param in WHOLE_KEPT if param.id not in READ_ONE_BY_ONE]
)
def test_the_document_labels_release_no_more_of_a_look_alike(source):
    def demanded(content):
        return [
            (item.start, item.end)
            for item in sc.complete_source_numeric_recall_occurrences(
                source,
                corpus_citation_path=BLOCK,
                extract_numeric_occurrences=functools.partial(
                    extract_typed_numeric_inventory_occurrences_from_text,
                    profile="legacy",
                ),
                rulespec_content=content,
            )
        ]

    assert demanded("rules: []") == demanded(None)


def test_a_whole_run_member_beyond_the_longer_window_voids_the_run():
    filler = "The office keeps the record. " * 420
    assert len(filler) > labels.LONG_RUN_WINDOW
    source = (
        "Reporting Requirements 1. All applicants report. 2. The office records it. "
        f"{filler}3. The unit files it."
    )
    assert _inline_labels(source, BLOCK) == []


def test_members_after_a_blank_line():
    source = (
        "Reporting Requirements 1. The office asks $\n\n2. The applicant answers "
        "$\n\n3. The worker records it."
    )
    assert _inline_labels(source, BLOCK, (WHOLE,)) == ["1", "2", "3"]


def test_a_number_out_of_reach_does_not_void_a_whole_run():
    filler = "The office keeps the record. " * 45
    source = (
        "Reporting Requirements 1. All applicants report. 2. The office records it. "
        f"3. The unit files it. {filler}The child is under the age of 6. The unit "
        "closes it."
    )
    assert _inline_labels(source, BLOCK, (WHOLE,)) == ["1", "2", "3"]
    assert 6.0 in _view(source, BLOCK)


def test_a_new_list_directly_after_a_whole_run():
    source = (
        "Reporting Requirements 1. All applicants report. 2. The office records it. "
        "3. The unit files it. Special Cases 1. A worker signs. 2. The office "
        "stamps it. 3. The unit closes it."
    )
    assert _inline_labels(source, BLOCK, (WHOLE,)) == ["1", "2", "3"] * 2


def test_a_run_that_both_rules_prove_is_recorded_once():
    source = (
        "The office checks the following: 1. Identity of the applicant. "
        "2. Residence of the home. 3. Income."
    )
    assert [x.label.value for x in labels._run_tokens(source)] == [1, 2, 3]
    assert len(labels.whole_run_ordinal_discharges(source)) == 3
    assert _inline_labels(source, BLOCK, (INLINE,)) == ["1", "2", "3"]
    assert _inline_labels(source, BLOCK, (WHOLE,)) == []


def test_no_whole_run_outside_the_us():
    for case in WHOLE_RELEASED:
        assert _inline_labels(case.values[0], NON_US) == []
