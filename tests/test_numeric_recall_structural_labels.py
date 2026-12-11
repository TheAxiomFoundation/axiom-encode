"""Proven structural labels leave complete-source numeric recall, one by one.

All source text here is synthetic. Each rule has positive shapes (the label is
not demanded, every value of the sentence still is) and look-alikes in the
same surface position that keep their demand.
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

REG = "us-zz/regulation/agency/chapter-9/block-4"
DE = "us-de/regulation/title-16/9000-food-stamp-program/9046"
DE_UNSECTIONED = "us-de/regulation/title-16/9000-food-stamp-program/block-3"
PA = "us-pa/regulation/title-55/chapter-501/501.1"
ME = "us-me/regulation/dhhs/ofi/chapter-301/block-12"
NON_US = "nz/regulation/agency/chapter-9/block-4"
PROFILES = ("legacy", "en-US")
VALUE_UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"
ROUND_UP = "Round the product up to the next whole dollar if it ends in 1-99¢."


def _cites(excerpt: str) -> dict:
    return {
        "proof": {
            "atoms": [{"path": "versions[0].formula", "source": {"excerpt": excerpt}}]
        }
    }


CEIL_RULE = {
    "name": "rounded_reduction",
    "kind": "derived",
    "dtype": "Money",
    "metadata": _cites(ROUND_UP),
    "versions": [{"formula": "ceil(unrounded_reduction)"}],
}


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


def _analysis(
    source: str,
    citation: str,
    profile: str = "legacy",
    *,
    scalars: tuple[float, ...] = (),
    extra_rules: tuple[dict, ...] = (),
    module: dict | None = None,
):
    candidate = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": module or {},
            "rules": [
                {"name": f"supplied_{index}", "versions": [{"formula": value}]}
                for index, value in enumerate(scalars)
            ]
            + list(extra_rules),
        }
    )
    return sc.analyze_complete_source_unit(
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


def _typed(source: str, citation: str, profile: str = "legacy", **kwargs) -> set:
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in _analysis(source, citation, profile, **kwargs).issues
        if getattr(issue, "check", None) == VALUE_UNNAMED
    }


def _rules(source: str, citation: str) -> list[str]:
    return [
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    ]


def _readings(source: str, citation: str, profile: str, **kwargs):
    return sorted(_view(source, citation, profile)), _typed(
        source, citation, profile, **kwargs
    )


@pytest.fixture
def switched_off(monkeypatch):
    """The readings of a source with the structural label rules switched off."""

    def readings(source: str, citation: str, profile: str, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(sc, "structural_label_discharges", lambda *a, **k: ())
            return _readings(source, citation, profile, **kwargs)

    return readings


def _assert_released(switched_off, source, citation, demanded, released) -> None:
    """With the rules off both gates demand `released`; with them on, neither
    does, and every other demand is unchanged."""

    for profile in PROFILES:
        off_view, off_typed = switched_off(source, citation, profile)
        on_view, on_typed = _readings(source, citation, profile)
        assert set(released) <= set(off_view), (profile, off_view)
        assert set(released) <= off_typed, (profile, off_typed)
        assert set(demanded) <= set(on_view) and set(demanded) <= on_typed
        assert not set(on_view) & set(released), (profile, on_view)
        assert not on_typed & set(released), (profile, on_typed)
        assert on_typed == off_typed - set(released), profile
        assert set(on_view) <= set(off_view), profile


def _assert_kept(switched_off, source, citation, kept) -> None:
    """Both gates demand `kept` with the rules off and with them on, and the
    rules never add a demand."""

    for profile in PROFILES:
        off_view, off_typed = switched_off(source, citation, profile)
        on_view, on_typed = _readings(source, citation, profile)
        assert set(kept) <= set(off_view) and set(kept) <= off_typed, profile
        assert set(kept) <= set(on_view) and set(kept) <= on_typed, (profile, on_view)
        assert set(on_view) <= set(off_view) and on_typed <= off_typed, profile


# -- registry and records ------------------------------------------------------


def test_every_rule_is_registered():
    assert set(labels.STRUCTURAL_LABEL_RULES) == {
        labels.RULE_LIST_ORDINAL,
        labels.RULE_REGISTER_HISTORY,
        labels.RULE_SECTION_LABEL,
        labels.RULE_CEILING_BAND,
        labels.RULE_DIGIT_JOINER,
    }


def test_each_discharge_is_recorded_with_its_rule_and_spans():
    source = (
        "  The unit counts: 1) Cash; 2) Bonds; and 3) Stocks. The limit is $250. "
        "See DSSM 9085.3 and 9085.4. 13 DE Reg. 1086 (02/01/10)"
    )
    analysis = _analysis(source, DE)
    records = analysis.numeric_recall_discharges
    stripped = source.strip()
    assert {record["rule"] for record in records} == {
        labels.RULE_LIST_ORDINAL,
        labels.RULE_SECTION_LABEL,
        labels.RULE_REGISTER_HISTORY,
    }
    for record in records:
        assert record["rule"] in labels.STRUCTURAL_LABEL_RULES
        start, end = record["matched"]
        assert record["text"] == stripped[start:end]
        assert record["matched"][0] <= record["span"][0] < record["span"][1]
        assert record["span"][1] <= record["matched"][1]
    ordinals = [r for r in records if r["rule"] == labels.RULE_LIST_ORDINAL]
    assert [r["text"] for r in ordinals] == ["1)", "2)", "3)"]
    assert 250.0 in _typed(source, DE)


def test_no_discharge_outside_the_us():
    source = "Rules: 1) Report; 2) Keep records; 3) Pay."
    assert _rules(source, NON_US) == []
    assert {1.0, 2.0, 3.0} <= set(_view(source, NON_US))


def test_ci_result_records_the_discharges():
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    record = {"rule": labels.RULE_LIST_ORDINAL, "span": [0, 1], "matched": [0, 2]}

    class _Analysis:
        issues = ()
        source_numeric_occurrence_count = 1
        covered_source_numeric_occurrence_count = 1
        missing_source_numeric_occurrence_count = 0
        numeric_recall_discharges = (record,)

    pipeline = ValidatorPipeline.__new__(ValidatorPipeline)
    pipeline._complete_source_unit_analysis = lambda *a, **k: _Analysis()
    assert (
        ValidatorPipeline._complete_source_unit_issues.__wrapped__(
            pipeline, "", validation_source_texts=None, test_cases=None
        )
        == []
    )
    assert pipeline._complete_source_unit_discharges == [record]


# -- R1: list ordinals ----------------------------------------------------------

LIST_RELEASED = [
    pytest.param(
        "The notice is adequate when: 1) It is in writing; 2) It names the "
        "action; and 3) It gives a contact. The fee is $25.",
        [1.0, 2.0, 3.0],
        id="enumeration-after-a-lead-in",
    ),
    pytest.param(
        "Expedite service if: 1. the household has no income; or 2. the "
        "household is destitute. The fee is $25.",
        [1.0, 2.0],
        id="enumeration-lower-case-items",
    ),
    pytest.param(
        "1) Add the gross income. 2) Divide it by the months. 3) Round it.\n"
        "The fee is $25.",
        # The structural locator reader already drops the later members.
        [1.0],
        id="sentence-list-opening-a-line",
    ),
    pytest.param(
        "Rules: 1) Report; 2) Keep records; but 3) never later. The fee is $25.",
        [1.0, 2.0],
        id="proven-prefix-of-a-run",
    ),
]


@pytest.mark.parametrize(("source", "released"), LIST_RELEASED)
def test_list_run_releases_its_labels(switched_off, source, released):
    _assert_released(switched_off, source, REG, [25.0], released)
    assert set(_rules(source, REG)) == {labels.RULE_LIST_ORDINAL}


LIST_KEPT = [
    pytest.param("1. Ask the office. 2. Verify it.", [2.0], id="sentence-list-of-two"),
    pytest.param(
        "Minimum household size: 1. Larger households use the table. 2. Verify "
        "it. 3. Record it.",
        [1.0],
        id="sentence-list-after-a-colon-value",
    ),
    pytest.param("Wait 3 months\n4 weeks after it.", [3.0, 4.0], id="no-delimiter"),
    pytest.param(
        "Use these: 1. 130 percent of the line; 2. 165 percent of the line.",
        [1.0, 2.0],
        id="items-that-are-amounts",
    ),
    pytest.param(
        "Count these: 1. Cash on hand; 2. 500 dollars; 3. Savings bonds.",
        [1.0, 3.0, 500.0],
        id="run-broken-by-a-quantity",
    ),
    pytest.param("Do this: 1. Report every change.", [1.0], id="lone-label"),
    pytest.param(
        "Do this: 3. Report it; 4. Keep it.", [3.0, 4.0], id="run-not-from-one"
    ),
    pytest.param(
        "Do this: 1. Report it; 3. Keep it; 4. Close it.",
        [1.0, 3.0, 4.0],
        id="gap",
    ),
    pytest.param(
        "Verify the cost; 1. Ask the unit; 2. Ask the provider.",
        [1.0, 2.0],
        id="no-lead-in",
    ),
    pytest.param(
        "Minimum household size: 1. Larger households use the table. 2. Verify.",
        [1.0, 2.0],
        id="colon-value-then-sentences",
    ),
    pytest.param(
        "Use e.g. 1. Ask the unit. 2. Ask the provider.", [1.0], id="abbreviation"
    ),
    pytest.param(
        "How many? 1. Then what? 2. And next? 3. Done.",
        [1.0, 2.0, 3.0],
        id="answers-after-questions",
    ),
    pytest.param(
        "Household size: 1. Adult; 2. Adults; 3. Adults.",
        [2.0, 3.0],
        id="count-series-enumeration",
    ),
    pytest.param(
        "Steps. 1. Ask the office. 2. Verify it. 3. Calendar quarters end.",
        [3.0],
        id="sentence-list-with-a-quantity-word",
    ),
    pytest.param(
        "1) Ask the office. 2) Verify it. 3) Calendar quarters end.",
        [3.0],
        id="sentence-list-opening-a-line-with-a-quantity-word",
    ),
    pytest.param(
        "1. Report it.\n2. Keep it for approx. 3. Then close it.",
        [3.0],
        id="number-after-an-abbreviation-in-a-run",
    ),
    pytest.param(
        "1. Ask it.\nHow many? 2. Then what? 3. Done.",
        [2.0, 3.0],
        id="answers-after-questions-after-a-line-label",
    ),
    pytest.param(
        "Count: A. Assets 1. Cash on hand 2. Money in banks",
        [1.0, 2.0],
        id="flattened-pair",
    ),
    pytest.param(
        "Count: A. Assets 1. Cash on hand 2. money in banks 3. Savings bonds",
        [2.0, 3.0],
        id="flattened-lower-case-item",
    ),
]


@pytest.mark.parametrize(("source", "kept"), LIST_KEPT)
def test_list_look_alike_keeps_its_demand(switched_off, source, kept):
    _assert_kept(switched_off, source, REG, kept)


def test_a_member_beyond_the_window_keeps_its_demand(switched_off):
    source = (
        "Rules: 1) Report; 2) Keep records."
        + " Staff keep the file." * 40
        + " Then; 3) Pay it."
    )
    _assert_released(switched_off, source, REG, [3.0], [1.0, 2.0])
    near = "Rules: 1) Report; 2) Keep records. Then; 3) Pay it."
    _assert_released(switched_off, near, REG, [], [1.0, 2.0, 3.0])


def test_a_number_in_no_list_position_does_not_join_the_run():
    source = (
        "Steps: 1) Calculate it; 2) Multiply it (see Chart 3) for the unit; "
        "3) Round it. Pay $25."
    )
    occurrences = sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=REG,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
    )
    threes = [o.start for o in occurrences if o.value == 3.0]
    assert threes == [source.index("3) for")]
    assert 3.0 in _typed(source, REG)


def test_a_label_value_used_as_a_quantity_keeps_its_demand():
    source = "1. Report every change.\n2. Keep the records.\nA unit of 2 persons pays."
    occurrences = sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=REG,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
    )
    assert [o.start for o in occurrences if o.value == 2.0] == [source.index("2 p")]
    assert 2.0 in _typed(source, REG)


# -- R3: state register history notes ----------------------------------------------


@pytest.mark.parametrize(
    ("note", "released"),
    [
        ("13 DE Reg. 1086 (02/01/10)", [13.0]),
        ("2 DE Reg. 2271 (06/01/1999) 8 DE Reg. 114 (07/01/2004)", [2.0, 8.0]),
        ("15 DE Reg. 1030 (January 1, 2012)", [15.0]),
    ],
)
def test_register_note_releases_every_number(switched_off, note, released):
    source = f"The household reports within 10 days. {note}"
    _assert_released(switched_off, source, DE, [10.0], released)
    assert labels.RULE_REGISTER_HISTORY in _rules(source, DE)
    assert set(_rules(source, DE)) == {labels.RULE_REGISTER_HISTORY}


@pytest.mark.parametrize(
    ("source", "citation", "kept"),
    [
        pytest.param("Pay 5 DE residents $40.", DE, [5.0], id="no-reporter"),
        pytest.param("See 13 DE Reg. 1086 for 20 days.", DE, [13.0], id="no-date"),
        pytest.param("13 DE Reg. (02/01/10) applies.", DE, [13.0], id="no-page"),
        pytest.param(
            "Wait 13 DE Reg. 1086 02/01/10 days.", DE, [13.0], id="date-unbracketed"
        ),
        pytest.param("13 Pa.B. 1086 (02/01/10)", DE, [13.0], id="other-state-reporter"),
        pytest.param(
            "13 DE Reg. 1086 (02/01/10)", PA, [13.0], id="note-in-other-state"
        ),
        pytest.param("13 DE Reg. 1086 (13/01/10)", DE, [13.0], id="not-a-date"),
    ],
)
def test_register_look_alike_keeps_its_demand(switched_off, source, citation, kept):
    _assert_kept(switched_off, source, citation, kept)


def test_reporter_of_the_units_own_state():
    assert _rules("13 Pa.B. 1086 (02/01/10)", PA) == [labels.RULE_REGISTER_HISTORY]


# -- R4a: a dash between digit groups is not a sign ------------------------------


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("noted in FS 888-1 shall apply", [1.0]),
        ("the charts found in FS 999-3:", [3.0]),
        ("has 1-2 persons", [1.0, 2.0]),
        ("the total -1 is final", [-1.0]),
        ("reduced by -1 each year", [-1.0]),
        ("minus 1 dollar", [1.0]),
        ("ends in 1-99 cents", [1.0, 99.0]),
    ],
)
def test_digit_joiner_is_never_a_minus_sign(text, values):
    occurrences = extract_typed_numeric_inventory_occurrences_from_text(
        text, profile="legacy"
    )
    assert sorted(o.value for o in occurrences) == sorted(values)


# -- R4b: labels of the unit's own document's sections -------------------------------


@pytest.mark.parametrize(
    ("source", "absent"),
    [
        # The tokenizer already reads `DSSM 9085.3` as a reference; the list
        # continuation is the rule's.
        ("Count it as in DSSM 9085.3 and 9085.4. Pay $40.", [9085.4]),
        ("Count it per DSSM 9025 and 9026.4. Pay $40.", [9026.4]),
        ("Count it per DSSM 9025, 9026 or 9026.4. Pay $40.", [9026.0, 9026.4]),
    ],
)
def test_own_document_section_reference_is_released(switched_off, source, absent):
    _assert_released(switched_off, source, DE, [40.0], absent)
    assert set(_rules(source, DE)) == {labels.RULE_SECTION_LABEL}


@pytest.mark.parametrize(
    ("source", "citation", "kept"),
    [
        pytest.param("Exclude it under 9049. Pay $40.", DE, [9049.0], id="no-cue"),
        pytest.param(
            "Count it per DSSM 9025 and 8032.", DE, [8032.0], id="other-document"
        ),
        pytest.param(
            "Count it per DSSM 9025 and 90321.", DE, [90321.0], id="too-many-digits"
        ),
        pytest.param("Section 9032 percent applies.", DE, [], id="unit-after-label"),
        pytest.param(
            "Count it per DSSM 9025 and 9026.",
            DE_UNSECTIONED,
            [9026.0],
            id="no-unit-label",
        ),
        pytest.param(
            "Act per FS 999-3 or 123-4 now.", ME, [123.0, 4.0], id="me-wrong-grammar"
        ),
        pytest.param("Use Chart 8 for it.", ME, [8.0], id="chart-without-section"),
        pytest.param("See DSSM 999-3 now.", ME, [], id="other-states-cue"),
    ],
)
def test_section_look_alike_keeps_its_demand(switched_off, source, citation, kept):
    _assert_kept(switched_off, source, citation, kept)
    if not kept:
        assert labels.RULE_SECTION_LABEL not in _rules(source, citation)


@pytest.mark.parametrize(
    ("source", "absent"),
    [
        ("The limit is found in Section 999-3 Chart 8. Pay $40.", [8.0]),
        ("The information noted in FS 888-1 shall be requested. Pay $40.", [1.0]),
        ("Use the limit (FS 999-3 Chart 5 and 6) to pay $40.", [3.0, 5.0, 6.0]),
        ("Act per Section 666-5 or 666-8. Pay $40.", [666.0, 8.0]),
        ("Cooperate (see FS 999-1 pages 5 and 6). Pay $40.", [1.0, 5.0, 6.0]),
    ],
)
def test_recorded_document_grammar_releases_its_labels(switched_off, source, absent):
    _assert_released(switched_off, source, ME, [40.0], absent)


def test_section_label_grammar_comes_from_the_path_or_the_record():
    assert labels.section_label_grammar(DE) is not None
    assert labels.section_label_grammar(DE_UNSECTIONED) is None
    assert labels.section_label_grammar(ME) is not None
    assert labels.section_label_grammar(REG) is None
    assert labels.section_label_grammar("nz/regulation/x/9000-y/9046") is None


# -- rounding band, and the class A and B regression fixtures ---------------------

BAND = (
    "1) Multiply the income by 30 percent.\n"
    "2) Round the product up to the next whole dollar if it ends in 1-99¢.\n"
)


def test_ceiling_band_released_when_the_module_rounds_up():
    # Class B: the module encodes the band as `ceil()`, not as two scalars.
    typed = _typed(BAND, REG, scalars=(0.3,), extra_rules=(CEIL_RULE,))
    assert not typed & {1.0, 99.0, 2.0}
    analysis = _analysis(BAND, REG, scalars=(0.3,), extra_rules=(CEIL_RULE,))
    assert labels.RULE_CEILING_BAND in {
        record["rule"] for record in analysis.numeric_recall_discharges
    }


@pytest.mark.parametrize(
    "source",
    [
        BAND,
        BAND.replace("1-99¢", "1-50¢"),
        BAND.replace("up to the next whole dollar", "to the nearest dollar"),
    ],
)
def test_ceiling_band_kept_without_the_ceiling(source):
    without_ceil = _typed(source, REG, scalars=(0.3,))
    assert 99.0 in without_ceil or 50.0 in without_ceil
    if source != BAND:
        with_ceil = _typed(source, REG, scalars=(0.3,), extra_rules=(CEIL_RULE,))
        assert with_ceil & {50.0, 99.0}


@pytest.mark.parametrize(
    ("source", "value", "module"),
    [
        pytest.param(
            "A household that reports in the fifth month, month five, keeps "
            "its benefit.",
            5.0,
            None,
            id="number-folded-into-an-input-name",
        ),
        pytest.param(
            "A member age sixty or older is exempt.",
            60.0,
            {
                "deferred_outputs": [
                    {"name": "exempt", "reason": "Chart 9 is not available."}
                ]
            },
            id="number-of-a-deferred-unit",
        ),
        pytest.param(
            "Count applications filed in the thirty (30) preceding days.",
            30.0,
            None,
            id="number-dropped",
        ),
    ],
)
def test_class_a_dropped_numbers_stay_refused(source, value, module):
    # A real number the module does not name stays demanded, also next to a
    # proven list run.
    listed = "1) Report every change.\n2) Keep the records.\n" + source
    for text in (source, listed):
        assert value in _typed(text, REG, module=module)
        assert value in set(_view(text, REG))


def test_eval_exempts_the_band_only_for_a_ceiling_module():
    from axiom_encode.harness.evals import _ceiling_band_exempt_spans

    def module(*rules):
        return yaml.safe_dump(
            {"format": "rulespec/v1", "module": {}, "rules": list(rules)}
        )

    spans = _ceiling_band_exempt_spans(
        module(CEIL_RULE), BAND, corpus_citation_path=REG
    )
    assert [BAND[start:end] for start, end in spans] == ["1-99"]
    plain = {"name": "share", "versions": [{"formula": 0.3}]}
    assert (
        _ceiling_band_exempt_spans(module(plain), BAND, corpus_citation_path=REG) == ()
    )
    assert (
        _ceiling_band_exempt_spans(module(CEIL_RULE), BAND, corpus_citation_path=NON_US)
        == ()
    )


# -- review of the first version: attacks and fixes ------------------------------

from axiom_encode.harness.validator_pipeline import (  # noqa: E402
    extract_typed_numeric_inventory_occurrences_from_text as _inventory,
)


def _assert_no_release(switched_off, source, citation, kept):
    """The rules release nothing here: both readings equal the rules-off ones.

    `kept` names the values at stake; the structural locator reader may
    already drop some of them on main."""

    for profile in PROFILES:
        off = switched_off(source, citation, profile)
        assert _readings(source, citation, profile) == off, (profile, off, kept)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            "Ann lives alone, so her household size is 1. Bob lives with his wife, "
            "so his household size is 2. Carl lives with his wife and son, so his "
            "household size is 3. Each household applies.",
            id="household-sizes-ending-sentences",
        ),
        pytest.param(
            "The minimum household size is 1. The maximum number of cars is 2. "
            "The months counted are 3. Each applies.",
            id="limits-ending-sentences",
        ),
        pytest.param(
            "Pay Fees 1. Then Rent 2. Then Utilities 3. Then Phone",
            id="capital-words-after-numbers",
        ),
        pytest.param(
            "The first payment is $1. The second payment is $2. The third payment "
            "is $3. Each payment counts.",
            id="amounts-ending-sentences",
        ),
        pytest.param(
            "A child counts from age 1. A toddler counts from age 2. A preschooler "
            "counts from age 3. Older children count too.",
            id="ages-ending-sentences",
        ),
        pytest.param(
            "The first review is in month 1. The second review is in month 2. The "
            "last review is in month 3. Reviews are logged.",
            id="months-ending-sentences",
        ),
        pytest.param(
            "The first rate is 1. The second rate is 2. The third rate is 3. "
            "Rates are percentages of the line.",
            id="rates-ending-sentences",
        ),
    ],
)
def test_sentence_final_quantities_are_no_flattened_list(switched_off, source):
    _assert_kept(switched_off, source, REG, [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        (
            "Limits:\n1. 130 percent of poverty\n2. 165 percent for elderly\n",
            [1.3, 1.65],
        ),
        ("Household size Maximum allotment\n1 $291\n2 $535\n3 $766\n", [1.0, 2.0, 3.0]),
        (
            "Household size Maximum allotment\n1. $291\n2. $535\n3. $766\n",
            [1.0, 2.0, 3.0],
        ),
        (
            "Allotment by size\n1. Person $291\n2. Persons $535\n3. Persons $766\n",
            [1.0, 2.0, 3.0],
        ),
        (
            "Allotment by size\n1. Member $291\n2. Members $535\n3. Members $766\n",
            [1.0, 2.0, 3.0],
        ),
        (
            "Benefit Level 1 is $100. Benefit Level 2 is $200. Level 3 is $300.\n",
            [1.0, 2.0, 3.0],
        ),
        ("The period is:\n(1) year for students;\n(2) years for others.\n", [1.0, 2.0]),
        ("List:\n1. 5\n2. 10\n3. 15\n", [1.0, 2.0, 3.0, 5.0, 10.0, 15.0]),
        ("4. Fourth item applies\n5. Fifth item applies\n", [4.0, 5.0]),
        (
            "Requirements:\n1. Apply in person\n2. Wait 3 months\n3. Report changes\n",
            [3.0],
        ),
    ],
)
def test_list_quantity_look_alikes_release_nothing(switched_off, source, kept):
    _assert_no_release(switched_off, source, REG, kept)


def test_ordinal_and_quantity_of_one_value_are_separate_occurrences():
    source = "Requirements:\n1. Apply in person\n2. Wait\n3. Report within 3 months\n"
    assert _view(source, REG).count(3.0) == 1
    assert 3.0 in _typed(source, REG)


@pytest.mark.parametrize(
    "source",
    [
        # Review round 2: a proven opening, then sentences that end in numbers.
        "See the examples below. 1. Ann lives with her son, so her household "
        "size is 2. Bob lives with two sons, so his household size is 3. Each "
        "example uses the same rule.",
        "Household sizes: 1. Ann is single. Bob's household is 2. Carl's "
        "household is 3. Each household applies.",
        "A. Household Size 1. Ann is single and the size is 2. Bob has a son and "
        "the size is 3. Each example applies.",
        "Count: A. Liquid Assets 1. Cash on hand 2. Money in banks 3. Savings bonds",
        # Short sentences without punctuation between the labels.
        "Examples: 1. Ann lives alone 2. Bob lives with one son 3. Carl applies",
        "1. Ann lives alone\nHer size is 1 Bob pays rent 2. Carl pays 3. Done",
        "Rules. 1. Cash counts Age limit 2. Bonds count Age limit 3. Stocks count",
        "A. Limits 1. Ann earns Over 2. Bob earns Under 3. Carl earns",
    ],
)
def test_no_list_flattened_into_running_text_is_released(switched_off, source):
    for profile in PROFILES:
        off = switched_off(source, REG, profile)
        on = _readings(source, REG, profile)
        assert set(on[0]) == set(off[0]) and on[1] == off[1], (profile, off, on)
    assert labels.RULE_LIST_ORDINAL not in _rules(source, REG)


# -- R3 anchor and boundaries ----------------------------------------------------


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        pytest.param(
            "Households of 5 DE Reg. 1234 (2/1/02) pay.", [5.0], id="mid-sentence"
        ),
        pytest.param(
            "Pay $40.\n5 Pa.B. 1234 (March 4, 2000)\n", [5.0], id="other-state"
        ),
        pytest.param(
            "End. 1234 DE Reg. 5 (01/01/10)", [1234.0], id="four-digit-volume"
        ),
        pytest.param("End. 13 DE Reg. 1086 (01/01/201)", [13.0], id="three-digit-year"),
        pytest.param("End. $13 DE Reg. 1086 (02/01/10)", [13.0], id="amount-sign"),
    ],
)
def test_register_note_needs_a_history_position_and_its_grammar(
    switched_off, source, kept
):
    _assert_kept(switched_off, source, DE, kept)
    assert labels.RULE_REGISTER_HISTORY not in _rules(source, DE)


def test_register_note_at_a_line_start_and_in_a_run_releases(switched_off):
    source = "Report it.\n13 DE Reg. 1086 (02/01/10) 15 DE Reg. 1030 (01/01/12)"
    _assert_released(switched_off, source, DE, [], [13.0, 15.0])


def test_delaware_code_citation_is_not_a_register_note():
    assert not labels.register_history_discharges(
        "Under 16 Del. C. 512 (1) pay $40.", corpus_citation_path=DE
    )


# -- R4a ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("ages 18-49", [18.0, 49.0]),
        ("$1-$99", [1.0, 99.0]),
        ("pages 3-5", [3.0, 5.0]),
        ("is -5 now", [-5.0]),
        ("income - 20% deduction", [0.2]),
        ("a -1 adjustment", [-1.0]),
        ("gross-1,442", [1442.0]),
        ("(-4580)", [-4580.0]),
    ],
)
def test_signs_that_no_mask_orphaned_are_unchanged(text, values):
    assert sorted(o.value for o in _inventory(text, profile="legacy")) == sorted(values)


def test_digit_joiner_reading_is_recorded_in_both_readings():
    source = "The information noted in FS 888-1 shall be requested."
    rules = {r["rule"] for r in _analysis(source, REG).numeric_recall_discharges}
    assert labels.RULE_DIGIT_JOINER in rules
    records: list = []
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=REG,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        discharge_records=records,
    )
    joiner = [r for r in records if r["rule"] == labels.RULE_DIGIT_JOINER]
    assert [r["text"] for r in joiner] == ["888-1"]


def test_occurrence_count_records_its_discharges():
    source = "Rules: 1) Report; 2) Keep records; 3) Pay. 13 DE Reg. 1086 (02/01/10)"
    records: list = []
    sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=DE,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        discharge_records=records,
    )
    assert {r["rule"] for r in records} == {
        labels.RULE_LIST_ORDINAL,
        labels.RULE_REGISTER_HISTORY,
    }
    assert all(source[slice(*r["matched"])] == r["text"] for r in records)


# -- R4b -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "citation", "kept"),
    [
        ("Section 9007 allows $2,000 in resources.\n", DE, [2000.0]),
        ("A Section 8 voucher of $500 counts.\n", DE, [8.0, 500.0]),
        ("Chapter 301 households of 4 get $20.\n", ME, [301.0, 4.0, 20.0]),
        # The recorded Maine grammar belongs to chapter 301 only.
        (
            "See FS 444-3 for $40.\n",
            "us-me/regulation/dhhs/ofi/chapter-332/block-1",
            [40.0],
        ),
    ],
)
def test_quantities_after_section_cues_release_nothing(
    switched_off, source, citation, kept
):
    _assert_no_release(switched_off, source, citation, kept)


def test_recorded_grammar_does_not_reach_a_second_document():
    assert (
        labels.section_label_grammar("us-me/regulation/dhhs/ofi/chapter-332/block-1")
        is None
    )
    assert not labels.section_label_discharges(
        "per Section 999-3 Chart 8.",
        corpus_citation_path="us-me/regulation/dhhs/ofi/chapter-332/block-1",
    )


def test_unit_label_outside_the_document_number_proves_no_grammar():
    assert (
        labels.section_label_grammar(
            "us-de/regulation/title-16/9000-food-stamp-program/8046"
        )
        is None
    )


def test_three_digit_chart_and_list_numbers_are_not_labels():
    assert not [
        d
        for d in labels.section_label_discharges(
            "per Section 999-3 Chart 100.", corpus_citation_path=ME
        )
        if "100" in "per Section 999-3 Chart 100."[slice(*d.span)]
    ]
    assert not labels.list_ordinal_discharges(
        "Do: 100. Ask the unit; 101. Ask the office."
    )


def test_a_span_that_overlaps_a_discharge_is_not_covered():
    discharge = labels.StructuralLabelDischarge(
        labels.RULE_LIST_ORDINAL, (5, 7), (5, 8)
    )
    assert discharge.covers((5, 7)) and discharge.covers((6, 7))
    assert not discharge.covers((4, 7))
    assert not discharge.covers((6, 8))
    assert not discharge.covers((6, 6))
    assert not discharge.covers(None)


# -- the ceiling must round money -------------------------------------------------


@pytest.mark.parametrize(
    "rule",
    [
        pytest.param(
            {"name": "years", "versions": [{"formula": "ceil(months / 12)"}]},
            id="ceil-of-a-count",
        ),
        pytest.param(
            {
                "name": "amount",
                "dtype": "Money",
                "rounding": "half_up",
                "versions": [{"formula": "income * 0.3"}],
            },
            id="money-rounded-half-up",
        ),
        pytest.param(
            {
                "name": "amount",
                "dtype": "Money",
                "rounding": "floor",
                "metadata": _cites(ROUND_UP),
                "versions": [{"formula": "income * 0.3"}],
            },
            id="money-rounded-down",
        ),
        pytest.param(
            {
                "name": "fee",
                "dtype": "Money",
                "versions": [{"formula": "ceil(months / 12) * 100"}],
            },
            id="money-ceil-of-a-count-without-citation",
        ),
        pytest.param(
            {
                "name": "fee",
                "dtype": "Money",
                "metadata": _cites("Pay $40."),
                "versions": [{"formula": "ceil(months / 12) * 100"}],
            },
            id="money-ceil-citing-another-sentence",
        ),
        pytest.param(
            {
                "name": "years",
                "metadata": _cites(ROUND_UP),
                "versions": [{"formula": "ceil(months / 12)"}],
            },
            id="cited-ceil-of-a-count",
        ),
        pytest.param(
            {
                "name": "amount",
                "unit": "points",
                "rounding": "ceil",
                "metadata": _cites(ROUND_UP),
                "versions": [{"formula": "income * 0.3"}],
            },
            id="cited-ceil-in-a-non-currency-unit",
        ),
    ],
)
def test_ceiling_band_kept_without_a_money_ceiling(rule):
    source = BAND + "Pay $40.\n"
    assert {1.0, 99.0} <= _typed(source, REG, scalars=(0.3,), extra_rules=(rule,))


@pytest.mark.parametrize(
    "rule",
    [
        pytest.param(CEIL_RULE, id="ceil-of-money"),
        pytest.param(
            {
                "name": "amount",
                "unit": "USD",
                "rounding": "ceil",
                "metadata": _cites(ROUND_UP),
                "versions": [{"formula": "income * 0.3"}],
            },
            id="usd-rounded-up",
        ),
    ],
)
def test_ceiling_band_released_with_a_money_ceiling(rule):
    source = BAND + "Pay $40.\n"
    assert not {99.0} & _typed(source, REG, scalars=(0.3,), extra_rules=(rule,))


@pytest.mark.parametrize(("kind", "released"), [("currency", True), ("count", False)])
def test_declared_unit_must_be_a_currency(kind, released):
    rule = {
        "name": "amount",
        "unit": "dollars",
        "rounding": "ceil",
        "metadata": _cites(ROUND_UP),
        "versions": [{"formula": "income * 0.3"}],
    }
    module = {"units": [{"name": "dollars", "kind": kind, "minor_units": 2}]}
    payload = {"format": "rulespec/v1", "module": {}, "rules": [rule], **module}
    assert bool(labels.ceiling_citations(payload)) is released


def test_joiner_record_needs_a_digit_before_the_dash():
    assert labels.digit_joiner_records("Form W-2 copies", [(7, 8)]) == ()
    (record,) = labels.digit_joiner_records("FS 888-1 copies", [(7, 8)])
    assert record["text"] == "888-1"


def test_eval_records_the_ceiling_band():
    from axiom_encode.harness.evals import _ceiling_band_exemptions

    content = yaml.safe_dump(
        {"format": "rulespec/v1", "module": {}, "rules": [CEIL_RULE]}
    )
    (item,) = _ceiling_band_exemptions(content, BAND, corpus_citation_path=REG)
    assert item.rule == labels.RULE_CEILING_BAND
    assert item.record(BAND)["text"].endswith("1-99¢")


def test_a_cited_band_other_than_one_to_ninety_nine_is_kept():
    other = "Round the product up to the next whole dollar if it ends in 1-50¢."
    rule = {**CEIL_RULE, "metadata": _cites(other)}
    source = BAND.replace(ROUND_UP, other)
    assert 50.0 in _typed(source, REG, scalars=(0.3,), extra_rules=(rule,))
