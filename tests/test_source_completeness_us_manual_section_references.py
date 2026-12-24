"""A sibling-section number before its title, and a chart label, are locators.

A manual with a recorded section list cites a sibling section by its number
and title (`Refer to 2110 Rapid Claim Handling .`) and numbers each chart by
its section (`Chart 2405.1`). Both numeric gates demanded a named scalar for
the section number and for the chart label: typed numeric recall and the
positional occurrence view.

The rule reads `MANUAL_SECTION_TITLES`. A number is a section reference only
when the recorded title of that same number follows it. A bare number that
equals a section number stays a value.

The source text and the section list of the tests are synthetic. Tests of the
recorded Georgia list build their text from the list itself.
"""

from __future__ import annotations

import functools
from collections import Counter

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.manual_locator_metadata import MANUAL_SECTION_TITLES
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

NAMESPACE = "us-zz/manual/agency/snap"
UNIT = f"{NAMESPACE}/2405/block-3"
APPENDIX_UNIT = f"{NAMESPACE}/appendix-a-standards/block-2"
SIBLING_MANUAL = f"{NAMESPACE}-x/2405/block-3"
OTHER_MANUAL = "us-zz/manual/agency/tanf/2405/block-3"
REGULATION = "us-zz/regulation/agency/snap/2405/block-3"
NON_US = "uk/manual/agency/snap/2405/block-3"
SECTIONS = {
    "2110": "Rapid Claim Handling",
    "2205": "Household Groups",
    "2355": "Able Adults (AA)",
    "2405": "Assets",
    "2420": "Earnings",
    "2612": "Work Income Deduction",
    "2620": "Budget for a Group with Sponsored Members",
}
GEORGIA = "us-ga/manual/dfcs/snap"
REFERENCE_VALUES = {float(number) for number in SECTIONS} | {
    2110.1,
    2405.1,
    2405.12,
    2420.2,
}
PROFILES = ("legacy", "en-US")
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "


@pytest.fixture(autouse=True)
def _synthetic_section_list(monkeypatch):
    monkeypatch.setitem(sc.MANUAL_SECTION_TITLES, NAMESPACE, SECTIONS)


def _extractor(profile: str):
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile=profile
    )


def _occurrence_view(source: str, citation: str, profile: str) -> list[float]:
    """The numbers the encode eval's occurrence count demands."""

    return sorted(
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(profile),
        )
    )


def _typed_recall(source: str, citation: str, profile: str) -> list[float]:
    """The values typed numeric recall demands of a module without scalars."""

    candidate = yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": []})
    issues = sc.analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=_extractor(profile),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return sorted(
        {
            float(issue[len(PREFIX) :].split(" ", 1)[0])
            for issue in issues
            if issue.startswith(PREFIX)
        }
    )


def _both(source: str, citation: str, profile: str) -> tuple[list[float], list[float]]:
    return (
        _occurrence_view(source, citation, profile),
        _typed_recall(source, citation, profile),
    )


def _without_rule(monkeypatch, source: str, citation: str, profile: str):
    with monkeypatch.context() as patch:
        patch.setattr(sc, "MANUAL_SECTION_TITLES", {})
        return _both(source, citation, profile)


RELEASED = (
    # (source, values still demanded)
    (
        "Count a vehicle worth more than 4650 dollars. "
        "Refer to 2110 Rapid Claim Handling .",
        [4650.0],
    ),
    (
        "A group of 3 members is one unit. Refer to 2205 Household Groups for "
        "policy on a group of 9 members.",
        [3.0, 9.0],
    ),
    (
        "Verify these items before 30 days pass:\n\nidentity\n\n"
        "earnings ( 2420 Earnings )\n\nresidency",
        [30.0],
    ),
    (
        "A member aged 18 must register (Refer to 2355 Able Adults (AA) ).",
        [18.0],
    ),
    (
        "Some actions need no notice. Refer to 2420 Earnings , for the 20 day period.",
        [20.0],
    ),
    (
        "Deduct 40 dollars of the gross amount.\n\nRefer to 2405 Assets.",
        [40.0],
    ),
    (
        "Use 130 dollars of the standard. See 2405 Assets ; 2420 Earnings ; "
        "and 2612 Work Income Deduction .",
        [130.0],
    ),
    (
        "The limit is 2250 dollars. Refer to 2620 Budget for a Group with "
        "Sponsored Members .",
        [2250.0],
    ),
    (
        "Refer to 2110 Rapid  Claim\tHandling and allow 7 days.",
        [7.0],
    ),
    (
        "Refer to 2420 Earnings\nA group may keep 2000 dollars.",
        [2000.0],
    ),
    (
        "Chart 2405.1 Types of Assets , lists each asset. The limit is 3000 dollars.",
        [3000.0],
    ),
    (
        "Proceeds are income. Refer to Chart 2420.2, Types of Earnings . "
        "Disregard 50 dollars.",
        [50.0],
    ),
    (
        "Use Chart 2405.1 below for a claim of 125 dollars.\n\n"
        "Chart 2405.1 - Asset Types",
        [125.0],
    ),
    (
        "Refer to Chart 2110.1, 2110 Rapid Claim Handling , within 10 days.",
        [10.0],
    ),
    (
        "Refer to Chart 2405.12 . Deduct 40 dollars of the amount.",
        [40.0],
    ),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("citation", (UNIT, APPENDIX_UNIT))
@pytest.mark.parametrize(("source", "demanded"), RELEASED)
def test_reference_and_chart_label_are_not_demanded(
    source, demanded, citation, profile
):
    assert _both(source, citation, profile) == (demanded, demanded)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "demanded"), RELEASED)
def test_rule_removes_only_reference_demands(monkeypatch, source, demanded, profile):
    """Without the rule each view holds the same values plus the references."""

    occurrences, typed = _both(source, UNIT, profile)
    before_occurrences, before_typed = _without_rule(monkeypatch, source, UNIT, profile)
    removed = Counter(before_occurrences) - Counter(occurrences)
    assert removed and set(removed) <= REFERENCE_VALUES
    assert not Counter(occurrences) - Counter(before_occurrences)
    assert set(before_typed) - set(typed) == set(removed)
    assert set(typed) <= set(before_typed)
    assert set(typed) <= set(occurrences)


# (source, values that both views demand in both profiles). The numeric
# tokenizer reads some shapes by profile (`2110%`, `12 2110`): for these the
# list is empty and the test only compares with the rule switched off.
KEPT = (
    # A bare number that equals a section number is a value.
    ("Deny a group with income below 2110 .", [2110.0]),
    ("The group passes with 2110 or less.", [2110.0]),
    ("The limit is 2110.", [2110.0]),
    ("Refer to 2110 for the limit.", [2110.0]),
    ("(Refer to 2110)", [2110.0]),
    # The title is not the recorded title of that number.
    ("Refer to 2110 Rapid Claims .", [2110.0]),
    ("Refer to 2110 Rapid Claim Handlings .", [2110.0]),
    ("Refer to 2110 Rapid Claim Handling-related cases.", [2110.0]),
    ("Refer to 2110 rapid claim handling .", [2110.0]),
    ("Refer to 2110 RAPID CLAIM HANDLING .", [2110.0]),
    ("Refer to 2110 Household Groups .", [2110.0]),
    ("Refer to 2110 Rapid Claim .", [2110.0]),
    ("Refer to 2110, Rapid Claim Handling .", [2110.0]),
    ("Refer to 2110 - Rapid Claim Handling .", [2110.0]),
    ("Refer to 2110\nRapid Claim Handling .", [2110.0]),
    ("Refer to 2620 Budget for a Group .", [2620.0]),
    # The number is not a recorded section.
    ("Refer to 9110 Rapid Claim Handling .", [9110.0]),
    ("Refer to 211 Rapid Claim Handling .", [211.0]),
    ("Refer to 21100 Rapid Claim Handling .", [21100.0]),
    # The number is bound: an amount, a part of a number, an operand.
    ("Pay $2110 Rapid Claim Handling .", [2110.0]),
    ("Pay $ 2110 Rapid Claim Handling .", [2110.0]),
    ("Pay 2110.50 Rapid Claim Handling .", [2110.5]),
    ("Pay 2110% Rapid Claim Handling .", []),
    ("Take 3 x 2110 Rapid Claim Handling .", [3.0, 2110.0]),
    ("Take 3 X 2110 Rapid Claim Handling .", [3.0, 2110.0]),
    ("Take 3x 2110 Rapid Claim Handling .", []),
    ("Take 5000 - 2110 Rapid Claim Handling .", [2110.0, 5000.0]),
    ("Take 5000 − 2110 Rapid Claim Handling .", [2110.0, 5000.0]),
    ("Rows 12 2110 Rapid Claim Handling .", []),
    ("Rows 12  2110 Rapid Claim Handling .", []),
    ("Item #2110 Rapid Claim Handling .", []),
    ("Pay $\u2009 2110 Rapid Claim Handling .", []),
    ("Rows 12\u2009 2110 Rapid Claim Handling .", []),
    ("Income < 2110 Rapid Claim Handling .", [2110.0]),
    ("Subtract 5000 \u22122110 Rapid Claim Handling .", [5000.0]),
    ("Take 5000 \u20132110 Rapid Claim Handling .", [5000.0]),
    ("Income \u22642110 Rapid Claim Handling is exempt.", []),
    ("Income <2110 Rapid Claim Handling is exempt.", []),
    ("Income >2110 Rapid Claim Handling is exempt.", []),
    ("Pay \u20b92110 Rapid Claim Handling .", []),
    ("About ~2110 Rapid Claim Handling .", []),
    ("About \u00b12110 Rapid Claim Handling .", []),
    ("A ratio of 1:2110 Rapid Claim Handling .", []),
    ("Income > 2110 Rapid Claim Handling .", [2110.0]),
    ("Income \u2264 2110 Rapid Claim Handling .", [2110.0]),
    ("Income \u2265 2110 Rapid Claim Handling .", [2110.0]),
    ("The limit is 5000 -\n2110 Rapid Claim Handling .", [5000.0]),
    ("Multiply 3 x\n2110 Rapid Claim Handling .", [3.0]),
    ("Take 5000 -" + " " * 70 + "2110 Rapid Claim Handling .", [5000.0]),
    ("The limit is 25\n2110 Rapid Claim Handling .", [25.0]),
    ("month-7 -\n2110 Rapid Claim Handling .", []),
    ("Take 30% x 2110 Rapid Claim Handling .", [2110.0]),
    ("Take (3) x 2110 Rapid Claim Handling .", [2110.0]),
    ("Take three x 2110 Rapid Claim Handling .", [2110.0]),
    ("Pay \u20a62110 Rapid Claim Handling .", []),
    ("Take 5000 \uff0d 2110 Rapid Claim Handling .", []),
    ("Take 5000 \uff0b 2110 Rapid Claim Handling .", []),
    ("Income \u2267 2110 Rapid Claim Handling .", []),
    ("Take 12\u00bd 2110 Rapid Claim Handling .", []),
    ("Pay $ (2110 Rapid Claim Handling )", []),
    ("Maximum Amounts\f2420 Earnings .\n2405 Assets .", []),
    # A one-word title needs a closing mark or the end of the line.
    ("A group with 2420 Earnings is over the limit of 2000 .", [2000.0, 2420.0]),
    ("A group holds 2405 Assets and 2 vehicles.", [2.0, 2405.0]),
    ("Refer to 2420 Earnings 500 .", [500.0, 2420.0]),
    ("Refer to 2420 Earnings .5 .", [2420.0]),
    # A chart label needs the word, a recorded section and a chart number.
    ("The rate is 2405.1 for each member.", [2405.1]),
    ("Refer to Chart 9405.1 .", [9405.1]),
    ("Refer to chart 2405.1 .", [2405.1]),
    ("Refer to Charts 2405.1 .", [2405.1]),
    ("Refer to Chart 2405 .", [2405.0]),
    ("Refer to Chart 2405.0 .", [2405.0]),
    ("Refer to Chart 2405.125 .", []),
    ("Refer to Chart 2405.1% .", []),
    ("Refer to Chart 2405.1 % .", []),
    ("Refer to Chart 2405.1/2 .", []),
    ("Refer to Chart 2405.1 percent .", []),
    ("Refer to Chart 2405.1 Dollars .", [2405.1]),
    ("Refer to Chart $2405.1 .", [2405.1]),
    # A number after the label could join the word `Chart` once the label
    # is blank, so the label keeps its demand.
    ("Chart 2405.1 18 months of benefits.", []),
    ("Use Chart 2405.1  0.5 of the amount.", []),
    ("Chart 2405.1 $50 is disregarded.", [50.0]),
    ("Chart 2405.1 (3) members.", []),
    ("Chart 2405.1\n18 months of benefits.", [18.0]),
    ("Chart 2405.1 - 18 months.", [18.0]),
    ("Chart 2405.1-2 lists 5 items.", [5.0]),
    ("Chart 2405.1\u20132 lists 5 items.", [5.0]),
    ("Chart 2405.1\nPercent of income.", []),
    ("Chart 2405.1 2110 Rapid Claim Handling .", []),
    # All-capital spelling: the tokenizer's own reading, unchanged.
    ("CHART 2405.1 18-49 YEAR OLD ADULTS", []),
    ("USE CHART 2405.1 18 MONTHS", []),
    ("CHART 2405.1 - ASSET TYPES for 3 members", []),
    ("Refer to Flowchart 2405.1 .", [2405.1]),
    ("Refer to FlowChart 2405.1 .", [2405.1]),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "demanded"), KEPT)
def test_similar_shape_keeps_its_demand(monkeypatch, source, demanded, profile):
    views = _both(source, UNIT, profile)
    assert views == _without_rule(monkeypatch, source, UNIT, profile)
    assert set(demanded) <= set(views[0])
    assert set(demanded) <= set(views[1])


@pytest.mark.parametrize(
    "source",
    (
        "Subtract 5000 \u22122110 Rapid Claim Handling .",
        "Income \u22642110 Rapid Claim Handling is exempt.",
        "Income <2110 Rapid Claim Handling is exempt.",
        "A ratio of 1:2110 Rapid Claim Handling .",
        "Take 30% x 2110 Rapid Claim Handling .",
        "Take (3) x 2110 Rapid Claim Handling .",
        "Take three x 2110 Rapid Claim Handling .",
        "Pay \u20a62110 Rapid Claim Handling .",
        "Take 5000 \uff0d 2110 Rapid Claim Handling .",
        "Take 5000 \uff0b 2110 Rapid Claim Handling .",
        "Income \u2267 2110 Rapid Claim Handling .",
        "Take 12\u00bd 2110 Rapid Claim Handling .",
        "Pay $ (2110 Rapid Claim Handling )",
        "Refer to FlowChart 2405.1 .",
        "Chart 2405.1 18 months of benefits.",
        "Refer to Chart 2405.1 % .",
    ),
)
def test_bound_number_is_not_a_reference_span(source):
    """The rule itself takes nothing, whatever the tokenizer then reads."""

    assert (
        sc._us_manual_section_reference_spans(source, corpus_citation_path=UNIT) == ()
    )


def test_word_that_ends_in_x_does_not_bind_a_reference():
    source = "Allow 7 days for a tax 2110 Rapid Claim Handling ."
    for profile in PROFILES:
        assert _both(source, UNIT, profile) == ([7.0], [7.0])


@pytest.mark.parametrize("profile", PROFILES)
def test_number_that_another_locator_shape_blanks_still_binds(profile):
    """`Part <X>.A.5 and 9` is a locator of its own; its 9 touches 2420."""

    source = "See Part XII.A.5 and 9\n2420 Earnings ."
    assert 2420.0 in _occurrence_view(source, UNIT, profile)
    assert 2420.0 in _typed_recall(source, UNIT, profile)


def test_colon_before_a_space_opens_a_reference():
    source = "Allow 7 days. Refer to: 2110 Rapid Claim Handling ."
    for profile in PROFILES:
        assert _both(source, UNIT, profile) == ([7.0], [7.0])


def test_reference_after_dropped_scaffolding_restores_the_neighbour():
    """Known limit, pinned: the en-US tokenizer drops `18 (2) 2405` whole.

    With the reference blank it reads 18 alone, so 18 gains a demand. The
    new reading is the correct one.
    """

    source = "Multiply by 18 (2) 2405 Assets ."
    assert _both(source, UNIT, "en-US") == ([18.0], [18.0])
    assert _both(source, UNIT, "legacy") == ([18.0], [18.0])


@pytest.mark.parametrize("profile", PROFILES)
def test_row_of_a_quantity_table_keeps_its_demand(monkeypatch, profile):
    source = "Maximum Amounts\n2420 Earnings .\n2405 Assets .\n"
    views = _both(source, UNIT, profile)
    assert views == _without_rule(monkeypatch, source, UNIT, profile)
    assert {2405.0, 2420.0} <= set(views[0])
    assert {2405.0, 2420.0} <= set(views[1])


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("citation", (SIBLING_MANUAL, OTHER_MANUAL, REGULATION, NON_US))
@pytest.mark.parametrize(("source", "_demanded"), RELEASED)
def test_unit_outside_the_recorded_manual_is_unchanged(
    monkeypatch, source, _demanded, citation, profile
):
    assert _both(source, citation, profile) == _without_rule(
        monkeypatch, source, citation, profile
    )


@pytest.mark.parametrize("profile", PROFILES)
def test_value_next_to_a_reference_stays_demanded(profile):
    source = (
        "The limit is 2110\nRefer to 2110 Rapid Claim Handling .\n2110 is the "
        "limit for a group of 2 . Chart 2405.1 lists 2405 and 2405.1 again."
    )
    expected = [2.0, 2110.0, 2110.0, 2405.0, 2405.1]
    assert _occurrence_view(source, UNIT, profile) == expected
    assert _typed_recall(source, UNIT, profile) == sorted(set(expected))


def test_recorded_lists_are_well_formed():
    assert GEORGIA in MANUAL_SECTION_TITLES
    for namespace, sections in MANUAL_SECTION_TITLES.items():
        if namespace == NAMESPACE:
            continue
        assert namespace.startswith("us") and "/manual/" in namespace
        assert list(sections) == sorted(sections)
        for number, title in sections.items():
            assert number.isascii() and number.isdigit() and 3 <= len(number) <= 5
            assert title == " ".join(title.split())
            assert title[0].isupper()


@pytest.mark.parametrize("profile", PROFILES)
def test_each_recorded_georgia_section(profile):
    """Number and title are a reference; the bare number is a value."""

    unit = f"{GEORGIA}/3405/block-3"
    sections = MANUAL_SECTION_TITLES[GEORGIA]
    numbers = list(sections)
    for index, (number, title) in enumerate(sections.items()):
        in_title = [
            occurrence.value for occurrence in _extractor(profile)(f"{title} .")
        ]
        reference = f"Allow 77 days. Refer to {number} {title} ."
        assert _both(reference, unit, profile) == (
            sorted([77.0, *in_title]),
            sorted({77.0, *in_title}),
        )
        bare = f"Allow 77 days when income is below {number} ."
        assert _occurrence_view(bare, unit, profile) == [77.0, float(number)]
        other = sections[numbers[(index + 1) % len(numbers)]]
        if not other.startswith(title):
            mismatch = f"Allow 77 days. Refer to {number} {other} ."
            assert float(number) in _occurrence_view(mismatch, unit, profile)
        chart = f"Allow 77 days. Refer to Chart {number}.1 ."
        assert _both(chart, unit, profile) == ([77.0], [77.0])
