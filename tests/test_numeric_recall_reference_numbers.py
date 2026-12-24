"""Numbers that only point to something leave numeric recall.

All source text is synthetic. Each form is one whole printed shape. Every
look-alike that states a value keeps its demand.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import numeric_recall_reference_numbers as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)

UNIT = "us-zz/manual/agency/handbook/540-resources-540-3-countable/block-2"
FOUR = "us-zz/manual/agency/handbook/2600-calculation/page-9"
PLAIN = "us-zz/regulation/agency/chapter-9/block-4"
PAGE = "us-zz/manual/agency/handbook/page-310"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _demanded(source: str, citation: str = UNIT) -> list[float]:
    return sorted(
        float(item.value)
        for item in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=citation, extract_numeric_occurrences=INVENTORY
        )
    )


def _rules(source: str, citation: str = UNIT) -> set[str]:
    return {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    } & set(forms.REFERENCE_NUMBER_RULES)


def test_every_rule_is_registered():
    assert set(forms.REFERENCE_NUMBER_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


OREGON = "us-or/manual/agency/handbook/page-3"
WASHINGTON = "us-wa/manual/agency/handbook/page-3"
MICHIGAN = "us-mi/manual/agency/handbook/page-3"
FLORIDA = "us-fl/manual/agency/handbook/page-3"
MONTANA = "us-mt/manual/dphhs/medicaid/cma404-1/page-2"
ARKANSAS = "us-ar/manual/dco/medicaid/policy-manual/page-7"
POINTS = [
    (forms.RULE_STATE_RULE_NUMBER, "Ask first (see OAR 461-160 -0015).", OREGON),
    (forms.RULE_STATE_RULE_NUMBER, "See OAR 407-005-0100 to 407-\n005-0120.", OREGON),
    (forms.RULE_STATE_RULE_NUMBER, "See chapter 388-02 WAC for the terms.", WASHINGTON),
    (forms.RULE_STATE_RULE_NUMBER, "See WAC 388-406-0055 for the terms.", WASHINGTON),
    (
        forms.RULE_STATE_RULE_NUMBER,
        "Mich Admin Code, R 400.3151 - 400.3180 applies.",
        MICHIGAN,
    ),
    (
        forms.RULE_STATE_RULE_NUMBER,
        "Under Sections 414.095(16) and 414.39(10), Florida Statutes, ask.",
        FLORIDA,
    ),
    (forms.RULE_EXAMPLE_LABEL, "Chapter 8: Examples TANF Example 1: Ask.", OREGON),
    (forms.RULE_OWN_MANUAL_SECTION, "See CMA 602-1 Income Disregards.", MONTANA),
    (
        forms.RULE_OWN_MANUAL_SECTION,
        "MEDICAL SERVICES POLICY MANUAL, SECTION D D- 300 State Residency",
        ARKANSAS,
    ),
    (forms.RULE_OWN_MANUAL_SECTION, "The rules at MS H-200-212 apply.", ARKANSAS),
    (forms.RULE_REASON_CODE, "Enter closing code 29, and wait.", UNIT),
    (forms.RULE_FORM_POSITION, "Enter it in Field 33 equal to the figure.", UNIT),
    (forms.RULE_FORM_POSITION, "Enter the figures in Fields 33-35.", UNIT),
    (forms.RULE_FORM_POSITION, "Use the code in field 5 of the screen.", UNIT),
    (forms.RULE_FORM_POSITION, "Select Option 10 on the screen.", UNIT),
    (forms.RULE_FORM_POSITION, "Mail it to P.O. Box 100229, Ridge.", UNIT),
    (forms.RULE_FORM_POSITION, "Mail it to PO Box 8206, Ridge.", UNIT),
    (forms.RULE_FORM_POSITION, "Mail it to Post Office Box 5624, Ridge.", UNIT),
    (forms.RULE_FORM_POSITION, "Mark Box 12 on the notice.", UNIT),
    (forms.RULE_FORM_POSITION, "Step 2 – Income", UNIT),
    (forms.RULE_FORM_POSITION, "The limit is in Table 2 (see the end).", UNIT),
    (forms.RULE_APPENDIX_NUMBER, "Refer to Appendix A-9 for the amounts.", UNIT),
    (forms.RULE_APPENDIX_NUMBER, "Use Chapter M11, Appendix 2.", UNIT),
    (forms.RULE_NAMED_FORM, "Send the checklist (IL444-0267) to the client.", UNIT),
    (
        forms.RULE_FEDERAL_CITATION,
        "Persons without dependents\n\n7 U.S.C. § 2015(o)(3)(A)(ii)(II)\n\nThe rule goes on.",
        PLAIN,
    ),
    (forms.RULE_FEDERAL_CITATION, "The rule applies.\n\n7 CFR § 273.1(b)(3 )", PLAIN),
    (
        forms.RULE_FEDERAL_CITATION,
        "The rule applies. 7 CFR § 273.2(d(1) Tell the applicant.",
        PLAIN,
    ),
    (
        forms.RULE_SECTION_SIGN_LIST,
        "Members as specified in §§ 273.4 and 273.5, respectively, are out.",
        PLAIN,
    ),
    (forms.RULE_EXAMPLE_LABEL, "Ask for proof. Example 3: A person asks.", UNIT),
    (forms.RULE_EXAMPLE_LABEL, "Ask for proof.\n\nExample 3 : A person asks.", UNIT),
    (
        forms.RULE_EXAMPLE_LABEL,
        "Ask for proof. EXAMPLE 1 OF NEGATIVE CHANGE: A person asks.",
        UNIT,
    ),
    (forms.RULE_OWN_CHAPTER_SECTION, "This is explained. See 540.34, Residents.", UNIT),
    (
        forms.RULE_OWN_CHAPTER_SECTION,
        "Use the rules in SNAP HB 540.71 and 540.72 to decide.",
        UNIT,
    ),
    (
        forms.RULE_OWN_CHAPTER_SECTION,
        "The worker asks.\n\n540.312 Reporting Lottery Winnings\n\nThe household reports.",
        UNIT,
    ),
    (
        forms.RULE_OWN_CHAPTER_SECTION,
        "Refer to 2640.0118 for the personal needs allowance.",
        FOUR,
    ),
    (forms.RULE_CHAPTER_NUMBER, "Use the limit (found in Chapter 3000).", PLAIN),
    (forms.RULE_REASON_CODE, "Reject it with reason code 063. Send a notice.", UNIT),
    (
        forms.RULE_REASON_CODE,
        "Send the notice (reason code 099, option 3) to the client.",
        UNIT,
    ),
    (forms.RULE_NOTICE_OPTION, "Select notice 083 option 4, then write why.", UNIT),
    (
        forms.RULE_QUESTION_NUMBER,
        "Answer “No” to questions 3 and 7 on the first page.",
        UNIT,
    ),
    (forms.RULE_QUESTION_NUMBER, "Use the answer to question 12 on the form.", UNIT),
    (forms.RULE_APPENDIX_NUMBER, "A ppendix A 1 lists acceptable documents.", UNIT),
    (forms.RULE_APPENDIX_NUMBER, "Persons described in Appendix A 2 may ask.", UNIT),
    (forms.RULE_APPENDIX_NUMBER, "Appendix 2: Resource Standards", UNIT),
    (
        forms.RULE_OPERATIONS_MEMO,
        "The project (see Operations Memoranda 070104).",
        UNIT,
    ),
    (forms.RULE_NUMBERED_GUIDE, "Read the ERDC Provider Guide (7492).", UNIT),
    (
        forms.RULE_ORDINAL_REQUIREMENT,
        "First Requirement: Ask. Second Requirement: Sign. "
        "Third Requirement: Wait. Fourth Requirement: Reply.",
        UNIT,
    ),
    (forms.RULE_NAMED_FORM, "State Form 37588/FI-0118 is an agreement.", UNIT),
    (forms.RULE_NAMED_FORM, "Use Schedule K of 1065 (for partnerships).", UNIT),
    (
        forms.RULE_NONIMMIGRANT_CLASS,
        "K-3 nonimmigrant spouse of a citizen. K-4 child of K-3.",
        UNIT,
    ),
    (
        forms.RULE_SPACED_HEADING,
        "All criteria are met.\n8. 1 2 D E F I N I T I O N\nA member is a person.",
        UNIT,
    ),
    (
        forms.RULE_OWN_PAGE_NUMBER,
        "Z Z A P M A N U A L\n\n310 Residents in a category",
        PAGE,
    ),
    (forms.RULE_TELEPHONE, "You may call (202) 606- 5000 to check a card.", UNIT),
]


@pytest.mark.parametrize(("rule", "source", "citation"), POINTS)
def test_a_number_that_points_to_something_leaves_the_demand(rule, source, citation):
    assert rule in _rules(source, citation)
    assert _demanded(source, citation) == []


@pytest.mark.parametrize(("rule", "source", "citation"), POINTS)
def test_the_same_unit_still_demands_a_limit_beside_the_reference(
    rule, source, citation
):
    limit = "\n\nThe limit is $4,321 for 3 months and 17 percent for persons of age 61."
    assert _demanded(source + limit, citation) == [0.17, 3.0, 61.0, 4321.0]


@pytest.mark.parametrize(("rule", "source", "citation"), POINTS)
def test_the_rules_read_only_units_of_the_united_states(rule, source, citation):
    assert _rules(source, "nz/statute/act-1/section-2") == set()


@pytest.mark.parametrize(
    ("source", "values"),
    [
        # a value behind the name of the thing
        ("The household reports within 540.31 dollars.", [540.31]),
        ("The standard is 540.312 for one person.", [540.312]),
        ("See 540.31 per month as the standard.", [540.31]),
        ("540.31 Monthly Benefit", [540.31]),
        ("540.312 is the monthly amount", [540.312]),
        ("Refer to 614.20 in the table.", [614.2]),
        ("Example: 4 persons ask.", [4.0]),
        ("The case of Example 2: 30 days pass.", [30.0]),
        ("Choose 4 options or 6 fields.", [4.0, 6.0]),
        ("Books per Box 250 Cartons per Order 40", [40.0, 250.0]),
        ("Books per Box 25", [25.0]),
        ("Box 250 holds the books.", [250.0]),
        ("Entry Rate $42,630 Option 4 $45,777", [4.0, 42630.0, 45777.0]),
        ("The field 5 acres in size is exempt.", [5.0]),
        ("Option 10 percent of income.", [0.1]),
        ("Table 4 persons at $914.00 and $332.00.", [4.0, 332.0, 914.0]),
        ("Line 3 months of income.", [3.0]),
        ("Appendix 2 persons live there.", [2.0]),
        ("MS F-110 and CMA 602-1 apply.", [110.0]),
        ("D-300 units are allowed.", [300.0]),
        ("Example 4:30 p.m. is late.", [4.0]),
        ("The worker asks 3 questions of 7 members.", [3.0, 7.0]),
        ("Ask the question 3 times a week.", [3.0]),
        ("Answer the questions 5 and 6 days later.", [5.0, 6.0]),
        ("The household has questions 3 members must answer.", [3.0]),
        ("Use the reason code 30 days after the notice.", [30.0]),
        ("Send the notice 10 days before the change.", [10.0]),
        ("Send notice 100 option 4 times.", [4.0, 100.0]),
        ("The code 45 limit applies.", [45.0]),
        ("Appendix A 2 persons receive the amount.", [2.0]),
        ("Appendix A 2 may receive 45 percent.", [0.45]),
        ("The Income Guide (1580) applies.", [1580.0]),
        ("Fourth Requirement: The person signs.", [4.0]),
        ("Live in Salem, Oregon 12000 people do.", [12000.0]),
        ("The state form 1500 dollars.", [1500.0]),
        ("U-1 and K-3 are rows of the table.", None),
        ("A visa holder in group K-9 pays 9.", None),
        ("7 CFR 273.9 (2 adults and a child) applies.", [2.0]),
        ("Members under §§ 273.4 and 273.5 percent of income.", None),
        ("Members under §§ 273.4 and 18.5, respectively.", None),
    ],
)
def test_a_value_beside_a_reference_word_keeps_its_demand(source, values):
    found = _demanded(source)
    if values is None:
        assert found
    else:
        assert [value for value in values if value not in found] == []


def test_a_payment_table_is_no_list_of_sections():
    table = (
        "Refer to the table.\n\n914.00 332.00\n\n540.31 540.11 First Amount\n\n"
        "540.312 540.11 Second Amount"
    )
    assert _rules(table) == set()
    assert _demanded(table) == [332.0, 540.11, 540.11, 540.31, 540.312, 914.0]


def test_the_chapter_must_be_the_chapter_of_the_path():
    source = "This is explained. See 522.34, Residents."
    assert forms.RULE_OWN_CHAPTER_SECTION not in _rules(source, UNIT)
    assert forms.RULE_OWN_CHAPTER_SECTION not in _rules(source, PLAIN)


def test_the_page_number_must_be_the_page_of_the_path():
    source = "Z Z A P M A N U A L\n\n311 Residents in a category"
    assert _demanded(source, PAGE) == [311.0]
    assert _demanded("Z Z A P\n\n310 Residents in a category", PAGE) == [310.0]


def test_an_ordinal_run_with_a_gap_is_no_run():
    source = (
        "First Requirement: Ask. Third Requirement: Wait. Fourth Requirement: Reply."
    )
    assert _demanded(source) != []
    assert forms.RULE_ORDINAL_REQUIREMENT not in _rules(source)


def test_a_class_needs_a_unit_about_nonimmigrants():
    assert _rules("K-3 spouse of a citizen.") == set()
