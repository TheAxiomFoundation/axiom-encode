"""Numbers that only point to something leave numeric recall.

All source text is synthetic. Each form is one whole printed shape. Every
look-alike that states a value keeps its demand.
"""

from __future__ import annotations

import functools
import time

import pytest

from axiom_encode.harness import numeric_recall_reference_numbers as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.test_numeric_recall_structural_labels import _typed, _view

UNIT = "us-zz/manual/agency/handbook/540-resources-540-3-countable/block-2"
FOUR = "us-zz/manual/agency/handbook/2600-calculation/page-9"
PLAIN = "us-zz/regulation/agency/chapter-9/block-4"
PAGE = "us-zz/manual/agency/handbook/page-310"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _both_gates(source: str, citation: str = UNIT) -> list[float]:
    """The demand of the legacy profile; both gates agree in each profile."""

    for profile in ("legacy", "en-US"):
        assert _typed(source, citation, profile) == set(
            _view(source, citation, profile)
        )
    return _demanded(source, citation)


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
PERCENT = "us-zz/manual/agency/130-percent-gross-income/block-1"
SOUTH_CAROLINA = "us-sc/manual/dss/snap-policy-manual/page-60"
ILLINOIS = "us-il/manual/agency/handbook/page-3"
ARKANSAS = "us-ar/manual/dco/medicaid/policy-manual/page-7"
HAWAII = "us-hi/regulation/har/17/676/page-10"
SNAP_PAGE = "us-ar/manual/dhs/snap-policy-manual/page-12"
RUNNING = "SNAP CERTIFICATION MANUAL – SECTION 9000"
POINTS = [
    (forms.RULE_STATE_RULE_NUMBER, "(Imp: HRS §§346-14, 346-29)", HAWAII),
    (forms.RULE_STATE_RULE_NUMBER, "(Auth: HRS §346-53) Ask first.", HAWAII),
    (forms.RULE_STATE_RULE_NUMBER, "(Imp: HRS §§231-51 to -59)", HAWAII),
    (forms.RULE_NAMED_FORM, "Send the notice (DCO- 263) to the client.", SNAP_PAGE),
    (forms.RULE_NAMED_FORM, "Send the DCO-254. Keep the DCO- 254.", SNAP_PAGE),
    (
        forms.RULE_NAMED_FORM,
        "Give the client Form SSA-2853. Sign the SSA-\n2853.",
        SNAP_PAGE,
    ),
    (forms.RULE_OWN_MANUAL_SECTION, "See SNAP 981.1-981.4 for the terms.", SNAP_PAGE),
    (forms.RULE_OWN_MANUAL_SECTION, "This is explained in SNAP 4800-4870.", SNAP_PAGE),
    (forms.RULE_OWN_MANUAL_SECTION, "Ask first (see SNAP 8200-\n8260).", SNAP_PAGE),
    (
        forms.RULE_OWN_MANUAL_SECTION,
        f"{RUNNING} 9400 Processing Standards 9441.1 Postponed Proof\n\nAsk first.",
        SNAP_PAGE,
    ),
    (
        forms.RULE_OWN_MANUAL_SECTION,
        f"{RUNNING} 9400 Processing Standards\n\n9441 Proof (When Needed)\n\nAsk.",
        SNAP_PAGE,
    ),
    (
        forms.RULE_OWN_MANUAL_SECTION,
        f"{RUNNING}\n\nAsk first. 9441 How Often Is It? SNAP Manual 04/01/2022 Ask.",
        SNAP_PAGE,
    ),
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
    (forms.RULE_FORM_POSITION, "See Table 2 for the limits.", UNIT),
    (forms.RULE_FORM_POSITION, "See Table 2 below.", UNIT),
    (forms.RULE_NAMED_FORM, "Send the checklist (IL444-0267) to the client.", ILLINOIS),
    (forms.RULE_REASON_CODE, "Reason code 556 or 583 is entered.", UNIT),
    (forms.RULE_REASON_CODE, "Use reason codes 556, 583 and 590.", UNIT),
    (forms.RULE_NONIMMIGRANT_CLASS, "Derivative T visas (T-2 or T-5) count.", UNIT),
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
    (forms.RULE_OWN_CHAPTER_SECTION, "Follow the steps in Section 540.5 first.", UNIT),
    (
        forms.RULE_OWN_CHAPTER_SECTION,
        "Use the rules in SNAP HB 540.71 and 540.72 to decide.",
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
        SOUTH_CAROLINA,
    ),
    (
        forms.RULE_OWN_PAGE_NUMBER,
        "Z Z A P M A N U A L\n\n310 Residents in a category",
        PAGE,
    ),
    (
        forms.RULE_OWN_PAGE_NUMBER,
        "Z Z A P M A N U A L\n\n310 Individuals in a category",
        PAGE,
    ),
    (forms.RULE_APPENDIX_NUMBER, "Refer to Appendix A-9 Income Limit", PAGE),
    (forms.RULE_TELEPHONE, "You may call (202) 606- 5000 to check a card.", UNIT),
]


@pytest.mark.parametrize(("rule", "source", "citation"), POINTS)
def test_a_number_that_points_to_something_leaves_the_demand(rule, source, citation):
    assert rule in _rules(source, citation)
    assert _both_gates(source, citation) == []


@pytest.mark.parametrize(("rule", "source", "citation"), POINTS)
def test_the_same_unit_still_demands_a_limit_beside_the_reference(
    rule, source, citation
):
    limit = "\n\nThe limit is $4,321 for 3 months and 17 percent for persons of age 61."
    assert _both_gates(source + limit, citation) == [0.17, 3.0, 61.0, 4321.0]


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
        ("See 540.31 3 persons.", [540.31]),
        ("Count it; see 540.5; then stop.", [540.5]),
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
        ("U-1 and K-3 are rows of the table.", [1.0, 3.0]),
        ("A visa holder in group K-9 asks.", [9.0]),
        ("A Visa gift card counts. Codes C-1 for one adult, C-2.", [1.0, 2.0]),
        ("7 CFR 273.9 (2 adults and a child) applies.", [2.0]),
        # found by the review: a label word that stands before a value
        ("EXAMPLE 3 PERSON HOUSEHOLD WITH INCOME: The limit is $2,888.", [3.0]),
        ("EXAMPLE 18 YEAR OLD STUDENT: The person is exempt.", [18.0]),
        ("SNAP Income Table 1 1,632 2 2,215 3 2,798", [1.0, 2.0, 3.0]),
        ("Household Size Table 1 2 3 4 5 6 7 8", [1.0, 2.0, 8.0]),
        ("Income Limit Table 1 to 3 persons 2,500", [1.0, 3.0]),
        ("Need Standard Table 1 individual 943 2 couple 1,415", [1.0, 2.0]),
        ("Income Limits Appendix 1 1,580 2 2,137", [1.0, 2.0]),
        ("Income Limits Appendix 1. 1,580 2. 2,137", [1.0]),
        ("Maximum Option 1 562 Option 2 402 Option 3 90", [1.0, 2.0, 3.0]),
        ("Maximum Option 1 - $300 Option 2 - $450", [1.0, 2.0]),
        ("Deny with reason code 45 and 30 more days are given.", [30.0]),
        ("Use reason code 045, 30 additional days, and a notice.", [30.0]),
        ("Enter reason code 052 and 1200 as the amount.", [1200.0]),
        ("Enter reason codes 052 and 1200 as the amount.", [1200.0]),
        ("Reason code 45, 100 meals, and 20 trips.", [100.0, 20.0]),
        ("Enter action code 30 or 60 additional days pass.", [30.0, 60.0]),
        ("When eligibility is in question 45 additional days run.", [45.0]),
        ("If the age is in question 18 is the age that applies.", [18.0]),
        ("When it is in  question 2 pay stubs are needed.", [2.0]),
        ("The question 2 stubs answer is income.", [2.0]),
        ("Portland, Oregon 45000\nSalem, Oregon 42000", [45000.0, 42000.0]),
        ("Envelopes Box 50 Folders Box 25", [50.0, 25.0]),
        ("Books per\nBox 25", [25.0]),
        ("Books in each Box 25", [25.0]),
        ("Infant formula: Box 12 cans", [12.0]),
        ("The household chooses Option 3 meals.", [3.0]),
        ("The Field 5 acres in size is exempt.", [5.0]),
        ("The Fields 3 or 4 acres in size.", [3.0, 4.0]),
        ("Utility Table 2 bedroom 145 3 bedroom 178", [2.0, 3.0]),
        ("Appendix 2 individuals qualify.", [2.0]),
        ("Appendix A 2, 3 and 4 person households differ.", [2.0, 3.0, 4.0]),
        ("Appendix A 2 person households differ.", [2.0]),
        ("The IL 100-2000 is the limit.", [2000.0]),
        ("Operations Memorandum 070104, 123456 households", [123456.0]),
        ("Notice 100 option 4 visits", [4.0]),
        ("Median income\nSt. Louis, Missouri 45000\nDover, Ohio 42000", [45000.0]),
        ("Room and board rates:\nPortland, Oregon 45000\nSalem", [45000.0]),
        ("The office is at 12 Elm Street. In Salem, Oregon 42000.", [42000.0]),
        ("Payment Table 1 – one person 943 2 – two persons 1,415", [1.0]),
        ("The limits are in Table 1 – one person 943", [1.0]),
        ("Payment Table 1 - Single 943 2 - Couple 1,415", [1.0]),
        ("Household Income Table 1 (single) 1,305 2 (couple) 1,763", [1.0]),
        ("Need Standard Table 1. One person 214 2. Two persons 338", [1.0]),
        ("Income Limits Table 1 in household 1,580 2 in household", [1.0]),
        ("Income Limits Appendix 1 in household 1,580", [1.0]),
        ("Income Limits Table 1 to three persons 1,580", [1.0]),
        ("Income Limits Table 1 or two persons 1,580", [1.0]),
        ("Age Table 18 to under 21 214 21 to under 60 338", [18.0]),
        ("Option 1 (up to $300) Option 2 (up to $450)", [1.0, 2.0]),
        ("Option 1 is $300 and Option 2 is $450.", [1.0, 2.0]),
        ("Use action code 30 or 60 from the date of the notice.", [60.0]),
        ("The amount called into question 45 if it is not proven.", [45.0]),
        ("A visa gift card counts. Codes C-1 for one adult, C-2.", [1.0, 2.0]),
        ("Rate is 1 . 5 T I M E S T H E W A G E", [1.0, 5.0]),
        ("Table 3 (three) persons", [3.0]),
        ("Income Limits (Monthly) Table 1 in household 1,580", [1.0]),
        ("Multiply by 4 . 3 C O N V E R S I O N", [4.0, 3.0]),
        ("1.5 P E R C E N T of income", [1.5]),
        # A title that a number, a sign or a currency before it binds.
        ("ages 6 to 17 CFR § 273.7(b)", [6.0, 17.0]),
        ("ages 6 to 17 U.S.C. § 2015", [6.0, 17.0]),
        ("5 to 7 CFR § 273.9", [5.0, 7.0]),
        ("Members 5 and 7 CFR § 273.9", [5.0, 7.0]),
        ("5%, 7 CFR § 273.9", [7.0]),
        ("USD 24 CFR § 5.609", [24.0]),
        # The first title is bound; a citation behind it does not free it.
        ("5 to 7 CFR § 273.9 and 7 CFR § 273.10", [5.0, 7.0]),
        # A sentence whose words are spelled out is no heading.
        ("Rate. 2 . 5 R A T E S apply.", [2.0, 5.0]),
        ("Rate.\n2 . 5 R A T E S apply.", [2.0, 5.0]),
        ("Read it.\n8 . 1 3 A B A W D S apply to all.", [8.0]),
        ("Read it.\n2 . 5 R A T E A month is due.", [2.0, 5.0]),
        # A unit in a bracket or behind a dash.
        ("Option 12 (month) or Option 24 (month).", [12.0, 24.0]),
        ("The household may choose Option 36 \u2013 month certification.", [36.0]),
        ("Reason code 30 (days).", [30.0]),
        ("Enter action code 100 or 130 of the poverty level.", [100.0, 130.0]),
        # The title of a pay grid before the label, in any print.
        ("Income Limits: Table 1 in household 1,580", [1.0]),
        ("Income Limits\u00a0Table 1 in household 1,580", [1.0]),
        ("Gross income Table 1 in household 1,580", [1.0]),
        ("Standard Deduction by size: Table 4 \u2013 persons $223", [4.0]),
        # A section number of the chapter with a count behind it, or alone.
        ("See 540.34\u00a03 persons.", [540.34]),
        ("See 540.34 three persons.", [540.34]),
        ("See 540.34 x 2.", [540.34]),
        ("See 540.34 £45", [540.34]),
        ("Limits, in dollars:\n540.312 For One Person", [540.312]),
        ("The worker asks.\n\n540.312 Reporting Lottery Winnings", [540.312]),
    ],
)
def test_a_value_beside_a_reference_word_keeps_its_demand(source, values):
    assert [value for value in values if value not in _both_gates(source)] == []


# Each rule with the shared guard: one bare reference, then a unit behind it.
GUARDED = {
    forms.RULE_FEDERAL_CITATION: ("7 CFR 273.9", PLAIN),
    forms.RULE_SECTION_SIGN_LIST: ("§§ 273.4 and 273.5", PLAIN),
    forms.RULE_STATE_RULE_NUMBER: ("OAR 461-160-0015", OREGON),
    forms.RULE_OWN_CHAPTER_SECTION: ("See 540.34", UNIT),
    forms.RULE_OWN_MANUAL_SECTION: ("MS F-110", ARKANSAS),
    forms.RULE_CHAPTER_NUMBER: ("Chapter 3000", PLAIN),
    forms.RULE_REASON_CODE: ("reason code 063", UNIT),
    forms.RULE_NOTICE_OPTION: ("notice 083 option 4", UNIT),
    forms.RULE_QUESTION_NUMBER: ("question 12", UNIT),
    forms.RULE_FORM_POSITION: ("PO Box 45", UNIT),
    forms.RULE_APPENDIX_NUMBER: ("Appendix A-9", UNIT),
    forms.RULE_OPERATIONS_MEMO: ("Operations Memorandum 070104", UNIT),
    forms.RULE_NUMBERED_GUIDE: ("ERDC Provider Guide (7492)", UNIT),
    forms.RULE_NAMED_FORM: ("State Form 3758", UNIT),
    forms.RULE_NONIMMIGRANT_CLASS: ("A nonimmigrant K-3", UNIT),
    forms.RULE_TELEPHONE: ("(202) 606-5000", UNIT),
}


@pytest.mark.parametrize("behind", [" percent of income", " months", " acres", "%"])
@pytest.mark.parametrize("rule", sorted(GUARDED))
def test_a_unit_behind_the_reference_stops_the_rule(rule, behind):
    source, citation = GUARDED[rule]
    assert rule in _rules(source + ".", citation)
    assert rule not in _rules(source + behind, citation)


def test_only_rules_with_a_closed_end_have_no_guard_case():
    assert set(forms.REFERENCE_NUMBER_RULES) - set(GUARDED) == {
        forms.RULE_EXAMPLE_LABEL,
        forms.RULE_ORDINAL_REQUIREMENT,
        forms.RULE_SPACED_HEADING,
        forms.RULE_OWN_PAGE_NUMBER,
    }


@pytest.mark.parametrize(
    ("source", "citation", "kept"),
    [
        ("Income range 150-200 WAC", WASHINGTON, [150.0, 200.0]),
        ("The home is on MS A-120 acres.", ARKANSAS, [120.0]),
        ("Refer to 130.50 as the limit.", PERCENT, [130.5]),
        ("Send the checklist (IL444-0267) to the client.", PLAIN, [267.0]),
        ("(Imp: HRS §§346-14, 346-29)", FLORIDA, [29.0]),
        ("Send the notice (DCO- 263) to the client.", MICHIGAN, [263.0]),
        ("See SNAP 9440-9446 for the terms.", ARKANSAS, [9446.0]),
        (
            f"{RUNNING}\n\nAsk first. 9441 Proof SNAP Manual 04/01/2022 Ask.",
            MICHIGAN,
            [9441.0],
        ),
    ],
)
def test_a_form_of_one_state_or_manual_stays_there(source, citation, kept):
    found = _both_gates(source, citation)
    assert [value for value in kept if value not in found] == []


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # A value behind the program's name.
        ("The household gets SNAP 150-200 for the month.", 200.0),
        ("The change in SNAP 150-200 for the month counts.", 200.0),
        ("The household gets SNAP 1500-1600 for the month.", 1600.0),
        ("The terms explained in SNAP-ED 1500-1600 for the month.", 1600.0),
        ("They oversee SNAP 1500-1600 for the month.", 1600.0),
        ("See SNAP 9440-9446 or more for the terms.", 9446.0),
        ("See SNAP 1500-1600 dollars.", 1600.0),
        ("See SNAP 9446-9440 for the terms.", 9440.0),
        ("See SNAP 9440-9446% for the terms.", 94.46),
        ("See SNAP 9440-9446/12 for the terms.", 9446.0),
        ("The household gets SNAP 1500-1600 per month.", 1600.0),
        ("The household gets SNAP 1500-1600 or more.", 1600.0),
        ("The household gets SNAP 1500-1600 dollars.", 1600.0),
        ("The household gets SNAP 1500-1600 Monthly.", 1600.0),
        ("The household gets SNAP 30-60 for a while.", 60.0),
        # The running line: a number of another section, a sentence, an amount.
        (f"{RUNNING} 7400 Processing Standards\n\nAsk.", 7400.0),
        (f"{RUNNING} 9400 dollars are counted\n\nAsk.", 9400.0),
        (f"{RUNNING} 9400 People apply. 9500 People ask\n\nAsk.", 9400.0),
        # A heading that the manual does not close with its date.
        (f"{RUNNING}\n\nAsk first. 9441 Proof Ask for it.", 9441.0),
        (
            f"{RUNNING}\n\nAsk. 9441 Dollars are due. Proof SNAP Manual 04/01/2022",
            9441.0,
        ),
        (f"{RUNNING}\n\nAsk first. 7441 Proof SNAP Manual 04/01/2022 Ask.", 7441.0),
        (f"{RUNNING}\n\nAsk. $9441 Proof SNAP Manual 04/01/2022 Ask.", 9441.0),
        (f"{RUNNING}\n\nIt is $ 9441 Net Pay SNAP Manual 04/01/2022", 9441.0),
        (f"{RUNNING}\n\nIt is $\n9441 Net Pay SNAP Manual 04/01/2022", 9441.0),
        (f"{RUNNING} 9400 Processing Standards $ 9600 Net Pay\n\nAsk.", 9600.0),
        (f"{RUNNING}\n\nAsk. 9441 People 9442 Proof SNAP Manual 04/01/2022", 9441.0),
        # The date behind a heading goes on.
        (f"{RUNNING}\n\nAsk. 9441 People ask SNAP Manual 04/01/20225", 9441.0),
        # The heading is longer than a heading.
        (
            f"{RUNNING}\n\nAsk. 9441 People {'ask and ' * 27} SNAP Manual 04/01/2022",
            9441.0,
        ),
        (f"{RUNNING}\n\n9441 People {'ask and ' * 22} go\n\nAsk.", 9441.0),
        # A paragraph that is a wrapped or a second sentence.
        (f"{RUNNING}\n\n9441 People ask\nfor proof.\n\nAsk.", 9441.0),
        (f"{RUNNING}\n\n9441 Dollars are due. Ask for proof\n\nAsk.", 9441.0),
        # A form code with a space, no bracket, and not whole at another place.
        ("The payment from SSA- 943 for the month is income.", 943.0),
        ("The payment (from SSA-94) and SSA- 943 are income.", 943.0),
        ("The DCO-2630 and the DCO- 263 are sent.", 263.0),
        ("The payment of SSA- 943 is SSA-943% of it.", 943.0),
        ("The payment of SSA- 943 and the XSSA-943.", 943.0),
        ("The payments (SSA- 943, SSI- 300) are income.", 943.0),
        ("The box (XDCO- 263) and the DCO-263.", 263.0),
        ("The form (DCO- 263–500) is sent.", 263.0),
        ("Send the notice (DCO- 263%) to the client.", 2.63),
        # A paragraph behind the running line that is a sentence.
        (f"{RUNNING}\n\n9441 People ask for proof.\n\nAsk.", 9441.0),
        (f"{RUNNING}\n\nAsk first.\n\n9441 Monthly Income\n\nAsk.", 9441.0),
        # No running line, or two of them: the section is not known.
        ("Ask first. 9441 Proof SNAP Manual 04/01/2022 Ask.", 9441.0),
        (f"{RUNNING}\n\n{RUNNING} 9400 Processing Standards\n\nAsk.", 9400.0),
        (
            f"{RUNNING}\n\n{RUNNING}\n\nAsk. 9441 Proof SNAP Manual 04/01/2022",
            9441.0,
        ),
    ],
)
def test_a_number_of_a_snap_page_without_the_form_keeps_its_demand(source, kept):
    assert kept in _both_gates(source, SNAP_PAGE)


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Under HRS §346-29, 100-200 households a month ask.", 200.0),
        ("Under HRS §346-29, 346-400 households ask.", 400.0),
        ("Under HRS §§346-14, 346-29, 5 households ask.", 5.0),
        ("Under HRS §§346-14, 346-29, 100-200 households ask.", 200.0),
        ("Under HRS §§346-14; 120-150 recipients ask.", 150.0),
        ("Under HHRS §§346-14, 346-29.", 29.0),
        ("Under HRS §§346-14, 346-1234 ask.", 1234.0),
        ("Under HRS §§346-14 and -1234 ask.", -1234.0),
        ("Under HRS §§346-14, 346-29 percent of it.", 0.29),
    ],
)
def test_a_number_beside_a_hawaii_citation_keeps_its_demand(source, kept):
    assert kept in _both_gates(source, HAWAII)


@pytest.mark.parametrize(
    "text",
    [
        "See SNAP 9440-9446.500 for the terms.",
        "See SNAP 9440-9446,500 for the terms.",
        "The box (DCO- 263kg) is sent.",
        "DSNAP CERTIFICATION MANUAL – SECTION 9000\n\nAsk.",
    ],
)
def test_a_number_that_goes_on_is_no_section_or_form_code(text):
    assert not list(forms.reference_number_spans(text, corpus_citation_path=SNAP_PAGE))


@pytest.mark.parametrize(
    "text",
    [
        f"{RUNNING} " + "9400 Proof-of-need " * 3000,
        f"{RUNNING}\n\n" + "9441 The non-citizen's self-employed member " * 3000,
        f"{RUNNING}\n\n9441 " + "A " * 30000,
        f"{RUNNING}" + "\n" * 20000 + "9441 A",
        f"{RUNNING} 9400 A" + " " * 100000 + "b",
        " ".join(f"DCO- {number}" for number in range(1, 9999)),
        f"{RUNNING}\n\n" + "SNAP 9440-9446 " * 5000,
    ],
)
def test_a_long_snap_page_is_read_in_a_short_time(text):
    start = time.process_time()
    list(forms.reference_number_spans(text, corpus_citation_path=SNAP_PAGE))
    assert time.process_time() - start < 5


def test_a_zip_after_a_state_name_needs_its_street_or_box():
    zip_rule = "address/state-zip"

    def rules(source: str) -> set[str]:
        return {
            item.rule
            for item in labels.structural_label_discharges(
                source, corpus_citation_path=UNIT
            )
        }

    assert zip_rule in rules("P.O. Box 309, Ridge, Wisconsin 53701.")
    assert zip_rule in rules("Room 334, Ridge, Wisconsin 53701.")
    assert zip_rule in rules("P.O. Box 309\nRidge, Wisconsin 53701.")
    assert zip_rule in rules("12 Elm Street, Ridge, Wisconsin 53701.")
    assert zip_rule in rules("Ridge, Wisconsin 53701-0309.")
    assert zip_rule not in rules("Ridge, Wisconsin 53701.")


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


@pytest.mark.parametrize(
    "source",
    [
        "A G E  L I M I T\n18 or older adults work.",
        "A G E L I M I T\n\n18 or older adults work.",
        "S N A P M A N U A L\n18 adjustment of the claim.",
    ],
)
def test_only_the_name_of_a_manual_above_a_blank_line_opens_a_page(source):
    page = "us-zz/manual/agency/handbook/page-18"
    assert _demanded(source, page) == [18.0]
    header = "S N A P M A N U A L\n\n18 to low income individuals"
    assert _demanded(header, page) == []


@pytest.mark.parametrize(
    ("source", "values"),
    [
        ("4 . 3 3 F O R W E E K L Y P A Y", [3.0, 3.0, 4.0]),
        ("Multiply\n4 . 3 F A C T O R", [3.0, 4.0]),
        ("1 . 5 A C R E S O F L A N D", [1.0, 5.0]),
    ],
)
def test_a_spaced_quantity_is_no_heading(source, values):
    assert sorted(_demanded(source, SOUTH_CAROLINA)) == values


def test_only_the_manual_that_is_printed_so_has_spaced_headings():
    source = "It applies.\n8 . 1 2 D E F I N I T I O N\nA person applies."
    assert _demanded(source, SOUTH_CAROLINA) == []
    assert sorted(_demanded(source, UNIT)) == [1.0, 2.0, 8.0]


@pytest.mark.parametrize(
    ("source", "citation", "value"),
    [
        ("Allow 150 - 200 - 3000 in turn.", "OREGON", 3000.0),
        (
            "Medical Services Policy Manual, Section B\nPart B- 185 a month",
            "ARKANSAS",
            185.0,
        ),
        ("The limit is IL 139-213 FPL.", "ILLINOIS", 213.0),
        ("Operations Memoranda 070104, 100000 and 200000", "UNIT", 200000.0),
    ],
)
def test_a_quantity_in_the_shape_of_a_code_keeps_its_demand(source, citation, value):
    assert value in _demanded(source, globals()[citation])


def test_citations_in_a_row_are_each_read():
    source = "7 U.S.C. 2014, 7 U.S.C. 2015 and 42 CFR 435.4 apply."
    assert _demanded(source, PLAIN) == []


def test_the_title_before_a_section_sign_belongs_to_its_own_rule():
    source = "See 7 CFR § 273.9 for the limit."
    ((rule, span, _whole),) = forms.reference_number_spans(
        source, corpus_citation_path=PLAIN
    )
    assert rule == forms.RULE_FEDERAL_CITATION
    assert source[slice(*span)].strip() == "CFR § 273.9"


def test_an_ordinal_run_with_a_gap_is_no_run():
    source = (
        "First Requirement: Ask. Third Requirement: Wait. Fourth Requirement: Reply."
    )
    assert _demanded(source) != []
    assert forms.RULE_ORDINAL_REQUIREMENT not in _rules(source)


def test_a_class_needs_a_unit_about_nonimmigrants():
    assert _rules("K-3 spouse of a citizen.") == set()
