"""Lists of two, lists with a long item, and repeats of a labelled form code (#2785).

The quoted openings are those of the issue; the rest of each text is made up.
Every text is read by both gates of the number check.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness import numeric_recall_structural_labels as labels
from tests.test_numeric_recall_closed_forms import _demanded, _module, _parameter

UNIT = "us-al/manual/dhr/snap/block-4"
PAIR = "list-ordinal/headed-pair"
WHOLE = labels.RULE_WHOLE_LIST_ORDINAL
REPEAT = "form-code/labelled-repeat"
LONG_WINDOW = 12_000
ISSUANCE = "Special Issuance The county may issue benefits by hand."
ELIGIBILITY = "Eligibility Determination The worker acts within 7 days."
#: Longer than the window between two labels of a normal run.
LONG = "The county keeps a record of the action in the case file. " * 25


def _released(source: str, *rules: str) -> list[str]:
    return [
        source[slice(*item.span)]
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=UNIT
        )
        if item.rule in (rules or (PAIR, WHOLE, labels.RULE_INLINE_LIST_ORDINAL))
    ]


# -- lists of two ----------------------------------------------------------------


@pytest.mark.parametrize(
    "opening",
    [
        "Special Certification Provisions",
        "The office keeps the file. Special Certification Provisions",
        "The rules below apply to every case.",
    ],
)
def test_two_items_with_titles_are_a_list(opening):
    source = f"{opening} 1. {ISSUANCE} 2. {ELIGIBILITY}"
    assert _released(source, PAIR) == ["1", "2"]
    # The labels go, the amount inside an item stays.
    assert _demanded(source, UNIT) == {7}
    seven = _module({**_parameter("7"), "name": "days"})
    assert _demanded(source, UNIT, seven) == set()


@pytest.mark.parametrize(
    "source",
    [
        # The issue's own look-alike: a quantity ends the sentence.
        f"The household size is 1. {ISSUANCE} 2. {ELIGIBILITY}",
        # A size or age schedule and penalty steps.
        f"Household Size 1. {ISSUANCE} 2. {ELIGIBILITY}",
        f"Age of Child 1. {ISSUANCE} 2. {ELIGIBILITY}",
        f"Penalty Levels 1. {ISSUANCE} 2. {ELIGIBILITY}",
        f"The standard depends on the household size. 1. {ISSUANCE} 2. {ELIGIBILITY}",
        "Benefit Rules 1. First Offense The unit waits. 2. Second Offense It waits.",
        "Benefit Rules 1. Single Adult The unit files. 2. Married Couple It files.",
        "Benefit Rules 1. Full Allotment The unit gets $20. 2. Half Allotment The "
        "unit gets $10.",
        # No body of rules: the heading or the sentence can name what is counted.
        f"Vehicles Owned 1. {ISSUANCE} 2. {ELIGIBILITY}",
        f"Dependents Claimed 1. {ISSUANCE} 2. {ELIGIBILITY}",
        f"Count the parents in the home. 1. {ISSUANCE} 2. {ELIGIBILITY}",
        f"The rules below depend on how many work. 1. {ISSUANCE} 2. {ELIGIBILITY}",
        # The quantity stands early in the sentence.
        "The rules below apply by the number of children in the home. "
        f"1. {ISSUANCE} 2. {ELIGIBILITY}",
        "These rules vary with the number of people who work outside the home. "
        f"1. {ISSUANCE} 2. {ELIGIBILITY}",
        "The following information is needed by the size of the family in the case. "
        f"1. {ISSUANCE} 2. {ELIGIBILITY}",
        # Plain sentences, one title, and an article are no titles.
        "Reporting Requirements 1. All applicants report. 2. The office records it.",
        f"Special Certification Provisions 1. {ISSUANCE} 2. The office records it.",
        "Special Certification Provisions 1. The Secretary acts. 2. The Governor acts.",
        # Label 2 follows a word, a number is missing, and another number is near.
        f"Special Certification Provisions 1. {ISSUANCE} Households of 2. {ELIGIBILITY}",
        f"Special Certification Provisions 1. {ISSUANCE} 3. {ELIGIBILITY}",
        f"Special Certification Provisions 1. {ISSUANCE} 2. {ELIGIBILITY} The child "
        "is under the age of 6. The unit closes it.",
    ],
)
def test_two_numbers_that_can_be_quantities_stay(source):
    assert _released(source, PAIR) == []
    assert 1 in _demanded(source, UNIT)


# -- long flattened lists ----------------------------------------------------------


@pytest.mark.parametrize(
    ("opening", "first", "second"),
    [
        ("Reporting Requirements", LONG, ""),
        ("The office checks the following:", "", LONG),
        ("The rules below apply to every case.", LONG, LONG),
    ],
)
def test_a_long_item_does_not_break_a_list(opening, first, second):
    source = (
        f"{opening} 1. Applicants sign the form. {first}2. The office records it. "
        f"{second}3. Units report."
    )
    assert len(LONG) > labels.INLINE_RUN_WINDOW
    assert set(_released(source)) == {"1", "2", "3"}
    assert _demanded(source, UNIT) == set()


@pytest.mark.parametrize(
    "tail",
    [
        # The number ends a sentence.
        f"2. The office records it. {LONG}It serves children up to age 3. Units report.",
        # A number between two labels, after the list, and a missing label.
        f"2. The office records it. The limit is 19. {LONG}3. Units report.",
        f"2. The office records it. {LONG}3. Units report. The limit is 19. It acts.",
        f"2. The office records it. {LONG}4. Units report.",
    ],
)
def test_a_long_run_with_another_number_stays(tail):
    source = f"Reporting Requirements 1. Applicants sign the form. {tail}"
    assert _released(source, WHOLE) == []
    assert {1, 2} <= _demanded(source, UNIT)


@pytest.mark.parametrize(
    "opening",
    [
        "Rules.",
        "The office keeps the file.",
        # It announces rules, and the numbers can be the sizes.
        "The rules below follow the household size.",
        "The rules below apply by the number of children in the home.",
        "The rules below depend on how many work.",
    ],
)
def test_a_long_run_after_another_sentence_stays(opening):
    source = f"{opening} 1. Ask. 2. Verify. 3. Record. {LONG}4. Then pay it."
    assert _released(source, WHOLE) == []
    assert 4 in _demanded(source, UNIT)


def test_a_long_run_after_a_quantity_stays():
    source = (
        f"The household size is 1. Applicants sign the form. {LONG}2. The office "
        "records it. 3. Units report."
    )
    assert _released(source, WHOLE) == []
    assert 1 in _demanded(source, UNIT)


# -- repeats of a labelled form code -------------------------------------------------


def test_the_repeats_of_a_labelled_form_code_go():
    source = (
        "Send the Document Verification Request, Form G-845, to the agency. A "
        "separate G-845 and the G-845 supplement go with it."
    )
    assert _released(source, REPEAT) == ["845"] * 3
    assert _demanded(source, UNIT) == set()


@pytest.mark.parametrize(
    "rest",
    [
        # The number alone, another prefix, a longer code, a code with a unit.
        "A separate copy costs 845 dollars.",
        "The unit gets $845.",
        "The H-845 is a schedule.",
        "The G-845-3 is a schedule.",
        "It costs $G-845.",
    ],
)
def test_another_use_of_the_number_stays(rest):
    assert 845 in _demanded(f"Use Form G-845 for this. {rest}", UNIT)


def test_a_code_that_no_label_names_stays():
    assert _demanded("A separate G-845 and the G-845 supplement.", UNIT) == {845}


# -- the false releases of the issue ------------------------------------------------


@pytest.mark.parametrize(
    "between",
    [
        "[if it applies] and",
        "“wages” and",
        "“wages”",
        "(if it applies (see below)) and",
        "wages and",
        "gross wages and",
    ],
)
def test_a_number_that_continues_an_earlier_one_is_no_label(between):
    source = (
        "The worker does this: 1. Read the form. 2. Complete lines 2 "
        f"{between} 3. Enter the amount."
    )
    assert _released(source) == ["1", "2"]
    ages = source.replace("Complete lines", "Serve children of ages")
    assert {2, 3} <= _demanded(ages, UNIT)


@pytest.mark.parametrize(
    "items",
    [
        "1. Up to thirty days. 2. Up to sixty days. 3. Permanent.",
        "1. Eleventh month. 2. Twelfth month. 3. Permanent.",
    ],
)
def test_an_item_that_opens_with_a_quantity_in_words_is_keyed(items):
    source = f"Office Rules {items}"
    assert _released(source) == []
    assert {1, 2, 3} <= _demanded(source, UNIT)


def test_a_sentence_that_opens_with_a_limit_in_words_is_an_item():
    # Louisiana Administrative Code, title 67, section 7519, subsection E.
    source = (
        "E. Bathrooms 1. Individual showers shall be provided for all youth, with a "
        "ratio of not less than one shower for each six youth in the population. "
        "2. At least one washbasin shall be provided for each six youth. 3. Urinals "
        "may be substituted for up to one-half of the toilets in male units. 4. A "
        "minimum of one toilet for each six youth shall be provided in each living "
        "unit. 5. Youth in “dry” rooms (without toilets) shall have immediate access "
        "to toilets (no longer than a five minute delay after a youth request). "
        "6. Bathroom fixtures shall be sturdy, securely fastened to the floor and/or "
        "wall. 7. Showers shall be equipped to prevent slipping. 8. Bathroom "
        "facilities shall be designed so that youth are able to shower and perform "
        "bodily functions without staff or other youth viewing them naked."
    )
    assert _released(source, WHOLE) == list("12345678")
    # The labels go, the numbers inside the items stay (one-half, five, six).
    assert _demanded(source, UNIT) == {0.5, 5, 6}


def test_a_day_after_a_short_month_is_no_label():
    source = "The worker does this: 1. Read it. 2. Return it on Feb. 3. Enter the sum."
    assert _released(source) == ["1", "2"]


def test_a_label_after_another_short_word_stays_one():
    source = "The worker does this: 1. Use the mobile app. 2. Call the office."
    assert _released(source) == ["1", "2"]
    assert _demanded(source, UNIT) == set()


def test_a_blank_line_inside_a_sentence_ends_nothing():
    source = (
        "Office Rules 1. Applicants sign the form. 2. The table is for a unit "
        "of\n\n3. The office acts."
    )
    assert _released(source, WHOLE) == []
    assert {1, 2} <= _demanded(source, UNIT)


@pytest.mark.parametrize(
    "source",
    [
        "Verification Requirements 1. Household size\n\n2. Gross income\n\n3. Shelter "
        "costs. The office files it.",
        "Verification Requirements 1. The worker asks for proof. 2. The worker records "
        "the household size\n\n3. The worker files it.",
    ],
)
def test_a_noun_before_a_blank_line_ends_an_item(source):
    assert _demanded(source, UNIT) == set()


@pytest.mark.parametrize(
    "source",
    [
        "Reporting Requirements 1. Applicants sign the form;\n\n2. Units report "
        "income; and\n\n3. The office files it.",
        "Reporting Requirements 1. Applicants sign the form. 2. Units report "
        "income.\nand 3. The office files it.",
        "Any of these is enough: 1. Pay stubs 2. Tax returns;\nor 3. Award letters. "
        "The office files it.",
        # A long list.
        f"Reporting Requirements 1. Applicants sign the form. {LONG}2. Units report "
        "income; and\n\n3. The office files it.",
        # No separator before the conjunction.
        "Reporting Requirements 1. Applicants sign the form,\n\n2. Units report "
        "income, and\n\n3. The office files it.",
    ],
)
def test_the_conjunction_of_the_list_ends_an_item(source):
    assert _demanded(source, UNIT) == set()


@pytest.mark.parametrize(
    "end", ["a unit and", "lines 2 and", "ages 1, 2, and", "lines 2 wages and"]
)
def test_a_conjunction_that_continues_a_quantity_ends_nothing(end):
    source = (
        "Office Rules 1. Applicants sign the form. 2. The table is for "
        f"{end}\n\n3. The office acts."
    )
    assert _released(source, WHOLE) == []
    assert {1, 2} <= _demanded(source, UNIT)
