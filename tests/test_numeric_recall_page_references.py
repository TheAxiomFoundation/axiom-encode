"""Page headers and section references leave numeric recall.

All source text is synthetic. Each form carries its own proof: the citation path,
the other pages of the document, or a second number in the same header. Every
look-alike that states a value keeps its demand.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import numeric_recall_page_references as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import running_header_witness as witness
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.test_numeric_recall_structural_labels import _typed, _view

DOCUMENT = "us-zz/manual/agency/handbook"
PAGE = f"{DOCUMENT}/page-40"
CHAPTER = "us-zz/manual/agency/handbook/800-ongoing-cases/page-3"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _demanded(source: str, citation: str = PAGE, pages=None) -> list[float]:
    """The demand of the legacy profile; both gates agree in each profile."""

    with witness.document_pages_scope(lambda _citation: pages):
        for profile in ("legacy", "en-US"):
            # The typed inventory rounds a value to three decimals.
            assert {round(value, 3) for value in _typed(source, citation, profile)} == {
                round(value, 3) for value in _view(source, citation, profile)
            }
        return sorted(
            float(item.value)
            for item in sc.complete_source_numeric_recall_occurrences(
                source,
                corpus_citation_path=citation,
                extract_numeric_occurrences=INVENTORY,
            )
        )


def _rules(source: str, citation: str = PAGE, pages=None) -> set[str]:
    with witness.document_pages_scope(lambda _citation: pages):
        return {
            item.rule
            for item in labels.structural_label_discharges(
                source, corpus_citation_path=citation
            )
        } & set(forms.PAGE_REFERENCE_RULES)


def test_every_rule_is_registered():
    assert set(forms.PAGE_REFERENCE_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


# -- the page counter -------------------------------------------------------------


def _counter_pages(offset: int = -6, opening: str = "Page | {}") -> dict[int, str]:
    return {
        page: f"{opening.format(page + offset)} The worker reads the case file."
        for page in range(30, 51)
    }


COUNTER = "Page | 34 The household must give proof of its rent."


def test_the_page_counter_that_the_document_proves_is_no_value():
    assert _demanded(COUNTER, pages=_counter_pages()) == []
    assert _rules(COUNTER, pages=_counter_pages()) == {forms.RULE_RUN_IN_PAGE_COUNTER}


def test_the_same_value_elsewhere_on_the_page_keeps_its_demand():
    source = COUNTER + " The limit is $34."
    assert _demanded(source, pages=_counter_pages()) == [34.0]


@pytest.mark.parametrize(
    "pages",
    [
        None,
        {},
        # The counter of the other pages has another distance to the ordinal.
        _counter_pages(offset=-5),
        # Only three pages carry it.
        {page: body for page, body in _counter_pages().items() if page in (39, 41, 42)},
        # The other pages open in another form.
        _counter_pages(opening="Table | {}"),
        # The number does not advance with the page.
        dict.fromkeys(range(30, 51), COUNTER),
    ],
)
def test_a_counter_without_proof_keeps_its_demand(pages):
    assert _demanded(COUNTER, pages=pages) == [34.0]


def test_the_units_own_page_does_not_prove_itself():
    pages = {
        page: body
        for page, body in _counter_pages().items()
        if page in (38, 39, 40, 41)
    }
    assert _demanded(COUNTER, pages=pages) == [34.0]
    pages[42] = "Page | 36 The worker reads the case file."
    assert _demanded(COUNTER, pages=pages) == []


@pytest.mark.parametrize(
    "source",
    [
        "Page | 34% of the income counts.",
        "Page | 34 percent of the income counts.",
        "Page | 34.5 hours is the limit.",
        "Household | 34 The limit applies.",
        "The rule applies. Page | 34 The limit applies.",
    ],
)
def test_a_value_in_the_place_of_the_counter_keeps_its_demand(source):
    assert _demanded(source, pages=_counter_pages())


# -- the chapter and the section ----------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "State Policy Manual CHAPTER: 3200 SECTION: 3200.00.00 ASSISTANCE GROUPS",
        "State Policy Manual CHAPTER: 2400 SECTION: 2400 NON-FINANCIAL RULES",
        "State Policy Manual CHAPTER: 4600 BENEFIT SECTION: 4600.00.00 BENEFIT RECOVERY",
        "State Policy Manual CHAPTER: 2400 SECTION: 2414.10 WORK RULES",
    ],
)
def test_the_chapter_and_the_section_of_a_header_are_no_values(source):
    assert _demanded(source) == []
    assert _rules(source) == {forms.RULE_CHAPTER_AND_SECTION}


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Policy Manual CHAPTER: 2400 The limit applies.", 2400.0),
        ("Policy Manual CHAPTER: 2400 SECTION: 3100 LIMITS", 3100.0),
        ("Policy Manual LIMIT: 2400 SECTION: 2400 LIMITS", 2400.0),
        ("Policy Manual CHAPTER: 2400 SECTION: 2400 $ 15 A MONTH", 2400.0),
        ("Read this.\nPolicy CHAPTER: 2400 SECTION: 2400 LIMITS", 2400.0),
    ],
)
def test_a_header_without_both_labels_of_one_chapter_keeps_its_demand(source, kept):
    assert kept in _demanded(source)


# -- passages of the own chapter ------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "The case is closed. 0840.0101 Face-To-Face Interview (MSSI) A person may ask.",
        "0850.0600 EX PARTE DETERMINATIONS (CIC, RAP) The worker reviews the case.",
        "This follows the exception in passages 0810.0308 - 0810.0310.01.",
        "Refer to 0810.0508.",
        "Refer to passage 0810.0508 and 0810.0509 for the steps.",
    ],
)
def test_a_passage_of_the_own_chapter_is_no_value(source):
    assert _demanded(source, CHAPTER) == []
    assert forms.RULE_OWN_CHAPTER_PASSAGE in _rules(source, CHAPTER)


@pytest.mark.parametrize(
    ("source", "citation"),
    [
        # Another chapter, and a path that names no chapter.
        ("The case is closed. 1640.0101 Interview (MSSI) A person may ask.", CHAPTER),
        ("The case is closed. 0840.0101 Interview (MSSI) A person may ask.", PAGE),
        # No program tag, and an amount or a sentence end before the tag.
        ("The factor is 0840.0101 Round down to the dollar.", CHAPTER),
        ("The factor is 0840.0101 Round down. The rule (MSSI) applies.", CHAPTER),
        ("The factor is 0840.0101 Add $5 (MSSI) then.", CHAPTER),
        ("The factor is 0840.0101 Income Limits (GROSS) then.", CHAPTER),
        # Bound to an amount or an operator.
        ("The amount is $0840.0101 Interview (MSSI) A person may ask.", CHAPTER),
        ("Multiply by x 0840.0101 Interview (MSSI) A person may ask.", CHAPTER),
        (
            "The amount is 840.0101 Income Limits (MSSI) then.",
            CHAPTER,
        ),
        (
            "Refer to 0130.1234.",
            "us-zz/manual/agency/100-percent-limits/page-3",
        ),
    ],
)
def test_a_number_that_is_no_passage_keeps_its_demand(source, citation):
    assert _demanded(source, citation)


# -- letter-spaced headings behind the header -------------------------------------------

SPACED = "S T A T E M A N U A L\n\n40 "


@pytest.mark.parametrize(
    "source",
    [
        SPACED + "1 2 . 6 D E P E N D E N T C A R E Costs count.",
        SPACED + "8 . 1 6 C O U N T A B L E M O N T H S A month counts.",
        SPACED
        + "Chapter 9 Work and Training (E &T) 9 . 1 T H E P R O G R A M The rule.",
        SPACED
        + "Chapter 14 Special Homes 1 4 . 1 T R E A T M E N T O F I N C O M E It counts.",
    ],
)
def test_a_spaced_heading_behind_the_own_header_is_no_value(source):
    assert _demanded(source) == []
    assert forms.RULE_SPACED_BEHIND_HEADER in _rules(source)


@pytest.mark.parametrize(
    ("source", "citation"),
    [
        # The page number is not the page of the unit.
        (
            SPACED + "1 2 . 6 D E P E N D E N T C A R E Costs count.",
            f"{DOCUMENT}/page-41",
        ),
        # The chapter is not the chapter of the heading.
        (SPACED + "Chapter 9 Work Rules 1 . 5 T H E P R O G R A M The rule.", PAGE),
        # No letter-spaced title behind the number.
        (SPACED + "1 2 . 6 Dependent care costs count.", PAGE),
        (SPACED + "1 2 . 6 % O F I N C O M E Costs count.", PAGE),
    ],
)
def test_a_spaced_number_without_the_proof_keeps_its_demand(source, citation):
    assert _demanded(source, citation)


@pytest.mark.parametrize("behind", ["(B) A person", "• The worker", "(12) A person"])
def test_the_own_page_number_stands_before_a_list_mark(behind):
    assert 40.0 not in _demanded(SPACED + behind + " gives proof.")
    assert 40.0 in _demanded(SPACED + behind + " gives proof.", f"{DOCUMENT}/page-41")


@pytest.mark.parametrize(
    "behind", ["6 $ 5934 7 $ 6690", "(12.5) hours", "$ 15 a month"]
)
def test_the_own_page_number_before_a_number_keeps_its_demand(behind):
    assert 40.0 in _demanded(SPACED + behind)


# -- titled sections ---------------------------------------------------------------------

HEADINGS = {
    52: "S T A T E M A N U A L\n\n52 Text. 1 1 . 5 U N E A R N E D I N C O M E Pensions count.",
    53: "S T A T E M A N U A L\n\n53 Text. 2 . 2 S P E C I A L H O M E S A person counts.",
}


@pytest.mark.parametrize(
    "source",
    [
        "The benefit counts. See 11.5 Unearned Income (AA) for the steps.",
        "Persons described in 2.2 Special Homes: a student.",
    ],
)
def test_a_titled_section_whose_heading_another_page_prints_is_no_value(source):
    assert _demanded(source, pages=HEADINGS) == []
    assert _rules(source, pages=HEADINGS) == {forms.RULE_TITLED_SECTION}


@pytest.mark.parametrize(
    ("source", "pages"),
    [
        ("The benefit counts. See 11.5 Unearned Income for the steps.", None),
        # Another title, another number, a short title.
        ("The benefit counts. See 11.5 Countable Hours Weekly.", HEADINGS),
        ("The benefit counts. See 11.6 Unearned Income for the steps.", HEADINGS),
        ("Persons described in 2.2 Special.", HEADINGS),
        # Bound to an amount or a percent sign.
        ("The limit is $11.5 Unearned Income of a month.", HEADINGS),
        ("The limit is 11.5% Unearned Income of a month.", HEADINGS),
        # The heading stands only on the page of the unit.
        ("See 11.5 Unearned Income for the steps.", {40: HEADINGS[52]}),
    ],
)
def test_a_titled_number_without_the_heading_keeps_its_demand(source, pages):
    assert _demanded(source, pages=pages)


# -- named acts --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "Admitted under Section 101(a) 15 and 101 (a) 20 of the INA, with such status.",
        "Admitted under Section 207(c) of the Immigration and Nationality Act.",
        "Eligibility still exists in 1619 status.",
        "A recipient's 1619 -SSI status is verified.",
    ],
)
def test_a_section_of_a_named_act_is_no_value(source):
    assert _demanded(source) == []


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        ("Section 101(a) 15 of the household income counts.", 15.0),
        ("Work 101 (a) 20 of the INA hours.", 20.0),
        ("The limit is $1619 status pending.", 1619.0),
        ("The limit is 1619 a month.", 1619.0),
        ("There are 1620 status codes.", 1620.0),
    ],
)
def test_a_number_outside_the_citation_keeps_its_demand(source, kept):
    assert kept in _demanded(source)
