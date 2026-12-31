"""A number with its unit of measure is a value, not the target of a reference."""

import pytest

from axiom_encode.harness.source_completeness import (
    complete_source_numeric_recall_occurrences,
)
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
)


def _demanded(text):
    """The numbers that a module of ``text`` must name, a rate in percent."""

    items = complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path="us-xx/manual/agency/program/page-1",
        extract_numeric_occurrences=(
            extract_typed_numeric_inventory_occurrences_from_text
        ),
    )
    # "30 weeks" is also read as 210 days.
    return [
        round(item.value * (100 if item.has_rate_context else 1), 6)
        for item in items
        if "week" not in text[item.start : item.end].lower()
    ]


def _grounded(text):
    return {item.value for item in extract_typed_numeric_occurrences_from_text(text)}


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("See chapter 17 and 24 months.", "24"),
        ("See chapters 17, 18, and 24 months.", "24"),
        ("See chapter 17 or 24 months.", "24"),
        ("See chapter 17 to 24 months.", "24"),
        ("See section 17 and 24 months.", "24"),
        ("See section 17 through 24 months.", "24"),
        ("See section 17 to 24 months.", "24"),
        ("See section 17 \u2013 24 months.", "24"),
        ("See subsection 3 and 60 days.", "60"),
        ("See column 1 and 40 hours.", "40"),
        ("Do steps 1 and 90 minutes of work.", "90"),
        ("See chapter 17 and 24\nmonths.", "24"),
        ("Apply WITHIN 30 \n  DAYS.", "30"),
        ("Apply WITHIN 30 CALENDAR\nDAYS.", "30"),
        ("Apply WITHIN 30  CALENDAR-DAYS.", "30"),
        ("See chapter 17 and 36-month periods.", "36"),
        ("See chapter 17 and 1,500 hours.", "1,500"),
        ("See chapter 17 and 2.5 hours.", "2.5"),
        ("See chapter 17 and 1,500 dollars.", "1,500"),
        ("See chapter 17 and 1500 dollars.", "1500"),
        ("See chapter 17 and 1500.50 dollars.", "1500.50"),
        ("See chapter 17 and 75 cents.", "75"),
        ("See chapter 17 and 75-cent fees.", "75"),
        ("See chapter 17 and 24 %.", "24"),
        *(
            (f"Apply WITHIN 30 {unit}.", "30")
            for unit in (
                "MINUTES HOURS DAYS WEEKS MONTHS YEARS DOLLARS day Month".split()
            )
        ),
        *(
            (f"Apply WITHIN 30 {kind} DAYS.", "30")
            for kind in ("CALENDAR BUSINESS WORKING WORK CONSECUTIVE FULL full".split())
        ),
        ("The TANF 60-month limit applies.", "60"),
        ("The LPR 5-year rule applies.", "5"),
        ("Allow the EDG 10 days to respond.", "10"),
        ("Income is below FPL 133 percent.", "133"),
        ("Income is below FPL 133 per cent.", "133"),
        ("Income is below FPL 133 per centum.", "133"),
        ("Income is below FPL 133.5 percent.", "133.5"),
        ("The FPL 133% limit.", "133"),
        ("The FPL 133 % limit.", "133"),
        ("THE FEE IS USA 1500 DOLLARS.", "1500"),
        ("THE FEE IS USA 200 DOLLARS.", "200"),
        ("THE CLIENT MUST WAIT 1,000 HOURS.", "1,000"),
    ],
)
def test_a_measured_number_is_demanded(text, value):
    number = float(value.replace(",", ""))
    assert _demanded(text) == [number]
    assert _grounded(text) & {number, number / 100}


def test_the_last_step_of_a_range_stays_demanded():
    assert _demanded("Steps 1 to 5 must be repeated.") == [5]


def test_both_ends_of_a_measured_range_are_demanded():
    assert _demanded("See chapter 17 and 24 to 36 months.") == [24, 36]
    assert _demanded("See chapter 17 and 24 or 36 months.") == [24, 36]
    assert _demanded("CHILDREN AGED 6 TO 11 MONTHS.") == [6, 11]
    assert _demanded("The care for AGE 12-17 months.") == [12, 17]
    assert _demanded("The care for AGE 12 \u2013 17 months.") == [12, 17]
    assert _demanded("The care for AGE 1.5 to 3 months.") == [1.5, 3]


@pytest.mark.parametrize(
    ("text", "last"),
    [
        ("The care for AGE 12\u201317 months.", 17),
        ("The care for AGE 12\u2013 17 months.", 17),
        ("The care for AGE 65\u2013100 years.", 100),
        ("The TANF 24\u201360 MONTHS limit.", 60),
        ("Care for an INFANT 0\u201312 MONTHS.", 12),
    ],
)
def test_a_range_without_two_spaces_keeps_its_last_end(text, last):
    assert _demanded(text) == [last]
    assert last in _grounded(text)


@pytest.mark.parametrize(
    "text",
    [
        "See HB 1234.",
        "See HB 1234 for this.",
        "See chapters 17 and 24.",
        "See chapters 17 and 24 for months.",
        "See chapters 17 and 24 monthly.",
        "See chapters 17 and 24 centrally.",
        "Sections 12 and 14.",
        "See chapters 12, 14, and 16 to 18.",
        "See columns 1 and 2 of the table.",
        "See steps 1, 2 and 3 above.",
        # A label before a unit word.
        "MS 5610 MONTH OF APPLICATION",
        "See FY 2024 months.",
        "The costs are in FY 2024 dollars.",
        "The costs are in CPI 1999-dollar terms.",
        "See chapter 17 and 2024 months.",
        "CMS 506 Percentage of discharges",
        "See SB 399\n\nmonths",
        "See SB 399 \n \n months",
        "PARK 175\n\n\nminutes",
        "LINE 12 months",
        "ITEM 4 DAYS ABSENT",
        "TABLE 2 MONTHS",
        "PAGE 9 months in this State do not count.",
        "The election excludes section 965 years.",
    ],
)
def test_a_reference_is_no_value(text):
    assert _demanded(text) == []
    assert _grounded(text) == set()


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("under NRS 422.5 or 10 days", 10),
        ("per ARM 37.78 to 60 months", 60),
        ("See HB 123 or 45 days.", 45),
        ("See chapter 17, 219 or 3 years.", 3),
    ],
)
def test_a_reference_in_front_of_a_value_is_no_range(text, value):
    assert _demanded(text) == [value]
