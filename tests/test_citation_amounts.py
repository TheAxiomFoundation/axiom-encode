"""An amount that stands after a citation is asked for, not read as its next number.

The sentences of #2945 and #2386 are quoted from the issues. The others are
made up. Every sentence is read by both gates of the number check.
"""

from __future__ import annotations

import random
import re

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.citation_amounts import DELETED_SECTION
from tests.scaling import assert_linear_growth, lowest_work
from tests.test_numeric_recall_closed_forms import _demanded, _module, _parameter

MANUAL = "us-zz/manual/agency/snap/570-reporting-changes/block-1"
REGULATION = "us/regulation/7/273/9"
GERMAN = "de/statute/estg/66"


def _naming(*amounts: float) -> str:
    """A module with one named scalar for each amount."""

    return _module(*({**_parameter(str(a)), "name": f"amount_{a}"} for a in amounts))


# Before, neither gate asked for any of these numbers.
FROM_THE_ISSUES = [
    # #2945
    ("Under chapter 51 and 100 hours of work are needed.", [100]),
    ("Under 7 U.S.C. chapter 51 and 100 hours of work are needed.", [100]),
    ("Pursuant to 5 U.S.C. chapter 85, 5 dollars are paid.", [5]),
    # #2386
    ("Under § 273.2, 30 days after the application date the agency acts.", [30]),
    (
        "Under 7 CFR § 273.2, 30 days after the application date the agency acts.",
        [30],
    ),
    ("See 7 CFR § 273.9, 7 persons.", [7]),
    ("See 7 CFR § 273.9-7 days.", [7]),
]


@pytest.mark.parametrize("citation", [MANUAL, REGULATION])
@pytest.mark.parametrize(("source", "amounts"), FROM_THE_ISSUES)
def test_the_amounts_of_the_issues_are_asked_for(source, amounts, citation):
    assert _demanded(source, citation) == set(amounts)
    # A module that names the amount is complete, and the source grounds it.
    assert _demanded(source, citation, _naming(*amounts)) == set()
    # Main reads the title of `7 U.S.C. chapter 51` as a number too.
    title = {7} if "U.S.C. chapter 51" in source else set()
    assert vp.extract_numbers_from_text(source) == {*amounts, *title}


@pytest.mark.parametrize(
    "source",
    [
        # #2945: two chapters and no amount.
        "See chapters 51 and 100 for this.",
        # #2386: these two sevens are no citation's fault. A number after `#`
        # and a number that opens a list item read the same without one.
        "7 CFR § 273.9 #7",
        "The size is #7",
        "7 CFR § 273.9\n7. Persons",
        "Income\n7. Persons",
    ],
)
def test_the_other_numbers_of_the_issues_are_not_asked_for(source):
    assert _demanded(source, MANUAL) == set()


@pytest.mark.parametrize(
    ("source", "amounts"),
    [
        # Every form of the citation.
        ("Under 7 CFR 273.2, 30 days after the notice.", [30]),
        ("Under 42 U.S.C. 1396a and 1396b, 30 days after the notice.", [30]),
        ("Under part 273, 30 days after the notice.", [30]),
        ("Under subsection 12 and 100 dollars are paid.", [100]),
        ("Under Schedule 2 and 5 or more members.", [5]),
        ("Under § 433.116, 75 percent FFP is available.", [0.75]),
        ("Under section 273.2, 30 calendar days after the notice.", [30]),
        ("Under section 5-10 days are allowed.", [10]),
        ("Under 7 CFR § 273.2 30 days after the notice.", [30]),
        ("7 CFR § 273.10\n24 months applies.", [24]),
        # Every form of the amount.
        ("Under chapter 51 and 1,000 dollars are paid.", [1000]),
        ("Under chapter 51 and 2.5 hours are needed.", [2.5]),
        ("Under chapter 51 and 100-hour weeks.", [100]),
        ("Under chapter 51 and up to 100 hours of work.", [100]),
        ("Under chapter 51 and five dollars are paid.", [5]),
        ("Under chapter 51, ten (10) days after the notice.", [10]),
        ("Under chapter 51 and 3 dependents are allowed.", [3]),
        ("Under chapter 51, 30\ndays after the notice.", [30]),
        # A shared unit.
        ("Under chapter 51 and 100 to 120 hours of work are needed.", [100, 120]),
        ("Under chapter 51, 30, 60, and 90 days are allowed.", [30, 60, 90]),
        ("Under chapter 51 and 30, 60, and 90 days are allowed.", [30, 60, 90]),
        # The numbers that a plural needs belong to the citation.
        ("Under chapters 51 and 52, 100 hours of work are needed.", [100]),
        ("Under sections 3 and 4, 30 or 60 days after the notice.", [30, 60]),
        ("Under sections 1 to 6 and 20% of earnings.", [0.2]),
        ("Under sections 1, 2 and 5 and 20% of earnings.", [0.2]),
        ("Under sections 651, 661, and 60 percent of income.", [0.6]),
        # The same forms after a plural that has its numbers.
        ("Under chapters 51 and 52 and 100 hours of work.", [100]),
        ("Under chapters 51 and 52 and 1,000 dollars are paid.", [1000]),
        ("Under chapters 51 and 52 and 2.5 hours are needed.", [2.5]),
        ("Under chapters 51 and 52 and five dollars are paid.", [5]),
        ("Under chapters 51 and 52, ten (10) days after the notice.", [10]),
        ("Under chapters 51 and 52 and 3 dependents are allowed.", [3]),
        ("Under chapters 51 and 52, 30\ndays after the notice.", [30]),
        ("Under chapters 51 and 52 and 100 and 120 hours are needed.", [100, 120]),
        ("Under chapters 51 and 52 and 100 to 120 hours are needed.", [100, 120]),
        ("Under chapters 51 and 52, 30, 60, and 90 days are allowed.", [30, 60, 90]),
        ("Under chapters 51 and 52 and 30, 60, and 90 days.", [30, 60, 90]),
        ("Under chapters 51 and 52, 30, 60, 90 days are allowed.", [30, 60, 90]),
        ("Under sections 1 to 6 and 30 to 90 days.", [30, 90]),
        # A series without `and`, and one of any length.
        ("Under chapter 51 and 100 and 120 hours are needed.", [100, 120]),
        ("Under chapter 51, 30, 60, 90 days are allowed.", [30, 60, 90]),
        (
            f"Under chapter 51 and {', '.join(map(str, range(20, 32)))}, and 40 days.",
            [*range(20, 32), 40],
        ),
        # After a section with a point, a whole number is none of the sections.
        ("Under 7 CFR 273.2, 30, 60, and 90 days.", [30, 60, 90]),
        ("Under 7 CFR 273.1, 273.2 and 30 or 90 days.", [30, 90]),
        ("Under 7 CFR 273.2(b), 7 persons are eligible.", [7]),
        ("Under 7 CFR 273.1 and 273.2, 30, 60, 90 days.", [30, 60, 90]),
        # Numeric recall deletes the section of these before it reads the amount.
        ("Under 7 CFR § 273.2 8 persons are eligible.", [8]),
        ("Under 7 CFR section 273.2 8 persons are eligible.", [8]),
        ("7 CFR § 273.2 8 persons are eligible.", [8]),
        ("7 CFR § 273.24\n(a) 80 hours", [80]),
        # Columns and steps have lists too, and a section can have a dash.
        ("Use column 3 and 90 days.", [90]),
        ("Use columns 3 and 4, 90 days.", [90]),
        ("Use step 2, 90 days.", [90]),
        ("Use steps 2 and 3 and 90 days.", [90]),
        ("Under section 1.32-7 days are allowed.", [7]),
        ("26 CFR 1.32-7 days are allowed.", [7]),
        ("See 26 CFR 1.32-7 days.", [7]),
    ],
)
def test_an_amount_after_a_citation_is_asked_for(source, amounts):
    assert _demanded(source, REGULATION) == set(amounts)
    assert _demanded(source, REGULATION, _naming(*amounts)) == set()
    # Nothing else of the sentence is evidence for a value, but a rate counts twice.
    read = vp.extract_numbers_from_text(source)
    assert read - {100 * amount for amount in amounts if amount < 1} == set(amounts)


@pytest.mark.parametrize(
    ("source", "amounts", "section"),
    [
        ("7 CFR 273.4 $500 per month", [500], 273.4),
        ("Under 7 CFR 273.4 $500 per month", [500], 273.4),
        ("Under 7 CFR 273.4 or more stringent state law, report changes.", [], 273.4),
        ("7 CFR 273.4 or more stringent state law", [], 273.4),
        ("Under 7 CFR 273.1, 273.4 or more stringent state law.", [], 273.4),
        ("Under 7 CFR 273.1, 274 Persons who reside there.", [], 274),
        ("Under 7 CFR 273 and 274, 275, and 90 days after the notice.", [90], 275),
        ("See 7 CFR 30 Days of absence.", [], 30),
        ("Under parts 3, 4 $500 per month is paid.", [500], 4),
        ("Under sections 3, 4, 5, and 90 days after the notice.", [90], 5),
        ("Under sections 3, 4, 5 or 90 days after the notice.", [90], 5),
        ("Under sections 1 to 6, 8, and 90 days after the notice.", [90], 8),
        ("Under chapters 51, 52 and 53 or 90 days after the notice.", [90], 53),
        ("Under 7 CFR 273, 274, 275, and 90 days after the notice.", [90], 275),
        ("Under 7 CFR 273 and 274 or 90 days after the notice.", [90], 274),
        ("Under parts 271, 272, 273 households must report.", [], 273),
        ("Under parts 271, 272, 273 Persons who reside there.", [], 273),
        ("Under 7 CFR 273.1, 273.4 Days of absence.", [], 273.4),
        ("Under section 1.32-2 the credit is allowed.", [], 1.32),
        ("26 CFR 1.32-2 allows the credit.", [], 2),
    ],
)
def test_a_part_of_a_citation_is_never_asked_for_or_evidence(source, amounts, section):
    assert _demanded(source, REGULATION) == set(amounts)
    assert vp.extract_numbers_from_text(source) == set(amounts)
    occurrences = vp.extract_typed_numeric_occurrences_from_text(source)
    assert not vp.numeric_value_is_grounded(section, occurrences)


@pytest.mark.parametrize(
    ("source", "amounts"),
    [
        ("Under 7 U.S.C. § 2014, 30, 60, and 90 days.", [30, 60, 90]),
        ("Under 7 U.S.C. §§ 2014 and 2015, 30, 60, and 90 days.", [30, 60, 90]),
        ("Under 7 U.S.C. §§ 2014, 2015, 90 days.", [90]),
    ],
)
def test_the_section_sign_of_a_code_says_singular_or_plural(source, amounts):
    """Numeric recall asks for these amounts, so they have to be evidence too."""

    # On main it also asks for the title and for a section after `and`.
    assert _demanded(source, REGULATION) - {7, 2015} == set(amounts)
    assert vp.extract_numbers_from_text(source) == set(amounts)


@pytest.mark.parametrize("chapters", ["chapter 51", "chapters 51 and 52"])
def test_numbers_joined_without_a_blank_make_no_decimal(chapters):
    """`30,60, and 90 days`: the 30 stays with the citation, and nothing says 30.6."""

    source = f"Under {chapters} and 30,60, and 90 days."
    assert _demanded(source, REGULATION) == {60, 90}
    assert vp.extract_numbers_from_text(source) == {60, 90}
    occurrences = vp.extract_typed_numeric_occurrences_from_text(source)
    assert not vp.numeric_value_is_grounded(30.6, occurrences)


@pytest.mark.parametrize(
    ("source", "amounts", "excluded"),
    [
        *[
            (f"Under {citation} {currency}{gap}500 per month.", [500], section)
            for citation, section in [
                ("7 CFR 273.1, 273.4", 273.4),
                ("26 CFR 1.32-2", 2),
            ]
            for currency, gap in [
                ("$", ""),
                ("$", "  "),
                ("£", " "),
                ("¥", "  "),
                ("€", "  "),
                ("USD", " "),
                ("EUR", "          "),
                ("dollars", " "),
                ("Euro", " "),
                ("kroner", "  "),
            ]
        ],
        (
            "Under 7 CFR 273.1 and 273.4 (as amended) days spent abroad count.",
            [],
            273.4,
        ),
        ("Under chapters 51 and 52 (as amended) dollars paid are excluded.", [], 52),
        ("Under chapters 51 and 52 (53) days.", [], 52),
        ("Under chapters 51 and 52 (a) days.", [], 52),
        ("7 CFR 273.1, 273.4 USD 500", [500], 273.4),
        ("7 CFR 273.1 and 273.4 (as amended) days.", [], 273.4),
        ("7 CFR 273, 274, and 90 days", [90], 274),
        ("Under chapter 51, 52, and 90 days", [52, 90], 51),
        ("Under 7 CFR 273.1, 273.4         days.", [], 273.4),
        ("Under 7 CFR 273.1, 273.4\nStunden.", [], 273.4),
        ("Under 7 CFR §§ 273.1234, 30, 60, and 90 days.", [30, 60, 90], 273.1234),
        (
            "Under 7 CFR 273.2 and 273.3, 273.1234, 30, 60, and 90 days.",
            [30, 60, 90],
            273.1234,
        ),
        ("Under chapter 51 and 30 – 60 days.", [30, 60], 51),
        ("Under chapter 51 and 2,5 Euro.", [2.5], 51),
        *[
            (f"Under chapter 51 and 30 {unit}.", [30], 51)
            for unit in (
                "Stunden",
                "dage",
                "jours",
                "dagen",
                "Personen",
                "Kinder",
                "DKK",
                "vom Hundert",
                "pour cent",
            )
        ],
        ("Under chapters 51 and 52 (five) dollars paid are excluded.", [5], 52),
        ("Under 7 CFR § 273.2 30, 60, and 90 days.", [30, 60, 90], 273.2),
        ("Under 7 CFR § 273.2 8 and 10 persons.", [8, 10], 273.2),
        ("Under 7 CFR 273.1234, 30, 60, and 90 days.", [30, 60, 90], 273.1234),
        ("Under 26 CFR 1.1441, 30, 60, and 90 days.", [30, 60, 90], 1.1441),
        ("Under 7 CFR 273.1, 273.12345, 8 and 10 persons.", [8, 10], 273.12345),
        ("Under 7 CFR 273.1, 273.4 or more stringent state law.", [], 273.4),
        ("Under 7 CFR 273.1, 273.4 persons.", [], 273.4),
        ("Under chapter 51, 30, 60, 90 days.", [30, 60, 90], 51),
        (
            f"Under chapter 51, {', '.join(map(str, range(20, 32)))}, and 40 days.",
            [*range(20, 32), 40],
            51,
        ),
        ("Under chapter 51 and 30,60, and 90 days.", [60, 90], 30.6),
        ("Under 7 CFR § 273.2 8 persons.", [8], 273.2),
        ("Under chapters 51 and 52 and 100 and 120 hours.", [100, 120], 52),
        ("Under chapter 51 and 30 (thirty) days.", [30], 51),
        ("Under chapter 51 and 30 (30) days.", [30], 51),
        ("Under chapter 51 and 100 (one hundred) hours.", [100], 51),
        ("Under chapter 51 and 10 (ten) days.", [10], 51),
        ("Under chapter 51 and 1 000 Euro.", [1000], 51),
        ("Under chapter 51 and 30 USD.", [30], 51),
        ("Under chapter 51 and 30 EUR.", [30], 51),
        ("Under chapter 51 and 30 through 60 days.", [30, 60], 51),
        ("Under chapter 51 and 30, 60 or 90 days.", [30, 60, 90], 51),
    ],
)
def test_review_amounts_and_evidence(source, amounts, excluded):
    occurrences = vp.extract_typed_numeric_occurrences_from_text(source)
    assert not vp.numeric_value_is_grounded(excluded, occurrences)
    assert vp.extract_numbers_from_text(source) == set(amounts)
    for value in amounts:
        assert vp.numeric_value_is_grounded(value, occurrences)
    assert _demanded(source, REGULATION) == set(amounts)
    if amounts:
        assert _demanded(source, REGULATION, _naming(amounts[-1])) == set(amounts[:-1])


@pytest.mark.parametrize(
    ("source", "rest"),
    [
        ("Nach Absatz 2-30 Tage.", "30 Tage."),
        ("Nach Absatz 2 und 3 gilt dies.", " gilt dies."),
        ("Nach §§ 2 bis 4 und 30 Tage.", " und 30 Tage."),
        ("Nach § 2 und 30 bis 60 Tage.", " und 30 bis 60 Tage."),
        ("Nach § 2 und 30 und 60 Tage.", " und 30 und 60 Tage."),
        ("Nach § 2 und 30 oder 60 Tage.", " und 30 oder 60 Tage."),
        ("Nach §§ 2, 3 und 60 Tage.", " und 60 Tage."),
        ("Nach § 2, 30, 60 und 90 Tage.", ", 30, 60 und 90 Tage."),
        ("Nach §§ 2, 3 und 4 Kinder.", " Kinder."),
        ("Under sections 2 through 4, 5 and 60 days.", " and 60 days."),
        ("Under sections 2 to 4, 5 and 60 days.", " and 60 days."),
        ("Under section 2, 30, 60 and 90 days.", ", 30, 60 and 90 days."),
        ("Under sections 2, 3, 4 and 90 days.", " and 90 days."),
    ],
)
def test_reference_cleanup_preserves_the_amount_boundary(source, rest):
    prefix = source.split()[0] + " "
    assert sc.authoritative_numeric_recall_text(source) == prefix + rest


@pytest.mark.parametrize("amount", ["30 (thirty)", "30 (30)", "ten (10)", "1 000"])
def test_reference_stops_before_the_entire_amount(amount):
    source = f"chapter 51 and {amount} Euro."
    assert vp._SOURCE_REFERENCE_PATTERNS[0].match(source).group() == "chapter 51"


def test_space_grouping_does_not_create_a_demand_for_one():
    source = "Under chapter 51 and 1 000 dollars."
    assert _demanded(source, REGULATION) == set()
    occurrences = vp.extract_typed_numeric_occurrences_from_text(source)
    assert not vp.numeric_value_is_grounded(1, occurrences)


def test_only_the_section_of_a_code_leaves_a_mark():
    def recall(source):
        return sc.authoritative_numeric_recall_text(source)

    assert DELETED_SECTION in recall("Under 7 CFR § 273.2 30 days")
    assert DELETED_SECTION in recall("Under 7 CFR § 273.2 30, 60, and 90 days")
    assert DELETED_SECTION in recall("Under 7 CFR § 273.2 8 and 10 persons")
    assert vp._STRUCTURAL_SOURCE_CODE_CITATION_PATTERN.fullmatch(
        f"7 CFR {DELETED_SECTION}"
    )
    assert DELETED_SECTION in recall("Under 7 CFR section 273.2 30 days")
    for source in ("§ 273.2 30 days", "7 CFR § 273.2 applies", "7 CFR 273.2 30 days"):
        assert DELETED_SECTION not in recall(f"Under {source}")


@pytest.mark.parametrize("unit", ["seconds", "miles"])
def test_a_unit_that_is_not_listed_is_still_missed(unit):
    """The limit that `docs/validator-checks.md` names."""

    assert _demanded(f"Under chapter 51 and 30 {unit}.", REGULATION) == set()


@pytest.mark.parametrize(
    ("source", "amounts"),
    [
        ("Nach § 66 und 20 Prozent des Einkommens.", [20]),
        ("Nach § 10, 30 Tage nach dem Antrag.", [30]),
        ("Nach §§ 8, 9 und 100 € im Monat.", [100]),
        ("Nach Absatz 2 und 50 Euro im Monat.", [50]),
        ("Nach §§ 8, 9 und 10 gilt dies.", []),
        ("Nach §§ 10 bis 12 umgerechnet auf den Monat.", []),
        ("§§ 5, 13 und 14 Kinder erhalten.", []),
    ],
)
def test_german_citations_end_at_an_amount(source, amounts):
    assert _demanded(source, GERMAN) == set(amounts)


@pytest.mark.parametrize(
    "source",
    [
        "Under parts 271, 272, and 273 of title 7.",
        "Under chapters 51, 52 and 53 the hours count.",
        "See 42 U.S.C. 1396a, 1396b and 1397 for this.",
        "Under 26 CFR 1.32-2 and 1.32-3 the credit is allowed.",
        # People as the subject of the sentence, a heading after the citation,
        # and a unit word later in the sentence.
        "Under parts 271 and 273 households must report.",
        "See 7 CFR 273.1, 273.4 Persons who reside in the State.",
        "See 7 CFR §§ 273.1, 273.4\nDays of absence.",
        "Under schedules 3 and 4 the days are counted.",
    ],
)
def test_a_citation_list_keeps_its_own_numbers(source):
    assert _demanded(source, REGULATION) == set()


# The patterns as they were, verbatim.
_SECTION = r"\d+[A-Za-z]*(?:[.-]\d+[A-Za-z]*)*(?:\([A-Za-z0-9]+\))*"
_SEQUENCE = (
    rf"{vp._SOURCE_REFERENCE_TARGET_PATTERN}"
    r"(?:\s*(?:,\s*(?:(?:and|or)\s+)?|(?:and|or)\s+)"
    rf"{vp._SOURCE_REFERENCE_TARGET_PATTERN})*"
)
REPLACED = [
    (
        sc._GERMAN_LEGAL_CITATION,
        r"§{1,2}\s*\d+(?:\.\d+)*[a-z]?"
        r"(?:\s*,\s*\d+(?:\.\d+)*[a-z]?)*"
        r"(?:\s*(?:und|bis|[-–—])\s*\d+(?:\.\d+)*[a-z]?)*",
    ),
    (
        sc._ENGLISH_LEGAL_CITATION,
        r"\b(?:articles?|sections?|secs?\.?|regulations?|paragraphs?)\s+"
        rf"{sc._ENGLISH_LEGAL_CITATION_NUMBER}"
        r"(?:\s*(?:through|to|[-–—]|and|,)\s*"
        rf"{sc._ENGLISH_LEGAL_CITATION_NUMBER})*",
    ),
    (
        vp._STRUCTURAL_SOURCE_CODE_CITATION_PATTERN,
        r"\b\d+\s+(?:U\.?\s*S\.?\s*C\.?|USC|C\.?\s*F\.?\s*R\.?|CFR|"
        r"C\.?\s*C\.?\s*R\.?|CCR)\s+"
        rf"(?:(?:s(?:ec(?:tion)?)?\.?|§{{1,2}})\s*)?{_SECTION}"
        rf"(?:\s*(?:,|and|or)\s*{_SECTION})*"
        r"""(?=$|[\s,.;:)\]}\'"”’–—])""",
    ),
    (
        vp._SOURCE_REFERENCE_PATTERNS[0],
        r"\b(?:section|sections|paragraph|paragraphs|regulation|regulations|part|"
        r"parts|chapter|chapters|schedule|schedules|article|articles|subparagraph|"
        r"subparagraphs|sub-paragraph|sub-paragraphs|subsection|subsections)\s+"
        rf"{_SEQUENCE}(?:\s+to\s+{_SEQUENCE})?",
    ),
]


def _covered(pattern: re.Pattern[str], text: str) -> set[int]:
    return {
        index
        for match in pattern.finditer(text)
        for index in range(*match.span())
        if text[index].isdigit()
    }


@pytest.mark.parametrize(
    ("pattern", "replaced"), REPLACED, ids=["german", "english", "code", "reference"]
)
def test_only_an_amount_leaves_a_citation(pattern, replaced):
    """Without a unit every number reads as before; before a unit it is free."""

    before = re.compile(replaced, re.IGNORECASE)
    rng = random.Random(2945)
    names = ["§", "§§", "section", "Sections", "chapter", "parts", "7 CFR", "7 USC §"]
    numbers = ["5", "12", "273.9", "1.32-2", "45a", "3(b)", "1,000", "(c)"]
    joins = [", ", " and ", " or ", ", and ", " to ", "-", " und ", " bis ", ",\n"]
    ends = ["", ".", " of this title", " apply", " shall", "; and"]
    freed = 0
    for _ in range(4000):
        text = f"{rng.choice(names)} {rng.choice(numbers)}"
        for _further in range(rng.randint(0, 3)):
            text += rng.choice(joins) + rng.choice(numbers)
        plain = text + rng.choice(joins) + rng.choice(numbers) + rng.choice(ends)
        assert _covered(pattern, plain) == _covered(before, plain), plain
        start = len(text) + len(joined := rng.choice(joins))
        number = rng.choice(["5", "12", "2.5", "1,000"])
        unit = rng.choice([" days", " percent", "%", " Euro", "-hour", "\nweeks"])
        amount = text + joined + number + unit + " are paid"
        place = set(range(start, start + len(number)))
        assert not _covered(pattern, amount) & place, amount
        freed += bool(_covered(before, amount) & place)
    assert freed > 50


@pytest.mark.parametrize(
    "text",
    [
        lambda run: "sections 1" + ", 2" * run,
        lambda run: "§ 1" + ",1" * run,
        lambda run: "chapter 5" + " and 6" * run,
        lambda run: "7 CFR 1" + "-1" * run,
        lambda run: "chapter 5, 6" + " " * run + "x",
    ],
)
def test_the_patterns_stay_linear(text):
    def work(pattern, size):
        source = text(size)
        return lowest_work(lambda: pattern.sub("", source), lambda left: left)

    for pattern, _replaced in REPLACED:
        assert_linear_growth(work(pattern, 500), work(pattern, 8_000), input_ratio=16)
