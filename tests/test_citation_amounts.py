"""An amount that stands after a citation is asked for, not read as its next number.

The sentences of #2945 and #2386 are quoted from the issues. The others are made up,
many of them by the reviewers of the change. Every sentence is read by both gates of
the number check and by the reader of evidence.
"""

from __future__ import annotations

import random
import re

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.citation_amounts import (
    blank_citation,
    citation_end,
    delete_citation,
)
from tests.scaling import assert_linear_growth, lowest_work
from tests.test_numeric_recall_closed_forms import _demanded, _module, _parameter

MANUAL = "us-zz/manual/agency/snap/570-reporting-changes/block-1"
REGULATION = "us/regulation/7/273/9"
GERMAN = "de/statute/estg/66"


def _naming(*amounts: float) -> str:
    """A module with one named scalar for each amount."""

    return _module(*({**_parameter(str(a)), "name": f"amount_{a}"} for a in amounts))


def _is_evidence(value: float, source: str) -> bool:
    occurrences = vp.extract_typed_numeric_occurrences_from_text(source)
    return vp.numeric_value_is_grounded(value, occurrences)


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


TWENTY = [*range(20, 32)]


@pytest.mark.parametrize(
    ("source", "amounts"),
    [
        # Every form of the citation.
        ("Under 7 CFR 273.2, 30 days after the notice.", [30]),
        ("Under 7 CFR 273.2 or 90 days, whichever is later.", [90]),
        ("Under 42 U.S.C. 1396a and 1396b, 30 days after the notice.", [30]),
        ("Under 42 U.S.C. 1395, 30 days after the notice.", [30]),
        ("Under part 273, 30 days after the notice.", [30]),
        ("Under subsection 12 and 100 dollars are paid.", [100]),
        ("Under subsection 12 and 100 hours of work are needed.", [100]),
        ("En vertu de l'article 51, 100 $ par mois.", [100]),
        ("Extend the period in part 5 to 45 days.", [45]),
        ("Under Schedule 2 and 5 or more members.", [5]),
        ("Under § 433.116, 75 percent FFP is available.", [0.75]),
        ("Under section 273.2, 30 calendar days after the notice.", [30]),
        ("See 7 CFR section 273.9-7 days.", [7]),
        ("See 7 CFR § 273.9 -7 days.", [7]),
        ("See 7 CFR § 273.9–7 days.", [7]),
        ("See 7 CFR 273.1 and 273.9-7 days.", [7]),
        ("7 CFR 273.9-7 days.", [7]),
        ("Use column 3 and 90 days.", [90]),
        ("Use columns 3 and 4, 90 days.", [90]),
        ("Use step 2 and 90 days.", [90]),
        ("Use steps 2 and 3 and 90 days.", [90]),
        # Every form of the amount.
        ("Under chapter 51 and 1,000 dollars are paid.", [1000]),
        ("Under chapter 51 and 2.5 hours are needed.", [2.5]),
        ("Under chapter 51 and 2,5 Euro.", [2.5]),
        ("Under chapter 51 and 1 000 Euro.", [1000]),
        ("Under chapter 51 and 100-hour weeks.", [100]),
        ("Under chapter 51 and 10 day notice.", [10]),
        ("Under chapter 51 and 30 pence.", [0.3]),
        ("Under chapter 51 and 1 day.", [1]),
        ("Under chapter 51 and up to 100 hours of work.", [100]),
        ("Under chapter 51 and five dollars are paid.", [5]),
        ("Under chapter 51, ten (10) days after the notice.", [10]),
        ("Under chapter 51 and 30 (thirty) days.", [30]),
        ("Under chapter 51 and 30 (30) days.", [30]),
        ("Under chapter 51 and 100 (one hundred) hours.", [100]),
        ("Under chapter 51, 30\ndays after the notice.", [30]),
        ("Under 7 CFR 273.9, 60\npercent of income is counted.", [0.6]),
        ("Under chapter 51, 3 dependents are allowed.", [3]),
        # A shared unit, and a series of any length.
        ("Under chapter 51, 100 to 120 hours of work are needed.", [100, 120]),
        ("Under chapter 51 and 30 to 45 days are allowed.", [30, 45]),
        ("Under 7 CFR 273.2, 45-60 days are allowed.", [45, 60]),
        ("Under chapter 51 and 100 and 120 hours are needed.", [100, 120]),
        ("Under chapter 51 and 30 – 60 days.", [30, 60]),
        ("Under chapter 51 and 100 – 120 hours of work.", [100, 120]),
        ("Under chapter 51, 30, 60, and 90 days are allowed.", [30, 60, 90]),
        ("Under chapter 51 and 30, 60 or 90 days are allowed.", [30, 60, 90]),
        ("Under chapter 51, 30, 60, 90 days are allowed.", [30, 60, 90]),
        (
            f"Under chapter 51 and {', '.join(map(str, TWENTY))}, and 40 days.",
            [*TWENTY, 40],
        ),
        # After a plural that has its numbers.
        ("Under chapters 51 and 52, 100 hours of work are needed.", [100]),
        ("Under chapters 51 and 52 and 100 and 120 hours are needed.", [100, 120]),
        ("Under chapters 51 and 52, 30, 60, and 90 days are allowed.", [30, 60, 90]),
        ("Under chapters 51 and 52, 3 members sign.", [3]),
        ("Under sections 3 and 4, 30 or 60 days after the notice.", [30, 60]),
        ("Under 42 U.S.C. 1395 and 1396, 30 or 60 days are allowed.", [30, 60]),
        # A rate makes an amount in every place.
        ("Under sections 1 to 6 and 20% of earnings.", [0.2]),
        ("Under sections 1, 2 and 5 and 20% of earnings.", [0.2]),
        ("Under sections 651, 661, and 60 percent of income.", [0.6]),
        ("HUD Section 8-30 percent of adjusted income.", [0.3]),
        # `or` lists after a singular, and lists that end in a range or in a label.
        ("Under chapter 51 or 30 days after the notice.", [30]),
        ("Under chapters IV and VI, 30 days after the notice.", [30]),
        ("In a case under chapter 7, 12, or 13, 70 days after the order.", [70]),
        ("In a case under chapter 13 or 7, 10 days after the order.", [10]),
        ("Under chapter 21, 22, or 24, 10 percent is added.", [0.1]),
        ("Under parts 271 and 273 to 275, 45 days after the notice.", [45]),
        ("Under regulations 4 and 6 to 8, 28 days after the notice.", [28]),
        ("Under paragraphs (a) and (b), 45 days are allowed.", [45]),
        # A number that is much lower does not go on with the list.
        ("Under parts 271(a), 272, and 30 days after the notice.", [30]),
        ("Under 42 U.S.C. 1396a and 100 hours of work are needed.", [100]),
        ("Under 7 CFR 271.2 and 273, 45 days after the notice.", [45]),
        # After a section with a point, a whole number is none of the sections.
        ("Under 45 CFR 98.21, 120 days after the notice.", [120]),
        ("Under 26 CFR 1.1441, 30, 60, and 90 days.", [30, 60, 90]),
        ("Under 45 CFR 98.21, 160 and 164, 300 days after the notice.", [300]),
        ("Under 7 CFR 273.2, 1,751 and 1,900 dollars are paid.", [1751, 1900]),
        ("Under 7 CFR 273.2, 180 days after the notice.", [180]),
        ("Under § 5, 30-60 days are allowed.", [30, 60]),
        ("Under 7 CFR 273.2, 30, 60, and 90 days.", [30, 60, 90]),
        ("Under 7 CFR 273.1, 273.2 and 30 or 90 days.", [30, 90]),
        ("Under 7 CFR 273.2(b), 7 persons are eligible.", [7]),
        ("Under 7 CFR 273.1234, 30, 60, and 90 days.", [30, 60, 90]),
        ("Under 7 CFR 273.1, 273.12345, 8 and 10 persons.", [8, 10]),
        ("Under 7 CFR §§ 273.1, 273.2, 30, 60, and 90 days.", [30, 60, 90]),
        # Numeric recall deletes the section of these before it reads the amount.
        ("Under 7 CFR § 273.2 30 days after the notice.", [30]),
        ("7 CFR § 273.10\n24 months applies.", [24]),
        ("7 CFR § 273.10\n1,751 dollars applies.", [1751]),
        ("7 CFR § 273.24\n(a) 80 hours", [80]),
        ("Under 7 CFR § 273.2 8 and 10 persons.", [8, 10]),
        ("Under 7 CFR § 273.2 30, 60, and 90 days.", [30, 60, 90]),
        *[
            (f"Under chapter 51 and 30 {unit}.", [30])
            for unit in (
                *"Stunden dage jours dagen pct procent DKK kroner EUR USD".split(),
                "vom Hundert",
                "pour cent",
            )
        ],
    ],
)
def test_an_amount_after_a_citation_is_asked_for(source, amounts):
    assert _demanded(source, REGULATION) == set(amounts)
    assert _demanded(source, REGULATION, _naming(*amounts)) == set()
    # Nothing else of the sentence is evidence for a value, but a rate counts twice.
    read = vp.extract_numbers_from_text(source)
    assert read - {100 * amount for amount in amounts if amount < 1} == set(amounts)


@pytest.mark.parametrize(
    "amount",
    [
        "130-185 percent of the poverty level applies.",
        "37 1/2 percent of the monthly pay is paid.",
    ],
)
@pytest.mark.parametrize("citation", ["Under 26 CFR 273.9, ", "Under chapter 581, "])
def test_an_amount_with_several_numbers_reads_as_it_does_alone(citation, amount):
    source, alone = citation + amount, "There, " + amount
    assert _demanded(source, REGULATION) == _demanded(alone, REGULATION) != set()
    assert vp.extract_numbers_from_text(source) == vp.extract_numbers_from_text(alone)


@pytest.mark.parametrize(
    ("source", "amounts", "numbers"),
    [
        # A plain list, and a list whose sentence goes on with a word of time.
        ("Under parts 271, 272, and 273 of title 7.", [], [271, 272, 273]),
        ("See 42 U.S.C. 1396a, 1396b and 1397 for this.", [], [1396, 1397]),
        ("Under 26 CFR 1.32-2 and 1.32-3 the credit is allowed.", [], [2, 3]),
        ("Under chapters 51, 52 and 53 the hours count.", [], [52, 53]),
        # People and times that are the subject of the sentence.
        ("Under parts 271 and 273 households must report.", [], [273]),
        ("Under part 271 and 273 households must report.", [], [273]),
        ("Under 7 CFR 271.2 and 273 households must report.", [], [273]),
        (
            "Under parts 271, 272, 273, 274, 276, and 277 households must report.",
            [],
            [273, 274, 276, 277],
        ),
        ("Under 8 U.S.C. 1612, 1613 and 1641 individuals apply.", [], [1613, 1641]),
        ("Where under Parts 2 to 4 persons are members, it applies.", [], [4]),
        ("Under 10 CCR 2506-1 households must report changes.", [], [1]),
        ("Under 42 U.S.C. 1395w-114 individuals apply.", [], [-114, 114]),
        ("Under 26 CFR 1.152-4 children are dependents.", [], [4]),
        ("Under 29 U.S.C. 206 and 207 hours worked above 40 count.", [40], [207]),
        ("Under 29 U.S.C. 207 hours worked above 40 count.", [40], [207]),
        ("Under 7 CFR 273.24 months of exemption do not count.", [], [273.24]),
        ("Under parts 206, 207 hours worked above 40 count.", [40], [207]),
        ("Under 29 U.S.C. 206, 207 hours worked above 40 count.", [40], [207]),
        ("Under 29 U.S.C. 213 and 207 hours worked above 40 count.", [40], [207]),
        ("Under 7 CFR 273.2 and 273.10 days of absence count.", [], [273.1]),
        ("Under 7 CFR 273.2 and 273.10 days before that do not count.", [], [273.1]),
        ("Under 7 CFR 273.2, 273.10 days before that do not count.", [], [273.1]),
        ("Under 7 CFR 271.2 and 273 months before that do not count.", [], [273]),
        ("Under parts 271 and 273 months before that do not count.", [], [273]),
        ("Under part 271 or 273 months before that do not count.", [], [273]),
        ("Under chapter 7, 12, and 13 days before that do not count.", [], [12, 13]),
        ("Under chapter 13, 12, or 11 days before that do not count.", [], [11, 12]),
        ("Under chapters 1395 and 206 hours worked above 40 count.", [40], [206]),
        ("Under chapter 7 or 13 days before that do not count.", [], [13]),
        ("Under part 271 and 274 months before that do not count.", [], [274]),
        ("Under 7 CFR 271.2 and 285 months before that do not count.", [], [285]),
        ("Under parts 206 or 207 and 213 hours worked count.", [], [207, 213]),
        ("Under part 206 and 207 hours worked above 40 count.", [40], [207]),
        ("Under parts 206 and 207 or 213 hours worked count.", [], [207, 213]),
        ("Under parts 206 and 207 and 208 hours worked count.", [], [207, 208]),
        ("Under 42 U.S.C. 1396a and 608 hours of participation count.", [], [608]),
        ("Under 5 CFR 831.301 and 353.102 years of service count.", [], [353.102]),
        ("Under 29 CFR 785.11, 786 hours worked above 40 count.", [40], [786]),
        ("Under 7 CFR 273.9 and 273.10 dollar amounts are rounded.", [], [273.1]),
        ("Under parts 271 and 273 cents are rounded up.", [], [273, 2.73]),
        ("Enter the column 2 or 3 dollar amount.", [], [3]),
        ("Under chapter 30, 31, or 33 individuals are entitled.", [], [31, 33]),
        ("Under chapter 13, 7, or 11 individuals pay a fee.", [], [7, 11]),
        ("Under 42 U.S.C. 1396a and 151 individuals are eligible.", [], [151]),
        ("Under 42 U.S.C. 1396a, 602, and 608 families are eligible.", [608], [602]),
        ("Under 7 CFR 273.1, 285 households must report.", [], [285]),
        ("Under 29 CFR 785.11-785.13 hours worked are counted.", [], [785.13]),
        ("Under § 40.1-29.2 hours worked are counted.", [], [29.2]),
        ("Under § 63.2-608 hours of participation are counted.", [], [608]),
        ("Under 7 CFR § 273.9-7 days of absence are counted.", [], [7]),
        ("See 26 CFR 1.32-7 days.", [], [7]),
        ("Under 10 CCR 2506-1 days of absence count.", [], [1]),
        ("Under parts 225 and 226 day care homes need a license.", [], [226]),
        ("Under chapter 51 and 52 day care homes need a license.", [], [52]),
        ("7 CFR 226.17 Child care; 7 CFR 226.18 Day care homes.", [], [226.18]),
        ("Under 7 CFR 273.1, 285 Days of absence.", [], [285]),
        ("See 7 CFR §§ 273.1, 273.4\nDays of absence.", [], [273.4]),
        # A word or a sign that belongs to the next number, or that is no unit.
        ("The rates of parts 3101 and 3111 fall to 5 percent.", [0.05], [3111]),
        ("Lower the rates in part 3101 and 3111 to 5 percent.", [0.05], [3111]),
        ("Extend the date in 7 CFR 273.2 and 273.10 to 45 days.", [45], [273.1]),
        ("Parts 271 and 273 – 10 days to report a change", [10], [273]),
        ("Minimum benefit 7 CFR 273.10 $23", [23], [273.1]),
        ("Under parts 3, 4 $500 per month is paid.", [500], [4]),
        ("Under sections 5 and 6 £1,000 is paid.", [1000], [6]),
        ("Under Articles 5 and 6 GBP 50 is paid.", [50], [6]),
        ("Under 7 CFR 273.1, 273.4 USD 500 per month.", [500], [273.4]),
        ("Under chapter 104 and 108 $.25 per page is charged.", [0.25], [108]),
        ("Fee under chapter 104 and 108 $____ per page.", [], [108]),
        ("Under section 12-55-104 $.25 per page is charged.", [0.25], [104]),
        ("Under Articles 5 and 6 CAD systems are tested.", [], [6]),
        ("Under Articles 5 and 6 euro area states report.", [], []),
        ("Fees under regulations 4, 5 and 6\n£\nApplication 25.00", [25], [6]),
        ("Penalties under 26 U.S.C. 6721 and 6722\n$ per return", [], [6722]),
        ("(Amounts under parts 5 and 6\nmillion dollars)", [1_000_000], [6]),
        ("Under parts 3101 and 3111 1/2 percent is withheld.", [0.02, 1], [3111]),
        ("Under 26 CFR 1.32-2 $  500 per month.", [500], [2]),
        ("Under 7 CFR 273.4 or more stringent state law.", [], [273.4]),
        ("Under part 3 and 4 or more stringent state law.", [], [4]),
        ("The amount under parts 3 and 4 times the number.", [], [4]),
        ("Under Articles 19 and 34 PCT a claim is amended.", [], [34]),
        ("Income limit 7 CFR 273.9 130% of poverty", [1.3], [273.9]),
        # What the readers take as another number than the printed one.
        ("Under chapter 51 and 30,60, and 90 days.", [90], [51, 30.6]),
        ("Under Absatz 51,10 days after the notice.", [], [10]),
        ("Under 7 CFR 273.2, 45–60 days are allowed.", [60], []),
        ("Under chapter 51 and sıx months after the notice.", [], []),
        ("Under 7 CFR 273.2, " + "1" * 400, [], []),
        # A bracket that does not repeat the number.
        ("Under 7 CFR 273.1 and 273.4 (as amended) days count.", [], [273.4]),
        ("Under chapters 51 and 52 (as amended) dollars paid.", [], [52]),
        ("Under chapters 51 and 52 (53) days.", [], [52]),
        # The list can still take another number.
        ("Under parts 3, 4, 5, and 90 days after the notice.", [], [4, 5]),
        ("Under parts 1 to 6, 8, and 90 days after the notice.", [], [6, 8]),
        ("Under chapter 5, 30, 60, and 90 days are allowed.", [], [30, 60, 90]),
        ("Under chapter 5, 1,751 and 1,900 dollars are paid.", [], [751]),
        ("Under chapter 51 and 100 to 120 hours are needed.", [], [100, 120]),
        ("Under chapter 51 and 3 dependents are allowed.", [], [3]),
        ("Under part 2, 5 members sign.", [], [5]),
        ("Under chapter 5 and 7 days after the notice.", [], [7]),
        ("Under 26 U.S.C. 21, 30 days after the notice.", [], [30]),
        ("Nach Artikel 5, 30 Tage nach dem Antrag.", [], []),
        ("Under chapter 51,30 days are allowed.", [], [30, 51.3]),
        ("Raise the rate in part 21 and 22 to 25 percent.", [0.25], [22]),
        ("Raise the limit in part 2 and 3 to 40 hours.", [], [3]),
        # A singular word with two numbers or more.
        ("Under chapter 7 or 13, 180 days before the date.", [180], [7, 13]),
        ("Under part 271 or 273 and 10 percent is withheld.", [0.1], [273]),
        ("Under Part 1, 2, or 3, 80 hours per month.", [80], [1, 2, 3]),
        ("Under article 7 and 8, 14 days beginning with the date", [14], [7, 8]),
        ("Under section 26-2-108 and 26-2-109, 30 percent is paid.", [0.3], []),
        ("Under section 1612, 1613 and 1641 individuals are excluded.", [], []),
        ("Under 7 CFR 273 and 274, 275, and 90 days.", [90], [274, 275]),
    ],
)
def test_a_part_of_a_citation_is_never_asked_for_or_evidence(source, amounts, numbers):
    assert _demanded(source, REGULATION) == set(amounts)
    assert not [number for number in numbers if _is_evidence(number, source)]
    assert all(_is_evidence(amount, source) for amount in amounts)


@pytest.mark.parametrize(
    ("source", "amounts"),
    [
        ("Nach § 66 und 20 Prozent des Einkommens.", [20]),
        ("Nach § 10, 30 Tage nach dem Antrag.", [30]),
        ("Nach § 100, 30, 60 und 90 Tage.", [30, 60, 90]),
        ("Nach § 10, 12,50 Euro im Monat.", [12.5]),
        ("Nach § 8-30 Prozent des Einkommens.", [30]),
        ("§ 10 – 30 Tage nach Antrag.", []),
        ("Nach Absatz (b) und 30 Tage nach dem Antrag.", [30]),
        ("Nach § 5 Abs. 2, 10-15 Prozent des Einkommens.", []),
        ("Nach § 51, 2,5 Stunden je Tag.", [2.5]),
        ("Nach § 5 und 6, 250 Euro im Monat.", [250]),
        ("Nach §§ 8, 9 und 100 € im Monat.", [100]),
        ("Nach Absatz 2 und 50 Euro im Monat.", [50]),
        ("Nach §§ 8, 9 und 10 gilt dies.", []),
        ("Nach §§ 10 bis 12 umgerechnet auf den Monat.", []),
        ("§§ 5, 13 und 14 Kinder erhalten.", []),
        # The numbers that a plural needs, before a subject or the name of a law.
        ("Nach den §§ 55 und 56 Jahre der Erziehung.", []),
        ("Nach den §§ 1601 und 55 Jahre der Erziehung.", []),
        ("Nach den §§ 5 und 6 € 50 im Monat.", [50]),
        ("Nach den §§ 5 und 6 EUR 50 im Monat.", [50]),
        ("Nach den §§ 1 und 2 Euro-Einführungsgesetz.", []),
        ("Nach §§ 22 und 27 bis 35 Kinder- und Jugendhilfegesetz.", []),
    ],
)
def test_german_citations_end_at_an_amount(source, amounts):
    assert _demanded(source, GERMAN) == set(amounts)


@pytest.mark.parametrize(
    "source",
    [
        "In den Fällen der Nummern 1 und 2 100 Euro.",
        "Regulations 5 and 6 100 euro.",
        "Kindergeld nach § 62 und 66 100 Euro im Monat.",
    ],
)
def test_the_last_number_of_a_list_does_not_join_the_amount(source):
    """The European reader groups `2 100 Euro`. Typed recall kept the 100 on main."""

    recall = sc.authoritative_numeric_recall_text(source)
    assert vp.extract_numeric_occurrences_from_text(recall) == [100]


@pytest.mark.parametrize(
    ("source", "citation"),
    [
        ("See 7 CFR section 273.9-7 days.", "section 273.9-"),
        ("Under section 1.32-7 days are allowed.", "section 1.32"),
    ],
)
def test_the_english_mask_takes_the_dash_only_with_an_amount(source, citation):
    match = sc._ENGLISH_LEGAL_CITATION.search(source)
    assert source[match.start() : citation_end(match)] == citation


def test_a_mask_without_an_amount_gives_the_text_of_main():
    source = "Under section 1.32-7 days are allowed."
    assert sc.authoritative_numeric_recall_text(source) == "Under -7 days are allowed."
    # What stays of a match keeps its place in the source.
    source_map = sc._NumericRecallSourceMap(list(range(len(source))))
    text = source_map.sub(sc._ENGLISH_LEGAL_CITATION, delete_citation, source)
    start = text.index("-7")
    assert source_map.source_span(start, start + 2) == (18, 20)


def test_a_dash_without_a_number_is_masked_as_before():
    match = vp._STRUCTURAL_SOURCE_CITATION_PREFIX_PATTERN.match("7 CFR 273.9-")
    assert blank_citation(match) == " " * len("7 CFR 273.9-")


@pytest.mark.parametrize(
    ("source", "number"),
    [
        ("Under part 206 and 213 hours worked above 40 count.", 213),
        ("Under parts 1613, 1641, and 206 hours worked above 40 count.", 206),
    ],
)
def test_an_unusual_citation_reads_like_one_with_an_amount(source, number):
    """The wrong demands that `docs/validator-checks.md` names."""

    assert _demanded(source, REGULATION) == {40, number}


@pytest.mark.parametrize("unit", ["seconds", "miles"])
def test_a_unit_that_is_not_listed_is_still_missed(unit):
    """The limit that `docs/validator-checks.md` names."""

    assert _demanded(f"Under chapter 51 and 30 {unit}.", REGULATION) == set()


PATTERNS = {
    "german": sc._GERMAN_LEGAL_CITATION,
    "english": sc._ENGLISH_LEGAL_CITATION,
    "code": vp._STRUCTURAL_SOURCE_CODE_CITATION_PATTERN,
    "reference": vp._SOURCE_REFERENCE_PATTERNS[0],
}


@pytest.mark.parametrize("pattern", PATTERNS.values(), ids=PATTERNS)
def test_only_an_amount_leaves_a_citation(pattern):
    """Without a unit every number stays. Before a rate or money it always leaves."""

    rng = random.Random(2945)
    names = ["§", "§§", "section", "Sections", "chapter", "parts", "7 CFR", "7 USC §"]
    numbers = ["5", "12", "273.9", "1.32-2", "45a", "3(b)", "1,000", "(c)"]
    joins = [", ", " and ", " or ", ", and ", " to ", " und ", " bis ", ",\n"]
    ends = ["", ".", " of this title", " apply", " shall", "; and"]
    left = 0
    for _ in range(4000):
        text = f"{rng.choice(names)} {rng.choice(numbers)}"
        for _further in range(rng.randint(0, 3)):
            text += rng.choice(joins) + rng.choice(numbers)
        plain = text + rng.choice(joins) + rng.choice(numbers) + rng.choice(ends)
        for match in pattern.finditer(plain):
            assert citation_end(match) == match.end(), plain
            assert blank_citation(match) == " " * len(match.group())
            assert delete_citation(match) == ""
        amount = text + rng.choice(joins)
        place = len(amount)
        amount += rng.choice(["5", "12", "2.5", "1,000"])
        amount += rng.choice([" percent", "%", " €", " million", " Prozent"])
        for match in pattern.finditer(amount + " are paid"):
            if match.start() < place < match.end():
                left += 1
                assert citation_end(match) <= place, amount
    assert left > 50


def _growth(pattern: re.Pattern[str], text) -> None:
    def work(size: int):
        source = text(size)
        return lowest_work(
            lambda: pattern.sub(blank_citation, source), lambda left: left
        )

    assert_linear_growth(work(500), work(8_000), input_ratio=16)


@pytest.mark.parametrize(
    "text",
    [
        lambda run: "sections 1" + ", 2" * run,
        lambda run: "§ 1" + ",1" * run,
        lambda run: "chapter 5" + " and 6" * run,
        lambda run: "chapter 5" + ", 6" * run + " days",
        lambda run: "7 CFR 1" + "-1" * run,
        lambda run: "chapter 5, 6" + " " * run + "x",
    ],
)
def test_a_long_citation_stays_linear(text):
    for pattern in PATTERNS.values():
        _growth(pattern, text)


@pytest.mark.parametrize("section", ["273.2(a)", "1395w--4(a)"])
def test_a_long_list_that_is_matched_piece_by_piece_stays_linear(section):
    pattern = vp._SOURCE_REFERENCE_PATTERNS[3]
    _growth(pattern, lambda run: f"See {section}" + f", {section}" * run)
