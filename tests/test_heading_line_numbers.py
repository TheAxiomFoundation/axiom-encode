"""Numbers on a line that begins with "Part", "Chapter", "Schedule" or "Regulation".

They count as on any other line, unless the line is a heading: a module is asked
for them, and a rule may use them. A heading gives up the parts that its printed
form names (`_structural_heading_spans`): its label, a page head up to the page
number, the codes in its brackets, a year in a short title and the section or
paragraph number right behind the title. Any other number in a title counts too.
"""

from __future__ import annotations

import functools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness.source_completeness import (
    complete_source_numeric_recall_occurrences,
)
from axiom_encode.harness.validator_pipeline import (
    _structural_heading_spans,
    extract_numbers_from_text,
    extract_typed_numeric_inventory_occurrences_from_text,
    find_ungrounded_numeric_issues,
)
from tests.scaling import assert_linear_growth, lowest_work

PAGE = "us-zz/manual/benefits/page-7"


def _inventory(text: str, profile: str = "legacy") -> list[float]:
    return sorted(
        occurrence.value
        for occurrence in extract_typed_numeric_inventory_occurrences_from_text(
            text, profile=profile
        )
    )


def _demanded(text: str) -> list[float]:
    return sorted(
        occurrence.value
        for occurrence in complete_source_numeric_recall_occurrences(
            text,
            corpus_citation_path=PAGE,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text,
                profile="legacy",
            ),
        )
    )


@pytest.mark.parametrize(
    ("line", "numbers"),
    [
        ("Part-time trainees report 15 hours each week.", [15]),
        ("Part of the rent, $40, stays with the tenant.", [40]),
        ("Part D premiums of $36 are an expense.", [36]),
        ("Part D premium 36", [36]),
        ("Chapter 13 filers pay $75.", [75]),
        ("Regulation of the fee ends after 9 months.", [9]),
        ("Schedule the interview within 12 days.", [12]),
        ("part 4, an amount equal to 6 percent of the price", [0.06]),
        ("chapter, but not more than $2,300", [2300]),
        ("PART-TIME WORK: 18 HOURS", [18]),
        ("\u201cPart of the rent, $40, stays with the tenant.\u201d", [40]),
        # A number before a unit is no label.
        ("Schedule 14 days of training.", [14]),
        ("Part 6 hours", [6]),
        ("Part A, 45 days of care", [45]),
        ("Part 3 or 6 months", [6]),
        ("Part 1,600 dollars", [1600]),
        ("Schedule 10-day notice periods", [10]),
        ("Part 30 (thirty) days", [30, 30]),
        ("Part .25 of a unit", [0.25]),
        ("Schedule 2: 500", [500]),
        ("Part K50 for rent", [50]),
        ("Part 2, 18 and over", [18]),
        ("Schedule 2, 65 or older", [65]),
        ("Chapter: 3300 Sample Groups Program: QX 60 or over is exempt", [60]),
    ],
)
def test_a_line_of_text_keeps_its_numbers(line: str, numbers: list[float]) -> None:
    assert _inventory(line) == pytest.approx(numbers)
    assert _demanded(line) == pytest.approx(numbers)
    assert set(numbers) <= {round(x, 6) for x in extract_numbers_from_text(line)}


@pytest.mark.parametrize(
    "line",
    [
        # The label alone.
        "PART 273",
        "Chapter 4",
        "SCHEDULE P5",
        "Part IV",
        "Part B",
        "Chapter 10-B",
        "CHAPTER 67:46:04",
        "CHAPTER 67 : 46 : 15",
        "Chapter: 3600 Samples",
        "Chapter | 704",
        "REGULATION 14(6)(a)",
        # The label and a title, with every separator.
        "Chapter 2: Eligibility",
        "Chapter 2. Eligibility",
        "PART 273\u2014CERTIFICATION OF HOUSEHOLDS",
        "PART 2--GENERAL PROVISIONS",
        "SCHEDULE 1 Rates of tax",
        "Part III. Family support",
        "Chapter 182-513 Institutional care",
        "PART He-W 702 BENEFIT ISSUANCE",
        "CHAPTER M02 NONFINANCIAL REQUIREMENTS",
        "Schedule K-1 (Form 1065) Partner\u2019s share of income",
        "Regulation .07N adopted",
        "Regulation .07",
        "CHAPTER SEVEN: INCOME",
        "PART 2 Hours of work",
        "Schedule 5 or 5A to the Act",
        "Part 3, 4 and 5 apply.",
        # A year in the title.
        "Part IV Special rules for 2027",
        "Schedule 3 Council tax reduction scheme 2026/27",
        "Schedule 3 Council tax reduction scheme 2026-2027",
        "Part 1 \u2013 Investment expenses claimed on your 2025 return",
        "SCHEDULE C (Form 1040) 2025 Profit or loss from business",
        "Schedule 8812 (Form 1040) 2025 Page 2",
        # Chapters and categories in brackets.
        "Part 1 (Chapters 100 through 900) | Part 2 (Chapters 1000 through 1900)",
        "CHAPTER 206 MEDICAID (CATEGORIES 006, 017, 037 and 086)",
        # A page head, and a paragraph number with its dash.
        "Chapter 660-2-4 Human Resources Supp. 3/31/95 4-56",
        "Chapter: 3300 Sample Groups Program: QX 6",
        "Chapter: 4100 Sample Money Program: QX, ZB 14",
        "CHAPTER 7 Capital 63.\u2014 Calculation of capital",
        "PART 11 Students CHAPTER 1 General 73.\u2014 Interpretation",
        "Chapter 4 Household Factors 4 . 2 H O U S I N G",
        "Chapter 12 Income 12.3 Earned Income",
    ],
)
def test_a_heading_asks_for_no_number(line: str) -> None:
    assert _inventory(line) == []
    assert _inventory(f"The rule.\n{line}\nThe next rule.") == []


@pytest.mark.parametrize(
    ("line", "numbers"),
    [
        ("Part 2 Adults aged 65 or over", [65]),
        ("PART 3 RESOURCE LIMIT $2,250", [2250]),
        ("Part B Resource limit (2000)", [2000]),
        ("Part 6 Income from 2000 to 3000", [3000]),
        ("Part 3 Payment for 2000 dollars", [2000]),
        ("Part 4 The limit is set for 2027. It applies to all", [2027]),
        ("Part 3 Training in 2000 hours", [2000]),
        ("Schedule H 1950 per month", [1950]),
        ("Part 3 Fee CHF 15.\u2014 for adults", [15]),
        # Only the chapter's own number makes a section number.
        ("Chapter 4 Household Factors 3.5 Weights", [3.5]),
        ("Chapter 4 Tax Rate 4.5 Percent", [0.045]),
        ("Chapter 5. Overpayments 18", [18]),
        ("CHAPTER TWO: INCOME LIMIT OF $500", [500]),
        ("Schedule 2 Fees for 2027 | $30", [30, 2027]),
    ],
)
def test_other_numbers_in_a_title_count(line: str, numbers: list[float]) -> None:
    assert _inventory(line) == pytest.approx(numbers)


@pytest.mark.parametrize(
    ("line", "numbers"),
    [
        (
            "Chapter: 3300 Sample Groups Program: QX 6 groups with less than $25 "
            "in assets qualify.",
            [25],
        ),
        (
            "Chapter: 0900 Sample Steps Program: QX, ZB 9 0940.0105 Time "
            "Limits (QX) Decide by the 45th day. See passage 0910.0402.",
            [45],
        ),
        (
            "Chapter: 5200 Sample Terms Program: ZB 38 member\u2019s needs "
            "are met for 14 days.",
            [14],
        ),
        # Without its page number the head ends at the program codes.
        ("Chapter: 6600 Sample Pay Program: QX 30 days after the notice", [30]),
        ("PART 5 The components 18.\u2014(1) The component is \u00a337.95.", [37.95]),
        ("Part 1 (Chapters 100 to 900) covers 60 days.", [60]),
    ],
)
def test_text_behind_a_heading_keeps_its_numbers(
    line: str, numbers: list[float]
) -> None:
    assert _inventory(line) == numbers
    assert _demanded(line) == numbers


NAMES = [
    ("pays the fee in Form 1,040.", []),
    ("applies under Ordinance Nos. 12,345.", []),
    ("follows 100 Stat. 2,085.", []),
    ("is on page 1,234 of the book.", []),
    ("has the code abcUSD 45.", []),
    # What goes on a page or a form is an amount, and so is a number with a unit.
    ("asks you to enter on this page 3,500 if you are blind.", [3_500]),
    ("asks you to enter on this Form 2,000 if single.", [2_000]),
    ("in ordinance no. 1,200 persons are named.", [1_200]),
    ("costs CHF 45 for a page.", [45]),
    ("exempts income over 50,000.", [50_000]),
]


@pytest.mark.parametrize("start", ["Part B", "Chapter 7", "Part-time work"])
@pytest.mark.parametrize(("words", "numbers"), NAMES)
def test_a_number_that_only_names_something_stays_out(
    start: str, words: str, numbers: list[float]
) -> None:
    assert _demanded(f"{start} {words}") == numbers
    assert _inventory(f"{start} {words}") == numbers


_MODULE = """format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: us-zz/manual/benefits/page-7
rules:
  - name: printed_amount
    kind: parameter
    dtype: Decimal
    versions:
      - effective_from: '2026-07-01'
        formula: {value}
"""


@pytest.mark.parametrize(
    ("line", "text_numbers", "heading_numbers"),
    [
        (
            "Chapter: 7700 Sample Work Program: QX 28 3. people who retire under the "
            "age of 58, take a job of 95 hours/month or earn at least $640 monthly",
            [58, 95, 640],
            [7700, 28],
        ),
        (
            "Chapter: 0500 Sample Cases Program: QX 8 2. If the papers arrive after "
            "the 25th day but by the 55th day, approve the case.",
            [25, 55],
            [500, 8],
        ),
        (
            "Chapter: 8100 Sample Homes Program: QX 7 households, except for under "
            "$15 cash cases, are in the first group.",
            [15],
            [8100, 7],
        ),
        (
            "Chapter 6 Household Factors 6 . 5 H O U S I N G A person who stays for "
            "45 days lives there.",
            [45],
            [6, 5],
        ),
        ("Part-time trainees report 15 hours each week.", [15], []),
        ("Part D premiums of $36 are an expense.", [36], []),
    ],
)
def test_a_number_that_is_asked_for_can_be_used(
    line: str, text_numbers: list[int], heading_numbers: list[int]
) -> None:
    asked = _demanded(line)

    assert set(text_numbers) <= set(asked)
    assert not set(heading_numbers) & set(asked)
    for value in text_numbers:
        module = _MODULE.format(value=value)
        assert find_ungrounded_numeric_issues(module, source_text=line) == []
    for value in heading_numbers:
        module = _MODULE.format(value=value)
        assert find_ungrounded_numeric_issues(module, source_text=line) != []


def test_the_danish_reading_does_the_same() -> None:
    assert _inventory("PART 3", "da-DK") == []
    assert _inventory("Part 3 og 42 kr.", "da-DK") == [42]
    assert _inventory("Part of 42 kr.", "da-DK") == [42]
    assert _inventory("Part B: Form 1,040", "da-DK") == []


def test_the_numbers_keep_their_places() -> None:
    text = "The rule.\n  \u201cChapter: 3300 Groups Program: QX 6 Pay $25 for 14 days.\u201d"
    found = extract_typed_numeric_inventory_occurrences_from_text(text)

    assert [text[item.start : item.end] for item in found] == ["25", "14"]


_WORDS = st.sampled_from(["Part", "PART", "Chapter", "Schedule", "Regulation", "part"])
_LABELS = st.sampled_from(
    [
        "7",
        "273",
        "10-B",
        "182-513",
        "5.3",
        "67:46:04",
        "IV",
        "B",
        "K-1",
        "M02",
        "He-W 702",
    ]
)
_TITLES = st.sampled_from(
    ["", " Eligibility", ": Income and assets", ". General rules", " \u2014 Payment"]
)


@settings(max_examples=100, deadline=None)
@given(_WORDS, _LABELS, _TITLES, st.integers(min_value=101, max_value=989))
def test_an_amount_behind_any_heading_counts(
    word: str, label: str, title: str, amount: int
) -> None:
    heading = f"{word} {label}{title}"

    assert _inventory(heading) == []
    assert _inventory(f"{heading} The fee is ${amount}.") == [amount]
    assert _inventory(f"{heading} ${amount}") == [amount]


@settings(max_examples=100, deadline=None)
@given(_WORDS, st.integers(min_value=2, max_value=989))
def test_a_line_without_a_label_reads_as_any_other_line(word: str, amount: int) -> None:
    line = f"{word} of the fee is ${amount} for {amount} days"

    assert _structural_heading_spans(line) == []
    assert _inventory(line) == _inventory(f"Some {line}")


@pytest.mark.parametrize(
    "line",
    [
        lambda run: f"Part{run}x",
        lambda run: f"Part 3{run},{run}x",
        lambda run: f"Chapter: 3300 A{run}x",
        lambda run: f"Part 3 {'Title ' * len(run)}x 2027",
    ],
)
def test_a_long_run_takes_linear_work(line) -> None:
    def work(size: int):
        text = line(" " * size)
        spans = _structural_heading_spans(text)

        def check(found):
            assert found == [spans] * 4

        return lowest_work(
            lambda: [_structural_heading_spans(text) for _ in range(4)], check
        )

    assert_linear_growth(work(1_000), work(16_000), input_ratio=16)
