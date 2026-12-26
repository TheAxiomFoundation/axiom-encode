"""Masked text that is read again does not lose a rate or an amount (#2338).

The quoted words are those of the issue. The words around them are made up,
because the corpus is not stored here. They rebuild the two ways in which a
deleted label changed the reading: the rest of the line opens like a heading,
or its first number opens like a row label.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import NumericOccurrence
from tests.test_numeric_recall_closed_forms import (
    INVENTORY,
    _demanded,
    _module,
    _parameter,
)

FIXTURES = Path(__file__).parent / "fixtures"
MASSACHUSETTS = "us-ma/statute/62/4/block-2"


def _analysis(source: str, citation: str) -> sc.CompleteSourceUnitAnalysis:
    """Typed recall for a module that names nothing."""

    return sc.analyze_complete_source_unit(
        _module(),
        source,
        corpus_citation_path=citation,
        test_cases=None,
        extract_numeric_occurrences=INVENTORY,
        extract_named_scalars=lambda _content: [],
        numeric_value_is_grounded=lambda _value, _occurrences: False,
    )


def _naming(*amounts: float) -> str:
    return _module(
        *({**_parameter(repr(a)), "name": f"amount_{i}"} for i, a in enumerate(amounts))
    )


THE_WORDS_OF_THE_ISSUE = [
    (
        "us/statute/7/2028/e",
        "(1) Schedule.—The Secretary shall withhold, for each fiscal year, the "
        "distribution of more than 20 percent of the grant.",
        [0.2],
    ),
    (
        MASSACHUSETTS,
        "(b) Part B taxable income shall be taxed at the rate of 5.3 per cent.",
        [0.053],
    ),
    (
        MASSACHUSETTS,
        "(c) Part C income over $50,000,000 is taxed for 5 years.",
        [5, 50_000_000],
    ),
    (
        "us-nj/regulation/njac-10-90/10-90-3.3",
        "1. Part-time earnings count when total income exceeds 130 percent of the "
        "standard.",
        [1.3],
    ),
    (
        "us-hi/statute/235-71.5",
        "The tax is the sum of the taxes below, plus\n(B) 4 per cent of the excess of: "
        "the net capital gain.",
        [0.04],
    ),
    (
        "us-wi/statute/71.07",
        "1. Schedule: employees who work at least 2,080 hours per year.",
        [2080],
    ),
    (
        "us/rulemaking/federal-register/2026-07-28/2026-15181",
        "(i) 10 percent tariff rate: the articles below.",
        [0.1],
    ),
    (
        "us/statute/12/1464/d",
        "(2) Schedule: the agency acts not later than 30 days after the notice.",
        [30],
    ),
    (
        "us/statute/42/4822/d/3",
        "(3) Schedule: the rule ends on the expiration of 5 years after the notice.",
        [5],
    ),
    (
        "us-wv/manual/bfa/income-maintenance-manual/page-1146",
        "3. 30 Days: the worker closes the case.",
        [30],
    ),
    (
        "us-la/statute/47:6028",
        "(1) Schedule: an employee works at least twenty hours per week.",
        [20],
    ),
    (
        "us/regulation/42/433/116",
        "Under § 433.116, 75 percent FFP is available.",
        [0.75],
    ),
]


@pytest.mark.parametrize(("citation", "source", "amounts"), THE_WORDS_OF_THE_ISSUE)
def test_the_amounts_of_the_issue_are_asked_for(citation, source, amounts):
    # `_demanded` also checks that both gates of the number check agree.
    assert sorted(_demanded(source, citation)) == pytest.approx(amounts)
    assert _demanded(source, citation, _naming(*amounts)) == set()
    assert sorted(_demanded(source, citation, _naming(*amounts[1:]))) == (
        pytest.approx(amounts[:1])
    )


def test_a_number_that_shares_the_next_unit_is_asked_for():
    source = (
        "(b) Part B income is exempt for 30 or 60 days in a unit of 1, 2, or 3 persons."
    )
    assert _demanded(source, MASSACHUSETTS) == {1, 2, 3, 30, 60}


@pytest.mark.parametrize(
    ("words", "amount"),
    [
        # One for each kind of word that calls a number a quantity.
        ("income over 50,000 is exempt.", 50_000),
        ("covers 3 students.", 3),
        ("has a 30-day period.", 30),
        ("lasts 30\ndays.", 30),
        ("costs CHF 45 a day.", 45),
        ("pays ten percent.", 0.1),
    ],
)
def test_the_words_at_a_number_call_it_a_quantity(words, amount):
    # Control: passes on main too.
    assert _demanded(f"(b) Part B {words}", MASSACHUSETTS) == {amount}


THRESHOLD = "(b) Part B applies in a county with a population of {} or more."


@pytest.mark.parametrize(
    ("number", "amount"),
    [
        ("one million", 1_000_000),
        ("two thousand", 2_000),
        ("three hundred thousand", 300_000),
        ("1 million", 1_000_000),
    ],
)
def test_a_scale_word_inside_the_number_calls_it_a_quantity(number, amount):
    # Control: passes on main too.
    source = THRESHOLD.format(number)
    assert _demanded(source, "us-ma/statute/62/4/block-2") == {amount}


@pytest.mark.parametrize(
    ("words", "amount"),
    [
        (". Enter on this form 2,000 if married filing jointly.", 2_000),
        (" requires the contractor to form 1,200 new training groups.", 1_200),
        (". Enter on this Form 2,000 if married.", 2_000),
        (". Enter on the Form 2,000 if married.", 2_000),
        (". Enter on that Form 2,000 if married.", 2_000),
        (". Enter on a Form 2,000 if married.", 2_000),
        (" allows a county To Form 1,200 groups.", 1_200),
        (". Enter on the form 2,000 if married.", 2_000),
        (". Enter on each form 2,000 if married.", 2_000),
        (" uses the Platform 1,500 times.", 1_500),
    ],
)
def test_a_number_that_goes_on_a_form_does_not_name_it(words, amount):
    # Control: passes on main too.
    assert _demanded(f"(b) Part B{words}", MASSACHUSETTS) == {amount}


@pytest.mark.parametrize(
    ("words", "asked"),
    [
        # The name is read in the eight characters before the number.
        ("is on page    1,234.", ()),
        ("is on page     1,234.", (1_234,)),  # control
    ],
)
def test_a_name_far_from_the_number_does_not_name_it(words, asked):
    analysis = _analysis(f"(b) Part B {words}", MASSACHUSETTS)
    assert analysis.source_numeric_occurrence_values == asked


@pytest.mark.parametrize(
    ("words", "quantity"),
    [
        ("in Schedule 1,040", False),
        ("in Forms 1,040", False),
        # The rest are controls: main calls each of them a quantity.
        ("in schedule 1,040", True),
        ("on the Schedule 1,040", True),
        ("on\n            this\n            Form 1,040", True),
        ("under a LandForm 1,040", True),
    ],
)
def test_which_words_make_a_number_the_name_of_a_form(words, quantity):
    number = SimpleNamespace(
        start=len(words) - 5, end=len(words), has_rate_context=False
    )
    assert sc._states_a_quantity(words, number) is quantity


@pytest.mark.parametrize(
    ("instruction", "amounts"),
    [
        ("Enter on this page 3,500 if you are blind.", {3_500}),
        (
            "Write on the back of this page 1,000 if you are single or 2,000 if married.",
            {1_000, 2_000},
        ),
        (
            "Enter on each Form 2,000 or the amount on line 7, whichever is less.",
            {2_000},
        ),
        ("Enter on your Form 2,000 if single.", {2_000}),
        ("Enter on the first page 2,000 if single.", {2_000}),
        ("Enter on the preceding page 2,000 if single.", {2_000}),
        ("Enter on the second Form 2,000 if single.", {2_000}),
    ],
)
def test_amounts_entered_on_pages_and_forms(instruction, amounts):
    assert _demanded(f"(b) Part B. {instruction}", MASSACHUSETTS) == amounts


@pytest.mark.parametrize("spaces", [31, 32])  # 31 is a control on the old head.
def test_spacing_after_form_keeps_the_amount(spaces):
    source = f"(b) Part B. Enter on this Form{' ' * spaces}2,000 if married."
    assert _demanded(source, MASSACHUSETTS) == {2_000}


@pytest.mark.parametrize("label", ["page", "Form"])
@pytest.mark.parametrize(
    "word",
    "this that the a an each every any your our their its both either 2nd twenty-first".split(),
)
def test_word_before_label_across_whitespace(word, label):
    text = f"on {word}\t{' ' * 45}{label} 2,000"
    number = SimpleNamespace(start=len(text) - 5, end=len(text))
    assert sc._states_a_quantity(text, number)


def test_a_counted_noun_wins_over_the_name_before_the_number():
    # Control: passes on main too.
    # A limit: `for each` calls the 1,040 a quantity.
    source = (
        "(b) Part B. If eligible, enter the amount from Form 1,040 for each dependent."
    )
    assert _demanded(source, MASSACHUSETTS) == {1_040}


@pytest.mark.parametrize(
    "words",
    [
        "pays the fee in Form 1,040.",
        "refers to the instructions in Form 2,106.",  # control on the old head
        "pays the fee in Forms 1,040.",
        "pays the fee in Form No. 1,040.",
        "pays the fee in Schedule 1,040.",  # control: main drops it too
        "applies under Ordinance Nos. 12,345.",
        "is on pages 1,234.",
        "applies under Executive Order No. 14,028.",
        "applies under Ordinance No. 12,345.",
        "follows 100 Stat. 2,085.",
        "is on page 1,234 of volume 12.",
        "has the code abcUSD 45.",  # control
    ],
)
def test_a_number_that_only_names_something_does_not_come_back(words):
    analysis = _analysis(f"(b) Part B {words}", MASSACHUSETTS)
    assert analysis.source_numeric_occurrence_values == ()


def test_hidden_preface_year_stays_exempt(monkeypatch):
    source = "For taxable years beginning after December 31, 2024, pay $50."
    # The tokenizer normally drops this date before hidden quantities are read.
    start = source.index("2024")
    year = NumericOccurrence(2024, start, start + 4, "2024", has_temporal_context=True)
    monkeypatch.setattr(
        sc, "_quantities_that_the_recall_text_hides", lambda *args, **kwargs: (year,)
    )
    assert _analysis(source, MASSACHUSETTS).source_numeric_occurrence_values == (50,)


def test_a_number_that_the_recall_text_shows_is_asked_for_once():
    # Control: passes on main too.
    analysis = _analysis("(b) The plan pays 3 persons for 30 days.", MASSACHUSETTS)
    assert sorted(analysis.source_numeric_occurrence_values) == [3, 30]


def test_a_number_of_a_worked_example_does_not_come_back():
    # Control: passes on main too.
    source = (
        "1\nThe authority must pay $41.\nExample\nSection 5 Part 9 pays 61 dollars.\n"
    )
    analysis = _analysis(source, "nz/statute/act/2007/97/ml/3")
    assert 61 not in analysis.source_numeric_occurrence_values


def test_the_number_is_located_for_the_repair():
    source = "(b) Part B income shall be taxed at the rate of 5.3 per cent."
    (issue,) = [
        issue
        for issue in _analysis(source, MASSACHUSETTS).issues
        if "[complete-source-unit:numeric-recall]" in issue
    ]
    assert "taxed at the rate of 5.3 per cent" in issue


@pytest.mark.parametrize(
    "source",
    [
        # A label that only the masked text shows: `Page 2 of 2` stands before it.
        "Page 2 of 2 Table 3: Gross Monthly Income Limit",
        # A heading and a row label keep their reading, also behind a label.
        "(b) Part 5 Schedule 7",
        "(b) 4 Rules of the program: who may apply",
        "(b) Part B applies under section 5.",
        "(b) Part 5 and 6 Schedule 7 and 8",
        # Three capital letters before a number are no currency.
        "Article 132, CIR 92 (revenus)",
    ],
)
def test_a_label_is_still_not_asked_for(source):
    analysis = _analysis(source, "us/guidance/agency/memo/page-2")
    assert analysis.source_numeric_occurrence_values == ()


def test_the_income_standards_page_asks_for_its_table_number_nowhere():
    page = "source_completeness/fns_snap_fy2026_income_standards_page_2.txt"
    source = (FIXTURES / page).read_text()
    assert "Page 2 of 2 Table 3: Gross Monthly" in " ".join(source.split())
    values = _analysis(
        source, "us/guidance/usda/fns/snap-fy2026/page-2"
    ).source_numeric_occurrence_values
    # The only 3 is the row of the household of three.
    assert values.count(3) == 1
