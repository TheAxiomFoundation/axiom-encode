"""In an amending text an old amount in brackets before the new one is deleted.

The New York State Register prints an amended rule so: `amended to read as follows:
... is [$1,062] $1,100`.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness.validator_pipeline import (
    extract_numbers_from_text,
    extract_typed_numeric_inventory_occurrences_from_text,
)

# From the proposed rule TDA-42-26-00001-EP, New York State Register, October 21, 2026.
AMENDED = "Subdivision (f) of section 387.12 is\namended to read as follows:\n"
RULE = (
    AMENDED
    + "The standard allowance for heating/cooling for SNAP applicant and recipient "
    "households residing in New York City is [$1,062]\n$1,100; for households residing "
    "in either Suffolk or Nassau Counties, it is\n[$988] $1,023; and for households "
    "residing in any other county of New\nYork State, it is [$877] $908."
)


def _inventory(text: str) -> list[float]:
    return [
        item.value
        for item in extract_typed_numeric_inventory_occurrences_from_text(text)
    ]


def test_the_rule_asks_for_the_new_amounts_only():
    before = _inventory(AMENDED)
    assert _inventory(RULE) == [*before, 1100.0, 1023.0, 908.0]
    # A rule file can't rest an amount on the deleted text either.
    assert not {1062.0, 988.0, 877.0} & extract_numbers_from_text(RULE)


@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("[$1,062.50] $1,100.75", [1100.75]),
        ("[$ 1,234,567] $ 1,300,000", [1300000.0]),
        # The old amount stands where no new amount follows directly.
        ("The limit is [$1,062].", [1062.0]),
        ("The limit is [$1,062] or $1,100.", [1062.0, 1100.0]),
        ("The limit is [$1,062] for 3.", [1062.0, 3.0]),
        # Without the dollar sign the bracket can hold two numbers.
        ("The limit is [1,062] 1,100.", [1062.0, 1100.0]),
        ("The limit is [1,062] $1,100.", [1062.0, 1100.0]),
        ("The limit is [$1,062] 1,100.", [1062.0, 1100.0]),
        # A second number, a letter or a formula in the bracket.
        ("[$1,062, $5] $1,100", [1062.0, 5.0, 1100.0]),
        ("[$1,062 + $5] $1,100", [1062.0, 5.0, 1100.0]),
        ("[$1,062 each] $1,100", [1062.0, 1100.0]),
    ],
)
def test_only_one_whole_amount_before_another_is_deleted(text, values):
    before = _inventory(AMENDED)
    assert _inventory(AMENDED + text) == [*before, *values]


@pytest.mark.parametrize(
    "text",
    [
        # Two rates in force, from an outside review.
        "Renewals use the bracketed rate. New claims use the other rate. "
        "[$1,062] $1,100",
        # The words of the amendment stand behind the amounts, or say something else.
        "The limit is [$1,062] $1,100. It is amended to read as follows: none.",
        "The page was amended. The limit is [$1,062] $1,100.",
    ],
)
def test_a_bracket_in_another_text_stays(text):
    assert _inventory(text) == [1062.0, 1100.0]
    assert {1062.0, 1100.0} <= extract_numbers_from_text(text)


RATES = "Renewals use the bracketed rate. New claims use the other rate."


@pytest.mark.parametrize(
    "opening",
    [
        "\nAppendix A\n",
        "\nSCHEDULE 2 of this part\n",
        "\nSection 4. ",
        " Section 4. ",
        "\n§ 387.13 ",
        "\nRenewal Rates\n",
        "\nRates for the State:\n",
        "\nRenewal rates\r\n",
        "\n1. Pay it.\nRates\n\n",
    ],
)
def test_the_words_of_an_amendment_hold_up_to_the_next_provision(opening):
    text = f"{AMENDED}The rate is $5.{opening}{RATES} [$1,062] $1,100"
    assert {1062.0, 1100.0} <= set(_inventory(text))
    assert 1062.0 in extract_numbers_from_text(text)


def test_a_heading_directly_above_the_bracket_ends_the_amendment():
    text = f"{AMENDED}The rate is $5.\nRenewal Rates\n[$1,062] $1,100"
    assert _inventory(text) == [5.0, 1062.0, 1100.0]


@pytest.mark.parametrize(
    "place", ["For New York City the", "In New York City", "For the"]
)
def test_the_words_of_an_amendment_hold_over_the_lines_of_a_provision(place):
    text = f"{AMENDED}The rate is $5.\n{place}\nrate is [$1,062]\n$1,100"
    assert 1062.0 not in _inventory(text)
    assert 1062.0 not in extract_numbers_from_text(text)


def test_only_the_last_words_of_an_amendment_count():
    text = f"{AMENDED}It is [$1,062] $1,100.\nAppendix A\n{RATES} [$1,163] $1,200\n"
    assert not {1062.0} & set(_inventory(text))
    assert {1163.0, 1200.0} <= set(_inventory(text))
    assert 1163.0 not in _inventory(
        text.replace("other rate.", "other rate. " + AMENDED)
    )


@pytest.mark.parametrize("text", ["sizes [1,2] $5", "sizes [10,20] $30"])
def test_a_list_in_brackets_stays(text):
    before = _inventory(AMENDED)
    assert len(_inventory(AMENDED + text)) == len(before) + 2
