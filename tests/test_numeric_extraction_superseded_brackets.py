"""An old amount in brackets directly before the new one is deleted text.

The New York State Register prints an amended rule so: `[$1,062] $1,100`.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness.validator_pipeline import (
    extract_numbers_from_text,
    extract_typed_numeric_inventory_occurrences_from_text,
)

# From the proposed rule TDA-42-26-00001-EP, New York State Register, October 21, 2026.
RULE = (
    "The standard allowance for heating/cooling for SNAP applicant and recipient "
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
    assert _inventory(RULE) == [1100.0, 1023.0, 908.0]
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
        # A second number, a letter or a formula in the bracket.
        ("[$1,062, $5] $1,100", [1062.0, 5.0, 1100.0]),
        ("[$1,062 + $5] $1,100", [1062.0, 5.0, 1100.0]),
        ("[$1,062 each] $1,100", [1062.0, 1100.0]),
    ],
)
def test_only_one_whole_amount_before_another_is_deleted(text, values):
    assert _inventory(text) == values


@pytest.mark.parametrize("text", ["sizes [1,2] $5", "sizes [10,20] $30"])
def test_a_list_in_brackets_stays(text):
    assert len(_inventory(text)) == 2
