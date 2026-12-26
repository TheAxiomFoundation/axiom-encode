"""A word in capitals before a number names a document, but not before a row of a table.

`HB 1234` is the number of a bill. `MPW 2607 3535 4463` is the row of a program with
its limits for one, two and three people: the first number is an amount too.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
)

READERS = (
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
)


def _values(reader, text: str, profile: str) -> list[float]:
    return [occurrence.value for occurrence in reader(text, profile=profile)]


@pytest.mark.parametrize("profile", ["legacy", "en-US"])
@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("196% MPW 2607 3535 4463", [1.96, 2607, 3535, 4463]),
        ("185% TMA 2461\t3337 4213 5090", [1.85, 2461, 3337, 4213, 5090]),
        ("MAF 1,330 1,803 2,277.50 a month", [1330, 1803, 2277.5]),
    ],
)
def test_the_first_amount_of_a_row_is_read(reader, profile, text, values):
    assert _values(reader, text, profile) == values


@pytest.mark.parametrize("profile", ["legacy", "en-US"])
@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("as provided in HB 1234", 1234),
        ("see HS 322 for the rate", 322),
        ("HB 1234 and 5 members", 1234),
        ("HB 1234 5 members", 1234),
        ("under KRS 21.525, 61.565, 61.702", 21.525),
        ("as defined in FNS 212.02. 3. 40 quarters", 212.02),
        ("limits of FFY 2026 2027 2028", 2026),
    ],
)
def test_a_document_number_or_a_year_is_not_read(reader, profile, text, hidden):
    assert hidden not in _values(reader, text, profile)


def test_a_number_behind_the_document_number_is_read():
    for text in ("HB 1234 and 5 members", "HB 1234 5 members"):
        assert 5 in _values(READERS[0], text, "legacy")
