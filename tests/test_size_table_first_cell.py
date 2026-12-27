"""The first amount of a table row behind a word in capitals.

`MPW 2607 3535 4463` looks like a document number and two amounts. It is a row of
three amounts where the table shows it: a head with the sizes between bars above,
as many numbers in the row as the head has columns, and another such row whose
first number stands behind other words. Any other line is read as before.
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
    _size_table_cells_behind_capitals,
    extract_numbers_from_text,
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.scaling import assert_linear_growth, lowest_work

HEAD = " | 1 | 2 | 3 | Add’l"
CHILDREN = "194% MIC-N <1 2581 3499 4417 919"
PREGNANCY = "196% MPW 2607 3535 4463 928"


def _page(*lines: str) -> str:
    return "\n".join(("Effective: APRIL 1, 2026", "", *lines, "", "REVISED 4/1/2026"))


def _read(text: str) -> list[float]:
    """What the reader finds; recall has to ask for the same numbers."""

    reader = functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )
    found = [occurrence.value for occurrence in reader(text)]
    asked = [
        occurrence.value
        for occurrence in complete_source_numeric_recall_occurrences(
            text,
            corpus_citation_path="us-zz/manual/medicaid/limits",
            extract_numeric_occurrences=reader,
        )
    ]
    assert sorted(asked) == sorted(found)
    return found


@pytest.mark.parametrize(
    ("row", "amounts"),
    [
        (PREGNANCY, [2607, 3535, 4463, 928]),
        ("185% TMA 2,461 3,337 4,212 876", [2461, 3337, 4212, 876]),
        ("SSI 66.50 90.17 113.83 22.92", [66.5, 90.17, 113.83, 22.92]),
        ("Pregnancy, MPW\t2607\t3535\t4463\t928", [2607, 3535, 4463, 928]),
    ],
)
@pytest.mark.parametrize("first", [True, False])
def test_the_first_cell_of_a_row_counts(
    row: str, amounts: list[float], first: bool
) -> None:
    rows = (row, CHILDREN) if first else (CHILDREN, row)
    found = _read(_page(HEAD, *rows))

    assert [value for value in found if value in amounts] == amounts
    assert amounts[0] in extract_numbers_from_text(_page(HEAD, *rows))


@pytest.mark.parametrize(
    "head",
    [
        "| 1 | 2 | 3 | Each additional",
        "Family size | 1 | 2 | 3 | Add’l |",
        "|1|2|3|4|",
        "1 | 2 | 3 | 4",
    ],
)
def test_the_printed_heads(head: str) -> None:
    assert 2607 in _read(_page(head, CHILDREN, PREGNANCY))


@pytest.mark.parametrize(
    "lines",
    [
        # No head, a head in other words, or one that leaves a size out.
        (CHILDREN, PREGNANCY),
        ("Family size 1 2 3 Add’l", CHILDREN, PREGNANCY),
        ("| 1 | 2 | 4 | Add’l", CHILDREN, PREGNANCY),
        ("| 2024 | 2025 | 2026 | Add’l", CHILDREN, PREGNANCY),
        # The head has a column more, or one less, than the rows.
        (" | 1 | 2 | 3 | 4 | Add’l", CHILDREN, PREGNANCY),
        (" | 1 | 2 | 3", CHILDREN, PREGNANCY),
        # Only this one row fits.
        (HEAD, PREGNANCY),
        (HEAD, "194% MIC-N <1 2581 3499 4417", PREGNANCY),
        # Every other row that fits has a number behind capitals, too.
        (HEAD, PREGNANCY, "185% TMA 2461 3337 4212 876"),
        # An empty line ends the table.
        (HEAD, CHILDREN, "", PREGNANCY),
        # Text behind the row.
        (HEAD, CHILDREN, f"{PREGNANCY} a month"),
    ],
)
def test_without_the_table_the_line_is_read_as_before(lines: tuple[str, ...]) -> None:
    text = _page(*lines)

    assert _size_table_cells_behind_capitals(text) == frozenset()
    assert 2607 not in _read(text)


@pytest.mark.parametrize(
    ("line", "hidden"),
    [
        ("Form SSA 1099 300 450", 1099),
        ("RFB 255 1200 1550", 255),
        ("ROW 7 300 400", 7),
        ("SIZE 1 1200 1550", 1),
        ("FFY 2026 100 200", 2026),
        ("HB 1234, 1235, 1236", 1234),
        ("HB 1234 section 9 18 21", 1234),
    ],
)
def test_a_number_that_names_the_row_stays_out(line: str, hidden: float) -> None:
    amounts = "Other cases 1100 1300"
    assert hidden not in _read(_page(amounts, line, amounts))
    for lines in (
        # Two amounts under two or more sizes: the label isn't one of the cells.
        ("| 1 | 2", amounts, line, amounts),
        ("| 1 | 2 | 3 | Add’l", amounts, line, amounts),
        # A column of years or form numbers, under a head that counts it.
        ("| 1 | 2 | 3", line, line, amounts),
        # An amount in grouped digits.
        ("| 1 | 2 | 3", "Other cases 900 1100 1300", "MPW 1 250 350 €"),
    ):
        assert _size_table_cells_behind_capitals(_page(*lines)) == frozenset()


def test_each_table_stands_for_itself() -> None:
    first = (HEAD, CHILDREN, PREGNANCY)
    second = (" | 1 | 2 | 3", "MAF 434 569 667", "Disregard 66 90 113")
    page = _page(*first, "", *second, "", "MAF 435 570 668")
    found = _read(page)

    assert {2607, 434} <= set(found)
    assert 435 not in found


@settings(max_examples=60, deadline=None)
@given(
    label=st.sampled_from(["MPW", "196% MPW", "TMA", "Group SSI"]),
    rows=st.lists(
        st.lists(st.integers(100, 99_999), min_size=5, max_size=5),
        min_size=2,
        max_size=4,
    ),
    grouped=st.booleans(),
)
def test_every_cell_of_the_table_is_read(
    label: str, rows: list[list[int]], grouped: bool
) -> None:
    def line(name: str, cells: list[int]) -> str:
        return " ".join(
            (name, *(f"{cell:,}" if grouped else str(cell) for cell in cells))
        )

    page = _page(
        " | 1 | 2 | 3 | 4 | Add’l",
        line("Expansion", rows[0]),
        *(line(label, cells) for cells in rows[1:]),
    )
    found = _read(page)

    for cell in (cell for cells in rows for cell in cells):
        assert cell in found


@pytest.mark.parametrize(
    "page",
    [
        lambda size: "\n".join((HEAD, *([PREGNANCY] * size), CHILDREN)),
        lambda size: "\n".join((HEAD, "MPW " + "2607 " * size)),
        lambda size: "| 1 " * size,
        lambda size: "\n".join([HEAD] * size),
    ],
)
def test_a_long_page_takes_linear_work(page) -> None:
    def work(size: int):
        text = page(size)
        return lowest_work(
            lambda: _size_table_cells_behind_capitals(text),
            lambda found: isinstance(found, frozenset),
        )

    assert_linear_growth(work(100), work(1_600), input_ratio=16)
