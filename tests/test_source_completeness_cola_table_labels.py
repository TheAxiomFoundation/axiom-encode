"""USDA jurisdiction tables: label shapes beyond the #2012 column label.

The FY2027 SNAP cost-of-living memo flattens four more table shapes that
numeric recall and the formula-branch check misread:

* a row label `48 States and D.C. $217 ...` under an `Area` caption, with
  sibling rows for the closed jurisdiction set (Alaska, Hawaii, Guam, Virgin
  Islands);
* a table title `... for 48 States and D.C.` directly before the `Household
  Size` caption and the column label that the #2012 rule masks;
* the header `Area 1-2 3 4 5 6+ 48 States`, where `6+` is the last range label,
  not addition;
* the row label `1 – 2 $25 $36 ...` under a `Household Size` caption and
  jurisdiction columns, where the spaced dash is a range, not subtraction.

The label's `48` leaves both gates (typed numeric recall and the positional
occurrence view of #2336); every amount stays demanded. All windows are a
few words of the public USDA memo or synthetic.
"""

from __future__ import annotations

import re

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.coverage_index import format_coverage_index
from tests.test_evals_complete_source_occurrence_text import (
    _recall_values,
    _scalar_module,
    _typed_unnamed,
)

PAGE = "us/guidance/usda/fns/snap-fy2027-cola/page-6"

MASKED = (
    # (a) row label under `Area`, first cell an amount, two or more siblings.
    "Area Maximum Amount 48 States and D.C. $769 Alaska $1,229 Hawaii $1,036",
    "Area Reporting Requirement Threshold 48 States and D.C. $150 Alaska $150 "
    "Hawaii $150 Guam $150 Virgin Islands $150",
    "Household Size Household Size Area 1-2 3 4 5 6+ 48 States and D.C. $217 "
    "$217 $229 Alaska $371 $371 $371 Hawaii $306 $306 $306",
    "Area Household Size 1 -2 3 4 5 6+ 48 States and DC $198 $198 Alaska $338 "
    "$338 Guam $435 $435",
    # The `Area` caption 199 characters before the label's start: in the window.
    "Area " + "x" * 193 + " 48 States and D.C. $5 Alaska $6 Hawaii $7",
    # (b) table title before the masked column label.
    "Maximum SNAP Allotments for 48 States and D.C. Household Size 48 States "
    "and D.C. 1 $306 2 $562",
)

DEMANDED = (
    # Not a jurisdiction-set label.
    "Area Maximum Amount 48 months $769 Alaska $1,229 Hawaii $1,036",
    "Area Maximum Amount 48 hours $769 Alaska $1,229 Hawaii $1,036",
    "Area Maximum Amount $48 Alaska $1,229 Hawaii $1,036",
    "Area 48 contiguous States $769 Alaska $1,229 Hawaii $1,036",
    # A rule about the 48 States in running prose: no `Area` caption.
    "The 48 States and D.C. must pay $769. Alaska $1,229 Hawaii $1,036",
    # A lone row: one sibling only.
    "Area Maximum Amount 48 States and D.C. $769 Alaska $1,229",
    # Siblings named without their own amounts are not rows.
    "Area Maximum Amount 48 States and D.C. $769 Alaska and Hawaii follow later.",
    # No amount directly after the label.
    "Area Maximum Amount 48 States and D.C. pay 769. Alaska $1,229 Hawaii $1,036",
    # A currency sign between caption and label: not the first row.
    "Area Maximum Amount $5 48 States and D.C. $769 Alaska $1,229 Hawaii $1,036",
    # Siblings outside the closed jurisdiction set.
    "Area Maximum Amount 48 States and D.C. $5 Texas $6 Ohio $7",
    # The same sibling twice is one sibling.
    "Area Maximum Amount 48 States and D.C. $5 Alaska $6 Alaska $7",
    # A lower-case `area` in prose is not the table caption.
    "In each area 48 States and D.C. $5 Alaska $6 Hawaii $7",
    # The `Area` caption 202 and 219 characters before the label's start.
    "Area " + "x" * 196 + " 48 States and D.C. $5 Alaska $6 Hawaii $7",
    "Area " + "x" * 213 + " 48 States and D.C. $5 Alaska $6 Hawaii $7",
    # Another caption word.
    "Region Maximum Amount 48 States and D.C. $5 Alaska $6 Hawaii $7",
    # The `Area` caption more than 200 characters back.
    "Area " + "x " * 110 + "48 States and D.C. $5 Alaska $6 Hawaii $7",
    # Siblings more than 400 characters after the label.
    "Area Maximum Amount 48 States and D.C. $5 " + "x " * 210 + "Alaska $6 Hawaii $7",
    # Words between the title and the `Household Size` caption.
    "Maximum SNAP Allotments for 48 States and D.C. are listed Household Size 48 "
    "States and D.C. 1 $306 2 $562",
    # A title not followed by the masked column label.
    "Maximum SNAP Allotments for 48 States and D.C. Household Size 1 $306",
    "Maximum SNAP Allotments for 48 States and D.C. are $306 per person.",
)


@pytest.mark.parametrize("window", MASKED)
def test_label_48_leaves_both_gates(window):
    assert 48.0 not in _recall_values(window, PAGE)
    assert 48.0 not in _typed_unnamed(_scalar_module(PAGE, None), window, PAGE)


@pytest.mark.parametrize("window", DEMANDED)
def test_other_48_stays_demanded_by_both_gates(window):
    assert 48.0 in _recall_values(window, PAGE)
    assert 48.0 in _typed_unnamed(_scalar_module(PAGE, None), window, PAGE)


def test_amounts_of_a_masked_row_stay_demanded():
    window = MASKED[1]
    assert _recall_values(window, PAGE) == [150.0] * 5


@pytest.mark.parametrize(
    "source_text",
    (
        # The three COLA headers (FY2027 page 6, FY2024 page 4, FY2026 memo
        # page 6) and the FY2026 two-page memo's header.
        "Standard Deductions Household Size Household Size Household Size Area "
        "1-2 3 4 5 6+ 48 States and D.C. $217",
        "Standard Deductions Area Household Size 1 -2 3 4 5 6+ 48 States and DC "
        "$198 $198",
        "Household Size Household Size Household Size Area 1 -2 3 4 5 6+ 48 "
        "States and D.C. $209",
        "Household Size 1 2 3 4 5 6+ 48 States & District of Columbia $209",
    ),
)
def test_range_header_plus_label_is_not_arithmetic(source_text):
    assert not sc._has_substantive_arithmetic_expression(source_text)


@pytest.mark.parametrize(
    "source_text",
    (
        "The amount is 6 + 48 dollars.",
        "Add 6+ 48 to the total.",
        "The amount equals income + 48.",
        "Area 1-2 3 equals 6 + 48 dollars.",
        # Words between the caption and `6+`: not a header row of range labels.
        "Household size 3 members add 6+ 48 dollars.",
        # No caption: a run of numbers alone is not a header.
        "1-2 3 4 5 6+ 48 States and D.C. $217",
        # Lower-case prose is not a table caption.
        "In each service area 2 3+ 4 additional units are allowed.",
        "the area 4 5+ 2 = 7",
        "household size 1-2 6+ 48 dollars",
        # A caption whose `N+` is not followed by a jurisdiction column.
        "Area 10 20+ 30 percent of income",
        "Zone 1-2 3 4 5 6+ 48 States and D.C. $217",
        # The cell after `N+` must be a jurisdiction column, not any word or
        # any `48`.
        "Household Size 1-2 3+ members receive $5",
        "Household Size 1-2 3+ 48 dollars",
        # Lower-case captions, even before a jurisdiction cell.
        "household size area 1-2 3 4 5 6+ 48 States and D.C. $217",
        # Words between the caption and `N+`.
        "Household Size Area served by 6+ 48 States and D.C. $217",
    ),
)
def test_real_addition_stays_arithmetic(source_text):
    assert sc._has_substantive_arithmetic_expression(source_text)


# The minimum-allotment table of the FY2027 memo, page 5, as printed. The clause
# splitter ends a clause at `U.S.`, so the caption and the row label stand in
# different clauses.
MINIMUM_ALLOTMENT_TABLE = (
    "MINIMUM SNAP ALLOTMENTS OCTOBER 1, 2026, TO SEPTEMBER 30, 2027 Household "
    "Size 48 States and D.C. Guam U.S. Virgin Islands Alaska (Urban) Alaska "
    "(Rural 1) Alaska (Rural 2) Hawaii 1 – 2 $25 $36 $32 $31 $40 $49 $40"
)
# The FY2024 memo prints the areas of Alaska on a second header line.
FY2024_TABLE = (
    "Household Size 48 States and DC Guam U.S. Virgin Islands Alaska Hawaii "
    "Urban Rural 1 Rural 2 1 – 2 $23 $34 $30 $30 $38 $46 $42"
)
# The texts that the memos print after the table.
DISCLAIMER = " Guidance documents lack the force and effect of law."
NEXT_TABLE = "\n\nSUPPLEMENTAL NUTRITION ASSISTANCE PROGRAM DEDUCTIONS"
ROW_PAGE = "us/guidance/usda/fns/snap-fy2027-cola/page-5"
SPACED_LABEL = re.compile(r"\d (?P<dash>[-–]) \d")


def _formula_branches(source_text: str) -> list[sc.SourceStructureBranch]:
    """The formula branches as the complete-source analysis of the unit reads them."""
    with sc._proven_household_size_row_scope(source_text):
        return list(
            sc._source_formula_branches(
                source_text,
                corpus_citation_path=ROW_PAGE,
                branches=(),
                active_branches=(),
                deferred_paths=set(),
            )
        )


def _label_dashes(source_text: str) -> list[tuple[int, int]]:
    """The label dashes that the unit proves."""
    with sc._proven_household_size_row_scope(source_text):
        return sc._proven_household_size_row_dash_spans(source_text)


def _reads_arithmetic(source_text: str) -> bool:
    with sc._proven_household_size_row_scope(source_text):
        return sc._has_substantive_arithmetic_expression(source_text)


@pytest.mark.parametrize(
    "source_text",
    (
        MINIMUM_ALLOTMENT_TABLE,
        MINIMUM_ALLOTMENT_TABLE.replace("–", "-"),
        MINIMUM_ALLOTMENT_TABLE + "\n",
        MINIMUM_ALLOTMENT_TABLE + DISCLAIMER,
        FY2024_TABLE,
        FY2024_TABLE + NEXT_TABLE,
        # Rows before and after the label; line breaks between the cells.
        "Household Size Guam 1 $306 2 $562 3 – 8 $1,841",
        "Household Size\nGuam\nHawaii\n1 – 2\n$25\n$36\n3 – 4\n$30.50\n$41",
        "Household Size Guam 8 $1,841 9 – 17 $225 per additional person 18+ $3,887",
        "Household Size Virgin Islands 1-2 $32 3 – 4 $ 40",
        # Every table of the unit, with the same row twice.
        MINIMUM_ALLOTMENT_TABLE + DISCLAIMER + " " + MINIMUM_ALLOTMENT_TABLE,
    ),
)
def test_household_size_range_row_label_is_not_arithmetic(source_text):
    printed = [label.span("dash") for label in SPACED_LABEL.finditer(source_text)]
    assert printed and _label_dashes(source_text) == printed
    assert not _reads_arithmetic(source_text)
    assert _formula_branches(source_text) == []
    with sc._proven_household_size_row_scope(source_text):
        assert "subtract" not in sc._formula_operation_kinds(source_text)


@pytest.mark.parametrize(
    "source_text",
    (
        # Real subtraction, with and without a caption.
        "income 100 – 40",
        "Line 1 – 2",
        "size 8 – 2 $25",
        "household size 4 – 1 times $25",
        "Household Size Guam income 100 – 40 $5",
        # The label must be a range of small whole numbers.
        "Household Size Guam 2 – 1 $25",
        "Household Size Guam 2 – 2 $25",
        "Household Size Guam 0 – 2 $25",
        "Household Size Guam 100 – 200 $25",
        "Household Size Guam $1 – 2 $25",
        "Household Size Guam 1.5 – 2 $25",
        "Household Size Guam 1 – 2.5 $25",
        "Household Size Guam 1 – 2% $25",
        "Household Size Guam 1 – 2 – 3 $25",
        # A minus sign is subtraction.
        "Household Size Guam 1 − 2 $25",
        # The caption is capitalized and whole, and only it names household sizes.
        "household size Guam 1 – 2 $25",
        "Household size Guam 1 – 2 $25",
        "SubHousehold Size Guam 1 – 2 $25",
        "$Household Size Guam 1 – 2 $25",
        "Family Size Guam 1 – 2 $25",
        "Household Income Guam 1 – 2 $25",
        "Area Guam 1 – 2 $25",
        # The caption needs a jurisdiction column first, and only columns and rows
        # may stand between it and the label.
        "Household Size 1 – 2 $25",
        "Household Size Texas 1 – 2 $25",
        "Household Size Urban 1 – 2 $25",
        "Household Size (Urban) 1 – 2 $25",
        "Household Size (Urban 1 – 2 $25",
        "Household Size Rural 1 1 – 2 $25",
        "Household Size Urban Guam 1 – 2 $25",
        "Household Size Alaska (Urban 1 – 2 $25",
        "Household Size Alaska Urban) 1 – 2 $25",
        "Household Size Guam amounts are 1 – 2 $25",
        "Household Size Guam = 1 – 2 $25",
        "Household Size Guam 5 1 – 2 $25",
        "Household Size for Guam 1 – 2 $25",
        "Household Size Guam and Hawaii 1 – 2 $25 $36",
        "Household Size Guam or Hawaii 1 – 2 $25 $36",
        # The `1` is part of the column label `Rural 1`.
        "Household Size Alaska Rural 1 – 2 $25",
        # The label's own `$` cell follows it directly.
        "Household Size Guam 1 – 2",
        "Household Size Guam 1 – 2 25",
        "Household Size Guam 1 – 2 25%",
        "Household Size Guam 1 – 2 members $25",
        "Household Size Guam 1 – 2 = $25",
        "Household Size Guam 1 – 2 × $25",
        # An operator or prose after the cells.
        "Household Size Guam 1 – 2 $25 × 3",
        "Household Size Guam 1 – 2 $25 – $5",
        "Household Size Guam Hawaii 1 – 2 $25 $36 – $5",
        "Household Size Guam 1 – 2 $25 3 $30 – $5",
        "Household Size Guam 1 – 2 $25 times 3",
        "Household Size Guam 1 – 2 $25 + $5",
        "Household Size Guam 1 – 2 $25\n+ $5",
        "Household Size Guam 1 – 2 $25 - $5",
        "Household Size Guam 1 – 2 $25 − $5",
        "Household Size Guam 1 – 2 $25 — $5",
        "Household Size Guam 1 – 2 $25 = $50",
        "Household Size Guam 1 – 2 $25 / $5",
        "Household Size Guam 1 – 2 $25/$5",
        "Household Size Guam 1 – 2 $25 * 3",
        "Household Size Guam 1 – 2 $25 (less $5)",
        "Household Size Guam 1 – 2 $25.5",
        # A number after the cells that is not a row's size label.
        "Household Size Guam 1 – 2 $25 3 × $30",
        "Household Size Guam 1 – 2 $25 3 = $75",
        "Household Size Guam 1 – 2 $25 3 less $5",
        "Household Size Guam 1 – 2 $25 3 members × $30",
        "Household Size Guam 1 – 2 $25 3 – 4 times $30",
        MINIMUM_ALLOTMENT_TABLE + " 2. Line 1 less $5",
        # A capitalized word after the cells, operation or not: only the two
        # texts that the memos print next end the table.
        *(
            f"Household Size Guam 1 – 2 $25 {word} 3"
            for word in "Add SUBTRACT Deduct Reduce Multiply Divide Plus Minus Less "
            "Times X Rows".split()
        ),
        "Household Size Guam 1 – 2 $25\nReduced by $5 for each late day.",
        "Household Size Guam 1 – 2 $25\n\nReduced by $5 for each late day.",
        "Household Size Guam 1 – 2 $25 Increased by $5 for each additional member.",
        "Household Size Guam 1 – 2 $25 Additional members",
        "Household Size Guam 1 – 2 $25 Guidance text.",
        "Household Size Guam 1 – 2 $25" + DISCLAIMER.lower(),
        "Household Size Guam 1 – 2 $25" + NEXT_TABLE.title(),
        "Household Size Guam 1 – 2 $25" + NEXT_TABLE + "X",
        MINIMUM_ALLOTMENT_TABLE + " Subtract line 1 from line 2",
    ),
)
def test_other_spaced_dash_stays_arithmetic(source_text):
    assert _label_dashes(source_text) == []
    assert _reads_arithmetic(source_text)
    assert _formula_branches(source_text)


def test_household_size_range_row_does_not_exempt_the_next_row():
    source_text = "Household Size Guam 1 – 2 $25 4 – 3 $30"
    assert _label_dashes(source_text) == [(22, 23)]
    assert _reads_arithmetic(source_text)
    assert _formula_branches(source_text)


@pytest.mark.parametrize(
    "other",
    (
        "Income 1 – 2 $25",
        "Income 1 – 2 $25 – $5",
        # A clause can start or end next to the label, whatever stands there.
        "Income;1 – 2 $25",
        "Income (1 – 2 $25)",
        "Income:1 – 2 $25 + 3",
        "Income 1\n– 2 $25",
        "Income 1 – 2 $25 $36",
        "Income 1 – 2",
        # A stated conversion between the two numbers is blanked before the
        # arithmetic is read, so the rest would stand there as the label.
        "Pay equals 1 – converted rate is 30 2 $25 per month",
        "Pay equals 1 – 5 plus 2 $25",
    ),
)
def test_household_size_range_row_outside_a_table_proves_nothing(other):
    for dash in "–-":
        table = f"Household Size Guam 1 {dash} 2 $25{DISCLAIMER}"
        assert _label_dashes(table)
        beside = other.replace("–", dash)
        for source_text in (f"{table} {beside}", f"{beside}. {table}"):
            assert _label_dashes(source_text) == []
            assert _formula_branches(source_text)


@pytest.mark.parametrize(
    ("beside", "proven"),
    (
        ("Line 1 – total", False),
        ("Line 1 –total", False),
        ("Total – 2 cards", False),
        ("Total –\n2 cards", False),
        ("Total - 2 cards", False),
        ("Line 1\n– total", False),
        # Another number stands beside the dash.
        ("Fiscal years 2021 – 2027", True),
        ("Line 3 – total – 25 cards", True),
        ("Sizes 1-2", True),
        # The 2024 memo prints this header under the table of minimum allotments.
        ("Standard Deductions Area Household Size 1 -2 3 4 5 6+", True),
        ("Line 1 -25 cards", False),
        # Only a dash with space on both sides can become the label.
        ("Line 1– total –2", True),
    ),
)
def test_a_label_number_beside_another_spaced_dash_proves_nothing(beside, proven):
    source_text = f"{beside}. Household Size Guam 1 – 2 $25"
    assert bool(_label_dashes(source_text)) is proven


def test_a_blanked_phrase_on_each_side_of_the_dash_is_no_label():
    """Neither number stands beside the dash, so the table still proves its label."""

    table = f"Household Size Guam 1 – 2 $25{DISCLAIMER}"
    pay = "Pay equals 1 converted rate is 30 – converted rate is 12.50 2 $25 per month."
    source_text = f"{table} {pay}"
    assert _label_dashes(source_text) == [(22, 23)]
    assert _formula_branches(table) == []
    assert _formula_branches(source_text)
    with sc._proven_household_size_row_scope(table):
        for text in ("1  – 2 $25", "1 –  2 $25", "1 \n– 2 $25"):
            assert sc._proven_household_size_row_dash_spans(text) == []
        assert sc._proven_household_size_row_dash_spans("1\r\n–\r\n2 $25") == [(3, 4)]


def test_household_size_range_label_is_masked_as_whole_numbers_only():
    with sc._proven_household_size_row_scope("Household Size Guam 1 – 2 $25"):
        for text in ("1 – 2 $25", "1 – 2", "1 – 2 $25.50"):
            assert sc._proven_household_size_row_dash_spans(text) == [(2, 3)]
        for text in ("$1 – 2 $25", "3.1 – 2 $25", "(1 – 2 $25", "1 – 25", "1 – 3 $25"):
            assert sc._proven_household_size_row_dash_spans(text) == []


def test_household_size_range_row_is_proven_by_the_whole_unit_only():
    clause = MINIMUM_ALLOTMENT_TABLE.split("U.S.")[1]
    assert sc._has_substantive_arithmetic_expression(MINIMUM_ALLOTMENT_TABLE)
    with sc._proven_household_size_row_scope(MINIMUM_ALLOTMENT_TABLE + DISCLAIMER):
        assert not sc._has_substantive_arithmetic_expression(clause)
        assert not sc._has_substantive_arithmetic_expression(MINIMUM_ALLOTMENT_TABLE)
        # A proof excerpt can quote part of the row, or the label alone.
        for excerpt in ("Hawaii 1 – 2 $25 $36", "(Rural 2) Hawaii 1 – 2", "1 – 2 $25"):
            assert not sc._has_substantive_arithmetic_expression(excerpt)
        assert sc._has_substantive_arithmetic_expression("Hawaii 2 – 1 $25")
    # A clause that ends like a table proves nothing for a unit that goes on.
    whole = "Household Size Guam 1 – 2 $25 Reduced by $5"
    with sc._proven_household_size_row_scope(whole):
        assert sc._has_substantive_arithmetic_expression(
            "Household Size Guam 1 – 2 $25"
        )
    assert sc._PROVEN_HOUSEHOLD_SIZE_LABELS.get() == frozenset()


def test_an_imperative_is_read_again_when_the_next_unit_proves_no_label():
    clause = (
        "Divide income by the total of the following amounts (1) Household Size "
        "Guam 1 – 2 $25"
    )
    page = clause + DISCLAIMER
    readings = []
    for source_text in (page, f"{page} Pay 1 – 2."):
        with sc._proven_household_size_row_scope(source_text):
            readings.append(sc._formula_operation_kinds(clause))
    assert readings == [set(), {"divide", "subtract"}]


@pytest.mark.parametrize(
    ("next_text", "operations"),
    (
        (DISCLAIMER + " Net income equals income + 100.", {"add"}),
        (DISCLAIMER + " Net income equals income – 100.", {"subtract"}),
        # Nothing ends the clause between the table and the formula.
        (" " + NEXT_TABLE.strip() + " Net income equals income + 100.", {"add"}),
        (" " + NEXT_TABLE.strip() + " Net income equals income – 100.", {"subtract"}),
    ),
)
def test_household_size_range_row_adds_no_operation(next_text, operations):
    # Extracted pages also print the label with no-break spaces or wrapped.
    for label in ("1 – 2", "1-2", "1\u00a0–\u00a02", "1\n– 2", "1 –\n2"):
        source_text = MINIMUM_ALLOTMENT_TABLE.replace("1 – 2", label) + next_text
        with sc._proven_household_size_row_scope(source_text):
            branches = _formula_branches(source_text)
            assert len(branches) == 1
            kinds = sc._formula_operation_kinds(branches[0].computation_text)
        assert kinds == operations


def test_coverage_index_reads_the_household_size_range_row_as_a_label():
    index = format_coverage_index(MINIMUM_ALLOTMENT_TABLE + DISCLAIMER, ROW_PAGE)
    assert "formula_coordinates=0;" in index
    index = format_coverage_index(MINIMUM_ALLOTMENT_TABLE + " Rows", ROW_PAGE)
    assert "formula_coordinates=1;" in index


@pytest.mark.parametrize(
    "analyze",
    (
        lambda text: _typed_unnamed(_scalar_module(ROW_PAGE, 25), text, ROW_PAGE),
        lambda text: sc.manual_outcome_exception_advice(
            text, corpus_citation_path="us/manual/fns/snap-quality-control"
        ),
    ),
    ids=("complete-source-unit", "manual-advice"),
)
def test_each_analysis_proves_the_household_size_rows_first(monkeypatch, analyze):
    readings = []
    find_branches = sc._source_formula_branches

    def reading(source_text, **arguments):
        readings.append(sc._has_substantive_arithmetic_expression(source_text))
        return find_branches(source_text, **arguments)

    monkeypatch.setattr(sc, "_source_formula_branches", reading)
    analyze(MINIMUM_ALLOTMENT_TABLE + DISCLAIMER)
    assert readings and not any(readings)
    readings.clear()
    analyze(MINIMUM_ALLOTMENT_TABLE + " Rows")
    assert readings and all(readings)


def test_household_size_range_row_keeps_every_number_demanded():
    closed = MINIMUM_ALLOTMENT_TABLE.replace("1 – 2", "1-2")
    demanded = _recall_values(MINIMUM_ALLOTMENT_TABLE, ROW_PAGE)
    assert demanded == _recall_values(closed, ROW_PAGE)
    assert demanded[-9:] == [1.0, 2.0, 25.0, 36.0, 32.0, 31.0, 40.0, 49.0, 40.0]
    module = _scalar_module(ROW_PAGE, None)
    assert _typed_unnamed(module, MINIMUM_ALLOTMENT_TABLE, ROW_PAGE) == _typed_unnamed(
        module, closed, ROW_PAGE
    )
