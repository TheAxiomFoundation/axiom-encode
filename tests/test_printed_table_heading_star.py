"""A footnote star before a percentage in the headings of a printed table.

`Maximum Gross Monthly Income* 160% FPIG` read as the product `Income* 160`,
so a whole lookup table by household size was one calculation and asked for a
formula that carries all of it. Every cell of such a table is printed.

The tables, amounts and modules below are made up. They are not policy text
and not encoder outputs.
"""

from __future__ import annotations

import functools
import itertools
import re

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.coverage_index import format_coverage_index
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us-pa/manual/dhs/snap/synthetic-appendix/block-1"
PREFIX = "us-pa:policies/dhs/snap/synthetic-appendix/block-1"
UNNAMED = "complete-source-unit:numeric-recall/value-unnamed"

# No column is a fixed multiple of another.
COLUMNS = {
    "net_income_limit": ((911, 1207, 1533, 1871), 349),
    "gross_income_limit": ((1187, 1571, 1993, 2437), 457),
    "wider_income_limit": ((1433, 1951, 2467, 2939), 541),
    "food_plan_amount": ((187, 353, 509, 641), 131),
}
HEADINGS = (
    "Household Size Maximum Net Monthly Income (100% FPIG) 130% FPIG "
    "Maximum Gross Monthly Income* 160% FPIG Maximum Thrifty Food Plan"
)


def _rows(columns=COLUMNS) -> str:
    cells = [amounts for amounts, _further in columns.values()]
    return " ".join(
        f"{size} " + " ".join(f"${amounts[size - 1]:,}" for amounts in cells)
        for size in range(1, 5)
    )


def _further(columns=COLUMNS) -> str:
    return "Each additional member " + " ".join(
        f"${further:,}" for _amounts, further in columns.values()
    )


TABLE = f"{HEADINGS} {_rows()} {_further()}"


def _moved_table() -> str:
    """A second table, whose amounts are each 5,000 higher."""

    return re.sub(
        r"\$([\d,]+)", lambda m: f"${int(m[1].replace(',', '')) + 5000:,}", TABLE
    )


def _states(text: str) -> bool:
    with sc._proven_printed_size_table_scope(CITATION, text):
        return sc.source_states_explicit_computation(
            text, corpus_citation_path=CITATION
        )


# --- which stars are footnote marks -----------------------------------------


@pytest.mark.parametrize(
    "table",
    [
        TABLE,
        f"{HEADINGS} {_rows()}",
        f"Appendix A SNAP Income Limits {TABLE}",
        f"{TABLE} Page 5.",
        f"{TABLE} Effective October 1, 2025",
        f"{TABLE} {_moved_table()}",
        TABLE.replace("member $349 $457 $541 $131", "person +$349 +$457 +$541 +$131"),
        # The start of the page in the issue.
        "Household Size Maximum Net Monthly Income (100% FPIG) 130% FPIG Maximum "
        "Gross Monthly Income* 160% FPIG 165% FPIG 200% FPIG Maximum Thrifty Food "
        "Plan 1 $973 $1,265 $1,557 $1,605 $1,946 $194 "
        "2 $1,311 $1,705 $2,098 $2,163 $2,622 $357",
    ],
)
def test_a_star_in_the_headings_of_a_printed_table_is_no_product(table):
    assert not _states(table)


STAR = "Income* 160% FPIG"


@pytest.mark.parametrize(
    "text",
    [
        # The star is written as an operator, or something else is computed.
        TABLE.replace(STAR, "Income * 160% FPIG"),
        TABLE.replace(STAR, "Income *160% FPIG"),
        TABLE.replace(STAR, "Income*160% FPIG"),
        TABLE.replace(STAR, "Income* 160 FPIG"),
        # Only the star before a percentage is repaired.
        TABLE.replace("Food Plan", "Food Plan*"),
        TABLE.replace(STAR, "Income* 160% = Limit"),
        TABLE.replace(STAR, "Income* 160% x Size"),
        TABLE.replace(STAR, "Income* 160% Times Size"),
        TABLE.replace(STAR, "Income* 160% FPIG Less Deductions"),
        TABLE.replace(STAR, "Income* 160% FPIG + Allowance"),
        TABLE.replace(STAR, "Income* 160% of FPIG"),
        TABLE.replace(STAR, "Income* 160% FPIG Doubled Limit"),
        f"{TABLE} Multiply the net income by 160%.",
        f"{TABLE}. Multiply the net income by 160%.",
        f"{TABLE}\n\nReduce the limit by the shelter costs.",
        f"{TABLE} Gross Limit Is Twice Net Limit",
        f"{TABLE} Double The Amounts For A Couple",
        f"{TABLE} Reduce The Limit By The Shelter Costs",
        *(
            f"{TABLE} {line}"
            for line in (
                "Halve The Amounts For A Couple",
                "Count Each Unborn Child As Two Members",
                "Pay The Lower Of Net And Gross",
                "Limit Net Of Shelter Costs",
                "Benefit: Food Plan-Income",
                "Income/2",
                "Income Limits: Income X 1.25",
                "Limits X 2",
                "Chapter 5 Income X 12",
                "Income Limits 1.6",
                "See Chapter 5",
                "of Income",
            )
        ),
        f"{TABLE} 160% FPIG",
        f"{TABLE} Fee $20",
        f"{TABLE} Households with an elderly member use another table.",
        f"Double the amounts for a couple. {TABLE}",
        f"{TABLE} {_moved_table().removesuffix(' $5,131')}",
        f"{TABLE} The limit is 160 percent of the net income.",
        f"{TABLE} Income* 160% FPIG is the limit.",
        f"Income* 160% FPIG is the limit. {TABLE}",
        # No table, or a table with a gap.
        HEADINGS,
        "Maximum Gross Monthly Income* 160% FPIG",
        "Household Size Maximum Gross Monthly Income* 160% FPIG 1 $973",
        TABLE.replace(" $187", ""),
        TABLE.replace(" $131", ""),
        TABLE.replace("Each additional member", "Each additional member, add"),
        TABLE.replace("Each additional member", "For each additional member"),
        TABLE.replace(" 3 $1,533 $1,993 $2,467 $509", ""),
        TABLE.replace("1 $911", "0 $911"),
        TABLE.replace("$1,433", "$1,433.5"),
        # A heading that says how its column is worked out, or another label.
        TABLE.replace("Food Plan", "Food Plan Net Of Fees"),
        TABLE.replace("Food Plan", "Food Plan Lesser Of Net And Gross"),
        TABLE.replace("Maximum Thrifty Food Plan", "Gross-Net"),
        TABLE.replace("Maximum Thrifty Food Plan", "Average"),
        # A column that is not printed: the star may stand for its calculation.
        "Household Size FPIG Maximum Gross Monthly Income* 160% FPIG "
        "1 $911 2 $1,207 3 $1,533 4 $1,871",
        f"{HEADINGS} 1 $911 $187 2 $1,207 $353 3 $1,533 $509 "
        "Each additional member $349 $131",
        "Household Size Maximum Net Monthly Income Maximum Gross Monthly Income* "
        "160% FPIG Maximum Thrifty Food Plan 1 $911 $187 2 $1,207 $353",
        # An amount that is also printed elsewhere: the check asks for a number
        # once, so a module could leave one of the two out.
        TABLE.replace("$911", "$0"),
        TABLE.replace("$911", "$3"),
        TABLE.replace("$911", "$1,187"),
        TABLE.replace("$911", "$130"),
        TABLE.replace("$911", "$1.60"),
        # Numbers that differ in print and still count as one: the check reads
        # floats and allows a difference of 0.000001.
        TABLE.replace("$911", "$1.30").replace("130%", "130.00001%"),
        TABLE.replace("$911", "$1.30").replace("130%", "130.00015%"),
        TABLE.replace("$911", "$1.30").replace("130%", "129.99985%"),
        TABLE.replace("$911", "$9,007,199,254,740,992").replace(
            "$1,187", "$9,007,199,254,740,993"
        ),
        TABLE.replace("member $349", "member $457"),
        f"{TABLE} Page 911",
        f"{TABLE} {TABLE}",
        # More percentages than printed columns.
        TABLE.replace("(100% FPIG)", "(100% FPIG) 165% FPIG"),
        # The columns are all printed under one reading of the labels only.
        "Household Size Maximum Net Monthly Income (100% FPIG) Maximum Gross "
        "Monthly Income* 160% FPIG 200% FPIG 1 $973 $1,265 $1,946 "
        "2 $1,311 $1,705 $2,622",
        "Household Size 130% FPIG Maximum Net Monthly Income* 160% FPIG Maximum "
        "Gross Monthly Income 1 $911 $1,433 2 $1,207 $1,951",
        # One row fits the one reading, the next row fits the other.
        "Household Size 130% FPIG Maximum Net Monthly Income* 160% FPIG Maximum "
        "Gross Monthly Income 1 $911 $1,433 2 $1,207 $1,951 $1,952",
        # A single row.
        f"{HEADINGS} 1 $911 $1,187 $1,433 $187",
        "Household Size Maximum Net Monthly Income* 160% FPIG Maximum Thrifty Food "
        "Plan 1 $911 $187 2 $1,207 $353",
        # Another kind of table.
        TABLE.replace("Household Size", "Taxable Income"),
    ],
)
def test_any_other_star_or_calculation_keeps_its_reading(text):
    assert text != TABLE
    assert _states(text)


# --- what is asked of a module ----------------------------------------------


def _parameter(name: str, dtype: str, body: str) -> str:
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    period: Month
    source: synthetic appendix
    versions:
      - effective_from: '2025-10-01'
{body}
"""


def _module(columns=COLUMNS, *, skip: tuple = (), further: bool = True) -> str:
    rules = [
        _parameter(
            "largest_tabulated_household_size",
            "Count",
            "        formula: |-\n          4",
        ),
        # The percentages of the column labels are asked for too, as on main.
        _parameter("gross_income_ratio", "Rate", "        formula: |-\n          1.30"),
        _parameter("wider_income_ratio", "Rate", "        formula: |-\n          1.60"),
    ]
    for name, (amounts, more) in columns.items():
        values = "\n".join(
            f"          {size}: {amount}"
            for size, amount in enumerate(amounts, 1)
            if (name, size) != skip
        )
        rules.append(
            _parameter(
                f"{name}_table",
                "Money\n    unit: USD\n    indexed_by: household_size",
                f"        values:\n{values}",
            )
        )
        formula = f"{name}_table[household_size]"
        if further:
            rules.append(
                _parameter(
                    f"{name}_each_further_member",
                    "Money\n    unit: USD",
                    f"        formula: |-\n          {more}",
                )
            )
            formula = (
                f"if household_size <= largest_tabulated_household_size: {formula} "
                f"else: {name}_table[largest_tabulated_household_size] + "
                "(household_size - largest_tabulated_household_size) * "
                f"{name}_each_further_member"
            )
        rules.append(f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    source: synthetic appendix
    versions:
      - effective_from: '2025-10-01'
        formula: |-
          {formula}
""")
    return f"""format: rulespec/v1
module:
  summary: Synthetic appendix.
  source_verification:
    corpus_citation_path: {CITATION}
inputs:
  - name: household_size
    entity: Household
    dtype: Count
    period: Month
rules:
""" + "".join(rules)


def _cases(columns=COLUMNS, *, further: bool = True) -> list[dict]:
    return [
        {
            "name": f"size_{size}",
            "period": "2025-11",
            "input": {f"{PREFIX}#input.household_size": size},
            "output": {
                f"{PREFIX}#{name}": amounts[size - 1] if size < 5 else amounts[3] + more
                for name, (amounts, more) in columns.items()
            },
        }
        for size in range(1, 6 if further else 5)
    ]


def _issues(content: str, cases: list[dict], source: str = TABLE) -> list:
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    )
    return list(analysis.issues)


def _unnamed(issues: list) -> list[str]:
    """The printed numbers that the module leaves out. No other finding."""

    assert {issue.check for issue in issues} <= {UNNAMED}
    return sorted(str(issue).split("numeric value ")[1].split()[0] for issue in issues)


SWAPPED = {
    **COLUMNS,
    "net_income_limit": COLUMNS["gross_income_limit"],
    "gross_income_limit": COLUMNS["net_income_limit"],
}


def test_a_right_module_has_no_finding():
    assert _issues(_module(), _cases()) == []


@pytest.mark.parametrize("column", list(COLUMNS))
@pytest.mark.parametrize("size", [1, 2, 3, 4])
def test_each_printed_amount_is_asked_for(column, size):
    module = _module(skip=(column, size))
    cases = [case for case in _cases() if case["name"] != f"size_{size}"]
    amount = COLUMNS[column][0][size - 1]
    assert _unnamed(_issues(module, cases)) == [str(amount)]


def test_the_amounts_for_each_further_member_are_asked_for():
    issues = _issues(_module(further=False), _cases(further=False))
    assert _unnamed(issues) == ["131", "349", "457", "541"]


ONCE = "(household_size - largest_tabulated_household_size) * "


@pytest.mark.xfail(
    strict=True,
    reason="These checks ask for each printed number, not for its place or its "
    "use, also in a table without a star.",
)
@pytest.mark.parametrize("source", [TABLE, TABLE.replace("*", "")])
@pytest.mark.parametrize(
    ("module", "cases"),
    [
        (_module(SWAPPED), _cases(SWAPPED)),
        # The amount for a further member is added once, whatever the size.
        (_module().replace(ONCE, ""), _cases()),
    ],
    ids=["swapped columns", "further amount added once"],
)
def test_a_wrong_use_of_the_amounts_is_refused(module, cases, source):
    assert _issues(module, cases, source) != []


@pytest.mark.parametrize(
    "sentence",
    [
        "The gross income limit is 160 percent of the net income limit.",
        "Multiply the net income limit by 160%.",
        "\n\nMultiply the net income limit by 160%.",
    ],
)
def test_a_calculation_beside_the_table_keeps_its_demand(sentence):
    issues = _issues(_module(), _cases(), f"{TABLE} {sentence}")
    assert {issue.check for issue in issues} & {
        "complete-source-unit:formula-output/branch-without-output",
        "complete-source-unit:tests/formula-branch-unwitnessed",
    }


@pytest.mark.parametrize(
    ("printed", "ratio"),
    [("130.00001%", "1.3000001"), ("130%", "1.30")],
)
def test_a_ratio_cannot_stand_for_an_omitted_amount(printed, ratio):
    source = TABLE.replace("$911", "$1.30").replace("130%", printed)
    module = _module(skip=("net_income_limit", 1)).replace("1.30\n", f"{ratio}\n")
    cases = [case for case in _cases() if case["name"] != "size_1"]
    assert _issues(module, cases, source) != []


def _page_of_tables(*shapes: tuple[int, int]) -> str:
    """Tables of (rows, columns) with 2 or 3 columns. No amount comes twice."""

    amounts = itertools.count(1001)
    head = "Household Size 130% FPIG Maximum Net Monthly Income* 160% FPIG"
    return " ".join(
        head
        + (" Maximum Thrifty Food Plan " if columns == 3 else " ")
        + " ".join(
            f"{size} " + " ".join(f"${next(amounts):,}" for _ in range(columns))
            for size in range(1, rows + 1)
        )
        for rows, columns in shapes
    )


@pytest.mark.parametrize(
    ("page", "amounts", "stated"),
    [
        (_page_of_tables((99, 2), (99, 2), (2, 2)), 400, False),
        (_page_of_tables((98, 2), (98, 2), (3, 3)), 401, True),
    ],
)
def test_a_page_with_more_than_400_amounts_keeps_its_reading(page, amounts, stated):
    assert page.count("$") == amounts
    assert _states(page) is stated


@pytest.mark.parametrize("title", ["Chapter 8", "Chapter 10", "Chapter A"])
def test_a_chapter_title_before_the_table_keeps_the_old_reading(title):
    # The number reader takes the first row for a part of the title, so the
    # amounts of that row are not asked for, with or without a star. A page is
    # proven only where they are.
    page = f"{title} {TABLE}"
    assert _issues(_module(), _cases(), page) != []
    assert _issues(_module(), _cases(), page.replace("*", "")) == []
    module = _module(skip=("net_income_limit", 1))
    cases = [case for case in _cases() if case["name"] != "size_1"]
    assert _issues(module, cases, page.replace("*", "")) == []
    assert _issues(module, cases, page) != []


def test_a_table_has_at_most_twenty_labels():
    label = " Maximum Gross Monthly Income* 160% FPIG"
    assert sc._PRINTED_SIZE_TABLE.search("Household Size" + label * 20 + " 1 $1")
    assert not sc._PRINTED_SIZE_TABLE.search("Household Size" + label * 21 + " 1 $1")


def test_the_prompt_index_reads_the_page_as_the_check_does():
    assert '"span"' not in format_coverage_index(TABLE, CITATION)
    assert '"span"' in format_coverage_index(f"{TABLE} See the footnote.", CITATION)


def test_a_table_is_proven_only_inside_its_own_unit():
    with sc._proven_printed_size_table_scope(CITATION, TABLE):
        assert not sc.source_states_explicit_computation(TABLE)
        assert sc.source_states_explicit_computation(TABLE.replace("$911", "$912"))
    assert sc.source_states_explicit_computation(TABLE)
