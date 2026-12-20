"""A percent-of-poverty caption over an income table the candidate encodes.

State manuals and regulations label a table of income limits with the rate it
was built from ("... Standard (130% of the Federal Poverty Level)", "100% of
Federal Poverty Level (FPL) monthly income", or a lead-in whose parenthetical
rate describes "the following amounts:"). The table amounts are the rule. The
check `complete-source-unit:tests/formula-branch-unwitnessed` read the rate as
a formula branch that no case can execute, so a candidate that encodes the
table as parameter values was refused.

The caption is released for this check only by a positive structure: the
caption line sits directly over complete size-indexed income tables, the branch
states no other computation, every table row is a candidate parameter version
with exactly the row's amounts, and no candidate formula operates on the rate.
The known-bad twins stay refused: the same rate in an operative sentence with
no table, a caption whose table the candidate does not encode, and a candidate
that computes the limit from the rate.

The source lines, amounts and candidates below are synthetic and test-made.
They are not policy text and not encoder outputs.
"""

from __future__ import annotations

import functools
from decimal import Decimal

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"
CITATION = "us-az/manual/des/faa6/synthetic-income-standard/block-1"
PREFIX = "us-az:policies/des/faa6/synthetic-income-standard/block-1"

AMOUNTS = (1100, 1500, 1900, 2300)
EXTRA = 400
CAPTION = "Synthetic Monthly Income Standard (130% of the Federal Poverty Level)"


def _flat_table(amounts=AMOUNTS, extra=EXTRA) -> str:
    rows = " ".join(f"{size} ${amount}" for size, amount in enumerate(amounts, 1))
    return (
        f"Unit Size Maximum Monthly Income {rows} "
        f"Each Additional Participant, add ${extra}"
    )


def _source(caption: str = CAPTION, table: str | None = None) -> str:
    table = _flat_table() if table is None else table
    return f"Previous Years\n\n{caption}\n\nEffective 10/01/2025\n\n{table}"


def _decimal_rows(amounts=AMOUNTS, extra=EXTRA):
    return ((tuple(Decimal(amount) for amount in amounts), Decimal(extra)),)


# --- The source structure -----------------------------------------------------


def test_heading_caption_over_a_complete_table_is_recognized():
    source = _source()
    (table,) = sc._captioned_poverty_income_tables(source)
    start, end = table.caption
    assert source[start:end] == "130% of the Federal Poverty Level"
    assert table.rates == (Decimal(130),)
    assert table.rows == _decimal_rows()


def test_rate_heading_over_a_pipe_table_is_recognized():
    header = "Household Size | 1 | 2 | 3 | Each Additional Member"
    rows = (
        " Period A 1/1/25 - 12/31/25 | $1,010 | $1,320 | $1,630 | $310"
        " Period B 1/1/26 - | $1,040 | $1,360 | $1,680 | $320"
    )
    source = (
        "Chart 9\n\n100% or 120% of Federal Poverty Level (FPL) monthly income"
        f"\n\n(Synthetic test)\n\n{header}{rows}"
    )
    (table,) = sc._captioned_poverty_income_tables(source)
    assert table.rates == (Decimal(100), Decimal(120))
    assert table.rows == (
        ((Decimal(1010), Decimal(1320), Decimal(1630)), Decimal(310)),
        ((Decimal(1040), Decimal(1360), Decimal(1680)), Decimal(320)),
    )


def test_lead_in_whose_rate_describes_the_following_amounts_is_recognized():
    source = (
        "Effective 10/01/2025\n\nThe maximum monthly income (130% of the current "
        "FPL) of synthetic units may not exceed the following amounts:\n\n"
        + _flat_table()
    )
    (table,) = sc._captioned_poverty_income_tables(source)
    assert table.rows == _decimal_rows()


def test_operative_or_detached_rates_are_not_captions():
    # The rate in an operative sentence, with or without a table after it.
    operative = "Gross income must not exceed 130 percent of the federal poverty level."
    assert sc._captioned_poverty_income_tables(operative) == ()
    assert sc._captioned_poverty_income_tables(_source(caption=operative)) == ()
    # A caption with prose between it and the table, or no table at all.
    detached = (
        f"{CAPTION}\n\nThe agency uses the amounts for several purposes.\n\n"
        + _flat_table()
    )
    assert sc._captioned_poverty_income_tables(detached) == ()
    assert sc._captioned_poverty_income_tables(CAPTION) == ()


def test_incomplete_tables_are_not_recognized():
    # A size row is missing, or the additional-member row is missing.
    gap = _flat_table().replace("3 $1900 ", "")
    assert sc._captioned_poverty_income_tables(_source(table=gap)) == ()
    no_extra = " ".join(f"{s} ${a}" for s, a in enumerate(AMOUNTS, 1))
    assert (
        sc._captioned_poverty_income_tables(
            _source(table=f"Unit Size Maximum Monthly Income {no_extra}")
        )
        == ()
    )


# --- The candidate binding ----------------------------------------------------


def _proof(path: str, kind: str, excerpt: str) -> str:
    return f"""    metadata:
      proof:
        atoms:
          - path: {path}
            kind: {kind}
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{excerpt}"
"""


def _parameter(
    name: str, dtype: str, body: str, excerpt: str = "", kind: str = "amount"
) -> str:
    proof = _proof("versions[0].formula", kind, excerpt) if excerpt else ""
    return f"""  - name: {name}
    kind: parameter
    dtype: {dtype}
    period: Month
    source: synthetic income standard
{proof}    versions:
      - effective_from: '2025-10-01'
{body}
"""


def _module(
    *,
    amounts=AMOUNTS,
    limit_formula: str | None = None,
    extra_rules: str = "",
) -> str:
    # Proofs quote the published table, whatever values the candidate holds.
    table = _flat_table()
    values = "\n".join(
        f"          {size}: {amount}" for size, amount in enumerate(amounts, 1)
    )
    limit_formula = limit_formula or (
        "if unit_size <= largest_tabulated_unit_size: "
        "income_standard_table[unit_size] else: "
        "income_standard_table[largest_tabulated_unit_size] + "
        "(unit_size - largest_tabulated_unit_size) * additional_participant_amount"
    )
    return (
        f"""format: rulespec/v1
module:
  summary: Synthetic income standard.
  source_verification:
    corpus_citation_path: {CITATION}
inputs:
  - name: unit_size
    entity: Household
    dtype: Count
    period: Month
  - name: poverty_guideline
    entity: Household
    dtype: Money
    period: Month
    unit: USD
rules:
"""
        + _parameter(
            "income_standard_table",
            "Money\n    unit: USD\n    indexed_by: unit_size",
            f"        values:\n{values}",
        ).replace(
            "    versions:",
            _proof("versions[0].values", "parameter_table", table).replace(
                f'excerpt: "{table}"',
                f'excerpt: "{table}"\n              table:\n'
                "                header: Unit Size Maximum Monthly Income\n"
                "                row_key: Unit Size\n"
                "                column_key: Maximum Monthly Income",
            )
            + "    versions:",
            1,
        )
        + _parameter(
            "additional_participant_amount",
            "Money\n    unit: USD",
            f"        formula: |-\n          {EXTRA}",
            f"Each Additional Participant, add ${EXTRA}",
        )
        + _parameter(
            "largest_tabulated_unit_size",
            "Count",
            f"        formula: |-\n          {len(amounts)}",
            f"{len(amounts)} ${amounts[-1]} Each Additional Participant",
            kind="parameter",
        )
        + extra_rules
        + f"""  - name: maximum_monthly_income
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    source: synthetic income standard
{_proof("versions[0].formula", "formula", table)}    versions:
      - effective_from: '2025-10-01'
        formula: |-
          {limit_formula}
"""
    )


def _cases(amounts=AMOUNTS) -> list[dict]:
    expected = [*amounts, amounts[-1] + EXTRA]
    return [
        {
            "name": f"size_{size}",
            "period": "2025-11",
            "input": {
                f"{PREFIX}#input.unit_size": size,
                f"{PREFIX}#input.poverty_guideline": 1000,
            },
            "output": {f"{PREFIX}#maximum_monthly_income": value},
        }
        for size, value in enumerate(expected, 1)
    ]


def _checks(content: str, cases: list[dict], source: str) -> set[str]:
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
    return {issue.check for issue in analysis.issues}


# The unread rate parameter that the replayed candidates also carry.
UNREAD_RATE = _parameter(
    "poverty_level_ratio",
    "Rate",
    "        formula: |-\n          1.30",
    CAPTION,
    kind="parameter",
)


def test_caption_over_a_table_the_candidate_encodes_is_released():
    assert UNWITNESSED not in _checks(_module(), _cases(), _source())
    assert UNWITNESSED not in _checks(
        _module(extra_rules=UNREAD_RATE), _cases(), _source()
    )


def test_operative_rate_without_a_table_stays_refused():
    source = (
        "Previous Years\n\nGross income must not exceed 130 percent of the "
        "federal poverty level.\n\nEffective 10/01/2025\n\n" + _flat_table()
    )
    assert UNWITNESSED in _checks(_module(), _cases(), source)


def test_caption_whose_table_the_candidate_does_not_encode_stays_refused():
    # One size amount differs from the published row.
    wrong = (1100, 1500, 1950, 2300)
    assert UNWITNESSED in _checks(_module(amounts=wrong), _cases(wrong), _source())


def test_candidate_that_computes_the_limit_from_the_rate_stays_refused():
    # Each candidate reads the encoded table and also operates on a rate, so
    # only the rate condition refuses it.
    above_table = (
        "if unit_size <= largest_tabulated_unit_size: "
        "income_standard_table[unit_size] else: "
    )
    # A wrong rate written into the formula.
    literal = _module(limit_formula=above_table + "poverty_guideline * 1.35")
    assert UNWITNESSED in _checks(literal, _cases()[:-1], _source())
    # The caption rate itself as an integer percent.
    percent = _module(limit_formula=above_table + "poverty_guideline * 130 / 100")
    assert UNWITNESSED in _checks(percent, _cases()[:-1], _source())
    # A wrong rate through a Rate parameter that the formula reads.
    rate = _parameter("poverty_rate", "Rate", "        formula: |-\n          1.35")
    via_parameter = _module(
        limit_formula=above_table + "poverty_guideline * poverty_rate",
        extra_rules=rate,
    )
    assert UNWITNESSED in _checks(via_parameter, _cases()[:-1], _source())


def test_other_computation_beside_the_caption_stays_refused():
    # The subtitle states its own arithmetic; masking the caption leaves it.
    source = (
        f"Previous Years\n\n{CAPTION}\n\n(Countable income is gross income "
        "multiplied by 2)\n\nEffective 10/01/2025\n\n" + _flat_table()
    )
    assert sc._captioned_poverty_income_tables(source)
    assert UNWITNESSED in _checks(_module(), _cases(), source)
