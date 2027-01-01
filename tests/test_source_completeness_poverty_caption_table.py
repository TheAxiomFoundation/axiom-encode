"""A percent-of-poverty caption over an income table the candidate encodes.

State manuals and regulations label a table of income limits with the rate it
was built from ("... Standard (130% of the Federal Poverty Level)", "100% of
Federal Poverty Level (FPL) monthly income", or a lead-in whose parenthetical
rate describes "the following amounts:"). The table amounts are the rule. The
check `complete-source-unit:tests/formula-branch-unwitnessed` read the rate as
a formula branch that no case can execute, so a candidate that encodes the
table as parameter values was refused.

The caption is released for this check only by a positive structure: the
caption line sits directly over complete dated size-indexed income tables, the
branch states no other computation, one derived rule is exactly the table
lookup `if S <= N: T[S] else: T[N] + (S - N) * E`, T and E are exactly the
published rows with their start dates, the asserted cases equal the amounts
computed from the source rows for a tabulated size and a size above N, and a
rate parameter appears only as the caption's single stated rate. The
known-bad twins stay refused: the same rate in an operative sentence, a table
the candidate encodes wrongly or with the wrong start date, any other formula
shape (a rate, an unread additional amount, a shifted size), a second table
that is not read, a missing witness, and a rate the caption does not state.

The source lines, amounts and candidates below are synthetic and test-made.
They are not policy text and not encoder outputs.
"""

from __future__ import annotations

import dataclasses
import functools
from datetime import date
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

# Not linear in the size, so a wrong largest size or table width shows.
AMOUNTS = (1100, 1500, 1900, 2350)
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


def _row(amounts, extra, start):
    return sc._IncomeTableRow(
        tuple(Decimal(amount) for amount in amounts), Decimal(extra), start
    )


def _decimal_rows(amounts=AMOUNTS, extra=EXTRA, start=date(2025, 10, 1)):
    return (_row(amounts, extra, start),)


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
        _row((1010, 1320, 1630), 310, date(2025, 1, 1)),
        _row((1040, 1360, 1680), 320, date(2026, 1, 1)),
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
    # A heading that does not end in an income noun, and a lead-in that does
    # not cap the following amounts.
    operative_heading = (
        "Ineligible If Gross Income Exceeds (130% of the Federal Poverty Level)"
    )
    assert sc._captioned_poverty_income_tables(_source(caption=operative_heading)) == ()
    lead_in = (
        "The maximum monthly income (130% of the current FPL) of synthetic "
        "units is computed from the following amounts:"
    )
    assert sc._captioned_poverty_income_tables(_source(caption=lead_in)) == ()


def test_a_table_without_its_own_effective_date_has_no_start():
    source = f"{CAPTION}\n\n{_flat_table()}"
    (table,) = sc._captioned_poverty_income_tables(source)
    assert table.rows == _decimal_rows(start=None)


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
    extra=EXTRA,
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
            f"        formula: |-\n          {extra}",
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


def _checks(content: str, cases: list[dict], source: str, **more) -> set[str]:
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
        **more,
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
    # The same lookup with the additional amount written first.
    swapped = (
        "if unit_size <= largest_tabulated_unit_size: "
        "income_standard_table[unit_size] else: "
        "income_standard_table[largest_tabulated_unit_size] + "
        "additional_participant_amount * (unit_size - largest_tabulated_unit_size)"
    )
    assert UNWITNESSED not in _checks(
        _module(limit_formula=swapped), _cases(), _source()
    )


def test_operative_rate_without_a_table_stays_refused():
    source = (
        "Previous Years\n\nGross income must not exceed 130 percent of the "
        "federal poverty level.\n\nEffective 10/01/2025\n\n" + _flat_table()
    )
    assert UNWITNESSED in _checks(_module(), _cases(), source)


def test_caption_whose_table_the_candidate_does_not_encode_stays_refused():
    # One size amount differs from the published row. The witnessed sizes 1
    # and 5 are right, so only the binding of the table refuses it.
    wrong = (1100, 1500, 1950, 2350)
    witnessed = [_cases()[0], _cases()[-1]]
    assert UNWITNESSED in _checks(_module(amounts=wrong), witnessed, _source())


def test_table_version_with_another_start_date_stays_refused():
    # Only the table's version moves; the additional amount keeps its date.
    moved = _module().replace(
        "effective_from: '2025-10-01'", "effective_from: '2023-10-01'", 1
    )
    assert UNWITNESSED in _checks(moved, _cases(), _source())
    # A table with no date of its own cannot be bound to a version.
    undated = f"{CAPTION}\n\n{_flat_table()}"
    assert UNWITNESSED in _checks(_module(), _cases(), undated)


ABOVE_TABLE = "if unit_size <= largest_tabulated_unit_size: income_standard_table[unit_size] else: "


def test_candidate_that_computes_the_limit_from_a_rate_stays_refused():
    rate = _parameter("poverty_rate", "Rate", "        formula: |-\n          1.35")
    for formula, extra_rules in (
        ("poverty_guideline * 1.35", ""),
        ("poverty_guideline * 165 / 100", ""),
        ("poverty_guideline * 13 / 10", ""),
        ("poverty_guideline * poverty_rate", rate),
        # A rate read from an input.
        ("poverty_guideline * unit_size", ""),
    ):
        module = _module(limit_formula=ABOVE_TABLE + formula, extra_rules=extra_rules)
        assert UNWITNESSED in _checks(module, _cases(), _source()), formula


def test_any_other_lookup_shape_stays_refused():
    for formula in (
        # The additional amount is never read.
        ABOVE_TABLE + "income_standard_table[largest_tabulated_unit_size]",
        # Off by one member above the table.
        ABOVE_TABLE + "income_standard_table[largest_tabulated_unit_size] + "
        "(unit_size - largest_tabulated_unit_size + 1) * additional_participant_amount",
        # A shifted size lookup.
        "if unit_size <= largest_tabulated_unit_size: "
        "income_standard_table[unit_size + 1] else: "
        "income_standard_table[largest_tabulated_unit_size] + "
        "(unit_size - largest_tabulated_unit_size) * additional_participant_amount",
        # A wrong largest size.
        "if unit_size <= 3: income_standard_table[unit_size] else: "
        "income_standard_table[3] + (unit_size - 3) * additional_participant_amount",
    ):
        assert UNWITNESSED in _checks(
            _module(limit_formula=formula), _cases(), _source()
        ), formula


def test_unread_amounts_do_not_bind_the_table():
    # The read additional amount is wrong; an unread parameter holds the
    # published amount.
    spare = _parameter(
        "spare_amount", "Money", f"        formula: |-\n          {EXTRA}"
    )
    assert UNWITNESSED in _checks(
        _module(extra=450, extra_rules=spare), _cases(), _source()
    )
    # A second captioned table is encoded but never read.
    second_amounts = (1400, 1900, 2400, 2900)
    source = (
        _source()
        + "\n\nSynthetic Elderly Income Standard (165% of the Federal Poverty Level)"
        "\n\nEffective 10/01/2025\n\n" + _flat_table(second_amounts, 500)
    )
    values = "\n".join(f"          {s}: {a}" for s, a in enumerate(second_amounts, 1))
    unread = _parameter(
        "elderly_income_standard_table",
        "Money\n    unit: USD\n    indexed_by: unit_size",
        f"        values:\n{values}",
    ) + _parameter(
        "elderly_additional_amount", "Money", "        formula: |-\n          500"
    )
    assert UNWITNESSED in _checks(_module(extra_rules=unread), _cases(), source)


def test_another_rule_that_reads_the_limit_stays_refused():
    eligible = """  - name: income_eligible
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    source: synthetic income standard
    versions:
      - effective_from: '2025-10-01'
        formula: |-
          poverty_guideline >= maximum_monthly_income
"""
    assert UNWITNESSED in _checks(_module(extra_rules=eligible), _cases(), _source())


def test_lookup_without_both_witnesses_stays_refused():
    # No case above the largest tabulated size.
    assert UNWITNESSED in _checks(_module(), _cases()[:-1], _source())
    # No tabulated size.
    assert UNWITNESSED in _checks(_module(), _cases()[-1:], _source())


def test_rate_parameter_the_caption_does_not_state_stays_refused():
    # A wrong single rate, unread.
    wrong = UNREAD_RATE.replace("1.30", "1.35")
    assert UNWITNESSED in _checks(_module(extra_rules=wrong), _cases(), _source())
    # A caption with two rates and an unread rate parameter for one of them.
    two_rates = _source(
        caption="Synthetic Monthly Income Standard "
        "(130% or 165% of the Federal Poverty Level)"
    )
    assert UNWITNESSED not in _checks(_module(), _cases(), two_rates)
    assert UNWITNESSED in _checks(_module(extra_rules=UNREAD_RATE), _cases(), two_rates)


def test_other_computation_beside_the_caption_stays_refused():
    # The subtitle states its own arithmetic; masking the caption leaves it.
    source = (
        f"Previous Years\n\n{CAPTION}\n\n(Countable income is gross income "
        "multiplied by 2)\n\nEffective 10/01/2025\n\n" + _flat_table()
    )
    assert sc._captioned_poverty_income_tables(source)
    assert UNWITNESSED in _checks(_module(), _cases(), source)


def test_a_bare_rate_line_or_a_changed_table_head_is_not_a_caption_run():
    # A rate with no income noun over a table is an operation on the table.
    bare = _source(caption="130% of the Federal Poverty Level")
    assert sc._captioned_poverty_income_tables(bare) == ()
    # A later table of the run with another head is another table.
    other_head = _flat_table((1000, 1400, 1800, 2200), 380).replace(
        "Maximum Monthly Income", "Maximum Net Monthly Income"
    )
    changed = _source() + "\n\nEffective 10/01/2024\n\n" + other_head
    assert sc._captioned_poverty_income_tables(changed) == ()


def test_a_period_label_that_only_ends_a_period_has_no_start():
    header = "Household Size | 1 | 2 | 3 | Each Additional Member"
    source = (
        "100% of Federal Poverty Level (FPL) monthly income\n\n"
        f"{header} Until 9/30/25 | $1,010 | $1,320 | $1,630 | $310"
    )
    (table,) = sc._captioned_poverty_income_tables(source)
    assert table.rows == (_row((1010, 1320, 1630), 310, None),)


def test_rows_of_two_captions_never_merge_into_one_table():
    earlier = (1000, 1400, 1800, 2200)
    source = (
        _source()
        + "\n\nSynthetic Elderly Income Standard (165% of the Federal Poverty Level)"
        "\n\nEffective 10/01/2024\n\n" + _flat_table(earlier, EXTRA)
    )
    earlier_values = "\n".join(
        f"          {size}: {amount}" for size, amount in enumerate(earlier, 1)
    )
    merged = _module().replace(
        "    versions:\n      - effective_from: '2025-10-01'\n        values:",
        "    versions:\n      - effective_from: '2024-10-01'\n        values:\n"
        f"{earlier_values}\n      - effective_from: '2025-10-01'\n        values:",
        1,
    )
    # The additional amount also carries both start dates.
    merged = merged.replace(
        f"formula: |-\n          {EXTRA}\n",
        f"formula: |-\n          {EXTRA}\n      - effective_from: '2024-10-01'\n"
        f"        formula: |-\n          {EXTRA}\n",
        1,
    )
    assert merged.count("2024-10-01") == 2
    assert UNWITNESSED in _checks(merged, _cases(), source)


def test_a_wrong_asserted_value_stays_refused():
    cases = _cases()
    cases[1]["output"][f"{PREFIX}#maximum_monthly_income"] = 1501
    assert UNWITNESSED in _checks(_module(), cases, _source())


def test_the_size_must_be_the_count_input_that_indexes_the_table():
    # The table is indexed by another input.
    other_index = _module().replace(
        "indexed_by: unit_size", "indexed_by: poverty_guideline"
    )
    assert UNWITNESSED in _checks(other_index, _cases(), _source())
    # The size input is not a Count.
    not_count = _module().replace(
        "  - name: unit_size\n    entity: Household\n    dtype: Count",
        "  - name: unit_size\n    entity: Household\n    dtype: Money",
    )
    assert "dtype: Money" in not_count.split("rules:")[0]
    assert UNWITNESSED in _checks(not_count, _cases(), _source())


RULE_LEVEL_READER = """  - name: income_eligible
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    source: synthetic income standard
    effective_from: '2025-10-01'
    formula: |-
      poverty_guideline >= maximum_monthly_income
"""


def test_twin_reader_rule_level_formula():
    # The reader of the limit with its formula at rule level, not in versions.
    cases = _cases()
    for case in cases:
        case["output"][f"{PREFIX}#income_eligible"] = False
    assert UNWITNESSED in _checks(
        _module(extra_rules=RULE_LEVEL_READER), cases, _source()
    )


def test_rate_reader_rule_level():
    # A rule-level formula that reads the allowed caption rate parameter.
    rate_rule = (
        UNREAD_RATE
        + """  - name: rate_limit
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    source: synthetic income standard
    effective_from: '2025-10-01'
    formula: |-
      poverty_guideline * poverty_level_ratio
"""
    )
    cases = _cases()
    for case in cases:
        case["output"][f"{PREFIX}#rate_limit"] = 1300
    assert UNWITNESSED in _checks(_module(extra_rules=rate_rule), cases, _source())


def _two_dated_tables(later_amounts, *, later_start="10/01/2026"):
    source = (
        _source()
        + f"\n\nEffective {later_start}\n\n"
        + _flat_table(later_amounts, EXTRA)
    )
    month, day, year = later_start.split("/")
    iso = f"{year}-{month}-{day}"
    values = "\n".join(
        f"          {size}: {amount}" for size, amount in enumerate(later_amounts, 1)
    )
    module = _module().replace(
        "    versions:\n      - effective_from: '2025-10-01'\n        values:",
        f"    versions:\n      - effective_from: '{iso}'\n        values:\n"
        f"{values}\n      - effective_from: '2025-10-01'\n        values:",
        1,
    )
    module = module.replace(
        f"formula: |-\n          {EXTRA}\n",
        f"formula: |-\n          {EXTRA}\n      - effective_from: '{iso}'\n"
        f"        formula: |-\n          {EXTRA}\n",
        1,
    )
    return source, module


def test_twin_unequal_widths_nonlinear():
    # The later table has five sizes; the lookup keeps the largest size 4.
    later = (1150, 1550, 1950, 2400, 2800)
    source, module = _two_dated_tables(later)
    assert len(sc._captioned_poverty_income_tables(source)[0].rows) == 2
    late = {
        "name": "later_size_1",
        "period": "2026-11",
        "input": {f"{PREFIX}#input.unit_size": 1},
        "output": {f"{PREFIX}#maximum_monthly_income": 1150},
    }
    assert UNWITNESSED in _checks(module, [*_cases(), late], source)
    # The same run with equal widths is released.
    source, module = _two_dated_tables((1150, 1550, 1950, 2400))
    assert UNWITNESSED not in _checks(module, [*_cases(), late], source)


def test_duplicate_row_dates_stay_refused():
    source, module = _two_dated_tables(
        (1150, 1550, 1950, 2400), later_start="10/01/2025"
    )
    assert UNWITNESSED in _checks(module, _cases(), source)


def test_twin_N_parameter_wrong():
    module = _module().replace(
        "formula: |-\n          4\n", "formula: |-\n          3\n", 1
    )
    assert "          3\n" in module
    assert UNWITNESSED in _checks(module, _cases(), _source())


def test_undated_rows_with_undated_versions_stay_refused():
    undated = f"{CAPTION}\n\n{_flat_table()}"
    module = _module().replace("- effective_from: '2025-10-01'\n        ", "- ")
    assert "effective_from" not in module
    assert UNWITNESSED in _checks(module, _cases(), undated)


def test_other_table_heads_and_subtitles_are_not_recognized():
    # A one-line table head without Income.
    allotment = _flat_table().replace(
        "Maximum Monthly Income", "Maximum Monthly Allotment"
    )
    assert sc._captioned_poverty_income_tables(_source(table=allotment)) == ()
    # Two parenthetical subtitles.
    two = f"{CAPTION}\n\n(First note)\n\n(Second note)\n\nEffective 10/01/2025\n\n"
    assert sc._captioned_poverty_income_tables(two + _flat_table()) == ()
    assert sc._captioned_poverty_income_tables(
        f"{CAPTION}\n\n(First note)\n\nEffective 10/01/2025\n\n" + _flat_table()
    )


def _released_call(monkeypatch):
    """The release function and the arguments of its released call."""
    release = sc._formula_branch_is_bound_income_table_caption
    calls = []

    def capture(branch, **kwargs):
        result = release(branch, **kwargs)
        calls.append((branch, kwargs, result))
        return result

    monkeypatch.setattr(sc, "_formula_branch_is_bound_income_table_caption", capture)
    assert UNWITNESSED not in _checks(_module(), _cases(), _source())
    released = [(branch, kwargs) for branch, kwargs, result in calls if result]
    assert released
    branch, kwargs = released[0]
    assert release(branch, **kwargs)
    return release, branch, kwargs


def test_branch_under_a_computation_chapeau_stays_refused(monkeypatch):
    release, branch, kwargs = _released_call(monkeypatch)
    chapeau = (0, 1, "Multiply the standard by the unit size:")
    assert not release(
        dataclasses.replace(branch, computation_chapeaux=(chapeau,)), **kwargs
    )


def test_size_that_is_also_a_rule_stays_refused(monkeypatch):
    release, branch, kwargs = _released_call(monkeypatch)
    rule = kwargs["parameter_rules"]["additional_participant_amount"]
    for key in ("parameter_rules", "principal_rules"):
        rules = {**kwargs[key], "unit_size": rule}
        assert not release(branch, **{**kwargs, key: rules})


def test_case_size_that_is_not_a_positive_whole_count_stays_refused(monkeypatch):
    release, branch, kwargs = _released_call(monkeypatch)
    for members, asserted in ((0, AMOUNTS[-1]), ("1.5", AMOUNTS[0])):
        case = {
            "period": "2025-11",
            "input": {f"{PREFIX}#input.unit_size": members},
            "output": {f"{PREFIX}#maximum_monthly_income": asserted},
        }
        asserted_by_rule = {
            name: [*cases, case] for name, cases in kwargs["asserted_by_rule"].items()
        }
        assert not release(branch, **{**kwargs, "asserted_by_rule": asserted_by_rule})


def test_release_needs_the_local_rules(monkeypatch):
    release, branch, kwargs = _released_call(monkeypatch)
    assert not release(branch, **{**kwargs, "local_rules": None})


def _limit_reader(kind: str, formula: str, dtype: str = "Money") -> str:
    entity = "" if kind == "parameter" else "    entity: Household\n"
    return f"""  - name: income_reader
    kind: {kind}
{entity}    dtype: {dtype}
    period: Month
    source: synthetic income standard
    versions:
      - effective_from: '2025-10-01'
        formula: |-
          {formula}
"""


def test_rules_with_computed_formulas_stay_refused():
    # Parameter and relation formulas that read the limit or apply a rate.
    for kind, formula, dtype in (
        ("parameter", "poverty_guideline * 1.35", "Money"),
        ("parameter", "poverty_guideline * 1.3", "Money"),
        ("parameter", "maximum_monthly_income * 1.3", "Money"),
        ("parameter", "poverty_guideline <= maximum_monthly_income * 1.3", "Judgment"),
        (
            "source_relation",
            "poverty_guideline >= maximum_monthly_income * 1.3",
            "Judgment",
        ),
        (
            "data_relation",
            "poverty_guideline >= maximum_monthly_income * 1.3",
            "Judgment",
        ),
    ):
        module = _module(extra_rules=_limit_reader(kind, formula, dtype))
        assert UNWITNESSED in _checks(module, _cases(), _source()), (kind, formula)
    # A derived alias of the limit stays released.
    module = _module(extra_rules=_limit_reader("derived", "maximum_monthly_income"))
    assert UNWITNESSED not in _checks(module, _cases(), _source())


def test_local_rules_beyond_the_lookup_and_the_caption_rate_stay_refused():
    # An unread literal parameter, a derived Rate rule, a Decimal parameter
    # with another rate, and a derived literal.
    for kind, formula, dtype in (
        ("parameter", "250", "Money"),
        ("derived", "1.35", "Rate"),
        ("derived", "1.65", "Rate"),
        ("derived", "0.35", "Rate"),
        ("parameter", "1.35", "Decimal"),
        ("derived", "250", "Money"),
    ):
        reader = _limit_reader(kind, formula, dtype)
        for extra_rules in (reader, UNREAD_RATE + reader):
            module = _module(extra_rules=extra_rules)
            assert UNWITNESSED in _checks(module, _cases(), _source()), (
                kind,
                formula,
                dtype,
            )
    # The caption's single rate as a parameter stays released.
    assert UNWITNESSED not in _checks(
        _module(extra_rules=UNREAD_RATE), _cases(), _source()
    )


def test_more_than_one_lookup_rule_stays_refused():
    second = _limit_reader(
        "derived",
        "if unit_size <= 4: income_standard_table[unit_size] else: "
        "income_standard_table[4] + (unit_size - 4) * additional_participant_amount",
    )
    assert UNWITNESSED in _checks(_module(extra_rules=second), _cases(), _source())


START = "      - effective_from: '2025-10-01'\n"


def _after_last_start(module: str, line: str) -> str:
    # The last version start in the module is the lookup rule's.
    index = module.rindex(START) + len(START)
    return module[:index] + line + module[index:]


def test_end_dates_and_other_version_forms_stay_refused():
    end = "        effective_to: '2025-11-30'\n"
    module = _module()
    extra_version = START + f"        formula: |-\n          {EXTRA}\n"
    variants = {
        "table end": module.replace(
            START + "        values:", START + end + "        values:", 1
        ),
        "extra end": module.replace(
            extra_version, START + end + f"        formula: |-\n          {EXTRA}\n", 1
        ),
        "lookup end": _after_last_start(module, end),
        "lookup to": _after_last_start(module, "        to: '2025-11-30'\n"),
        "from alias": module.replace(
            START + "        values:", "      - from: '2025-10-01'\n        values:", 1
        ),
        "lookup starts on no row date": module[: module.rindex(START)]
        + START.replace("2025-10-01", "2025-11-01")
        + module[module.rindex(START) + len(START) :],
        "rule-level start": module.replace(
            "    versions:\n", "    effective_from: '2025-10-01'\n    versions:\n", 1
        ),
    }
    for name, variant in variants.items():
        assert variant != module, name
        assert UNWITNESSED in _checks(variant, _cases(), _source()), name


def test_parameter_holding_the_caption_rate_in_percent_points_stays_refused():
    # Not a Rate dtype, but its value is the caption rate.
    points = _parameter(
        "poverty_points", "Decimal", "        formula: |-\n          130"
    )
    assert UNWITNESSED in _checks(_module(extra_rules=points), _cases(), _source())


def test_a_later_table_without_its_own_effective_line_has_no_start():
    source = _source() + "\n\n" + _flat_table((1150, 1550, 1950, 2400), EXTRA)
    (table,) = sc._captioned_poverty_income_tables(source)
    assert [row.start for row in table.rows] == [date(2025, 10, 1), None]


def test_rule_versions_without_a_start_or_with_two_forms_stay_refused(monkeypatch):
    release, branch, kwargs = _released_call(monkeypatch)
    local = kwargs["local_rules"]
    literal = {"kind": "parameter", "versions": [{"formula": "250"}]}
    no_versions = {"kind": "parameter", "versions": []}
    for rule in (literal, no_versions):
        assert not release(
            branch, **{**kwargs, "local_rules": {**local, "other_amount": rule}}
        )
    table = dict(local["income_standard_table"])
    table["versions"] = [{**version, "formula": "0"} for version in table["versions"]]
    assert not release(
        branch,
        **{
            **kwargs,
            "local_rules": {**local, "income_standard_table": table},
            "parameter_rules": {
                **kwargs["parameter_rules"],
                "income_standard_table": table,
            },
        },
    )


def test_table_heads_and_labels_outside_the_layouts_are_not_recognized():
    # A one-line head without Size, or without Maximum, Standard or Limit.
    for old, new in (("Unit Size", "Unit Count"), ("Maximum Monthly", "Monthly")):
        table = _flat_table().replace(old, new)
        assert table != _flat_table()
        assert sc._captioned_poverty_income_tables(_source(table=table)) == ()
    # A pipe head whose sizes skip one, and a pipe row label with no digit.
    caption = "100% of Federal Poverty Level (FPL) monthly income"
    row = " Period A 1/1/25 - | $1,010 | $1,320 | $1,630 | $310"
    for header, rows in (
        ("Household Size | 1 | 2 | 4 | Each Additional Member", row),
        (
            "Household Size | 1 | 2 | 3 | Each Additional Member",
            " Current | $1,010 | $1,320 | $1,630 | $310",
        ),
    ):
        source = f"{caption}\n\n{header}{rows}"
        assert sc._captioned_poverty_income_tables(source) == ()
    assert sc._captioned_poverty_income_tables(
        f"{caption}\n\nHousehold Size | 1 | 2 | 3 | Each Additional Member{row}"
    )


def test_a_subtitle_after_a_table_ends_the_run():
    later = _flat_table((1150, 1550, 1950, 2400), EXTRA)
    source = _source() + "\n\n(Synthetic note)\n\nEffective 10/01/2026\n\n" + later
    (table,) = sc._captioned_poverty_income_tables(source)
    assert table.rows == _decimal_rows()


def test_a_lead_in_with_another_verb_is_not_a_caption():
    lead_in = (
        "Effective 10/01/2025\n\nThe maximum monthly income (130% of the current "
        "FPL) of synthetic units may not reduce the following amounts:\n\n"
    )
    assert sc._captioned_poverty_income_tables(lead_in + _flat_table()) == ()


def test_lookup_table_and_rule_level_forms_stay_refused():
    # A later lookup version that applies a rate instead of the lookup.
    source, module = _two_dated_tables((1150, 1550, 1950, 2400))
    lookup = module.rindex("        formula: |-\n          if unit_size")
    after = module.index("\n", module.index("else:", lookup)) + 1
    rate_version = (
        "      - effective_from: '2026-10-01'\n"
        "        formula: |-\n          poverty_guideline * 1.3\n"
    )
    assert UNWITNESSED in _checks(
        module[:after] + rate_version + module[after:], _cases(), source
    )
    # An extra table version with amounts that no source row has.
    invented = "\n".join(
        f"          {size}: {amount}"
        for size, amount in enumerate((9000, 9100, 9200, 9300), 1)
    )
    extra_table = _module().replace(
        "    versions:\n" + START + "        values:",
        "    versions:\n      - effective_from: '2026-10-01'\n        values:\n"
        f"{invented}\n" + START + "        values:",
        1,
    )
    # The additional amount starting on a date that no row has.
    extra_version = START + f"        formula: |-\n          {EXTRA}\n"
    early_extra = _module().replace(
        extra_version, extra_version.replace("2025-10-01", "2023-10-01"), 1
    )
    variants = [extra_table, early_extra]
    # Rule-level end dates, the `from` alias and a rule-level formula.
    for line in (
        "    effective_to: '2025-11-30'\n",
        "    to: '2025-11-30'\n",
        "    from: '2025-10-01'\n",
        "    formula: '0'\n",
    ):
        variants.append(
            _module().replace(
                "  - name: income_standard_table\n",
                "  - name: income_standard_table\n" + line,
                1,
            )
        )
    for variant in variants:
        assert variant != _module()
        assert UNWITNESSED in _checks(variant, _cases(), _source())


def test_parameter_or_relation_that_only_names_the_limit_stays_refused():
    for kind, dtype in (("parameter", "Money"), ("source_relation", "Money")):
        module = _module(
            extra_rules=_limit_reader(kind, "maximum_monthly_income", dtype)
        )
        assert UNWITNESSED in _checks(module, _cases(), _source()), kind


def test_table_or_additional_amount_that_is_not_a_parameter_stays_refused(
    monkeypatch,
):
    release, branch, kwargs = _released_call(monkeypatch)
    for name in ("income_standard_table", "additional_participant_amount"):
        parameters = {
            key: rule for key, rule in kwargs["parameter_rules"].items() if key != name
        }
        assert not release(branch, **{**kwargs, "parameter_rules": parameters})


def test_duplicate_row_dates_with_matching_versions_stay_refused(monkeypatch):
    # Two tables with one start date; the versions match both rows and the
    # witnesses avoid the size where they differ.
    release, branch, kwargs = _released_call(monkeypatch)
    later = (AMOUNTS[0], AMOUNTS[1] + 10, *AMOUNTS[2:])
    source = _source() + "\n\nEffective 10/01/2025\n\n" + _flat_table(later, EXTRA)
    assert len(sc._captioned_poverty_income_tables(source)[0].rows) == 2
    table = dict(kwargs["parameter_rules"]["income_standard_table"])
    (version,) = table["versions"]
    table["versions"] = [
        version,
        {**version, "values": dict(zip(range(1, 5), later, strict=True))},
    ]
    rules = {"income_standard_table": table}
    cases = [
        case
        for case in kwargs["asserted_by_rule"]["maximum_monthly_income"]
        if case["input"][f"{PREFIX}#input.unit_size"] in {1, 5}
    ]
    assert len(cases) == 2
    assert not release(
        dataclasses.replace(branch, text=source),
        **{
            **kwargs,
            "parameter_rules": {**kwargs["parameter_rules"], **rules},
            "local_rules": {**kwargs["local_rules"], **rules},
            "asserted_by_rule": {"maximum_monthly_income": cases},
        },
    )


def test_imported_parameters_outside_the_literal_rate_forms_stay_refused(
    monkeypatch,
):
    # Parameters that only the import brings in: the local-rule check does
    # not see them.
    release, branch, kwargs = _released_call(monkeypatch)

    def version(formula):
        return {"effective_from": "2025-10-01", "formula": formula}

    imported = {
        "empty versions": {"kind": "parameter", "versions": []},
        "no start": {"kind": "parameter", "versions": [{"formula": "250"}]},
        "computed": {
            "kind": "parameter",
            "versions": [version("poverty_guideline * 1.3")],
        },
        "names the limit": {
            "kind": "parameter",
            "versions": [version("maximum_monthly_income")],
        },
        "rate dtype, other rate": {
            "kind": "parameter",
            "dtype": "Rate",
            "versions": [version("1.35")],
        },
        "caption rate in points": {
            "kind": "parameter",
            "dtype": "Decimal",
            "versions": [version("130")],
        },
    }
    for label, rule in imported.items():
        parameters = {**kwargs["parameter_rules"], "imported_value": rule}
        assert not release(branch, **{**kwargs, "parameter_rules": parameters}), label
    # An imported literal and the caption's own rate stay released.
    for formula, dtype in (("250", "Money"), ("1.30", "Rate")):
        rule = {"kind": "parameter", "dtype": dtype, "versions": [version(formula)]}
        parameters = {**kwargs["parameter_rules"], "imported_value": rule}
        assert release(branch, **{**kwargs, "parameter_rules": parameters}), formula


def test_literal_largest_size_must_be_the_largest_tabulated_size(monkeypatch):
    release, branch, kwargs = _released_call(monkeypatch)
    lookup = kwargs["principal_rules"]["maximum_monthly_income"]
    for largest, released in (("4", True), ("3", False)):
        rule = {
            **lookup,
            "versions": [
                {
                    **version,
                    "formula": str(version["formula"]).replace(
                        "largest_tabulated_unit_size", largest
                    ),
                }
                for version in lookup["versions"]
            ],
        }
        rules = {
            "principal_rules": {"maximum_monthly_income": rule},
            "local_rules": {
                **{
                    name: value
                    for name, value in kwargs["local_rules"].items()
                    if name != "largest_tabulated_unit_size"
                },
                "maximum_monthly_income": rule,
            },
            "parameter_rules": {
                name: value
                for name, value in kwargs["parameter_rules"].items()
                if name != "largest_tabulated_unit_size"
            },
        }
        assert release(branch, **{**kwargs, **rules}) is released, largest
