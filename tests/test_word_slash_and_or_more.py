"""A slash between two words is no division, and "6+ Members" is no addition (#3181).

Three stored October 2026 SNAP pages were read as computations through their
slash or plus sign alone: "Heating/Cooling SUA ... $945", "The standard allowance
for heating/cooling" and "6+ Members $308". The quoted rows are the official
texts; every other sentence and all modules are made up. They are not encoder
outputs.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

GUIDANCE = "us-ma/guidance/dta/eligibility-charts/synthetic/page-1"
MANUAL = "us-fl/manual/dcf/synthetic/document-1"
RULEMAKING = "us-ny/rulemaking/dos/state-register/synthetic/document-1"
STATUTE = "us/statute/7/2014"

MA_ROW = (
    "The Standard Utility Allowances (SUA) as referenced at 106 CMR 364.945.\n\n"
    "Heating/Cooling SUA Nonheating SUA Phone SUA $945 $575 $66"
)
NY_ROW = (
    "The standard allowance for heating/cooling consists of the\n"
    "costs for heating and/or cooling the residence, electricity not used to heat\n"
    "or cool the residence, cooking fuel, sewage, trash collection and water fees."
)
FL_ROW = "1-3 Members $217 4 Members $229 5 Members $268 6+ Members $308"


# U.S. guidance that states no amount reads every slash between two words as
# prose already. So the unit around each text states one.
AMOUNT = " The fee is $25."


def _computes(text: str, citation: str = GUIDANCE) -> bool:
    with sc._us_manual_prose_scope(citation, unit_source_text=text + AMOUNT):
        return sc.source_states_explicit_computation(
            text, corpus_citation_path=citation
        )


def _kinds(text: str, citation: str = GUIDANCE) -> set[str]:
    with sc._us_manual_prose_scope(citation, unit_source_text=text + AMOUNT):
        return sc._formula_operation_kinds(text)


# --- a slash that joins two words, or states a rate ---------------------------

JOINED = (
    MA_ROW,
    NY_ROW,
    # The line of the New York register breaks after the slash.
    "A household is not entitled to the standard allowance for heating/\n"
    "cooling unless it receives a payment.",
    "The medical/surgical limit is $500 or less.",
    "Each applicant/recipient pays $5 and signs the form him/herself.",
    "The premium is N/A for a child, and $30 for an adult.",
    "Enter Y/N for each member.",
    "A provider d/b/a Harbor Care receives $90.",
    # A number or a size of the same thing is a second name, not a divisor.
    "The fee depends on the percentage/number of rebates issued.",
    "All Family Sizes Household/Family Size 138% FPL",
    # Words for a rate, like "30 hours per week".
    "A member who works 30 hours/week keeps the $50.",
    "The budget states a per member/per month rate of $239.",
)


@pytest.mark.parametrize("text", JOINED)
@pytest.mark.parametrize("citation", (GUIDANCE, MANUAL, RULEMAKING, STATUTE))
def test_a_slash_between_two_words_is_no_division(text, citation):
    assert not _computes(text, citation)
    assert "divide" not in _kinds(text, citation)


RATES = (
    # Block 4 of Arizona's page on medical expenses.
    "Lodging for medical care ($40/day if over 50 miles away).",
    "Medical travel (23.5¢/mile for car, or actual bus or taxi fare).",
    "The premium is $30/mo for one child and $5/visit.",
    "Countable income is less than $1,050.00/month.",
    "The wage is at least $15/hour.",
    "The line is open 24/7 for callers.",
)


@pytest.mark.parametrize("text", RATES)
@pytest.mark.parametrize("citation", (GUIDANCE, MANUAL, STATUTE))
def test_a_stated_rate_is_no_division(text, citation):
    assert not _computes(text, citation)
    assert "divide" not in _kinds(text, citation)


DIVISIONS = (
    "The amount is income / 12.",
    "The amount is gross income/12.",
    "The amount is income / household size.",
    "Count 1/2 of the income.",
    # Two words, and the second one divides.
    "The amount is income/household size.",
    "The amount is income/number of members.",
    "The average is payments/number of paid weeks.",
    "The share is benefit days/days in the month.",
    "Het bedrag per dag is de toelage/aantal dagen.",
    "Le montant par jour est la prime/nombre de jours.",
    "The share is the deficit/total deficit of the group.",
    "The average is income/months worked.",
    "The share is rent_paid/months_counted.",
    # One-letter names.
    "The share is a/b.",
    "The full tax is due if T/A is greater than 0.90.",
    "The share is income/n, where n is the number of members.",
    # The sentence prints an operator or names an operation.
    "Net = income/size of the unit",
    "The result is (income/expenses) × 100.",
    "Take the ratio income/expenses of the unit.",
    "The wage is 40 hours x $15/hour.",
    "The share is income/expenses x rate.",
    # Main sees this subtraction through the slash alone.
    "The deduction is rent/mortgage less $50.",
    # Block 9 of Arizona's page: the monthly part of a quarterly bill.
    "($75 ÷ 3 months = $25/month)",
    "Mileage: 50 miles × 23.5¢/mile = $11.75",
    # A bare number, or an amount per something else, keeps its slash.
    "The allowance is 945/month.",
    "The support is $63,000/the number of lines.",
    "The allowance is $945/household.",
    "The ratio 24/7 = 3.43 is used.",
)


@pytest.mark.parametrize("text", DIVISIONS)
@pytest.mark.parametrize("citation", (GUIDANCE, RULEMAKING, STATUTE))
def test_a_division_keeps_its_slash(text, citation):
    assert "divide" in _kinds(text, citation)


@pytest.mark.parametrize("text", DIVISIONS)
def test_a_division_is_a_computation(text):
    assert _computes(text)


def test_an_operator_in_another_sentence_leaves_the_words_alone():
    text = "The heating/cooling allowance is $945. Net = income/size of the unit"
    masked = sc._without_manual_typography_operators(text)
    assert masked == text.replace("heating/", "heating\x00")
    assert "divide" in _kinds(text) and _computes(text)


def test_a_multiplication_beside_joined_words_asks_for_no_division():
    text = "The heating/cooling allowance is 80 percent of the actual cost of $945."
    assert _computes(text)
    assert "divide" not in _kinds(text)


# --- "6+ Members" -----------------------------------------------------------

OR_MORE = (
    FL_ROW,
    "A household of 10+ persons gets $308.",
    "A parent with 60+ months is not eligible for the $90.",
    "2 children $26,401 3+children $31,801",
    "Standard deduction (6+ persons) $299",
    # The last label of a table by size, before an amount and before a word.
    "1-3 $209 4 $223 5 $261 6+ $299",
    "Family Size 1 2 3 4 5 6 7 8+ Albany $214 $219",
)


@pytest.mark.parametrize("text", OR_MORE)
@pytest.mark.parametrize("citation", (GUIDANCE, MANUAL, STATUTE))
def test_or_more_is_no_addition(text, citation):
    assert not _computes(text, citation)
    assert "add" not in _kinds(text, citation)


ADDITIONS = (
    "The amount is 448 + 225 for each additional member.",
    "The amount is 6+4.",
    "Take 6 + Members of the unit.",
    "Take 6+ 4 for the unit.",
    "Take 6+ Fee for the unit.",
    # One label before is no table.
    "Take 5 6+ Fee for the unit.",
    "Take line 12+ line 13.",
)


@pytest.mark.parametrize("text", ADDITIONS)
def test_an_addition_keeps_its_plus(text):
    assert _computes(text)
    assert "add" in _kinds(text)


@pytest.mark.parametrize(
    "text",
    (
        "$448 + $225 for each additional member",
        "The amount is $448 plus +$225 for each additional member.",
        "Each Additional +$781 +$225 +$948",
        "$448+ $225 for each additional member",
    ),
)
def test_an_amount_for_each_further_member_stays_an_addition(text):
    assert "add" in _kinds(text)
    assert sc._without_manual_typography_operators(text) == text


# --- what is asked of a module ------------------------------------------------


def _parameter(name: str, amount: int) -> str:
    return f"""  - name: {name}
    kind: parameter
    dtype: Money
    unit: USD
    period: Month
    source: synthetic row
    versions:
      - effective_from: '2026-10-01'
        formula: |-
          {amount}
"""


def _derived(name: str, formula: str) -> str:
    return f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: Money
    unit: USD
    period: Month
    source: synthetic row
    versions:
      - effective_from: '2026-10-01'
        formula: |-
          {formula}
"""


def _module(citation: str, *rules: str, inputs: str = "") -> str:
    return (
        "format: rulespec/v1\nmodule:\n  summary: Synthetic row.\n"
        f"  source_verification:\n    corpus_citation_path: {citation}\n"
        f"{inputs}rules:\n" + "".join(rules)
    )


def _issues(content: str, cases: list[dict], source: str, citation: str) -> list:
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    return list(
        sc.analyze_complete_source_unit(
            content,
            source,
            corpus_citation_path=citation,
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
        ).issues
    )


ALLOWANCES = {"heating_cooling": 945, "nonheating": 575, "phone": 66}
MA_LABELS = "Heating/Cooling SUA Nonheating SUA Phone SUA $945 $575 $66"


def _allowances() -> tuple[str, list[dict]]:
    rules = [_parameter(f"{name}_amount", value) for name, value in ALLOWANCES.items()]
    rules += [_derived(f"{name}_allowance", f"{name}_amount") for name in ALLOWANCES]
    prefix = "us-ma:policies/dta/eligibility-charts/synthetic/page-1"
    case = {
        "name": "amounts",
        "period": "2026-10",
        "input": {},
        "output": {
            f"{prefix}#{name}_allowance": value for name, value in ALLOWANCES.items()
        },
    }
    return _module(GUIDANCE, *rules), [case]


def test_three_allowances_under_a_slash_label_need_no_formula():
    content, cases = _allowances()
    assert _issues(content, cases, MA_LABELS, GUIDANCE) == []
    divided = MA_LABELS.replace("Heating/Cooling SUA", "Heating SUA / Cooling SUA")
    assert [
        issue.check.split(":", 1)[1]
        for issue in _issues(content, cases, divided, GUIDANCE)
    ] == ["formula-output/branch-without-output"]


FL_AMOUNTS = {1: 217, 2: 217, 3: 217, 4: 229, 5: 268, 6: 308}
FL_PREFIX = "us-fl:policies/dcf/synthetic/document-1"
OPEN_END = "complete-source-unit:tests/boundary-unexercised"


def _deduction(sizes, *, dtype: str = "Count", name: str = "household_size"):
    values = "\n".join(f"          {size}: {a}" for size, a in FL_AMOUNTS.items())
    table = f"""  - name: standard_deduction_table
    kind: parameter
    dtype: Money
    unit: USD
    indexed_by: {name}
    period: Month
    source: synthetic row
    versions:
      - effective_from: '2026-10-01'
        values:
{values}
"""
    largest = """  - name: largest_tabulated_household_size
    kind: parameter
    dtype: Count
    period: Month
    source: synthetic row
    versions:
      - effective_from: '2026-10-01'
        formula: |-
          6
"""
    inputs = (
        f"inputs:\n  - name: {name}\n    entity: Household\n"
        f"    dtype: {dtype}\n    period: Month\n"
    )
    formula = f"standard_deduction_table[min({name}, largest_tabulated_household_size)]"
    content = _module(
        MANUAL,
        largest,
        table,
        _derived("standard_deduction", formula),
        inputs=inputs,
    )
    cases = [
        {
            "name": f"size_{size}",
            "period": "2026-10",
            "input": {f"{FL_PREFIX}#input.{name}": size},
            "output": {f"{FL_PREFIX}#standard_deduction": FL_AMOUNTS[min(size, 6)]},
        }
        for size in sizes
    ]
    return content, cases


def test_an_open_ended_row_needs_no_addition():
    content, cases = _deduction(range(1, 8))
    assert _issues(content, cases, FL_ROW, MANUAL) == []


def test_an_open_ended_row_asks_for_a_case_above_it():
    content, cases = _deduction(range(1, 7))
    (issue,) = _issues(content, cases, FL_ROW, MANUAL)
    assert issue.check == OPEN_END
    assert "`6+ Members $308` holds for every count from 6 up" in issue
    assert (issue.expected, issue.found) == ("case above 6 Members", "no case above 6")
    # A larger household beside another amount doesn't show the row's amount.
    cases.append(
        {
            "name": "wrong_amount",
            "period": "2026-10",
            "input": {f"{FL_PREFIX}#input.household_size": 7},
            "output": {f"{FL_PREFIX}#standard_deduction": 0},
        }
    )
    assert OPEN_END in {i.check for i in _issues(content, cases, FL_ROW, MANUAL)}


def test_a_size_of_another_number_type_counts_by_its_name():
    content, cases = _deduction(range(1, 7), dtype="Decimal")
    assert OPEN_END in {i.check for i in _issues(content, cases, FL_ROW, MANUAL)}
    content, cases = _deduction(range(1, 8), dtype="Decimal")
    assert OPEN_END not in {i.check for i in _issues(content, cases, FL_ROW, MANUAL)}


def test_a_closed_last_row_asks_for_no_further_case():
    content, cases = _deduction(range(1, 7))
    closed = FL_ROW.replace("6+ Members", "6 Members")
    assert _issues(content, cases, closed, MANUAL) == []
