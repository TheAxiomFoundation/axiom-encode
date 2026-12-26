"""A name or a rate with a slash is no division, "6+ Members" no addition (#3181).

Four stored October 2026 SNAP pages were read as computations through one sign
alone: "Heating/Cooling SUA ... $945", "The standard allowance for heating/cooling",
"$40/day" and "6+ Members $308". The quoted rows and the sentences marked as such are
official texts; every other sentence and all modules are made up. They are not
encoder outputs.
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
IN_SCOPE = (GUIDANCE, MANUAL, RULEMAKING)
OUT_OF_SCOPE = (
    "us/statute/7/2014",
    "us/regulation/7/273/9",
    "us-ok/policy/okdhs/snap/synthetic/block-1",
    "us/form/irs/ty2026/synthetic/block-1",
    "ca/guidance/cra/synthetic/block-1",
    "be/regulation/arrete/synthetic/article-1",
)

MA_ROW = (
    "The Standard Utility Allowances (SUA) as referenced at 106 CMR 364.945.\n\n"
    "Heating/Cooling SUA Nonheating SUA Phone SUA $945 $575 $66"
)
NY_ROW = (
    "The standard allowance for heating/cooling consists of the\n"
    "costs for heating and/or cooling the residence, electricity not used to heat\n"
    "or cool the residence, cooking fuel, sewage, trash collection and water fees."
)
AZ_ROWS = (
    "Lodging for medical care ($40/day if over 50 miles away).",
    "Medical travel (23.5¢/mile for car, or actual bus or taxi fare).",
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


def _masked(text: str, citation: str = GUIDANCE) -> str:
    with sc._us_manual_prose_scope(citation, unit_source_text=text + AMOUNT):
        return sc._without_manual_typography_operators(text)


# --- a slash in a name, and in a stated rate ----------------------------------

NAMES_AND_RATES = (
    MA_ROW,
    NY_ROW,
    # The line of the New York register breaks after the slash.
    "A household is not entitled to the standard allowance for heating/\n"
    "cooling unless it receives a payment.",
    "Text of emergency/proposed rule: Clauses (a) to (c) are amended.",
    *AZ_ROWS,
    "The daily limit is $1,500/day or less.",
    "The line is open 24/7 for callers.",
)


@pytest.mark.parametrize("text", NAMES_AND_RATES)
@pytest.mark.parametrize("citation", IN_SCOPE)
def test_a_name_and_a_rate_state_no_division(text, citation):
    assert not _computes(text, citation)
    assert "divide" not in _kinds(text, citation)


DIVISIONS = (
    "The amount is income / 12.",
    "The amount is gross income/12.",
    "The amount is income/household size.",
    "The amount is income/number of members.",
    "The share is a/b.",
    "The share is rent_paid/months_counted.",
    "The full tax is due if T/A is greater than 0.90.",
    "Count 1/2 of the income.",
    "Net = income/size of the unit",
    # Block 9 of Arizona's page: the monthly part of a quarterly bill.
    "($75 ÷ 3 months = $25/month)",
    "Mileage: 50 miles × 23.5¢/mile = $11.75",
    # A manual of Washington State: hours of work at the minimum wage.
    "This would only be 5 hours, as $100 / $18.29/hr. = 5.68 or 5 hours.",
    # A bare number, another period, an amount per something else.
    "The allowance is 40/day.",
    "The wage is at least $15/hour.",
    "Unearned income is subject to the $20/month general exclusion.",
    "The allowance is $945/household.",
    "The support is $63,000/the number of lines.",
    "The ratio 24/7 = 3.43 is used.",
    # A longer list of words.
    "The allowance for heating/cooling/electricity is $945.",
    "The allowance is heating/income.",
)


@pytest.mark.parametrize("text", DIVISIONS)
@pytest.mark.parametrize("citation", (GUIDANCE, RULEMAKING))
def test_a_division_keeps_its_slash(text, citation):
    assert _computes(text, citation)
    assert "divide" in _kinds(text, citation)


# Every other slash between two words reads as before. In these official
# sentences, shortened here, it is the only sign of a computation stated in words.
OTHER_WORD_SLASHES = (
    # California, All County Letter 06-31.
    "The first $50 per month of current child/spousal support paid to or on behalf "
    "of an assistance unit shall be disregarded when determining benefit amount.",
    # HUD notice PIH 2023-27.
    "PHAs/MFH Owners must include the value of assets disposed of in excess of the "
    "consideration received.",
    "PHAs/MFH Owners are required to factor in the COLA when determining SS and SSI "
    "annual income.",
    # Made up: words that state no computation are not told apart either.
    "The applicant/recipient pays $5.",
    "Elderly/Disabled households have a limit of $4,500.",
)


@pytest.mark.parametrize("text", OTHER_WORD_SLASHES)
@pytest.mark.parametrize("citation", (GUIDANCE, RULEMAKING))
def test_other_words_keep_their_slash(text, citation):
    assert _masked(text, citation) == text
    assert _computes(text, citation)


# The sentence states an operation, and this sign alone makes it a computation.
STATED_OPERATIONS = (
    "The heating/cooling allowance is the actual cost less $50.",
    "The heating/cooling allowance is $350 ($400-$50).",
    "The heating/cooling allowance is $2,500 ($2,000 + $500).",
    "Heating/cooling costs $500, prior payments -$200, remaining $300.",
    "The heating/cooling cost shall be averaged over the months it covers.",
    "The heating/cooling cost shall be annualized.",
    "The heating/cooling cost is prorated among the units.",
    "The agency deducts the heating/cooling cost from earnings.",
    "The heating/cooling allowance shall be reduced by the amount already paid.",
    "The heating/cooling allowance is reduced by the contribution of the tenant.",
    "Raise the heating/cooling allowance for larger homes by $21.15.",
    "The heating/cooling allowance is the product of cost and share.",
    "The household keeps one half of the heating/cooling allowance.",
    "Use the amounts by which the heating/cooling costs increased.",
    "The heating/cooling allowance of two units equals $100.",
    "The heating/cooling allowance is set by allocating the bill.",
    "The heating/cooling allowance is rounded down.",
    "The heating/cooling cost of step one is then trended.",
    "Convert the heating/cooling bill to monthly amounts.",
    "The limit is the lesser of the actual cost and $40/day.",
    "Lodging is 3 nights x $40/day.",
)


@pytest.mark.parametrize("text", STATED_OPERATIONS)
@pytest.mark.parametrize("citation", (GUIDANCE, RULEMAKING))
def test_a_sentence_that_states_an_operation_keeps_its_slash(text, citation):
    assert _masked(text, citation) == text
    assert _computes(text, citation)


@pytest.mark.parametrize(
    "text",
    (
        "The heating/cooling allowance is between $25 - $50.",
        "The heating/cooling allowance is $945 or less.",
        "The heating/cooling allowance equals or exceeds the bill of $90.",
        "An increase of any size is reported by the heating/cooling supplier.",
    ),
)
def test_words_that_only_look_like_an_operation_leave_the_name_alone(text):
    assert _masked(text) == text.replace("heating/", "heating\x00")


def test_an_operator_in_another_sentence_leaves_the_name_alone():
    text = "The heating/cooling allowance is $945. Net = income/size of the unit"
    assert _masked(text) == text.replace("heating/", "heating\x00")
    assert "divide" in _kinds(text) and _computes(text)


def test_a_multiplication_beside_the_name_asks_for_no_division():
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
@pytest.mark.parametrize("citation", IN_SCOPE)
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
    # The sentence states an operation, as in New York's employment manual.
    "Training with actual hours prorated for 20+ hours weekly counts.",
)


@pytest.mark.parametrize("text", ADDITIONS)
def test_an_addition_keeps_its_plus(text):
    assert _computes(text)
    assert "add" in _kinds(text)


def test_a_page_that_adds_an_amount_for_each_further_member_keeps_its_plus():
    # Florida's page: the row stands in one run of text with the amounts to add.
    text = (
        "10 $9,224 $2,291 $11,184 Each Additional +$781 +$225* +$948 Member Add "
        "Food Assistance Deductions Telephone Standard $ 58 Standard Deductions "
        + FL_ROW
    )
    assert _masked(text, MANUAL) == text
    assert _computes(text, MANUAL)


def test_a_last_label_that_leads_to_an_addition_keeps_its_plus():
    # Louisiana's flat grant amounts: households above 18 persons.
    text = (
        "16 $1,514 17 $1,582 18 $1,678 18+ See Note 1 Note 1: To determine the amount "
        "for households exceeding 18 persons, add the flat grant amount for the number "
        "in excess of 18 to the flat grant amount for 18 persons and subtract $100."
    )
    assert _masked(text, MANUAL) == text
    assert "add" in _kinds(text, MANUAL)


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
    assert _masked(text) == text


# --- every other source -------------------------------------------------------


@pytest.mark.parametrize("text", (MA_ROW, *AZ_ROWS, FL_ROW, "Open 24/7 for callers."))
@pytest.mark.parametrize("citation", OUT_OF_SCOPE)
def test_other_sources_read_these_signs_as_before(text, citation):
    assert _masked(text, citation) == text
    # "23.5¢/mile" is no computation there either: "¢" is no part of an operand.
    assert _computes(text, citation) == ("¢" not in text)


def test_a_text_without_a_source_reads_as_before():
    assert sc._without_manual_typography_operators(MA_ROW) == MA_ROW
    assert sc.source_states_explicit_computation(MA_ROW)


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


def test_a_row_that_still_asks_for_an_addition_asks_for_no_further_case():
    # One finding is enough: the page keeps the demand for a formula that adds.
    page = "Each Additional +$781 +$225* +$948 Member Add " + FL_ROW
    content, cases = _deduction(range(1, 7))
    found = {i.check for i in _issues(content, cases, page, MANUAL)}
    assert OPEN_END not in found
    assert "complete-source-unit:formula-output/branch-without-output" in found


def test_a_size_of_another_number_type_counts_by_its_name():
    content, cases = _deduction(range(1, 7), dtype="Decimal")
    assert OPEN_END in {i.check for i in _issues(content, cases, FL_ROW, MANUAL)}
    content, cases = _deduction(range(1, 8), dtype="Decimal")
    assert OPEN_END not in {i.check for i in _issues(content, cases, FL_ROW, MANUAL)}


def test_a_closed_last_row_asks_for_no_further_case():
    content, cases = _deduction(range(1, 7))
    closed = FL_ROW.replace("6+ Members", "6 Members")
    assert _issues(content, cases, closed, MANUAL) == []
