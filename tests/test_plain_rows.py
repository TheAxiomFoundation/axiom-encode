"""The slash and the plus of two plain table rows are no operators (#3181).

The Massachusetts chart, the Florida rows, the Illinois table and the sentences of
New York and Arizona are official texts. Every other text and all modules are made
up; they are not encoder outputs.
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
OTHER_SOURCES = (
    "us/statute/7/2014",
    "us/regulation/7/273/9",
    "us-ny/rulemaking/dos/state-register/synthetic/document-1",
    "us-ok/policy/okdhs/snap/synthetic/block-1",
    "us/form/irs/ty2026/synthetic/block-1",
    "ca/guidance/cra/synthetic/block-1",
)

MA_ROW = "Heating/Cooling SUA Nonheating SUA Phone SUA $945 $575 $66"
MA_PAGE = (
    "Effective 10/01/2026\n\n"
    "The Standard Utility Allowances (SUA) as referenced at 106 CMR 364.945.\n\n"
    f"{MA_ROW}\n\n"
    "The SUAs listed above do not apply to Bay State CAP households. The Bay State "
    "CAP SUA may be found on this site under Bay State CAP Standard Utility Allowance "
    "or at 106 CMR 366.910."
)
FL_ROWS = "1-3 Members $217 4 Members $229 5 Members $268 6+ Members $308"
FL_ADDITION = "Each Additional +$781 +$225* +$948 +$616 +$474\nMember Add\n"
IL_PAGE = (
    "PM 13-01-04\n\nThe standard deduction is determined by the number of active "
    "people in the SNAP household as follows:\n\nNumber in SNAP Unit Amount of "
    "Standard Deduction 1-3 Persons $205 4 Persons $219 5 Persons $257 6+ Persons $295"
)


def _read(text: str, citation: str) -> tuple[str, bool, set[str]]:
    with sc._unit_reading_scopes(citation, text):
        return (
            sc._without_manual_typography_operators(text),
            sc.source_states_explicit_computation(text, corpus_citation_path=citation),
            sc._formula_operation_kinds(text),
        )


@pytest.mark.parametrize(
    ("unit", "sign"),
    (
        (MA_PAGE, "g/C"),
        (MA_ROW, "g/C"),
        ("Heating/Cooling\nSUA  Phone SUA\n$1,945.50 $66", "g/C"),
        (FL_ROWS, "6+"),
        (FL_ROWS.replace(" 4 M", "\n\n4 M").replace(" 6+ ", "\n6+  "), "6+"),
        (FL_ROWS.replace("Members $", "Members: $"), "6+"),
        (FL_ROWS.replace("6+ Members $308", "6+ Members ($308)"), "6+"),
        (IL_PAGE, "6+"),
    ),
)
def test_a_plain_row_states_no_computation(unit, sign):
    masked, computes, kinds = _read(unit, GUIDANCE)
    assert unit.count(sign) == 1
    assert masked.replace(sign[0] + "\0" + sign[2:], sign) == unit != masked
    assert not computes
    in_words = unit.replace("Heating/", "Heating and ").replace("6+ ", "6 or more ")
    assert _read(in_words, GUIDANCE) == (in_words, False, kinds)


# The unit prints more than the row, or the row isn't complete.
NOT_PLAIN = (
    *(
        f"{MA_ROW}{behind}"
        for behind in (
            " less $50 for renters",
            "\n\nThe SUA above is deducted from income.",
            "\n\nThe SUAs listed above shall be disregarded.",
            "\n\nThe SUAs listed above do not apply to Bay State CAP households, which "
            "deduct $50.",
        )
    ),
    f"The SUA below is deducted from income.\n\n{MA_ROW}",
    "Heating/Cooling SUA Nonheating SUA Phone SUA $945 $575",
    "Heating/Cooling SUA Nonheating SUA $945 $575 $66",
    "Heating/Cooling SUA increase to $914",
    "Heating/Cooling costs SUA $945",
    f"Subtract the amount from income. {FL_ROWS}",
    f"{FL_ROWS} Subtract the amount from income.",
    f"{FL_ROWS} 8+ Children $308",
    f"{FL_ROWS} {FL_ROWS}",
    "1-3 Members $217 5 Members $268 6+ Members $308",
    "4 Members $229 5 Members $268 6+ Members $308",
    "1-5 Members $268 7+ Members $308",
    "1-3 Members $217 4-2 Members $229 3+ Members $308",
    "1-3 Members $217 4+ Members $229 5 Members $268",
    "1-3 Members $217 4+ Members $229 $268",
    "1-3 Members $217 4+ Members ($229",
    "6+ Members $308",
    # The words of the review. The amounts to add stand far behind the row.
    "6+ Members $308 base, each additional member +$225",
    f"{FL_ROWS} base, each additional member +$225",
    f"{FL_ROWS} {'Standard deductions for family size ' * 20}Each Additional +$781 +$225",
    # Florida prints its rows inside a page that also adds an amount.
    f"{FL_ADDITION}Standard Deductions Effective October 1, 2026 {FL_ROWS}",
)
SENTENCES = (
    "Pay $100/day for each day worked.",
    "The daily wage is $100/days worked.",
    "Lodging $40/day 4 days $160",
    "Lodging for medical care ($40/day if over 50 miles away).",
    "The first $50 per month of heating/cooling costs shall be disregarded.",
    "The standard allowance for heating/cooling is $1,100.",
    "Text of emergency/proposed rule: The amount is $1,100.",
    "The applicable factor is 24/7 of the base amount of $90.",
    "The line is open 24/7 for callers and costs $5.",
    "The credit is the amount on line 6+ days worked.",
    "A household of 10+ persons gets $308.",
)


@pytest.mark.parametrize("unit", (*NOT_PLAIN, *SENTENCES))
def test_any_other_text_keeps_its_signs(unit):
    masked, computes, kinds = _read(unit, GUIDANCE)
    assert masked == unit
    assert computes
    assert kinds


@pytest.mark.parametrize("unit", (MA_PAGE, FL_ROWS, IL_PAGE))
@pytest.mark.parametrize("citation", OTHER_SOURCES)
def test_other_sources_keep_their_signs(unit, citation):
    masked, computes, _kinds = _read(unit, citation)
    assert masked == unit
    assert computes


def test_a_text_outside_a_unit_keeps_its_signs():
    _read(FL_ROWS, MANUAL)
    assert sc._without_manual_typography_operators(FL_ROWS) == FL_ROWS


# --- what is asked of a module ------------------------------------------------


def _rule(name: str, formula: str, *, kind: str = "derived", dtype: str = "Money"):
    entity = "    entity: Household\n" if kind == "derived" else ""
    unit = "    unit: USD\n" if dtype == "Money" else ""
    return (
        f"  - name: {name}\n    kind: {kind}\n{entity}    dtype: {dtype}\n{unit}"
        "    period: Month\n    source: synthetic row\n    versions:\n"
        f"      - effective_from: '2026-10-01'\n        formula: |-\n          {formula}\n"
    )


def _checks(
    rules: list[str], cases: list[dict], source: str, citation: str, inputs: str = ""
) -> list:
    content = (
        "format: rulespec/v1\nmodule:\n  summary: Synthetic row.\n"
        f"  source_verification:\n    corpus_citation_path: {citation}\n"
        f"{inputs}rules:\n" + "".join(rules)
    )
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    issues = sc.analyze_complete_source_unit(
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
    return [(issue.check.split(":", 1)[1], str(issue)) for issue in issues]


def _case(**values: float) -> dict:
    """A case; the names in capitals are its outputs."""

    prefix = "us-fl:policies/dcf/synthetic/document-1"
    return {
        "name": "_".join(f"{key}_{value}" for key, value in values.items()),
        "period": "2026-10",
        "input": {
            f"{prefix}#input.{key}": value
            for key, value in values.items()
            if key.islower()
        },
        "output": {
            f"{prefix}#{key.lower()}": value
            for key, value in values.items()
            if key.isupper()
        },
    }


def test_three_printed_allowances_need_no_formula():
    amounts = {"HEATING_COOLING": 945, "NONHEATING": 575, "PHONE": 66}
    rules = [
        rule
        for name, value in amounts.items()
        for rule in (
            _rule(f"{name.lower()}_amount", str(value), kind="parameter"),
            _rule(name.lower(), f"{name.lower()}_amount"),
        )
    ]
    assert _checks(rules, [_case(**amounts)], MA_ROW, GUIDANCE) == []
    divided = MA_ROW.replace("Heating/", "Heating / ")
    assert [
        check for check, _text in _checks(rules, [_case(**amounts)], divided, GUIDANCE)
    ]


AMOUNTS = {1: 217, 2: 217, 3: 217, 4: 229, 5: 268, 6: 308}
TABLE = (
    _rule("deduction_table", "0", kind="parameter")
    .replace("    period:", "    indexed_by: size\n    period:")
    .replace(
        "formula: |-\n          0\n",
        "values:\n" + "".join(f"          {n}: {a}\n" for n, a in AMOUNTS.items()),
    )
)
LAST = _rule("last_size", "6", kind="parameter", dtype="Count")
CAPPED = _rule("deduction", "deduction_table[min(size, last_size)]")
UNCAPPED = _rule("deduction", "deduction_table[size]")
OPEN_END = "tests/boundary-unexercised"


def _deductions(*sizes: int, **more: float) -> list[dict]:
    return [_case(size=n, **more, DEDUCTION=AMOUNTS[min(n, 6)]) for n in sizes]


@pytest.mark.parametrize(
    "source",
    (
        FL_ROWS,
        FL_ROWS.replace("6+ Members $308", "6+ Members: $308"),
        FL_ROWS.replace("6+ Members $308", "6+ Members ($308)"),
    ),
)
def test_an_open_row_asks_for_a_case_above_it(source):
    rules = [LAST, TABLE, CAPPED]
    assert _checks(rules, _deductions(*range(1, 8)), source, MANUAL) == []
    ((check, text),) = _checks(rules, _deductions(*range(1, 7)), source, MANUAL)
    assert check == OPEN_END
    assert "`6+ Members` holds for every size from 6 up" in text
    assert "at 6 and at 7 that assert 308" in text


def _open_end_is_missing(rules: list[str], cases: list[dict], inputs: str = "") -> bool:
    found = [check for check, _text in _checks(rules, cases, FL_ROWS, MANUAL, inputs)]
    assert set(found) <= {OPEN_END}, found
    return bool(found)


def test_only_the_size_that_the_rule_reads_counts():
    counts = "inputs:\n" + "".join(
        f"  - name: {name}\n    entity: Household\n    dtype: Count\n    period: Month\n"
        for name in ("size", "age")
    )
    cases = _deductions(*range(1, 7), age=35)
    assert _open_end_is_missing([LAST, TABLE, UNCAPPED], cases, counts)
    # No case at 6, and an age that the rule doesn't read shows 6 and 7.
    ages = [*_deductions(*range(1, 6), 7, age=6), *_deductions(8, age=7)]
    assert _open_end_is_missing([LAST, TABLE, CAPPED], ages, counts)
    # A rule that also reads the age, which meets the last amount at 6 and at 35.
    reads_age = _rule("deduction", "if age < 0: 0 else: deduction_table[size]")
    cases += _deductions(6, age=6)
    assert _open_end_is_missing([LAST, TABLE, reads_age], cases, counts)
    cases += _deductions(7, age=35)
    assert not _open_end_is_missing([LAST, TABLE, CAPPED], cases, counts)


def test_the_row_asks_for_its_own_amount():
    capped_at_five = _rule("deduction", "deduction_table[min(size, last_size - 1)]")
    cases = [_case(size=n, DEDUCTION=AMOUNTS[min(n, 5)]) for n in range(1, 8)]
    assert _open_end_is_missing([LAST, TABLE, capped_at_five], cases)
    other_above = [*_deductions(*range(1, 7)), _case(size=7, DEDUCTION=0)]
    assert _open_end_is_missing([LAST, TABLE, CAPPED], other_above)
    assert _open_end_is_missing([LAST, TABLE, CAPPED], [_case(size=7, DEDUCTION=0)])


def test_another_output_doesnt_stand_for_the_table():
    allowance = _rule("allowance", "deduction_table[min(children, last_size)]")
    rules = [LAST, TABLE, UNCAPPED, allowance]
    above = [_case(children=n, ALLOWANCE=308) for n in (6, 9)]
    assert _open_end_is_missing(rules, [*_deductions(*range(1, 7)), *above])
    # Also one that never gets to the last row.
    assert _open_end_is_missing(rules, [*_deductions(5), *above])
    rules[2] = CAPPED
    assert not _open_end_is_missing(rules, [*_deductions(*range(1, 8)), *above])


def test_a_size_may_pass_through_another_rule():
    capped = _rule("counted_size", "min(size, last_size)", dtype="Count")
    deduction = _rule("deduction", "deduction_table[counted_size]")
    cases = [
        _case(size=n, COUNTED_SIZE=min(n, 6), DEDUCTION=AMOUNTS[min(n, 6)])
        for n in range(1, 8)
    ]
    assert not _open_end_is_missing([LAST, TABLE, capped, deduction], cases)


def test_a_closed_last_row_asks_for_no_further_case():
    closed = FL_ROWS.replace("6+ Members", "6 Members")
    cases = _deductions(*range(1, 7))
    assert _checks([LAST, TABLE, CAPPED], cases, closed, MANUAL) == []
