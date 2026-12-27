"""The excess of the greater of two incomes over an amount: 26 U.S.C. 32(a)(2)(B)."""

from __future__ import annotations

import copy
import functools
import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us/statute/26/32/a"
HERE = "us:statutes/26/32/a#"
WAGES = "us:statutes/26/32/c/2#input.employee_compensation"
CLAUSE = (
    "the phaseout percentage of so much of the adjusted gross income (or, if greater, "
    "the earned income) of the taxpayer for the taxable year as exceeds the phaseout "
    "amount"
)
# The stored text, with one numbered part a line.
LAW = (
    "(1) In general In the case of an eligible individual, there shall be allowed as a "
    "credit against the tax imposed by this subtitle for the taxable year an amount "
    "equal to the credit percentage of so much of the taxpayer’s earned income for the "
    "taxable year as does not exceed the earned income amount.\n\n"
    "(2) Limitation The amount of the credit allowable to a taxpayer under paragraph "
    "(1) for any taxable year shall not exceed the excess (if any) of—\n"
    "(A) the credit percentage of the earned income amount, over\n"
    f"(B) {CLAUSE}."
)
INCOME = "eitc_phase_out_income"
EARNED = "earned_income_of_taxpayer"
REDUCTION = "eitc_reduction"


IMPORTS = {
    "earned_income": "us:statutes/26/32/c/2",
    "eitc_phase_out_rate": "us:statutes/26/32/b",
    "eitc_phase_out_start": "us:statutes/26/32/b",
}


def _derived(name, formula):
    imports = [
        {
            "path": "versions[0].formula",
            "kind": "import",
            "import": {"target": f"{module}#{output}", "output": output},
        }
        for output, module in IMPORTS.items()
        if output in re.findall(r"\w+", formula)
    ]
    return {
        "name": name,
        "kind": "derived",
        "entity": "TaxUnit",
        "dtype": "Money",
        "period": "Year",
        "source": "26 U.S.C. 32(a)(2)(B)",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": CLAUSE,
                        },
                    },
                    *imports,
                ]
            }
        },
        "versions": [{"effective_from": "2021-01-01", "formula": formula}],
    }


def _module(**formulas):
    """The rules of paragraph (2)(B). A formula of None leaves its rule out."""

    written = {
        EARNED: "earned_income",
        INCOME: f"max(adjusted_gross_income, {EARNED})",
        REDUCTION: f"eitc_phase_out_rate * max(0, {INCOME} - eitc_phase_out_start)",
        **formulas,
    }
    return {
        "format": "rulespec/v1",
        "imports": [f"{module}#{output}" for output, module in IMPORTS.items()],
        "rules": [_derived(name, text) for name, text in written.items() if text],
    }


def _case(adjusted, earned, income=None):
    return {
        "name": f"adjusted gross income {adjusted}, earned income {earned}",
        "period": {
            "period_kind": "tax_year",
            "start": "2026-01-01",
            "end": "2026-12-31",
        },
        "input": {HERE + "input.adjusted_gross_income": adjusted, WAGES: earned},
        "output": {
            HERE + EARNED: earned,
            HERE + INCOME: max(adjusted, earned) if income is None else income,
        },
    }


# The adjusted gross income stands below the earned income once, and above it once.
PAIR = (_case(24000, 26000), _case(27000, 26000))


def _open(payload, cases, *, law=LAW):
    """The findings that ask for a pair of cases on the greater of the two incomes."""

    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False),
        law,
        corpus_citation_path=CITATION,
        test_cases=list(cases),
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues
    return [
        issue
        for issue in issues
        if "require paired positive/blocking" in issue and "(or, if " in issue
    ]


def test_two_cases_on_either_side_of_the_earned_income_show_the_words():
    assert not _open(_module(), PAIR)
    assert not _open(_module(), PAIR[::-1])
    assert _open(_module(), PAIR[:1])


def test_the_floor_of_the_excess_may_stand_last():
    formula = f"eitc_phase_out_rate * max({INCOME} - eitc_phase_out_start, 0)"
    assert not _open(_module(**{REDUCTION: formula}), PAIR)


def test_the_order_of_the_two_incomes_is_free():
    formula = f"max({EARNED}, adjusted_gross_income)"
    assert not _open(_module(**{INCOME: formula}), PAIR)


def _local(name, cases=PAIR):
    """The module and the pair with the earned income as an input of this file."""

    payload = _module(**{EARNED: None, INCOME: f"max(adjusted_gross_income, {name})"})
    payload["imports"] = payload["imports"][1:]
    pair = copy.deepcopy(cases)
    for case in pair:
        case["input"][HERE + f"input.{name}"] = case["input"].pop(WAGES)
        del case["output"][HERE + EARNED]
    return payload, pair


@pytest.mark.parametrize("name", ["earned_income", "earned_income_of_taxpayer"])
def test_a_local_input_may_have_the_printed_name_or_its_owner_too(name):
    assert not _open(*_local(name))


@pytest.mark.parametrize("earned", [23000, 23999])
def test_the_earned_income_may_be_the_one_that_moves(earned):
    cases = (_case(24000, 26000), _case(24000, earned))
    assert not _open(*_local("earned_income", cases))
    # An imported income that moves is another module's result, which this check
    # doesn't work out.
    assert _open(_module(), cases)


@pytest.mark.parametrize("moved", [27000, 27000.55])
def test_equal_incomes_do_not_show_that_the_other_one_decides(moved):
    # From equal to greater, the income that moves is the result of both cases.
    cases = (_case(26000, 26000), _case(26000, 27000))
    assert _open(*_local("earned_income", cases))
    cases = (_case(26000.25, 26000), _case(26000.25, moved))
    assert not _open(*_local("earned_income", cases))


@pytest.mark.parametrize(
    "name",
    ["income", "investment_income", "earned_income_of_spouse"],
)
def test_an_income_with_another_name_stays_open(name):
    assert _open(*_local(name))


ADJUSTED, FIRST = "adjusted_gross_income", (24000, 26000)


@pytest.mark.parametrize(
    ("formula", "amount"),
    [
        (f"min({ADJUSTED}, {EARNED})", min),
        (f"{ADJUSTED} + {EARNED}", lambda *incomes: sum(incomes)),
        (ADJUSTED, lambda adjusted, earned: adjusted),
        (EARNED, lambda adjusted, earned: earned),
        (f"min(max({ADJUSTED}, {EARNED}), 900000)", max),
        (f"max({ADJUSTED}, {EARNED}) + 1", lambda *incomes: max(incomes) + 1),
        (f"max({ADJUSTED}, {EARNED}, 25000)", lambda *incomes: max(*incomes, 25000)),
        (f"max({ADJUSTED}, {EARNED} - 500)", lambda a, e: max(a, e - 500)),
        (f"max({ADJUSTED}, {ADJUSTED})", lambda adjusted, earned: adjusted),
        # Right in every case, but not the one form.
        (
            f"if {ADJUSTED} > {EARNED}: {ADJUSTED} else: {EARNED}",
            max,
        ),
    ],
)
@pytest.mark.parametrize("honest", [True, False])
def test_any_other_formula_stays_open(formula, amount, honest):
    # The cases assert what the rule gives, or what the law gives.
    cases = [
        _case(a, e, amount(a, e) if honest else None)
        for a, e in (FIRST, (27000, 26000))
    ]
    assert _open(_module(**{INCOME: formula}), cases)


@pytest.mark.parametrize(
    "cases",
    [
        # The same income is the greater one in both cases, or they are equal in one.
        (_case(24000, 26000), _case(25000, 26000)),
        (_case(28000, 26000), _case(27000, 26000)),
        (_case(26000, 26000), _case(27000, 26000)),
        (_case(24000, 26000), _case(26000, 26000)),
        # Both incomes move.
        (_case(24000, 26000), _case(27000, 25000)),
        # A case asserts the smaller income.
        (_case(24000, 26000, 24000), _case(27000, 26000)),
        (_case(24000, 26000), _case(27000, 26000, 26000)),
    ],
)
def test_a_pair_that_does_not_show_the_greater_income_deciding_stays_open(cases):
    assert _open(_module(), cases)


def _changed(change):
    pair = copy.deepcopy(PAIR)
    change(pair)
    return pair


@pytest.mark.parametrize(
    "change",
    [
        lambda pair: pair[1]["period"].update(start="2027-01-01", end="2027-12-31"),
        lambda pair: pair[1]["input"].update({HERE + "input.other": 1}),
        lambda pair: [
            case["input"].update({HERE + "input.other": index})
            for index, case in enumerate(pair)
        ],
        lambda pair: pair[1]["output"].pop(HERE + INCOME),
        # Nothing says what the imported earned income is.
        lambda pair: [case["output"].pop(HERE + EARNED) for case in pair],
        lambda pair: [case["input"].pop(HERE + f"input.{ADJUSTED}") for case in pair],
    ],
)
def test_a_pair_that_leaves_something_open_stays_open(change):
    assert _open(_module(), _changed(change))


@pytest.mark.parametrize(
    "reduction",
    [
        None,
        # Nothing exceeds an amount here, it can fall below zero, or it goes the
        # wrong way round.
        f"eitc_phase_out_rate * {INCOME}",
        f"eitc_phase_out_rate * ({INCOME} - eitc_phase_out_start)",
        f"eitc_phase_out_rate * max(0, {INCOME} + eitc_phase_out_start)",
        f"eitc_phase_out_rate * max(1, {INCOME} - eitc_phase_out_start)",
        f"eitc_phase_out_rate * min(0, {INCOME} - eitc_phase_out_start)",
        f"eitc_phase_out_rate * max(0, eitc_phase_out_start - {INCOME})",
        # The excess is taken from one income, beside the greater one or without it.
        f"eitc_phase_out_rate * max(0, {ADJUSTED} - eitc_phase_out_start)",
        f"max(0, {INCOME} - eitc_phase_out_start) + 0 * {ADJUSTED}",
        f"max(0, {INCOME} - {EARNED})",
    ],
)
def test_the_excess_is_taken_from_the_greater_income(reduction):
    assert _open(_module(**{REDUCTION: reduction}), PAIR)


@pytest.mark.parametrize(
    "words",
    [
        ("(or, if greater, the earned income)", "(or, if greater, the wages)"),
        ("adjusted gross income (or", "taxable income (or"),
        ("(or, if greater,", "(or, if less,"),
        (" as exceeds the phaseout amount", ""),
        ("as exceeds", "as does not exceed"),
        ("so much of the adjusted", "the adjusted"),
        (" of the taxpayer for", " of the spouse for"),
        # Only "of the taxpayer" lets a name end in `_of_taxpayer`.
        (" of the taxpayer for", " for"),
        ("the phaseout amount.", "the phaseout amount, if a joint return is filed."),
    ],
)
def test_another_sentence_stays_as_it_was(words):
    law = LAW.replace(*words)
    assert law != LAW
    payload = _module()
    for rule in payload["rules"]:
        source = rule["metadata"]["proof"]["atoms"][0]["source"]
        source["excerpt"] = f"{CLAUSE}.".replace(*words)
    assert _open(payload, PAIR, law=law)


def test_the_rule_quotes_its_own_sentence():
    payload = _module()
    (income,) = [rule for rule in payload["rules"] if rule["name"] == INCOME]
    source = income["metadata"]["proof"]["atoms"][0]["source"]
    source["excerpt"] = "the credit percentage of the earned income amount, over"
    assert _open(payload, PAIR)
    source["excerpt"] = "adjusted gross income (or, if greater, the earned income)"
    assert not _open(payload, PAIR)
