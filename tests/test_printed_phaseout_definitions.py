"""The two "(or, if greater, earned income)" definitions of Rev. Proc. 2026-35, § 3.06."""

from __future__ import annotations

import copy
import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us/guidance/irs/rev-proc-2026-35/section-3.06"
HERE = "us:policies/irs/rev-proc-2026-35/section-3/06#"
EARNED = "us:statutes/26/32/c/2#earned_income"
WAGES = "us:statutes/26/32/c/2#input.employee_compensation"
BEGUN = (
    'The "threshold phaseout amount" is the amount of adjusted gross income (or, if '
    "greater, earned income) above which the maximum amount of the credit begins to "
    "phase out."
)
COMPLETE = (
    'The "completed phaseout amount" is the amount of adjusted gross income (or, if '
    "greater, earned income) at or above which no credit is allowed."
)
HEADING = (
    "Item One Qualifying Child Two Qualifying Children Three or More Qualifying "
    "Children No Qualifying Children"
)
LAW = f"""(1) In general. {BEGUN} {COMPLETE}

{HEADING}
Threshold Phaseout Amount (Married Filing Jointly) $32,170 $32,170 $32,170 $18,730
Completed Phaseout Amount (Married Filing Jointly) $60,787 $68,029 $72,512 $27,684
Threshold Phaseout Amount (All other filing statuses) $24,660 $24,660 $24,660 $11,210
Completed Phaseout Amount (All other filing statuses) $53,277 $60,519 $65,002 $20,164
"""
CELLS = {
    ("threshold", "joint"): {0: 18730, 1: 32170, 2: 32170, 3: 32170},
    ("completed", "joint"): {0: 27684, 1: 60787, 2: 68029, 3: 72512},
    ("threshold", "other"): {0: 11210, 1: 24660, 2: 24660, 3: 24660},
    ("completed", "other"): {0: 20164, 1: 53277, 2: 60519, 3: 65002},
}
GREATER = "max(adjusted_gross_income, earned_income)"
OUTPUTS = {
    (word, column): f"eitc_printed_phaseout_{verb}_{column}"
    for word, verb in (("threshold", "begun"), ("completed", "complete"))
    for column in ("joint", "other")
}
BOTH = {"threshold", "completed"}


def _amount(word, column):
    return f"eitc_printed_{word}_phaseout_amount_{column}"


def _table(word, column):
    return f"eitc_{word}_phaseout_amounts_{column}"


def _derived(name, formula, sentence, dtype="Judgment"):
    source = {"corpus_citation_path": CITATION, "excerpt": sentence}
    return {
        "name": name,
        "kind": "derived",
        "entity": "TaxUnit",
        "dtype": dtype,
        "period": "Year",
        "metadata": {
            "proof": {
                "atoms": [
                    {"path": "versions[0].formula", "kind": "formula", "source": source}
                ]
            }
        },
        "versions": [_version(formula=formula)],
    }


def _version(**content):
    return {
        "effective_from": "2027-01-01",
        "effective_to": "2027-12-31",
        **content,
    }


def _module():
    rules = []
    for (word, column), cells in CELLS.items():
        sentence = BEGUN if word == "threshold" else COMPLETE
        sign = ">" if word == "threshold" else ">="
        table = _table(word, column)
        rules += [
            {
                "name": table,
                "kind": "parameter",
                "dtype": "Money",
                "indexed_by": "qualifying_child_count",
                "versions": [_version(values=dict(cells))],
            },
            _derived(
                _amount(word, column),
                f"{table}[min(qualifying_child_count, 3)]",
                HEADING,
                "Money",
            ),
            _derived(
                OUTPUTS[word, column],
                f"{GREATER} {sign} {_amount(word, column)}",
                sentence,
            ),
        ]
    return {"format": "rulespec/v1", "rules": rules}


def _rule(payload, name):
    return next(rule for rule in payload["rules"] if rule["name"] == name)


def _write(payload, name, formula):
    _rule(payload, name)["versions"][0]["formula"] = formula
    return payload


def _pair(word, column, *, children=0, adjusted=None, earned=None, key=None):
    """The adjusted gross income stays just short of the amount."""

    limit = CELLS[word, column][min(children, 3)]
    short = limit if word == "threshold" else limit - 1
    adjusted = short if adjusted is None else adjusted
    return [
        {
            "name": f"{word} {column} {children} {result}",
            "period": {
                "period_kind": "tax_year",
                "start": "2027-01-01",
                "end": "2027-12-31",
            },
            "input": {
                HERE + "input.qualifying_child_count": children,
                HERE + "input.adjusted_gross_income": adjusted,
                key or HERE + "input.earned_income": amount,
            },
            "output": {HERE + OUTPUTS[word, column]: result},
        }
        for amount, result in zip(
            earned or (short - 700, short + 1), ("not_holds", "holds")
        )
    ]


def _cases(**changed):
    """One pair for each output; ``threshold_joint=...`` replaces one of them."""

    return [
        case
        for word, column in OUTPUTS
        for case in changed.get(f"{word}_{column}", _pair(word, column))
    ]


def _findings(payload, cases, *, law=LAW, citation=CITATION):
    result = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False),
        law,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return [i for i in result.issues if "require paired positive/blocking" in i]


def _open(*arguments, **options):
    findings = _findings(*arguments, **options)
    return {w for w in BOTH for f in findings if f'The "{w} phaseout amount"' in f}


def test_the_four_outputs_with_their_pairs_show_both_definitions():
    assert _open(_module(), _cases()) == set()


@pytest.mark.parametrize("children", [1, 2, 3, 5])
def test_any_number_of_children_may_carry_a_pair(children):
    pair = _pair("completed", "other", children=children)
    assert _open(_module(), _cases(completed_other=pair)) == set()


@pytest.mark.parametrize(
    "form",
    [
        "max(earned_income, adjusted_gross_income) > {}",
        "{} < max(adjusted_gross_income, earned_income)",
        "({} < max(earned_income, adjusted_gross_income))",
    ],
)
def test_the_order_of_the_comparison_is_free(form):
    amount = _amount("threshold", "joint")
    payload = _write(
        _module(), OUTPUTS["threshold", "joint"], form.replace("{}", amount)
    )
    assert _open(payload, _cases()) == set()


def _imported(payload):
    payload["imports"] = [EARNED]
    return payload


def _imported_cases():
    return [case for key in OUTPUTS for case in _pair(*key, key=WAGES)]


def test_an_imported_earned_income_is_known_from_the_two_results():
    assert _open(_imported(_module()), _imported_cases()) == set()
    # The input of another module moves nothing here without the import.
    assert _open(_module(), _imported_cases()) == BOTH
    # Nor does an input of this module move the import.
    own = [case for key in OUTPUTS for case in _pair(*key, key=HERE + "input.wages")]
    assert _open(_imported(_module()), own) == BOTH
    # A value of its own for an imported amount makes the case unclear.
    unclear = _imported_cases()
    for case in unclear:
        case["input"][HERE + "input.earned_income"] = 5
    assert _open(_imported(_module()), unclear) == BOTH


# The rules that an outside review found, each as the output for joint returns or for
# all other statuses. `{}` is that output's own amount.
WRONG_FORMULAS = [
    "adjusted_gross_income > {}",
    "earned_income > {}",
    "min(adjusted_gross_income, earned_income) > {}",
    "max(earned_income, investment_income) > {}",
    "max(gross_income, earned_income) > {}",
    "0 * max(adjusted_gross_income, earned_income) + earned_income > {}",
    "if joint: adjusted_gross_income > {} else: "
    "max(adjusted_gross_income, earned_income) > {}",
    "max(adjusted_gross_income, earned_income) > {} + 0.50",
    "max(adjusted_gross_income, earned_income) >= {}",
    "max(adjusted_gross_income, earned_income) <= {}",
    "not (max(adjusted_gross_income, earned_income) <= {})",
    "max(adjusted_gross_income, earned_income, 0) > {}",
    "max(adjusted_gross_income, earned_income) > {} or "
    "(earned_income > {} / 2 and earned_income < {} - 1)",
    "max(adjusted_gross_income, earned_income) > {} and qualifying_child_count == 0",
    "max(adjusted_gross_income, earned_income) > 18730",
    "max(adjusted_gross_income, earned_income) > "
    "eitc_threshold_phaseout_amounts_joint[min(qualifying_child_count, 3)]",
    "max(adjusted_gross_income, earned_income) > "
    "eitc_printed_completed_phaseout_amount_joint",
]


@pytest.mark.parametrize("formula", WRONG_FORMULAS)
def test_any_other_formula_stays_open(formula):
    name = OUTPUTS["threshold", "joint"]
    payload = _write(
        _module(), name, formula.replace("{}", _amount("threshold", "joint"))
    )
    assert _open(payload, _cases()) == {"threshold"}


def test_the_joint_amount_for_all_other_statuses_stays_open():
    payload = _module()
    formula = f"{GREATER} > {_amount('threshold', 'joint')}"
    _write(payload, OUTPUTS["threshold", "other"], formula)
    # A right pair for the other amount too, so that only the column is wrong.
    pair = _pair("threshold", "joint", adjusted=11_000, earned=(10_000, 18_731))
    for case in pair:
        case["output"] = {
            HERE + OUTPUTS["threshold", "other"]: value
            for value in case["output"].values()
        }
    assert _open(payload, _cases(threshold_other=pair)) == {"threshold"}


@pytest.mark.parametrize(
    "dates",
    [
        ("2026-01-01", "2026-12-31"),
        ("2027-01-01", "2028-12-31"),
        ("2026-01-01", "2027-12-31"),
    ],
)
@pytest.mark.parametrize("part", [_table, _amount, lambda *key: OUTPUTS[key]])
def test_a_rule_with_other_dates_than_the_year_2027_stays_open(part, dates):
    payload = _module()
    version = _rule(payload, part("threshold", "joint"))["versions"][0]
    version["effective_from"], version["effective_to"] = dates
    assert _open(payload, _cases()) == {"threshold"}


def test_a_completed_phaseout_at_the_threshold_stays_open():
    payload = _module()
    formula = f"{GREATER} >= {_amount('threshold', 'joint')}"
    _write(payload, OUTPUTS["completed", "joint"], formula)
    assert _open(payload, _cases()) == {"completed"}


@pytest.mark.parametrize(
    "lookup",
    [
        "eitc_completed_phaseout_amounts_joint[1]",
        "eitc_completed_phaseout_amounts_joint[qualifying_child_count]",
        "eitc_completed_phaseout_amounts_joint[min(qualifying_child_count, 1)]",
        "eitc_completed_phaseout_amounts_joint[min(qualifying_child_count, 2)]",
        "eitc_completed_phaseout_amounts_joint[min(qualifying_child_count, 3)] + 1",
        "eitc_completed_phaseout_amounts_other[min(qualifying_child_count, 3)]",
        "eitc_threshold_phaseout_amounts_joint[min(qualifying_child_count, 3)]",
        "if joint: eitc_completed_phaseout_amounts_joint[min(qualifying_child_count, 3)] "
        "else: eitc_completed_phaseout_amounts_other[min(qualifying_child_count, 3)]",
        "27684",
    ],
)
def test_an_amount_from_another_cell_stays_open(lookup):
    payload = _write(_module(), _amount("completed", "joint"), lookup)
    assert _open(payload, _cases()) == {"completed"}


@pytest.mark.parametrize(
    "cells",
    [
        CELLS["threshold", "joint"],
        CELLS["completed", "other"],
        CELLS["completed", "joint"] | {2: 68030},
        CELLS["completed", "joint"] | {4: 72512},
        {0: 60787, 1: 68029, 2: 72512, 3: 27684},
        {1: 60787, 2: 68029, 3: 72512},
    ],
)
def test_a_table_that_differs_from_the_printed_row_stays_open(cells):
    payload = _module()
    table = _rule(payload, _table("completed", "joint"))
    table["versions"][0]["values"] = dict(cells)
    assert _open(payload, _cases()) == {"completed"}


def test_a_changed_printed_row_opens_the_definition():
    law = LAW.replace("$72,512 $27,684", "$72,512 $27,685")
    assert _open(_module(), _cases(), law=law) == {"completed"}
    swapped = LAW.replace(HEADING, HEADING.replace("One Qualifying Child ", ""))
    assert _open(_module(), _cases(), law=swapped) == BOTH


@pytest.mark.parametrize(
    "fact", ["adjusted_gross_income", "earned_income", "qualifying_child_count"]
)
def test_an_income_or_a_count_that_the_module_works_out_stays_open(fact):
    payload = _module()
    payload["rules"].append(_derived(fact, "investment_income", HEADING, "Money"))
    assert _open(payload, _cases()) == BOTH
    (finding,) = _findings(payload, _cases())
    assert f"`{fact}` must be a local input" in finding


@pytest.mark.parametrize(
    "imports",
    [
        ["us:statutes/26/62#adjusted_gross_income"],
        ["us:statutes/26/1402#earned_income"],
        [EARNED, "us:statutes/26/1402#earned_income"],
        ["us:statutes/26/32#qualifying_child_count"],
    ],
)
def test_another_import_of_an_income_or_a_count_stays_open(imports):
    payload = _module()
    payload["imports"] = imports
    assert _open(payload, _cases()) == BOTH


T = CELLS["threshold", "joint"][0]


@pytest.mark.parametrize(
    "pair",
    [
        [],
        # The earned income never decides, or is the greater one in both cases.
        _pair("threshold", "joint", adjusted=T + 1),
        _pair("threshold", "joint", adjusted=T - 900, earned=(T - 100, T + 1)),
        # A tie, and an earned income that only reaches the amount.
        _pair("threshold", "joint", earned=(T, T + 1)),
        _pair("threshold", "joint", earned=(T - 700, T)),
        # The limit of another number of children.
        _pair("threshold", "joint", adjusted=32170, earned=(18000, 32171)),
    ],
)
def test_a_pair_that_does_not_show_earned_income_deciding_stays_open(pair):
    assert _open(_module(), _cases(threshold_joint=pair)) == {"threshold"}


def _changed_pair(change):
    pair = copy.deepcopy(_pair("threshold", "joint"))
    change(pair)
    return pair


@pytest.mark.parametrize(
    "change",
    [
        lambda pair: pair[1]["input"].update({HERE + "input.adjusted_gross_income": 5}),
        lambda pair: [
            case["input"].update({HERE + "input.investment_income": index})
            for index, case in enumerate(pair)
        ],
        lambda pair: pair[1]["period"].update(start="2028-01-01", end="2028-12-31"),
        lambda pair: pair[1]["period"].update(start="2027-07-01"),
        # Only the adjusted gross income moves, and one stated result is wrong.
        lambda pair: [
            case["input"].update(
                {
                    HERE + "input.adjusted_gross_income": adjusted,
                    HERE + "input.earned_income": T + 1,
                }
            )
            for case, adjusted in zip(pair, (T + 900, T - 900))
        ],
        lambda pair: [case["period"].update(start="2026-01-01") for case in pair],
        lambda pair: [
            case["input"].pop(HERE + "input.adjusted_gross_income") for case in pair
        ],
        lambda pair: [case["input"].pop(HERE + "input.earned_income") for case in pair],
        lambda pair: pair[1]["output"].update(
            {HERE + _amount("threshold", "joint"): 18730}
        ),
        lambda pair: pair.pop(),
    ],
)
def test_a_pair_that_changes_more_than_earned_income_stays_open(change):
    pair = _changed_pair(change)
    assert _open(_module(), _cases(threshold_joint=pair)) == {"threshold"}


def test_each_definition_needs_both_columns_and_its_own_sentence():
    payload = _module()
    payload["rules"].remove(_rule(payload, OUTPUTS["threshold", "other"]))
    assert _open(payload, _cases(threshold_other=[])) == {"threshold"}
    payload = _module()
    atom = _rule(payload, OUTPUTS["completed", "other"])["metadata"]["proof"]["atoms"]
    atom[0]["source"]["excerpt"] = BEGUN
    assert _open(payload, _cases()) == {"completed"}


def test_the_finding_names_what_is_missing():
    name = OUTPUTS["threshold", "joint"]
    (finding,) = _findings(_write(_module(), name, "earned_income > 5"), _cases())
    assert f"`{name}` must be exactly `{GREATER} > " in finding


def test_no_other_section_or_paragraph_can_use_this_form():
    other = CITATION.replace("3.06", "3.07")
    assert _open(_module(), _cases(), citation=other) == BOTH
    law = LAW.replace("(1) In general. ", "(1) In general. Amounts follow.\n\n(2) ")
    assert _open(_module(), _cases(), law=law) == BOTH
