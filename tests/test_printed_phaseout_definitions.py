"""The two "(or, if greater, earned income)" definitions of the yearly amounts.

Rev. Proc. 2026-35, § 3.06 (2027), and at the end Rev. Proc. 2025-32, § 4.06 (2026).
"""

from __future__ import annotations

import copy
import functools
from datetime import date

import pytest
import yaml

from axiom_encode.harness import printed_phaseout_definitions as definitions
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
SHOWN = (
    "The threshold phaseout amounts and the completed phaseout amounts shown in the "
    "table below for"
)


def _law(year, table, limit):
    """The whole section: the two years differ in the year and the amounts, and the
    table for 2026 has another head."""

    return (
        f"(1) In general. For taxable years beginning in {year}, the following amounts "
        'are used to determine the earned income credit under § 32(b). The "earned '
        'income amount" is the amount of earned income at or above which the maximum '
        f"amount of the earned income credit is allowed. {BEGUN} {COMPLETE} {SHOWN} "
        "married taxpayers filing a joint return include the increase provided in "
        "§ 32(b)(2)(B), as adjusted for inflation for taxable years beginning in "
        f"{year}. {SHOWN} taxpayers with all other filing statuses also apply to "
        "married taxpayers who are not filing a joint return and satisfy the special "
        f"rules for separated spouses in § 32(d).\n\n{table}\n\n"
        "The instructions for the Form 1040 series provide tables showing the amount "
        "of the earned income credit for each type of taxpayer.\n\n"
        f"(2) Excessive Investment Income. For taxable years beginning in {year}, the "
        "earned income tax credit is not allowed under § 32(i) if the aggregate amount "
        f"of certain investment income exceeds {limit}."
    )


LAW = _law(
    2027,
    f"""{HEADING}
Earned Income Amount $13,450 $18,880 $18,880 $8,960
Maximum Amount of Credit $4,573 $7,552 $8,496 $685
Threshold Phaseout Amount (Married Filing Jointly) $32,170 $32,170 $32,170 $18,730
Completed Phaseout Amount (Married Filing Jointly) $60,787 $68,029 $72,512 $27,684
Threshold Phaseout Amount (All other filing statuses) $24,660 $24,660 $24,660 $11,210
Completed Phaseout Amount (All other filing statuses) $53,277 $60,519 $65,002 $20,164""",
    "$12,600",
)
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


# One printed row of each kind, to stand in the table a second time.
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


@pytest.mark.parametrize("value", [5, "5", None])
@pytest.mark.parametrize(
    "key",
    [
        HERE + "input.earned_income",
        HERE.replace("#", ".yaml#") + "input.earned_income",
        "input.earned_income",
        "earned_income",
        EARNED,
    ],
)
def test_a_value_of_its_own_for_an_imported_earned_income_stays_open(key, value):
    cases = _imported_cases()
    for case in cases:
        case["input"][key] = value
    assert _open(_imported(_module()), cases) == BOTH


@pytest.mark.parametrize("values", [(False, 0), (0, False), (True, 1), (0, 1)])
@pytest.mark.parametrize(
    "module",
    [
        HERE,
        # The validator finds the same file under these, the last one on some disks only.
        HERE.replace("#", ".yaml#"),
        HERE.replace("irs/", "irs/./"),
        HERE.replace("irs", "IRS"),
        # No address of a module at all.
        "",
        "us:",
        "../06#",
    ],
)
def test_an_import_stays_open_when_only_an_input_of_this_module_changes(module, values):
    cases = _imported_cases()
    for case, value in zip(cases[:2], values):
        case["input"][WAGES] = T
        case["input"][module + "input.investment_income"] = value
    assert _open(_imported(_module()), cases) == {"threshold"}


@pytest.mark.parametrize(
    "module", ["us:statutes/26/152/c/1/A#", "us-ny:regulations/18/3.1#"]
)
def test_an_import_may_move_with_an_input_of_any_other_module(module):
    cases = [
        case for key in OUTPUTS for case in _pair(*key, key=module + "input.wages")
    ]
    assert _open(_imported(_module()), cases) == set()


def test_an_imported_income_that_only_the_spelling_of_its_input_moves_stays_open():
    # The engine takes 1 and 1.0 for equal, so nothing differs between the cases.
    pair = _pair("threshold", "joint", key=WAGES, earned=(1, 1.0))
    cases = [*pair, *_imported_cases()[2:]]
    assert _open(_imported(_module()), cases) == {"threshold"}


DAY = date(2027, 2, 1)


@pytest.mark.parametrize("days", [(DAY, "2027-02-01"), ("2027-02-01", DAY)])
@pytest.mark.parametrize(
    "module", ["us:statutes/26/152/c/1/A#", "us:statutes/26/32/c/2#"]
)
def test_an_import_stays_open_when_only_the_spelling_of_a_date_changes(module, days):
    # The validator reads the text as a date, because this module has a date input of
    # the same name. So nothing differs between the cases.
    payload, cases = _imported(_module()), _imported_cases()
    payload["inputs"] = [{"name": "event_date", "dtype": "Date", "entity": "TaxUnit"}]
    for case, day in zip(cases[:2], days):
        case["input"][WAGES] = T
        case["input"][module + "input.event_date"] = day
    assert _open(payload, cases) == {"threshold"}


@pytest.mark.parametrize("imported", [True, False])
@pytest.mark.parametrize(
    ("days", "shown"),
    [
        ((DAY, DAY), set()),
        (("2027-02-01", "2027-02-01"), set()),
        ((DAY, "2027-02-01"), {"threshold"}),
        (("2027-02-01", DAY), {"threshold"}),
    ],
)
def test_a_date_and_its_text_are_not_written_alike(days, shown, imported):
    cases = _imported_cases() if imported else _cases()
    payload = _imported(_module()) if imported else _module()
    payload["inputs"] = [{"name": "event_date", "dtype": "Date", "entity": "TaxUnit"}]
    for case, day in zip(cases[:2], days):
        case["input"][HERE + "input.event_date"] = day
    assert _open(payload, cases) == shown


@pytest.mark.parametrize("module", [HERE, "us:statutes/26/32/c/2#"])
@pytest.mark.parametrize("imported", [True, False])
@pytest.mark.parametrize(
    ("values", "shown"),
    [
        (("holds", "holds"), set()),
        ((False, False), set()),
        (("holds", "true"), {"threshold"}),
        ((True, "true"), {"threshold"}),
        ((False, 0), {"threshold"}),
        ((1, 1.0), {"threshold"}),
        (([{"counts": True}], [{"counts": 1}]), {"threshold"}),
    ],
)
def test_every_other_input_is_written_alike(values, shown, imported, module):
    # The engine takes each of these pairs for equal, so only the earned income differs.
    cases = _imported_cases() if imported else _cases()
    payload = _imported(_module()) if imported else _module()
    for case, value in zip(cases[:2], values):
        case["input"][module + "input.classification"] = value
    assert _open(payload, cases) == shown


@pytest.mark.parametrize("name", ["TY2027", 2027, None])
def test_the_period_of_a_pair_may_have_a_name(name):
    pair = _changed_pair(
        lambda pair: [case["period"].update(name=name) for case in pair]
    )
    assert _open(_module(), _cases(threshold_joint=pair)) == set()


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
        # Loaded, the last one is 68029.0 too.
        CELLS["completed", "joint"] | {2: 68029.0},
        CELLS["completed", "joint"] | {2: yaml.safe_load("68029.000000000001")},
        CELLS["completed", "joint"] | {2: "68029"},
        {0: 60787, 1: 68029, 2: 72512, 3: 27684},
        {1: 60787, 2: 68029, 3: 72512},
    ],
)
def test_a_table_that_differs_from_the_printed_row_stays_open(cells):
    payload = _module()
    table = _rule(payload, _table("completed", "joint"))
    table["versions"][0]["values"] = dict(cells)
    assert _open(payload, _cases()) == {"completed"}


@pytest.mark.parametrize(
    ("index", "shown"),
    [
        (["qualifying_child_count"], set()),
        ("adjusted_gross_income", {"completed"}),
        (["qualifying_child_count", "adjusted_gross_income"], {"completed"}),
        ([], {"completed"}),
        (None, {"completed"}),
    ],
)
def test_the_number_of_children_is_the_only_index_of_a_table(index, shown):
    payload = _module()
    _rule(payload, _table("completed", "joint"))["indexed_by"] = index
    assert _open(payload, _cases()) == shown


@pytest.mark.parametrize("wrong_first", [True, False])
def test_a_second_cell_for_the_same_number_stays_open(wrong_first):
    # 0 and "0" are two keys. Read as text, the later one would hide the earlier one.
    printed = CELLS["completed", "joint"]
    wrong = {key: amount + 1 for key, amount in printed.items()}
    first, second = (wrong, printed) if wrong_first else (printed, wrong)
    payload = _module()
    table = _rule(payload, _table("completed", "joint"))
    table["versions"][0]["values"] = first | {str(k): v for k, v in second.items()}
    assert len(table["versions"][0]["values"]) == 8
    assert _open(payload, _cases()) == {"completed"}


@pytest.mark.parametrize("part", [_table, _amount, lambda *key: OUTPUTS[key]])
@pytest.mark.parametrize("right_first", [True, False])
def test_a_rule_with_a_second_version_stays_open(part, right_first):
    payload = _module()
    rule = _rule(payload, part("threshold", "joint"))
    other = rule["versions"][0] | {
        "effective_from": "2028-01-01",
        "effective_to": "2028-12-31",
    }
    rule["versions"].insert(1 if right_first else 0, other)
    assert _open(payload, _cases()) == {"threshold"}


def test_the_amounts_come_from_the_printed_row(monkeypatch):
    # The same text with another amount, and with that text's own fingerprint. No case
    # has two children, so only the comparison of the cells can notice it.
    law = LAW.replace("$60,787 $68,029", "$60,787 $68,030")
    assert law != LAW
    digest = definitions.text_sha256(law)
    section = definitions.SECTIONS[1]._replace(text_sha256=digest)
    monkeypatch.setattr(definitions, "SECTIONS", (section,))
    assert _open(_module(), _cases(), law=law) == {"completed"}


def test_a_row_that_the_section_prints_twice_gives_no_amounts(monkeypatch):
    # The right row stands there twice, and the text has its own fingerprint.
    start = "Completed Phaseout Amount (Married Filing Jointly) $"
    (row,) = [line for line in LAW.splitlines() if line.startswith(start)]
    law = LAW.replace(row, f"{row}\n{row}")
    digest = definitions.text_sha256(law)
    section = definitions.SECTIONS[1]._replace(text_sha256=digest)
    monkeypatch.setattr(definitions, "SECTIONS", (section,))
    assert _open(_module(), _cases(), law=law) == {"completed"}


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
        lambda pair: pair[0]["period"].update(end="2028-12-31"),
        lambda pair: [case["period"].update(end="2028-12-31") for case in pair],
        lambda pair: [case["period"].update(end="2027-06-30") for case in pair],
        lambda pair: [case["period"].update(start="2027-07-01") for case in pair],
        lambda pair: [case["period"].pop("end") for case in pair],
        lambda pair: pair[0]["period"].update(name="TY2027"),
        lambda pair: pair[0]["period"].update(name=None),
        lambda pair: pair[0]["period"].update(start=date(2027, 1, 1)),
        lambda pair: [
            case["period"].update(name=name) for case, name in zip(pair, "AB")
        ],
        lambda pair: [
            case["period"].update(name=name)
            for case, name in zip(pair, ("holds", "true"))
        ],
        lambda pair: [
            case["period"].update(name=name) for case, name in zip(pair, (1, True))
        ],
        # Another kind of period, a field that the form doesn't have, another spelling.
        lambda pair: [
            case["period"].update(period_kind="custom", name="annual") for case in pair
        ],
        lambda pair: [case["period"].update(annotation="ordinary") for case in pair],
        lambda pair: [case["period"].update(end="20271231") for case in pair],
        # A year alone, for one case or for both.
        lambda pair: pair[0].update(period=2027),
        lambda pair: pair[1].update(period="2027"),
        lambda pair: [case.update(period=2027) for case in pair],
        lambda pair: [case.update(period="2027") for case in pair],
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


def test_a_pair_that_supplies_an_output_as_an_input_stays_open():
    amount = HERE + "input." + _amount("threshold", "joint")
    pair = _changed_pair(
        lambda pair: [case["input"].update({amount: 18730}) for case in pair]
    )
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


def test_no_other_section_can_use_this_form():
    for other in ("section-3.07", "section-3", "section-4.06"):
        citation = CITATION.replace("section-3.06", other)
        assert _open(_module(), _cases(), citation=citation) == BOTH


CHANGES = [
    ("$60,787", "$60,788"),
    ("$12,600", "$12,601"),
    ("Item One", "Item None"),
    ("(1) In general. ", "(1) In general. Amounts follow.\n\n(2) "),
    ("In general. ", "In general.  "),
    ("§ 32(d).", "§ 32(d). Paragraph (1) doesn't apply to nonresident aliens."),
    # A blank outside the text counts too: a file pins the stored text with it.
    ("$12,600.", "$12,600.\n"),
    ("(1) In general. ", "\n(1) In general. "),
]


@pytest.mark.parametrize("change", CHANGES)
def test_another_text_at_the_same_address_stays_open(change):
    law = LAW.replace(*change)
    assert law != LAW
    assert _open(_module(), _cases(), law=law) == BOTH


LAW_2026 = _law(
    2026,
    """Number of Qualifying Children

Item One Two Three or More None
Earned Income Amount $13,020 $18,290 $18,290 $8,680
Maximum Amount of Credit $4,427 $7,316 $8,231 $664
Threshold Phaseout Amount (Married Filing Jointly) $31,160 $31,160 $31,160 $18,140
Completed Phaseout Amount (Married Filing Jointly) $58,863 $65,899 $70,244 $26,820
Threshold Phaseout Amount (All other filing statuses) $23,890 $23,890 $23,890 $10,860
Completed Phaseout Amount (All other filing statuses) $51,593 $58,629 $62,974 $19,540""",
    "$12,200",
)
IN_2026 = {
    "CITATION": "us/guidance/irs/rev-proc-2025-32/section-4.06",
    "HERE": "us:policies/irs/rev-proc-2025-32/section-4/06#",
    "HEADING": "Item One Two Three or More None",
    "CELLS": {
        ("threshold", "joint"): {0: 18140, 1: 31160, 2: 31160, 3: 31160},
        ("completed", "joint"): {0: 26820, 1: 58863, 2: 65899, 3: 70244},
        ("threshold", "other"): {0: 10860, 1: 23890, 2: 23890, 3: 23890},
        ("completed", "other"): {0: 19540, 1: 51593, 2: 58629, 3: 62974},
    },
}


@pytest.fixture
def section_of_2026(monkeypatch):
    """Let the helpers above write the module and the cases of the 2026 section."""

    for name, value in IN_2026.items():
        monkeypatch.setitem(globals(), name, value)


def _dated(value, year="2026"):
    return yaml.safe_load(yaml.safe_dump(value).replace("2027-", f"{year}-"))


def _open_2026(payload, cases, **options):
    options = {"law": LAW_2026, "citation": IN_2026["CITATION"]} | options
    return _open(payload, cases, **options)


@pytest.mark.usefixtures("section_of_2026")
@pytest.mark.parametrize("children", [0, 1, 2, 3, 5])
def test_the_section_for_2026_shows_both_definitions(children):
    pair = _pair("completed", "other", children=children)
    cases = _dated(_cases(completed_other=pair))
    assert _open_2026(_dated(_module()), cases) == set()


@pytest.mark.usefixtures("section_of_2026")
def test_the_fingerprints_are_those_of_the_two_whole_texts():
    assert [(s.path, s.text_sha256) for s in definitions.SECTIONS] == [
        (IN_2026["CITATION"], definitions.text_sha256(LAW_2026)),
        ("us/guidance/irs/rev-proc-2026-35/section-3.06", definitions.text_sha256(LAW)),
    ]


@pytest.mark.usefixtures("section_of_2026")
def test_the_section_for_2026_takes_no_dates_of_another_year():
    assert _open_2026(_dated(_module()), _cases()) == BOTH
    assert _open_2026(_module(), _dated(_cases())) == BOTH
    assert _open_2026(_dated(_module(), "2025"), _dated(_cases(), "2025")) == BOTH


@pytest.mark.usefixtures("section_of_2026")
@pytest.mark.parametrize(
    "spelled", [".yaml", "earned", "date", "other date", "cell", "index"]
)
def test_the_section_for_2026_is_read_as_strictly(spelled):
    payload, cases = _imported(_dated(_module())), _dated(_imported_cases())
    assert _open_2026(payload, cases) == set()
    payload["inputs"] = [{"name": "event_date", "dtype": "Date", "entity": "TaxUnit"}]
    table = _rule(payload, _table("threshold", "joint"))
    if spelled == "cell":
        table["versions"][0]["values"][2] = yaml.safe_load("31160.000000000001")
    if spelled == "index":
        table["indexed_by"] = "adjusted_gross_income"
    for case, number in zip(cases[:2], (0, 1)):
        if spelled == ".yaml":
            case["input"][WAGES] = 15_000
            key = HERE.replace("#", ".yaml#") + "input.investment_income"
            case["input"][key] = number
        if spelled == "earned":
            case["input"][HERE + "input.earned_income"] = "5"
        day = (date(2026, 2, 1), "2026-02-01")[number]
        if spelled == "date":
            case["input"][HERE + "input.event_date"] = day
        if spelled == "other date":
            case["input"][WAGES] = 15_000
            case["input"]["us:statutes/26/152/c/1/A#input.event_date"] = day
    assert _open_2026(payload, cases) == {"threshold"}


def test_each_section_takes_its_own_file_and_amounts_only():
    # The file and the cases of 2027, under either address and with either dates.
    for payload, cases in (
        (_module(), _cases()),
        (_dated(_module()), _dated(_cases())),
    ):
        assert _open_2026(payload, cases) == BOTH
    assert _open(_dated(_module()), _dated(_cases())) == BOTH


def _swapped(value, old, new):
    return yaml.safe_load(yaml.safe_dump(value).replace(old, new))


@pytest.mark.usefixtures("section_of_2026")
@pytest.mark.parametrize("parts", [("input",), ("output",), ("input", "output")])
def test_cases_of_the_other_file_stay_open(parts):
    here, other = IN_2026["HERE"], "us:policies/irs/rev-proc-2026-35/section-3/06#"
    cases = _dated(_cases())
    for case in cases:
        for part in parts:
            assert here in str(case[part])
            case[part] = _swapped(case[part], here, other)
    assert _open_2026(_dated(_module()), cases) == BOTH


@pytest.mark.usefixtures("section_of_2026")
def test_a_right_file_under_the_other_address_stays_open():
    # Text, file and cases are those of 2026. Only the address is that of 2027.
    address = "us/guidance/irs/rev-proc-2026-35/section-3.06"
    payload, cases = _dated(_module()), _dated(_cases())
    assert _open_2026(payload, cases, citation=address) == BOTH


def test_the_text_of_the_other_section_stays_open():
    # The amounts are those of 2027, and so is the text. All else is that of 2026.
    swap = {
        CITATION: IN_2026["CITATION"],
        HERE: IN_2026["HERE"],
        "2027-": "2026-",
    }
    payload, cases = _module(), _cases()
    for old, new in swap.items():
        payload, cases = _swapped(payload, old, new), _swapped(cases, old, new)
    assert _open(payload, cases, citation=IN_2026["CITATION"]) == BOTH


def test_a_sentence_quoted_from_the_other_section_stays_open(monkeypatch):
    quoted = _module()
    for name, value in IN_2026.items():
        monkeypatch.setitem(globals(), name, value)
    payload, cases = _dated(_module()), _dated(_cases())
    assert _open_2026(payload, cases) == set()
    name = OUTPUTS["completed", "joint"]
    _rule(payload, name)["metadata"] = _rule(quoted, name)["metadata"]
    assert _open_2026(payload, cases) == {"completed"}


@pytest.mark.usefixtures("section_of_2026")
@pytest.mark.parametrize(
    "change",
    [
        ("$58,863", "$58,864"),
        ("$12,200", "$12,201"),
        ("Two Three or More", "Three or More Two"),
        ("Number of Qualifying Children\n\n", ""),
    ],
)
def test_another_text_for_2026_stays_open(change):
    law = LAW_2026.replace(*change)
    assert law != LAW_2026
    assert _open_2026(_dated(_module()), _dated(_cases()), law=law) == BOTH


@pytest.mark.usefixtures("section_of_2026")
@pytest.mark.parametrize("formula", WRONG_FORMULAS)
def test_any_other_formula_stays_open_for_2026(formula):
    name = OUTPUTS["threshold", "joint"]
    formula = formula.replace("{}", _amount("threshold", "joint"))
    payload = _dated(_write(_module(), name, formula))
    assert _open_2026(payload, _dated(_cases())) == {"threshold"}
