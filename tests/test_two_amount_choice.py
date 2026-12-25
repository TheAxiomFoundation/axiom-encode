"""Pairs for "(or, if greater, X)" and "(or, if less, X)" on any citation."""

from __future__ import annotations

import copy
import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import two_amount_choice as choices
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us/guidance/irs/rev-proc-2026-35/section-3.06"
HERE = "us:policies/irs/rev-proc-2026-35/section-3/06#"
THERE = "us:statutes/26/32/c/2#"
BEGUN = (
    'The "threshold phaseout amount" is the amount of adjusted gross income (or, if '
    "greater, earned income) above which the maximum amount of the credit begins to "
    "phase out."
)
COMPLETE = (
    'The "completed phaseout amount" is the amount of adjusted gross income (or, if '
    "greater, earned income) at or above which no credit is allowed."
)
RENT = (
    "The allowance is the gross rent (or, if less, the rental value) of the dwelling."
)
LAST = {"effective_from": "2027-01-01", "effective_to": "2027-12-31"}


def _derived(name, formula, sentence, dtype="Judgment"):
    source = {"corpus_citation_path": CITATION, "excerpt": sentence}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    return {
        "name": name,
        "kind": "derived",
        "entity": "TaxUnit",
        "dtype": dtype,
        "period": "Year",
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{**LAST, "formula": formula}],
    }


def _table(name, values):
    versions = [{**LAST, "values": values}]
    return {"name": name, "kind": "parameter", "dtype": "Money", "versions": versions}


def _module(begun, complete="max(adjusted_gross_income, earned_income) >= {}"):
    """Both sentences, each limit from a table by the number of children."""

    rules = []
    for word, formula, sentence, values in (
        ("threshold", begun, BEGUN, {0: 18730, 1: 32170}),
        ("completed", complete, COMPLETE, {0: 27684, 1: 60787}),
    ):
        table = f"eitc_{word}_phaseout_amounts"
        amount = f"eitc_{word}_phaseout_amount"
        lookup = f"{table}[min(qualifying_child_count, 1)]"
        rules += [
            _table(table, values),
            _derived(amount, lookup, "Printed amounts.", "Money"),
            _derived(
                f"eitc_{word}_reached",
                formula.replace("{}", amount).replace("{lookup}", lookup),
                sentence,
            ),
        ]
    return {"format": "rulespec/v1", "rules": rules}


def _case(output, result, adjusted, earned, *, children=0, key=None):
    key = key or HERE + "input.earned_income"
    return {
        "name": f"{output} {adjusted} {earned} {children}",
        "period": {"period_kind": "tax_year", "start": "2027-01-01"}
        | {"end": "2027-12-31"},
        "input": {
            HERE + "input.qualifying_child_count": children,
            HERE + "input.adjusted_gross_income": adjusted,
            key: earned,
        },
        "output": {HERE + output: result},
    }


def _pair(word, adjusted, earned, *, key=None):
    """The first amount stays, and the second one is once below and once above it."""

    return [
        _case(f"eitc_{word}_reached", result, adjusted, amount, key=key)
        for result, amount in zip(("not_holds", "holds"), earned)
    ]


THRESHOLD = _pair("threshold", 18730, (18000, 18731))
COMPLETED = _pair("completed", 27683, (27000, 27684))


def _missing(payload, cases, source=f"(1) {BEGUN}\n{COMPLETE}"):
    result = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False),
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    issues = [i for i in result.issues if "require paired positive/blocking" in i]
    return {
        word
        for word in ("threshold", "completed", "allowance")
        for issue in issues
        if f"The {word}" in issue or f'The "{word} phaseout amount"' in issue
    }


RIGHT_FORMS = {
    "max": "max(adjusted_gross_income, earned_income) > {}",
    "max of the other order": "{} < max(earned_income, adjusted_gross_income)",
    "if around the amounts": (
        "if earned_income > adjusted_gross_income: earned_income > {} "
        "else: adjusted_gross_income > {}"
    ),
    "two comparisons": "adjusted_gross_income > {} or earned_income > {}",
    "opposite result": "adjusted_gross_income <= {} and earned_income <= {}",
    "excess": "max(0, max(adjusted_gross_income, earned_income) - {}) > 0",
    "table read in the rule": "max(adjusted_gross_income, earned_income) > {lookup}",
}


@pytest.mark.parametrize("form", RIGHT_FORMS)
def test_each_form_of_the_choice_is_covered_by_its_pair(form):
    pair = copy.deepcopy(THRESHOLD)
    if form == "opposite result":
        for case, result in zip(pair, ("holds", "not_holds")):
            case["output"] = {HERE + "eitc_threshold_reached": result}
    payload = _module(RIGHT_FORMS[form])
    assert _missing(payload, pair + COMPLETED) == set()
    # The pair of one sentence doesn't cover the other.
    assert _missing(payload, pair) == {"completed"}
    assert _missing(payload, COMPLETED) == {"threshold"}


def test_a_choice_in_a_helper_is_covered():
    payload = _module("phaseout_income > {}", "phaseout_income >= {}")
    choice = (
        "if earned_income > adjusted_gross_income: earned_income "
        "else: adjusted_gross_income"
    )
    payload["rules"].append(_derived("phaseout_income", choice, BEGUN, "Money"))
    assert _missing(payload, THRESHOLD + COMPLETED) == set()


@pytest.mark.parametrize(
    "formula",
    [
        "adjusted_gross_income > {}",
        "earned_income > {}",
        "min(adjusted_gross_income, earned_income) > {}",
        "adjusted_gross_income > {} and earned_income > {}",
        "adjusted_gross_income + earned_income > {}",
        "max(adjusted_gross_income, earned_income) >= {}",
        "max(adjusted_gross_income, earned_income) > {} + 1",
        "max(adjusted_gross_income, earned_income) > eitc_completed_phaseout_amount",
        "adjusted_gross_income > {} or earned_income > {} + 100",
        "max(adjusted_gross_income, earned_income) > {} or earned_income == 5",
    ],
)
def test_a_wrong_rule_stays_open_whatever_its_pairs(formula):
    """Each case states what the rule itself gives, as a passing test run would."""

    payload = _module(formula)
    amounts = (5, 9366, 18730, 18731, 18831, 27700)
    limits = {
        "eitc_threshold_phaseout_amount": 18730,
        "eitc_completed_phaseout_amount": 27684,
    }
    text = formula.replace("{}", "eitc_threshold_phaseout_amount")
    cases = [
        _case(
            "eitc_threshold_reached",
            "holds"
            if sc._evaluate_rulespec_formula(
                text,
                environment=limits
                | {"adjusted_gross_income": adjusted, "earned_income": earned},
            )
            else "not_holds",
            adjusted,
            earned,
        )
        for adjusted in amounts
        for earned in amounts
    ]
    assert len({case["output"][HERE + "eitc_threshold_reached"] for case in cases}) == 2
    assert _missing(payload, cases + COMPLETED) == {"threshold"}


@pytest.mark.parametrize(
    "cases",
    [
        # The second amount is never the greater one.
        [("not_holds", 18730, 18000, 0), ("holds", 18731, 18000, 0)],
        # It is the greater one in both cases.
        [("not_holds", 18000, 18729, 0), ("holds", 18000, 18731, 0)],
        # It is the greater one in one case and doesn't change the result.
        [("not_holds", 18000, 17000, 0), ("not_holds", 18000, 18001, 0)],
        # Two inputs differ.
        [("not_holds", 18730, 18000, 0), ("holds", 18729, 18731, 0)],
        [("not_holds", 18730, 18000, 1), ("holds", 18730, 18731, 0)],
        # A stated result isn't what the rule gives.
        [("holds", 18730, 18000, 0), ("not_holds", 18730, 18731, 0)],
    ],
)
def test_a_pair_that_does_not_show_the_choice_is_refused(cases):
    pair = [
        _case("eitc_threshold_reached", result, adjusted, earned, children=children)
        for result, adjusted, earned, children in cases
    ]
    payload = _module(RIGHT_FORMS["max"])
    assert _missing(payload, pair + COMPLETED) == {"threshold"}


def test_an_imported_second_amount_needs_no_value_of_its_own():
    payload = _module(RIGHT_FORMS["max"])
    payload["imports"] = [THERE + "earned_income"]
    key = THERE + "input.employee_compensation"
    pairs = _pair("threshold", 18730, (18000, 18731), key=key)
    pairs += _pair("completed", 27683, (27000, 27684), key=key)
    assert _missing(payload, pairs) == set()
    # The same results from a rule that takes the lesser amount, or only one.
    for wrong in (
        "min(adjusted_gross_income, earned_income) > {}",
        "earned_income > {}",
    ):
        payload["rules"][2] = _module(wrong)["rules"][2]
        assert _missing(payload, pairs) == {"threshold"}


def test_an_input_with_another_way_into_the_result_shows_nothing():
    payload = _module("max(adjusted_gross_income, earned_income) > {} or wages > 18700")
    payload["imports"] = [THERE + "earned_income"]
    pair = _pair("threshold", 18730, (18000, 18731), key=THERE + "input.wages")
    assert _missing(payload, pair + COMPLETED) == {"threshold"}


def test_another_condition_in_the_sentence_stays_open():
    payload = _module(RIGHT_FORMS["max"])
    longer = BEGUN[:-1] + ", and only when the applicant is resident."
    payload["rules"][2] = _derived(
        "eitc_threshold_reached",
        RIGHT_FORMS["max"].replace("{}", "eitc_threshold_phaseout_amount"),
        longer,
    )
    source = f"(1) {longer}\n{COMPLETE}"
    assert _missing(payload, THRESHOLD + COMPLETED, source) == {"threshold"}


@pytest.mark.parametrize(
    ("formula", "missing"),
    [
        ("min(gross_rent, rental_value)", set()),
        ("if rental_value < gross_rent: rental_value else: gross_rent", set()),
        ("max(gross_rent, rental_value)", {"allowance"}),
        ("rental_value", {"allowance"}),
    ],
)
def test_the_lesser_of_two_amounts(formula, missing):
    payload = {
        "format": "rulespec/v1",
        "rules": [_derived("rent_allowance", formula, RENT, "Money")],
    }
    cases = [
        {
            "name": f"rent {value}",
            "period": "2027-01-01",
            "input": {
                HERE + "input.gross_rent": 900,
                HERE + "input.rental_value": value,
            },
            "output": {
                HERE + "rent_allowance": sc._evaluate_rulespec_formula(
                    "min(gross_rent, rental_value)",
                    environment={"gross_rent": 900, "rental_value": value},
                )
                if not missing
                else value
            },
        }
        for value in (950, 800)
    ]
    assert _missing(payload, cases, RENT) == missing


def test_a_name_that_says_less_than_the_law_binds_nothing():
    choice = choices._choice(BEGUN)
    assert choices._amounts(BEGUN, choice, {"gross_income", "earned_income"}) is None
    names = {"gross_income", "adjusted_gross_income", "earned_income"}
    assert choices._amounts(BEGUN, choice, names) == (
        "adjusted_gross_income",
        "earned_income",
    )
