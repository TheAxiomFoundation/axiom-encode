"""A limit that a yes/no rule compares is no amount of change."""

from __future__ import annotations

import time

import pytest
import yaml

from axiom_encode.harness.compared_limit import compared_limits
from axiom_encode.harness.validator_pipeline import (
    find_unused_modifier_parameter_issues,
)

DAYS = "Issue the increased benefits within 10 days of the decision."
MONEY = "A decrease in income of $50 or more is reported at once."


def _module(
    text=DAYS,
    value="10",
    *,
    formula="days_to_issuance <= limit",
    dtype="Count",
    unit=None,
    rule_dtype="Judgment",
    others=(),
    source="7 CFR 273.10",
):
    parameter = {
        "name": "limit",
        "kind": "parameter",
        "dtype": dtype,
        "source": source,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "parameter",
                        "source": {"excerpt": text},
                    }
                ]
            }
        },
        "versions": [
            {"effective_from": f"20{20 + index}-01-01", "formula": number}
            for index, number in enumerate([value] if isinstance(value, str) else value)
        ],
    }
    if unit:
        parameter["unit"] = unit
    decision = _derived("decision", formula, rule_dtype)
    return yaml.safe_dump(
        {"format": "rulespec/v1", "rules": [parameter, decision, *others]},
        sort_keys=False,
    )


def _derived(name, formula, dtype, unit=None):
    rule = {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "dtype": dtype,
        "period": "Month",
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }
    if unit:
        rule["unit"] = unit
    return rule


def _is_found(*args, **kwargs):
    issues = find_unused_modifier_parameter_issues(_module(*args, **kwargs))
    return any("`limit`" in issue for issue in issues)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (DAYS, "10"),
        ("Replace the benefits within ten (10) days of the report.", "10"),
        ("Replace the food after an outage of at least 4 hours.", "4"),
        ("Replace the payee, who must be at least age 18.", "18"),
        ("A payee is replaced after a review at least once every 12 months.", "12"),
        ("The notice of a decrease has a 10-day timely notice period.", "10"),
        ("Benefits are increased; the household has a ten day notice period.", "10"),
        ("Payments in lieu of contributions more than two years late.", "2"),
        ("A penalty in lieu of a bar of more than 180 days is due.", "180"),
        ("Verify before month 2 if the allotment increases.", "2"),
        ("Raise and increase the hours to at least 30 hours a week.", "30"),
        ("Households with three or more members get increased benefits.", "3"),
        ("Benefits increase after more than twenty-one days.", "21"),
        ("Benefits increase after more than 1,000 days.", "1000"),
        ("Benefits increase after more than 7.5 hours.", "7.50"),
    ],
)
def test_a_limit_of_a_decision_changes_no_amount(text, value):
    assert not _is_found(text, value)


@pytest.mark.parametrize(
    "text",
    [
        MONEY,
        "A decrease of fifty dollars ($50.00) or more is reported at once.",
        "A claim of less than $50 can replace the review.",
    ],
)
def test_a_money_limit_of_a_decision(text):
    assert not _is_found(
        text, "50", dtype="Money", unit="USD", formula="decrease >= limit"
    )


# Known-bad: the text applies the value.
@pytest.mark.parametrize(
    "text",
    [
        "The amount is increased by $50. Report a change of $50 or more.",
        "The amount is increased to $50. Report a change of $50 or more.",
        "Applied by substituting $50 for $40. Report a change of $50 or more.",
        "Applied by substituting “$50” for “$40”. Report a change of $50 or more.",
        "Applied by substituting $60 for $50. Report a change of $50 or more.",
        "The amount is replaced with $50. Report a change of $50 or more.",
        "The amount is reduced by an additional $50. Report $50 or more.",
        "The amount is capped at $50. Report a change of $50 or more.",
        "In lieu of $50, the member pays a fee. Report a change of $50 or more.",
        "The higher amount of $50 replaces it. Report a change of $50 or more.",
        "The limit of $50 is increased each year. Report a change of $50 or more.",
        "The $50 was replaced. Report a change of $50 or more.",
        "The amount, increased by the greater of $40 and by $50 or more.",
        "Benefits are increased by $50 or more.",
        "Benefits are increased plus $50 or more.",
    ],
)
def test_a_value_that_the_text_applies_stays_refused(text):
    assert _is_found(text, "50", dtype="Money", unit="USD", formula="decrease >= limit")


# Known-bad: the text states no limit with this number.
@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Benefits are increased. The household gets 10 days.", "10"),
        ("Benefits are increased within the days stated.", "10"),
        ("Benefits are increased within 110 days.", "10"),
        ("Benefits are increased within 10.5 days.", "10"),
        ("Benefits are increased within 10,000 days.", "10"),
        ("Benefits are increased within 10 days.", "10.5"),
        ("Benefits are increased; at least 10 percent of the days count.", "10"),
        ("Benefits are increased; at least 10% of the days count.", "10"),
        ("The 10-day period is replaced by a longer one.", "10"),
    ],
)
def test_a_number_that_is_no_stated_limit_stays_refused(text, value):
    assert _is_found(text, value)


def test_two_texts_are_not_one_clause():
    # "increase" ends the first text, and the number starts the second.
    assert not _is_found("10-day notice period", source="Reported increase")
    assert _is_found("10 days", source="Increases are made within")


# Known-bad: a numeric result of the same kind ignores the value.
@pytest.mark.parametrize(
    ("result", "found"),
    [
        (_derived("benefit", "base", "Money", "USD"), True),
        (_derived("rate_paid", "base", "Rate"), True),
        (_derived("share", "base", "Decimal", "percent"), True),
        (_derived("untyped_amount", "base", ""), True),
        (_derived("members", "base", "Count"), False),
        (_derived("members", "base", "Integer"), False),
        (_derived("other_decision", "base", "Judgment"), False),
        (_derived("label", "base", "String"), False),
    ],
)
def test_a_numeric_result_of_the_same_kind_keeps_the_check(result, found):
    assert (
        _is_found(
            MONEY,
            "50",
            dtype="Money",
            unit="USD",
            formula="decrease >= limit",
            others=[result],
        )
        is found
    )


def test_a_count_next_to_a_count_or_a_money_result():
    assert _is_found(others=[_derived("days_added", "base", "Count")])
    assert _is_found(others=[_derived("days_added", "base", "Decimal")])
    assert not _is_found(others=[_derived("benefit", "base", "Money", "USD")])


# Known-bad: the formulas do not use the value as a limit only.
@pytest.mark.parametrize(
    "formula",
    [
        "decided",
        "days_to_issuance == limit",
        "days_to_issuance != limit",
        "days_to_issuance <= base + limit",
        "days_to_issuance + limit <= base",
        "days_to_issuance <= limit * 2",
        "days_to_issuance <= limit - base",
        "base - days_to_issuance <= limit",
        "days_to_issuance <= limit and total <= base + limit",
        "days_to_issuance <= max(limit, base)",
        "days_to_issuance <= other_limit",
        "kind == 'days <= limit'",
        "decided  # days_to_issuance <= limit",
        "10 <= limit",
    ],
)
def test_a_value_that_is_not_only_compared_stays_refused(formula):
    assert _is_found(formula=formula)


@pytest.mark.parametrize(
    "formula",
    [
        "days_to_issuance <= limit",
        "days_to_issuance < limit",
        "limit >= days_to_issuance",
        "days_to_issuance > limit or late",
        "not (raised and days_to_issuance >= limit) and late",
        "if raised: days_to_issuance <= limit else: late",
        "raised and (\n  late\n  or days_to_issuance <= limit\n)",
    ],
)
def test_each_plain_comparison(formula):
    assert not _is_found(formula=formula)


def test_a_use_in_a_second_rule_counts():
    more = _derived("second", "days_to_issuance + limit > 0", "Judgment")
    assert _is_found(others=[more])
    parameter = {
        "name": "double",
        "kind": "parameter",
        "dtype": "Count",
        "versions": [{"effective_from": "2020-01-01", "formula": "limit * 2"}],
    }
    assert _is_found(others=[parameter])


def test_two_parameters_beside_each_other_decide_nothing():
    parameter = {
        "name": "days_to_issuance",
        "kind": "parameter",
        "dtype": "Count",
        "versions": [{"effective_from": "2020-01-01", "formula": "5"}],
    }
    assert _is_found(others=[parameter])
    assert _is_found(others=[parameter], formula="limit > days_to_issuance")


def test_each_version_of_a_formula_counts():
    rules = yaml.safe_load(_module())["rules"]
    rules[1]["versions"].append(
        {"effective_from": "2024-01-01", "formula": "days_to_issuance <= limit * 2"}
    )
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": rules})
    assert find_unused_modifier_parameter_issues(content)


def test_a_rate_is_never_a_limit():
    text = "Benefits increase after more than 10 days."
    assert not _is_found(text)
    assert _is_found(text, dtype="Rate")
    assert _is_found(text, dtype="Decimal", unit="percent")
    assert _is_found(text, dtype="")


def test_each_version_is_stated():
    text = "Benefits increase within 10 days, and since May within 20 days."
    assert not _is_found(text, ["10", "20"])
    assert _is_found(text, ["10", "30"])
    assert _is_found(text, ["10", "base"])


def test_only_the_limit_is_released():
    rules = yaml.safe_load(_module())["rules"]
    second = {**rules[0], "name": "raise_amount"}
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": [*rules, second]})
    issues = find_unused_modifier_parameter_issues(content)
    assert len(issues) == 1
    assert "`raise_amount`" in issues[0]


@pytest.mark.parametrize(
    "text",
    [
        "increase " * 20_000 + "10 days",
        "10 " * 20_000,
        "within " * 20_000 + "10",
        "increased by " + "an additional " * 20_000 + "10",
        " " * 50_000 + "10",
    ],
)
def test_long_texts_end(text):
    start = time.monotonic()
    compared_limits({"limit": [text]}, yaml.safe_load(_module())["rules"])
    assert time.monotonic() - start < 10
