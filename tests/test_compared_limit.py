"""A time limit that a yes/no rule compares is no amount of change."""

from __future__ import annotations

import time

import pytest
import yaml

from axiom_encode.harness.compared_limit import time_limits
from axiom_encode.harness.validator_pipeline import (
    find_unused_modifier_parameter_issues,
)

DAYS = "Issue the increased benefits within 10 days of the decision."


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


TIME_LIMITS = [
    (DAYS, "10"),
    ("Replace the benefits within ten (10) days of the report.", "10"),
    ("Replace the benefits within 10 (ten) calendar days of the report.", "10"),
    ("Replace the food after an outage of at least 4 hours.", "4"),
    ("Food may be replaced due to an outage of at most 4 hours.", "4"),
    ("A payee is replaced after a review at least once every 12 months.", "12"),
    ("The notice of a decrease has a 10-day timely notice period.", "10"),
    ("A decrease follows; the household has a ten day notice.", "10"),
    ("When benefits decrease, notice is given no later than 21 days before.", "21"),
    ("Benefits increase if verified in not more than twenty-one days.", "21"),
    ("Benefits increase if verified in less than 1,000 days.", "1000"),
    ("Benefits increase if verified in fewer than 7.5 hours.", "7.50"),
    ("Benefits increase if work lasts longer than 3 weeks.", "3"),
    ("Verify before month 2 if the allotment increases.", "2"),
    ("Replace the card within two business days.", "2"),
]


@pytest.mark.parametrize(("text", "value"), TIME_LIMITS)
def test_a_time_limit_of_a_decision_changes_no_amount(text, value):
    assert not _is_found(text, value)


# Known-bad: the text applies the value, also behind words of a limit.
APPLIED = [
    "increased by 10 days",
    "increased to 10 days",
    "increased by at least 10 days",
    "increased to at least 10 days",
    "increased to no more than 10 days",
    "decreased by up to and no more than 10 days",
    "reduced by at least 10 days",
    "raised to a total of at least 10 days",
    "lowered to less than 10 days",
    "replaced with at least 10 days",
    "replaced by a 10-day period",
    "extended by a 10-day period",
    "extended for at least 10 days",
    "extended, for each household of that size in the forty-eight contiguous States "
    "and the District of Columbia, by at least 10 days",
    "extended (see section 5) by at least 10 days",
    "extended to within 10 days",
    "adjusted from a 10-day period",
    "shortened by more than 10 days",
    "changed at no less than 10 days",
]


@pytest.mark.parametrize("applied", APPLIED)
def test_a_value_that_the_text_applies_stays_refused(applied):
    assert _is_found(f"If benefits increase, the time is {applied}.")
    # One such use is enough beside a deadline.
    assert _is_found(f"The time is {applied}. Replace the card within 10 days.")


@pytest.mark.parametrize(
    "text",
    [
        "The household gets an increase of at least 10 days.",
        "The household gets a decrease in the period of at least 10 days.",
        "The increase is at least 10 days.",
        "The increase must be at least 10 days.",
        "The increase shall not be more than 10 days.",
        "The 10-day period is replaced; increase the time.",
        "The 10-day period is later replaced by the new one.",
        "A 10-day notice period increases to one month.",
        "The period of no more than 10 days increases to one month.",
        "The period is applied by substituting at least 10 days for one week.",
        "In lieu of at least 10 days, the household gets an increase.",
        "Instead of at least 10 days, the household gets an increase.",
        "Benefits are increased by $50 if reported within 10 days.",
        "Benefits are increased by fifty dollars if reported within 10 days.",
        "Benefits are increased by 5% if reported within 10 days.",
        "Benefits are increased by 5 percent if reported within 10 days.",
        "The increase starts within 10 days and lasts 10 days.",
    ],
)
def test_a_value_that_may_be_a_change_stays_refused(text):
    assert _is_found(text)


# Known-bad: the text states no limit of time with this number.
@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Benefits are increased. The household gets 10 days.", "10"),
        ("Benefits are increased within the days stated.", "10"),
        ("Benefits are increased within 110 days.", "10"),
        ("Benefits are increased within 10.5 days.", "10"),
        ("Benefits are increased within 10 1/2 days.", "10"),
        ("Benefits are increased within 10,000 days.", "10"),
        ("Benefits are increased within 10 days.", "10.5"),
        ("Benefits are increased within twenty-one days.", "20"),
        ("Benefits are increased within twenty-one days.", "1"),
        ("Benefits are increased within one hundred days.", "1"),
        ("Benefits are increased within one hundred ten days.", "10"),
        ("Benefits are increased under 10 CFR 273.", "10"),
        ("Benefits decrease over 10 months.", "10"),
        ("Benefits increase for households of at least 10 members.", "10"),
        ("Benefits increase for a person of more than 10.", "10"),
        ("Benefits increase before month 12.", "2"),
    ],
)
def test_a_number_that_is_no_stated_time_limit_stays_refused(text, value):
    assert _is_found(text, value)


@pytest.mark.parametrize(
    "text",
    [
        "A decrease of $50 or more is reported at once.",
        "The allotment is increased to at least $50 a month.",
        "The increase shall not exceed $50.",
        "A claim of less than $50 can replace the review.",
        "Increase it within 50 days.",
    ],
)
def test_money_is_never_a_time_limit(text):
    assert _is_found(text, "50", dtype="Money", unit="USD")


def test_two_texts_are_not_one_clause():
    # "increase" ends the first text, and the number starts the second.
    assert not _is_found("10-day notice period", source="Reported increase")
    assert _is_found("10 days", source="Increases are made within")


# Known-bad: a numeric result of the module ignores the value.
@pytest.mark.parametrize(
    ("result", "found"),
    [
        (_derived("benefit", "base", "Money", "USD"), True),
        (_derived("rate_paid", "base", "Rate"), True),
        (_derived("days_added", "base", "Count"), True),
        (_derived("untyped_amount", "base", ""), True),
        (_derived("other_decision", "base", "Judgment"), False),
        (_derived("label", "base", "String"), False),
    ],
)
def test_a_numeric_result_keeps_the_check(result, found):
    assert _is_found(others=[result]) is found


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
        "true <= limit",
        "limit > false",
        "sum(days_to_issuance <= limit) > base",
        "(days_to_issuance <= limit) * 50 > base",
        "days_to_issuance <= limit and 2 * base > total",
        "days_to_issuance <= limit and us:rules/x#limit > base",
        "match days_to_issuance <= limit",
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


def test_only_a_derived_yes_no_rule_decides():
    label = "if days_to_issuance <= limit: 'on time' else: 'late'"
    assert _is_found(formula=label, rule_dtype="String")
    assert _is_found(others=[_derived("label", label, "String")])
    rules = yaml.safe_load(_module())["rules"]
    rules[1].pop("kind")
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": rules})
    assert find_unused_modifier_parameter_issues(content)


def test_strings_and_comments_are_no_formula():
    formula = "kind == 'limit - base' and days_to_issuance <= limit"
    assert not _is_found(formula=formula)
    formula = "days_to_issuance <= limit  # limit * 2\n and late"
    assert not _is_found(formula=formula)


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


def test_only_a_plain_count_is_a_limit():
    text = "Benefits increase if verified in more than 10 days."
    assert not _is_found(text)
    assert _is_found(text, dtype="Rate")
    assert _is_found(text, dtype="Decimal", unit="percent")
    assert _is_found(text, dtype="")
    assert _is_found("Benefits increase within 100 days.", "1" * 5_000)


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
        "increase of the " * 20_000 + "10 days",
        "within 10 days it " * 10_000 + "is increased",
    ],
)
def test_long_texts_end(text):
    start = time.monotonic()
    time_limits({"limit": [text]}, yaml.safe_load(_module())["rules"])
    assert time.monotonic() - start < 10
