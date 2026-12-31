"""A deadline that a yes/no rule compares is no amount of change."""

from __future__ import annotations

import time

import pytest
import yaml

from axiom_encode.harness.compared_limit import deadlines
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


@pytest.mark.parametrize(
    ("text", "value"),
    [
        (DAYS, "10"),
        ("Replace the card within ten (10) days of the report.", "10"),
        ("Replace the card within 10 (ten) calendar days after the report.", "10"),
        ("Replace the card within two business days from the report.", "2"),
        ("Replace the card within twenty-one days following the report.", "21"),
        ("Replace the card within 7.5 hours of the report.", "7.50"),
        ("Replace the card within 1,000 working days of the report.", "1000"),
        ("PM 18-04-10. Increase it within 10 days of the report.", "10"),
        ("Increase within 10 days of the report. It is due within 10 days.", "10"),
        ("If aid decreases, notice is issued at least 10 days before it.", "10"),
        ("If aid decreases, notice is sent no later than 10 days after it.", "10"),
        ("If aid decreases, notice is given not less than 10 days prior to it.", "10"),
        ("A decreased bill is mailed no fewer than 10 days before today.", "10"),
        ("A decreased bill is mailed no later than 10 days before today.", "10"),
        ("A decreased bill is mailed not later than 10 days from today.", "10"),
        ("A decreased bill is mailed no later than 10 days prior to it.", "10"),
        ("The increased aid must be paid within 10 days of the report.", "10"),
        ("A decrease is known if provided at least 10 days before it.", "10"),
        ("A decrease is known if filed at least 10 days before it.", "10"),
        ("A decrease is known if received at least 10 days before it.", "10"),
        ("A decrease is known if submitted at least 10 days before it.", "10"),
    ],
)
def test_a_deadline_of_a_decision_changes_no_amount(text, value):
    assert not _is_found(text, value)


# Known-bad: the text applies the value, replaces it, or can be read in two ways.
@pytest.mark.parametrize(
    "text",
    [
        "The period is increased by 10 days after the report.",
        "The period is increased to 10 days after the report.",
        "The period is increased by at least 10 days after the report.",
        "The period is increased to no later than 10 days after the report.",
        "The period may not be increased more than 10 days after the report.",
        "The period is increased under Sec. 5 by at least 10 days after the report.",
        "The period is increased as follows: (1) by at least 10 days after it.",
        "The increased period may not be more than 10 days after the report.",
        "The period is increased by a time that is not more than 10 days after it.",
        "The deadline is increased to within 10 days of the report.",
        "The deadline is increased by within 10 days of the report.",
        "The deadline has an increase of within 10 days of the report.",
        "The deadline is increased from within 10 days of the report to 20 days.",
        "The deadline is increased to less than within 10 days of the report.",
        "Replace the 10-day period.",
        "A 10-day period applies in place of the old one if aid is increased.",
        "The phrase “within 10 days of” replaces the old one.",
        'The phrase "within 10 days of the report" replaces the old one.',
        "Substitute within 10 days of the report for the old deadline.",
        "Increase it within 10 days of the report rather than within a month of it.",
        "Increase it within 10 days of the report instead of a month.",
        "Increase it within 10 days of the report in lieu of a month.",
        "Increase it within 10 days of the report in place of a month.",
        "Increase it by 10 within 10 days of the report.",
        "Increase it within 10 days of the report. The bar lasts 10 days.",
        "Increase it within 10 days of the report. It adds a 10-day period.",
        "At least 10 days are added within 10 days of the report to replace it.",
        "Replace the allotment of not more than 10 months.",
        "Reduce it by the sum that can be repaid within 10 years; increase it.",
        "Reduce it by the sum that can be repaid within 10 years of it; increase it.",
        "The sum is reduced by the bills that are paid within 10 years after it.",
        "The allotment is increased by the aid lost within 10 months after it.",
        "The phrase “within 10 days of the report” replaces the old one.",
        "The phrase ‘within 10 days of the report’ replaces the old one.",
        "The phrase 'within 10 days of the report' replaces the old one.",
        "The words within 10 days of the notice are replaced by new words.",
        "The deadline that was within 10 days of the report is increased.",
        "The deadlines that were within 10 days of the report increased.",
        "The deadline was within 10 days of the report. Increase it.",
        "The amounts within 10 days of the report are increased.",
        "The phrase “within 10 days of the report replaces the old one.",
        "The phrase within 10 days of the report” replaces the old one.",
        "deleted text begin Increase it within 10 days of the report. deleted text end",
        "Strike ``within 10 days of the increase'' and insert ``within 5 days of it''.",
        "Striking within 10 days of the increase and inserting within 5 days of it.",
        "Within 10 days of the increase was struck in the last act.",
        "The act deleted a notice of a decrease within 10 days of the decision.",
        "The act repealed a notice of a decrease within 10 days of the decision.",
        "The act rescinded a notice of a decrease within 10 days of the decision.",
        "The rescission of a notice of a decrease within 10 days of the decision.",
        "The act abolished a notice of a decrease within 10 days of the decision.",
        "The time is increased; currently it is within 10 days of the notice.",
        "This removes the requirement to report an increase within 10 days of it.",
        "This eliminates a rule to report an increase within 10 days of it.",
        "This suspends any policy to report an increase within 10 days of it.",
        "This changes the time to report an increase within 10 days of it.",
        "The limit within 10 days of the report was increased.",
        "The limits within 10 days of the report were increased.",
        "The limit within 10 days of the report may be increased.",
        "The deadline is increased to  within 10 days of the report.",
        "Replace it within ten days of the report. Ten more are added.",
        "Increased visits are made within 10 days oftentimes.",
        "Increased hours are 5-10 a week; report within 10 days of the change.",
        "Increased hours are up to 20/10; report within 10 days of the change.",
        "The aid increases 1/2 if it is reported within 10 days of the change.",
        "The aid increases tenfold if it is reported within 10 days of the change.",
        "This act supersedes the increase that is reported within 10 days of the change.",
        "The increased aid is the wages earned within 10 months after the injury.",
        "The increase is the taxes actually paid within 10 months after the claim.",
        "The words ``within 10 days of the increase'' leave the act.",
        "Substitute a new card within 10 days of the report.",
        "This extends the deadline to report an increase within 10 days of it.",
        "This changes the period to report an increase within 10 days of it.",
        "This raises the limit to report an increase within 10 days of it.",
        "Under the old rule an increase was reported within 10 days of it.",
        "Under prior policy an increase was reported within 10 days of it.",
        "Under former provisions an increase was reported within 10 days of it.",
        "Under the previous timeframe an increase was due within 10 days of it.",
        "The increase equals the aid lost within 10 months after the request.",
        "Replace it with the average of the pay received within 10 days after it.",
        "Increase it to include bills that are due within 10 months after it.",
        "Increase it within 10 days of the report, by the tenth day.",
        "Formerly it was replaced if asked within 10 days of the report.",
        "Previously it was replaced if asked within 10 days of the report.",
        "They no longer replace it within 10 days of the report.",
        "They used to replace it within 10 days of the report.",
        "They had to replace it within 10 days of the report.",
        "This replaces the requirement to report within 10 days of the change.",
        "This replaces a rule to report within 10 days of the change.",
        "The limit within 10 days of the report has been increased.",
        "The limit within 10 days of the report is raised; increase it.",
        "Example: the rent increased, and it is reported within 10 days of it.",
        "Ms. A reports within 10 days of the increase in the rent.",
        "Mr. A reports within 10 days of the increase in the rent.",
        "Increase it by the 10th day, within 10 days of the report.",
        "Increase it within 10 days of the report. The fee is 10.00 then.",
        "Increase it within 10 days of the report and within 10 miles of it.",
        "Increase the period. The notice lasts at least 10 days.",
        # A time before an event measures what came before it.
        "The increase counts services furnished within 10 months before the claim.",
        "Notice of a decrease is sent within 10 days before the change.",
        "Notice of a decrease is sent within 10 days before or after the change.",
        # A length of time that a person gets.
        "If pay increases, child care is provided at least 10 months after it.",
        "If pay increases, aid is provided not less than 10 months from that date.",
        "If pay increases, aid is given no fewer than 10 months after it.",
        # A deadline that changes.
        "The deadline within 10 days of the report increases to 30 days.",
        "Old: report an increase within 10 days of it. Now it is a month.",
        "New: report an increase within 10 days of it. It was a month.",
        "The duty to report an increase within 10 days of it is waived.",
        "The duty to report an increase within 10 days of it has ended.",
        "The increase is twice what they report within 10 days of the change.",
        "The increase is double what they report within 10 days of the change.",
        "The increase equals what they report within 10 days of the change.",
        "The increase is the average of what they report within 10 days of it.",
        "Increase it to include what they report within 10 days of the change.",
        "Under the previous rule an increase is reported within 10 days of it.",
        "For instance, an increase is reported within 10 days of it.",
        "Report changes, e.g. an increase, within 10 days of the change.",
    ],
)
def test_every_other_form_stays_refused(text):
    assert _is_found(text)


# Known-bad: the time measures a sum of money.
@pytest.mark.parametrize(
    "verb",
    ["earned", "incurred", "lost", "recovered", "transferred", "withheld"]
    + ["paid", "made", "received", "due", "owed", "spent"],
)
def test_a_time_that_measures_a_sum_stays_refused(verb):
    assert _is_found(f"The increase is the money {verb} within 10 months after it.")
    assert _is_found(
        f"The increase is money {verb} to the worker within 10 days of it."
    )
    text = f"The increase is money that was {verb} by them within 10 months after it."
    assert _is_found(text)


@pytest.mark.parametrize("verb", ["paid", "made", "received", "due", "owed", "spent"])
@pytest.mark.parametrize("state", ["is", "be"])
def test_a_verb_of_a_sum_after_a_present_form_is_a_deadline(state, verb):
    text = (
        f"The increased aid can, or must, {state} {verb} within 10 days of the report."
    )
    assert not _is_found(text)
    assert _is_found(text.replace("of the report", "of a day before the report"))
    assert _is_found(text.replace("of the report", "before the report"))


@pytest.mark.parametrize("verb", ["paid", "made", "received", "due", "owed", "spent"])
@pytest.mark.parametrize(
    "words",
    [
        "that is",
        "which is",
        "if it is",
        "that be",
        "that are",
        "which are",
        "if they are",
    ],
)
def test_a_cost_that_is_paid_within_a_time_stays_refused(words, verb):
    assert _is_found(
        f"The deduction is increased for each cost {words} {verb} within 10 months "
        "of the report."
    )


@pytest.mark.parametrize(
    "words",
    ["the sum of", "the total of", "the value of", "based on", "meant to cover"]
    + ["computed from", "computing", "calculated from", "a calculation of"],
)
def test_words_of_a_sum_keep_the_check(words):
    text = "The increased aid is {} what they report within 10 days of the change."
    assert _is_found(text.format(words))
    assert not _is_found(text.format("for"))


@pytest.mark.parametrize(
    "amount",
    ["$50", "£50", "€50", "50 ¢", "fifty dollars", "5 cents", "50 USD", "5%"]
    + ["5 percent", "5 per cent", "5 per centum", "a percentage", "one-half"]
    + ["a third", "a quarter", "twice the sum", "double the sum", "1.5 times it"]
    + ["multiplying it"],
)
def test_a_text_with_an_amount_stays_refused(amount):
    text = f"The increase in aid, {amount}, is paid within 10 days of the report."
    assert _is_found(text)
    assert not _is_found(text.replace(f", {amount},", ""))


@pytest.mark.parametrize(
    "verb",
    ["increased", "decreased", "reduced", "replaced"]
    + ["extended", "changed", "raised", "lowered"],
)
def test_a_number_that_measures_the_change_stays_refused(verb):
    text = "Increase it. The date is {} the day set within 10 days of the report."
    assert _is_found(text.format(f"{verb} by"))
    assert _is_found(text.format(f"{verb} each month by"))
    assert _is_found(text.format(f"{verb} for the whole of that month by"))
    assert not _is_found(text.format("above"))


# Known-bad: another number.
@pytest.mark.parametrize(
    ("written", "value"),
    [
        ("110", "10"),
        ("10.5", "10"),
        ("10 1/2", "10"),
        ("1/10", "10"),
        ("5-10", "10"),
        ("10,000", "10"),
        ("10", "10.5"),
        ("twenty-one", "20"),
        ("twenty-one", "1"),
        ("one hundred", "1"),
        ("one hundred ten", "10"),
        ("the", "10"),
        ("twenty (30)", "20"),
        ("twenty (30)", "30"),
    ],
)
def test_the_number_is_taken_whole(written, value):
    assert _is_found(f"Increase the aid within {written} days of the report.", value)


def test_the_number_has_a_unit_of_time():
    for unit in ("hours", "days", "weeks", "months", "years", "calendar days"):
        assert not _is_found(f"Replace it within 10 {unit} of the report.")
    for unit in ("miles", "members", "percent", "points", ""):
        assert _is_found(f"Replace it within 10 {unit} of the report.")


def test_money_is_never_a_deadline():
    text = "Replace it within 10 days of the report."
    assert _is_found(text, dtype="Money", unit="USD")
    assert _is_found(text, dtype="Money")


def test_two_texts_are_not_one_phrase():
    assert _is_found("10 days of the report", source="Replace it within")
    assert _is_found("10 days of the report, increased", source="Replace it within")
    # A heading can repeat the deadline.
    text = "Replace it within 10 days of the report."
    assert not _is_found(text, source="Replacement within 10 days")
    assert _is_found(text, source="Section 10")
    assert _is_found("Increase it.", source="Replacement within 10 days")


# Known-bad: a numeric result of the module ignores the value.
@pytest.mark.parametrize(
    ("result", "found"),
    [
        (_derived("benefit", "base", "Money", "USD"), True),
        (_derived("rate_paid", "base", "Rate"), True),
        (_derived("days_added", "base", "Count"), True),
        (_derived("new_due_date", "base", "Date"), True),
        (_derived("benefit_amount", "base", "String"), True),
        (_derived("label", "base", "String", "USD"), True),
        (_derived("untyped", "base", ""), True),
        (_derived("untyped_amount", "base", ""), True),
        (_derived("other_decision", "base", "Judgment"), False),
        (_derived("label", "base", "String"), False),
        (_derived("label", "base", "Text"), False),
        (_derived("label", "base", "Enum"), False),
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
        "True <= limit",
        "limit > false",
        "sum(days_to_issuance <= limit) > base",
        "(days_to_issuance <= limit) * 50 > base",
        "days_to_issuance <= limit and 2 * base > total",
        "days_to_issuance <= limit and us:rules/x#limit > base",
        "days_to_issuance <= limit and base == limit",
        "days_to_issuance <= limit and limit",
        "limit == days_to_issuance",
        "days_to_issuance <= limit and base - other > total",
        "days_to_issuance <= limit and base + other > total",
        "days_to_issuance <= limit and base / other > total",
        "days_to_issuance <= limit and base % other > total",
        "days_to_issuance <= limit == raised",
        "0 <= days_to_issuance <= limit",
        "base <= limit <= days_to_issuance",
        "limit >= days_to_issuance == raised",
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


@pytest.mark.parametrize("dtype", ["Count", "Integer", "Decimal", "Number"])
@pytest.mark.parametrize("rule_dtype", ["Judgment", "Bool", "Boolean"])
def test_each_spelling_of_a_count_and_a_decision(dtype, rule_dtype):
    assert not _is_found(dtype=dtype, rule_dtype=rule_dtype)


def test_only_a_plain_count_is_a_limit():
    text = "Benefits increase within 10 days of the report."
    assert not _is_found(text)
    assert _is_found(text, dtype="Rate")
    assert _is_found(text, dtype="Decimal", unit="percent")
    assert _is_found(text, dtype="")
    assert _is_found(text, "1" * 5_000)


def test_each_version_is_stated():
    text = "Increase it within 10 days of the report, now within 20 days of it."
    assert not _is_found(text, ["10", "20"])
    assert _is_found(text, ["10", "30"])
    assert _is_found(text, ["10", "base"])
    assert _is_found(text, [])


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
        "within 10 days of it " * 10_000 + "is increased",
    ],
)
def test_long_texts_end(text):
    start = time.monotonic()
    deadlines({"limit": [text]}, yaml.safe_load(_module())["rules"])
    assert time.monotonic() - start < 10


def test_an_ordinal_is_the_same_number():
    text = "Increase it within {} days of the report, on the {} day."
    for word, value, ordinal in (
        ("two", "2", "second"),
        ("ten", "10", "tenth"),
        ("twenty", "20", "twentieth"),
        ("twenty-one", "21", "twenty-first"),
    ):
        assert _is_found(text.format(word, ordinal), value)
        assert not _is_found(text.format(word, "same"), value)


def test_a_parameter_with_an_odd_name_or_version_is_no_limit():
    parameter = {"kind": "parameter", "dtype": "Count"}
    decision = _derived("decision", "days_to_issuance <= limit", "Judgment")
    for name, versions, expected in (
        ("limit", [{"formula": "10"}], {"limit"}),
        ("limit", ["10"], set()),
        ("limit(", [{"formula": "10"}], set()),
        ("x|limit", [{"formula": "10"}], set()),
        ("li.it", [{"formula": "10"}], set()),
    ):
        rule = {**parameter, "name": name, "versions": versions}
        assert deadlines({name: [DAYS]}, [rule, decision]) == expected


def test_a_name_of_two_rules_is_no_limit():
    for text in (DAYS, "Increase it by 10 days after the report.", "It lasts 10 days."):
        module = yaml.safe_load(_module(text))
        second = yaml.safe_load(_module())["rules"][0]
        for place in (0, 1):
            both = {**module, "rules": [*module["rules"]]}
            both["rules"].insert(place, second)
            assert find_unused_modifier_parameter_issues(yaml.safe_dump(both))
