"""A number that a rule hands on from another module moves a pair of cases, or stands
still in one.

Made-up law and rules, after 26 USC 32(i)(1), whose sum holds an imported gain, and
25B(b)(1), whose steps go by an imported income.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from axiom_encode.harness import pair_handed_on_number
from tests.pair_cases import pair_finding

TARGET = "us:statutes/7/9998#"
SUM_LAW = "The credit is allowed unless the disqualified income exceeds $10,000."
WHERE = "7 USC 9999(a)(1), 7 USC 9999(a)(2)"
GAIN, INTEREST = "gain_taken_into_account", "interest_received"
TOTAL, EXCEEDS = "disqualified_income", "disqualified_income_exceeds_limit"
CREDIT, LIMIT = "credit_is_allowed", "disqualified_income_limit"
SUM = {
    LIMIT: "10000",
    GAIN: "net_gain",
    TOTAL: f"{INTEREST} + {GAIN}",
    EXCEEDS: f"{TOTAL} > {LIMIT}",
    CREDIT: f"not {EXCEEDS}",
}


def _provider(**rules):
    return json.dumps(
        {
            "format": "rulespec/v1",
            "inputs": [{"name": "fact_of_the_other_module"}],
            "rules": [
                {
                    "name": name,
                    "kind": "derived",
                    "entity": "Person",
                    "dtype": dtype,
                    "period": "Year",
                    "versions": [{"effective_from": "2020-01-01", "formula": formula}],
                }
                for name, (dtype, formula) in rules.items()
            ],
        }
    )


OTHER = {
    "net_gain": ("Money", "fact_of_the_other_module"),
    "adjusted_income": ("Money", "fact_of_the_other_module"),
    "limit_of_the_year": ("Money", "7000 + fact_of_the_other_module"),
    "is_married": ("Judgment", "fact_of_the_other_module > 0"),
}


def _finding(law, rules, cases, where=None):
    """Cases are ``(fact of the other module, own facts, results)``."""

    provider = _provider(**OTHER)
    digest = "sha256:" + hashlib.sha256(provider.encode()).hexdigest()
    words = {
        name: formula.replace("(", " ").replace("-", " ").split()
        for name, formula in rules.items()
    }
    return pair_finding(
        law,
        rules,
        [
            ("2021", {f"{TARGET}input.fact_of_the_other_module": given, **own}, results)
            for given, own, results in cases
        ],
        where=where,
        imports={
            rule: [
                {"target": TARGET + name, "output": name, "hash": digest}
                for name in OTHER
                if name in used
            ]
            for rule, used in words.items()
        },
        context={TARGET[:-1]: provider},
    )


def _sum_case(gain, interest, **other):
    """The results by the law: a loss takes nothing off."""

    total = interest + max(gain, 0)
    results = {
        GAIN: gain,
        TOTAL: total,
        EXCEEDS: total > 10000,
        CREDIT: total <= 10000,
    }
    return gain, {INTEREST: interest}, {**results, **other}


# At the limit and one dollar above it, by the interest alone.
AT_THE_LIMIT = [_sum_case(3000, 7000), _sum_case(3000, 7001)]
# The same without a gain, and one case with a gain.
WITHOUT_A_GAIN = [_sum_case(0, 10000), _sum_case(0, 10001), _sum_case(3000, 2000)]


def _limit_handed_on(limit):
    return [(g, own, {**results, LIMIT: limit}) for g, own, results in AT_THE_LIMIT]


@pytest.mark.parametrize(
    ("rules", "cases"),
    [
        (SUM, AT_THE_LIMIT),
        (SUM, WITHOUT_A_GAIN),
        (
            {**SUM, TOTAL: f"{INTEREST} + max(0, {GAIN})"},
            [*AT_THE_LIMIT, _sum_case(-500, 9000)],
        ),
        ({**SUM, LIMIT: "limit_of_the_year"}, _limit_handed_on(10000)),
    ],
    ids=["gain in the pair", "gain in another case", "floor", "limit"],
)
def test_a_sum_with_a_handed_on_number_has_its_pair(rules, cases):
    assert _finding(SUM_LAW, rules, cases) is None


def test_the_pair_reaches_a_rule_that_only_reads_the_comparison():
    law = "No credit is allowed if the disqualified income of the taxpayer exceeds $10,000."
    barred = "credit_is_barred"
    rules = {name: rule for name, rule in SUM.items() if name != CREDIT}
    cases = [
        (gain, own, {**results, barred: results[EXCEEDS]})
        for gain, own, results in AT_THE_LIMIT
    ]
    for *_given, results in cases:
        del results[CREDIT]
    assert _finding(law, {**rules, barred: EXCEEDS}, cases) is None


def test_each_pair_of_cases_shows_one_condition():
    law = (
        f"(1) {SUM_LAW}\n(2) A rebate is allowed unless the disqualified income exceeds "
        "$10,000."
    )
    rebate = "rebate_is_allowed"
    rules = {**SUM, rebate: SUM[CREDIT]}
    cases = [
        (gain, own, {**results, rebate: results[CREDIT]})
        for gain, own, results in [*AT_THE_LIMIT, _sum_case(3000, 7500)]
    ]
    assert _finding(law, rules, cases, where=WHERE) is None
    assert _finding(law, rules, cases[:2], where=WHERE) is not None


WRONG_SUMS = {
    "the number stated in no case": (
        SUM,
        [
            (g, own, {k: v for k, v in results.items() if k != GAIN})
            for g, own, results in AT_THE_LIMIT
        ],
    ),
    "the number moves with the module's fact": (
        SUM,
        [AT_THE_LIMIT[0], (3000, *_sum_case(3001, 7001)[1:])],
    ),
    "the sum reads the import itself": (
        {**SUM, TOTAL: f"{INTEREST} + net_gain"},
        AT_THE_LIMIT,
    ),
    "the stated sum isn't the sum": (
        SUM,
        [_sum_case(3000, 7000), _sum_case(3000, 7001, **{TOTAL: 10002})],
    ),
    "below instead of above": ({**SUM, EXCEEDS: f"{TOTAL} < {LIMIT}"}, AT_THE_LIMIT),
    "plus and minus exchanged": (
        {**SUM, TOTAL: f"{INTEREST} - {GAIN}"},
        WITHOUT_A_GAIN,
    ),
    "no case with a gain": (SUM, WITHOUT_A_GAIN[:2]),
    "the floor left out": (SUM, [*AT_THE_LIMIT, _sum_case(-500, 9000)]),
    "the limit of another year": (
        {**SUM, LIMIT: "limit_of_the_year"},
        _limit_handed_on(9000),
    ),
    "a number with something around it": ({**SUM, GAIN: "1 * net_gain"}, AT_THE_LIMIT),
    "a limit that can't be worked out": (
        {**SUM, LIMIT: "1 * limit_of_the_year"},
        _limit_handed_on(10000),
    ),
    "one case states a fact that the other doesn't": (
        SUM,
        [
            (3000, {"unrelated_fact": True, INTEREST: 7000}, AT_THE_LIMIT[0][2]),
            AT_THE_LIMIT[1],
        ],
    ),
}


@pytest.mark.parametrize("form", WRONG_SUMS)
def test_a_sum_that_the_cases_do_not_confirm_stays_refused(form):
    rules, cases = WRONG_SUMS[form]
    assert _finding(SUM_LAW, rules, cases) is not None


STEP_LAW = (
    "The percentage is\u2014\n"
    "(1) if the adjusted income of the taxpayer is not over $30,000, 50 percent, and\n"
    "(2) if the adjusted income of the taxpayer is over $30,000, 20 percent."
)
INCOME, AMOUNT = "adjusted_income_of_the_taxpayer", "amount_of_paragraph_1"
NOT_OVER = "adjusted_income_is_not_over_the_amount"
OVER, PERCENTAGE = "adjusted_income_is_over_the_amount", "percentage"
STEPS = {
    AMOUNT: "30000",
    INCOME: "adjusted_income",
    NOT_OVER: f"{INCOME} <= {AMOUNT}",
    OVER: f"{INCOME} > {AMOUNT}",
    PERCENTAGE: f"if {NOT_OVER}: 0.5 else: 0.2",
}


def _step_case(income, **other):
    over = income > 30000
    results = {
        INCOME: income,
        NOT_OVER: not over,
        OVER: over,
        PERCENTAGE: 0.2 if over else 0.5,
    }
    return income, {}, {**results, **other}


THREE_INCOMES = [_step_case(income) for income in (20000, 30000, 30001)]


def test_a_handed_on_number_moves_a_pair():
    assert _finding(STEP_LAW, STEPS, THREE_INCOMES, where=WHERE) is None


WRONG_STEPS = {
    "the number under two names": (
        {**STEPS, "income_again": "adjusted_income"},
        [_step_case(income, income_again=income) for income in (20000, 30000, 30001)],
    ),
    "a yes or no moves with the number": (
        {**STEPS, "taxpayer_is_married": "is_married"},
        [
            _step_case(income, taxpayer_is_married=income > 30000)
            for income in (20000, 30000, 30001)
        ],
    ),
    "a yes or no stated in no case": (
        {**STEPS, "taxpayer_is_married": "is_married"},
        [
            *THREE_INCOMES,
            (0, {"unrelated": True}, {"taxpayer_is_married": False}),
        ],
    ),
    "a sign before the number": ({**STEPS, INCOME: "- adjusted_income"}, THREE_INCOMES),
}


@pytest.mark.parametrize("form", WRONG_STEPS)
def test_steps_without_a_pair_for_each_stay_refused(form):
    rules, cases = WRONG_STEPS[form]
    assert _finding(STEP_LAW, rules, cases, where=WHERE) is not None


def test_no_pair_is_asked_for_when_nothing_is_open_and_none_for_a_bare_outline(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        pair_handed_on_number, "number_pairs", lambda *_a, **_k: calls.append(1) or {}
    )
    own = {**SUM, GAIN: "gain"}
    cases = [(gain, {**facts, "gain": gain}, r) for gain, facts, r in AT_THE_LIMIT]
    assert _finding(SUM_LAW, own, cases) is None
    outline = f"a\n{SUM_LAW}\nb\nA rebate is allowed unless the income exceeds $5,000."
    assert _finding(outline, SUM, AT_THE_LIMIT) is not None
    assert not calls
    assert _finding(SUM_LAW, SUM, AT_THE_LIMIT) is not None
    assert calls


def test_a_pair_that_counted_before_does_not_count_again():
    """The module's own facts show one of the conditions; the other one stays open."""

    law = (
        "(1) No credit is allowed if the disqualified income exceeds $10,000.\n"
        "(2) No rebate is allowed if the disqualified income exceeds $10,000."
    )
    other = "income_of_another_section"
    rules = {
        LIMIT: "10000",
        other: "adjusted_income",
        TOTAL: f"{INTEREST} + gain",
        "credit_is_barred": f"{TOTAL} > {LIMIT}",
    }
    cases = [
        (
            500,
            {**facts, "gain": gain},
            {other: 500, TOTAL: r[TOTAL], "credit_is_barred": r[EXCEEDS]},
        )
        for gain, facts, r in AT_THE_LIMIT
    ]
    finding = _finding(law, rules, cases, where=WHERE)
    assert finding is not None and finding.count("; provision (") == 0
