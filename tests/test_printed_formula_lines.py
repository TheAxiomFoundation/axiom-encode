"""Formulas that a stored page gives as a line of their own.

The two sentences of 7 CFR 273.10(a)(1)(iii) are the stored ones. The reading club, its
rules and its cases are made up.
"""

import math

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.printed_formula_lines import (
    day_as_another,
    is_day,
    worded_formula,
)
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

GENERAL = "Formula (ER07OC94.022, verified official image): X = (a * b) / c\n\n"
STANDARD = (
    "(A) For State agencies which use a standard 30-day calendar or fiscal month the "
    "formula is as follows, keeping in mind that the date of application for someone "
    f"applying on the 31st of a month is the 30th:\n\n{GENERAL}"
    "Formula (ER25SE06.014, verified official image): full month's benefits * (31 - date "
    "of application) / 30 = allotment"
)
EXACT = (
    "(B) For State agencies which use the exact number of days in a month, the formula "
    f"is:\n\n{GENERAL}"
    "Formula (ER25SE06.015, verified official image): full month's benefits * (number of "
    "days in month + 1 - date of application) / number of days in month = allotment"
)
PAGE = f"{STANDARD}\n\n{EXACT}"
NAMED = {"last_day": 31, "month_days": 30}


def matches(clause, formula, text=PAGE):
    extract = vp.extract_typed_numeric_inventory_occurrences_from_text
    start = text.index(clause)
    return sc._formula_execution_matches_source_branch(
        sc._FormulaExecution((), formula, None, False, NAMED),
        sc.SourceStructureBranch(
            ("A",), "formula-clause", "(A)", clause, start, start + len(clause)
        ),
        interval=None,
        formula_environment={},
        source_text=text,
        extract_numeric_occurrences=extract,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )


def test_the_expression_is_read_whole():
    assert worded_formula(STANDARD, PAGE) == (
        "full_months_benefits * (31 - date_of_application) / 30"
    )
    assert worded_formula(EXACT, PAGE) == (
        "full_months_benefits * (number_of_days_in_month + 1 - date_of_application)"
        " / number_of_days_in_month"
    )


@pytest.mark.parametrize(
    ("clause", "formula"),
    [
        (STANDARD, "full * (last_day - day) / month_days"),
        (STANDARD, "full * (31 - day) / 30"),
        (STANDARD, "floor((31 - day) * full / 30)"),
        (EXACT, "full * (days + 1 - day) / days"),
        (EXACT, "(1 + days - day) * full / days"),
    ],
)
def test_the_printed_formula_is_accepted(clause, formula):
    assert matches(clause, formula)


@pytest.mark.parametrize(
    ("clause", "formula"),
    [
        (STANDARD, "full * (30 - day) / 30"),
        (STANDARD, "full * (last_day - day) / last_day"),
        (STANDARD, "full * (31 + day) / 30"),
        (STANDARD, "full * (day - 31) / 30"),
        (STANDARD, "full * 31 - day / 30"),
        (STANDARD, "full * (31 - day)"),
        (STANDARD, "full * (31 - day) / 30 * 2"),
        (STANDARD, "full * (31 - day) / 30 + 1"),
        (STANDARD, "full * days_left / 30"),
        (STANDARD, "full * days_left / days"),
        (EXACT, "full * (days - day) / days"),
        (EXACT, "full * (days - 1 - day) / days"),
        (EXACT, "full * (days + 1 - day) / 30"),
        (EXACT, "full * (30 + 1 - day) / days"),
        (EXACT, "full * (days + 1 - day) / other_days"),
        (EXACT, "full * (day + 1 - days) / days"),
        (EXACT, "full * (days + 1 - day)"),
        (EXACT, "days + 1 - day"),
        (EXACT, "full * days_left / days"),
    ],
)
def test_another_formula_stays_refused(clause, formula):
    assert not matches(clause, formula)


def test_a_name_is_the_same_in_small_and_capital_letters():
    line = (
        "Formula (AB1, verified official image): Full fee * (Days in season + 1 - day of "
        "joining) / days in season = fee due"
    )
    assert matches(line, "full * (days + 1 - day) / days", line)
    assert not matches(line, "full * (days + 1 - day) / other_days", line)


def test_a_bracket_without_a_sign_leaves_the_formula_to_the_sentence_reader():
    line = WORDS.replace("fee * (", "fee (")
    assert matches(line, "full * (51 - day) / 50", line)


LINE = "Formula (AB1, verified official image): "
WORDS = f"{LINE}full fee * (51 - day of joining) / 50 = fee due"
LETTERS = f"{LINE}X = (a * b) / c\n\n"
LEAD = "The formula is:\n\n"


@pytest.mark.parametrize("above", ["", LETTERS, f"{LINE}y = (k * m) / n\n"])
def test_a_line_with_words(above):
    clause = f"{LEAD}{above}{WORDS}"
    assert worded_formula(clause, clause) == "full_fee * (51 - day_of_joining) / 50"


@pytest.mark.parametrize(
    "clause",
    [
        # An ordinary sentence, and a line that goes on.
        f"{LEAD}full fee * (51 - day of joining) / 50 = fee due",
        f"The rule has the {WORDS}",
        f"{LEAD}{WORDS}, rounded down",
        f"{LEAD}{WORDS} rounded to the nearest dollar",
        f"{LEAD}{WORDS}, in cash",
        f"{LEAD}{WORDS}\n= fee paid",
        # Only the general formula, two of them, or two lines with words.
        f"{LEAD}{LETTERS}",
        f"{LEAD}{LETTERS}{LETTERS}{WORDS}",
        f"{LEAD}{WORDS}\n\n{WORDS}",
        # Words between the two lines, and the general formula below.
        f"{LEAD}{LETTERS}Or in words:\n\n{WORDS}",
        f"{LEAD}{LETTERS}For each member:\n\n{WORDS}",
        f"{LEAD}{WORDS}\n\n{LETTERS}",
        # Another multiplication or division, a letter twice, a number, a sum.
        f"{LEAD}{LINE}X = a * b\n\n{WORDS}",
        f"{LEAD}{LINE}X = a / b * c\n\n{WORDS}",
        f"{LEAD}{LINE}X = (a * b) / (c * d)\n\n{WORDS}",
        f"{LEAD}{LINE}X = (a * a) / c\n\n{WORDS}",
        f"{LEAD}{LINE}X = (a * b) / 50\n\n{WORDS}",
        f"{LEAD}{LINE}X = (a * b) / 5\n\n{WORDS}",
        f"{LEAD}{LINE}X = (fee * b) / c\n\n{WORDS}",
        f"{LEAD}{LINE}fee = (a * b) / c\n\n{WORDS}",
        f"{LEAD}{LINE}X = (a * (b - d)) / c\n\n{WORDS}",
        f"{LEAD}{LETTERS}{WORDS.replace('51 -', '51 - 2 *')}",
        # A name that holds a step, one letter as a name, and signs that aren't read.
        f"{LEAD}{WORDS.replace('full fee', 'half of the fee')}",
        f"{LEAD}{WORDS.replace('full fee', 'fee less discount')}",
        f"{LEAD}{WORDS.replace('full fee', 'the lesser of fee and cap')}",
        f"{LEAD}{WORDS.replace('full fee', 'f')}",
        f"{LEAD}{WORDS.replace('/ 50', '/ 50%')}",
        f"{LEAD}{WORDS.replace('/ 50', '/ 1,050')}",
        f"{LEAD}{WORDS.replace('day of joining', 'joining-day')}",
        f"{LEAD}{WORDS.replace('(51', '[51')}",
        f"{LEAD}{WORDS.replace('(51', '51')}",
        # A bracket without a sign before it, and an "x" that can be a sign.
        f"{LEAD}{WORDS.replace('fee * (', 'fee (')}",
        f"{LEAD}{WORDS.replace('full fee', 'full fee x rate')}",
        # One operation: nothing was asked for its shape before.
        f"{LEAD}{LINE}full fee / 50 = fee due",
        # More arithmetic beside the line.
        f"{LEAD}{WORDS}\n\nThe result is reduced by the discount.",
        f"{LEAD}{WORDS}\n\nThe fee is fee due * 2 + 5.",
        f"{LEAD}{WORDS}\n\nFormula (AB2): see the table",
    ],
)
def test_other_texts_are_read_as_before(clause):
    assert worded_formula(clause, clause) is None


@pytest.mark.parametrize(
    "explained",
    [
        "where a is the full fee",
        "In the formula, a is the full fee.",
        "a = the full fee",
        "c: the days of the season",
        "b means the days that are left.",
        "The letter “c” stands for 50.",
        "X is the fee due.",
        "The fee (a is the full fee) is due at once.",
        "The fee (a = the full fee) is due at once.",
        "where the letters follow the order of the words",
    ],
)
def test_explained_letters_keep_the_general_formula(explained):
    clause = f"{LEAD}{LETTERS}{WORDS}"
    assert worded_formula(clause, clause) is not None
    assert worded_formula(clause, f"{clause}\n\n(b) {explained}") is None
    assert worded_formula(clause, f"{explained}\n\n{clause}") is None


CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "policies/fns/synthetic-handbook/page-9"
FORMULA = "complete-source-unit:tests/formula-branch-unwitnessed"
FIFTY = (
    f"(a) For a club with a season of 50 days the formula is:\n\n{LETTERS}"
    f"{LINE}full season's fee * (51 - day of joining) / 50 = fee due"
)
OTHER = (
    f"(b) For a club with another season the formula is:\n\n{LETTERS}"
    f"{LINE}full season's fee * (number of days in season + 1 - day of joining) / "
    "number of days in season = fee due"
)
CLUB = f"{FIFTY}\n\n{OTHER}"
RIGHT = {
    "fee_for_fifty_days": "season_fee * (51 - joining_day) / 50",
    "fee_for_other_season": "season_fee * (season_days + 1 - joining_day) / season_days",
}


def findings(formulas, text=CLUB, checks=(FORMULA,), day=13):
    facts = {"season_fee": "Money", "joining_day": "Count", "season_days": "Count"}
    unit = {"Money": {"unit": "USD"}}
    monthly = {"entity": "Household", "period": "Month"}
    payload = {
        "format": "rulespec/v1",
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [
            {"name": name, "dtype": dtype, **monthly, **unit.get(dtype, {})}
            for name, dtype in facts.items()
        ],
        "rules": [
            {
                "name": name,
                "kind": "derived",
                "dtype": "Money",
                "unit": "USD",
                **monthly,
                "source": f"{CITATION}({label})",
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": CITATION,
                                    "excerpt": " ".join(clause.split()),
                                },
                            }
                        ]
                    }
                },
                "versions": [{"effective_from": "2026-01-01", "formula": formula}],
            }
            for (name, formula), label, clause in zip(
                formulas.items(), "ab", (FIFTY, OTHER), strict=True
            )
        ],
    }
    cases = []
    for fee, day, days in ((100, 1, 40), (200, 11, 40), (300, 21, 80), (77, day, 64)):
        given = {"season_fee": fee, "joining_day": day, "season_days": days}
        cases.append(
            {
                "name": f"{fee} {day} {days}",
                "period": "2026-01",
                "input": {f"us:{MODULE}#input.{k}": v for k, v in given.items()},
                "output": {
                    f"us:{MODULE}#{name}": eval(formula, {"floor": math.floor}, given)
                    for name, formula in formulas.items()
                },
            }
        )
    result = replay_case(
        ReplayCase(
            case_id="formula-lines",
            run_id="synthetic",
            citation=CITATION,
            module_path=f"{MODULE}.yaml",
            candidate=yaml.safe_dump(payload, sort_keys=False),
            tests=yaml.safe_dump(cases, sort_keys=False),
            source=text,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert result["error"] is None, result
    return [i.check for i in result["issues"] if i.check in checks]


ABSENT = "complete-source-unit:tests/rounding-formula-absent"
UNWITNESSED = "complete-source-unit:tests/rounding-unwitnessed"


def test_a_rounding_sentence_keeps_its_own_demand():
    rounded = "The fee due is rounded down to the nearest lower whole dollar."
    text = CLUB.replace(FIFTY, f"{FIFTY}\n\n{rounded}")
    checks = FORMULA, ABSENT, UNWITNESSED
    assert findings(RIGHT, text, checks) == [ABSENT]
    floor = {name: f"floor({formula})" for name, formula in RIGHT.items()}
    assert findings(floor, text, checks) == []


def test_a_file_with_both_formulas_passes():
    assert findings(RIGHT) == []


@pytest.mark.parametrize(
    "wrong",
    [
        {"fee_for_fifty_days": "season_fee * (50 - joining_day) / 50"},
        {"fee_for_fifty_days": "season_fee * (51 - joining_day) / 51"},
        {
            "fee_for_other_season": "season_fee * (season_days - joining_day) / season_days"
        },
        {"fee_for_other_season": "season_fee * (season_days + 1 - joining_day) / 50"},
    ],
)
def test_a_file_with_one_other_formula_is_refused(wrong):
    assert findings(RIGHT | wrong) == [FORMULA]


def test_a_file_is_refused_if_the_text_explains_the_letters():
    assert findings(RIGHT, f"{CLUB}\n\n(c) a means the fee.") == [FORMULA] * 2


LIMIT = "complete-source-unit:tests/boundary-unexercised"
LAST = "someone joining on the 51st of a season is the 50th"
AS_IF = "a member joining on the 51st is treated as though it joined on the 50th"


@pytest.mark.parametrize(
    ("sentence", "day"),
    [
        (STANDARD, 31),
        (
            "A household that applies on the 31st of a month will be treated as though it "
            "applied on the 30th of the month",
            31,
        ),
        (AS_IF, 51),
        (EXACT, None),
        ("The notice is due on the 10th of a month", None),
        ("It is due on the 10th. The payment is the 15th", None),
        ("on the 10th of a month, and the payment on the 15th", None),
        ("applying on the 30th of a month is the 30th", None),
        ("on the 10th of a month or the 12th of the next is the 15th", None),
    ],
)
def test_a_day_that_counts_as_another(sentence, day):
    assert day_as_another(sentence) == day


def test_a_day_as_a_number_or_in_a_date():
    assert all(is_day(value, 31) for value in (31, 31.0, "2026-10-31", "31"))
    assert not any(is_day(value, 31) for value in (30, 131, True, "2026-10-30", None))
    assert is_day("2026-10-02", 2) and not is_day("2026-10-12", 2)


@pytest.mark.parametrize("sentence", [LAST, AS_IF])
def test_one_case_has_the_day_that_counts_as_another(sentence):
    """The check asks for the case. It doesn't ask for a rule, and it says no result."""
    text = CLUB.replace(
        "days the formula is", f"days, keeping in mind that {sentence}, the formula is"
    )
    assert text != CLUB
    checks = FORMULA, LIMIT
    assert findings(RIGHT, text, checks) == [LIMIT]
    assert findings(RIGHT, text, checks, day=51) == []
    assert findings(RIGHT, CLUB, checks) == []


def test_the_day_is_asked_for_only_beside_such_a_line():
    text = CLUB.replace(
        "days the formula is", f"days, keeping in mind that {LAST}, the formula is"
    )
    sentence = text.replace("Formula (AB1", "The formula (AB1")
    assert LIMIT not in findings(RIGHT, sentence, (FORMULA, LIMIT))
