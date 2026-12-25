"""The supplied encoder output, followed by made-up provisions."""

import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_nz_label_operands import NZ as KITES
from tests.test_nz_label_operands import analyse, findings, marks_of

MODULE = """\
format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: nz/statute/act/public/2018/0032/schedule/2/definition/income-test-4
    source_sha256: bc0382648a17f778af431f5dedb54e7eab78a957a41776d3a1752afc1d50afc5
  summary: Income Test 4 means that the applicable rate of benefit must be reduced
    by 35 cents for every $1 of the total income of the beneficiary and the beneficiary’s
    spouse or partner that is more than $160 a week
  interpretations:
  - id: proportional-part-dollar-excess
    status: open
    question: Does the reduction apply proportionally to fractions of a dollar above
      the weekly income threshold?
    texts:
    - corpus_citation_path: nz/statute/act/public/2018/0032/schedule/2/definition/income-test-4
      excerpt: 35 cents for every $1 of the total income of the beneficiary and the
        beneficiary’s spouse or partner that is more than $160 a week
    reading: Apply the reduction rate to the entire excess, including fractions of
      a dollar.
    alternatives:
    - id: complete-dollars-only
      reading: Count only complete dollars of excess income, as in a published Ministry
        of Social Development example.
      effect: Discarding the fractional dollar reduces the amount deducted whenever
        the excess includes a fraction of a dollar.
    basis: The definition says “for every $1” without requiring complete dollars or
      directing that excess income be rounded down.
    affects:
    - income_test_4
units:
- name: NZD
  kind: currency
  minor_units: 2
inputs:
- name: beneficiary_and_spouse_or_partner_total_weekly_income
  entity: Person
  dtype: Money
  unit: NZD
  period: Week
rules:
- name: income_test_4_weekly_income_threshold
  kind: parameter
  dtype: Money
  unit: NZD
  period: Week
  source: Social Security Act 2018, Schedule 2, Income Test 4
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: amount
        source:
          corpus_citation_path: nz/statute/act/public/2018/0032/schedule/2/definition/income-test-4
          excerpt: more than $160 a week
  versions:
  - effective_from: '2021-04-01'
    formula: "160"
- name: income_test_4_reduction_cents
  kind: parameter
  dtype: Integer
  source: Social Security Act 2018, Schedule 2, Income Test 4
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: amount
        source:
          corpus_citation_path: nz/statute/act/public/2018/0032/schedule/2/definition/income-test-4
          excerpt: 35 cents for every $1
  versions:
  - effective_from: '2021-04-01'
    formula: "35"
- name: income_test_4_income_increment
  kind: parameter
  dtype: Money
  unit: NZD
  source: Social Security Act 2018, Schedule 2, Income Test 4
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: amount
        source:
          corpus_citation_path: nz/statute/act/public/2018/0032/schedule/2/definition/income-test-4
          excerpt: for every $1
  versions:
  - effective_from: '2021-04-01'
    formula: "1"
- name: income_test_4_reduction_rate
  kind: parameter
  dtype: Rate
  source: Social Security Act 2018, Schedule 2, Income Test 4
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: parameter
        source:
          corpus_citation_path: nz/statute/act/public/2018/0032/schedule/2/definition/income-test-4
          excerpt: reduced by 35 cents for every $1
  versions:
  - effective_from: '2021-04-01'
    formula: "0.35"
- name: income_test_4
  kind: derived
  entity: Person
  dtype: Money
  unit: NZD
  period: Week
  source: Social Security Act 2018, Schedule 2, Income Test 4
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: formula
        source:
          corpus_citation_path: nz/statute/act/public/2018/0032/schedule/2/definition/income-test-4
          excerpt: Income Test 4 means that the applicable rate of benefit must be
            reduced by 35 cents for every $1 of the total income of the beneficiary
            and the beneficiary’s spouse or partner that is more than $160 a week
  versions:
  - effective_from: '2021-04-01'
    formula: 'if beneficiary_and_spouse_or_partner_total_weekly_income > income_test_4_weekly_income_threshold:
      (beneficiary_and_spouse_or_partner_total_weekly_income - income_test_4_weekly_income_threshold)
      * income_test_4_reduction_rate else: 0'
"""

CASES = """\
- name: Combined weekly income just below the threshold
  period:
    period_kind: custom
    name: week
    start: '2021-04-01'
    end: '2021-04-07'
  input:
    ? nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#input.beneficiary_and_spouse_or_partner_total_weekly_income
    : 159.99
  output:
    nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#income_test_4: 0
- name: Combined weekly income exactly at the threshold
  period:
    period_kind: custom
    name: week
    start: '2021-04-01'
    end: '2021-04-07'
  input:
    ? nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#input.beneficiary_and_spouse_or_partner_total_weekly_income
    : 160
  output:
    nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#income_test_4: 0
- name: Twenty cents above the threshold produces a proportional seven-cent reduction
  period:
    period_kind: custom
    name: week
    start: '2021-04-01'
    end: '2021-04-07'
  input:
    ? nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#input.beneficiary_and_spouse_or_partner_total_weekly_income
    : 160.2
  output:
    nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#income_test_4: 0.07
- name: One dollar above the threshold reduces the weekly benefit rate by thirty-five
    cents
  period:
    period_kind: custom
    name: week
    start: '2021-04-01'
    end: '2021-04-07'
  input:
    ? nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#input.beneficiary_and_spouse_or_partner_total_weekly_income
    : 161
  output:
    nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#income_test_4: 0.35
- name: One hundred dollars of excess weekly income produces a thirty-five dollar
    reduction
  period:
    period_kind: custom
    name: week
    start: '2026-06-08'
    end: '2026-06-14'
  input:
    ? nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#input.beneficiary_and_spouse_or_partner_total_weekly_income
    : 260
  output:
    nz:statutes/act/public/2018/0032/schedule/2/definition/income-test-4#income_test_4: 35
"""


def encoder_analysis(candidate, cases):
    module = yaml.safe_load(candidate)["module"]
    return sc.analyze_complete_source_unit(
        candidate,
        module["summary"],
        corpus_citation_path=module["source_verification"]["corpus_citation_path"],
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )


def test_encoder_output_passes():
    # The formula is right, and no part of it stands for the 1 of "for every $1".
    analysis = encoder_analysis(MODULE, yaml.safe_load(CASES))
    assert not analysis.issues


def test_encoder_output_with_an_inexact_rate_stays_refused():
    # As a float, this rate is 0.35 too.
    candidate = MODULE.replace('"0.35"', '"0.34999999999999999"')
    assert candidate != MODULE
    analysis = encoder_analysis(candidate, yaml.safe_load(CASES))
    assert sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id in {
        issue.check for issue in analysis.issues
    }


def test_encoder_clause_requires_a_floor():
    module = yaml.safe_load(MODULE)["module"]
    path = module["source_verification"]["corpus_citation_path"]
    assert not matches(module["summary"], "(total_income - 160) * 0.35", path=path)


# The provisions and modules below are made up. A clause with "for every $1",
# "reduced by" or "quarter of" has no reading without its labels.
NZ = "nz/statute/kites/definition/income-test-3"
RATE = "Income Test 3 means the levy is reduced by 70 cents for every $1 of income that is more than $160"
BARE = "(income - 160) * 0.70"
GOOD = "max(0, income - 160) * 0.70"
REFERENCE = " under clause 1 of Part 2 of Schedule 1."


def matches(
    text,
    formula,
    *,
    marks=None,
    path=NZ,
    cue="",
    selectors=(),
    choice=0,
    inputs=None,
    clean=True,
):
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "levy",
        text,
        len(cue),
        len(cue) + len(text),
        computation_chapeaux=((0, len(cue), cue),) if cue else (),
        publisher_spans=marks,
        rules_without_stray_numbers=frozenset({"levy"}) if clean else frozenset(),
    )
    trace = (sc._FormulaTraceStep("if", selectors, choice),) if selectors else ()
    execution = sc._FormulaExecution(trace, formula, None, False, inputs or {})
    return any(
        sc._formula_execution_matches_source_branch(
            execution,
            reading,
            source_operation_kinds=operations,
            interval=sc._formula_branch_interval(
                branch,
                extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            ),
            formula_environment={},
            source_text=cue + text,
            corpus_citation_path=path,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        )
        for reading, operations in sc._formula_clause_readings(
            branch,
            path=path,
            rule_name="levy",
            formula=formula,
            environment=inputs or {},
        )
    )


@pytest.mark.parametrize("suffix", [".", REFERENCE])
@pytest.mark.parametrize(
    "wrong",
    [
        "max(0, income - 160) * 70",
        "max(0, income - 160) * 0.35",
        "income * 0.70",
        "(income + 160) * 0.70",
        "(income - 160) + 0.70",
        "income * 0.70 - 160",
        "(160 - income) * 0.70",
        "(income - 160) * 70 + 1",
    ],
)
def test_wrong_reduction(suffix, wrong):
    assert not matches(RATE + suffix, wrong, selectors=("income > 160",))


@pytest.mark.parametrize("unit", ["2", "100", "1.50", "1,000"])
def test_missing_divisor(unit):
    assert not matches(RATE.replace("$1 of", f"${unit} of"), GOOD)


@pytest.mark.parametrize(
    "prefix",
    [
        "Income Test 3 applies",
        "Under section MK 2, the levy applies",
        "Under clause 1 of Part 2 of Schedule 1, the levy applies",
    ],
)
def test_amount_after_label(prefix):
    text = prefix + " with a fee of $160."
    assert matches(text, "income - 160")
    assert not matches(text, "income - 50")


@pytest.mark.parametrize("amount", [1, 3])
def test_same_number_as_amount(amount):
    assert not matches(RATE + f" and a fee of ${amount}.", GOOD)


def test_publisher_quarter_stays_refused():
    text = "2\nThe levy is equal to quarter of the income up to a maximum amount of $260.72."
    marks = marks_of(text)
    for formula in (
        "min(income * 0.25, 260.72)",  # the right one
        "min(income * 0.25, 260)",
        "min(income * 0.35, 260.72)",
        "income * 0.25",
        "income * 0.25 + 260.72",
        "max(income * 0.25, 260.72)",
    ):
        assert not matches(text, formula, marks=marks, path=KITES)


def test_publisher_proration():
    text = "4\nDespite subsection (3), under section MK 2 the levy is calculated using the formula—\n$260.72 × days ÷ 365."
    marks = marks_of(text, "subsection (3)", "section MK 2")
    assert matches(text, "260.72 * days / 365", marks=marks, path=KITES)
    assert not matches(text, "260.72 * days * 365", marks=marks, path=KITES)


def test_publisher_reduction():
    text = "3\n" + RATE + REFERENCE
    marks = marks_of(text, "clause 1 of Part 2 of Schedule 1")
    assert not matches(text, "max(0, income - 160) * 70", marks=marks, path=KITES)
    extra = text + " The charge is doubled."
    assert not matches(
        extra,
        GOOD,
        marks=marks_of(extra, "clause 1 of Part 2 of Schedule 1"),
        path=KITES,
    )


def test_only_the_name_is_exempt():
    assert matches("In this Act Income Test 3 means a levy of $160.", "income - 160")
    assert not matches(
        "The income test requires 3 payments above $160.", "income - 160"
    )
    assert not matches("Income Test 3 means a levy of $3 above $160.", "income - 160")
    assert not matches(
        "Income Test 3 means a levy of $160.", "income - 160", path="us/statute/kites"
    )


def test_another_dollar_cannot_supply_the_unit():
    assert not matches(RATE.replace("$160", "$1"), GOOD.replace("160", "1"))


def test_threshold_must_be_subtracted():
    assert not matches(RATE, "max(0, income - 150) * 0.70")


def test_publisher_cannot_excuse_an_extra_operation():
    text = "2\nThe levy is equal to quarter of the income reduced by the credit."
    assert not matches(text, "income * 0.25", marks=marks_of(text), path=KITES)


def test_shared_rate_with_a_cited_threshold_paragraph():
    cue = RATE.replace(" $160", ",—")
    child = "(a) $160" + REFERENCE
    assert not matches(child, "income * 0.70", cue=cue)
    assert not matches(child, "max(0, income - 160) * 0.35", cue=cue)
    assert not matches(child, "max(0, income - 160) * 70", cue=cue)


def test_selector_one_does_not_convert_cents():
    assert not matches(RATE, "max(0, income - 160) * 70", selectors=("band == 1",))


def test_citation_does_not_hide_unread_subtraction():
    assert not matches(
        "Under section MK 2, the levy is income reduced by $40.", "income + 40"
    )


def test_made_up_levy_modules_refuse_wrong_arithmetic():
    # Run through source segmentation and actual companion execution. Even
    # internally consistent expectations cannot rescue the wrong arithmetic.
    reduction = (
        "3\n"
        + RATE.replace("the levy is", "the kite levy is calculated as the amount")
        + REFERENCE
    )
    assert findings(
        reduction,
        "max(0, income - 160) * 70",
        [({"income": 260}, 7000)],
        "clause 1 of Part 2 of Schedule 1",
    ) == ({"formula"}, {"formula"})

    quarter = (
        "2\nThe kite levy is calculated as an amount equal to quarter of the income "
        "up to a maximum amount of $260.72."
    )
    assert findings(
        quarter,
        "max(income * 0.25, 260.72)",
        [({"income": 400}, 260.72), ({"income": 2000}, 500)],
    ) == ({"formula"}, {"formula"})


@pytest.mark.parametrize(
    "selectors,choice",
    [
        ((), 0),
        (("savings > 160",), 0),
        (("income > 150",), 0),
        (("income > 160",), 1),
        (("income < 160",), 0),
        (("income != 160",), 0),
    ],
)
def test_unguarded_product(selectors, choice):
    assert not matches(RATE, BARE, selectors=selectors, choice=choice)


CITED = "Under clause 1 of Part 2 of Schedule 1, the levy is found by "
SIGN = "Under section MK 2, the levy is full levy × weeks flown ÷ 52."


@pytest.mark.parametrize(
    "text,formula",
    [
        (SIGN, "full_levy * weeks_flown * 52"),
        (CITED + "dividing the full levy by 52.", "full_levy * 52"),
        (CITED + "dividing the full levy by 52.", "52 / full_levy"),
        (CITED + "reducing the full levy by 40.", "full_levy + 40"),
    ],
)
def test_unmarked_operation(text, formula):
    assert not matches(text, formula)


def test_stray_two():
    assert not matches(
        SIGN.replace("MK 2", "MK 3"), "full_levy * weeks_flown / 52 * 2", clean=False
    )


@pytest.mark.parametrize("formula", [BARE, GOOD])
@pytest.mark.parametrize(
    "text",
    [
        RATE + ", multiplied by the number of children.",
        RATE + " minus the family credit.",
        RATE.replace("that is", "if the savings are"),
    ],
)
def test_incomplete_reduction(text, formula):
    assert not matches(
        text, formula, selectors=("income > 160",) if formula == BARE else ()
    )


@pytest.mark.parametrize(
    "tail",
    [
        " multiplied by the share of the year",
        " minus the family credit",
        " less the family credit",
        " and the allowance",
        " above $1,000",
    ],
)
def test_incomplete_quarter(tail):
    text = "2\nThe levy is equal to quarter of the income" + tail + "."
    assert not matches(
        text,
        "income * 0.25",
        marks=marks_of(text),
        path=KITES,
        selectors=("income > 1000",) if "$" in tail else (),
    )


@pytest.mark.parametrize(
    "extra",
    [" and 70 cents for every $1 of income", " and income that is more than $160"],
)
def test_ambiguous_rate_or_threshold(extra):
    assert not matches(RATE + extra, GOOD)


def test_quarter_requires_variable_and_single_cap():
    text = "2\nThe levy is equal to quarter of the income up to a maximum amount of $260.72."
    marks = marks_of(text)
    assert not matches(
        text, "min(income * 0.25, 260.72, credit)", marks=marks, path=KITES
    )
    assert not matches(
        text,
        "min(income * 0.25, 260.72)",
        marks=marks,
        path=KITES,
        inputs={"income": 400},
    )


def test_programme_year_remains_an_operand():
    assert not matches(
        "The levy is $160 under the Flying Kites Programme 2024.", "income - 160"
    )


def test_closed_citation_without_a_subsection():
    formula = "full_levy * weeks_flown / 52"
    assert matches(SIGN, formula)
    marks = marks_of(SIGN, "section MK 2")
    assert matches(SIGN, formula, marks=marks, path=KITES)
    assert not matches(SIGN, formula, marks=marks, path=KITES, clean=False)


def test_open_citation_keeps_its_number():
    assert not matches("Under section KF 12 the levy is $160.", "income - 160")


def test_unmarked_citation_in_analysis():
    body = (
        "Under section MK 3, the kite levy is calculated using the formula—\n"
        "full levy × weeks flown ÷ 52."
    )
    inputs = {"full_levy": 104, "weeks_flown": 26}
    formula = "full_levy * weeks_flown / 52"
    assert analyse(body, formula, [(inputs, 52)], None, {}) == set()
    assert analyse(body, formula + " * 2", [(inputs, 104)], None, {}) == {"formula"}


@pytest.mark.parametrize(
    "opening",
    [
        "4\n",
        "4 ",
        "4\r\n",
        "4\N{NO-BREAK SPACE}",
        "4 | ",
        "4 “Kite levy”: ",
        "(4) ",
        "4B\n",
    ],
)
def test_a_subsection_number_is_stray_without_marks(opening):
    body = opening + (
        "Under section MK 3, the kite levy is calculated using the formula—\n"
        "full levy × weeks flown ÷ 52."
    )
    inputs = {"full_levy": 104, "weeks_flown": 26}
    wrong = "full_levy * weeks_flown / 52 * 4"
    assert analyse(body, wrong, [(inputs, 208)], None, {}) == {"formula"}


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize(
    "words",
    [
        "under section MK 2",
        "under sections MK 2 and MK 3",
        "under section MK 2 and section MK 3",
        "in accordance with sections MK 2 and MK 3",
        "under section MK 2,",
    ],
)
def test_a_reference_does_not_hide_an_unread_reduction(words, marked):
    body = (
        "The kite levy is calculated using the formula—\n"
        f"full levy × weeks flown ÷ 52, abated {words} by the relief."
    )
    citations = re.findall(r"(?:sections? )?MK \d", words)
    marks = marks_of(body, *citations) if marked else None
    inputs = {"full_levy": 104, "weeks_flown": 26}
    formula = "full_levy * weeks_flown / 52"
    assert analyse(body, formula, [(inputs, 52)], marks, {}) == {"formula"}


@pytest.mark.parametrize(
    ("body", "right", "wrong", "inputs", "values"),
    [
        (
            "Under section MK 2, 40 hours × the hourly rate is the kite levy.",
            "40 * hourly_rate",
            "hours_worked * hourly_rate",
            {"hourly_rate": 3, "hours_worked": 7},
            (120, 21),
        ),
        (
            "Under section MK 2 and MK 3, 40 hours × the hourly rate is the kite levy.",
            "40 * hourly_rate",
            "hours_worked * hourly_rate",
            {"hourly_rate": 3, "hours_worked": 7},
            (120, 21),
        ),
    ],
)
def test_an_amount_after_a_citation_is_still_demanded(
    body, right, wrong, inputs, values
):
    assert analyse(body, right, [(inputs, values[0])], None, {}) == set()
    assert analyse(body, wrong, [(inputs, values[1])], None, {}) == {"formula"}


def test_shortened_lead_in_keeps_its_numbers():
    cue = "Under section MK 2,"
    shortened = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "levy",
        "the levy is $160.",
        40,
        57,
        computation_chapeaux=((0, 40, cue),),
    )
    assert not sc._nz_textual_labels(shortened, KITES)


@pytest.mark.parametrize(
    "formula",
    [
        "max(1, income - 160) * 0.70",
        "max(0, income - 160, credit) * 0.70",
        "min(0, income - 160) * 0.70",
    ],
)
def test_invalid_floor(formula):
    assert not matches(RATE, formula)


@pytest.mark.parametrize(
    "text",
    [
        RATE + " and a fee of $160.",
        RATE + " and reducing the result by the credit.",
        RATE + " and a fee of ten dollars.",
        RATE.replace("income that", "income if the savings balance is the amount that"),
    ],
)
def test_no_other_amount_or_verb(text):
    assert not matches(text, GOOD)


def test_reduction_without_a_label():
    assert not matches(RATE.removeprefix("Income Test 3 means "), BARE)


@pytest.mark.parametrize(
    "other",
    [
        "total_income * 0.35",
        "160",
        "(total_income - 160) * 0.35",
        "total_income",
        "if total_income > 0: 160 else: 0",
    ],
)
def test_encoder_unreached_branch(other):
    # Mutate only the in-memory candidate. The sole witness takes the product.
    name = "beneficiary_and_spouse_or_partner_total_weekly_income"
    candidate = MODULE.replace(
        "else: 0", "else: " + other.replace("total_income", name)
    )
    analysis = encoder_analysis(candidate, yaml.safe_load(CASES)[-1:])
    assert sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id in {
        issue.check for issue in analysis.issues
    }


@pytest.mark.parametrize(
    "prefix,cents,tail",
    [
        ("the fee reduced by ", 70, ""),
        ("the base fee and ", 20, ""),
        ("", 70, " but less than the cut-out amount"),
        ("", 70, " up to the cut-out amount"),
    ],
)
def test_unread_reduction_words(prefix, cents, tail):
    text = (
        f"The levy is {prefix}{cents} cents for every $1 of income "
        f"that is more than $160{tail}."
    )
    assert not matches(text, f"max(0, income - 160) * 0.{cents}")


def test_quarter_of_excess():
    text = "2\nThe levy is equal to quarter of the income above the threshold."
    assert not matches(text, "income * 0.25", marks=marks_of(text), path=KITES)


def test_dependency_cannot_supply_guard():
    text = "3\n" + RATE.replace(
        "the levy is", "the kite levy is calculated as the amount"
    )
    cases = [({"income": 260}, {"kite_levy": 70, "excess": 100, "category": 1})]
    helpers = {"category": "if income > 160: 1 else: 1", "excess": "income - 160"}
    assert "formula" in analyse(
        text, "if category == 1: excess * 0.70 else: 0", cases, marks_of(text), helpers
    )


def test_even_a_floored_product_needs_a_zero_alternative():
    text = "3\n" + RATE.replace(
        "the levy is", "the kite levy is calculated as the amount"
    )
    cases = [({"income": 260}, 70)]
    formula = f"if income > 160: {GOOD} else: 160"
    assert analyse(text, formula, cases, marks_of(text), {}) == {"formula"}
