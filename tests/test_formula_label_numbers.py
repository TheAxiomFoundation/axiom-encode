"""The supplied encoder output, followed by made-up provisions."""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_nz_label_operands import NZ as KITES
from tests.test_nz_label_operands import findings, marks_of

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


def test_encoder_output():
    module = yaml.safe_load(MODULE)["module"]
    analysis = sc.analyze_complete_source_unit(
        MODULE,
        module["summary"],
        corpus_citation_path=module["source_verification"]["corpus_citation_path"],
        test_cases=yaml.safe_load(CASES),
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    assert not analysis.issues, analysis.issues


def test_encoder_pipeline(tmp_path, real_engine):
    from tests.test_evals import (
        _canonical_rulespec_content_root,
        _write_test_corpus_release,
    )

    module = yaml.safe_load(MODULE)["module"]
    path = module["source_verification"]["corpus_citation_path"]
    release = _write_test_corpus_release(
        tmp_path, [{"citation_path": path, "body": module["summary"]}]
    )
    root = _canonical_rulespec_content_root(tmp_path, "nz")
    rules = root / (path.replace("nz/statute/", "statutes/") + ".yaml")
    rules.parent.mkdir(parents=True)
    rules.write_text(MODULE)
    rules.with_suffix(".test.yaml").write_text(CASES)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=real_engine.root,
        local_corpus_release=release,
        source_citation_path=path,
        require_complete_source_unit=True,
        enable_oracles=False,
    )
    result = pipeline.validate(rules, skip_reviewers=True)
    assert result.all_passed, result.results


# Everything below is made up.
NZ = "nz/statute/kites/definition/income-test-3"
RATE = "Income Test 3 means the levy is reduced by 70 cents for every $1 of income that is more than $160"
GOOD = "(income - 160) * 0.70"
REFERENCE = " under clause 1 of Part 2 of Schedule 1."


def matches(text, formula, *, marks=None, path=NZ, cue="", selectors=()):
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "levy",
        text,
        len(cue),
        len(cue) + len(text),
        computation_chapeaux=((0, len(cue), cue),) if cue else (),
        publisher_spans=marks,
        rules_without_stray_numbers=frozenset({"levy"}),
    )
    trace = (sc._FormulaTraceStep("if", selectors, 0),) if selectors else ()
    execution = sc._FormulaExecution(trace, formula, None, False, {})
    return any(
        sc._formula_execution_matches_source_branch(
            execution,
            reading,
            source_operation_kinds=operations,
            interval=None,
            formula_environment={},
            source_text=cue + text,
            corpus_citation_path=path,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        )
        for reading, operations in sc._formula_clause_readings(
            branch,
            allow_verified_operations=True,
            rule_name="levy",
            formula=formula,
            environment={},
        )
    )


@pytest.mark.parametrize("suffix", [".", REFERENCE])
def test_rate_times_excess(suffix):
    assert matches(RATE + suffix, GOOD)


@pytest.mark.parametrize("suffix", [".", REFERENCE])
@pytest.mark.parametrize(
    "wrong",
    [
        "(income - 160) * 70",
        "(income - 160) * 0.35",
        "income * 0.70",
        "(income + 160) * 0.70",
        "(income - 160) + 0.70",
        "income * 0.70 - 160",
        "(160 - income) * 0.70",
        "(income - 160) * 70 + 1",
    ],
)
def test_wrong_reduction(suffix, wrong):
    assert not matches(RATE + suffix, wrong)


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
    text = prefix + " above $160."
    assert matches(text, "income - 160")
    assert not matches(text, "income - 50")


@pytest.mark.parametrize("amount", [1, 3])
def test_same_number_as_amount(amount):
    assert not matches(RATE + f" plus ${amount}.", GOOD)


def test_publisher_quarter_and_cap():
    text = "2\nThe levy is equal to quarter of the income up to a maximum amount of $260.72."
    marks = marks_of(text)
    good = "min(income * 0.25, 260.72)"
    assert not matches(text, good, path=KITES)
    assert matches(text, good, marks=marks, path=KITES)
    for wrong in (
        "min(income * 0.35, 260.72)",
        "income * 0.25",
        "income * 0.25 + 260.72",
        "max(income * 0.25, 260.72)",
    ):
        assert not matches(text, wrong, marks=marks, path=KITES)


def test_publisher_proration():
    text = "4\nDespite subsection (3), under section MK 2 the levy is calculated using the formula—\n$260.72 × days ÷ 365."
    marks = marks_of(text, "subsection (3)", "section MK 2")
    assert matches(text, "260.72 * days / 365", marks=marks, path=KITES)
    assert not matches(text, "260.72 * days * 365", marks=marks, path=KITES)


def test_publisher_reduction():
    text = "3\n" + RATE + REFERENCE
    marks = marks_of(text, "clause 1 of Part 2 of Schedule 1")
    assert matches(text, GOOD, marks=marks, path=KITES)
    assert not matches(text, "(income - 160) * 70", marks=marks, path=KITES)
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
    assert not matches(RATE.replace("$160", "$1"), "(income - 1) * 0.70")


def test_threshold_must_be_subtracted():
    assert not matches(RATE, "(income - 150) * 0.70", selectors=("income > 160",))


def test_publisher_cannot_excuse_an_extra_operation():
    text = "2\nThe levy is equal to quarter of the income reduced by the credit."
    assert not matches(text, "income * 0.25", marks=marks_of(text), path=KITES)


def test_shared_rate_with_a_cited_threshold_paragraph():
    cue = RATE.replace(" $160", ",—")
    child = "(a) $160" + REFERENCE
    assert matches(child, GOOD, cue=cue)
    assert not matches(child, "income * 0.70", cue=cue)
    assert not matches(child, "(income - 160) * 0.35", cue=cue)
    assert not matches(child, "(income - 160) * 70", cue=cue)


def test_selector_one_does_not_convert_cents():
    assert not matches(RATE, "(income - 160) * 70", selectors=("band == 1",))


def test_citation_does_not_hide_unread_subtraction():
    assert not matches(
        "Under section MK 2, the levy is income reduced by $40.", "income + 40"
    )


def test_made_up_levy_modules_need_the_mark_and_the_arithmetic():
    # Run through source segmentation and actual companion execution. Even
    # internally consistent expectations cannot rescue the wrong arithmetic.
    reduction = (
        "3\n"
        + RATE.replace("the levy is", "the kite levy is calculated as the amount")
        + REFERENCE
    )
    citation = "clause 1 of Part 2 of Schedule 1"
    assert findings(reduction, GOOD, [({"income": 260}, 70)], citation) == (
        {"formula"},
        set(),
    )
    assert findings(
        reduction, "(income - 160) * 70", [({"income": 260}, 7000)], citation
    ) == ({"formula"}, {"formula"})

    quarter = (
        "2\nThe kite levy is calculated as an amount equal to quarter of the income "
        "up to a maximum amount of $260.72."
    )
    assert findings(
        quarter,
        "min(income * 0.25, 260.72)",
        [({"income": 400}, 100), ({"income": 2000}, 260.72)],
    ) == ({"formula"}, set())
    assert findings(
        quarter,
        "max(income * 0.25, 260.72)",
        [({"income": 400}, 260.72), ({"income": 2000}, 500)],
    ) == ({"formula"}, {"formula"})
