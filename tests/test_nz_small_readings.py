"""New Zealand legislation excerpts and test-only rules and readings."""

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans
from tests import test_formula_label_numbers as labels
from tests import test_nz_label_operands as operands
from tests import test_printed_formula_names as printed
from tests import test_reviewed_readings as reviewed
from tests.test_nz_label_operands import analyse
from tests.test_reviewed_numbers import entry, install

ITA = "nz/statute/act/public/2007/0097/section/"
SSA = "nz/statute/act/public/2018/0032/section/"
EXTRACT = vp.extract_typed_numeric_inventory_occurrences_from_text
FIXTURES = Path(__file__).parent / "fixtures/nz_small_readings"
OTHER = "uk/statute/example/1"


def section(number):
    path = FIXTURES / f"ssa-section-{number}.json"
    return json.loads(path.read_text(encoding="utf8"))


def stored_text(name):
    # nz-law-check-1223/law, without the heading, date line or history notes.
    # These body exports omit metadata. Tests supply the relevant marks.
    return (FIXTURES / f"{name}.txt").read_text(encoding="utf8").strip()


def marked(text, path, reference, kind="citation"):
    start = text.index(reference)
    return parse_publisher_spans(
        [[start, start + len(reference), kind]], body=text, citation_path=path
    )


def demands(text, path, marks, *, value=None):
    options = dict(
        corpus_citation_path=path,
        publisher_spans=marks,
        extract_numeric_occurrences=EXTRACT,
    )
    records = []
    occurrences = sc.complete_source_numeric_recall_occurrences(
        text, discharge_records=records, **options
    )
    analysis = sc.analyze_complete_source_unit(
        json.dumps(dict(format="rulespec/v1", rules=[])),
        text,
        test_cases=[],
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        **options,
    )
    if value is not None:
        occurrences = tuple(n for n in occurrences if n.value == value)
    assert sorted(n.value for n in occurrences) == sorted(
        v
        for v in analysis.source_numeric_occurrence_values
        if value is None or v == value
    )
    assert records == list(analysis.numeric_recall_discharges)
    return occurrences, records


CLAUSE = (
    "weekly compensation or aggregated payments, as applicable, paid under "
    "schedule 2, part 4, clause 54 or 55 of that Act."
)
MA7 = ITA + "ma-7"


@pytest.mark.parametrize("path,publisher", [(MA7, True), (MA7, False), (OTHER, True)])
def test_reviewed_label_leaves_both_inventories(monkeypatch, path, publisher):
    # The old text-only reader already applies the entry, including abroad.
    marks = marked(CLAUSE, path, "clause 54 or 55") if publisher else None
    install(monkeypatch)
    before, _ = demands(CLAUSE, path, marks)
    assert 4 in [n.value for n in before]
    if path == OTHER:
        assert before == demands(CLAUSE, path, None)[0]
    install(monkeypatch, entry(CLAUSE, "4", kind="label") | {"citation_path": path})
    after, records = demands(CLAUSE, path, marks)
    assert after == tuple(n for n in before if n.value != 4)
    assert records == [rr.number_discharges(path, CLAUSE)[0].record(CLAUSE)]


def test_rd_20b_review_of_part_four_keeps_four_income_years(monkeypatch):
    text, path = stored_text("ita-section-rd-20b"), ITA + "rd-20b"
    marks = marked(text, path, "clause 67")
    label = text.index("4, clause 67")
    years = text.index("4 income years")
    install(monkeypatch)
    before, _ = demands(text, path, marks, value=4)
    assert {label, years} <= {n.start for n in before}
    reading = entry(text, "4", kind="label") | {"citation_path": path}
    assert reading["numbers"][0]["at"] == label
    install(monkeypatch, reading)
    after, records = demands(text, path, marks, value=4)
    assert after == tuple(n for n in before if n.start != label)
    assert records == [rr.number_discharges(path, text)[0].record(text)]


def test_reviewed_label_needs_the_same_body(monkeypatch):
    install(
        monkeypatch,
        entry(CLAUSE + " More.", "4", kind="label") | {"citation_path": MA7},
    )
    kept, records = demands(CLAUSE, MA7, marked(CLAUSE, MA7, "clause 54 or 55"))
    assert 4 in [n.value for n in kept]
    assert not records


def test_reviewed_digit_leaves_a_longer_occurrence(monkeypatch):
    text = "Part 4 ans"
    install(monkeypatch, entry(text, "4", kind="label") | {"citation_path": MA7})
    kept, records = demands(text, MA7, marked(text, MA7, "Part", "heading"))
    assert [(n.raw, n.value) for n in kept] == [("4 ans", 48)]
    assert rr.number_discharges(MA7, text)[0].span == (5, 6)
    assert not records


@pytest.mark.parametrize(
    "words,months",
    [
        ("20 an", 240),
        ("380 an", 4560),
        ("1 an", 12),
        ("deux ans", 24),
        ("2 ans", 24),
        ("3 jaar", 36),
        ("4 jaren", 48),
    ],
)
def test_year_duration_in_months(words, months):
    assert vp._extract_year_duration_month_values(words) == {months}
    assert (words, months) in [(n.raw, n.value) for n in EXTRACT(words)]


def test_order_under_marked_section_has_no_year_duration():
    row = section(16)
    text, path = row["body"], row["citation_path"]
    marks = parse_publisher_spans(
        row["metadata"]["publisher_spans"], body=text, citation_path=path
    )
    assert (993, 1004) in marks.references
    assert any(n.raw == "380 an" for n in EXTRACT(text))
    assert not demands(text, path, marks, value=380 * 12)[0]


@pytest.mark.parametrize(
    "path,publisher,expected",
    [
        (SSA + "16", True, []),
        (SSA + "16", False, ["20 an"]),
        (OTHER, True, ["20 an"]),
    ],
)
def test_reference_with_an_needs_a_marked_nz_row(path, publisher, expected):
    # A bare number keeps the older textual section reader out of this test.
    text = "Under notice 20 an order applies."
    marks = marked(text, path, "20") if publisher else None
    assert [n.raw for n in demands(text, path, marks, value=240)[0]] == expected


@pytest.mark.parametrize("gap", [" ", "  ", "\n", " \r\n  ", " \n "])
@pytest.mark.parametrize("word", ["an", "An"])
def test_only_marked_reference_is_excused(gap, word):
    text = f"Under section 20{gap}{word} order applies. Pay 20 an hour."
    path = SSA + "16"
    kept, _ = demands(text, path, marked(text, path, "section 20"), value=240)
    assert [n.start for n in kept] == [text.rindex("20")]


@pytest.mark.parametrize(
    "spans",
    [
        [],
        [[0, 4, "intref"]],
        [[5, 7, "heading"]],
        [[5, 7, "label"]],
        [[5, 6, "citation"], [6, 7, "intref"]],
        [[5, 8, "extref"]],
    ],
)
def test_number_and_article_need_one_reference_ending_at_the_number(spans):
    text = "Kite 20 an hour."
    path = SSA + "16"
    marks = parse_publisher_spans(spans, body=text, citation_path=path)
    assert demands(text, path, marks, value=240)[0]


@pytest.mark.parametrize("tail", [" AN", " aN", " \n \nAn", " ans", " an hour"])
def test_reference_requires_the_exact_article_at_the_end(tail):
    text = "20" + tail
    marks = marked(text, SSA + "16", "20", "extref")
    assert not marks.is_reference_read_with_an(text, 0, len(text))


@pytest.mark.parametrize("other_mark", [True, False])
def test_pay_per_hour_keeps_the_number_read_with_an(other_mark):
    text = "Pay 20 an hour."
    path = SSA + "16"
    marks = marked(text, path, "Pay", "heading") if other_mark else None
    assert demands(text, path, marks, value=240)[0]


@pytest.mark.parametrize(
    "path,publisher,expected",
    [
        (ITA + "mb-7", True, None),
        (ITA + "mb-7", False, "unit"),
        (OTHER, True, "unit"),
        (SSA + "16", True, "unit"),
    ],
)
def test_family_scheme_names_a_scheme_for_a_person(
    monkeypatch, path, publisher, expected
):
    rule = {"entity": "Person"}
    entitlement = "The entitlement under the family scheme determines eligibility."
    family = "A family with children is eligible under the family scheme."
    body = f"1\n{entitlement}\n2\n{family}"
    marks = marked(body, path, "1", "label") if publisher else None
    monkeypatch.setattr(
        vp, "corpus_publisher_spans", lambda cite, _: marks if cite == path else None
    )
    assert vp._classify_cited_source_scope(entitlement, path, rule) == expected
    assert vp._classify_cited_source_scope(family, path, rule) == "unit"
    # The older reading of the longer name needs no marks.
    income = "First formula: family scheme income"
    assert vp._classify_cited_source_scope(income, path, rule) == (
        None if path.startswith("nz/") else "unit"
    )


AREA_BODY = stored_text("ssa-schedule-3-clause-8")
AREA = AREA_BODY[AREA_BODY.index("b\nin any other case") : AREA_BODY.index("\nwhere—")]
RIGHT = "a * (1 - ((b + c + d) / e))"
WRONG = "a * (1 - (b + c + d)) / e"
AREA_PATH = "nz/statute/act/public/2018/0032/schedule/3/part/2/clause/8"


@pytest.mark.parametrize(
    "clause,first,second,wrong",
    [
        pytest.param(
            "3\nThe repayment obligation is calculated from the formula—\n"
            "(x ÷ 365) × y.",
            "full_year_amount * days / 365",
            "days * (full_year_amount / 365)",
            "full_year_amount * 365 / days",
            id="student-loan-scheme-110-3",
        ),
        pytest.param(
            "2\nThe deduction is calculated from the formula—\n(days ÷ 365) × 62.",
            "62 * days / 365",
            "days * (62 / 365)",
            "days * 365 / 62",
            id="income-tax-dg-22-2",
        ),
        pytest.param(
            "1\nThe share of the excess is calculated from the formula—\n(a ÷ b) × c.",
            "excess * own_earnings / all_earnings",
            "(excess / all_earnings) * own_earnings",
            "own_earnings * all_earnings * excess",
            id="accident-compensation-172",
        ),
        pytest.param(
            "1\nThe interest is calculated from the formula—\nt × r ÷ 365.",
            "tax * (rate / 365)",
            "rate * tax / 365",
            "tax * rate * 365",
            id="tax-administration-120e",
        ),
    ],
)
def test_made_up_clauses_compare_printed_division_by_value(
    clause, first, second, wrong
):
    assert sc._whole_printed_formula(clause) is None
    assert sc._nz_printed_division(clause) is not None
    marks = operands.marks_of(clause)
    for formula in (first, second):
        assert labels.matches(clause, formula, path=operands.NZ, marks=marks)
    assert not labels.matches(clause, wrong, path=operands.NZ, marks=marks)


def test_division_shape_needs_a_marked_nz_row():
    add = sc._formula_arithmetic_topology("b + c + d", environment={})
    assert sc._explicit_source_arithmetic_topology(AREA) == add
    division = sc._nz_printed_division(AREA)
    assert sc._formula_arithmetic_topology(
        division.expression, environment={}
    ) == sc._formula_arithmetic_topology(RIGHT, environment={})

    marks = marked(AREA, AREA_PATH, "b", "label")
    assert labels.matches(AREA, RIGHT, path=AREA_PATH, marks=marks)
    assert not labels.matches(AREA, RIGHT, path=AREA_PATH)
    assert not labels.matches(
        AREA, RIGHT, path=OTHER, marks=replace(marks, citation_path=OTHER)
    )
    stale = replace(marks, body=AREA + " More.")
    assert not labels.matches(AREA, RIGHT, path=AREA_PATH, marks=stale)


@pytest.mark.parametrize(
    "formula, value, refused", [(RIGHT, 40, False), (WRONG, -50, True)]
)
def test_area_formula_requires_the_printed_grouping(formula, value, refused):
    inputs = dict(a=100, b=1, c=2, d=3, e=10)
    findings = analyse(AREA, formula, [(inputs, value)], operands.marks_of(AREA), {})
    assert ("formula" in findings) is refused


@pytest.mark.parametrize(
    "extract", [EXTRACT, vp.extract_typed_numeric_occurrences_from_text]
)
@pytest.mark.parametrize("formula,expected", [(RIGHT, True), (WRONG, False)])
def test_schedule_3_clause_8_grouping_before_where(extract, formula, expected):
    start, end, clause = next(
        cut
        for cut in sc._source_clause_spans(
            AREA_BODY, branches=(), corpus_citation_path=AREA_PATH
        )
        if "÷" in cut[2]
    )
    assert "\nwhere—\na\nis the person’s accommodation costs" in clause
    assert clause.endswith("during the period, zero;")
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "area",
        clause,
        start,
        end,
        publisher_spans=marked(AREA_BODY, AREA_PATH, "1", "label"),
    )
    matches = sc._formula_execution_matches_source_branch(
        sc._FormulaExecution((), formula, None, False, {}),
        branch,
        interval=None,
        formula_environment={},
        source_text=AREA_BODY,
        corpus_citation_path=AREA_PATH,
        extract_numeric_occurrences=extract,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    assert matches is expected


def test_letter_definition_keeps_its_limit_and_other_amounts():
    definition = "\nwhere—\nb\nis,—\ni\nif the area exceeds 20, zero;"
    text = AREA + definition
    marks = marked(text, AREA_PATH, "b", "label")
    assert not labels.matches(text, RIGHT, path=AREA_PATH, marks=marks)
    start = text.index("zero")
    assert sc._nz_printed_division(text).conditional_zero == (start, start + 4)
    changed = text.replace(", zero;", ", 50;")
    assert sc._nz_printed_division(changed).conditional_zero is None


@pytest.mark.parametrize(
    "tail",
    [
        "where—",
        "where a person lives.",
        "where—\nz\nis the cost.",
        "where—\na\nis the cost\nz\nis the area.",
        "where a is the cost; z is the area.",
        "where a is the cost\nThe limit is $50.",
    ],
)
def test_where_needs_definitions_of_the_formulas_own_letters(tail):
    text = AREA + "\n" + tail
    assert sc._nz_printed_division(text) is None


PRORATION = (
    "4\nDespite subsection (3), under section MK 2 the levy is calculated using the formula—\n"
    "$260.72 × days ÷ 365."
)
AMOUNTS = [f"amount {chr(65 + i)}" for i in range(20)]
UNIT_FACTOR = "The levy is A × 1 ÷ days."


@pytest.mark.parametrize(
    "text,rule",
    [
        (printed.PRINTED, printed.RIGHT),
        (printed.PLAIN, printed.RIGHT),
        (printed.PLAIN + printed.VALUES, printed.RIGHT),
        (printed.PLAIN.replace("amount A + ", "amount A +\n"), printed.RIGHT),
        (
            "The levy is weeks × rate ÷ weeks in the year.",
            "weeks * rate / weeks_in_the_year",
        ),
        ("The levy is A × a ÷ 52.", "A * a / 52"),
        ("Levy amount A × 3 ÷ 52 + amount A.", "amount_a * 3 / 52 + amount_a"),
        ("The levy is A × (B ÷ C).", "a * (b / c)"),
        ("The levy is A × (B ÷ C).", "a * b / c"),
        ("The levy is A × (B − C) ÷ 52.", "a * (b - c) / 52"),
        (
            "The levy is A × (B − C) ÷ 52.\nwhere—\nA is the tax rate;\n"
            "B is the total income;\nC is the exemption.",
            "a * (b - c) / 52",
        ),
        (
            "The levy is amount A × weekly periods ÷ 52.",
            "amount_a * weekly_periods / 52",
        ),
        (printed.LEVY, printed.SHARE),
        (printed.LEVY, "full_levy[band] * weeks_flown / 52"),
        ("The weekly pay is annual salary ÷ 52.", "annual_salary / 52"),
        ("The pay is annual salary ÷ 52.", "pay_scale[grade] / 52"),
        ("The levy is rate × 2 × 2 ÷ days.", "rate * 2 * 2 / days"),
        (
            f"The levy is ({' + '.join(AMOUNTS)} × (days − 3)) ÷ 52.",
            f"({' + '.join(n.replace(' ', '_').lower() for n in AMOUNTS)} * (days - 3)) / 52",
        ),
        ("The levy is rate × days + days ÷ 52.", "rate * days + days / 52"),
        ("The levy is A × (B − C) ÷ (D × E).", "a / d * (b - c) / e"),
        (f"The levy is {' × '.join(printed.FACTORS)} ÷ 52.", "v * w * x * y * z / 52"),
        (
            "The levy is amount A × weekly periods × tax rate ÷ 52.",
            "amount_a * weekly_periods * tax_rate / 52",
        ),
        ("The levy is A ÷ (B × C + B × D).", "a / (b * (c + d))"),
        ("The levy is A × B ÷ C.", "a * b / c"),
        ("The levy is A × B ÷ (C − D).", "-a * b / (d - c)"),
        ("The levy is (prior salary) ÷ salary.", "salary[prior] / salary[current]"),
        (
            "The levy is (prior salary − salary) ÷ 52.",
            "(salary[prior] - salary[current]) / 52",
        ),
        ("The levy is A × B ÷ 52.", "a * b / 52"),
        (
            "The levy is number of children × 1,200 ÷ number of weeks.",
            "children * 1200 / weeks",
        ),
        (
            "The levy is A × 1,200 ÷ (number of children + 1).",
            "a * 1200 / (children + 1)",
        ),
        ("The levy is annual salary ÷ weeks ÷ 52.", "annual_salary / (weeks * 52)"),
        ("The levy is annual salary ÷ weeks ÷ 52.", "annual_salary / weeks / year"),
        ("The levy is weekly rate ÷ weekly rates.", "weekly_rate / weekly_rates"),
        ("The levy is children ÷ number of children.", "children / number_of_children"),
        (UNIT_FACTOR, "a * 1 / days"),
        (operands.LEVY, printed.SHARE),
        (operands.UNSHAPED_LEVY, printed.SHARE),
        (
            "(residual income tax × instalment number ÷ total instalments) − tax",
            "residual_income_tax * instalment_number / total_instalments - tax",
        ),
        (
            "1\nThe kite levy is full levy ÷ share, rounded up to the complete dollar.\n",
            "ceil(full_levy / share)",
        ),
        (labels.SIGN, printed.SHARE),
        (
            "Under section MK 3, the kite levy is calculated using the formula—\nfull levy × weeks flown ÷ 52.",
            printed.SHARE,
        ),
        (PRORATION, "260.72 * days / 365"),
        (
            "The kite levy of a person who flies is full levy × tax rate × weeks ÷ 52.",
            "full_levy * tax_rate * weeks / 52",
        ),
        (AREA, RIGHT),
    ],
)
def test_nz_division_compares_the_complete_formula(monkeypatch, text, rule):
    path = AREA_PATH if text == AREA else operands.NZ
    constants = printed.CONSTANTS if text.endswith(printed.VALUES) else {}
    if rule.endswith("/ year"):
        constants = {"year": 52}
    if text == AREA:
        marks = marked(text, path, "b", "label")
    elif text in (operands.LEVY, operands.UNSHAPED_LEVY):
        marks = operands.marks_of(text, operands.CITED)
    elif text == PRORATION:
        marks = operands.marks_of(text, "subsection (3)", "section MK 2")
    elif text.startswith("1\n"):
        marks = operands.marks_of(text)
    else:
        marks = marked(text, path, text.split()[0], "heading")

    def matches():
        return labels.matches(text, rule, path=path, marks=marks, inputs=constants)

    with monkeypatch.context() as patch:
        patch.setattr(sc, "_nz_printed_division", lambda text: None)
        without_sign = matches()
    if text == UNIT_FACTOR:
        assert (without_sign, matches()) == (False, False)
        for nz in (False, True):
            assert sc._formula_has_printed_arithmetic_shape(
                rule, {}, printed_text=text, raw_text=text, source_text=text, nz=nz
            )
    else:
        assert (without_sign, matches()) == (text != AREA, True)


@pytest.mark.parametrize(
    "text",
    [
        "full levy × tax rate × weeks ÷ 52",
        "weeks × rate ÷ weeks in the year",
        "amount A × 3 ÷ 52 + amount A",
        "amount A × weekly periods × tax rate ÷ 52",
        "annual salary ÷ weeks ÷ 52",
    ],
)
def test_partial_expression_does_not_supply_a_division_shape(text):
    assert sc._nz_printed_division(text) is None


# The probes record the first 170 characters of the text and 160 of the
# rule. These test completions retain the openings, including both readings
# of the subsection label. The test environments supply the named constants.
LC_CREDIT = (
    "Amount of credit 2 For the credit period, the person has a tax credit equal "
    "to the positive amount calculated using the formula— "
    "(person's credit − full year abatement) × credit period months ÷ 12."
)
MB_ADJUSTMENT = (
    "Calculation of adjustment 1 If a person’s income is calculated for a period "
    "that is less or more than a year, their family scheme income must be adjusted "
    "by an amount calculated using the formula— "
    "person's family scheme income × 365 ÷ days."
)
MD_CREDIT = "Formula 2 The formula is— prescribed amount × days ÷ 365."
MD_ABATEMENT = "Formula 2 The formula is— full-year abatement × days ÷ 365."
ME_CREDIT = (
    "Formula 2 The formula is— (prescribed amount − net family scheme income) "
    "× weekly periods ÷ 52."
)
MG_CREDIT = (
    "Best Start tax credit for dependent child 1 For the purposes of section "
    "MG 1(3)\ufeff(a) , the person’s Best Start tax credit for the entitlement "
    "period for the dependent child is calculated using the formula— "
    "prescribed amount × days ÷ 365."
)
MG_ABATEMENT = (
    "When this section applies 1 For the purposes of section MG 1(3)\ufeff(b) "
    "the person’s Best Start credit abatement for the entitlement period is "
    "calculated using the formula— full-year abatement × days ÷ 365."
)
MB_DEFINITIONS = (
    "Definition of items in formula 2 In the formula,— a person’s family scheme "
    "income is the person’s income calculated under subparts MB to MG and MZ : "
    "b days is the total number of days in the period."
)
MD_ENTITLEMENT = (
    "Entitlement 1 A person who qualifies under section MC 2 (Who qualifies for "
    "entitlements under family scheme?) is entitled to an amount of family tax "
    "credit calculated using the formula in subsection (2)."
)
ME_DEFINITIONS = (
    "Definition of items in formula 3 In the formula,— prescribed amount is "
    "$36,604 : net family scheme income is the net family scheme income, "
    "calculated using the formula in subsection (4)."
)


def formula_readings(text):
    return text, text.replace(" 2 The formula", " The formula")


MD_REFERENCES = (
    MD_ENTITLEMENT,
    MD_ENTITLEMENT.replace(" 1 A", " A").replace("section MC 2", "#"),
)
ME_ITEMS = (
    ME_DEFINITIONS,
    ME_DEFINITIONS.replace(" 3 In", " In").replace("subsection (4)", "#"),
)
PERSON_INCOME = "person_net_family_scheme_income_under_section_me_3"
PARTNER_INCOME = "partner_net_family_scheme_income_under_section_me_3"


def minimum_family_credit(income):
    return (
        f"max(0, (minimum_family_prescribed_amount - {income}) "
        "* full_time_earner_weeks_under_section_ma_7 / minimum_family_weekly_divisor)"
    )


# Texts in probe order, rule, constants.
DIVISION_READINGS = {
    "lc-13": (
        (LC_CREDIT, LC_CREDIT.replace(" 2 For", " For")),
        "(section_lc_13_persons_credit - section_lc_13_full_year_abatement) "
        "* section_lc_13_credit_period_months / section_lc_13_months_divisor",
        {"section_lc_13_months_divisor": 12},
    ),
    "mb-2": (
        (
            MB_ADJUSTMENT,
            MB_DEFINITIONS,
            MB_DEFINITIONS.replace(" 2 In", " In")
            .replace(" a person", " person")
            .replace(" b days", " days"),
        ),
        "family_scheme_income * annual_multiplier / days",
        {"annual_multiplier": 365},
    ),
    "md-3-expanded": (
        MD_REFERENCES + formula_readings(MD_CREDIT),
        "(section_md_3_prescribed_amount - (section_md_3_eldest_child_amount "
        "* eldest_child_exclusive_care_share + section_md_3_other_child_amount "
        "* other_children_exclusive_care_share)) "
        "* entitlement_period_days_under_section_mc_11 / section_md_3_days_divisor",
        {"section_md_3_days_divisor": 365},
    ),
    "md-3": (
        MD_REFERENCES + formula_readings(MD_CREDIT),
        "section_md_3_prescribed_amount * entitlement_period_days_under_section_mc_11 "
        "/ section_md_3_days_divisor",
        {"section_md_3_days_divisor": 365},
    ),
    "md-13": (
        formula_readings(MD_ABATEMENT),
        "section_md_13_full_year_abatement * section_md_13_abatement_days "
        "/ section_md_13_annual_day_divisor",
        {"section_md_13_annual_day_divisor": 365},
    ),
    "me-1": (
        ME_ITEMS + formula_readings(ME_CREDIT),
        "(minimum_family_prescribed_amount - minimum_family_net_scheme_income) "
        "* section_me_1_weekly_periods / minimum_family_weekly_divisor",
        {"minimum_family_weekly_divisor": 52},
    ),
    "me-1-couple": (
        ME_ITEMS + formula_readings(ME_CREDIT),
        minimum_family_credit(f"({PERSON_INCOME} + {PARTNER_INCOME})"),
        {"minimum_family_weekly_divisor": 52},
    ),
    "me-1-person": (
        ME_ITEMS + formula_readings(ME_CREDIT),
        minimum_family_credit(PERSON_INCOME),
        {"minimum_family_weekly_divisor": 52},
    ),
    "mg-2": (
        (MG_CREDIT,),
        "section_mg_2_prescribed_amount * entitlement_period_days_under_section_mc_11 "
        "/ section_mg_2_days_divisor * (1 - other_person_exclusive_care_proportion)",
        {"section_mg_2_days_divisor": 365},
    ),
    "mg-3": (
        (
            MG_ABATEMENT,
            MG_ABATEMENT.replace(" 1 For", " For").replace(
                "section MG 1(3)\ufeff(b) ", ""
            ),
        ),
        "section_mg_3_full_year_abatement * section_mg_3_days / section_mg_3_year_divisor",
        {"section_mg_3_year_divisor": 365},
    ),
}


def division_matches(text, rule, constants=None):
    return sc._formula_has_printed_arithmetic_shape(
        rule,
        constants or {},
        printed_text=text,
        raw_text=text,
        source_text=text,
        nz=True,
    )


@pytest.mark.parametrize(
    "text,rule,constants",
    [
        pytest.param(text, rule, constants, id=f"{reading}-{line}")
        for reading, (texts, rule, constants) in DIVISION_READINGS.items()
        for line, text in enumerate(texts, 1)
    ],
)
def test_division_after_sentence(text, rule, constants):
    turned = re.sub(r"([\w.]+)\s*/\s*([\w.]+)", r"\2 / \1", rule, count=1)
    assert turned != rule
    assert division_matches(text, rule, constants)
    if "÷" in text:
        assert not division_matches(text, turned, constants)


def test_division_keeps_named_divisor_below_and_multiplier_above():
    assert division_matches(MB_ADJUSTMENT, "income * 365 / period_days")
    assert not division_matches(MB_ADJUSTMENT, "income * 365 * days / period_days")
    assert not division_matches(MB_ADJUSTMENT, "income * period_days / 365")


@pytest.mark.parametrize(
    "text,rule",
    [
        pytest.param(
            MG_CREDIT, "amount * days / 365 * percent / 100", id="mg-2-percent"
        ),
        pytest.param(
            MD_CREDIT, "amount * days / 365 * percent / 100", id="md-3-percent"
        ),
        pytest.param(
            MG_CREDIT,
            "amount * days / 365 * (days - other_days) / days",
            id="mg-2-days",
        ),
        pytest.param(
            MG_CREDIT,
            "amount * days / 365 - amount * days / 365 * share",
            id="mg-2-share",
        ),
        pytest.param(
            ME_CREDIT, "prescribed * weeks / 52 - income * weeks / 52", id="me-1"
        ),
        pytest.param(
            ME_CREDIT,
            "max(0, prescribed * weeks / 52 - income * weeks / 52)",
            id="me-1-positive",
        ),
        pytest.param(
            ME_CREDIT,
            "floor((prescribed * weeks / 52 - income * weeks / 52) * 100) / 100",
            id="me-1-cents",
        ),
        *[
            pytest.param(
                ME_CREDIT, f"(prescribed - income) * {weeks} / 52", id=f"me-1-{name}"
            )
            for name, weeks in (
                ("floor", "floor(days / 7)"),
                ("round", "round(days / 7, 1)"),
                ("min", "min(floor(days / 7), 52)"),
                ("quotient", "(days / 7)"),
            )
        ],
        pytest.param(
            MG_CREDIT,
            "amount * days / 365 * (total - other) / total",
            id="mg-2-part-of-total",
        ),
        pytest.param(
            MG_CREDIT,
            "amount * days / 365 * (own_hours / all_hours)",
            id="mg-2-proportion",
        ),
        pytest.param(
            MG_CREDIT,
            "round((amount * days / 365 - amount * days / 365 * share) * 100) / 100",
            id="mg-2-share-cents",
        ),
        pytest.param(MD_CREDIT, "(amount * days / 365 - other) * share", id="md-3"),
        pytest.param(
            MD_ABATEMENT,
            "floor(abatement * days / 365 * 100 + 0.5) / 100",
            id="md-13-half-up",
        ),
        *[
            pytest.param(
                MD_ABATEMENT,
                f"{operation}(abatement * days / 365 * 100) / 100",
                id=f"md-13-{operation}",
            )
            for operation in ("floor", "round", "ceil")
        ],
    ],
)
@pytest.mark.parametrize("expected", [True, False], ids=["right", "wrong"])
def test_division_with_share_or_rounding(text, rule, expected):
    if not expected:
        # In a difference leave the first term right and turn only the last.
        divisor = "52" if text == ME_CREDIT else "365"
        before, sign, after = rule.rpartition(f"/ {divisor}")
        assert sign
        rule = f"{before}* {divisor}{after}"
    assert division_matches(text, rule) is expected


def test_division_cancels_only_matching_factors_once():
    assert division_matches(MG_CREDIT, "amount * days / 365 * part / days")
    assert not division_matches(MG_CREDIT, "amount * days / 365 * part / days / days")
    assert not division_matches(MG_CREDIT, "amount * days / 365 * part / other_days")
    assert not division_matches(MG_CREDIT, "(a - b) * days / 365 / (c - d)")
    text = "The formula is— amount × days ÷ days ÷ 365."
    assert division_matches(text, "amount / 365")
    assert not division_matches(text, "amount * 365")
    text = "The formula is— amount × days ÷ days."
    assert division_matches(text, "amount")
    assert not division_matches(text, "rate / amount")


def test_division_counts_a_printed_hundred():
    text = "The formula is— prescribed amount × rate ÷ 100."
    assert division_matches(text, "amount * rate / 100")
    assert not division_matches(text, "amount * rate")
    assert not division_matches(text, "amount * rate / 100 / 100")
    assert not division_matches(text, "amount * 100 / rate")
    assert division_matches(text, "floor(amount * rate / 100 * 100) / 100")
    assert not division_matches(text, "floor(amount * rate * 100) / 100")
    assert not division_matches(
        "The formula is— amount × 100 ÷ days.", "amount / days / 100"
    )


def test_division_checks_every_relevant_term():
    assert division_matches(MG_CREDIT, "amount * days / 365 + bonus - expense / 12")
    assert division_matches(MG_CREDIT, "days * rate + amount * days / 365")
    assert not division_matches(MG_CREDIT, "days * rate + bonus / 3650")
    assert not division_matches(MG_CREDIT, "amount * days / 365 + rate / days")
    assert not division_matches(MG_CREDIT, "rate * 365 + amount * days / 365")
    assert not division_matches(MB_ADJUSTMENT, "income * 365 / days - days * rate")
    assert not division_matches(MB_ADJUSTMENT, "income * 365 + bonus / 12")
    assert not division_matches(
        ME_CREDIT, "prescribed * weeks / year - income * weeks * year", {"year": 52}
    )


@pytest.mark.parametrize(
    "rule",
    [
        "max(amount * days / 365, minimum * days / 365)",
        "adjust(amount * days / 365)",
        "amount * days / 365 if qualifies else 0",
        "eldest * days / 365 + others * days / 365",
    ],
)
def test_division_accepts_a_choice_or_sum_of_products(rule):
    assert division_matches(MG_CREDIT, rule)


def test_division_needs_the_printed_credit_period_name():
    assert not division_matches(LC_CREDIT, "credit * 12 / credit_period_months")
    other = LC_CREDIT.replace("period months", "period in months")
    assert sc._nz_division_after_sentence(other) is None


def test_ee_21_form_reads_both_divisions():
    # Schematic item names for two divisions in the same product.
    text = "The formula is— value × rate ÷ 100 × months ÷ 12."
    assert division_matches(text, "value * rate * months / (100 * 12)")
    assert not division_matches(text, "value * rate * months / 12")
    assert not division_matches(text, "value * rate * months / 100")
    assert not division_matches(text, "value * rate * 100 * months / 12")
    assert not division_matches(text, "value * rate / 100 * months * 12")


@pytest.mark.parametrize(
    "rule",
    [
        "(amount - (eldest + others)) * days / 365",
        "(amount - eldest / share) * days / 365",
        "amount * days / 365 * (1 - share)",
        "days * (amount / year)",
        "max(0, days / year * amount)",
        "max(0, amount * days / year) * share",
        "min(amount * days / year, limit)",
        "round(amount / year * days, 2)",
        "floor(amount / year * days)",
        "ceil(amount / year * days)",
        "1 * amount / (year / days) / unit",
    ],
)
def test_division_keeps_outer_factors(rule):
    assert division_matches(MD_CREDIT, rule, {"year": 365, "unit": 1})


@pytest.mark.parametrize(
    "rule",
    [
        "amount * 365 / days",
        "amount * days * 365 / year",
        "amount * days / 52",
        "amount * days / unknown",
        "amount * days / year / extra",
        "amount * days / (extra * year)",
        "amount * (days / year) / year",
        "amount * floor(days / year) / year",
        "amount * days * year",
        "max(0, amount * year / days)",
        "max(0, amount * year / days) * share",
        "min(limit, amount * year / days)",
        "max(0, amount * year / days - other)",
        "max(0, amount * year / days - other) * share",
        "(amount * year / days - other) * share",
        "amount * (year / days - 1)",
        "round(amount * year / days, 2)",
        "floor(amount * year / days)",
        "ceil(amount * year / days)",
    ],
)
def test_division_requires_just_the_printed_divisor(rule):
    assert not division_matches(MD_CREDIT, rule, {"year": 365})


@pytest.mark.parametrize(
    "text",
    [
        "The following formula: full-year abatement × days ÷ 365.",
        "Formula\n2\nThe formula is—\nfull-year abatement × days ÷ 365.",
        MD_CREDIT + " In the formula,— days is the period in days.",
        MD_CREDIT + "\nwhere—\nprescribed amount is the annual amount.",
    ],
)
def test_division_after_heading_or_before_definitions(text):
    assert division_matches(text, "amount * days / 365")
    assert not division_matches(text, "amount * 365 / days")


@pytest.mark.parametrize(
    "text",
    [
        MD_CREDIT + " " + MD_ABATEMENT,
        "rate × days ÷ 52. " + MD_CREDIT,
        "If the person qualifies, " + MD_CREDIT,
        "Unless excluded, " + MD_CREDIT,
        "Pay the credit less " + MD_CREDIT,
        "Pay the credit plus " + MD_CREDIT,
        MD_CREDIT[:-1] + " if the person qualifies.",
        MD_CREDIT[:-1] + " plus expenses.",
        MD_CREDIT + " where rate is the annual amount.",
        MD_CREDIT + " where—",
        MD_CREDIT + " where days is the period ÷ 2.",
    ],
)
def test_division_accepts_the_rule_beside_other_text(text):
    assert division_matches(text, "amount * days / 365")


def test_division_accepts_the_rule_after_another_condition():
    text = MB_ADJUSTMENT.replace("less or more than a year", "less than a month")
    assert division_matches(text, "income * 365 / days")


@pytest.mark.parametrize(
    "path,publisher,compared",
    [
        (ITA + "md-13", True, True),
        (ITA + "md-13", False, False),
        ("us/test", True, False),
    ],
)
def test_division_after_sentence_needs_marked_nz_row(
    monkeypatch, path, publisher, compared
):
    text = MD_ABATEMENT.replace(" 2 The", " The")
    marks = marked(text, path, "Formula", "heading") if publisher else None
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "credit", text, 0, len(text), publisher_spans=marks
    )
    compare = sc._nz_matches_printed_divisors
    calls = []

    def record(*args):
        calls.append(args)
        return compare(*args)

    monkeypatch.setattr(sc, "_nz_matches_printed_divisors", record)
    assert sc._formula_execution_matches_source_branch(
        sc._FormulaExecution((), "abatement * days / 365", None, False, {}),
        branch,
        interval=None,
        formula_environment={},
        source_text=text,
        corpus_citation_path=path,
        extract_numeric_occurrences=EXTRACT,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    assert bool(calls) is compared


@pytest.mark.parametrize(
    "text",
    [
        "The credit is calculated using the formula— amount × days ÷ 365.",
        "The credit is calculated from the formula—\n(a ÷ 365) × b.",
    ],
)
def test_division_keeps_existing_value_comparison(text):
    assert division_matches(text, "amount * days / 365")
    assert not division_matches(text, "amount * days / 365 * extra")


REFERENCE = "Section MB 2"
TITLE = "(Adjustment for period that is less or more than 1 year)"
ANNUAL = (
    f"{REFERENCE} {TITLE} applies to adjust the amount of family scheme income "
    "to provide an annualised equivalent."
)


def title_readings(text, path, marks):
    kept, _ = demands(text, path, marks, value=1)
    branch = sc.SourceStructureBranch(
        (), "source-unit", "source unit", text, 0, len(text), publisher_spans=marks
    )
    boundaries = sc._source_boundary_obligations(
        [branch],
        source_text=text,
        corpus_citation_path=path,
        publisher_spans=marks,
        extract_numeric_occurrences=EXTRACT,
    )
    operands = sc._formula_branch_computation_occurrences(
        branch, interval=None, extract_numeric_occurrences=EXTRACT
    )
    return (
        [n.start for n in kept],
        [n.start for _, n in boundaries if n.value == 1],
        [n.start for n in operands if n.value == 1],
    )


@pytest.mark.parametrize("section", ["md-14", "mg-4"])
def test_marked_section_title_supplies_no_limit_or_operand(section):
    path = ITA + section
    assert title_readings(ANNUAL, path, marked(ANNUAL, path, REFERENCE)) == ([], [], [])
    text = ANNUAL + " A payment must be made within 1 year."
    kept, _, operands = title_readings(
        text, path, marked(text, path, REFERENCE, "intref")
    )
    assert kept == [text.rindex("1 year")]
    assert len(operands) == 1


@pytest.mark.parametrize(
    "lead",
    [
        "if",
        "Unless",
        "other than",
        "except",
        "including",
        "but",
        "as",
        "If",
        "OTHER THAN",
        "Except",
        "Including",
        "But",
        "AS",
        "To the extent",
        "WHEN",
        "Where",
        "Only",
        "Up To",
        "Less",
        "More",
        "For",
        "After",
        "provided",
        "2 months before",
        "+",
    ],
)
def test_parenthetical_condition_supplies_a_limit_and_operand(lead):
    text = f"{REFERENCE} ({lead} the period is more than 1 year) applies."
    path = ITA + "md-14"
    assert all(title_readings(text, path, marked(text, path, REFERENCE)))


def test_period_directly_after_the_title_is_an_operand():
    path = ITA + "md-14"
    text = "section MB 2 (Adjustment for period less or more than 1 year) within 1 year"
    marks = marked(text, path, "section MB 2")
    kept, boundaries, operands = title_readings(text, path, marks)
    assert kept == operands == [text.rindex("1 year")]
    assert all(start == text.rindex("1 year") for start in boundaries)


def test_gb_52_keeps_the_two_year_limit_after_the_title():
    text, path = stored_text("ita-section-gb-52"), ITA + "gb-52"
    marks = marked(text, path, "section CB 6A(1)")
    title = text.index("2 years")
    limit = text.index("2 years", title + 1)
    kept, _ = demands(text, path, marks, value=2)
    starts = {n.start for n in kept}
    assert title not in starts
    assert limit in starts


@pytest.mark.parametrize(
    "path,reference,kind",
    [
        (ITA + "md-14", REFERENCE, None),
        (ITA + "md-14", REFERENCE, "label"),
        (ITA + "md-14", "Schedule 2", "citation"),
        (SSA + "16", REFERENCE, "citation"),
        (OTHER, REFERENCE, "citation"),
    ],
)
def test_parentheses_need_a_marked_income_tax_section(path, reference, kind):
    text = ANNUAL.replace(REFERENCE, reference)
    marks = marked(text, path, reference, kind) if kind else None
    assert all(title_readings(text, path, marks))


def test_title_mask_stops_at_the_parenthesis():
    path = ITA + "md-14"
    text = f"{REFERENCE} {TITLE} applies if the period is more than 1 year."
    kept, boundaries, operands = title_readings(
        text, path, marked(text, path, REFERENCE)
    )
    assert kept == [text.rindex("1 year")]
    assert len(boundaries) == len(operands) == 1


def test_words_between_reference_and_parenthesis_preserve_the_limit():
    path = ITA + "md-14"
    text = f"{REFERENCE} applies {TITLE}."
    assert all(title_readings(text, path, marked(text, path, REFERENCE)))


PARTNER = "spouse or partner (if any)"
WINTER = "during the winter period (as defined in section 71 ) if—"


@pytest.mark.parametrize(
    "number,label,phrase,fact",
    [
        (53, "c", PARTNER, "partner_support"),
        (60, "c", PARTNER, "partner_support"),
        (220, "2", WINTER, "winter_conditions"),
    ],
)
def test_joint_condition_needs_a_pair_for_its_clause(
    monkeypatch, number, label, phrase, fact
):
    row = section(number)
    text, path = row["body"], row["citation_path"]
    marks = parse_publisher_spans(
        row["metadata"]["publisher_spans"], body=text, citation_path=path
    )
    branches = sc.recognize_source_structure(text, corpus_citation_path=path)
    branch = next(b for b in branches if b.path == (label,))
    assert branch.text[0] == " " and text[branch.start] == label
    words = [fact.split("_")]
    reading = reviewed.entry(reviewed.JOINT, reviewed.JOINT) | dict(
        citation_path=path,
        source_text_sha256=rr.text_sha256(text),
        physical_start=text.index(phrase),
        text=phrase,
        operand_words=words,
        pair=dict(facts=words, consequences=[], effect="raises"),
    )
    install(monkeypatch, reading)
    _, module = reviewed.joint_unit(f"if {fact} > 0: 1 else: 0", branch.text.strip())
    rule = module["rules"][0]
    rule["source"] = row["heading"]
    rule["metadata"]["proof"]["atoms"][0]["source"]["corpus_citation_path"] = path
    module["inputs"] = [dict(module["inputs"][0], name=fact)]
    pair = reviewed.pair_of(({fact: 0}, [0]), ({fact: 1}, [1]), "award")

    def needs_pair(cases):
        analysis = sc.analyze_complete_source_unit(
            json.dumps(module),
            text,
            corpus_citation_path=path,
            publisher_spans=marks,
            test_cases=cases,
            extract_numeric_occurrences=EXTRACT,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        )
        return any(
            issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id and phrase in issue
            for issue in analysis.issues
        )

    assert needs_pair([pair[0], pair[1] | {"output": {"award": 0}}])
    assert not needs_pair(pair)
    assert phrase not in rr.residual(branch, text, [reading], publisher_spans=marks)
    changed = replace(branch, text=branch.text.replace("e", "x", 1))
    assert changed.text != branch.text
    assert rr.residual(changed, text, [reading], publisher_spans=marks) == changed.text


@pytest.mark.parametrize("publisher", [False, True])
def test_blanked_label_requires_both_nz_and_marks(publisher):
    row = section(53)
    text = row["body"]
    path = OTHER if publisher else row["citation_path"]
    marks = (
        parse_publisher_spans(
            row["metadata"]["publisher_spans"], body=text, citation_path=path
        )
        if publisher
        else None
    )
    branch = next(
        b
        for b in sc.recognize_source_structure(text, corpus_citation_path=path)
        if b.path == ("c",)
    )
    assert branch.text.startswith(" ") and PARTNER in branch.text
    start = text.index(PARTNER)
    spans = [(start, start + len(PARTNER))]
    assert not list(rr.local(branch, text, spans, cite=path, publisher_spans=marks))


@pytest.mark.parametrize("target", [("a", "i"), ("b",)])
def test_ssa_16_only_the_reviewed_residence_clause_changes(target):
    row = section(16)
    body, path = row["body"], row["citation_path"]
    # Use (2)'s own list, with the publisher's positions relative to its start.
    start = body.index("A person ( P ) meets")
    end = body.index("\n3\n", start)
    text = body[start:end]
    marks = parse_publisher_spans(
        [
            [a - start, b - start, kind]
            for a, b, kind in row["metadata"]["publisher_spans"]
            if start <= a < b <= end
        ],
        body=text,
        citation_path=path,
    )
    phrase = "resided continuously in New Zealand for a period of at least 2 years"
    assert text.count(phrase) == 2
    offset = text.index(phrase) if target == ("a", "i") else text.rindex(phrase)
    reading = dict(
        reading="joint_condition",
        citation_path=path,
        physical_start=offset,
        text=phrase,
    )
    branches = {
        b.path: b
        for b in sc.recognize_source_structure(text, corpus_citation_path=path)
    }
    for key in (("a", "i"), ("b",)):
        branch = branches[key]
        assert branch.text.startswith(" ") and phrase in branch.text
        expected = branch.text
        if key == target:
            expected = expected.replace(phrase, " " * len(phrase))
        assert rr.residual(branch, text, [reading], publisher_spans=marks) == expected


def test_empty_publisher_list_supplies_no_mark():
    marks = parse_publisher_spans([], body=AREA, citation_path=AREA_PATH)
    assert not labels.matches(AREA, RIGHT, path=AREA_PATH, marks=marks)


def test_local_spans_require_exact_text_without_bare_labels():
    text = "The kite levy applies if the kite flies."
    branch = sc.SourceStructureBranch((), "source-unit", "unit", text, 0, len(text))
    spans = [(text.index("if"), len(text))]
    assert list(rr.local(branch, text, spans)) == spans
    for initial in (" ", "X"):
        changed = replace(branch, text=initial + text[1:])
        assert not list(rr.local(changed, text, spans))


MB4 = ITA + "mb-4"
GROUND = vp.extract_typed_numeric_occurrences_from_text


def formula_operands(text, marks=None, start=0):
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "amount",
        text,
        start,
        start + len(text),
        publisher_spans=marks,
    )
    # Companion cases use the grounding stream. Recall omits the small ordinals.
    return sc._formula_branch_computation_occurrences(
        branch, interval=None, extract_numeric_occurrences=GROUND
    )


@pytest.mark.parametrize("section", ["em-5b", "em-7", "ez-4b", "mb-4", "mb-7", "yd-5"])
def test_formula_heading_operands(section):
    path = ITA + section
    text = stored_text(f"ita-section-{section}")
    marks = marked(text, path, text.splitlines()[0], "heading")
    before = formula_operands(text)
    words = [n for n in before if n.raw in {"First", "Second"}]
    assert [(n.raw, n.value) for n in words] == [("First", 1), ("Second", 2)]
    assert formula_operands(text, marks) == tuple(n for n in before if n not in words)


FIRST_FORMULA = "First formula\n3\nThe formula is—\nincome × share."
SECOND_FORMULA = "Second formula\n5\nThe formula is—\ninterest ÷ people."
TWO_FORMULAS = FIRST_FORMULA + "\n" + SECOND_FORMULA


@pytest.mark.parametrize("path,kind", [("us/test", "heading"), (MB4, None), (MB4, "")])
def test_formula_heading_needs_marks(path, kind):
    text = TWO_FORMULAS
    marks = marked(text, path, "First formula", kind) if kind else None
    if kind == "":
        marks = parse_publisher_spans([], body=text, citation_path=path)
    words = [n for n in formula_operands(text, marks) if n.raw.isalpha()]
    assert [(n.raw, n.value) for n in words] == [("First", 1), ("Second", 2)]


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            TWO_FORMULAS + "\nThird formula\n6\nSee subsection (3).", id="too-many"
        ),
        pytest.param(TWO_FORMULAS + "\n6\nThe formula is—\na + b.", id="too-few"),
        pytest.param(TWO_FORMULAS.replace("Second", "First"), id="repeat"),
        pytest.param(SECOND_FORMULA + "\n" + FIRST_FORMULA, id="reversed"),
        pytest.param(TWO_FORMULAS.replace("Second", "Third"), id="gap"),
        pytest.param("Use the " + TWO_FORMULAS, id="mid-line"),
        pytest.param(TWO_FORMULAS.replace("formula", "formula applies", 1), id="tail"),
        pytest.param(TWO_FORMULAS.replace("formula", "formula:", 1), id="empty-title"),
        pytest.param(
            TWO_FORMULAS.replace("formula", "tax formula", 1), id="gap-before-formula"
        ),
        pytest.param(TWO_FORMULAS.replace("\n3\n", "\n3 applies\n"), id="label"),
        pytest.param(TWO_FORMULAS.replace("\n3\n", "\n\n3\n"), id="blank-line"),
        pytest.param(TWO_FORMULAS.replace("\n3\n", "\n5\n"), id="same-label"),
        pytest.param(
            TWO_FORMULAS.replace("income × share", "income"), id="no-expression"
        ),
        pytest.param(
            TWO_FORMULAS.replace("\n3\n", "\n3\nSee below.\n4\n"), id="wrong-owner"
        ),
        pytest.param(FIRST_FORMULA, id="alone"),
    ],
)
def test_formula_heading_requires_complete_count(text):
    marks = marked(text, MB4, "formula", "heading")
    before = formula_operands(text)
    assert any(n.raw in {"First", "Second"} for n in before)
    assert formula_operands(text, marks) == before


def test_formula_heading_only_removes_the_word_in_place():
    intro = "The first $1,000 goes to the second child if the first formula applies.\n"
    text = intro + TWO_FORMULAS.replace("formula", "formula: income over $450", 1)
    marks = marked(text, SSA + "16", "Second formula", "heading")
    before = formula_operands(text)
    assert [n.raw for n in before if n.raw.isalpha()] == [
        "first",
        "second",
        "first",
        "First",
        "Second",
    ]
    assert any(n.value == 450 for n in before)
    assert formula_operands(text, marks) == tuple(
        n for n in before if n.raw not in {"First", "Second"}
    )
    start = text.index("Second formula")
    clause = text[start:]
    assert formula_operands(clause, marks, start) == tuple(
        n for n in formula_operands(clause) if n.raw != "Second"
    )
    assert formula_operands(clause, marks, start - 1) == formula_operands(clause)
    changed = clause.replace("Second", "Fourth")
    assert formula_operands(changed, marks, start) == formula_operands(changed)


def test_formula_heading_recall_of_fourth():
    text = (
        TWO_FORMULAS + "\nThird formula\n6\nThe formula is—\na + b."
        "\nFourth formula: fourth child\n7\nThe formula is—\na − b."
    )
    marks = marked(text, MB4, "First formula", "heading")
    words = [n.raw for n in EXTRACT(text) if n.raw.lower() == "fourth"]
    assert words == ["Fourth", "fourth"]
    operands = formula_operands(text, marks)
    assert [n.raw for n in operands if n.raw.isalpha()] == ["fourth"]
    kept = sc.complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path=MB4,
        publisher_spans=marks,
        extract_numeric_occurrences=EXTRACT,
    )
    assert [n.raw for n in kept if n.raw.lower() == "fourth"] == ["fourth"]


COUNTED_FORMULAS = (
    "First formula: joint income\n3\nFor the purposes of subsection (2), the amount "
    "is calculated using the formula—\n(own share + joint share) × (income − costs).\n"
    "Second formula: joint share\n5\nThe amount is calculated using the formula—\n"
    "(child share − parent share) ÷ people."
)


@pytest.mark.parametrize(
    "heading,rule,expected",
    [
        ("First", "(own_share + joint_share) * (income - costs)", True),
        ("First", "(own + joint) * (earnings - deductions)", True),
        ("First", "(own_share - joint_share) * (income - costs)", False),
        ("First", "(own_share + joint_share) * (income + costs)", False),
        ("First", "(own_share - joint_share) * (income + costs)", False),
        ("First", "own_share + joint_share * (income - costs)", False),
        ("First", "own_share * (income - costs)", False),
        ("First", "(own_share + joint_share) * income", False),
        ("Second", "(child_share - parent_share) / people", True),
        ("Second", "(child_share + parent_share) / people", False),
        ("Second", "(parent_share - child_share) / people", False),
        ("Second", "people / (child_share - parent_share)", False),
        ("Second", "child_share / people", False),
    ],
)
def test_formula_below_a_counted_heading(heading, rule, expected):
    text = COUNTED_FORMULAS
    marks = marked(text, MB4, heading, "heading")
    middle = text.index("Second formula")
    start, end = (0, middle - 1) if heading == "First" else (middle, len(text))
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "amount",
        text[start:end],
        start,
        end,
        publisher_spans=marks,
    )
    assert (
        sc._formula_execution_matches_source_branch(
            sc._FormulaExecution((), rule, None, False, {}),
            # The label of the subsection is no operand.
            replace(branch, text=re.sub(r"\n[35]\n", "\n \n", branch.text)),
            interval=None,
            formula_environment={},
            source_text=text,
            corpus_citation_path=MB4,
            extract_numeric_occurrences=GROUND,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        )
        is expected
    )


@pytest.mark.parametrize("formula,expected", [(RIGHT, True), (WRONG, False)])
def test_conditional_zero_below_a_counted_heading(formula, expected):
    first = (
        "First formula\n3\nThe area is calculated using the formula—\n"
        "a × (1 − ((b + c + d) ÷ e))\nwhere—\nb\nis,—\ni\nif no area is let, zero;"
    )
    text = first + "\n" + SECOND_FORMULA
    marks = marked(text, MB4, "First", "heading")
    assert len(sc._nz_formula_heading_spans(marks)) == 2
    branch = sc.SourceStructureBranch(
        (), "formula-clause", "area", first, 0, len(first), publisher_spans=marks
    )
    assert (
        sc._formula_execution_matches_source_branch(
            sc._FormulaExecution((), formula, None, False, {}),
            replace(branch, text=first.replace("\n3\n", "\n \n")),
            interval=None,
            formula_environment={},
            source_text=text,
            corpus_citation_path=MB4,
            extract_numeric_occurrences=GROUND,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        )
        is expected
    )
