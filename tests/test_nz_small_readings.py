"""New Zealand legislation excerpts and test-only rules and readings."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from axiom_encode.harness import answered_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans
from tests import test_formula_label_numbers as labels
from tests import test_nz_label_operands as operands
from tests import test_printed_amounts as amounts
from tests import test_printed_formula_lines as lines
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


# Each of the next tests has a New Zealand reading and another one in the same text.


def test_entries_on_numbers_behind_a_title_keep_their_places():
    path = ITA + "md-14"
    text = (
        f"{REFERENCE} {TITLE} applies if the fee is more than 30 dollars and the days "
        "are less than 80."
    )
    marks = marked(text, path, REFERENCE)
    branch = sc.SourceStructureBranch(
        (), "source-unit", "unit", text, 0, len(text), publisher_spans=marks
    )

    def asked(**more):
        options = dict(
            source_text=text,
            publisher_spans=marks,
            extract_numeric_occurrences=EXTRACT,
            **more,
        )
        first = sc._source_boundary_obligations(
            [branch], corpus_citation_path=path, **options
        )
        second = sc._source_conjoined_threshold_obligations(
            [branch], branches=[branch], existing=first, **options
        )
        return [found[1].value for found in (*first, *second)]

    places = {number: text.index(number) for number in ("30", "80")}
    assert asked() == [30, 80]
    for number, at in places.items():
        other = [int(each) for each in places if each != number]
        assert asked(example_spans=[(at, at + 2)]) == other
        row = dict(
            reading="answered_elsewhere",
            citation_path=path,
            physical_start=at,
            text=number,
            answered_by=dict(
                demand="case_at_number", citation_path=SSA + "9", output="limit"
            ),
        )
        answered = answered_elsewhere.Places([row], "case_at_number")
        assert asked(answered=answered) == other
        assert len(answered.notes()) == 1


def test_printed_amounts_behind_a_title_settle_their_sentences(monkeypatch):
    path, own = ITA + "md-14", "nz:statutes/act/public/2007/0097/section/md-14"
    large = amounts.LARGE.replace("For", f"Under section MB 2 {TITLE}, for", 1)
    law = f"(1) {amounts.TOWN}\n(2) {large}\n(3) {amounts.BIKE}"
    marks = marked(law, path, "section MB 2")

    def here(made):
        words = json.dumps(made)
        for old, new in (
            (amounts.LARGE, large),
            (amounts.OWN, own),
            (amounts.CITE, path),
            ("7 CFR 999.3(a)", "Income Tax Act 2007, section MD 14"),
        ):
            words = words.replace(old, new)
        return json.loads(words)

    def asked(*entries):
        rows = "\n".join(json.dumps(here(row)) for row in entries)
        monkeypatch.setattr(rr, "load", lambda: rr.parse(rows))
        issues = sc.analyze_complete_source_unit(
            json.dumps(here(amounts.file())),
            law,
            corpus_citation_path=path,
            publisher_spans=marks,
            test_cases=here(amounts.CASES),
            extract_numeric_occurrences=EXTRACT,
            extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
        notes = [issue for issue in issues if "(`answered_elsewhere`" in issue]
        return amounts.kinds(i for i in issues if i not in notes), len(notes)

    town, other = (
        amounts.entry(law=law),
        amounts.entry(large, True, law=law),
    )
    assert asked() == (sorted(amounts.TOWNS + amounts.LARGES), 0)
    assert asked(town) == (amounts.LARGES, 1)
    assert asked(town, other) == ([], 2)


def test_a_number_word_in_a_class_is_found_behind_a_blanked_label():
    text = (
        "MSD may grant a payment to a person ( P ) if P—\na\nis in hardship; and\nb\n"
        "has a gain for one of the classes."
    )
    phrase, path = "one of the classes", SSA + "53"
    marks = parse_publisher_spans(
        [
            [at, at + 1, "label"]
            for at in (text.index(f"\n{label}\n") + 1 for label in "ab")
        ],
        body=text,
        citation_path=path,
    )
    branch = next(
        b
        for b in sc.recognize_source_structure(text, corpus_citation_path=path)
        if b.path == ("b",)
    )
    assert branch.text.startswith(" ") and phrase in branch.text
    row = dict(
        reading="names_a_class",
        reviewer="B",
        citation_path=path,
        physical_start=text.index(phrase),
        text=phrase,
    )
    read = vp.extract_typed_numeric_occurrences_from_text

    def taken(marks):
        found = rr.annotate(
            replace(branch, publisher_spans=marks), text, [row], EXTRACT, read
        )
        return [branch.text[a:b] for a, b in found.structural_numeric_spans]

    assert taken(marks) == ["one"]
    assert taken(None) == []


def test_a_formula_line_and_a_division_ask_for_their_own_shape():
    line = f"1\nThe fee is:\n{lines.WORDS}"
    division = "2\nThe share is calculated using the formula—\n(a ÷ b) × c."
    text = f"{line}\n{division}"
    marks = operands.marks_of(text)
    right = {line: "full * (51 - day) / 50", division: "first * third / second"}
    wrong = {line: "full * (51 - day)", division: "first * second * third"}
    for clause in (line, division):
        start = text.index(clause)
        branch = sc.SourceStructureBranch(
            (),
            "formula-clause",
            "kite fee",
            clause,
            start,
            start + len(clause),
            publisher_spans=marks,
            rules_without_stray_numbers=frozenset({"levy"}),
        )
        for formula, expected in (
            (right[clause], True),
            (wrong[clause], False),
            *((other, False) for key, other in right.items() if key != clause),
        ):
            assert (
                any(
                    sc._formula_execution_matches_source_branch(
                        sc._FormulaExecution((), formula, None, False, {}),
                        reading,
                        source_operation_kinds=operations,
                        interval=None,
                        formula_environment={},
                        source_text=text,
                        corpus_citation_path=operands.NZ,
                        extract_numeric_occurrences=EXTRACT,
                        numeric_value_is_grounded=vp.numeric_value_is_grounded,
                    )
                    for reading, operations in sc._formula_clause_readings(
                        branch,
                        path=operands.NZ,
                        rule_name="levy",
                        formula=formula,
                        environment={},
                    )
                )
                is expected
            )
