"""Two exact New Zealand sentences and the formulas that they state.

The modules and cases are made up, and so are the kinds of benefit in the
sentence with two limits. The check gives a finding of the kind "formula" when it
refuses a formula.
"""

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.nz_formula_shapes import formula_shape
from tests.test_nz_label_operands import analyse, marks_of

ONE = (
    "Income Test 4 means that the applicable rate of benefit must be reduced by "
    "35 cents for every $1 of the total income of the beneficiary and the "
    "beneficiary’s spouse or partner that is more than $160 a week"
)
TWO = (
    ONE.replace("Test 4", "Test 3")
    .replace("35 cents", "70 cents")
    .replace(
        " $160 a week",
        ",— (a) if the rate of benefit is a rate of kite allowance stated in clause 1 "
        "of Part 2 of Schedule 1, $115 a week; or (b) in any other case, $160 a week",
    )
)
QUARTER = (
    "The amount of the tax credit is an amount equal to quarter of a person’s total "
    "member credit contributions for the tax credit year for all of their complying "
    "superannuation funds and KiwiSaver schemes up to a maximum amount of $260.72 ."
)


def refused(body, formula, cases, marks=None, helpers=None):
    return "formula" in analyse(body, formula, cases, marks, helpers or {})


def one(income):
    return max(0, income - 160) * 0.35


def two(income, kites):
    return round(max(0, income - (115 if kites else 160)) * 0.70, 2)


def capped(contributions):
    return min(contributions * 0.25, 260.72)


def value(formula, given, helpers):
    """What a formula in Python's words gives: the test case agrees with it."""
    names = {"max": max, "min": min, "floor": lambda x: x // 1, **given}
    for name, helper in (helpers or {}).items():
        names[name] = value(helper, names, None) if isinstance(helper, str) else helper
    if formula.startswith("if "):
        test, rest = formula[3:].split(": ", 1)
        body, other = rest.rsplit(" else: ", 1)
        formula = body if value(test, names, None) else other
        return value(formula, names, None)
    return round(eval(formula, {}, names), 6)


def refused_one(formula, helpers=None, body=ONE, incomes=(100, 260), **more):
    cases = []
    for income in incomes:
        given = {"income": income, **more}
        outputs = {"kite_levy": value(formula, given, helpers)}
        for name, helper in (helpers or {}).items():
            if isinstance(helper, str):
                outputs[name] = value(helper, {**given, **helpers}, helpers)
        cases.append((given, outputs))
    return refused(body, formula, cases, None, helpers)


def refused_two(formula, body=TWO, helpers=None, by_kind=two):
    cases = [
        ({"income": income, "is_kite_allowance": kites}, by_kind(income, kites))
        for income in (100, 260)
        for kites in (True, False)
    ]
    return refused(body, formula, cases, None, helpers)


def refused_quarter(formula, helpers=None, body="2\n" + QUARTER, **more):
    cases = []
    for contributions in (400, 2000):
        given = {"contributions": contributions, **more}
        outputs = {"kite_levy": value(formula, given, helpers)}
        for name, helper in (helpers or {}).items():
            if isinstance(helper, str):
                outputs[name] = value(helper, {**given, **helpers}, helpers)
        cases.append((given, outputs))
    return refused(body, formula, cases, marks_of(body), helpers)


@pytest.mark.parametrize(
    "formula, helpers",
    [
        ("max(0, income - 160) * 0.35", {}),
        ("max(0, income - limit) * rate", {"limit": 160, "rate": 0.35}),
        ("rate * max(income - 160, 0)", {"rate": 0.35}),
        ("max(0, (income - 160) * 0.35)", {}),
        ("max(0, income - 160) * 35 / 100", {}),
        ("max(0, income - 160) * (cents / 100)", {"cents": 35}),
        (
            "max(0, income - 160) / step * cents / cents_per_dollar",
            {"cents": 35, "step": 1, "cents_per_dollar": 100},
        ),
        ("max(0, income - 160) / 1 * 0.35", {}),
        ("if income > 160: (income - 160) * 0.35 else: 0", {}),
        ("if income >= 160: 0.35 * (income - 160) else: 0", {}),
        ("if income <= 160: 0 else: (income - 160) * 0.35", {}),
        ("excess * 0.35", {"excess": "max(0, income - 160)"}),
    ],
)
def test_right_reductions_pass(formula, helpers):
    assert not refused_one(formula, helpers)


def test_a_sum_of_two_incomes_is_one_amount():
    cases = [
        ({"own_income": 60, "partner_income": 40}, 0),
        ({"own_income": 200, "partner_income": 60}, 35),
    ]
    total = "own_income + partner_income"
    assert not refused(ONE, f"max(0, {total} - 160) * 0.35", cases)
    assert refused(ONE, f"max(0, {total} + own_income - 160) * 0.35", cases)
    assert refused(ONE, "max(0, own_income - 160) * 0.35 + partner_income * 0", cases)


@pytest.mark.parametrize(
    "formula, helpers",
    [
        ("max(0, income - 160) * 0.35 * 4 / 4", {}),
        ("max(0, income - 160) * 4", {}),
        ("max(0, income - 164) * 0.35", {}),
        ("max(0, income - 160 - 4) * 0.35", {}),
        ("max(0, income) * 0.35", {}),
        ("max(0, income - 160)", {}),
        ("max(0, income - 160) * 35", {}),
        ("max(0, income - 160) * cents", {"cents": 35}),
        ("income * 0.35", {}),
        ("income * 0.35 - 160", {}),
        ("(income - 160) * 0.35", {}),
        ("max(0, income - 160 - 160) * 0.35", {}),
        ("max(0, income - limit - 160) * 0.35", {"limit": 160}),
        ("max(0, income - 160) * 0.35 + 1", {}),
        ("max(0, income - 160 + 1) * 0.35", {}),
        ("max(1, income - 160) * 0.35", {}),
        ("floor(max(0, income - 160) * 0.35)", {}),
        ("floor(max(0, income - 160)) * 0.35", {}),
        ("max(0, income - 160) * 0.70", {}),
        ("max(0, income - 115) * 0.35", {}),
        ("min(0, income - 160) * 0.35", {}),
        ("max(0, 160 - income) * 0.35", {}),
        ("max(0, income - 160) / 0.35", {}),
        ("min(max(0, income - 160) * 0.35, 200)", {}),
        ("if income > 160: (income - 160) * 0.35 else: income * 0.35", {}),
        ("if income > 160: (income - 160) * 0.35 else: 160", {}),
        ("if income > 200: (income - 160) * 0.35 else: 0", {}),
        ("if income > 160: income * 0.35 else: 0", {}),
        ("if income == 5000: 0 else: max(0, income - 160) * 0.35", {}),
        ("if income > 5000: 0 else: max(0, income - 160) * 0.35", {}),
        ("excess * 0.35", {"excess": "income - 160"}),
        ("excess * 0.35", {"excess": "max(0, income - 160) + 1"}),
    ],
)
def test_wrong_reductions_stay_refused(formula, helpers):
    assert refused_one(formula, helpers)


@pytest.mark.parametrize(
    "formula",
    [
        "max(0, income - 160) * 0.35 * children",
        "max(0, income - 160 - children) * 0.35",
        "base_rate - max(0, income - 160) * 0.35",
        "max(0, base_rate - max(0, income - 160) * 0.35)",
        "if single: max(0, income - 160) * 0.35 else: 0",
        "if unlisted: 0 else: max(0, income - 160) * 0.35",
    ],
)
def test_a_further_operand_or_condition_stays_refused(formula):
    assert refused_one(formula, children=2, base_rate=400, single=True, unlisted=False)


def test_the_check_reads_no_meaning_in_a_rules_name():
    # `kite_levy` could as well be named for the reduced rate: the check compares
    # the amount alone, so the name of the rule can't refuse the reduction.
    assert not refused_one("max(0, income - 160) * 0.35")


def test_rounding_of_the_rule_itself_stays_refused():
    helpers = {"excess": "floor(max(0, income - 160))"}
    assert refused_one("excess * 0.35", helpers)


LIMIT = "if is_kite_allowance: 115 else: 160"


@pytest.mark.parametrize(
    "formula, helpers",
    [
        (f"max(0, income - ({LIMIT})) * 0.70", {}),
        (
            "if is_kite_allowance: max(0, income - 115) * 0.70 "
            "else: max(0, income - 160) * 0.70",
            {},
        ),
        (
            "if not is_kite_allowance: max(0, income - 160) * 0.70 "
            "else: max(0, income - 115) * 0.70",
            {},
        ),
        (f"max(0, income - ({LIMIT})) * cents / 100", {"cents": 70}),
        (
            "max(0, income - (if is_kite_allowance: first else: second)) * 0.70",
            {"first": 115, "second": 160},
        ),
    ],
)
def test_the_two_limits_pass(formula, helpers):
    assert not refused_two(formula, helpers=helpers)


@pytest.mark.parametrize(
    "formula, by_kind",
    [
        (
            "max(0, income - (if is_kite_allowance: 160 else: 115)) * 0.70",
            lambda income, kites: two(income, not kites),
        ),
        ("max(0, income - 160) * 0.70", lambda income, kites: two(income, False)),
        ("max(0, income - 115) * 0.70", lambda income, kites: two(income, True)),
        (
            f"max(0, income - ({LIMIT})) * 0.35",
            lambda income, kites: two(income, kites) / 2,
        ),
        (
            f"max(0, income - ({LIMIT})) * 0.70 + 3",
            lambda income, kites: two(income, kites) + 3,
        ),
        (
            "max(0, income - 115 - 160) * 0.70",
            lambda income, kites: 0,
        ),
    ],
)
def test_wrong_uses_of_the_two_limits_stay_refused(formula, by_kind):
    assert refused_two(formula, by_kind=by_kind)


@pytest.mark.parametrize("name", ["special_case", "not_kite_allowance", "benefit_rate"])
def test_a_condition_must_name_its_kind_of_benefit(name):
    cases = [
        ({"income": income, name: kites}, two(income, kites))
        for income in (100, 260)
        for kites in (True, False)
    ]
    formula = f"max(0, income - (if {name}: 115 else: 160)) * 0.70"
    assert refused(TWO, formula, cases)


@pytest.mark.parametrize(
    "old, new",
    [
        ("if the rate", "if 3 children live there and the rate"),
        ("if the rate of benefit is a", "if the rate of benefit is not a"),
        ("Schedule 1,", "Schedule 1, multiplied by the share,"),
        ("; or (b)", "; plus (b)"),
        ("$160 a week", "$160 a week; or (c) in a special case, $200 a week"),
    ],
)
def test_other_paragraphs_do_not_match(old, new):
    assert old in TWO
    assert refused_two(f"max(0, income - ({LIMIT})) * 0.70", TWO.replace(old, new))


@pytest.mark.parametrize(
    "formula, helpers",
    [
        ("min(contributions * 0.25, 260.72)", {}),
        ("min(260.72, contributions / 4)", {}),
        ("min(contributions * share, cap)", {"share": 0.25, "cap": 260.72}),
        ("min(contributions / parts, cap)", {"parts": 4, "cap": 260.72}),
        ("max(0, min(contributions * 0.25, 260.72))", {}),
        ("if contributions / 4 > 260.72: 260.72 else: contributions / 4", {}),
        ("if contributions * 0.25 < 260.72: contributions * 0.25 else: 260.72", {}),
        ("min(share, 260.72)", {"share": "contributions / 4"}),
    ],
)
def test_right_quarters_pass(formula, helpers):
    assert not refused_quarter(formula, helpers)


@pytest.mark.parametrize(
    "formula, helpers",
    [
        ("contributions * 0.25", {}),
        ("contributions / 4", {}),
        ("max(contributions * 0.25, 260.72)", {}),
        ("min(contributions, 260.72)", {}),
        ("min(contributions * 0.25, 260)", {}),
        ("min(contributions * 0.75, 260.72)", {}),
        ("min(contributions * 4, 260.72)", {}),
        ("min(contributions, 260.72) / 4", {}),
        ("min(contributions / 2, 260.72)", {}),
        ("min(contributions * 0.25, 260.72) + 1", {}),
        ("min(contributions * 0.25, 260.72) * 2 / 2 + 2", {}),
        ("min(contributions * 0.25 + 260.72, 260.72)", {}),
        ("min(contributions * 0.25 - 260.72, 260.72)", {}),
        ("floor(min(contributions * 0.25, 260.72))", {}),
        ("min(contributions * 0.25, 260.72, credit)", {}),
        ("if contributions / 4 > 260.72: 260.72 else: contributions", {}),
        ("if contributions / 4 > 260.72: contributions / 4 else: 260.72", {}),
        ("if contributions < 0: 500 else: min(contributions / 4, 260.72)", {}),
    ],
)
def test_wrong_quarters_stay_refused(formula, helpers):
    # Not in a subsection 2: there the clause as printed asks for a 2, and a formula
    # that uses one meets it, before this change too.
    assert refused_quarter(formula, helpers, body="7\n" + QUARTER, credit=90)


def refused_beside(body, extra):
    """The right quarter, with one more rule that reads it or stands beside it."""
    helpers = {"kite_credit": extra} if isinstance(extra, str) else extra
    cases = []
    for contributions in (400, 2000):
        levy = capped(contributions)
        expected = value(
            helpers["kite_credit"],
            {"kite_levy": levy, "contributions": contributions},
            None,
        )
        cases.append(
            (
                {"contributions": contributions},
                {"kite_levy": levy, "kite_credit": expected},
            )
        )
    formula = "min(contributions / 4, 260.72)"
    return refused(body, formula, cases, marks_of(body), helpers)


@pytest.mark.parametrize(
    "extra, expected",
    [
        ("kite_levy * 4", True),
        ("kite_levy * 2", True),
        ("kite_levy / 4", True),
        ("kite_levy * 1", False),
    ],
)
def test_a_later_rule_with_a_stray_number_spoils_the_quarter(extra, expected):
    body = "2\n" + QUARTER + "\n4\nThis section applies to every kite."
    assert refused_beside(body, extra) is expected


def test_a_quarter_passes_beside_a_subsection_numbered_4():
    body = "2\n" + QUARTER + "\n4\nThis section applies to every kite."
    assert not refused_quarter("min(contributions / 4, 260.72)", body=body)


@pytest.mark.parametrize(
    "old, new",
    [
        ("every $1", "every $2"),
        ("more than $160 a week", "more than $160 a week less"),
        ("more than $160 a week", "more than $160 a week less the exempt income"),
        ("a week", "a week. The reduction is doubled"),
        ("a week", "a week.\nThe reduction is multiplied by the number of children."),
        ("a week", "a week but not more than $250 a week"),
        ("35 cents", "35 cents and 10 cents"),
        ("by 35 cents", "by the levy and 35 cents"),
        ("a week", "a month"),
        ("the total income", "half the total income"),
        ("the applicable rate", "twice the applicable rate"),
        ("more than", "not more than"),
    ],
)
def test_other_reductions_do_not_match(old, new):
    assert old in ONE
    assert refused_one(
        "max(0, income - 160) * 0.35", body=ONE.replace(old, new), incomes=(260,)
    )


@pytest.mark.parametrize(
    "old, new",
    [
        ("$260.72 .", "$260.72 or half."),
        ("$260.72 .", "$260.72 or half of the contributions, whichever is less."),
        ("$260.72 .", "$260.72 . The credit is doubled."),
        ("$260.72 .", "$260.72 .\nThe credit is doubled."),
        ("equal to quarter", "equal to three quarters"),
        ("equal to quarter", "equal to three-quarter"),
        ("total member", "total reduced member"),
        ("up to a maximum", "down to a minimum"),
    ],
)
def test_other_quarters_do_not_match(old, new):
    assert old in QUARTER
    body = "2\n" + QUARTER.replace(old, new)
    assert refused_quarter("min(contributions * 0.25, 260.72)", body=body)


def shape_of(row, clause=None):
    clause = clause or row
    start = row.index(clause)
    return formula_shape(row, start, start + len(clause), sc._states_operation)


def test_an_addition_inside_the_clause_closes_the_shape():
    assert shape_of("2\n" + QUARTER)
    assert not shape_of("2\n" + QUARTER + " The credit is doubled.")
    assert shape_of(TWO)
    assert not shape_of(TWO.replace("if the rate", "if 3 children and the rate"))


def test_two_conditions_stay_refused():
    cases = [
        (
            {"income": 260, "is_kite_allowance": kites, "is_kite_day": True},
            two(260, kites),
        )
        for kites in (True, False)
    ]
    limit = "if is_kite_allowance and is_kite_day: 115 else: 160"
    assert refused(TWO, f"max(0, income - ({limit})) * 0.70", cases)


def test_a_rounding_or_changing_rule_has_no_text_to_prove():
    dated = [
        {"formula": "income * 2", "effective_from": "2020-01-01"},
        {"formula": "income * 1", "effective_from": "2024-01-01"},
    ]
    same = {"versions": [{**version, "formula": "income * 1"} for version in dated]}
    changed = {"versions": dated}
    once = {"versions": [{"formula": "income * 1"}]}
    rules = {
        "same": same,
        "once": once,
        "changed": changed,
        "rounded": {**once, "rounding": "half_up"},
    }

    def text(name):
        return sc._nz_shape_rule_text(rules, name, {"input": {}, "period": "2026"})

    assert text("once") == text("same") == "income * 1"
    assert text("changed") == text("rounded") == ""
    assert text("no_rule") is None


@pytest.mark.parametrize("path, readings", [("nz/statute/8", 2), ("us/statute/8", 1)])
def test_the_shapes_are_read_in_new_zealand_only(path, readings):
    body = "2\n" + QUARTER
    branch = sc.SourceStructureBranch(
        (),
        "formula-clause",
        "levy",
        body,
        0,
        len(body),
        publisher_spans=marks_of(body),
        rules_without_stray_numbers=frozenset({"levy"}),
        rules_without_stray_readers=frozenset({"levy"}),
    )
    formula = "min(contributions / 4, 260.72)"
    found = sc._formula_clause_readings(
        branch,
        path=path,
        rule_name="levy",
        formula=formula,
        environment={},
        source_text=body,
        rule_text={"levy": formula}.get,
    )
    assert len(list(found)) == readings
