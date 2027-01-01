"""Two exact New Zealand sentences and the formulas that they state.

The modules and cases are made up. The check gives a finding of the kind "formula"
when it refuses a formula.
"""

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.nz_formula_shapes import formula_shape, formula_states_shape
from tests import test_nz_label_operands as labels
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


PERIOD_EXCESS = "max(0, income - 160 * assessment_weeks)"


@pytest.mark.parametrize(
    "formula, helpers",
    [
        (
            "weekly_excess * reduction_rate",
            {
                "weekly_threshold": 160,
                "dollar_increment": 1,
                "reduction_rate": 0.35,
                "period_excess": "max(0, income - weekly_threshold * assessment_weeks)",
                "whole_dollars": "floor(period_excess / dollar_increment) * dollar_increment",
                "weekly_excess": "whole_dollars / assessment_weeks",
            },
        ),
        (f"0.35 * floor({PERIOD_EXCESS} / 1) / assessment_weeks", {}),
        (f"floor({PERIOD_EXCESS}) / assessment_weeks * 0.35", {}),
        (f"35 / 100 / assessment_weeks * floor({PERIOD_EXCESS}) * 1", {}),
        (
            "floor(max(income - assessment_weeks * 160, 0)) / 1 * 0.35 / assessment_weeks",
            {},
        ),
        (
            "floor(excess) * 0.35 / assessment_weeks",
            {
                "excess": "if income > 160 * assessment_weeks: "
                "income - assessment_weeks * 160 else: 0"
            },
        ),
    ],
)
def test_whole_dollars_are_counted_once_over_the_period(formula, helpers):
    cases = []
    for income, weeks, reduction in ((161.50, 1, 0.35), (8333.99, 52, 0.0875)):
        given = {"income": income, "assessment_weeks": weeks}
        assert value(formula, given, helpers) == reduction
        outputs = {"kite_levy": reduction}
        for name, helper in helpers.items():
            if isinstance(helper, str):
                outputs[name] = value(helper, given, helpers)
        cases.append((given, outputs))
    assert not refused(ONE, formula, cases, helpers=helpers)


@pytest.mark.parametrize(
    "formula",
    [
        f"floor({PERIOD_EXCESS}) * 0.35 / payment_weeks",
        f"floor({PERIOD_EXCESS}) * 0.35",
        "floor(max(0, income - 160)) * 0.35 / assessment_weeks",
        f"{PERIOD_EXCESS} * 0.35 / assessment_weeks",
        f"floor({PERIOD_EXCESS} / assessment_weeks) * 0.35",
        f"floor({PERIOD_EXCESS} * 0.35) / assessment_weeks",
        f"floor(floor({PERIOD_EXCESS})) * 0.35 / assessment_weeks",
        f"floor({PERIOD_EXCESS} / 2) * 0.35 / assessment_weeks",
        f"floor({PERIOD_EXCESS}) * 0.35 / assessment_weeks * 2 / 2",
        f"floor({PERIOD_EXCESS}) * 0.70 / assessment_weeks",
        f"floor({PERIOD_EXCESS}) * 0.35 / assessment_weeks / assessment_weeks",
        "floor(max(0, income - 161 * assessment_weeks)) * 0.35 / assessment_weeks",
        "floor(max(0, exempt_income - 160 * assessment_weeks)) * 0.35 / assessment_weeks",
    ],
)
def test_wrong_period_reductions_stay_refused(formula):
    assert not stated(ONE, formula)


@pytest.mark.parametrize("name", ["days", "weekly", "other_weeks", "non_week"])
def test_weeks_must_name_the_unit(name):
    formula = f"floor(max(0, income - 160 * {name})) * 0.35 / {name}"
    assert not stated(ONE, formula)


def test_the_weeks_are_one_fact():
    formula = "floor(max(0, income + partner_income - 160 * week)) * 0.35 / week"
    assert stated(ONE, formula)
    assert not formula_states_shape(shape_of(ONE), formula, {"week"}, {}.get)
    for text in ("52", "assessment_weeks", "assessment_weeks * 1"):
        assert not formula_states_shape(shape_of(ONE), formula, (), {"week": text}.get)


def test_only_a_unary_floor_counts():
    for args in ("", f"{PERIOD_EXCESS}, 1", f"value={PERIOD_EXCESS}"):
        assert not stated(ONE, f"floor({args}) * 0.35 / assessment_weeks")


def test_the_comparison_inside_the_floor_uses_the_same_period():
    excess = "if income <= weeks * 160: 0 else: income - 160 * weeks"
    assert stated(ONE, f"floor({excess}) * 0.35 / weeks")
    assert stated(ONE, f"floor(({excess}) / 1) * 0.35 / weeks")
    for wrong in (
        excess.replace("weeks *", "payment_weeks *"),
        excess.replace("* weeks", "* payment_weeks"),
        excess.replace("income <=", "farm_income <="),
        excess.replace(": 0", ": 1"),
    ):
        assert not stated(ONE, f"floor({wrong}) * 0.35 / weeks")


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
    "sum_of_names",
    [
        "income + children",
        "income + base_rate",
        "income + exempt_income",
        "income + partner_income + children",
        "income + partner_rent",
        "income + farm_income",
        "children",
        "base_rate",
    ],
)
def test_another_amount_is_not_the_income(sum_of_names):
    more = {
        name: 300
        for name in "children base_rate exempt_income farm_income partner_income partner_rent".split()
    }
    assert refused_one(f"max(0, {sum_of_names} - 160) * 0.35", **more)
    assert refused_one(
        "total * 0.35", {"total": f"max(0, {sum_of_names} - 160)"}, **more
    )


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


def test_a_limit_for_each_kind_of_benefit_stays_refused():
    # No name of a condition proves which kind of benefit it holds.
    formula = "max(0, income - (if is_kite_allowance: 115 else: 160)) * 0.70"
    cases = [
        (
            {"income": income, "is_kite_allowance": kites},
            round(max(0, income - (115 if kites else 160)) * 0.70, 2),
        )
        for income in (100, 260)
        for kites in (True, False)
    ]
    assert refused(TWO, formula, cases)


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
        ("if contributions == 1 + 1: 0 else: min(contributions / 4, 260.72)", {}),
        ("min((contributions + credit) / 4, 260.72)", {}),
        ("min((contributions + employer_contributions) / 4, 260.72)", {}),
        ("min(credit / 4, 260.72)", {}),
    ],
)
def test_wrong_quarters_stay_refused(formula, helpers):
    # Not in a subsection 2: there the clause as printed asks for a 2, and a formula
    # that uses one meets it, before this change too.
    assert refused_quarter(
        formula, helpers, body="7\n" + QUARTER, credit=90, employer_contributions=80
    )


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
        ("$260.72 .", "$260.72 .\n50 cents is then taken off."),
        ("$260.72 .", "$260.72 .\n4 additional amounts are payable."),
        ("$260.72 .", "$260.72 .\n8\nmultiplied by the number of children."),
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
    return formula_shape(row, start, start + len(clause))


def test_an_addition_inside_the_clause_closes_the_shape():
    assert shape_of("2\n" + QUARTER)
    assert not shape_of("2\n" + QUARTER + " The credit is doubled.")
    assert shape_of(ONE)
    assert not shape_of(TWO)


def parameter(name, value):
    """A parameter with exactly this formula, or with one from each given day."""
    dated = value if isinstance(value, list) else [("2020-01-01", value)]
    versions = [dict(effective_from=day, formula=text) for day, text in dated]
    return dict(
        name=name,
        kind="parameter",
        dtype="Count",
        source="Kites Act, section 8",
        versions=versions,
    )


@pytest.mark.parametrize(
    "text, right",
    [
        ("0.35", True),
        ("0.350", True),
        # An expression has no value of its own here.
        ("35 / 100", False),
        ("same_rate", True),
        ("0.34999999999999999", False),
        ("0.35000000000000001", False),
        ("inexact_rate", False),
    ],
)
def test_a_named_rate_keeps_every_digit(monkeypatch, text, right):
    # As floats, all the wrong ones are 0.35 too.
    helpers = {
        "same_rate": "0.35",
        "inexact_rate": "0.34999999999999999",
        "rate": text,
    }
    cases = [({"income": income}, one(income)) for income in (100, 260)]
    formula = "max(0, income - 160) * rate"
    monkeypatch.setattr(labels, "helper_rule", parameter)
    assert refused(ONE, formula, cases, None, helpers) is not right


@pytest.mark.parametrize(
    "cap, right", [("260.72", True), ("260.72000000000001", False)]
)
def test_a_named_cap_keeps_every_digit(monkeypatch, cap, right):
    monkeypatch.setattr(labels, "helper_rule", parameter)
    cases = [({"contributions": 400}, 100), ({"contributions": 2000}, 260.72)]
    body = "2\n" + QUARTER
    formula = "min(contributions / 4, cap)"
    assert refused(body, formula, cases, marks_of(body), {"cap": cap}) is not right


@pytest.mark.parametrize(
    "versions, right",
    [
        ([("2020-01-01", "35"), ("2025-01-01", "160")], True),
        ([("2020-01-01", "160"), ("2025-01-01", "35")], False),
        ([("2020-01-01", "35"), ("2025-01-01", "160.00000000000000001")], False),
        # Two versions start on one day, and either could apply.
        ([("2020-01-01", "160"), ("2020-01-01", "160.00000000000000001")], False),
        # YAML reads a number without quotes as a float.
        ([("2020-01-01", 160.0)], False),
        ([("2020-01-01", 160)], True),
    ],
)
def test_a_named_limit_has_the_text_that_applies(monkeypatch, versions, right):
    monkeypatch.setattr(labels, "helper_rule", parameter)
    cases = [({"income": income}, one(income)) for income in (100, 260)]
    formula = "max(0, income - limit) * 0.35"
    assert refused(ONE, formula, cases, None, {"limit": versions}) is not right


def test_a_constant_without_a_text_is_no_input():
    """An imported number is a constant whose text isn't at hand."""
    formula = "max(0, income - 160) * 0.35"
    assert formula_states_shape(shape_of(ONE), formula, set(), {}.get)
    assert not formula_states_shape(shape_of(ONE), formula, {"income"}, {}.get)


def test_a_constant_with_an_expression_has_no_exact_value():
    formula, texts = "max(0, income - 160) * rate", {"rate": "35 / 100"}
    assert formula_states_shape(shape_of(ONE), formula, set(), texts.get)
    assert not formula_states_shape(shape_of(ONE), formula, {"rate"}, texts.get)


def test_a_formula_that_cannot_be_read_is_refused_quickly():
    shape = shape_of(ONE)

    def proved(formula, rules=None):
        return formula_states_shape(shape, formula, (), (rules or {}).get)

    assert proved("max(0, income - 160) * 0.35")
    assert not proved("max(0, income - 1e999) * 0.35")
    assert not proved("max(0, income - limit) * 0.35", rules={"limit": "1/0"})
    assert not proved("max(0, a0 - 160) * 0.35", rules={"a0": "a0"})
    # Each rule reads the next one twice, so this would read 2 ** 40 texts.
    rules = {f"a{n}": f"max(a{n + 1}, a{n + 1})" for n in range(40)}
    assert not proved("max(0, a0 - 160) * 0.35", rules=rules)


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
        "rounded_version": {"versions": [{**once["versions"][0], "rounding": "floor"}]},
    }

    def text(name):
        return sc._nz_shape_rule_text(rules, name, {"input": {}, "period": "2026"})

    assert text("once") == text("same") == "income * 1"
    assert text("changed") == text("rounded") == text("rounded_version") == ""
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


@pytest.mark.parametrize("kind", ["derived", "parameter", "computed"])
def test_a_rule_of_any_kind_is_no_input(monkeypatch, kind):
    def helper_rule(name, formula):
        return dict(helper(name, formula), kind=kind)

    helper = labels.helper_rule
    monkeypatch.setattr(labels, "helper_rule", helper_rule)
    cases = [
        ({"wage": wage}, {"kite_levy": one(2 * wage), "total_income": 2 * wage})
        for wage in (50, 130)
    ]
    helpers = {"total_income": "wage + wage"}
    assert refused(ONE, "max(0, total_income - 160) * 0.35", cases, None, helpers)


FAR = "if income > 160 + 160 and "


@pytest.mark.parametrize(
    "formula",
    [
        # The runtime keeps every digit of a literal and rounds each quotient.
        FAR + "160.00000000000001 > 160: 0 else: max(0, income - 160) * 0.35",
        FAR + "1 / (1 + 1 + 1) * (1 + 1 + 1) != 1: 0 else: max(0, income - 160) * 0.35",
        "if income < -1000000000000000: 160 else: max(0, income - 160) * 0.35",
        "if income <= -1000000000000000: 160 else: max(0, income - 160) * 0.35",
        "max(0, income - 160) * 0.35 + 7 - 7",
        "if income > 160 + 160: 0 else: max(0, income - 160) * 0.35",
        "if income == 160 + 160: 0 else: max(0, income - 160) * 0.35",
        "if 0 > 1: 4 else: max(0, income - 160) * 0.35",
        "max(0, income - 160) / 3 * 0.35 * 3",
    ],
)
def test_the_runtimes_own_arithmetic_decides(formula):
    assert refused_one(formula)


@pytest.mark.parametrize("label", ["2", "7"])
@pytest.mark.parametrize(
    "formula",
    [
        "min(contributions / 4, 260.72) + 9 - 9",
        "min(contributions / 4, 260.72) + 4 - 4",
        "min(contributions / 4, 260.72) * 4 / 4",
        "if contributions == 500: 0 else: min(contributions / 4, 260.72)",
    ],
)
def test_a_quarter_takes_no_other_number_and_no_exception(label, formula):
    body = f"{label}\n{QUARTER}\n4\nThis section applies to every kite."
    assert refused_quarter(formula, body=body)


def test_a_named_4_is_only_a_divisor():
    body = "2\n" + QUARTER + "\n4\nThis section applies to every kite."
    right = "min(contributions / parts, 260.72)"
    assert not refused_quarter(right, {"parts": 4}, body=body)
    assert refused_quarter(right + " + parts - parts", {"parts": 4}, body=body)
    share = {"parts": 4, "share": "contributions / parts"}
    assert not refused_quarter("min(share, 260.72)", share, body=body)


def test_only_a_marked_label_opens_the_next_subsection():
    cases = [({"contributions": 400}, 100), ({"contributions": 2000}, 260.72)]
    body = "2\n" + QUARTER + "\n50 NZD is then taken off."
    helpers = {"cap": 260.72, "deduction": 50}
    formula = "min(contributions / 4, cap)"
    assert refused(body, formula, cases, marks_of(body), helpers)


def test_an_amount_of_any_length_leaves_the_printed_reading():
    # `int` refuses a text of over 4,300 digits, and `Fraction` uses it. `Decimal` doesn't.
    assert not shape_of("2\n" + QUARTER.replace("$260.72", "$" + "0" * 4301 + "260.72"))
    assert not shape_of(ONE.replace("$160", "$" + "0" * 4301 + "160"))


@pytest.mark.parametrize("name", ["non_income_amount", "exempt_income"])
def test_a_name_that_denies_the_word_is_not_the_income(name):
    assert refused_one(f"max(0, {name} - 160) * 0.35", **{name: 300})


FOLD = " * ".join(["160"] * 8)
SMALL = "income / 100 / 100 / 100 / 100 / 100"


@pytest.mark.parametrize(
    "formula",
    [
        f"if income > 160 + 160 and {FOLD} + {SMALL} - {FOLD} != {SMALL}: 0 "
        "else: max(0, income - 160) * 0.35",
        "if income > 160: (income - 160) * 0.35 / (income - 160 + 1) else: 0",
        "if income > 160: (income - 160) * 0.35 / income else: 0",
        "if income > 160: (income - 160) * 0.35 * income else: 0",
        "if income > 160: (income - 160) * 0.35 else: 1",
        "if income > 160: 0 else: (income - 160) * 0.35",
        "if income < 160: (income - 160) * 0.35 else: 0",
        "if income > 35: (income - 160) * 0.35 else: 0",
        "if income != 160: (income - 160) * 0.35 else: 0",
        "if 1 > 0: max(0, income - 160) * 0.35 else: 4",
        "max(0, income - 160) * 35",
        "max(0, income - 160) * 35 / 1",
        "max(0, income - 160) * 0.35 / 100",
        "max(0, income - 160) * 0.35 * 0.35",
        "max(0, 100 / (income - 160)) * 35",
        "max(0, 0.35 * (160 - income))",
        "-max(0, income - 160) * 0.35",
        "max(0, income - 160, 0) * 0.35",
    ],
)
def test_a_form_that_is_not_listed_stays_refused(formula):
    assert refused_one(formula)


def test_the_two_places_of_an_amount_hold_the_same_one():
    formula = "if other_income > 160: (income - 160) * 0.35 else: 0"
    assert refused_one(formula, other_income=300)
    formula = "if farm_income > 160: (income - 160) * 0.35 else: 0"
    assert refused_one(formula, farm_income=300)


@pytest.mark.parametrize("label", ["2", "7"])
@pytest.mark.parametrize("number", ["2", "4", "7", "0"])
def test_an_arm_that_never_runs_counts(label, number):
    right = "min(contributions / 4, cap)"
    body = f"{label}\n{QUARTER}\n4\nThis section applies to every kite."
    for formula in (
        f"if 0 > 1: {number} else: {right}",
        f"if 1 > 0: {right} else: {number}",
    ):
        assert refused_quarter(formula, {"cap": 260.72}, body=body)
    helpers = {"cap": 260.72, "part": f"if 0 > 1: {number} else: contributions / 4"}
    assert refused_quarter("min(part, cap)", helpers, body=body)


@pytest.mark.parametrize(
    "formula",
    [
        "if 260.72 < contributions / 4: 260.72 else: contributions * 0.25",
        "if 260.72 >= contributions / 4: contributions / 4 else: 260.72",
        "0.25 * min(contributions, 260.72)",
        "if contributions > 260.72: 260.72 else: contributions / 4",
        "if contributions / 4 > 260.72: 260.72 else: farm_contributions / 4",
        "if farm_contributions / 4 > 260.72: 260.72 else: contributions / 4",
        "if contributions / 4 > 260.72: contributions / 4 else: 260.72",
        "min(4 / contributions, 260.72)",
        "min(contributions * 0.25 / 4, 260.72)",
        "min(0, min(contributions / 4, 260.72))",
    ],
)
def test_the_conditional_quarters(formula):
    expected = not formula.startswith("if 260.72")
    body = "7\n" + QUARTER
    assert refused_quarter(formula, body=body, farm_contributions=80) is expected


def stated(row, formula):
    return formula_states_shape(shape_of(row), formula, (), {}.get)


@pytest.mark.parametrize(
    "formula, right",
    [
        ("if income <= 160: 0 else: (income - 160) * 0.35", True),
        ("if 160 < income: (income - 160) * 0.35 else: 0", True),
        ("if income <= 35: 0 else: (income - 160) * 0.35", False),
        ("if income <= 160: 1 else: (income - 160) * 0.35", False),
        ("if farm_income <= 160: 0 else: (income - 160) * 0.35", False),
        ("match income > 160: false => (income - 160) * 0.35 true => 0", False),
        ("1 + (if income > 160: (income - 160) * 0.35 else: 0)", False),
        ("(if income > 160: (income - 160) * 0.35 else: 0) + 1", False),
        ("if income > 160: (income - 160) * 0.35 elif 1 > 0: 0 else: 0", False),
        ("max(0, income - 160.00000000000000001) * 0.35", False),
        ("max(0, income - 160) * 0.35 / income / 100", False),
        ("max(0, income - 160) * 0.35 / income", False),
    ],
)
def test_the_forms_of_the_reduction(formula, right):
    assert stated(ONE, formula) is right


@pytest.mark.parametrize(
    "condition, then, otherwise, right",
    [
        ("contributions / 4 > 260.72", "260.72", "contributions / 4", True),
        ("contributions / 4 > 260", "260.72", "contributions / 4", False),
        ("contributions / 4 > 260.72", "260", "contributions / 4", False),
        ("contributions / 4 <= 260.72", "contributions / 4", "260.72", True),
        ("contributions / 4 <= 260", "contributions / 4", "260.72", False),
        ("contributions / 4 <= 260.72", "contributions / 4", "260", False),
        ("contributions / 4 <= 260.72", "contributions", "260.72", False),
    ],
)
def test_the_conditional_forms_of_the_quarter(condition, then, otherwise, right):
    formula = f"if {condition}: {then} else: {otherwise}"
    assert stated("2\n" + QUARTER, formula) is right
