"""A pair from an ended version counts only while the last one keeps its effect (#2840)."""

import hashlib
import json
from datetime import date
from types import SimpleNamespace

import pytest

from axiom_encode.harness import pair_version
from tests.pair_cases import pair_finding

LAW = (
    "A resident is entitled to the supplement unless the resident is confined "
    "to a public institution."
)
CONFINED = "is_confined_to_public_institution"
RIGHT = f"if {CONFINED}: false else: is_resident"
SECOND = "2026-01-01"


def _versions(first, second, law=LAW, quote=None):
    return [("2020-01-01", first, law), (SECOND, second, quote or law)]


def _pair(day, output="entitled", values=(True, False)):
    return [
        (day, {"is_resident": True, CONFINED: confined}, {output: value})
        for confined, value in zip((False, True), values, strict=True)
    ]


@pytest.mark.parametrize(
    ("first", "second", "day", "refused"),
    [
        (RIGHT, f"is_resident and not {CONFINED}", "2021", False),
        ("is_resident", RIGHT, "2026", False),
        (RIGHT, "is_resident", "2021", True),
        (RIGHT, f"if {CONFINED}: is_resident else: false", "2021", True),
    ],
)
def test_the_last_version_keeps_the_exception_of_the_pair(first, second, day, refused):
    finding = pair_finding(LAW, {"entitled": _versions(first, second)}, _pair(day))
    assert SECOND in finding if refused else finding is None


CHANGE = "From 2026 every resident is entitled to the supplement."
UNTIL = LAW.replace("unless", "unless, before January 1, 2026,")


@pytest.mark.parametrize(
    ("law", "quote", "refused"),
    [
        (f"{LAW}\n\n{CHANGE}", CHANGE, False),
        (UNTIL, UNTIL, False),
        (LAW.replace("n.", "n under section 2026."), "A resident", True),
        (LAW.replace("n.", "n under Act 2026."), "A resident", True),
        (LAW.replace("n.", "n under Act, 2026."), "A resident", True),
    ],
)  # fmt: skip
def test_a_dropped_exception_needs_a_text_that_drops_it(law, quote, refused):
    rules = {"entitled": _versions(RIGHT, "is_resident", law, quote)}
    assert bool(pair_finding(law, rules, _pair("2021"))) is refused


BAR = "confined_to_public_institution_bar"


KEEP = f"is_resident and not {BAR}"


@pytest.mark.parametrize(
    ("versions", "second", "refused"),
    [
        ([], "false", True),
        ([], CONFINED, False),
        # A helper's version after the main rule left the sentence says nothing.
        ([("2024-01-01", "is_resident", CHANGE)], "false", False),
    ],
)
def test_a_helper_that_drops_the_exception_is_refused(versions, second, refused):
    entitled = [("2020-01-01", KEEP, LAW), *versions]
    rules = {BAR: _versions(CONFINED, second), "entitled": entitled}
    cases = [
        (d, facts, {**out, BAR: facts[CONFINED]}) for d, facts, out in _pair("2021")
    ]
    assert bool(pair_finding(f"{LAW}\n\n{CHANGE}", rules, cases)) is refused


@pytest.mark.parametrize(
    ("confined", "other", "refused"), [(0, 60, False), (60, 60, True), (60, 0, True)]
)
def test_an_amount_keeps_its_exception(confined, other, refused):
    cases = _pair("2021", "supplement", (50, 0))
    second = f"if {CONFINED}: {confined} else: {other}"
    rules = {"supplement": _versions(f"if {CONFINED}: 0 else: 50", second)}
    assert bool(pair_finding(LAW, rules, cases)) is refused
    # The same amounts as parameters of a rule that has one version.
    rules = {
        "confined_amount": _versions("0", str(confined)),
        "other_amount": _versions("50", str(other)),
        "supplement": f"if {CONFINED}: confined_amount else: other_amount",
    }
    assert bool(pair_finding(LAW, rules, cases)) is refused


LIMIT = "The supplement is $50, except that it is zero if the income exceeds $1,000."


@pytest.mark.parametrize(
    ("second", "refused"),
    [
        ("if income > 1200: 0 else: 60", False),
        ("if 1200 < income: 0 else: 60", False),
        ("if 1000 < assets: 0 else: 50", True),
        ("if income > assets: 0 else: 50", True),
        ("if income > 1200: 50 else: 0", True),
    ],
)
def test_a_new_limit_keeps_the_pair_at_the_old_limit(second, refused):
    rules = {"supplement": _versions("if income > 1000: 0 else: 50", second, LIMIT)}
    cases = [
        ("2021", {"income": income, "assets": 9000}, {"supplement": amount})
        for income, amount in ((1000, 50), (1001, 0))
    ]
    assert bool(pair_finding(LIMIT, rules, cases)) is refused


INCOME = "Every household is eligible unless its gross income exceeds the income limit."
OVER = "gross_income_exceeds_limit"
YEARS = [("2026-01-01", "1300", INCOME), ("2027-01-01", "1500", INCOME)]


@pytest.mark.parametrize(
    ("helper", "last"),
    [
        ("gross_income > income_limit", None),
        ("gross_income > base * 1.3", None),
        ("gross_income > 1.3 * base", None),
        ("gross_income > worked_out_limit", None),
        ("gross_income > 1300", "gross_income > 1500"),
    ],
)
@pytest.mark.parametrize("money", [False, True])
def test_next_years_limit_leaves_the_pair_of_this_year(helper, last, money):
    """The pair switches a yes-or-no helper, which reads the limit."""

    result = f"if {OVER}: 0 else: 50" if money else f"not {OVER}"
    versions = [("2026-01-01", helper, INCOME)]
    versions += [("2027-01-01", last, INCOME)] if last else []
    rules = {
        "income_limit": YEARS,
        "base": [("2026-01-01", "1000", INCOME), ("2027-01-01", "1100", INCOME)],
        "worked_out_limit": "base * 1.3",
        OVER: versions,
        "eligible": [("2026-01-01", result, INCOME)],
    }
    cases = [
        ("2026", {"gross_income": n}, {OVER: n > 1300, "worked_out_limit": 1300, "eligible": v})
        for n, v in (((1300, 50), (1301, 0)) if money else ((1300, True), (1301, False)))
    ]  # fmt: skip
    assert pair_finding(INCOME, rules, cases) is None
    # The exception dropped next year.
    rules["eligible"].append(("2027-01-01", "50" if money else "true", INCOME))
    assert pair_finding(INCOME, rules, cases)


@pytest.mark.parametrize(
    ("second", "helper", "refused"),
    [(60, "card", False), (0, "card", True), (60, f"card and {CONFINED}", True)],
)
def test_a_helper_beside_an_import_keeps_its_asserted_value(second, helper, refused):
    provider = json.dumps(
        {
            "format": "rulespec/v1",
            "inputs": [{"name": "issued"}],
            "rules": [
                {
                    "name": "card",
                    "kind": "derived",
                    "dtype": "Judgment",
                    "versions": [{"formula": "issued"}],
                }
            ],
        }
    )
    digest = "sha256:" + hashlib.sha256(provider.encode()).hexdigest()
    imported = {"target": "us:statutes/7/9998#card", "output": "card", "hash": digest}
    result = f"if holds_card and not {CONFINED}: {{}} else: 0"
    rules = {
        "holds_card": _versions("card", helper),
        "supplement": _versions(result.format(50), result.format(second)),
    }
    cases = [
        (day, {"us:statutes/7/9998#input.issued": True, **facts}, {**out, "holds_card": True})
        for day, facts, out in _pair("2021", "supplement", (50, 0))
    ]  # fmt: skip
    finding = pair_finding(
        LAW,
        rules,
        cases,
        imports={"holds_card": [imported]},
        context={"us:statutes/7/9998": provider},
    )
    assert bool(finding) is refused


def test_the_finding_names_a_fact_that_the_cases_do_not_state():
    second = f"if {CONFINED}: false else: is_resident and holds_permit"
    finding = pair_finding(LAW, {"entitled": _versions(RIGHT, second)}, _pair("2021"))
    assert "`entitled` reads `holds_permit`, which the cases don't state" in finding


def test_the_last_period_of_a_clause():
    atoms = [
        {
            "path": f"versions[{index}].formula",
            "source": {"corpus_citation_path": "us/x", "excerpt": quote},
        }
        for index, quote in enumerate((CHANGE, f"Heading. {LAW}", LAW))
    ]
    starts = ("2026-01-01", "2024-01-01", "2020-01-01")
    rule = {
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": start, "formula": "x"} for start in starts],
    }
    # Listed out of order; the last one quotes another sentence.
    assert pair_version._last_period(rule, LAW) == ("2024-01-01", "2026-01-01")
    rule["versions"][1]["effective_to"] = "2025-06-30"
    assert pair_version._last_period(rule, LAW) == ("2024-01-01", "2025-06-30")


@pytest.mark.parametrize(
    ("second", "day", "law", "kept"),
    [
        ("age >= 65", "2021", "", True),
        ("age >= 67", "2021", "", True),
        ("true", "2021", "", False),
        ("true", "2026", "", True),
        ("true", "2025", "Through 2025, ", True),
        # The same birth date has another age then, so only the same words count.
        ("not age < 65", "2021", "", False),
    ],
)
def test_a_pair_on_a_birthday(second, day, law, kept):
    witness = SimpleNamespace(rule_name="old", calendar_attainment_age=65)
    rules = {"old": {"versions": [{"effective_from": s, "formula": f} for s, f in (("2020-01-01", "age >= 65"), (SECOND, second))]}}  # fmt: skip
    pair = [{"period": day, "input": {"age": age}} for age in (64, 65)]
    ended = pair_version._ended_since(witness, pair, law, rules, {})
    assert (ended is None) is kept


def test_a_result_that_can_not_be_worked_out_needs_the_same_words():
    witness = SimpleNamespace(rule_name="old", calendar_attainment_age=None)
    pair = [{"period": "2021", "input": {"barred": value}} for value in (False, True)]
    for second, kept in (("open_value and not barred", True), ("open_value", False)):
        formulas = (("2020-01-01", "open_value and not barred"), (SECOND, second))
        versions = [{"effective_from": s, "formula": f} for s, f in formulas]
        rules = {"old": {"versions": versions}}
        assert (pair_version._ended_since(witness, pair, "", rules, {}) is None) is kept


@pytest.mark.parametrize(
    ("first", "second"),
    [("income > cap", "income > 1200"), ("cap < income", "1200 < income"), ("income > 1000", "cap < income")],
)  # fmt: skip
def test_a_limit_may_move_into_or_out_of_a_parameter(first, second):
    versions = [f"if {condition}: 0 else: 50" for condition in (first, second)]
    rules = {
        "cap": _versions("1000", "1200", LIMIT),
        "supplement": _versions(*versions, LIMIT),
    }
    cases = [
        ("2021", {"income": income}, {"supplement": amount})
        for income, amount in ((1000, 50), (1001, 0))
    ]
    assert pair_finding(LIMIT, rules, cases) is None


@pytest.mark.parametrize(("age", "kept"), [(65, True), (None, False)])
def test_both_cases_can_have_the_birthday_before_the_last_version(
    monkeypatch, age, kept
):
    """Read on the later day, the old birth dates would no longer differ."""

    effects = iter(("none", "rises"))
    monkeypatch.setattr(pair_version, "_effect", lambda *_: next(effects))
    witness = SimpleNamespace(rule_name="old", calendar_attainment_age=age)
    formula = "period_start >= day_of_birthday"
    versions = [
        {"effective_from": s, "formula": formula} for s in ("2020-01-01", SECOND)
    ]
    pair = [
        {"period": "2021-01-01", "input": {"day_of_birthday": date(year, 6, 1)}}
        for year in (2021, 2020)
    ]
    rules = {"old": {"name": "old", "versions": versions}}
    ended = pair_version._ended_since(witness, pair, "", rules, {})
    assert ended == (None if kept else (SECOND, []))


@pytest.mark.parametrize("later_pair", [False, True])
def test_penalty_amount_falls_to_zero(later_pair):
    law = (
        "A penalty of $695 is imposed for the year. No penalty is imposed if "
        "the person is a member of a recognized religious sect."
    )
    member = "is_member_of_recognized_religious_sect"
    formula = f"if {member}: 0 else: penalty_amount"
    rules = {"penalty_amount": _versions("695", "0", law), "penalty": formula}
    cases = [
        ("2021", {member: False}, {"penalty": 695}),
        ("2021", {member: True}, {"penalty": 0}),
    ]
    if later_pair:
        cases.extend(("2027", {member: flag}, {"penalty": 0}) for flag in (False, True))
    assert pair_finding(law, rules, cases) is None
    for wrong in ("penalty_amount", f"if {member}: penalty_amount else: 0"):
        rules["penalty"] = _versions(formula, wrong, law)
        assert pair_finding(law, rules, cases)


@pytest.mark.parametrize("judgment", [False, True])
def test_programme_closes(judgment):
    condition = f"programme_open and not {CONFINED}"
    formula = condition if judgment else f"if {condition}: 50 else: 0"
    rules = {"programme_open": _versions("true", "false"), "entitled": formula}
    cases = _pair("2021", values=(True, False) if judgment else (50, 0))
    assert pair_finding(LAW, rules, cases) is None
    for wrong in ("programme_open", f"programme_open and {CONFINED}"):
        second = wrong if judgment else f"if {wrong}: 50 else: 0"
        rules["entitled"] = _versions(formula, second)
        assert pair_finding(LAW, rules, cases)


@pytest.mark.parametrize(
    "limit",
    [
        "max(base_amount, regional_amount)",
        "max(regional_amount, base_amount)",
        "min(base_amount + 400, regional_amount)",
    ],
)
def test_both_arguments_of_a_limit_keep_their_old_amounts(limit):
    choice = "greater" if limit.startswith("max") else "smaller"
    law = INCOME.replace(
        "income limit", f"{choice} of the base amount and the regional amount"
    )
    rules = {
        "base_amount": _versions("1000", "1100", law),
        "regional_amount": _versions("1300", "1500", law),
        OVER: f"gross_income > {limit}",
        "eligible": f"not {OVER}",
    }
    cases = [
        ("2021", {"gross_income": n}, {OVER: n > 1300, "eligible": n <= 1300})
        for n in (1300, 1301)
    ]
    assert pair_finding(law, rules, cases) is None
    for wrong in ("true", OVER):
        rules["eligible"] = _versions(f"not {OVER}", wrong, law)
        assert pair_finding(law, rules, cases)


def test_a_compared_switch_is_still_treated_as_a_limit():
    rules = {
        "bar_in_force": _versions("1", "0"),
        "supplement": f"if bar_in_force == 1 and {CONFINED}: 0 else: 50",
    }
    cases = _pair("2021", "supplement", (50, 0))
    assert pair_finding(LAW, rules, cases) is None
    rules["bar_in_force"] = _versions("true", "false")
    rules["supplement"] = f"if bar_in_force and {CONFINED}: 0 else: 50"
    assert pair_finding(LAW, rules, cases)


@pytest.mark.parametrize("factor", [False, True])
def test_changed_literals_in_a_calculated_limit_need_a_new_pair(factor):
    rules = {"eligible": f"not {OVER}"}
    if factor:
        rules["base"] = _versions("1000", "1100", INCOME)
        rules[OVER] = _versions(
            "gross_income > base * 1.3", "gross_income > base * 1.35", INCOME
        )
    else:
        rules["income_limit"] = _versions(
            "1000 + 300 * extra_members", "1100 + 400 * extra_members", INCOME
        )
        rules[OVER] = "gross_income > income_limit"
    cases = [
        (
            "2021",
            {"gross_income": n, "extra_members": 1},
            {
                OVER: n > 1300,
                "eligible": n <= 1300,
                **({} if factor else {"income_limit": 1300}),
            },
        )
        for n in (1300, 1301)
    ]
    assert SECOND in pair_finding(INCOME, rules, cases)


@pytest.mark.parametrize("judgment", [False, True])
def test_a_parameter_that_switches_the_exception_off_behind_a_zero(judgment):
    """Only for these two cases are both later results zero or false."""
    if judgment:
        first = f"(lives_here or open_abroad) and not (bar and {CONFINED})"
        facts, values = {"lives_here": False}, (True, False)
        other = {"open_abroad": _versions("true", "false")}
    else:
        first = f"if bar and {CONFINED}: 0 else: max(0, a - wages * 0.4)"
        facts, values = {"wages": 1000}, (100, 0)
        other = {"a": _versions("500", "300")}
    cases = [
        (day, {**facts, CONFINED: known[CONFINED]}, out)
        for day, known, out in _pair("2021", values=values)
    ]
    rules = {**other, "bar": _versions("true", "false"), "entitled": first}
    assert SECOND in pair_finding(LAW, rules, cases)
    rules["bar"] = "true"
    assert pair_finding(LAW, rules, cases) is None


@pytest.mark.parametrize(
    ("amount", "facts", "before"),
    [
        ("a + b", {}, 80),
        ("a * b", {}, 1500),
        ("max(0, a - wages * 0.4)", {"wages": 100}, 10),
    ],
)
def test_amounts_that_fall_to_zero_together_keep_the_pair(amount, facts, before):
    rules = {
        "a": _versions("50", "0"),
        "b": _versions("30", "0"),
        "supplement": f"if {CONFINED}: 0 else: {amount}",
    }
    cases = [
        (day, {**facts, CONFINED: known[CONFINED]}, out)
        for day, known, out in _pair("2021", "supplement", (before, 0))
    ]
    assert pair_finding(LAW, rules, cases) is None


@pytest.mark.parametrize(
    ("old", "new"), [("1000", "1200"), ("cap", "cap"), ("worked_out", "worked_out")]
)
def test_a_limit_may_rise_on_the_day_the_amount_falls_to_zero(old, new):
    first, second = (f"if income > {n}: 0 else: amount" for n in (old, new))
    rules = {
        "cap": _versions("1000", "1200", LIMIT),
        "half": _versions("500", "600", LIMIT),
        "worked_out": "half * 2",
        "amount": _versions("50", "0", LIMIT),
        "supplement": _versions(first, second, LIMIT),
    }
    cases = [
        ("2021", {"income": income}, {"worked_out": 1000, "supplement": value})
        for income, value in ((1000, 50), (1001, 0))
    ]
    assert pair_finding(LIMIT, rules, cases) is None


@pytest.mark.parametrize(
    ("first", "second", "a"),
    [("0", "0", "50"), ("0", f"if {CONFINED}: 0 else: 0", "50"), ("20", None, "20")],
)
def test_the_finding_says_that_no_pair_shows_two_equal_amounts(first, second, a):
    formula = f"if {CONFINED}: {first} else: a"
    rules = {
        "a": _versions("50", a),
        "supplement": _versions(formula, second or formula),
    }
    cases = _pair("2021", "supplement", (50, int(first)))
    cases += _pair("2027", "supplement", (int(first), int(first)))
    finding = pair_finding(LAW, rules, cases)
    assert "add a pair on or after that day. No pair can show two amounts" in finding
    assert "put it into a parameter" in finding


def test_an_amount_that_crosses_the_other_needs_a_later_pair():
    rules = {
        "a": _versions("50", "10"),
        "supplement": f"if {CONFINED}: 20 else: a",
    }
    cases = _pair("2021", "supplement", (50, 20))
    assert SECOND in pair_finding(LAW, rules, cases)
    cases += _pair("2027", "supplement", (10, 20))
    assert pair_finding(LAW, rules, cases) is None


def test_the_finding_on_a_yes_or_no_says_nothing_about_amounts():
    rules = {"entitled": _versions(RIGHT, "is_resident")}
    assert "amount" not in pair_finding(LAW, rules, _pair("2021"))
