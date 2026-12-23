"""A list of a formula's items that takes one of them from another section.

The provisions, modules and cases are made up, in the words of a New Zealand Act.
"""

import contextlib
import datetime
import math
import re
import time
import types

import pytest
import yaml

from axiom_encode.harness import formula_references as fr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
)

NZ = "nz/statute/act/public/1999/0042/section/ke-1"
ACT = "nz:statutes/act/public/1999/0042/section/"
OUTPUT = "tests/formula-branch-unwitnessed"
FORMULA_CLAUSE, LIST_CLAUSE = (OUTPUT, 2), (OUTPUT, 3)

FORMULA = "(prescribed amount − net kite income − gifts) × weekly periods ÷ 52"
ITEM = (
    "net kite income is the net kite income, calculated using the formula in section "
    "KE 3"
)
PERSONS = (
    ", for a relationship period containing the entitlement period, of—\ni\n"
    "the person; or\nii\nthe person and their partner"
)
PRESCRIBED = "prescribed amount is $36,000"
GIFTS = "gifts is the value of the kites that the person gave away"


def section(formula=FORMULA, item=ITEM + PERSONS, before=PRESCRIBED, after=GIFTS):
    return (
        "Kite credit\n1\n"
        "A person who qualifies under section KC 3 is entitled to a kite credit equal "
        "to an amount calculated using the formula in subsection (2).\n"
        f"Formula\n2\nThe formula is—\n{formula}.\n"
        "Definition of items in formula\n3\nIn the formula,—\n"
        f"a\n{before}:\nb\n{item}:\nc\n{after}:\nd\n"
        "weekly periods is the number of whole weeks in the entitlement period.\n"
    )


TEXT = section()
CREDIT = "if person_qualifies: formula_amount else: 0"


def amount(rest="prescribed_amount - net_kite_income - gifts", low="net_kite_income"):
    """The formula, which gives no credit once the income is too high."""
    share = f"({rest}) * weekly_periods / weeks_in_year"
    return f"if {low} < prescribed_amount: {share} else: 0"


GIVEN = [
    dict(net_kite_income=income, gifts=10, weekly_periods=weeks, person_qualifies=met)
    for income, weeks, met in [
        (20000, 26, True),
        (9000, 13, True),
        (40000, 26, True),
        (20000, 26, False),
    ]
]
EITHER_INCOME = [
    dict(
        {key: value for key, value in given.items() if key != "net_kite_income"},
        net_kite_income_of_person=given["net_kite_income"],
        net_kite_income_of_couple=given["net_kite_income"] + 500,
        has_partner=bool(place),
    )
    for place, given in enumerate(GIVEN)
]


def work_out(formula, values):
    formula = re.sub(r"^if (.+?): (.+) else: (.+)$", r"(\2) if \1 else \3", formula)
    return eval(formula, {"ceil": math.ceil, "max": max, "min": min}, values)


def without(name, given=GIVEN):
    return [{key: case[key] for key in case if key != name} for case in given]


def amount_rule(name, kind, dtype, formula, atoms):
    rule = dict(
        name=name,
        kind=kind,
        dtype=dtype,
        source="Kites Act 1999, section KE 1",
        metadata=dict(proof=dict(atoms=atoms)),
        versions=[dict(effective_from="2026-04-01", formula=formula)],
    )
    if dtype == "Money":
        rule["unit"] = "NZD"
    if kind == "derived":
        rule.update(entity="Person", period="Year")
    return rule


def build(rules, given=GIVEN, *, text=TEXT, imports=None, constants=None, answers=None):
    """A module, its cases and the publisher's marks of the text.

    ``rules`` maps each output to its formula, or to a formula and its quotes. By
    default the first one quotes subsections (2) and (3), and the last one (1).
    ``imports`` maps a name to its module and to the value for the results, and
    ``answers`` a local rule for a yes or no to its formula.
    """

    credit, printed, items = (
        re.search(pattern, text, re.DOTALL)[0]
        for pattern in (
            r"A person who.*?\.(?=\n)",
            r"The formula\b.*?\.(?=\n)",
            r"In the formula,.*?(?=;|:\nc\n)",
        )
    )
    rules = {
        name: formula if isinstance(formula, tuple) else (formula, None)
        for name, formula in rules.items()
    }
    first, last = next(iter(rules)), next(reversed(rules))
    imports, answers = imports or {}, answers or {}
    rules = {name: (formula, []) for name, formula in answers.items()} | rules
    constants = {"prescribed_amount": 36000, "weeks_in_year": 52} | (constants or {})
    read = set(re.findall(r"\w+", " ".join(formula for formula, _ in rules.values())))
    given = [{key: case[key] for key in case if key in read} for case in given]

    def quote(excerpt, kind="formula"):
        source = dict(corpus_citation_path=NZ, excerpt=excerpt)
        return dict(path="versions[0].formula", kind=kind, source=source)

    parameters = [
        amount_rule(
            name,
            "parameter",
            "Money" if name == "prescribed_amount" else "Count",
            str(value),
            [quote(words, "amount")]
            if (
                words := {
                    "prescribed_amount": PRESCRIBED,
                    "weeks_in_year": "weekly periods ÷ 52",
                }.get(name)
            )
            else [],
        )
        for name, value in constants.items()
    ]
    outputs = []
    for name, (formula, quotes) in rules.items():
        if quotes is None:
            quotes = [printed, items] * (name == first) + [credit] * (name == last)
        atoms = [quote(excerpt) for excerpt in quotes]
        for imported in imports.keys() & set(re.findall(r"\w+", formula)):
            target = f"{imports[imported][0]}#{imported}"
            proof = dict(target=target, output=imported, hash="sha256:" + "0" * 64)
            atoms.append({"path": "versions[0].formula", "kind": "import"})
            atoms[-1]["import"] = proof
        dtype = "Judgment" if name in answers else "Money"
        outputs.append(amount_rule(name, "derived", dtype, formula, atoms))
    module = dict(
        format="rulespec/v1",
        module=dict(source_verification=dict(corpus_citation_path=NZ)),
        units=[dict(name="NZD", kind="currency", minor_units=2)],
        imports=[f"{place}#{name}" for name, (place, _) in imports.items()],
        inputs=[
            dict(name=key, entity="Person", period="Year", dtype="Judgment")
            if isinstance(value, bool)
            else dict(name=key, entity="Person", period="Year", dtype="Count")
            if key == "weekly_periods" or isinstance(value, str)
            else dict(
                name=key, entity="Person", period="Year", dtype="Money", unit="NZD"
            )
            for key, value in given[0].items()
        ],
        rules=[*parameters, *outputs],
    )
    cases = []
    for number, inputs in enumerate(given):
        values = (
            constants | inputs | {name: value for name, (_, value) in imports.items()}
        )
        while missing := [name for name in rules if name not in values]:
            for name in missing:
                with contextlib.suppress(NameError):
                    values[name] = work_out(rules[name][0], values)
        cases.append(
            dict(
                name=f"case {number}",
                period=dict(
                    period_kind="tax_year", start="2026-04-01", end="2027-03-31"
                ),
                input={f"{ACT}ke-1#input.{key}": inputs[key] for key in inputs},
                output={
                    f"{ACT}ke-1#{name}": ["not_holds", "holds"][values[name]]
                    if name in answers
                    else values[name]
                    for name in rules
                },
            )
        )
    marks = sorted(
        [match.start(), match.end(), kind]
        for kind, pattern in [
            ("label", r"(?m)^(?:\d+|[a-z]|ii)(?=\n)"),
            ("citation", r"sections? K[CE] \d"),
        ]
        for match in re.finditer(pattern, text)
    )
    return yaml.safe_dump(module, allow_unicode=True, sort_keys=False), cases, marks


def analyse(*arguments, text=TEXT, **options):
    return check(*build(*arguments, text=text, **options), text=text)


def check(module, cases, marks, text=TEXT):
    return sc.analyze_complete_source_unit(
        module,
        text,
        corpus_citation_path=NZ,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        publisher_spans=parse_publisher_spans(marks, body=text, citation_path=NZ),
    ).issues


def named(issues):
    """The check and the clause of each finding."""

    return {
        (
            str(getattr(issue, "check", None)).removeprefix("complete-source-unit:"),
            int(clause[1])
            if (clause := re.search(r"formula clause (\d+)", issue))
            else None,
        )
        for issue in issues
    }


def found(*arguments, **options):
    return named(analyse(*arguments, **options))


def draft(text=TEXT, formula=None, **options):
    """The findings of a module with a rule for the formula and one for the credit."""

    rules = {"formula_amount": formula or amount(), "kite_credit": CREDIT}
    return found(rules, text=text, **options)


def excerpts(text, *patterns):
    return [re.search(pattern, text, re.DOTALL)[0] for pattern in patterns]


def test_a_right_rule_shows_the_list():
    # On main, the list in subsection (3) asks for a test of its own.
    assert draft() == set()


@pytest.mark.parametrize(
    "formula",
    [
        "max(0, prescribed_amount - net_kite_income - gifts) * weekly_periods "
        "/ weeks_in_year",
        "if person_qualifies: (prescribed_amount - gifts - net_kite_income) "
        "/ weeks_in_year * weekly_periods else: 0",
        "if share_of_year > 0: max(0, left_over) * share_of_year else: 0",
    ],
)
def test_the_rule_can_be_written_in_other_ways(formula):
    rules = {
        "formula_amount": formula,
        "left_over": ("prescribed_amount - net_kite_income - gifts", []),
        "share_of_year": ("weekly_periods / weeks_in_year", []),
        "kite_credit": CREDIT,
    }
    if "left_over" not in formula:
        del rules["left_over"], rules["share_of_year"]
    assert found(rules) == set()


@pytest.mark.parametrize(
    "sign, expected", [("/", set()), ("*", {FORMULA_CLAUSE, LIST_CLAUSE})]
)
def test_a_rule_that_picks_the_item_may_quote_the_list(sign, expected):
    # On main, a rule that quotes the list must use its $36,000 itself.
    pick = "if has_partner: net_kite_income_of_couple else: net_kite_income_of_person"
    formula = (
        "(prescribed_amount - picked - gifts) * weekly_periods "
        + sign
        + " weeks_in_year"
    )
    listed, printed = excerpts(
        TEXT, r"In the formula,.*?KE 3", r"The formula is.*?52\."
    )
    rules = {
        "picked": (pick, [listed]),
        "formula_amount": (formula, [printed]),
        "kite_credit": CREDIT,
    }
    assert found(rules, EITHER_INCOME) == expected


# Each of these gives something other than the printed formula. The formula's own
# demand can't tell one subtraction from two, so without an `if` they pass.
WRONG = {
    "left out": "prescribed_amount - gifts",
    "a label's number": "prescribed_amount - gifts - 2",
    "another printed number": "prescribed_amount - gifts - weeks_in_year",
    "a made-up constant": "prescribed_amount - gifts - net_kite_income_assumed",
    "an input with another name": "prescribed_amount - gifts - net_income",
    "no effect": "prescribed_amount - gifts - net_kite_income * 0",
    "limited": "prescribed_amount - gifts - min(net_kite_income, top_income)",
    "the lesser of two": "prescribed_amount - gifts - min(net_kite_income, "
    "net_kite_income_of_partner)",
    "the lesser of another and an amount": "prescribed_amount - net_kite_income - "
    "min(gifts, top_income)",
    "added": "prescribed_amount + net_kite_income - gifts",
    "turned round": "net_kite_income - prescribed_amount - gifts",
    "used twice": "prescribed_amount - net_kite_income - gifts - net_kite_income",
    "own amount only compared": "top_income - net_kite_income - gifts",
    "own amount as an input": "prescribed_amount_given - net_kite_income - gifts",
    "another item left out": "prescribed_amount - net_kite_income",
    "another item by another name": "prescribed_amount - net_kite_income - bonus",
    "an extra amount": "prescribed_amount - net_kite_income - gifts - bonus",
}


@pytest.mark.parametrize("rest", WRONG.values(), ids=WRONG)
def test_a_wrong_formula_stays_refused(rest):
    others = dict(
        net_income=300,
        net_kite_income_of_partner=50000,
        top_income=50000,
        prescribed_amount_given=36000,
        bonus=0,
    )
    constants = {"net_kite_income_assumed": 20000} if "assumed" in rest else {}
    findings = draft(
        formula=amount(rest),
        given=[inputs | others for inputs in GIVEN],
        constants=constants,
    )
    assert LIST_CLAUSE in findings


@pytest.mark.parametrize(
    "formula, incomes",
    [
        (
            "if net_kite_income < prescribed_amount: prescribed_amount - "
            "net_kite_income - gifts * weekly_periods / weeks_in_year else: 0",
            (20000, 9000),
        ),
        (
            "if net_kite_income == 0: (prescribed_amount - gifts) * weekly_periods "
            "/ weeks_in_year else: 0",
            (0, 9000),
        ),
        (
            "if net_kite_income > 19999: (prescribed_amount - gifts - 20000) "
            "* weekly_periods / weeks_in_year else: 0",
            (20000, 9000),
        ),
        (
            "if weekly_periods > 25: (prescribed_amount - net_kite_income - gifts) "
            "* weekly_periods / weeks_in_year else: 0",
            (20000, 9000),
        ),
        *(
            (
                "if weekly_periods < weeks_in_year: (prescribed_amount - "
                "net_kite_income - gifts) * weekly_periods / weeks_in_year else: 0",
                incomes,
            )
            for incomes in [(20000, 9000, 40000), (40000,)]
        ),
        *(
            (
                "if net_kite_income + gifts < prescribed_amount: (prescribed_amount - "
                f"net_kite_income - min(gifts, {weeks})) * weekly_periods / {weeks} "
                "else: 0",
                (20000,),
            )
            for weeks in ("weeks_in_year", "52")
        ),
        (
            "if person_qualifies: ceil((prescribed_amount - net_kite_income - gifts) "
            "* weekly_periods / weeks_in_year) else: 0",
            (20000,),
        ),
    ],
    ids=[
        "no brackets",
        "only compared with zero",
        "only compared",
        "zero for a short time",
        "zero for a full year",
        "the same, with a case below zero only",
        "limited by a constant",
        "limited by a number",
        "rounded up",
    ],
)
def test_a_wrong_formula_that_fits_one_case_stays_refused(formula, incomes):
    given = [
        dict(inputs, net_kite_income=income)
        for income in incomes
        for inputs in (GIVEN[0], GIVEN[3])
    ]
    assert LIST_CLAUSE in draft(formula=formula, given=given)


# A rule for the income that the formula takes. It is right in the only case that
# gives a credit, and wrong with other answers or amounts.
HIDDEN = {
    "an answer that no case gives": "if has_partner: 0 else: net_kite_income",
    "two answers": "if has_partner and has_child: 0 else: net_kite_income",
    "an amount that no case has": "if net_kite_income > 30000: 0 else: net_kite_income",
    "an answer and an amount": "if has_partner: max(net_kite_income, gifts) "
    "else: net_kite_income",
    "a floor after an answer": "if has_partner: net_kite_income + "
    "net_kite_income_of_couple else: net_kite_income",
    "a floor after an amount": "if prizes > gifts: net_kite_income else: "
    "net_kite_income + net_kite_income_of_couple",
    "an amount that is zero": "if weekly_periods > 20: net_kite_income else: "
    "net_kite_income + debts",
    "the lesser of two": "min(net_kite_income, net_kite_income_of_couple)",
    "the greater of two": "max(net_kite_income, net_kite_income_of_couple)",
    "an amount just above another": "if net_kite_income > weeks_in_year * 400: "
    "max(net_kite_income, net_kite_income_of_couple) else: net_kite_income_of_couple",
    "an amount below the others": "if net_kite_income < gifts: 0 else: net_kite_income",
    "an amount above the others": "if net_kite_income > weeks_in_year * 1000: 0 "
    "else: net_kite_income",
}
ONE_CREDIT = [
    dict(
        inputs,
        net_kite_income_of_couple=25000,
        prizes=500,
        debts=0,
        has_partner=False,
        has_child=False,
    )
    for inputs in (GIVEN[0], GIVEN[3])
]
FLOOR = "max(0, prescribed_amount - {} - gifts) * weekly_periods / weeks_in_year"


@pytest.mark.parametrize("used", HIDDEN.values(), ids=HIDDEN)
def test_a_rule_must_be_right_with_other_answers_and_amounts(used):
    rules = {
        "formula_amount": f"if person_qualifies: {FLOOR.format('used')} else: 0",
        "used": (used, []),
        "kite_credit": CREDIT,
    }
    assert found(rules, ONE_CREDIT) == {LIST_CLAUSE}


# Right in every case of GIVEN, and wrong for one ordinary value of one input.
ONE_VALUE = {
    "one count": "if children == 4: gifts else: net_kite_income",
    "one year": "if claim_year == 2025: 0 else: net_kite_income",
    "none": "if children == 0: 0 else: net_kite_income",
    "one below a number": "if children < 1: 0 else: net_kite_income",
    "a text": "if kind == 'couple': 0 else: net_kite_income",
    "any other text": "if kind == 'single': net_kite_income else: 0",
    "no income": "if net_kite_income == 0: bonus else: net_kite_income",
    "a loss": "max(net_kite_income, 0)",
    "a share of an amount": "if net_kite_income > prescribed_amount * share: "
    "net_kite_income + bonus else: net_kite_income",
    "a taper": "net_kite_income + max(0, net_kite_income - prescribed_amount * share)",
    "a taper with brackets": "net_kite_income + max ((net_kite_income - (bonus)) - "
    "prescribed_amount * share, 0)",
    # The larger of two hides from which amount the comparison turns.
    "a number": "if max(children, 60) == 70: 0 else: net_kite_income",
    "a constant": "if max(children, 60) == limit: 0 else: net_kite_income",
    "another amount": "if max(children, 20) == weekly_periods: 0 else: net_kite_income",
    "a sum": "if net_kite_income * weekly_periods + bonus == limit: 0 "
    "else: net_kite_income",
}


@pytest.mark.parametrize("used", ONE_VALUE.values(), ids=ONE_VALUE)
def test_a_rule_must_be_right_for_every_value_that_decides(used):
    rules = {
        "formula_amount": f"if person_qualifies: {FLOOR.format('used')} else: 0",
        "used": (used, []),
        "kite_credit": CREDIT,
    }
    more = dict(kind="single", children=1, bonus=500, claim_year=2026)
    given = [
        dict(inputs, net_kite_income=income, **more)
        for income in (9000, 12000)
        for inputs in (GIVEN[0], GIVEN[3])
    ]
    constants = {
        name: value
        for name, value in [("share", 0.5), ("limit", 390500)]
        if name in used
    }
    assert LIST_CLAUSE in found(rules, given, constants=constants)


def test_a_text_can_pick_the_item():
    pick = (
        "if kind == 'couple': net_kite_income_of_couple else: net_kite_income_of_person"
    )
    rules = {
        "formula_amount": f"if person_qualifies: {FLOOR.format('used')} else: 0",
        "used": (pick, []),
        "kite_credit": CREDIT,
    }
    given = [dict(inputs, kind="single") for inputs in EITHER_INCOME]
    assert found(rules, given) == set()


def test_a_date_that_can_decide_shows_nothing():
    formula = f"if claimed_on == period_start: 0 else: {FLOOR.format('gifts')}"
    formula = formula.replace("- gifts - gifts", "- net_kite_income - gifts")
    module, cases, marks = build(
        {"formula_amount": formula, "kite_credit": CREDIT},
        [dict(inputs, claimed_on=1, period_start=2) for inputs in GIVEN],
    )
    for case in cases:
        case["input"] = {
            key: datetime.date(2026, 5, 1) if key.endswith("claimed_on") else value
            for key, value in case["input"].items()
            if not key.endswith("period_start")
        }
    assert LIST_CLAUSE in named(check(module, cases, marks))


@pytest.mark.parametrize(
    "credit, expected",
    [
        ("prescribed_amount - gifts", {LIST_CLAUSE}),
        ("prescribed_amount - gifts - weeks_in_year", {LIST_CLAUSE}),
        ("prescribed_amount - net_kite_income - gifts", set()),
    ],
    ids=["item left out", "another number", "right"],
)
def test_a_right_rule_that_nothing_reads_does_not_count(credit, expected):
    share = f"({credit}) * weekly_periods / weeks_in_year"
    rules = {
        "formula_amount": amount(),
        "kite_credit": f"if person_qualifies: {share} else: 0",
    }
    assert found(rules, GIVEN[:2] + GIVEN[3:]) == expected


@pytest.mark.parametrize(
    "credit",
    [
        "if person_qualifies and has_low_income: formula_amount else: 0",
        "if person_qualifies: formula_amount + bonus else: 0",
        "if has_low_income: bonus else: 0",
    ],
    ids=["asks for the item", "adds to the result", "is another amount"],
)
def test_another_rule_can_do_something_else(credit):
    low = {"has_low_income": "net_kite_income < prescribed_amount"}
    rules = {"formula_amount": amount(), "kite_credit": credit}
    given = [dict(inputs, bonus=5) for inputs in GIVEN]
    answers = low if "low" in credit else {}
    assert LIST_CLAUSE not in found(rules, given, answers=answers)


@pytest.mark.parametrize(
    "extra, expected",
    [
        ("if weekly_periods > 0: formula_amount / weekly_periods else: 0", False),
        ("net_kite_income + formula_amount", False),
        ("gifts * 2", False),
        ("(prescribed_amount - gifts) * 2", True),
    ],
)
def test_a_rule_for_something_else_can_use_an_operand(extra, expected):
    rules = {
        "formula_amount": amount(),
        "extra_amount": (extra, []),
        "kite_credit": CREDIT,
    }
    assert (LIST_CLAUSE in found(rules)) == expected


@pytest.mark.parametrize(
    "words",
    [
        "calculated using the formula in subsection (2)",
        "calculated using the formula below",
        "calculated under subsection (2)",
        "determined under subsection (2)",
    ],
)
@pytest.mark.parametrize(
    "credit, expected",
    [
        ("formula_amount", False),
        ("prescribed_amount", True),
        ("formula_amount - gifts", True),
        ("formula_amount * weekly_periods / weeks_in_year", True),
    ],
)
def test_a_credit_with_one_operand_of_its_own_is_refused(words, credit, expected):
    text = TEXT.replace("calculated using the formula in subsection (2)", words)
    rules = {
        "formula_amount": amount(),
        "kite_credit": f"if person_qualifies: {credit} else: 0",
    }
    assert (LIST_CLAUSE in found(rules, text=text)) == expected


INSTALMENT = (
    "The instalment is calculated using the formula—\nkite credit ÷ weekly periods."
)
DUTY = "The gift duty is twice the gifts, calculated under subsection (5)."


@pytest.mark.parametrize(
    "quote, expected",
    [
        (INSTALMENT, False),
        (DUTY, False),
        (r"In the formula,.*?KE 3", False),
        (r"The formula is.*?52\.", True),
        (r"A person who.*?\.(?=\n)", True),
    ],
    ids=["another formula", "another subsection", "the list", "the formula", "(1)"],
)
def test_the_quote_tells_what_a_rule_is_for(quote, expected):
    text = f"{TEXT}Later\n4\n{INSTALMENT}\n{DUTY}\n"
    if quote not in text:
        [quote] = excerpts(text, quote)
    printed, listed = (
        sc.SourceStructureBranch(
            (), "formula-clause", "", words, text.index(words), text.index(words) + 60
        )
        for words in excerpts(text, r"The formula is.*?52\.", r"In the formula,.*?KE 3")
    )
    bound = {printed: {"extra"} if quote == printed.text else set(), listed: set()}
    explained = types.SimpleNamespace(clause=printed)
    rule = amount_rule(
        "extra", "derived", "Money", "gifts * 2", [dict(source=dict(excerpt=quote))]
    )
    found = fr._for_the_formula(explained, listed, bound, {"extra": rule}, text)
    assert found == ({"extra"} if expected else set())


def test_an_amount_can_divide():
    text = section(
        "(prescribed amount − net kite income) × weekly periods ÷ kite years",
        after="kite years is the number of years for which the person has kites",
    )
    share = "(prescribed_amount - net_kite_income) * weekly_periods / kite_years"
    formula = f"if person_qualifies and kite_years > 0: {share} else: 0"
    given = [dict(inputs, kite_years=4) for inputs in GIVEN]
    assert LIST_CLAUSE not in draft(text, formula, given=given)


def test_each_choice_of_names_counts_as_a_try(monkeypatch):
    # 14 names for each of two operands give 196 choices for every run.
    calls = []
    printed = fr._Run.printed
    monkeypatch.setattr(
        fr._Run,
        "printed",
        lambda run, names: calls.append(names) or printed(run, names),
    )
    monkeypatch.setattr(fr, "_TRIES", 50)
    names = [f"{name}_{n}" for name in ("gifts", "net_kite_income") for n in range(14)]
    given = [
        dict(inputs, **{name: 100 + n for n, name in enumerate(names)})
        for inputs in (GIVEN[0], GIVEN[3])
    ]
    condition = " and ".join(f"{name} > 0" for name in names)
    share = FLOOR.format("net_kite_income_0").replace("- gifts", "- gifts_0")
    assert LIST_CLAUSE in draft(formula=f"if {condition}: {share} else: 0", given=given)
    assert 0 < len(calls) <= 50


def test_a_credit_can_ask_for_the_item_and_read_the_right_rule():
    rules = {
        "formula_amount": amount(),
        "kite_credit": "if person_qualifies and net_kite_income < prescribed_amount: "
        "formula_amount else: 0",
    }
    assert LIST_CLAUSE not in found(rules)


@pytest.mark.parametrize(
    "condition, used",
    [
        (
            "person_qualifies",
            "if has_partner: net_kite_income_of_couple else: net_kite_income",
        ),
        ("prizes > weeks_in_year", "net_kite_income"),
    ],
    ids=["too much income with another answer", "another amount"],
)
def test_a_rule_can_give_nothing_for_another_reason(condition, used):
    rules = {
        "formula_amount": f"if {condition}: {FLOOR.format('used')} else: 0",
        "used": (used, []),
        "kite_credit": CREDIT,
    }
    given = [dict(inputs, net_kite_income_of_couple=60000) for inputs in ONE_CREDIT]
    assert found(rules, given) == set()


@pytest.mark.parametrize(
    "more, expected",
    [([], set()), ([(9000, 13)], {LIST_CLAUSE}), ([(9000, 26)], {LIST_CLAUSE})],
    ids=["one case", "a wrong case", "a case that is close to a wrong one"],
)
def test_a_rule_must_be_right_in_every_case(more, expected):
    # Two amounts pick the wrong branch together, so the first case can't show it.
    rules = {
        "formula_amount": f"if person_qualifies: {FLOOR.format('used')} else: 0",
        "used": (
            "if net_kite_income < 10000 and weekly_periods < 20: gifts "
            "else: net_kite_income",
            [],
        ),
        "kite_credit": CREDIT,
    }
    more = [
        dict(GIVEN[0], net_kite_income=income, weekly_periods=weeks)
        for income, weeks in more
    ]
    assert found(rules, [GIVEN[0], *more]) == expected


QUALIFIES = " and ".join(f"section_{place}" for place in range(6))


@pytest.mark.parametrize(
    "answers, condition, expected",
    [
        (dict(qualifies=QUALIFIES), "qualifies", set()),
        (
            dict(partly=("weekly_periods < weeks_in_year")),
            "partly",
            {LIST_CLAUSE},
        ),
    ],
    ids=["one answer from six", "zero for a full year"],
)
def test_a_local_rule_can_give_the_answer(answers, condition, expected):
    rules = {
        "formula_amount": f"if {condition}: {FLOOR.format('net_kite_income')} else: 0",
        "kite_credit": CREDIT,
    }
    given = [
        inputs | {f"section_{place}": inputs["person_qualifies"] for place in range(6)}
        for inputs in GIVEN
    ]
    assert found(rules, given, answers=answers) == expected


@pytest.mark.parametrize("tries, expected", [(30, {LIST_CLAUSE}), (300, set())])
def test_a_rule_is_not_tried_for_ever(monkeypatch, tries, expected):
    monkeypatch.setattr(fr, "_TRIES", tries)
    assert draft() == expected


def test_a_rule_with_many_answers_is_refused_quickly():
    names = [f"has_kite_{place}" for place in range(30)]
    given = [dict(inputs, **dict.fromkeys(names, True)) for inputs in GIVEN[:2]]
    share = FLOOR.format("net_kite_income")
    start = time.perf_counter()
    findings = draft(formula=f"if {' and '.join(names)}: {share} else: 0", given=given)
    assert LIST_CLAUSE in findings
    assert time.perf_counter() - start < 10


@pytest.mark.parametrize("value", [math.nan, math.inf, 10**40])
def test_an_amount_that_the_runtime_refuses_shows_nothing(value):
    given = [dict(GIVEN[0], gifts=value), GIVEN[3]]
    assert LIST_CLAUSE in draft(given=given)


def test_an_item_that_a_rule_of_this_section_works_out_does_not_count():
    rules = {
        "formula_amount": amount(),
        "net_kite_income": ("kite_wages - kite_costs", []),
        "kite_credit": CREDIT,
    }
    given = [
        dict(inputs, kite_wages=inputs["net_kite_income"] + 5, kite_costs=5)
        for inputs in GIVEN
    ]
    assert found(rules, without("net_kite_income", given)) == {LIST_CLAUSE}


def test_a_case_without_inputs_shows_nothing():
    module, cases, marks = build({"formula_amount": amount(), "kite_credit": CREDIT})
    del cases[0]["input"]
    assert LIST_CLAUSE in named(check(module, cases, marks))


@pytest.mark.parametrize("later", ["prescribed_amount - gifts", None])
def test_a_formula_that_changes_over_time_stays_refused(later):
    module, cases, marks = build({"formula_amount": amount(), "kite_credit": CREDIT})
    module = yaml.safe_load(module)
    [rule] = [rule for rule in module["rules"] if rule["name"] == "formula_amount"]
    second = dict(
        effective_from="2027-04-01", formula=amount(later) if later else amount()
    )
    rule["versions"].append(second)
    for atom in list(rule["metadata"]["proof"]["atoms"]):
        atoms = rule["metadata"]["proof"]["atoms"]
        atoms.append(dict(atom, path="versions[1].formula"))
    issues = check(yaml.safe_dump(module, allow_unicode=True), cases, marks)
    assert (LIST_CLAUSE in named(issues)) == bool(later)


def test_a_rule_can_round_its_result():
    module, cases, marks = build({"formula_amount": amount(), "kite_credit": CREDIT})
    module = yaml.safe_load(module)
    for rule in module["rules"]:
        if rule["kind"] == "derived":
            rule["rounding"] = "half_up"
    for case in cases:
        case["output"] = {name: round(x, 2) for name, x in case["output"].items()}
    issues = check(yaml.safe_dump(module, allow_unicode=True), cases, marks)
    assert LIST_CLAUSE not in named(issues)


def test_a_made_up_number_is_also_ungrounded():
    rest = "prescribed_amount - 20000 - gifts"
    module, _cases, _marks = build({"formula_amount": amount(rest)})
    assert vp.find_ungrounded_numeric_issues(
        module, source_text=TEXT, source_citation_path=NZ
    ) == [
        "Ungrounded generated numeric literal: 20000 does not appear as a "
        "substantive numeric value in the source text."
    ]


@pytest.mark.parametrize(
    "rest, expected",
    [
        ("prescribed_amount - net_kite_income - gifts", set()),
        ("prescribed_amount - gifts", {LIST_CLAUSE}),
        ("top_income - net_kite_income - gifts", {LIST_CLAUSE}),
        ("prescribed_amount - net_kite_income", {LIST_CLAUSE}),
    ],
    ids=["right", "item left out", "own amount only compared", "gifts left out"],
)
def test_no_other_check_refuses_an_omission(real_engine, tmp_path, rest, expected):
    module, cases, marks = build(
        {"formula_amount": amount(rest), "kite_credit": CREDIT},
        [dict(inputs, top_income=40000) for inputs in GIVEN],
    )
    row = dict(citation_path=NZ, body=TEXT, metadata=dict(publisher_spans=marks))
    release = _write_test_corpus_release(tmp_path, [row])
    root = _canonical_rulespec_content_root(tmp_path, "nz")
    file = root / "statutes/act/public/1999/0042/section/ke-1.yaml"
    file.parent.mkdir(parents=True)
    file.write_text(module)
    file.with_name("ke-1.test.yaml").write_text(yaml.safe_dump(cases))
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=real_engine.root,
        local_corpus_release=release,
        enable_oracles=False,
        require_complete_source_unit=True,
    )
    with vp._authoritative_corpus_scope(release):
        result = pipeline._run_ci(file)
    assert named(result.issues) == expected
    assert result.passed == (not expected)


def test_an_input_that_is_no_amount_is_left_alone():
    given = [dict(inputs, net_kite_income_source="wages") for inputs in GIVEN]
    formula = amount().replace(
        "net_kite_income < prescribed_amount", "net_kite_income_source == 'wages'"
    )
    assert draft(formula=formula, given=given) == set()


def test_an_unquoted_item_is_refused_with_advice():
    [printed] = excerpts(TEXT, r"The formula is.*?52\.")
    rules = {"formula_amount": (amount(), [printed]), "kite_credit": CREDIT}
    [issue] = analyse(rules)
    assert named([issue]) == {("formula-output/branch-without-output", 3)}
    assert "takes `net kite income` from section KE 3" in issue


def test_the_second_way_is_only_for_what_is_missing(monkeypatch):
    # Without an `if`, main finds a case for the formula and another for the list.
    monkeypatch.setattr(fr, "shown", None)
    share = "(prescribed_amount - net_kite_income - gifts) * weekly_periods"
    assert draft(formula=f"{share} / weeks_in_year") == set()


IMPORTED = without("net_kite_income", [*GIVEN[:2], GIVEN[3]])
OTHER_ACT = "nz:statutes/act/public/1998/0042/section/ke-3"


@pytest.mark.parametrize(
    "module, expected",
    [
        (ACT + "ke-3", set()),
        (ACT + "ke-3/2", set()),
        (ACT + "ke-4", {LIST_CLAUSE}),
        (OTHER_ACT, {LIST_CLAUSE}),
    ],
)
def test_an_import_counts_only_from_the_cited_section(module, expected):
    formula = amount().replace(
        "net_kite_income < prescribed_amount", "person_qualifies"
    )
    imports = {"net_kite_income": (module, 20000)}
    assert draft(formula=formula, given=IMPORTED, imports=imports) == expected


def test_the_proof_does_not_say_where_an_import_comes_from():
    formula = amount().replace(
        "net_kite_income < prescribed_amount", "person_qualifies"
    )
    imports = {"net_kite_income": (ACT + "ke-3", 20000)}
    rules = {"formula_amount": formula, "kite_credit": CREDIT}
    module, cases, marks = build(rules, IMPORTED, imports=imports)
    old = f"imports:\n- {ACT}ke-3#"
    assert old in module
    module = module.replace(old, old.replace("ke-3", "ke-4"))
    assert LIST_CLAUSE in named(check(module, cases, marks))


@pytest.mark.parametrize(
    "section, citation_path, target, expected",
    [
        ("45", "us/statute/26/46", "us:statutes/26/45/a", True),
        ("26", "us/statute/26/46", "us:statutes/26/45", False),
        ("42", "us/statute/26/46", "us:statutes/42/45", False),
        ("273.9", "us/regulation/7/273/7", "us:regulations/7-cfr/273/9", True),
        ("273.9", "us/regulation/7/273/7", "us:regulations/7-cfr/273/10", False),
        ("3", "uk/statute/ukpga/2007/3/46", "uk:statutes/ukpga/2007/3/45", False),
        ("45", "uk/statute/ukpga/2007/3/46", "uk:statutes/ukpga/2007/3", False),
    ],
)
def test_the_section_of_an_import_is_read_in_its_place(
    section, citation_path, target, expected
):
    assert fr._is_from(section, target, citation_path) == expected


@pytest.mark.parametrize(
    "item",
    [
        "net kite income is calculated using the formula in section KE 3",
        "net kite income is the amount calculated under section KE 3(2)(b)",
        "net kite income means the person’s Kite Start net kite income for the tax "
        "year, as computed under section KE 3 (Meaning of net kite income), for the "
        "tax year",
    ],
)
def test_other_words_for_the_same_reference(item):
    assert draft(section(item=item)) == set()


@pytest.mark.parametrize(
    "item",
    [
        f"{ITEM}, less $500",
        f"{ITEM}, plus the prizes",
        f"{ITEM} divided by 2",
        f"{ITEM}, treating losses as zero",
        f"{ITEM}, for the tax year ignoring losses",
        f"{ITEM}, for the tax year annualised",
        f"{ITEM}, for the tax year before",
        f"{ITEM}, for each dependent child",
        f"{ITEM}, if positive",
        f"{ITEM} or, if less, the greatest prize",
        f"{ITEM} or KE 4",
        f"{ITEM}(2) or (3)",
        f"{ITEM} of the Kites Act 1980",
        f"{ITEM}\nignoring any losses",
        f"{ITEM}. Losses count as zero",
        f"{ITEM}. Only wages count",
        "net kite income is half the net kite income, calculated under section KE 3",
        "net kite income is the average net kite income, calculated under section KE 3",
        "net kite income is the total of each partner’s net kite income, calculated "
        "under section KE 3",
        "net kite income is the amount of losses calculated under section KE 3",
        "net kite income is the net kite income, calculated under sections KE 3 to KE 5",
        "net kite income is the net kite income, calculated under subsection (2)",
        "net kite income is the net kite income, calculated under section KE 1(5)",
        "net kite income is calculated using the formula in subsection (2)",
    ],
)
def test_a_changed_or_own_computation_stays_demanded(item):
    findings = draft(section(item=item))
    assert LIST_CLAUSE[1] in {clause for _check, clause in findings}
    assert read(f"b\n{item}:\nc\n{GIFTS}.\n") == ()


PERSON = PERSONS.partition(";")[0]


@pytest.mark.parametrize(
    "rest, demanded",
    [
        (PERSON + "; or\nii\ntheir partner, spouse, or de facto partner", False),
        (PERSON + "; or\nii\nthe person; or\niii\nthe person and partner", False),
        (PERSON + "; and\nii\nthe person’s partner", True),
        (PERSON + "; or\nii\nthe person and each dependent child", True),
        (PERSON + "; or\nii\nthe person and their partner, less $500", True),
        (PERSON + "; or\nii\nthe person, treating losses as zero", True),
        (PERSON + "; or\nii\nthe person; or\niii\nthe person, if in debt", True),
        (PERSON + ":\nii\nthe partner, ignoring losses", True),
        (PERSON + "; but losses count as zero", True),
        ("; but losses count as zero", True),
        (": provided that losses count as zero", True),
    ],
)
def test_the_rest_of_the_item_is_read_too(rest, demanded):
    text = section(item=ITEM + rest)
    printed, listed = excerpts(
        text, r"The formula is.*?52\.", r"In the formula,.*?KE 3"
    )
    rules = {"formula_amount": (amount(), [printed, listed]), "kite_credit": CREDIT}
    assert (LIST_CLAUSE in found(rules, text=text)) == demanded


def read(text, citation_path=NZ):
    """The items of a text that other sections work out."""
    clause = sc.SourceStructureBranch((), "formula-clause", "", text, 0, len(text))
    return fr.references(clause, text, citation_path)


@pytest.mark.parametrize(
    "gifts",
    [
        "gifts is the value of gifts, calculated using the formula in subsection (5)",
        "gifts is the total of the kites given away",
        "gifts is the difference between the kites made and the kites kept",
        "gifts is the number found by dividing the kites by the friends",
    ],
)
def test_an_operation_in_another_item_keeps_the_demand(gifts):
    assert LIST_CLAUSE in draft(section(before=f"{PRESCRIBED}:\naa\n{gifts}"))
    assert read(f"b\n{ITEM}:\nc\n{GIFTS}:")
    assert not read(f"b\n{ITEM}:\nc\n{gifts}:")


@pytest.mark.parametrize(
    "gifts, demanded",
    [
        (GIFTS, False),
        ("gifts is the total of the kites and the balloons", True),
        ("gifts is half the value of the kites", True),
        ("gifts is the number of kites times the kite price", True),
        ("gifts is nil if the person has no partner", True),
        ("gifts is the value of the zero-rated kites", False),
    ],
)
@pytest.mark.parametrize("place", ["after", "before"])
def test_the_whole_list_is_read(gifts, demanded, place):
    # The item's own semicolon ends the clause, and this one opens after another.
    if place == "after":
        text = section(after=gifts)
    else:
        text = section(before=f"{PRESCRIBED};\naa\n{gifts};\nab\nkites are toys")
    printed, listed = excerpts(
        text, r"The formula is.*?52\.", r"net kite income is.*?KE 3"
    )
    rules = {"formula_amount": (amount(), [printed, listed]), "kite_credit": CREDIT}
    findings = {check for check, _ in found(rules, text=text)}
    assert (OUTPUT in findings) == demanded


def test_only_the_list_is_read():
    # Another subsection can hold an operation, and so can another formula clause.
    text = f"1\nGifts are nil.\n2\nb\n{ITEM};\nc\n{GIFTS}.\n(3) Gifts are nil."
    start = text.index("b\n")
    clause = sc.SourceStructureBranch(
        (), "formula-clause", "", text[start:-20], start, text.index(";")
    )
    assert fr._is_only_a_list(clause, [clause], text)
    assert not fr._is_only_a_list(clause, [clause], text.replace("(3) ", ""))


@pytest.mark.parametrize(
    "item",
    [
        "net kite income is the person’s Average net kite income, calculated under "
        "section KE 3",
        f"{ITEM} (Reduced by the gifts)",
        f"{ITEM} (Excluding losses)",
        f"{ITEM} (Half the income)",
    ],
)
def test_a_capital_letter_does_not_hide_a_change(item):
    assert read(f"b\n{item}:\nc\n{GIFTS}.\n") == ()


def test_a_label_in_brackets_opens_an_item():
    text = "(b) net kite income is the net kite income, calculated under section 45;"
    assert read(text, "uk/statute/kites/12") == (fr.Reference("net kite income", "45"),)
    assert read(text, "uk/statute/kites/45") == ()
    assert read(text.replace("45", "4.5"), "us/regulation/7/4/5") == ()


@pytest.mark.parametrize(
    "heading, expected",
    [("KE 3 Net kite income", 0), ("Section KE 3", 0), ("under section\nKE 3, or", 1)],
)
def test_a_section_in_the_same_text_is_no_other_section(heading, expected):
    assert len(read(f"b\n{ITEM}:\nc\n{GIFTS}.\n{heading}\n1\nKites fly.\n")) == expected


def test_an_item_that_is_defined_twice_stays_refused():
    items = f"{ITEM}, for a single person:\nbb\n{ITEM}, for a couple"
    assert LIST_CLAUSE in draft(section(item=items))
    assert read(f"b\n{items}:\nc\n{GIFTS}.\n") == ()


@pytest.mark.parametrize(
    "text",
    [
        section(FORMULA.replace("net kite income", "kite income")),
        section(FORMULA.replace("net kite income", "total net kite income")),
        section(f"{FORMULA}\nor\n{FORMULA}"),
        section() + "Bonus\n4\nThe bonus is—\nnet kite income × 2 ÷ 52.\n",
        section(
            FORMULA.replace("net kite income", "the income"),
            "The income is calculated using the formula in section KE 3",
        ),
    ],
    ids=["no formula", "a longer operand", "printed twice", "two formulas", "one word"],
)
def test_one_formula_must_have_the_item_as_an_operand(text):
    assert LIST_CLAUSE in draft(text)


def test_an_item_that_the_formula_does_not_print_keeps_the_demand():
    text = section(FORMULA.replace("net kite income", "kite sales"))
    text = text.replace("The formula is", "The formula for a net kite income is")
    given = [dict(inputs, kite_sales=inputs["net_kite_income"]) for inputs in GIVEN]
    share = amount("prescribed_amount - kite_sales - gifts", low="kite_sales")
    assert draft(text, share, given=given) == {LIST_CLAUSE}


@pytest.mark.parametrize(
    "text, expected",
    [
        (" (the kite tax − Gifts) × 5% ÷ 1,000", "( x0 - x1 ) * (5 / 100) / 1000"),
        ("kite tax + [kite tax − $2.50] * gifts / 2", "x0 + ( x0 - 2.50 ) * x1 / 2"),
        ("kite tax", None),
        ("kite tax (gifts − 2)", None),
        ("gifts + kite tax (gifts − 2)", None),
        ("(kite tax − gifts) weeks", None),
        ("kite tax − gifts, or more", None),
        ("kite tax × (gifts", None),
    ],
)
def test_a_printed_formula_is_read_as_a_whole(text, expected):
    formula = fr._read_formula(text)
    assert (formula and formula.expression) == expected
    assert formula is None or formula.operands == ("kite tax", "gifts")


@pytest.mark.parametrize(
    "word, item, expected", [("gifts", "gifts", set()), ("a", "gifts", {LIST_CLAUSE})]
)
def test_an_operand_needs_a_word_to_find_its_amount(word, item, expected):
    text = section(FORMULA.replace("gifts", word))
    assert draft(text) == expected


def test_every_number_of_the_list_is_still_needed():
    text = section(before=f"{PRESCRIBED}:\naa\nold kites are kites made before 1950")
    assert LIST_CLAUSE in draft(text)


@pytest.mark.parametrize(
    "first, expected",
    [("prescribed_amount", False), ("prescribed_amount_given", True)],
)
def test_an_amount_can_be_set_outside_the_list(first, expected):
    # A semicolon ends the clause, so the $36,000 is no part of the list's own.
    text = section().replace("$36,000:", "$36,000;")
    listed, printed = excerpts(
        text, r"net kite income is.*?KE 3", r"The formula is.*?52\."
    )
    share = amount(f"{first} - net_kite_income - gifts")
    rules = {"formula_amount": (share, [printed, listed]), "kite_credit": CREDIT}
    given = [dict(inputs, prescribed_amount_given=36000) for inputs in GIVEN]
    findings = {check for check, _ in found(rules, given, text=text)}
    assert (OUTPUT in findings) == expected


def test_a_percentage_is_read_as_a_rate():
    text = section(
        "(prescribed amount − net kite income) × kite rate",
        before=f"{PRESCRIBED}:\naa\nkite rate is 20%",
    )
    formula = (
        "if person_qualifies: (prescribed_amount - net_kite_income) * kite_rate else: 0"
    )
    for rate, demanded in [(0.2, False), (0.3, True)]:
        findings = draft(text, formula, constants={"kite_rate": rate})
        assert (LIST_CLAUSE in findings) == demanded


def test_a_bare_reference_is_no_formula():
    first, second = (
        sc.SourceStructureBranch((), "formula-clause", "", text, start, start + 58)
        for text, start in [
            ("The kite prize is calculated under section KE 5 and paid.", 0),
            ("The kite prize is calculated under section KE 6 and paid.", 58),
        ]
    )
    text = "The kite prize is calculated under section KE 5."
    first = sc.SourceStructureBranch((), "formula-clause", "", text, 0, len(text))
    assert fr.references(first, text, NZ)
    assert fr.hint(first, (first, second), text, NZ) == ""


LIMIT = "net kite income limit is the limit that is set by the Minister"
WITH_LIMIT = "(net kite income limit − net kite income − gifts) × weekly periods ÷ 52"


@pytest.mark.parametrize(
    "text, first, wrong",
    [
        (section(WITH_LIMIT, before=LIMIT), "net_kite_income_limit", "prizes"),
        (
            section(WITH_LIMIT, before=GIFTS),
            "net_kite_income_limit",
            "old_net_kite_income_limit",
        ),
        (
            section(before=f"{PRESCRIBED}:\naa\n{LIMIT}"),
            "prescribed_amount",
            "net_kite_income_limit",
        ),
    ],
    ids=["in the list and the formula", "only in the formula", "only in the list"],
)
def test_an_input_for_a_longer_name_does_not_count(text, first, wrong):
    others = dict(net_kite_income_limit=30000, old_net_kite_income_limit=7, prizes=7)
    given = [inputs | others for inputs in GIVEN]
    for item, expected in [("net_kite_income", set()), (wrong, {LIST_CLAUSE})]:
        share = f"({first} - {item} - gifts) * weekly_periods / weeks_in_year"
        formula = f"if person_qualifies: {share} else: 0"
        assert draft(text, formula, given=given) == expected


def two_items(sign="−"):
    return section(
        f"(kite tax credit {sign} credit abatement) × weekly periods ÷ 52",
        "credit abatement is the person’s Kite Start credit abatement, calculated using "
        "the formula in section KE 4",
        before="kite tax credit is the person’s kite tax credit for the entitlement "
        "period for the dependent child, calculated using the formula in section KE 3",
    )


@pytest.mark.parametrize(
    "sign, amounts, expected",
    [
        ("−", "max(0, kite_tax_credit - credit_abatement)", set()),
        ("−", "(kite_tax_credit - gifts)", {LIST_CLAUSE}),
        ("+", "(kite_tax_credit + credit_abatement)", set()),
        ("+", "(kite_tax_credit_abatement + kite_tax_credit_abatement)", {LIST_CLAUSE}),
    ],
)
def test_each_item_needs_an_amount_of_its_own(sign, amounts, expected):
    given = [
        dict(
            kite_tax_credit=credit,
            kite_tax_credit_abatement=credit,
            credit_abatement=50,
            gifts=10,
            weekly_periods=26,
            person_qualifies=met,
        )
        for credit, met in [(900, True), (700, True), (900, False)]
    ]
    share = f"{amounts} * weekly_periods / weeks_in_year"
    formula = f"if person_qualifies: {share} else: 0"
    assert draft(two_items(sign), formula, given=given) == expected


@pytest.mark.parametrize("abatement", ["credit abatement", "tax abatement"])
@pytest.mark.parametrize("places", [("ke-3", "ke-4"), ("ke-4", "ke-3")])
def test_two_imports_with_a_floor(places, abatement):
    names = ["kite_tax_credit", abatement.replace(" ", "_")]
    imports = {name: (ACT + place, 900) for name, place in zip(names, places)}
    formula = (
        f"if person_qualifies: max(0, {' - '.join(names)}) "
        "* weekly_periods / weeks_in_year else: 0"
    )
    text = two_items().replace("credit abatement", abatement)
    findings = draft(text, formula, given=IMPORTED, imports=imports)
    assert (LIST_CLAUSE in findings) == (places != ("ke-3", "ke-4"))


def test_three_imports_without_a_floor():
    names = ["kite_allowance", "net_kite_income", "kite_tax"]
    text = section(
        "(kite allowance − net kite income − kite tax) × weekly periods ÷ 52",
        before="kite allowance is the person’s kite allowance, calculated using the "
        "formula in section KE 2",
        after="kite tax is the person’s kite tax, calculated using the formula in "
        "section KE 4",
    )
    imports = {
        name: (f"{ACT}ke-{place}", value)
        for place, (name, value) in enumerate(zip(names, (9000, 500, 40)), 2)
    }
    share = f"({' - '.join(names)}) * weekly_periods / weeks_in_year"
    [printed] = excerpts(text, r"The formula is.*?52\.")
    [listed] = excerpts(text, r"In the formula,.*?KE 3")
    formula = (f"if person_qualifies: {share} else: 0", [printed, listed])
    rules = {"formula_amount": formula, "kite_credit": CREDIT}
    findings = found(rules, IMPORTED, text=text, imports=imports)
    assert LIST_CLAUSE not in findings


@pytest.mark.parametrize(
    "prescribed, formula",
    [
        (500, "prescribed amount − net kite income"),
        (36000, "net kite income − prescribed amount"),
    ],
)
def test_an_import_can_be_small_or_large(prescribed, formula):
    text = section(
        f"({formula}) × weekly periods ÷ 52",
        before=f"prescribed amount is ${prescribed:,}",
    )
    difference = formula.replace(" ", "_").replace("_−_", " - ")
    share = f"max(0, {difference}) * weekly_periods / weeks_in_year"
    income = 200 if prescribed == 500 else 50000
    findings = draft(
        text,
        f"if person_qualifies: {share} else: 0",
        given=IMPORTED,
        imports={"net_kite_income": (ACT + "ke-3", income)},
        constants={"prescribed_amount": prescribed},
    )
    assert LIST_CLAUSE not in findings


def test_long_texts_are_read_quickly():
    start = time.perf_counter()
    for words in (
        "net kite income is the ",
        "a: b c is the net kite income, for the ",
        "net kite income is the kite ",
        f"{ITEM}, for the tax year ",
    ):
        assert read(words * 4000) == ()
    persons = f"b\n{ITEM}{PERSON}; or\nii\n" + "the person and " * 5000 + "- "
    assert read(persons) == ()
    assert time.perf_counter() - start < 3
