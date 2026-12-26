"""The printed forms of a result, on a made-up law with quarterly dues."""

from __future__ import annotations

import ast
import hashlib

import pytest
import yaml
from tests.case_cell_samples import AMOUNT, YEAR, findings

from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
from axiom_encode.harness.stated_result import (
    StatedResult,
    shared_words,
    stated_result,
)

CITATION = "us/statute/99/9998/c"
LOCAL = "us:statutes/99/9998/c"
YEARLY = "us:statutes/99/9998/b#yearly_dues"
DUES = (
    "(i) In general The term “quarterly dues” means, with respect to a member, the "
    "amount equal to— (I) the yearly dues of the member, divided by 4; minus (II) $6 "
    "for each helper of the member (which shall include only helpers who live on the "
    "farm)."
)
DEBT = (
    "(ii) Last payment In the case of a member whose unpaid balance of the farm debt "
    "is less than the quarterly dues calculated under clause (i), the quarterly dues "
    "of the member shall be the unpaid balance of the farm debt."
)
SOURCE = f"{DUES}\n\n{DEBT}"
NONE = set(), set()
REGULAR = "member_yearly_dues / quarters - dues_off_per_helper * helper_count"
CASES = (  # yearly dues, helpers, unpaid debt
    (400, 0, 900),
    (400, 2, 900),
    (800, 1, 900),
    (800, 3, 50),
    (400, 1, 20),
)


LEAST = (
    "(iii) Least dues In the case of a member whose yearly dues are less than $10, the "
    "yearly dues of the member shall be $10."
)


def rule(name, formula, dtype="Money", kind="derived", clause=DUES):
    made = {
        "name": name,
        "kind": kind,
        **AMOUNT,
        "dtype": dtype,
        "source": CITATION,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": CITATION, "excerpt": clause},
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }
    if dtype != "Money":
        del made["unit"]
    return made


def import_of_the_dues():
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [{"name": "yearly_dues", "kind": "derived", **AMOUNT}],
        }
    )
    root = "/checkout/rulespec-us/us"
    return ResolvedImportedExport(
        import_uri=YEARLY,
        canonical_target=YEARLY,
        export_name="yearly_dues",
        resolved_path=f"{root}/statutes/99/9998/b.yaml",
        jurisdiction_root=root,
        content_sha256=hashlib.sha256(content.encode()).hexdigest(),
        content=content,
        consumer_imports=(YEARLY,),
    )


def missing(
    regular=REGULAR,
    last="unpaid_farm_debt",
    *,
    dues=lambda yearly, helpers: yearly / 4 - 6 * helpers,
    paid=lambda debt: debt,
    quarters=4,
    off=6,
):
    """The clauses without a case, for a module that gives the asserted results."""

    payload = {
        "format": "rulespec/v1",
        "imports": [YEARLY],
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            {"name": "unpaid_farm_debt", **AMOUNT},
            {"name": "farm_debt_interest", **AMOUNT},
            {"name": "helper_wages", **AMOUNT},
            {
                "name": "field_count",
                "entity": "Person",
                "dtype": "Count",
                "period": "Year",
            },
            {
                "name": "member_left",
                "entity": "Person",
                "dtype": "Boolean",
                "period": "Year",
            },
            {
                "name": "helper_count",
                "entity": "Person",
                "dtype": "Count",
                "period": "Year",
            },
        ],
        "rules": [
            # The module's own amount, worked out from another module's.
            rule("member_yearly_dues", "if member_left: 0\nelse: yearly_dues"),
            rule(
                "yearly_farm_cost",
                "if member_left: 0\nelse: yearly_dues + farm_debt_interest",
            ),
            rule("regular_payment", regular),
            rule(
                "quarterly_payment",
                f"if unpaid_farm_debt < regular_payment: {last}\nelse: regular_payment",
                clause=DEBT,
            ),
            rule("quarters", str(quarters), "Count", "parameter"),
            rule("dues_off_per_helper", str(off), "Money", "parameter"),
        ],
    }
    tests = []
    for number, (yearly, helpers, debt) in enumerate(CASES):
        regular_payment = dues(yearly, helpers)
        tests.append(
            {
                "name": f"case {number}",
                "period": dict(YEAR),
                "input": {
                    f"{LOCAL}#input.unpaid_farm_debt": debt,
                    f"{LOCAL}#input.farm_debt_interest": 3,
                    f"{LOCAL}#input.helper_count": helpers,
                    f"{LOCAL}#input.helper_wages": 3,
                    f"{LOCAL}#input.field_count": 3,
                    f"{LOCAL}#input.member_left": False,
                },
                "output": {
                    YEARLY: yearly,
                    f"{LOCAL}#member_yearly_dues": yearly,
                    f"{LOCAL}#yearly_farm_cost": yearly + 3,
                    f"{LOCAL}#regular_payment": regular_payment,
                    f"{LOCAL}#quarterly_payment": (
                        paid(debt) if debt < regular_payment else regular_payment
                    ),
                },
            }
        )
    options = {
        "exports": [import_of_the_dues()],
        "source": SOURCE,
        "citation": CITATION,
    }
    assert findings(payload, tests, passed=(), **options)[0] == {1, 3}
    return findings(payload, tests, **options)[0]


def test_a_right_module_passes():
    assert missing() == set()


@pytest.mark.parametrize(
    "changed",
    [
        {"quarters": 12, "dues": lambda y, h: y / 12 - 6 * h},
        {"off": 5, "dues": lambda y, h: y / 4 - 5 * h},
        {
            "regular": "member_yearly_dues / quarters + dues_off_per_helper * helper_count",
            "dues": lambda y, h: y / 4 + 6 * h,
        },
        {
            "regular": "(member_yearly_dues - dues_off_per_helper * helper_count) / quarters",
            "dues": lambda y, h: (y - 6 * h) / 4,
        },
        {"regular": "member_yearly_dues / quarters", "dues": lambda y, h: y / 4},
        {
            "regular": "member_yearly_dues / quarters - dues_off_per_helper",
            "dues": lambda y, h: y / 4 - 6,
        },
        *(
            {
                "regular": f"member_yearly_dues / quarters - dues_off_per_helper * {n}",
                "dues": lambda y, h: y / 4 - 6 * 3,
            }
            for n in ("helper_wages", "field_count")
        ),
        {
            # Another amount that reads the import.
            "regular": "yearly_farm_cost / quarters - dues_off_per_helper * helper_count",
            "dues": lambda y, h: (y + 3) / 4 - 6 * h,
        },
        {
            "regular": "floor(member_yearly_dues / quarters - dues_off_per_helper * helper_count)",
        },
    ],
)
def test_a_wrong_quotient_stays_refused(changed):
    assert 1 in missing(**changed)


@pytest.mark.parametrize(
    ("last", "paid"),
    [
        ("farm_debt_interest", lambda debt: 3),  # another amount of the case
        ("unpaid_farm_debt + farm_debt_interest", lambda debt: debt + 3),
        ("unpaid_farm_debt * quarters", lambda debt: debt * 4),
        ("-unpaid_farm_debt", lambda debt: -debt),
        ("dues_off_per_helper", lambda debt: 6),  # a constant
    ],
)
def test_another_amount_stays_refused(last, paid):
    assert missing(last=last, paid=paid) == {3}


@pytest.mark.parametrize(
    ("formula", "result", "left"),
    [
        (
            "if yearly_dues < least: least\nelse: yearly_dues",
            lambda y: max(y, 10),
            NONE,
        ),
        # `max` compares nothing, so no case stands on the edge, as on main.
        ("max(yearly_dues, least)", lambda y: max(y, 10), (set(), {10})),
        (
            "if yearly_dues < least: least\nelse: yearly_dues + 1",
            lambda y: 10 if y < 10 else y + 1,
            (set(), {10}),
        ),
        (
            "if yearly_dues < least: least + 1\nelse: yearly_dues",
            lambda y: 11 if y < 10 else y,
            (set(), {10}),
        ),
    ],
)
def test_a_printed_minimum_and_its_edge(formula, result, left):
    payload = {
        "format": "rulespec/v1",
        "imports": [YEARLY],
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "rules": [
            rule("dues_to_pay", formula, clause=LEAST),
            rule("least", "10", "Money", "parameter", clause=LEAST),
        ],
    }
    tests = [
        {
            "name": f"dues {yearly}",
            "period": dict(YEAR),
            "input": {},
            "output": {YEARLY: yearly, f"{LOCAL}#dues_to_pay": result(yearly)},
        }
        for yearly in (4, 10, 11, 30)
    ]
    options = {
        "exports": [import_of_the_dues()],
        "source": LEAST,
        "citation": CITATION,
    }
    assert findings(payload, tests, **options) == left


def form(clause, before="", after=""):
    return stated_result(f"{before}{clause}{after}", len(before), len(before + clause))


@pytest.mark.parametrize(
    ("clause", "kind", "numbers"),
    [
        ("(2) more than $50, is 3 percent of such income;", "rate", (0.03,)),
        ("and (4) more than $9,000, is 7.5% of such income.", "rate", (0.075,)),
        ("(1) not more than $5,000, is $40;", "flat", (40,)),
        ("If the dues are less than $10, the dues shall be $10.", "flat", (10,)),
        (
            "(2) over $50, is $40 plus 3 percent of the amount of income above $5,000;",
            "excess",
            (40, 0.03, 5000),
        ),
        (
            "(2) over $50, is $40 plus 3 percent of the excess over $5,000;",
            "excess",
            (40, 0.03, 5000),
        ),
        (DEBT, "bare", ()),
    ],
)
def test_the_forms(clause, kind, numbers):
    stated = form(clause)
    assert stated.kind == kind
    assert stated.numbers == pytest.approx(numbers)


def test_the_form_goes_on_after_a_cut():
    cut = DUES.index("minus")
    stated = stated_result(SOURCE, 0, cut)
    assert (stated.kind, stated.numbers, stated.each) == ("quotient", (4, 6), "helper")
    # What comes after a cut can change a rate as well.
    assert form("(2) is 3 percent of such income;", after=" plus (B) $5.") is None
    assert form("(2) is 3 percent of such income;", after=" (3) is $5.").kind == "rate"


@pytest.mark.parametrize(
    "clause",
    [
        "(2) is $40 plus 3 percent of such income;",
        "(2) is 3 percent of such income, rounded to the nearest dollar;",
        "(2) is 3 percent of such income above $5,000;",
        "(2) is 3 percent of one-half of such income;",
        "(2) is 3 percent of such income, or 2 percent for a widow;",
        "(2) is the greater of $40 and such income;",
        "(2) is the income reduced by the dues;",
        "(2) is $40 for each helper;",
        "(2) is less than $40;",
        "The credit is limited to the liability for tax of the member;",
        "The amount is worked out by the Board of the town.",
        "(2) is 3 percent of such income, limited to the dues of the year;",
        "The dues shall be the farm debt, but not the interest on such debt;",
        "The dues are payable in March of each year and 3 percent of income is set aside.",
    ],
)
def test_any_other_result_has_no_form(clause):
    assert form(clause) is None


def test_an_operation_before_the_items_counts():
    before = "The dues shall be one-half of the following: (1) $5; or— "
    assert form("(2) is 3 percent of such income;", before) is None
    before = "The dues of a member with an income of— "
    assert form("(2) is 3 percent of such income;", before).kind == "rate"


@pytest.mark.parametrize(
    ("stated", "right", "wrong"),
    [
        (
            ("rate", (0.03,)),
            ["income * r", "r * income"],
            [
                "income",
                "r",
                "income * r * 1",
                "income * e",
                "r * f",
                "-income * r",
                "(income) / r",
            ],
        ),
        (("flat", (40,)), ["f", "40"], ["f + 0", "income", "r", "-f"]),
        (
            ("excess", (40, 0.03, 5000)),
            ["f + r * (income - e)", "(income - e) * r + f"],
            [
                "f + r * income",
                "f + r * (income - f)",
                "f + 7 * (income - e)",
                "f - r * (income - e)",
                "f + r * (e - income)",
                "f + r * max(0, income - e)",
                "r * (income - e)",
                "e + r * (income - f)",
                "e + r * (income - e)",
                "(f + r) * (income - e)",
            ],
        ),
    ],
)
def test_the_tree_is_read(stated, right, wrong):
    stated = StatedResult(*stated)
    values = {"r": 0.03, "f": 40.0, "e": 5000.0}

    def constant(node):
        return (
            values.get(node.id)
            if isinstance(node, ast.Name)
            else (float(node.value) if isinstance(node, ast.Constant) else None)
        )

    def amount(formula):
        tree = ast.parse(formula, mode="eval").body
        return stated.amount(tree, constant, lambda *_: True, lambda *_: True)

    assert {amount(formula) for formula in right} == {
        "" if stated.kind == "flat" else "income"
    }
    assert {amount(formula) for formula in wrong} == {None}


def test_the_tree_of_a_quotient():
    stated = StatedResult("quotient", (4, 6), "the yearly dues", "helper")
    values = {"q": 4.0, "o": 6.0, "m": 12.0}

    def amount(formula, named=True, counted=True):
        return stated.amount(
            ast.parse(formula, mode="eval").body,
            lambda node: values.get(getattr(node, "id", None)),
            lambda *_: named,
            lambda *_: counted,
        )

    assert amount("dues / q - o * n") == amount("dues / q - n * o") == "dues"
    for formula in (
        "dues / m - o * n",
        "dues / q - m * n",
        "dues / q + o * n",
        "q / dues - o * n",
        "o * n - dues / q",
        "dues / q",
        "dues / q - o",
        "(dues - o * n) / q",
    ):
        assert amount(formula) is None, formula
    assert amount("dues / q - o * n", named=False) is None
    assert amount("dues / q - o * n", counted=False) is None


def test_the_words_of_a_name():
    words = "the unpaid balance of the farm debts"
    assert shared_words("unpaid_farm_debt", words) == 3
    assert shared_words("farm_debt_interest", words) == 2
    assert shared_words("the_dues", words) == 0
