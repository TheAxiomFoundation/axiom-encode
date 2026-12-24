"""26 U.S.C. 1(h)(1)(A): income in some brackets, and a tax without the subsection.

The words of item (A) are the law's. Item (B) and the modules are made up.
"""

from datetime import date

import pytest

from axiom_encode.harness import proven_readings, reviewed_readings
from axiom_encode.harness import source_completeness as sc
from tests.test_proven_readings import issues, rule

H1 = "us/statute/26/1/h/1"
LEAD = "The tax imposed by this section shall not exceed the sum of—"
TAX = (
    "(A) a tax computed at the rates and in the same manner as if this subsection "
    "had not been enacted"
)
ITEM = (
    f"{TAX} on the greater of— (i) taxable income reduced by the net capital gain; "
    "or (ii) the lesser of— (I) the amount of taxable income taxed at a rate below "
    "25 percent; or (II) taxable income reduced by the adjusted net capital gain;"
)
REST = (
    "(B) 15 percent of the taxable income in excess of the amount on which a tax is "
    "determined under subparagraph (A)."
)
LAW = f"{LEAD}\n\n{ITEM}\n\n{REST}"
BELOW = "income_taxed_below_25_percent"
WITHOUT = "tax_on_that_amount_without_subsection_h"
# Taxable income, net gain, adjusted gain, income below 25 percent, tax without.
CASES = [(500, 300, 100, 250, 50), (500, 300, 100, 350, 50), (500, 300, 100, 350, 60)]
SHOW = "`{}`, show different results in two same-period cases"
BRACKETS, NOT_ENACTED = (
    SHOW.format(words)
    for words in (
        "taxed at a rate below 25 percent",
        "as if this subsection had not been enacted",
    )
)


def module(change="", cases=CASES, below=BELOW, without=WITHOUT):
    """A module for the law above, right or wrong in one way, and its cases."""
    second = f"min({below}, income - adjusted_gain)"
    if change == "brackets left out":
        second = "income - adjusted_gain"
    tax = without
    if change in ("hypothetical left out", "unread rule"):
        tax = "0.1 * taxed_amount"
    rules = [
        rule(H1, "rate", "0.15", "(B) 15 percent", dtype="Rate", kind="parameter"),
        rule(
            H1,
            "taxed_amount",
            f"max(income - net_gain, {second})",
            ITEM,
            places=["(A)"],
        ),
        rule(H1, "tax_on_rest", "rate * (income - taxed_amount)", REST, places=["(B)"]),
        rule(
            H1,
            "limit",
            f"{tax} + tax_on_rest",
            *(LEAD, TAX, "(B) 15 percent"),
            places=["", "(A)", "(B)"],
        ),
    ]
    if change == "unread rule":
        rules.append(rule(H1, "unread", without, TAX, places=["(A)"]))
    built = []
    for income, net, adjusted, low, tax_without in cases:
        rest = income - adjusted
        if change != "brackets left out":
            rest = min(low, rest)
        amount = max(income - net, rest)
        tax = tax_without if without in rules[3]["versions"][0]["formula"] else None
        results = dict(
            taxed_amount=amount,
            tax_on_rest=0.15 * (income - amount),
            limit=(0.1 * amount if tax is None else tax) + 0.15 * (income - amount),
        )
        if change == "unread rule":
            results["unread"] = tax_without
        given = dict(income=income, net_gain=net, adjusted_gain=adjusted)
        built.append((2024, given | {below: low, without: tax_without}, results))
    return rules, built


def test_a_right_module_passes():
    assert issues(H1, LAW, *module()) == ()


def test_other_accepted_names():
    names = dict(
        below="start_of_first_bracket_at_25_percent_or_more",
        without="tax_without_subsection_h",
    )
    assert issues(H1, LAW, *module(**names)) == ()


@pytest.mark.parametrize(
    "change,cases,hint,checks",
    [
        ("brackets left out", CASES, BRACKETS, 2),
        ("hypothetical left out", CASES, NOT_ENACTED, 1),
        ("unread rule", CASES, NOT_ENACTED, 1),
        # A right module whose cases show only one of the two.
        ("", CASES[1:], BRACKETS, 2),
        ("", CASES[:2], NOT_ENACTED, 1),
    ],
)
def test_a_module_that_does_not_show_it_keeps_the_demand(change, cases, hint, checks):
    found = issues(H1, LAW, *module(change, cases))
    assert len(found) == checks
    assert hint in found[0]
    wanted = {
        BRACKETS: {
            sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id,
            sc.CHECK_TESTS_BOUNDARY_UNEXERCISED.id,
        },
        NOT_ENACTED: {sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id},
    }[hint]
    assert {issue.check for issue in found} == wanted


@pytest.mark.parametrize("names", [dict(below="ordinary_income"), dict(without="tax")])
def test_another_name_keeps_the_demand(names):
    assert issues(H1, LAW, *module(**names))


def test_a_condition_beside_the_hypothetical_keeps_its_demand():
    item = f"{ITEM[:-1]}, if the taxpayer elects;"
    rules, cases = module()
    rules[1]["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = item
    (issue,) = issues(H1, LAW.replace(ITEM, item), rules, cases)
    assert issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id


@pytest.mark.parametrize(
    "text",
    [
        # From 2018, section 1(j)(5) puts other words in place of these two.
        "taxable income which would (without regard to this paragraph) be taxed at a "
        "rate below 25 percent, over",
        "taxable income which would (without regard to this paragraph) be taxed at a "
        "rate below 39.6 percent, over",
        "the amount of taxable income taxed at a rate below 25 percent of the top rate",
        "the amount of taxable income taxed at a rate below 25 percent under the laws "
        "of a foreign country",
        "an item of income taxed at a rate below 25 percent;",
        "if the taxpayer is taxed at a rate below 25 percent;",
        "as if this subsection had been enacted",
        "as if this subsection had not been enacted before 1990",
        "as if the taxpayer had not been married",
        "if this subsection had not been enacted",
    ],
)
def test_other_words_are_not_read(text):
    assert reviewed_readings.lookup(H1, text) == ()


@pytest.mark.parametrize(
    "text,names",
    [
        (
            "part of the taxable income taxed at a rate below 12.5 percent.",
            [["below", "12", "5", "percent"]],
        ),
        ("AS IF THIS SECTION had\nnot been enacted.", [["without", "section"]]),
    ],
)
def test_the_words_are_read(text, names):
    (row,) = proven_readings.rows("us/statute/26/9", text)
    start, end = reviewed_readings.span(row)
    assert text[start:end] == row["text"]
    assert row["operand_words"][: len(names)] == names


def test_the_last_rule_that_quotes_the_words_is_asked():
    rules, _cases = module()
    # YAML reads an unquoted date in a table's keys as a date.
    rules[1]["versions"][0]["values"] = {date(2024, 1, 1): 1}
    row = proven_readings.rows(H1, LAW)[1]
    derived = {rule["name"]: rule for rule in rules[1:]}
    assert proven_readings.groups(row, LAW, derived) == [{"limit"}]
