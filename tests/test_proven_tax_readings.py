"""26 U.S.C. 1(h)(1)(A): income in some brackets, and a tax without the subsection.

The words of item (A) are the law's. Item (B) and the modules are made up.
"""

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


def tax_apart(limit="item_a_tax + tax_on_rest", if_taxed=False, cites="(A)"):
    """The law above with the tax of item (A) in a rule of its own."""
    rules, cases = module(cases=[*CASES, (500, 500, 500, 350, 60)])
    tax = f"if taxed_amount > 0: {WITHOUT} else: 0" if if_taxed else WITHOUT
    rules[3:] = [
        rule(H1, "item_a_tax", tax, TAX, places=[cites]),
        rule(H1, "limit", limit, LEAD, "(B) 15 percent", places=["", "(A)", "(B)"]),
    ]
    for _year, given, results in cases:
        amount, rest = results["taxed_amount"], results["tax_on_rest"]
        due = given[WITHOUT] if amount or not if_taxed else 0
        results["item_a_tax"] = due
        results["limit"] = {
            "item_a_tax + tax_on_rest": due + rest,
            "tax_on_rest": rest,
            "0.1 * taxed_amount + tax_on_rest": 0.1 * amount + rest,
        }[limit]
    return rules, cases


def test_a_right_module_passes():
    assert issues(H1, LAW, *module()) == ()


def test_other_accepted_names():
    names = dict(
        below="start_of_first_bracket_at_25_percent_or_more",
        without="tax_on_the_amount_in_a_without_subsection_h",
    )
    assert issues(H1, LAW, *module(**names)) == ()


@pytest.mark.parametrize("if_taxed", [False, True])
@pytest.mark.parametrize("cites", ["(A)", ""])
def test_a_right_module_with_the_tax_in_a_rule_of_its_own(if_taxed, cites):
    assert issues(H1, LAW, *tax_apart(if_taxed=if_taxed, cites=cites)) == ()


@pytest.mark.parametrize("limit", ["tax_on_rest", "0.1 * taxed_amount + tax_on_rest"])
@pytest.mark.parametrize("if_taxed", [False, True])
@pytest.mark.parametrize("cites", ["(A)", ""])
def test_a_right_tax_that_the_limit_leaves_out_keeps_the_demand(limit, if_taxed, cites):
    found = issues(H1, LAW, *tax_apart(limit, if_taxed, cites=cites))
    (issue,) = [i for i in found if NOT_ENACTED in i]
    assert issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id


@pytest.mark.parametrize("places", [["(A)"], [""], ["", "(A)"]])
def test_the_taxed_amount_need_not_move_with_the_tax(places):
    # It is named in the same sentence, and can cite the whole unit.
    rules, cases = module()
    rules[1]["source"] = rule(H1, "", "", places=places)["source"]
    assert issues(H1, LAW, rules, cases) == ()


@pytest.mark.parametrize("flat", ["", "0.1 * taxed_amount + "])
def test_the_ordinary_tax_is_not_the_tax_of_the_item(flat):
    # The limit is compared with the ordinary tax on all income, which is a tax
    # without the subsection too. No rule holds the tax of item (A).
    ordinary = "ordinary_tax_without_subsection_h"
    rules, _cases = module()
    limit = rule(
        H1, "limit", f"{flat}tax_on_rest", LEAD, "(B) 15 percent", places=["", "(B)"]
    )
    imposed = f"min({ordinary}, limit)"
    rules[3:] = [
        limit,
        rule(H1, "tax_imposed", imposed, LEAD, TAX, places=["", "(A)"]),
    ]
    cases = []
    for low, tax in ((250, 1), (250, 2), (350, 1), (250, 900), (350, 900)):
        amount = max(500 - 300, min(low, 500 - 100))
        rest = 0.15 * (500 - amount)
        most = rest + (0.1 * amount if flat else 0)
        results = dict(
            taxed_amount=amount,
            tax_on_rest=rest,
            limit=most,
            tax_imposed=min(tax, most),
        )
        given = dict(income=500, net_gain=300, adjusted_gain=100)
        cases.append((2024, given | {BELOW: low, ordinary: tax}, results))
    found = issues(H1, LAW, rules, cases)
    (issue,) = [i for i in found if NOT_ENACTED in i]
    assert "matching amount without subsection," in issue


@pytest.mark.parametrize("note", ["", " # part of limit"])
def test_a_comment_does_not_hide_a_limit_without_the_tax(note):
    rules, cases = tax_apart("tax_on_rest")
    rules[3]["versions"][0]["formula"] += note
    rules[4] = rule(H1, "limit", "tax_on_rest", "(B) 15 percent", places=["(B)"])
    found = issues(H1, LAW, rules, cases)
    assert [i for i in found if NOT_ENACTED in i]


def test_a_tax_that_reads_nothing_and_that_nothing_reads_keeps_the_demand():
    found = issues(H1, LAW, *module("unread rule"))
    assert [i for i in found if NOT_ENACTED in i]


def test_each_amount_that_quotes_the_brackets_is_asked():
    rules, cases = module()
    # The taxed amount uses the brackets. This one, which it reads too, doesn't.
    most = "max(income - net_gain, income - adjusted_gain)"
    rules.append(rule(H1, "most", most, ITEM, places=["(A)"]))
    version = rules[1]["versions"][0]
    version["formula"] = f"min(most, {version['formula']})"
    for _year, given, results in cases:
        taken = min(given["net_gain"], given["adjusted_gain"])
        results["most"] = given["income"] - taken
    found = issues(H1, LAW, rules, cases)
    assert [i for i in found if BRACKETS in i]
    assert not [i for i in found if NOT_ENACTED in i]


@pytest.mark.parametrize(
    "change,cases,hint,checks",
    [
        ("brackets left out", CASES, BRACKETS, 2),
        ("hypothetical left out", CASES, NOT_ENACTED, 1),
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


def test_the_hint_asks_what_the_reading_asks():
    found = issues(H1, LAW, *module("brackets left out"))
    (issue,) = [i for i in found if BRACKETS in i]
    assert "So must an amount that cites the whole unit, unless another" in issue
    assert "So must each amount" not in issue


@pytest.mark.parametrize(
    "names",
    [
        dict(below="ordinary_income"),
        # The income in that bracket is taxed at 25 percent, not below it.
        dict(below="income_in_25_percent_bracket"),
        dict(below="income_taxed_under_25_percent_bracket"),
        dict(below="maximum_zero_rate_amount"),
        dict(without="tax"),
        # Also the name of the ordinary tax, on all taxable income.
        dict(without="tax_without_subsection_h"),
        dict(without="tax_on_that_amount"),
    ],
)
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
        (
            "AS IF THIS SECTION had\nnot been enacted.",
            [["amount", "without", "section"]],
        ),
    ],
)
def test_the_words_are_read(text, names):
    (row,) = proven_readings.rows("us/statute/26/9", text)
    start, end = reviewed_readings.span(row)
    assert text[start:end] == row["text"]
    assert row["operand_words"][: len(names)] == names
