"""Companion cases for limits printed as a share or a multiple of an amount."""

import functools
import operator

import pytest
import yaml

from axiom_encode.harness import source_completeness as s
from axiom_encode.harness import validator_pipeline as v
from axiom_encode.harness.written_scale import (
    PrintedBase,
    amount_named,
    printed_bases,
)

US = "us/statute/26/101"
NZ = "nz/statute/ita/mc-10"
NZ_STORED = "nz/statute/act/public/2007/0097/section/mc-10"
UNIT = "complete-source-unit:"
BOUNDARY = UNIT + "tests/boundary-unexercised"
PAIR = UNIT + "tests/exception-pair-missing"
BRANCH = UNIT + "tests/formula-branch-unwitnessed"
SHARES = {
    "one-third": 1 / 3,
    "one-half": 0.5,
    "two-thirds": 2 / 3,
    "three-quarters": 0.75,
}
RELATIONS = {">=": operator.ge, ">": operator.gt, "<": operator.lt, "<=": operator.le}
BASE = "days_in_the_tax_year"
LEVY = (
    "The base amount is $300. The same $300 is used to calculate the levy; "
    "one of the requirements is that the income is more than the base amount "
    "but less than 10 times that amount."
)


def issues(source, citation, parameters, derived, inputs, cases, dtype="Money"):
    """The findings on a module: parameters {name: (dtype, value)}, derived
    {name: (dtype, formula, path below the citation)}, cases (inputs, outputs)."""

    def rule(name, kind, dtype, formula, path=""):
        per = dict(entity="Person", period="Year") if kind == "derived" else {}
        atom = dict(
            path="versions[0].formula",
            kind="formula" if kind == "derived" else "amount",
            source=dict(corpus_citation_path=citation, excerpt=source),
        )
        return dict(
            name=name,
            kind=kind,
            dtype=dtype,
            source=citation + path,
            metadata=dict(proof=dict(atoms=[atom])),
            versions=[dict(effective_from="2026-01-01", formula=str(formula))],
            **per,
        )

    content = yaml.safe_dump(
        dict(
            format="rulespec/v1",
            module=dict(source_verification=dict(corpus_citation_path=citation)),
            inputs=[
                dict(name=name, entity="Person", dtype=dtype, period="Year")
                for name in inputs
            ],
            rules=[
                *(rule(name, "parameter", *rest) for name, rest in parameters.items()),
                *(rule(name, "derived", *rest) for name, rest in derived.items()),
            ],
        )
    )
    target = citation.replace("/", ":", 1)
    shown = {True: "holds", False: "not_holds"}
    test_cases = [
        dict(
            name=f"case {number}",
            period="2026",
            input={f"{target}#input.{name}": given for name, given in facts.items()},
            output={
                f"{target}#{name}": shown[result]
                if isinstance(result, bool)
                else result
                for name, result in results.items()
            },
        )
        for number, (facts, results) in enumerate(cases)
    ]
    bindings = s.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=v.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    return s.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=test_cases,
        extract_numeric_occurrences=functools.partial(
            v.extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            v.extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=v.extract_named_scalar_occurrences,
        numeric_value_is_grounded=v.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _, value in bindings),
        artifact_numeric_bindings=bindings,
    ).issues


def findings(
    source,
    *,
    citation=US,
    multiple=False,
    base=None,
    rate=None,
    relation=None,
    product="*",
    omit=False,
    values=None,
    total=None,
    compound=False,
    also=(),
):
    """The checks that refuse ``amount relation base * factor``."""

    amount = "income" if multiple else "care_days"
    base = base or ("base_amount" if multiple else BASE)
    total = total or (300 if multiple else 360)
    rate = rate if rate is not None else (10 if multiple else 1 / 3)
    relation = relation or ("<" if multiple else ">=")
    limit = round(total * rate)
    values = values or (limit - 1, limit, limit + 1)
    formula, threshold = {
        "*": (f"{base} * factor", total * rate),
        "+": (f"{base} + factor", total + rate),
        "-": (f"{base} - factor", total - rate),
        "alone": ("factor", rate),
        "/": (f"{base} / factor", total / rate),
    }[product]
    predicate = f"{amount} {relation} {formula}"
    parameters = {"factor": ("Rate", rate)}
    if compound:
        predicate = f"income > {base} and {predicate}"
        parameters[base] = ("Money", total)
    given = {name: total for name in ((base,) if not compound else ()) + tuple(also)}
    cases = [
        (
            {amount: value, **given},
            {
                "person_qualifies": RELATIONS[relation](value, threshold)
                and (not compound or value > total)
            },
        )
        for value in values
        if not (omit and value == limit)
    ]
    found = issues(
        source,
        citation,
        parameters,
        {"person_qualifies": ("Judgment", predicate)},
        (amount, *given),
        cases,
        "Money" if multiple else "Count",
    )
    return {issue.check for issue in found}


def share_source(words):
    return f"A person qualifies if the care days of the person are at least {words} of the days in the tax year."


MULTIPLE = "A person qualifies if the income is less than 10 times the base amount."


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "strict",
        "reverse",
        "direction",
        "wrong_base",
        "extra_base",
        "higher",
        "lower",
        "sum",
        "difference",
        "divide",
        "alone",
    ],
)
def test_wrong_rule(multiple, fault):
    source = MULTIPLE if multiple else share_source("one-third")
    if fault == "reverse":
        source = source.replace("less than", "at most").replace("at least", "more than")
    options = {
        "missing": dict(omit=True),
        "strict": dict(relation="<=" if multiple else ">"),
        "reverse": dict(),
        "direction": dict(relation=">" if multiple else "<="),
        "wrong_base": dict(base="monthly_wages"),
        "extra_base": dict(
            base="other_tax_year_days" if not multiple else "other_base_amount"
        ),
        "higher": dict(rate=11 if multiple else 0.5),
        "lower": dict(rate=9 if multiple else 0.25),
        "sum": dict(product="+"),
        "difference": dict(product="-"),
        "divide": dict(product="/"),
        "alone": dict(product="alone"),
    }
    assert BOUNDARY in findings(source, multiple=multiple, **options[fault])


@pytest.mark.parametrize("citation", [US, NZ])
@pytest.mark.parametrize("words,rate", [*SHARES.items(), ("40 percent", 0.4)])
def test_share_table(citation, words, rate):
    source = share_source(words)
    assert not findings(source, citation=citation, rate=rate)
    assert BOUNDARY in findings(source, citation=citation, rate=rate, omit=True)
    assert BOUNDARY in findings(source, citation=citation, rate=rate, relation=">")


@pytest.mark.parametrize("requirement", ["one of the requirements", "a requirement"])
def test_levy(requirement):
    source = LEVY.replace("one of the requirements", requirement)
    options = dict(
        multiple=True, compound=True, values=(150, 200, 300, 600, 2999, 3000, 3001)
    )
    # "One" of the requirements still counts as a number of the clause (#3190).
    left = {BRANCH} if requirement == "one of the requirements" else set()
    assert findings(source, **options) == left
    assert BOUNDARY in findings(source, **options, omit=True)
    assert BOUNDARY in findings(source, **options, relation="<=")


def test_word_multiple():
    source = MULTIPLE.replace(
        "10 times the base amount", "three times the monthly rate"
    )
    options = dict(base="monthly_rate", rate=3, multiple=True)
    assert not findings(source, **options)
    assert BOUNDARY in findings(source, **options, omit=True)


@pytest.mark.parametrize("words,factor", [("10 times", 10), ("3 times", 3)])
def test_a_case_below_the_product_reaches_the_clause(words, factor):
    source = MULTIPLE.replace("10 times", words)
    options = dict(multiple=True, rate=factor)
    assert not findings(source, **options)
    # No case below the limit, so none in the range that the clause is about.
    over = 300 * factor + 1
    assert BRANCH in findings(source, **options, values=(over, over + 1))
    for wrong in (
        dict(base="monthly_wages"),
        dict(rate=factor + 1),
        dict(product="+"),
        dict(product="alone", values=(factor, factor + 1)),
    ):
        assert findings(source, **{**options, **wrong}) & {BRANCH, BOUNDARY}


def test_a_limit_in_a_rule_of_its_own():
    limit = "levy_limit"
    cases = [
        ({"income": income}, {limit: 3000, "levy_applies": 300 < income < 3000})
        for income in (299, 300, 301, 2999, 3000, 3001)
    ]
    source = LEVY.replace("one of the requirements", "a requirement")
    parameters = {"factor": ("Rate", 10), "base_amount": ("Money", 300)}
    derived = {
        limit: ("Money", "base_amount * factor"),
        "levy_applies": ("Judgment", f"income > base_amount and income < {limit}"),
    }
    assert not issues(source, US, parameters, derived, ("income",), cases)


def test_twice_asks_for_no_case():
    """ "Twice" is no number to this check, so it can't ask for a case at one."""

    source = MULTIPLE.replace("10 times the base amount", "twice the monthly rate")
    options = dict(rate=2, multiple=True)
    for base in ("monthly_rate", "average_rate"):
        assert not findings(source, base=base, **options, omit=True)
    cap = "The benefit may not exceed twice the monthly rate."
    cases = [
        ({"costs": costs, "monthly_rate": 300}, {"benefit": min(costs, 600)})
        for costs in (599, 600, 601)
    ]
    benefit = {"benefit": ("Money", "min(costs, monthly_rate * factor)")}
    factor = {"factor": ("Rate", 2)}
    assert not issues(cap, US, factor, benefit, ("costs", "monthly_rate"), cases)


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize(
    "printed,right",
    [
        ("the wages and tips", "wages_and_tips"),
        ("the wages or tips", "wages_or_tips"),
        ("the wages plus the tips", "wages_plus_tips"),
        ("the wages minus the tax", "wages_minus_tax"),
        ("the wages less the tax", "wages_less_tax"),
        ("the wages, reduced by the tax", None),
        ("the wages, the tips and the fees", None),
        ("the wages (without the tips)", None),
        ("the wages for the prior year", "wages_for_the_prior_year"),
    ],
)
def test_a_part_of_the_base_is_not_the_base(multiple, printed, right):
    if multiple:
        source = MULTIPLE.replace("the base amount", printed)
    else:
        source = share_source("one-third").replace("the days in the tax year", printed)
    assert BOUNDARY in findings(source, multiple=multiple, base="wages")
    if right:
        assert BOUNDARY not in findings(source, multiple=multiple, base=right)


@pytest.mark.parametrize(
    "tail",
    [
        " if the person applies",
        ", and the person lives alone",
        " and the care hours are more than the paid hours",
        " but less than the paid days",
    ],
)
def test_a_new_clause_ends_the_base(tail):
    source = share_source("one-third").replace("year.", f"year{tail}.")
    assert BOUNDARY not in findings(source)
    assert BOUNDARY in findings(source, omit=True)


@pytest.mark.parametrize(
    "name",
    ["days_in_tax_year", "tax_year_days", "tax_year_total_days", "daysInTaxYear"],
)
def test_names_without_articles(name):
    source = share_source("one-third")
    assert not findings(source, base=name)
    # A second amount with the same words: which one the law means is open.
    assert BOUNDARY in findings(source, base=name, also=(BASE,))
    for other in ("days_in_year", "tax_year", "tax_days", "tax_year_care_days"):
        assert BOUNDARY in findings(source, base=other)


def test_that_amount_is_the_one_compared_before():
    first = "A person who has the benefit amount qualifies if the income is more than "
    source = first + "the poverty line but less than three times that amount."
    options = dict(multiple=True, rate=3, base="benefit_amount")
    assert BOUNDARY in findings(source, **options)
    source = source.replace("the poverty line", "the base amount")
    assert BOUNDARY in findings(source, **options)
    assert BOUNDARY not in findings(source, multiple=True, rate=3)


def test_the_finding_names_product_and_base():
    source = share_source("one-third")
    [issue] = (
        issue
        for issue in issues(
            source,
            US,
            {"factor": ("Rate", 1 / 3)},
            {"person_qualifies": ("Judgment", f"care_days >= {BASE} * factor")},
            ("care_days", BASE),
            [({"care_days": 119, BASE: 360}, {"person_qualifies": False})],
            "Count",
        )
        if issue.check == BOUNDARY
    )
    assert "0.3333333333333333 times `the days in the tax year`" in issue
    assert "no input is compared directly" not in issue


OPENING = (
    "A person is entitled to the credit if the care days are at least one-third of"
)
ITEMS = "a 4-month period", "the tax year"
LAYOUTS = {
    "one line": (NZ, f"{OPENING}— (i) {ITEMS[0]}: (ii) {ITEMS[1]}.", "", ""),
    "hyphen": (NZ, f"{OPENING}- (i) {ITEMS[0]} or (ii) {ITEMS[1]}.", "", ""),
    # As the corpus stores New Zealand sections: labels on lines of their own.
    "stored": (NZ_STORED, f"{OPENING}—\na\n{ITEMS[0]}:\nb\n{ITEMS[1]}.", "(a)", "(b)"),
    # The heading keeps the check from reading an outline: one unit of text.
    "stored, with a heading": (
        NZ_STORED,
        f"Care for part of a year\n1\n{OPENING}—\ni\n{ITEMS[0]}:\nii\n{ITEMS[1]}.\n"
        "Who applies\n2\nThe person applies for the credit.",
        "",
        "",
    ),
    "U.S. paragraphs": (
        US,
        f"(a) In general.—{OPENING}—\n(1) {ITEMS[0]}; or\n(2) {ITEMS[1]}.",
        "(a)(1)",
        "(a)(2)",
    ),
}
FOUR, YEAR = "four_month_period_total_days", "tax_year_total_days"


def list_findings(layout, *, second=YEAR, sign=">=", items=2, skip=None, source=None):
    """A rule for each item, and one that takes either; two limits, 40 and 120."""

    citation, text, *paths = LAYOUTS[layout]
    cases = []
    for window, care in ((39, 10), (40, 10), (41, 10), (39, 119), (39, 120), (39, 121)):
        if skip in (window, care):
            continue
        four = window >= 40
        year = RELATIONS[sign](care, 120 if second == YEAR else 40)
        results = {"four_month_share_met": four, "year_share_met": year}
        if items == 1:
            del results["year_share_met"]
        given = {"window_care_days": window, "care_days": care, FOUR: 120, YEAR: 360}
        cases.append((given, {**results, "person_entitled": any(results.values())}))
    top = "(a)" if layout == "U.S. paragraphs" else ""
    derived = {
        "four_month_share_met": (
            "Judgment",
            f"window_care_days >= factor * {FOUR}",
            paths[0],
        ),
        "year_share_met": ("Judgment", f"care_days {sign} factor * {second}", paths[1]),
        "person_entitled": ("Judgment", "four_month_share_met or year_share_met", top),
    }
    if items == 1:
        del derived["year_share_met"]
        derived["person_entitled"] = ("Judgment", "four_month_share_met", top)
    found = issues(
        source or text,
        citation,
        {"factor": ("Rate", 1 / 3), "window_months": ("Count", 4)},
        derived,
        ("window_care_days", "care_days", FOUR, YEAR),
        cases,
        "Count",
    )
    return {issue.check for issue in found} & {BOUNDARY, PAIR}


@pytest.mark.parametrize("layout", LAYOUTS)
def test_list_items(layout):
    assert not list_findings(layout)
    for wrong in (
        dict(items=1),
        dict(second=FOUR),
        dict(sign=">"),
        dict(skip=40),
        dict(skip=120),
    ):
        assert BOUNDARY in list_findings(layout, **wrong), wrong


def test_a_list_that_may_be_added_up():
    _citation, text, *_paths = LAYOUTS["one line"]
    assert BOUNDARY in list_findings("one line", source=text.replace(":", "; and"))


def test_two_items_that_name_one_amount():
    source = share_source("one-third").replace(
        "of the days in the tax year", "of (i) the base: (ii) the base amount"
    )
    assert BOUNDARY in findings(source, base="base")


def test_slash_fraction():
    assert UNIT + "numeric-recall/value-unnamed" in findings(share_source("1/3"))


@pytest.mark.parametrize(
    "text,number,bases",
    [
        ("at least one-half of the wages.", "one-half", ["the wages"]),
        (
            "at least one-half of the wages; and\n(b) lives here",
            "one-half",
            ["the wages"],
        ),
        ("at least one-half of the wages:\nb\nlives here", "one-half", ["the wages"]),
        ("at least one-half of the wages, the tax is due.", "one-half", ["the wages"]),
        (
            "at least one-half of the wages, in the case of an employee.",
            "one-half",
            ["the wages"],
        ),
        # Nothing that ends the base for certain.
        ("at least one-half of the wages", "one-half", []),
        ("at least one-half of the wages—\n(i) paid in cash", "one-half", []),
        ("at least one-half of the wages; plus the tips.", "one-half", []),
        ("at least one-half of the wages, if greater than $5.", "one-half", []),
        (
            "whose income is at least one-half of the wages and the tips is exempt.",
            "one-half",
            ["the wages and the tips is exempt"],
        ),
        ("at least one-half of the wages, or", "one-half", []),
        (
            "at least one-half of the wages, in the case of an employee, or the profits.",
            "one-half",
            [],
        ),
        ("at least one-half of the wages;\nor\nthe tips.", "one-half", []),
        ("at least one-half of the wages, (net) of tax.", "one-half", []),
        (
            "is at least one-half of the wages and the tips employees are paid.",
            "one-half",
            ["the wages and the tips employees are paid"],
        ),
        # No limit of its own.
        ("one-half the amount.", "one-half", []),
        ("a one-third share.", "one-third", []),
        ("less than the sum of one-half of the wages and $5.", "one-half", []),
        ("at least one and one-half of the wages.", "one-half", []),
        ("at least $50 more than one-half of the wages.", "one-half", []),
        ("one of the requirements.", "one", []),
        # Counts and durations.
        ("at least 10 times.", "10", []),
        ("more than one-half of the month.", "one-half", []),
        ("more than three times a year.", "three", []),
        ("more than three times the week before.", "three", []),
        ("more than 10 times during the year.", "10", []),
        # "That amount".
        (
            "more than the base amount but less than 10 times that amount.",
            "10",
            ["base amount"],
        ),
        ("the base amount. Less than 10 times that amount.", "10", []),
        (
            "more than the lesser of the base amount and the other amount but less "
            "than 10 times that amount.",
            "10",
            [],
        ),
        # Lists.
        # A list of three with bare labels, and the next heading and subsection.
        (
            "at least one-third of—\ni\na 4-month period:\nii\nthe tax year:\niii\nthe "
            "care period, in the case of the birth credit.\nMeaning for others\n3\nFor the",
            "one-third",
            ["a 4-month period", "the tax year", "the care period"],
        ),
        ("at least one-third of (i) the wages; and (ii) the tips.", "one-third", []),
        ("at least one-third of (i) the wages.", "one-third", []),
        (
            "at least one-third of (i) the wages, less tax: (ii) the tips.",
            "one-third",
            [],
        ),
        ("at least one-third of the wages for (i) the tax year.", "one-third", []),
        (
            "at least one-third of—\ni\nthe wages:\nii\nthe tips,\nless the tax.",
            "one-third",
            [],
        ),
    ],
)
def test_printed_bases(text, number, bases):
    start = text.index(number)
    found = printed_bases(text, start, start + len(number))
    assert [base.words for base in found] == bases


def test_amount_named():
    names = {
        "base",
        "tax_on_wages",
        "wage_rate",
        "liability",
        "taxpayer_taxable_year",
        "days_in_taxable_year",
        "income_for_year",
    }
    for words, name in (
        ("the base amount", "base"),
        ("the tax on the wages", "tax_on_wages"),
        ("the rate of the wage", "wage_rate"),
        ("the amount of the liability", "liability"),
        ("the tax", None),
        ("the wages", None),
        ("such taxable year", "days_in_taxable_year"),
        ("the taxable year of the taxpayer", None),
        ("the income for the year", "income_for_year"),
    ):
        assert amount_named(PrintedBase(words), names) == name
