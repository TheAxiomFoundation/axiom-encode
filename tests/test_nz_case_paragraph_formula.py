"""A computation in one paragraph of a New Zealand list isn't joined with the next (#3005).

Paragraphs (a) and (b) are the words that the issue quotes from regulation 17 of the
Social Security Regulations 2018. Every paragraph (c) and all modules are made up.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.nz_case_formula import read_case_formula

NZ = "nz/regulation/regulation/public/2018/0202/regulation/17"
LEAD = "The base rate is as follows:"
A = (
    "for a single beneficiary under the age of 25 years, the maximum weekly rate of a "
    "benefit that the beneficiary would have been entitled to receive:"
)
B = "for a single beneficiary with 1 or more dependent children,—"
FIRST = (
    "the maximum weekly rate of a benefit that the beneficiary is entitled to receive, "
    "before any abatement or deduction; plus"
)
SECOND = (
    "the maximum annual rate of family tax credit (divided by 52) that is payable in "
    "respect of an eldest dependent child:"
)
ISSUE = f"2\n{LEAD}\na\n{A}\nb\n{B}\ni\n{FIRST}\nii\n{SECOND}\nc\n"
PLAIN = ISSUE + "for any other beneficiary, the maximum weekly rate of a benefit."
AGE = ISSUE + "for a beneficiary with a partner under the age of 18 years, $44."
COUNT = ISSUE + "for a couple with 2 or more dependent children, $44."

RATE, CREDIT = "weekly_benefit_rate", "annual_family_tax_credit_for_eldest_child"
SINGLE, CHILDREN = "beneficiary_is_single", "dependent_children_count"
EXACT = f"{RATE} + {CREDIT} / weeks"
IN_B = f"{SINGLE} and {CHILDREN} >= least_children"
CONSTANTS = {"least_children": (1, B), "age_limit": (25, A), "weeks": (52, SECOND)}
FACTS = [
    {SINGLE: single, CHILDREN: children, "age": age, RATE: 300, CREDIT: credit}
    for single, children, age, credit in [
        (True, 1, 30, 5200),
        (True, 2, 30, 2600),
        (True, 0, 24, 5200),
        (True, 0, 25, 5200),
        (True, 0, 26, 5200),
        (False, 0, 30, 5200),
        (False, 1, 30, 5200),
    ]
]


def passes(law, formulas, citation=NZ, versions=()):
    """Whether the formula check accepts a module, with every output asserted."""

    def rule(name, kind, dtype, formula, quotes):
        return {
            "name": name,
            "kind": kind,
            "entity": "Person",
            "dtype": dtype,
            "period": "Week",
            "source": citation,
            "versions": [{"effective_from": "2020-01-01", "formula": formula}],
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "formula",
                            "source": {
                                "corpus_citation_path": citation,
                                "excerpt": quote,
                            },
                        }
                        for quote in quotes
                    ]
                }
            },
        }

    rules = [
        rule(name, "parameter", "Integer", str(value), [quote])
        for name, (value, quote) in CONSTANTS.items()
    ]
    quotes = [LEAD, A, B, FIRST, SECOND]
    rules += [
        rule(name, "derived", "Money", text, quotes) for name, text in formulas.items()
    ]
    rules[-1]["versions"] += versions
    constants = {name: value for name, (value, _quote) in CONSTANTS.items()}
    cases = []
    for number, given in enumerate(FACTS):
        known = {**constants, **given}
        for name, text in formulas.items():
            run = sc._execute_formula_text(
                text, environment=known, constant_environment=constants
            )
            known[name] = float(sc._formula_execution_runtime_value(run))
        output = {name: known[name] for name in formulas}
        case = {"name": f"case {number}", "period": "2021-01-01"}
        cases.append({**case, "input": given, "output": output})
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
        law,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    found = {getattr(issue, "check", "") for issue in analysis.issues}
    return "complete-source-unit:tests/formula-branch-unwitnessed" not in found


def base_rate(in_b=EXACT, condition=IN_B, last="0"):
    other = f"if {SINGLE} and age < age_limit: {RATE} else: {last}"
    return {"base_rate": f"if {condition}: {in_b} else: {other}"}


@pytest.mark.parametrize("law", [PLAIN, AGE, COUNT])
def test_the_right_rule_passes_whatever_the_next_paragraph_prints(law):
    assert passes(law, base_rate())
    assert passes(law, base_rate(f"{CREDIT} / 52 + {RATE}"))
    # "Not the word 'plus': with '; and' the items are joined too."
    assert passes(law.replace("; plus", "; and"), base_rate())
    # Other countries keep the joined clause.
    assert passes(law, base_rate(), "us/regulation/7/1") is (law == PLAIN)


def test_the_paragraph_and_the_yearly_amount_can_have_rules_of_their_own():
    own = {"rate_with_children": EXACT}
    assert passes(AGE, {**own, **base_rate("rate_with_children")})
    credit = {"weekly_family_tax_credit": f"{CREDIT} / weeks"}
    assert passes(AGE, {**credit, **base_rate(f"{RATE} + weekly_family_tax_credit")})
    # The rule for the paragraph is right, but the others get it.
    assert not passes(AGE, {**own, **base_rate(RATE, last="rate_with_children")})


@pytest.mark.parametrize(
    "formula",
    [
        RATE,  # leaves out (ii)
        f"{RATE} + {CREDIT}",  # leaves out the division
        f"{CREDIT} / weeks",  # leaves out (i)
        f"({RATE} + {CREDIT}) / weeks",
        f"{RATE} / weeks + {CREDIT}",
        f"{RATE} - {CREDIT} / weeks",
        f"{RATE} + {CREDIT} * weeks",
        f"{RATE} + {CREDIT} / 12",
        f"{RATE} + {CREDIT} / weeks + 1",
        f"{CREDIT} + {CREDIT} / weeks",
        f"max({RATE}, {CREDIT} / weeks)",
    ],
)
def test_a_wrong_formula_is_refused(formula):
    assert not passes(AGE, base_rate(formula))
    assert not passes(COUNT, base_rate(formula))


@pytest.mark.parametrize(
    "condition",
    [
        f"{CHILDREN} >= least_children",  # never asks who is single
        SINGLE,  # never asks for children
        f"{SINGLE} or {CHILDREN} >= least_children",
        f"{SINGLE} and {CHILDREN} < least_children",
        f"not {SINGLE} and {CHILDREN} >= least_children",
        "age >= age_limit",
    ],
)
def test_the_right_formula_on_another_case_is_refused(condition):
    assert not passes(AGE, base_rate(condition=condition))


def test_a_second_version_is_refused():
    later = [{"effective_from": "2030-01-01", "formula": RATE}]
    assert not passes(AGE, base_rate(), versions=later)


@pytest.mark.parametrize(
    "old, new",
    [
        (LEAD, "The base rate is the sum of the following:"),
        (LEAD, "The base rate is the highest of the following:"),
        (LEAD, "The base rate is calculated as follows:"),
        (LEAD, "The base rate is $5. It is as follows:"),
        (LEAD, "If the rate is due, it is as follows:"),
        ("c\nfor a", "c\nfor each"),
        ("a\nfor a single beneficiary under", "a\nthe rate for a beneficiary under"),
        ("\nc\n", "\nd\n"),
        ("\nb\n", "\nab\n"),
        ("\nii\n", "\niii\n"),
        ("2\nThe", "ii\nThe"),
        ("with 1 or more", "without 1 or more"),
        ("1 or more", "1 or 2"),
        ("1 or more", "at least 1"),
        ("children,—", "children, whose rate is not reduced,—"),
        ("; plus", "; or"),
        ("family tax credit (", "family tax credit, if any ("),
        ("dependent child:", "dependent child (divided by 2):"),
        ("dependent child:", "dependent child."),
        ("dependent child:", "dependent child, reduced by any fee:"),
        ("before any abatement", "increased by 5% before any abatement"),
        ("a single beneficiary with 1 or more dependent children", "a beneficiary"),
    ],
)
def test_a_doubtful_list_keeps_the_joined_clause(old, new):
    assert AGE.count(old) == 1
    assert _reading(AGE) is not None
    assert _reading(AGE.replace(old, new)) is None


@pytest.mark.parametrize("before", ["", "2\n", "a\n", "i\n", "b\ni\n"])
def test_a_text_with_few_labels_is_not_read(before):
    assert _reading(f"{before}The levy is the rate (divided by 52).") is None


def _reading(text):
    """What is read of the clause that holds the division, as the check cuts clauses."""

    branches = sc.recognize_source_structure(text, corpus_citation_path=NZ)
    clauses = sc._source_clause_spans(text, branches=branches, corpus_citation_path=NZ)
    start, end = next((a, b) for a, b, clause in clauses if "(divided by 52)" in clause)
    return read_case_formula(text, start, end)
