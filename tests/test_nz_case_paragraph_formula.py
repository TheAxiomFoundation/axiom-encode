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
UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"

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
ISSUE = f"2\nThe base rate is as follows:\na\n{A}\nb\n{B}\ni\n{FIRST}\nii\n{SECOND}\n"
PLAIN = "for any other beneficiary, the maximum weekly rate of a benefit."
AGE = "for a beneficiary with a partner under the age of 18 years, a rate of $44."
COUNT = "for a couple with 2 or more dependent children, a rate of $44."

RATE, CREDIT = "weekly_benefit_rate", "annual_family_tax_credit_for_eldest_child"
SINGLE, CHILDREN = "beneficiary_is_single", "dependent_children_count"
EXACT = f"{RATE} + {CREDIT} / weeks"
IN_B = f"{SINGLE} and {CHILDREN} >= least_children"
LEAD = "The base rate is as follows:"


def excerpt_rule(name, formula, excerpts, kind="derived", dtype="Money"):
    atoms = [
        {
            "path": "versions[0].formula",
            "kind": "formula",
            "source": {"corpus_citation_path": NZ, "excerpt": excerpt},
        }
        for excerpt in excerpts
    ]
    return {
        "name": name,
        "kind": kind,
        "entity": "Person",
        "dtype": dtype,
        "period": "Week",
        "source": NZ,
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
        "metadata": {"proof": {"atoms": atoms}},
    }


CONSTANTS = [
    excerpt_rule("least_children", "1", [B], "parameter", "Integer"),
    excerpt_rule("age_limit", "25", [A], "parameter", "Integer"),
    excerpt_rule("weeks", "52", [SECOND], "parameter", "Integer"),
]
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


def refused(law, rules, *, facts=FACTS, citation=NZ):
    """Whether the formula check finds no witness, with every output asserted."""

    text = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [
                {"name": name, "dtype": dtype, "entity": "Person", "period": "Week"}
                for name, dtype in [
                    (RATE, "Money"),
                    (CREDIT, "Money"),
                    (SINGLE, "Boolean"),
                    (CHILDREN, "Integer"),
                    ("age", "Integer"),
                ]
            ],
            "rules": [*CONSTANTS, *rules],
        }
    ).replace(NZ, citation)
    values = {"least_children": 1, "age_limit": 25, "weeks": 52}
    cases = []
    for number, given in enumerate(facts):
        known, output = {**values, **given}, {}
        for rule in rules:
            execution = sc._execute_formula_text(
                rule["versions"][-1]["formula"],
                environment=known,
                constant_environment=values,
            )
            value = sc._formula_execution_runtime_value(execution)
            known[rule["name"]] = output[rule["name"]] = value
        cases.append(
            {
                "name": f"case {number}",
                "period": "2021-01-01",
                "input": given,
                "output": {
                    k: float(v) if not isinstance(v, bool) else v
                    for k, v in output.items()
                },
            }
        )
    analysis = sc.analyze_complete_source_unit(
        text,
        law,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return UNWITNESSED in {getattr(issue, "check", "") for issue in analysis.issues}


def base_rate(in_b=EXACT, condition=IN_B, last="0"):
    formula = (
        f"if {condition}: {in_b} else: "
        f"if {SINGLE} and age < age_limit: {RATE} else: {last}"
    )
    return [excerpt_rule("base_rate", formula, [LEAD, A, B, FIRST, SECOND])]


def law(last=AGE, first=ISSUE):
    return f"{first}c\n{last}\n"


# --- right rules --------------------------------------------------------------


@pytest.mark.parametrize("last", [PLAIN, AGE, COUNT])
def test_the_right_rule_passes_whatever_the_next_paragraph_prints(last):
    assert not refused(law(last), base_rate())
    assert not refused(law(last), base_rate(f"{CREDIT} / 52 + {RATE}"))
    # "The items are joined too with 'and'."
    joined = ISSUE.replace("; plus", "; and")
    quoted = [
        excerpt_rule("base_rate", base_rate()[0]["versions"][0]["formula"], [SECOND])
    ]
    assert not refused(law(last, joined), quoted)


@pytest.mark.parametrize("citation", ["us/regulation/7/1", "uk/regulation/1", ""])
def test_other_countries_keep_the_joined_clause(citation):
    assert not refused(law(PLAIN), base_rate(), citation=citation or NZ)
    if citation:
        assert refused(law(AGE), base_rate(), citation=citation)


def test_the_paragraph_can_have_a_rule_of_its_own():
    own = excerpt_rule("rate_with_children", EXACT, [B, FIRST, SECOND])
    whole = base_rate("rate_with_children")
    assert not refused(law(), [own, *whole])
    # The rule for the paragraph is right, but it is given to the others.
    swapped = base_rate(RATE, last="rate_with_children")
    assert refused(law(), [own, *swapped])


def test_the_yearly_amount_can_have_a_rule_of_its_own():
    weekly = excerpt_rule("weekly_family_tax_credit", f"{CREDIT} / weeks", [SECOND])
    assert not refused(
        law(), [weekly, *base_rate(f"{RATE} + weekly_family_tax_credit")]
    )


def test_a_paragraph_that_only_divides_is_read_too():
    text = (
        "The levy is—\na\nfor a red kite, the yearly levy (divided by 52):\n"
        "b\nfor a kite under the age of 18 years, $44."
    )
    reading = read_case_formula(text, 0, len(text))
    assert (reading.divisor, reading.added) == (52, frozenset())
    assert text[reading.start : reading.end].startswith("a\nfor a red kite")

    def states(formula):
        return reading.is_formula(formula, lambda node: getattr(node, "value", None))

    assert states("yearly_levy / 52")
    for wrong in (
        "yearly_levy",
        "yearly_levy / 12",
        "yearly_levy / 52 + 1",
        "fee / 52",
    ):
        assert not states(wrong)


# --- wrong rules --------------------------------------------------------------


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
        f"{RATE} + {CREDIT} / weeks + {CREDIT} / weeks",
        f"{CREDIT} + {CREDIT} / weeks",
        f"max({RATE}, {CREDIT} / weeks)",
    ],
)
def test_a_wrong_formula_is_refused(formula):
    for last in (AGE, COUNT):
        assert refused(law(last), base_rate(formula))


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
    assert refused(law(), base_rate(condition=condition))


def test_an_untested_version_is_refused():
    rules = base_rate()
    rules[0]["versions"].insert(0, {"effective_from": "2010-01-01", "formula": RATE})
    rules[0]["metadata"]["proof"]["atoms"][-1]["path"] = "versions[1].formula"
    assert refused(law(), rules)


def test_the_computation_has_to_be_quoted():
    formula = base_rate()[0]["versions"][0]["formula"]
    assert refused(law(), [excerpt_rule("base_rate", formula, [LEAD, A, B, AGE])])


# --- what isn't read ----------------------------------------------------------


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
        ("\nc\n", "\niii\n"),
        ("\nb\n", "\nab\n"),
        ("\nii\n", "\niii\n"),
        ("with 1 or more", "without 1 or more"),
        ("with 1 or more", "with not more than 1 or more"),
        ("1 or more", "1 or 2"),
        ("1 or more", "at least 1"),
        ("; plus", "; or"),
        ("; plus", "; less"),
        (
            "family tax credit (",
            "family tax credit, if any (",
        ),
        ("eldest dependent child:", "eldest dependent child (divided by 2):"),
        ("eldest dependent child:", "eldest dependent child."),
        ("eldest dependent child:", "eldest dependent child, reduced by any fee:"),
        ("before any abatement", "increased by 5% before any abatement"),
        ("a single beneficiary with 1 or more dependent children", "a beneficiary"),
    ],
)
def test_a_doubtful_list_keeps_the_joined_clause(old, new):
    text = law()
    assert _reading(text) is not None
    assert text.count(old) == 1
    assert _reading(text.replace(old, new)) is None


def test_an_i_after_h_is_not_read():
    letters = "".join(
        f"{letter}\nfor a {letter}{letter} kite, $5:\n" for letter in "abcdefg"
    )
    text = (
        f"The levy is—\n{letters}h\nfor a red kite, the yearly levy (divided by 52):\n"
    )
    for following in ("i\nfor a blue kite, $6.", "i\nthe fee; or\nii\n$5."):
        assert _reading(text + following) is None


def _reading(text):
    """What is read of the clause that holds the division, as the check cuts clauses."""

    branches = sc.recognize_source_structure(text, corpus_citation_path=NZ)
    return next(
        read_case_formula(text, start, end)
        for start, end, clause in sc._source_clause_spans(
            text, branches=branches, corpus_citation_path=NZ
        )
        if "(divided by 52)" in clause
    )
