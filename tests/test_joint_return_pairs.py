"""One amount for a joint return and one for every other return in one clause."""

import copy

import pytest
import yaml

from axiom_encode.harness import joint_return_pairs as pairs
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us/statute/26/151/d/5"
MODULE = "us:statutes/26/151/d/5#"
# 26 U.S.C. 151(d)(5)(C)(iii)(I), here as a unit of its own.
SENTENCE = (
    "In the case of any taxpayer for any taxable year, the $6,000 amount in clause (i) "
    "shall be reduced (but not below zero) by 6 percent of so much of the taxpayer’s "
    "modified adjusted gross income as exceeds $75,000 ($150,000 in the case of a joint "
    "return)."
)
BRACKET = " ($150,000 in the case of a joint return)"
INCOME = "modified_adjusted_gross_income"
JOINT, OTHER = (
    "amount_for_each_person_joint_return",
    "amount_for_each_person_other_return",
)


def reduced(threshold):
    return f"max(0, base_amount - reduction_rate * max(0, {INCOME} - {threshold}))"


def rule(name, value, excerpt, **fields):
    kind = "amount" if fields.get("kind") == "parameter" else "formula"
    return {
        "name": name,
        "dtype": "Money",
        "unit": "USD",
        **fields,
        "source": "26 USC 151(d)(5)(C)(iii)(I)",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": kind,
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": excerpt,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2025-01-01", "formula": str(value)}],
    }


def result(name, formula, excerpt=SENTENCE):
    return rule(name, formula, excerpt, kind="derived", entity="TaxUnit", period="Year")


def module(results, *, joint=150_000, other=75_000, sentence=SENTENCE):
    printed = "exceeds $75,000" + (BRACKET if BRACKET in sentence else "")
    amounts = [
        rule("base_amount", 6000, "the $6,000 amount", kind="parameter"),
        rule("threshold_joint", joint, printed, kind="parameter"),
        rule("threshold_other", other, printed, kind="parameter"),
        rule("reduction_rate", 0.06, "6 percent", kind="parameter")
        | {"dtype": "Rate", "unit": "rate"},
    ]
    return {
        "format": "rulespec/v1",
        "module": {
            "summary": sentence,
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [
            {
                "name": INCOME,
                "entity": "TaxUnit",
                "dtype": "Money",
                "period": "Year",
                "unit": "USD",
            }
        ],
        "rules": [
            *amounts,
            *(copy.deepcopy(item) for item in results),
        ],
    }


def cases(**outputs):
    """Seven incomes; each output is a function of the income."""

    return [
        {
            "name": f"income {income}",
            "period": {
                "period_kind": "tax_year",
                "start": "2026-01-01",
                "end": "2026-12-31",
            },
            "input": {f"{MODULE}input.{INCOME}": income},
            "output": {
                MODULE + name: round(value(income), 2)
                for name, value in outputs.items()
            },
        }
        for income in (50_000, 75_000, 75_100, 100_000, 150_000, 150_100, 300_000)
    ]


def over(threshold, rate=0.06):
    return lambda income: max(0, 6000 - rate * max(0, income - threshold))


RIGHT = [
    result(JOINT, reduced("threshold_joint")),
    result(OTHER, reduced("threshold_other")),
]
RIGHT_CASES = cases(**{JOINT: over(150_000), OTHER: over(75_000)})


def every_finding(payload, companion_cases, source=SENTENCE, citation=CITATION):
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).replace(
            CITATION, citation
        ),
        source,
        corpus_citation_path=citation,
        test_cases=companion_cases,
        extract_numeric_occurrences=(
            extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_numeric_grounding_occurrences=(
            extract_typed_numeric_occurrences_from_text
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    return list(analysis.issues)


def findings(*args, **kwargs):
    return [
        str(issue)
        for issue in every_finding(*args, **kwargs)
        if getattr(issue, "check", None) == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    ]


def test_two_results_show_the_clause():
    assert every_finding(module(RIGHT), RIGHT_CASES) == []


def test_the_bracket_alone_asked_for_the_second_result():
    sentence = SENTENCE.replace(BRACKET, "")
    single = [result(OTHER, reduced("threshold_other"), sentence)]
    payload = module(single, sentence=sentence)
    assert every_finding(payload, cases(**{OTHER: over(75_000)}), source=sentence) == []


def test_later_results_of_the_same_kind_may_read_them():
    later = [
        result("deduction_joint_return", f"{JOINT} * 2", "the $6,000 amount"),
        result("deduction_other_return", f"{OTHER} * 1", "the $6,000 amount"),
    ]
    outputs = {
        JOINT: over(150_000),
        OTHER: over(75_000),
        "deduction_joint_return": lambda income: 2 * over(150_000)(income),
        "deduction_other_return": over(75_000),
    }
    assert every_finding(module(RIGHT + later), cases(**outputs)) == []
    # Also when only one kind has a later result.
    del outputs["deduction_other_return"]
    assert every_finding(module(RIGHT + later[:1]), cases(**outputs)) == []


WRONG = {
    "thresholds swapped in the values": (
        module(RIGHT, joint=75_000, other=150_000),
        cases(**{JOINT: over(75_000), OTHER: over(150_000)}),
    ),
    "thresholds swapped in the formulas": (
        module(
            [
                result(JOINT, reduced("threshold_other")),
                result(OTHER, reduced("threshold_joint")),
            ]
        ),
        cases(**{JOINT: over(75_000), OTHER: over(150_000)}),
    ),
    "the amount for a joint return forgotten": (
        module([result(JOINT, reduced("threshold_other")), RIGHT[1]]),
        cases(**{JOINT: over(75_000), OTHER: over(75_000)}),
    ),
    "the amount for other returns forgotten": (
        module([RIGHT[0], result(OTHER, reduced("threshold_joint"))]),
        cases(**{JOINT: over(150_000), OTHER: over(150_000)}),
    ),
    "the rate forgotten in one result": (
        module(
            [
                RIGHT[0],
                result(
                    OTHER, reduced("threshold_other").replace("reduction_rate *", "")
                ),
            ]
        ),
        cases(**{JOINT: over(150_000), OTHER: over(75_000, rate=1)}),
    ),
    "only the joint result": (
        module(RIGHT[:1]),
        cases(**{JOINT: over(150_000)}),
    ),
    "one result never asserted": (
        module(RIGHT),
        cases(**{JOINT: over(150_000)}),
    ),
    "a later joint result reads the other one": (
        module(
            [
                *RIGHT,
                result("deduction_joint_return", f"{OTHER} * 2", "the $6,000 amount"),
            ]
        ),
        cases(
            **{
                JOINT: over(150_000),
                OTHER: over(75_000),
                "deduction_joint_return": lambda income: 2 * over(75_000)(income),
            }
        ),
    ),
    "two pairs of results, each half right": (
        module(
            [
                RIGHT[0],
                result(OTHER, reduced("150_000")),
                result("copy_joint", reduced("75_000")),
                result("copy_other", reduced("threshold_other")),
            ],
        ),
        cases(
            **{
                JOINT: over(150_000),
                OTHER: over(150_000),
                "copy_joint": over(75_000),
                "copy_other": over(75_000),
            }
        ),
    ),
    "names that say nothing about the return": (
        module(
            [
                result("amount_married", reduced("threshold_joint")),
                result("amount_single", reduced("threshold_other")),
            ]
        ),
        cases(amount_married=over(150_000), amount_single=over(75_000)),
    ),
}


@pytest.mark.parametrize("name", WRONG)
def test_these_files_stay_refused(name):
    payload, companion_cases = WRONG[name]
    (finding,) = findings(payload, companion_cases)
    assert "`joint` uses $150,000, `other` uses $75,000." in finding


def test_evidence_that_another_clause_uses_is_missing_for_the_clause(monkeypatch):
    # Both kinds of return are one clause, so there is one finding, on the clause.
    match = sc._unmatched_evidence_obligations

    def all_used(candidates, *, holders=None, **kwargs):
        if holders is None:
            return match(candidates, **kwargs)
        for branch, pieces in candidates.items():
            holders.update(dict.fromkeys(pieces, branch))
        return tuple(candidates)

    monkeypatch.setattr(sc, "_unmatched_evidence_obligations", all_used)
    (finding,) = findings(module(RIGHT), RIGHT_CASES)
    assert "counts once among clauses settled by cases" in finding


@pytest.mark.parametrize(
    ("words", "citation"),
    [
        ("in the case of joint returns", CITATION),
        ("in the case of a joint return or a surviving spouse", CITATION),
        ("in the case of a married individual filing a separate return", CITATION),
        ("in the case of a joint return", "us/statute/42/151/d/5"),
        ("in the case of a joint return", "us-ny/statute/26/151/d/5"),
    ],
)
def test_other_words_and_other_laws_are_read_as_before(words, citation):
    def change(value):
        return yaml.safe_load(
            yaml.safe_dump(value, width=10_000, allow_unicode=True).replace(
                "in the case of a joint return", words
            )
        )

    (finding,) = findings(
        change(module(RIGHT)),
        RIGHT_CASES,
        source=SENTENCE.replace("in the case of a joint return", words),
        citation=citation,
    )
    assert "names differ only in" not in finding


def test_each_result_uses_its_own_amount_of_every_pair():
    text = (
        "by 1 percent for each $2,000 ($4,000 in the case of a joint return) by which "
        "the income exceeds $75,000 ($150,000 in the case of a joint return)"
    )
    found = pairs.printed_pairs(text, corpus_citation_path=CITATION)
    assert [text[slice(*span)] for span in found.joint] == ["4,000", "150,000"]
    assert [text[slice(*span)] for span in found.other] == ["2,000", "75,000"]
    assert "`joint` uses $4,000 and $150,000, `other` uses $2,000 and" in found.advice


@pytest.mark.parametrize(
    "text",
    [
        "exceeds $75,000",
        "exceeds $75,000 ($75,000 in the case of a joint return)",
        "exceeds 75,000 (150,000 in the case of a joint return)",
        "exceeds $75,000 (twice such amount in the case of a joint return)",
        "exceeds $75,000.50 ($150,000 in the case of a joint return)",
        "exceeds $75,000 ($150,000 in the case of a joint return",
    ],
)
def test_no_pair(text):
    assert pairs.printed_pairs(text, corpus_citation_path=CITATION) is None


def test_names_pair_up_only_if_no_rule_mixes_them():
    formulas = {"limit_joint": "2", "limit_other": "1", "tax_on_other_income": "x"}
    assert pairs.paired_names(formulas) == {"limit_joint": "limit_other"}
    assert pairs.paired_names({"limit_joint": "2", "limit": "1"}) == {}
    for name, formula in (
        ("credit", "limit_joint"),
        ("credit_joint", "limit_other"),
        ("credit_other", "limit_joint"),
        ("credit_joint", "limit_joint + limit_other"),
        ("credit_joint_and_other", "limit_joint"),
        ("limit_joint", "limit_other * 2"),
    ):
        assert pairs.paired_names({**formulas, name: formula}) == {}
    assert pairs.paired_names({**formulas, "credit_joint": "limit_joint * 2"}) == {
        "limit_joint": "limit_other"
    }
