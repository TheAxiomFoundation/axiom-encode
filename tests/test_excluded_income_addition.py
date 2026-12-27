"""Title 26 adds the income that sections 911, 931 and 933 leave out."""

import ast
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import excluded_income_addition as addition
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text as numbers,
)

# The stored texts of 26 U.S.C. 24(b), 151(d) and 151(d)(5).
UNITS = json.loads(
    Path(__file__)
    .with_name("fixtures")
    .joinpath("excluded_income_addition", "units.json")
    .read_text("utf8")
)
CREDIT = "us/statute/26/24/b"
PHRASE = (
    "increased by any amount excluded from gross income under section 911, 931, or 933."
)
INCOME = "adjusted_gross_income"
ONE = "income_excluded_from_gross_income"
THREE = [f"gross_income_excluded_under_section_{n}" for n in (911, 931, 933)]
OUTPUT = "modified_adjusted_gross_income"


def findings(citation, formula, source=None):
    """What the two number checks say about one rule for the sentence."""

    source = UNITS[citation] if source is None else source
    end = source.index(PHRASE) + len(PHRASE)
    sentence = source[source.rindex("the term", 0, end) : end]
    names = [
        node.id for node in ast.walk(ast.parse(formula)) if isinstance(node, ast.Name)
    ]
    inputs = list(dict.fromkeys(names))
    module = citation.replace("us/statute/", "us:statutes/") + "#"
    payload = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": citation}},
        "inputs": [
            {
                "name": name,
                "entity": "TaxUnit",
                "dtype": "Money",
                "period": "Year",
                "unit": "USD",
            }
            for name in inputs
        ],
        "rules": [
            {
                "name": OUTPUT,
                "kind": "derived",
                "entity": "TaxUnit",
                "dtype": "Money",
                "period": "Year",
                "unit": "USD",
                "source": "26 USC",
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": citation,
                                    "excerpt": sentence,
                                },
                            }
                        ]
                    }
                },
                "versions": [{"effective_from": "2025-01-01", "formula": formula}],
            }
        ],
    }
    cases = []
    for amounts in ((40_000, 0, 0, 0), (40_000, 7_000, 0, 0), (90_000, 5_000, 300, 20)):
        case = dict(zip(inputs, amounts))
        cases.append(
            {
                "name": f"case {len(cases)}",
                "period": {
                    "period_kind": "tax_year",
                    "start": "2026-01-01",
                    "end": "2026-12-31",
                },
                "input": {f"{module}input.{key}": v for key, v in case.items()},
                "output": {module + OUTPUT: eval(formula, {}, case)},  # noqa: S307
            }
        )
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=numbers,
        extract_numeric_grounding_occurrences=(
            extract_typed_numeric_occurrences_from_text
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    asked = analysis.source_numeric_occurrence_values.count(933)
    refused = [
        str(issue)
        for issue in analysis.issues
        if getattr(issue, "check", None) == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
        and "section 911" in issue
    ]
    return asked, refused


@pytest.mark.parametrize("citation", UNITS)
@pytest.mark.parametrize(
    "formula",
    [
        f"{INCOME} + {ONE}",
        f"{ONE} + {INCOME}",
        " + ".join([INCOME, *THREE]),
        f"{INCOME}_of_the_taxpayer + ({' + '.join(THREE)})",
    ],
)
def test_the_sum_shows_the_sentence(citation, formula):
    assert findings(citation, formula) == (0, [])


@pytest.mark.parametrize("citation", UNITS)
@pytest.mark.parametrize(
    "formula",
    [
        pytest.param(f"{INCOME} - {ONE}", id="minus"),
        pytest.param(" - ".join([INCOME, *THREE]), id="minus each of the three"),
        pytest.param(INCOME, id="the excluded income left out"),
        pytest.param(f"{INCOME} * 1", id="left out, times one"),
        pytest.param(" + ".join([INCOME, *THREE[:2]]), id="one of the three left out"),
        pytest.param(f"{INCOME} + {ONE} + {ONE}", id="excluded income twice"),
        pytest.param(f"{INCOME} + {ONE} * 2", id="excluded income times two"),
        pytest.param(
            " + ".join([INCOME, *THREE, THREE[2]]), id="one of the three twice"
        ),
        pytest.param(ONE, id="only the excluded income"),
        pytest.param(" + ".join(THREE), id="only the three excluded amounts"),
        pytest.param(f"{INCOME} + 933", id="plus 933"),
        pytest.param(f"{INCOME} + tips", id="another income"),
    ],
)
def test_other_formulas_stay_refused(citation, formula):
    asked, (finding,) = findings(citation, formula)
    assert asked == 0
    assert "Write it as one plain sum of names" in finding
    # 933 is no value, so the finding doesn't ask for one.
    assert "No matching formula value" not in finding


def numbers_asked(text, citation=CREDIT):
    values = sorted(
        item.value
        for item in sc.complete_source_numeric_recall_occurrences(
            text, corpus_citation_path=citation, extract_numeric_occurrences=numbers
        )
    )
    return [value for value in values if value >= 911]


def test_the_three_sections_are_recorded_as_labels():
    text = f"adjusted gross income {PHRASE}"
    found = labels.us_code_discharges(text, corpus_citation_path=CREDIT)
    assert [text[slice(*item.span)] for item in found] == ["911", "931", "933"]
    assert {text[slice(*item.matched)] for item in found} == {PHRASE[:-1]}
    assert {item.rule for item in found} == {labels.RULE_US_SECTION_LIST}


@pytest.mark.parametrize(
    ("words", "asked"),
    [
        (PHRASE, []),
        (PHRASE.replace(".", ";"), []),
        (f"{PHRASE} The first 933 dollars don't count.", [933]),
        # An amount behind the list, or a number that isn't one of the three.
        (PHRASE.replace("933", "$933"), [933]),
        (PHRASE.replace("933.", "933 dollars."), [933]),
        (PHRASE.replace("933", "1,933"), [1933]),
        (PHRASE.replace("933", "950"), [950]),
        (PHRASE.replace("933.", "933.5 units."), [933.5]),
        # Other words around the list.
        (PHRASE.replace("increased", "reduced"), [933]),
        (PHRASE.replace("any amount excluded", "any amount included"), [933]),
        (PHRASE.replace(", or 933", ", and 933"), [933]),
        ("under section 911, 931, or 933.", [933]),
    ],
)
def test_the_numbers_that_stay_asked_for(words, asked):
    assert numbers_asked(f"The amount is adjusted gross income {words}") == asked


@pytest.mark.parametrize(
    "citation",
    ["us/statute/42/24/b", "us-ny/statute/26/24/b", "us/regulation/26/24/b"],
)
def test_other_laws_are_read_as_before(citation):
    assert numbers_asked(f"adjusted gross income {PHRASE}", citation) == [933]


def test_a_sentence_with_a_second_operation_is_read_as_before():
    source = (
        "(1) Definition For purposes of this subsection, the term “modified adjusted "
        "gross income” means adjusted gross income reduced by the deduction for tips "
        f"and {PHRASE}"
    )
    (finding,) = findings(CREDIT, f"{INCOME} + {ONE}", source)[1]
    assert "No matching formula value for `933`" in finding
    # Without the second operation the same rule shows the sentence.
    source = source.replace("reduced by the deduction for tips and ", "")
    assert findings(CREDIT, f"{INCOME} + {ONE}", source) == (0, [])


def test_an_operation_in_the_words_above_counts_as_well():
    text = f"adjusted gross income {PHRASE}"

    def clause(above):
        return sc.SourceStructureBranch(
            ("1", "a"),
            "formula-clause",
            "(a)",
            text,
            100,
            100 + len(text),
            computation_chapeaux=((0, len(above), above),),
        )

    plain, reduced = clause("The income is—"), clause("The income is reduced by—")
    reading = sc._excluded_income_reading(plain, path=CREDIT)
    assert reading.text == text.replace("911, 931, or 933", "###, ###, or ###")
    assert sc._excluded_income_reading(reduced, path=CREDIT) is None


def test_a_longer_number_is_no_section():
    for words in (PHRASE, PHRASE.replace("933.", "933), or")):
        assert len(addition.additions(words, corpus_citation_path=CREDIT)) == 1
    for words in ("933.5 units", "933,000 units", "933 units", "933"):
        text = PHRASE.replace("933.", words)
        assert addition.additions(text, corpus_citation_path=CREDIT) == ()


@pytest.mark.parametrize(
    ("formula", "states_it"),
    [
        ("adjusted_gross_income + foreign_earned_income_exclusion", True),
        ("adjusted_gross_income + excluded_income + excluded_income", False),
        ("adjusted_gross_income - excluded_income", False),
        ("adjusted_gross_income * excluded_income", False),
        ("adjusted_gross_income + tips + excluded_income", False),
        ("tips + adjusted_gross_income + excluded_income", False),
        ("adjusted_gross_income + modified_adjusted_gross_income", False),
        ("excluded_income + excluded_allowance", False),
        ("income + excluded_income", False),
        ("adjusted_gross_income + excluded_income + 1", False),
        ("adjusted_gross_income + max(0, excluded_income)", False),
        ("adjusted_gross_income + excluded_amount_fixed_here", False),
        ("adjusted_gross_income + excluded_911_931_and_933", True),
        ("adjusted_gross_income + excluded_911 + excluded_income", False),
        ("adjusted_gross_income", False),
        ("not a formula", False),
    ],
)
def test_what_counts_as_the_sum(formula, states_it):
    expression = sc._parse_formula_expression(formula)
    fixed = {"excluded_amount_fixed_here": 500}
    assert addition.is_the_sum(expression, fixed) is states_it
