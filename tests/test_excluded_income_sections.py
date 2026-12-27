"""One sentence of title 26 names sections 911, 931 and 933; they are no amounts."""

import ast
import json
from pathlib import Path

import pytest
import yaml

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
    .joinpath("excluded_income_sections", "units.json")
    .read_text("utf8")
)
CREDIT = "us/statute/26/24/b"
PHRASE = (
    "increased by any amount excluded from gross income under section 911, 931, or 933"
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
        and "section 911" in str(issue)
    ]
    return asked, refused


@pytest.mark.parametrize("citation", UNITS)
@pytest.mark.parametrize("excluded", [ONE, " + ".join(THREE)], ids=["one", "three"])
def test_the_right_sum_needs_no_section_number(citation, excluded):
    assert findings(citation, f"{INCOME} + {excluded}") == (0, [])


def sentence(start="adjusted gross income", end="."):
    return (
        "(1) Definition For purposes of this subsection, the term “modified adjusted "
        f"gross income” means {start} {PHRASE}{end}"
    )


TAXPAYER = "the adjusted gross income of the taxpayer for the taxable year"


@pytest.mark.parametrize("start", ["adjusted gross income", TAXPAYER])
def test_the_three_sections_are_recorded_as_labels(start):
    text = sentence(start)
    found = labels.us_code_discharges(text, corpus_citation_path=CREDIT)
    assert [text[slice(*item.span)] for item in found] == ["911", "931", "933"]
    assert {text[slice(*item.matched)] for item in found} == {
        "section 911, 931, or 933"
    }
    assert {item.rule for item in found} == {labels.RULE_US_SECTION_LIST}
    assert findings(CREDIT, f"{INCOME} + {ONE}", text) == (0, [])
    broken = text.replace("excluded from", "excluded\nfrom")
    assert labels.us_code_discharges(broken, corpus_citation_path=CREDIT)


OTHER_SENTENCES = [
    pytest.param(sentence("taxable income"), id="another starting amount"),
    pytest.param(sentence("the adjusted gross income of the spouse"), id="spouse"),
    pytest.param(
        sentence("adjusted gross income reduced by the deduction for tips and"),
        id="lowered before",
    ),
    pytest.param(
        sentence(end=" and reduced by the deduction for tips."), id="lowered after"
    ),
    pytest.param(
        sentence("taxable income less adjusted gross income"), id="part of a difference"
    ),
    pytest.param(sentence(end="; and"), id="goes on"),
    pytest.param(sentence(end=".5 units."), id="a longer number"),
    pytest.param(sentence().replace("increased", "reduced"), id="reduced"),
    pytest.param(sentence().replace("or 933", "or $933"), id="an amount"),
    pytest.param(sentence().replace("or 933", "or 950"), id="another section"),
]


@pytest.mark.parametrize("text", OTHER_SENTENCES)
def test_any_other_sentence_is_read_as_before(text):
    assert not labels.excluded_income_sections(text, corpus_citation_path=CREDIT)


@pytest.mark.parametrize("text", OTHER_SENTENCES[:4])
def test_both_checks_still_ask_for_the_number_there(text):
    asked, (finding,) = findings(CREDIT, f"{INCOME} + {ONE}", text)
    assert asked == 1
    assert "No matching formula value for `933`" in finding


@pytest.mark.parametrize(
    "citation",
    ["us/statute/42/24/b", "us-ny/statute/26/24/b", "us/regulation/26/24/b"],
)
def test_other_laws_are_read_as_before(citation):
    text = sentence()
    assert not labels.excluded_income_sections(text, corpus_citation_path=citation)
    assert findings(citation, f"{INCOME} + {ONE}", text)[0] == 1


def test_the_same_number_elsewhere_is_still_asked_for():
    text = f"{sentence()} The first 933 dollars of the credit are paid at once."
    assert findings(CREDIT, f"{INCOME} + {ONE}", text)[0] == 1
