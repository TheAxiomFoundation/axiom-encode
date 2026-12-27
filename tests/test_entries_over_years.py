"""An entry settles every number of its phrase that the clause check asks for.

The clause check also asks for the year in "calendar year 2016". The section, the
modules and the cases are made up.
"""

import json

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITE = "us/statute/99/778"
PHRASE = (
    "the price percentage determined under section 4 by substituting “calendar year "
    "2025” for “calendar year 2016”"
)
TEXT = (
    "(a) The allowance is $2,500.\n\n"
    "(b) The allowance shall be increased by an amount equal to such dollar amount "
    f"multiplied by {PHRASE}."
)
INCREASE = "increase_of_the_allowance"


def entry(text, words, phrase=PHRASE):
    return dict(
        citation_path=CITE,
        source_text_sha256=rr.text_sha256(text),
        physical_start=text.index(phrase),
        text=phrase,
        reading="names_a_class",
        operand_words=[words],
        reason="Synthetic",
        not_examined=["meaning"],
        reviewer_must_verify=["meaning"],
        author="A",
        reviewer="Model B",
        reviewed_at="2026-01-01",
        review_evidence="docs/validator-checks.md",
    )


def asked(
    monkeypatch,
    *,
    listed=True,
    text=TEXT,
    words=("price", "percentage"),
    shares=(0.1, 0.02),
    phrase=PHRASE,
):
    """What the check says about the numbers of the computation in (b)."""

    def rule(name, kind, provision, formula, **more):
        versions = [{"effective_from": "2026-01-01", "formula": formula}]
        made = {"name": name, "kind": kind, "dtype": "Money", "versions": versions}
        return made | {"source": f"99 USC 778({provision})"} | more

    of_a_person = {"entity": "Person", "period": "Year"}
    payload = {
        "format": "rulespec/v1",
        "inputs": [{"name": "price_percentage", "dtype": "Rate"} | of_a_person],
        "rules": [
            rule("allowance", "parameter", "a", "2500"),
            rule(
                INCREASE, "derived", "b", "allowance * price_percentage", **of_a_person
            ),
        ],
    }
    cases = [
        {
            "period": "2026",
            "input": {"price_percentage": share},
            "output": {INCREASE: 2500 * share},
        }
        for share in shares
    ]
    rows = rr.parse(json.dumps(entry(text, list(words), phrase))) if listed else ()
    with monkeypatch.context() as patch:
        patch.setattr(rr, "load", lambda: rows)
        issues = sc.analyze_complete_source_unit(
            json.dumps(payload),
            text,
            corpus_citation_path=CITE,
            test_cases=cases,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
    return [
        str(issue)
        for issue in issues
        if issue.check == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
        and "such dollar amount" in str(issue)
    ]


def test_the_years_of_the_phrase(monkeypatch):
    assert asked(monkeypatch, listed=False)
    assert not asked(monkeypatch)


def test_a_year_outside_the_phrase_stays(monkeypatch):
    text = TEXT.replace("multiplied by", "for calendar year 2030, multiplied by")
    assert text != TEXT
    assert asked(monkeypatch, text=text)
    # So does the year behind a phrase that ends before it.
    assert asked(monkeypatch, phrase=PHRASE.partition(" for “")[0])


def test_an_entry_without_its_pair_or_its_fact(monkeypatch):
    assert asked(monkeypatch, shares=(0.1,))
    assert asked(monkeypatch, words=("wage", "percentage"))
