"""The source scope check reads the proof atoms that proof validation reads.

Proof validation takes an atom's text from ``source.excerpt`` or
``source.quote``, and the atoms from ``rules[].metadata.proof``, or from
``rules[].proof`` when the rule has no ``metadata.proof``. The scope check read
one spelling of each, so another spelling passed without being compared. All
source text here is synthetic.
"""

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v
from axiom_encode.harness.proof_validator import validate_rulespec_proofs

UNIT_TEXT = "The household is eligible for the benefit."
PERSON_TEXT = "Each individual is eligible for the benefit."
CITATION = "us/regulation/99/1"
PLACES = ("metadata", "rule")


def atom(**source):
    return {
        "path": "versions[0].formula",
        "kind": "formula",
        "source": {"corpus_citation_path": CITATION, **source},
    }


def document(*atoms, place="metadata", entity="Person", summary=None, extra=None):
    proof = {"atoms": list(atoms)}
    rule = {
        "name": "benefit_eligible",
        "kind": "derived",
        "entity": entity,
        "dtype": "Judgment",
        "period": "Month",
        "versions": [{"effective_from": "2025-01-01", "formula": "true"}],
        **({"metadata": {"proof": proof}} if place == "metadata" else {"proof": proof}),
        **(extra or {}),
    }
    payload = {"format": "rulespec/v1", "rules": [rule]}
    if summary is not None:
        payload["module"] = {"summary": summary}
    return yaml.safe_dump(payload, sort_keys=False)


def issues(content):
    return v.find_source_scope_consistency_issues(content)


def refused(content):
    return any("Source scope mismatch" in issue for issue in issues(content))


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("field", ["excerpt", "quote"])
def test_each_spelling_that_proof_validation_accepts_is_compared(place, field):
    content = document(atom(**{field: UNIT_TEXT}), place=place)

    proof = validate_rulespec_proofs(content, source_texts={CITATION: UNIT_TEXT})
    assert proof.passed and proof.atoms_checked == 1
    assert refused(content)
    # The finding is the one that the usual spelling gives.
    assert issues(content) == issues(document(atom(excerpt=UNIT_TEXT)))


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("field", ["excerpt", "quote"])
def test_a_rule_that_agrees_with_its_text_still_passes(place, field):
    assert issues(document(atom(**{field: PERSON_TEXT}), place=place)) == []
    assert (
        issues(document(atom(**{field: UNIT_TEXT}), place=place, entity="Household"))
        == []
    )


def test_an_atom_with_both_fields_is_read_in_both():
    assert refused(document(atom(excerpt="The rule applies.", quote=UNIT_TEXT)))


def test_metadata_proof_takes_precedence_over_rule_proof():
    extra = {"proof": {"atoms": [atom(quote=UNIT_TEXT)]}}
    assert issues(document(atom(excerpt=PERSON_TEXT), extra=extra)) == []


@pytest.mark.parametrize(
    ("entity", "excerpt", "quote"),
    [
        ("Person", UNIT_TEXT, PERSON_TEXT),
        ("Household", PERSON_TEXT, UNIT_TEXT),
        ("TaxUnit", UNIT_TEXT, "The tax unit is eligible for the credit."),
    ],
)
def test_a_quote_does_not_release_what_the_excerpt_refuses(entity, excerpt, quote):
    usual = issues(document(atom(excerpt=excerpt), entity=entity))
    assert usual
    assert issues(document(atom(excerpt=excerpt, quote=quote), entity=entity)) == usual


def test_a_path_without_text_under_metadata_gives_no_scope():
    # Also not the module summary: a cited path is not rule-specific text.
    assert issues(document(atom(), summary=UNIT_TEXT)) == []


@pytest.mark.parametrize("source", [{}, {"excerpt": "The rule applies."}])
def test_a_rule_level_proof_without_a_scope_leaves_the_summary_compared(source):
    assert refused(document(atom(**source), place="rule", summary=UNIT_TEXT))


def test_a_rule_level_text_does_not_release_what_the_summary_refuses():
    assert refused(document(atom(quote=PERSON_TEXT), place="rule", summary=UNIT_TEXT))


@pytest.mark.parametrize(
    ("citation", "entity", "formula", "excerpt", "quote"),
    [
        (
            "us/regulation/42/435/118",
            "Person",
            "household_income <= limit and age < 19",
            "The household is eligible when household income is at or below 133 percent.",
            "Each child is eligible under this section.",
        ),
        (
            "us/statute/26/36B",
            "TaxUnit",
            "true",
            "The household is eligible for the credit.",
            "Household income for the taxable year is determined under § 36B(d).",
        ),
    ],
)
def test_a_quote_opens_no_exemption(citation, entity, formula, excerpt, quote):
    def content(**source):
        payload = yaml.safe_load(document(atom(**source), entity=entity))
        rule = payload["rules"][0]
        rule["name"] = "child_eligible"
        rule["versions"][0]["formula"] = formula
        rule["metadata"]["proof"]["atoms"][0]["source"]["corpus_citation_path"] = (
            citation
        )
        return yaml.safe_dump(payload)

    usual = issues(content(excerpt=excerpt))
    assert usual
    assert issues(content(excerpt=excerpt, quote=quote)) == usual


@pytest.mark.parametrize("quote", ["", "  ", 7, None])
def test_a_quote_without_text_is_no_evidence(quote):
    assert issues(document(atom(quote=quote), summary=UNIT_TEXT)) == []
