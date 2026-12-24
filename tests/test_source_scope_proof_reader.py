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
    # Neither text hides the other: together they name no single scope.
    assert v._rule_proof_source_contexts(
        yaml.safe_load(document(atom(excerpt=PERSON_TEXT, quote=UNIT_TEXT)))["rules"][0]
    ) == [
        ("excerpt", PERSON_TEXT),
        ("excerpt", UNIT_TEXT),
        ("corpus_citation_path", CITATION),
    ]
    assert refused(document(atom(excerpt="The rule applies.", quote=UNIT_TEXT)))


def test_metadata_proof_takes_precedence_over_rule_proof():
    extra = {"proof": {"atoms": [atom(quote=UNIT_TEXT)]}}
    assert issues(document(atom(excerpt=PERSON_TEXT), extra=extra)) == []


@pytest.mark.parametrize("place", PLACES)
def test_a_path_without_text_still_gives_no_scope(place):
    # Also not the module summary: a cited path is not rule-specific text.
    assert issues(document(atom(), place=place, summary=UNIT_TEXT)) == []


@pytest.mark.parametrize("quote", ["", "  ", 7, None])
def test_a_quote_without_text_is_no_evidence(quote):
    assert issues(document(atom(quote=quote), summary=UNIT_TEXT)) == []
