"""A person subject left out of a unit count is no unit-scoped test.

"Sanctioned participants are not included when determining the budgetary
unit size" states a person-level effect: the unit noun sits only in the object
that the person subject is left out of. The scope check read the object as a
unit test and refused a `Person` rule. The structural rule in
`_person_subject_unit_object_sentence_spans` removes only that unit reading;
another sentence that supplies a unit reading keeps it.

Each kept case below is a unit reading that must still refuse a `Person` rule.
All source text here is synthetic.
"""

from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v


def document(excerpt: str, entity: str = "Person") -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "sanctioned_participant_size_contribution",
                    "kind": "derived",
                    "entity": entity,
                    "dtype": "Count",
                    "period": "Month",
                    "versions": [{"effective_from": "2025-01-01", "formula": "0"}],
                    "metadata": {
                        "proof": {
                            "atoms": [
                                {
                                    "path": "versions[0].formula",
                                    "kind": "formula",
                                    "source": {"excerpt": excerpt},
                                }
                            ]
                        }
                    },
                }
            ],
        }
    )


def refused(text: str, entity: str = "Person") -> bool:
    return any(
        "Source scope mismatch" in issue
        for issue in v.find_source_scope_consistency_issues(document(text, entity))
    )


RELEASED = (
    "Sanctioned participants are not included when determining the budgetary "
    "unit size or when assigning a benefit level.",
    "Sanctioned participants are not included when determining the budgetary "
    "unit size, or when assigning a benefit level.",
    "A sanctioned member is excluded from the household benefit.",
    "Ineligible members shall not be counted in determining the household income.",
    "The sanctioned members are disregarded in computing the household allotment.",
    "Sanctioned participants are not included when determining the budgetary "
    "unit size or when assigning a benefit level.\n\nThey are included when "
    "determining the utility amount.",
)


@pytest.mark.parametrize("text", RELEASED)
def test_person_subject_left_out_of_a_unit_object_is_not_unit_scoped(text):
    assert v._classify_source_scope(text) is None
    assert not refused(text)


@pytest.mark.parametrize("text", RELEASED)
def test_without_the_rule_the_released_sentences_are_refused(text):
    # Mutant proof: the structural rule alone releases these sentences.
    with patch.object(
        v,
        "_unit_reading_rests_on_person_subject_sentences",
        return_value=False,
    ):
        assert refused(text)


@pytest.mark.parametrize(
    "text",
    [
        # The subject is the unit.
        "The household is ineligible for the benefit.",
        "Budgetary units are not included when determining the benefit level.",
        "Households with sanctioned members are excluded from the benefit level.",
        # The subject holds a unit noun.
        "Household members are not included when determining the household benefit.",
        # A bare singular head is no noun phrase subject.
        "Sanctioned participant is not included when determining the "
        "budgetary unit benefit level.",
        # A relative clause or a possessive follows the person noun.
        "Members who are sanctioned are excluded from the household benefit.",
        "Sanctioned participants' income is counted in the household income.",
        # The object holds a condition, not only what the person is left out of.
        "Sanctioned participants are excluded if the household income exceeds "
        "the standard.",
        "Sanctioned participants are not included when determining the "
        "budgetary unit benefit, and the household is ineligible.",
        # The verb is no inclusion effect.
        "Members are eligible when the household income is below the standard.",
        "Members are considered eligible in the household income test.",
        # A wrapped line is neither a sentence start nor a sentence end.
        "Income of sanctioned\nparticipants is counted in the budgetary unit income.",
        "Sanctioned participants are not included when determining the "
        "budgetary unit\nbenefit if the household income exceeds the standard.",
        # Another sentence still supplies the unit reading.
        "Sanctioned participants are not included when determining the "
        "budgetary unit size. The budgetary unit is eligible when its income "
        "is below the standard.",
        "Sanctioned participants are not included when determining the "
        "budgetary unit size; the household income test applies.",
    ],
)
def test_unit_reading_from_any_other_structure_still_refuses_a_person_rule(text):
    assert v._classify_source_scope(text) == "unit"
    assert refused(text)


@pytest.mark.parametrize("text", RELEASED)
def test_a_unit_rule_citing_the_sentence_is_not_refused(text):
    # The rule only removes a unit reading; it never adds a person reading.
    assert not refused(text, entity="Household")


def test_a_person_reading_is_kept():
    text = (
        "Each member is ineligible when sanctioned. Sanctioned members are not "
        "included when determining the household size."
    )
    assert v._classify_source_scope(text) == "person"
    assert refused(text, entity="Household")
