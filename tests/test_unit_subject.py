"""A sentence whose subject is the unit supports a rule on the unit.

The source-scope check reads each cited sentence alone. "A participant is
disqualified" makes a sentence one about a person. When every other cited
sentence names the unit and its members, that check left them out as mixed,
and a rule on the unit was refused for the one sentence about a member.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.harness.unit_subject import states_a_result_for_the_unit
from axiom_encode.harness.validator_pipeline import find_source_scope_consistency_issues

NOTE = (
    "Categorical eligibility (basic or expanded) does not exist when a "
    "participant is disqualified."
)

BASIC = (
    "Basic categorical eligibility (BCE) exists when the budgetary unit does not "
    "have a participant who is disqualified."
)

UNIT = [
    # The unit is the subject; the member is in its description.
    "An EU with a member who is disqualified for trafficking cannot be eligible.",
    "A financial group containing a member disqualified for a transfer is disqualified.",
    "The entire AG is ineligible when a client refuses to cooperate.",
    # The condition comes first.
    "If any member is disqualified, the household is ineligible.",
    "When a participant is disqualified, then the budgetary unit does not qualify.",
    # The unit is the subject of the condition of "eligibility exists".
    BASIC,
    "Expanded categorical eligibility (ECE) exists when all of the following apply "
    "to the budgetary unit:",
    # What is applied to the unit.
    "Resource standards are applied to NA budgetary units when a participant is "
    "disqualified.",
    "This limit applies to a household with a disqualified member.",
    # An instruction about the unit.
    "Consider EUs with all members eligible for SSI as categorically eligible.",
    "Do not consider an EU categorically eligible if a member is disqualified.",
    # Marks before the sentence, a later sentence, a wrapped line.
    "(2) The household is ineligible if a member is disqualified.",
    "NOTE: The household is ineligible if a member is disqualified.",
    "A member is disqualified for one year. The household remains eligible.",
    "The\nhousehold is ineligible if a member is disqualified.",
    "Disqualified members\n\nThe household is ineligible.",
]

PERSON = [
    NOTE,
    "A participant is disqualified when the household does not cooperate.",
    "An individual is ineligible if the household is disqualified.",
    "If the household is disqualified, the individual is ineligible.",
    # Something of the unit is not the unit.
    "The household member is ineligible.",
    "A household's member is disqualified.",
    "The AG member must cooperate or is disqualified.",
    "Household income is counted for the individual.",
    "The household size is reduced by the disqualified member.",
    # The unit is an object, or is only named.
    "The member is disqualified from the household.",
    "Consider the member of a household eligible.",
    "The rule applies to any participant of a household.",
    "The rule applies to household members.",
    "Expanded eligibility exists when a participant of the household is eligible.",
    "Expanded eligibility exists when a participant who applies to the household "
    "is eligible.",
    "Persons in the household are ineligible.",
    # A lower-case word is not a short name of a unit.
    "The ag is ineligible.",
    "",
]


@pytest.mark.parametrize("text", UNIT)
def test_the_unit_is_the_subject(text):
    assert states_a_result_for_the_unit(text)


@pytest.mark.parametrize("text", PERSON)
def test_a_person_is_the_subject(text):
    assert not states_a_result_for_the_unit(text)


def _issues(entity: str, *excerpts: str, field: str = "excerpt") -> list[str]:
    return find_source_scope_consistency_issues(
        yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "rules": [
                    {
                        "name": "unit_categorically_eligible",
                        "kind": "derived",
                        "entity": entity,
                        "dtype": "Judgment",
                        "period": "Month",
                        "metadata": {
                            "proof": {
                                "atoms": [
                                    {
                                        "path": "versions[0].formula",
                                        "kind": "condition",
                                        "source": {
                                            "corpus_citation_path": "us-xx/manual/1",
                                            field: excerpt,
                                        },
                                    }
                                    for excerpt in excerpts
                                ]
                            }
                        },
                        "versions": [
                            {"effective_from": "2026-01-01", "formula": "input_fact"}
                        ],
                    }
                ],
            }
        )
    )


@pytest.mark.parametrize("entity", ["Household", "SnapUnit", "TaxUnit", "Family"])
def test_a_unit_rule_with_a_sentence_about_the_unit_passes(entity):
    assert _issues(entity, BASIC, NOTE) == []
    assert _issues(entity, NOTE, BASIC) == []


@pytest.mark.parametrize("entity", ["Household", "SnapUnit", "TaxUnit", "Family"])
def test_a_unit_rule_with_only_sentences_about_a_person_is_refused(entity):
    ends = "A participant is disqualified for one year."
    for excerpts in ([NOTE], [ends], [NOTE, ends]):
        (issue,) = _issues(entity, *excerpts)
        assert "individual/person/member-scoped" in issue


@pytest.mark.parametrize("field", ["excerpt", "quote"])
def test_both_spellings_of_a_proof_text_are_read_alike(field):
    assert _issues("Household", BASIC, NOTE, field=field) == []
    assert len(_issues("Household", NOTE, field=field)) == 1


def test_a_person_rule_from_a_sentence_about_the_unit_is_still_refused():
    (issue,) = _issues("Person", "The household is ineligible for the benefit.")

    assert "is declared on `Person`" in issue
