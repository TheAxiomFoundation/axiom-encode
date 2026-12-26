"""A counting method's name holds "household" but states no household test (#3141).

The first two texts are sentences of Minnesota's Medicaid manual as #3141 quotes
them; the part the issue leaves out is filled with the words of the other
sentence. All other source text here is made up.
"""

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v

MA_SENTENCE = (
    "When these situations arise, people are eligible for MA if their PAI is below "
    "100% FPG using the MinnesotaCare income methodology and household composition "
    "rules."
)
MCRE_SENTENCE = (
    "People whose PAI is equal to or greater than 100% FPG, but equal to or less "
    "than 133% FPG using the MinnesotaCare income methodology and household "
    "composition rules are eligible for MinnesotaCare."
)


def refused(*excerpts: str, entity: str = "Person", field: str = "excerpt") -> bool:
    content = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "qualifies_for_program",
                    "kind": "derived",
                    "entity": entity,
                    "dtype": "Judgment",
                    "period": "Month",
                    "versions": [
                        {"effective_from": "2025-01-01", "formula": "meets_limit"}
                    ],
                    "metadata": {
                        "proof": {
                            "atoms": [
                                {
                                    "path": "versions[0].formula",
                                    "kind": "formula",
                                    "source": {field: excerpt},
                                }
                                for excerpt in excerpts
                            ]
                        }
                    },
                }
            ],
        }
    )
    return any(
        "Source scope mismatch" in issue
        for issue in v.find_source_scope_consistency_issues(content)
    )


RELEASED = [
    MCRE_SENTENCE,
    "People are eligible using household composition rules if their income is low.",
    "Applicants are eligible under the household income methodology if income is low.",
    "Applicants qualify under the income rules and household income methodology.",
    "Individuals are eligible if income is below the limit for the household size, by income.",
    "Persons are eligible if income is below the limit for the applicable household "
    "size and they are residents with low income.",
    "Children are eligible if the limit for a household size of three is not exceeded "
    "by their income.",
    "People with a household size of three are eligible if their income is low.",
    "Persons are eligible if the limit for their household size is met by income.",
    "An individual is allowed aid by household composition, by income and by need.",
    "A person may enroll if income is below the limit for the person's modified "
    "adjusted gross income household, by income.",
    "For this program, a child may enroll under the household income methodology.",
    "(2) Applicants may enroll under the household composition rules, by income.",
]


@pytest.mark.parametrize("text", RELEASED)
def test_method_name_beside_a_person_subject_is_no_household_test(text):
    # The text alone still reads as a unit: only a Person rule is released.
    assert v._classify_source_scope(text) == "unit"
    assert not refused(text)
    assert not refused(text, field="quote")
    assert not refused(text, entity="Household")


def test_the_sister_sentence_stays_accepted():
    assert not refused(MA_SENTENCE)
    assert not refused(MA_SENTENCE, MCRE_SENTENCE)


@pytest.mark.parametrize(
    "text",
    [
        # The four tests of the issue, alone and with a person in the sentence.
        "A household is eligible if its income is low.",
        "A household is eligible if income is low for people aged 65 or older.",
        "The household's income must not exceed the limit.",
        "For people aged 65 or older, the household's income must not exceed the limit.",
        "Applicants are eligible if the household's income does not exceed the limit.",
        "Households with low income are eligible.",
        "Households with people aged 65 or older are eligible.",
        "The household composition must include a parent to meet the requirement.",
        "For people to be eligible, the household composition must include parents with income.",
        "People are eligible if the household composition includes parents with income.",
        "People are eligible if income is low and the household composition must "
        "include parents with income.",
        "People are eligible under the income rules and household composition must "
        "include parents with income.",
        "People are eligible with a household composition of two parents with income.",
        "People are eligible for a household composition of two parents with income.",
        "People are eligible with household composition in which parents have income.",
        # The size is the subject of its own predicate.
        "People are eligible if the household size is three or more, by income.",
        "Household size must be three or more for people to be eligible.",
        # A noun after the name makes another thing of it.
        "People are eligible under the household size requirement.",
        "People are eligible using household composition rules that require income.",
        # Household income is an amount of the household, not a method.
        "People are eligible if household income is below the limit.",
        "People are eligible under the household income limit.",
        # The subject is not a person.
        "Eligibility is decided using household composition rules, by income.",
        "The benefit is set by household size, with income counted.",
        "Child support is counted using household composition rules, by income.",
        "People's income is counted using household composition rules, by income.",
        # Another unit, named or meant, in the text.
        "People are eligible using household composition rules if the household has "
        "low income.",
        "People are eligible using household composition rules if the family has low "
        "income.",
        "People are eligible using household composition rules if the unit has low "
        "income.",
        "People are eligible using household composition rules. It must have low income.",
        # Each sentence needs its own person subject.
        "People may apply. Eligibility is set using household composition rules, by income.",
        "Households with low income are eligible. People are counted using household "
        "composition rules.",
        "Household composition rules\n\nPeople are eligible if income is low.",
    ],
)
def test_household_test_is_still_refused_on_person(text):
    assert v._classify_source_scope(text) == "unit"
    assert refused(text)


def test_another_excerpt_with_a_household_test_keeps_the_refusal():
    assert refused(MCRE_SENTENCE, "A household is eligible if its income is low.")


def test_other_unit_entities_are_judged_as_before():
    assert refused(MCRE_SENTENCE, entity="TaxUnit")
