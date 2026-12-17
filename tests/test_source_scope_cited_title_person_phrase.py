"""Two readings the plural unit nouns must not take (#2620).

1. A unit noun inside the title of a cited section ("... as defined in
   Section 12.40: Ineligible Households may be eligible") names that section,
   not the subject of the sentence.
2. A person noun that opens a sentence and is qualified by the unit
   ("Participants in households with income ...") is mixed for each person
   noun the check reads, not only for "members".

Each kept case below is a unit sentence that the two rules must not release.
All source text here is synthetic.
"""

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v


def document(excerpt: str, entity: str = "Person") -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "resident_may_take_part",
                    "kind": "derived",
                    "entity": entity,
                    "dtype": "Judgment",
                    "period": "Month",
                    "versions": [
                        {"effective_from": "2025-01-01", "formula": "lives_in_home"}
                    ],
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


CITED_TITLE = (
    "Residents of shared care homes who are treated as residents of "
    "institutions as defined in Section 12.40: Ineligible Households may be "
    "eligible to take part in the program."
)


@pytest.mark.parametrize(
    "text",
    [
        CITED_TITLE,
        # A code designator before the number, and a space before the colon.
        CITED_TITLE.replace("Section 12.40:", "12 ABC 361.240 :"),
        CITED_TITLE.replace(
            "as defined in Section 12.40:", "as specified 12 ABC 361.240:"
        ),
        CITED_TITLE.replace("Section 12.40:", "§ 12-40(b):"),
        # A connective inside the title, and a second unit noun in it.
        CITED_TITLE.replace(
            "Ineligible Households", "Treatment of Ineligible Households"
        ),
        CITED_TITLE.replace(
            "Ineligible Households", "Ineligible Households and Families"
        ),
    ],
)
def test_unit_noun_in_a_cited_section_title_is_not_the_subject(text):
    assert v._classify_source_scope(text) is None
    assert not v.find_source_scope_consistency_issues(document(text))


def test_same_sentence_without_the_title_reads_the_same():
    assert (
        v._classify_source_scope(CITED_TITLE.replace(": Ineligible Households", ""))
        is None
    )


@pytest.mark.parametrize(
    "text",
    [
        # A title-cased unit noun that is in no citation title.
        "Eligible Households must have income at or below this level.",
        "Under this part, Ineligible Households are not eligible for the benefit.",
        # A number without a separator is a year or a count, not a section.
        "The count for 2024: Eligible Households must have income at or below this level.",
        "The rule for group 12: Eligible Households must have income at or below this level.",
        # One capitalized word after the colon opens a statement.
        "The test is set in Section 12.40: Households with income at or below "
        "this level are eligible.",
        # A number that opens the text, alone or after its designator, heads
        # the text's own provision.
        "Section 12.40: Ineligible Households are not eligible for the benefit.",
        "12.40: Ineligible Households are not eligible for the benefit.",
        "(a) Section 12.40: Ineligible Households are not eligible for the benefit.",
        "See Section 12.40: Ineligible Households are not eligible for the benefit.",
        "see Section 12.40: Ineligible Households are not eligible for the benefit.",
        # A wrapped line does not supply the words before the number.
        "The rule is stated below\nSection 12.40: Ineligible Households are "
        "not eligible for the benefit.",
        # The same at the start of a line or of a sentence inside the text.
        "The rule is stated below.\nSection 12.40: Ineligible Households are "
        "not eligible for the benefit.",
        "The rule is stated below. Section 12.40: Ineligible Households are "
        "not eligible for the benefit.",
        # The title must stand on the line of the colon.
        "Care homes are treated as defined in Section 12.40:\nIneligible "
        "Households are not eligible for the benefit.",
        # A cited title, then a new sentence whose subject is the unit.
        "Shared care homes are described in Section 12.40: Ineligible "
        "Households. Households with income at or below this level are eligible.",
        # A cited title, then the unit as subject in the same sentence.
        "Subject to the terms stated in Section 12.40: Ineligible Households, "
        "households with income at or below this level are eligible.",
    ],
)
def test_unit_sentence_near_a_number_or_a_title_stays_unit(text):
    assert v._classify_source_scope(text) == "unit"
    assert v._classify_source_unit_entity(text) == "household"
    assert any(
        "Source scope mismatch" in issue
        for issue in v.find_source_scope_consistency_issues(document(text))
    )


def test_cited_title_without_a_unit_noun_keeps_a_person_reading():
    # Only a unit reading can be withdrawn; a person sentence stays person.
    text = (
        "Each participant who lives in a home as defined in Section 12.40: "
        "Group Living Arrangements is ineligible."
    )
    assert v._classify_source_scope(text) == "person"
    assert any(
        "Source scope mismatch" in issue
        for issue in v.find_source_scope_consistency_issues(document(text, "Household"))
    )


@pytest.mark.parametrize(
    "noun",
    [
        "Participants",
        "Applicants",
        "Recipients",
        "Claimants",
        "Clients",
        "Aliens",
        "Members",
        "All participants",
        "A participant",
    ],
)
@pytest.mark.parametrize(
    "rest",
    [
        "in households with income at or below this level must be treated as eligible.",
        "in households that receive the benefit are eligible.",
        "of the budgetary unit with income at or below this level are eligible.",
    ],
)
def test_person_noun_qualified_by_the_unit_is_mixed(noun, rest):
    text = f"{noun} {rest}"
    if noun == "A participant":
        text = text.replace("are eligible", "is eligible")
    assert v._classify_source_scope(text) is None
    assert not v.find_source_scope_consistency_issues(document(text))
    assert not v.find_source_scope_consistency_issues(document(text, "Household"))


@pytest.mark.parametrize(
    "text",
    [
        "Households with income at or below this level are eligible.",
        # By design (#2568): a bare fragment without a person noun.
        "households with income at or below this level",
        # The unit is the subject; the person noun is inside its phrase.
        "Households of participants in the program are eligible.",
        "Households with participants in the program are eligible.",
        # Coordination, not a phrase that qualifies the person noun.
        "Participants and households with income below the limit are eligible.",
        "Participants, households with income below the limit, are eligible.",
        # The head noun is no person noun: a test of the unit.
        "Resources of households with income below the limit count toward "
        "the eligibility test.",
        "Applications of households with income below the limit are eligible "
        "for expedited handling.",
        # Another preposition does not make the unit a qualifier of persons.
        "Participants from households with income below the limit are eligible.",
        # The person phrase is inside a unit sentence, not at its start.
        "Households are eligible when the number of participants in the "
        "household is below the limit.",
    ],
)
def test_unit_sentence_with_a_person_noun_stays_unit(text):
    assert v._classify_source_scope(text) == "unit"
    assert any(
        "Source scope mismatch" in issue
        for issue in v.find_source_scope_consistency_issues(document(text))
    )
