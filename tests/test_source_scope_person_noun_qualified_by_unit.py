"""A person noun qualified by the unit is no unit subject (#2620, case 2).

A person noun that opens the text and is qualified by its only unit noun ("Participants in households with income ...") is mixed for
the person nouns the check reads, not only for the member nouns.

Each kept case below is a unit sentence that must not be released.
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


def refused(text: str, entity: str = "Person") -> bool:
    return any(
        "Source scope mismatch" in issue
        for issue in v.find_source_scope_consistency_issues(document(text, entity))
    )


CITED_TITLE = (
    "Residents of shared care homes may take part if they are treated as "
    "residents of institutions as defined in Section 12.40: Household Income Test."
)


# Case 1 of #2620 (a unit noun in a cited section title) is not fixed: a safe
# structural form releases nothing on real data. These sentences guard a
# future attempt; each must stay unit-scoped.
@pytest.mark.parametrize(
    "text",
    [
        CITED_TITLE,
        CITED_TITLE.replace("Section 12.40:", "12 CMR 361.240 :"),
        CITED_TITLE.replace("Test.", "Test"),
        # (a) The sentence opens with no person noun.
        CITED_TITLE.replace("Residents of shared care homes", "They"),
        CITED_TITLE.replace("Residents of shared care homes", "The units"),
        CITED_TITLE.replace("Residents of shared care homes", "Shared care homes"),
        "The test is set in Section 12.40: Household Income Test.",
        "Section 12.40: Household Income Test.",
        "The rule is stated below. Section 12.40: Ineligible Households are "
        "not eligible for the benefit.",
        # (a) The person noun opens another sentence or another line.
        "Residents of shared care homes may take part. The terms are stated "
        "in Section 12.40: Household Income Test.",
        "Residents of shared care homes may take part: the terms are stated "
        "in Section 12.40: Household Income Test.",
        "Residents of shared care homes may take part\nas stated in Section "
        "12.40: Household Income Test.",
        # (b) No label of the list before the number.
        CITED_TITLE.replace("Section 12.40:", "policy 12.40:"),
        CITED_TITLE.replace("Section 12.40:", "12.40:"),
        CITED_TITLE.replace("in Section 12.40:", "at 8.30:"),
        CITED_TITLE.replace("in Section 12.40:", "at 1.5:"),
        CITED_TITLE.replace("in Section 12.40:", "in step 2.1:"),
        # (b) A number of another shape after a label.
        CITED_TITLE.replace("Section 12.40:", "Section 10-1-2024:"),
        CITED_TITLE.replace("Section 12.40:", "Section 1.1.2025:"),
        CITED_TITLE.replace("Section 12.40:", "Section 2024:"),
        # (c) The title does not end the sentence.
        CITED_TITLE.replace("Test.", "Test applies to them."),
        CITED_TITLE.replace("Test.", "Test Households with low income are eligible."),
        "Residents of shared care homes who are treated as residents of "
        "institutions as defined in Section 12.40: Ineligible Households may "
        "be eligible to take part in the program.",
        "Residents of shared care homes are treated as stated in Section "
        "12.40: The Household must have income at or below this level to be "
        "eligible.",
        # (c) One capitalized word is no title.
        "Residents of shared care homes are treated as stated in Section "
        "12.40: Households, with income below the limit, are eligible.",
        # (c) The title must stand on the line of the colon.
        CITED_TITLE.replace("12.40: Household", "12.40:\nHousehold"),
        # (d) Only the title is blanked: a unit after it is still read.
        CITED_TITLE + " Households with income at or below this level are eligible.",
        CITED_TITLE.replace(
            "Test.", "Test, and households with income below the limit are eligible."
        ),
        # A title-cased unit noun that is in no citation title.
        "Eligible Households must have income at or below this level.",
        "The count for 2024: Eligible Households must have income at or below this level.",
    ],
)
def test_unit_sentence_near_a_number_or_a_title_stays_unit(text):
    assert v._classify_source_scope(text) == "unit"
    assert v._classify_source_unit_entity(text) == "household"
    assert refused(text)


@pytest.mark.parametrize(
    "noun",
    ["Participants", "Applicants", "Recipients", "Claimants", "Clients", "Aliens"],
)
@pytest.mark.parametrize(
    "rest",
    [
        "in households with income at or below this level must be treated as eligible.",
        "in households that receive the benefit are eligible.",
        "in the household whose income is at or below this level are eligible.",
        "in households in which the income is at or below this level are eligible.",
        "of the budgetary unit with income at or below this level are eligible.",
    ],
)
def test_person_noun_qualified_by_the_unit_is_mixed(noun, rest):
    text = f"{noun} {rest}"
    assert v._classify_source_scope(text) is None
    assert not refused(text)
    assert not refused(text, "Household")
    assert v._classify_source_scope(f"All {text[0].lower()}{text[1:]}") is None


@pytest.mark.parametrize(
    "text",
    [
        "Households with income at or below this level are eligible.",
        # By design (#2568): a bare fragment without a person noun.
        "households with income at or below this level",
        # The unit word is no noun there: no qualifying continuation follows.
        "Recipients of household benefits are not counted; the household is "
        "eligible if income is below the limit.",
        "Participants in households are counted, and households with income "
        "below the limit are eligible.",
        "Participants in the household. The household is eligible if its "
        "income is below the standard.",
        # The person noun does not open the first sentence of the text.
        "This part states the income test. Participants in households with "
        "income below the limit are eligible.",
        "It is eligible when income is below the limit. Participants in "
        "households that are eligible must register.",
        # Another unit noun stands in the text, of any kind, before or after.
        "The assistance unit is eligible if income is below the standard. "
        "Participants in households that exceed the standard are ineligible.",
        "The SNAP unit must meet the income test. Clients in households with "
        "elderly members are exempt.",
        "The tax unit must meet the income test. Clients in households with "
        "elderly members are exempt.",
        "Participants in households with income below the limit and "
        "households with resources below the limit are eligible.",
        "Participants in households with income below the limit are eligible "
        "if the assistance unit meets the resource test.",
        "Participants in households with income below the limit are eligible "
        "if the Family meets the resource test.",
        "Participants in Households With Elderly Members\nThe household is "
        "eligible if its income is below the limit.",
        # A second sentence can name the unit by another word.
        "Participants in households that apply as a group are listed. The "
        "group is eligible if its income is below the limit.",
        "Participants in households that apply as a group are listed; it is "
        "eligible if its income is below the limit.",
        "Participants in households that apply as a group are listed\nIt is "
        "eligible if its income is below the limit.",
        # A taxpayer is read as a tax unit, so it counts as a unit noun.
        "Claimants in households that file a joint return are listed. In the "
        "case of a taxpayer, there shall be allowed as a credit against the "
        "tax imposed an amount for the taxable year.",
        "Claimants in households that file a joint return with a taxpayer "
        "are allowed a credit for the taxable year",
        # No qualifying continuation after the only unit word.
        "Recipients of household benefits must meet the income eligibility test.",
        "Participants in households are eligible if income is below the limit.",
        # The unit is named before the person sentence.
        "Households with income below the limit are eligible. Participants in "
        "the household that get the benefit must register for work.",
        "The household is eligible if income is low.\n\nParticipants in "
        "households that get the benefit are listed on the form.",
        # The person phrase does not open a sentence.
        "Households are eligible if: participants in the household that get "
        "the benefit have income below the limit.",
        "Eligible are participants in households with income below the limit.",
        # A clause after a colon does not open a sentence for this rule.
        "The income test: participants in households with income below the "
        "limit are eligible.",
        "Income of participants in households with a low income counts toward "
        "the household eligibility test.",
        # The unit is the subject; the person noun is inside its phrase.
        "Households of participants in the program are eligible.",
        # Coordination, not a phrase that qualifies the person noun.
        "Participants and households with income below the limit are eligible.",
        "Applicants and participants in households with income below the "
        "limit are eligible.",
        # The head noun is no person noun: a test of the unit.
        "Resources of households with income below the limit count toward "
        "the eligibility test.",
        # Another preposition does not make the unit a qualifier of persons.
        "Participants from households with income below the limit are eligible.",
    ],
)
def test_unit_sentence_with_a_person_noun_stays_unit(text):
    assert v._classify_source_scope(text) == "unit"
    assert refused(text)


# The sentences of the first review round, with their reading at the base
# (0.2.2454). The two rules change none of them.
REVIEW_ROUND_1 = [
    ("Households described in 7 CFR 273.1: Household Concept are eligible.", "unit"),
    (
        "Households that meet the terms of Section 12.40: Ineligible Households are not eligible for the benefit.",
        "unit",
    ),
    (
        "Care homes are treated as stated in Section 12.40: Ineligible Households and households in them are not eligible.",
        "unit",
    ),
    (
        "The terms are stated in Section 12.40: Ineligible Households; households with income below the limit are eligible.",
        "unit",
    ),
    (
        "The terms are stated in Section 12.40: Income and Deductions Households with income below the limit are eligible.",
        "unit",
    ),
    (
        "The test is set in Section 12.40: The Household must have income at or below this level to be eligible.",
        "unit",
    ),
    (
        "The test is set in Section 12.40: A Household with income at or below this level is eligible.",
        "unit",
    ),
    (
        "The test is set in Section 12.40: All Households with income at or below this level are eligible.",
        "unit",
    ),
    (
        "The test is set in Section 12.40: Each Household must meet the income test.",
        "unit",
    ),
    (
        "As required by policy 400-28-45: Budgetary Units with income over the standard are ineligible.",
        "unit",
    ),
    (
        "As required by policy 400-28-45: An Assistance Unit with income over the standard is ineligible.",
        "unit",
    ),
    (
        "The rule is stated in 12-101: SNAP Households are eligible if income is below the limit.",
        "unit",
    ),
    (
        "The rule is stated in 12-101: Eligible Households must have income at or below this level.",
        "unit",
    ),
    (
        "The rule is stated in 12-101: Categorically Eligible Households are exempt from the resource test.",
        "unit",
    ),
    (
        "The rule is stated in 12-101: Households With Elderly Members Are Eligible For The Deduction.",
        "unit",
    ),
    (
        "The rule is stated in 12-101: Filing Units with income below the standard are eligible.",
        "unit",
    ),
    (
        "Under the policy effective 10-1-2024: Categorically Eligible Households are exempt from the resource test.",
        "unit",
    ),
    (
        "The limits changed as of 1.1.2025: All Households must meet the gross income test.",
        "unit",
    ),
    (
        "For gross income over 1,500.00: Large Households are ineligible for the benefit.",
        "unit",
    ),
    (
        "The office opens at 8.30: Eligible Households may apply for the benefit then.",
        "unit",
    ),
    (
        "The ratio is set at 1.5: Eligible Households receive the higher allotment.",
        "unit",
    ),
    (
        "The test applies in step 2.1: Elderly Households must meet the net income test.",
        "unit",
    ),
    (
        "The groups below are eligible under 12.40: Households With Elderly Members, Households With Disabled Members.",
        None,
    ),
    (
        "The following are eligible: Households With Elderly Members and Households With Children.",
        None,
    ),
    ("Eligibility manual 273.9: Household Income Limits", "unit"),
    (
        "Eligibility manual 273.9: Household Income Limits\nThe gross limit is 130 percent of the poverty level.",
        "unit",
    ),
    ("Food stamp manual section 12.40: Household Eligibility Standards", "unit"),
    (
        "Households are eligible if they meet the terms\nthat are stated in Section 12.40: Household Income Test.",
        "unit",
    ),
    (
        "They are eligible if they meet the terms stated in Section 12.40: Household Income Test.",
        "unit",
    ),
    (
        "It is eligible when it passes the test in Section 12.40: Household Income Test.",
        "unit",
    ),
    (
        "The unit is eligible when it passes the test in Section 12.40: Household Income Test.",
        "unit",
    ),
    (
        "Income is counted as stated in Section 12.40: Household Income and Resources.",
        "unit",
    ),
    (
        "The rule is stated in 12-101: Tax Unit Income must be below the limit for the credit.",
        "unit",
    ),
    (
        "The test is set in Section 12.40: The Family must have income at or below this level to be eligible.",
        "unit",
    ),
    (
        "Members of households are counted, and households with income below the limit are eligible.",
        None,
    ),
    (
        "Participants in households are counted, and households with income below the limit are eligible.",
        "unit",
    ),
    (
        "Households with income below the limit are eligible. Participants in the household must register for work.",
        "unit",
    ),
    (
        "Households with income below the limit are eligible. Members of the household must register for work.",
        None,
    ),
    (
        "Households are eligible if: participants in the household have income below the limit.",
        "unit",
    ),
    (
        "Households are eligible if one of these is met: (a) recipients in the household get the benefit; (b) income is low.",
        "unit",
    ),
    (
        "Recipients of household benefits are not counted; the household is eligible if income is below the limit.",
        "unit",
    ),
    (
        "Recipients of household utility allowances: the household is eligible for the standard allowance.",
        "unit",
    ),
    (
        "Child in household count: the household is eligible when income is below the standard.",
        "unit",
    ),
    (
        "Participant in household surveys. The household is eligible if income is below the limit.",
        "unit",
    ),
    (
        "Clients of household services agencies refer households, and households with income below the limit are eligible.",
        "unit",
    ),
    (
        "Applicants and participants in households with income below the limit are eligible.",
        "unit",
    ),
    ("Eligible are participants in households with income below the limit.", "unit"),
    (
        "Income of participants in households is counted toward the household eligibility test.",
        "unit",
    ),
    (
        "The household is eligible.\nParticipants in households are listed on the form.",
        "unit",
    ),
    (
        "The household is eligible.\n\nParticipants in households are listed on the form.",
        "unit",
    ),
    (
        "Households are eligible when all participants in the household meet the income test.",
        None,
    ),
    (
        "Aliens in households are not counted. Households with income below the limit are eligible.",
        "unit",
    ),
    (
        "Child of household head income is excluded from the household income test.",
        "unit",
    ),
    (
        "Children of households that are eligible receive free meals; households must have income below 130 percent.",
        None,
    ),
    (
        "Applicants in household size 3 or more: the household income limit is 2,000.",
        "unit",
    ),
    (
        "1. Recipients in the household. The household is eligible if its income is below the standard.",
        "unit",
    ),
    (
        "Households with income below the limit are eligible; claimants of household benefits must report changes.",
        "unit",
    ),
]


@pytest.mark.parametrize(("text", "scope"), REVIEW_ROUND_1)
def test_review_sentences_keep_their_base_reading(text, scope):
    assert v._classify_source_scope(text) == scope
