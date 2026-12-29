"""A plural unit noun states the same unit scope as the singular one.

"Budgetary units ... are eligible" and "Households ... are eligible" name the
unit, as "The budgetary unit is eligible" does. Before the plural was read,
only a person phrase in the same sentence was seen, and a Household rule was
refused as a source scope mismatch.

All source text here is synthetic.
"""

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v


def document(excerpt: str, entity: str = "Household") -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "standard_allowance_eligible",
                    "kind": "derived",
                    "entity": entity,
                    "dtype": "Judgment",
                    "period": "Month",
                    "versions": [
                        {"effective_from": "2025-01-01", "formula": "receives_aid"}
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


# The shape of the refused unit: a plural unit subject, and a person phrase
# that qualifies it inside the same sentence.
PLURAL_WITH_PERSON = (
    "Budgetary units that receive energy assistance and have a participant who "
    "is elderly or disabled are eligible for the standard allowance."
)


@pytest.mark.parametrize(
    "text",
    [
        PLURAL_WITH_PERSON,
        PLURAL_WITH_PERSON.replace("Budgetary units", "Households"),
        PLURAL_WITH_PERSON.replace("Budgetary units", "BUDGETARY  UNITS"),
    ],
)
def test_a_plural_unit_subject_with_a_person_phrase_is_not_a_person_scope(text):
    assert v._classify_source_scope(text) is None
    assert v.find_source_scope_consistency_issues(document(text)) == []


@pytest.mark.parametrize(
    "text",
    [
        "Budgetary units that receive energy assistance are eligible for the "
        "standard allowance.",
        "Households that receive energy assistance are eligible for the "
        "standard allowance.",
    ],
)
def test_a_plural_unit_subject_reads_as_the_unit(text):
    assert v._classify_source_scope(text) == "unit"
    assert v._classify_source_unit_entity(text) == "household"
    assert v.find_source_scope_consistency_issues(document(text)) == []
    # The same text on a Person rule is still a mismatch, now in the unit
    # direction.
    issues = v.find_source_scope_consistency_issues(document(text, "Person"))
    assert len(issues) == 1 and issues[0].startswith("Source scope mismatch")


@pytest.mark.parametrize(
    "text",
    [
        # Known bad: a person subject alone stays a person scope.
        "A participant who is elderly or disabled is eligible for the "
        "standard allowance.",
        # A plural filing status is masked like the singular one; it is not
        # a unit subject.
        "Heads of households with a participant who is elderly or disabled "
        "are eligible for the standard allowance.",
    ],
)
def test_a_person_scope_is_still_refused_on_a_household_rule(text):
    issues = v.find_source_scope_consistency_issues(document(text))
    assert v._classify_source_scope(text) == "person"
    assert len(issues) == 1 and issues[0].startswith("Source scope mismatch")


def test_a_plural_unit_with_each_member_is_mixed_and_not_flagged():
    text = "Households are eligible only when each member is a resident."
    assert v._classify_source_scope(text) is None
    assert v.find_source_scope_consistency_issues(document(text)) == []
    assert v.find_source_scope_consistency_issues(document(text, "Person")) == []


@pytest.mark.parametrize("entity", ["SPMUnit", "TaxUnit", "Family"])
def test_plural_households_on_another_unit_entity_is_refused(entity):
    # Known bad, plural: the source names households, as the singular does.
    text = "Households with income below the standard are eligible."
    assert v._classify_source_unit_entity(text) == "household"
    issues = v.find_source_scope_consistency_issues(document(text, entity))
    assert len(issues) == 1 and issues[0].startswith("Source scope mismatch")


@pytest.mark.parametrize(
    "text",
    [
        "A participant who receives benefits in two households in the same month "
        "is disqualified.",
        "Each individual in households of three or more is eligible.",
    ],
)
def test_a_person_subject_next_to_plural_households_is_mixed(text):
    # As with the singular noun, a unit noun and a person subject in one
    # sentence is mixed: the check does not guess and flags neither entity.
    assert v._classify_source_scope(text) is None
    assert v.find_source_scope_consistency_issues(document(text)) == []
    assert v.find_source_scope_consistency_issues(document(text, "Person")) == []


@pytest.mark.parametrize(
    "text",
    [
        "Budgetary units' members who are elderly are eligible.",
        "Households’ members who are elderly are eligible.",
        "The household's members who are elderly are eligible.",
        "Budgetary unit\u2019s members who are elderly are eligible.",
    ],
)
def test_a_possessive_before_members_is_not_a_unit_subject(text):
    assert v._classify_source_scope(text) is None
    assert v._classify_source_unit_entity(text) is None
    assert v.find_source_scope_consistency_issues(document(text, "Person")) == []


@pytest.mark.parametrize(
    ("text", "entity"),
    [
        (
            "Families and households with income below the standard are eligible.",
            "Family",
        ),
        (
            "Tax units and households with income below the standard are eligible.",
            "TaxUnit",
        ),
        ("SPM units, unlike households, use a different income standard.", "SPMUnit"),
    ],
)
def test_two_plural_unit_kinds_stay_mixed(text, entity):
    assert v._classify_source_unit_entity(text) is None
    assert v.find_source_scope_consistency_issues(document(text, entity)) == []


@pytest.mark.parametrize(
    "text",
    [
        "Members of households that receive cash aid are eligible.",
        "Individuals in households that receive cash aid are eligible.",
        "Residents of households with income below the standard are eligible.",
        "Members of the household that receive cash aid are eligible.",
        "Individuals in the budgetary unit are eligible.",
        "(1) Members of households that receive cash aid are eligible.",
        "(a) Individuals in households with income below the standard are eligible.",
        "Section 5.\nMembers of households that receive cash aid are eligible.",
        "\u201cMembers of households that receive cash aid are eligible.\u201d",
    ],
)
def test_a_person_noun_qualified_by_the_unit_is_mixed(text):
    # A bare plural person noun heads the sentence; the unit noun only
    # qualifies it, so a Person rule on it is not refused.
    assert v._classify_source_scope(text) is None
    assert v.find_source_scope_consistency_issues(document(text, "Person")) == []


@pytest.mark.parametrize(
    "text",
    [
        "The household is eligible if the number of persons in the household is "
        "three or more.",
        "A household with children in the household is eligible for the deduction.",
        # A wrapped line is not a sentence start.
        "The household is eligible if the number of\npersons in the household "
        "is three or more.",
    ],
)
def test_a_person_noun_inside_a_unit_sentence_keeps_the_unit_reading(text):
    # Known bad: a Person rule on a household-subject sentence is refused.
    assert v._classify_source_scope(text) == "unit"
    issues = v.find_source_scope_consistency_issues(document(text, "Person"))
    assert len(issues) == 1 and issues[0].startswith("Source scope mismatch")


@pytest.mark.parametrize(
    "text",
    [
        "An assistance unit receiving Temporary Assistance for Needy Families is "
        "eligible.",
        "An assistance unit receiving Aid to Families with Dependent Children is "
        "eligible.",
    ],
)
def test_a_program_name_is_not_the_family_unit(text):
    assert v._classify_source_unit_entity(text) is None
    assert v.find_source_scope_consistency_issues(document(text)) == []


def test_a_needy_family_is_still_the_family_unit():
    text = "A needy family with income below the standard is eligible."
    assert v._classify_source_unit_entity(text) == "family"


OFFICE_NAMES = [
    "Family Community Resource Center",
    "Family Community Resource Centers",
    "Family and Community Resource Center",
    # The rule reads the form and holds no name.
    "Family Support Division",
    "Family Well Being Office",
]


@pytest.mark.parametrize("office", OFFICE_NAMES)
def test_an_office_name_is_not_the_family_unit(office):
    # Known good, for a Person rule and for a Household rule.
    person = f"A client who moves out of the {office} area is eligible for a transfer."
    unit = f"The SNAP unit is eligible if the {office} receives the report in time."
    assert v._classify_source_unit_entity(person) is None
    assert v.find_source_scope_consistency_issues(document(person, "Person")) == []
    assert v.find_source_scope_consistency_issues(document(unit)) == []


@pytest.mark.parametrize(
    "text",
    [
        "A family that reports to the Family Community Resource Center is eligible.",
        "The Family Community Resource Center tells the family that it is eligible. "
        "The family must sign the form.",
        # Other names and the unit itself keep the old reading.
        "A family in the community is eligible for the resource center.",
        "Each family is eligible for the community resource.",
        "The family community resource center staff is eligible.",
        # A name in the same sentence as a real family test, before and after it.
        "The Family Support Division finds that the family is eligible.",
        "If the family moves, the Family Support Division finds it eligible.",
        # Title case, where capital letters mark no name.
        "The Family Between Local Offices Is Eligible",
        "When the Family Contacts Another Office It Is Eligible",
        # A break in the run of capital letters, a line break and no word between.
        "The Family must tell the Local Office to be eligible.",
        "A Family\nCommunity Office staff member says the family is eligible.",
        "The Family Office is eligible when it reports the income.",
        # A family word that stays, in a sentence that is no family test by itself.
        "The Family Support Division finds that families with income below the "
        "limit are eligible.",
        "Families that report to the Family Support Division on time are eligible "
        "for the higher standard.",
        "The Family Support Division applies the income limit. A family loses aid "
        "when the last child turns 18.",
        # A run of capital letters that is a sentence, or a heading before one.
        "A Family Must Notify The Department within ten days of a change in income "
        "to remain eligible.",
        "A Family Whose Local Office approves the transfer is eligible for the "
        "increased standard amount.",
        "Family Size The Department counts each person who sleeps in the home and "
        "applies the income standard for that size.",
        "Eligible Family Income Department staff compare countable income with the "
        "limit that applies to the size.",
        "The Family Unit Agency workers interview is eligible for the standard when "
        "income is low.",
        "The Assisted Family Resides Outside Department housing and is eligible for "
        "the rent standard.",
        "The Family sends its report to the Local Office and is eligible.",
        "The Family income support Office finds it eligible under the limit.",
        # More than four words, and an office noun on the next line.
        "The Family One Two Three Four Five Office finds it eligible under the limit.",
        "The Family Support\nDivision finds that it is eligible under the limit.",
    ],
)
@pytest.mark.parametrize("entity", ["Person", "Household"])
def test_a_family_beside_the_office_name_is_still_the_family_unit(text, entity):
    # Known bad: the text states a family test and the rule has another entity.
    assert v._classify_source_unit_entity(text) == "family"
    issues = v.find_source_scope_consistency_issues(document(text, entity))
    assert len(issues) == 1 and "`Family` unit-scoped test" in issues[0]


def test_only_the_word_family_is_hidden():
    text = "The Family Support Division finds that the client is eligible."
    masked = v._mask_household_filing_statuses(text)
    assert masked == text.replace("Family", "      ")


def test_the_name_of_a_program_is_no_other_family():
    program = "Temporary Assistance for Needy Families"
    text = (
        f"A client who gets {program} must report each change of address within ten "
        "days to the Family Support Division."
    )
    assert "Family" not in v._mask_household_filing_statuses(text)


def test_the_name_itself_is_no_evidence_of_small_letters():
    # Two names and one more word, which begins with a capital letter.
    text = "the Family Support Division Notifies the Family Support Division"
    assert v._mask_household_filing_statuses(text) == text


def test_hiding_the_name_can_show_a_person_test():
    # Without the office name the text is about an individual only.
    text = "The Family Support Division decides if an individual is eligible."
    assert v.find_source_scope_consistency_issues(document(text, "Person")) == []
    issues = v.find_source_scope_consistency_issues(document(text))
    assert len(issues) == 1 and "individual/person/member-scoped" in issues[0]
