"""A unit noun states the unit scope only when it heads a clause subject.

"The household's income must not exceed ..." states a unit-scoped test. A
sentence that names the unit only as the object of a preposition ("a
participant who is in the budgetary unit", "paid to someone outside the
household"), inside a Title Case name ("Division of Family Resources"), in a
concessive clause ("Even though these households are ..., all individuals
...") or as the object of a non-finite clause ("when determining the budgetary
unit size") does not. Before, any unit noun near an eligibility word read as a
unit scope, and a Person rule on such text was refused.

The change only turns a unit reading into mixed/vague (None). It never makes
a person reading.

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
                    "name": "standard_test_satisfied",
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


def person_rule_issues(excerpt: str) -> list[str]:
    return v.find_source_scope_consistency_issues(document(excerpt, "Person"))


# Known bad: the unit heads a clause subject, so a Person rule on the text is
# a unit-scope mismatch and stays refused.
UNIT_SUBJECT_TEXTS = [
    # A possessive subject.
    "A household's benefit level for the first month shall be based on the "
    "date of application.",
    # A plain subject.
    "The household must meet the resource standard to receive benefits again.",
    # The subject of a conditional clause.
    "If the household's share of the wage can be identified, the agency counts "
    "that share as earned income.",
    "The agency counts the wage if the household reports it as earned income.",
    # A plural subject with a relative clause.
    "Households which contain an elderly member shall meet the net income standard.",
    "Budgetary units that receive energy assistance are eligible for the "
    "standard allowance.",
    # An of-complement names the possessor, as a possessive does.
    "The gross income of the household must not exceed the income standard.",
    # A fronted prepositional phrase frames the clause.
    "For households larger than eight persons, the income standard rises by a "
    "fixed increment.",
    "Upon reapplication the household must pass the resource test.",
    # A prepositional object that closes the subject noun phrase.
    "The resources available to the household must not exceed the resource limit.",
    # A clause without an opening word.
    "The approval period begins with the first month the budgetary unit is eligible.",
    "Benefits are paid to the applicant and the household must report each "
    "change in income.",
    # After a verb: an object or an unmarked subject, not decided, so kept.
    "The agency shall not require an otherwise eligible household to keep a "
    "fixed address as a condition of eligibility.",
    # The main clause after a concessive clause.
    "Although the member is a student, the household must meet the income standard.",
    # An all-capitals unit word is not a Title Case name.
    "THE HOUSEHOLD MUST MEET THE INCOME STANDARD.",
    # A list label opens the clause.
    "(a) The household is eligible for the standard allowance.",
    # A heading row after an all-capitals word is no Title Case name.
    "NA Budgetary Unit Size Maximum Gross Monthly Income 1 $1,000 2 $1,400",
    # A cited title that opens a clause is read.
    "The terms are stated in Section 12.40: Household Income Test.",
    # A unit noun that modifies a noun in a prepositional object names a unit
    # quantity.
    "The agency applies the vehicle value to the household's resource limit.",
    "A person responsible for family income meets eligibility requirements.",
    # The antecedent of a relative clause is its subject.
    "The agency pays the allotment to a household that is eligible.",
    # A taxpayer subject next to a tax-unit word.
    "The taxpayer must file a joint return with the spouse for the taxable year.",
]


@pytest.mark.parametrize("text", UNIT_SUBJECT_TEXTS)
def test_a_unit_subject_still_refuses_a_person_rule(text):
    assert v._classify_source_scope(text) == "unit"
    issues = person_rule_issues(text)
    assert len(issues) == 1
    assert issues[0].startswith("Source scope mismatch")
    assert "is declared on `Person`" in issues[0]


@pytest.mark.parametrize("text", UNIT_SUBJECT_TEXTS)
def test_a_unit_subject_on_a_household_rule_is_not_refused(text):
    if v._classify_source_unit_entity(text) != "household":
        pytest.skip("the text names another unit kind")
    assert v.find_source_scope_consistency_issues(document(text, "Household")) == []


# The shapes of the refused units: a person rule whose text names the unit
# only outside a clause subject.
UNIT_NOT_SUBJECT_TEXTS = [
    # A prepositional object inside a relative clause.
    "A deduction from the income of a participant who is in the budgetary unit "
    "but whose needs are not included in the budgetary unit is described below "
    "and applies to all types of income.",
    # A prepositional object in an imperative sentence.
    "Do not count shelter costs paid to someone outside the household as income "
    "to the household.",
    # A quoted term.
    "The term “outside the household” does not apply to the income of students.",
    # A prepositional object with a long modifier.
    "A financially responsible person who buys meals with a Supplemental "
    "Nutrition Assistance Program household but gets no benefit.",
    # A Title Case name.
    "Further, the Division of Family Resources may contact the absent parent.",
    "For Family Health Plan cases, income is reported timely when the client "
    "reports it.",
    "The Family Community Resource Center must remove the child from the benefit case.",
    # A concessive clause.
    "Even though these households are considered categorically eligible, all "
    "individuals who are not benefit recipients must have their identity "
    "verified.",
    # The object of a non-finite clause.
    "Disqualified participants are not included when determining the budgetary "
    "unit size or the benefit level.",
    "The nonhousehold member is left out when determining the household's "
    "eligibility and benefit level.",
    # The object of a gerund after a preposition.
    "The disqualified member is left out in determining the household's size "
    "for the benefit level.",
    # A prepositional object before an embedded question.
    "The worker must explain to the household how the member can regain "
    "eligibility for benefits.",
    # A prepositional object after a list.
    "D. Subtract the gross income limit for the sponsors' family size from the income.",
]


@pytest.mark.parametrize("text", UNIT_NOT_SUBJECT_TEXTS)
def test_a_unit_noun_outside_a_clause_subject_does_not_refuse_a_person_rule(text):
    assert v._classify_source_scope(text) is None
    assert person_rule_issues(text) == []


@pytest.mark.parametrize("text", UNIT_NOT_SUBJECT_TEXTS)
def test_the_unit_entity_reading_is_unchanged(text):
    # Only the scope reading changes; the entity reading of the text is the
    # same, and a Household rule on the text is not refused.
    assert v._classify_source_unit_entity(text) in {"household", "family"}
    assert v.find_source_scope_consistency_issues(document(text, "Household")) == []


@pytest.mark.parametrize(
    "text",
    [
        # Known bad, person direction: the change does not touch a person
        # reading.
        "A participant who is elderly or disabled is eligible for the "
        "standard allowance.",
        "Each individual who fails the work requirement is ineligible.",
    ],
)
def test_a_person_reading_is_unchanged(text):
    assert v._classify_source_scope(text) == "person"
    issues = v.find_source_scope_consistency_issues(document(text, "Household"))
    assert len(issues) == 1 and issues[0].startswith("Source scope mismatch")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The household's income must not exceed the limit.", True),
        ("If the budgetary unit is eligible, benefits begin.", True),
        ("Benefits are paid to the household.", False),
        ("The Division of Family Resources decides.", False),
        ("Even though the household is eligible, the member is not.", False),
        ("Members are left out when determining the household size.", False),
        ("The agency counts the household's income.", True),
        ("", False),
    ],
)
def test_unit_subject_head_helper(text, expected):
    assert v._source_unit_noun_heads_clause_subject(text) is expected
