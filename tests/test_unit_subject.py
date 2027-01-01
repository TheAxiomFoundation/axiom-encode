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
    # An instruction about the unit.
    "Consider EUs with all members eligible for SSI as categorically eligible.",
    "Do not consider an EU categorically eligible if a member is disqualified.",
    # Marks before the sentence, a later sentence, a wrapped line.
    "(2) The household is ineligible if a member is disqualified.",
    "NOTE: The household is ineligible if a member is disqualified.",
    "A member is disqualified for one year. The household remains eligible.",
    "The\nhousehold is ineligible if a member is disqualified.",
    "Disqualified members\n\nThe household is ineligible.",
    "A member is disqualified; The household remains eligible.",
    # A duty in the condition is no duty of the unit.
    "When a person, who must be included, is a striker, the entire AG is ineligible.",
    "The household is ineligible if a member must repay a claim.",
    "If a person must be included, the AG with that person is ineligible.",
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
    "The rule is applied to household members.",
    "The rule is applied to the household member.",
    "Eligibility exists when all of the following apply to the AU member:",
    "Consider the household member eligible.",
    "Consider the AG with a member, but the member is not eligible.",
    "If a member is disqualified, a household member is ineligible.",
    "If the household is disqualified the member is ineligible.",
    "A member is ineligible, the household is a condition.",
    "The participant is disqualified. For the household, see below.",
    "The unit is ineligible.",
    "Expanded eligibility exists when a participant of the household is eligible.",
    "Expanded eligibility exists when a participant who applies to the household "
    "is eligible.",
    "Persons in the household are ineligible.",
    # A description without an end is not read.
    f"The household with {'a very ' * 40}old member is ineligible.",
    # A duty or a right of the unit is no result.
    "The household must report the change within 10 days.",
    "The household shall report the change.",
    "The household may appeal.",
    "The household can show good cause.",
    "The family has the right to a hearing.",
    "For an individual to be eligible, the AG must meet the income limit.",
    # The same behind a description with a verb of its own.
    "Households that are denied benefits shall not be required to apply again.",
    "AUs in which all members are in need may apply at the office.",
    "Families who are reporters must report a change.",
    "Households that are out should call the office.",
    "Households that are out can call the office.",
    "A household with a member who is out has the right to a hearing.",
    "Households with a member who is out have the right to a hearing.",
    "If a member is out, a household that is denied may apply again.",
    # The unit is one of the conditions, or the sentence has two results.
    "If an individual quits a job, the AG is receiving benefits, and there is no "
    "good cause, the individual is ineligible.",
    "If a person is a felon, the person is ineligible, the AU is eligible.",
    "If a person is a felon, the AU is eligible, and the disqualified AU member is not.",
    "If a person is a felon, the AU is eligible but the individual is disqualified.",
    "The AU is eligible, but the individual who refused is ineligible.",
    "The AU is eligible and the member is ineligible.",
    "The AU is eligible, but the member that refused to apply for a job is ineligible.",
    # Words of a person before "eligibility".
    "Individual eligibility exists when the AU is in need.",
    # A lower-case word is not a short name of a unit.
    "The ag is ineligible.",
    "",
]


# One sentence for each word that the reading knows.
WORDS = [
    ("{} is ineligible.", "Households|An AU|The EUs|Each AG|The EDG|The SNAP case"),
    ("{} is ineligible.", "A family|Families|The budgetary unit|No assistance unit"),
    ("{} is ineligible.", "The food assistance unit|Every eligibility unit"),
    ("{} is ineligible.", "A financial group|The filing group|The assistance groups"),
    ("{} household is ineligible.", "An|The|Any|Each|Every|No|All|Such|That"),
    ("The {} household is ineligible.", "entire|new|SNAP|WV WORKS"),
    ("The household {}.", "is out|are out|was out|does not|do not|will lose"),
    ("The household {}.", "cannot appeal|become eligible|becomes one"),
    ("The household {}.", "remain in|remains in|lose it|loses it|meet it|meets it"),
    ("The household {}.", "continue|continues|qualify|qualifies|fail|fails"),
    ("The household {} a disqualified member is ineligible.", "that has|which has"),
    ("The household {} a disqualified member is ineligible.", "who has|with"),
    ("The household {} a disqualified member is ineligible.", "without|containing"),
    ("The household {} a member is disqualified is ineligible.", "in which"),
    ("The household {} is ineligible.", "also|then"),
    ("{} a member is disqualified, the household is out.", "If|When|Unless"),
    ("{} a member is disqualified, the household is out.", "Even though|After"),
    ("{} the month, the household is out.", "For|In|During"),
    ("{} The household is ineligible.", "Note:|Exception:|(iv)|2.|b)|•|*|–|-"),
    ("{} if a member is disqualified, the household is out.", "Note:|(1)|3.|•"),
    ("The limit {} applied to a household.", "is|is not|are|are not"),
    ("The limit is applied to a household{}", "|, always|; then|: a|. A"),
    ("The limit is applied to a household {} it.", "with|that|when|if|unless"),
    ("{} the EU as eligible.", "Consider|Do not consider"),
    ("Consider the EU {}eligible.", "|as |categorically |as categorically "),
    ("Eligibility {} the household is in.", "exists when|exists if"),
    ("{} eligibility exists if the AU is in.", "NA|Basic|Expanded|(New)|Categorical"),
    ("NA Expanded Categorical (ECE) {} if the AU is in.", "eligibility exists"),
    ("Eligibility {} the household is in.", "does not exist when|does not exist if"),
    ("Eligibility exists when {} to the AU: a", "all of the following apply"),
    ("Eligibility exists when {} to the AU: a", "any of the following applies"),
    ("Eligibility exists when {} to the AU: a", "one of the following applies"),
]


@pytest.mark.parametrize(
    "text", [frame.format(word) for frame, words in WORDS for word in words.split("|")]
)
def test_each_form_of_a_sentence_about_the_unit(text):
    assert states_a_result_for_the_unit(text)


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


def test_a_unit_rule_without_a_quote_is_read_from_its_source_as_before():
    content = {
        "format": "rulespec/v1",
        "module": {"summary": UNIT[0]},
        "rules": [{"name": "r", "kind": "derived", "entity": "Household"}],
    }
    (issue,) = find_source_scope_consistency_issues(yaml.safe_dump(content))

    assert "individual/person/member-scoped" in issue


def test_a_person_rule_from_a_sentence_about_the_unit_is_still_refused():
    (issue,) = _issues("Person", "The household is ineligible for the benefit.")

    assert "is declared on `Person`" in issue


# One sentence for each word of a second result, about a person.
PERSON_RESULTS = [
    ("If a member leaves, the AU is in, {} person is out.", "a|an|the|that|this"),
    ("If a member leaves, the AU is in, {} person is out.", "such|each|every|no"),
    ("If a member leaves, the AU is in, {} the person is out.", "and|then"),
    ("If a member leaves, the AU is in, the {} is out.", "individual|person|member"),
    ("If a member leaves, the AU is in, the {} is out.", "participant|applicant"),
    ("If a member leaves, the AU is in, the {} is out.", "recipient|client|child"),
    ("If a member leaves, the AU is in, the {} is out.", "student|alien|AU member"),
    ("If a member leaves, the AU is in, the {} is out.", "other AU member"),
    ("If a member leaves, the AU is in, the members {} out.", "are|has|have|do"),
    ("If a member leaves, the AU is in, the member {} out.", "was|does|may|must"),
    ("If a member leaves, the AU is in, the member {} out.", "shall|will|can"),
    ("If a member leaves, the AU is in, the member {} out.", "cannot|becomes"),
    ("If a member leaves, the AU is in, the members {} out.", "become|remain|lose"),
    ("If a member leaves, the AU is in, the member {} out.", "remains|loses"),
]


@pytest.mark.parametrize(
    "text",
    [
        frame.format(word)
        for frame, words in PERSON_RESULTS
        for word in words.split("|")
    ],
)
def test_a_second_result_for_a_person_keeps_the_refusal(text):
    assert not states_a_result_for_the_unit(text)
    first, _second = text.split(" in, ")
    assert states_a_result_for_the_unit(f"{first} in.")
