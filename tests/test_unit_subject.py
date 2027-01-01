"""A sentence whose subject is the unit supports a rule on the unit.

The source-scope check reads each cited sentence alone. "A participant is
disqualified" makes a sentence one about a person. When every other cited
sentence names the unit and its members, that check left them out as mixed,
and a rule on the unit was refused for the one sentence about a member.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.harness.unit_subject import (
    makes_a_person_eligible_or_not,
    states_a_result_for_the_unit,
)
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


# Each of these sentences decides on a person. With one of them among its quotes, a
# rule on a unit stays refused, also when another quote is about the unit.
DECIDES_ON_A_PERSON = [
    ("The {} is ineligible.", "individual|person|member|participant|applicant|client"),
    ("The {} is ineligible.", "recipient|student|alien|noncitizen|non-citizen|adult"),
    ("The {} is ineligible.", "immigrant|parent|spouse|striker|resident|minor|worker"),
    ("The {} is ineligible.", "employee|veteran|head of the household|child|woman|man"),
    ("{} are ineligible.", "Children|People|Men|Women|Persons|Members of the AU"),
    ("{} is ineligible.", "Anyone who refuses|No one|He|She|He or she|An AU member"),
    ("{} person is ineligible.", "A|The|Any|Each|Every|No|Such|That|This|Only the"),
    ("{} persons are ineligible.", "All|These|Those|Other|Both|Only"),
    ("The person {} ineligible.", "is|was|will be|would be|shall be|should be|may be"),
    ("The person {} ineligible.", "must be|can be|cannot be|could be|becomes|remains"),
    ("The person {} ineligible.", "has been|does become|is not permanently"),
    ("The persons {} ineligible.", "are|were|do become|have been|become|remain"),
    ("The person is {}.", "eligible|disqualified|excluded|barred|not qualified"),
    ("The person {}.", "loses eligibility|does not qualify|can qualify"),
    ("The person {}.", "cannot participate|may not take part|is never participating"),
    ("The person {} to participate.", "is unable|is prohibited|is denied the right"),
    ("No person may {}.", "participate|take part"),
    ("The person {} is ineligible.", "who quits|that quits|whose job ends|with a job"),
    ("The person {} is ineligible.", "without a job|in the AU|of the AU|from the AU"),
    ("The person {} is ineligible.", "under 18|for whom we ask|on strike|at work"),
    ("The person {} is ineligible.", "and a spouse|or a spouse|not in the AU"),
    ("The person {} is ineligible.", "found guilty|convicted of fraud|refusing work"),
    ("The person, {}, is ineligible.", "who is a striker|if able-bodied|unless exempt"),
    ("If the AU moves, {} member is ineligible.", "the|then the|and the|but the"),
    ("The AU moves {} the member is ineligible.", "and|but|then"),
    (
        "When the AU moves to another State, {} the member is ineligible.",
        "and|but|then",
    ),
    (
        "The AU moves to another State this month {} the member is ineligible.",
        "and|but",
    ),
    ("The AU moves to another State this month {} the member is ineligible.", "then"),
    ("The AU is not closed{} only the member is ineligible.", ";|:|,"),
    ("The individual {} the individual's household are ineligible.", "and|or"),
    ("The {} is ineligible.", "ABAWD|boarder|caretaker|caretaker relative|citizen"),
    ("The {} is ineligible.", "claimant|convict|dependent|father|felon|fugitive"),
    ("The {} is ineligible.", "grandparent|stepparent|stepchild|guardian|inmate"),
    ("The {} is ineligible.", "mother|refugee|roomer|sibling|sponsor|youth|member(s)"),
    ("If the client refuses, {} is ineligible.", "he|she|he/she|s/he|that person"),
    ("If the client refuses {} is ineligible.", "he|she|that person|the person"),
    ("{} is ineligible.", "Whoever quits|Someone who quits|Everybody|One who quits"),
    ("{} are ineligible.", "Those who quit|U.S. citizens|Able-bodied adults"),
    ("{} may participate.", "Nobody|No one|No physically and mentally fit person"),
    ("The person {} is ineligible.", "over the age of 15|age 18|between 18 and 49"),
    ("The person {} is ineligible.", "to whom we write|who, without cause, quits"),
    ("The person is, for 12 months, {}.", "ineligible|disqualified"),
    ("The person shall, upon the decision of a court, {}.", "become ineligible"),
    ("{} the person is ineligible.", "For a first violation|After three months"),
    ("{} the person is ineligible.", "If a person quits|When the AU moves away"),
    ("{} the person is ineligible.", "The AU is told that|(1)(i)|(A) In general.—"),
    ("{} the person is ineligible.", "Period of the penalty\n|First violation:"),
    ("{} persons is ineligible.", "One of the|Each of the|Neither of the|Any of the"),
    (
        "The person {}.",
        "qualifies|fails to qualify|ceases to be eligible|lost eligibility",
    ),
    ("The person {} ineligible.", "stays|did become|might be|has been"),
    ("If the AU reports but {} is ineligible, it must wait.", "a member"),
    ("If the AU moves, the member is ineligible, {} the AU is not.", "but|and"),
    ("The agency {} the member.", "must disqualify|disqualifies"),
    ("The person who leaves the household {}.", "is ineligible"),
    ("The person in an AU that is eligible {}.", "is ineligible"),
    ("The person {} never participate.", "will|would|shall|should|might|must|could"),
    ("The persons {} not qualified.", "have|were|are"),
    ("The persons {} not qualify.", "do|did"),
    ("The person {} not qualified.", "has|was|is"),
    ("The person {}.", "ceases to qualify|cease to qualify|fails to be eligible"),
    ("{} persons are ineligible.", "All of the|None of the|Some of the|Both of the"),
    ("{} persons are ineligible.", "Either of the|Most of the|Many of the|Two of the"),
    ("If the AU moves {} person is ineligible.", "any|each|every|such|this|other"),
    ("If the AU moves {} persons are ineligible.", "all|these|those|both"),
    ("When the AU moves to another State {} persons are ineligible.", "and|but"),
    ("When the AU moves to another State {} persons are ineligible.", "then|or"),
    ("Each person may participate but {} today.", "is ineligible"),
    ("The {} is ineligible.", "applicant/recipient|parent/caretaker relative"),
    ("The {} is ineligible.", "non-applicant|(SSI) recipient|member/EDG"),
    ("The member {} eligible.", "continues to be|isn't|isn’t|stays"),
    ("The members {} eligible.", "continue to be|aren't"),
    (
        "The member {}.",
        "regains eligibility|shall regain eligibility|can't participate",
    ),
    ("The member is subject to {}.", "disqualification|a disqualification"),
    ("Only the {} household is ineligible.", "member of that|member from that"),
    ("Only the {} household is ineligible.", "person in that|person who pays for the"),
    (
        "Only the {} household is ineligible.",
        "person known as the|person older than the",
    ),
    ("A person who got aid as {} is ineligible.", "an AU member|a household member"),
    ("A person who quits before the AU applies {}.", "is ineligible"),
    ("A person who— (1) quits; or (2) flees; {}.", "is ineligible"),
    ("To be eligible{}, a member must work.", "| for SNAP| in any month"),
    ("To {}, a member must work.", "qualify|participate|become eligible|stay eligible"),
    ("To remain {} eligible, a member must work.", "categorically"),
    ("In order {}to be eligible, a member must work.", "|for a member "),
    ("For a member to be eligible, {} member must work.", "the"),
    ("{} are ineligible.", "All disabled (blind) members|Disabled (blind) members"),
    ("The person, {}, is ineligible.", "a household member|an AU member"),
    ("If the AU moves {} member is ineligible.", "any disabled (blind)"),
    ("Consider the {} ineligible.", "member|disabled member|member as|member as not"),
    ("Online courses – {} are ineligible.", "Students|disabled students"),
    ("{} The member is ineligible.", "Note:|(2)|The AU is eligible.|The AU is;"),
]


@pytest.mark.parametrize(
    "text",
    [
        frame.format(word)
        for frame, words in DECIDES_ON_A_PERSON
        for word in words.split("|")
    ],
)
def test_a_quote_that_decides_on_a_person_keeps_the_refusal(text):
    about_the_unit = "If a member is disqualified, the AU is ineligible."
    a_condition = "An AU with a member who is disqualified cannot be eligible."
    assert makes_a_person_eligible_or_not(text)
    assert _issues("Household", about_the_unit, a_condition) == []
    for excerpts in ([about_the_unit, text], [text, a_condition]):
        (issue,) = _issues("Household", *excerpts)
        assert "individual/person/member-scoped" in issue


@pytest.mark.parametrize(
    "text",
    [
        NOTE,
        BASIC,
        *UNIT[:7],
        "If the individual is ineligible, the AU is out.",
        "Unless any member is disqualified",
        "When the member is ineligible, the AU is out.",
        "Even though the member is disqualified, the EDG must repay.",
        "Although a member is ineligible, the AU is eligible.",
        "While a member is disqualified, the AU is out.",
        "Until the member is eligible, the AU is out.",
        "After a member is disqualified, the AU is out.",
        "For a person to be eligible, the AU must report.",
        "During the time a member is disqualified, the AU is out.",
        "For each month a member is disqualified, the AU is out.",
        "The member who is ineligible must report.",
        "The individual who is participating in a strike is exempt.",
        "All members have the right to participate.",
        "The member refuses, the AU is ineligible.",
        "A member with a job refuses, the AU is ineligible.",
        "The individual's household is ineligible.",
        "An AU with one member is ineligible.",
        "A household without a member is ineligible.",
        "The household that has a member is ineligible.",
        "Households that have a member are ineligible.",
        "An AU containing a member is ineligible.",
        "An AU of one member is ineligible.",
        "An AU in which a member is disqualified is ineligible.",
        "Though a member is ineligible, the AU is eligible.",
        "Even if a member is ineligible, the AU is eligible.",
        "A member with a job refuses, then the AU is ineligible.",
        "The member must report the change.",
        "If the AU moves, and a member is ineligible, the AU is out.",
        "If the AU moves or a member is ineligible, then the AU is out.",
        "The member must report, but the AU is ineligible.",
        "The member must report but the AU is ineligible.",
        "The member must report then the AU is ineligible.",
        "The member whose car is excluded must report.",
        "The member that is ineligible must report.",
        "The members, which are ineligible, must report.",
        *(
            f"The AU is out {word} the member is ineligible."
            for word in "whenever wherever since whether".split()
        ),
        "The AU is out for longer than the member is ineligible.",
        *(
            f"An AU {word} the member is ineligible."
            for word in "including from by to on about against".split()
        ),
        "An AU with a parent who is a recipient of aid is ineligible.",
        "An AU with a parent who was a recipient of aid is ineligible.",
        "An AU with parents who are the recipients of aid is ineligible.",
        "An AU with parents who were the recipients of aid is ineligible.",
        "An AU with whom the member is ineligible must report.",
        "The AU is ineligible when one of the members is disqualified.",
        "The AU is ineligible unless all of the members are eligible.",
        "If one of the members is disqualified, the AU is ineligible.",
        "For the AU to be eligible, a member must work.",
        "To be eligible, the AU must include a member.",
        "To be eligible, the AU must report: a member works.",
        "Consider AUs with a member eligible for SSI as eligible.",
        "Consider AUs with a member who gets SSI as eligible.",
        "The member must report: the AU is ineligible.",
        "The member must report; (2) the AU is ineligible.",
        "The member must report, and the AU is ineligible.",
        "The member must report, or the AU is ineligible.",
        "The applicant/recipient who is ineligible must report.",
        "The member must report, (b) the AU is ineligible.",
        "Once a member is disqualified, the AU is ineligible.",
        "Where a member is disqualified, the AU is ineligible.",
        "As long as the member is disqualified, the AU is ineligible.",
        "Because the member is disqualified, the AU is ineligible.",
        "If the AU moves or a member is ineligible, the AU is out.",
        "If the AU moves, or a member is ineligible, the AU is out.",
        "The AU is ineligible if it moves or a member is disqualified.",
        "The AU is ineligible because the member is disqualified.",
        "The AU is ineligible when he is disqualified.",
        "Even though only the member is disqualified, the AU is out.",
        "If the agency disqualifies a member, the AU is out.",
        "If a member quits and we disqualify the member, the AU is out.",
        "The AU does not include a member who is ineligible.",
        "The AU is reduced by the ineligible member.",
        "The AU has a member that is ineligible.",
        "An AU whose member is ineligible must report.",
        "The striker household is ineligible.",
        "The member's AU is ineligible.",
        "The member must report when the AU is ineligible.",
        "The member must report that the AU is ineligible.",
        "The member must report; the AU is ineligible.",
    ],
)
def test_a_person_in_a_condition_is_no_decision_on_a_person(text):
    assert not makes_a_person_eligible_or_not(text)
