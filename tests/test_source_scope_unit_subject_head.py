"""A unit noun states the unit scope only when it can head a clause subject.

"The household's income must not exceed ..." states a unit-scoped test. A
sentence that names the unit only as the object of a preposition inside a
relative clause on a person noun ("a participant who is in the budgetary
unit"), inside a Title Case name that is not the clause subject ("For Family
Health Plan cases, ..."), or in a concessive clause without a modal or a
pronoun whose main clause has a person-noun subject ("Even though these
households are ..., all individuals ...") does not. Before, any
unit noun near an eligibility word read as a unit scope, and a Person rule on
such text was refused.

The released reading still votes unit, with its unit entity, at the rule
level, so the rule-level scope that the other findings read is unchanged.
Only the unit-scope finding on a Person rule is suppressed, and only when
every unit reading of the rule's source text is released.

All source text here is synthetic.
"""

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v


def rule(name: str, entity: str, excerpts: list[str], formula: str) -> dict:
    return {
        "name": name,
        "kind": "derived",
        "entity": entity,
        "dtype": "Judgment",
        "period": "Month",
        "versions": [{"effective_from": "2025-01-01", "formula": formula}],
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"excerpt": excerpt},
                    }
                    for excerpt in excerpts
                ]
            }
        },
    }


def document(excerpts: str | list[str], entity: str = "Person") -> str:
    if isinstance(excerpts, str):
        excerpts = [excerpts]
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                rule("standard_test_satisfied", entity, excerpts, "receives_aid")
            ],
        }
    )


def person_rule_issues(excerpt: str) -> list[str]:
    return v.find_source_scope_consistency_issues(document(excerpt, "Person"))


# Known bad: a unit noun can head a clause subject, or the text gives no
# structural reason to release it, so a Person rule on the text is a
# unit-scope mismatch and stays refused.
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
    # A prepositional phrase outside a relative clause on a person noun.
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
    # The object of a non-finite clause or of a gerund: not released.
    "Disqualified participants are not included when determining the budgetary "
    "unit size or the benefit level.",
    "The nonhousehold member is left out when determining the household's "
    "eligibility and benefit level.",
    "The disqualified member is left out in determining the household's size "
    "for the benefit level.",
    # A noun that ends in -ing is no gerund.
    "If housing costs of the household exceed the shelter standard, the "
    "deduction applies.",
    "When spending by the household exceeds the limit, the benefit is reduced.",
    # A prepositional object outside a relative clause on a person noun can
    # state the unit test.
    "The agency shall deny eligibility to the household if its income exceeds "
    "the limit.",
    "Deny eligibility to the household if it fails the income test.",
    "The agency shall terminate eligibility for the household if its gross "
    "income exceeds the standard.",
    "Resources are counted for the entire household when determining eligibility.",
    "Countable resources of all members are combined for the household and "
    "compared to the resource limit.",
    "No benefits are issued to the household during the disqualification period.",
    "Eligibility ends for households if income exceeds the limit.",
    "Do not count shelter costs paid to someone outside the household as income "
    "to the household.",
    "The term “outside the household” does not apply to the income of students.",
    "The worker must explain to the household how the member can regain "
    "eligibility for benefits.",
    "D. Subtract the gross income limit for the sponsors' family size from the income.",
    # Inside a relative clause on a person noun, but a later pronoun of the
    # sentence can refer back to the unit.
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below and applies if its income exceeds the limit.",
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below and applies to all types of their income.",
    # A footnote marker on another noun, or a longer parenthesis, does not
    # make a person antecedent.
    "A deduction from the income of a program(g) who is in the budgetary unit "
    "is described below and applies to all types of income.",
    "A deduction from the income of a participant(longer) who is in the "
    "budgetary unit is described below and applies to all types of income.",
    # A possessor that is no person noun does not release a unit quantity.
    "A deduction from the income of a participant who is counted under this "
    "year's household resource limit is described below and applies to all "
    "types of income.",
    "A deduction from the income of a participant who is counted under the "
    "month's household income eligibility standard is described below and "
    "applies to all types of income.",
    # One capitalized word after the unit word is no Title Case name.
    "The Household Income must not exceed the eligibility limit.",
    "The Family Income must not exceed the eligibility limit.",
    "The Assistance Unit Income must not exceed the eligibility limit.",
    "The Household Size determines the income standard.",
    # A Title Case name that is the clause subject is read.
    "Further, the Division of Family Resources may contact the absent parent.",
    "The Family Community Resource Center must remove the child from the benefit case.",
    # A Title Case run not opened by a preposition, inside the clause subject,
    # or ending in a test word is read.
    "The monthly Household Gross Income must not exceed the eligibility limit.",
    "Benefits end when total Household Gross Income exceeds the limit.",
    "Benefits are denied if the countable Household Gross Income exceeds the limit.",
    "Eligibility is decided by the Household Gross Income Test.",
    "The absent parent may be contacted by the Division of Family Resources for "
    "eligibility.",
    "The child is removed from the benefit case by the Family Community Resource "
    "Center.",
    # A concessive clause with a pronoun, or before or after a main clause
    # whose subject is no person noun.
    "Although the household is ineligible because its income exceeds the limit, "
    "the agency issues a notice.",
    "Though households with resources above the limit are ineligible, the "
    "agency counts the vehicle.",
    "The agency counts the vehicle, although households with resources above "
    "the limit are ineligible.",
    # Inside a relative clause on a person noun, but a post-modifier on the
    # unit noun, or a later test word without a person possessor, can state
    # the unit test.
    "Benefits are denied to a participant who is in a household with income "
    "above the limit.",
    "A deduction is denied to a participant who is in a budgetary unit with "
    "countable resources above the resource limit.",
    "A deduction applies to a member who is in a budgetary unit under the "
    "income standard.",
    "Eligibility ends for an applicant who is in the household when income "
    "exceeds the limit.",
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below and applies to all types of income.",
    "A financially responsible person who buys meals with a Supplemental "
    "Nutrition Assistance Program household but gets no benefit.",
    # A later pronoun, bare "unit" or test word anywhere in the excerpt can
    # refer back to the unit or state its test.
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below. Its gross income must not exceed the standard.",
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below; its gross income must not exceed the standard.",
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below: the gross income must not exceed the standard.",
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below. The unit's gross income must not exceed the standard.",
    "A financially responsible person who buys meals with a Supplemental "
    "Nutrition Assistance Program household but is disqualified from "
    "participation.",
    "A person who is in the household is counted toward the member's income "
    "under the requirement.",
    # A Title Case run with a test word in any position is read.
    "Gross income is compared to the limit in Household Size Income Chart A.",
    "Gross income is compared under Household Income Eligibility Guidelines.",
    "Compare countable income to Household Income Limit Table A for eligibility.",
    "Benefits are issued per Household Benefit Issuance Schedule rules.",
    # The main-clause subject of a concessive clause is a person noun only when
    # an auxiliary or a relative pronoun directly follows it.
    "Even though the household is categorically eligible, child support "
    "payments count as income.",
    "Even though the household is categorically eligible, member contributions "
    "count as income.",
    "Although these households are eligible, individual development account "
    "deposits are excluded from income.",
    # Each of these is kept by one guard alone (see the guard mutants).
    "A person who is in the household is listed, and the member's income is "
    "counted for it.",
    "A person who is in a household with a disabled member is counted toward "
    "the participant's income.",
    "The Office of Family Assistance Programs counts the client's income.",
    "A member who lives in a household that receives SNAP is counted toward "
    "the member's income.",
    "A person who is a participant in the household is counted toward the "
    "member's income.",
    "A person who is listed with the household card is counted toward the "
    "member's income.",
    "A person who works for the household is counted toward the member's income.",
    "A person who is in the "
    + "home of the " * 9
    + "household is counted toward the member's income.",
    "A person who is required to join households is counted toward the "
    "member's income.",
    "Income for Households With Elderly Members counts toward eligibility.",
    "Income is counted for Households With Elderly Members toward eligibility.",
    "Countable income is reported to the Family Health Plan office for the "
    "client's eligibility.",
    "All individuals who are students are verified as though the households "
    "were eligible.",
    "Though these households must be eligible, all individuals who are students "
    "must have identity verified.",
    "Even though their households are considered eligible, all individuals who "
    "are students must have identity verified.",
    "Income for Household With Elderly Member cases counts toward the member's "
    "eligibility.",
    "Income is counted for Household With Elderly Member cases toward the "
    "member's eligibility.",
    "A participant who is in the home and the household must report the "
    "participant's income.",
    "A person who is counted in the household-size group is counted toward the "
    "member's income.",
    "A participant who is listed is counted. And who is in the household is "
    "counted toward the member's income.",
    "A participant who is listed is counted, and whose household is counted "
    "toward the member's income.",
    # A back-reference or a test word after a released concessive clause or
    # Title Case name can state the unit test.
    "Even though the household is eligible, individuals who are students are "
    "counted, and it must meet the gross income test.",
    "Even though the household is eligible, children who are under six are "
    "counted; it must meet the income test.",
    "Even though the household is categorically eligible, members who are "
    "students are counted and its allotment is reduced.",
    "For Family Health Plan cases, income is reported timely when the client "
    "reports it.",
    "Income for Family Health Plan cases counts toward eligibility when the "
    "client reports it.",
    "Even though these households are considered categorically eligible, all "
    "individuals who are not benefit recipients must have their identity "
    "verified.",
    # A concessive clause that holds another clause or a coordination.
    "Each member is counted although the household's income is below the "
    "limit when the household's resources exceed the standard.",
    "Each member is counted although the household's income exceeds the limit "
    "and the household's allotment is reduced.",
    "Although the household's income is below the limit because the "
    "household's resources exceed the standard, persons who are absent are not "
    "counted.",
    # A verb is no person-noun subject of the main clause.
    "Even though the household is eligible, the agency counts members who are "
    "students.",
    # A second verb group ends the relative clause.
    "Even though these households are eligible, all individuals who are "
    "students are counted toward the size of the household.",
    # A plural Title Case unit word, or a participle after it, names a class
    # of units.
    "The allotment for Households Containing Elderly Members is computed "
    "using the net income standard.",
    "Benefits are issued to Eligible Households Receiving Public Assistance "
    "at the maximum allotment.",
    "The allotment is reduced for Households Receiving Public Assistance "
    "whose income exceeds the limit.",
    "Rules for Households Receiving Public Assistance\nThe income test is waived.",
    # A person noun that no auxiliary or relative pronoun follows is no
    # clause subject that the check reads.
    "Even though these households are eligible, children attend school.",
    # A plural unit word or a participle in a Title Case run.
    "Reports for Rural Households Program Office cases list the client's income.",
    "Reports for Household Receiving Assistance Program cases list the client's "
    "income.",
    # A back-reference alone, or an unowned test word alone, after a
    # concessive clause.
    "Even though the household is eligible, individuals who are students are "
    "counted, and it is notified.",
    "Even though the household is eligible, individuals who are students are "
    "counted toward the income limit.",
    # A family noun before a released unit noun.
    "The family's members' combined income must not exceed the limit for a "
    "person who is in the household.",
    # A comma ends the relative clause before a coordinated "who".
    "A participant who is listed is counted, and who is in the household is "
    "counted toward the member's income.",
    # "Eligible" or "ineligible" in a Title Case run names a unit test.
    "Reports for Eligible Household Program Office cases list the client's income.",
    "Reports for Ineligible Household Program Office cases list the client's income.",
    # A unit reading from a word that the head check does not read is kept.
    "The SNAP unitary income standard applies.",
    # Every family noun that the scope pattern reads goes through the check.
    "The family's members' combined income must not exceed the limit.",
    "If the family's members' combined income exceeds the limit, the benefit "
    "is denied.",
    "Benefits are denied when the family's members have income above the "
    "eligibility standard.",
    # "as though" is no concessive clause.
    "The income is counted as though the household were eligible for the benefit.",
    # A concessive clause with a modal states a test of its own.
    "Though the household must meet the gross income test, the net income test "
    "does not apply.",
]


@pytest.mark.parametrize("text", UNIT_SUBJECT_TEXTS)
def test_a_unit_subject_still_refuses_a_person_rule(text):
    assert v._classify_source_scope_reading(text) == "unit"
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


# Released: every unit noun of the text stands outside a clause subject.
UNIT_NOT_SUBJECT_TEXTS = [
    # A prepositional object inside a relative clause on a person noun, and a
    # coordinated relative clause on the same noun. The test word after it
    # has a person possessor.
    "A deduction from the income of a participant who is in the budgetary unit "
    "but whose needs are not included in the budgetary unit is described below "
    "and applies to all types of the participant's income.",
    "A deduction from the income of a participant who is in the budgetary unit "
    "is described below and applies to all types of the participant's income.",
    # A footnote marker attached to the person noun.
    "A deduction from the income of a participant(g) who is in the budgetary "
    "unit is described below and applies to all types of the participant's "
    "income.",
    "A financially responsible person who buys meals with a Supplemental "
    "Nutrition Assistance Program household but is not counted toward the "
    "member's income.",
    "A person who is in the household is counted toward the member's income.",
    # A person possessor owns the unit quantity.
    "A deduction from the income of a participant who is counted under the "
    "member's household resource limit is described below.",
    # A Title Case name after a preposition, outside the clause subject, with
    # no later unowned test word.
    "For Family Health Plan cases, the client's income is reported timely.",
    # A concessive clause without a modal, a pronoun or an inner clause,
    # before a main clause with a person-noun subject, with no later unowned
    # test word.
    "Even though these households are considered eligible, all individuals "
    "who are students must have identity verified.",
]
RELEASED_TEXT = UNIT_NOT_SUBJECT_TEXTS[0]
PERSON_TEXT = "Each individual who fails the work requirement is ineligible."
TAX_UNIT_TEXT = "The tax unit must meet the income test."


@pytest.mark.parametrize("text", UNIT_NOT_SUBJECT_TEXTS)
def test_a_unit_noun_outside_a_clause_subject_does_not_refuse_a_person_rule(text):
    assert v._classify_source_scope_reading(text) == "unit_released"
    assert v._classify_source_scope(text) is None
    assert person_rule_issues(text) == []


@pytest.mark.parametrize("text", UNIT_NOT_SUBJECT_TEXTS)
def test_a_released_unit_keeps_the_rule_level_scope(text):
    # The rule-level scope is the reading before the release, so the other
    # findings that read it (unit entity, person-scoped definition, aggregate
    # helper) see the same scope as before.
    record = v._rule_source_scope(rule("r", "Person", [text], "x"), "")
    assert record == ("unit", v._classify_source_unit_entity(text))


@pytest.mark.parametrize(
    "text",
    [
        # Known bad, person direction: the change does not touch a person
        # reading.
        "A participant who is elderly or disabled is eligible for the "
        "standard allowance.",
        PERSON_TEXT,
    ],
)
def test_a_person_reading_is_unchanged(text):
    assert v._classify_source_scope(text) == "person"
    issues = v.find_source_scope_consistency_issues(document(text, "Household"))
    assert len(issues) == 1 and issues[0].startswith("Source scope mismatch")


def test_a_released_unit_still_votes_against_a_person_excerpt():
    # Alone, the person excerpt refuses a Household rule.
    assert v.find_source_scope_consistency_issues(document([PERSON_TEXT], "Household"))
    # The released unit excerpt still votes unit, so the rule's source is
    # mixed and no new person finding is made.
    assert (
        v.find_source_scope_consistency_issues(
            document([RELEASED_TEXT, PERSON_TEXT], "Household")
        )
        == []
    )


def test_a_released_unit_still_votes_its_unit_entity():
    assert v._classify_source_unit_entity(RELEASED_TEXT) == "household"
    # Alone, the tax-unit excerpt refuses a Household rule.
    assert v.find_source_scope_consistency_issues(
        document([TAX_UNIT_TEXT], "Household")
    )
    # The released excerpt still votes a household entity, so the unit
    # entities conflict and no new tax-unit finding is made.
    assert (
        v.find_source_scope_consistency_issues(
            document([TAX_UNIT_TEXT, RELEASED_TEXT], "Household")
        )
        == []
    )


def test_a_released_unit_with_a_unit_subject_excerpt_still_refuses_a_person_rule():
    issues = v.find_source_scope_consistency_issues(
        document([RELEASED_TEXT, UNIT_SUBJECT_TEXTS[1]], "Person")
    )
    assert len(issues) == 1 and "is declared on `Person`" in issues[0]


def aggregate_document(household_excerpts: list[str]) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "Basic categorical eligibility exists when all "
                "budgetary unit participants receive a listed benefit."
            },
            "rules": [
                {
                    "name": "member_of_budgetary_unit",
                    "kind": "data_relation",
                    "data_relation": {
                        "predicate": "member_of_budgetary_unit",
                        "arity": 2,
                        "arguments": ["Person", "Household"],
                    },
                },
                rule(
                    "participant_qualifies",
                    "Person",
                    ["The budgetary unit is eligible, but no benefit is being paid."],
                    "participant_has_status",
                ),
                rule(
                    "all_participants_qualify",
                    "Household",
                    household_excerpts,
                    "count_where(member_of_budgetary_unit, participant_qualifies)"
                    " == len(member_of_budgetary_unit)",
                ),
            ],
        }
    )


def test_a_released_unit_keeps_the_aggregate_helper_exemption():
    # Without the released excerpt, the Household rule reads person, so its
    # person helper loses the all-member exemption and both rules are refused.
    assert (
        len(v.find_source_scope_consistency_issues(aggregate_document([PERSON_TEXT])))
        == 2
    )
    # The released excerpt still votes unit: the Household rule's source is
    # mixed, the helper keeps the exemption, and nothing is refused.
    assert (
        v.find_source_scope_consistency_issues(
            aggregate_document([RELEASED_TEXT, PERSON_TEXT])
        )
        == []
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The household's income must not exceed the limit.", True),
        ("If the budgetary unit is eligible, benefits begin.", True),
        ("Benefits are paid to the household.", True),
        ("Members are left out when determining the household size.", True),
        ("The Division of Family Resources decides.", True),
        ("A form is sent by the Division of Family Resources.", True),
        ("Income is reported for Family Health Plan cases.", False),
        ("Income is reported by the Family Health Plan office.", True),
        ("Even though the household is eligible, the member is not.", False),
        ("Though the household must report, the member need not.", True),
        ("A person who is in the household is listed.", False),
        ("A person who is in the household is listed with its income.", True),
        ("A person who is in the household is listed with the income.", True),
        ("A person who is in a household of four is listed.", True),
        ("Even though the household is eligible, the agency is not.", True),
        ("Even though its household is eligible, the member is not.", True),
        ("A person in the household is listed.", True),
        ("The agency counts the household's income.", True),
        # No unit noun that the head check reads: the reading is kept.
        ("", True),
        ("The SNAP unitary income standard applies.", True),
        ("The family's members' combined income is counted.", True),
    ],
)
def test_unit_subject_head_helper(text, expected):
    assert v._source_unit_noun_heads_clause_subject(text) is expected
