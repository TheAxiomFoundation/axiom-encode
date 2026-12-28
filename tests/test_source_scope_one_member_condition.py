"""A unit's result that rests on a test of one member states that test of the member.

"A budgetary unit gets the deduction if at least one member is 60 years or older"
gives the unit a result, and tests a member. The scope check read the unit only, and
refused the judgment about the member. Now it accepts the judgment when a rule about
the unit counts the members by it, the sentence has a closed form
(`_ONE_MEMBER_CONDITION`), and no other excerpt can be a test of the unit.
"""

import re

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v

ARIZONA = (
    "A SNAP budgetary unit(g) gets a standard medical deduction if at least one member "
    "is 60 years or older or has a verified disability."
)
RELEASED = [
    ARIZONA,
    "The excess medical deduction is given to an assistance unit (AU) that has at least "
    "one eligible member who is elderly (60 years of age or older) or disabled as "
    "defined by Supplemental Nutrition Assistance Program (SNAP) policy.",
    "Mixed households are considered to be “categorically eligible” if at least one "
    "household member receives a TEA benefit as described in SNAP 1920.",
    "The household is eligible for the medical deduction when at least one person\n"
    "has a disability",
    "Any eligible household is eligible for the credit if at least one individual is disabled.",
    "The assistance unit is eligible for the allowance if at least one participant is age "
    "60 or older or receives SSI.",
]
IS_ELIGIBLE = "The household is eligible if at least one member is elderly"
KEPT = [
    # A second condition behind the test of the member.
    f"{IS_ELIGIBLE} and gross income is below 200 percent of the poverty level.",
    f"{IS_ELIGIBLE} and countable resources are below $4,500.",
    f"{IS_ELIGIBLE} unless gross income exceeds 200 percent of the poverty level.",
    f"{IS_ELIGIBLE} provided the net income test is met.",
    f"{IS_ELIGIBLE} or shelter costs exceed $500.",
    f"{IS_ELIGIBLE} and the other members are disabled.",
    f"{IS_ELIGIBLE} and its income is low.",
    f"{IS_ELIGIBLE}. The income is low.",
    f"{IS_ELIGIBLE}; the family income is low.",
    f"{IS_ELIGIBLE}\nGross income is at or below 200 percent of the poverty level",
    f"{IS_ELIGIBLE}\n\nNet income must not exceed the poverty level",
    f"{IS_ELIGIBLE} as defined by policy and income is low.",
    "The household is eligible if at least one member is\n(1) elderly\n(2) subject to a "
    "gross income limit",
    # A test of the unit in front.
    "A two-person household is eligible if at least one member is elderly.",
    "A household receiving TANF is eligible if at least one member is elderly.",
    "A household that pays for shelter is eligible if at least one member is elderly.",
    "A household with low income is eligible if at least one member is elderly.",
    "An assistance unit subject to the gross standard is eligible if at least one member "
    "is elderly.",
    "If its income is low, the household is eligible if at least one member is elderly.",
    "Only a household is eligible if at least one member is elderly.",
    "The household is eligible if its income is low and at least one member is elderly.",
    "Households with at least one member who is 60 years of age or over must only meet "
    "the net income limits.",
    # Another result, another word in front of the count, another count, no known test.
    "The household is not eligible if at least one member is disabled.",
    "The household is disqualified if at least one member is disabled.",
    "The household is eligible unless at least one member is disabled.",
    "The household is eligible only if at least one member is disabled.",
    "If at least one member is elderly, the household is eligible.",
    "The household is eligible if at least two members are elderly.",
    "The household is eligible if at least one resource is counted.",
    "The household is eligible if at least one member of the group is elderly.",
    "The household is eligible if at least one member is a fleeing felon.",
]


def refused(texts, *, entity="Person", dtype="Judgment", counted=True):
    def rule(name, entity, dtype, formula, texts):
        atoms = [
            {
                "path": "versions[0].formula",
                "kind": "condition",
                "source": {"excerpt": t},
            }
            for t in texts
        ]
        return {
            "name": name,
            "kind": "derived",
            "entity": entity,
            "dtype": dtype,
            "period": "Month",
            "versions": [{"effective_from": "2025-01-01", "formula": formula}],
            "metadata": {"proof": {"atoms": atoms}},
        }

    rules = [rule("qualifying_member", entity, dtype, "is_old", texts)]
    if counted:
        count = "count_where(member_of_household, qualifying_member) >= 1"
        rules.append(rule("unit_result", "Household", "Judgment", count, [ARIZONA]))
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": rules})
    issues = v.find_source_scope_consistency_issues(content)
    return any("`qualifying_member`" in issue for issue in issues)


@pytest.mark.parametrize("text", RELEASED)
def test_a_counted_judgment_about_the_member_may_rest_on_the_sentence(
    text, monkeypatch
):
    assert not refused([text])
    assert not refused([text, ARIZONA, "elderly (60 years of age or older)"])
    # The unit's own result on a person, and an amount, are refused as before.
    assert refused([text], counted=False)
    assert refused([text], dtype="Money")
    monkeypatch.setattr(v, "_ONE_MEMBER_CONDITION", re.compile(r"(?!)"))
    assert refused([text])


@pytest.mark.parametrize("text", RELEASED)
def test_a_rule_about_the_unit_may_rest_on_it_as_before(text):
    assert not refused([text], entity="Household", counted=False)


@pytest.mark.parametrize(
    "other",
    [
        "The household income must not exceed the limit to be eligible.",
        "The household must purchase and prepare food together.",
        "The household pays more than $35 a month in medical expenses.",
        "Gross income must be at or below 200 percent of the level.",
        "Countable resources are below $4,500.",
        "Assets are counted.",
        "Earnings are below $500.",
        "It is at or below 130 percent of poverty.",
        "The limit is $4,500.",
        "The combined amount is $500.",
        "The total is $500.",
        "The size is three.",
        "The unit pays for shelter.",
        "The group buys food.",
        "They buy food together.",
    ],
)
def test_another_excerpt_that_can_test_the_unit_keeps_the_refusal(other):
    assert refused([ARIZONA, other])
    assert refused([other, ARIZONA])


@pytest.mark.parametrize("text", KEPT)
def test_any_other_sentence_is_read_as_before(text, monkeypatch):
    assert not v._states_one_member_condition_only(text)
    now = refused([text])
    monkeypatch.setattr(v, "_ONE_MEMBER_CONDITION", re.compile(r"(?!)"))
    assert refused([text]) == now


def test_a_test_of_the_unit_still_refuses_the_counted_judgment():
    assert sum(refused([text]) for text in KEPT) > len(KEPT) / 2
