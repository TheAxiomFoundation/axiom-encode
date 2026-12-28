"""A unit's result that rests on a test of one member states that test of the member.

"A budgetary unit gets the deduction if at least one member is 60 years or older"
gives the unit a result, and tests a member. The scope check read the unit only, and
refused the judgment about the member. Now it accepts the judgment when a rule about
the unit asks for at least one member that passes it, the sentence has a closed form
(`_ONE_MEMBER_CONDITION`), and each other excerpt tests a person only.
"""

import re
import time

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
    "The assistance unit is eligible for the shelter allowance if at least one "
    "participant is age 60 or older or receives SSI or is disabled. ",
    "An assistance unit gets a benefit if at least one member receives TANF benefits",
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
    f"{IS_ELIGIBLE} as defined in SNAP And Has Low Income.",
    f"{IS_ELIGIBLE} as described in SNAP 1920\nGross Income Below 200 Percent",
    "The household is eligible if at least one member receives NO benefits.",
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
    # A second condition, or another result, in the words of the result.
    "The household is eligible for SNAP and gets the deduction if at least one member is "
    "elderly.",
    "The household receives TANF and gets a benefit if at least one member is elderly.",
    "The household is eligible for benefits without a deduction if at least one member is "
    "elderly.",
    "The household gets no benefit if at least one member is elderly.",
    "The household is eligible for no medical deduction if at least one member is elderly.",
    "The household gets less than the benefit if at least one member is elderly.",
    "The household receives income below the benefit if at least one member is elderly.",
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


COUNT = "count_where(member_of_household, qualifying_member) >= 1"


def refused(texts, *, entity="Person", dtype="Judgment", count=COUNT, others=()):
    def rule(name, entity, dtype, formula, texts=(), later=None):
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
            "kind": "derived" if entity else "parameter",
            **({"entity": entity} if entity else {}),
            "dtype": dtype,
            "period": "Month",
            "versions": [{"effective_from": "2025-01-01", "formula": formula}]
            + ([{"effective_from": "2026-01-01", "formula": later}] if later else []),
            "metadata": {"proof": {"atoms": atoms}},
        }

    rules = [rule("qualifying_member", entity, dtype, "is_old", texts)]
    rules += [rule(*other) for other in others]
    if count:
        rules.append(rule("unit_result", "Household", "Judgment", count, [ARIZONA]))
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": rules})
    issues = v.find_source_scope_consistency_issues(content)
    return any("`qualifying_member`" in issue for issue in issues)


@pytest.mark.parametrize("text", RELEASED)
def test_a_counted_judgment_about_the_member_may_rest_on_the_sentence(
    text, monkeypatch
):
    assert not refused([text])
    # The unit's own result on a person, and an amount, are refused as before.
    assert refused([text], count=None)
    assert refused([text], dtype="Money")
    monkeypatch.setattr(v, "_ONE_MEMBER_CONDITION", re.compile(r"(?!)"))
    assert refused([text])


@pytest.mark.parametrize("text", RELEASED)
def test_a_rule_about_the_unit_may_rest_on_it_as_before(text):
    assert not refused([text], entity="Household", count=None)


@pytest.mark.parametrize(
    "count",
    [
        "count_where(member_of_household, qualifying_member) > 0",
        "is_unit and count_where(member_of_household, qualifying_member) >= 1",
        "count_where(member_of_household, qualifying_member) >= least",
    ],
)
def test_the_count_asks_for_at_least_one(count):
    assert not refused([ARIZONA], count=count, others=[("least", None, "Integer", "1")])


@pytest.mark.parametrize(
    "count",
    [
        "count_where(member_of_household, qualifying_member) >= 2",
        "count_where(member_of_household, qualifying_member) >= 1.5",
        "count_where(member_of_household, qualifying_member) > 0.5",
        "count_where(member_of_household, qualifying_member) >= 1 + 1",
        "count_where(member_of_household, qualifying_member) > 0 + 1",
        "count_where(member_of_household, qualifying_member) >= 1 == false",
        "count_where(member_of_household, qualifying_member) >= least",
        "count_where(member_of_household, qualifying_member) >= unknown",
        "count_where(member_of_household, qualifying_member) > 1",
        "count_where(member_of_household, qualifying_member) == 0",
        "count_where(member_of_household, qualifying_member) == len(member_of_household)",
        "count_where(member_of_household, qualifying_member and is_paid) >= 1",
        "count_where(member_of_household, share) >= 1",
        "sum_where(member_of_household, expenses, qualifying_member)",
        "has_member # count_where(member_of_household, qualifying_member) >= 1",
    ],
)
def test_another_use_of_the_judgment_keeps_the_refusal(count):
    others = [
        ("least", None, "Integer", "2"),
        ("share", "Person", "Judgment", "qualifying_member"),
    ]
    assert refused([ARIZONA], count=count, others=others)


def test_a_least_count_of_two_versions_keeps_the_refusal():
    count = "count_where(member_of_household, qualifying_member) >= least"
    least = [("least", None, "Integer", "1", (), "2")]
    assert refused([ARIZONA], count=count, others=least)
    # A derived rule is no fixed number.
    least = [("least", "Household", "Integer", "1")]
    assert refused([ARIZONA], count=count, others=least)


def test_a_count_by_a_rule_about_a_person_keeps_the_refusal():
    others = [("own_count", "Person", "Judgment", COUNT)]
    assert refused([ARIZONA], count=None, others=others)


@pytest.mark.parametrize(
    "other",
    [
        "has a verified disability",
        "Individuals receive it.",
        "The members who are 60 years or older",
        "The deduction is allowable for participants who have medical expenses.",
        "When an elderly person or a person with a disability has medical expenses",
    ],
)
def test_another_excerpt_about_a_person_changes_nothing(other):
    assert not refused([ARIZONA, other])
    assert not refused([other, ARIZONA])


@pytest.mark.parametrize(
    "other",
    [
        # Without a person.
        "The household must purchase and prepare food together.",
        "The AU must be certified for the month.",
        "Medical expenses must exceed $35 a month.",
        "Rent is more than $500.",
        "Cash on hand is less than $100.",
        "Everyone must buy food in common.",
        "It must pay for shelter.",
        "Persons who are elderly apply. Gross wages must be less than $500 a month.",
        # With a person, and a test of the unit.
        "The household has members who pay for shelter.",
        "Income of persons who live there is counted.",
        "Persons who are members have earnings.",
        "Persons who have resources are counted.",
        "Assets of a person who is a member are counted.",
        "The limit is for persons who are elderly.",
        "The amount for persons who are elderly is 130 percent of poverty.",
        "The combined amount of persons who are elderly is $500.",
        "The total for persons who are elderly is $500.",
        "The size counts persons who are elderly.",
        "The unit has persons who are elderly.",
        "The AU has persons who are elderly.",
        "The BU has persons who are elderly.",
        "The HH has persons who are elderly.",
        "The case has persons who are elderly.",
        "The group has persons who are elderly.",
        "Persons who are elderly buy food together.",
    ],
)
def test_another_excerpt_that_can_test_the_unit_keeps_the_refusal(other):
    assert refused([ARIZONA, other])
    assert refused([other, ARIZONA])


@pytest.mark.parametrize("text", KEPT)
def test_any_other_sentence_keeps_the_refusal(text):
    assert not v._states_one_member_condition_only(text)
    assert refused([text])


def test_a_long_run_of_spaces_is_read_fast():
    started = time.monotonic()
    for gap in (" ", "\n"):
        assert not v._states_one_member_condition_only(ARIZONA + gap * 50_000 + "x")
        assert not v._states_one_member_condition_only("The household" + gap * 50_000)
    assert time.monotonic() - started < 5
