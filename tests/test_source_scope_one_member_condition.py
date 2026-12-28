"""A unit's result that rests on a test of one member states that test of the member.

"A budgetary unit gets the deduction if at least one member is 60 years or older"
gives the unit a result, and tests a member. The scope check read the unit only, and
refused the judgment about the member. `_states_one_member_condition_only` releases
such a sentence for a `Person` judgment, and only when nothing else in it can be a
test of the unit.
"""

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as v

UNIT_TEST = "The household income must not exceed the limit to be eligible."
RELEASED = [
    "A SNAP budgetary unit(g) gets a standard medical deduction if at least one member "
    "is 60 years or older or has a verified disability.",
    "The excess medical deduction is given to an assistance unit (AU) that has at least "
    "one eligible member who is elderly (60 years of age or older) or disabled as "
    "defined by Supplemental Nutrition Assistance Program (SNAP) policy.",
    "Mixed households are considered to be categorically eligible if at least one "
    "household member receives a TEA benefit",
    "The household is eligible for the credit when at least one person\nhas a disability.",
]
KEPT = [
    UNIT_TEST,
    # Another test of the unit, in front or behind.
    "A household with income below the limit is eligible if at least one member is old.",
    "The household is eligible if its resources are low and at least one member is old.",
    "The household is eligible if at least one member is old and its income is low.",
    "The household is eligible if at least one member is old and the household income is "
    "low.",
    "The household is eligible if at least one member is old and total income is low.",
    "The household is eligible if at least one member is old. The income is low.",
    "The household is eligible if at least one member is old; the family income is low.",
    "Households with at least one member who is 60 years of age or over must only meet "
    "the net income limits.",
    "The household is not eligible if at least one member is on strike.",
    "Only a household is eligible if at least one member is old.",
    # Two units, no unit result in front, another count, or no member.
    "The family of a household is eligible if at least one member is old.",
    "If at least one member is old, the household is eligible.",
    "The household is eligible if at least two members are old.",
    "The household is eligible if all of the income is counted.",
    "The household is eligible if at least one resource is counted.",
    "The household is eligible if at least one member of the group applies.",
]


def refused(texts, entity="Person", dtype="Judgment"):
    atoms = [
        {"path": "versions[0].formula", "kind": "condition", "source": {"excerpt": t}}
        for t in texts
    ]
    rule = {
        "name": "qualifying_member",
        "kind": "derived",
        "entity": entity,
        "dtype": dtype,
        "period": "Month",
        "versions": [{"effective_from": "2025-01-01", "formula": "is_old"}],
        "metadata": {"proof": {"atoms": atoms}},
    }
    content = yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]})
    return bool(v.find_source_scope_consistency_issues(content))


@pytest.mark.parametrize("text", RELEASED)
def test_a_judgment_about_the_member_may_rest_on_the_sentence(text, monkeypatch):
    assert not refused([text])
    assert not refused([text, RELEASED[0]])
    # The unit test beside it still refuses the rule, and so does another kind of rule.
    assert refused([text, UNIT_TEST])
    assert refused([text], dtype="Money")
    monkeypatch.setattr(v, "_states_one_member_condition_only", lambda _text: False)
    assert refused([text])


@pytest.mark.parametrize("text", RELEASED)
def test_a_rule_about_the_unit_may_rest_on_it_as_before(text):
    assert not refused([text], entity="Household")


@pytest.mark.parametrize("text", KEPT)
def test_any_other_sentence_is_read_as_before(text):
    assert not v._states_one_member_condition_only(text)


@pytest.mark.parametrize("text", [KEPT[0], *KEPT[1:4], *KEPT[7:9]])
def test_a_test_of_the_unit_still_refuses_the_judgment_about_a_member(text):
    assert refused([text])
