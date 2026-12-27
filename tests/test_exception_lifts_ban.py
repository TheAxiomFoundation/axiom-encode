""" "No individual may participate ... unless ...": the exception lifts a ban (#3213).

The sentences are made up; the first one shortens 7 CFR 273.3(a). Every rule is judged
through the replay of a whole module with its test cases.
"""

import re
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

A = "member_participates_in_another_household"
B = "member_is_resident_of_shelter"
MAY = "No individual may participate as a member of more than one household, unless the individual is a resident of a shelter."
BANS = (
    MAY,
    MAY.replace("may participate", "shall participate"),
    MAY.replace("may participate", "is eligible to participate"),
    MAY.replace("may participate", "shall be entitled to participate"),
)
CITATION = "us/regulation/7/9999/3"
MODULE = "regulations/7/9999/3"
BARRED = f"{A} and not {B}"
MAY_TAKE_PART = f"not {A} or {B}"
TURNED_ROUND = f"not {A} and not {B}"
OFFERED = "The person may take part in this household."
NO_NO, YES_NO, YES_YES, NO_YES = (0, 0), (1, 0), (1, 1), (0, 1)


def _refused(source, name, formula, rows, description="", facts=(A, B)):
    """The direction that the pair check asks for, or None if it accepts the rule."""

    fact = {"entity": "Person", "dtype": "Boolean", "period": "Month"}
    rule = {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "period": "Month",
        "source": "7 CFR 9999.3",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": CITATION, "excerpt": source},
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }
    if description:
        rule["description"] = description
    cases = []
    for row in rows:
        given = {key: bool(value) for key, value in zip(facts, row, strict=True)}
        holds = eval(formula, {}, given)  # noqa: S307 - the test's own formulas
        cases.append(
            {
                "name": "case_" + "".join(map(str, row)),
                "period": "2026-05",
                "input": {f"us:{MODULE}#input.{k}": v for k, v in given.items()},
                "output": {f"us:{MODULE}#{name}": "holds" if holds else "not_holds"},
            }
        )
    report = replay_case(
        ReplayCase(
            case_id="made-up",
            run_id="made-up",
            citation=CITATION,
            module_path=MODULE + ".yaml",
            candidate=yaml.safe_dump(
                {
                    "format": "rulespec/v1",
                    "module": {
                        "source_verification": {"corpus_citation_path": CITATION}
                    },
                    "inputs": [{"name": key, **fact} for key in facts],
                    "rules": [rule],
                },
                sort_keys=False,
            ),
            tests=yaml.safe_dump(cases, sort_keys=False),
            source=source,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert report["error"] is None
    found = [text for text in report["issues"] if "paired positive/blocking" in text]
    return re.search(r"\[(enable|exclude|change)\]", found[0])[1] if found else None


ROWS = {
    "barred-not-entitled": (
        "member_barred",
        BARRED,
        (NO_NO, YES_NO, YES_YES),
        "The person is not entitled to take part in this household.",
        True,
    ),
    "barred": (
        "member_barred",
        BARRED,
        (NO_NO, YES_NO, YES_YES),
        "The person is barred from taking part in this household.",
        True,
    ),
    "may-take-part": (
        "member_may_take_part",
        MAY_TAKE_PART,
        (NO_NO, YES_NO, YES_YES),
        OFFERED,
        True,
    ),
    "turned-round": (
        "member_may_take_part",
        TURNED_ROUND,
        (NO_NO, NO_YES, YES_NO),
        OFFERED,
        False,
    ),
}


@pytest.mark.parametrize("source", BANS, ids=["may", "shall", "eligible", "entitled"])
@pytest.mark.parametrize("row", ROWS)
def test_the_four_rules_of_the_issue(source, row):
    name, formula, rows, description, right = ROWS[row]
    assert (_refused(source, name, formula, rows, description) is None) is right


@pytest.mark.parametrize(
    "sentence",
    [
        # 7 CFR 273.3(a), third sentence, up to its exception.
        "No individual may participate as a member of more than one household or in more "
        "than one project area, in any month,",
        "(a) Residency. No individual may participate in more than one household",
        "No individual may participate in a household, or in a project area,",
        "No individual may participate under \u00a7 271.2 or 7 U.S.C. 2015",
        "No individual shall participate twice",
        "No individual can participate twice",
        "No individual will participate twice",
        "No individual who is disabled may participate twice",
        "No household whose income is above the limit may participate",
        "No household in which a member is a student may participate",
        "No person who may apply shall be paid",
        "Under this section, no individual may participate twice",
        "Except as provided in paragraph (2), no individual may participate twice",
        "No deduction shall be allowed under subsection (a)",
        "An individual may not participate twice",
        "An individual shall not participate twice",
        "An individual must not participate twice",
        "An individual cannot participate twice",
        "An individual who receives assistance may not participate twice",
        "A household whose income exceeds the limit may not participate",
        "The State agency may not terminate benefits",
        "An individual may not participate in a month in which the individual is away",
    ],
)
def test_a_plain_ban_is_lifted_by_its_exception(sentence):
    text = f"{sentence} unless the individual is a resident of a shelter."
    assert sc._source_exception_effect_requirement(text) == "enable"


@pytest.mark.parametrize(
    "sentence",
    [
        # No ban, or a "no" and a "may not" of something else.
        "An individual may participate in one household",
        "No later than January 1, the agency shall pay",
        "No fewer than three members shall apply",
        "No report is required before the agency shall pay",
        "A household with no income shall pay",
        "A household that may not work pays a fee",
        "The amount that the agency may not recover rises",
        "The agency may not only visit but also call",
        # A second statement can own the exception.
        "No individual may participate twice, and the agency shall pay the claim",
        "No individual may participate twice and the agency shall pay the claim",
        "An individual may not participate twice, but the agency pays the claim",
        "The individual may not participate. The agency pays the claim",
        # The limits on the subject.
        "If the income is high, the individual may not participate",
        "After the agency acts the individual may not participate",
        # A ban on a refusal: "eligible" and "denied" are both plain outputs.
        "No household shall be denied benefits",
        "The agency may not deny benefits",
        "No agency may fail to act",
    ],
)
def test_any_other_sentence_keeps_its_direction(sentence):
    text = f"{sentence} unless the individual is a resident of a shelter."
    assert sc._source_exception_effect_requirement(text) == "exclude"


@pytest.mark.parametrize("cue", ["except", "except when", "except if"])
def test_except_after_a_ban_keeps_its_direction(cue):
    text = f"No individual may participate twice, {cue} the individual is a student."
    assert sc._source_exception_effect_requirement(text) == "exclude"


RIGHT = (NO_NO, YES_NO, YES_YES)
NOT_FORM = "An individual may not participate as a member of more than one household, unless the individual is a resident of a shelter."


@pytest.mark.parametrize("source", [MAY, NOT_FORM], ids=["no-may", "may-not"])
@pytest.mark.parametrize(
    ("name", "description", "states_ban"),
    [
        ("dual_participation_prohibited", "", True),
        ("member_barred_from_second_household", "", True),
        ("dual_participation_denied", "", True),
        ("second_household_limit_applies", "", True),
        ("one_household_minimum_applies", "", True),
        ("member_cannot_take_part", "", True),
        ("one_household_rule_applies", "", True),
        ("member_in_only_one_household", "", True),
        ("member_may_not_take_part", "", True),
        ("member_disqualified", "", True),
        ("dual_participation", "The person may not take part in this household.", True),
        ("dual_participation", "True when the person is prohibited from it.", True),
        ("dual_participation", "No individual may take part twice, unless.", True),
        ("dual_participation", "", False),
        ("member_may_take_part", "", False),
        ("dual_participation_allowed", "", False),
        ("dual_participation_not_prohibited", "", False),
        ("dual_participation", "The person isn't let into a second one.", True),
        ("dual_participation", "Living in two households. It is barred.", False),
        # The description repeats the sentence, the name says what "true" means.
        ("member_may_take_part", MAY, False),
    ],
)
def test_the_output_of_a_ban_is_read_by_its_words(
    source, name, description, states_ban
):
    barred = _refused(source, name, BARRED, RIGHT, description)
    allowed = _refused(source, name, MAY_TAKE_PART, RIGHT, description)
    assert (barred, allowed) == ((None, "enable") if states_ban else ("enable", None))


@pytest.mark.parametrize(
    ("source", "name", "formula", "right"),
    [
        # A grant with an exception, and a refusal with a condition.
        ("A person is eligible unless {}.", "person_barred", B, True),
        ("A person is eligible unless {}.", "person_barred", f"not {B}", False),
        ("A person is eligible unless {}.", "person_eligible", f"not {B}", True),
        ("A person is not eligible if {}.", "person_prohibited", B, True),
        # Sentences that aren't read as such a ban: the words don't count beside them.
        ("Use of a hall is prohibited, except if {}.", "use_prohibited", B, False),
        (
            "Use of a hall is prohibited, except if {}.",
            "use_prohibited",
            f"not {B}",
            True,
        ),
        ("If it rains, a person may not work, unless {}.", "work_barred", B, False),
        (
            "If it rains, a person may not work, unless {}.",
            "work_barred",
            f"not {B}",
            True,
        ),
        (
            "No household shall be refused unless {}.",
            "household_eligible",
            f"not {B}",
            True,
        ),
        ("The agency may not terminate it unless {}.", "agency_may_terminate", B, True),
        ("The agency may not terminate it unless {}.", "termination_allowed", B, True),
    ],
)
def test_a_bar_word_counts_only_beside_a_sentence_that_is_read(
    source, name, formula, right
):
    text = source.format("the member is a resident of a shelter")
    refused = _refused(text, name, formula, ((0,), (1,)), facts=(B,))
    assert (refused is None) is right


@pytest.mark.parametrize(
    ("name", "bar"),
    [
        ("person_barred", True),
        ("person_barred_from_program", True),
        ("transfer_prohibited_under_section_1", True),
        ("person_not_barred", False),
        ("transfer_no_longer_prohibited", False),
        ("prohibited_transfer_made", False),
        ("barred_person_receives_notice", False),
        ("rebarred_steel", False),
    ],
)
def test_a_name_that_states_a_bar(name, bar):
    assert sc._rule_has_negative_output_semantics(None, fallback_name=name) is bar


@pytest.mark.parametrize(
    ("description", "bar"),
    [
        ("The person is barred from taking part.", True),
        ("The person shall be prohibited from taking part.", True),
        ("The person is not barred from taking part.", False),
        ("A person who is barred receives a notice.", False),
        ("The person takes part if the spouse is barred.", False),
    ],
)
def test_a_description_that_states_a_bar(description, bar):
    rule = {"name": "taking_part", "description": description}
    assert sc._rule_has_negative_output_semantics(rule, fallback_name="x") is bar


def test_two_facts_of_one_exception():
    """ "Barred" is true when either fact is absent; the act needs both."""

    facts = ("member_is_resident_of_shelter", "member_is_registered_student")
    text = "No individual may participate twice unless the individual is a resident of a shelter and is a registered student."
    both = " and ".join(facts)
    rows = ((1, 1), (0, 1), (1, 0))
    assert _refused(text, "member_barred", f"not ({both})", rows, facts=facts) is None
    assert _refused(text, "member_may_take_part", both, rows, facts=facts) is None
    for name, formula in (("member_barred", both), ("member_may", f"not ({both})")):
        assert _refused(text, name, formula, rows, facts=facts) == "enable"


def test_a_required_exception_beside_a_ban():
    """A reversed bar is refused through its formula, a right one isn't."""

    from axiom_encode.harness import exception_fact_orientation as orientation

    requirement = sc._source_exception_effect_requirement(MAY)
    part = orientation.exception_part(MAY, requirement=requirement)
    assert part == ("unless the individual is a resident of a shelter", False)
    for name, formula, found in (
        ("member_barred", BARRED, None),
        ("member_barred", f"{A} and {B}", B),
        ("dual_participation_denied", f"not {B}", None),
        ("member_may_take_part", MAY_TAKE_PART, None),
    ):
        rule = {"name": name, "dtype": "Judgment", "versions": [{"formula": formula}]}
        assert (
            orientation.required_exception_fact(
                MAY, name, [B], requirement=requirement, principal_rules={name: rule}
            )
            == found
        )


FIXTURE = Path(__file__).parent / "fixtures" / "made-up-one-household-ban"


def test_the_replay_fixture_has_no_finding():
    """The pair is also ``us_replay_benchmark/local-made-up-one-household-ban-20261226``."""

    case = ReplayCase(
        case_id="made-up",
        run_id="made-up",
        citation=CITATION,
        module_path=MODULE + ".yaml",
        candidate=(FIXTURE / "candidate.yaml").read_text(),
        tests=(FIXTURE / "candidate.test.yaml").read_text(),
        source=(FIXTURE / "source.txt").read_text(),
        source_metadata=None,
        policy_prefix="us",
    )
    report = replay_case(case)
    assert (report["error"], report["issues"]) == (None, [])


def test_a_ban_with_a_condition_and_an_exception():
    """The pair on the exception is asked for, not the one on the condition."""

    text = (
        "No benefits may be paid if the household has moved unless the agency agrees."
    )
    facts = ("household_has_moved", "agency_agrees")
    paid = f"not {facts[0]} or {facts[1]}"
    assert _refused(text, "benefits_may_be_paid", paid, RIGHT, facts=facts) is None
    denied = f"{facts[0]} and not {facts[1]}"
    assert _refused(text, "payment_barred", denied, RIGHT, facts=facts) is None
    wrong = f"not {facts[0]} and not {facts[1]}"
    rows = (NO_NO, NO_YES, YES_NO)
    assert _refused(text, "benefits_may_be_paid", wrong, rows, facts=facts) == "enable"
