"""The direction an "if" condition gives its pair of cases (issue #2138).

A cross-reference such as "Except as provided in subparagraphs (B) and (C)"
says nothing about the condition beside it. A prohibition's condition turns the
prohibition on, which an output named ``..._prohibited`` states as true. "Do not
apply" reads as "does not apply" does.
"""

from pathlib import Path

import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode.harness import source_completeness as sc
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

PROBE = Path(__file__).parent / "fixtures" / "usc-42-1437g-prohibition"
LEAD = "Except as provided in subparagraphs (B) and (C), "
CONSTRUCTION = yaml.safe_load((PROBE / "candidate.yaml").read_text())
CONSTRUCTION_RULE = CONSTRUCTION["rules"][0]
CONSTRUCTION_BODY = CONSTRUCTION_RULE["metadata"]["proof"]["atoms"][0]["source"][
    "excerpt"
].removeprefix(LEAD)
CONSTRUCTION_ARGS = dict(
    citation="us/statute/42/1437g/z",
    legal_id=CONSTRUCTION_RULE["source"],
    output=CONSTRUCTION_RULE["name"],
)
REVIEW = (
    "if the Secretary asserts a financial claim against or establishes a "
    "liability amount with respect to a State agency under paragraph (1), the "
    "State may seek administrative and judicial review of the action pursuant to "
    "section 2023 of this title."
)
CLAIM = "secretary_asserts_financial_claim_or_establishes_liability_amount"
NO_CLAIM = "secretary_neither_asserts_financial_claim_nor_establishes_liability_amount"


def _sentence(lead, body):
    return lead + body if lead else body[0].upper() + body[1:]


def _missing_pair(clause, *, citation, legal_id, output, selector, negate=False):
    """Vary the public diagnostic's proposition and its two Boolean cases."""
    doc = yaml.safe_load((PROBE / "candidate.yaml").read_text())
    cases = yaml.safe_load((PROBE / "candidate.test.yaml").read_text())
    doc["module"]["source_verification"]["corpus_citation_path"] = citation
    doc["inputs"][0]["name"] = selector
    rule = doc["rules"][0]
    rule.update(name=output, source=legal_id)
    atom = rule["metadata"]["proof"]["atoms"][0]
    source = (
        (PROBE / "source.txt").read_text().replace(atom["source"]["excerpt"], clause)
    )
    atom["source"].update(corpus_citation_path=citation, excerpt=clause)
    rule["versions"][0]["formula"] = f"not {selector}" if negate else selector
    module = "statutes/probe/" + citation.rsplit("/", 1)[-1]
    for case, value in zip(cases, (True, False), strict=True):
        case["input"] = {f"us:{module}#input.{selector}": value}
        case["output"] = {
            f"us:{module}#{output}": "holds" if value != negate else "not_holds"
        }
    report = replay_case(
        ReplayCase(
            case_id="probe",
            run_id="probe",
            citation=citation,
            module_path=module + ".yaml",
            candidate=yaml.safe_dump(doc, sort_keys=False),
            tests=yaml.safe_dump(cases, sort_keys=False),
            source=source,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert report["error"] is None
    return any("paired positive/blocking" in issue for issue in report["issues"])


LEADS = pytest.mark.parametrize("lead", [LEAD, ""], ids=["reference", "bare"])


@LEADS
def test_a_prohibition_output_turns_on_with_its_condition(lead):
    clause = _sentence(lead, CONSTRUCTION_BODY)
    assert sc._source_exception_effect_requirement(clause) == "prohibit"
    assert not _missing_pair(
        clause, selector=CONSTRUCTION["inputs"][0]["name"], **CONSTRUCTION_ARGS
    )
    assert _missing_pair(
        clause,
        selector="construction_would_avoid_net_increase_in_units",
        negate=True,
        **CONSTRUCTION_ARGS,
    )


@LEADS
def test_a_permission_with_a_reference_reads_as_it_does_alone(lead):
    clause = _sentence(lead, REVIEW)
    assert sc._source_exception_effect_requirement(clause) == "change"
    assert not _missing_pair(
        clause,
        citation="us/statute/7/2025/z",
        legal_id="7 U.S.C. 2025(c)(7)(A)",
        output="state_may_seek_review",
        selector=CLAIM,
    )


@pytest.mark.parametrize(
    ("output", "negate"),
    [
        ("benefit_reduction_prohibited", False),
        ("agency_may_reduce_benefits", True),
        ("household_keeps_full_benefits", False),
        ("benefit_reduction", True),
    ],
)
def test_every_faithful_output_of_a_prohibition_passes(output, negate):
    """Only the ``_prohibited`` output says which way its condition points."""

    args = dict(
        citation="us/constructed/reduction",
        legal_id="constructed",
        output=output,
        selector="household_requests_fair_hearing",
    )
    clause = (
        "An agency may not reduce benefits if the household requests a fair hearing."
    )
    assert not _missing_pair(clause, negate=negate, **args)
    assert _missing_pair(clause, negate=not negate, **args) == (
        output == "benefit_reduction_prohibited"
    )


@LEADS
@pytest.mark.parametrize("verb", ["do not apply", "does not apply"])
@pytest.mark.parametrize("condition_first", [False, True])
def test_a_lift_turns_a_prohibition_off(lead, verb, condition_first):
    condition = "if the household requests a fair hearing"
    lift = f"subparagraphs (A) and (B) {verb}"
    body = f"{condition}, {lift}." if condition_first else f"{lift} {condition}."
    clause = _sentence(lead, body)
    args = dict(
        citation="us/constructed/lift",
        legal_id="constructed",
        output="benefit_reduction_prohibited",
        selector="household_requests_fair_hearing",
    )
    assert sc._source_exception_effect_requirement(clause) == "exclude"
    assert not _missing_pair(clause, negate=True, **args)
    assert _missing_pair(clause, **args)


@pytest.mark.parametrize("verb", ["do not apply", "does not apply"])
def test_a_plural_lift_is_a_condition_cue_and_an_unconditional_one_is_not(verb):
    # 12 U.S.C. 1467a(c)(9)(F), whose condition is the list below it.
    clause = (
        f"Subparagraphs (A) and (B) {verb} with respect to any trust that becomes "
        "a savings and loan holding company with respect to a savings association, "
        "if" + chr(0x2014)
    )
    cues = sc._source_exception_or_applicability_matches(clause)
    assert [cue.group() for cue in cues] == [verb, "if"]
    assert sc._source_exception_effect_requirement(clause) == "exclude"
    assert sc._source_unconditional_nonapplicability(f"Paragraphs (1) and (2) {verb}.")


@settings(max_examples=200, deadline=None)
@given(
    reservation=st.builds(
        "except as {} in {}".format,
        st.sampled_from(
            ["provided", "otherwise provided", "specifically authorized", "set forth"]
        ),
        st.sampled_from(
            [
                "subparagraph (B)",
                "paragraphs (1), (2), and (3)",
                "section 9 of this title",
            ]
        ),
    ),
    effect=st.sampled_from(
        [
            "the library changes its hours",
            "the library may use the hall",
            "the library may not use the hall",
            "the library is eligible",
            "the library is not eligible",
            "the rules do not apply",
        ]
    ),
    cue=st.sampled_from(["if", "when"]),
    condition_first=st.booleans(),
    reservation_last=st.booleans(),
)
def test_property_a_reservation_never_sets_the_direction(
    reservation, effect, cue, condition_first, reservation_last
):
    condition = f"{cue} the town approves the plans"
    bare = f"{condition}, {effect}" if condition_first else f"{effect} {condition}"
    reserved = (
        f"{bare}, {reservation}" if reservation_last else f"{reservation}, {bare}"
    )
    assert sc._source_exception_effect_requirement(
        reserved + "."
    ) == sc._source_exception_effect_requirement(bare + ".")


def test_a_reservation_that_is_the_only_exception_stays_one():
    for clause in (
        "Except as provided in paragraph (2), the library opens daily.",
        "The library opens daily, except as provided in paragraph (2).",
        # The "if" belongs to the reservation.
        "The library opens daily, except as provided in paragraph (2) if it snows.",
    ):
        assert sc._source_exception_effect_requirement(clause) == "exclude"
    # A household the clause leaves out is an exception, not a reference.
    assert (
        sc._source_exception_effect_requirement(
            "Except as to a new member, the library lends books if the member asks."
        )
        == "exclude"
    )


@pytest.mark.parametrize(
    ("effect", "expected"),
    [
        ("the band must not play", "prohibit"),
        ("the hall shall not be used", "prohibit"),
        ("no band may use the hall", "prohibit"),
        ("the band cannot use the hall", "prohibit"),
        ("use of the hall is prohibited", "prohibit"),
        ("the band may not only use the hall but also reserve it", "change"),
        ("the band may use the hall", "change"),
        ("the band is not eligible", "exclude"),
        ("the band is eligible", "enable"),
    ],
)
def test_the_direction_of_a_condition(effect, expected):
    for clause in (f"{effect} if it rains.", f"if it rains, {effect}."):
        assert sc._source_exception_effect_requirement(clause) == expected
    # What the condition itself forbids says nothing about the effect.
    assert (
        sc._source_exception_effect_requirement(
            "The band plays indoors if it may not use the garden."
        )
        == "change"
    )
