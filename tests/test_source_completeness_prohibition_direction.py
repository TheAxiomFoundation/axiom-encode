"""The direction an "if" condition gives its pair of cases (issue #2138).

A cross-reference such as "Except as provided in subparagraphs (B) and (C)"
says nothing about the condition beside it. A prohibition's condition turns the
prohibition on, which an output named ``..._prohibited`` states as true. "Do not
apply" reads as "does not apply" does.
"""

from itertools import product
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


def _missing_pair(
    clause, *, citation, legal_id, output, selector, negate=False, description=""
):
    """Vary the public diagnostic's proposition and its two Boolean cases."""
    doc = yaml.safe_load((PROBE / "candidate.yaml").read_text())
    cases = yaml.safe_load((PROBE / "candidate.test.yaml").read_text())
    doc["module"]["source_verification"]["corpus_citation_path"] = citation
    doc["inputs"][0]["name"] = selector
    rule = doc["rules"][0]
    rule.update(name=output, source=legal_id)
    if description:
        rule["description"] = description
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
        selector=CONSTRUCTION["inputs"][0]["name"],
        negate=True,
        **CONSTRUCTION_ARGS,
    )


@LEADS
def test_a_complementary_selector_keeps_the_original_requirement(lead):
    clause = _sentence(lead, CONSTRUCTION_BODY)
    assert _pair_directions(
        clause,
        selector="construction_would_avoid_net_increase_in_units",
        **CONSTRUCTION_ARGS,
    ) == (not lead, True)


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


RESERVATIONS = [
    f"except as {verb} in {reference}"
    for verb, reference in product(
        ["provided", "otherwise provided", "specifically authorized", "set forth"],
        ["subparagraph (B)", "paragraphs (1), (2), and (3)", "section 9 of this title"],
    )
]
EFFECTS = [
    "the library changes its hours",
    "the library may use the hall",
    "the library may not use the hall",
    "the library is eligible",
    "the library is not eligible",
    "the rules do not apply",
]


@settings(max_examples=200, deadline=None)
@given(
    reservation=st.sampled_from(RESERVATIONS),
    effect=st.sampled_from(EFFECTS),
    cue=st.sampled_from(["if", "when"]),
    condition_first=st.booleans(),
    reservation_last=st.booleans(),
)
def test_property_a_reservation_never_sets_the_direction(
    reservation, effect, cue, condition_first, reservation_last
):
    _check_reservation(reservation, effect, cue, condition_first, reservation_last)


def test_all_reservation_positions_and_effects():
    for case in product(
        RESERVATIONS, EFFECTS, ["if", "when"], [False, True], [False, True]
    ):
        _check_reservation(*case)


def _check_reservation(reservation, effect, cue, condition_first, reservation_last):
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


def _pair_directions(
    clause,
    output,
    selector,
    *,
    citation="us/constructed/library",
    legal_id="constructed",
    **kwargs,
):
    """Return acceptance for the selector and its negation, in that order."""
    return tuple(
        not _missing_pair(
            clause,
            citation=citation,
            legal_id=legal_id,
            output=output,
            selector=selector,
            negate=negate,
            **kwargs,
        )
        for negate in (False, True)
    )


def test_eligibility_in_the_condition_does_not_direct_a_permission():
    clause = (
        "Except as provided in paragraph (2), the agency may not reduce benefits "
        "if the household is eligible for assistance."
    )
    assert _pair_directions(
        clause, "agency_may_reduce_benefits", "household_eligible_for_assistance"
    ) == (True, True)
    assert sc._source_exception_effect_requirement(clause) == "prohibit"


@settings(deadline=None)
@given(
    cue=st.sampled_from(["if", "when"]),
    first=st.booleans(),
    predicate=st.sampled_from(["eligible", "qualified", "entitled", "allowed"]),
)
def test_property_qualification_in_the_condition_cannot_direct_a_permission(
    cue, first, predicate
):
    condition = f"{cue} the household is {predicate}"
    effect = "the agency may not reduce benefits"
    body = f"{condition}, {effect}" if first else f"{effect} {condition}"
    assert sc._source_exception_effect_requirement(LEAD + body) == "prohibit"


@pytest.mark.parametrize(
    "predicate",
    ["is not prohibited", "is no longer prohibited", "shall cease to be prohibited"],
)
def test_a_lifted_prohibition_keeps_the_original_requirement(predicate):
    clause = (
        f"A benefit reduction {predicate} if the household requests a fair hearing."
    )
    assert _pair_directions(
        clause, "benefit_reduction_prohibited", "household_requests_fair_hearing"
    ) == (True, True)
    assert sc._source_exception_effect_requirement(clause) == "change"


@settings(deadline=None)
@given(
    lead=st.sampled_from([LEAD, ""]),
    lift=st.sampled_from(
        ["is not", "is no longer", "will cease to be", "ceases to be"]
    ),
    cue=st.sampled_from(["if", "when"]),
)
def test_property_a_lifted_prohibition_keeps_the_reference(lead, lift, cue):
    clause = f"{lead}hall use {lift} prohibited {cue} the town approves."
    assert sc._source_exception_effect_requirement(clause) == (
        "exclude" if lead else "change"
    )


def test_a_substantive_exception_still_blocks_opening():
    clause = "The library opens when staffed, except as required when a closure order is issued."
    assert _pair_directions(clause, "library_opens", "closure_order_issued") == (
        False,
        True,
    )
    assert sc._source_exception_effect_requirement(clause) == "exclude"


@settings(deadline=None)
@given(
    intro=st.sampled_from(["required", "provided", "set forth", "permitted"]),
    reference=st.sampled_from(["", " in paragraph (2)"]),
    cue=st.sampled_from(["when", "if"]),
)
def test_property_a_substantive_exception_survives(intro, reference, cue):
    clause = (
        f"The library opens when staffed, except as {intro}{reference} "
        f"{cue} the town orders closure."
    )
    assert sc._source_exception_effect_requirement(clause) == "exclude"


@pytest.mark.parametrize(
    "reference",
    [
        "paragraphs (1), (2), and (3)",
        "paragraphs (1), (2) or (3)",
        "subsections (b) and (c)",
        "paragraphs (1) or (2)",
        "paragraphs (1) through (3)",
    ],
)
def test_a_citation_list_leaves_the_whole_condition(reference):
    clause = (
        f"Except as provided in {reference}, if the town approves the plans, "
        "the library may not use the hall."
    )
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        True,
        False,
    )
    assert sc._source_exception_effect_requirement(clause) == "prohibit"


@pytest.mark.parametrize("intro", ["(1) If", "In the case of a library, if"])
def test_introductory_text_precedes_the_condition(intro):
    clause = f"{intro} the town approves the plans, the library may not use the hall."
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        True,
        False,
    )
    assert sc._source_exception_effect_requirement(clause) == "prohibit"


@pytest.mark.parametrize(
    "effect",
    [
        "the library may use the hall, but it may not use the stage",
        "the library may not use the stage",
        "the library that may not use the stage may use the hall",
    ],
)
def test_an_unrelated_prohibition_does_not_direct_the_hall_output(effect):
    clause = f"If the town approves the plans, {effect}."
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        True,
        True,
    )


@settings(deadline=None)
@given(
    intro=st.sampled_from(["(1) ", "(b)(2) ", "In the case of a library, "]),
    cue=st.sampled_from(["if", "when"]),
    lead=st.sampled_from(["", LEAD]),
)
def test_property_introductory_text_preserves_only_an_isolated_prohibition(
    intro, cue, lead
):
    prefix = f"{lead}{intro}{cue} the town approves, the library "
    assert (
        sc._source_exception_effect_requirement(prefix + "may not use the hall.")
        == "prohibit"
    )
    mixed = prefix + "may use the hall but may not use the stage."
    assert sc._source_exception_effect_requirement(mixed) == (
        "exclude" if lead else "change"
    )


def test_a_plural_modifier_does_not_reverse_eligibility():
    assert _pair_directions(
        "A household is eligible if it requests a hearing.",
        "household_eligible",
        "household_requests_hearing",
        description="Eligibility for households to whom the old limits do not apply",
    ) == (True, False)


@settings(deadline=None)
@given(
    modifier=st.sampled_from(["to whom", "for which", "where", "when", "whose"]),
    subject=st.sampled_from(["limits", "rules", "conditions"]),
)
def test_property_a_plural_modifier_is_not_the_output_predicate(modifier, subject):
    description = f"Eligibility for households {modifier} old {subject} do not apply"
    assert not sc._rule_has_negative_output_semantics(
        {"description": description}, fallback_name="household_eligible"
    )
    assert sc._rule_has_negative_output_semantics(
        {"description": f"The old {subject} do not apply."}, fallback_name=subject
    )


@settings(deadline=None)
@given(lead=st.sampled_from(["", LEAD]), cue=st.sampled_from(["if", "when"]))
def test_property_a_complementary_selector_does_not_gain_a_direction(lead, cue):
    clause = f"{lead}the library may not use the hall {cue} the town orders closure."
    assert sc._source_exception_effect_requirement(
        clause,
        output_name="hall_use_prohibited",
        selector_name="town_would_avoid_closure",
    ) == ("exclude" if lead else "change")


@pytest.mark.parametrize(
    "formula, asserted, missing",
    [("true", True, True), ("false", False, False), ("true", False, True)],
)
def test_plural_effect_requires_an_executable_false_judgment(
    formula, asserted, missing
):
    from tests.test_source_completeness import _analyze, _has_issue

    clause = "The rules do not apply."
    doc = yaml.safe_load((PROBE / "candidate.yaml").read_text())
    rule = doc["rules"][0]
    rule["name"] = "rules_apply"
    rule["metadata"]["proof"]["atoms"][0]["source"]["excerpt"] = clause
    rule["versions"][0]["formula"] = formula
    result = _analyze(
        yaml.safe_dump(doc),
        clause,
        corpus_citation_path=CONSTRUCTION_ARGS["citation"],
        test_cases=[
            {"name": "library", "input": {}, "output": {"rules_apply": asserted}}
        ],
    )
    assert _has_issue(result, "non-applicability") is missing


def test_plural_effect_keeps_an_arithmetic_exception_despite_formula_coverage():
    clause = "The rules do not apply if attendance exceeds 50."
    branch = sc.SourceStructureBranch(
        (), "source-unit", "library", clause, 0, len(clause)
    )
    assert sc._source_has_arithmetic_comparison_condition(clause)
    assert sc._source_exception_branches(
        clause,
        branches=(),
        active_branches=(),
        deferred_paths=set(),
        formula_branches=(branch,),
    )


def test_plural_effect_preserves_unless_direction():
    clause = "The rules do not apply unless the town approves the plans."
    assert _pair_directions(clause, "rules_apply", "town_approves_plans") == (
        False,
        True,
    )
    assert sc._source_exception_effect_requirement(clause) == "exclude"


def test_plural_effect_does_not_allow_collective_gate_matching():
    from tests.test_source_completeness import (
        KY_CITATION_PATH,
        _analyze,
        _has_issue,
        _ky_boolean_input,
        _ky_derived_rule,
    )

    clause = "The rules do not apply unless the person is a resident and the person is a citizen."
    doc = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": KY_CITATION_PATH}},
        "rules": [
            _ky_derived_rule(
                "person_ineligible",
                source="constructed",
                dtype="Judgment",
                formula="not person_is_resident or not person_is_citizen",
                excerpt=clause.rstrip("."),
            )
        ],
        "inputs": [
            _ky_boolean_input("person_is_resident", "The person is a resident."),
            _ky_boolean_input("person_is_citizen", "The person is a citizen."),
        ],
    }
    result = _analyze(
        yaml.safe_dump(doc),
        clause,
        corpus_citation_path=KY_CITATION_PATH,
        test_cases=[],
    )
    assert _has_issue(result, "source-explicit-conditions")


@pytest.mark.parametrize(
    "clause, name, expected",
    [
        (
            "The library opens when staffed, except as required in paragraphs (1), (2) and (3) during a closure.",
            "library_opens",
            "exclude",
        ),
        (
            LEAD + "the library may use the stage if the town approves.",
            "hall_use_prohibited",
            "exclude",
        ),
        (
            "If the town approves, the library may not use the hall.",
            "van_use_prohibited",
            "change",
        ),
        (
            "The library may not use the hall if the town approves, and the stage opens daily.",
            "hall_use_prohibited",
            "change",
        ),
    ],
)
def test_ambiguous_or_unrelated_effect_keeps_the_original_clause(
    clause, name, expected
):
    assert sc._source_exception_effect_requirement(clause, output_name=name) == expected


@settings(deadline=None)
@given(
    subject=st.sampled_from(["The rules", "Library fees", "Hall limits"]),
    exception=st.sampled_from(["unless", "except when"]),
)
def test_property_plural_effect_does_not_reverse_a_negative_proposition(
    subject, exception
):
    clause = f"{subject} do not apply {exception} the town approves."
    assert not sc._direct_exception_reverses_negative_proposition(clause)
    assert sc._source_exception_effect_requirement(clause) == "exclude"


@pytest.mark.parametrize(
    "effect",
    [
        "the old limits do not apply and the library may use the hall",
        "the library may use the hall and the old limits do not apply",
    ],
)
def test_coordinated_plural_lift_keeps_the_permission_neutral(effect):
    clause = f"If the town approves, {effect}."
    assert (
        sc._source_exception_effect_requirement(
            clause, output_name="library_may_use_hall"
        )
        == "change"
    )
