"""The direction an "if" condition gives its pair of cases (issue #2138).

Only the reviewed sentence, output and selector shapes change the direction.
Other pairs keep the general clause requirement, including its exception cue.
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
    assert sc._source_exception_effect_requirement(clause) == (
        "prohibit" if lead else "change"
    )
    assert not _missing_pair(
        clause, selector=CONSTRUCTION["inputs"][0]["name"], **CONSTRUCTION_ARGS
    )
    assert _missing_pair(
        clause,
        selector=CONSTRUCTION["inputs"][0]["name"],
        negate=True,
        **CONSTRUCTION_ARGS,
    ) is bool(lead)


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
    assert _pair_directions(
        clause,
        citation="us/statute/7/2025/z",
        legal_id="7 U.S.C. 2025(c)(7)(A)",
        output="state_may_seek_review",
        selector=CLAIM,
    ) == (True, True)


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
    """An unreserved reduction keeps main's direction for every output."""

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
    assert not _missing_pair(clause, negate=not negate, **args)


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
def test_nonapplicability_cues_outside_the_lift_keep_main_behavior(verb):
    # 12 U.S.C. 1467a(c)(9)(F), whose condition is the list below it.
    clause = (
        f"Subparagraphs (A) and (B) {verb} with respect to any trust that becomes "
        "a savings and loan holding company with respect to a savings association, "
        "if" + chr(0x2014)
    )
    cues = sc._source_exception_or_applicability_matches(clause)
    singular = verb == "does not apply"
    assert [cue.group() for cue in cues] == ([verb, "if"] if singular else ["if"])
    assert sc._source_exception_effect_requirement(clause) == (
        "exclude" if singular else "change"
    )
    assert (
        bool(
            sc._source_unconditional_nonapplicability(f"Paragraphs (1) and (2) {verb}.")
        )
        is singular
    )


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
def test_property_only_a_matching_reservation_changes_direction(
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
    allowed = (
        condition_first
        and not reservation_last
        and reservation == "except as provided in paragraphs (1), (2), and (3)"
        and effect == "the library may not use the hall"
    )
    assert sc._source_exception_effect_requirement(bare + ".") == (
        sc._clause_effect_requirement(bare + ".")
    )
    assert sc._source_exception_effect_requirement(reserved + ".") == (
        "prohibit" if allowed else sc._clause_effect_requirement(reserved + ".")
    )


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
        ("the band must not play", "change"),
        ("the hall shall not be used", "change"),
        ("no band may use the hall", "change"),
        ("the band cannot use the hall", "change"),
        ("use of the hall is prohibited", "change"),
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
    ) == (False, True)
    assert sc._source_exception_effect_requirement(clause) == "exclude"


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
    assert sc._source_exception_effect_requirement(LEAD + body) == "exclude"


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
    "reference, allowed",
    [
        ("paragraph (2)", True),
        ("paragraphs (1) and (2)", True),
        ("paragraphs (1) through (3)", True),
        ("paragraphs (1), (2), and (3)", True),
        ("paragraphs (1), (2), (3)", True),
        ("paragraphs (1), (2) or (3)", False),
        ("subsections (b) and (c)", False),
        ("paragraphs (1) or (2)", False),
    ],
)
def test_a_citation_list_leaves_the_whole_condition(reference, allowed):
    clause = (
        f"Except as provided in {reference}, if the town approves the plans, "
        "the library may not use the hall."
    )
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        allowed,
        not allowed,
    )
    assert sc._source_exception_effect_requirement(clause) == (
        "prohibit" if allowed else "exclude"
    )


@pytest.mark.parametrize("intro", ["(1) If", "In the case of a library, if"])
def test_introductory_text_precedes_the_condition(intro):
    clause = f"{intro} the town approves the plans, the library may not use the hall."
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        True,
        True,
    )
    assert sc._source_exception_effect_requirement(clause) == "change"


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
def test_property_introductory_text_keeps_the_original_requirement(intro, cue, lead):
    prefix = f"{lead}{intro}{cue} the town approves, the library "
    assert sc._source_exception_effect_requirement(
        prefix + "may not use the hall."
    ) == ("exclude" if lead else "change")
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
    assert not sc._rule_has_negative_output_semantics(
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
@pytest.mark.parametrize("singular", [True, False])
def test_plural_effect_preserves_the_unconditional_judgment_check(
    formula, asserted, missing, singular
):
    from tests.test_source_completeness import _analyze, _has_issue

    clause = "The rule does not apply." if singular else "The rules do not apply."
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
    assert _has_issue(result, "non-applicability") is (singular and missing)


@settings(deadline=None)
@given(subject=st.sampled_from(["The rules", "The limits", "The fees"]))
def test_property_plural_effect_adds_no_standalone_cue(subject):
    clause = f"{subject} do not apply."
    assert not sc._source_unconditional_nonapplicability(clause)
    assert not sc._source_exception_or_applicability_matches(clause)
    assert sc._source_exception_effect_requirement(clause) == "change"


def test_plural_effect_keeps_formula_coverage_of_an_arithmetic_comparison():
    clause = "The rules do not apply if attendance exceeds 50."
    branch = sc.SourceStructureBranch(
        (), "source-unit", "library", clause, 0, len(clause)
    )
    assert sc._source_has_arithmetic_comparison_condition(clause)
    assert not sc._source_exception_branches(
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


_APPROVAL = "Except as provided in paragraph (2), if the town approves the plans, "
_PERMISSION = (
    "Except as provided in paragraph (2), the library may use the hall "
    "if the town is eligible."
)


@pytest.mark.parametrize(
    "clause, output, selector, extra, main_directions",
    [
        (
            "The library opens daily, except as provided in paragraphs (1), (2), "
            "and (3) if the town orders closure.",
            "library_opens",
            "town_orders_closure",
            {},
            (False, True),
        ),
        *[
            (
                _APPROVAL + effect + ".",
                "hall_use_prohibited",
                "town_approves_plans",
                {},
                (False, True),
            )
            for effect in (
                "no use of the hall is prohibited",
                "the library may not prohibit use of the hall",
                "the library may not use the stage and has the right to use the hall",
                "a library with no outstanding fines may use the hall",
            )
        ],
        *[
            (_PERMISSION, output, "town_eligible", {}, (False, True))
            for output in ("library_may_use_hall", "hall_use_prohibited")
        ],
        (
            "A household is eligible if it requests a hearing.",
            "household_eligible",
            "household_requests_hearing",
            {"description": "Eligibility in counties the old limits do not apply to"},
            (True, False),
        ),
        (
            "A household is eligible for benefits to which the old limits do not "
            "apply if it requests a hearing.",
            "household_eligible",
            "household_requests_hearing",
            {},
            (True, False),
        ),
        (
            "If the town approves the plans, the old limits do not apply and the "
            "library opens.",
            "library_opens",
            "town_approves_plans",
            {},
            (True, True),
        ),
        (
            "The rules do not apply if the town approves the plans.",
            "rules_do_not_apply",
            "town_approves_plans",
            {},
            (True, True),
        ),
        (
            LEAD + CONSTRUCTION_BODY,
            CONSTRUCTION_ARGS["output"],
            "construction_avoids_net_increase_in_units",
            {
                "citation": CONSTRUCTION_ARGS["citation"],
                "legal_id": CONSTRUCTION_ARGS["legal_id"],
            },
            (False, True),
        ),
    ],
    ids=[
        "qualified-list",
        "negative-subject",
        "ban-on-banning",
        "stage-and-hall",
        "fines",
        "permission",
        "permission-prohibition",
        "relative-description",
        "relative-source",
        "other-output",
        "negative-output",
        "avoids",
    ],
)
def test_outside_shapes_preserves_main_pair(
    monkeypatch, clause, output, selector, extra, main_directions
):
    """Compare both replays to the general classifier and its fe6e93870 results."""

    def main_effect(text, **kwargs):
        return sc._clause_effect_requirement(sc._collapse_text(text))

    actual = _pair_directions(clause, output, selector, **extra)
    monkeypatch.setattr(sc, "_source_exception_effect_requirement", main_effect)
    assert (
        actual == _pair_directions(clause, output, selector, **extra) == main_directions
    )


@settings(deadline=None)
@given(
    number=st.integers(min_value=1, max_value=999),
    cue=st.sampled_from(["if", "when"]),
    extra=st.sampled_from(
        [
            "and has the right to use the hall",
            "or reserve the stage",
            "unless the stage opens",
            "when it rains",
            "and the town lifts the ban",
            "but the library may use the garden",
        ]
    ),
)
def test_property_extra_predicate_keeps_main_requirement(number, cue, extra):
    clause = (
        f"Except as provided in paragraph ({number}), {cue} the town approves "
        f"the plans, the library may not use the hall {extra}."
    )
    assert sc._source_exception_effect_requirement(
        clause, output_name="hall_use_prohibited", selector_name="town_approves_plans"
    ) == sc._clause_effect_requirement(clause)


def test_a_sentence_split_at_a_semicolon_keeps_main_direction():
    clause = (
        "The council may not reserve the stage; "
        + _APPROVAL.lower()
        + "the library may not use the hall."
    )
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        False,
        True,
    )


@pytest.mark.parametrize("word", ["if", "when", "ought", "no", "ban", "may"])
def test_a_second_operator_cannot_fill_a_noun_slot(word):
    clause = _APPROVAL + f"the {word} may not use the hall."
    assert (
        sc._source_exception_effect_requirement(
            clause,
            output_name="hall_use_prohibited",
            selector_name="town_approves_plans",
        )
        == "exclude"
    )


@pytest.mark.parametrize(
    "output, selector",
    [
        ("stage_use_prohibited", "town_approves_plans"),
        ("hall_use_prohibited", "town_avoids_approving_plans"),
    ],
)
def test_a_citation_requires_both_names(output, selector):
    clause = _APPROVAL + "the library may not use the hall."
    assert (
        sc._source_exception_effect_requirement(
            clause, output_name=output, selector_name=selector
        )
        == "exclude"
    )
