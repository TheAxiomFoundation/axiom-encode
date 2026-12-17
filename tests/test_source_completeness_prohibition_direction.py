"""A bare cross-reference can relax a pair's direction, never reverse it (#2138)."""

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
def test_construction_passes_in_both_directions(lead):
    clause = _sentence(lead, CONSTRUCTION_BODY)
    assert _pair_directions(
        clause, selector=CONSTRUCTION["inputs"][0]["name"], **CONSTRUCTION_ARGS
    ) == (True, True)
    assert sc._source_exception_effect_requirement(clause) == "change"


@LEADS
def test_a_complementary_selector_also_passes_in_both_directions(lead):
    clause = _sentence(lead, CONSTRUCTION_BODY)
    assert _pair_directions(
        clause,
        selector="construction_would_avoid_net_increase_in_units",
        **CONSTRUCTION_ARGS,
    ) == (True, True)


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
    "body, output, selector",
    [
        (CONSTRUCTION_BODY, "construction_prohibited", "net_unit_increase"),
        (REVIEW, "review_permitted", "claim_or_liability"),
    ],
    ids=["construction", "review"],
)
def test_reencoding_with_different_names_preserves_both_pairs(body, output, selector):
    assert _pair_directions(LEAD + body, output, selector) == (True, True)


def test_reference_does_not_override_ineligibility():
    clause = (
        LEAD + "if the household has income above the limit, "
        "the household is not eligible for a library card."
    )
    assert _pair_directions(clause, "household_eligible", "income_above_limit") == (
        False,
        True,
    )
    assert sc._source_exception_effect_requirement(clause) == "exclude"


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
def test_nonapplicability_keeps_the_original_direction(lead, verb, condition_first):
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
    excluded = bool(lead) or verb == "does not apply"
    assert _pair_directions(clause, **args) == (not excluded, True)
    assert sc._source_exception_effect_requirement(clause) == (
        "exclude" if excluded else "change"
    )


@pytest.mark.parametrize("verb", ["do not apply", "does not apply"])
def test_nonapplicability_cues_outside_the_lift_keep_main_behavior(verb):
    clause = f"Subparagraphs (A) and (B) {verb} to a library that rents a hall, if—"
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


# Generate the lead separately so the test knows whether it is bare without
# consulting the pattern used by the classifier.
BARE_LEADS = [
    LEAD,
    "Except as provided in paragraph (2), ",
    "Except as otherwise provided by sections 9 and 10 of this title, ",
    "Except as provided under clauses (i), (ii), or (iii), ",
]
OTHER_LEADS = [
    "",
    "Except as provided in paragraph (2) for members, ",
    "Except as provided in paragraphs (1), (2), and (3) for members, ",
    "Except as provided in paragraph (2) if it rains, ",
    "Except as required in paragraph (2), ",
    "In the library, except as provided in paragraph (2), ",
]
EXCEPTIONS = [
    "except on holidays",
    "unless the hall closes",
    "other than on weekends",
    "notwithstanding the town charter",
    "subject to the library rules",
    "the fee does not apply",
    "the fees do not apply",
    "the fee shall not apply",
]


@settings(max_examples=300, deadline=None)
@given(
    lead=st.sampled_from(BARE_LEADS + OTHER_LEADS),
    cue=st.sampled_from(["if", "when", "unless", ""]),
    effect=st.sampled_from(EFFECTS + ["the fee is zero", "no hall use is prohibited"]),
    condition_first=st.booleans(),
    exception=st.one_of(st.just(""), st.sampled_from(EXCEPTIONS)),
    output=st.sampled_from(
        [
            "hall_use_prohibited",
            "library_eligible",
            "library_ineligible",
            "rules_do_not_apply",
        ]
    ),
    selector=st.sampled_from(["town_approves_plans", "town_denies_plans"]),
)
def test_property_only_a_bare_reference_can_relax_a_pair_in_either_direction(
    lead, cue, effect, condition_first, exception, output, selector
):
    body = effect
    if cue:
        condition = f"{cue} the town approves the plans"
        body = f"{condition}, {effect}" if condition_first else f"{effect} {condition}"
    if exception:
        body += ", " + exception
    clause = lead + body + "."
    # Compare with main’s unmodified clause classifier and witness check.
    original = sc._clause_effect_requirement(clause)
    relaxed = (
        original == "exclude"
        and lead in BARE_LEADS
        and cue in {"if", "when"}
        and not exception
        and effect != "the rules do not apply"
        and sc._clause_effect_requirement(body + ".") in {"change", "enable"}
    )
    actual = sc._source_exception_effect_requirement(clause)
    assert actual == ("change" if relaxed else original)
    for blocks in (False, True):
        witness = sc._ExceptionWitness(
            rule_name=output,
            selector_name=selector,
            active_value=True,
            blocks=blocks,
            boolean_effect=True,
            zeroes=False,
            numeric_transition=None,
        )
        accepted = sc._exception_witness_satisfies_requirement(witness, original)
        assert sc._exception_witness_satisfies_requirement(witness, actual) == (
            accepted or relaxed
        )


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
    original = sc._clause_effect_requirement(reserved + ".")
    rest = sc._clause_effect_requirement(bare + ".")
    relaxed = (
        not reservation_last
        and reservation.startswith(
            ("except as provided in ", "except as otherwise provided in ")
        )
        and effect != "the rules do not apply"
        and original == "exclude"
        and rest in {"change", "enable"}
    )
    assert sc._source_exception_effect_requirement(bare + ".") == rest
    assert sc._source_exception_effect_requirement(reserved + ".") == (
        "change" if relaxed else original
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
    ) == (True, True)
    assert sc._source_exception_effect_requirement(clause) == "change"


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
    assert sc._source_exception_effect_requirement(LEAD + body) == "change"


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
def test_property_a_lifted_prohibition_allows_either_direction(lead, lift, cue):
    clause = f"{lead}hall use {lift} prohibited {cue} the town approves."
    assert sc._source_exception_effect_requirement(clause) == "change"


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
        "paragraph (2)",
        "paragraphs (1) and (2)",
        "paragraphs (1) through (3)",
        "paragraphs (1), (2), and (3)",
        "paragraphs (1), (2), (3)",
        "paragraphs (1), (2) or (3)",
        "subsections (b) and (c)",
        "paragraphs (1) or (2)",
        "subclause (i)(2) of this clause",
        "section 9(a) of this chapter",
        "parts 1 through 3",
        "chapter 2 and title 4",
    ],
)
def test_a_citation_list_leaves_the_whole_condition(reference):
    clause = (
        f"Except as provided in {reference}, if the town approves the plans, "
        "the library may not use the hall."
    )
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        True,
        True,
    )
    assert sc._source_exception_effect_requirement(clause) == "change"


@pytest.mark.parametrize(
    "reference",
    [
        "paragraph (2) for members",
        "paragraphs (1), (2), and (3) for members",
        "paragraphs (1), (2) or (3) if it rains",
        "paragraph (2) of this section for members",
        "the library charter",
    ],
)
def test_a_qualified_reference_keeps_its_exception(reference):
    clause = (
        f"Except as provided in {reference}, if the town approves the plans, "
        "the library may not use the hall."
    )
    assert sc._source_exception_effect_requirement(clause) == "exclude"
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves_plans") == (
        False,
        True,
    )


@pytest.mark.parametrize("exception", EXCEPTIONS)
def test_a_second_exception_prevents_relaxation(exception):
    clause = LEAD + f"if the board approves, the library may use the hall, {exception}."
    assert sc._source_exception_effect_requirement(clause) == "exclude"


@pytest.mark.parametrize(
    "remainder",
    [
        "the library keeps the hall open even if it rains.",
        "the library closes in June or, if earlier, in May.",
    ],
)
def test_an_incidental_if_cannot_relax_a_reference(remainder):
    assert sc._source_exception_effect_requirement(LEAD + remainder) == "exclude"


def test_unless_after_a_reference_keeps_its_direction():
    clause = LEAD + "the library may not use the hall unless the town approves."
    assert sc._source_exception_effect_requirement(clause) == "exclude"
    assert _pair_directions(clause, "hall_use_prohibited", "town_approves") == (
        False,
        True,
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
def test_property_introductory_text_after_a_reference_list(intro, cue, lead):
    prefix = f"{lead}{intro}{cue} the town approves, the library "
    # A label after a comma can continue the list. A condition qualifying
    # that last label must keep the exception.
    expected = "exclude" if lead and intro.startswith("(") else "change"
    assert (
        sc._source_exception_effect_requirement(prefix + "may not use the hall.")
        == expected
    )
    mixed = prefix + "may use the hall but may not use the stage."
    assert sc._source_exception_effect_requirement(mixed) == expected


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
    "clause, expected",
    [
        (
            "The library opens when staffed, except as required in paragraphs (1), (2) and (3) during a closure.",
            "exclude",
        ),
        (LEAD + "the library may use the stage if the town approves.", "change"),
        ("If the town approves, the library may not use the hall.", "change"),
        (
            "The library may not use the hall if the town approves, and the stage opens daily.",
            "change",
        ),
    ],
)
def test_unrelated_effects_do_not_set_a_direction(clause, expected):
    assert sc._source_exception_effect_requirement(clause) == expected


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
    assert sc._source_exception_effect_requirement(clause) == "change"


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
            "The rules do not apply if the town approves the plans.",
            "rules_do_not_apply",
            "town_approves_plans",
            {"description": "The rules do not apply."},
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
        "negative-description",
        "avoids",
    ],
)
def test_review_pairs_preserve_every_direction_accepted_on_main(
    clause, output, selector, extra, main_directions
):
    actual = _pair_directions(clause, output, selector, **extra)
    expected = (
        (True, True)
        if clause.startswith((_APPROVAL, _PERMISSION, LEAD))
        else main_directions
    )
    assert actual == expected
    assert all(not old or new for old, new in zip(main_directions, actual, strict=True))
