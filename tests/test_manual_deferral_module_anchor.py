"""A manual or form unit's deferral is read at the module's own target.

Before this change the complete-source check accepted only the corpus-shaped
anchor (`<jurisdiction>:manuals/...`) for a manual unit. The generation prompt
names the module's own target (`<jurisdiction>:policies/...`), and the
deferred-output target check refuses the `manuals/` root. A deferral at the
`policies/` target got no credit and no finding, also with an empty reason.

Now the exact module target is an accepted anchor and the deferral is read:
an imprecise reason gets `deferral/reason-imprecise`, a precise one gets
`deferral/manual-unit-uncredited`. No deferral is credited there. All source
texts here are synthetic.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.checks import get_check
from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    CHECK_DEFERRED_OUTPUT_TARGET_NOT_ABSOLUTE,
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    find_deferred_output_issues,
    numeric_value_is_grounded,
)

CITATION = "us/manual/ssa/poms/si/01320.430/block-19"
TARGET = "us:policies/ssa/poms/si/01320.430/block-19"
SOURCE = (
    "The agency records the case on the revised screen. "
    "See Modernized System Operations Manual (MSOM ICFT16 003.001) for "
    "instructions."
)
USC_SOURCE = "The amount is determined under 26 U.S.C. 152(c)."
USC_REASON = "Cannot be computed until 26 U.S.C. 152(c) is encoded."


def _coverage(
    reason, *, output=f"{TARGET}#screen_entry", source=SOURCE, citation=CITATION
):
    payload = {"module": {"deferred_outputs": [{"output": output, "reason": reason}]}}
    return sc._deferred_coverage(
        payload,
        corpus_citation_path=citation,
        source_text=source,
        branches=sc.recognize_source_structure(source),
    )


def _checks(issues):
    return [issue.check for issue in issues]


@pytest.mark.parametrize(
    ("citation", "target"),
    [
        (CITATION, TARGET),
        (
            "us-az/manual/des/faa5/na-medical-expenses-and-deduction/block-10",
            "us-az:policies/des/faa5/na-medical-expenses-and-deduction/block-10",
        ),
        (
            "us-ks/form/department-of-revenue/k-40es",
            "us-ks:policies/department-of-revenue/k-40es",
        ),
    ],
)
def test_manual_and_form_units_accept_exactly_the_module_target(citation, target):
    anchors = sc._deferral_anchor_bases(citation)
    assert anchors == (sc._rulespec_target_base(citation), target)
    # The prompt and the validator name the same root.
    assert evals._complete_source_deferral_anchor(citation) == target


@pytest.mark.parametrize(
    "citation",
    [
        "us/statute/26/2/a",
        "us-nc/statute/108a/25",
        "us/regulation/7/273/9",
        "us/guidance/irs/rev-proc-2025-32/page-14",
        "us/policy/cms/chip-spa/or/or-cspa-14/pdf-2/page-21",
        "uk/legislation/ukpga/2007/3/35",
        # No canonical module path: no second anchor.
        "us/manual/../ssa/block-1",
    ],
)
def test_other_units_get_no_module_target(citation):
    assert sc._manual_or_form_module_target(citation) is None


@pytest.mark.parametrize(
    "reason",
    [
        "",
        "x",
        'The heading "Benefit Issuance by Household Size" identifies ten '
        "columns, but the supplied text does not preserve the column positions.",
        "The source lists documents for review but supplies no rule.",
        "Cannot be computed until the referenced mileage standard is encoded.",
        # A manual cross-reference has no accepted dependency form.
        "Cannot be computed until Modernized System Operations Manual "
        "(MSOM ICFT16 003.001) is encoded.",
        "Cannot be computed until MSOM ICFT16 003.001 is encoded.",
    ],
)
def test_an_empty_or_imprecise_reason_is_refused_at_the_module_target(reason):
    """Fail closed: before, such a deferral had no finding at all."""

    covered, issues = _coverage(reason)
    assert covered == set()
    assert _checks(issues) == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    assert issues[0].subject.field == "module.deferred_outputs[0].reason"


def test_the_imprecise_finding_of_a_manual_unit_tells_the_model_to_encode():
    """The retry text must not show a reason shape that earns no credit."""

    (issue,) = _coverage("x")[1]
    assert issue.check == sc.CHECK_DEFERRAL_REASON_IMPRECISE.id
    assert issue.startswith(
        "[complete-source-unit:deferral] `module.deferred_outputs[0]` identifies "
        "source branch (source unit) (`<source-unit>`) but its deferral does not "
        "name an exact missing dependency, input, or runtime capability.\n"
    )
    assert sc._MANUAL_UNIT_DEFERRAL_ADVICE in issue
    assert "remove the deferral" in issue
    assert "Required shape" not in issue
    assert "Cannot be computed until" not in issue
    assert "U.S.C." not in issue
    # The precise case gives the same direction.
    (uncredited,) = _coverage(USC_REASON, source=USC_SOURCE)[1]
    assert sc._MANUAL_UNIT_DEFERRAL_ADVICE in uncredited

    # The `manuals/` root keeps the general retry text.
    (at_manuals,) = _coverage(
        "x", output="us:manuals/ssa/poms/si/01320.430/block-19#screen_entry"
    )[1]
    assert "Required shape" in at_manuals


def test_the_imprecise_finding_of_a_statute_unit_is_unchanged():
    citation = "us/statute/26/24/c"
    source = "(1) The term qualifying child has the meaning given in section 152(c)."
    (issue,) = _coverage(
        "x",
        output="us:statutes/26/24/c/1#ctc_qualifying_child",
        source=source,
        citation=citation,
    )[1]
    assert issue.check == sc.CHECK_DEFERRAL_REASON_IMPRECISE.id
    expected = (
        "[complete-source-unit:deferral] `module.deferred_outputs[0]` identifies "
        "source branch (1) (`1`) but its deferral does not name an exact missing "
        "dependency, input, or runtime capability.\n"
        + sc._imprecise_deferral_retry_shape(
            corpus_citation_path=citation, path=("1",), reason="x"
        )
    )
    assert issue == expected
    assert "Required shape" in issue
    assert sc._MANUAL_UNIT_DEFERRAL_ADVICE not in issue


def test_an_imprecise_reason_gets_the_same_finding_at_both_roots():
    manuals_root = "us:manuals/ssa/poms/si/01320.430/block-19#screen_entry"
    at_target = _coverage("x")
    at_manuals = _coverage("x", output=manuals_root)
    assert at_target[0] == at_manuals[0] == set()
    assert _checks(at_target[1]) == _checks(at_manuals[1])


def test_a_precise_reason_is_read_but_never_credited_at_the_module_target():
    """No coverage credit for a manual or form unit, also with a precise reason.

    The dependency readers accept a reason when the deferred text cites the
    dependency; they do not check that the text states nothing else. The
    `manuals/` root keeps its completeness credit, and the deferred-output
    target check refuses that root, so no manual deferral passes both gates.
    """

    covered, issues = _coverage(USC_REASON, source=USC_SOURCE)
    assert covered == set()
    (issue,) = issues
    assert issue.check == sc.CHECK_DEFERRAL_MANUAL_UNIT_UNCREDITED.id
    assert issue.subject.field == "module.deferred_outputs[0]"

    manuals_root = "us:manuals/ssa/poms/si/01320.430/block-19#screen_entry"
    assert _coverage(USC_REASON, output=manuals_root, source=USC_SOURCE) == ({()}, [])
    candidate = yaml.safe_dump(
        {"module": {"deferred_outputs": [{"output": manuals_root, "reason": "x"}]}}
    )
    (target_issue,) = find_deferred_output_issues(candidate)
    assert target_issue.check == CHECK_DEFERRED_OUTPUT_TARGET_NOT_ABSOLUTE.id


def _dependency_reason(reference):
    return f"Cannot be computed until {reference} is encoded."


_RATE = {
    "name": "benefit_rate",
    "kind": "parameter",
    "dtype": "Rate",
    "versions": [{"effective_from": "2024-01-01", "formula": "0.3"}],
}


@pytest.mark.parametrize(
    ("reference", "source", "rules"),
    [
        # The cited sentence itself states a computation.
        (
            "7 U.S.C. 2014(d)",
            "Countable income is gross income minus all excluded income under "
            "7 U.S.C. 2014(d).",
            [],
        ),
        # The cited sentence itself states a condition.
        (
            "7 U.S.C. 2015(f)",
            "A household member who is not a citizen is not eligible under "
            "7 U.S.C. 2015(f).",
            [],
        ),
        # The scalar is named and the formula is deferred.
        (
            "7 U.S.C. 2017(a)",
            "The benefit equals 30 percent of countable income under 7 U.S.C. 2017(a).",
            [_RATE],
        ),
        ("26 U.S.C. 152(c)", USC_SOURCE, []),
    ],
    ids=["computation", "condition", "named-scalar", "bare-referral"],
)
@pytest.mark.parametrize("branch", [False, True], ids=["unit", "branch"])
def test_a_usc_dependency_cannot_defer_operative_manual_text(
    reference, source, rules, branch
):
    """Whole-unit and branch deferrals with `rules: []`, through the full check."""

    output = f"{TARGET}/a#x" if branch else f"{TARGET}#x"
    text = f"(a) {source}" if branch else source
    candidate = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "s",
                "source_verification": {"corpus_citation_path": CITATION},
                "deferred_outputs": [
                    {"output": output, "reason": _dependency_reason(reference)}
                ],
            },
            "rules": rules,
        }
    )
    assert find_deferred_output_issues(candidate) == []
    profile = _numeric_profile_for_citation_path(CITATION)
    bindings = sc.collect_artifact_numeric_bindings(
        candidate, extract_named_scalars=extract_named_scalar_occurrences
    )
    issues = sc.analyze_complete_source_unit(
        candidate,
        text,
        corpus_citation_path=CITATION,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    ).issues

    assert sc.CHECK_DEFERRAL_MANUAL_UNIT_UNCREDITED.id in _checks(issues)


def test_the_uncredited_check_is_declared():
    check = get_check(sc.CHECK_DEFERRAL_MANUAL_UNIT_UNCREDITED.id)
    assert check is sc.CHECK_DEFERRAL_MANUAL_UNIT_UNCREDITED


@pytest.mark.parametrize(
    "output",
    [
        # Not the unit's own module path: a sibling, the parent, another tree.
        "us:policies/ssa/poms/si/01320.430/block-190#screen_entry",
        "us:policies/ssa/poms/si/01320.430#screen_entry",
        "us:policies/ssa/poms/si/01320.431/block-19#screen_entry",
        "us-az:policies/ssa/poms/si/01320.430/block-19#screen_entry",
        "us:statutes/26/24#screen_entry",
        # A module file name that differs from the citation leaf.
        "us:policies/ssa/poms/si/01320.430/deeming-screen#screen_entry",
        # A malformed target is the deferred-output target check's finding.
        "block-19#screen_entry",
    ],
)
def test_only_the_exact_module_target_is_an_anchor(output):
    """No wider `policies/` path is an anchor; such an output stays unread.

    Completeness does not know the module's file target, and a module can
    have a file name that differs from the citation leaf (replay fixture
    37150620832, a manual unit). So an output outside the anchors gets no
    credit and, as before, no finding, also with a reason that would be
    precise.
    """

    assert _coverage(USC_REASON, output=output, source=USC_SOURCE) == (set(), [])


def test_a_dot_dot_segment_under_the_target_is_never_credited():
    # It is read as a branch path that the source does not have.
    covered, issues = _coverage(
        USC_REASON,
        output=f"{TARGET}/../block-19#screen_entry",
        source=USC_SOURCE,
    )
    assert covered == set()
    assert len(issues) == 1


def test_other_document_classes_are_unchanged():
    # A guidance module can have a file name that differs from the citation
    # leaf (`rev-proc-2025-32/child-tax-credit` for `.../page-14`).
    citation = "us/guidance/irs/rev-proc-2025-32/page-14"
    covered, issues = _coverage(
        "x",
        output="us:policies/irs/rev-proc-2025-32/child-tax-credit#amount",
        citation=citation,
    )
    assert (covered, issues) == (set(), [])
