"""A manual or form unit's deferral is read at the module's own target.

Before this change the complete-source check accepted only the corpus-shaped
anchor (`<jurisdiction>:manuals/...`) for a manual unit. The generation prompt
names the module's own target (`<jurisdiction>:policies/...`), and the
deferred-output target check refuses the `manuals/` root. A deferral at the
`policies/` target got no credit and no finding, also with an empty reason.

Now the exact module target is an accepted anchor and the deferral is read
under the existing precision contract. No reason form is added. All source
texts here are synthetic.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc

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


def test_both_roots_give_the_same_verdict():
    """The module target is read exactly as the `manuals/` root is."""

    manuals_root = "us:manuals/ssa/poms/si/01320.430/block-19#screen_entry"
    for reason, source in (("x", SOURCE), (USC_REASON, USC_SOURCE)):
        at_target = _coverage(reason, source=source)
        at_manuals = _coverage(reason, output=manuals_root, source=source)
        assert at_target[0] == at_manuals[0]
        assert _checks(at_target[1]) == _checks(at_manuals[1])


def test_a_reason_that_meets_the_existing_contract_is_credited():
    """An accepted dependency form (here a U.S.C. citation) now gets credit.

    Before, it got credit only at the `manuals/` root, which the target
    check refuses, so no manual deferral could pass both gates.
    """

    covered, issues = _coverage(USC_REASON, source=USC_SOURCE)
    assert covered == {()}
    assert issues == []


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
    assert _checks(issues) == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]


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
