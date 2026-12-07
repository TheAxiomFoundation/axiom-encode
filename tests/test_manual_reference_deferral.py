"""A manual or form unit's deferral is read at the module's own target.

Before this change the complete-source check accepted only the corpus-shaped
anchor (`<jurisdiction>:manuals/...`) for a manual unit. The generation prompt
names the module's own target (`<jurisdiction>:policies/...`), and the
deferred-output target check refuses the `manuals/` root. A deferral at the
`policies/` target got no credit and no finding, also with an empty reason.

Now the exact module target is an accepted anchor, the deferral is read, and
one closed reason form binds it: `Cannot be computed until <numbered manual
reference> is encoded.`, when the deferred text prints that reference and
states no computation outside the sentences that hold it. All source texts
here are synthetic.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc

CITATION = "us/manual/ssa/poms/si/01320.430/block-19"
TARGET = "us:policies/ssa/poms/si/01320.430/block-19"
SOURCE = (
    "The agency records the case on the revised screen. "
    "See Modernized System Operations Manual (MSOM ICFT16 003.001) for "
    "instructions."
)
REASON = (
    "Cannot be computed until Modernized System Operations Manual "
    "(MSOM ICFT16 003.001) is encoded."
)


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
        "us/guidance/irs/rev-proc-2025-32/page-14",
        "us/policy/cms/chip-spa/or/or-cspa-14/pdf-2/page-21",
        "uk/legislation/ukpga/2007/3/35",
    ],
)
def test_other_document_classes_get_no_second_anchor(citation):
    assert sc._manual_or_form_module_target(citation) is None
    assert sc._deferral_anchor_bases(citation)[0] == sc._rulespec_target_base(citation)


def test_precise_reference_reason_is_credited_at_the_module_target():
    covered, issues = _coverage(REASON)
    assert covered == {()}
    assert issues == []


@pytest.mark.parametrize(
    ("reference", "sentence"),
    [
        ("MSOM ICFT16 003.001", "See MSOM ICFT16 003.001 for instructions."),
        ("OAR 461-140-0296", "The period is set under OAR 461-140-0296."),
        ("PM 22-03-02", "Follow PM 22-03-02."),
        ("SI 02006.001", "See SI 02006.001 ."),
        ("GN 00504.105", "Use direct payment when possible, GN 00504.105 ."),
        ("SI 02301.205B", "Reinstate according to the procedures in SI 02301.205B."),
    ],
)
def test_each_accepted_reference_form_binds(reference, sentence):
    covered, issues = _coverage(
        f"Cannot be computed until {reference} is encoded.",
        source=f"The worker opens the case. {sentence}",
    )
    assert covered == {()}, issues
    assert issues == []


def test_two_references_bind_only_when_the_text_prints_both():
    reason = "Cannot be computed until SI 02001.020 and SI 01415.001 are encoded."
    both = "See SI 02001.020 . See SI 01415.001 ."
    assert _coverage(reason, source=both)[0] == {()}
    assert _coverage(reason, source="See SI 02001.020 .")[0] == set()


@pytest.mark.parametrize(
    "reason",
    [
        # Fail closed: no reason, no dependency.
        "",
        "x",
        # What the text does not state is no dependency.
        'The heading "Benefit Issuance by Household Size" identifies ten '
        "columns, but the supplied text does not preserve the column positions.",
        "The source lists documents for review but supplies no rule.",
        # A title without a number is not a reference.
        "Cannot be computed until the referenced mileage standard is encoded.",
        "Cannot be computed until Change Processing, Action on Unscheduled "
        "Changes is encoded.",
        # A reference the text does not print.
        "Cannot be computed until MSOM ICFT16 003.002 is encoded.",
        "Cannot be computed until SI 02006.001 is encoded.",
        # A prefix of the printed reference.
        "Cannot be computed until MSOM ICFT16 003 is encoded.",
        # One printed and one absent reference.
        "Cannot be computed until MSOM ICFT16 003.001 and SI 02006.001 are encoded.",
        # Free text around the closed shape.
        f"{REASON} The cited manual's steps are not supplied.",
        f"The screen entry is unknown. {REASON}",
        "Cannot be computed until MSOM ICFT16 003.001 is encoded. Skip the rest.",
        "Cannot be computed until the case is reviewed; MSOM ICFT16 003.001 is encoded.",
        # Other wording.
        "MSOM ICFT16 003.001 is not yet encoded.",
        "Requires MSOM ICFT16 003.001.",
    ],
)
def test_every_other_reason_stays_refused(reason):
    covered, issues = _coverage(reason)
    assert covered == set()
    assert _checks(issues) == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]


def test_a_year_span_is_not_a_reference():
    covered, issues = _coverage(
        "Cannot be computed until FFY 2025-2027 is encoded.",
        source="The plan covers FFY 2025-2027 .",
    )
    assert covered == set()
    assert _checks(issues) == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]


def test_the_units_own_section_is_not_a_dependency():
    covered, _issues = _coverage(
        "Cannot be computed until SI 01320.430 is encoded.",
        source="See SI 01320.430 for the rule.",
    )
    assert covered == set()


def test_a_reference_does_not_defer_another_computation_of_the_unit():
    # The second sentence states a computation and holds no reference.
    source = (
        "The period is set under OAR 461-140-0296. "
        "The remainder is the resource limit minus the countable resources."
    )
    assert sc.source_states_explicit_computation(source, corpus_citation_path=CITATION)
    covered, issues = _coverage(
        "Cannot be computed until OAR 461-140-0296 is encoded.", source=source
    )
    assert covered == set()
    assert _checks(issues) == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]


def test_the_reference_form_is_off_outside_manual_and_form_units():
    citation = "us/guidance/irs/rev-proc-2025-32/page-14"
    covered, issues = _coverage(
        "Cannot be computed until OAR 461-140-0296 is encoded.",
        output="us:policies/irs/rev-proc-2025-32/page-14#amount",
        source="The period is set under OAR 461-140-0296.",
        citation=citation,
    )
    assert covered == set()
    assert _checks(issues) == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]


@pytest.mark.parametrize(
    "output",
    [
        # Not the unit's own module path: a sibling, the parent, another tree.
        "us:policies/ssa/poms/si/01320.430/block-190#screen_entry",
        "us:policies/ssa/poms/si/01320.430#screen_entry",
        "us:policies/ssa/poms/si/01320.431/block-19#screen_entry",
        "us:statutes/26/24#screen_entry",
        # A module file name that differs from the citation leaf.
        "us:policies/ssa/poms/si/01320.430/deeming-screen#screen_entry",
    ],
)
def test_only_the_exact_module_target_is_credited(output):
    """No wider `policies/` path is an anchor; such an output stays unread.

    Completeness does not know the module's file target, and a module can
    have a file name that differs from the citation leaf (replay fixture
    37150620832, a manual unit). So an output outside the anchors gets no
    credit and, as before, no finding.
    """

    assert _coverage(REASON, output=output) == (set(), [])


def test_the_manuals_root_is_still_read():
    # The target check refuses this root; completeness reads it as before.
    covered, issues = _coverage(
        REASON, output="us:manuals/ssa/poms/si/01320.430/block-19#screen_entry"
    )
    assert covered == {()}
    assert issues == []


def test_a_malformed_target_is_left_to_the_target_check():
    assert _coverage(REASON, output="block-19#screen_entry") == (set(), [])


def test_no_outside_unit_finding_for_other_document_classes():
    # A guidance module can have a file name that differs from the citation
    # leaf (`rev-proc-2025-32/child-tax-credit` for `.../page-14`).
    citation = "us/guidance/irs/rev-proc-2025-32/page-14"
    covered, issues = _coverage(
        "x",
        output="us:policies/irs/rev-proc-2025-32/child-tax-credit#amount",
        citation=citation,
    )
    assert (covered, issues) == (set(), [])


def test_recorded_poms_candidate_is_credited_for_its_printed_reference():
    """POMS SI 04020.040 block 4, a local unsigned attempt of the encoder.

    The block gives three administrative instructions and one NOTE that points
    to another POMS section. The candidate defers four outputs at the module
    target. One reason names the printed reference in the closed form; three
    quote an instruction and name no reference.
    """

    directory = (
        Path(__file__).parent
        / "fixtures/manual_reference_deferral/poms-04020-040-block-4"
    )
    payload = yaml.safe_load((directory / "candidate.yaml").read_text())
    source = (directory / "source.txt").read_text()
    citation = payload["module"]["source_verification"]["corpus_citation_path"]

    covered, issues = sc._deferred_coverage(
        payload,
        corpus_citation_path=citation,
        source_text=source,
        branches=sc.recognize_source_structure(source),
    )

    assert covered == {()}
    assert _checks(issues) == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id] * 3
    assert [issue.subject.field for issue in issues] == [
        f"module.deferred_outputs[{index}].reason" for index in range(3)
    ]
