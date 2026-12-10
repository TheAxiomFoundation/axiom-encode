"""Each proven child of an NZ list cue needs its own relevant case pair."""

from dataclasses import replace

import pytest
import yaml

from axiom_encode.checks import issue_fingerprint
from axiom_encode.harness import source_completeness as sc
from tests.test_source_completeness import EN_NUMERIC_OCCURRENCE_EXTRACTOR, _analyze

NZ = "nz/statute/act/synthetic/section/1"
UK = "uk/statute/act/synthetic/section/1"
CHAPEAU = "The applicant is eligible if—"
LICENCE = "the applicant holds a current licence"
SAVINGS = "the applicant has sufficient savings"
SOURCE = f"{CHAPEAU}\na\n{LICENCE}; and\nb\n{SAVINGS}."
SELECTORS = ("current_licence", "sufficient_savings")
OUTPUT = "applicant_is_eligible"


def _pair_findings(
    source=SOURCE,
    *,
    citation=NZ,
    selectors=SELECTORS,
    toggles=None,
    outputs=(OUTPUT,),
    inverted=False,
    proof_excerpts=None,
):
    # Each blocking case differs from the positive case in one input only.
    formula = " and ".join(selectors)
    if inverted:
        formula = f"not ({formula})"
    payload = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": citation}},
        "inputs": [
            {"name": name, "entity": "Person", "dtype": "Boolean", "period": "Day"}
            for name in selectors
        ],
        "rules": [
            {
                "name": output,
                "kind": "derived",
                "entity": "Person",
                "dtype": "Judgment",
                "period": "Day",
                "source": citation,
                "versions": [{"formula": formula}],
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": "versions[0].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": citation,
                                    "excerpt": line,
                                },
                            }
                            for line in source.splitlines()
                            if len(line.split()) >= 4
                            and (proof_excerpts is None or line in proof_excerpts)
                        ]
                    }
                },
            }
            for output in outputs
        ],
    }
    cases = [
        {
            "name": f"without_{missing}" if missing else "eligible",
            "period": "2026-01-01",
            "input": {name: name != missing for name in selectors},
            "output": {
                output: "holds" if (missing is None) != inverted else "not_holds"
                for output in outputs
            },
        }
        for missing in (None, *(selectors if toggles is None else toggles))
    ]
    result = _analyze(
        yaml.safe_dump(payload),
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    return tuple(
        issue
        for issue in result.issues
        if issue.check == "complete-source-unit:tests/exception-pair-missing"
    )


def _assert_same_pair_findings_as_uk(source, **options):
    (nz_issue,) = _pair_findings(source, **options)
    (uk_issue,) = _pair_findings(source, citation=UK, **options)
    expected_subject = replace(
        uk_issue.subject,
        citation=NZ,
        clause=uk_issue.subject.clause.replace(UK, NZ),
    )
    assert str(nz_issue) == str(uk_issue).replace(UK, NZ)
    assert nz_issue.subject == expected_subject
    assert nz_issue.expected == uk_issue.expected
    assert nz_issue.found == uk_issue.found
    assert nz_issue.evidence == uk_issue.evidence
    assert nz_issue.fingerprint == issue_fingerprint(
        uk_issue.check, expected_subject, uk_issue.expected
    )
    return nz_issue


@pytest.mark.parametrize("delimiter", ["—", ":"])
def test_each_proven_child_with_its_own_pair_covers_the_nz_chapeau(delimiter):
    source = SOURCE.replace("—", delimiter)
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [(label.path, label.proven) for label in outline] == [
        (("a",), True),
        (("b",), True),
    ]
    assert _pair_findings(source) == ()


def test_chapeau_output_can_be_witnessed_through_children():
    assert _pair_findings(proof_excerpts=(CHAPEAU,)) == ()


def test_third_direct_child_also_needs_its_own_pair():
    source = (
        SOURCE.removesuffix(".") + "; and\nc\nthe applicant has a verified address."
    )
    selectors = (*SELECTORS, "verified_address")
    assert _pair_findings(source, selectors=selectors) == ()
    _assert_same_pair_findings_as_uk(source, selectors=selectors, toggles=SELECTORS)


def test_output_explicitly_bound_only_to_a_sibling_cannot_cover_other_child():
    _assert_same_pair_findings_as_uk(SOURCE, proof_excerpts=(f"{SAVINGS}.",))


def test_other_jurisdictions_keep_the_bare_chapeau_finding():
    (issue,) = _pair_findings(citation=UK)
    assert issue.subject.span == f"0:{len(CHAPEAU)}"
    assert issue.evidence == CHAPEAU
    assert issue.found == "1 condition(s) unpaired"


@pytest.mark.parametrize("selector", SELECTORS)
def test_missing_either_child_pair_keeps_the_exact_finding(selector):
    issue = _assert_same_pair_findings_as_uk(SOURCE, toggles=(selector,))
    assert issue.evidence == CHAPEAU
    assert "2 directional formula-toggle witnesses from 1 distinct case pairs" in issue


def test_child_pairs_with_the_wrong_effect_keep_the_exact_finding():
    issue = _assert_same_pair_findings_as_uk(SOURCE, inverted=True)
    assert issue.evidence == CHAPEAU


def test_pair_must_also_satisfy_the_childs_own_effect():
    child = f"The applicant is ineligible if {LICENCE}"
    source = SOURCE.replace(LICENCE, child)
    assert sc._source_exception_effect_requirement(child) == "exclude"
    issue = _assert_same_pair_findings_as_uk(source)
    assert CHAPEAU in issue


def test_pair_for_a_later_condition_cannot_substitute_for_child_evidence():
    source = SOURCE.replace(
        SAVINGS + ".",
        "the fee was paid. The applicant is eligible if they have a verified address.",
    )
    assert sc.bare_outline(source, corpus_citation_path=NZ)
    issue = _assert_same_pair_findings_as_uk(
        source,
        selectors=("current_licence", "verified_address"),
        proof_excerpts=(CHAPEAU,),
    )
    assert CHAPEAU in issue


def test_pair_relevant_only_to_chapeau_subject_does_not_cover_a_child():
    source = SOURCE.replace(CHAPEAU, "Payment for a registered charity is payable if—")
    _assert_same_pair_findings_as_uk(
        source, selectors=("registered_charity", "sufficient_savings")
    )


def test_substantive_condition_after_dash_keeps_the_exact_finding():
    lead = CHAPEAU + " the passport is valid:"
    source = SOURCE.replace(CHAPEAU, lead)
    assert sc.bare_outline(source, corpus_citation_path=NZ)
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == lead


def test_one_direct_child_keeps_the_exact_finding_in_a_proven_outline():
    source = (
        "The following decision rules govern the payment:\na\n"
        f"{CHAPEAU}\ni\n{LICENCE};\n"
        "b\nThe registrar must record the decision."
    )
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [(label.path, label.proven) for label in outline] == [
        (("a",), True),
        (("a", "i"), True),
        (("b",), True),
    ]
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.subject.branch == "a"
    assert issue.evidence == CHAPEAU


def test_rejected_outline_keeps_the_exact_finding():
    source = SOURCE.replace("\nb\n", "\nd\n")
    assert sc.bare_outline(source, corpus_citation_path=NZ) is None
    _assert_same_pair_findings_as_uk(source, toggles=())


def test_unproven_children_in_a_recognized_outline_keep_the_exact_finding():
    source = (
        "1\nThe registrar must proceed under subsection (2).\n"
        "2\nSections 7 and 8 apply to the decision.\n3\n" + SOURCE
    )
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [(label.path, label.proven) for label in outline] == [
        (("1",), True),
        (("2",), True),
        (("3",), False),
        (("3", "a"), False),
        (("3", "b"), False),
    ]
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.subject.branch == "3"
    assert issue.evidence == CHAPEAU


def test_same_case_pair_cannot_cover_both_children_even_with_multiple_outputs():
    source = SOURCE.replace(SAVINGS, "the current licence has been registered")
    issue = _assert_same_pair_findings_as_uk(
        source, selectors=("current_licence",), outputs=(OUTPUT, "payment_is_approved")
    )
    assert "4 directional formula-toggle witnesses from 1 distinct case pairs" in issue


def test_pair_already_spent_on_another_condition_cannot_cover_a_child():
    source = f"The applicant is eligible if {LICENCE}.\n{SOURCE}"
    issue = _assert_same_pair_findings_as_uk(source)
    # The existing condition consumes the licence pair. Only the chapeau is
    # unpaired, even though the licence pair is relevant to child (a) as well.
    assert issue.found == "1 condition(s) unpaired"
    assert issue.evidence == CHAPEAU


@pytest.mark.parametrize("pair_relevant_to_head", [True, False])
def test_nested_child_uses_its_own_line(pair_relevant_to_head):
    head = LICENCE if pair_relevant_to_head else "the applicant is registered"
    source = SOURCE.replace(
        f"{LICENCE}; and",
        f"{head}, as confirmed by—\ni\n{LICENCE};\nii\nthe registrar has signed it.",
    )
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [label.path for label in outline] == [
        ("a",),
        ("a", "i"),
        ("a", "ii"),
        ("b",),
    ]
    if pair_relevant_to_head:
        assert _pair_findings(source) == ()
    else:
        issue = _assert_same_pair_findings_as_uk(source)
        assert issue.evidence == CHAPEAU


def test_cue_only_nested_child_retains_the_outer_chapeau_demand():
    source = SOURCE.replace(
        f"{LICENCE}; and",
        "The registrar approves the application if—\n"
        f"i\n{LICENCE}; and\nii\nthe signature has been confirmed.",
    )
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [label.path for label in outline] == [
        ("a",),
        ("a", "i"),
        ("a", "ii"),
        ("b",),
    ]
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.found == "2 condition(s) unpaired"
    assert issue.evidence == CHAPEAU


def test_chapeau_and_children_do_not_add_or_remove_control_branches():
    branches = sc.recognize_source_structure(SOURCE, corpus_citation_path=NZ)
    controls = sc._source_control_branches(
        SOURCE,
        branches=branches,
        active_branches=branches,
        deferred_paths=set(),
        formula_branches=(),
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
        corpus_citation_path=NZ,
    )
    assert controls == (
        sc.SourceStructureBranch(
            (), "exception-clause", "source unit", CHAPEAU, 0, len(CHAPEAU)
        ),
    )
