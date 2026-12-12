"""Each proven child of an NZ list cue needs its own relevant case pair."""

from dataclasses import replace

import pytest
import yaml

from axiom_encode.checks import issue_fingerprint
from axiom_encode.harness import source_completeness as sc
from tests.test_source_completeness import EN_NUMERIC_OCCURRENCE_EXTRACTOR, _analyze

NZ = "nz/statute/act/public/2025/0101/section/17"
UK = "uk/statute/act/public/2025/0101/section/17"
CHAPEAU = "The applicant is eligible if\N{EM DASH}"
LICENCE = "the applicant holds a current licence"
SAVINGS = "the applicant has sufficient savings"
SOURCE = f"{CHAPEAU}\na\n{LICENCE}; and\nb\n{SAVINGS}."
SELECTORS = ("current_licence", "sufficient_savings")
OUTPUT = "applicant_is_eligible"
SUBLIST = (
    "The following decision rules govern the payment:\na\n"
    "The registrar must record the decision.\nb\n"
    + SOURCE.replace("\na\n", "\ni\n").replace("\nb\n", "\nii\n")
)


def _pair_findings(
    source=SOURCE,
    *,
    citation=NZ,
    selectors=SELECTORS,
    toggles=None,
    outputs=(OUTPUT,),
    inverted=False,
    proof_excerpts=None,
    row_toggles=(),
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
    for case in cases:
        if case["name"] in {f"without_{name}" for name in row_toggles}:
            case["tables"] = {"Person": [case["input"]]}
            case["input"] = {}
            case["output"] = {key: [value] for key, value in case["output"].items()}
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
    (issue,) = _pair_findings(source, citation=UK)
    assert issue.evidence == CHAPEAU.replace("—", delimiter)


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
    source = SUBLIST.replace(f"{LICENCE}; and\nii\n{SAVINGS}.", f"{LICENCE}.")
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [(label.path, label.proven) for label in outline] == [
        (("a",), True),
        (("b",), True),
        (("b", "i"), True),
    ]
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.subject.branch == "b"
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
def test_nested_child_keeps_demand_even_if_its_own_line_is_paired(
    pair_relevant_to_head,
):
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


def test_nested_clause_text_cannot_supply_the_last_childs_pair():
    source = SOURCE.replace(
        f"{SAVINGS}.",
        "the applicant meets both criteria shown by\N{EM DASH}\ni\n"
        f"{SAVINGS}\nii\nthe applicant has supplied bank records.",
    )
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [label.path for label in outline] == [
        ("a",),
        ("b",),
        ("b", "i"),
        ("b", "ii"),
    ]
    issue = _assert_same_pair_findings_as_uk(source)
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


@pytest.mark.parametrize(
    ("source", "selectors"),
    [
        pytest.param(
            SOURCE + "\nThe registrar records the verified address.",
            ("current_licence", "verified_address"),
            id="flush-sentence-after-list",
        ),
        pytest.param(
            SOURCE.replace(
                LICENCE, LICENCE + ". The registrar keeps the verified address"
            ),
            ("verified_address", "sufficient_savings"),
            id="second-sentence-inside-child",
        ),
    ],
)
def test_a_pair_from_another_sentence_cannot_witness_a_child(source, selectors):
    assert sc.bare_outline(source, corpus_citation_path=NZ)
    issue = _assert_same_pair_findings_as_uk(source, selectors=selectors)
    assert issue.evidence == CHAPEAU


def test_comma_continuation_can_supply_the_childs_pair():
    source = SOURCE.removesuffix(".") + (
        ",\nand the registrar has recorded the verified address."
    )
    selectors = ("current_licence", "verified_address")
    assert _pair_findings(source, selectors=selectors) == ()
    (uk_issue,) = _pair_findings(source, citation=UK, selectors=selectors)
    assert uk_issue.evidence == CHAPEAU


@pytest.mark.parametrize("tail", [";", "; and", "; or"])
def test_nonfinal_child_accepts_only_list_separators(tail):
    source = SOURCE.replace(f"{LICENCE}; and", f"{LICENCE}{tail}")
    assert _pair_findings(source) == ()
    (uk_issue,) = _pair_findings(source, citation=UK)
    assert uk_issue.evidence == CHAPEAU


@pytest.mark.parametrize(
    ("child_text", "replacement"),
    [
        pytest.param(f"{LICENCE}; and", f"{LICENCE}.", id="nonfinal-period"),
        pytest.param(f"{LICENCE}; and", f"{LICENCE},", id="nonfinal-comma"),
        pytest.param(
            f"{LICENCE}; and", f"{LICENCE}; the registrar records it", id="extra-text"
        ),
        pytest.param(f"{SAVINGS}.", SAVINGS, id="no-final-terminator"),
        pytest.param(f"{SAVINGS}.", f"{SAVINGS}!", id="final-exclamation"),
        pytest.param(f"{SAVINGS}.", f"{SAVINGS}; and", id="dangling-and"),
        pytest.param(f"{SAVINGS}.", f"{SAVINGS}; or", id="dangling-or"),
    ],
)
def test_ambiguous_child_tail_keeps_the_pair_demand(child_text, replacement):
    source = SOURCE.replace(child_text, replacement)
    assert sc.bare_outline(source, corpus_citation_path=NZ)
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == CHAPEAU


def test_text_before_the_first_child_keeps_the_pair_demand():
    source = SOURCE.replace(
        "\na\n", "\nverified applicant means a person who complies with:\na\n"
    )
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert source[len(CHAPEAU) : outline[0].start].strip()
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == CHAPEAU


def test_text_between_children_keeps_the_pair_demand():
    chapeau = f"verified applicant means that {CHAPEAU[0].lower()}{CHAPEAU[1:]}"
    source = SOURCE.replace(CHAPEAU, chapeau).replace(
        "\nb\n", "\nregistered applicant means a person on the register.\nb\n"
    )
    left, right = sc.bare_outline(source, corpus_citation_path=NZ)
    assert left.end < right.start
    assert source[left.end : right.start].strip()
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == chapeau


def test_bare_if_after_another_cue_keeps_the_pair_demand():
    chapeau = f"Subject to registrar approval, {CHAPEAU[0].lower()}{CHAPEAU[1:]}"
    source = SOURCE.replace(CHAPEAU, chapeau)
    assert sc._source_exception_condition_text(chapeau) == "if\N{EM DASH}"
    assert len(sc._source_exception_or_applicability_matches(chapeau)) == 2
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == chapeau


def test_relevance_from_a_proof_excerpt_alone_cannot_witness_a_child():
    chapeau = "The application for a current licence is eligible if\N{EM DASH}"
    child = "the applicant meets at least one of the eligibility criteria"
    source = SOURCE.replace(CHAPEAU, chapeau).replace(LICENCE, child)
    assert not sc._source_exception_selector_is_relevant(child, "current_licence")
    assert sc._source_exception_selector_is_relevant(
        child, "current_licence", supporting_texts=(chapeau,)
    )
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == chapeau


PRIOR_CONDITION = "The applicant is eligible if the applicant has a verified address."
SOURCE_WITH_PRIOR_CONDITION = f"{PRIOR_CONDITION}\n{SOURCE}"


def test_child_pairs_must_cover_the_required_principal_output(monkeypatch):
    alternate = "payment_is_approved"
    toggled = sc._toggled_formula_boolean_selectors

    def alternate_only(*args, **kwargs):
        return {
            witness
            for witness in toggled(*args, **kwargs)
            if witness.rule_name == alternate
        }

    # An enclosing definition can specialize a physical condition to an output.
    # Both rules cover the list, but only the alternative output has pairs.
    monkeypatch.setattr(
        sc, "_bare_definition_condition_outputs", lambda *args, **kwargs: (OUTPUT,)
    )
    monkeypatch.setattr(sc, "_toggled_formula_boolean_selectors", alternate_only)
    issue = _assert_same_pair_findings_as_uk(SOURCE, outputs=(OUTPUT, alternate))
    assert f"[output {OUTPUT}]" in issue


def test_path_coverage_change_keeps_the_chapeau_demand(monkeypatch):
    from axiom_encode.harness.source_path_evidence import CertifiedPathCoverage

    # Simulate certified coverage consuming the separate earlier condition.
    # The ordinary match snapshot cannot establish allocation across that step.
    monkeypatch.setattr(
        CertifiedPathCoverage,
        "owns_exception",
        lambda self, start, end, **kwargs: (start, end) == (0, len(PRIOR_CONDITION)),
    )
    issue = _assert_same_pair_findings_as_uk(SOURCE_WITH_PRIOR_CONDITION)
    assert issue.found == "1 condition(s) unpaired"
    assert issue.evidence == CHAPEAU


@pytest.mark.parametrize("certificate", ["replacement", "composition", "transfers"])
def test_alternate_certificate_keeps_demand_even_when_missing_is_unchanged(
    monkeypatch, certificate
):
    from types import SimpleNamespace

    from axiom_encode.harness import worksheet_exception_evidence

    ordinary_allocation = sc._unwitnessed_exception_branches
    certificate_stub = SimpleNamespace(
        resource_for=lambda *args: None, owns_exception=lambda *args, **kwargs: False
    )

    def allocate_with_certificate(*args, **kwargs):
        kwargs[f"certified_{certificate}"] = certificate_stub
        return ordinary_allocation(*args, **kwargs)

    # Supply an alternate evidence resource at the allocator boundary. Keep the
    # final unmatched tuple equal to its initial value to isolate this guard.
    monkeypatch.setattr(
        worksheet_exception_evidence,
        "existing_witnesses",
        lambda *args, **kwargs: set(),
    )
    monkeypatch.setattr(
        sc, "_unwitnessed_exception_branches", allocate_with_certificate
    )
    issue = _assert_same_pair_findings_as_uk(SOURCE)
    assert issue.evidence == CHAPEAU


def test_fallback_discharging_another_condition_keeps_the_chapeau_demand(monkeypatch):
    from types import SimpleNamespace

    def remove_prior(branches):
        return tuple(branch for branch in branches if branch.text != PRIOR_CONDITION)

    monkeypatch.setattr(
        sc,
        "certify_reporting_routes",
        lambda *args, **kwargs: SimpleNamespace(unmatched=remove_prior),
    )
    issue = _assert_same_pair_findings_as_uk(SOURCE_WITH_PRIOR_CONDITION)
    assert issue.found == "1 condition(s) unpaired"
    assert issue.evidence == CHAPEAU


def test_condition_reserved_by_other_allocator_keeps_the_chapeau_demand(monkeypatch):
    from types import SimpleNamespace

    from axiom_encode.harness import student_loan_schedule_evidence

    companion_issues = sc._companion_test_issues
    owned_duties = SimpleNamespace(
        formula_owned=lambda branch: False,
        span=lambda role: (0, len(PRIOR_CONDITION)),
        branch_role=lambda branch: (
            "enclosure" if branch.text == PRIOR_CONDITION else None
        ),
        witnesses=lambda branch: {("owned-evidence",)},
    )

    def companion_issues_with_owned_duty(*args, **kwargs):
        with monkeypatch.context() as context:
            context.setattr(
                student_loan_schedule_evidence,
                "_student_loan_context",
                lambda *args, **kwargs: owned_duties,
            )
            return companion_issues(*args, **kwargs)

    # The private allocator covers its own duty. The unchanged ordinary missing
    # tuple alone gives no indication that those resources were used separately.
    monkeypatch.setattr(sc, "_companion_test_issues", companion_issues_with_owned_duty)
    issue = _assert_same_pair_findings_as_uk(SOURCE_WITH_PRIOR_CONDITION)
    assert issue.found == "1 condition(s) unpaired"
    assert issue.evidence == CHAPEAU


def test_row_pair_for_another_condition_keeps_the_chapeau_demand():
    issue = _assert_same_pair_findings_as_uk(
        SOURCE_WITH_PRIOR_CONDITION,
        selectors=(*SELECTORS, "verified_address"),
        row_toggles=("verified_address",),
    )
    assert issue.found == "1 condition(s) unpaired"
    assert issue.evidence == CHAPEAU


def test_active_row_allocation_keeps_demand_even_when_missing_is_unchanged():
    issue = _assert_same_pair_findings_as_uk(
        SOURCE,
        selectors=(*SELECTORS, "verified_address"),
        row_toggles=("verified_address",),
    )
    assert issue.evidence == CHAPEAU


def test_overlapping_chapeau_span_keeps_the_pair_demand(monkeypatch):
    produce = sc._source_exception_branches

    def overlapping_chapeau(*args, **kwargs):
        branches = produce(*args, **kwargs)
        return tuple(
            replace(branch, end=SOURCE.index("\na\n") + 2)
            if branch.text.strip() == CHAPEAU
            else branch
            for branch in branches
        )

    # The real producer cuts at each label start. Force an overlap to protect
    # the allocator if that producer contract changes.
    monkeypatch.setattr(sc, "_source_exception_branches", overlapping_chapeau)
    issue = _assert_same_pair_findings_as_uk(SOURCE)
    assert issue.evidence == CHAPEAU


def test_text_past_the_last_label_keeps_the_pair_demand():
    chapeau = f"verified applicant means that {CHAPEAU[0].lower()}{CHAPEAU[1:]}"
    source = (
        SOURCE.replace(CHAPEAU, chapeau)
        + "\nregistered applicant means a person on the register."
    )
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert outline[-1].end < len(source)
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == chapeau


def test_final_bare_semicolon_can_close_the_list():
    source = SOURCE.removesuffix(".") + ";"
    assert _pair_findings(source) == ()
    (issue,) = _pair_findings(source, citation=UK)
    assert issue.evidence == CHAPEAU


def test_flat_sublist_can_finish_the_source_unit():
    assert _pair_findings(SUBLIST) == ()
    (issue,) = _pair_findings(SUBLIST, citation=UK)
    assert issue.subject.branch == "b"
    assert issue.evidence == CHAPEAU


def test_text_in_a_later_label_keeps_the_pair_demand():
    source = SUBLIST + "\nc\nThe registrar must publish the decision."
    outline = sc.bare_outline(source, corpus_citation_path=NZ)
    assert [label.path for label in outline] == [
        ("a",),
        ("b",),
        ("b", "i"),
        ("b", "ii"),
        ("c",),
    ]
    issue = _assert_same_pair_findings_as_uk(source)
    assert issue.evidence == CHAPEAU
