"""New Zealand branch citations in completeness findings."""

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

UNIT = "nz/regulation/regulation/public/2018/0202/regulation/18"
SOURCE = """\
(1) The applicant must supply—
(a) a map of the garden; and
(b) a drawing of the gate.
(2) The clerk must record the date of receipt.
(2A) The clerk must return—
(a) the map; and
(b) the drawing.
(3) The clerk must keep—
(a) a copy of—
(I) the map; and
(II) the drawing.
"""


def _missing_branches(reference: str):
    content = f"""\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {UNIT}
rules:
  - name: document_required
    kind: derived
    dtype: Judgment
    source: {reference}
    versions:
      - effective_from: '2025-01-01'
        formula: application_received
"""
    result = sc.analyze_complete_source_unit(
        content,
        SOURCE,
        corpus_citation_path=UNIT,
        test_cases=[],
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return {
        issue.subject.branch: issue
        for issue in result.issues
        if issue.startswith("[complete-source-unit:structure]")
    }


def test_printed_citation_identifies_the_same_branch_to_both_readers():
    branches = sc.recognize_source_structure(SOURCE, corpus_citation_path=UNIT)
    for path, marks in (
        (("1", "a"), "(1)(a)"),
        (("2a", "b"), "(2A)(b)"),
        (("3", "a", "ii"), "(3)(a)(II)"),
    ):
        branch = next(b for b in branches if b.path == path)
        printed = sc._branch_reason_citation_form(UNIT, branch)
        assert printed == UNIT + marks.lower()
        assert sc._reason_cites_exact_current_statute_branch(
            f"{printed} is repealed.",
            corpus_citation_path=UNIT,
            path=path,
            strict_terminal=True,
        )
        assert path in sc._paths_from_source_reference(
            printed, corpus_citation_path=UNIT
        )

        display = f"Social Security Regulations 2018, regulation 18{marks}"
        assert not sc._reason_cites_exact_current_statute_branch(
            f"{display} is repealed.",
            corpus_citation_path=UNIT,
            path=path,
            strict_terminal=True,
        )
        key = "/".join(path)
        finding = _missing_branches(display)[key]
        assert (
            f"To cite this branch in `reason` or `source:`, write `{printed}`; "
            f"`corpus_citation_path` stays `{UNIT}`."
        ) in finding
        assert key not in _missing_branches(printed)


def test_inserted_paragraph_keeps_both_letters():
    branch = sc.SourceStructureBranch(("1", "ab"), "letter", "(ab)", "File.", 0, 5)
    assert sc._branch_reason_citation_form(UNIT, branch) == f"{UNIT}(1)(ab)"


def test_no_note_without_a_branch_or_when_the_path_would_change():
    for path in ((), ("1", "satz-2"), ("1", "a.b"), ("2A", "b")):
        branch = sc.SourceStructureBranch(path, "paragraph", "", "File.", 0, 5)
        assert sc._branch_reason_citation_note(UNIT, branch) == ""
