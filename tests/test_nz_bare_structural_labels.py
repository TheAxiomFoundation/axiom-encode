import pytest

from axiom_encode.bare_structure import (
    bare_outline,
    nz_bare_structural_label_spans,
    slice_bare_path,
)
from axiom_encode.harness.source_completeness import (
    authoritative_numeric_recall_text,
    complete_source_numeric_recall_occurrences,
)
from tests.test_source_completeness import EN_NUMERIC_OCCURRENCE_EXTRACTOR

NZ_REG = "nz/regulation/regulation/public/2025/0101/regulation/19"
UK_REG = "uk/regulation/regulation/public/2025/0101/regulation/19"
NZ_SEC = "nz/statute/act/public/2007/0097/section/me-1"
UK_SEC = "uk/statute/act/public/2007/0097/section/me-1"


def test_nz_flat_regulation_discharges_only_proven_subclauses_on_nz():
    source = (
        "1\n"
        "This regulation applies to every housing grant assessed under the Act.\n"
        "2\n"
        "The housing grant must be rounded up to the complete dollar.\n"
    )
    spans = nz_bare_structural_label_spans(source, corpus_citation_path=NZ_REG)
    assert [source[s:e] for s, e in spans] == ["1", "2"]
    assert nz_bare_structural_label_spans(source, corpus_citation_path=UK_REG) == ()
    assert bare_outline(source, corpus_citation_path=NZ_REG) is None

    occs = complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=NZ_REG,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert occs == ()

    with_amount = (
        "1\n"
        "This regulation applies to every housing grant assessed under the Act.\n"
        "2\n"
        "The housing grant must be reduced by $2 for each household.\n"
    )
    occs_amt = complete_source_numeric_recall_occurrences(
        with_amount,
        corpus_citation_path=NZ_REG,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert [int(o.value) for o in occs_amt] == [2]


@pytest.mark.parametrize(
    "source",
    [
        # Unresolved quantity in preceding sentence fails closed.
        (
            "1\n"
            "This regulation sets the maximum amount for a grant.\n"
            "2\n"
            "The housing grant must be rounded up to the complete dollar.\n"
        ),
        # List introducer in preceding sentence fails closed.
        (
            "1\n"
            "This regulation applies to—\n"
            "2\n"
            "The housing grant must be rounded up to the complete dollar.\n"
        ),
        # Gap in subclause numbering fails closed.
        (
            "1\n"
            "This regulation applies to every housing grant.\n"
            "3\n"
            "The housing grant must be rounded up to the complete dollar.\n"
        ),
        # Non-independent follower fails closed.
        (
            "1\n"
            "This regulation applies to every housing grant.\n"
            "2\n"
            "weeks is the maximum period.\n"
        ),
        # Table keyword fails closed.
        (
            "1\n"
            "This regulation applies to the table below.\n"
            "2\n"
            "The housing grant must be rounded up to the complete dollar.\n"
        ),
        # Does not open with 'This regulation '.
        (
            "1\n"
            "The applicant receives a housing grant.\n"
            "2\n"
            "The housing grant must be rounded up to the complete dollar.\n"
        ),
        # Final body states operative household-size count evidence.
        (
            "1\n"
            "This regulation provides $450 to a household of the indicated size.\n"
            "2\n"
            "The grant is $700 for a household of the indicated size. "
            "Each number above is the household size.\n"
        ),
    ],
)
def test_nz_flat_regulation_adversarial_cases_fail_closed(source):
    assert nz_bare_structural_label_spans(source, corpus_citation_path=NZ_REG) == ()


def test_nz_nested_self_cited_regulation_discharges_only_up_to_highest_cited():
    source = (
        "1\n"
        "This regulation applies to the amount of grant assessed—\n"
        "a\n"
        "under the Act; and\n"
        "b\n"
        "for an eligible household.\n"
        "2\n"
        "That amount must be reduced by 25 cents for every $1 of relevant income "
        "(see subclause (2A)) in excess of the threshold in subclause (3).\n"
        "2A\n"
        "The relevant income mentioned in subclause (2) is,—\n"
        "a\n"
        "for a couple, the combined income of—\n"
        "i\n"
        "the applicant; and\n"
        "ii\n"
        "the partner; and\n"
        "b\n"
        "for a single person, the applicant's income alone.\n"
        "3\n"
        "The threshold mentioned in subclause (2) is the income limit for—\n"
        "a\n"
        "a single person; or\n"
        "b\n"
        "a sole parent.\n"
    )
    spans = nz_bare_structural_label_spans(source, corpus_citation_path=NZ_REG)
    assert [source[s:e] for s, e in spans] == ["1", "2", "3"]
    assert nz_bare_structural_label_spans(source, corpus_citation_path=UK_REG) == ()

    occs = complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=NZ_REG,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert sorted(int(o.value) for o in occs) == [1, 25]

    # Uncited root after highest cited subclause (3) stays demanded.
    with_uncited_4 = source + "4\nThe Minister may review the grant annually.\n"
    spans_4 = nz_bare_structural_label_spans(
        with_uncited_4, corpus_citation_path=NZ_REG
    )
    assert [with_uncited_4[s:e] for s, e in spans_4] == ["1", "2", "3"]

    # Qualified foreign reference ('subclause (3) of regulation 17') does not prove root 3.
    qualified = source.replace("subclause (3)", "subclause (3) of regulation 17")
    spans_q = nz_bare_structural_label_spans(qualified, corpus_citation_path=NZ_REG)
    assert [qualified[s:e] for s, e in spans_q] == ["1", "2"]

    # Foreign chapeau ('The amendments to regulation 17 are—') invalidates child self-citation.
    foreign_chapeau = (
        "1\n"
        "The amendments to regulation 17 are—\n"
        "a\n"
        "in subclause (2), set a maximum for dependent children.\n"
        "2\n"
        "The figure above is the maximum number of dependent children.\n"
    )
    assert (
        nz_bare_structural_label_spans(foreign_chapeau, corpus_citation_path=NZ_REG)
        == ()
    )


def test_bare_outline_indented_definitions_unchanged():
    source = (
        "1\n"
        "The following definitions apply:—\n"
        "  a\n"
        "benefit means a grant of $50.\n"
        "  b\n"
        "credit means a grant of $75."
    )
    assert slice_bare_path(source, ("1", "b")) == "credit means a grant of $75."


def test_nz_headed_statute_section_discharges_subsection_labels_only():
    source = (
        "Tax credit\n"
        "1\n"
        "A person who qualifies under this subpart is entitled to a credit calculated "
        "using the formula in subsection (2).\n"
        "Formula\n"
        "2\n"
        "The formula is—\n"
        "(prescribed amount − net income) × weekly periods ÷ 52. "
        "Definition of items in formula 3\n"
        "In the formula,—\n"
        "a\n"
        "prescribed amount is $36,604:\n"
        "b\n"
        "net income is the net income of—\n"
        "i\n"
        "the person; or\n"
        "ii\n"
        "their partner:\n"
        "c\n"
        "weekly periods is the number of periods of 1 week.\n"
        "Order in Council increasing amount\n"
        "4\n"
        "In subsection (3)\ufeff(a), the amount may be increased by Order in Council.\n"
        "Relationship with section 80KW of the Tax Administration Act 1994\n"
        "5\n"
        "This section is overridden by section 80KW of the Tax Administration Act 1994.\n"
    )
    spans = nz_bare_structural_label_spans(source, corpus_citation_path=NZ_SEC)
    assert [source[s:e] for s, e in spans] == ["1", "2", "3", "4", "5"]
    assert nz_bare_structural_label_spans(source, corpus_citation_path=UK_SEC) == ()
    assert bare_outline(source, corpus_citation_path=NZ_SEC) is None

    occs = complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=NZ_SEC,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert sorted({int(o.value) for o in occs}) == [1, 52, 36604]
    # Round-1 authoritative recall text is unchanged (preserves receipt invariants).
    assert "\n2\n" in authoritative_numeric_recall_text(
        source, corpus_citation_path=NZ_SEC
    )


@pytest.mark.parametrize(
    "source",
    [
        # Heading containing bare operative number fails closed.
        (
            "Maximum grant 500\n"
            "1\n"
            "The formula is—\n"
            "a\n"
            "item one.\n"
            "Second rule\n"
            "2\n"
            "This section applies to grants.\n"
        ),
        # Stray numeric line anywhere in section fails closed.
        (
            "When this section applies\n"
            "1\n"
            "For the purposes of this Act, the credit applies.\n"
            "50\n"
            "Second rule\n"
            "2\n"
            "In subsection (1), the credit is payable.\n"
        ),
        # Missing gap in subsection numbers fails closed.
        (
            "When this section applies\n"
            "1\n"
            "For the purposes of this Act, the credit applies.\n"
            "Order in Council\n"
            "3\n"
            "In subsection (1), the credit is payable.\n"
        ),
        # Fullwidth non-ASCII numeric line fails closed.
        (
            "When this section applies\n"
            "1\n"
            "For the purposes of this Act, the credit applies.\n"
            "Order in Council\n"
            "\uff12\n"
            "In subsection (1), the credit is payable.\n"
        ),
        # No nested children and no own subsection citation fails closed.
        (
            "First heading\n"
            "1\n"
            "The applicant receives a grant.\n"
            "Second heading\n"
            "2\n"
            "The grant is payable monthly.\n"
        ),
        # Repeated count captions with a single child fail closed.
        (
            "Family size\n"
            "1\n"
            "The household is entitled to $450.\n"
            "Family size\n"
            "2\n"
            "The household is entitled to $700 if—\n"
            "a\n"
            "the applicant qualifies.\n"
        ),
        # Unfinished comparison heading + fragment opener fail closed.
        (
            "Entitlement\n"
            "1\n"
            "The grant is payable under subsection (1).\n"
            "The applicant may claim no more than\n"
            "2\n"
            "On any one day.\n"
        ),
        # Foreign subsection reference with BOM + child suffix fails closed.
        (
            "Family size\n"
            "1\n"
            "The grant is payable.\n"
            "Family size\n"
            "2\n"
            "Under subsection (2)\ufeff(a) of section 71, the grant is $700.\n"
        ),
        # Out-of-sequence glued formula heading fails closed.
        (
            "Entitlement\n"
            "1\n"
            "This section applies to grants. Definition of items in formula 3\n"
            "In the formula,—\n"
            "a\n"
            "the cap is prescribed.\n"
            "The number of claims must not exceed\n"
            "2\n"
            "On any one day.\n"
        ),
        # Fullwidth parenthetical marker fails closed.
        (
            "First heading\n"
            "1\n"
            "The grant is payable under subsection (2).\n"
            "Second heading\n"
            "2\n"
            "（2） The grant is payable monthly.\n"
        ),
    ],
)
def test_nz_headed_statute_section_adversarial_cases_fail_closed(source):
    assert nz_bare_structural_label_spans(source, corpus_citation_path=NZ_SEC) == ()


def test_nz_headed_section_scales_linearly():
    from tests.scaling import assert_linear_growth, lowest_work

    def _build(count: int) -> str:
        parts = [
            "When this section applies\n1\nThis section applies when—\na\nthe applicant qualifies; and\nb\nthe person resides here.\n"
        ]
        for idx in range(2, count + 1):
            tag = chr(65 + (idx % 26)) + chr(65 + ((idx // 26) % 26))
            parts.append(
                f"Rule heading code{tag}\n{idx}\nThe amount under subsection (1) is payable.\n"
            )
        return "".join(parts)

    def _run(count: int):
        return nz_bare_structural_label_spans(
            _build(count), corpus_citation_path=NZ_SEC
        )

    small = lowest_work(lambda: _run(50), check=lambda r: _assert_len(r, 50))
    large = lowest_work(lambda: _run(400), check=lambda r: _assert_len(r, 400))
    assert_linear_growth(small, large, input_ratio=8.0)


def test_nz_nested_regulation_repeated_citations_and_spaces_scale_linearly():
    from tests.scaling import assert_linear_growth, lowest_work

    def _run_repeated_citations(n: int):
        text = (
            "1\nThe grant is payable to—\na\nany child.\n2\n"
            "That amount must be paid under " + "subclause (2), " * n + "as applicable."
        )
        return nz_bare_structural_label_spans(text, corpus_citation_path=NZ_REG)

    small_c = lowest_work(
        lambda: _run_repeated_citations(100), check=lambda r: _assert_len(r, 2)
    )
    large_c = lowest_work(
        lambda: _run_repeated_citations(800), check=lambda r: _assert_len(r, 2)
    )
    assert_linear_growth(small_c, large_c, input_ratio=8.0)

    def _run_spaces(n: int):
        text = (
            "1\nThe grant is payable under subclause (2) to—\na\n"
            "any child receiving an amount of" + " " * n + "grant.\n"
            "2\nThat amount must be paid annually."
        )
        return nz_bare_structural_label_spans(text, corpus_citation_path=NZ_REG)

    small_s = lowest_work(lambda: _run_spaces(100), check=lambda r: _assert_len(r, 2))
    large_s = lowest_work(lambda: _run_spaces(800), check=lambda r: _assert_len(r, 2))
    assert_linear_growth(small_s, large_s, input_ratio=8.0)


def _assert_len(result: tuple[tuple[int, int], ...], expected: int) -> None:
    assert len(result) == expected
