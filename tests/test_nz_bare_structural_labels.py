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

    with_duration = (
        "1\n"
        "This regulation applies to every housing grant assessed under the Act.\n"
        "2\n"
        "The housing grant must be paid within 2 days.\n"
    )
    occs_dur = complete_source_numeric_recall_occurrences(
        with_duration,
        corpus_citation_path=NZ_REG,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )
    assert [int(o.value) for o in occs_dur] == [2]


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
        # Final body states operative age-key count evidence.
        (
            "1\n"
            "This regulation provides $450 for a child of this age.\n"
            "2\n"
            "The grant is $700 for a child of this age. "
            "Each entry begins with the age in months.\n"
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


@pytest.mark.parametrize(
    ("valid_control", "invalid_variant"),
    [
        # Foreign chapeau ('The amendments to regulation 17 are—') invalidates child self-citation.
        (
            "1\nThe grant conditions are—\na\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe amendments to regulation 17 are—\na\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        # Foreign intermediate parent ('in regulation 17,—') invalidates nested grandchild self-citation.
        (
            "1\nThe conditions are—\na\nfor applicants,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe conditions are—\na\nin regulation 17,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        # Unlabelled continuation line after a nested regulation root fails closed.
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany child receiving a benefit.\n"
            "2\nThat grant must be paid in full.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany child receiving a benefit.\n"
            "2\nThat grant must be paid in full.\n"
            "The figure above is the maximum number of dependent children.\n",
        ),
    ],
)
def test_nz_nested_regulation_isolated_guards(valid_control, invalid_variant):
    assert (
        len(nz_bare_structural_label_spans(valid_control, corpus_citation_path=NZ_REG))
        == 2
    )
    assert (
        nz_bare_structural_label_spans(invalid_variant, corpus_citation_path=NZ_REG)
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
    ("valid_control", "invalid_variant"),
    [
        # Foreign subsection reference with BOM + child suffix ('subsection (2)\ufeff(a) of section 71').
        (
            "Entitlement\n1\nThe grant is payable.\n"
            "Benefit rate\n2\nIn subsection (1)\ufeff(a), the grant is $700.\n",
            "Entitlement\n1\nThe grant is payable.\n"
            "Benefit rate\n2\nUnder subsection (1)\ufeff(a) of section 71, the grant is $700.\n",
        ),
        # Foreign chapeau ('The amendments to section 71 are—') invalidates child subsection ref.
        (
            "Entitlement\n1\nThe grant conditions are—\na\nthe benefit under subsection (2) applies.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe amendments to section 71 are—\na\nthe benefit under subsection (2) applies.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        # Relative-clause fragment ('Subject to any exception that applies.') fails opener predicate check.
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Exception rule\n2\nSubject to any exception, the grant is payable.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Exception rule\n2\nSubject to any exception that applies.\n",
        ),
        # NBSP-only duplicate headings fail distinct-heading check.
        (
            "Dependent child\n1\nThe household is entitled to $450.\n"
            "Eligible spouse\n2\nThe household is entitled to $700 if—\n"
            "a\nthe applicant qualifies; and\nb\nthe partner qualifies.\n",
            "Dependent children\n1\nThe household is entitled to $450.\n"
            "Dependent\u00a0children\n2\nThe household is entitled to $700 if—\n"
            "a\nthe applicant qualifies; and\nb\nthe partner qualifies.\n",
        ),
        # Fullwidth digit inside ASCII parens ('(２)') fails mixed-parenthetical blocker.
        (
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable.\n"
            "(\uff12) The grant is payable monthly.\n",
        ),
        # Fullwidth parens ('（2）') fails mixed-parenthetical blocker.
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment rule\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment rule\n2\n\uff082\uff09 The grant is payable monthly.\n",
        ),
        # Out-of-sequence glued formula heading (including double space before digit) fails closed.
        (
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52. Definition of items in formula 2\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n3\nThe grant is payable monthly.\n",
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52. Definition of items in formula  3\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
    ],
)
def test_nz_headed_statute_section_isolated_guards(valid_control, invalid_variant):
    assert (
        len(nz_bare_structural_label_spans(valid_control, corpus_citation_path=NZ_SEC))
        >= 2
    )
    assert (
        nz_bare_structural_label_spans(invalid_variant, corpus_citation_path=NZ_SEC)
        == ()
    )


@pytest.mark.parametrize(
    "source",
    [
        # Heading containing bare operative number fails closed.
        (
            "Maximum grant 500\n1\nThe formula is—\na\nitem one; and\nb\nitem two.\n"
            "Payment rule\n2\nThis section applies to grants.\n"
        ),
        # Stray numeric line anywhere in section fails closed.
        (
            "When this section applies\n1\nThe credit is payable.\n"
            "50\nPayment rule\n2\nIn subsection (1), the credit is payable.\n"
        ),
        # Gap in subsection numbers fails closed.
        (
            "When this section applies\n1\nThe credit is payable.\n"
            "Order in Council\n3\nIn subsection (1), the credit is payable.\n"
        ),
        # Fullwidth non-ASCII numeric line fails closed.
        (
            "When this section applies\n1\nThe credit is payable.\n"
            "Order in Council\n\uff12\nIn subsection (1), the credit is payable.\n"
        ),
        # No nested children and no own subsection citation fails closed.
        (
            "Entitlement\n1\nThe applicant receives a grant.\n"
            "Payment rule\n2\nThe grant is payable monthly.\n"
        ),
        # Unfinished comparison heading + fragment opener fail closed.
        (
            "Entitlement\n1\nThe grant is payable under subsection (1).\n"
            "The applicant may claim no more than\n2\nOn any one day.\n"
        ),
    ],
)
def test_nz_headed_statute_section_adversarial_cases_fail_closed(source):
    assert nz_bare_structural_label_spans(source, corpus_citation_path=NZ_SEC) == ()


def test_nz_bare_structural_labels_scale_linearly():
    from tests.scaling import assert_linear_growth, lowest_work

    # 1. Flat regulation whitespace scaling.
    def _run_flat_spaces(n: int):
        text = (
            "1\nThis regulation applies to an amount of" + " " * n + "grant.\n"
            "2\nThe grant must be rounded up to the complete dollar.\n"
        )
        return nz_bare_structural_label_spans(text, corpus_citation_path=NZ_REG)

    assert_linear_growth(
        lowest_work(lambda: _run_flat_spaces(200), check=lambda r: _assert_len(r, 0)),
        lowest_work(lambda: _run_flat_spaces(1600), check=lambda r: _assert_len(r, 0)),
        input_ratio=8.0,
    )

    # 2. Nested regulation: repeated subclause citations, spaces, and growing roots + padded parens.
    def _run_nested_citations(n: int):
        text = (
            "1\nThe grant is payable to—\na\nany child.\n2\n"
            "That amount must be paid under " + "subclause (2), " * n + "as applicable."
        )
        return nz_bare_structural_label_spans(text, corpus_citation_path=NZ_REG)

    assert_linear_growth(
        lowest_work(
            lambda: _run_nested_citations(100), check=lambda r: _assert_len(r, 2)
        ),
        lowest_work(
            lambda: _run_nested_citations(800), check=lambda r: _assert_len(r, 2)
        ),
        input_ratio=8.0,
    )

    def _run_nested_spaces(n: int):
        text = (
            "1\nThe grant is payable under subclause (2) to—\na\n"
            "any child receiving an amount of" + " " * n + "grant.\n"
            "2\nThat amount must be paid annually."
        )
        return nz_bare_structural_label_spans(text, corpus_citation_path=NZ_REG)

    assert_linear_growth(
        lowest_work(lambda: _run_nested_spaces(100), check=lambda r: _assert_len(r, 2)),
        lowest_work(lambda: _run_nested_spaces(800), check=lambda r: _assert_len(r, 2)),
        input_ratio=8.0,
    )

    def _run_nested_roots_and_parens(count: int):
        parts = [
            "1\nThe grant is payable to—\na\nany child.\n",
            f"2\nThat grant is payable under subclause ({count}) ("
            + " " * count
            + "note).\n",
        ]
        for idx in range(3, count + 1):
            parts.append(f"{idx}\nThe grant is payable annually.\n")
        return nz_bare_structural_label_spans(
            "".join(parts), corpus_citation_path=NZ_REG
        )

    assert_linear_growth(
        lowest_work(
            lambda: _run_nested_roots_and_parens(150),
            check=lambda r: _assert_len(r, 150),
        ),
        lowest_work(
            lambda: _run_nested_roots_and_parens(1200),
            check=lambda r: _assert_len(r, 1200),
        ),
        input_ratio=8.0,
    )

    # 3. Headed section: growing roots + repeated (1) citations.
    def _run_headed_roots_and_citations(count: int):
        parts = [
            "When this section applies\n1\nThis section applies when—\n"
            "a\nthe applicant qualifies; and\nb\nthe person resides here.\n"
        ]
        for idx in range(2, count + 1):
            tag = (
                chr(65 + (idx % 26))
                + chr(65 + ((idx // 26) % 26))
                + chr(65 + ((idx // 676) % 26))
            )
            parts.append(
                f"Rule heading code{tag}\n{idx}\nThe credit under subsection (1) is payable.\n"
            )
        return nz_bare_structural_label_spans(
            "".join(parts), corpus_citation_path=NZ_SEC
        )

    assert_linear_growth(
        lowest_work(
            lambda: _run_headed_roots_and_citations(150),
            check=lambda r: _assert_len(r, 150),
        ),
        lowest_work(
            lambda: _run_headed_roots_and_citations(1200),
            check=lambda r: _assert_len(r, 1200),
        ),
        input_ratio=8.0,
    )


def _assert_len(result: tuple[tuple[int, int], ...], expected: int) -> None:
    assert len(result) == expected
