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
    ("valid_control", "invalid_variant"),
    [
        # Flat forbidden word ('age') with no '$'/'%' still fails closed.
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid for each child of this age.\n",
        ),
        # Isolated spelled-out currency guard (no other forbidden words).
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be rounded up to the complete dollar.\n",
            "1\nThis regulation provides 450 dollars for a qualifying child.\n"
            "2\nThe grant is 700 dollars for a qualifying child.\n",
        ),
        # Isolated hyphenated currency ('450-dollar') guard.
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation provides a 450-dollar grant per child.\n"
            "2\nThe grant is a 700-dollar payment per child.\n",
        ),
        # Isolated Unicode NBSP, Unicode hyphen, qualified, and symbol/NZD flat currency guards.
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation provides 450\u00a0dollars for a qualifying child.\n"
            "2\nThe grant is 700\u00a0dollars for a qualifying child.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation provides a 450\u2011dollar grant per child.\n"
            "2\nThe grant is a 700\u2011dollar payment per child.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation provides 450 New Zealand dollars for a child.\n"
            "2\nThe grant is 700 NZ dollars for a child.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation provides NZD 450 for a child.\n"
            "2\nThe grant is NZD 700 for a child.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation provides £450 for a child.\n"
            "2\nThe grant is £700 for a child.\n",
        ),
        # Isolated flat forbidden-word branches ('leading', 'key', 'months of life', 'ordinal', 'marker', 'each item').
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant is payable to the leading child.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant is identified by this key.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant applies to completed months of life.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant is identified by each item.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant is identified by this ordinal.\n",
        ),
        (
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant must be paid monthly.\n",
            "1\nThis regulation applies to every qualifying child.\n"
            "2\nThe grant is identified by this marker.\n",
        ),
    ],
)
def test_nz_flat_regulation_isolated_guards(valid_control, invalid_variant):
    assert (
        len(nz_bare_structural_label_spans(valid_control, corpus_citation_path=NZ_REG))
        == 2
    )
    assert (
        nz_bare_structural_label_spans(invalid_variant, corpus_citation_path=NZ_REG)
        == ()
    )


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
        # Abbreviated foreign regulation ('reg 17', 'reg17', 'reg17AA', 'r17', 'sched1', 'art 5') invalidates grandchild self-citation.
        (
            "1\nThe changes are—\na\nfor applicants,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin reg 17,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nfor applicants,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin reg17AA,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nfor applicants,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin r17,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nfor applicants,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin sched1,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nfor applicants,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin art 5,—\ni\nin subclause (2), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        # Spaced, NBSP, 4+-char Roman, padded, and coordinated child suffixes stay qualified.
        (
            "1\nThe changes are—\na\nin subclause (2) (a), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin subclause (2) (a) of the principal enactment, a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nin subclause (2)\u00a0(a), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin subclause (2)\u00a0(a) of the principal enactment, a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nin subclause (2)(a) or (b), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin subclause (2)(a) or (b) of the principal enactment, a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nin subclause (2)(a)(viii), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin subclause (2)(a)(viii) of the principal enactment, a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nin subclause (2)( a ), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin subclause (2)( a ) of the principal enactment, a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        (
            "1\nThe changes are—\na\nin subclause (2)(a)(3), a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe changes are—\na\nin subclause (2)(a)(3) of the principal enactment, a grant is payable.\n"
            "2\nThat grant must be paid annually.\n",
        ),
        # Unlabelled continuation line after a nested regulation root fails closed.
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany child receiving a benefit.\n"
            "2\nThat grant must be paid in full.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany child receiving a benefit.\n"
            "2\nThat grant must be paid in full.\n"
            "The grant continues annually.\n",
        ),
        # Value-context child ('this many') invalidates nested regulation.
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany child receiving a benefit.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying dependent children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany child receiving a benefit.\n"
            "2\nThat grant must be paid to—\na\nfamilies with this many dependent children.\n",
        ),
        # Isolated _NZ_VALUE_REFERENTIAL_WORDS branches ('value', 'total', 'leading', 'key', 'months of life', 'each item', 'ordinal', 'marker', 'integer').
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with this value in mind.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with this total in mind.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with a leading child.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies identified by this key.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with completed months of life.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies identified by each item.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies identified by this ordinal.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies with qualifying children.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid to—\na\nfamilies identified by this marker.\n",
        ),
        (
            "1\nThe grant is payable under subclause (2) to—\na\nany eligible child.\n"
            "2\nThat grant must be paid annually.\n",
            "1\nThe grant is payable under subclause (2) to—\na\nany child with this integer.\n"
            "2\nThat grant must be paid annually.\n",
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


def test_nz_headed_statute_section_accepts_nz_ita_openers_and_threshold_headings():
    source = (
        "When this section applies\n"
        "1\n"
        "This section applies to a person.\n"
        "Application\n"
        "2\n"
        "Subsection (1) applies to every tax year.\n"
        "Exclusions\n"
        "3\n"
        "Sections CB 12 and CB 13 do not apply to the person.\n"
        "Threshold limit\n"
        "4\n"
        "For the purposes of subsection (2), the amount is calculated monthly.\n"
    )
    spans = nz_bare_structural_label_spans(source, corpus_citation_path=NZ_SEC)
    assert [source[s:e] for s, e in spans] == ["1", "2", "3", "4"]

    # Genuine NZ PCO BOM cross-reference ('Section CB 12\ufeff(2)') and 'When this section applies' heading.
    bom_source = (
        "When this section applies\n"
        "1\n"
        "Subsection (2) applies to a person.\n"
        "Exclusions\n"
        "2\n"
        "Section CB 12\ufeff(2) does not apply to the person.\n"
    )
    bom_spans = nz_bare_structural_label_spans(bom_source, corpus_citation_path=NZ_SEC)
    assert [bom_source[s:e] for s, e in bom_spans] == ["1", "2"]

    # Genuine glued formula heading does not bleed 'items' into the preceding subsection.
    glued_source = (
        "Tax credit formula\n"
        "1\n"
        "The credit under subsection (3) is calculated using the formula—\n"
        "(base − income) ÷ 52. Definition of items in formula 2\n"
        "In the formula,—\n"
        "a\n"
        "base is $36,604.\n"
        "Payment timing\n"
        "3\n"
        "The credit is paid monthly.\n"
    )
    glued_spans = nz_bare_structural_label_spans(
        glued_source, corpus_citation_path=NZ_SEC
    )
    assert [glued_source[s:e] for s, e in glued_spans] == ["1", "2", "3"]

    # Genuine lexical-verb relative opener with trailing infinitive ('to apply') and prepositional 'for that'.
    lexical_multi_pred = (
        "Entitlement\n"
        "1\n"
        "The grant is payable under subsection (2).\n"
        "Eligibility\n"
        "2\n"
        "A person who qualifies for that tax year is entitled to apply for the credit.\n"
    )
    lex_spans = nz_bare_structural_label_spans(
        lexical_multi_pred, corpus_citation_path=NZ_SEC
    )
    assert [lexical_multi_pred[s:e] for s, e in lex_spans] == ["1", "2"]

    # Genuine nested relative clause with secondary lexical verb ('and who qualifies').
    nested_lexical = (
        "Entitlement\n"
        "1\n"
        "The grant is payable under subsection (2).\n"
        "Eligibility\n"
        "2\n"
        "A person who is resident, and who qualifies under this subpart, is eligible.\n"
    )
    nested_lex_spans = nz_bare_structural_label_spans(
        nested_lexical, corpus_citation_path=NZ_SEC
    )
    assert [nested_lexical[s:e] for s, e in nested_lex_spans] == ["1", "2"]

    # Genuine 'if that <noun>' demonstrative after subordinator ('if that person is employed').
    sub_that_source = (
        "Entitlement\n"
        "1\n"
        "The grant is payable under subsection (2).\n"
        "Eligibility\n"
        "2\n"
        "A person who is resident if that person is employed is eligible.\n"
    )
    sub_that_spans = nz_bare_structural_label_spans(
        sub_that_source, corpus_citation_path=NZ_SEC
    )
    assert [sub_that_source[s:e] for s, e in sub_that_spans] == ["1", "2"]


@pytest.mark.parametrize(
    ("valid_control", "invalid_variant"),
    [
        # Isolated _NZ_CHILD_REF_SUFFIX guard: BOM, space, and coordinated child suffixes.
        (
            "Entitlement\n1\nThe grant is payable.\n"
            "Benefit rate\n2\nThe grant is payable under subsection (1)\ufeff(a).\n",
            "Entitlement\n1\nThe grant is payable.\n"
            "Benefit rate\n2\nThe grant is payable under subsection (1)\ufeff(a) in another context.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable.\n"
            "Benefit rate\n2\nThe grant is payable under subsection (1) (a).\n",
            "Entitlement\n1\nThe grant is payable.\n"
            "Benefit rate\n2\nThe grant is payable under subsection (1) (a) of the principal enactment.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2)(a) or (b).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2)(a) or (b) of the principal enactment.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2)(a)(3).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2)(a)(3) of the principal enactment.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        # Abbreviated foreign section/subclause/article references ('sec 71', 's80KW', 'subcl 3', 'art. 5') invalidate local proof.
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under sec 71, subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under s80KW, subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subcl 3, subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under art. 5, subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        # Isolated own-heading foreign-context guard (foreign heading over clean body citation).
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Relationship with section 80KW of the Tax Administration Act 1994\n1\n"
            "The grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        # Foreign chapeau ('The amendments to section 71 are—') invalidates child subsection ref.
        (
            "Entitlement\n1\nThe grant conditions are—\na\nthe benefit under subsection (2) applies.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe amendments to section 71 are—\na\nthe benefit under subsection (2) applies.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        # Heading containing subsection (2) never authenticates body roots.
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable annually.\n"
            "Scope for subsection (2)\n2\nThe grant is payable monthly.\n",
        ),
        # Bare demonstrative pronoun openers across direct, For-the-purposes, discourse, scope, comma-intro, and conditional clauses.
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nThis credit applies to every applicant.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nThis is the limit for every applicant.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable monthly.\n"
            "Claim limit\n2\nFor the purposes of subsection (1), this credit applies monthly.\n",
            "Entitlement\n1\nThe grant is payable monthly.\n"
            "Claim limit\n2\nFor the purposes of subsection (1), this is the limit for every claimant.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nHowever, this credit applies to every applicant.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nHowever, this is the limit for every applicant.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nIn this section, this credit applies to every applicant.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nIn this section, this is the limit for every applicant.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nSubject to subsection (1), this credit applies to every applicant.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nSubject to subsection (1), this is the limit for every applicant.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nIf the applicant qualifies, this credit applies to every applicant.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child limit\n2\nIf the applicant qualifies, this is the limit for every applicant.\n",
        ),
        # Trailing colon and dangling value-introducer on preceding line fail closed.
        (
            "Entitlement\n1\nThe grant under subsection (1) is payable monthly.\n"
            "The claim thresholds apply uniformly.\n"
            "Claim limit\n2\nThe family is entitled to $700 per month.\n",
            "Entitlement\n1\nThe grant under subsection (1) is payable monthly.\n"
            "The claim thresholds apply uniformly:\n"
            "Claim limit\n2\nThe family is entitled to $700 per month.\n",
        ),
        (
            "Entitlement\n1\nThe grant under subsection (1) is payable monthly.\n"
            "The claim thresholds apply uniformly.\n"
            "Claim limit\n2\nThe family is entitled to $700 per month.\n",
            "Entitlement\n1\nThe grant under subsection (1) is payable monthly.\n"
            "The claim thresholds apply as follows.\n"
            "Claim limit\n2\nThe family is entitled to $700 per month.\n",
        ),
        # Relative-clause fragment ('Subject to any exception that applies.') fails opener predicate check.
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Exception rule\n2\nSubject to any exception, the grant is payable.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Exception rule\n2\nSubject to any exception that applies.\n",
        ),
        # Incomplete relative clauses: prepositional-phrase, adverb-coordinated, nested subordinate, and lexical-verb + coordinated.
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is resident in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who at the time of application is resident in New Zealand.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is resident in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is resident in New Zealand and still is dependent.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is resident in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is resident in New Zealand and whose parent is a citizen.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is dependent if the parent is unemployed is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is dependent if the parent is unemployed.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is entitled to have income if the parent is unemployed is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is entitled to have income if the parent is unemployed.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who has income that the parent has received is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who has income that the parent has received.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who does not have income is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who does not have income.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who must have a guardian is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who must have a guardian.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who may apply for support is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who may apply for support.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is resident and has an allowance if the parent is unemployed is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who is resident and has an allowance if the parent is unemployed.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who in that business is employed in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who in that business is employed in New Zealand.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who lives in a house in which business is conducted is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who lives in a house in which business is conducted.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who has an allowance that parents have claimed is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who has an allowance that parents have claimed.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Company eligibility\n2\nA company that parents have established is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Company eligibility\n2\nA company that parents have.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Company eligibility\n2\nA company that business has acquired is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Company eligibility\n2\nA company that business has acquired.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who in order to have support is resident in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who in order to have support is resident in New Zealand.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who if a parent is resident and has a partner is living in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who if a parent is resident and has a partner is living in New Zealand.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child whose parent is resident in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child whose parent has income that is exempt.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who resides in New Zealand is eligible.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Child eligibility\n2\nA child who resides in New Zealand and has no income.\n",
        ),
        # Isolated _NZ_HEADING_COUNT_CAPTION guards ('Maximum entitlement' and 'per <noun>').
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Dependent eligibility\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Maximum entitlement\n2\nThe grant is payable monthly.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Dependent eligibility\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Claims per beneficiary\n2\nThe grant is payable monthly.\n",
        ),
        # Isolated _NZ_SECTION_VALUE_REFERENTIAL branches ('initial values', 'leading value', 'each key', 'each label', 'ordinal', 'marker', 'months of life').
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly. The initial values apply.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly. The leading value applies.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly for each key.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly for each label.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly for this ordinal.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly for this marker.\n",
        ),
        (
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
            "Entitlement\n1\nThe grant is payable under subsection (2).\n"
            "Payment timing\n2\nThe grant is payable monthly for completed months of life.\n",
        ),
        # NBSP-only and NFC/NFD Māori duplicate headings fail distinct-heading check.
        (
            "Dependent child\n1\nThe household is entitled to $450.\n"
            "Eligible spouse\n2\nThe household is entitled to $700 if—\n"
            "a\nthe applicant qualifies; and\nb\nthe partner qualifies.\n",
            "Dependent children\n1\nThe household is entitled to $450.\n"
            "Dependent\u00a0children\n2\nThe household is entitled to $700 if—\n"
            "a\nthe applicant qualifies; and\nb\nthe partner qualifies.\n",
        ),
        (
            "Māori children\n1\nThe household is entitled to $450.\n"
            "Eligible spouse\n2\nThe household is entitled to $700 if—\n"
            "a\nthe applicant qualifies; and\nb\nthe partner qualifies.\n",
            "Māori children\n1\nThe household is entitled to $450.\n"
            "Ma\u0304ori children\n2\nThe household is entitled to $700 if—\n"
            "a\nthe applicant qualifies; and\nb\nthe partner qualifies.\n",
        ),
        # Isolated _NZ_ANY_PARENTHESIZED_ROOT guard: mid-line '(2)', padded '( ２ )', and wrapped '(2\n)'.
        (
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable monthly.\n",
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable (2) monthly.\n",
        ),
        (
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable monthly.\n",
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable ( \uff12 ) monthly.\n",
        ),
        (
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable monthly.\n",
            "Adults\n1\nThe grant is payable under subsection (2).\n"
            "Children\n2\nThe grant is payable.\n(2\n) The grant continues.\n",
        ),
        # Isolated _NZ_LINE_PARENTHETICAL blockers outside known roots: NBSP, pre-token wrap, BOM, wrapped compound, CR/LS breaks.
        (
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n"
            "(\u00a0\uff13\u00a0) The grant continues monthly.\n",
        ),
        (
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n"
            "(\n3) The grant continues monthly.\n",
        ),
        (
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n"
            "\ufeff(3) The grant continues monthly.\n",
        ),
        (
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n"
            "(3\n)(a) The grant continues monthly.\n",
        ),
        (
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n"
            "(3\u2028) The grant continues monthly.\n",
        ),
        (
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n"
            "\ufeff(3) (a), the grant continues monthly.\n",
        ),
        (
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n",
            "Adults\n1\nSubsection (2) applies to all claims.\n"
            "Children\n2\nThe grant is payable.\n"
            "(\n3) (note), the grant continues monthly.\n",
        ),
        # Isolated formula-heading guards: successor gap, CR wrap, missing period, and case variant.
        (
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52. Definition of items in formula 2\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n3\nThe grant is payable monthly.\n",
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52. Definition of items in formula 3\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n4\nThe grant is payable monthly.\n",
        ),
        (
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52.\nDefinition of items in formula 2\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n3\nThe grant is payable monthly.\n",
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52.\nDefinition of items\rin formula 3\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        (
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52. Definition of items in formula 2\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n3\nThe grant is payable monthly.\n",
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52 Definition of items in formula 3\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n2\nThe grant is payable monthly.\n",
        ),
        (
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52.\nDefinition of items in formula 2\n"
            "In the formula,—\na\nthe cap is $10; and\nb\nthe rate is $5.\n"
            "Payment timing\n3\nThe grant is payable monthly.\n",
            "Formula\n1\nThe formula is—\n(base amount − net income) × days ÷ 52.\nDefinition of items in Formula 3\n"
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
            "Payment timing\n2\nThis section applies to grants.\n"
        ),
        # Stray numeric line anywhere in section fails closed.
        (
            "When this section applies\n1\nThe credit is payable.\n"
            "50\nPayment timing\n2\nIn subsection (1), the credit is payable.\n"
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
            "Payment timing\n2\nThe grant is payable monthly.\n"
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

    # 1. Flat regulation whitespace & comma-separated number list scaling.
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

    def _run_flat_comma_lots(n: int):
        lots = ",".join(str(i) for i in range(1, n + 1))
        text = (
            f"1\nThis regulation applies to lots {lots} in the district.\n"
            "2\nThe grant must be rounded up to the complete dollar.\n"
        )
        return nz_bare_structural_label_spans(text, corpus_citation_path=NZ_REG)

    assert_linear_growth(
        lowest_work(
            lambda: _run_flat_comma_lots(100), check=lambda r: _assert_len(r, 2)
        ),
        lowest_work(
            lambda: _run_flat_comma_lots(800), check=lambda r: _assert_len(r, 2)
        ),
        input_ratio=8.0,
    )

    # 2. Nested regulation: repeated subclause citations, spaces, and 300->2400 roots + 128x paren padding.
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
            + " " * (count * 128)
            + "note) annually.\n",
        ]
        for idx in range(3, count + 1):
            parts.append(f"{idx}\nThe grant is payable annually.\n")
        return nz_bare_structural_label_spans(
            "".join(parts), corpus_citation_path=NZ_REG
        )

    assert_linear_growth(
        lowest_work(
            lambda: _run_nested_roots_and_parens(300),
            check=lambda r: _assert_len(r, 300),
        ),
        lowest_work(
            lambda: _run_nested_roots_and_parens(2400),
            check=lambda r: _assert_len(r, 2400),
        ),
        input_ratio=8.0,
    )

    # 3. Headed section: 300->2400 roots + grouped 30-label citations.
    def _run_headed_roots_and_citations(count: int):
        parts = [
            "When this section applies\n1\nThis section applies when—\n"
            "a\nthe applicant qualifies; and\nb\nthe person resides here.\n"
        ]
        grouped = "subsections " + ", ".join(f"({i})" for i in range(1, 31))
        for idx in range(2, count + 1):
            tag = (
                chr(65 + (idx % 26))
                + chr(65 + ((idx // 26) % 26))
                + chr(65 + ((idx // 676) % 26))
            )
            parts.append(
                f"Rule heading code{tag}\n{idx}\nThe credit is payable under {grouped}.\n"
            )
        return nz_bare_structural_label_spans(
            "".join(parts), corpus_citation_path=NZ_SEC
        )

    assert_linear_growth(
        lowest_work(
            lambda: _run_headed_roots_and_citations(300),
            check=lambda r: _assert_len(r, 300),
        ),
        lowest_work(
            lambda: _run_headed_roots_and_citations(2400),
            check=lambda r: _assert_len(r, 2400),
        ),
        input_ratio=8.0,
    )


def _assert_len(result: tuple[tuple[int, int], ...], expected: int) -> None:
    assert len(result) == expected
