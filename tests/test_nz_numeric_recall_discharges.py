"""Positive NZ evidence discharges only the identified numeric occurrences."""

import re

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import NumericOccurrence
from tests.scaling import assert_linear_growth, lowest_work
from tests.test_source_completeness import EN_NUMERIC_OCCURRENCE_EXTRACTOR, _analyze

NZ = "nz/statute/example/section/72"
UK = "uk/statute/example/section/72"
RECALL = "complete-source-unit:numeric-recall/value-unnamed"


def _digits(source):
    # Expose attached labels even when the real inventory tokenizer already
    # skips them, so the source-evidence guard is tested independently.
    return [
        NumericOccurrence(float(match[0]), *match.span(), match[0])
        for match in re.finditer(r"\d+", source)
    ]


def _analysis(source, citation=NZ, extractor=EN_NUMERIC_OCCURRENCE_EXTRACTOR):
    return _analyze(
        "format: rulespec/v1\nmodule: {}\nrules: []\n",
        source,
        corpus_citation_path=citation,
        extract_numeric_occurrences=extractor,
    )


def _missing(source, citation=NZ, extractor=EN_NUMERIC_OCCURRENCE_EXTRACTOR):
    return {
        float(issue.expected.removeprefix("named scalar for "))
        for issue in _analysis(source, citation, extractor).issues
        if issue.check == RECALL
    }


def _positions(source, number, citation=NZ, extractor=EN_NUMERIC_OCCURRENCE_EXTRACTOR):
    return [
        occurrence.start
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=extractor,
        )
        if occurrence.value == number
    ]


def _assert_position_only(source, number, extractor=EN_NUMERIC_OCCURRENCE_EXTRACTOR):
    assert number not in _missing(source, extractor=extractor)
    assert number in _missing(source, UK, extractor)
    assert _positions(source, number, extractor=extractor) == []
    assert _positions(source, number, UK, extractor) == [source.index(str(number))]

    with_amount = source + f"\nThe permit fee is ${number}."
    assert number in _missing(with_amount, extractor=extractor)
    amount_positions = _positions(with_amount, number, extractor=extractor)
    assert len(amount_positions) == 1
    assert amount_positions[0] >= with_amount.rindex("$")


def test_chained_parent_discharges_only_the_nz_label():
    _assert_position_only("The notice refers to clause 47 of Part 2 of Schedule 9.", 47)


def test_chain_parent_is_not_another_lead():
    source = "See subclause 47 of clause 83 of Part 2 of Schedule 9."
    assert 47 not in _missing(source)
    assert 83 in _missing(source)
    assert _positions(source, 83) == [source.index("83")]


def test_incompatible_chain_cannot_restart_at_its_parent():
    source = "See clause 47 of subclause 83 of clause 61 of Part 2 of Schedule 9."
    assert {47, 61, 83} <= _missing(source)


@pytest.mark.parametrize(
    "reference",
    [
        "clause 47 of Part 2 of section 9.",
        "subclause 47 of Part 2 of Schedule 9.",
        "clause 47 of Part 2 of Schedule 9 applies.",
        "clause 47 of Part 2 of Schedule 9 months.",
        "clause 47 of Part 2 weeks of Schedule 9.",
        "clause 47 weeks of Part 2 of Schedule 9.",
        "clause 47A of Part 2 of Schedule 9.",
        "clause 47 and 48 of Part 2 of Schedule 9.",
        "caféclause 47 of Part 2 of Schedule 9.",
    ],
)
def test_chain_requires_compatible_links_and_existing_terminator(reference):
    source = f"The notice refers to {reference}"
    assert 47 in _missing(source, extractor=_digits)
    assert _positions(source, 47, extractor=_digits)


@pytest.mark.parametrize("parent", ["Schedule 9", "Part 2 of Schedule 9"])
def test_heading_keeps_its_own_number_and_discharges_the_nz_label(parent):
    source = f"See clause 47 (Permits costing 67 dollars) of {parent}."
    _assert_position_only(source, 47)
    assert 67 in _missing(source)
    assert _positions(source, 67) == [source.index("67")]


@pytest.mark.parametrize(
    ("heading", "number"),
    [
        ("How clause 83 of Part 2 of Schedule 9, as applied, sets permit fees", 83),
        ("Permit fees under section 54 or 83 of the Act", 83),
        ("Charges under the Regional Permit Programme 2004: new fees", 2004),
    ],
)
def test_heading_number_does_not_start_another_locator(heading, number):
    source = f"See clause 47 ({heading}) of Schedule 8."
    assert 47 not in _missing(source)
    assert number in _missing(source)
    assert _positions(source, number) == [source.index(str(number))]


@pytest.mark.parametrize(
    "reference",
    [
        "clause 47 (Permits costing 67 dollars).",
        "clause 47 (for 67 dollars) of Schedule 9.",
        "clause 47 (67 dollars) of Schedule 9.",
        "clause 47 (Permit conditions) (Review) of Schedule 9.",
        "clause 47 (Permit costs) of section 9.",
        "clause 47 (ab) of Schedule 9.",
    ],
)
def test_heading_requires_one_recognized_title_and_a_legal_parent(reference):
    assert 47 in _missing(f"The notice refers to {reference}")


@pytest.mark.parametrize("ending", [":", ".", ";", "\nThe permit applies."])
def test_programme_year_discharges_only_nz_title_year(ending):
    _assert_position_only(f"Use the Regional Permit Programme 2004{ending}", 2004)


@pytest.mark.parametrize(
    ("prefix", "demanded"),
    [("", False), ("Annual ", True)],
    ids=["12-words", "13-words"],
)
def test_programme_title_word_cap(prefix, demanded):
    title = (
        f"{prefix}Regional Community Garden Planning Education Funding "
        "Access Support Outreach Training Partnership Programme"
    )
    source = f"Use the {title} 2004."
    assert (2004 in _missing(source)) is demanded
    assert _positions(source, 2004) == ([source.index("2004")] if demanded else [])


@pytest.mark.parametrize(
    "separator",
    ["\t", "     ", "\n", "\u00a0", "\u202f"],
    ids=["tab", "five-spaces", "line-break", "nbsp", "narrow-nbsp"],
)
@pytest.mark.parametrize("consumer", ["analyzer", "evaluator"])
def test_programme_year_requires_one_ascii_space(separator, consumer):
    source = f"Use the Regional Permit Programme{separator}2004."
    if consumer == "analyzer":
        assert 2004 in _missing(source, extractor=_digits)
    else:
        assert _positions(source, 2004, extractor=_digits) == [source.index("2004")]


def test_programme_year_scan_grows_linearly_on_one_capitalized_line():
    def check(spans):
        assert not spans

    def work(words):
        source = "THE " * words
        return lowest_work(
            lambda: sc._nz_numeric_recall_discharge_spans(
                source, corpus_citation_path=NZ
            ),
            check,
            runs=1,
        )

    assert_linear_growth(work(400), work(3200), input_ratio=8)


@pytest.mark.parametrize(
    "title",
    [
        "the Regional Permit Programme 2004 participants.",
        "the Regional Permit programme 2004.",
        "the Regional permit Programme 2004.",
        "the Programme 2004.",
        "the Regional Permit Scheme 2004.",
        "the Regional (Temporary) Permit Programme 2004.",
        "the Regional Permit Programme 2004.5.",
        "the Regional Permit Programme 1899.",
        "the Regional Permit Programme 2100.",
        "a Regional Permit Programme 2004.",
    ],
)
def test_programme_year_requires_a_complete_capitalized_title(title):
    year = (
        2004.5
        if "2004.5" in title
        else 1899
        if "1899" in title
        else 2100
        if "2100" in title
        else 2004
    )
    assert year in _missing(f"Use {title}")


@pytest.mark.parametrize("act", ["the Act", "this Act", "the Harbour Permits Act 1998"])
def test_section_alternative_discharges_only_nz_second_number(act):
    _assert_position_only(f"The permit under section 54 or 83 of {act} applies.", 83)


def test_plural_section_alternative_discharges_recall_only_occurrence():
    source = "The permit under sections 12 or 14 of the Act applies."
    # Only the cleaned recall text exposes 14 to the extractor in this form.
    assert all(occ.value != 14 for occ in EN_NUMERIC_OCCURRENCE_EXTRACTOR(source))
    assert not _missing(source)
    assert not sc.complete_source_numeric_recall_occurrences(
        source,
        corpus_citation_path=NZ,
        extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
    )


@pytest.mark.parametrize(
    "reference",
    [
        "\u017fection 5 or 6 of the Act",
        "caf\u00e9section 5 or 6 of the Act",
        "section 5 or 6 of the Act\u00e9",
        "section 5 or 6 of the Harbour Permits Act 1998.\u0663",
    ],
    ids=["long-s", "attached-keyword", "attached-act", "attached-decimal"],
)
def test_section_alternative_requires_ascii_evidence_and_whole_tokens(reference):
    source = f"The permit under {reference} applies."
    assert 6 in _missing(source, extractor=_digits)
    assert _positions(source, 6, extractor=_digits) == [source.index("6")]


@pytest.mark.parametrize(
    "alternative",
    [
        "section 54 or 83.",
        "section 54 or 83 weeks of the Act.",
        "section 54 or 83 or more permits.",
        "section 54 or 83 of the approved draft.",
        "section 54 or 83 of the Harbour Permits Act.",
        "section 54 or 83 of the Harbour Permits Act 1998.3.",
        "section 54 or 83 of the Actuary.",
        "section 54 or 83 of the Act-like threshold.",
    ],
)
def test_section_alternative_requires_enactment_after_second_number(alternative):
    assert 83 in _missing(f"The permit under {alternative}")


@pytest.mark.parametrize(
    "reference",
    [
        "clauses 47 and 48 of Schedule 9.",
        "clauses 47, 48 and 49 of Part 2 of Schedule 9.",
        "clauses 47 and 48 and Part 3A of Schedule 9.",
        "subclauses 47 and 48 of clause 49.",
    ],
)
def test_plural_list_discharges_only_nz_plain_labels(reference):
    source = f"The notice refers to {reference}"
    _assert_position_only(source, 47)
    assert 48 not in _missing(source)
    assert _positions(source, 48) == []


@pytest.mark.parametrize(
    "reference",
    [
        "clauses 47 and 48.",
        "clauses 47 and 48 years of Schedule 9.",
        "clauses 47 months and 48 of Schedule 9.",
        "clauses 47 and 48A of Schedule 9.",
        "clauses 47 and 48 or some documents of Schedule 9.",
        "clauses 47 and 48 of section 9.",
        "clauses 47 and 48 and Part 3A weeks of Schedule 9.",
        "clauses 47 and 48 and section 53 of Schedule 9.",
        "clauses 47 and 48 and Part 3A of Schedule 9 days.",
    ],
)
def test_plural_list_requires_every_member_and_compatible_closing_parent(reference):
    source = f"The notice refers to {reference}"
    for number in (47, 48):
        assert number in _missing(source, extractor=_digits)
        assert _positions(source, number, extractor=_digits)


@pytest.mark.parametrize(
    ("reference", "numbers"),
    [
        ("clauses 47, 48 and 49A of Schedule 9.", (47, 48)),
        ("clauses 47 of Schedule 9.", (47,)),
    ],
    ids=["untyped-lettered-member", "single-member"],
)
def test_plural_list_requires_two_plain_members_and_no_untyped_lettered_member(
    reference, numbers
):
    source = f"The notice refers to {reference}"
    assert set(numbers) <= _missing(source, extractor=_digits)
    for number in numbers:
        assert _positions(source, number, extractor=_digits) == [
            source.index(str(number))
        ]


def test_plural_list_does_not_split_comma_joined_lead_ordinal():
    source = "subclauses 2,5 and 3 of clause 7 of Schedule 1"
    assert _missing(source) == {3}
    assert _positions(source, 3) == [source.index("3")]


@pytest.mark.parametrize("suffix", ["(a)", "(ab)"])
def test_paragraph_suffix_discharges_only_nz_ordinal(suffix):
    _assert_position_only(
        f"The notice refers to clause 47{suffix} of Schedule 9.", 47, _digits
    )


@pytest.mark.parametrize(
    "reference",
    [
        "clause 47(ab).",
        "clause 47(a).",
        "clause 47(AB) of Schedule 9.",
        "clause 47(a)(b) of Schedule 9.",
        "clause 47(67) of Schedule 9.",
        "clause 47(ab) of section 9.",
        "clause 47(ab) weeks of Schedule 9.",
        "clause 47(ab) of Schedule 9 weeks.",
    ],
)
def test_paragraph_suffix_requires_lower_case_id_and_legal_parent(reference):
    source = f"The permit is issued under {reference}"
    assert 47 in _missing(source, extractor=_digits)
    assert _positions(source, 47, extractor=_digits)


def test_discharge_leaves_round_one_text_structure_and_other_checks_intact(monkeypatch):
    source = (
        "(1) The authority may charge $17 if the applicant is a resident.\n"
        "(2) See clause 47 of Part 2 of Schedule 9."
    )
    changed = _analysis(source)
    assert changed.branches
    assert "clause 47" in sc.authoritative_numeric_recall_text(
        source, corpus_citation_path=NZ
    )

    monkeypatch.setattr(
        sc,
        "_nz_numeric_recall_discharge_spans",
        lambda *args, **kwargs: frozenset(),
        raising=False,
    )
    before = _analysis(source)
    assert changed.branches == before.branches
    assert changed.companion_test_obligations == before.companion_test_obligations
    assert [issue for issue in changed.issues if issue.check != RECALL] == [
        issue for issue in before.issues if issue.check != RECALL
    ]
