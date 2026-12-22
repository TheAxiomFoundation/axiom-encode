"""Positive NZ evidence discharges only the identified numeric occurrences."""

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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


# Two-letter Roman numerals that no longer read as Income Tax Act codes, and
# those that are such codes and stay references.
ROMAN_SECTIONS = "CI CL CM DL II IV IX LI LV LX MM MV VI XC XI XL XV XX".split()
ROMAN_LIKE_CODES = "CC CD CV CX DC DI DV DX MC MD MI ML MX".split()


def _demands(source, *numbers, extractor=EN_NUMERIC_OCCURRENCE_EXTRACTOR):
    """Assert that both entry points demand each number, at each of its places."""

    missing = _missing(source, extractor=extractor)
    for number in numbers:
        assert number in missing, number
        assert _positions(source, number, extractor=extractor) == [
            match.start() for match in re.finditer(rf"(?<!\d){number}(?!\d)", source)
        ]


def test_roman_and_code_lists_cover_every_two_letter_roman_numeral():
    def roman(number):
        text = ""
        for value, digits in (
            (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"),
            (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
            (5, "V"), (4, "IV"), (1, "I"),
        ):  # fmt: skip
            text += digits * (number // value)
            number %= value
        return text

    numerals = {roman(number) for number in range(1, 4000)}
    assert {numeral for numeral in numerals if len(numeral) == 2} == {
        *ROMAN_SECTIONS,
        *ROMAN_LIKE_CODES,
    }
    assert set(ROMAN_SECTIONS) == sc._NZ_RECALL_ROMAN_SECTION_NUMERALS


@pytest.mark.parametrize(
    ("source", "numbers"),
    [
        # The count after a Roman-numbered section.
        ("Notify each user described in Section IV 1 of the prescribed forms.", (1,)),
        ("Notify each user described in Section II 1 of the prescribed forms.", (1,)),
        ("Notify each user described in section VI 7.", (7,)),
        # The number opens a serial-comma list of counts.
        (
            "A review is required under Section II 30, 60, and 90 days after "
            "the end of the period.",
            (30, 60, 90),
        ),
        (
            "A review is required under section MC 30, 60, and 90 days after "
            "the end of the period.",
            (30, 60, 90),
        ),
        ("A review falls under section MC 30, 60, 90, or 120 days on.", (30, 90, 120)),
        ("A review falls under section MC 30, 60,and 90 days on.", (30, 60, 90)),
        ("A review falls under section MC 30, 60,\nand 90 days on.", (30, 60, 90)),
        ("A review falls under Income Test 3, 40, and 50 weeks on.", (3, 40, 50)),
    ],
)
def test_roman_sections_and_serial_lists_keep_their_counts(source, numbers):
    _demands(source, *numbers)


@pytest.mark.parametrize(
    ("reference", "numbers"),
    [
        ("sections II 6, MC 7 and MC 8", (6, 7, 8)),
        ("sections MC 6, MC 7 and IV 8", (6, 7, 8)),
        ("sections II 6 to II 8", (6, 8)),
        ("sections MC 6\u2013XX 8", (6, 8)),
        ("section MC 6 or IX 8", (6, 8)),
        ("section XI 6 or MC 8", (6, 8)),
        # A comma after a singular lead, and a subsection inside the list.
        ("section MC 6, MD 7, and II 8", (6, 7, 8)),
        ("section MC 6, II 8", (6, 8)),
        ("section MC 6(1), MD 7(2)(a) and II 8", (6, 7, 8)),
        ("sections MC 6, MC 7(1) and II 8", (6, 7, 8)),
        ("section MC 6 (Users), and II 8", (6, 8)),
        ("section MC 6 (Tax rate No. 2), and II 8", (6, 8)),
        # A letter in the subsection, a line break, a heading and a phrase.
        ("section MC 6, MD 7(1B), and II 8", (6, 7, 8)),
        ("sections MC 6, MD 7(1), MX 9(2A) and II 8", (6, 7, 9, 8)),
        ("section MC 6, MD 7,\nand II 8", (6, 7, 8)),
        ("section MC 6, MD 7 (Users), and II 8", (6, 7, 8)),
        ("section MC 6; MD 7; and II 8", (6, 7, 8)),
        ("section MC 6 or, if the user asks, II 8", (6, 8)),
        ("section MC 6, MD 7, etc. and II 8", (6, 7, 8)),
    ],
)
def test_a_roman_section_anywhere_in_a_sentence_keeps_every_number(reference, numbers):
    # The inventory tokenizer skips a capital pair's number inside a list, so
    # read every digit to test the source evidence on its own.
    _demands(f"The user files under {reference}.", *numbers, extractor=_digits)


@pytest.mark.parametrize(
    "reference",
    [
        "section MC 6 or IX 8",
        "section MC 6, MD 7, and II 8",
        "sections MC 6, MC 7(1) and II 8",
    ],
)
def test_the_first_number_of_a_list_with_a_roman_section_is_demanded(reference):
    # Read by the real inventory tokenizer, which skips the later numbers.
    _demands(f"Under {reference} of the prescribed forms.", 6)


@pytest.mark.parametrize(
    ("source", "number"),
    [
        ("The notice is issued under section MC 3.", 3),
        ("The notice is issued under section MC 3, MD 7, and MZ 1.", 3),
        ("The notice is issued under section MC 3(1), and MD 7(2).", 3),
        ("The notice is issued under section MC 3 of the Income Tax Act 2007.", 3),
        ("Under section MC 6, the grant of $90, and 25% of the excess, is paid.", 6),
        ("Under section MC 6, 25 applicants qualify, and 90 days apply.", 6),
        ("The notice is issued under Income Test 3, and 90 days apply.", 3),
        # A Roman-numbered section outside the sentence, or with its own "section".
        ("The notice falls under section MC 3. II 8 weeks later it ends.", 3),
        ("The notice falls under section MC 3;\n\nII 8 weeks", 3),
        ("The notice falls under section MC 3 and section II 8.", 3),
        ("The notice falls under section MC 3 of the Act (LI 2014/209).", 3),
        # A section named inside the reference's own heading.
        ("Under section MC 6 (Users of II 3), a user pays.", 6),
    ],
)
def test_genuine_references_beside_counts_stay_discharged(source, number):
    assert number not in _missing(source)
    assert _positions(source, number) == []


@settings(max_examples=200, deadline=None)
@given(
    st.lists(
        st.sampled_from(
            [
                *("section MC 6", "sections MC 6 and MD 7", "Section II 1", "II 8"),
                *("MC 9(1B)", "(Users of II 3)", "(Users)", "60", "of the Act"),
                *(",", ", and", " or", ";", ".", "\n", "\n\n", "days", "applies"),
            ]
        ),
        min_size=1,
        max_size=12,
    )
)
def test_reading_roman_sections_only_adds_demands(pieces):
    source = " ".join(pieces)

    def discharged():
        return set(
            sc._nz_numeric_recall_discharge_spans(source, corpus_citation_path=NZ)
        )

    strict = discharged()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sc, "_NZ_RECALL_ROMAN_SECTION_NUMERALS", frozenset())
        patch.setattr(sc, "_NZ_RECALL_ROMAN_SECTION_ITEM", re.compile(r"(?!)"))
        assert strict <= discharged()


@pytest.mark.parametrize("joiner", ["", ","], ids=["no-serial-comma", "serial-comma"])
@pytest.mark.parametrize("section", ["Section II", "section MC"])
def test_a_serial_comma_does_not_change_which_counts_are_demanded(section, joiner):
    _demands(f"A review falls under {section} 30, 60{joiner} and 90 days on.", 30, 60)


@pytest.mark.parametrize(
    ("inner", "number"),
    [
        ("section MC 53 applies", 53),
        ("users in Part 53 of Schedule 4, as applied", 53),
        ("users under clause 53 of Schedule 4, as applied", 53),
        ("a rate under Income Test 5", 5),
        ("clause 53 of Part 2 of Schedule 9, as applied", 53),
    ],
)
def test_a_roman_reference_still_shields_the_numbers_in_its_heading(inner, number):
    # The heading's numbers were demanded while the outer reference counted as
    # an Income Tax Act section. Rejecting that reference must not release them.
    source = f"The notice is issued under section II 71 (Users and {inner})."
    _demands(source, 71, number, extractor=_digits)


REFERENCE_TAILS = [
    *(".", ",", ";", ":", " applies.", " (Users) applies.", "(2)(a)."),
    *(" of the prescribed forms.", " of the Act.", " of the Income Tax Act 2007."),
]


@pytest.mark.parametrize("roman", ROMAN_SECTIONS)
@settings(max_examples=15, deadline=None)
@given(
    code=st.sampled_from(["RA", "DB", *ROMAN_LIKE_CODES]),
    first=st.integers(min_value=11, max_value=499),
    second=st.integers(min_value=501, max_value=999),
    keyword=st.sampled_from(["section", "Section"]),
    tail=st.sampled_from(REFERENCE_TAILS),
)
def test_numbers_after_roman_sections_are_demanded_in_every_form(
    roman, code, first, second, keyword, tail
):
    _demands(f"See {keyword} {roman} {first} of the forms.", first)
    _demands(f"See {keyword} {roman} {first}{tail}", first, extractor=_digits)
    for one, other in ((roman, code), (code, roman)):
        for reference in (
            f"{keyword} {one} {first} or {other} {second}",
            f"{keyword} {one} {first}, {code} 500, and {other} {second}",
            f"{keyword} {one} {first}(1), {code} 500(2)(a) or {other} {second}",
            f"{keyword}s {one} {first}, {code} 500 and {other} {second}",
        ):
            _demands(f"See {reference}{tail}", first, second, extractor=_digits)


@pytest.mark.parametrize("code", ["RA", "DB", "GB", "LJ", *ROMAN_LIKE_CODES])
@settings(max_examples=15, deadline=None)
@given(
    number=st.integers(min_value=1, max_value=999),
    keyword=st.sampled_from(["section", "Section"]),
)
def test_a_code_reference_alone_is_discharged(code, number, keyword):
    source = f"{keyword} {code} {number}"
    assert _missing(source) == set()
    assert _positions(source, number) == []


@pytest.mark.parametrize(
    "build",
    [
        lambda n: "See Section II 1 of the forms. " * n,
        lambda n: "See section MC 30, 60, and 90 days on. " * n,
        lambda n: "See section II 1" + " or MC 2 or IV 3" * n + " weeks.",
        lambda n: "See section MC 1" + ", MC 2(1)(a)" * n + " and II 3.",
        lambda n: "See " + "section MC 6, " * n + "and II 3.",
        lambda n: "See " + "section MC 6 (II 3), " * n + "and II 3.",
        lambda n: "See section MC 1 and II 3" + " ." * (10 * n),
        lambda n: "See " + "section MC 6, " * n + "clause 1 (II 3), " * n,
        lambda n: "See section MC 30" + ", 60" * n + ", and 90 days on.",
        lambda n: "See section MC 30, 60," + " " * (20 * n) + "days on.",
        lambda n: "See section MC 30, 60" + " " * (20 * n) + ",x days on.",
    ],
    ids=[
        *("roman", "serial", "roman-list", "comma-list"),
        *("repeated-lead", "repeated-heading", "sentence-ends", "other-headings"),
        *("long-serial", "space-after", "space-before"),
    ],
)
def test_roman_and_serial_scans_grow_linearly(build):
    def work(links):
        source = build(links)
        most = 2 * links if "clause" in source else 1

        def check(spans):
            assert len(spans) <= most

        return lowest_work(
            lambda: sc._nz_numeric_recall_discharge_spans(
                source, corpus_citation_path=NZ
            ),
            check,
        )

    assert_linear_growth(work(100), work(800), input_ratio=8.0)
