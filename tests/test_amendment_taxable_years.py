"""Starts of 26 U.S.C. versions proved by taxable years in an amending act."""

from __future__ import annotations

import time
from datetime import date
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness.amendment_start_evidence import amendment_starts
from axiom_encode.harness.start_date_evidence import (
    CHECK_START_WITHOUT_BASIS,
    MetadataStartDates,
    StartDateEvidence,
    available_start_bases_text,
    date_silent_start_issues,
)

UNIT = "us/statute/26/25B/a"
TARGET = "us/statute/26/36B/e/1"
SOURCE = "The limit is set by this paragraph."
START = "2027-01-01"

A = "us/statute/public-law/119-21-section-70116/b"
A_TEXT = (
    "(1) In general.—Section 25B(a) is amended by striking “$2,000” and inserting “$2,100”.\n"
    "(2) Effective date.—The amendment made by this subsection shall apply to taxable years beginning after December 31, 2026."
)
B = "us/statute/public-law/119-21-section-71301/a"
B_TEXT = (
    "Section 36B(e)(1) is amended by inserting “or, in the case of aliens who are lawfully present, are not eligible aliens” "
    "after “individuals who are not lawfully present”."
)
C = "us/statute/public-law/119-21-section-71301/e"
C_TEXT = (
    "The amendments made by this section (other than the amendments made by subsection (c)) "
    "shall apply to taxable years beginning after December 31, 2026."
)
D = "us/statute/public-law/119-21-section-70601/c"
D_TEXT = (
    "(1) Rule made permanent.—The amendments made by subsection (a) shall apply to taxable years beginning after December 31, 2026.\n"
    "(2) Adjustment of amounts for calculation of excess business loss.—The amendments made by subsection (b) shall apply to taxable years beginning after December 31, 2025."
)
E = "us/statute/public-law/119-21-section-70116/a"
E_LAST = (
    "(3) Effective date.—The amendments and repeal made by this subsection "
    "shall apply to taxable years ending after December 31, 2025."
)
FIRST, SECOND = A_TEXT.splitlines()
SENTENCE = SECOND.split("—")[1]
SECTION = "The amendments made by this section shall apply to taxable years beginning after December 31, 2026."


def bound(path, body, *, required=True, tier="structured", **metadata):
    return SimpleNamespace(
        citation_path=path,
        body=body,
        metadata=metadata,
        required_for_target=required,
        match_tier=tier,
    )


def subsection(body=A_TEXT, **kwargs):
    return bound(A, body, amendment_target=UNIT, amends=[UNIT], **kwargs)


@pytest.fixture
def section():
    return [
        bound(B, B_TEXT, amendment_target=TARGET, commencement_citation_path=C),
        bound(C, C_TEXT),
    ]


def period(quote=SENTENCE, page=A):
    return {
        "path": "versions[0].effective_from",
        "kind": "effective_period",
        "source": {"corpus_citation_path": page, "excerpt": quote},
    }


def change(quote="$2,100", page=A):
    return {
        "path": "versions[0].formula",
        "kind": "amount",
        "source": {"corpus_citation_path": page, "excerpt": quote},
    }


def refused(*atoms, documents=None, unit=UNIT, starts=(START,)):
    """The starts refused for one rule with the given proof atoms."""

    payload = {
        "format": "rulespec/v1",
        "rules": [
            {
                "name": "limit_amount",
                "kind": "parameter",
                "dtype": "Money",
                "metadata": {"proof": {"atoms": list(atoms)}},
                "versions": [
                    {"effective_from": start, "formula": "2100"} for start in starts
                ],
            }
        ],
    }
    day = date(2026, 7, 17)
    issues = date_silent_start_issues(
        payload,
        SOURCE,
        corpus_citation_path=unit,
        evidence=StartDateEvidence(
            source_as_of=day,
            expression_date=day,
            basis_rule=True,
            stated_metadata=MetadataStartDates(),
            unit_citation_paths=(unit,),
            amendment_context=True,
            amendment_starts=amendment_starts(
                [subsection()] if documents is None else documents, {}, None
            ),
        ),
        raw_content=yaml.safe_dump(payload, sort_keys=False),
    )
    assert {issue.check for issue in issues} <= {CHECK_START_WITHOUT_BASIS.id}
    return [issue.found for issue in issues]


def section_refused(section, *, quote=None, words="are not eligible aliens", start=START):
    amendment, commencement = section
    return refused(
        period(quote or commencement.body, commencement.citation_path),
        change(words, amendment.citation_path),
        documents=section,
        unit=f"{TARGET}/A",
        starts=(start,),
    )


@pytest.mark.parametrize("quote", [SENTENCE, "(2) " + SENTENCE, SECOND])
def test_subsection_starts_on_the_following_january_first(quote):
    assert refused(period(quote), change()) == []


@pytest.mark.parametrize(
    "start", ["2026-12-31", "2026-01-01", "2027-01-02", "2027-02-01", "2028-01-01"]
)
def test_no_other_day_starts_the_version(start):
    assert refused(period(), change(), starts=(start,)) == [start]


def test_the_year_comes_from_the_act():
    row = subsection(A_TEXT.replace("2026", "2029"))
    atoms = period(SENTENCE.replace("2026", "2029")), change()
    assert refused(*atoms, documents=[row], starts=("2030-01-01",)) == []
    assert refused(*atoms, documents=[row]) == [START]


def test_the_start_needs_a_second_atom_of_another_kind():
    assert refused(period()) == [START]
    assert refused(period(), period("$2,100")) == [START]
    assert refused(change()) == [START]


@pytest.mark.parametrize("quote", ["$2,000", "“$2,000”", "striking “$2,000”"])
def test_struck_words_do_not_prove_the_change(quote):
    assert refused(period(), change(quote)) == [START]


def test_the_inserted_words_must_belong_to_the_same_version():
    starts = (START, "2028-01-01")
    assert refused(period(), change(), starts=starts) == ["2028-01-01"]
    other = change()
    other["path"] = "versions[1].formula"
    assert refused(period(), other, starts=starts) == list(starts)
    other["path"] = "formula"
    assert refused(period(), other, starts=starts) == list(starts)


def test_a_later_version_can_quote_the_insertion_in_a_formula_atom(section):
    when = period(C_TEXT, C)
    when["path"] = "versions[1].effective_from"
    words = {
        "path": "versions[1].formula",
        "kind": "formula",
        "source": {"corpus_citation_path": B, "quote": "are not eligible aliens"},
    }
    earlier = "2026-01-01"
    result = refused(
        words, when, documents=section, unit=f"{TARGET}/A", starts=(earlier, START)
    )
    assert result == [earlier]


@pytest.mark.parametrize(
    "quote",
    [
        SENTENCE.removesuffix(" after December 31, 2026."),
        SENTENCE[:-1],
        SENTENCE.replace("2026", "2025"),
        "(1) " + SENTENCE,
        "Effective date.—" + SENTENCE,
        SENTENCE + " More.",
    ],
)
def test_the_proof_quotes_the_whole_sentence_through_its_full_stop(quote):
    assert refused(period(quote), change()) == [START]


@pytest.mark.parametrize("quote", ["“$2,100”", "inserting “$2,100”", FIRST, A_TEXT])
def test_the_proof_may_include_the_surrounding_words(quote):
    assert refused(period(), change(quote)) == []


@pytest.mark.parametrize(
    "instruction",
    [
        "by inserting “x” after “y”",
        "by inserting “x” before “y”",
        "by adding at the end “x”",
        "by adding at the end the following new paragraph: “(3) The taxable amount is x”",
        "to read as follows: “x”",
    ],
)
def test_the_proof_quotes_an_insertion(instruction):
    row = subsection(f"(1) Amount.—Section 25B(a) is amended {instruction}.\n{SECOND}")
    assert refused(period(), change("x"), documents=[row]) == []


def test_only_the_words_put_into_the_law_count(section):
    location = "individuals who are not lawfully present"
    assert section_refused(section, words=location) == [START]
    assert refused(period(), change("Section 25B(a)")) == [START]
    assert refused(period(), change("made up text inserting “$2,100”")) == [START]
    empty = subsection(A_TEXT.replace("$2,100", ""))
    assert refused(period(), change("“”"), documents=[empty]) == [START]
    struck = subsection(FIRST.replace("“$2,000”", "“inserting “x””") + "\n" + SECOND)
    assert refused(period(), change("x"), documents=[struck]) == [START]


def test_the_named_section_dates_a_unit_below_the_target(section):
    assert section_refused(section) == []
    assert section_refused(section, quote=SECTION) == [START]
    assert (
        refused(
            period(C_TEXT, C),
            change("are not eligible aliens", C),
            documents=section,
            unit=f"{TARGET}/A",
        )
        == [START]
    )


def test_the_section_excludes_the_named_subsection(section):
    section[1].body = C_TEXT.replace("(c)", "(a)")
    assert section_refused(section) == [START]


def test_only_an_amendment_of_the_same_section_can_name_the_row(section):
    section[0].citation_path = B.replace("71301", "71302")
    assert section_refused(section) == [START]
    section[0].citation_path = B
    del section[0].metadata["commencement_citation_path"]
    assert section_refused(section) == [START]


def test_the_second_atom_identifies_which_amendment_the_sentence_serves(section):
    other = bound(
        "us/statute/public-law/119-21-section-71301/c",
        B_TEXT,
        amendment_target=TARGET,
        commencement_citation_path=C,
    )
    documents = [*section, other]
    for row, expected in [(section[0], []), (other, [START])]:
        result = refused(
            period(C_TEXT, C),
            change("are not eligible aliens", row.citation_path),
            documents=documents,
            unit=f"{TARGET}/A",
        )
        assert result == expected


@pytest.mark.parametrize("noun", ["amendment", "amendments"])
def test_the_subsection_can_make_one_or_more_amendments(noun):
    sentence = SENTENCE.replace("amendment", noun)
    row = subsection(A_TEXT.replace(SENTENCE, sentence))
    assert refused(period(sentence), change(), documents=[row]) == []


@pytest.mark.parametrize("noun", ["amendment", "amendments"])
@pytest.mark.parametrize("excluded", [None, "amendment", "amendments"])
def test_the_section_can_except_one_other_subsection(section, noun, excluded):
    subject = f"The {noun} made by this section"
    if excluded:
        subject += f" (other than the {excluded} made by subsection (z))"
    section[1].body = SECTION.replace("The amendments made by this section", subject)
    assert section_refused(section) == []


@pytest.mark.parametrize(
    "sentence",
    [
        SENTENCE,
        C_TEXT.replace("(c)", "(C)"),
        C_TEXT.replace("(c)", "(cc)"),
        C_TEXT.replace("(c)", "(1)"),
        C_TEXT.replace("(c)", "(c) and (d)"),
        C_TEXT.replace("(c))", "(c)) (other than the amendment made by subsection (d))"),
        C_TEXT.replace("other than", "except for"),
        SECTION.replace("this section", "subsection (a)"),
        SECTION.replace("The amendments", "The amendments and repeal"),
        SECTION.replace("taxable years beginning", "amounts paid").replace(
            "2026.", "2026, in taxable years ending after such date."
        ),
        SECTION.replace("2026.", "2025, and before January 1, 2029."),
        SECTION.replace("2026.", "2026, except that subsection (b) shall apply later."),
        SECTION.replace("taxable years", "property placed in service in taxable years"),
        SECTION.replace("beginning", "ending"),
        SECTION.replace("December 31", "December 30"),
        SECTION.replace("December 31", "July 31"),
        SECTION[:-1],
        "(2) Effective date.—" + SECTION,
    ],
)
def test_only_the_stated_section_sentence_counts(section, sentence):
    section[1].body = sentence
    start = "2026-01-01" if "2025" in sentence else START
    assert section_refused(section, start=start) == [start]


@pytest.mark.parametrize(
    "sentence",
    [
        SECTION,
        C_TEXT.replace("this section", "this subsection"),
        SENTENCE.replace("beginning", "ending"),
        SENTENCE.replace("after", "on or after"),
        SENTENCE.replace("2026.", "2026, except that the limit is indexed."),
        SENTENCE[:-1],
    ],
)
def test_the_second_paragraph_must_cover_this_subsection_alone(sentence):
    row = subsection(A_TEXT.replace(SENTENCE, sentence))
    assert refused(period(sentence), change(), documents=[row]) == [START]


def test_no_special_rule_can_follow_the_sentence(section):
    tail = " Special rule.—The limit is indexed."
    section[1].body = SECTION + tail
    assert section_refused(section, quote=SECTION) == [START]
    row = subsection(A_TEXT + tail)
    assert refused(period(), change(), documents=[row]) == [START]


def test_two_sentences_with_different_years_support_neither_start(section):
    later = SECTION.replace("2026", "2027")
    section[1].body = f"{SECTION} {later}"
    assert section_refused(section, quote=SECTION) == [START]
    assert section_refused(section, quote=later, start="2028-01-01") == ["2028-01-01"]


@pytest.mark.parametrize(
    "body",
    [
        A_TEXT + "\n(3) Special rule.—The limit is indexed.",
        FIRST + "\n(3) Other changes.—The limit is indexed.\n" + SECOND,
        FIRST + "\n(1) Other changes.—The limit is indexed.\n" + SECOND,
    ],
)
def test_a_third_paragraph_prevents_the_start(body):
    assert refused(period(), change(), documents=[subsection(body)]) == [START]


@pytest.mark.parametrize(
    "body",
    [
        A_TEXT.removeprefix("(1) "),
        A_TEXT.replace("In general.—", ""),
        A_TEXT.replace("Section 25B(a) is amended by ", ""),
        A_TEXT.replace("(2) ", "(3) "),
        A_TEXT.replace("Effective date.—", ""),
    ],
)
def test_both_numbered_paragraphs_need_their_headings_and_text(body):
    assert refused(period(), change(), documents=[subsection(body)]) == [START]


@pytest.mark.parametrize(
    "timing",
    [
        "taxable",
        "Effective",
        "apply",
        "applies",
        "beginning",
        "ending",
        "until",
        "after June 30, 2026",
        "before June 30, 2026",
        "after …",
    ],
)
def test_the_first_paragraph_cannot_set_a_time(timing):
    row = subsection(f"{FIRST[:-1]} {timing}.\n{SECOND}")
    assert refused(period(), change(), documents=[row]) == [START]


def test_a_sentence_inside_a_quotation_dates_no_start(section):
    section[1].body = f"“{C_TEXT}”"
    assert section_refused(section, quote=C_TEXT) == [START]
    row = subsection(f"{FIRST}\n“{SECOND}”")
    assert refused(period(), change(), documents=[row]) == [START]
    row = subsection(A_TEXT.replace("“$2,100”", "“$2,100"))
    assert refused(period(), change(), documents=[row]) == [START]


@pytest.mark.parametrize("letter, start", [("a", START), ("b", "2026-01-01")])
def test_section_70601_with_two_subsection_dates_supports_neither(letter, start):
    amendments = [
        bound(
            f"us/statute/public-law/119-21-section-70601/{part}",
            "The provision is amended by inserting “x”.",
            commencement_citation_path=D,
        )
        for part in ("a", "b")
    ]
    line = D_TEXT.splitlines()[0 if letter == "a" else 1]
    for quote in [line.split("—")[1], line, D_TEXT]:
        result = refused(
            period(quote, D),
            change("x", f"us/statute/public-law/119-21-section-70601/{letter}"),
            documents=[*amendments, bound(D, D_TEXT)],
            starts=(start,),
        )
        assert result == [start]


def test_section_70116_a_on_years_ending_after_december_31_dates_no_start():
    row = bound(
        E,
        "(1) Amendment.—A provision is amended by inserting “x”.\n"
        "(2) Repeal.—Another provision is repealed.\n" + E_LAST,
    )
    start = "2026-01-01"
    result = refused(
        period(E_LAST.split("—")[1], E),
        change("x", E),
        documents=[row],
        starts=(start,),
    )
    assert result == [start]


@pytest.mark.parametrize("options", [{"tier": "name"}, {"required": False}])
def test_name_only_and_optional_rows_date_no_start(section, options):
    assert refused(period(), change(), documents=[subsection(**options)]) == [START]
    for index in range(2):
        rows = section.copy()
        row = rows[index]
        rows[index] = bound(row.citation_path, row.body, **row.metadata, **options)
        assert section_refused(rows) == [START]


@pytest.mark.parametrize("unit", ["us/statute/42/25B/a", "us/statute/260/25B/a"])
def test_only_title_26_uses_the_taxable_year_sentence(unit):
    assert refused(period(), change(), unit=unit) == [START]


def test_the_subsection_metadata_date_controls_the_start():
    day = "2027-07-01"
    documents = [subsection(commencement_date=day)]
    assert refused(period(), change(), documents=documents) == [START]
    assert refused(documents=documents, starts=(day,)) == []


@pytest.mark.parametrize("index", [0, 1])
def test_the_metadata_date_on_either_row_controls_the_start(section, index):
    day = "2027-07-01"
    section[index].metadata["commencement_date"] = day
    assert section_refused(section) == [START]
    assert section_refused(section, start=day) == []


def test_a_dated_row_below_the_amendment_controls_the_start(section):
    amendment, commencement = section
    quotes = (
        period(commencement.body, commencement.citation_path),
        change("are not eligible aliens", amendment.citation_path),
    )
    below = bound(f"{B}/1", "A paragraph.", commencement_date="2027-07-01")
    assert refused(*quotes, documents=section, unit=TARGET) == []
    assert refused(*quotes, documents=[*section, below], unit=TARGET) == [START]


def test_a_subsection_cannot_date_the_whole_section(section):
    amendment, commencement = section
    body = f"{FIRST}\n(2) Effective date.—{SECTION}"
    assert section_refused([amendment, bound(C, SECTION)]) == []
    assert section_refused([amendment, bound(C, body)], quote=SECTION) == [START]


def test_the_message_names_the_taxable_year_example():
    day = date(2026, 7, 17)
    message = available_start_bases_text(
        StartDateEvidence(day, day, amendment_context=True), SOURCE
    )
    assert f'"{SECTION}" for a start on January 1, 2027 of a rule of 26 U.S.C.' in message


def test_two_hundred_paragraphs_without_a_match_stay_fast():
    body = FIRST + ("\n" + SECOND) * 199
    began = time.perf_counter()
    assert refused(period(), change(), documents=[subsection(body)]) == [START]
    assert time.perf_counter() - began < 10
