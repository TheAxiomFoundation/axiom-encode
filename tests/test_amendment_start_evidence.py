"""Starts of a unit whose run binds amendment documents (#2212).

The case is an Arizona manual block that a change notice amends: the notice
and two pages of another section of the same manual state the dates. Before,
such a unit accepted every start but the scaffold. The texts are shortened.
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness.amendment_start_evidence import (
    BUDGET_MONTH_PUBLISHERS,
    amendment_starts,
    prints_commencement,
    prints_effective_date,
)
from axiom_encode.harness.start_date_evidence import (
    CHECK_START_WITHOUT_BASIS,
    MetadataStartDates,
    StartDateEvidence,
    date_silent_start_issues,
)

ROOT = "us-zz/manual/agency"
UNIT = f"{ROOT}/part5/categorical-eligibility/block-4"
NOTICE = f"{ROOT}/archive/whats-changed/document-1"
OLD_PAGE = f"{ROOT}/part6/old-standard/block-1"
NEW_PAGE = f"{ROOT}/part6/new-standard/block-1"
SOURCE = "Gross income does not exceed 200% of the current poverty level."
TEXTS = {
    NOTICE: (
        "Change: Units\n\nThe manual has been updated as of 03/23/2026. Effective "
        "01/23/2026, the two units have merged.\n\nChange: Eligibility EFFECTIVE "
        "DATE: For the benefit month of 03/2026 and ongoing the limit has changed "
        "from 185% to 200%.\n\nPart 5 (Updated as of 03/23/2026; Effective "
        "03/01/2026)"
    ),
    OLD_PAGE: (
        "Previous Years\n\nEffective 10/01/2025\n\nThe maximum income (185%) may "
        "not exceed the following amounts:"
    ),
    NEW_PAGE: (
        "200% of the level is used for:\n\n\u25cf Effective 03/01/2026, the maximum "
        "income of eligible units.\n\n\u25cf Effective 10/01/2025, determining the "
        "overpayment compromise.\n\nThe limit is no longer effective 06/30/2024."
    ),
    "us-zz/manual/other-agency/page-1": "Effective 07/01/2025, the limit applies.",
    "us-zz/policy/agency/page-1": "Effective 07/01/2025, the limit applies.",
}
WITHOUT = CHECK_START_WITHOUT_BASIS.id


def bound(
    *,
    required: bool = True,
    tier: str = "structured",
    path: str = NOTICE,
    body: str = TEXTS[NOTICE],
    **metadata,
) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            citation_path=path,
            body=body,
            metadata=metadata,
            required_for_target=required,
            match_tier=tier,
        )
    ]


def refused(
    *versions: tuple[str, str | None, str | None],
    documents=None,
    page_text=TEXTS.get,
    paths: tuple[str | None, ...] | None = None,
    kind: str = "effective_period",
    source_text: str = SOURCE,
) -> list[str]:
    """The refused starts of a rule with (start, cited page, quote) versions."""

    atoms = [
        {
            "path": paths[index] if paths else f"versions[{index}].effective_from",
            "kind": kind,
            "source": {"corpus_citation_path": page, "excerpt": quote},
        }
        for index, (_start, page, quote) in enumerate(versions)
        if page is not None
    ]
    payload = {
        "format": "rulespec/v1",
        "rules": [
            {
                "name": "limit_rate",
                "kind": "parameter",
                "dtype": "Rate",
                "metadata": {"proof": {"atoms": atoms}},
                "versions": [
                    {"effective_from": start, "formula": "2"}
                    for start, _page, _quote in versions
                ],
            }
        ],
    }
    day = date(2026, 7, 17)
    issues = date_silent_start_issues(
        payload,
        source_text,
        corpus_citation_path=UNIT,
        evidence=StartDateEvidence(
            source_as_of=day,
            expression_date=day,
            basis_rule=True,
            stated_metadata=MetadataStartDates(),
            unit_citation_paths=(UNIT,),
            amendment_context=True,
            amendment_starts=amendment_starts(
                bound() if documents is None else documents, {}, page_text
            ),
        ),
        raw_content=yaml.safe_dump(payload, sort_keys=False),
    )
    assert {issue.check for issue in issues} <= {WITHOUT}
    return [issue.found for issue in issues]


OLD = ("2025-10-01", OLD_PAGE, "Effective 10/01/2025")
NEW = ("2026-03-01", NEW_PAGE, "Effective 03/01/2026, the maximum income")


def test_the_dates_that_the_pages_of_the_manual_state_pass():
    # Another section of the same manual ("part6") counts.
    assert refused(OLD, NEW) == []


@pytest.mark.parametrize(
    "quote",
    [
        "(Updated as of 03/23/2026; Effective 03/01/2026)",
        "EFFECTIVE DATE: For the benefit month of 03/2026 and ongoing",
        "For the benefit month of 03/2026 and ongoing",
    ],
)
def test_the_notice_dates_a_start_also_by_a_printed_month(quote):
    assert refused(("2026-03-01", NOTICE, quote)) == []


def test_the_wrong_start_of_the_real_case_is_refused():
    # A day that nothing prints: without a proof, and with the proof of
    # another day.
    assert refused(("2025-07-01", None, None), NEW) == ["2025-07-01"]
    assert refused(("2025-07-01", OLD_PAGE, "Effective 10/01/2025"), NEW) == [
        "2025-07-01"
    ]


def test_a_right_date_needs_its_proof():
    assert refused(("2026-03-01", None, None)) == ["2026-03-01"]
    assert refused(("2026-03-01", NOTICE, "the limit has changed")) == ["2026-03-01"]
    assert refused(NEW, kind="parameter") == ["2026-03-01"]


@pytest.mark.parametrize(
    ("start", "page", "quote"),
    [
        # The date of the notice, not of the change.
        ("2026-03-23", NOTICE, "The manual has been updated as of 03/23/2026."),
        # Another agency's manual, and another document class.
        ("2025-07-01", "us-zz/manual/other-agency/page-1", "Effective 07/01/2025"),
        ("2025-07-01", "us-zz/policy/agency/page-1", "Effective 07/01/2025"),
        # A page that the release does not have, and a quote that the page
        # does not print.
        ("2025-07-01", f"{ROOT}/part6/missing", "Effective 07/01/2025"),
        ("2025-07-01", OLD_PAGE, "Effective 07/01/2025"),
        # An end, also when the quote cuts "no longer" away.
        ("2024-06-30", NEW_PAGE, "The limit is no longer effective 06/30/2024."),
        ("2024-06-30", NEW_PAGE, "effective 06/30/2024."),
        ("2024-06-30", NEW_PAGE, "Effective 06/30/2024."),
        # No day of the calendar.
        ("2025-13-01", OLD_PAGE, "Effective 10/01/2025"),
        ("20251001", OLD_PAGE, "Effective 10/01/2025"),
        ("0001-01-01", NOTICE, "Effective 03/01/2026"),
    ],
)
def test_a_proof_that_states_no_start_for_the_unit_is_refused(start, page, quote):
    assert refused((start, page, quote)) == [start]


def test_a_proof_supports_its_own_version_only():
    first, second = "versions[0].effective_from", "versions[1].effective_from"
    # Both proofs name the first version.
    assert refused(OLD, NEW, paths=(first, first)) == ["2026-03-01"]
    assert refused(OLD, NEW, paths=(second, first)) == ["2025-10-01", "2026-03-01"]
    # A proof without an index: one version only.
    assert refused(NEW, paths=("effective_from",)) == []
    assert refused(OLD, NEW, paths=("effective_from", second)) == ["2025-10-01"]
    # The proof of an end is no proof of the start.
    for path in ("versions[0].effective_to", "versions[0].to"):
        assert refused(NEW, paths=(path,)) == ["2026-03-01"]


def test_the_commencement_date_of_a_bound_document_passes():
    documents = bound(commencement_date="2025-07-01")
    assert refused(("2025-07-01", None, None), documents=documents) == []
    assert refused(("2025-07-02", None, None), documents=documents) == ["2025-07-02"]
    for bad in ("2025", "20250701", "2025-13-01", None, 2025):
        documents = bound(commencement_date=bad)
        assert refused(("2025-07-01", None, None), documents=documents) == [
            "2025-07-01"
        ]


def test_the_commencement_date_of_another_provision_does_not_count():
    start = ("2025-07-01", None, None)
    for documents in (
        bound(required=False, commencement_date="2025-07-01"),
        bound(tier="name", commencement_date="2025-07-01"),
    ):
        assert refused(start, documents=documents) == ["2025-07-01"]


def test_a_document_without_metadata_offers_its_text_only():
    documents = bound()
    documents[0].metadata = None
    assert refused(("2025-07-01", None, None), documents=documents) == ["2025-07-01"]
    notice = ("2026-03-01", NOTICE, "Effective 03/01/2026")
    assert refused(notice, documents=documents) == []


def test_each_act_keeps_the_commencement_date_of_its_metadata():
    # Section 1 of act 7 names section 2, which holds the date. Act 8 states its own.
    targets = {"amendment_targets": [UNIT]}
    seven = bound(path="us-zz/statute/act-7/section-1", **targets) + bound(
        path="us-zz/statute/act-7/section-2", commencement_date="2008-10-01"
    )
    eight = bound(
        path="us-zz/statute/act-8/section-1", commencement_date="2009-01-01", **targets
    )
    for documents in (seven + eight, eight + seven):
        for start in ("2008-10-01", "2009-01-01"):
            assert refused((start, None, None), documents=documents) == []
        assert refused(("2010-01-01", None, None), documents=documents) == [
            "2010-01-01"
        ]


def test_a_sentence_does_not_count_against_the_date_of_the_metadata():
    # Shaped like New Zealand's Act 2026/54, where section 2 states two days (the
    # later one for Part 2) and each section that amends has its day in its metadata.
    act = "nz/statute/act/public/2026/0054"
    sentence = "Section 15 comes into force on 1 April 2027."
    section = f"{act}/section/2"
    start = ("2027-04-01", section, sentence)
    amending = {
        "path": f"{act}/section/5",
        "commencement_citation_path": section,
    }
    stated = {"commencement_date": "2026-11-02"}
    commencement = {
        "path": section,
        "body": f"This Act comes into force on 2 November 2026. {sentence}",
    }
    undated = bound(**amending) + bound(**commencement)
    assert refused(start, documents=undated) == []
    whole = undated + bound(path=act, body=commencement["body"])
    assert refused((start[0], act, sentence), documents=whole) == []
    dated = bound(**amending, **stated) + bound(**commencement)
    for documents in (
        dated,
        dated[::-1],
        bound(**amending) + bound(**commencement, **stated),
        # The act as one document, which holds the section with the date.
        dated + bound(path=act, body=commencement["body"]),
    ):
        assert refused((start[0], act, sentence), documents=documents) == [start[0]]
        assert refused(start, documents=documents) == ["2027-04-01"]
        assert refused(("2026-11-02", None, None), documents=documents) == []
    # The date of another act, or of a document that is not required, says nothing.
    other = bound(path="nz/statute/act/public/2026/0001/section/1", **stated)
    for documents in (
        other + undated,
        undated + other,
        undated + bound(**amending, **stated, required=False),
    ):
        assert refused(start, documents=documents) == []


@pytest.mark.parametrize("day", [2, 17, 31])
def test_month_only_evidence_supports_only_the_first(day):
    quote = "Effective 03/2026"
    documents = bound(body=quote)
    start = f"2026-03-{day:02}"
    assert refused((start, NOTICE, quote), documents=documents) == [start]
    assert refused(("2026-03-01", NOTICE, quote), documents=documents) == []


def test_a_capture_day_that_no_snapshot_supports_has_no_basis():
    # The unit prints a date, so the capture day is no snapshot start. With
    # amendment documents the refusal is the ordinary one.
    assert refused(
        ("2026-07-17", None, None), source_text=SOURCE + " Adopted May 2, 2011."
    ) == ["2026-07-17"]


ACT = "de/statute/bgbl-2024-i-449/steuerfortentwicklungsgesetz/document-1"
GERMAN_FIRST = (
    "Dieses Gesetz tritt vorbehaltlich des Absatzes 2 am 1. Januar 2025 in Kraft"
)
GERMAN_SECOND = "Die Artikel 2, 4 und 6 treten am 1. Januar 2026 in Kraft"
GERMAN = f"Artikel 10\n\nInkrafttreten\n\n(1) {GERMAN_FIRST}.\n\n(2) {GERMAN_SECOND}."
DANISH = "Loven tr\u00e6der i kraft den 1. januar 2026."


def test_the_german_act_requires_a_named_subject_for_multiple_starts():
    act = bound(path=ACT, body=GERMAN)
    first = ("2025-01-01", ACT, GERMAN_FIRST + ".")
    second = ("2026-01-01", ACT, GERMAN_SECOND + ".")
    assert refused(first, second, documents=act) == ["2025-01-01"]
    # Its exception names another start, so the sentence alone dates nothing either.
    alone = bound(path=ACT, body=f"(1) {GERMAN_FIRST}.")
    assert refused(first, documents=alone) == ["2025-01-01"]
    # Each start needs its own sentence.
    assert refused(second, documents=act) == []
    assert refused(("2025-01-01", ACT, GERMAN_SECOND + "."), documents=act) == [
        "2025-01-01"
    ]


def test_the_act_as_the_corpus_stores_it_on_one_line():
    body = (
        "In \u00a7 14 wird \u201eQuartal 2025\u201c durch \u201edas erste Quartal 2026"
        " entrichtet.\u201c ersetzt. Artikel 10 Inkrafttreten "
        f"(1) {GERMAN_FIRST}. (2) {GERMAN_SECOND}. Das vorstehende Gesetz wird "
        "hiermit ausgefertigt."
    )
    for quote in (f"{GERMAN_SECOND}.", f"(2) {GERMAN_SECOND}."):
        start = ("2026-01-01", ACT, quote)
        assert refused(start, documents=bound(path=ACT, body=body)) == []
    cut = ("2026-01-01", ACT, GERMAN_SECOND.removeprefix("Die ") + ".")
    assert refused(cut, documents=bound(path=ACT, body=body)) == ["2026-01-01"]


def test_a_heading_after_a_quotation_opens_the_commencement():
    # As the stored act prints it: the quoted text ends with its own full stop.
    sentence = "Artikel 2 tritt am 1. Januar 2026 in Kraft."
    heading = "Artikel 10 Inkrafttreten (1) "
    body = f"\u00a7 16 wird: \u201eDas gilt f\u00fcr das erste Quartal.\u201c {heading}{sentence}"
    for quote in (sentence, f"(1) {sentence}", heading + sentence):
        start = ("2026-01-01", ACT, quote)
        assert refused(start, documents=bound(path=ACT, body=body)) == []


JAN = "This Act takes effect on 1 January 2026"
SECTION = "Section 3 takes effect on January 1, 2026."
ARTICLE = "Artikel 2 tritt am 1. Januar 2026 in Kraft"


@pytest.mark.parametrize(
    "body, quote",
    [
        (
            "In section 9, for ‘comes into force on 1 January 2026’ substitute ‘comes into force on 1 July 2026’.",
            None,
        ),
        ("Die Wörter «tritt am 1. Januar 2026 in Kraft» werden gestrichen.", None),
        (JAN + ", subject to the participation of all states.", None),
        (JAN + ", subject to party approval.", None),
        (JAN + " and applies to all claims.", None),
        (JAN + " and applies from that date.", None),
        (DANISH[:-1] + ", men har dog først virkning fra den 1. juli 2026.", None),
        (
            "Artikel 1 tritt am 1. Juli 2026 in Kraft. Artikel 2 tritt am 1. Januar 2026 in\nKraft.",
            "tritt am 1. Januar 2026 in\nKraft",
        ),
        (
            "Section 1 takes effect on 1 July 2026. Section 2 of this Act takes effect on 1 January 2026.",
            "of this Act takes effect on 1 January 2026",
        ),
        (
            f"Die Wörter „{ARTICLE}“ werden gestrichen. Artikel 4 tritt am 1. Januar 2026 in Kraft.",
            ARTICLE,
        ),
        (
            f"Die Wörter „{ARTICLE}.“ werden gestrichen. Artikel 4 tritt am 1. Januar 2026 in Kraft.",
            ARTICLE + ".",
        ),
        (
            "If "
            + "the council and " * 150
            + "the minister agree, this Act takes effect on 1 January 2026.",
            None,
        ),
        ("Artikel 1 tritt am 1. Juli 2026 in\nKraft. " + JAN + ".", JAN + "."),
        (JAN + ". Section 2 takes effect on 1 July 2026.", JAN + "."),
        (JAN + ".", JAN),
        (JAN + ".", "(1) " + JAN + "."),
        (JAN + ".", JAN + ". More text."),
        (JAN + " subject to section 9.", None),
        (JAN, JAN + "."),
        (JAN + ".", "Section 9 takes effect on 1 January 2026."),
        (f"«New text. {JAN}. More text.»", JAN + "."),
        (
            "Das Steuergesetz tritt am 1. Januar 2026 in Kraft; dieses Gesetz tritt am 1. Juli 2026 in Kraft.",
            None,
        ),
        # A full stop of an abbreviation starts no sentence.
        (
            "Oph\u00e6velsen af \u00a7 2, jf. \u00a7 1, nr. 3, tr\u00e6der i kraft den 1. januar 2026.",
            "\u00a7 1, nr. 3, tr\u00e6der i kraft den 1. januar 2026.",
        ),
        (
            "Ministeren kan bestemme, at reglerne i kap. 2, jf. \u00a7 5 tr\u00e6der i kraft den 1. januar 2026.",
            "\u00a7 5 tr\u00e6der i kraft den 1. januar 2026.",
        ),
        (
            "Die Aufhebung der Verordnung gem. \u00a7 5 tritt am 1. Januar 2026 in Kraft.",
            "\u00a7 5 tritt am 1. Januar 2026 in Kraft.",
        ),
        (f"The repeal of 42 U.S.C. {SECTION}", SECTION),
        (f"The repeal of 42 U.S.C.\n\n{SECTION}", SECTION),
        (f"Subject to subsec. (2) {SECTION}", f"(2) {SECTION}"),
        (f"On the Effective Date {SECTION}", SECTION),
        # Any further text can start a provision on another day.
        (JAN + ". Section 9 commences on 1 July 2026.", JAN + "."),
        (JAN + ". Section 9 is effective July 1, 2026.", JAN + "."),
        (JAN + ". Section 9 comes into operation on 1 July 2026.", JAN + "."),
        (JAN + ". Section 9 enters into force on 1 July 2026.", JAN + "."),
        (JAN + ". Section 9 applies from 1 July 2026.", JAN + "."),
        (DANISH + " Stk. 2. \u00a7 3 har virkning fra den 1. juli 2026.", DANISH),
        ("Rates rise in 2025. " + JAN + ".", JAN + "."),
        # A number that is cut names another heading or paragraph.
        (f"Section 12. Commencement. {SECTION}", f"2. Commencement. {SECTION}"),
        (f"Section 12. Commencement. {SECTION}", f"12. Commencement. {SECTION}"),
        (f"Section 12. Commencement. {SECTION}", f"Commencement. {SECTION}"),
        (f"Section 12. {SECTION}", f"2. {SECTION}"),
        (f"It ended in 2025. (12) {SECTION}", f"2) {SECTION}"),
        # Something stands directly after the full stop, or inside the subject.
        (f"{SECTION}4 If the council agrees.", SECTION),
        (f"Section\u201c 2 to\u201d {SECTION.removeprefix('Section ')}", SECTION),
        # A quotation whose marks don't tell where it ends.
        (
            'Section 9 is amended to read:\n"(a) The credit is $500.\n'
            f'"(b) It ends in 2025. {SECTION}\n"(c) No carryover."',
            SECTION,
        ),
        (f"Add ,,\u00a7 1 gilt bis 2025. {SECTION} Mehr.''", SECTION),
        (f"Add ``It ends in 2025. {SECTION} More.''", SECTION),
        (
            f"Add \u2018The employers\u2019 share ends in 2025. {SECTION} More.\u2019",
            SECTION,
        ),
        (f"Add \u201cIt ends in 2025. {SECTION}", SECTION),
        (f"It ends in 2025. {SECTION} More.\u201d Add \u201cnew\u201d.", SECTION),
        (
            f"\u00e6ndres 12\u00ab til: \u00bb24 fra 2025. {SECTION} Mere.\u00ab",
            SECTION,
        ),
    ],
)
def test_only_the_complete_commencement_at_the_quoted_place_counts(body, quote):
    act = bound(path=ACT, body=body)
    assert refused(("2026-01-01", ACT, quote or body), documents=act) == ["2026-01-01"]


@pytest.mark.parametrize(
    "mark",
    # What Unicode names a quotation mark, but for the four pairs that are read.
    [
        *'"\u2018\u201a\u201b\u201d\u201f\u2039\u203a\u275b\u275c\u275d\u275e\u275f\u2760\u276e\u276f\u2e42'
    ]
    + [*"\u301d\u301e\u301f\uff02\U0001f676\U0001f677\U0001f678"]
    # Other signs that stand for one, and an apostrophe outside a word.
    + [*"`\u00b4\u2032\u2033\u300c\u300d\u300e\u300f\uff07", ",,", "'", "\u2019"],
)
def test_a_document_with_an_unclear_mark_is_not_read(mark):
    start = ("2026-01-01", ACT, SECTION)
    body = f"Add %It ends in 2025. {SECTION} More."
    assert refused(start, documents=bound(path=ACT, body=body.replace("%", ""))) == []
    marked = body.replace("%", mark)
    assert refused(start, documents=bound(path=ACT, body=marked)) == ["2026-01-01"]


def test_an_apostrophe_inside_a_word_is_no_quotation_mark():
    body = (
        f"The employer\u2019s share ends in 2025. The state's too, in 2025. {SECTION}"
    )
    start = ("2026-01-01", ACT, SECTION)
    assert refused(start, documents=bound(path=ACT, body=body)) == []


@pytest.mark.parametrize(
    "left,right",
    [
        ("\u201c", "\u201d"),
        ("\u00ab", "\u00bb"),
        ("\u00bb", "\u00ab"),
        ("\u201e", "\u201c"),
    ],
)
def test_a_sentence_counts_after_a_quotation_and_never_inside_it(left, right):
    quoted = f"{left}It ends in 2025. {SECTION} More text.{right}"
    start = ("2026-01-01", ACT, SECTION)
    assert refused(start, documents=bound(path=ACT, body=quoted)) == ["2026-01-01"]
    body = f"Add {quoted} The old rule ended in 2025. {SECTION}"
    assert refused(start, documents=bound(path=ACT, body=body)) == []


def test_the_paragraph_label_may_be_included_and_spacing_may_differ():
    quote = "(2) " + ARTICLE + "."
    body = "Artikel 1 tritt am 1. Juli 2026 in Kraft. " + quote.replace(
        "in Kraft", "in\nKraft"
    )
    assert (
        refused(("2026-01-01", ACT, quote), documents=bound(path=ACT, body=body)) == []
    )


def test_named_sentence_also_printed_in_quotes_counts_at_its_own_place():
    body = f"«{ARTICLE}.» galt bis 2025. (2) {ARTICLE}."
    assert (
        refused(
            ("2026-01-01", ACT, ARTICLE + "."), documents=bound(path=ACT, body=body)
        )
        == []
    )


def test_the_danish_commencement_section_dates_the_start():
    # LOV nr. 674 of 2025: the section is a row of its own, and holds no more.
    path = "dk/statute/lov-674-2025/aendringslov/ikraftcentreretparagraf-2"
    sentence = "Loven tr\u00e6der i kraft den 1. juli 2025."
    section = bound(path=path, body=f"\u00a7 2 {sentence}")
    for quote in (sentence, f"\u00a7 2 {sentence}"):
        assert refused(("2025-07-01", path, quote), documents=section) == []
        assert refused(("2026-07-01", path, quote), documents=section) == ["2026-07-01"]


@pytest.mark.parametrize(
    ("start", "day", "rest"),
    [
        # LOV nr. 1642 of 2025, section 10, and LOV nr. 303 of 2026, section 11
        # (shortened): the next paragraph sets another first year or day.
        (
            "2026-01-01",
            "\u00a7 10 Stk. 1. Loven tr\u00e6der i kraft den 1. januar 2026.",
            "Stk. 2. \u00a7 3, nr. 1 og 2, har virkning fra og med indkomst\u00e5ret 2026.",
        ),
        (
            "2026-03-01",
            "\u00a7 11 Stk. 1. Loven tr\u00e6der i kraft den 1. marts 2026.",
            "Stk. 2. \u00a7 1, nr. 12-16 og 18, og \u00a7\u00a7 5-10 finder ikke anvendelse for "
            "forhold beg\u00e5et f\u00f8r lovens ikrafttr\u00e6den. For s\u00e5danne forhold finder de "
            "hidtil g\u00e6ldende regler anvendelse.",
        ),
    ],
)
def test_a_danish_section_with_a_second_paragraph_dates_no_start(start, day, rest):
    path = "dk/statute/lov-1642-2025/aendring/ikraftcentreretparagraf-10"
    section = bound(path=path, body=f"{day} {rest}")
    sentence = day[day.index("Loven") :]
    for quote in (sentence, f"Stk. 1. {sentence}", day, f"{day} {rest}"):
        assert refused((start, path, quote), documents=section) == [start]


def test_a_danish_paragraph_that_names_its_provision_dates_the_start():
    # LOV nr. 1703 of 2024, section 21: each paragraph starts other provisions.
    path = "dk/statute/lov-1703-2024/aendringslov/ikraftcentreretparagraf-21"
    body = (
        "\u00a7 21 Ikrafttr\u00e6den m.v. Stk. 1. \u00a7 3, nr. 3, og \u00a7 5 tr\u00e6der i kraft den "
        "31. december 2024. Stk. 2. \u00a7 6 tr\u00e6der i kraft den 1. januar 2025. Stk. 3. "
        "\u00a7\u00a7 1 og 2, \u00a7 3, nr. 2, og \u00a7\u00a7 4 og 7-20 tr\u00e6der i kraft den 1. juli 2025."
    )
    section = bound(path=path, body=body)
    second = "\u00a7 6 tr\u00e6der i kraft den 1. januar 2025."
    for quote in (second, f"Stk. 2. {second}"):
        assert refused(("2025-01-01", path, quote), documents=section) == []
    # Only the end of a longer subject stands before the verb.
    for start, quote in (
        ("2024-12-31", "\u00a7 5 tr\u00e6der i kraft den 31. december 2024."),
        ("2025-07-01", "7-20 tr\u00e6der i kraft den 1. juli 2025."),
    ):
        assert refused((start, path, quote), documents=section) == [start]


GERMAN_JAN = "Dieses Gesetz tritt am 1. Januar 2026 in Kraft."


@pytest.mark.parametrize(
    ("before", "heading", "sentence"),
    [
        ("", "Commencement\n\n", JAN + "."),
        ("", "2 Commencement\n", JAN + "."),
        ("", "SEC. 5. EFFECTIVE DATE.\n\n", JAN + "."),
        ("", "Artikel 10\nInkrafttreten\n", GERMAN_JAN),
        ("Rates rise.\n\n", "Artikel 10\n\nInkrafttreten\n\n(1) ", ARTICLE + "."),
    ],
)
def test_the_sentence_under_its_heading_dates_the_start(before, heading, sentence):
    act = bound(path=ACT, body=before + heading + sentence)
    for quote in (sentence, heading + sentence):
        assert refused(("2026-01-01", ACT, quote), documents=act) == []


def test_a_quote_names_what_starts_when_the_act_has_several_starts():
    article = "Artikel 3 Nummer 2 tritt am 1. Januar 2026 in Kraft"
    act = bound(
        path=ACT,
        body=f"Dieses Gesetz tritt am Tag nach der Verk\u00fcndung in Kraft.\n\n{article}.",
    )
    bare = "tritt am 1. Januar 2026 in Kraft"
    assert refused(("2026-01-01", ACT, bare), documents=act) == ["2026-01-01"]
    assert refused(("2026-01-01", ACT, article + "."), documents=act) == []
    # Even a single start needs its subject.
    single = bound(path=ACT, body=f"{article}.")
    assert refused(("2026-01-01", ACT, bare), documents=single) == ["2026-01-01"]


def test_only_a_document_that_is_required_for_the_unit_commences_it():
    start = ("2026-01-01", ACT, GERMAN_SECOND + ".")
    for document in (
        bound(path=ACT, body=GERMAN, required=False),
        bound(path=ACT, body=GERMAN, tier="name"),
        bound(path=ACT, body="Artikel 10"),
    ):
        assert refused(start, documents=document) == ["2026-01-01"]
    # A manual page that is not bound.
    page = {OLD_PAGE: "The rule takes effect on January 1, 2026."}
    quote = page[OLD_PAGE]
    assert refused(("2026-01-01", OLD_PAGE, quote), page_text=page.get) == [
        "2026-01-01"
    ]


@pytest.mark.parametrize(
    ("body", "quote"),
    [
        # The quote cuts away what takes the date away.
        (
            "\u00a7 5 tritt am 1. Januar 2026 in Kraft, wenn der Bundesrat zustimmt.",
            "\u00a7 5 tritt am 1. Januar 2026 in Kraft",
        ),
        (
            "Hvis afgiften falder, og loven tr\u00e6der i kraft den 1. januar 2026.",
            "loven tr\u00e6der i kraft den 1. januar 2026",
        ),
        # Only another paragraph sets the day.
        (
            "(1) Dieses Gesetz tritt an dem in Absatz 2 bestimmten Tag in Kraft."
            "\n\n(2) Der Tag nach Absatz 1 ist der 1. Januar 2026.",
            "Der Tag nach Absatz 1 ist der 1. Januar 2026.",
        ),
    ],
)
def test_a_conditional_or_moved_date_supports_no_start(body, quote):
    act = bound(path=ACT, body=body)
    assert refused(("2026-01-01", ACT, quote), documents=act) == ["2026-01-01"]


@pytest.mark.parametrize(
    "text",
    [
        "Dieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Section 9 comes into force on 1 March 2026.",
        "Paragraph 2 takes effect on March 1, 2026.",
        "§ 2 tritt am 1. März 2026 in Kraft.",
        "Absatz 3 tritt am 1. März 2026 in Kraft.",
        "Loven træder i kraft den 1. marts 2026.",
        "Artikel 1 tritt am 1. Juli 2026 in Kraft. Artikel 2 tritt am 1. März 2026 in\nKraft.",
        # The umlaut as two characters.
        "Dieses Gesetz tritt am 1. Ma\u0308rz 2026 in Kraft.",
        "Dieses Gesetz tritt\nam 1. M\u00e4rz\n2026 in Kraft.",
        "\u00a7 1, nr. 3, tr\u00e6der i kraft den 1. marts 2026.",
        "This Act comes into force on 1 March 2026.",
        "This Act takes effect on 2026-03-01.",
        "Artikel 3 Nr. 2 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Loven tr\u00e6der i kraft den 1. juli 2026. Stk. 2. \u00a7 3 tr\u00e6der i kraft den 1. marts 2026.",
        "Sections 2 and 3 come into force on the 1st day of March 2026.",
    ],
)
def test_the_commencement_forms_that_are_read(text):
    assert prints_commencement(text, date(2026, 3, 1))
    assert not prints_commencement(text, date(2026, 1, 3))
    assert not prints_commencement(text, date(2025, 3, 1))


@pytest.mark.parametrize(
    "text",
    [
        # A named exception, and other text beside a sentence about the whole act.
        "This Act takes effect subject to section 9 on March 1, 2026.",
        "(1) This Act takes effect on 2026-03-01.",
        "Artikel 3 Nr. 2 tritt abweichend von Absatz 1 Satz 2 am 1. M\u00e4rz 2026 in Kraft.",
        "Artikel 3 tritt mit Ausnahme der Nummern 1 bis 3, 5 und 7a am 1. M\u00e4rz 2026 "
        "in Kraft.",
        "If a claim is late, it fails. This Act comes into force on 1 March 2026.",
        "Dieses Gesetz tritt vorbehaltlich des \u00a7 5 am 1. M\u00e4rz 2026 in Kraft.",
        "Dieses Gesetz tritt, vorbehaltlich des Absatzes 2, am 1. M\u00e4rz 2026 in Kraft.",
        "Dieses Gesetz tritt mit Ausnahme von Artikel 1 Nummer 3 Buchstabe a am 1. M\u00e4rz 2026 in Kraft.",
        "In \u00a7 9 wird \u201ealt\u201c durch \u201eneu\u201c ersetzt. Dieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Loven tr\u00e6der i kraft den 1. marts 2026. Loven har virkning fra indkomst\u00e5ret 2027.",
        # Compound statements and subjects outside the closed forms.
        "This Act takes effect subject to party approval on 1 March 2026.",
        "This Act takes effect subject to section on 1 March 2026.",
        "Dieses Gesetz tritt vorbehaltlich des Absatzes am 1. März 2026 in Kraft.",
        "This Act takes effect on 1 March 2026, more text.",
        "treten am 1. M\u00e4rz 2026 in Kraft",
        "Dieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft und am 31. Dezember 2027 "
        "au\u00dfer Kraft.",
        "Artikel 3 tritt abweichend von den Abs\u00e4tzen 1 und 2 am 1. M\u00e4rz 2026 "
        "in Kraft.",
        "Vorschriften, die nicht in Absatz 2 stehen, treten am 1. M\u00e4rz 2026 in Kraft.",
        "Loven tr\u00e6der i kraft den 1. marts 2026, jf. dog stk. 2.",
        "Section 4 takes effect on March 1, 2026, subject to section 9.",
        "Commencement and repeal\nThis Act comes into force on 1 March 2026.",
        "Inkrafttreten, Aufhebung\nDieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft.",
        "The Social Security (Amendment and Revocation) Regulations 2025 come into force on 1st March 2026.",
        "The Termination Payments Regulations 2025 come into force on 1st March 2026.",
        "Lovens \u00a7 1, nr. 1, og oph\u00e6velsen af \u00a7 2 tr\u00e6der i kraft den 1. marts 2026.",
        "Das Gesetz tritt am 1. M\u00e4rz 2026 in Kraft, soweit in Absatz 2 nichts anderes bestimmt ist.",
        "Loven tr\u00e6der i kraft den 1. marts 2026, medmindre andet f\xf8lger af stk. 2.",
        "This Act takes effect on March 1, 2026, unless otherwise provided.",
        "This Act comes into force on 1 March 2026 or, for section 4, on 1 July 2026.",
        "No. 12 of 2025 takes effect on March 1, 2026.",
        "Sections 1 and 2 take effect upon enactment; and section 3 takes effect on March 1, 2026.",
        "Upon its passage, sections 1 to 3 take effect; section 4 takes effect on March 1, 2026.",
        "Die \u00c4nderung in \u00a7 32, soweit sie den Freibetrag betrifft, tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Dieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft, soweit sich aus Absatz 2 nichts Abweichendes ergibt.",
        "Subject to section 9, this Act comes into force on 1 March 2026.",
        "Section 2 and the repeal of section 4 take effect on March 1, 2026.",
        "Das Gesetz \u201eKinderzeit\u201c tritt am 1. M\u00e4rz 2026 in Kraft.",
        # An end, a negation, a limit.
        "Dieses Gesetz tritt am 1. M\u00e4rz 2026 au\u00dfer Kraft.",
        "Dieses Gesetz tritt am 1. Mai 2025 in Kraft und am 1. M\u00e4rz 2026 au\u00dfer Kraft.",
        "Dieses Gesetz tritt nicht am 1. M\u00e4rz 2026 in Kraft.",
        "Dieses Gesetz tritt fr\u00fchestens am 1. M\u00e4rz 2026 in Kraft.",
        "Keine Vorschrift tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Die Aufhebung des \u00a7 3 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Loven tr\u00e6der ikke i kraft den 1. marts 2026.",
        "Det er besluttet, at loven ikke tr\u00e6der i kraft den 1. marts 2026.",
        "Loven tr\u00e6der tidligst i kraft den 1. marts 2026.",
        "Ingen del af loven tr\u00e6der i kraft den 1. marts 2026.",
        "Oph\u00e6velsen af \u00a7 3 tr\u00e6der i kraft den 1. marts 2026.",
        "No part of this Act comes into force on 1 March 2026.",
        "Section 4 no longer comes into force on 1 March 2026.",
        "Section 4 no longer\n\ncomes into force on 1 March 2026.",
        "The repeal of section 4 takes effect on 1 March 2026.",
        # A condition.
        "Dieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft, sofern der Rat zustimmt.",
        "Tritt dieses Gesetz am 1. M\u00e4rz 2026 in Kraft, so gilt Absatz 3.",
        "Hvis \u00a7 3, nr. 2, tr\u00e6der i kraft den 1. marts 2026, bortfalder stk. 4.",
        "Loven tr\u00e6der i kraft den 1. marts 2026, hvis EU godkender den.",
        "If section 4 takes effect on 1 March 2026, section 5 lapses.",
        "The Act comes into force on 1 March 2026 or on assent, whichever is later.",
        "The Act comes into force on 1 March 2026 and the day of assent, whichever is "
        "later.",
        "The Act comes into force on 1 March 2026 unless revoked.",
        "The Act comes into force on 1 March 2026 or on a later day set by order.",
        "Artikel 3 tritt am 1. M\u00e4rz 2026 in Kraft, jedoch nur, wenn die Kommission zustimmt.",
        "Artikel 3 tritt am 1. M\u00e4rz 2026 in Kraft, vorausgesetzt der Rat stimmt zu.",
        "Artikel 3 tritt am 1. M\u00e4rz 2026 in Kraft, vorbehaltlich der Genehmigung durch die Kommission.",
        "Artikel 3 tritt am 1. M\u00e4rz 2026 in Kraft, fr\u00fchestens jedoch am Tag nach der Verk\u00fcndung.",
        "Artikel 3 tritt am 1. M\u00e4rz 2026 in Kraft (wenn die Kommission zustimmt).",
        "Loven tr\u00e6der i kraft den 1. marts 2026, forudsat at Kommissionen godkender.",
        "Loven tr\u00e6der i kraft den 1. marts 2026, dog tidligst dagen efter.",
        "This Act takes effect on March 1, 2026 (if approved).",
        "This Act takes effect on March 1, 2026, contingent on approval.",
        "This Act takes effect on March 1, 2026, when the waiver is approved.",
        "This Act takes effect on March 1, 2026, as long as approved.",
        "This Act takes effect on March 1, 2026, subject to appropriation.",
        "Falls die Kommission zustimmt, gilt Folgendes: Artikel 2 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Upon approval by CMS, this section takes effect on March 1, 2026.",
        "When approved, this section takes effect on March 1, 2026.",
        "Provided that the Secretary approves, this Act takes effect on March 1, 2026.",
        "In the event that Congress acts, this Act takes effect on March 1, 2026.",
        "Ministeren fasts\u00e6tter, om loven tr\u00e6der i kraft den 1. marts 2026.",
        "If the U.S. Secretary approves the waiver, this Act takes effect on March 1, 2026.",
        "If the following are met: (a) approval; (b) funding, this Act takes effect on March 1, 2026.",
        "(1) No provision of this Act comes into force on 1 March 2026.",
        "Keines der Gesetze tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Weder Artikel 1 noch Artikel 2 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Hverken \u00a7 1 eller \u00a7 2 tr\u00e6der i kraft den 1. marts 2026.",
        "Section 3 doesn't take effect on March 1, 2026.",
        "Section 3 would have come into force on 1 March 2026.",
        "The abolition of the benefit takes effect on March 1, 2026.",
        "The repeal takes effect on March 1, 2026.",
        "Sofern der Rat zustimmt, gilt: Artikel 2 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Wenn der Rat zustimmt, gilt: Artikel 2 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "The repeals made by section 3 take effect on March 1, 2026.",
        "In \u00a7 9 wird die Angabe \u201etritt am 1. M\u00e4rz 2026 in Kraft\u201c durch die Angabe \u201etritt am 1. Juli 2026 in Kraft\u201c ersetzt. Dieses Gesetz tritt am Tag nach der Verk\u00fcndung in Kraft.",
        "Die Wörter \u201etritt am 1. M\u00e4rz 2026 in Kraft\u201c werden gestrichen.",
        "I lov nr. 5 \u00e6ndres \u00bbtr\u00e6der i kraft den 1. marts 2026\u00ab til: \u00bbtr\u00e6der i kraft den 1. juli 2026\u00ab.",
        "In section 9, for \u201ccomes into force on 1 March 2026\u201d substitute \u201ccomes into force on 1 July 2026\u201d.",
        'In section 9, strike "takes effect on March 1, 2026" and insert "takes effect on July 1, 2026".',
        "Es wird angef\u00fcgt: \u201e\u00a7 9\n\n(1) Dieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft.\u201c",
        "Loven tr\u00e6der i kraft samtidig med lov om skat, der tr\u00e6der i kraft den 1. marts 2026.",
        "Loven g\u00e6lder sammen med den lov, som tr\u00e6der i kraft den 1. marts 2026.",
        "This Act comes into force on the day on which the Tax Act comes into force on 1 March 2026.",
        "This Act replaces the Tax Act, which comes into force on 1 March 2026.",
        "The old rate applies until section 4 comes into force on 1 March 2026.",
        "Loven tr\u00e6der i kraft den 1. marts 2026 og har virkning fra og med indkomst\u00e5ret 2027.",
        "Loven tr\u00e6der i kraft den 1. marts 2026, men har f\u00f8rst virkning fra den 1. juli 2026.",
        "Loven tr\u00e6der i kraft den 1. marts 2026 og finder anvendelse fra den 1. juli 2026.",
        "Dieses Gesetz tritt am 1. M\u00e4rz 2026 in Kraft und ist erstmals ab dem 1. Juli 2026 anzuwenden.",
        "This Act comes into force on 1 March 2026 and applies to tax years beginning in 2027.",
        "Sobald der Rat zustimmt, tritt am 1. M\u00e4rz 2026 in Kraft: Artikel 2.",
        "Es sei denn, der Rat widerspricht, treten am 1. M\u00e4rz 2026 in Kraft: Artikel 2.",
        "Ministeren kan bestemme, at loven tr\u00e6der i kraft den 1. marts 2026.",
        "Ministeren kan fasts\u00e6tte, at loven tr\u00e6der i kraft den 1. marts 2026.",
        "Die Streichung des \u00a7 3 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Der Wegfall des Zuschlags tritt am 1. M\u00e4rz 2026 in Kraft.",
        "The repeal by this Act of section 4 takes effect on March 1, 2026.",
        "Die Aufhebung tritt am 1. M\u00e4rz 2026 in Kraft.",
        "Oph\u00e6velsen tr\u00e6der i kraft den 1. marts 2026.",
        "Subject to federal approval, this section takes effect on March 1, 2026.",
        "Vorbehaltlich der Zustimmung der Kommission: Artikel 2 tritt am 1. M\u00e4rz 2026 in Kraft.",
        "This Act takes effect on March 1, 2026, after approval by CMS.",
        "This Act takes effect on March 1, 2026, pending federal approval.",
        "Das Gesetz tritt am 1. M\u00e4rz 2026 in Kraft, nicht aber vor dem Tag der Verk\u00fcndung.",
        "(2)(a) No provision of Part 2 comes into force on 1 March 2026.",
        "\u00a7 5 Keine Vorschrift tritt am 1. M\u00e4rz 2026 in Kraft.",
        # The date belongs to another verb or to no verb.
        "Dieses Gesetz tritt am Tag nach der Verk\u00fcndung in Kraft. Am 1. M\u00e4rz 2026 "
        "endet die Frist.",
        "Dieses Gesetz tritt vorbehaltlich der am 1. M\u00e4rz 2026 erlassenen Verordnung "
        "am 1. Mai 2026 in Kraft.",
        "Das Gesetz vom 1. M\u00e4rz 2026 tritt am Tag nach der Verk\u00fcndung in Kraft.",
        "Der Verein tritt am 1. M\u00e4rz 2026 in Kraftverhandlungen ein.",
        "Loven tr\u00e6der i kraft dagen efter den 1. marts 2026.",
        "Loven af 1. marts 2026 tr\u00e6der i kraft den 1. maj 2026.",
        "This Act comes into force on the day after 1 March 2026.",
        "This Act of 1 March 2026 comes into force on assent.",
        # The order of a numeric date differs between countries.
        "This Act comes into force on 03/01/2026.",
        "1. M\u00e4rz 2026",
    ],
)
def test_the_commencement_forms_that_are_not_read(text):
    assert not prints_commencement(text, date(2026, 3, 1))


@pytest.mark.parametrize(
    ("day", "right", "wrong"),
    [
        (1, "st", "th"),
        (2, "nd", "th"),
        (3, "rd", "th"),
        (4, "th", "st"),
        (11, "th", "st"),
        (12, "th", "nd"),
        (13, "th", "rd"),
        (21, "st", "th"),
        (22, "nd", "th"),
        (23, "rd", "th"),
    ],
)
def test_the_ordinal_of_the_day(day, right, wrong):
    value = date(2026, 1, day)
    for text in ("the {} day of January 2026", "{} January 2026", "January {}, 2026"):
        sentence = f"Section 9 comes into force on {text}."
        assert prints_commencement(sentence.format(f"{day}{right}"), value)
        assert not prints_commencement(sentence.format(f"{day}{wrong}"), value)


def test_many_dates_in_one_text_stay_fast():
    # 5,000 dates whose sentence takes them away: seconds, not minutes.
    began = time.perf_counter()
    day = date(2026, 3, 1)
    assert not prints_commencement(
        "hvis " + "loven tr\u00e6der i kraft den 1. marts 2026, hvis " * 5000, day
    )
    assert not prints_effective_date("repealed (Effective 03/01/2026) " * 5000, day)
    budget = "Effective for the budget month of 03/2026 and ongoing. " * 5000
    late = budget + "The payment month follows."
    assert not prints_effective_date(late, day, budget_month=True)
    assert not prints_effective_date(budget, day)
    assert time.perf_counter() - began < 10


def test_explicit_years_outside_the_two_digit_window():
    assert prints_effective_date("Effective 03/01/1949", date(1949, 3, 1))
    assert not prints_effective_date("Effective 03/01/49", date(1949, 3, 1))


def test_the_scaffold_never_passes():
    notice = [
        SimpleNamespace(
            citation_path=NOTICE,
            body="Effective 1/1/01, the limit applies.",
            metadata={"commencement_date": "0001-01-01"},
            required_for_target=True,
            match_tier="structured",
        )
    ]
    quote = "Effective 1/1/01, the limit applies."
    assert refused(("0001-01-01", NOTICE, quote), documents=notice) == ["0001-01-01"]
    assert refused(("1901-01-01", NOTICE, quote), documents=notice) == ["1901-01-01"]
    assert refused(("2001-01-01", NOTICE, quote), documents=notice) == []


def test_only_manual_pages_and_never_the_parent_of_the_unit():
    starts = amendment_starts(bound(), {}, lambda path: "Effective 07/01/2025")
    assert starts.text_of(OLD_PAGE, (UNIT,)) is not None
    parent = UNIT.rpartition("/")[0]
    assert starts.text_of(parent, (UNIT, parent)) is None
    policy = "us-zz/policy/agency/page-1"
    assert starts.text_of(policy, ("us-zz/policy/agency/page-2",)) is None


def test_without_a_release_only_the_bound_documents_count():
    assert refused(OLD, page_text=None) == ["2025-10-01"]
    notice = ("2026-03-01", NOTICE, "Effective 03/01/2026")
    assert refused(notice, page_text=None) == []


def test_known_limit_the_date_of_another_rule_on_the_page_passes():
    # The page dates the overpayment rule by this day, not the income limit.
    # The code cannot see it; the proof shows it to the reader.
    quote = "Effective 10/01/2025, determining the overpayment compromise."
    assert refused(("2025-10-01", NEW_PAGE, quote)) == []


@pytest.mark.parametrize(
    ("text", "states"),
    [
        ("Effective 03/01/2026", True),
        ("The limit is effective March 1, 2026.", True),
        ("Effective\n03/01/2026", True),
        ("Effective 03/2026", True),
        ("Effective 3/1/26", True),
        ("The limit shall be effective 03/01/2026.", True),
        ("Effective for the month of March 2026", True),
        ("For the benefit month of March 2026 and ongoing", True),
        ("not effective 03/01/2026", False),
        ("non-effective 03/01/2026", False),
        ("The rule will no longer be effective 03/01/2026", False),
        ("The rule shall cease to be effective 03/01/2026", False),
        ("The rule will not be effective 03/01/2026", False),
        ("The rule is repealed, effective 03/01/2026", False),
        ("Discontinued (effective 03/01/2026)", False),
        ("The rule is no longer\n\neffective 03/01/2026", False),
        ("Income Limits Effective March 1, 2026", False),
        ("The limit is no longer 130% F.P.L. effective 03/01/2026", False),
        ("Part 5 (Updated; Effective 03/01/2026)", True),
        # After a bracket or a list mark the date can be an end.
        ("Cancelled (Effective 03/01/2026)", False),
        ("(Effective 03/01/2026)", False),
        ("Limits (effective 03/01/2026)", False),
        ("Income Limits (Effective 03/01/2026)", False),
        ("[Effective 03/01/2026]", False),
        ("- Effective 03/01/2026", False),
        ("Limits \u2013 Effective 03/01/2026", False),
        ("* Effective 03/01/2026", False),
        ("1) Effective 03/01/2026", False),
        ("\u25e6 Effective 03/01/2026", False),
        ("\u25a0 Effective 03/01/2026", False),
        ("| Limit | Effective 03/01/2026 |", False),
        ("**Effective 03/01/2026**", False),
        ("Limits **Effective 03/01/2026**", False),
        # "On and after" is not read, as on main: "if" can stand before it.
        ("Effective on and after March 1, 2026", False),
        ("If this section is effective on and after March 1, 2026, act.", False),
        ("For benefit month 03/2026 and ongoing", True),
        ("Effective 03/2026. The payment month follows.", True),
        ("Revised 03/2026 and ongoing", False),
        ("until benefit month 03/2026 and ongoing", False),
        ("last revised 02/17/2026; effective 03/01/2026", True),
        ("last revised 02/17/2026 effective 03/01/2026", True),
        ("The rule is repealed; effective 03/01/2026", False),
        ("Discontinued (Effective 03/01/2026)", False),
        ("Policy no longer - Effective 03/01/2026", False),
        ("The limit is not **Effective 03/01/2026**", False),
        ("Limits-Effective 03/01/2026", False),
        ("Discontinued " + "program " * 300 + "(Effective 03/01/2026)", False),
        ("Discontinued program (Effective 03/01/2026)", False),
        ("Repealed by Act 5 (Effective 03/01/2026)", False),
        ("Closed (Effective 03/01/2026)", False),
        ("Eliminated (Effective 03/01/2026)", False),
        ("Rule ends (Effective 03/01/2026)", False),
        ("Benefit ceases - Effective 03/01/2026", False),
        ("Expires | Effective 03/01/2026", False),
        ("Limits not in force - Effective 03/01/2026", False),
        ("Repealed. (Effective 03/01/2026)", False),
        ("Discontinued: (Effective 03/01/2026)", False),
        ("Old limits removed. New limits (Effective 03/01/2026)", False),
        ("The rule takes effect March 1, 2026", False),
        ("until the benefit month of 03/2026 and ongoing", False),
        ("for the benefit month of 03/2026", False),
        ("Effective 15/03/2026", False),
        ("Revised 03/01/2026", False),
        ("03/01/2026", False),
    ],
)
def test_the_printed_forms(text, states):
    assert prints_effective_date(text, date(2026, 3, 1)) is states


@pytest.mark.parametrize(
    ("text", "states"),
    [
        ("Effective for the budget month of 03/2026 and ongoing", True),
        ("Effective for the budget month of 3/2026 and ongoing, use $195.", True),
        ("Effective for the budget month of March 2026 and ongoing", True),
        ("Effective for the budget month of 03/2026 and ongoing: use $195.", True),
        ("Effective for the budget month of 03/2026 and ongoing; use $195.", True),
        ("Effective for the budget month of 03/2026 and ongoing) use $195.", False),
        ("The limit is effective for the budget month of 03/2026 and ongoing.", True),
        ("Old text. Effective for the budget month of 03/2026 and ongoing", True),
        # The budget month alone can be the month whose income counts.
        ("For the budget month of 03/2026 and ongoing", False),
        ("Budget month of 03/2026 and ongoing", False),
        ("Count income of the budget month of 03/2026 and ongoing income", False),
        # Without its end the sentence can state one month only.
        ("Effective for the budget month of 03/2026", False),
        ("Effective for the budget month of 03/2026 only", False),
        ("Effective for the budget month of 03/2026 through 09/2026", False),
        ("Effective for the budget month of 03/2026 and prior months", False),
        ("Effective for the budget month of 03/2026 and ongoingly", False),
        ("Effective for the budget month of 03/2026 and ongoing until 9/2026", False),
        ("Effective for the budget month of 03/2026 and ongoing-only", False),
        ("Effective for the budget month 03/2026 and ongoing", False),
        ("Effective for budget month of 03/2026 and ongoing", False),
        ("Effective with the budget month of 03/2026 and ongoing", False),
        ("Effective: for the budget month of 03/2026 and ongoing", False),
        ("Effective for the budget month of 03/2026, and ongoing", False),
        ("Effective for the benefit month of 03/2026 and ongoing", False),
        ("Effective for the budget month before 03/2026 and ongoing", False),
        ("Effective for the budget month of 04/2026 and ongoing", False),
        ("Effective for the budget month of 03/2025 and ongoing", False),
        ("Effective for the budget month of 03/01/2026 and ongoing", False),
        ("Effective for the application month of 03/2026 and ongoing", False),
        ("Not effective for the budget month of 03/2026 and ongoing", False),
        ("Repealed, effective for the budget month of 03/2026 and ongoing", False),
        ("The rule ends effective for the budget month of 03/2026 and ongoing", False),
        (
            "Was in use until effective for the budget month of 03/2026 and ongoing",
            False,
        ),
        ("Discontinued (Effective for the budget month of 03/2026 and ongoing)", False),
        (
            "History: 03/2026 Effective for the budget month of 09/2025 and ongoing",
            False,
        ),
    ],
)
def test_the_printed_forms_of_a_budget_month(text, states):
    day = date(2026, 3, 1)
    assert prints_effective_date(text, day, budget_month=True) is states
    # Without the word of the caller the form is not read.
    assert not prints_effective_date(text, day)


LATER_MONTHS = [
    "The payment month follows.",
    "This affects the May and June Payment Months.",
    "The issuance month is two months later.",
    "The issue month is December.",
    "The change starts with the December allotment month.",
    "The benefit month is December.",
    "Pay it in the payment-month.",
    "Pay it in the payment\nmonth.",
    "Use the income for the month of issuance.",
    "Use the income for the month of the payment.",
    "Use the income for the months of benefits.",
    "The payment\u2011month is December.",
    "The payments month is December.",
    "The payment (issuance) month is December.",
    "Use the income for the month of SNAP issuance.",
    "Use the month in which the household is paid.",
    "The budget month is the month 2 months before.",
    "The amount changes two months after.",
    "The amount changes two months later.",
    "Use prior month budgeting.",
    "The agency uses retrospective budgeting.",
    "Benefits are determined retrospectively.",
]


@pytest.mark.parametrize("later", LATER_MONTHS)
def test_a_text_that_names_a_later_month_gives_no_budget_month(later):
    day = date(2026, 3, 1)
    form = "Effective for the budget month of 03/2026 and ongoing"
    for text in (f"{later}\n\n{form}", f"{form}.\n\n{later}", f"{form}. {later}"):
        assert not prints_effective_date(text, day, budget_month=True)
    assert prints_effective_date(f"{form}.\n\nPay it in May.", day, budget_month=True)


def test_the_issue_names_what_the_documents_can_support():
    day = date(2026, 7, 17)
    payload = {"rules": [{"name": "r", "versions": [{"effective_from": "2025-07-01"}]}]}
    (issue,) = date_silent_start_issues(
        payload,
        SOURCE,
        corpus_citation_path=UNIT,
        evidence=StartDateEvidence(
            source_as_of=day,
            expression_date=day,
            basis_rule=True,
            amendment_context=True,
            amendment_starts=amendment_starts(
                bound(commencement_date="2026-03-01"), {}, None
            ),
        ),
    )
    assert "the `commencement_date` `2026-03-01`" in issue
    assert "versions[N].effective_from" in issue
    assert "complete commencement sentence" in issue
    assert "numbered provision" in issue


def test_the_pipeline_reads_pages_of_the_bound_release_only(monkeypatch):
    from axiom_encode.harness import amendment_start_evidence as reader
    from axiom_encode.harness import validator_pipeline as vp

    pipeline = object.__new__(vp.ValidatorPipeline)
    pipeline.local_corpus_release = None
    assert pipeline._release_page_text(OLD_PAGE) is None

    class Release:
        pass

    monkeypatch.setattr(reader, "LocalCorpusRelease", Release)
    pipeline.local_corpus_release = Release()

    def resolve(path, release):
        assert release is pipeline.local_corpus_release
        if path != OLD_PAGE:
            raise vp.CorpusResolutionError("no such row")
        return SimpleNamespace(body=TEXTS[OLD_PAGE])

    monkeypatch.setattr(reader, "resolve_local_corpus_source", resolve)
    assert pipeline._release_page_text(OLD_PAGE) == TEXTS[OLD_PAGE]
    assert pipeline._release_page_text(NEW_PAGE) is None

    # The evidence of a run carries the bound documents and this reader.
    pipeline.source_metadata = {}
    pipeline.repair_predecessor_rulespec = None
    pipeline.replaced_module = None
    pipeline.amendment_documents = tuple(bound(commencement_date="2026-03-01"))
    pipeline.amendment_source_texts = {NOTICE: TEXTS[NOTICE]}
    monkeypatch.setattr(
        vp,
        "candidate_start_date_evidence",
        lambda *_args, amendment_context, **_kwargs: StartDateEvidence(
            None, None, amendment_context=amendment_context, basis_rule=True
        ),
    )
    starts = pipeline._complete_source_start_date_evidence(UNIT).amendment_starts
    assert starts.commencement_dates == (date(2026, 3, 1),)
    assert starts.text_of(NOTICE, (UNIT,)) == TEXTS[NOTICE]
    assert starts.text_of(OLD_PAGE, (UNIT,)) == TEXTS[OLD_PAGE]
    pipeline.amendment_documents = ()
    pipeline.amendment_source_texts = {}
    evidence = pipeline._complete_source_start_date_evidence(UNIT)
    assert evidence.amendment_starts is None


DES = "us-az/manual/des/archived-policy/whats-changed"
BUDGET_QUOTE = "Effective for the budget month of 10/2026 and ongoing"
DETERMINED = "EFFECTIVE DATE: For determinations completed on or after 11/2026."
BUDGET_NOTICE = (
    f"{DETERMINED}\n\nThe deduction has increased.\n\n{BUDGET_QUOTE}, the following "
    "updates apply:\n\nThe deduction is now $160 (up from $145)."
)


def budget_refused(
    start="2026-10-01",
    quote=BUDGET_QUOTE,
    *,
    body=BUDGET_NOTICE,
    path=f"{DES}/block-2",
    rest="The manual has changed.",
    pages=None,
):
    """The refused starts with a notice of two rows, or with other ``pages``."""

    if pages is None:
        pages = {path.rpartition("/")[0]: f"{rest}\n\n{body}"}
    return refused(
        (start, path, quote),
        documents=bound(path=path, body=body),
        page_text=pages.get,
    )


def test_a_notice_for_a_budget_month_dates_a_rule():
    assert budget_refused() == []
    # The month of the other sentence is a day of decisions, not a start.
    for text in (BUDGET_QUOTE, DETERMINED, BUDGET_NOTICE):
        assert budget_refused("2026-11-01", text) == ["2026-11-01"]
    wrong_quotes = (
        DETERMINED,
        BUDGET_QUOTE.removeprefix("Effective "),
        "(up from $145)",
        f"{BUDGET_QUOTE}. The payment month follows.",
    )
    for text in wrong_quotes:
        assert budget_refused(quote=text) == ["2026-10-01"]
    for start in ("2026-10-02", "2025-10-01"):
        assert budget_refused(start) == [start]
    # The notice itself must hold the form.
    other = BUDGET_NOTICE.replace("Effective for", "Income counts in")
    assert budget_refused(body=other) == ["2026-10-01"]


@pytest.mark.parametrize(
    "path",
    [
        NOTICE,
        "us-mn/manual/dcyf/whats-changed/block-2",
        "us-az/manual/ahcccs/whats-changed/block-2",
        "us-az/manual/des-other/whats-changed/block-2",
        "us-az/guidance/des/whats-changed/block-2",
    ],
)
def test_a_budget_month_counts_only_for_a_reviewed_publisher(path):
    assert budget_refused(path=path) == ["2026-10-01"]
    plain = "Effective 10/2026"
    assert budget_refused(quote=plain, body=plain, path=path) == []


def test_a_notice_in_the_minnesota_form_dates_no_start(monkeypatch):
    """There the budget month comes two months before the payment month."""

    from axiom_encode.harness import amendment_start_evidence as reader

    path = "us-mn/manual/dcyf/whats-changed/block-2"
    body = (
        f"{BUDGET_QUOTE}, use the new amounts.\n\nThe budget month of October "
        "affects the December payment month."
    )
    assert budget_refused(path=path, body=body) == ["2026-10-01"]
    # Also when the publisher is on the list.
    listed = frozenset({"us-mn/manual/dcyf"})
    monkeypatch.setattr(reader, "BUDGET_MONTH_PUBLISHERS", listed)
    assert budget_refused(path=path, body=body) == ["2026-10-01"]
    assert budget_refused(path=path) == []


@pytest.mark.parametrize("later", LATER_MONTHS)
def test_a_later_month_anywhere_in_the_notice_dates_no_start(later):
    # In another paragraph of the row, and in another row of the notice.
    assert budget_refused(body=f"{BUDGET_NOTICE}\n\n{later}") == ["2026-10-01"]
    assert budget_refused(body=f"{later}\n\n{BUDGET_NOTICE}") == ["2026-10-01"]
    assert budget_refused(rest=later) == ["2026-10-01"]


def test_the_whole_notice_must_be_readable():
    refusal = ["2026-10-01"]
    # A row of a notice whose other rows are not known.
    assert budget_refused(pages={}) == refusal
    assert budget_refused(pages={DES: "Another text."}) == refusal
    found = refused(
        ("2026-10-01", f"{DES}/block-2", BUDGET_QUOTE),
        documents=bound(path=f"{DES}/block-2", body=BUDGET_NOTICE),
        page_text=None,
    )
    assert found == refusal
    for piece in ("block-2", "page-1", "p-1", "part-4"):
        assert budget_refused(path=f"{DES}/{piece}", pages={}) == refusal
    # A row inside a row: the notice stands above both.
    inner = f"{DES}/document-1/page-3"
    whole = f"The manual has changed.\n\n{BUDGET_NOTICE}"
    late = f"{whole}\n\nThe payment month follows."
    assert budget_refused(path=inner, pages={DES: whole}) == []
    pages = {f"{DES}/document-1": whole, DES: late}
    assert budget_refused(path=inner, pages=pages) == refusal
    pages = {f"{DES}/document-1": late, DES: whole}
    assert budget_refused(path=inner, pages=pages) == refusal
    pages = {f"{DES}/document-1": whole, DES: "Another text."}
    assert budget_refused(path=inner, pages=pages) == refusal
    named = f"{DES}/block-2/table"
    assert budget_refused(path=named, pages={DES: whole}) == []
    pages = {f"{DES}/block-2": BUDGET_NOTICE, DES: late}
    assert budget_refused(path=named, pages=pages) == refusal
    # A notice in one row. A page above it is read when there is one.
    assert budget_refused(path=DES, pages={}) == []
    above = DES.rpartition("/")[0]
    assert budget_refused(path=DES, pages={above: whole}) == []
    assert budget_refused(path=DES, pages={above: late}) == refusal


def test_each_publisher_of_a_budget_month_has_its_evidence():
    folder = Path(__file__).parents[1] / "docs/review-evidence/budget-month-publishers"
    names = {f"{p.split('/')[0]}-{p.split('/')[2]}.md" for p in BUDGET_MONTH_PUBLISHERS}
    assert {path.name for path in folder.iterdir()} == names
