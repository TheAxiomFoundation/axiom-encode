"""The `unchanged_since` start basis: a corpus-proved bound for a silent text."""

from __future__ import annotations

import copy
from datetime import date
from pathlib import Path

import pytest

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.start_date_evidence import (
    MetadataStartDates,
    metadata_start_dates,
)
from axiom_encode.harness.text_unchanged_since import (
    FIELD,
    read_text_unchanged_since,
)
from tests.test_start_date_basis import (
    PARENT_BODY,
    SILENT,
    SNAPSHOT,
    SNAPSHOT_CHECK,
    WITHOUT,
    _candidate,
    _row,
    _sliced_workspace,
    _validator_evidence,
    found,
    module,
)

SECTION = "us/regulation/7/273/9"
UNIT = SECTION + "/d"
SINCE = "2017-01-01"
OTHER = "The agency pays the allowance monthly."


def proof(since: str = SINCE, **changes) -> dict:
    """The field as the corpus writes it for a paragraph row of the section."""

    value = {
        "date": since,
        "through": "2026-07-17",
        "compared_version": {
            "kind": "ecfr-renderer-paragraph-blocks",
            "renderer_url": "https://www.ecfr.gov/api/renderer/v1/content/enhanced/"
            f"{since}/title-7?part=273&section=273.9",
            "content_sha256": "a" * 64,
            "retrieved": "2026-12-22",
        },
        "change_list": {
            "url": "https://www.ecfr.gov/api/versioner/v1/versions/title-7.json?part=273",
            "retrieved": "2026-12-22",
            "sha256": "b" * 64,
        },
        "compared": "paragraph_with_the_text_above_it",
        "start_of_history": True,
    }
    value.update(changes)
    return value


def above(*children: str) -> dict:
    """The section row: a silent lead-in before the text of its paragraphs."""

    return _row(SECTION, body="\n".join(("The following rules apply:", *children)))


def unit(tmp_path, metadata, *, body=SILENT, citation=UNIT, **row):
    rows = [{**_row(citation, body=body, metadata=metadata), **row}]
    if citation != SECTION:
        rows.append(above(body))
    return _candidate(tmp_path, rows, citation)[3]


def starts(ev, *dates, text=SILENT, citation=UNIT):
    return [
        (value, found(module(value, cite=citation), ev, citation=citation, text=text))
        for value in dates
    ]


def test_exactly_the_proved_date_is_a_start(tmp_path):
    ev = unit(tmp_path, {FIELD: proof()})
    assert ev.unchanged_since_start(SILENT) == date(2017, 1, 1)
    assert found(module(SINCE), ev, citation=UNIT) == []
    records = sde.module_start_bases(module(SINCE), SILENT, evidence=ev)
    assert [record.basis for record in records] == ["unchanged_since"]
    entries = sde.start_basis_manifest_entries(records)
    assert sbm.shape_problems(entries) == []


@pytest.mark.parametrize(
    ("start", "check"),
    [
        # Earlier than the proof, and the scaffold.
        ("2016-12-31", WITHOUT),
        ("0001-01-01", WITHOUT),
        ("2008-10-01", WITHOUT),
        # Later than the proof: it takes away months in which the text stood.
        ("2017-02-01", WITHOUT),
        ("2025-01-17", WITHOUT),
        # The dates of the capture that the proof makes too late.
        ("2026-07-17", SNAPSHOT_CHECK),
        ("2026-08-01", SNAPSHOT_CHECK),
    ],
)
def test_every_other_start_is_refused(tmp_path, start, check):
    ev = unit(tmp_path, {FIELD: proof()})
    assert found(module(start), ev, citation=UNIT) == [(check, start)]


def test_the_refusal_names_the_proved_date_as_a_bound_and_not_as_effective(tmp_path):
    ev = unit(tmp_path, {FIELD: proof()})
    text = sde.available_start_bases_text(ev, SILENT)
    assert "`unchanged_since`: exactly `2017-01-01`" in text
    assert "not an effective date" in text
    assert "`snapshot`: none" in text


def test_without_the_field_nothing_changes(tmp_path):
    ev = unit(tmp_path, {})
    assert ev.stated_metadata == MetadataStartDates()
    assert ev.unchanged_since_start(SILENT) is None
    assert "unchanged_since" not in sde.available_start_bases_text(ev, SILENT)
    assert found(module("2026-08-01"), ev, citation=UNIT) == []
    assert found(module(SINCE), ev, citation=UNIT) == [(WITHOUT, SINCE)]


@pytest.mark.parametrize(
    "body",
    [
        # The text stands since 2025, and its rule applies later.
        "Beginning October 1, 2026, the household receives the allowance.",
        "The household receives the allowance in effect on October 1, 2008.",
    ],
)
def test_a_date_in_the_text_decides(tmp_path, body):
    ev = unit(tmp_path, {FIELD: proof("2025-10-01")}, body=body)
    assert ev.unchanged_since_start(body) is None
    assert found(module("2025-10-01"), ev, citation=UNIT, text=body) == [
        (WITHOUT, "2025-10-01")
    ]


@pytest.mark.parametrize(
    ("since", "body"),
    [
        # An amount of one fiscal year that ended long before the proven day: the
        # same text says how the amount changes after it.
        (
            "2017-05-08",
            "The deduction for FY 2009 is not less than $90. Beginning in FY 2010, "
            "it is the amount of the fiscal year before it, adjusted for prices.",
        ),
        # A rule that ended before the proven day.
        ("2017-01-01", "The allowance is $40 through September 30, 2016."),
        ("2017-01-01", "The allowance was $40 until 1996."),
        # A year alone can lie after the proven day of the same year.
        ("2017-05-08", "The allowance for 2017 is $40."),
        # One earlier and one later date.
        (
            "2017-05-08",
            "The allowance is $40 from October 1, 2008, and $50 from October 1, 2018.",
        ),
    ],
)
def test_a_date_before_the_proved_date_decides_too(tmp_path, since, body):
    """An older printed date can belong to a value that has ended."""

    ev = unit(tmp_path, {FIELD: proof(since)}, body=body)
    assert ev.unchanged_since_start(body) is None
    assert found(module(since), ev, citation=UNIT, text=body) == [(WITHOUT, since)]


@pytest.mark.parametrize(
    "other",
    [
        {"effective_date": "2024-10-01"},
        {"manual_revision_date": "2025-06-01"},
        {"effective_date_note": "Effective October 1, 2024."},
        {"x_date": "2024-10-01"},
        {"verification_source_paths": ["sources/us/2026-05-10-snap/7-273.xml"]},
    ],
)
def test_another_date_in_the_metadata_decides(tmp_path, other):
    ev = unit(tmp_path, {FIELD: proof(), **other})
    assert ev.unchanged_since_start(SILENT) is None
    assert found(module(SINCE), ev, citation=UNIT) == [(WITHOUT, SINCE)]


def test_a_dated_heading_or_expression_date_decides(tmp_path):
    ev = unit(tmp_path / "h", {FIELD: proof()}, heading="Effective: October 1, 2024")
    assert ev.unchanged_since_start(SILENT) is None
    ev = unit(tmp_path / "e", {FIELD: proof()}, expression_date="2025-01-17")
    assert ev.unchanged_since_start(SILENT) is None
    assert found(module("2025-01-17"), ev, citation=UNIT) == []


def _nested(key, name, value):
    changed = proof()
    changed[key] = {**changed[key], name: value}
    return changed


def _without(value, *path):
    value = copy.deepcopy(value)
    holder = value
    for key in path[:-1]:
        holder = holder[key]
    del holder[path[-1]]
    return value


BAD = {
    "bare-date": SINCE,
    "none": None,
    "empty": {},
    "list": [proof()],
    "missing-through": _without(proof(), "through"),
    "missing-change-list": _without(proof(), "change_list"),
    "missing-digest": _without(proof(), "compared_version", "content_sha256"),
    "new-key": proof(note="checked by hand"),
    "new-version-key": _nested("compared_version", "note", "x"),
    "new-change-list-key": _nested("change_list", "kind", "uscode-source-credit"),
    "short-date": proof("2017-1-1"),
    "no-calendar-date": proof("2017-02-30"),
    "timestamp": proof("2017-01-01T00:00:00Z"),
    "after-through": proof("2026-07-18"),
    "before-the-first-version": proof("2016-12-31"),
    "scaffold": proof("0001-01-01"),
    "another-day-than-the-version": proof(date="2018-03-03"),
    "through-before-capture": proof(through="2026-07-16"),
    "through-after-capture": proof(through="2026-07-18"),
    "unknown-kind": _nested(
        "compared_version", "kind", "govinfo-uscode-annual-edition"
    ),
    "kind-list": _nested(
        "compared_version", "kind", ["ecfr-renderer-paragraph-blocks"]
    ),
    "unknown-compared": proof(compared="paragraph"),
    "section-comparison": proof(compared="section_without_its_notes"),
    "history-text": proof(start_of_history="true"),
    "history-number": proof(start_of_history=1),
    "bad-version-digest": _nested("compared_version", "content_sha256", "A" * 64),
    "short-list-digest": _nested("change_list", "sha256", "b" * 63),
    "another-section": _nested(
        "compared_version",
        "renderer_url",
        "https://www.ecfr.gov/api/renderer/v1/content/enhanced/"
        "2017-01-01/title-7?part=273&section=273.90",
    ),
    "another-host": _nested(
        "compared_version",
        "renderer_url",
        "https://www.ecfr.gov.example.org/api/renderer/v1/content/enhanced/"
        "2017-01-01/title-7?part=273&section=273.9",
    ),
    "another-part-list": _nested(
        "change_list",
        "url",
        "https://www.ecfr.gov/api/versioner/v1/versions/title-7.json?part=274",
    ),
    "list-url-number": _nested("change_list", "url", 7),
    "version-retrieved": _nested("compared_version", "retrieved", "22 December 2026"),
    "retrieved": _nested("change_list", "retrieved", "22 December 2026"),
}


@pytest.mark.parametrize("value", list(BAD.values()), ids=list(BAD))
def test_a_field_that_the_reader_does_not_know_proves_nothing(value):
    # The value never proves a date, and it still bars the snapshot.
    row = {"citation_path": UNIT, "source_as_of": SNAPSHOT}
    assert read_text_unchanged_since({FIELD: value}, **row) is None
    read = metadata_start_dates({FIELD: value}, source_as_of=SNAPSHOT)
    assert read.unreadable_fields == (FIELD,)
    assert read.states_a_date


def test_a_bad_field_leaves_the_unit_without_a_start(tmp_path):
    ev = unit(tmp_path, {FIELD: BAD["unknown-kind"]})
    assert starts(ev, SINCE, "2026-08-01") == [
        (SINCE, [(WITHOUT, SINCE)]),
        ("2026-08-01", [(SNAPSHOT_CHECK, "2026-08-01")]),
    ]


@pytest.mark.parametrize(
    ("path", "read"),
    [
        (UNIT, date(2017, 1, 1)),
        (UNIT + "/1/ii", date(2017, 1, 1)),
        # A section row is compared as a section.
        (SECTION, None),
        ("us/regulation/7/273/90/d", None),
        ("us/regulation/42/273/9/d", None),
        ("us/statute/7/273/9/d", None),
        ("us-az/manual/des/faa/page-9", None),
        ("nz/regulation/7/273/9/d", None),
        (None, None),
    ],
)
def test_the_proof_is_of_the_row_that_holds_it(path, read):
    assert (
        read_text_unchanged_since(
            {FIELD: proof()}, citation_path=path, source_as_of=SNAPSHOT
        )
        == read
    )


def test_the_capture_day_of_the_row_is_needed():
    assert (
        read_text_unchanged_since(
            {FIELD: proof()}, citation_path=UNIT, source_as_of=None
        )
        is None
    )


def test_a_section_row(tmp_path):
    value = proof(compared="section_without_its_notes", start_of_history=False)
    ev = unit(tmp_path, {FIELD: value}, citation=SECTION)
    assert found(module(SINCE, cite=SECTION), ev, citation=SECTION) == []


def _below(tmp_path, lead_in, heading=None):
    """The unit under a section row that prints ``lead_in`` before it."""

    section = _row(SECTION, body=f"{lead_in}\n(d) {SILENT}", heading=heading)
    rows = [section, _row(UNIT, body=f"(d) {SILENT}", metadata={FIELD: proof()})]
    return _candidate(tmp_path, rows, UNIT)[2:]


def test_the_text_above_the_unit_decides(tmp_path):
    body, ev = _below(tmp_path / "silent", "The following deductions apply:")
    assert found(module(SINCE), ev, citation=UNIT, text=body) == []
    body, ev = _below(
        tmp_path / "dated", "Beginning October 1, 2026, the following apply:"
    )
    assert ev.unchanged_since_start(body) is None
    assert found(module(SINCE), ev, citation=UNIT, text=body) == [(WITHOUT, SINCE)]
    body, ev = _below(
        tmp_path / "heading",
        "The following deductions apply:",
        heading="Deductions from October 1, 2026",
    )
    assert ev.unchanged_since_start(body) is None


@pytest.mark.parametrize(
    "lead_in",
    [
        "This furthers the purposes of the Food and Nutrition Act of 2008:",
        "Payments under the Low Income Home Energy\nAssistance Act of 1981 (LIHEAA):",
        "Assistance under Section 1931 of the SSA, and the following:",
        "Assistance under sections 1931(b)(2) of the Act:",
        "The limits are revised each October 1 to reflect these factors:",
        "The agency shall submit a report by April 15 each year with:",
        "The agency shall submit a report by April 15 of each year with:",
        "For the fiscal year ending the preceding September 30, the following:",
    ],
)
def test_a_form_that_dates_nothing_does_not_date_the_unit_below(tmp_path, lead_in):
    body, ev = _below(tmp_path, lead_in)
    assert ev.unchanged_since_start(body) == date.fromisoformat(SINCE)
    assert found(module(SINCE), ev, citation=UNIT, text=body) == []


@pytest.mark.parametrize(
    "lead_in",
    [
        # One of the forms, and another date or year.
        "The limits change each October 1, beginning in 2027:",
        "Section 4 of the Act takes effect October 1, 2026:",
        "Section 1931 of the Act takes effect October 1, 2026:",
        "The Food and Nutrition Act of 2008, as amended effective October 1, 2026:",
        "Reports are due April 15 each year from fiscal year 2027:",
        "For the year ending the preceding September 30, starting July 1:",
        # The date readers do not see these years; the leftover test does.
        "Under the Kids Act of 2010, beginning in School Year 2027-2028:",
        "The agency shall announce this each July 1, beginning in SY 27-28:",
        "The limits change each October 1, beginning in the 27-28 school year:",
        "The limits change each October 1, beginning with PY 27:",
        "Under section 1931 of the Act, in 2027-2029 the following apply:",
        "Under the Food and Nutrition Act of 2008, for tax years 2026,2027:",
        "The limits change each October 1 '26:",
        "Beginning in School Year 2027-2028, the following apply:",
        # The Act's year with an enactment or an effect.
        "Ten years after enactment of the Food and Nutrition Act of 2008:",
        "On the effective date of the Food and Nutrition Act of 2008:",
        "Two years after the Food and Nutrition Act of 2008 takes effect:",
        "Ten years after passage of the Food and Nutrition Act of 2008:",
        "After the Food and Nutrition Act of 2008 became law:",
        "After the Food and Nutrition Act of 2008 was signed:",
        "Ten years after the date of the Food and Nutrition Act of 2008:",
        # Next to one of the forms.
        "The Act of 2008 adds the following:",
        "The Food and Nutrition Act of 2008-2026 adds the following:",
        "In this section 2026 of the following apply:",
        "This section 2026 of the following applies:",
        "In this\nsection 2026 of the following apply:",
        "The limits change each October 1, 27:",
        "The limits change each October 1.2026:",
        "Income limits under section 1931 of the Act 10/26\nThe following apply:",
        "The Agriculture Improvement Act of 2018 adds the following:",
        "The Food and Nutrition Act of 2026 adds the following:",
        "An act of 2008 adds the following:",
        "The Act of 2008-10-01 adds the following:",
        "Section 2026 applies as follows:",
        "The limits change each October 1, 2026:",
        "The limits change each October 1 2026:",
        "Beginning October 1, the following apply:",
        "The previous November 30 decides:",
        "Each fiscal year 2027 the following apply:",
        "For FY 1996 the following apply:",
    ],
)
def test_any_other_date_above_the_unit_still_decides(tmp_path, lead_in):
    body, ev = _below(tmp_path, lead_in)
    assert ev.unchanged_since_start(body) is None
    assert found(module(SINCE), ev, citation=UNIT, text=body) == [(WITHOUT, SINCE)]


def test_the_three_forms_still_date_the_unit_itself(tmp_path):
    for index, text in enumerate(
        ("The Food and Nutrition Act of 2008 applies.", "It changes each October 1.")
    ):
        ev = unit(tmp_path / str(index), {FIELD: proof()}, body=text)
        assert ev.unchanged_since_start(text) is None


def test_text_above_that_is_not_proven_decides(tmp_path):
    # Paragraph (c) has no row, so its text is not separated from the lead-in.
    body, ev = _below(tmp_path, "(c) The agency pays it.")
    assert ev.unchanged_since_start(body) is None


NOTE_1 = "[1] For guidance, see the DOJ Interim Guidance published November 17, 1997 (62 FR 61344)."
NOTE_2 = (
    "[2] For guidance, see Exhibit B to Attachment 5 of the DOJ Interim Guidance "
    "published at 62 FR 61344 on November 17, 1997."
)


def _with_notes(
    tmp_path,
    *notes,
    unit_text=SILENT,
    other="A citizen [1] or a spouse [2].",
    lead_in="",
    behind="",
    heading=None,
):
    """The unit (d) in a section that ends with ``notes`` behind its paragraphs."""

    blocks = (lead_in, f"(c) {other}", f"(d) {unit_text}", *notes, behind)
    rows = [
        _row(SECTION, body="\n\n".join(filter(None, blocks))),
        _row(SECTION + "/c", body=f"(c) {other}"),
        _row(UNIT, body=f"(d) {unit_text}", heading=heading, metadata={FIELD: proof()}),
    ]
    _release, _attestation, text, ev = _candidate(tmp_path, rows, UNIT)
    return ev.unchanged_since_start(text)


def test_guidance_footnotes_of_other_paragraphs_do_not_decide(tmp_path):
    assert _with_notes(tmp_path / "a", NOTE_1, NOTE_2) == date(2017, 1, 1)
    # Paragraph markers, longer numbers and decimals cite no footnote.
    text = SILENT + " See paragraph (c)(1), 12 or 3.1 times 100."
    for name, given in {
        "b": dict(unit_text=text),
        "c": dict(lead_in="The following rules apply."),
    }.items():
        assert _with_notes(tmp_path / name, NOTE_1, NOTE_2, **given) == date(2017, 1, 1)


@pytest.mark.parametrize(
    "mark",
    ["[1]", "1", "2", "[ 1 ]", "[1,2]", "[1-2]", "[fn1]", "1/", "\u00b9", "\uff11"]
    + ["<sup>1</sup>", "eligible.1", "(1 )", "(see footnote one)", "Footnote a"],
)
def test_a_unit_that_can_cite_a_footnote_is_not_free_of_it(tmp_path, mark):
    # eCFR prints the same reference as "[1]" and, one paragraph on, as "1".
    cited = f"{SILENT} {mark}"
    assert _with_notes(tmp_path, NOTE_1, NOTE_2, unit_text=cited) is None


def test_a_footnote_number_in_the_heading_of_the_unit_decides(tmp_path):
    assert _with_notes(tmp_path, NOTE_1, NOTE_2, heading="Deductions [1]") is None


def test_a_slice_under_footnotes_is_refused_and_not_an_error(tmp_path):
    body = "\n\n".join(("(c) As cited [1].", f"(d) (1) {SILENT}", NOTE_1))
    rows = [
        _row(SECTION, body=body),
        _row(SECTION + "/c", body="(c) As cited [1]."),
        _row(UNIT, body=f"(d) (1) {SILENT}", metadata={FIELD: proof()}),
    ]
    release = _candidate(tmp_path, rows, UNIT)[0]
    assert sde._text_above_is_dateless(UNIT + "/1", release) is False


def test_guidance_footnotes_are_the_last_text_of_the_section_only():
    count = sde._guidance_footnote_count
    notes = f"{NOTE_1}\n\n{NOTE_2}"
    text = "(c) A citizen [1] or a spouse [2]."
    assert count(notes, f"{text}\n\n{notes}\n") == 2
    assert count(notes, f"{text}\n\n{notes}\n\n(d) More.") == 0
    # The same words twice: the piece can stand in the middle.
    assert count(notes, f"{text}\n\n{notes}\n\n(d) More.\n\n{notes}") == 0


def test_footnotes_below_the_section_row_are_text(tmp_path):
    path = UNIT + "/1"
    plain = f"(d) The following apply:\n\n(1) {SILENT}\n\n(2) As cited [1].\n\n{NOTE_1}"
    assert sde._guidance_footnote_count(NOTE_1, plain) == 1
    rows = [
        _row(SECTION, body=plain),
        _row(UNIT, body=plain),
        _row(path, body=f"(1) {SILENT}", metadata={FIELD: proof()}),
        _row(UNIT + "/2", body="(2) As cited [1]."),
    ]
    _release, _attestation, text, ev = _candidate(tmp_path, rows, path)
    assert ev.unchanged_since_start(text) is None


@pytest.mark.parametrize(
    "case",
    {
        "the unit prints the number": dict(unit_text=SILENT + " [1]"),
        "a dated last paragraph": dict(
            behind="This section applies from October 1, 2026."
        ),
        "a dated last sentence": dict(
            notes=(NOTE_1, NOTE_2 + " This section applies from October 1, 2026.")
        ),
        "a start in a footnote": dict(
            notes=(NOTE_1, "[2] Paragraph (d) takes effect on October 1, 2026.")
        ),
        "a start without a date in the title": dict(
            notes=(
                "[1] For guidance, see paragraph (d) which takes effect on the day "
                "it is published November 17, 1997 (62 FR 61344).",
                NOTE_2,
            )
        ),
        "a start in the title": dict(
            notes=(
                NOTE_1,
                NOTE_2.replace("Exhibit B", "the rule effective October 2026"),
            )
        ),
        "a second date": dict(
            notes=(NOTE_1, NOTE_2.replace("1997.", "1997, effective May 1, 2026."))
        ),
        "a date without its citation": dict(
            notes=("[1] For guidance, see the memo published May 1, 2026.", NOTE_2)
        ),
        "a gap in the numbers": dict(notes=(NOTE_1, NOTE_2.replace("[2]", "[3]"))),
        "a number twice": dict(notes=(NOTE_1, NOTE_1)),
        "not from one": dict(notes=(NOTE_2,)),
        "a number that no paragraph prints": dict(other="A citizen [1] only."),
        "a dated block between": dict(
            notes=(NOTE_1, "In force from October 1, 2026.", NOTE_2)
        ),
    }.items(),
    ids=lambda case: case[0],
)
def test_other_text_at_the_end_of_a_section_decides(tmp_path, case):
    given = dict(case[1])
    notes = given.pop("notes", (NOTE_1, NOTE_2))
    assert _with_notes(tmp_path, *notes, **given) is None


def test_a_footnote_number_in_the_text_above_the_unit_decides(tmp_path):
    def start(name, lead_in):
        path = UNIT + "/1"
        paragraph = f"(d) {lead_in}\n\n(1) {SILENT}"
        rows = [
            _row(SECTION, body="\n\n".join(("(c) As cited [1].", paragraph, NOTE_1))),
            _row(SECTION + "/c", body="(c) As cited [1]."),
            _row(UNIT, body=paragraph),
            _row(path, body=f"(1) {SILENT}", metadata={FIELD: proof()}),
        ]
        _release, _attestation, text, ev = _candidate(tmp_path / name, rows, path)
        return ev.unchanged_since_start(text)

    assert start("plain", "The following apply:") == date(2017, 1, 1)
    assert start("cited", "The following [1] apply:") is None


CAPTURED = "2026-07-17"


def _starts_with_and_without_the_field(tmp_path, rows, citation):
    """The accepted ones of the proved, the captured and one other day."""

    result = []
    for name in ("with", "without"):
        given = copy.deepcopy(rows)
        if name == "without":
            for row in given:
                row["metadata"].pop(FIELD, None)
        (tmp_path / name).mkdir(parents=True)
        body, ev = _candidate(tmp_path / name, given, citation)[2:]
        result.append(
            [
                day
                for day in (SINCE, "2025-01-17", CAPTURED)
                if not found(
                    module(day, cite=citation), ev, citation=citation, text=body
                )
            ]
        )
    return tuple(result)


def _deep(tmp_path, *others):
    """The unit (d)(3) with the rows ``others`` above it."""

    path = UNIT + "/3"
    rows = [*others, _row(path, metadata={FIELD: proof()})]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, path)
    return ev.unchanged_since_start(body)


def test_every_row_above_the_unit_must_be_stored_with_its_text(tmp_path):
    section = above(f"(d) Deductions. {SILENT}")
    paragraph = _row(UNIT, body=f"(d) Deductions. {SILENT}")
    assert _deep(tmp_path / "both", section, paragraph) == date(2017, 1, 1)
    assert _deep(tmp_path / "none") is None
    assert _deep(tmp_path / "no-paragraph", section) is None
    assert _deep(tmp_path / "no-section", paragraph) is None
    empty = {**_row(SECTION, body=None), "body": None}
    assert _deep(tmp_path / "empty-section", empty, paragraph) is None
    empty = {**_row(UNIT, body=None), "body": None}
    assert _deep(tmp_path / "empty-paragraph", section, empty) is None
    # A heading further up than the nearest row, and a part row without text.
    dated = {**section, "heading": "Deductions from October 1, 2026"}
    assert _deep(tmp_path / "dated-section", dated, paragraph) is None
    part = _row("us/regulation/7/273", body=None, heading="Households in 2026")
    assert _deep(tmp_path / "dated-part", part, section, paragraph) is None


def test_the_heading_of_an_ancestor_by_its_printed_number_decides(tmp_path):
    path = "us/regulation/7/273/9.5"
    url = proof()["compared_version"]["renderer_url"] + ".5"
    version = {**proof()["compared_version"], "renderer_url": url}
    field = proof(compared_version=version, compared="section_without_its_notes")

    def start(name, label, heading):
        rows = [
            _row(SECTION, body="The following rules apply:", heading=heading),
            _row(path, metadata={FIELD: field}),
        ]
        rows[0]["metadata"] = {
            **(rows[0].get("metadata") or {}),
            "section_label": label,
        }
        rows[1]["metadata"]["section_label"] = "273.9.5"
        _release, _attestation, body, ev = _candidate(tmp_path / name, rows, path)
        return ev.unchanged_since_start(body)

    dated = "Effective October 1, 2026"
    assert start("silent", "273.9", "Deductions") == date(2017, 1, 1)
    assert start("dated", "273.9", dated) is None
    assert start("another", "273.8", dated) == date(2017, 1, 1)


def test_the_reader_is_part_of_the_code_that_decides_a_start():
    from axiom_encode.harness import encodebench_starts, surrounding_context
    from axiom_encode.harness import text_unchanged_since as reader

    with_all = encodebench_starts.basis_code()["rule_sha256"]
    for module_ in (reader, surrounding_context):
        read = Path(module_.__file__).read_bytes()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                Path,
                "read_bytes",
                lambda path, file=module_.__file__, data=read, real=Path.read_bytes: (
                    data + b"#" if str(path) == file else real(path)
                ),
            )
            assert encodebench_starts.basis_code()["rule_sha256"] != with_all


def test_rows_that_cannot_be_read_prove_nothing(tmp_path, monkeypatch):
    from axiom_encode import corpus_resolver

    release = _candidate(tmp_path, [above(SILENT), _row(UNIT)], UNIT)[0]
    assert sde._text_above_is_dateless(UNIT, release) is True

    def fail(*_args, **_kwargs):
        raise OSError("unread")

    monkeypatch.setattr(corpus_resolver, "iter_active_local_corpus_rows", fail)
    assert sde._text_above_is_dateless(UNIT, release) is False


def test_a_slice_of_a_stored_row_has_no_proved_date(tmp_path):
    # The text above a slice is not separated from it.
    value = proof(compared="section_without_its_notes")
    rows = [_row(SECTION, body=PARENT_BODY, metadata={FIELD: value})]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, SECTION + "/a")
    assert ev.unchanged_since_start(body) is None
    # The proof of the stored row takes the capture day from none of its slices.
    assert _starts_with_and_without_the_field(tmp_path / "x", rows, SECTION + "/a") == (
        [CAPTURED],
        [CAPTURED],
    )


def test_a_composed_text_has_no_proved_date(tmp_path):
    # A paragraph that was removed between the two rows shows in neither.
    # The proof on the container itself does not cover that either.
    rows = [
        above(f"(1) {SILENT}", f"(2) {OTHER}"),
        {**_row(UNIT, body=None, metadata={FIELD: proof()}), "body": None},
        _row(UNIT + "/1", body=f"(1) {SILENT}", metadata={FIELD: proof()}),
        _row(UNIT + "/2", body=f"(2) {OTHER}", metadata={FIELD: proof()}),
    ]
    release, attestation, body, ev = _candidate(tmp_path, rows, UNIT)
    assert len(attestation["component_rows"]) == 2
    assert sde._text_above_is_dateless(UNIT, release) is True
    assert ev.unchanged_since_start(body) is None
    assert found(module(SINCE), ev, citation=UNIT, text=body) == [(WITHOUT, SINCE)]
    assert found(module("2026-08-01"), ev, citation=UNIT, text=body) == []
    # A row without the field takes nothing away either.
    for index in (1, 2, 3):
        less = copy.deepcopy(rows)
        del less[index]["metadata"][FIELD]
        ev = _candidate(tmp_path / f"less-{index}", less, UNIT)[3]
        assert found(module("2026-08-01"), ev, citation=UNIT, text=body) == []
    # One bad field in the container or in a component bars the capture day.
    for index in (1, 2, 3):
        bad = copy.deepcopy(rows)
        bad[index]["metadata"][FIELD]["note"] = "x"
        ev = _candidate(tmp_path / str(index), bad, UNIT)[3]
        assert found(module("2026-08-01"), ev, citation=UNIT, text=body) == [
            (SNAPSHOT_CHECK, "2026-08-01")
        ]


@pytest.mark.parametrize(
    ("change", "with_field", "without_field"),
    [
        # A start by proof takes the place of the capture day.
        ({}, [SINCE], [CAPTURED]),
        # A dated text above gives no proved start, and the capture day stays.
        (
            {"lead_in": "Beginning October 1, 2025, these apply:"},
            [CAPTURED],
            [CAPTURED],
        ),
        ({"lead_in": "(c) The agency pays it."}, [CAPTURED], [CAPTURED]),
        # What bars the capture day without the field bars it with the field.
        ({"unit_text": SILENT + " It ends on May 1, 2027."}, [], []),
        ({"heading": "Deductions from October 1, 2026"}, [], []),
        ({"extra": {"commencement_date": "2027-04-01"}}, [], []),
        (
            {
                "extra": {"effective_date_note": "Effective October 1, 2024."},
                "lead_in": "Beginning October 1, 2025, these apply:",
            },
            [],
            [],
        ),
        ({"expression_date": "2025-01-17"}, ["2025-01-17"], ["2025-01-17"]),
        # A field of another form is no proof and bars it, whatever stands above.
        ({"field": proof(note="x")}, [], [CAPTURED]),
        ({"field": SINCE}, [], [CAPTURED]),
        (
            {"field": proof(note="x"), "lead_in": "From October 1, 2025:"},
            [],
            [CAPTURED],
        ),
    ],
)
def test_the_field_takes_no_start_without_giving_one(
    tmp_path, change, with_field, without_field
):
    text = f"(d) {change.get('unit_text', SILENT)}"
    lead_in = change.get("lead_in", "The following rules apply:")
    unit_row = {
        **_row(
            UNIT,
            body=text,
            heading=change.get("heading"),
            metadata={FIELD: change.get("field", proof()), **change.get("extra", {})},
        ),
        **(
            {"expression_date": change["expression_date"]}
            if "expression_date" in change
            else {}
        ),
    }
    rows = [_row(SECTION, body=f"{lead_in}\n{text}"), unit_row]
    assert _starts_with_and_without_the_field(tmp_path, rows, UNIT) == (
        with_field,
        without_field,
    )


def test_the_prompt_does_not_offer_the_proved_date(tmp_path):
    """What the model reads does not change until a measured run says so."""

    from tests.test_evals import _write_test_corpus_release

    rows = [above(SILENT), _row(UNIT, metadata={FIELD: proof("2019-04-16")})]
    release = _write_test_corpus_release(tmp_path, rows)
    resolved, workspace, prompt = _sliced_workspace(tmp_path, release, UNIT)
    evidence = workspace.start_date_evidence
    assert evidence == _validator_evidence(release, resolved)
    assert evidence.unchanged_since_start(resolved.body) == date(2019, 4, 16)
    # The row metadata is shown as it is stored; the start rule names no date.
    before, metadata = prompt.split("=== BEGIN Provision metadata", 1)
    _metadata, after = metadata.split("=== END Provision metadata", 1)
    assert "unchanged_since" not in before + after
    assert "2019-04-16" not in before + after


def test_the_check_texts_that_reach_the_model_do_not_name_the_new_basis():
    for check in (
        sde.CHECK_START_WITHOUT_BASIS,
        sde.CHECK_SNAPSHOT_START_WITH_STATED_DATE,
    ):
        assert "unchanged_since" not in check.requires + check.fix
