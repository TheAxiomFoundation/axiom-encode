"""Amounts of a month that only the title of their section names.

The payment tables of POMS SI 01415.050 to .058 are silent about their year. The
section title has it ("... for January 2018"), and the row metadata has the date
of the web page (August 2024). The 2018 amounts do not start in 2024.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest
import yaml

from axiom_encode import corpus_resolver
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.start_date_evidence import title_month
from tests.test_start_date_basis import (
    SILENT,
    SNAPSHOT_CHECK,
    WITHOUT,
    _candidate,
    _row,
    _sliced_workspace,
    found,
    module,
)


@pytest.fixture(autouse=True)
def _read_as_main(monkeypatch):
    # These tests pin the reading of main. The start forms that a manual, policy or
    # guidance unit needs for a `printed` basis (#2941) are tested, with a guard
    # against any start that this reading refuses, in test_manual_start_forms.py.
    monkeypatch.setattr(sde, "needs_printed_start_form", lambda paths: False)


SERIES = "us/manual/ssa/poms/si"
PROGRAMS = "Federally Administered Optional Supplementary Payment Programs"
# Section, title and page date, as the corpus release of 20 December 2026 holds them.
SECTIONS = {
    "01415.050": (f"{PROGRAMS} for January 2018 Payment Levels", "2024-08-13"),
    "01415.055": (
        "Federally Administered Optional Supplemental Payment Programs for January 2023",
        "2024-08-15",
    ),
    "01415.056": (f"{PROGRAMS} for January 2024", "2024-08-26"),
    "01415.057": (f"{PROGRAMS} for January 2025", "2024-12-23"),
    "01415.058": (f"{PROGRAMS} for January 2026", "2026-06-28"),
}
# The 64 payment tables that the encode queue held on 27 December 2026.
BLOCKS = {
    "01415.050": tuple(
        f"block-{n}"
        for n in (4, 5, 8, 9, 12, 13, 16, 17, 24, 25, 28, 29, 30, 32, 37, 40, 41, 47)
    ),
    "01415.055": tuple(
        f"block-{n}" for n in (4, 5, 8, 9, 17, 24, 25, 28, 29, 30, 32, 40, 41, 47)
    ),
    "01415.056": tuple(
        f"block-{n}" for n in (5, 9, 10, 13, 14, 18, 26, 29, 30, 31, 33, 41, 42, 47, 48)
    ),
    "01415.057": tuple(
        f"block-{n}"
        for n in (4, 8, 9, 12, 13, 17, 24, 25, 28, 29, 32, 33, 36, 40, 41, 46, 47)
    ),
}
PAST = [(section, block) for section, blocks in BLOCKS.items() for block in blocks]
TABLE = "Living arrangement Federal benefit rate State supplement A 750.00 160.72"


def _section(number, title, page_date, *, blocks=("block-12",), body=TABLE):
    path = f"{SERIES}/{number}"
    metadata = {"effective_date_printed": page_date}
    rows = [
        _row(path, body="", heading=f"POMS SI {number}: {title}", metadata=metadata)
    ]
    rows += [_row(f"{path}/{block}", body=body, metadata=metadata) for block in blocks]
    return [{**row, "expression_date": page_date} for row in rows]


@pytest.fixture(scope="module")
def series(tmp_path_factory):
    rows = [
        row
        for number, (title, page_date) in SECTIONS.items()
        for row in _section(
            number, title, page_date, blocks=BLOCKS.get(number, ("block-12",))
        )
    ]
    from tests.test_evals import _write_test_corpus_release

    return _write_test_corpus_release(tmp_path_factory.mktemp("series"), rows)


def _evidence(release, unit):
    resolved = corpus_resolver.resolve_local_corpus_source(unit, release)
    metadata = {"source_attestation": resolved.to_attestation()}
    return resolved.body, sde.candidate_start_date_evidence(unit, metadata, release)


def _issues(tmp_path, rows, unit, start):
    _release, _attestation, body, ev = _candidate(tmp_path, rows, unit)
    return found(module(start, cite=unit), ev, citation=unit, text=body)


def test_the_queue_held_64_units():
    assert {section: len(blocks) for section, blocks in BLOCKS.items()} == {
        "01415.050": 18,
        "01415.055": 14,
        "01415.056": 15,
        "01415.057": 17,
    }


@pytest.mark.parametrize(("section", "block"), PAST)
def test_the_page_date_starts_no_past_amounts(series, section, block):
    unit = f"{SERIES}/{section}/{block}"
    page_date = SECTIONS[section][1]
    body, ev = _evidence(series, unit)
    assert found(module(page_date, cite=unit), ev, citation=unit, text=body) == [
        (WITHOUT, page_date)
    ]
    assert ev.metadata_dates == frozenset()
    assert ev.preferred_metadata_start is None
    # Neither do they start on the capture day.
    assert not ev.snapshot_permitted(body)


def test_the_amounts_of_this_year_start_on_the_page_date(series):
    unit = f"{SERIES}/01415.058/block-12"
    body, ev = _evidence(series, unit)
    assert found(module("2026-06-28", cite=unit), ev, citation=unit, text=body) == []


def test_the_finding_names_the_title_and_the_section_that_replaces_it(series):
    def message(section):
        unit = f"{SERIES}/{section}/{BLOCKS[section][0]}"
        page_date = SECTIONS[section][1]
        body, ev = _evidence(series, unit)
        payload = module(page_date, cite=unit)
        [issue] = sde.start_basis_issues(
            payload, body, corpus_citation_path=unit, evidence=ev
        )
        return str(issue)

    assert f"`{SERIES}/01415.058` replaces them" in message("01415.056")
    # Its title has other words, so the 12 months refuse it.
    assert "`2024-08-15` is not in the 12 months from it" in message("01415.055")


@pytest.mark.parametrize(
    ("page_date", "refused"),
    [
        ("2024-12-31", True),
        ("2024-02-29", True),
        ("2025-01-01", False),
        ("2025-12-31", False),
        ("2026-01-01", True),
    ],
)
def test_a_start_lies_in_the_12_months_from_the_title_month(
    tmp_path, page_date, refused
):
    rows = _section("01415.057", SECTIONS["01415.057"][0], page_date)
    issues = _issues(tmp_path, rows, rows[1]["citation_path"], page_date)
    assert issues == ([(WITHOUT, page_date)] if refused else [])


@pytest.mark.parametrize(
    ("start", "basis"), [("2023-05-01", None), ("2026-02-01", "carried")]
)
def test_a_carried_start_must_be_of_the_title_months(tmp_path, start, basis):
    path = "us/guidance/agency/pay"
    unit = f"{path}/block-1"
    rows = [
        _row(path, body="", heading="Pay for January 2026"),
        _row(unit, body=SILENT),
    ]
    ev = _candidate(tmp_path, rows, unit)[3]
    payload = module(start, cite=unit)
    raw = yaml.safe_dump(payload, sort_keys=False)
    replaced = sde.ReplacedModule(f"{unit}.yaml", raw)
    ev = replace(ev, replaced_module=replaced, texts_above=())
    record = sde.module_start_bases(payload, SILENT, evidence=ev, raw_content=raw)[0]
    assert record.basis == basis
    if basis is None:
        assert "`2023-05-01` is not in the 12 months from it" in record.carry_refusal


@pytest.mark.parametrize(
    ("tail", "month"),
    [
        ("\u2014 January 1999 Payment Levels", date(1999, 1, 1)),
        ("\u2014 1/00 Payment Levels", date(2000, 1, 1)),
        ("- 1/03 Payment Levels", date(2003, 1, 1)),
        ("for 01/09 Payment Levels", date(2009, 1, 1)),
        ("for 01-11 Payment Levels", date(2011, 1, 1)),
        ("for July 2015", date(2015, 7, 1)),
    ],
)
def test_the_older_sections_of_the_series_are_in_the_form(tmp_path, tail, month):
    words, read = title_month(f"{PROGRAMS} {tail}")
    assert (words.strip(), read) == (PROGRAMS, month)
    rows = _section("01415.047", f"{PROGRAMS} {tail}", "2024-08-08")
    unit = rows[1]["citation_path"]
    assert _issues(tmp_path, rows, unit, "2024-08-08") == [(WITHOUT, "2024-08-08")]


def test_the_title_month_itself_is_a_start_also_with_a_later_section(tmp_path):
    rows = _section("01415.057", SECTIONS["01415.057"][0], "2025-01-01")
    rows += _section("01415.058", *SECTIONS["01415.058"])
    assert _issues(tmp_path, rows, rows[1]["citation_path"], "2025-01-01") == []


def test_the_refusal_names_no_effective_date_that_nothing_states(tmp_path):
    title = SECTIONS["01415.050"][0]
    rows = _section("01415.050", title, "2024-08-13")
    for row in rows:
        row["metadata"] = {"manual_revision_date": "2024-08-13"}
    unit = rows[1]["citation_path"]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, unit)
    assert ev.revision_dates == {date(2024, 8, 13)}
    assert ev.refused_revision_dates == ()
    note = sde.refused_dates_text(ev)
    assert "an effective date is stated" not in note
    assert f"`POMS SI 01415.050: {title}` names the month of the amounts" in note
    assert note in sde.available_start_bases_text(ev, body)


def test_the_note_names_the_refusal_when_the_capture_day_would_pass(tmp_path):
    rows = _section("01415.058", SECTIONS["01415.058"][0], "2025-12-23")
    ev = _candidate(tmp_path, rows, rows[1]["citation_path"])[3]
    assert ev.title_refusal(ev.source_as_of) is None
    assert "`2025-12-23` is not in the 12 months from it" in sde.refused_dates_text(ev)


def test_the_calendar_floor_is_refused_like_the_capture_day(tmp_path):
    path = f"{SERIES}/01415.058"
    rows = [
        _row(path, body="", heading=f"{PROGRAMS} for August 2025"),
        _row(f"{path}/block-12", body=SILENT),
    ]
    unit = f"{path}/block-12"
    ev = _candidate(tmp_path / "evidence", rows, unit)[3]
    assert ev.title_refusal(date(2026, 7, 17)) is None
    assert _issues(tmp_path / "floor", rows, unit, "2026-08-01") == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]


@pytest.mark.parametrize(
    "title",
    [
        "Exceptions to Counting Trusts Established on or after January 1, 2000",
        "Pay and Allowances Effective on or after September 1, 2008",
        "Kansas Manual (MKEESM), July 2020 edition: 1110 Program Descriptions",
        "Counties Nonexempt - January 2003 through February 2005",
        "October 1981 - March 1982",
        "Applying Specific October 1972 State Plan Rules",
        "Couple Has a Monthly Rate of $25 After September 1976",
        "Food Stamp Changes, December 2020",
        "Processing Resource Transfers Occurring Before 12/14/99",
        "Dependent's portion for 7/90",
    ],
)
def test_other_titles_with_a_month_take_nothing_away(tmp_path, title):
    assert title_month(title) is None
    rows = _section("00820.400", title, "2024-05-29")
    assert _issues(tmp_path, rows, rows[1]["citation_path"], "2024-05-29") == []


def test_a_later_section_replaces_only_its_own_series(tmp_path):
    older = _section("01415.056", SECTIONS["01415.056"][0], "2024-08-26")
    unit = older[1]["citation_path"]

    def refused(name, *later):
        return bool(_issues(tmp_path / name, [*older, *later], unit, "2024-08-26"))

    assert not refused("alone")
    assert refused("later", *_section("01415.057", *SECTIONS["01415.057"]))
    # The month of the later table has not begun on the capture day in July 2026.
    ahead = (f"{PROGRAMS} for August 2026", "2026-07-01")
    assert not refused("ahead", *_section("01415.059", *ahead))
    other = ("Mandatory State Supplements for January 2025", "2025-01-02")
    assert not refused("other title", *_section("01415.059", *other))
    earlier = (f"{PROGRAMS} for January 2020", "2024-08-15")
    assert not refused("earlier", *_section("01415.052", *earlier))


def test_a_date_that_the_unit_prints_is_not_judged(tmp_path):
    title, page_date = SECTIONS["01415.050"]
    body = f"Payment levels effective January 1, 2018: {TABLE}"
    rows = _section("01415.050", title, page_date, body=body)
    unit = rows[1]["citation_path"]
    assert _issues(tmp_path / "printed", rows, unit, "2018-01-01") == []
    assert _issues(tmp_path / "page", rows, unit, page_date) == [(WITHOUT, page_date)]


def test_the_title_bars_the_capture_day(tmp_path):
    path = f"{SERIES}/01415.056"
    rows = [
        _row(path, body="", heading=SECTIONS["01415.056"][0]),
        _row(f"{path}/block-12", body=SILENT),
    ]
    start = "2026-08-01"
    assert _issues(tmp_path, rows, f"{path}/block-12", start) == [
        (SNAPSHOT_CHECK, start)
    ]


def test_rows_that_cannot_be_read_support_no_page_date(tmp_path, monkeypatch):
    rows = _section("01415.058", *SECTIONS["01415.058"])
    unit = rows[1]["citation_path"]
    release, _attestation, _body, ev = _candidate(tmp_path, rows, unit)
    assert ev.metadata_dates == {date(2026, 6, 28)}

    def fail(*_args, **_kwargs):
        raise OSError("unread")

    monkeypatch.setattr(corpus_resolver, "iter_active_local_corpus_rows", fail)
    assert sde._title_months(unit, release, date(2026, 7, 17)) is None
    unread = sde.replace(ev, title_months=None)
    assert unread.metadata_dates == frozenset()
    assert unread.title_refusal(date(2026, 6, 28)) is not None


@pytest.mark.parametrize(
    ("page_date", "offered"),
    [("2024-08-13", "2024-08-13"), ("2026-07-17", "2026-08-01")],
)
def test_the_first_prompt_is_the_same_with_and_without_the_check(
    tmp_path, monkeypatch, page_date, offered
):
    """A date that the check refuses, and the capture day (the snapshot floor)."""

    title = SECTIONS["01415.050"][0]
    rows = _section("01415.050", title, page_date, body=SILENT)
    if page_date == "2026-07-17":
        rows = [{**row, "metadata": {}} for row in rows]
    unit = rows[1]["citation_path"]
    release = _candidate(tmp_path, rows, unit)[0]

    def built(name):
        monkeypatch.chdir(tmp_path)
        _unit, workspace, prompt = _sliced_workspace(tmp_path / name, release, unit)
        text = str(prompt).replace(str(tmp_path / name), "<root>")
        assert f"`{offered}`" in text
        return workspace.start_date_evidence, text

    checked, with_check = built("with")
    monkeypatch.setattr(sde, "_title_months", lambda *_args: ())
    unchecked, without_check = built("without")
    assert checked.title_months and not unchecked.title_months
    assert sde.available_start_bases_text(
        checked, SILENT
    ) != sde.available_start_bases_text(unchecked, SILENT)
    assert with_check == without_check
