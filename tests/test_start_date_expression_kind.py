"""An ``expression_date`` is a start only when its row says that it states one."""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import start_date_evidence as sde
from tests.test_start_date_basis import (
    SILENT,
    SNAPSHOT_CHECK,
    WITHOUT,
    _candidate,
    _row,
    found,
    module,
)

DAY = "2025-10-01"
CAPTURE = "2026-07-17"
PAGE = "us-xx/manual/agency/snap/page"
UNIT = f"{PAGE}/block-1"


def row(path=UNIT, *, body=SILENT, day=DAY, as_of="2026-07-17", **metadata):
    built = _row(path, body=body, metadata=metadata)
    return {**built, "expression_date": day, "source_as_of": as_of}


# A line of another row of the page, which the corpus cites for the date.
LINE = f"{PAGE}/block-9"
PROOF = {
    "section_date_text": "Revised October 1, 2025",
    "section_date_citation_path": LINE,
}


def refused(tmp_path, *rows, start=DAY, unit=UNIT):
    """The check that refuses ``start`` on the unit, with the evidence."""
    _release, _attestation, body, ev = _candidate(tmp_path, list(rows), unit)
    checks = found(module(start, cite=unit), ev, citation=unit, text=body)
    return (checks[0][0] if checks else None), ev, body


# -- Known-bad: rows as the corpus has them today -----------------------------


def test_the_file_name_day_of_the_arkansas_manual_is_no_start(tmp_path):
    unit = "us-ar/manual/dhs/snap-policy-manual/section-4110"
    page = row(unit, day="2026-07-01", as_of="2026-09-11")
    check, ev, body = refused(tmp_path, page, start="2026-07-01", unit=unit)
    assert check == WITHOUT
    assert ev.preferred_metadata_start is None
    offered = sde.available_start_bases_text(ev, body)
    assert f"`2026-07-01` (corpus `expression_date`), {REASON}" in offered


def test_the_download_day_of_the_new_york_rules_is_no_start(tmp_path):
    unit = "us-ny/regulation/18-nycrr/387.9"
    page = row(
        unit,
        day="2026-07-17",
        as_of="2026-09-01",
        verified_current_on="2026-07-17",
        current_through="2021-09-15",
    )
    assert refused(tmp_path, page, start="2026-07-17", unit=unit)[0] == WITHOUT


def test_the_issue_day_of_a_missouri_memo_is_no_start(tmp_path):
    """Memo IM-143: issued in December, and its rule starts in January."""
    unit = "us-mo/guidance/dss/im-143-2022/block-1"
    body = "Effective January 1, 2023, the household gets the higher amount."
    for name, kind in (
        ("today", {}),
        ("kind", {"expression_date_kind": "document-issued"}),
    ):
        page = row(unit, body=body, day="2022-12-05", as_of="2026-09-01", **kind)
        where = tmp_path / name
        where.mkdir()
        assert refused(where, page, start="2022-12-05", unit=unit)[0] == WITHOUT
        other = tmp_path / f"{name}-printed"
        other.mkdir()
        assert refused(other, page, start="2023-01-01", unit=unit)[0] is None


REASON = sde.UNEXPLAINED_EXPRESSION_REASON
REVISED = sde.REVISION_DATE_FIELD


# -- What makes it a start ----------------------------------------------------


@pytest.mark.parametrize("kind", ["section-effective", "document-effective"])
def test_a_start_kind_makes_the_date_a_basis(tmp_path, kind):
    check, ev, _body = refused(tmp_path, row(expression_date_kind=kind))
    assert check is None
    assert ev.preferred_metadata_start == date(2025, 10, 1)
    assert ev.metadata_dates == {date(2025, 10, 1)}


@pytest.mark.parametrize(
    "kind",
    [
        "document-issued",
        "document-edition",
        "document-current-through",
        "document-newest-revision",
        "change-list-newest",
        "page-stamp",
        "capture",
        "Section-Effective",
        "effective",
        "",
        None,
        True,
        ["section-effective"],
        {"kind": "section-effective"},
    ],
)
def test_no_other_kind_makes_it_a_basis_also_not_beside_a_tax_year(tmp_path, kind):
    page = row(day="2026-01-01", expression_date_kind=kind, tax_year=2026)
    check, ev, _body = refused(tmp_path, page, start="2026-01-01")
    assert check == WITHOUT
    assert ev.preferred_metadata_start is None


def test_a_section_revision_is_read_as_the_revision_date_of_the_page(tmp_path):
    def result(name, body=SILENT, kind="section-revision", **metadata):
        where = tmp_path / name
        where.mkdir()
        page = row(body=body, expression_date_kind=kind, **metadata)
        line = row(LINE, body="Revised October 1, 2025", day="2026-07-17")
        return refused(where, page, line)

    printed = f"Revised October 1, 2025\n{SILENT}"
    assert result("printed", printed)[0] is None
    # The conditions of a revision date: the page prints its line, and neither a
    # field nor the text gives an effective date.
    check, ev, _body = result("silent")
    assert check == WITHOUT and ev.unproved_revision_dates == {date(2025, 10, 1)}
    assert result("field", printed, effective_date="2024-07-01")[0] == WITHOUT
    text = f"Revised October 1, 2025. Effective July 1, 2024, {SILENT}"
    assert result("text", text)[0] == WITHOUT
    # It is no start on the day of a server date, and an empty field changes nothing.
    server = {"source_last_modified": DAY}
    check, ev, _body = result("server", **server)
    assert check == WITHOUT and ev.stated_metadata.dates == ()
    assert result("server-proof", **server, **PROOF)[0] == WITHOUT
    assert result("proof", **PROOF)[0] is None
    assert result("empty", manual_revision_date=None, **PROOF)[0] is None
    assert result("blank", manual_revision_date=" ", **PROOF)[0] is None
    # A named revision field on the row decides.
    assert (
        result("named", manual_revision_date="2025-09-01")[1].stated_metadata.dates
    ) == ((sde.REVISION_DATE_FIELD, date(2025, 9, 1)),)


@pytest.mark.parametrize("on_the_unit_row", [False, True])
def test_a_server_day_of_one_row_refuses_the_revision_of_another(
    tmp_path, on_the_unit_row
):
    server = {"source_last_modified": DAY}
    line = row(f"{PAGE}-2/block-9", body="Revised October 1, 2025", day="2026-07-17")
    proof = {**PROOF, "section_date_citation_path": line["citation_path"]}

    def result(name, fields):
        unit_row = row(PAGE, **fields) if on_the_unit_row else row(PAGE, day=CAPTURE)
        second = {} if on_the_unit_row else fields
        rows = [
            {**unit_row, "body": None},
            row(expression_date_kind="section-revision", **proof),
            row(
                f"{PAGE}/block-2",
                body="(2) It ends then.",
                day=CAPTURE if on_the_unit_row else DAY,
                **second,
            ),
            line,
        ]
        (tmp_path / name).mkdir()
        return refused(tmp_path / name, *rows, unit=PAGE)

    assert result("without", {})[0] is None
    assert result("with", server)[0] == WITHOUT


@pytest.mark.parametrize("year", [2026, "2026"])
def test_january_first_of_the_tax_year_is_a_basis_without_a_kind(tmp_path, year):
    page = row(day="2026-01-01", tax_year=year)
    assert refused(tmp_path, page, start="2026-01-01")[0] is None


@pytest.mark.parametrize(
    ("day", "year"),
    [
        ("2026-01-02", 2026),
        ("2026-07-01", 2026),
        ("2025-01-01", 2026),
        ("2026-01-01", 2025),
        ("2026-01-01", "2026-27"),
        ("2026-01-01", 2026.0),
        ("2026-01-01", True),
        ("2026-01-01", None),
        ("2026-01-01", [2026]),
    ],
)
def test_another_day_or_year_is_no_basis(tmp_path, day, year):
    assert refused(tmp_path, row(day=day, tax_year=year), start=day)[0] == WITHOUT


@pytest.mark.parametrize(
    ("marker", "check"),
    [("2025-09", None), ("2025-10", WITHOUT), ("2025", WITHOUT), (None, WITHOUT)],
)
@pytest.mark.parametrize("kind", ["section-effective", "section-revision"])
def test_the_month_marker_of_the_expression_date_must_fit(
    tmp_path, kind, marker, check
):
    page = row(
        body=f"(9/25)\n{SILENT}" if kind == "section-effective" else SILENT,
        expression_date_kind=kind,
        expression_date_month_only=marker,
    )
    _check, ev, _body = refused(tmp_path, page)
    accepted = ev.metadata_dates | ev.unproved_revision_dates
    assert accepted == ({date(2025, 10, 1)} if check is None else frozenset())


def test_a_kind_on_the_capture_day_changes_nothing(tmp_path):
    page = row(day="2026-07-17", expression_date_kind="section-effective")
    _check, ev, body = refused(tmp_path, page)
    assert ev.metadata_dates == frozenset() and ev.snapshot_permitted(body)


# -- Composed units, the snapshot, the texts ----------------------------------


@pytest.mark.parametrize("both", [False, True])
def test_every_component_row_with_the_date_must_say_what_it_is(tmp_path, both):
    kind = {"expression_date_kind": "section-effective"}
    rows = [
        {**row(PAGE, day="2026-07-17"), "body": None},
        row(**kind),
        row(f"{PAGE}/block-2", body="(2) It ends then.", **(kind if both else {})),
    ]
    check, ev, _body = refused(tmp_path, *rows, unit=PAGE)
    assert check == (None if both else WITHOUT)
    assert ev.unexplained_component_dates == (
        frozenset() if both else {date(2025, 10, 1)}
    )


def test_a_refused_date_still_bars_the_capture_day(tmp_path):
    check, ev, body = refused(tmp_path, row(), start="2026-08-01")
    assert check == SNAPSHOT_CHECK
    assert "does not state it as a start" in str(ev.snapshot_barriers(body))


def test_the_issue_gives_the_reason(tmp_path):
    _check, ev, body = refused(tmp_path, row())
    payload = module(DAY, cite=UNIT)
    (issue,) = sde.date_silent_start_issues(
        payload,
        body,
        corpus_citation_path=UNIT,
        evidence=ev,
        imported_symbol_contents=(),
        raw_content=yaml.safe_dump(payload, sort_keys=False),
    )
    assert f"which is no basis for this unit: {REASON}" in str(issue)


@pytest.mark.parametrize(
    "metadata",
    [
        {"expression_date_kind": "document-edition"},
        {"effective_date": DAY, "effective_date_month_only": "2025-10"},
        {
            "expression_date_kind": "section-effective",
            "expression_date_month_only": "2025-10",
        },
        {"revision_effective_date": DAY},
    ],
)
def test_the_reason_is_true_for_each_form_that_does_not_count(tmp_path, metadata):
    check, ev, body = refused(tmp_path, row(**metadata))
    assert check == WITHOUT
    assert ev.unexplained_expressions == (date(2025, 10, 1),)
    assert "a `_month_only` marker must fit its date" in sde.refused_dates_text(ev)


def test_an_overridden_date_and_a_wrong_marker_have_their_own_reason(tmp_path):
    fields = {"compiled_through_date": DAY, "effective_date": "2024-07-01"}
    (tmp_path / "a").mkdir()
    check, ev, _body = refused(tmp_path / "a", row(**fields))
    assert check == WITHOUT
    assert ev.unexplained_expressions == ()
    assert ev.overridden_currency_dates == {date(2025, 10, 1)}
    fields = {REVISED: DAY, f"{REVISED}_month_only": "2025-10"}
    (tmp_path / "b").mkdir()
    page = row(day="2026-07-17", body=f"Revised October 1, 2025\n{SILENT}", **fields)
    check, ev, _body = refused(tmp_path / "b", page)
    assert check == WITHOUT
    text = sde.refused_dates_text(ev)
    assert sde.REVISION_MARKER_REASON in text and "effective date" not in text


def test_an_unexplained_date_gives_a_wrongly_marked_revision_no_support(tmp_path):
    fields = {REVISED: DAY, f"{REVISED}_month_only": "2025-10"}
    page = row(body=f"Revised October 1, 2025\n{SILENT}", **fields)
    assert refused(tmp_path, page)[0] == WITHOUT


def test_each_date_of_the_component_rows_is_named(tmp_path):
    rows = [
        {**row(PAGE, day="2026-07-17"), "body": None},
        row(day="2024-07-01"),
        row(f"{PAGE}/block-2", body="(2) It ends then."),
    ]
    _check, ev, _body = refused(tmp_path, *rows, unit=PAGE)
    assert ev.unexplained_expressions == (date(2024, 7, 1), date(2025, 10, 1))
    assert ev.overridden_currency_dates == frozenset()


def test_the_kind_of_a_stated_expression_date_stays_unclear(tmp_path):
    _check, ev, body = refused(tmp_path, row(expression_date_kind="section-effective"))
    start = date(2025, 10, 1)
    assert sde.start_kind(ev, start, "metadata", source_text=body) == "unclear"


def test_the_manifest_writer_refuses_the_date(tmp_path):
    release, attestation, body, _ev = _candidate(tmp_path, [row()], UNIT)
    raw = yaml.safe_dump(module(DAY, cite=UNIT), sort_keys=False)
    with pytest.raises(ValueError, match="no start basis"):
        sbm.promotion_start_basis(
            corpus_citation_path=UNIT,
            rulespec_content=raw,
            source_text=body,
            source_attestation=attestation,
            local_corpus_release=release,
            replaced_module=None,
        )
