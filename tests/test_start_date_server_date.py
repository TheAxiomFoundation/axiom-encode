"""The day on which a server last changed a file is no start of a rule.

Each page of the Connecticut SNAP manual has the ``expression_date`` 2026-01-28,
which is the ``source_last_modified`` date of the web server. The rules of the
manual do not begin on that day.
"""

from __future__ import annotations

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
    _sliced_workspace,
    found,
    module,
)

PAGE = "us-ct/manual/dss/snap/benefitperiods"
UNIT = f"{PAGE}/block-1"
SERVER = "2026-01-28"
FLOOR = "2026-08-01"
CAPTURE = "2026-07-17"
FIELD = "source_last_modified"
# The corpus says that the ``expression_date`` states a start.
KIND = {"expression_date_kind": "section-effective"}


def row(path=UNIT, *, body=SILENT, day=SERVER, heading=None, **metadata):
    built = _row(path, body=body, heading=heading, metadata=metadata)
    built["expression_date"] = day
    return built


def starts(tmp_path, *rows, unit=UNIT):
    """Which of the server day, the capture day and the floor are refused."""
    _release, _attestation, body, ev = _candidate(tmp_path, list(rows), unit)
    refused = {
        day: found(module(day, cite=unit), ev, citation=unit, text=body)
        for day in (SERVER, CAPTURE, FLOOR)
    }
    return ev, {
        day: checks[0][0] if checks else None for day, checks in refused.items()
    }


def test_a_connecticut_module_that_starts_on_the_server_day_is_refused(tmp_path):
    ev, refused = starts(tmp_path, row(**{FIELD: SERVER}))
    assert refused == {
        SERVER: WITHOUT,
        CAPTURE: SNAPSHOT_CHECK,
        FLOOR: SNAPSHOT_CHECK,
    }
    assert ev.preferred_metadata_start is None
    assert ev.metadata_dates == frozenset()


@pytest.mark.parametrize(
    "field",
    [
        "source_last_modified",
        "source_file_modified",
        "original_last_modified",
        "source_index_updated",
    ],
)
@pytest.mark.parametrize("value", [SERVER, f"{SERVER}T10:42:07Z"])
def test_each_server_date_field_takes_the_day_away(tmp_path, field, value):
    assert starts(tmp_path, row(**{field: value}))[1][SERVER] == WITHOUT


@pytest.mark.parametrize(
    "metadata",
    [
        # The day is no server date: this check does not judge it.
        KIND,
        {**KIND, FIELD: "2026-02-01"},
        {**KIND, FIELD: "28 January 2026"},
        {**KIND, "nested": {FIELD: SERVER}},
        # A named field states the same day.
        {FIELD: SERVER, "effective_start": SERVER},
        {FIELD: SERVER, "manual_effective_date": SERVER},
    ],
)
def test_another_date_and_a_named_date_stay_a_basis(tmp_path, metadata):
    assert starts(tmp_path, row(**metadata))[1] == {
        SERVER: None,
        CAPTURE: SNAPSHOT_CHECK,
        FLOOR: SNAPSHOT_CHECK,
    }


def test_the_capture_day_stays_a_start_beside_a_later_server_day(tmp_path):
    """The field alone bars the snapshot, as before; it takes no date away."""
    ev, refused = starts(tmp_path, row(day=CAPTURE, **{FIELD: "2026-07-20"}))
    assert ev.server_dates == frozenset()
    assert refused[FLOOR] == SNAPSHOT_CHECK
    ev, refused = starts(tmp_path / "b", row(day=CAPTURE, **{FIELD: CAPTURE}))
    assert refused == {SERVER: WITHOUT, CAPTURE: None, FLOOR: None}
    assert ev.server_dates == frozenset()


def test_a_named_date_is_offered_beside_the_server_field(tmp_path):
    fields = {FIELD: SERVER, "effective_start": SERVER}
    ev, _refused = starts(tmp_path, row(**fields))
    offered = sde.available_start_bases_text(ev, SILENT)
    assert f"`{SERVER}` (corpus `effective_start`" in offered
    assert "no basis by its corpus field" not in offered


@pytest.mark.parametrize(
    "printed",
    [
        "Effective Date: 01/28/2026",
        "Effective January 28, 2026, the period is 12 months.",
    ],
)
def test_a_start_that_the_unit_prints_counts(tmp_path, printed):
    body = f"{SILENT}\n{printed}"
    assert starts(tmp_path, row(body=body, **{FIELD: SERVER}))[1][SERVER] is None


def test_the_date_of_the_section_in_another_row_is_not_seen(tmp_path):
    """A stated limit: the unit stays refused, and the issue says why."""
    rows = [
        row(PAGE, body=""),
        row(**{FIELD: SERVER}),
        row(f"{PAGE}/block-2", body="Effective Date: 12/15/2025", **{FIELD: SERVER}),
    ]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, UNIT)
    for day in (SERVER, "2025-12-15"):
        issues = sde.date_silent_start_issues(
            module(day, cite=UNIT),
            body,
            corpus_citation_path=UNIT,
            evidence=ev,
            raw_content=str(module(day, cite=UNIT)),
        )
        assert [str(item.check).endswith("start-without-basis") for item in issues] == [
            True
        ]
        said = str(issues[0])
        reason = said.split("Bases this unit offers")[0]
        assert ("the corpus `expression_date`" in reason) == (day == SERVER)
        assert "the publisher's server last changed the file" in said
        assert "in another corpus row, which this check does not read" in said


def test_a_composed_unit_reads_each_of_its_rows(tmp_path):
    def rows(second):
        return [
            {**row(PAGE, day=CAPTURE), "body": None},
            row(day=CAPTURE),
            row(f"{PAGE}/block-2", body="(2) It ends then.", **KIND, **second),
        ]

    ev, refused = starts(tmp_path / "a", *rows({}), unit=PAGE)
    assert ev.server_dates == frozenset() and refused[SERVER] is None
    ev, refused = starts(tmp_path / "b", *rows({FIELD: SERVER}), unit=PAGE)
    assert refused == {
        SERVER: WITHOUT,
        CAPTURE: SNAPSHOT_CHECK,
        FLOOR: SNAPSHOT_CHECK,
    }


@pytest.mark.parametrize("replaces", [False, True])
def test_the_manifest_writer_refuses_the_server_day(tmp_path, replaces):
    release, attestation, body, _ev = _candidate(
        tmp_path, [row(**{FIELD: SERVER})], UNIT
    )
    raw = yaml.safe_dump(module(SERVER, cite=UNIT), sort_keys=False)
    replaced = sde.ReplacedModule("us-ct/policies/x.yaml", raw) if replaces else None
    with pytest.raises(ValueError, match="no start basis"):
        sbm.promotion_start_basis(
            corpus_citation_path=UNIT,
            rulespec_content=raw,
            source_text=body,
            source_attestation=attestation,
            local_corpus_release=release,
            replaced_module=replaced,
        )


def test_the_prompt_text_does_not_change(tmp_path, monkeypatch):
    """The model input is as before; a change of it needs a measurement."""
    release = _candidate(tmp_path / "r", [row(**{FIELD: SERVER})], UNIT)[0]

    def built(name):
        monkeypatch.chdir(tmp_path)
        _unit, workspace, prompt = _sliced_workspace(tmp_path / name, release, UNIT)
        text = str(prompt).replace(str(tmp_path / name), "<root>")
        assert f"`{SERVER}`" in text
        return workspace.start_date_evidence, text

    checked, with_check = built("with")
    monkeypatch.setattr(sde, "_server_dates", lambda _records: frozenset())
    unchecked, without_check = built("without")
    assert checked.server_dates and not unchecked.server_dates
    assert with_check == without_check
