"""A corpus revision date counts only with a printed line that has it.

The Kentucky SNAP manual has the newest revision of the whole volume, 2026-07-01,
as ``manual_revision_date`` on each page. A page that prints "R. 6/15/26" was not
revised on that day.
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

SECTION = "us-ky/manual/dcbs/dfs/volume-ii-snap"
UNIT = f"{SECTION}/page-62"
FIRST = f"{SECTION}/page-61"
VOLUME = "2026-07-01"
OWN = "2026-06-15"
FLOOR = "2026-08-01"
LINE = "MS 2700 - R. 7/1/26"


def row(path=UNIT, *, body=SILENT, day=VOLUME, expression=None, **metadata):
    built = _row(path, body=body, metadata={"manual_revision_date": day, **metadata})
    built["expression_date"] = expression or day
    return built


def starts(tmp_path, *rows, unit=UNIT):
    _release, _attestation, body, ev = _candidate(tmp_path, list(rows), unit)
    checks = {
        day: found(module(day, cite=unit), ev, citation=unit, text=body)
        for day in (VOLUME, OWN, FLOOR)
    }
    return ev, {day: got[0][0] if got else None for day, got in checks.items()}


def test_a_kentucky_page_with_an_older_line_does_not_start_on_the_volume_date(tmp_path):
    ev, refused = starts(tmp_path, row(body=f"MS 2700 - R. 6/15/26\n{SILENT}"))
    # The page's own revision stamp is in no start form: no `printed` start in a
    # manual (test_manual_start_forms.py).
    assert refused == {VOLUME: WITHOUT, OWN: WITHOUT, FLOOR: SNAPSHOT_CHECK}
    assert ev.metadata_dates == frozenset() and ev.preferred_metadata_start is None


def test_a_page_without_a_line_has_no_start(tmp_path):
    ev, refused = starts(tmp_path, row())
    assert refused == {VOLUME: WITHOUT, OWN: WITHOUT, FLOOR: SNAPSHOT_CHECK}
    issues = sde.date_silent_start_issues(
        module(VOLUME, cite=UNIT),
        SILENT,
        corpus_citation_path=UNIT,
        evidence=ev,
        raw_content=str(module(VOLUME, cite=UNIT)),
    )
    said = str(issues[0]).split("Bases this unit offers")[0]
    assert "the unit text does not print this day as a date that can be" in said
    assert "effective date is stated" not in said
    offered = sde.available_start_bases_text(ev, SILENT)
    assert (
        f"no basis by its corpus field: `{VOLUME}` (corpus `manual_revision_date`)"
        in offered
    )


def test_an_effective_date_in_the_text_stays_the_named_reason(tmp_path):
    body = f"{SILENT}\nEffective June 15, 2026, the period is 12 months."
    ev, refused = starts(tmp_path, row(body=body))
    assert refused[VOLUME] == WITHOUT and refused[OWN] is None
    assert ev.unprinted_revision_dates and not ev.unproved_revision_dates
    offered = sde.available_start_bases_text(ev, body)
    assert "because an effective date is stated" in offered
    assert "newest revision of the whole volume" not in offered


@pytest.mark.parametrize(
    "words",
    [
        "Cases opened before July 1, 2026 keep it.",
        "See 62 FR 61344, July 1, 2026.",
        "See PM 07-01-26.",
    ],
)
def test_another_print_of_the_day_does_not_prove_the_field(tmp_path, words):
    body = f"MS 2700 - R. 6/15/26\n{SILENT}\n{words}"
    manual = {"program_manual_toc_url": "https://example.org/pm"}
    assert starts(tmp_path, row(body=body, **manual))[1][VOLUME] == WITHOUT


@pytest.mark.parametrize("title", [False, True])
def test_a_date_that_was_refused_before_gets_no_new_way(tmp_path, title):
    """An effective date or a title above refuses it, also beside a proof atom."""
    if title:
        rows = [_row(SECTION, body="", heading="Allotments for January 2018"), row()]
    else:
        fields = {"manual_effective_date": "2025-10-01"}
        rows = [row(expression="2025-10-01", **fields)]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, UNIT)
    payload = module(VOLUME, excerpt="Revised July 1, 2026", cite=UNIT)
    assert found(payload, ev, citation=UNIT, text=body)[0][0] == WITHOUT
    assert ev.unprinted_revision_dates and not ev.unproved_revision_dates


@pytest.mark.parametrize("printed", [True, False])
def test_an_expression_date_gives_an_overridden_revision_date_no_support(
    tmp_path, printed
):
    """An effective field, and one day as revision, expression and server date.

    The effective field takes the revision date away, also where the text prints it.
    The ``expression_date`` that repeats the day does not give it back.
    """
    body = f"Revised July 1, 2026\n{SILENT}" if printed else SILENT
    fields = {"manual_effective_date": "2025-10-01", "source_last_modified": VOLUME}
    ev, refused = starts(tmp_path, row(body=body, **fields))
    assert refused[VOLUME] == WITHOUT
    offered = sde.available_start_bases_text(ev, body)
    assert "also where the unit text prints it" in offered


def test_an_unread_release_proves_no_line(monkeypatch):
    from axiom_encode import corpus_resolver

    def unread(*_args, **_kwargs):
        raise OSError("not readable")

    monkeypatch.setattr(corpus_resolver, "iter_active_local_corpus_rows", unread)
    assert sde._held_lines({("us-ky", "manual", FIRST, LINE)}, object()) == set()


def test_a_server_date_beside_the_field_needs_the_printed_line_too(tmp_path):
    """As on the pages of the Iowa manual: both fields have the same day."""
    server = {"source_last_modified": VOLUME}
    ev, refused = starts(tmp_path / "a", row(**server))
    assert refused[VOLUME] == WITHOUT
    offered = sde.available_start_bases_text(ev, SILENT)
    assert offered.count("no basis by its corpus field") == 1
    printed = row(body=f"{LINE}\n{SILENT}", **server)
    assert starts(tmp_path / "b", printed)[1][VOLUME] is None


@pytest.mark.parametrize("expression", [VOLUME, "2026-07-17"])
def test_the_date_that_the_page_prints_counts(tmp_path, expression):
    _ev, refused = starts(
        tmp_path, row(body=f"{LINE}\n{SILENT}", expression=expression)
    )
    assert refused[VOLUME] is None


def section(path=FIRST, line=LINE, *, printed=LINE, extra=()):
    """A continued page and the page of its section that prints the line."""
    fields = {"section_date_text": line, "section_date_citation_path": path}
    fields = {name: value for name, value in fields.items() if value is not None}
    return [row(FIRST, body=f"{printed}\n(1) A start."), row(**fields), *extra]


def test_the_printed_line_of_the_section_counts_on_a_continued_page(tmp_path):
    ev, refused = starts(tmp_path, *section())
    assert refused == {VOLUME: None, OWN: WITHOUT, FLOOR: SNAPSHOT_CHECK}
    assert ev.unprinted_revision_dates == frozenset()


@pytest.mark.parametrize(
    "rows",
    [
        section(path=None),
        section(line=None),
        section(path=f"{SECTION}/page-99"),
        # The cited row does not hold the line.
        section(printed="MS 2700 - R. 6/15/26"),
        section(path=UNIT),
        # The line prints another day, or a month only.
        section(line="MS 2700 - R. 6/15/26", printed="MS 2700 - R. 6/15/26"),
        section(line="Rev. 6/2026", printed="Rev. 6/2026"),
        section(line="", printed=LINE),
        section(
            line="Cases before July 1, 2026 keep it.",
            printed="Cases before July 1, 2026 keep it.",
        ),
        section(line=20260701, printed=LINE),
    ],
)
def test_an_unproved_section_line_does_not_count(tmp_path, rows):
    assert starts(tmp_path, *rows)[1][VOLUME] == WITHOUT


@pytest.mark.parametrize("field", ["manual_effective_date", "compiled_through_date"])
def test_another_named_field_with_the_day_still_counts(tmp_path, field):
    assert starts(tmp_path, row(**{field: VOLUME}))[1][VOLUME] is None


def test_a_proof_atom_that_prints_the_day_still_counts(tmp_path):
    """The day is then no volume date only: text outside the body states it."""
    _release, _attestation, body, ev = _candidate(tmp_path, [row()], UNIT)
    payload = module(VOLUME, excerpt="Effective July 1, 2026", cite=UNIT)
    assert found(payload, ev, citation=UNIT, text=body) == []


def test_a_composed_unit_reads_the_field_of_each_row(tmp_path):
    def rows(line):
        return [
            {**_row(SECTION), "body": None},
            _row(FIRST),
            row(body=f"{line}(2) It ends then."),
        ]

    assert starts(tmp_path / "a", *rows(""), unit=SECTION)[1][VOLUME] == WITHOUT
    assert starts(tmp_path / "b", *rows(f"{LINE}\n"), unit=SECTION)[1][VOLUME] is None


@pytest.mark.parametrize("replaces", [False, True])
def test_the_manifest_writer_refuses_the_volume_date(tmp_path, replaces):
    release, attestation, body, _ev = _candidate(tmp_path, [row()], UNIT)
    raw = yaml.safe_dump(module(VOLUME, cite=UNIT), sort_keys=False)
    replaced = sde.ReplacedModule("us-ky/policies/x.yaml", raw) if replaces else None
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
    release = _candidate(tmp_path / "r", [row()], UNIT)[0]

    def built(name):
        monkeypatch.chdir(tmp_path)
        _unit, workspace, prompt = _sliced_workspace(tmp_path / name, release, UNIT)
        text = str(prompt).replace(str(tmp_path / name), "<root>")
        assert f"`{VOLUME}`" in text
        return workspace.start_date_evidence, text

    checked, with_check = built("with")
    monkeypatch.setattr(sde, "_unprinted_revision_dates", lambda *_args: frozenset())
    unchecked, without_check = built("without")
    assert checked.unprinted_revision_dates and not unchecked.unprinted_revision_dates
    assert with_check == without_check
