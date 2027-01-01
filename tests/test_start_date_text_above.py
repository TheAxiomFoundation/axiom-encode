"""The capture day under a text that starts the unit later (#3015).

"Beginning October 1, 2026, the following apply:" stands in the parent row, so
a paragraph under it cannot start on the day in July when the corpus read it.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import yaml

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.start_date_evidence import start_phrases_after
from tests import test_reviewed_date_readings as readings
from tests.test_start_date_basis import (
    PARENT_BODY,
    SILENT,
    SNAPSHOT,
    SNAPSHOT_CHECK,
    _candidate,
    _row,
    _write,
    found,
    module,
)

SECTION = "us/regulation/7/273/9"
UNIT = SECTION + "/d"
FLOOR = "2026-08-01"


def refused(tmp_path, lead_in, *, heading=None, unit=UNIT, between=()):
    """Whether the capture day is refused for the unit under ``lead_in``."""

    rows = [
        _row(SECTION, body=f"{lead_in}\n(d) {SILENT}", heading=heading),
        *between,
        _row(unit, body=f"(d) {SILENT}"),
    ]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, unit)
    issues = found(module(FLOOR, cite=unit), ev, citation=unit, text=body)
    assert issues in ([], [(SNAPSHOT_CHECK, FLOOR)])
    return bool(issues)


@pytest.mark.parametrize(
    "lead_in",
    [
        "Beginning October 1, 2026, the following apply:",
        "Effective 10/1/2026, the following apply:",
        "Starting in October 2026, the following apply:",
        "For months on or after the 1st day of October, 2026, the following apply:",
        "Effective 2026-10-01 the following apply:",
        "From 1 October 2026 the following apply:",
        "Commencing 10/2026, the following apply:",
        "As of October 1, 2026, the following apply:",
        "Effective date: October 1, 2026. The following apply:",
        "This section takes effect October 1, 2026, as follows:",
        "This section becomes operative on October 1, 2026, as follows:",
        "Effective March 1, 2001, and beginning October 1, 2026, the following apply:",
    ],
)
def test_a_later_start_above_the_unit_bars_the_capture_day(tmp_path, lead_in):
    assert refused(tmp_path, lead_in)


@pytest.mark.parametrize(
    "lead_in",
    [
        "The following apply:",
        "Effective March 1, 2001, the following apply:",
        "Beginning July 17, 2026, the following apply:",
        "Beginning each October 1, the following apply:",
        "Under the Food and Nutrition Act of 2027, the following apply:",
        "The agency reports by October 1, 2026. The following apply:",
    ],
)
def test_other_dates_above_the_unit_take_nothing_away(tmp_path, lead_in):
    assert not refused(tmp_path, lead_in)


def test_the_heading_above_and_a_text_two_rows_above_count(tmp_path):
    silent = "The following apply:"
    later = "Deductions from October 1, 2026"
    assert refused(tmp_path / "heading", silent, heading=later)
    between = [_row(UNIT, body=f"(d) Deductions:\n(d) {SILENT}")]
    deep = UNIT + "/3"
    dated = "Beginning October 1, 2026, the following apply:"
    assert refused(tmp_path / "deep", dated, unit=deep, between=between)
    assert not refused(tmp_path / "silent", silent, unit=deep, between=between)


@pytest.mark.parametrize("place", ["heading", "heading without text", "body"])
def test_a_flat_list_states_its_ancestor_by_the_printed_number(tmp_path, place):
    chapter = "us-xx/regulation/469-3/006.02.g"
    later = "Effective October 1, 2026"

    def capture_day_is_refused(label):
        rows = [
            _row(
                chapter,
                body={"heading": "The following apply:", "body": later}.get(place),
                heading=None if place == "body" else later,
                metadata={"section_label": label},
            ),
            _row(
                f"{chapter}.iii",
                body=SILENT,
                metadata={"section_label": "006.02(G)(iii)"},
            ),
        ]
        unit = f"{chapter}.iii"
        _release, _attestation, body, ev = _candidate(tmp_path / label, rows, unit)
        return bool(found(module(FLOOR, cite=unit), ev, citation=unit, text=body))

    assert capture_day_is_refused("006.02(G)")
    assert not capture_day_is_refused("006.03(G)")


def test_a_slice_reads_the_whole_stored_row(tmp_path):
    def capture_day(name, body):
        path = SECTION + "/a"
        rows = [_row(SECTION, body=body)]
        _release, _attestation, text, ev = _candidate(tmp_path / name, rows, path)
        return ev.snapshot_permitted(text)

    assert capture_day("silent", PARENT_BODY)
    # The text of the other paragraphs is not separated from a lead-in: strict.
    dated = f"{PARENT_BODY}\n(c) Beginning October 1, 2026, the agency pays more."
    assert not capture_day("dated", dated)


def test_rows_that_cannot_be_read_bar_the_capture_day(tmp_path, monkeypatch):
    from axiom_encode import corpus_resolver

    release = _candidate(tmp_path, [_row(SECTION), _row(UNIT)], UNIT)[0]
    assert sde._starts_above_after(UNIT, release, SNAPSHOT) == ()

    def fail(*_args, **_kwargs):
        raise OSError("unread")

    _release, _attestation, body, ev = _candidate(
        tmp_path / "ev", [_row(SECTION), _row(UNIT)], UNIT
    )
    assert ev.snapshot_permitted(body)
    unread = replace(ev, starts_above=None)
    assert unread.snapshot_barriers(body) == ("the text above the unit was not read",)
    monkeypatch.setattr(corpus_resolver, "iter_active_local_corpus_rows", fail)
    assert sde._starts_above_after(UNIT, release, SNAPSHOT) is None


def test_the_refusal_names_the_text_above(tmp_path):
    lead_in = "Beginning October 1, 2026, the following apply:"
    rows = [_row(SECTION, body=f"{lead_in}\n(d) {SILENT}"), _row(UNIT)]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, UNIT)
    assert ev.snapshot_barriers(body) == (
        "the text above the unit prints a start word with a date after the capture "
        "(`Beginning October 1, 2026`)",
    )


def test_only_the_clause_of_the_start_word_counts():
    day = date(2026, 7, 17)
    assert start_phrases_after("Beginning October 1. In October 2027", day) == ()
    assert start_phrases_after("beginning July 2026", day) == ("beginning July 2026",)
    assert start_phrases_after("beginning June 2026", day) == ()


# --------------------------------------------------------------------------
# A start that a replacement carries
# --------------------------------------------------------------------------


# The unit prints a date, and a reviewed reading says that it is no start.
DATED = {
    "body": f"(d) Under the order of July 5, 1994, {SILENT}",
    "read": ("July 5, 1994",),
}


def carried(tmp_path, monkeypatch, lead_in, start, *, body=f"(d) {SILENT}", read=()):
    """Whether the writer signs ``start`` as carried for the unit under ``lead_in``."""

    rows = [_row(SECTION, body=lead_in), _row(UNIT, body=body)]
    release, attestation, text, _ev = _candidate(tmp_path, rows, UNIT)
    rules = module(start, cite=UNIT)
    path = "us/regulations/7-cfr/273/9/d.yaml"
    replaced = sde.ReplacedModule(path, yaml.safe_dump(rules, sort_keys=False))
    [rule] = [item["name"] for item in rules["rules"]]
    records = [
        readings.record(
            text=text,
            printed=[(text.index(words), words) for words in read],
            citation_path=UNIT,
            rule=rule,
        )
    ]
    readings.use(monkeypatch, *(records if read else ()))
    try:
        payload = _write(monkeypatch, release, attestation, UNIT, rules, text, replaced)
    except ValueError as error:
        assert "has no start basis" in str(error)
        return False
    [entry] = payload[sbm.FIELD]
    return (entry["effective_from"], entry["basis"]) == (start, "carried")


def test_a_date_in_the_unit_does_not_hide_the_later_start_above(tmp_path, monkeypatch):
    """Known bad: a reviewed reading lifted the unit's own date, and the later
    start above it was never read."""

    silent = "The following apply:"
    later = "Beginning October 1, 2026, the following apply:"
    assert carried(tmp_path / "a", monkeypatch, silent, "2009-10-01", **DATED)
    assert not carried(tmp_path / "b", monkeypatch, later, "2009-10-01", **DATED)


@pytest.mark.parametrize(
    ("lead_in", "start", "expected"),
    [
        ("The following apply:", "2009-10-01", True),
        # Before the capture day, but after the carried start.
        ("Beginning October 1, 2020, the following apply:", "2009-10-01", False),
        ("Beginning October 1, 2020, the following apply:", "2020-10-01", True),
        ("Beginning October 1, 2020, the following apply:", "2021-10-01", True),
        # A month counts from its first day here, and not from its last.
        ("Beginning October 2020, the following apply:", "2020-10-01", True),
        ("Effective 10/2020, the following apply:", "2020-10-01", True),
        ("Beginning October 2020, the following apply:", "2020-09-01", False),
        ("The agency reports by October 1, 2020. As follows:", "2009-10-01", True),
    ],
)
def test_a_start_above_after_the_carried_one_bars_it(
    tmp_path, monkeypatch, lead_in, start, expected
):
    assert carried(tmp_path, monkeypatch, lead_in, start) is expected


@pytest.mark.parametrize("fields", [{}, DATED], ids=["silent", "dated"])
def test_a_text_above_that_was_not_read_carries_nothing(tmp_path, monkeypatch, fields):
    given = (monkeypatch, "As follows:", "2009-10-01")
    assert carried(tmp_path / "read", *given, **fields)
    monkeypatch.setattr(sde, "_texts_above", lambda *_args: None)
    assert not carried(tmp_path / "unread", *given, **fields)


def test_a_new_module_does_not_read_the_text_above_for_a_carry(tmp_path):
    rows = [_row(SECTION, body="As follows:"), _row(UNIT)]
    _release, _attestation, _body, ev = _candidate(tmp_path, rows, UNIT)
    assert ev.texts_above is None and ev.starts_above == ()
    # Not read is the default: a new caller that forgets the text carries nothing.
    assert sde.StartDateEvidence.__dataclass_fields__["texts_above"].default is None


def test_the_validation_reads_the_text_above_a_replacement(tmp_path):
    lead_in = "Beginning October 1, 2020, the following apply:"
    rows = [_row(SECTION, body=lead_in), _row(UNIT)]
    release, attestation, _body, _ev = _candidate(tmp_path, rows, UNIT)

    def texts(**fields):
        return (
            vp.ValidatorPipeline(
                Path("rulespec-us/us"),
                Path("unused"),
                enable_oracles=False,
                local_corpus_release=release,
                source_metadata={"source_attestation": attestation},
                **fields,
            )
            ._complete_source_start_date_evidence(UNIT)
            .texts_above
        )

    replaced = sde.ReplacedModule("us/regulations/7-cfr/273/9/d.yaml", "rules: []")
    assert lead_in in " ".join(texts(replaced_module=replaced))
    assert texts() is None
