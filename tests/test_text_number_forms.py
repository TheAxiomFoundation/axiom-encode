"""Numbers that aren't dates, and year ranges that are (#2781, #2790).

Every text here is made up.
"""

from __future__ import annotations

import json
from datetime import date

import pytest

from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.text_number_forms import (
    manual_prefixes,
    prints_year_range,
    without_manual_numbers,
)
from scripts.count_start_date_forms import report
from tests.test_start_date_basis import (
    MANUAL,
    SNAPSHOT,
    _candidate,
    _row,
    evidence,
)

ROW = {
    "policy_manual_toc_url": "https://example.gov/pm",
    "workers_action_guide_toc_url": "https://example.gov/wag",
}
PREFIXES = ("PM", "WAG")
MEMO_DAY = date(2000, 6, 20)
BARRED = "the unit text prints a date"


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (ROW, PREFIXES),
        ({"policy_manual_toc_url": " "}, ()),
        ({"policy_manual_toc_url": None}, ()),
        ({"manual_toc_url": "https://example.gov"}, ()),
        ({"policy_manual_url": "https://example.gov"}, ()),
        ({"title": "PM 06-20-00: Special programs"}, ()),
        (None, ()),
    ],
)
def test_a_prefix_comes_from_the_contents_link_of_the_row(metadata, expected):
    assert manual_prefixes(metadata) == expected


@pytest.mark.parametrize(
    "text",
    [
        "WAG 06-20-00\n\nThe program gives full coverage.",
        "An Illinois resident ( PM 03-02-00 );",
        "See PM/WAG 05-08-09.",
        "See WAG\n06-20-00.",
        # The number in front is no hour.
        "WAG 06-20-00\nPM 03-02-00",
    ],
)
def test_a_manual_number_is_no_date(text):
    unit = evidence(manual_prefixes=PREFIXES)
    assert unit.snapshot_barriers(text) == ()
    # A row that names no prefix keeps the earlier result.
    assert evidence().snapshot_barriers(text) == (BARRED,)


def test_a_manual_number_supports_no_start():
    text = "WAG 06-20-00 gives the steps."
    unit = evidence(manual_prefixes=PREFIXES)
    assert sde.start_basis(unit, MEMO_DAY, source_text=text) is None
    # Beside a real start on the same day, the number is no second print of it.
    both = "WAG 06-20-00. Effective 06-20-00."
    assert sde.start_basis(evidence(), MEMO_DAY, source_text=both) is None
    assert sde.start_basis(unit, MEMO_DAY, source_text=both) == "printed"
    proof = {"source_text": "The rule applies.", "proof_texts": [text]}
    assert sde.start_basis(evidence(), MEMO_DAY, **proof) == "printed"
    assert sde.start_basis(unit, MEMO_DAY, **proof) is None


@pytest.mark.parametrize(
    "text",
    [
        # A real date behind the same letters.
        "PM 06/20/00",
        "PM 06-20-2000",
        "WAG June 20, 2000",
        # A time, then a date.
        "Closed at 3:00 PM 06-20-00.",
        "Closed at 3:00  PM 06-20-00.",
        "Closed at 11\r\nPM 06-20-00.",
        # A revision date without a prefix, and behind another one.
        "06-20-00",
        "MR 06-20-00",
        "SWAG 06-20-00",
        "wag 06-20-00",
        # The next block is not directly behind the prefix.
        "WAG\n\n06-20-00",
        # A number next to a real date.
        "WAG 03-02-00, revised June 20, 2000",
    ],
)
def test_a_real_date_keeps_its_result(text):
    unit = evidence(manual_prefixes=PREFIXES)
    assert unit.snapshot_barriers(text) == (BARRED,)
    assert sde.start_basis(unit, MEMO_DAY, source_text=text) == sde.start_basis(
        evidence(), MEMO_DAY, source_text=text
    )


def test_the_text_keeps_its_length():
    text = "WAG 06-20-00 and PM 03-02-00."
    assert without_manual_numbers(text, PREFIXES) == "WAG ######## and PM ########."


@pytest.mark.parametrize(
    "text",
    [
        "The 2026-27 Student Aid Index guide",
        "award year 2024/2025",
        "the 1999-00 school year",
        "2006-2008",
        "2026\u201327",
        "In 2024\u20132025, the limit holds.",
        "(2026-27)",
    ],
)
def test_a_year_range_bars_the_snapshot(text):
    assert prints_year_range(text)
    assert evidence().snapshot_barriers(text) == (BARRED,)
    assert sde.start_basis(evidence(), SNAPSHOT, source_text=text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Chapter 2025-39",
        "Revision 2010-02",
        "2026-2026",
        "2026-2024",
        "7 U.S.C. 2011-2036",
        "42 U.S.C. \u00a7\u00a7 2000-2001",
        "sections 1911-1920 and sections 1941-1954",
        "Public Law 260-2013-14",
        "Form 12-2026-27",
        "$2024-2025",
        "part 2026-27-3",
        "2026-27.5",
    ],
)
def test_another_number_is_no_year_range(text):
    assert not prints_year_range(text)


def test_the_candidate_evidence_reads_the_prefixes_of_its_row(tmp_path):
    parent = MANUAL.rpartition("/")[0]
    rows = [
        _row(parent, body="A page.", metadata=ROW),
        _row(MANUAL, body="WAG 06-20-00\n\nThe rule applies.", metadata=ROW),
    ]
    *_rest, text, unit = _candidate(tmp_path, rows, MANUAL)
    assert unit.manual_prefixes == PREFIXES
    assert unit.snapshot_barriers(text) == ()


def test_the_count_reads_a_folder_of_rows(tmp_path):
    def row(path, body, metadata=None, **more):
        return {
            "citation_path": path,
            "body": body,
            "metadata": metadata or {},
            "source_as_of": "2026-07-17",
            "expression_date": "2026-07-17",
            **more,
        }

    rows = [
        row("us-zz/manual/a/1", "WAG 06-20-00 applies.", ROW),
        row("us-zz/manual/a/1", "WAG 06-20-00 applies.", ROW),
        row("us-zz/manual/a/2", "WAG 06-20-00, from 07-01-99.", ROW),
        row("us/guidance/b/1", "The 2026-27 guide."),
        row("us/guidance/b/2", "The 2026-27 guide of March 1, 2026."),
        row("us/guidance/b/3", "The 2026-27 guide.", expression_date="2026-03-01"),
        row("us/manual/b/4", "On 5/16/80. Beginning 5/16/80."),
        row("us/statute/7/4", "On 5/16/80. Beginning 5/16/80."),
        row(
            "us/manual/b/6",
            "Approved March 1, 2026.",
            metadata={"effective_date": "2026-03-01"},
        ),
        row("us/guidance/b/5", None),
    ]
    file = tmp_path / "us" / "rows.jsonl"
    file.parent.mkdir()
    file.write_text("".join(json.dumps(item) + "\n" for item in rows))
    result = report(tmp_path, workers=1)
    assert result["distinct_rows_with_text"] == 8
    counts = {k: v["rows"] for k, v in result.items() if isinstance(v, dict)}
    assert counts == {
        "manual_numbers.rows": 2,
        "manual_numbers.rows_where_another_number_stays_a_date": 1,
        "manual_numbers.snapshot_opens": 1,
        "year_ranges.rows": 3,
        "year_ranges.snapshot_closes": 1,
        "printed_dates.rows": 3,
        "printed_dates.no_start_form_at_any_place": 2,
        "printed_dates.no_start_form_at_any_place_and_no_other_basis": 1,
        "printed_dates.no_start_form_at_every_place": 3,
        "printed_dates.no_start_form_at_every_place_and_no_other_basis": 2,
    }
