"""A date behind a bare title does not say what it is, so it is no printed start."""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from axiom_encode.harness import start_date_evidence as sde
from tests.test_start_date_basis import SILENT, WITHOUT, _candidate, _row, found, module

UNIT = "us-mo/manual/dss/snap/1142-070-00/block-1"
MEMO = "IM-65 July 12, 2023 ; IM-142 December 2, 2005"

BARE = [
    (MEMO, "2023-07-12"),
    (MEMO, "2005-12-02"),
    ("IM-93 September 16, 2004 , IM-53 March 23, 2000", "2000-03-23"),
    ("IM-18 March 29, 2016", "2016-03-29"),
    ("BEM 400 7 of 77 ASSETS BPB 2026-002 1-1-2026", "2026-01-01"),
    ("2271 Definition of a Resource 07/01/97", "1997-07-01"),
    ("2353.2 Recipient Income Eligibility Budget 01/01/2023", "2023-01-01"),
    ("SNAP MANUAL 07/01/02", "2002-07-01"),
    ("1623.3.2 Good Cause for Failure to Cooperate SNAP Manual 02/01/20", "2020-02-01"),
    ("1 FNS 910 Change 19-2021 October 8, 2021", "2021-10-08"),
    ("Section 220 Change #02-2024 October 01, 2024", "2024-10-01"),
    ("SNAP MANUAL 07/01/02 Page 3 of 9", "2002-07-01"),
    ("Executive Order 14389 of February 20, 2026", "2026-02-20"),
    ("Memorandum of July 23, 2026", "2026-07-23"),
]
SAID = [
    ("OMTL-574 Supplemental Nutrition Assistance Program R. 4/1/2021", "2021-04-01"),
    ("OMTL-633 Supplemental Nutrition Assistance Program R.10/1/23", "2023-10-01"),
    ("Effective Date: May 19, 2022", "2022-05-19"),
    ("SNAP MANUAL Revised 07/01/02", "2002-07-01"),
    ("SNAP Manual Reissued July 1, 2002", "2002-07-01"),
    ("COMBINED MANUAL ISSUE DATE 10/01/2024", "2024-10-01"),
    ("Form and Effective Date\nSNAP MANUAL 07/01/02", "2002-07-01"),
    # A period, the head of a table column, a date in front of a title, a sentence.
    ("INCOME STANDARDS OCTOBER 1, 2023, TO SEPTEMBER 30, 2024", "2023-10-01"),
    ("Income Standards October 1, 2023 to September 30, 2024", "2023-10-01"),
    ("Paid July 1, 2024", "2024-07-01"),
    ("New Rates Apply July 1, 2024.", "2024-07-01"),
    ("October 1, 2025", "2025-10-01"),
    ("| October 1, 2025 |", "2025-10-01"),
    ("July 1, 2024 July 1, 2025", "2025-07-01"),
    ("October 1, 2025 Payment Standards", "2025-10-01"),
    ("Payment Standards for October 1, 2025", "2025-10-01"),
    ("Income Limits on October 1, 2025", "2025-10-01"),
    ("The amount is $5 October 1, 2025", "2025-10-01"),
    ("Household Size 1 October 1, 2025 $292", "2025-10-01"),
    # One other place says it.
    (f"{MEMO}\nEffective July 12, 2023, count it.", "2023-07-12"),
]


@pytest.mark.parametrize(
    ("line", "start", "bare"),
    [(*case, True) for case in BARE] + [(*case, False) for case in SAID],
)
@pytest.mark.parametrize(
    "around", ["{}", "{}\n" + SILENT, SILENT + "\n{}\n\n(2) Then."]
)
def test_a_date_behind_a_bare_title_is_no_printed_start(line, start, bare, around):
    text = around.format(line)
    day = date.fromisoformat(start)
    assert sde.text_prints_date(text, day)
    assert sde._prints_no_start(text, day) is bare
    assert sde._prints_start(text, day, prefixes=(), manual=True) is not bare
    # A corpus field that says what the day is needs the printed day only.
    assert sde._prints_start(text, day, prefixes=(), manual=True, explained=True)


def test_a_last_day_beside_a_bare_title_gives_no_start():
    text = f"{MEMO}\nIt was paid through July 12, 2023."
    assert sde._prints_no_start(text, date(2023, 7, 12))


def test_a_module_that_starts_on_the_day_of_a_memo_is_refused(tmp_path):
    rows = [_row(UNIT, body=f"{MEMO}\n{SILENT}")]
    _release, _attestation, body, ev = _candidate(tmp_path, rows, UNIT)
    payload = module("2023-07-12", cite=UNIT)
    assert found(payload, ev, citation=UNIT, text=body) == [(WITHOUT, "2023-07-12")]
    (issue,) = sde.date_silent_start_issues(
        payload,
        body,
        corpus_citation_path=UNIT,
        evidence=ev,
        imported_symbol_contents=(),
        raw_content=yaml.safe_dump(payload, sort_keys=False),
    )
    assert "on a line that does not say what the date is" in str(issue)


def test_a_bare_title_proves_a_revision_date_that_the_corpus_states(tmp_path):
    row = _row(
        UNIT,
        body=f"SNAP MANUAL 07/01/02\n{SILENT}",
        metadata={"manual_revision_date": "2002-07-01"},
    )
    _release, _attestation, body, ev = _candidate(tmp_path, [row], UNIT)
    assert sde.start_basis(ev, date(2002, 7, 1), source_text=body) == "revision"


def test_a_quote_of_a_bare_title_proves_no_start(tmp_path):
    _release, _attestation, body, ev = _candidate(tmp_path, [_row(UNIT)], UNIT)
    for quote, basis in ((MEMO, None), ("Effective July 12, 2023.", "printed")):
        day = date(2023, 7, 12)
        found_basis = sde.start_basis(ev, day, source_text=body, proof_texts=[quote])
        assert found_basis == basis
