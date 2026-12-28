"""A date behind a bare title does not say what it is, so it is no printed start."""

from __future__ import annotations

import time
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
    # An unfinished number of a change notice, and two days for one change.
    ("3 Section 435 Change #XX-2021 November 15, 2021", "2021-11-15"),
    ("2 Section 210 Change #6-20XX July 12, 2021 D. Receives benefits", "2021-07-12"),
    (
        "1 Change #6-2021 July 12, 2012 FNS 215 Change #6-2021 July 12, 2021",
        "2012-07-12",
    ),
    (
        "1 Change #6-2021 July 12, 2012 FNS 215 Change #6-2021 July 12, 2021",
        "2021-07-12",
    ),
    # The text of the page behind the stamp, on one line.
    ("2 Change #1-2021 May 1, 2021 assigned duties or who are approved", "2021-05-01"),
    ("FS 840 Front End Referrals Change #1-2017 April 1, 2017", "2017-04-01"),
    ("Discharged Through Bankruptcy Change #1-2007 January 1, 2007", "2007-01-01"),
    ("6 Section 160 Change 03-2021 June 1, 2021 Review of these", "2021-06-01"),
    ("4420 Household Goods SNAP Manual 10/01/08 The following items", "2008-10-01"),
    ("4 Section 810 Change #3 2017 September 20, 2017 household", "2017-09-20"),
    ("SNAP MANUAL 01/01/96 No person in the United States will", "1996-01-01"),
    ("10820 Notices Issued at Recertification SNAP MANUAL 01/01/21 If", "2021-01-01"),
    ("SNAP MANUAL 07/01/02 Page 3 of 9", "2002-07-01"),
    ("Executive Order 14389 of February 20, 2026", "2026-02-20"),
    ("Memorandum of July 23, 2026", "2026-07-23"),
]
BARE += [
    # A long list of memos on one line, and other forms of the number of a notice.
    (
        " ; ".join(f"IM-{n} September 21, {n + 1990}" for n in range(9, 34)),
        "2005-09-21",
    ),
    ("BEM 402 1 of 9 WIDOW(ER)S BPB 2024- wrk001BPB 2024-001 1-1-2024", "2024-01-01"),
    ("the item (BPB 2026-002 1-1-2026) and then", "2026-01-01"),
    ("Change Notice #02-2024 October 01, 2024 A. The unit", "2024-10-01"),
    ("Change No. 02-24, October 01, 2024 A. The unit", "2024-10-01"),
    ("Change #02\u20132024 October 01, 2024 the unit", "2024-10-01"),
    ("IM\u201165 (July 12, 2023) says", "2023-07-12"),
    ("DES/AF3 (7/1/2006)", "2006-07-01"),
    ("RFT 260 6 of 85 ISSUANCE TABLE RFB 2026-007 10-1-2026 the rest", "2026-10-01"),
    ("A-116 When It Will Not Apply MSManual 08/29/22 A participant", "2022-08-29"),
    ("G-170 Disability MS Manual 01/01/14 Verification of it", "2014-01-01"),
    ("It ends. 5412 Third Party SNAP Manual 07/01/03 A beneficiary", "2003-07-01"),
    ("4420 The worker must use the SNAP Manual 10/01/08 The items", "2008-10-01"),
    # Other titles: every form of a date, a long title, and a line above.
    ("Definition of a Resource 1 July 1997", "1997-07-01"),
    ("Section 5 January 1, 2024", "2024-01-01"),
    ("Family Automated Tool And Plan " * 4 + "July 1, 1997", "1997-07-01"),
    ("Assets | Definition 07/01/97", "1997-07-01"),
    ("Definition of a Resource 07/01/97 Page 3 of 9", "1997-07-01"),
    ("The worker must act before the case ends\nDefinition 2 07/01/97", "1997-07-01"),
    ("The unit has an effective date.\nDefinition 2 07/01/97", "1997-07-01"),
    ("Effective Date\n\nDefinition 2 07/01/97", "1997-07-01"),
    # The word is the end of the sentence in front.
    ("It is effective.\n\nChange #02-2024 October 01, 2024 A. The unit", "2024-10-01"),
    ("The case is dated. SNAP Manual 07/01/03 A beneficiary", "2003-07-01"),
    # The stamp is broken in two: the day stands alone on the next line.
    ("Change #02-2024\nOctober 1, 2024\nThe limit is $5.", "2024-10-01"),
    ("16 Section 260 Change #02-2025 \n\n December 1, 2025\n\nHuman", "2025-12-01"),
    ("The unit may wait. IM-65\nJuly 12, 2023", "2023-07-12"),
    ("IM-65\r\nJuly 12, 2023\u00a0\r\nThe limit is $5.", "2023-07-12"),
    ("BEM 400 7 of 77 ASSETS BPB 2026-002\n1-1-2026 \nThe limit", "2026-01-01"),
]
WORDS = (
    "Effective,Eff.,In Effect,Takes Effect,Operative,In Force,Entry Into Force:,"
    "Valid From:,Applicable,Revised,Rev.,Reissued,Issued,Issue,Amended,"
    "Amendment,Adopted,Updated,Date:,Dated,Published,Approved,Enacted,Beginning,"
    "Starting,Commencing,As Of,Since,After"
).split(",")
SAID = [
    *((f"Benefit Rates {word} July 1, 1997", "1997-07-01") for word in WORDS),
    *(
        (f"Limits and {word} Date\nDefinition 2 07/01/97", "1997-07-01")
        for word in ("Effective", "Issue", "Revision", "Beginning")
    ),
    ("Revised SNAP MANUAL 07/01/02 The unit", "2002-07-01"),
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
    (
        "2 Section 210 Effective with Change #6-2021 July 12, 2021 the unit",
        "2021-07-12",
    ),
    ("Effective date: Change #6-2021 July 12, 2021 the unit", "2021-07-12"),
    ("Change the 5-2016 October 1, 2016 rule", "2016-10-01"),
    ("4420 Household Goods SNAP Manual Revised 10/01/08 The items", "2008-10-01"),
    ("4420 Household Goods Revised SNAP Manual 10/01/08 The items", "2008-10-01"),
    ("SNAP Income Limits October 1, 2025\nthrough September 30, 2026", "2025-10-01"),
    ("SNAP Income Limits October 1, 2025 \u2013\nSeptember 30, 2026", "2025-10-01"),
    ("SNAP Manual October 1, 2025, to September 30, 2026", "2025-10-01"),
    ("| Household Size | October 1, 2025 |\n| 1 | $298 |", "2025-10-01"),
    ("on the later of\u2014\n(1) July 1, 2029;", "2029-07-01"),
    ("beginning on\n2. July 1, 2029", "2029-07-01"),
    ("for a Resource July 1, 1997", "1997-07-01"),
    ("Payment Standards of October 1, 2025", "2025-10-01"),
    # More than 24 words, and more than 160 characters.
    ("Tab " * 25 + "October 1, 2025", "2025-10-01"),
    ("Resources " * 16 + "October 1, 2025", "2025-10-01"),
    # Each title of the line must be one.
    ("it was paid July 1, 2023 Definition 2 07/01/97", "1997-07-01"),
    ("SNAP Income Limits October 1, 2025 - September 30, 2026", "2025-10-01"),
    # The date stands alone below a title, or opens a sentence or a list below the
    # number of a notice, and a "change" that is no notice.
    ("SNAP POLICY MANUAL\n\nOctober 1, 2025\n\nThe amount is $298.", "2025-10-01"),
    ("Change #02-2024\nOctober 1, 2024 is the first day of it.", "2024-10-01"),
    ("Change #02-2024\nOctober 1, 2024, to September 30, 2025", "2024-10-01"),
    ("Change #02-2024\n(October 1, 2024) The limit is $5.", "2024-10-01"),
    ("Effective with Change #02-2024\nOctober 1, 2024\nThe limit", "2024-10-01"),
    ("Effective date: IM-65\nJuly 12, 2023\nThe limit", "2023-07-12"),
    ("The limits change 10-24, October 1, 2024", "2024-10-01"),
    ("Amounts change 5 10 October 1, 2025 and", "2025-10-01"),
    ("Rev. SNAP Manual 10/01/08 The items", "2008-10-01"),
    # One other place says it.
    ("2 Change #1-2021 May 1, 2021 The limit is $5 on May 1, 2021.", "2021-05-01"),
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


def test_a_change_number_without_a_day_prints_no_start():
    text = "2 Section 860 Change #6-2021\n" + SILENT
    for day in (date(2021, 6, 1), date(2021, 1, 1), date(2021, 6, 20)):
        assert not sde._prints_start(text, day, prefixes=(), manual=True)


def test_a_day_that_is_broken_in_two_is_no_printed_start():
    # North Carolina, FNS 860 page 3: the end of the stamp stands at the page's end.
    text = f"3 Section 860 Change # 3-2006 Jul\n\n{SILENT}\n\ny 1, 2006"
    day = date(2006, 7, 1)
    assert not sde.text_prints_date(text, day)
    assert not sde._prints_start(text, day, prefixes=(), manual=True)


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


def test_a_long_run_of_spaces_behind_a_date_is_read_fast():
    started = time.monotonic()
    for gap in (" ", "\n", "\u00a0"):
        text = "IM-65 July 12, 2023" + gap * 60_000 + "x"
        assert sde._prints_no_start(text, date(2023, 7, 12))
    # A quadratic pattern needs more than half a minute for each text.
    assert time.monotonic() - started < 20
