"""The unit's recorded corpus heading as start-date evidence.

The shape mirrors a State SNAP manual appendix whose table blocks are headed
"Effective: October 1, 2025", "Effective: October 1, 2024", and so on: the
corpus row records the date in ``heading`` and the body is the table alone.
The text here is synthetic.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.evals import (
    _build_eval_prompt,
    parse_runner_spec,
    prepare_eval_workspace,
    resolve_corpus_source_unit,
)
from axiom_encode.harness.start_date_evidence import (
    RecordedHeadingRow,
    StartDateEvidence,
    date_silent_start_issues,
    heading_effective_date,
    publisher_heading_in_records,
    recorded_publisher_heading,
    text_prints_date,
)
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
)

CHECK_ID = "complete-source-unit:effective-date/start-unsupported"
DOCUMENT = "us-zz/manual/dhs/snap/560-appendix-a"
TITLE = "SNAP Handbook: Appendix A: Tables of Maximum Allowable Deductions"
SOURCE_PATH = "sources/us-zz/manual/v1/official-documents/560-appendix-a.html"
BODY = (
    "Household size Standard deduction 1-3 $209 4 $223 5 $261 6+ $299 "
    "Excess medical deduction applies above $35."
)
HEADINGS = {
    1: "Effective: October 1, 2025",
    2: "Effective: October 1, 2024",
    3: "Effective: October 1, 20 20",
}
SNAPSHOT = "2026-07-21"


def block(n: int) -> str:
    return f"{DOCUMENT}/block-{n}"


def row(
    citation_path: str,
    heading: str | None,
    *,
    title: str = TITLE,
    source_path: str = SOURCE_PATH,
    **metadata: object,
) -> RecordedHeadingRow:
    return RecordedHeadingRow(
        citation_path=citation_path,
        version="v1",
        source_path=source_path,
        heading=heading,
        metadata={"title": title, **metadata},
    )


PARENT = row(DOCUMENT, TITLE)
SIBLINGS = tuple(row(block(n), heading) for n, heading in HEADINGS.items())


def witness(
    heading: str | None,
    *,
    n: int = 1,
    parent: RecordedHeadingRow | None = PARENT,
    siblings: tuple[RecordedHeadingRow, ...] = SIBLINGS,
    **unit: object,
) -> str | None:
    return recorded_publisher_heading(
        row(block(n), heading, **unit), parent=parent, siblings=siblings
    )


# --------------------------------------------------------------------------
# The witness: the heading is the unit's own text cut from the document
# --------------------------------------------------------------------------


def test_table_block_heading_is_the_units_publisher_heading():
    assert witness(HEADINGS[1]) == HEADINGS[1]
    assert witness(HEADINGS[2], n=2) == HEADINGS[2]


@pytest.mark.parametrize("heading", [None, "", "   \n "])
def test_empty_heading_is_no_heading(heading):
    assert witness(heading) is None


def test_document_level_row_has_no_publisher_heading():
    # A document row's heading is the manifest title: no parent row records
    # the same publisher document.
    document = row(DOCUMENT, f"{TITLE} (October 1, 2025)")
    assert recorded_publisher_heading(document, parent=None) is None


@pytest.mark.parametrize(
    "parent",
    [
        None,
        row(DOCUMENT, TITLE, source_path="sources/other.html"),
        row(DOCUMENT, TITLE, source_path=""),
        row("us-zz/manual/dhs/snap/other-document", TITLE),
        RecordedHeadingRow(DOCUMENT, "v2", SOURCE_PATH, TITLE, {"title": TITLE}),
    ],
)
def test_unit_not_cut_from_its_parents_document_has_no_publisher_heading(parent):
    assert witness(HEADINGS[1], parent=parent) is None


@pytest.mark.parametrize(
    ("heading", "unit"),
    [
        # A synthetic heading that prints a date: the document's title.
        (
            "SNAP Handbook effective October 1, 2025",
            {"title": "SNAP Handbook effective October 1, 2025"},
        ),
        # Case and whitespace do not make it the unit's own.
        (
            "snap handbook  EFFECTIVE october 1, 2025",
            {"title": "SNAP Handbook effective October 1, 2025"},
        ),
        # The parent's heading.
        (TITLE, {}),
    ],
)
def test_document_label_is_not_a_publisher_heading(heading, unit):
    parent = row(DOCUMENT, unit.get("title", TITLE), title=unit.get("title", TITLE))
    assert witness(heading, parent=parent, **unit) is None


def test_each_document_label_alone_refuses_the_heading():
    own = HEADINGS[1]
    # Only the parent's heading is the unit's heading.
    assert witness(own, parent=row(DOCUMENT, own, title="Doc")) is None
    # Only the parent's title is the unit's heading.
    assert witness(own, parent=row(DOCUMENT, "Doc", title=own)) is None
    # Only the unit's own title is the heading.
    assert witness(own, title=own, parent=row(DOCUMENT, "Doc", title="Doc")) is None
    # None of them: the heading is the unit's own.
    assert witness(own, title="Doc", parent=row(DOCUMENT, "Doc", title="Doc")) == own


def test_metadata_text_field_is_not_a_publisher_heading():
    # A sheet name or another text field the extractor also used as heading.
    own = HEADINGS[1]
    assert witness(own, sheet_name=own) is None
    parent = row(DOCUMENT, TITLE, label=own.upper())
    assert witness(own, parent=parent) is None
    assert witness(own, sheet_name="Sheet 1") == own


def test_rows_without_a_source_document_have_no_publisher_heading():
    parent = row(DOCUMENT, TITLE, source_path=None)
    assert witness(HEADINGS[1], parent=parent, source_path=None) is None


@pytest.mark.parametrize(
    ("citation_segment", "heading", "unit"),
    [
        # A positional page label with a date in it.
        ("page-7", "Page 7 (October 1, 2025)", {"page_number": 7}),
        ("page-7", "Page 7", {"page_number": "7"}),
        # The page number alone, not the segment, names the position.
        ("block-9", "Page 7 (October 1, 2025)", {"page_number": 7}),
        ("block-9", "Page 7 (October 1, 2025)", {"page_number": " 7 "}),
        # A label built from the citation segment.
        ("7201", "HTS 7201 effective October 1, 2025", {}),
        # A slug segment printed with a space for its separator.
        ("section-3", "Section 3 (Rev. October 1, 2025)", {}),
        ("chapter_3.1", "CHAPTER 3 1", {}),
    ],
)
def test_position_label_is_not_a_publisher_heading(citation_segment, heading, unit):
    unit_row = row(f"{DOCUMENT}/{citation_segment}", heading, **unit)
    assert recorded_publisher_heading(unit_row, parent=PARENT, siblings=()) is None


MANUAL = "us-zz/manual/dhs/snap/policy-manual"
MANUAL_TITLE = "SNAP Certification Manual"
NEW_EDITION = "sources/us-zz/manual/v1/new-edition/manual.pdf"


def section(label: str, heading: str, *, path: str | None = None, **changes):
    changes = {"source_path": NEW_EDITION, "section_label": label} | changes
    return row(f"{MANUAL}/{path or label}", heading, title=MANUAL_TITLE, **changes)


def section_witness(unit: RecordedHeadingRow, *siblings, same_file: bool = False):
    parent = row(
        MANUAL, MANUAL_TITLE, source_path=NEW_EDITION if same_file else SOURCE_PATH
    )
    return recorded_publisher_heading(
        unit, parent=parent, siblings=siblings or (section("7510", "7510 Terms"),)
    )


@pytest.mark.parametrize("same_file", [True, False])
@pytest.mark.parametrize(
    ("label", "heading"),
    [
        ("7520", "7520 Income Averaged Forward"),
        ("5701.1", "5701.1 Diversion Assistance"),
        ("2.12", "2.12. Application Copies."),
        ("27-3-810", "27-3-810 - Extended benefits."),
        ("R6-5-4917", "R6-5-4917 Waiting List for Child Care Assistance"),
        ("349", "349. (RESERVED)"),
        # The words can hold another number.
        ("981", "981 Decision under 7 CFR 273.16"),
    ],
)
def test_a_printed_section_heading_is_shown_whole(label, heading, same_file):
    # Known bad: 0 of 890 sections of one State manual showed their heading.
    assert section_witness(section(label, heading), same_file=same_file) == heading


@pytest.mark.parametrize("same_file", [True, False])
@pytest.mark.parametrize(
    ("label", "heading", "changes"),
    [
        # A position label, with and without a recorded section number.
        ("12", "Section 12", {}),
        ("12", "Section 12 Income", {}),
        ("4", "Page 4", {"path": "page-4", "page_number": 4}),
        ("4", "Page 4", {}),
        ("30-701.1", "30-701.1", {}),
        ("12", "12 -", {}),
        ("12", "12 Page 12", {}),
        ("12", "12 Page 7", {"page_number": 7}),
        # A heading that the corpus tool made from its own names.
        ("section-12", "section-12 Income", {}),
        ("appendix-a", "appendix-a Income", {}),
        ("schedule-2026", "schedule-2026 Effective January 1, 2026", {}),
        ("12", f"12 {MANUAL_TITLE}", {}),
        ("12", "12 Income table", {"sheet_name": "Income table"}),
        ("12", "12 Income table", {"sheet_name": "12 Income table"}),
        ("A", "A Income", {}),
        # Two headings in one: the text is that of section 810.
        ("809", "809. (RESERVED) 810. QUALIFIED MEDICARE BENEFICIARY.", {}),
        ("318", "318. \u2013 319. (Reserved) 320. SALE OF A RESOURCE.", {}),
        # No recorded number.
        ("7520", "7520 Income", {"section_label": None}),
        ("7520", "7520 Income", {"section_label": 7520}),
    ],
)
def test_a_position_or_made_up_section_heading_stays_out(
    label, heading, changes, same_file
):
    unit = section(label, heading, **changes)
    assert section_witness(unit, same_file=same_file) is None


@pytest.mark.parametrize(
    ("heading", "path"),
    [("12 Income", "13"), ("121 Income", "12"), ("12a Income", "12")],
)
def test_the_number_must_be_the_units_own_and_open_the_heading(heading, path):
    # Under a parent from the same file these headings were shown before.
    assert section_witness(section("12", heading, path=path)) is None


def test_a_section_from_another_file_needs_a_sibling_from_its_own_file():
    unit = section("7520", "7520 Income Averaged Forward")
    of_the_parent = section("7510", "7510 Terms", source_path=SOURCE_PATH)
    elsewhere = dataclasses.replace(
        section("7510", "7510 Terms"), citation_path="us-zz/manual/dhs/other/7510"
    )
    old = dataclasses.replace(section("7510", "7510 Terms"), version="v0")
    assert section_witness(unit, section("7510", "7510 Terms")) == unit.heading
    for siblings in ((unit,), (unit, of_the_parent), (unit, elsewhere), (unit, old)):
        assert section_witness(unit, *siblings) is None
    # A heading with no printed number keeps the rule of one file.
    plain = section("7520", "Income Averaged Forward", section_label=None)
    assert section_witness(plain) is None
    assert section_witness(plain, same_file=True) == plain.heading


def test_two_sections_with_one_heading_show_none():
    unit = section("7520", "7520 Income")
    assert section_witness(unit, section("7520-2", "7520 INCOME")) is None


def test_heading_shared_with_a_sibling_is_not_the_units_own():
    shared = (*SIBLINGS, row(block(9), HEADINGS[1].upper()))
    assert witness(HEADINGS[1], siblings=shared) is None
    # A sibling of another version or under another parent does not count.
    other_version = RecordedHeadingRow(block(9), "v2", SOURCE_PATH, HEADINGS[1], {})
    elsewhere = row(f"{DOCUMENT}-b/block-9", HEADINGS[1])
    assert (
        witness(HEADINGS[1], siblings=(*SIBLINGS, other_version, elsewhere))
        == (HEADINGS[1])
    )


# --------------------------------------------------------------------------
# The date a heading prints
# --------------------------------------------------------------------------


# The effective-label shape: a commencement label right before the heading's
# only date, at the end. Synthetic headings in the shapes found in the bound
# release; none is corpus text.
EFFECTIVE_SHAPES = [
    ("Effective: October 1, 2025", date(2025, 10, 1)),
    ("Program Rates Effective: April 1, 2019", date(2019, 4, 1)),
    ("Care Rates, Effective January 1, 2025", date(2025, 1, 1)),
    ("Program Policy Effective Date: July 1, 2023", date(2023, 7, 1)),
    ("Allowance Tables Effective October 1, 2025", date(2025, 10, 1)),
    ("Rates effective 10/13/2025", date(2025, 10, 13)),
    ("Rates effective 10/10/2025", date(2025, 10, 10)),
    ("Effective 1 October 2025", date(2025, 10, 1)),
    ("Effective February 27, 2000", date(2000, 2, 27)),
    ("Effective 27 February 2000", date(2000, 2, 27)),
    ("Rates Effective Sept. 15, 2025", date(2025, 9, 15)),
    ("Policy principle \u2014 Effective October 1, 2025", date(2025, 10, 1)),
    ("Effective October 2025", date(2025, 10, 1)),
    ("Payment Charts Effective 11/2013", date(2013, 11, 1)),
    ("Effective on 2025-10-01.", date(2025, 10, 1)),
    ("C. Policy Effective 10/13/2025", date(2025, 10, 13)),
    ("2. TANF program maximum payment charts Effective July 1, 2023", date(2023, 7, 1)),
    ("Basis-of-Issuance Tables Effective October 1, 2025", date(2025, 10, 1)),
    (
        "Personal Care or Nursing Care Rates, Effective January 1, 2025",
        date(2025, 1, 1),
    ),
    ("Policy (Effective October 1, 2025)", date(2025, 10, 1)),
]
# Each limit, end, revision or transmittal shape stays refused.
NOT_A_START_SHAPES = [
    ("Repayment of overpayments occurring prior to April 3, 1982", date(1982, 4, 3)),
    ("Table of numbers issued prior to January 1, 1972", date(1972, 1, 1)),
    ("Months Prior To December 1988", date(1988, 12, 1)),
    ("Procedure before 6/5/2024: Checking a status", date(2024, 6, 5)),
    ("Assistance received after May 11, 2023", date(2023, 5, 11)),
    ("Program benefits (Ended as of 9/30/2020)", date(2020, 9, 30)),
    ("Trusts formed January 1, 2000 or later", date(2000, 1, 1)),
    ("Determinations made December 1, 2014 or after", date(2014, 12, 1)),
    ("Persons Whose Period Expired October 1, 2008, or Later", date(2008, 10, 1)),
    ("Definition of income beginning 03/09/2005", date(2005, 3, 9)),
    ("Overpayment period beginning with April 1982", date(1982, 4, 1)),
    ("Account balances for 10/15/2002", date(2002, 10, 15)),
    ("Approved Centers - List Updated January 1, 2026", date(2026, 1, 1)),
    ("Prepaid Contracts (RTS 11, 10/2006)", date(2006, 10, 1)),
    ("Medicaid Trusts (TN 435 - 05/2013)", date(2013, 5, 1)),
    ("Foreign Property (RTN 3 08/2009)", date(2009, 8, 1)),
    ("Conservatorship Accounts (BASIC, 09/2017)", date(2017, 9, 1)),
    ("Rev. Effective October 1, 2025", date(2025, 10, 1)),
    ("Not effective October 1, 2025", date(2025, 10, 1)),
    ("No longer effective October 1, 2025", date(2025, 10, 1)),
    ("Effective October 1, 2025 through September 30, 2026", date(2025, 10, 1)),
    ("Effective October 1, 2025 for new cases", date(2025, 10, 1)),
    ("Care Rates, January 1, 2024", date(2024, 1, 1)),
    ("October 2012 STANDARDS: GROUP 05 THROUGH GROUP 09", date(2012, 10, 1)),
    ("Utility Standards (10/2025)", date(2025, 10, 1)),
    ("Effective: October 1, 20 20", date(2020, 10, 1)),
    ("Effective 1 October 25", date(2025, 10, 1)),
    ("Effective: April 1,", date(2025, 4, 1)),
    ("Effective October 1, 2025 (revised 2026)", date(2025, 10, 1)),
    # The same date twice is not the heading's sole date.
    ("October 1, 2025 Rates, Effective October 1, 2025", date(2025, 10, 1)),
    ("Effective 10/01/2025 - procedure for new cases", date(2025, 10, 1)),
    # A limit, an end, a negation or a stamp anywhere before the label.
    ("Procedures Prior to Effective Date October 1, 2025", date(2025, 10, 1)),
    ("Policy before Effective Date: October 1, 2025", date(2025, 10, 1)),
    ("Cases opened after effective date October 1, 2025", date(2025, 10, 1)),
    ("Rules in force until the effective date October 1, 2025", date(2025, 10, 1)),
    ("Repealed effective October 1, 2025", date(2025, 10, 1)),
    ("Superseded Rates (effective October 1, 2025)", date(2025, 10, 1)),
    ("Terminated Effective October 1, 2025", date(2025, 10, 1)),
    ("Discontinued effective October 1, 2025", date(2025, 10, 1)),
    ("Benefit Expiring Effective October 1, 2025", date(2025, 10, 1)),
    ("Ceased to be effective October 1, 2025", date(2025, 10, 1)),
    ("Transmittal 25-03 Effective October 1, 2025", date(2025, 10, 1)),
    ("TN 12 effective October 1, 2025", date(2025, 10, 1)),
    ("Revised - effective October 1, 2025", date(2025, 10, 1)),
    ("Updated \u2013 Effective October 1, 2025", date(2025, 10, 1)),
    ("Amendments effective October 1, 2025", date(2025, 10, 1)),
    ("Changes Effective October 1, 2025", date(2025, 10, 1)),
    ("Cost Effective October 2025", date(2025, 10, 1)),
    # Another date or year anywhere in the heading.
    ("FY 2024 Rates Effective October 1, 2025", date(2025, 10, 1)),
    ("Table of 10/2024 Effective October 1, 2025", date(2025, 10, 1)),
    ("SFY 2024-25 Rates Effective October 1, 2025", date(2025, 10, 1)),
    ("Pre-2025 rules effective October 1, 2015", date(2015, 10, 1)),
    ("FY26 Rates Effective October 1, 2025", date(2025, 10, 1)),
    # A label inside a word, a run-on label, a year out of range.
    ("Ineffective October 1, 2025", date(2025, 10, 1)),
    ("Effectiveon October 1, 2025", date(2025, 10, 1)),
    ("Effective January 1, 1800", date(1800, 1, 1)),
    # A numeric day and month that read either way (a day-first manual).
    ("Council Tax Reduction Rates Effective 01/04/2025", date(2025, 4, 1)),
    ("Rates effective 10/01/2025", date(2025, 10, 1)),
    ("Effective 12/01/2025", date(2025, 12, 1)),
    ("Effective 01/12/2025", date(2025, 1, 12)),
    # Another date without a four-digit year.
    ("Table of 10/01/24 Effective October 1, 2025", date(2025, 10, 1)),
    ("October 1 Rates Effective October 1, 2025", date(2025, 10, 1)),
    # A word split by a line-break hyphen or joined by an underscore.
    ("Termi- nated Effective October 1, 2025", date(2025, 10, 1)),
    ("Discon-tinued Effective October 1, 2025", date(2025, 10, 1)),
    ("Re- vised Effective October 1, 2025", date(2025, 10, 1)),
    ("Rates_Repealed Effective October 1, 2025", date(2025, 10, 1)),
    ("Prior_to Effective October 1, 2025", date(2025, 10, 1)),
    # An end, a revision, an identifier or an uncertain date in other words.
    (
        "Elimination of the Standard Utility Allowance Effective October 1, 2025",
        date(2025, 10, 1),
    ),
    ("Removal of Time Limit Effective October 1, 2025", date(2025, 10, 1)),
    ("Phase-Out Effective October 1, 2025", date(2025, 10, 1)),
    ("Policy Modified Effective October 1, 2025", date(2025, 10, 1)),
    ("Policy Clarification Effective October 1, 2025", date(2025, 10, 1)),
    ("Policy Version 3.1 Effective: October 1, 2025", date(2025, 10, 1)),
    ("Policy Memo PM 25-03 Effective October 1, 2025", date(2025, 10, 1)),
    ("Projected Effective Date: October 1, 2025", date(2025, 10, 1)),
    ("Cost of Living Adjustment Effective January 1, 2025", date(2025, 1, 1)),
    (
        "Rental Subsidies For Residents Of Texas (Effective 2/27/2000)",
        date(2000, 2, 27),
    ),
    # A word between the label and the date, or text after the date.
    ("Effective until October 1, 2025", date(2025, 10, 1)),
    ("Effective through October 1, 2025", date(2025, 10, 1)),
    ("Effective before October 1, 2025", date(2025, 10, 1)),
    ("Effective Date: until October 1, 2025", date(2025, 10, 1)),
    ("Effective October 1, 2025,", date(2025, 10, 1)),
    ("Effective October 1, 2025;", date(2025, 10, 1)),
    # A modifier or a conjunction right before the label, or first.
    ("Maximum Effective Date: October 1, 2025", date(2025, 10, 1)),
    ("Maximum Effective October 1, 2025", date(2025, 10, 1)),
    ("Or Effective Date: October 1, 2025", date(2025, 10, 1)),
    ("Policy or Effective October 1, 2025", date(2025, 10, 1)),
    ("Or Policy Effective October 1, 2025", date(2025, 10, 1)),
    ("Program Effective: April 1, 2019", date(2019, 4, 1)),
    # An outline marker that is a year; a dotless i in the label.
    ("2025. Effective October 1, 2025", date(2025, 10, 1)),
    ("Effect\u0131ve October 1, 2025", date(2025, 10, 1)),
    # A year outside 1900-2099 in every date form.
    ("Effective 1 January 1800", date(1800, 1, 1)),
    ("Effective January 1800", date(1800, 1, 1)),
    ("Effective 1/13/1800", date(1800, 1, 13)),
    ("Effective 11/1800", date(1800, 11, 1)),
    ("Effective 1800-01-13", date(1800, 1, 13)),
    # A label glued to a subject word, a digit or a letter outside ASCII.
    ("Policyeffective October 1, 2025", date(2025, 10, 1)),
    ("Policy Effective October \uff11, 2025", date(2025, 10, 1)),
    ("P\u043elicy Effective October 1, 2025", date(2025, 10, 1)),
    ("Policie\u017f Effective October 1, 2025", date(2025, 10, 1)),
    # A fiscal, calendar or program year with a two-digit year.
    ("FFY 26 Allotments Effective October 1, 2025", date(2025, 10, 1)),
    ("FFY26 Rates Effective October 1, 2025", date(2025, 10, 1)),
    ("SFY 25 Rates Effective October 1, 2025", date(2025, 10, 1)),
    ("CY 25 Rates Effective January 1, 2025", date(2025, 1, 1)),
    ("FY'26 Rates Effective October 1, 2025", date(2025, 10, 1)),
    # A soft hyphen or a homoglyph in a word: no subject word.
    ("Re\u00adpealed Effective October 1, 2025", date(2025, 10, 1)),
    ("Termi\u200bnated effective October 1, 2025", date(2025, 10, 1)),
    ("R\u0435pealed Effective October 1, 2025", date(2025, 10, 1)),
]

# Words that state no start refuse the shape (the subject before the label
# admits only neutral words that name a table, a rate or a policy).
NARROWING_WORDS = [
    "Prior",
    "Before",
    "After",
    "Until",
    "Till",
    "Through",
    "Thru",
    "Repealed",
    "Rescinded",
    "Rescission",
    "Superseded",
    "Terminated",
    "Discontinued",
    "Obsolete",
    "Sunset",
    "End",
    "Ends",
    "Ended",
    "Ending",
    "Expired",
    "Ceased",
    "Inactive",
    "Former",
    "Previous",
    "Old",
    "Not",
    "No",
    "Non",
    "Never",
    "Cancelled",
    "Revoked",
    "Revocation",
    "Suspension",
    "Withdrawal",
    "Withdrew",
    "Closure",
    "Archived",
    "Outdated",
    "Last",
    "Final",
    "Original",
    "Proposed",
    "Tentative",
    "Anticipated",
    "Target",
    "Planned",
    "Pending",
    "If",
    "Unless",
    "Except",
    "May",
    "Might",
    "Would",
    "Could",
    "Should",
    "Aren't",
    "Isn't",
    "Won't",
    "Wasn't",
    "Weren't",
    "Rev",
    "Revised",
    "Amended",
    "Updated",
    "Changes",
    "Corrected",
    "Errata",
    "Reissued",
    "Renumbered",
    "Restated",
    "Transmittal",
    "TN",
    "MT",
    "RTN",
    "RTS",
    "Release",
    "Letter",
    "Obsoleted",
    "Superceded",
    "Replaced",
    "Deleted",
    "Waived",
    "Draft",
    "Rev3",
    "TN25-03",
    "MT25",
]


@pytest.mark.parametrize("word", NARROWING_WORDS)
def test_words_that_state_no_start_refuse_the_shape(word):
    assert heading_effective_date(f"Rates {word} Effective October 1, 2025") is None
    assert heading_effective_date(f"{word} Rates Effective October 1, 2025") is None


@pytest.mark.parametrize(("heading", "value"), EFFECTIVE_SHAPES)
def test_effective_label_shape_states_the_start(heading, value):
    assert heading_effective_date(heading) == value


@pytest.mark.parametrize(("heading", "value"), NOT_A_START_SHAPES)
def test_other_dated_headings_state_no_start(heading, value):
    assert heading_effective_date(heading) is None
    evidence = StartDateEvidence(
        date(2026, 7, 21), date(2026, 7, 21), publisher_heading=heading
    )
    assert len(start_issues(value.isoformat(), evidence)) == 1


def test_two_digit_numeric_dates_still_count_in_unit_text():
    assert text_prints_date("PM 06-05-03", date(2003, 6, 5))


# --------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------


EVIDENCE = StartDateEvidence(
    source_as_of=date(2026, 7, 21), expression_date=date(2026, 7, 21)
)


def module(start: str, citation: str = block(1)) -> dict:
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": citation}},
        "rules": [
            {
                "name": "standard_deduction_household_of_four",
                "kind": "parameter",
                "dtype": "Money",
                "unit": "USD",
                "versions": [{"effective_from": start, "formula": "223"}],
            }
        ],
    }


def start_issues(start: str, evidence: StartDateEvidence, body: str = BODY) -> list:
    return date_silent_start_issues(
        module(start), body, corpus_citation_path=block(1), evidence=evidence
    )


def test_date_printed_only_in_the_publisher_heading_supports_the_start():
    with_heading = StartDateEvidence(
        EVIDENCE.source_as_of, EVIDENCE.expression_date, publisher_heading=HEADINGS[1]
    )
    assert start_issues("2025-10-01", with_heading) == []
    # Without the heading the same start is refused, as before.
    assert len(start_issues("2025-10-01", EVIDENCE)) == 1
    # Another unit's date is refused, also with the heading.
    found = start_issues("2024-10-01", with_heading)
    assert len(found) == 1
    assert f"recorded publisher heading `{HEADINGS[1]}`" in str(found[0])
    # The other supported dates still pass; the evidence floor yields to the
    # dated heading (tests/test_start_date_heading_floor.py).
    assert start_issues("2026-07-21", with_heading) == []
    assert len(start_issues("2026-08-01", with_heading)) == 1


def test_heading_never_changes_a_unit_whose_body_prints_a_date():
    dated = BODY + " Effective July 1, 2024."
    with_heading = StartDateEvidence(
        EVIDENCE.source_as_of, EVIDENCE.expression_date, publisher_heading=HEADINGS[1]
    )
    for start in ("2025-10-01", "2024-07-01", "2019-01-01"):
        assert start_issues(start, with_heading, dated) == start_issues(
            start, EVIDENCE, dated
        )


# --------------------------------------------------------------------------
# The bound release: validator and encoder
# --------------------------------------------------------------------------


def _release_rows(headings: dict[int, str] | None = None) -> list[dict]:
    rows: list[dict] = [
        {
            "citation_path": DOCUMENT,
            "heading": TITLE,
            "source_path": SOURCE_PATH,
            "source_as_of": SNAPSHOT,
            "expression_date": SNAPSHOT,
            "metadata": {"title": TITLE, "program": "SNAP"},
        }
    ]
    for n, heading in (headings or HEADINGS).items():
        rows.append(
            {
                "citation_path": block(n),
                "body": BODY,
                "heading": heading,
                "source_path": SOURCE_PATH,
                "source_as_of": SNAPSHOT,
                "expression_date": SNAPSHOT,
                "metadata": {"title": TITLE, "program": "SNAP"},
            }
        )
    return rows


def _pipeline(release, **kwargs) -> vp.ValidatorPipeline:
    return vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-zz"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=release,
        require_complete_source_unit=True,
        **kwargs,
    )


def _pipeline_start_issues(pipeline, payload: dict, citation: str = block(1)):
    return [
        str(issue)
        for issue in pipeline._complete_source_unit_issues(
            yaml.safe_dump(payload, sort_keys=False),
            validation_source_texts={citation: BODY},
            test_cases=[],
        )
        if getattr(issue, "check", None) == CHECK_ID
    ]


def test_validate_reads_the_publisher_heading_from_the_bound_release(tmp_path):
    pipeline = _pipeline(_write_test_corpus_release(tmp_path, _release_rows()))
    evidence = pipeline._complete_source_start_date_evidence(block(1))
    assert evidence is not None and evidence.publisher_heading == HEADINGS[1]
    assert _pipeline_start_issues(pipeline, module("2025-10-01")) == []
    assert len(_pipeline_start_issues(pipeline, module("2024-10-01"))) == 1
    # The block with the defective year has a heading but no readable date.
    assert (
        len(_pipeline_start_issues(pipeline, module("2020-10-01", block(3)), block(3)))
        == 1
    )


@pytest.mark.parametrize(
    "headings",
    [
        {1: "", 2: HEADINGS[2]},  # empty heading
        {1: TITLE + " October 1, 2025", 2: HEADINGS[2]},  # never the title
        {1: HEADINGS[2], 2: HEADINGS[2]},  # shared with another unit
    ],
)
def test_validate_refuses_a_start_from_a_heading_that_is_not_shown(tmp_path, headings):
    rows = _release_rows(headings)
    if headings[1].startswith(TITLE):
        rows[0]["heading"] = rows[0]["metadata"]["title"] = rows[1]["metadata"][
            "title"
        ] = headings[1]
    pipeline = _pipeline(_write_test_corpus_release(tmp_path, rows))
    evidence = pipeline._complete_source_start_date_evidence(block(1))
    assert evidence is not None and evidence.publisher_heading is None
    for start in ("2025-10-01", "2024-10-01"):
        assert len(_pipeline_start_issues(pipeline, module(start))) == 1


def test_encode_reads_the_heading_of_the_attested_row_only(tmp_path):
    release = _write_test_corpus_release(tmp_path, _release_rows())
    unit = resolve_corpus_source_unit(block(1), release)
    other = resolve_corpus_source_unit(block(2), release)
    attested = {"source_attestation": unit.source_attestation}
    pipeline = _pipeline(release, source_metadata=attested)
    assert _pipeline_start_issues(pipeline, module("2025-10-01")) == []

    # The attestation of another unit never lends its heading or this one's.
    swapped = {"source_attestation": other.source_attestation}
    pipeline = _pipeline(release, source_metadata=swapped)
    evidence = pipeline._complete_source_start_date_evidence(block(1))
    assert evidence is not None and evidence.publisher_heading is None
    assert len(start_issues("2025-10-01", evidence)) == 1
    assert len(start_issues("2024-10-01", evidence)) == 1

    for field, value in (
        ("record_id", other.source_attestation["row"]["record_id"]),
        ("citation_path", block(2)),
        ("provision_file_sha256", "0" * 64),
    ):
        row_swapped = json.loads(json.dumps(unit.source_attestation))
        row_swapped["row"][field] = value
        pipeline = _pipeline(
            release, source_metadata={"source_attestation": row_swapped}
        )
        evidence = pipeline._complete_source_start_date_evidence(block(1))
        assert evidence is not None and evidence.publisher_heading is None, field

    # The row is this unit's, but the attestation resolved another citation,
    # or names another release.
    for field, value in (
        ("resolved_corpus_citation_path", block(2)),
        ("corpus_release", "us-rulespec-other"),
        ("corpus_release_content_sha256", "1" * 64),
        ("corpus_release_selector_sha256", "2" * 64),
    ):
        elsewhere = json.loads(json.dumps(unit.source_attestation))
        assert elsewhere[field]
        elsewhere[field] = value
        pipeline = _pipeline(release, source_metadata={"source_attestation": elsewhere})
        evidence = pipeline._complete_source_start_date_evidence(block(1))
        assert evidence is not None and evidence.publisher_heading is None, field

    # Without a bound release there is no heading.
    pipeline = vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-zz"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=None,
        require_complete_source_unit=True,
        source_metadata=attested,
    )
    evidence = pipeline._complete_source_start_date_evidence(block(1))
    assert evidence is not None and evidence.publisher_heading is None


def test_statute_units_get_no_publisher_heading(tmp_path):
    rows = [
        {
            **item,
            "citation_path": item["citation_path"].replace("/manual/", "/statute/"),
        }
        for item in _release_rows()
    ]
    pipeline = _pipeline(_write_test_corpus_release(tmp_path, rows))
    evidence = pipeline._complete_source_start_date_evidence(
        block(1).replace("/manual/", "/statute/")
    )
    assert evidence is not None and evidence.publisher_heading is None


def _workspace_and_prompt(tmp_path: Path, unit):
    workspace = prepare_eval_workspace(
        citation=unit.requested,
        runner=parse_runner_spec("openai:gpt-5.4"),
        output_root=tmp_path / "out",
        source_text=unit.body,
        axiom_rules_path=_canonical_rulespec_content_root(tmp_path, "dk"),
        mode="cold",
        source_metadata_payload={"source_attestation": unit.source_attestation},
        provision_metadata=unit.provision_metadata,
        publisher_heading=unit.publisher_heading,
        witnessed_heading=unit.witnessed_heading,
        amendment_documents=unit.amendment_documents,
        extra_context_paths=[],
    )
    prompt = _build_eval_prompt(
        unit.requested,
        "cold",
        workspace,
        workspace.context_files,
        target_file_name="target.yaml",
        include_tests=True,
        runner_backend="openai",
    )
    return workspace, prompt


def test_encoder_sees_the_heading_and_source_txt_keeps_its_bytes(tmp_path):
    release = _write_test_corpus_release(tmp_path, _release_rows())
    unit = resolve_corpus_source_unit(block(1), release)
    assert unit.body == BODY
    assert unit.publisher_heading == HEADINGS[1]
    assert unit.provision_metadata["heading"] == HEADINGS[1]
    assert unit.provision_metadata["title"] == TITLE

    workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    source_bytes = Path(workspace.source_text_file).read_bytes()
    assert source_bytes == BODY.encode("utf-8")
    digest = hashlib.sha256(source_bytes).hexdigest()
    assert unit.source_attestation["resolved_text_sha256"] == digest
    metadata = json.loads(Path(workspace.provision_metadata_file).read_text())
    assert metadata["heading"] == HEADINGS[1]
    # The start-date rule names the heading as support and prefers its date.
    assert workspace.publisher_heading == HEADINGS[1]
    assert f"recorded publisher heading {json.dumps(HEADINGS[1])}" in prompt
    assert "`heading`: the start date `" in prompt
    assert "Prefer a printed date, then the heading's date" in prompt


def test_encoder_sees_the_heading_of_a_section_from_a_second_edition(tmp_path):
    headings = {"7510": "7510 Terms", "7520": "7520 Income Averaged Forward"}
    fields = {"source_as_of": SNAPSHOT, "expression_date": SNAPSHOT}
    rows = [
        {
            "citation_path": MANUAL,
            "heading": MANUAL_TITLE,
            "source_path": SOURCE_PATH,
            "metadata": {"title": MANUAL_TITLE},
            **fields,
        }
    ] + [
        {
            "citation_path": f"{MANUAL}/{label}",
            "heading": heading,
            "body": BODY,
            "source_path": NEW_EDITION,
            "metadata": {"title": MANUAL_TITLE, "section_label": label},
            **fields,
        }
        for label, heading in headings.items()
    ]
    release = _write_test_corpus_release(tmp_path, rows)
    unit = resolve_corpus_source_unit(f"{MANUAL}/7520", release)
    assert unit.body == BODY
    assert unit.publisher_heading == headings["7520"]
    workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    metadata = json.loads(Path(workspace.provision_metadata_file).read_text())
    assert metadata["heading"] == headings["7520"]
    assert headings["7520"] in prompt


def test_start_rule_is_unchanged_without_a_witnessed_heading(tmp_path):
    shared = {1: HEADINGS[2], 2: HEADINGS[2]}
    release = _write_test_corpus_release(tmp_path, _release_rows(shared))
    unit = resolve_corpus_source_unit(block(1), release)
    assert unit.publisher_heading is None
    assert "heading" not in unit.provision_metadata
    workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    assert workspace.publisher_heading is None
    assert 'recorded publisher heading "' not in prompt
    assert "`heading`: the start date" not in prompt
    assert "Without a printed or heading date, use `2026-08-01`." in prompt


def test_encoder_shows_only_a_witnessed_heading(tmp_path):
    def unit_row(n: int, heading: str, metadata: dict | None = None) -> dict:
        return {
            "citation_path": f"us-zz/manual/doc/block-{n}",
            "body": "Text.",
            "heading": heading,
            "metadata": {"title": "Doc", "program": "SNAP"}
            if metadata is None
            else metadata,
        }

    rows = [
        {
            "citation_path": "us-zz/manual/doc",
            "heading": "Doc",
            "metadata": {"title": "Doc"},
        },
        unit_row(1, "Own heading"),
        unit_row(2, "Shared heading"),
        unit_row(3, "Shared heading"),
        unit_row(4, "Block 4"),  # a position label
        unit_row(5, "Empty metadata", {}),
        unit_row(6, "Publisher heading", {"title": "Doc", "heading": "Other text"}),
        # No manifest title: the resolver shows the heading as `title`.
        unit_row(7, "Shown as title", {"program": "SNAP"}),
        # The manifest title is the heading: a label, not witnessed.
        unit_row(8, "Own title", {"title": "Own title"}),
        # No parent row: a document-level unit.
        {
            "citation_path": "us-zz/manual/lone",
            "body": "Text.",
            "heading": "Lone",
            "metadata": {"title": "Lone doc"},
        },
    ]
    release = _write_test_corpus_release(tmp_path, rows)

    def resolved(path: str):
        unit = resolve_corpus_source_unit(path, release)
        return unit.provision_metadata, unit.publisher_heading

    metadata, heading = resolved("us-zz/manual/doc/block-1")
    assert metadata["heading"] == heading == "Own heading"
    for path in ("doc/block-2", "doc/block-4", "lone"):
        metadata, heading = resolved(f"us-zz/manual/{path}")
        assert "heading" not in metadata and heading is None, path
    # Empty metadata stays empty: the prompt keeps its source-text-only form.
    assert resolved("us-zz/manual/doc/block-5") == ({}, None)
    # A manifest field of the same name wins, and the heading is then not shown.
    metadata, heading = resolved("us-zz/manual/doc/block-6")
    assert metadata["heading"] == "Other text" and heading is None
    # Already shown as the title: no second key, but it is the shown heading.
    metadata, heading = resolved("us-zz/manual/doc/block-7")
    assert metadata["title"] == heading == "Shown as title"
    assert "heading" not in metadata
    metadata, heading = resolved("us-zz/manual/doc/block-8")
    assert "heading" not in metadata and heading is None


def test_start_rule_names_only_a_heading_that_prints_a_date(tmp_path):
    dateless = {1: "Standard deductions by household size", 2: HEADINGS[2]}
    release = _write_test_corpus_release(tmp_path, _release_rows(dateless))
    unit = resolve_corpus_source_unit(block(1), release)
    # The encoder still shows the witnessed heading ...
    assert unit.provision_metadata["heading"] == unit.publisher_heading == dateless[1]
    workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    assert workspace.publisher_heading == dateless[1]
    # ... but the start rule names no heading that prints no date.
    assert 'recorded publisher heading "' not in prompt
    assert "`heading`: the start date" not in prompt
    assert "Without a printed or heading date, use `2026-08-01`." in prompt


def test_start_rule_names_no_limit_heading(tmp_path):
    limit = {1: "Repayment of overpayments occurring prior to April 3, 1982"}
    release = _write_test_corpus_release(tmp_path, _release_rows(limit))
    unit = resolve_corpus_source_unit(block(1), release)
    assert unit.publisher_heading == limit[1]
    _workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    assert 'recorded publisher heading "' not in prompt
    assert "1982-04-03" not in prompt


def test_start_rule_names_only_a_heading_shown_in_the_metadata_file(tmp_path):
    release = _write_test_corpus_release(tmp_path, _release_rows())
    unit = resolve_corpus_source_unit(block(1), release)
    assert heading_effective_date(unit.publisher_heading) is not None
    # The written metadata does not show the heading (e.g. a cut render).
    hidden = dataclasses.replace(
        unit,
        provision_metadata={
            k: v for k, v in unit.provision_metadata.items() if k != "heading"
        },
    )
    workspace, prompt = _workspace_and_prompt(tmp_path, hidden)
    assert workspace.publisher_heading is None
    assert 'recorded publisher heading "' not in prompt


def test_heading_needs_exactly_one_unit_row_and_one_parent_row():
    def record(path: str, heading: str, version: str = "v1"):
        return SimpleNamespace(
            row=SimpleNamespace(
                citation_path=path, version=version, source_path=SOURCE_PATH
            ),
            heading=heading,
            metadata={"title": TITLE},
        )

    parent = record(DOCUMENT, TITLE)
    unit = record(block(1), HEADINGS[1])
    siblings = [record(block(n), h) for n, h in HEADINGS.items() if n != 1]
    assert (
        publisher_heading_in_records(unit, [parent, unit, *siblings]) == (HEADINGS[1])
    )
    duplicate = record(block(1), HEADINGS[1])
    assert publisher_heading_in_records(unit, [parent, unit, duplicate]) is None
    assert publisher_heading_in_records(unit, [parent, parent, unit]) is None
    assert publisher_heading_in_records(unit, [unit, *siblings]) is None
    # The unit row in the records must be the unit itself.
    other = record(block(1), HEADINGS[1], version="v2")
    assert publisher_heading_in_records(unit, [parent, other, *siblings]) is None
