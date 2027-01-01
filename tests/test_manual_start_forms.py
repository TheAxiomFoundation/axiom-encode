"""In a manual, policy or guidance unit a printed day is a start only in a start form.

A bare stamp (the day of an issue, a revision, a memo or a page head) gives no
`printed` basis (#2941). Statutes and regulations keep the reading without forms.
The texts are short, on the pattern of the real pages.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date

import pytest

from axiom_encode.harness import start_date_evidence as sde
from scripts.count_manual_printed_starts import report
from tests.test_start_date_basis import (
    MANUAL,
    POLICY,
    REGULATION,
    STATUTE,
    WITHOUT,
    evidence,
    found,
    module,
)

GUIDANCE = "us/guidance/usda/fns/cola"


def basis(text, start, path=MANUAL):
    unit = evidence(unit_citation_paths=(path,))
    return sde.start_basis(unit, date.fromisoformat(start), source_text=text)


KNOWN_BAD = [
    # Montana and New York: revision stamps. Iowa is read below on the printed
    # reader only.
    ("Section 1301 Revised: 08/22/2022 Page 2", "2022-08-22"),
    ("LDSS-4826 Rev. 3/2022 page 1 of 4", "2022-03-01"),
    # Pennsylvania: reissued or updated, replacing an older day.
    ("Reissued March 1, 2012, replacing March 13, 2007", "2012-03-01"),
    ("Reissued March 1, 2012, replacing March 13, 2007", "2007-03-13"),
    ("Updated March 12, 2026, replacing July 3, 2014", "2026-03-12"),
    ("Updated March 12, 2026, replacing July 3, 2014", "2014-07-03"),
    # North Carolina MA-3235: the revision day; the start was January 1, 2019.
    ("MA-3235 QUALIFIED MEDICARE BENEFICIARY REVISED 12/18/18", "2018-12-18"),
    # Alaska: a letter head with only the day of issue.
    ("Division of Public Assistance\nJanuary 5, 2024\n\nTo: All staff", "2024-01-05"),
    # South Carolina: a change log that lists the days of other sections.
    (
        "Change log: Section 2.3 revised 03/01/2024; Section 4.1 updated 04/01/2024",
        "2024-03-01",
    ),
    # South Carolina: a change log that dates a change of the page.
    (
        "This section has been updated effective October 1, 2026, to reflect the "
        "new limits.",
        "2026-10-01",
    ),
    # USDA waiver list.
    ("Updated to show waivers in effect as of October 1, 2025", "2025-10-01"),
    # Alaska transmittal head and a Vermont release note.
    ("TRANSMITTAL 26-3\nDATE: September 1, 2026\nTO: All staff", "2026-09-01"),
    ("Release # 25-4 Date: 10/01/2025", "2025-10-01"),
    # Other stamps: an issue date, a day with no word, a person's day.
    ("Issue Date: 10/01/2025", "2025-10-01"),
    ("Paid July 1, 2024.", "2024-07-01"),
    ("The person entered on July 1, 2024.", "2024-07-01"),
    # A number in front of the day is no cell under an "Effective Date" head.
    ("EFFECTIVE DATE OF CHANGES\n\nSection 1234 07/01/2002 applies.", "2002-07-01"),
    ("[1] Revised 3-13-12", "2012-03-13"),
    ("Prior Policy\n\nlast revised 04/06/2026", "2026-04-06"),
    # Form 2 only where the day is no cell of another date label.
    ("Approval Date 05/03/2024 Effective Date 07/01/2024", "2024-05-03"),
    ("Initial Submission Date 6/29/2022 Effective Date N/A", "2022-06-29"),
    ("Approved July 15, 2003 Effective Date November 1, 2008", "2003-07-15"),
    # No form for a sentence that opens with the day of an event.
    ("On March 28, 2025, the State sent public notice.", "2025-03-28"),
    ("On July 4, 2025, the President signed the Act.", "2025-07-04"),
    # A period only where it heads a rule.
    ("Vietnam era (Aug. 5, 1964 - May 7, 1975)", "1964-08-05"),
    ("Meals served July 1, 2022 through June 30, 2023 were counted.", "2022-07-01"),
    # A start word inside a description is none.
    ("It uses the effective income level as of December 31, 2013.", "2013-12-31"),
    (
        "They are no more restrictive than those applied as of June 1, 1997.",
        "1997-06-01",
    ),
    ("It follows the AFDC program in effect on 7-16-96.", "1996-07-16"),
    ("This group was sunset as of 8/1/2024.", "2024-08-01"),
    ("Example: coverage effective 10/6/16 for the blood test.", "2016-10-06"),
    ("He is disqualified for 24 months starting January 1, 2008.", "2008-01-01"),
    ("Persons born on or after January 17, 1917 qualify.", "1917-01-17"),
    ("PM 15-07-02: Change of Beginning Month - 03/01/07", "2007-03-01"),
    # Partners of the new shapes: the same words without the start.
    ("The State names a submission date of June 1, 2012.", "2012-06-01"),
    ("Apply this disregard to January 1, 1989 income.", "1989-01-01"),
    ("The data from July 1, 2024 are final.", "2024-07-01"),
    ("She has lived there since 7-1-92.", "1992-07-01"),
    ("Forms of 6/15/84 and later are kept.", "1984-06-15"),
    ("The person began July 1, 2008 to work.", "2008-07-01"),
    # The new shapes without their grant, or with a word that takes the start back.
    ("The rates were rolled back to 10/01/2024.", "2024-10-01"),
    ("Look back to January 1, 2020 for the income.", "2020-01-01"),
    ("Benefits paid in error since 7-1-92 are claimed.", "1992-07-01"),
    ("Read the log from 1/1/2020 forward.", "2020-01-01"),
    (
        "The program began July 1, 2008 as a pilot and ended June 30, 2010.",
        "2008-07-01",
    ),
    ("The original implementation date of June 1, 2012 was delayed.", "2012-06-01"),
    # Prose around the noun-phrase and applies-to shapes: the day ends no clause, or
    # a verb stands in the phrase.
    ("The agency uses rates effective October 1, 2026", "2026-10-01"),
    ("Her coverage effective 10/6/16 ended", "2016-10-06"),
    ("Ms. Jones effective July 1, 2024 moved", "2024-07-01"),
    ("John Smith starting July 1, 2024 works", "2024-07-01"),
    ("The example covers a household beginning July 1, 2024", "2024-07-01"),
    ("The case file covers income starting March 1, 2023", "2023-03-01"),
    # Round 5 partners: a hyphen glues the start word to a word; the colon label
    # dates only its own cell; a title behind a page line in lower case; a verb
    # behind the day of a value noun phrase.
    ("non-effective October 1, 2026", "2026-10-01"),
    ("Implementation Date: 03/01/2026 Approval Date: 02/15/2026", "2026-02-15"),
    (
        "Page 3 of 7 Meals served October 1, 2026, through September 30, 2027.",
        "2026-10-01",
    ),
    ("Income limits effective October 1, 2026 doubled the caseload.", "2026-10-01"),
    # Reference days of a value noun phrase: a verb or no value behind the day, or
    # a possessive or an older rule in front.
    ("His income as of June 1, 1997 is counted.", "1997-06-01"),
    ("The income level as of December 31, 2013 is used.", "2013-12-31"),
    ("Her income effective 10/6/16 is not counted.", "2016-10-06"),
    ("Old limits effective 1/1/2010 are repealed.", "2010-01-01"),
    ("Prior income limits effective 1/1/2010 are shown.", "2010-01-01"),
    ("Example income beginning May 1, 2024 is $500.", "2024-05-01"),
    # A bare number behind "are" that does not end the clause.
    ("Income amounts as of 6/30/2024 are 3 times the old level.", "2024-06-30"),
    ("Rates effective 7/1/2024 are 12 months old.", "2024-07-01"),
    ("Resource limits as of 1/1/1997 are 2 times higher than today.", "1997-01-01"),
]

# True starts that no form reads: known limits of the positive forms (#2941).
LOST_TRUE_STARTS = [
    # SSA POMS: a sentence that opens with the day a law changed the rule.
    (
        "On 10/28/98, P.L. 105-306, the Noncitizen Benefit Clarification Act, "
        "changed the SSI alien eligibility rules.",
        "1998-10-28",
    ),
    ("October 1, 2026, the standard deduction is $209.", "2026-10-01"),
    ("Applications filed on or after July 1, 2024 use the new form.", "2024-07-01"),
    ("The limits in force as of July 1, 2024 are these.", "2024-07-01"),
    (
        "Households that do not report are certified effective October 1, 2026.",
        "2026-10-01",
    ),
    # "Retroactively to" and "from ... forward" without an approval, an eligibility
    # or a coverage in front.
    ("Apply this disregard retroactively to January 1, 1989.", "1989-01-01"),
    ("No cost sharing for services from July 1, 2024 forward.", "2024-07-01"),
    # North Carolina Section 227: a change stamp and "pending as of".
    (
        "Section 227 Change #1-2026 February 1, 2026\nApplication filed prior to "
        "02/01/2026 and pending as of 2/1/2026",
        "2026-02-01",
    ),
]

# Refused on main already (a title or notice line, a manual stamp): guards that the
# forms keep them refused.
REGRESSION_GUARDS = [
    # Arkansas: the manual stamp behind a section heading.
    ("4420 Household Goods SNAP Manual 07/01/02 The following items", "2002-07-01"),
    # Maryland: a revision month in the foot line.
    ("Income and deductions REVISED JANUARY 2025", "2025-01-01"),
    # Michigan: a bulletin number in the page head.
    ("BEM 400 1 of 77 ASSETS BPB 2026-012 5-1-2026", "2026-05-01"),
    # Missouri: memo lines.
    ("IM-54 May 15, 2020 ; IM-111 October 22, 2004", "2020-05-15"),
    ("IM-54 May 15, 2020 ; IM-111 October 22, 2004", "2004-10-22"),
    # South Carolina: a change log that lists the days of other sections.
    ("Section 2.3 03/01/2024\n\nSection 4.1 04/01/2024", "2024-03-01"),
    # An appendix foot line.
    ("Appendix C-3-A 10/1/2026 Page 1 of 1", "2026-10-01"),
]

KNOWN_GOOD = [
    # USDA fiscal 2027 COLA memo.
    ("The adjustments are effective October 1, 2026.", "2026-10-01"),
    # North Carolina FNS 360.
    ("Maximum Monthly Income - Effective October 1, 2025", "2025-10-01"),
    ("Income Limits - Eﬀective October 1, 2025 (ﬁscal year)", "2025-10-01"),
    # Fiscal 2027 COLA pages: a title in capitals that states the period.
    (
        "SNAP INCOME ELIGIBILITY STANDARDS OCTOBER 1, 2026, THROUGH SEPTEMBER 30, "
        "2027\n\nHousehold size",
        "2026-10-01",
    ),
    # Indiana 3020: "as of" at the head of a column.
    (
        "STANDARD UTILITY ALLOWANCES FROM 5/1/2025 THROUGH 9/30/2026 AS OF "
        "10/1/2026\n\nHeating $500",
        "2026-10-01",
    ),
    # Nebraska deduction tables: an "Effective Date" column, then amount-day pairs.
    ("Amount Effective Date $405 11/01/11 $419 10/01/12 $434 10/01/13", "2012-10-01"),
    (
        "Standard Utility Allowance (SUA) Amount of Deduction Effective Date "
        "$615 10/01/25 $637 10/01/2026\n\nLimited Utility Allowance",
        "2026-10-01",
    ),
    (
        "Household Size 1 2 3 Effective Date Amount of Deduction $147 $147 $155 "
        "10/01/11\n\nAmount of Deduction $149 $149 $160 10/01/12",
        "2012-10-01",
    ),
    # SSA POMS.
    ("The amount is $500, beginning December 1, 1999.", "1999-12-01"),
    ("Beginning January 1, 2011, we are making several changes.", "2011-01-01"),
    # Other forms of the closed list.
    ("Effective Date: 10/01/2026", "2026-10-01"),
    ("eff. 10/01/2026", "2026-10-01"),
    ("The rule takes effect on July 1, 2024.", "2024-07-01"),
    ("For months beginning after September 30, 2008, it is $10.", "2008-09-30"),
    ("Prior to 7/1/2024, the effective date, count it.", "2024-07-01"),
    ("The period of October 1, 2026 through September 30, 2027.", "2026-10-01"),
    ("FY 2027 (October 1, 2026 - September 30, 2027)", "2026-10-01"),
    ("Coverage may not start prior to January 1, 2014.", "2014-01-01"),
    # A change or a negation that is not next to the start word.
    ("The revised income standards are effective October 1, 2026.", "2026-10-01"),
    (
        "Replacing the prior table, the new table is effective October 1, 2026.",
        "2026-10-01",
    ),
    # A month abbreviation and "i.e." end no clause; a list of days shares its word.
    (
        "The allowance rises, i.e., beginning Oct. 1, 2025 and again on Oct. 1, "
        "2026, by the COLA.",
        "2025-10-01",
    ),
    (
        "The allowance rises, i.e., beginning Oct. 1, 2025 and again on Oct. 1, "
        "2026, by the COLA.",
        "2026-10-01",
    ),
    # New shapes, each with a partner in KNOWN_BAD.
    ("Implementation date for RI-22-0006 is March 11, 2021.", "2021-03-11"),
    ("The State anticipates an implementation date of June 1, 2012.", "2012-06-01"),
    ("The amendment has an effective date(s) of January 01, 2019.", "2019-01-01"),
    ("Effective date for Amendment 1 is January 5, 1999.", "1999-01-05"),
    ("Payments were approved back to 12/1/2001.", "2001-12-01"),
    ("Coverage is approved from July 1, 2024 forward.", "2024-07-01"),
    ("Medical assistance paid by the agency since 7-1-92 is claimed.", "1992-07-01"),
    ("Claims paid 6/15/84 and later count.", "1984-06-15"),
    ("The Partnership program began July 1, 2008.", "2008-07-01"),
    # A noun phrase with no verb in front of the start word, or what a rule applies
    # to or covers.
    ("Rates effective August 1, 2026.", "2026-08-01"),
    ("Income limits effective October 1, 2026", "2026-10-01"),
    ("The COLA applies to allotments effective October 1, 2026.", "2026-10-01"),
    (
        "New deductions effective with certifications on October 1, 2026.",
        "2026-10-01",
    ),
    # Round 5: a dash heads the start word; a colon label; the stored North
    # Carolina FNS 360 line ("ti" as U+019F); a title behind a page line; a value
    # noun phrase with the start word inside its clause.
    ("Child Care Provider Payment Rates\u2014Effective October 1, 2026", "2026-10-01"),
    ("Implementation Date: March 1, 2026", "2026-03-01"),
    ("E\ufb00ec\u019fve October 1, 2025", "2025-10-01"),
    (
        "Page 3 of 7 SNAP INCOME ELIGIBILITY STANDARDS OCTOBER 1, 2026, THROUGH "
        "SEPTEMBER 30, 2027.\n\nHousehold size",
        "2026-10-01",
    ),
    ("Standard Deduction amounts as of 10/1/2026 are $209.", "2026-10-01"),
    ("Income limits effective October 1, 2026 are shown below.", "2026-10-01"),
    ("The maximum allotments effective October 1, 2026 are:", "2026-10-01"),
    # A start word that heads its clause.
    ("Rates are effective August 1, 2026.", "2026-08-01"),
    ("Payment levels effective January 1, 2018: the table", "2018-01-01"),
    ("Amended effective March 1, 2026.", "2026-03-01"),
    # A stamp and a start form for the same day: the form counts.
    ("Revised 10/01/2025\n\nThe limits are effective October 1, 2025.", "2025-10-01"),
]


@pytest.mark.parametrize(("text", "start"), KNOWN_BAD)
@pytest.mark.parametrize("path", [MANUAL, POLICY, GUIDANCE])
def test_a_bare_stamp_is_no_printed_start(text, start, path):
    assert basis(text, start, path) is None
    # Each case is new: main reads it as a printed start.
    day = date.fromisoformat(start)
    reader = {"prefixes": (), "manual": path == MANUAL}
    assert sde._prints_start(text, day, **reader)
    assert not sde._prints_start(text, day, forms=True, **reader)


@pytest.mark.parametrize(("text", "start"), LOST_TRUE_STARTS)
@pytest.mark.parametrize("path", [MANUAL, POLICY, GUIDANCE])
def test_a_known_limit_gives_no_printed_start(text, start, path):
    assert basis(text, start, path) is None


@pytest.mark.parametrize(("text", "start"), REGRESSION_GUARDS)
@pytest.mark.parametrize("path", [MANUAL, POLICY, GUIDANCE])
def test_a_stamp_refused_on_main_stays_refused(text, start, path):
    assert basis(text, start, path) is None
    day = date.fromisoformat(start)
    reader = {"prefixes": (), "manual": path == MANUAL}
    assert not sde._prints_start(text, day, **reader)


@pytest.mark.parametrize(("text", "start"), KNOWN_GOOD)
@pytest.mark.parametrize("path", [MANUAL, POLICY, GUIDANCE])
def test_a_start_form_keeps_the_printed_start(text, start, path):
    assert basis(text, start, path) == "printed"


def test_the_iowa_revision_stamp_is_in_no_start_form():
    # The printed reader only: a real Iowa row has a `manual_revision_date`, and
    # its `revision` basis does not change here.
    text = "Title 7 Food Assistance\nRevised June 20, 2025\nPage 3"
    day = date(2025, 6, 20)
    reader = {"prefixes": (), "manual": True}
    assert sde._prints_start(text, day, **reader)
    assert not sde._prints_start(text, day, forms=True, **reader)


@pytest.mark.parametrize(
    ("text", "start"),
    [
        ("LDSS-4826 Rev. 3/2022 page 1 of 4", "2022-03-01"),
        ("MA-3235 QUALIFIED MEDICARE BENEFICIARY REVISED 12/18/18", "2018-12-18"),
        ("Reissued March 1, 2012, replacing March 13, 2007", "2012-03-01"),
        ("Paid July 1, 2024.", "2024-07-01"),
        ("The adjustments are effective October 1, 2026.", "2026-10-01"),
    ],
)
@pytest.mark.parametrize("path", [STATUTE, REGULATION])
def test_statutes_and_regulations_keep_the_rule_of_main(text, start, path):
    assert basis(text, start, path) == "printed"


# Folded text that main refuses: the forms never give it a start, in any class.
# The ligature of North Carolina FNS 360 stays refused as on main; reading it
# needs its own PR, marked as a loosening.
AS_ON_MAIN = [
    ("Maximum Monthly Income - E\ufb00ective October 1, 2025", "2025-10-01"),
    ("IM-54 E\ufb00ective October 1, 2025", "2025-10-01"),
    (
        "Limits Effective \uff11\uff10/\uff10\uff11/\uff12\uff10\uff12\uff15",
        "2025-10-01",
    ),
]


@pytest.mark.parametrize(("text", "start"), AS_ON_MAIN)
@pytest.mark.parametrize("path", [MANUAL, POLICY, GUIDANCE, STATUTE, REGULATION])
def test_a_folded_text_gets_the_result_of_main(text, start, path):
    day = date.fromisoformat(start)
    reader = {"prefixes": (), "manual": path == MANUAL}
    assert not sde._prints_start(text, day, **reader)
    assert basis(text, start, path) is None


@pytest.mark.parametrize(
    ("text", "start"),
    KNOWN_BAD + REGRESSION_GUARDS + KNOWN_GOOD + AS_ON_MAIN + LOST_TRUE_STARTS,
)
@pytest.mark.parametrize("path", [MANUAL, POLICY, GUIDANCE])
def test_the_forms_never_give_a_start_that_main_refuses(text, start, path):
    day = date.fromisoformat(start)
    reader = {"prefixes": (), "manual": path == MANUAL}
    if sde._prints_start(text, day, forms=True, **reader):
        assert sde._prints_start(text, day, **reader)


def test_other_bases_still_hold_without_a_printed_start():
    start = date(2018, 12, 18)
    text = "MA-3235 QUALIFIED MEDICARE BENEFICIARY REVISED 12/18/18"
    stated = sde.MetadataStartDates((("effective_date", start),))
    unit = evidence(stated_metadata=stated)
    assert sde.start_basis(unit, start, source_text=text) == "metadata"


def test_the_message_names_the_start_forms():
    text = "MA-3235 QUALIFIED MEDICARE BENEFICIARY REVISED 12/18/18 Income rules."
    assert found(module("2018-12-18"), evidence(), text=text) == [
        (WITHOUT, "2018-12-18")
    ]
    issues = sde.start_basis_issues(
        module("2018-12-18"), text, corpus_citation_path=MANUAL, evidence=evidence()
    )
    [issue] = map(str, issues)
    assert "in no start form" in issue
    assert "A day of an issue, a revision, an update" in issue


def test_the_count_reads_only_the_release_files(tmp_path):
    rows = [
        {"citation_path": MANUAL, "body": "Revised 12/18/18\n\nEffective 1/1/2019."},
        {"citation_path": MANUAL, "body": "Revised 12/18/18\n\nEffective 1/1/2019."},
        {"citation_path": POLICY, "body": "The limits are effective July 1, 2024."},
    ]
    relative = "data/corpus/provisions/us-zz/manual/rows.jsonl"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    other = "data/corpus/provisions/us-zz/statute/rows.jsonl"
    content = {"artifacts": [{"path": relative, "sha256": sha}, {"path": other}]}
    name, digest = "us-test", "0" * 64
    release = tmp_path / "releases" / name / f"{digest}.json"
    release.parent.mkdir(parents=True)
    release.write_text(json.dumps({"content_sha256": digest, "content": content}))
    result = report(tmp_path, name, digest, examples=2, workers=1)
    assert result["files"] == 1 and result["file_problems"] == []
    assert result["distinct_rows_with_text"] == 2
    assert result["printed_starts_main"] == 3
    assert result["printed_starts_with_forms"] == 2
    [group] = result["removed_places_by_front"]
    assert group["front"] == "revised" and group["places"] == 1
    # A citation without a class counts under none.
    rows.append({"citation_path": "bare", "body": "Effective July 1, 2024."})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), "utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    content["artifacts"][0]["sha256"] = sha
    release.write_text(json.dumps({"content_sha256": digest, "content": content}))
    result = report(tmp_path, name, digest, examples=2, workers=1)
    assert result["distinct_rows_with_text"] == 3
    assert result["by_class"]["none"]["rows"] == 1
    path.write_text("changed\n", "utf-8")
    assert report(tmp_path, name, digest, examples=2, workers=1)["file_problems"]


# Each word of each refusal list inside the forms, with a text that the word alone
# keeps out of every start form: (list, word as written in the pattern, text, day).
LIST_WORDS = [
    # An older document in the clause in front of the start word.
    (
        "_CLAUSE_OLDER_DOCUMENT",
        r"supersed\w*",
        "Supersedes Chapter 7, Effective October 1, 2026",
        "2026-10-01",
    ),
    (
        "_CLAUSE_OLDER_DOCUMENT",
        r"repeal\w*",
        "[Repealed] Effective 10/1/2026",
        "2026-10-01",
    ),
    (
        "_CLAUSE_OLDER_DOCUMENT",
        r"rescind\w*",
        "Rescinds Transmittal 12, Effective October 1, 2026",
        "2026-10-01",
    ),
    # A negation, an older rule or a change of the page next to the start word.
    (
        "_NEGATION_NEXT_TO_START",
        "not",
        "Rates - Not Yet Effective October 1, 2026",
        "2026-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        r"no\s+longer",
        "Table 2 - No longer Fully Effective October 1, 2026",
        "2026-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "never",
        "Never Again Effective October 1, 2026",
        "2026-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "cannot",
        "Cannot Now Effective October 1, 2026",
        "2026-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "prior",
        "Prior Effective Date: 10/01/2025",
        "2025-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "previous",
        "Previous Effective October 1, 2025",
        "2025-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "former",
        "Former Effective October 1, 2025",
        "2025-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        r"replac\w*",
        "Replaced Effective October 1, 2025",
        "2025-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "updated",
        "Page Updated Effective October 1, 2026",
        "2026-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "revised",
        "Page Revised Effective October 1, 2026",
        "2026-10-01",
    ),
    (
        "_NEGATION_NEXT_TO_START",
        "changed",
        "Page Changed Effective October 1, 2026",
        "2026-10-01",
    ),
    # A clause that opens with a change of the page.
    (
        "_CHANGE_LOG_CLAUSE",
        "updated",
        "Updated the income limits, effective October 1, 2026.",
        "2026-10-01",
    ),
    (
        "_CHANGE_LOG_CLAUSE",
        "revised",
        "Revised the income limits, effective October 1, 2026.",
        "2026-10-01",
    ),
    (
        "_CHANGE_LOG_CLAUSE",
        "changed",
        "Changed the income limits, effective October 1, 2026.",
        "2026-10-01",
    ),
    # Another date label or "Approved" in front of a day with "effective date" behind.
    (
        "_DATE_LABEL_IN_FRONT",
        r"[A-Za-z]+\s+date",
        "Approval Date 05/03/2024, the effective date of the plan",
        "2024-05-03",
    ),
    (
        "_DATE_LABEL_IN_FRONT",
        "approved",
        "Approved 05/03/2024, the effective date of the plan",
        "2024-05-03",
    ),
    # An older head in front of an "Effective Date" column.
    ("_OLDER_HEAD", "prior", "Prior Effective Date\n$405 11/01/11", "2011-11-01"),
    ("_OLDER_HEAD", "previous", "Previous Effective Date\n$405 11/01/11", "2011-11-01"),
    ("_OLDER_HEAD", "former", "Former Effective Date\n$405 11/01/11", "2011-11-01"),
    ("_OLDER_HEAD", "old", "Old Effective Date\n$405 11/01/11", "2011-11-01"),
    (
        "_OLDER_HEAD",
        r"supersed\w*",
        "Superseded Effective Date\n$405 11/01/11",
        "2011-11-01",
    ),
    (
        "_OLDER_HEAD",
        r"repeal\w*",
        "Repealed Effective Date\n$405 11/01/11",
        "2011-11-01",
    ),
    (
        "_OLDER_HEAD",
        r"rescind\w*",
        "Rescinded Effective Date\n$405 11/01/11",
        "2011-11-01",
    ),
    # Another date head between an "Effective Date" head and the cell.
    (
        "_OTHER_DATE_HEAD",
        r"revis\w+",
        "Effective Date Revised\n$405 11/01/11",
        "2011-11-01",
    ),
    ("_OTHER_DATE_HEAD", r"rev\.", "Effective Date REV.3\n$405 11/01/11", "2011-11-01"),
    (
        "_OTHER_DATE_HEAD",
        r"updated",
        "Effective Date Updated\n$405 11/01/11",
        "2011-11-01",
    ),
    (
        "_OTHER_DATE_HEAD",
        r"issued?",
        "Effective Date Issue\n$405 11/01/11",
        "2011-11-01",
    ),
    (
        "_OTHER_DATE_HEAD",
        r"release",
        "Effective Date Release\n$405 11/01/11",
        "2011-11-01",
    ),
    (
        "_OTHER_DATE_HEAD",
        r"review",
        "Effective Date Review\n$405 11/01/11",
        "2011-11-01",
    ),
    # "N/A" behind an "Effective Date" label: the label heads its own cell.
    (
        "_LABEL_HEADS_A_CELL",
        r"N\s*/\s*A\b",
        "Plan 6/29/2022 Effective Date N/A",
        "2022-06-29",
    ),
    # A verb or a subject pronoun in the noun phrase in front of the start word.
    ("_NOT_A_NOUN", "is", "Rates is rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "are", "Rates are rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "was", "Rates was rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "were", "Rates were rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "be", "Rates be rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "been", "Rates been rise effective October 1, 2026.", "2026-10-01"),
    (
        "_NOT_A_NOUN",
        "being",
        "Rates being rise effective October 1, 2026.",
        "2026-10-01",
    ),
    ("_NOT_A_NOUN", "has", "Rates has rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "have", "Rates have rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "had", "Rates had rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "do", "Rates do rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "does", "Rates does rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "did", "Rates did rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "will", "Rates will rise effective October 1, 2026.", "2026-10-01"),
    (
        "_NOT_A_NOUN",
        "would",
        "Rates would rise effective October 1, 2026.",
        "2026-10-01",
    ),
    (
        "_NOT_A_NOUN",
        "shall",
        "Rates shall rise effective October 1, 2026.",
        "2026-10-01",
    ),
    (
        "_NOT_A_NOUN",
        "should",
        "Rates should rise effective October 1, 2026.",
        "2026-10-01",
    ),
    ("_NOT_A_NOUN", "may", "Rates may rise effective October 1, 2026.", "2026-10-01"),
    (
        "_NOT_A_NOUN",
        "might",
        "Rates might rise effective October 1, 2026.",
        "2026-10-01",
    ),
    ("_NOT_A_NOUN", "can", "Rates can rise effective October 1, 2026.", "2026-10-01"),
    (
        "_NOT_A_NOUN",
        "could",
        "Rates could rise effective October 1, 2026.",
        "2026-10-01",
    ),
    ("_NOT_A_NOUN", "must", "Rates must rise effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "it", "It set rates effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "he", "He set rates effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "she", "She set rates effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "they", "They set rates effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "we", "We set rates effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "you", "You set rates effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", "i", "I set rates effective October 1, 2026.", "2026-10-01"),
    ("_NOT_A_NOUN", r"\w+ed", "Rates raised effective October 1, 2026.", "2026-10-01"),
    # A possessive or an older rule that opens a value noun phrase.
    (
        "_OWNED_OR_OLDER_LEAD",
        "his",
        "His income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "her",
        "Her income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "their",
        "Their income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "its",
        "Its income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "old",
        "Old income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "prior",
        "Prior income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "former",
        "Former income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "previous",
        "Previous income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    (
        "_OWNED_OR_OLDER_LEAD",
        "example",
        "Example income limits effective October 1, 2026 are $500.",
        "2026-10-01",
    ),
    # Round 4: a word behind the day that takes a labelled start back.
    (
        "_PROGRAM_ENDS_BEHIND",
        "ended",
        "The program began July 1, 2008 as a pilot and ended June 30, 2010.",
        "2008-07-01",
    ),
    (
        "_PROGRAM_ENDS_BEHIND",
        "until",
        "The program began July 1, 2008 until the grant ran out.",
        "2008-07-01",
    ),
    (
        "_PROGRAM_ENDS_BEHIND",
        "through",
        "The program began July 1, 2008 and ran through June 30, 2010.",
        "2008-07-01",
    ),
    (
        "_START_PUT_OFF_BEHIND",
        "delayed",
        "The original implementation date of June 1, 2012 was delayed.",
        "2012-06-01",
    ),
    (
        "_START_PUT_OFF_BEHIND",
        "postponed",
        "The original implementation date of June 1, 2012 was postponed.",
        "2012-06-01",
    ),
]


# Abbreviations whose full stop ends no clause: without the word, the stop ends the
# clause and the start word in front of it no longer reaches the day.
ABBREVIATION_WORDS = [
    (r"\b[A-Za-z]", "Effective per i.e. memo beginning October 1, 2026."),
    ("[A-Z]+", "Effective per USDA. memo beginning October 1, 2026."),
] + [
    (word, f"Effective per {text}. memo beginning October 1, 2026.")
    for word, text in [
        ("eff", "eff"),
        ("rev", "Rev"),
        ("no", "No"),
        ("jan", "Jan"),
        ("feb", "Feb"),
        ("mar", "Mar"),
        ("apr", "Apr"),
        ("jun", "Jun"),
        ("jul", "Jul"),
        ("aug", "Aug"),
        ("sept?", "Sept"),
        ("oct", "Oct"),
        ("nov", "Nov"),
        ("dec", "Dec"),
        ("etc", "etc"),
        ("vs", "vs"),
    ]
]

# Every list of words inside the forms, written out: a new list without cases fails
# the coverage test. For "_LABEL_HEADS_A_CELL" only its word "N/A" is a list.
LIST_NAMES = {
    "_CLAUSE_OLDER_DOCUMENT",
    "_NEGATION_NEXT_TO_START",
    "_CHANGE_LOG_CLAUSE",
    "_DATE_LABEL_IN_FRONT",
    "_OLDER_HEAD",
    "_OTHER_DATE_HEAD",
    "_NOT_A_NOUN",
    "_PROGRAM_ENDS_BEHIND",
    "_START_PUT_OFF_BEHIND",
    "_ABBREVIATION",
    "_OWNED_OR_OLDER_LEAD",
}
PARTIAL_LISTS = {"_LABEL_HEADS_A_CELL": {r"N\s*/\s*A\b"}}


def _without(pattern, word):
    for old, new in (
        (f"(?:{word}|", "(?:"),
        (f"(?i:{word}|", "(?i:"),
        (f"|{word})", ")"),
        (f"|{word}|", "|"),
        (f"(?:{word})", "(?:)"),
        (f"(?i:{word})", "(?i:)"),
    ):
        if old in pattern:
            return pattern.replace(old, new, 1)
    raise AssertionError(f"{word!r} is no alternative of {pattern!r}")


def _cases(name):
    if name == "_ABBREVIATION":
        return [word for word, _ in ABBREVIATION_WORDS]
    return [word for listed, word, *_ in LIST_WORDS if listed == name]


def _has_form(text, start):
    places = sde._printed_date_starts(text, date.fromisoformat(start))
    return any(sde._in_start_form(text, place) for place in places)


def test_every_word_of_the_refusal_lists_has_a_case():
    listed = {name for name, *_ in LIST_WORDS} | {"_ABBREVIATION"}
    assert listed == LIST_NAMES | set(PARTIAL_LISTS)
    for name in LIST_NAMES:
        rest = getattr(sde, name).pattern
        for word in _cases(name):
            rest = _without(rest, word)
        # Only an empty group is left: no word of the list is without a case.
        assert "(?:)" in rest or "(?i:)" in rest, (name, rest)
    for name, words in PARTIAL_LISTS.items():
        assert set(_cases(name)) == words


@pytest.mark.parametrize(("word", "text"), ABBREVIATION_WORDS)
def test_each_abbreviation_keeps_its_clause_whole(monkeypatch, word, text):
    start = "2026-10-01"
    assert _has_form(text, start)
    assert basis(text, start) == "printed"
    regex = sde._ABBREVIATION
    monkeypatch.setattr(
        sde, "_ABBREVIATION", re.compile(_without(regex.pattern, word), regex.flags)
    )
    assert not _has_form(text, start)


@pytest.mark.parametrize(("name", "word", "text", "start"), LIST_WORDS)
def test_each_refusal_word_keeps_its_case_out_of_the_forms(
    monkeypatch, name, word, text, start
):
    assert sde.needs_printed_start_form((MANUAL,))
    assert not _has_form(text, start)
    assert basis(text, start) is None
    regex = getattr(sde, name)
    monkeypatch.setattr(
        sde, name, re.compile(_without(regex.pattern, word), regex.flags)
    )
    assert _has_form(text, start)
