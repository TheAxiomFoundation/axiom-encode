"""A printed date is a start only where the text says so (#2941).

Every text here is made up, apart from the replay fixtures.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.text_start_forms import FULL_DATE, text_prints_start
from scripts.count_start_date_forms import _printed_days, row_findings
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

DAY = date(2024, 7, 1)
REPLAY = Path(__file__).parent / "fixtures" / "us_replay_benchmark"
PRINTS = [
    "2024-07-01",
    "7/1/2024",
    "07-01-24",
    "July 1, 2024",
    "Jul. 1st, 2024",
    "1 July 2024",
    "1st day of July, 2024",
    "1 Jul 24",
]


def basis(text, day=DAY, **kwargs):
    return sde.start_basis(evidence(), day, source_text=text, **kwargs)


@pytest.mark.parametrize("printed", PRINTS)
def test_every_form_of_a_date_is_judged(printed):
    assert sde.text_prints_date(printed, DAY)
    assert FULL_DATE.fullmatch(printed)
    assert basis(f"The limit holds effective {printed}.") == "printed"
    assert basis(f"The person entered on {printed}.") is None


@pytest.mark.parametrize(
    "text",
    [
        "Effective July 1, 2024, the limit is $10.",
        "The change is effective on July 1, 2024.",
        "Effective Date: 07/01/2024",
        "Effective Date\n\n07/01/2024",
        "(eff. 7-1-24)",
        "The rule takes effect on July 1, 2024.",
        "The rule goes into effect July 1, 2024",
        "Effective date of July 1, 2024",
        "The effective date is July 1, 2024.",
        "effective from July 1, 2024",
        "for quarters beginning with July 1, 2024",
        "Effective Date" + " " * 60 + "7/1/2024",
        "**Effective Date:** July 1, 2024",
        "Effective Date \u2013 July 1, 2024",
        "Effective Date: | 7/1/2024",
        "If the person is not eligible, effective July 1, 2024 stop.",
        "It was suspended July 1, 2024 through June 30, 2025",
        "Heading\nRevised July 1, 2024",
        "Last revised 7/1/2024",
        "Release Date: 07/01/2024 Effective Date: 07/01/2024",
        "Heading\n\nRev. 7/1/2024",
        "SNAP manual (Rev. 7/1/2024)",
        "July 1, 2024 -- June 30, 2025",
        "The period is July 1, 2024\u2013June 30, 2025",
        "for months beginning July 1, 2024",
        "The rate starts on July 1, 2024.",
        "commencing the 1st day of July, 2024",
        "payable on or after July 1, 2024",
        "payable on and after July 1, 2024",
        "from and after July 1, 2024",
        "ISSUE DATE 07/01/2024",
        "Revision Date: 07/01/2024",
        "Page 12. Revised 07/01/2024",
        "Rev. 7/1/2024",
        "Issued: July 1, 2024",
        "July 1, 2024 through June 30, 2025",
        "7/1/2024 - 6/30/2025",
        "From July 1, 2024, to June 30, 2025",
        "months of July 1, 2024 and after",
        "July 1, 2024, or later",
        "from July 1, 2024 onward",
        "Effective July 1, 2024. The limit begins on July 1, 2024.",
        "The rate took effect on July 1, 2024.",
        "Updated: July 1, 2024",
        "Start Date: 07/01/2024",
        "Beginning Date: 07/01/2024",
        "Households not living in Alaska effective July 1, 2024",
        "from July 1, 2024 forward",
        "paid July 1, 2024 and thereafter",
        "The rate is 5 percent July 1, 2024 until July 1, 2025.",
        # Stored text wraps: a line break can stand between any two words.
        "The rule takes\neffect on July 1, 2024.",
        "This Order comes\ninto\nforce on July 1, 2024.",
        "The amount is in\nforce\nfrom July 1, 2024.",
        "for quarters beginning on or\nafter July 1, 2024.",
        "effective as\nof the\nJuly 1, 2024",
        "the period July 1, 2024\nthrough June 30, 2025",
        "for months of July 1, 2024\nand\nafter",
        # A period opens behind any word that doesn't end one.
        "exempt from the rule July 1, 2024 through June 30, 2025",
        "the 6-month periods July 1, 2024 through December 31, 2024 and January 1, "
        "2025 through June 30, 2025",
        "(A) July 1, 2024, through June 30, 2025, shall be 3.25 percent",
        "The pilot ran 7/1/2024 thru 6/30/2025.",
        "applies to July 1, 2024 through June 30, 2025",
        # A prohibition or an exception begins on its day: the negation is not one of
        # the beginning. Words of POMS RS 00204.010 and 42 U.S.C. 1397kk are among them.
        "The limit does not apply on or after July 1, 2024 but before July 1, 2025.",
        "Do not count income beginning July 1, 2024.",
        "Do not count income effective July 1, 2024.",
        "Therefore, they are not lawfully present beginning 7/1/2024.",
        "The person is not eligible effective July 1, 2024.",
        "the Secretary shall not on or after July 1, 2024, approve a waiver",
        "The credit is not\navailable from and after July 1, 2024.",
        "The fee is never due starting July 1, 2024.",
        "The form is no longer used commencing July 1, 2024.",
        # Plain words of commencement.
        "The period commences July 1, 2024.",
        "The payments commence on July 1, 2024.",
        "on the Order coming into force on July 1, 2024",
        "SNAP manual (updated 7/1/2024)",
        "SNAP manual (Revised 7/1/2024)",
        "July 1, 2024   through \n  June 30, 2025",
        "This section shall become operative on July 1, 2024.",
        "Operative date: July 1, 2024",
        "These Regulations come into force on 1 July 2024.",
        "The order came into operation on 1 July 2024.",
        "The rate comes into effect on July 1, 2024.",
        "With effect from 1 July 2024, the rate is 10.",
        "This section has effect from 1 July 2024.",
        "The amount is in force from July 1, 2024.",
        "The amount is in effect from July 1, 2024.",
        # A period behind the title of a table.
        "MAXIMUM ASSET LIMITS JULY 1, 2024, TO JUNE 30, 2025 All households $3,000",
        # The end of a period that the same sentence opens: the next state begins.
        "for years beginning on and after January 1, 2022, but before July 1, 2024",
        "for years beginning January 1, 2022 but before the 1st day of July, 2024",
        "for years beginning after December 31, 2021, but before July 1, 2024",
        "paid on or after Jan. 1, 2022\nbut before July 1, 2024",
        "filed on or after the effective date of the act but before July 1, 2024",
        "The limit does not apply on or after July 1, 2023 but before July 1, 2024.",
        "beginning on or after July 1, 2023, but before July 1, 2024, 5 percent. "
        "Beginning on or after July 1, 2024, but before July 1, 2025, 6 percent.",
    ],
)
def test_a_text_that_says_start(text):
    assert basis(text) == "printed"


@pytest.mark.parametrize(
    "text",
    [
        # "But before" with no period that the same sentence opens.
        "The person came, but before July 1, 2024 the clerk had closed the case.",
        "It is paid on or after July 1, 2023. The person came but before July 1, 2024.",
        "Paid on or after July 1, 2023\n\nThe person came but before July 1, 2024",
        "At the beginning of the interview, but before July 1, 2024, ask for it.",
        # The end of such a period, and the end of a rule beside it.
        "beginning on or after July 1, 2023 but before July 1, 2024. Prior to "
        "July 1, 2024, count it.",
        "on or after July 1, 2023 and prior to July 1, 2024",
        # An example person, whose status also "begins" on the day.
        "A person entered on July 1, 2024 and is qualified, beginning July 1, 2024.",
        # The end of a rule, alone and beside the next rule.
        "For months prior to July 1, 2024, count the grant.",
        "Prior to July 1, 2024, count it. On or after July 1, 2024, do not.",
        "through July 1, 2024",
        "January 1, 2024 through July 1, 2024",
        "The rule is no longer effective July 1, 2024.",
        "The rule is not effective July 1, 2024.",
        "non-effective July 1, 2024",
        "The rule is no longer in effect on July 1, 2024.",
        "It may not become effective July 1, 2024.",
        "It is not yet effective July 1, 2024.",
        "It will never again become effective July 1, 2024.",
        "It does not begin July 1, 2024.",
        "The waiver, which cannot be effective July 1, 2024, stays.",
        "The rule ceases to be effective July 1, 2024.",
        "The rules cease to have effect from July 1, 2024.",
        "These Regulations do not come into force on July 1, 2024.",
        "The section becomes inoperative on July 1, 2024.",
        "The paragraph will no longer be effective on July 1, 2024 unless it is kept.",
        "The clause shall cease to be effective on July 1, 2024.",
        "The benefit does not start July 1, 2024.",
        "The limit no longer applies from July 1, 2024.",
        "from July 1, 2023 through July 1, 2024 - June 30, 2025",
        "(prior to July 1, 2024 or after June 30, 2025)",
        "entered before 7/1/2024 - 9/30/2025",
        "On July 1, 2024 and after June 30, 2025",
        "from July 1, 2023 to July 1, 2024 - June 30, 2025",
        "until July 1, 2024 - June 30, 2025",
        "prior to July 1, 2024 - June 30, 2025",
        "7/1/2023 thru 7/1/2024 - 6/30/2025",
        "after July 1, 2024 through June 30, 2025",
        "pay it by July 1, 2024 and thereafter once a year",
        "no later than July 1, 2024 and thereafter once a year",
        # A line break in a negation.
        "The rule is not\neffective July 1, 2024.",
        "The rule is no\nlonger effective July 1, 2024.",
        "It may not\nbecome\neffective July 1, 2024.",
        "The rule ceases\nto be effective July 1, 2024.",
        # A stamp opens its line. These lines go on with a sentence.
        "The notice was issued July 1, 2024.",
        "The notice was\nissued July 1, 2024.",
        "the letter that the agency\nlast revised July 1, 2024",
        # A list, and no period.
        "Born 7/1/2024\n- 8/1/2025 review",
        # Another event.
        "the standards in effect on July 1, 2024",
        "our memo, dated July 1, 2024",
        "the letter (issued July 1, 2024)",
        "Approved July 1, 2024.",
        "The Treasury acted on July 1, 2024.",
        "as revised July 1, 2024",
        "July 1, 2024",
        "July 1, 2024 to the end of the month",
        "The effective month is not July 1, 2024.",
    ],
)
def test_a_text_that_does_not(text):
    assert sde.text_prints_date(text, DAY)
    assert basis(text) is None
    [(check, start)] = found(module("2024-07-01"), evidence(), text=text)
    assert (check, start) == (WITHOUT, "2024-07-01")


@pytest.mark.parametrize(
    ("fixture", "start", "expected"),
    [
        # The next period, and the day after the last one.
        ("38131544124", "2025-01-01", "printed"),
        ("38131544124", "2027-01-01", "printed"),
        # A period behind the title of a table.
        ("36550604743", "2023-10-01", "printed"),
        (
            "local-usda-snap-fy2027-cola-asset-limit-existence-20261222",
            "2026-10-01",
            "printed",
        ),
        (
            "local-usda-snap-fy2027-cola-household-size-range-20261222",
            "2026-10-01",
            "printed",
        ),
        # A known cost: "effective upon enactment, July 4, 2025", and the day of
        # signing. The corpus manifest of the memorandum states the date.
        ("35113847668", "2025-07-04", None),
        # A tax-estimate period, the stamp of a page, and "after December 31, 2026".
        ("36608658862", "2026-01-01", None),
        (
            "local-us-ar-snap-manual-page-412-section-entry-20261217",
            "2021-01-01",
            None,
        ),
        ("local-usc-42-1396a-xx-outline-67eb657c", "2026-12-31", None),
    ],
)
def test_the_text_of_a_replay_fixture(fixture, start, expected):
    # Judged by the forms, as a manual, whatever document the text is from.
    text = (REPLAY / fixture / "source.txt").read_text(encoding="utf-8")
    candidate = (REPLAY / fixture / "candidate.yaml").read_text(encoding="utf-8")
    assert f"effective_from: '{start}'" in candidate
    assert sde.text_prints_date(text, date.fromisoformat(start))
    assert basis(text, date.fromisoformat(start)) == expected


@pytest.mark.parametrize(
    ("path", "text", "day"),
    [
        # Words of 42 U.S.C. 1382(a)(3), 26 U.S.C. 25D and 47 CFR 54.403.
        (STATUTE, "to $2,400 on January 1, 1985, to $2,550", date(1985, 1, 1)),
        (STATUTE, "and before January 1, 2020, 30 percent,", date(2020, 1, 1)),
        (REGULATION, "(iv) On December 1, 2021, standalone", date(2021, 12, 1)),
        (POLICY, "Effective upon enactment, July 4, 2025", date(2025, 7, 4)),
    ],
)
def test_only_the_text_of_a_manual_needs_a_form(path, text, day):
    for paths, expected in (
        ((path,), "printed"),
        ((MANUAL,), None),
        ((path, MANUAL), None),
    ):
        unit = evidence(unit_citation_paths=paths)
        assert sde.start_basis(unit, day, source_text=text) == expected


def test_a_cut_window_opens_no_clause():
    # Exactly at the cut, the stamp seems to stand at the start of the text.
    for length in range(30, 60):
        assert basis("a" * length + " revised July 1, 2024") is None
    assert basis("as" + " " * 395 + "Revised July 1, 2024") is None
    assert basis("\n" + " " * 395 + "Revised July 1, 2024") is None
    assert basis("\n" + " " * 380 + "Revised July 1, 2024") == "printed"
    # Behind the date, too, no more is read than the window.
    assert basis("July 1, 2024 through" + " " * 370 + "June 30, 2025") == "printed"
    assert basis("July 1, 2024 through" + " " * 400 + "June 30, 2025") is None


def test_the_count_reads_the_dates_of_the_check():
    for printed in PRINTS:
        assert _printed_days(f"Paid {printed}.") == {DAY}
    assert _printed_days("5/16/49 and 5/16/50") == {
        date(2049, 5, 16),
        date(1950, 5, 16),
    }
    # The check reads no month in small letters, and nobody reads an impossible day.
    assert _printed_days("Effective july 1, 2024, or 2/30/2024.") == set()


@pytest.mark.parametrize(
    ("text", "stated", "expected"),
    [
        ("Effective July 1, 2024.", None, set()),
        ("Paid July 1, 2024.", None, {"a_date_without", "no_date_with"}),
        ("Effective July 1, 2024. Paid July 5, 2024.", None, {"a_date_without"}),
        # The check reads 7/1/24 as a day of 1924 too, so it is no start in 1924.
        (
            "Effective July 1, 1924. Born 7/1/24.",
            None,
            {"a_date_without", "no_date_with"},
        ),
        # Only the day that the metadata states has a basis there.
        ("Paid July 1, 2024.", "2024-07-01", set()),
        ("Paid July 1, 2024.", "2023-01-01", {"a_date_without", "no_date_with"}),
    ],
)
def test_the_count_asks_the_check_for_each_date(text, stated, expected):
    row = {
        "citation_path": "us/manual/b/1",
        "body": text,
        "source_as_of": "2026-01-01",
        "expression_date": "2026-01-01",
        "metadata": {"effective_date": stated} if stated else {},
    }
    names = {f"printed_dates.{name}_a_basis" for name in expected}
    assert row_findings(row) == {"printed_dates.rows"} | names


def test_a_number_in_front_of_a_month_is_no_day():
    # "2 July 15" is no day of 2015.
    text = "Table 2 July 15, 2024 through June 30, 2025"
    assert basis(text, date(2024, 7, 15)) == "printed"


def test_a_month_with_a_year_keeps_its_own_form():
    assert basis("Effective July 2024") == "printed"
    assert basis("in July 2024") is None


def test_a_date_that_the_form_reader_misses_is_no_start():
    def always(_text, _value):
        return True

    assert text_prints_start("no date", date(2024, 7, 2), always) is False


def test_another_basis_still_holds():
    text = "The Treasury acted on July 1, 2024."
    stated = sde.MetadataStartDates((("effective_date", DAY),))
    unit = evidence(stated_metadata=stated)
    assert sde.start_basis(unit, DAY, source_text=text) == "metadata"
    # An excerpt from outside the unit text keeps the earlier rule.
    assert basis("The rule.", proof_texts=(text,)) == "printed"


def test_the_message_says_what_is_missing():
    text = "The Treasury acted on July 1, 2024."
    unit = evidence()
    [issue] = sde.start_basis_issues(
        module("2024-07-01"),
        text,
        corpus_citation_path="us-zz/manual/agency/snap/block-3",
        evidence=unit,
    )
    assert "not at every place as a day on which something begins" in issue
    assert "a date printed in the unit text (of a manual only as a start" in issue
