"""The evidence floor yields to a dated recorded publisher heading.

A table block whose witnessed heading prints a date ("Effective: October 1,
2024") dates its own text. The calendar evidence floor only rounds the
corpus snapshot date, so for such a unit it is no support: a start that is
the floor is refused. A heading that dates the text but does not parse (a
split year, "October 1, 20 20") bars the floor too; an outline, section or
memo number, a year without a temporal label and a month without a year do
not. Every heading here is synthetic or a stored heading shape.
"""

from __future__ import annotations

import dataclasses
from datetime import date
from unittest.mock import patch

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness.eval_prompt_surface import (
    render_date_silent_start_guidance,
)
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.harness.start_date_evidence import (
    SCAFFOLD_START,
    StartDateEvidence,
    heading_looks_dated,
)
from tests.test_evals import _write_test_corpus_release
from tests.test_start_date_recorded_heading import (
    _pipeline,
    _pipeline_start_issues,
    _release_rows,
    _workspace_and_prompt,
    block,
    module,
    start_issues,
)

SNAPSHOT = date(2026, 7, 21)
FLOOR = date(2026, 8, 1)


def evidence(heading: str | None, *, source_as_of: date = SNAPSHOT, **kwargs):
    return StartDateEvidence(
        source_as_of=source_as_of,
        expression_date=kwargs.get("expression_date", source_as_of),
        publisher_heading=heading,
    )


@pytest.mark.parametrize(
    ("heading", "dated"),
    [
        # (a) a month name with a year, also a split year
        ("Effective: October 1, 2024", True),
        ("Effective: October 1, 20 20", True),
        ("Standards effective May 2025", True),
        ("Repayment of overpayments occurring prior to April 3, 1982", True),
        ("Standards Oct '25", True),
        ("Standards Oct \u201925", True),
        # (a) a number run of exactly a month and a year
        ("Effective 10-2025", True),
        ("Effective 10\u20132025", True),
        ("Household Composition (Change #2-2023)", True),
        ("Counties Exempt 12/96 Through 12/98", True),
        ("Rates 12/96", True),
        ("(TN 12 - 10/2024)", True),
        # (b) a full numeric date
        ("Effective 2024/10/01", True),
        ("Effective 2024-10-01", True),
        ("Effective 10.1.2024", True),
        ("Effective 10-01-2025", True),
        ("Rates 10/1/2025", True),
        ("Rates 10/01/25", True),
        # (c) a year or a month-year stamp right after a temporal label
        ("Effective 20 20", True),
        ("Rates (Rev. 10-24)", True),
        ("Revised 10-24", True),
        ("FFY25 Standards", True),
        ("FFY 25 Standards", True),
        ("SFY25 Rates", True),
        ("SFY-25", True),
        ("FY-2025", True),
        ("FY\u201925 Standards", True),
        ("Federal Fiscal Year 2025 Income Standards", True),
        ("Calendar Year 2025 Limits", True),
        ("Effective 2024-25", True),
        ("Eff 2024", True),
        ("Effective 10-01-24", True),
        ("Rev. 10-1-24", True),
        ("Effective 10.01.24", True),
        ("Revised Oct-25", True),
        # After a label, a month and two digits read as a month and a year.
        ("Effective Jun-30", True),
        # Two dates joined by a dash or a slash.
        ("Income Standards 10/1/2025-9/30/2026", True),
        ("Standards 10/01/2025\u201309/30/2026", True),
        ("Effective 10/1/24-9/30/25", True),
        ("Standards 10/2025-9/2026", True),
        ("Rates 10.1.2024-9.30.2025", True),
        ("Standards 2025-10-01/2026-09-30", True),
        # A label's own abbreviation between the label and the year.
        ("Income Standards for Federal Fiscal Year (FFY) 2025", True),
        ("State Fiscal Year (SFY) 2025", True),
        ("Effective (FFY) 2025", True),
        # A month name and a year without a space after a comma or a period.
        ("Effective October 1,2024", True),
        ("October,2024", True),
        ("Oct.2024 Rates", True),
        # A day, a month name and a year; a day range.
        ("Effective 1-Oct-24", True),
        ("Revised 01Oct2024", True),
        ("October 1-2, 2024", True),
        # More labels: plural fiscal and calendar years, "Effective Dates",
        # "Revision", "CFY", a label glued to its run.
        ("Effective Dates 2024", True),
        ("Revision 10-24", True),
        ("CFY 2025", True),
        ("A. Exhibit of values for CY 2006", True),
        ("1Oct24 Standards", True),
        ("Calendar Years 2024", True),
        ("Program Years 2024", True),
        ("Rev2024", True),
        ("Rev10-24", True),
        # An acronym or a modal before two digits is not a month.
        ("SEP 50 Percent Rule", False),
        ("Persons Who May 60 Days", False),
        # A fiscal-year range with two-digit years.
        ("FY24-25 Income Limits", True),
        ("SFY 24-25 Standards", True),
        ("FY 24/25 Allotments", True),
        ("State Fiscal Year 24-25", True),
        # A separator or a parenthesis between the label and the year.
        ("Effective: '24", True),
        ("Fiscal Year: '25", True),
        ("Revised (2024)", True),
        ("Effective (10-24)", True),
        # A month name with two digits that cannot be a day, or a joined year.
        ("Dec/96 Table", True),
        ("December 96", True),
        ("Oct2024 Rates", True),
        ("Dec 31 Deadline", False),
        ("Decision2024", False),
        # A labeled dotted month and four-digit year; a dotted pair stays a
        # section number otherwise.
        ("Effective 10.2025", True),
        ("Rev. 10.24", False),
        # A month and a four-digit year joined to a transmittal number.
        ("Overpayment - More than $35,000 (TN 3-10/2024)", True),
        ("Temporary Assistance (RTN 425/06-2013)", True),
        # A full date joined to a month and day.
        ("Effective 10/1-9/30/2026", True),
        ("Rates 1/1/2025-12/31", True),
        ("Rates 9/30/2025-10/1", True),
        # An apostrophe year after a label.
        ("Revised '24", True),
        ("Rev. \u201924 Standards", True),
        # Without a label, two digits after "/" are a year only past 31.
        ("Rates 12/32", True),
        ("Rates 12/31", False),
        ("Rates 10/1/3000", False),
        # A run right after an abbreviation period.
        ("Rev.10-24", True),
        ("Rev.10/2024", True),
        ("Eff.10/01/2025", True),
        # A month name, a dash or slash and a four-digit year.
        ("Revised Oct-2024", True),
        ("Jan-2025 Standards", True),
        ("Rates Oct/2024", True),
        ("October-2024 Rates", True),
        # Every dash is a dash; every single quote is an apostrophe.
        ("Rates 10\u201301\u20132025", True),
        ("Rates 2024\u201310\u201301", True),
        ("Effective 10\u201101\u20112025", True),
        ("Standards Oct \u201825", True),
        ("FY\u201825", True),
        ("October 1, \u201924", True),
        ("Effective October of 2024", True),
        ("Fiscal Year 25 Standards", True),
        ("Fiscal Years 2024 and 2025", True),
        # A section run after a label stays a section number.
        ("Revised 1900-3-3 Verification", False),
        ("Exceptions From 1900-3-3", False),
        ("Changes Since 2000-3-2-4", False),
        ("Revised 1900/3/3", False),
        ("Revised 2024-1", False),
        ("Sections 4.10 Through 4.15", False),
        ("Exceptions From 4.12", False),
        # A month or a day without a year does not date the text.
        ("October Rates", False),
        ("Rates for Oct.", False),
        ("Rates from Dec 1", False),
        ("Effective MAY 1", False),
        ("Effective 10/1", False),
        ("March of Dimes Deduction", False),
        # Without a label, a month and two digits can be a month and a day.
        ("Standards Oct-25", False),
        ("Standards Oct/25", False),
        ("Oct\u201325 Rates", False),
        ("Payments to 9/11 Victims", False),
        ("Prorate 1/12 of Annual Income", False),
        ("Effective 25 days after", False),
        # A year range or a bare year without a temporal label names no date.
        ("2024-2025 Income Limits", False),
        ("Income Limits 2024-25", False),
        ("Income Limits 2025", False),
        # A month-year stamp with a dash and no label reads as a range.
        ("TN 12 (10-24)", False),
        # An acronym or a name that only starts like a month is not.
        ("SEP Participants", False),
        ("Self-Employment Plan (SEP)", False),
        ("Jan Smith Exemption", False),
        ("Table 120 10", False),
        ("Effective 20 249", False),
        ("Standards October 1, 20 249", False),
        ("Section 4-3", False),
        ("Household of 1-3", False),
        ("Standards Oct-250", False),
        # Only a whole number run of a month and a year, or a full date, counts.
        ("Item 112/24", False),
        ("Chapter 10/24/3", False),
        ("Ratio 15/25", False),
        ("Chapter 3.10.25", False),
        # A dotted, or hyphenated year-first, number run is a section number.
        ("Standards 10.2025", False),
        ("Chapter 7.2010 Definitions", False),
        ("1900-3-3 Verification", False),
        ("WAG 06-38-2004", False),
        # A section run after a temporal label is still a section number.
        ("Revised 1900.3.3 Verification", False),
        ("Exceptions From 1900.3.3", False),
        ("Changes Since 2000.3.2.4", False),
        ("Defy 25", False),
        ("Standard deductions by household size", False),
        ("Rates that may apply", False),
        ("Notify 25 Households", False),
        ("Table 12", False),
        ("Block 4", False),
        ("", False),
        (None, False),
    ],
)
def test_heading_looks_dated(heading, dated):
    assert heading_looks_dated(heading) is dated


# Each label is caught with a bare year right after it (known-bad: a year
# that a temporal label dates must bar the floor).
@pytest.mark.parametrize(
    "label",
    [
        "Effective",
        "Effective:",
        "Effective in",
        "Eff",
        "Rev",
        "Expire",
        "Fiscal Year",
        "Federal Fiscal Year",
        "Calendar Year",
        "Program Year",
        "Effective Date:",
        "Effective on",
        "Eff.",
        "Prior to",
        "Before",
        "After",
        "Through",
        "Thru",
        "Until",
        "Till",
        "As of",
        "Since",
        "From",
        "Beginning",
        "Starting",
        "Ending",
        "Ended",
        "Expires",
        "Revised",
        "Rev.",
        "Updated",
        "Amended",
        "Issued",
        "Dated",
    ],
)
@pytest.mark.parametrize(
    "year", ["2024", "20 24", "1982", "10-24", "10/24", "Oct-25", "10-01-24"]
)
def test_year_after_a_temporal_label_is_dated(label, year):
    heading = f"Income Limits {label} {year}"
    assert heading_looks_dated(heading)
    assert evidence(heading).floor_barred_by_heading


# The stored headings whose floor start the earlier strict test refused: the
# outline or section number, a law named by its year and a memo identifier
# are not dates; a limit date is.
@pytest.mark.parametrize(
    "heading",
    [
        pytest.param("1900.3.3 Verification", id="section-1900.3.3"),
        pytest.param(
            "2000.3.2.1 Procedure to Calculate Income", id="section-2000.3.2.1"
        ),
        pytest.param(
            "2000.3.2.4 Allowable Self-Employment Expenses", id="section-2000.3.2.4"
        ),
        pytest.param(
            "550.527 The Radiation Exposure Compensation Act of 1990",
            id="act-of-1990",
        ),
        pytest.param(
            "550.530 AmeriCorps and the National and Community Service Trust Act"
            " of 1993",
            id="act-of-1993",
        ),
        pytest.param(
            "1. \u201cCuban-Haitian\u201d Adjustment Under the Immigration Reform"
            " and Control Act of 1986 (IRCA)",
            id="act-of-1986",
        ),
        pytest.param("WAG 06-38-04", id="memo-06-38-04"),
        pytest.param("PM 17-01-02", id="memo-17-01-02"),
        pytest.param("1900.8.3 Verification at Recertification", id="section-1900.8.3"),
        pytest.param(
            "3100.1.2 Qualifying Work Quarters for 1978 and Later", id="for-1978"
        ),
    ],
)
def test_marker_or_name_heading_keeps_the_floor(heading):
    assert not heading_looks_dated(heading)
    assert not evidence(heading).floor_barred_by_heading
    assert start_issues(FLOOR.isoformat(), evidence(heading)) == []


@pytest.mark.parametrize(
    "heading",
    [
        pytest.param(
            "2. The Exclusion - Months Prior To December 1988",
            id="prior-to-december-1988",
        ),
        pytest.param(
            "2. Conditional Entry Pursuant to Section 203(a)(7) of the Immigration"
            " and Nationality Act (INA) as in Effect Prior to 4/1/80",
            id="prior-to-4/1/80",
        ),
    ],
)
def test_limit_date_heading_still_bars_the_floor(heading):
    assert heading_looks_dated(heading)
    assert evidence(heading).floor_barred_by_heading
    assert len(start_issues(FLOOR.isoformat(), evidence(heading))) == 1


@pytest.mark.parametrize(
    "heading",
    [
        # The PA pattern: each block's heading names its own year.
        "Effective: October 1, 2024",
        # A split year that does not parse still dates the text.
        "Effective: October 1, 20 20",
        # A limit is not a start, but it still dates the text.
        "Repayment of overpayments occurring prior to April 3, 1982",
        # A bare year right after a temporal label.
        "Rates Effective 2024",
    ],
)
def test_dated_heading_bars_the_evidence_floor(heading):
    found = start_issues(FLOOR.isoformat(), evidence(heading))
    assert len(found) == 1
    message = str(found[0])
    assert (
        "dates the unit's text (a month with a year, a full date, a year "
        "after a temporal label, or another stated start), so the evidence "
        "floor `2026-08-01` "
        "is not support" in message
    )
    assert "the evidence floor `2026-08-01` (first day" not in message
    # The corpus snapshot dates and the scaffold still support a start.
    for start in (SNAPSHOT, SCAFFOLD_START):
        assert start_issues(start.isoformat(), evidence(heading)) == []


@pytest.mark.parametrize(
    "heading",
    ["Income Limits Effective 2025-7-1", "Effective 2024-1-1", "Effective: 2024-1-15"],
)
def test_a_heading_start_bars_the_floor_also_in_a_short_run(heading):
    # The heading states a start that is not the floor: the floor yields even
    # when the run alone is too short to read as a dated run.
    assert evidence(heading).floor_barred_by_heading
    assert len(start_issues(FLOOR.isoformat(), evidence(heading))) == 1


def test_heading_start_still_supports_the_start_when_the_floor_is_barred():
    heading = "Effective: October 1, 2024"
    assert evidence(heading).floor_barred_by_heading
    assert start_issues("2024-10-01", evidence(heading)) == []
    # Another refused start keeps the ordinary reason: it is not the floor.
    other = start_issues("2019-01-01", evidence(heading))
    assert len(other) == 1
    assert "so the evidence floor" not in str(other[0])
    assert "it is not the evidence floor" not in str(other[0])


@pytest.mark.parametrize(
    "heading",
    [
        None,
        "Standard deductions by household size",
        # A month without a year, a section number, a year in a name.
        "October Rates",
        "1900.3.3 Verification",
        "Trust Act of 1993",
        # The heading states the floor itself.
        "Effective: August 1, 2026",
    ],
)
def test_floor_still_supports_the_start(heading):
    assert not evidence(heading).floor_barred_by_heading
    assert start_issues(FLOOR.isoformat(), evidence(heading)) == []


def test_without_a_snapshot_there_is_no_floor_to_bar():
    unknown = StartDateEvidence(
        source_as_of=None,
        expression_date=SNAPSHOT,
        publisher_heading="Effective: October 1, 2024",
    )
    assert not unknown.floor_barred_by_heading


def test_a_snapshot_on_the_first_of_a_month_is_still_source_as_of():
    # The floor of 2026-08-01 is 2026-08-01, which is also `source_as_of`:
    # the snapshot date itself stays support (only the rounded floor yields).
    first = evidence("Effective: October 1, 2024", source_as_of=FLOOR)
    assert first.floor_barred_by_heading
    assert start_issues(FLOOR.isoformat(), first) == []


def test_preferred_start_leaves_the_barred_floor():
    assert evidence(None).preferred_start == FLOOR
    barred = evidence("Effective: October 1, 2024")
    assert barred.preferred_start == SNAPSHOT
    no_expression = StartDateEvidence(
        source_as_of=SNAPSHOT,
        expression_date=None,
        publisher_heading="Effective: October 1, 2024",
    )
    assert no_expression.preferred_start == SCAFFOLD_START
    assert FLOOR not in barred.supported_corpus_dates


def test_start_rule_does_not_offer_a_barred_floor():
    text = render_date_silent_start_guidance(
        source_as_of=SNAPSHOT,
        expression_date=SNAPSHOT,
        evidence_floor=FLOOR,
        preferred_start=SNAPSHOT,
        floor_barred_by_heading=True,
    )
    assert "the evidence floor `2026-08-01`" not in text
    assert (
        "The unit's recorded publisher heading in the corpus dates the unit's "
        "text (a month with a year, a full date, a year after a temporal "
        "label, or another stated start), so the evidence floor is not "
        "support: without a "
        "printed date, use the corpus `expression_date` `2026-07-21`." in text
    )
    unbarred = render_date_silent_start_guidance(
        source_as_of=SNAPSHOT,
        expression_date=SNAPSHOT,
        evidence_floor=FLOOR,
        preferred_start=FLOOR,
    )
    assert "Without one, use the evidence floor `2026-08-01`." in unbarred


def test_encoder_prompt_matches_the_check_for_a_dated_heading(tmp_path):
    release = _write_test_corpus_release(tmp_path, _release_rows())
    # Block 2 is headed "Effective: October 1, 2024": its start is 2024, not
    # the floor of the snapshot.
    unit = resolve_corpus_source_unit(block(2), release)
    _workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    assert "the evidence floor `2026-08-01`: the first day" not in prompt
    assert "so the evidence floor is not support" in prompt
    assert "Without one, use the evidence floor" not in prompt


@pytest.mark.parametrize(
    "metadata",
    [
        {},  # empty manifest metadata: the file stays empty
        {"title": "Doc", "heading": "Manifest heading"},  # a different heading
    ],
)
def test_encoder_bars_the_floor_also_when_the_file_does_not_show_the_heading(
    tmp_path, metadata
):
    rows = _release_rows()
    rows[2]["metadata"] = metadata  # block 2: "Effective: October 1, 2024"
    release = _write_test_corpus_release(tmp_path, rows)
    unit = resolve_corpus_source_unit(block(2), release)
    assert unit.publisher_heading is None
    assert unit.witnessed_heading == "Effective: October 1, 2024"
    workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    assert workspace.publisher_heading is None
    assert workspace.witnessed_heading == unit.witnessed_heading
    assert "so the evidence floor is not support" in prompt
    assert "Without one, use the evidence floor" not in prompt
    # The check bars the same floor for the same unit.
    pipeline = _pipeline(release)
    refused = _pipeline_start_issues(pipeline, module("2026-08-01", block(2)), block(2))
    assert len(refused) == 1 and "so the evidence floor" in refused[0]


def test_encoder_bars_the_floor_when_a_cut_render_hides_the_heading(tmp_path):
    release = _write_test_corpus_release(tmp_path, _release_rows())
    unit = resolve_corpus_source_unit(block(3), release)
    hidden = dataclasses.replace(
        unit,
        provision_metadata={
            k: v for k, v in unit.provision_metadata.items() if k != "heading"
        },
    )
    workspace, prompt = _workspace_and_prompt(tmp_path, hidden)
    assert workspace.publisher_heading is None
    assert workspace.witnessed_heading == unit.witnessed_heading
    assert "so the evidence floor is not support" in prompt


def test_encoder_offers_the_floor_for_a_dateless_heading(tmp_path):
    dateless = {1: "Standard deductions by household size", 2: "Other block"}
    release = _write_test_corpus_release(tmp_path, _release_rows(dateless))
    unit = resolve_corpus_source_unit(block(1), release)
    _workspace, prompt = _workspace_and_prompt(tmp_path, unit)
    assert "Without one, use the evidence floor `2026-08-01`." in prompt


class _Stop(Exception):
    pass


def _dated_unit_hidden_by_empty_metadata(tmp_path):
    rows = _release_rows()
    rows[2]["metadata"] = {}  # block 2: "Effective: October 1, 2024"
    release = _write_test_corpus_release(tmp_path, rows)
    return release, resolve_corpus_source_unit(block(2), release)


def _captured_workspace_kwargs(run) -> dict:
    seen: dict = {}

    def capture(**kwargs):
        seen.update(kwargs)
        raise _Stop

    with (
        patch.object(evals, "prepare_eval_workspace", side_effect=capture),
        pytest.raises(_Stop),
    ):
        run()
    return seen


def test_model_eval_passes_the_witnessed_heading_to_the_workspace(tmp_path):
    release, unit = _dated_unit_hidden_by_empty_metadata(tmp_path)
    seen = _captured_workspace_kwargs(
        lambda: evals.run_model_eval(
            citations=[block(2)],
            runner_specs=["openai:fake"],
            output_root=tmp_path / "out",
            policy_path=tmp_path / "rulespec-us" / "us",
            runtime_axiom_rules_path=tmp_path / "engine",
            corpus_release=release,
            mode="cold",
        )
    )
    assert seen["publisher_heading"] is None
    assert seen["witnessed_heading"] == unit.witnessed_heading


def test_source_eval_passes_the_witnessed_heading_to_the_workspace(tmp_path):
    release, unit = _dated_unit_hidden_by_empty_metadata(tmp_path)
    seen = _captured_workspace_kwargs(
        lambda: evals.run_source_eval(
            unit,
            ["openai:fake"],
            tmp_path / "out",
            tmp_path / "rulespec-us" / "us",
            release,
            tmp_path / "engine",
            mode="cold",
        )
    )
    assert seen["publisher_heading"] is None
    assert seen["witnessed_heading"] == unit.witnessed_heading


def test_workspace_falls_back_to_the_shown_heading(tmp_path):
    release = _write_test_corpus_release(tmp_path, _release_rows())
    unit = resolve_corpus_source_unit(block(2), release)
    shown_only = dataclasses.replace(unit, witnessed_heading=None)
    workspace, prompt = _workspace_and_prompt(tmp_path, shown_only)
    assert workspace.witnessed_heading == unit.publisher_heading
    assert "so the evidence floor is not support" in prompt
