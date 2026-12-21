"""The evidence floor yields to a dated recorded publisher heading.

A table block whose witnessed heading prints a date ("Effective: October 1,
2024") dates its own text. The calendar evidence floor only rounds the
corpus snapshot date, so for such a unit it is no support: a start that is
the floor is refused. A heading that looks dated but does not parse (a split
year, "October 1, 20 20") bars the floor too. Every heading here is
synthetic; none is corpus text.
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
        ("Effective: October 1, 2024", True),
        ("Effective: October 1, 20 20", True),
        ("Effective 20 20", True),
        ("October Rates", True),
        ("Rates for Oct.", True),
        ("Rates from Dec 1", True),
        ("Effective MAY 1", True),
        ("Effective May. 1", True),
        ("2024-2025 Income Limits", True),
        ("Income Limits 2024-25", True),
        ("FFY25 Standards", True),
        ("FFY 25 Standards", True),
        ("SFY25 Rates", True),
        ("Effective 2024/10/01", True),
        ("Effective 10.1.2024", True),
        ("Rates (Rev. 10-24)", True),
        ("TN 12 (10-24)", True),
        ("Counties Exempt 12/96 Through 12/98", True),
        ("Household Composition (Change #2-2023)", True),
        ("Revised 10-24", True),
        ("Effective 10-2025", True),
        ("Standards 10.2025", True),
        ("Standards Oct-25", True),
        ("Standards Oct/25", True),
        ("Effective 10/1", True),
        # Strict: a month name is a date word also in a name.
        ("March of Dimes Deduction", True),
        # An acronym or a name that only starts like a month is not.
        ("SEP Participants", False),
        ("Self-Employment Plan (SEP)", False),
        ("Jan Smith Exemption", False),
        ("Table 120 10", False),
        ("Effective 20 249", False),
        ("Section 4-3", False),
        ("Household of 1-3", False),
        ("Standards Oct-250", False),
        ("Standards effective May 2025", True),
        ("Repayment of overpayments occurring prior to April 3, 1982", True),
        ("(TN 12 - 10/2024)", True),
        ("Standard deductions by household size", False),
        ("Rates that may apply", False),
        ("Table 12", False),
        ("Block 4", False),
        ("", False),
        (None, False),
    ],
)
def test_heading_looks_dated(heading, dated):
    assert heading_looks_dated(heading) is dated


@pytest.mark.parametrize(
    "heading",
    [
        # The PA pattern: each block's heading names its own year.
        "Effective: October 1, 2024",
        # A split year that does not parse still dates the text.
        "Effective: October 1, 20 20",
        # A limit is not a start, but it still dates the text.
        "Repayment of overpayments occurring prior to April 3, 1982",
        "October Rates",
    ],
)
def test_dated_heading_bars_the_evidence_floor(heading):
    found = start_issues(FLOOR.isoformat(), evidence(heading))
    assert len(found) == 1
    message = str(found[0])
    assert (
        "prints or looks to print a date, so the evidence floor `2026-08-01` "
        "is not support" in message
    )
    assert "the evidence floor `2026-08-01` (first day" not in message
    # The corpus snapshot dates and the scaffold still support a start.
    for start in (SNAPSHOT, SCAFFOLD_START):
        assert start_issues(start.isoformat(), evidence(heading)) == []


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
        "The unit's recorded publisher heading in the corpus prints or looks "
        "to print a date, so the evidence floor is not support: without a "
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
