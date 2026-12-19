from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from axiom_encode.delivery import __main__ as delivery_cli
from axiom_encode.delivery.stages import (
    Attempt,
    WaitWindow,
    build_timeline,
    parse_time,
    read_events,
    stage_durations,
    summarize,
    wait_totals,
)

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


def _h(hours: float) -> datetime:
    return T0 + timedelta(hours=hours)


def _attempt(
    start, end, outcome, review="absent", version="0.2.1", run="q1-t1-snap-b01"
):
    return Attempt(
        citation="us/regulation/7/273/9/a/1",
        started=_h(start),
        ended=_h(end),
        outcome=outcome,
        review=review,
        encoder_version=version,
        run_name=run,
    )


def test_attempt_phase_reasons_and_stages():
    attempts = [
        _attempt(0, 1, "refused"),
        _attempt(5, 6, "refused", version="0.2.2"),  # gap 1-5: new runtime
        _attempt(7, 8, "infra_error", version="0.2.2"),
        _attempt(9, 10, "clean_candidate", review="no", version="0.2.2"),
        _attempt(12, 13, "clean_candidate", review="yes", version="0.2.2"),
    ]
    timeline = build_timeline(
        "us/regulation/7/273/9/a/1",
        attempts=attempts,
        review_times=[_h(20), _h(21), _h(40)],
        landed=_h(100),
        events={"signing_dispatch": _h(50), "signed": _h(52)},
    )
    stages = timeline.stages
    assert stages["first_attempt"] == _h(0)
    assert stages["clean_candidate"] == _h(10)
    assert stages["reviewer_verdict"] == _h(13)
    # The review pass: records within 6 h of the first one after the verdict.
    assert stages["second_review"] == _h(21)
    totals = {k: round(v / 3600) for k, v in wait_totals([timeline]).items()}
    assert totals == {
        "encoder_refusal": 2 + 1,  # two refused attempts + the 6-7 retry gap
        "runtime_install": 4,
        "infra": 1 + 1,
        "encoding": 2,
        "review_no": 2,
        "review_wait": 8,
        "signing_window_closed": 29,
        "signing_run": 2,
        # signed -> landed skips the train stage: not attributed.
        "unattributed": 48,
    }
    assert timeline.dimensions["program"] == "snap"
    assert timeline.dimensions["jurisdiction"] == "us"
    assert stage_durations(timeline)["landed"] == (48 * 3600, 100 * 3600)


def test_wait_windows_override_and_open_interval():
    attempts = [_attempt(0, 1, "clean_candidate", review="yes")]
    timeline = build_timeline(
        "us-az/manual/des/faa5/x/block-1",
        attempts=attempts,
        events={"train_pr_opened": _h(10)},
        waits=[
            WaitWindow(
                "us-az/manual/des/faa5/x/block-1", "merge_queue_failure", _h(10), _h(15)
            )
        ],
        now=_h(20),
    )
    totals = {k: round(v / 3600) for k, v in wait_totals([timeline]).items()}
    # 1-10 skips the review and signing stages (not attributed), 10-15 lost
    # to the failed train, 15-20 open, waiting to land (default ci).
    assert totals == {
        "encoding": 1,
        "unattributed": 9,
        "merge_queue_failure": 5,
        "ci": 5,
    }
    assert timeline.last_stage == "train_pr_opened"


def test_never_accepted_unit_waits_on_the_encoder():
    timeline = build_timeline(
        "us/regulation/7/273/9/a/2",
        attempts=[_attempt(0, 1, "refused")],
        now=_h(5),
    )
    totals = {k: round(v / 3600) for k, v in wait_totals([timeline]).items()}
    assert totals == {"encoder_refusal": 1, "runtime_install": 4}
    assert timeline.last_stage == "first_attempt"
    # A newer runtime in use from hour 3: the unit then waits in the queue.
    timeline = build_timeline(
        "us/regulation/7/273/9/a/2",
        attempts=[_attempt(0, 1, "refused")],
        now=_h(5),
        runtimes={"0.2.1": _h(0), "0.2.2": _h(3)},
    )
    totals = {k: round(v / 3600) for k, v in wait_totals([timeline]).items()}
    assert totals == {"encoder_refusal": 1, "runtime_install": 2, "queue_wait": 2}


def test_landed_without_attempts_has_no_segments():
    timeline = build_timeline("us/statute/7/2014/a", landed=_h(3), now=_h(10))
    assert timeline.stages == {"landed": _h(3)}
    totals = wait_totals([timeline])
    assert set(totals) == {"not_wired"}


def test_summary_medians_and_shares():
    timelines = [
        build_timeline(
            f"us/regulation/7/273/{n}",
            attempts=[_attempt(0, 1, "clean_candidate", review="yes")],
            landed=_h(1 + n),
        )
        for n in (1, 2, 3)
    ]
    summary = summarize(timelines, label="t", now=None)
    landed = summary["stages"]["landed"]
    assert landed["reached"] == 3
    assert landed["since_first"]["median_h"] == 3.0
    # Verdict -> landed with the stages between not recorded.
    assert summary["waits"]["unattributed"]["share"] == pytest.approx(6 / 9, abs=1e-3)
    assert set(summary["by"]) == {
        "program",
        "jurisdiction",
        "document_kind",
        "rule_kind",
    }


def test_read_events_validates(tmp_path):
    good = tmp_path / "e.jsonl"
    good.write_text(
        "\n".join(
            [
                json.dumps(
                    {"citation": "a", "stage": "signed", "at": "2026-12-01T10:00:00Z"}
                ),
                json.dumps(
                    {"citation": "a", "stage": "signed", "at": "2026-12-01T09:00:00Z"}
                ),
                json.dumps(
                    {
                        "citation": "a",
                        "wait": "re_pin",
                        "start": "2026-12-01",
                        "end": "2026-12-02",
                    }
                ),
            ]
        )
    )
    stages, waits = read_events([good])
    assert stages["a"]["signed"] == parse_time("2026-12-01T09:00:00Z")
    assert waits[0].reason == "re_pin"
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"citation": "a", "stage": "nope", "at": "2026-12-01"}))
    with pytest.raises(ValueError, match="bad stage"):
        read_events([bad])


def test_cli_stages_writes_json_and_markdown(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(
        json.dumps(
            {
                "schema": "axiom-encode-bulk/attempt/v1",
                "citation": "us/regulation/7/273/9/a/1",
                "outcome": "clean_candidate",
                "generalist_review": "yes",
                "started_utc": "2026-12-01T12:00:00Z",
                "ended_utc": "2026-12-01T12:30:00Z",
                "encoder_version": "0.2.1",
                "run_name": "q1-t1-snap-b01",
            }
        )
        + "\n"
    )
    events = tmp_path / "events.jsonl"
    events.write_text(
        json.dumps(
            {
                "citation": "us/regulation/7/273/9/a/1",
                "stage": "train_pr_opened",
                "at": "2026-12-02T12:30:00Z",
            }
        )
        + "\n"
    )
    units = tmp_path / "units.txt"
    units.write_text("us/regulation/7/273/9/a/1\nus/regulation/7/273/9/a/2\n")
    out_json, out_md = tmp_path / "o.json", tmp_path / "o.md"
    assert (
        delivery_cli.main(
            [
                "stages",
                "--units",
                f"set={units}",
                "--results",
                str(results),
                "--events",
                str(events),
                "--at",
                "2026-12-03T12:30:00Z",
                "--per-unit",
                "--json-out",
                str(out_json),
                "--markdown-out",
                str(out_md),
            ]
        )
        == 0
    )
    document = json.loads(out_json.read_text())
    assert document["units"] == 2
    assert document["last_stage"] == {"train_pr_opened": 1, "none": 1}
    assert document["waits"]["unattributed"]["hours"] == 24.0
    assert document["waits"]["ci"]["hours"] == 24.0
    assert "| train_pr_opened | 1 |" in out_md.read_text()
    assert str(tmp_path) not in out_json.read_text()


def test_wait_phases_split_at_landing():
    timeline = build_timeline(
        "us/regulation/7/273/9/a/1",
        attempts=[_attempt(0, 1, "clean_candidate", review="yes")],
        events={
            "second_review": _h(3),
            "signing_dispatch": _h(5),
            "signed": _h(6),
            "train_pr_opened": _h(8),
        },
        landed=_h(10),
        now=_h(30),
    )
    to = {k: round(v / 3600) for k, v in wait_totals([timeline], "to_landing").items()}
    after = {
        k: round(v / 3600) for k, v in wait_totals([timeline], "after_landing").items()
    }
    assert to == {
        "encoding": 1,
        "review_wait": 2,
        "signing_window_closed": 2,
        "signing_run": 1,
        "train_batching": 2,
        "ci": 2,
    }
    assert after == {"not_wired": 20}
