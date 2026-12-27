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
    assert stage_durations(timeline)["landed"] == (None, 100 * 3600)
    assert stage_durations(timeline)["signed"] == (2 * 3600, 52 * 3600)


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
    assert document["schema"] == "axiom-encode/stage-timeline/v1"
    document = document["sets"][0]
    assert document["units"] == 2
    assert document["last_stage"] == {"train_pr_opened": 1, "none": 1}
    # Verdict -> train PR skips unrecorded stages; the open interval before
    # landing has no source (no --rulespec): both not attributed.
    assert document["waits"]["unattributed"]["hours"] == 48.0
    assert "ci" not in document["waits"]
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


def _totals(timeline, phase="all"):
    return {k: round(v / 3600) for k, v in wait_totals([timeline], phase).items()}


def test_overlapping_attempts_count_once():
    timeline = build_timeline(
        "us/regulation/7/273/9/a/1",
        attempts=sorted(
            [
                _attempt(0, 10, "clean_candidate", review="yes"),
                _attempt(2, 4, "refused"),
                _attempt(3, 12, "refused"),
            ],
            key=lambda a: a.started,
        ),
    )
    assert sum(seg.seconds for seg in timeline.segments) == 10 * 3600
    assert _totals(timeline) == {"encoding": 10}


def test_retries_after_a_reviewer_no_keep_their_reasons():
    timeline = build_timeline(
        "us/regulation/7/273/9/a/1",
        attempts=[
            _attempt(0, 1, "clean_candidate", review="no"),
            _attempt(5, 6, "refused", version="0.2.2"),
            _attempt(8, 9, "infra_error", version="0.2.2"),
        ],
        now=_h(20),
    )
    assert _totals(timeline) == {
        "encoding": 1,
        "review_no": 4,
        "encoder_refusal": 1 + 2,
        "infra": 1 + 11,
    }


def test_as_of_view_leaves_out_later_records():
    timeline = build_timeline(
        "us/regulation/7/273/9/a/1",
        attempts=[
            _attempt(0, 1, "clean_candidate", review="yes"),
            _attempt(30, 31, "refused"),
        ],
        events={"signing_dispatch": _h(50)},
        landed=_h(100),
        now=_h(10),
        waits=[WaitWindow("us/regulation/7/273/9/a/1", "re_pin", _h(5), _h(80))],
    )
    assert timeline.last_stage == "reviewer_verdict"
    assert timeline.attempts == 1
    assert max(seg.end for seg in timeline.segments) == _h(10)
    assert _totals(timeline) == {"encoding": 1, "review_wait": 4, "re_pin": 5}


def test_landed_without_acceptance_stops_the_encoder_reasons():
    timeline = build_timeline(
        "us/regulation/7/273/9/a/1",
        attempts=[_attempt(0, 1, "refused")],
        landed=_h(5),
        now=_h(20),
    )
    assert _totals(timeline, "to_landing") == {
        "encoder_refusal": 1,
        "runtime_install": 4,
    }
    assert _totals(timeline, "after_landing") == {"not_wired": 15}


def test_units_landed_before_their_first_attempt_leave_the_shares():
    early = build_timeline(
        "us/regulation/7/273/1",
        attempts=[_attempt(10, 11, "clean_candidate", review="yes")],
        landed=_h(0),
        now=_h(20),
    )
    assert early.landed_before_first_attempt
    later = build_timeline(
        "us/regulation/7/273/2",
        attempts=[_attempt(0, 1, "clean_candidate", review="yes")],
        landed=_h(3),
        now=_h(4),
    )
    summary = summarize([early, later], label="t", now=_h(20))
    assert summary["landed_before_first_attempt"] == 1
    assert summary["stages"]["landed"]["reached"] == 2
    assert summary["stages"]["landed"]["since_first"]["units"] == 1
    assert set(summary["waits"]) == {"encoding", "unattributed"}
    assert set(summary["waits_after_landing"]) == {"not_wired"}


def test_open_interval_without_a_source_is_unattributed():
    kwargs = dict(
        attempts=[_attempt(0, 1, "clean_candidate", review="yes")],
        review_times=[_h(2)],
        now=_h(10),
    )
    with_source = build_timeline("us/regulation/7/273/1", **kwargs)
    assert _totals(with_source)["signing_window_closed"] == 8
    without = build_timeline(
        "us/regulation/7/273/1",
        sources={
            "first_attempt",
            "clean_candidate",
            "reviewer_verdict",
            "second_review",
        },
        **kwargs,
    )
    assert _totals(without) == {"encoding": 1, "review_wait": 1, "unattributed": 8}


def test_wait_windows_outside_the_record_change_nothing():
    timeline = build_timeline(
        "us/regulation/7/273/1",
        attempts=[_attempt(5, 6, "clean_candidate", review="yes")],
        now=_h(10),
        waits=[
            WaitWindow("us/regulation/7/273/1", "re_pin", _h(0), _h(5)),
            WaitWindow("us/regulation/7/273/1", "ci", _h(10), _h(30)),
        ],
    )
    assert _totals(timeline) == {"encoding": 1, "review_wait": 4}


def test_read_events_errors_name_the_line(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json\n")
    with pytest.raises(ValueError, match=r"bad.jsonl:1: not JSON"):
        read_events([bad])
    bad.write_text("[1]\n")
    with pytest.raises(ValueError, match="not a JSON object"):
        read_events([bad])
    bad.write_text(
        json.dumps({"citation": "a", "stage": "clean_candidate", "at": "2026-12-01"})
    )
    with pytest.raises(ValueError, match="attempt records only"):
        read_events([bad])


def test_cli_rulespec_and_rule_kind(tmp_path, monkeypatch):
    from axiom_encode.delivery.landings import DoneEvent

    module = tmp_path / "candidate.yaml"
    module.write_text("format: rulespec/v1\nrules: []\n")
    results = tmp_path / "results.jsonl"
    results.write_text(
        json.dumps(
            {
                "schema": "axiom-encode-bulk/attempt/v1",
                "citation": "us/regulation/7/273/9/a/1",
                "outcome": "clean_candidate",
                "generalist_review": "yes",
                "started_utc": "2026-12-01T12:00:00Z",
                "ended_utc": "2026-12-01T13:00:00Z",
                "encoder_version": "0.2.1",
                "run_name": "q1",
                "candidate_path": str(module),
            }
        )
        + "\n"
    )
    landed_at = parse_time("2026-12-02T13:00:00Z")
    monkeypatch.setattr(
        delivery_cli,
        "_events",
        lambda args: (
            [DoneEvent(landed_at, "us/regulation/7/273/9/a/1", 1, "abc")],
            "abc",
            landed_at,
        ),
    )
    monkeypatch.setattr(
        delivery_cli, "_rule_kind_of", lambda citation, attempts: "substantive"
    )
    units = tmp_path / "units.txt"
    units.write_text("us/regulation/7/273/9/a/1\tsnap\n")
    out_json = tmp_path / "o.json"
    code = delivery_cli.main(
        [
            "stages",
            "--units",
            f"set={units}",
            "--results",
            str(results),
            "--rulespec",
            str(tmp_path),
            "--at",
            "2026-12-03T13:00:00Z",
            "--json-out",
            str(out_json),
        ]
    )
    assert code == 0
    document = json.loads(out_json.read_text())["sets"][0]
    assert document["by"]["rule_kind"]["substantive"]["units"] == 1
    assert document["by"]["program"]["snap"]["units"] == 1
    assert document["waits"] == {
        "encoding": {"hours": 1.0, "share": 0.04},
        "unattributed": {"hours": 24.0, "share": 0.96},
    }
    # No served-read source: the time after landing is not attributed.
    assert document["waits_after_landing"]["unattributed"]["hours"] == 24.0


def test_cli_errors(tmp_path):
    with pytest.raises(SystemExit, match="cannot read"):
        delivery_cli.main(["stages", "--units", f"set={tmp_path / 'missing.txt'}"])
    with pytest.raises(SystemExit, match="exclude each other"):
        delivery_cli.main(
            ["stages", "--units", "set=x", "--no-open", "--at", "2026-12-01T00:00:00Z"]
        )


def test_rule_kind_of_reads_the_latest_clean_candidate(tmp_path):
    module = tmp_path / "m.yaml"
    module.write_text("format: rulespec/v1\nrules: []\n")
    attempt = _attempt(0, 1, "clean_candidate", review="yes")
    attempt.candidate_path = str(module)
    missing = _attempt(2, 3, "clean_candidate", review="yes")
    missing.candidate_path = str(tmp_path / "gone.yaml")
    kind = delivery_cli._rule_kind_of("x", [attempt, missing])
    assert kind != "unknown"
    assert delivery_cli._rule_kind_of("x", [_attempt(0, 1, "refused")]) == "unknown"


def test_as_of_running_attempt_is_encoding():
    timeline = build_timeline(
        "us/regulation/7/273/1", attempts=[_attempt(0, 10, "refused")], now=_h(5)
    )
    assert _totals(timeline) == {"encoding": 5}


def test_clean_attempt_inside_a_failed_one_keeps_its_time():
    timeline = build_timeline(
        "us/regulation/7/273/1",
        attempts=[
            _attempt(0, 10, "refused"),
            _attempt(2, 5, "clean_candidate", review="yes"),
        ],
    )
    assert timeline.stages["reviewer_verdict"] == _h(5)
    assert _totals(timeline) == {"encoder_refusal": 2, "encoding": 3}


def test_waiting_leaves_out_units_past_the_stage():
    timeline = build_timeline(
        "us/regulation/7/273/1",
        attempts=[_attempt(0, 1, "clean_candidate", review="yes")],
        landed=_h(5),
    )
    table = summarize([timeline], label="t", now=None)["stages"]
    assert table["second_review"]["waiting"] == 0
    assert table["served_read"]["waiting"] == 1


def test_cli_rejects_bad_at_and_missing_review_records(tmp_path):
    units = tmp_path / "u.txt"
    units.write_text("a\n")
    with pytest.raises(SystemExit, match="--at"):
        delivery_cli.main(["stages", "--units", f"s={units}", "--at", "yesterday"])
    with pytest.raises(SystemExit, match="no such path"):
        delivery_cli.main(
            ["stages", "--units", f"s={units}", "--review-records", str(tmp_path / "x")]
        )
