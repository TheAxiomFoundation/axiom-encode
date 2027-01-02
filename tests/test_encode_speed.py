import json
from pathlib import Path

from axiom_encode.harness import encode_speed as es


def _record(tmp_path: Path, citation: str, attempt: int, outcome: str, **extra):
    attempt_dir = tmp_path / citation.replace("/", "-") / f"attempt-{attempt}"
    (attempt_dir / "evidence" / "source").mkdir(parents=True)
    (attempt_dir / "evidence" / "source" / "source.txt").write_text(
        extra.pop("text", "The amount is $100 if the household has income."),
        encoding="utf-8",
    )
    candidate = attempt_dir / "candidate.yaml"
    candidate.write_text(
        "format: rulespec/v1\n"
        "imports:\n  - us/statute/7/2014\n"
        "rules:\n  - name: a\n    kind: derived\n  - name: b\n    kind: derived\n",
        encoding="utf-8",
    )
    record = {
        "schema": "axiom-encode-bulk/attempt/v1",
        "run_name": extra.pop("run", "r1"),
        "citation": citation,
        "attempt": attempt,
        "outcome": outcome,
        "encoder_version": "0.2.2446",
        "model": "gpt-6.1-sol",
        "attempt_dir": str(attempt_dir),
        "candidate_path": str(candidate),
        "generalist_review": "yes",
        "wall_s": 100.0,
        "stage_seconds": {
            "model_call": 50.0,
            "review_model_call": 10.0,
            "candidate_validation": 20.0,
            "artifact_repair": 0.0,
            "prepare": 15.0,
        },
        "source_chars": 47,
    }
    record.update(extra)
    return record


def _write(tmp_path: Path, records) -> Path:
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_level_and_source_type():
    assert es.level_of("us/statute/7/2014") == "federal"
    assert es.level_of("us-ca/regulation/22/63-300") == "state"
    assert es.level_of("us-ca-sf/ordinance/1") == "local"
    assert es.level_of("uk/legislation/x") == "other"
    assert es.source_type_of("us/manual/ssa/poms/si/1") == "manual"
    assert es.source_type_of("us-ar/policy/dhs/1") == "guidance"
    assert es.source_type_of("us/form/irs/ty2025/i8962") == "guidance"
    assert es.source_type_of("us/statute/7/2014") == "statute"


def test_complexity_band_uses_source_text_only():
    simple = es.complexity("us/statute/1", "A person is eligible.", None)
    assert simple["band"] == "simple"
    long_text = (
        "If the income is more than $100, unless excepted, see section 5 and "
        "section 6 and section 7 and section 8.\n" * 40
    )
    complex_ = es.complexity("us/statute/1", long_text, None)
    assert complex_["band"] == "complex"
    assert complex_["xrefs"] >= 4
    no_text = es.complexity("us/statute/1", None, 2500)
    assert no_text["text_available"] is False
    assert no_text["band"] == "medium"


def test_unit_journey_stops_at_first_accept_and_skips_infra(tmp_path):
    records = [
        _record(
            tmp_path,
            "us/statute/7/2014/a",
            1,
            "refused",
            started_utc="2026-12-01T00:00:00+00:00",
            ended_utc="2026-12-01T00:01:40+00:00",
        ),
        _record(
            tmp_path,
            "us/statute/7/2014/a",
            2,
            "rate_limited",
            started_utc="2026-12-01T00:02:00+00:00",
            ended_utc="2026-12-01T00:02:10+00:00",
            wall_s=10.0,
        ),
        _record(
            tmp_path,
            "us/statute/7/2014/a",
            3,
            "clean_candidate",
            started_utc="2026-12-01T00:03:00+00:00",
            ended_utc="2026-12-01T00:04:40+00:00",
        ),
        _record(
            tmp_path,
            "us/statute/7/2014/a",
            4,
            "clean_candidate",
            started_utc="2026-12-01T00:05:00+00:00",
            ended_utc="2026-12-01T00:06:40+00:00",
        ),
    ]
    rows = es.load_rows([_write(tmp_path, records)])
    (journey,) = es.unit_journeys(rows)
    assert journey["attempts"] == 2
    assert journey["wall_s"] == 200.0
    assert journey["retry_s"] == 100.0
    assert journey["infra_s"] == 10.0
    assert journey["accepted"] is True
    assert journey["first_outcome"] == "refused"
    assert journey["rules"] == 2 and journey["imports"] == 1


def test_records_without_stage_split_are_left_out(tmp_path):
    records = [
        _record(tmp_path, "us/statute/1", 1, "clean_candidate", stage_seconds=None),
        _record(tmp_path, "us/statute/2", 1, "clean_candidate"),
    ]
    rows = es.load_rows([_write(tmp_path, records)])
    assert [r["citation"] for r in rows] == ["us/statute/2"]


def test_busy_seconds_merges_overlapping_attempts():
    rows = [
        {"started": "2026-12-01T00:00:00+00:00", "ended": "2026-12-01T00:01:40+00:00"},
        {"started": "2026-12-01T00:01:00+00:00", "ended": "2026-12-01T00:02:00+00:00"},
        {"started": "2026-12-01T00:10:00+00:00", "ended": "2026-12-01T00:10:30+00:00"},
    ]
    assert es.busy_seconds(rows) == 150.0


def test_report_and_cli(tmp_path):
    records = [
        _record(
            tmp_path,
            "us/statute/1",
            1,
            "clean_candidate",
            started_utc="2026-12-01T00:00:00+00:00",
            ended_utc="2026-12-01T00:01:40+00:00",
        ),
        _record(
            tmp_path,
            "us-ca/manual/x/1",
            1,
            "refused",
            started_utc="2026-12-01T00:00:00+00:00",
            ended_utc="2026-12-01T00:01:40+00:00",
        ),
        _record(
            tmp_path,
            "us-ca/manual/x/2",
            1,
            "deferred_module",
            started_utc="2026-12-01T00:02:00+00:00",
            ended_utc="2026-12-01T00:03:40+00:00",
        ),
    ]
    path = _write(tmp_path, records)
    report = es.build_report(es.load_rows([path]))
    overall = report["overall"]
    assert overall["units"] == 3
    assert overall["accepted_units"] == 1
    assert overall["no_module_units"] == 1
    assert overall["first_pass_rate"] == 1 / 3
    assert overall["wall_s_per_accepted_unit"] == 300.0
    assert report["mean_concurrency"] == 300.0 / 200.0
    assert {"band", "level", "source_type", "bandxlevelxsource_type"} <= set(
        report["by"]
    )
    out = tmp_path / "speed.json"
    md = tmp_path / "speed.md"
    assert (
        es.main(
            ["--results", str(path), "--json-out", str(out), "--markdown-out", str(md)]
        )
        == 0
    )
    assert json.loads(out.read_text())["schema"] == es.SPEED_SCHEMA
    assert "level: federal" in md.read_text()
