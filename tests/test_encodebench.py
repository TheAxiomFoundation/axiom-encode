"""EncodeBench encoder track: stage table, tags, fact table, report, A/B fold.

Synthetic fixtures only: no corpus text, no queue data, no model call.
"""

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from collections import Counter
from pathlib import Path

import pytest

from axiom_encode.checks import ValidationIssue, load_checks
from axiom_encode.harness import encodebench_cli
from axiom_encode.harness.encodebench_encoder_track import (
    EncoderTrackError,
    fold_encoder_track,
    render_encoder_track_markdown,
)
from axiom_encode.harness.encodebench_facts import (
    BLOCKING_STAGE_ORDER,
    eval_suite_facts,
    join_record_review,
    load_admitted_eval_suites,
    queue_fact,
)
from axiom_encode.harness.encodebench_report import (
    INSUFFICIENT,
    ops_summary_row,
    rate_cell,
    separable_pairs,
    slice_rates,
    stage_shares,
)
from axiom_encode.harness.encodebench_stages import (
    UNMAPPED,
    prevented_stages,
    report_only_stages,
    stage_for_check,
    stage_for_failure_key,
    stage_for_message,
    stage_table,
    stages,
)
from axiom_encode.harness.encodebench_stats import (
    PairedCounts,
    mcnemar_exact_p,
    newcombe_paired_interval,
    sign_test_p,
    wilson_interval,
)
from axiom_encode.harness.encodebench_tags import UNKNOWN, compute_tags
from axiom_encode.harness.eval_board import EvalBoardError, load_eval_suite_results
from axiom_encode.harness.evals import summarize_validation_failures
from tests import test_eval_board as board_tests
from tests.test_eval_board import (
    CASE_IDENTITIES,
    _execution_identity,
    _metrics,
    _payload,
    _write_payload,
)

CODEX_CLI = {"codex_cli_version": "0.99.0", "codex_cli_sha256": "c1" * 32}


def _result(*args, **kwargs):
    """A board-test result row that records its Codex CLI binary."""
    row = board_tests._result(*args, **kwargs)
    row.update(CODEX_CLI)
    return row


REPO = Path(__file__).resolve().parents[1]
REGISTRY = REPO / "src" / "axiom_encode" / "data" / "check_registry.json"


# -- stage table ---------------------------------------------------------------


def _registry_checks() -> list[dict]:
    return json.loads(REGISTRY.read_text())["checks"]


def test_every_declared_check_has_exactly_one_stage():
    """Fails when a new check id has no stage: add it to the stage table."""
    valid = set(stages()) - {UNMAPPED}
    missing = []
    for check in _registry_checks():
        stage = stage_for_check(check["id"], gate=check["gate"])
        if stage not in valid:
            missing.append(check["id"])
    assert missing == [], (
        "Place these check ids in src/axiom_encode/data/"
        f"encodebench_check_stages.json: {missing}"
    )
    for check_id, check in load_checks().items():
        assert stage_for_check(check_id, gate=check.gate) in valid, check_id


def test_stage_table_names_no_stale_check_and_only_known_stages():
    registry_ids = {check["id"] for check in _registry_checks()}
    table = stage_table()
    stale = sorted(set(table["checks"]) - registry_ids)
    assert stale == []
    valid = set(stages())
    for section in (
        "checks",
        "message_categories",
        "message_classes",
        "message_class_prefixes",
        "gate_rules",
        "failure_key_gates",
    ):
        for key, stage in table[section].items():
            assert stage in valid and stage != UNMAPPED, (section, key, stage)
    assert report_only_stages() <= valid
    assert set(BLOCKING_STAGE_ORDER) <= valid


def test_workflow_checks_are_out_of_encoder_by_gate_rule():
    workflow = [c for c in _registry_checks() if c["gate"] == "workflow"]
    assert workflow
    for check in workflow:
        assert check["id"] not in stage_table()["checks"]
        assert stage_for_check(check["id"], gate="workflow") == "out_of_encoder"


@pytest.mark.parametrize(
    ("key", "stage"),
    [
        ("ci:complete-source-unit:numeric-recall/value-unnamed", "values"),
        ("ci:complete-source-unit:tests/exception-pair-missing", "tests"),
        ("compile:compile:rules-engine/failed", "compile"),
        ("ci:source-binding/unbound", "source_bound"),
        ("numeric_occurrence:source_numeric_value_appears_time_s", "values"),
        ("ci:embedded_scalar_literal_some_name", "values"),
        ("ci:test_case_input_invalid_input_must", "tests"),
        ("ci:fixture_execution", "tests"),
        ("ci:proof:source-evidence/not-found", "proof"),
        ("ci:proof:source-evidence/excerpt-required", "stating_text"),
        ("generalist_review:any_free_text_finding", "reviewer"),
        ("ci:never_seen_before_class", UNMAPPED),
    ],
)
def test_failure_keys_map_to_stages(key, stage):
    assert stage_for_failure_key(key) == stage


def test_messages_map_by_category_then_class():
    assert stage_for_message("[complete-source-unit:tests] no pair") == "tests"
    assert (
        stage_for_message("[importer-interface] name dropped") == "importer_interface"
    )
    assert (
        stage_for_message("Ungrounded generated numeric literal 42 in rule x")
        == "values"
    )
    assert stage_for_message("something nobody classifies") == UNMAPPED


# -- tags ----------------------------------------------------------------------

TABLE_TEXT = (
    "Household size   Gross limit   Net limit\n"
    "1   $1,696   $1,305\n"
    "2   $2,292   $1,763\n"
    "3   $2,888   $2,221\n"
)


def test_tags_from_path_and_text():
    tags = compute_tags(
        "us-xx/manual/agency/snap/page-1",
        TABLE_TEXT,
        programs=["snap"],
        furniture_risk=0,
        target_exists=False,
    )
    assert tags.jurisdiction == "us-xx"
    assert tags.path_doc_class == "manual"
    assert tags.doc_class == "table"
    assert tags.program == "snap"
    assert tags.money_values == 6
    assert tags.table_shaped is True
    assert tags.rule_form == "bracket_table"
    assert "table_with_values" in tags.rule_form_signals
    assert tags.risk_tier == "r0"
    assert tags.size_tier == "s"
    assert tags.role == "new_leaf"
    assert tags.has_readers == UNKNOWN and tags.on_benefit_path == UNKNOWN


def test_tags_phase_out_and_unknown_and_missing_text():
    phase = compute_tags(
        "us/statute/1/2/a",
        "The credit is reduced by $50 for each $1,000 by which income exceeds $75,000.",
    )
    assert phase.rule_form == "phase_out"
    assert phase.program == UNKNOWN
    plain = compute_tags("us/regulation/1/2", "This part is reserved.")
    assert plain.rule_form == UNKNOWN and plain.rule_forms == ()
    missing = compute_tags("us/regulation/1/3", None, programs=["snap", "tanf"])
    assert missing.text_available is False
    assert missing.rule_form == UNKNOWN and missing.size_tier == UNKNOWN
    assert missing.program == "multi"


# -- queue facts ---------------------------------------------------------------


def _queue_record(**overrides):
    record = {
        "schema": "axiom-encode-bulk/attempt/v1",
        "run_name": "q01-synthetic",
        "citation": "us-xx/manual/agency/snap/page-1",
        "attempt": 1,
        "encoder_version": "0.2.1",
        "encoder_commit": "a" * 40,
        "model": "model-x",
        "corpus_ref": "c" * 40,
        "outcome": "refused",
        "status": "standalone_failed",
        "compile": "yes",
        "ci": "no",
        "generalist_review": "absent",
        "validation_failure_counts": {},
        "model_attempt_index": 2,
        "input_tokens": 100,
        "output_tokens": 10,
        "cache_read_tokens": 50,
        "wall_s": 60.0,
        "target_exists_in_policy_repo": False,
    }
    record.update(overrides)
    return record


def _tags(record):
    return compute_tags(record["citation"], "Benefits are $10.", programs=["snap"])


@pytest.mark.parametrize(
    ("check_id", "stage"),
    [
        ("apply-plan:validation-binding", "out_of_encoder"),
        ("review-finding:unaddressed", "structure"),
        ("rulespec:unread-input", "structure"),
    ],
)
def test_queue_fact_locates_overlay_checks(check_id, stage):
    check = load_checks()[check_id]
    assert stage_for_check(check_id, gate=check.gate) == stage
    assert stage in BLOCKING_STAGE_ORDER

    issue = ValidationIssue(f"[{check.category}] Synthetic finding.", check=check)
    telemetry = summarize_validation_failures([("overlay", [issue])])
    key = f"overlay:{check_id}"
    assert telemetry["validation_failure_counts"] == {key: 1}
    assert stage_for_failure_key(key) == stage

    record = _queue_record(status="apply_blocked_validation", ci="yes", **telemetry)
    row = queue_fact(record, _tags(record))
    assert row["unmapped_keys"] == []
    assert row[f"stage_{stage}"] == "fail"
    assert row["first_failed_stage"] == stage


def test_queue_fact_locates_first_failed_stage():
    record = _queue_record(
        validation_failure_counts={
            "ci:complete-source-unit:tests/exception-pair-missing": 1,
            "ci:complete-source-unit:numeric-recall/value-unnamed": 2,
        }
    )
    row = queue_fact(record, _tags(record))
    assert row["stage_values"] == "fail"
    assert row["stage_tests"] == "fail"
    assert row["stage_structure"] == "pass"
    assert row["first_failed_stage"] == "values"
    assert row["gate_pass"] is False
    assert row["stage_reviewer"] == "not_reached"
    assert row["stage_stating_text"] == "not_measured"
    assert row["encode_invocations"] == 1 and row["model_attempt_index"] == 2
    assert row["wall_s"] == 60.0


def test_queue_fact_compile_failure_leaves_later_stages_unreached():
    record = _queue_record(
        compile="no",
        validation_failure_counts={"compile:compile:rules-engine/failed": 1},
    )
    row = queue_fact(record, _tags(record))
    assert row["stage_compile"] == "fail"
    assert row["stage_structure"] == "not_reached"
    assert row["first_failed_stage"] == "compile"


def test_queue_fact_clean_infra_and_unbound():
    clean = _queue_record(
        outcome="clean_candidate",
        status="standalone_validated",
        ci="yes",
        generalist_review="yes",
    )
    row = queue_fact(clean, _tags(clean))
    assert row["gate_pass"] is True and row["first_failed_stage"] is None
    assert row["stage_reviewer"] == "pass"
    infra = _queue_record(outcome="infra_error", status=None, infra_kind="setup")
    row = queue_fact(infra, _tags(infra))
    assert row["stage_infra"] == "fail" and row["first_failed_stage"] == "infra"
    unbound = _queue_record(status="source_unbound")
    row = queue_fact(unbound, _tags(unbound))
    assert row["first_failed_stage"] == "source_bound"


@pytest.mark.parametrize("outcome", ["deferred_module", "deferred_only"])
def test_a_queue_module_with_no_rules_is_never_a_gate_pass(outcome):
    record = _queue_record(outcome=outcome, status="standalone_deferred_only")
    row = queue_fact(record, _tags(record))
    assert row["gate_pass"] is False
    assert row["deferred_module"] is True
    # its own outcome: nothing failed, and the rate leaves it out
    assert row["first_failed_stage"] is None
    assert slice_rates([row], (), "gate_pass", min_n=1) == []
    nothing = _queue_record(outcome="non_computational")
    row = queue_fact(nothing, _tags(nothing))
    assert (row["gate_pass"], row["non_computational"]) == (False, True)


def test_queue_fact_keeps_unmapped_keys_visible():
    record = _queue_record(validation_failure_counts={"ci:brand_new_untyped_class": 1})
    row = queue_fact(record, _tags(record))
    assert row["unmapped_keys"] == ["ci:brand_new_untyped_class"]
    assert row["first_failed_stage"] == UNMAPPED


def test_record_review_joins_only_the_named_attempt():
    first = queue_fact(_queue_record(), _tags(_queue_record()))
    second_record = _queue_record(attempt=2, outcome="clean_candidate")
    second = queue_fact(second_record, _tags(second_record))
    joined = join_record_review(
        [first, second],
        [
            {
                "unit": first["unit"],
                "run": "q01-synthetic",
                "attempt": 2,
                "verdict": "failed",
            }
        ],
    )
    assert joined == 1
    assert first["record_review"] == "not_reviewed"
    assert second["record_review"] == "failed"
    assert second["stage_record_review"] == "fail"


# -- eval-suite facts ----------------------------------------------------------


def test_eval_suite_facts_read_metrics(tmp_path):
    bad = _metrics(ungrounded=1, covered=9)
    bad["ci_pass"] = False
    bad["ci_issues"] = ["[complete-source-unit:tests] no exception pair"]
    results = [
        _result("terra", CASE_IDENTITIES[0]),
        _result("terra", CASE_IDENTITIES[1], metrics=bad),
        _result(
            "terra",
            CASE_IDENTITIES[2],
            success=False,
            error="timed out",
            metrics=None,
            failure_kind="timeout",
            timed_out=True,
            timeout_stage="encoder",
            timeout_reason="wall",
            timeout_seconds=600,
            timeout_attempts=1,
        ),
    ]
    path = _write_payload(
        tmp_path, "r.json", _payload([("terra", "codex", "gpt-5.6-terra")], results)
    )
    payload = load_eval_suite_results(path)
    rows = eval_suite_facts(
        payload, lambda citation, _r: compute_tags(citation, None), run="arm-a"
    )
    assert [r["gate_pass"] for r in rows] == [True, False, False]
    assert rows[0]["first_failed_stage"] is None
    assert rows[0]["stage_stating_text"] == "no_findings"
    assert rows[1]["stage_values"] == "fail" and rows[1]["stage_tests"] == "fail"
    assert rows[1]["first_failed_stage"] == "values"
    # A timeout is an encoder failure at generation, not infra (review P1-3).
    assert rows[2]["stage_infra"] == "pass"
    assert rows[2]["stage_generation"] == "fail"
    assert rows[2]["first_failed_stage"] == "generation"
    assert rows[0]["encoder_version"] == "0.2.1303"
    assert rows[0]["corpus_ref"]


# -- statistics ----------------------------------------------------------------


def test_wilson_and_exact_tests():
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(0, 6) == pytest.approx(0.03125)
    assert sign_test_p(5, 5) == 1.0


def test_newcombe_paired_interval_contains_difference_and_is_symmetric():
    counts = PairedCounts(both_pass=40, fixed=12, broken=3, both_fail=45)
    low, high = newcombe_paired_interval(counts)
    assert low < counts.difference < high
    assert low > 0  # 12 vs 3 discordant at n=100 is a clear improvement
    mirrored = PairedCounts(both_pass=40, fixed=3, broken=12, both_fail=45)
    m_low, m_high = newcombe_paired_interval(mirrored)
    assert m_low == pytest.approx(-high) and m_high == pytest.approx(-low)
    none = PairedCounts(both_pass=50, fixed=0, broken=0, both_fail=50)
    n_low, n_high = newcombe_paired_interval(none)
    assert n_low < 0 < n_high


# -- report --------------------------------------------------------------------


def _fact(gate_pass, version, stage=None, review="not_reviewed", unit=None):
    return {
        "unit": unit or f"u-{version}-{gate_pass}-{stage}",
        "encoder_version": version,
        "gate_pass": gate_pass,
        "stage_infra": "pass",
        "first_failed_stage": None if gate_pass else stage,
        "record_review": review,
        "reviewer": "not_run",
        "encode_invocations": 1,
        "input_tokens": 10,
        "output_tokens": 1,
        "wall_s": 6.0,
    }


def test_small_cells_print_insufficient_data_and_no_ranking():
    rows = [_fact(True, "a")] * 5 + [_fact(False, "a", "values")] * 5
    rows += [_fact(True, "b")] * 30 + [_fact(False, "b", "tests")] * 10
    cells = slice_rates(rows, ("encoder_version",), "gate_pass", min_n=20)
    rendered = {cell.key: cell.render() for cell in cells}
    assert rendered[("a",)].startswith(INSUFFICIENT)
    assert "95% CI" in rendered[("b",)]
    assert separable_pairs(cells) == []  # one sufficient cell: nothing to rank
    shares = stage_shares(rows, ("encoder_version",))
    assert shares[("a",)]["values"] == 5 and shares[("b",)]["tests"] == 10


def test_separable_pairs_only_for_non_overlapping_intervals():
    cells = [
        rate_cell(("x",), 5, 100),
        rate_cell(("y",), 60, 100),
        rate_cell(("z",), 7, 100),
    ]
    pairs = {(a.key[0], b.key[0]) for a, b in separable_pairs(cells)}
    assert pairs == {("x", "y"), ("y", "z")}


def test_infra_rows_are_excluded_from_gate_rates():
    infra = dict(_fact(False, "a", "infra"), stage_infra="fail")
    cells = slice_rates([infra, _fact(True, "a")], (), "gate_pass", min_n=1)
    assert cells[0].n == 1


def test_ops_row_has_counts_interval_and_cost():
    rows = [_fact(True, "a", review="passed", unit=f"landed-{i}") for i in range(10)]
    rows += [_fact(True, "a")] * 15
    rows += [_fact(False, "a", "values")] * 15
    row = ops_summary_row(rows, suite="s", arm="a")
    assert row["gate_pass"]["n"] == 40 and row["gate_pass"]["status"] == "ok"
    assert row["record_review_pass"]["status"] == INSUFFICIENT
    assert row["top_first_failed_stage"] == "values"
    assert row["landed_units"] == 10 and row["tokens_per_landed_unit"] == 44
    assert row["gate_passes"] == 25


# -- encoder-version track -----------------------------------------------------

RUNNER = ("terra", "codex", "gpt-5.6-terra")


def _arm(
    tmp_path,
    name,
    passes,
    *,
    encoder_commit,
    model="gpt-5.6-terra",
    identity=None,
    complete=True,
    cases=None,
    mutate=None,
):
    """``passes`` per case: True, False, "timeout", "error-artifact", or None."""
    cases = CASE_IDENTITIES if cases is None else cases
    results = []
    for case, ok in zip(cases, passes):
        if ok == "error-artifact":
            results.append(
                _result(
                    "terra",
                    case,
                    model=model,
                    success=False,
                    error="subprocess returned 1 after artifact written",
                    failure_kind="error",
                    metrics=_metrics(),
                )
            )
            continue
        if ok is None:
            continue
        if ok == "timeout":
            results.append(
                _result(
                    "terra",
                    case,
                    model=model,
                    success=False,
                    error="timed out",
                    metrics=None,
                    failure_kind="timeout",
                    timed_out=True,
                    timeout_stage="encoder",
                    timeout_reason="wall",
                    timeout_seconds=600,
                    timeout_attempts=1,
                )
            )
            continue
        metrics = _metrics() if ok else _metrics(ungrounded=1, covered=9)
        results.append(_result("terra", case, model=model, metrics=metrics))
    execution = identity or _execution_identity(encoder_commit=encoder_commit)
    payload = _with_run_id(
        name,
        lambda: _payload(
            [("terra", "codex", model)],
            results,
            execution_identity=execution,
            complete=complete,
            case_identities=cases,
        ),
    )
    if mutate is not None:
        mutate(payload)
    return _write_payload(tmp_path, name, payload)


def _cases(n):
    """``n`` synthetic cases with distinct citations and digests."""
    return [
        {
            "index": i,
            "name": f"case{i}",
            "kind": "source",
            "corpus_citation_path": f"uk/statute/ukpga/2007/3/{i}",
            "oracle": "none",
            "sha256": f"{i:02x}" * 32,
        }
        for i in range(1, n + 1)
    ]


def _with_run_id(name, build):
    """Give each synthetic eval-suite run its own run id (one rep = one run)."""
    original = board_tests.RUN_IDENTITY
    board_tests.RUN_IDENTITY = {
        "id": str(uuid.UUID(hashlib.md5(name.encode()).hexdigest(), version=4)),
        "started_at": original["started_at"],
    }
    try:
        return build()
    finally:
        board_tests.RUN_IDENTITY = original


def test_encoder_track_pairs_cases(tmp_path):
    base = _arm(tmp_path, "a.json", [True, False, False], encoder_commit="1" * 40)
    treat = _arm(tmp_path, "b.json", [True, True, False], encoder_commit="9" * 40)
    result = fold_encoder_track([base], [treat])
    data = result.to_json()
    assert (data["both_pass"], data["fixed"], data["broken"], data["both_fail"]) == (
        1,
        1,
        0,
        1,
    )
    assert data["units"] == 3
    assert data["difference"] == pytest.approx(1 / 3)
    assert data["difference_ci95"] is None  # 3 units: interval not supported
    assert data["interval_method"].startswith("interval not supported")
    assert data["unit_sign_test"]["wins"] == 1
    assert "fixed" in render_encoder_track_markdown(result)


def test_encoder_track_refuses_same_encoder(tmp_path):
    base = _arm(tmp_path, "a.json", [True, True, True], encoder_commit="1" * 40)
    treat = _arm(tmp_path, "b.json", [True, True, True], encoder_commit="1" * 40)
    with pytest.raises(EncoderTrackError, match="same encoder identity"):
        fold_encoder_track([base], [treat])


def test_encoder_track_refuses_a_different_model(tmp_path):
    base = _arm(tmp_path, "a.json", [True] * 3, encoder_commit="1" * 40)
    treat = _arm(
        tmp_path, "b.json", [True] * 3, encoder_commit="9" * 40, model="gpt-5.6-sol"
    )
    with pytest.raises(EncoderTrackError, match="holds the model fixed"):
        fold_encoder_track([base], [treat])


def test_encoder_track_refuses_any_other_toolchain_difference(tmp_path):
    other = _execution_identity(encoder_commit="9" * 40)
    other["axiom_rules_engine"] = copy.deepcopy(other["axiom_rules_engine"])
    other["axiom_rules_engine"]["commit"] = "4" * 40
    base = _arm(tmp_path, "a.json", [True] * 3, encoder_commit="1" * 40)
    treat = _arm(
        tmp_path, "b.json", [True] * 3, encoder_commit="9" * 40, identity=other
    )
    with pytest.raises(EncoderTrackError, match="only the encoder may differ"):
        fold_encoder_track([base], [treat])


def test_encoder_track_with_reps_adds_case_sign_test(tmp_path):
    base = [
        _arm(tmp_path, f"a{i}.json", [False, False, True], encoder_commit="1" * 40)
        for i in range(2)
    ]
    treat = [
        _arm(tmp_path, f"b{i}.json", [True, True, True], encoder_commit="9" * 40)
        for i in range(2)
    ]
    data = fold_encoder_track(base, treat).to_json()
    assert data["reps"] == 2 and data["cells"]["n"] == 6 and data["units"] == 3
    assert data["fixed"] == 2 and data["both_pass"] == 1
    assert data["unit_sign_test"]["wins"] == 2 and data["unit_sign_test"]["ties"] == 1
    assert data["unit_sign_test"]["p"] == pytest.approx(0.5)
    with pytest.raises(EncoderTrackError, match="repetition counts"):
        fold_encoder_track(base, treat[:1])


# -- command -------------------------------------------------------------------


def test_cli_facts_and_report_round_trip(tmp_path):
    queue = tmp_path / "results.jsonl"
    records = [
        _queue_record(outcome="clean_candidate", status="standalone_validated"),
        _queue_record(
            citation="us-xx/manual/agency/snap/page-2",
            validation_failure_counts={"ci:complete-source-unit:tests/no-suite": 1},
        ),
    ]
    queue.write_text("".join(json.dumps(r) + "\n" for r in records))
    programs = tmp_path / "programs.json"
    programs.write_text(json.dumps({"us-xx/manual/agency/snap": ["snap"]}))
    facts = tmp_path / "facts.jsonl"
    assert (
        encodebench_cli.main(
            [
                "facts",
                "--queue-results",
                str(queue),
                "--programs-index",
                str(programs),
                "--out",
                str(facts),
            ]
        )
        == 0
    )
    rows = [json.loads(line) for line in facts.read_text().splitlines()]
    assert [r["tag_program"] for r in rows] == ["snap", "snap"]
    assert rows[1]["first_failed_stage"] == "tests"
    report = tmp_path / "report.md"
    ops = tmp_path / "ops.json"
    assert (
        encodebench_cli.main(
            [
                "report",
                "--facts",
                str(facts),
                "--slice",
                "tag_program",
                "--out",
                str(report),
                "--ops-row",
                str(ops),
            ]
        )
        == 0
    )
    text = report.read_text()
    assert INSUFFICIENT in text
    assert json.loads(ops.read_text())["rows"] == 2


def test_cli_encoder_track_refusal_exits_2(tmp_path, capsys):
    base = _arm(tmp_path, "a.json", [True] * 3, encoder_commit="1" * 40)
    code = encodebench_cli.main(
        ["encoder-track", "--baseline", str(base), "--treatment", str(base)]
    )
    assert code == 2
    assert "separate run" in capsys.readouterr().err


# -- US v0 suite proposal ------------------------------------------------------

US_V0 = REPO / "benchmarks" / "encodebench_us_v0.yaml"
US_V0_HOLDOUT = REPO / "benchmarks" / "encodebench_us_v0.holdout.txt"


def _load_selector():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "select_encodebench_suite", REPO / "scripts" / "select_encodebench_suite.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_us_v0_manifest_loads_and_matches_its_holdout_list():
    from axiom_encode.harness.evals import load_eval_suite_manifest

    manifest = load_eval_suite_manifest(US_V0)
    citations = sorted(case.corpus_citation_path for case in manifest.cases)
    holdout = US_V0_HOLDOUT.read_text().splitlines()
    assert citations == holdout
    assert len(set(holdout)) == len(holdout)
    assert manifest.gates.min_cases == len(manifest.cases)
    assert all(case.mode == "cold" for case in manifest.cases)


def test_selector_allocation_and_order_are_deterministic():
    selector = _load_selector()
    sizes = {("a",): 500, ("b",): 300, ("c",): 150, ("d",): 40, ("e",): 10}
    allocation = selector.allocate(sizes, 20, floor_min_size=100)
    assert sum(allocation.values()) == 20
    assert all(allocation[key] >= 1 for key in [("a",), ("b",), ("c",)])
    assert allocation[("a",)] > allocation[("b",)] > allocation[("c",)]
    units = [{"citation": f"x/{i}", "document": f"d{i % 3}"} for i in range(30)]
    first = selector.pick(units, 5, seed=7, group_of=lambda u: u["document"], cap=2)
    again = selector.pick(
        list(reversed(units)), 5, seed=7, group_of=lambda u: u["document"], cap=2
    )
    assert first == again
    assert Counter(u["document"] for u in first).most_common(1)[0][1] <= 2
    other = selector.pick(units, 5, seed=8, group_of=lambda u: u["document"], cap=2)
    assert other != first


# -- review fixes --------------------------------------------------------------


def test_encoder_track_unpairs_missing_cells_and_scores_timeouts(tmp_path):
    base = _arm(
        tmp_path,
        "a.json",
        [None, False, "timeout"],
        encoder_commit="1" * 40,
        complete=False,
    )
    treat = _arm(tmp_path, "b.json", [True, True, True], encoder_commit="9" * 40)
    data = fold_encoder_track([base], [treat], allow_partial=True).to_json()
    assert data["units"] == 2 and data["fixed"] == 2
    assert len(data["unpaired"]) == 1
    assert data["no_artifact_cells"] == {"baseline": 1, "treatment": 0}
    assert data["conditional_on_artifact"]["n"] == 1


def test_encoder_track_refuses_a_repeated_input(tmp_path):
    base = _arm(tmp_path, "a.json", [True, False, False], encoder_commit="1" * 40)
    treat = _arm(tmp_path, "b.json", [True, True, False], encoder_commit="9" * 40)
    with pytest.raises(EncoderTrackError, match="separate run"):
        fold_encoder_track([base, base], [treat, treat])


def test_blocking_oracle_and_out_of_encoder_findings_are_located():
    oracle = _queue_record(validation_failure_counts={"ci:oracle_coverage": 1})
    row = queue_fact(oracle, _tags(oracle))
    assert row["stage_oracle_contract"] == "fail"
    assert row["first_failed_stage"] == "oracle_contract"
    waiver = _queue_record(
        validation_failure_counts={
            "ci:validation-waivers:verifier-restate/new-entry": 1
        }
    )
    row = queue_fact(waiver, _tags(waiver))
    assert row["first_failed_stage"] == "out_of_encoder"
    bare = _queue_record(ci="no", validation_failure_counts={})
    assert queue_fact(bare, _tags(bare))["first_failed_stage"] == "unlocated"


def test_record_review_without_attempt_joins_the_last_attempt_once():
    rows = [
        queue_fact(_queue_record(attempt=n), _tags(_queue_record())) for n in (1, 2, 3)
    ]
    joined = join_record_review(
        rows, [{"unit": rows[0]["unit"], "run": "q01-synthetic", "verdict": "passed"}]
    )
    assert joined == 1
    assert [r["record_review"] for r in rows] == [
        "not_reviewed",
        "not_reviewed",
        "passed",
    ]
    joined = join_record_review(
        rows,
        [
            {
                "unit": rows[0]["unit"],
                "run": "q01-synthetic",
                "attempt": "1",
                "verdict": "failed",
            }
        ],
    )
    assert joined == 1 and rows[0]["record_review"] == "failed"
    row = ops_summary_row(rows, suite="s", arm="a")
    assert row["landed_units"] == 1


def test_selector_cap_holds_across_strata_and_shortfall_is_filled():
    selector = _load_selector()
    used = Counter()
    taken = set()
    stratum_a = [{"citation": f"a/{i}", "document": "doc"} for i in range(5)]
    stratum_b = [{"citation": f"b/{i}", "document": "doc"} for i in range(5)]
    first = selector.pick(
        stratum_a,
        3,
        seed=1,
        group_of=lambda u: u["document"],
        cap=2,
        used=used,
        taken=taken,
    )
    second = selector.pick(
        stratum_b,
        3,
        seed=1,
        group_of=lambda u: u["document"],
        cap=2,
        used=used,
        taken=taken,
    )
    assert len(first) == 2 and second == []


def test_stage_fail_rates_leave_out_out_of_encoder():
    from axiom_encode.harness.encodebench_report import stage_fail_rates

    clean = _queue_record(outcome="clean_candidate", status="standalone_validated")
    waiver = _queue_record(
        validation_failure_counts={
            "ci:validation-waivers:verifier-restate/new-entry": 1
        }
    )
    rows = [queue_fact(clean, _tags(clean))] * 30 + [queue_fact(waiver, _tags(waiver))]
    assert "out_of_encoder" not in {cell.key[0] for cell in stage_fail_rates(rows)}


def test_queue_infra_rows_leave_later_stages_not_reached():
    infra = _queue_record(outcome="infra_error", status=None, infra_kind="setup")
    row = queue_fact(infra, _tags(infra))
    assert row["stage_compile"] == "not_reached"


def test_obligation_tags_are_optional(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "axiom_encode.harness.test_obligations", None)
    tags = compute_tags("us/statute/1/2", "Benefits are $10 unless income exceeds $5.")
    assert tags.pair_obligations is None
    assert tags.pair_obligation_tier == UNKNOWN and tags.has_formula_branch == UNKNOWN

    fake = types.ModuleType("axiom_encode.harness.test_obligations")

    def source_test_obligations(text, citation):
        return types.SimpleNamespace(pair_conditions=(1, 2, 3), formula_branches=())

    fake.source_test_obligations = source_test_obligations
    monkeypatch.setitem(sys.modules, "axiom_encode.harness.test_obligations", fake)
    tags = compute_tags("us/statute/1/2", "Benefits are $10.")
    assert (tags.pair_obligations, tags.formula_branches) == (3, 0)
    assert tags.pair_obligation_tier == "2+" and tags.has_formula_branch == "no"
    assert compute_tags("us/statute/1/2", None).pair_obligation_tier == UNKNOWN


# -- review round 2 (Codex) regressions ----------------------------------------


def test_p1_1_duplicate_canonical_units_are_refused(tmp_path):
    duplicate = copy.deepcopy(CASE_IDENTITIES)
    duplicate[1]["corpus_citation_path"] = duplicate[0]["corpus_citation_path"]

    def build(name, commit, passes):
        results = []
        for case, ok in zip(duplicate, passes):
            metrics = _metrics() if ok else _metrics(ungrounded=1, covered=9)
            results.append(_result("terra", case, metrics=metrics))
        payload = _with_run_id(
            name,
            lambda: _payload(
                [("terra", "codex", "gpt-5.6-terra")],
                results,
                case_identities=duplicate,
                execution_identity=_execution_identity(encoder_commit=commit),
            ),
        )
        return _write_payload(tmp_path, name, payload)

    base = build("a.json", "1" * 40, [False, False, False])
    treat = build("b.json", "9" * 40, [True, True, True])
    with pytest.raises(EncoderTrackError, match="same unit"):
        fold_encoder_track([base], [treat])


def test_p1_1_several_runners_need_one_named_runner(tmp_path):
    def build(name, commit, ok):
        results = []
        for runner, model in (("terra", "gpt-5.6-terra"), ("sol", "gpt-5.6-sol")):
            for case in CASE_IDENTITIES:
                metrics = _metrics() if ok else _metrics(ungrounded=1, covered=9)
                results.append(_result(runner, case, model=model, metrics=metrics))
        payload = _with_run_id(
            name,
            lambda: _payload(
                [("terra", "codex", "gpt-5.6-terra"), ("sol", "codex", "gpt-5.6-sol")],
                results,
                execution_identity=_execution_identity(encoder_commit=commit),
            ),
        )
        return _write_payload(tmp_path, name, payload)

    base = build("a.json", "1" * 40, False)
    treat = build("b.json", "9" * 40, True)
    with pytest.raises(EncoderTrackError, match="name one with runner"):
        fold_encoder_track([base], [treat])
    data = fold_encoder_track([base], [treat], runner="sol").to_json()
    assert data["runner"]["name"] == "sol" and data["units"] == 3


def test_p1_2_reps_do_not_narrow_the_interval(tmp_path):
    cases = _cases(6)
    a_out = [False, False, False, True, True, False]
    b_out = [True, True, True, True, True, False]

    def arm(prefix, outcome, commit, reps):
        return [
            _arm(
                tmp_path,
                f"{prefix}{r}.json",
                outcome,
                encoder_commit=commit,
                cases=cases,
            )
            for r in range(reps)
        ]

    one = fold_encoder_track(
        arm("a1-", a_out, "1" * 40, 1), arm("b1-", b_out, "9" * 40, 1)
    ).to_json()
    many = fold_encoder_track(
        arm("a4-", a_out, "1" * 40, 4), arm("b4-", b_out, "9" * 40, 4)
    ).to_json()
    width = lambda d: d["difference_ci95"][1] - d["difference_ci95"][0]  # noqa: E731
    assert many["difference_ci95"] == one["difference_ci95"]
    assert width(many) >= width(one) > 0
    assert many["unit_sign_test"]["p"] == one["unit_sign_test"]["p"]


def test_p1_2_reviewer_cases_give_no_false_certainty(tmp_path):
    base = [
        _arm(tmp_path, f"a{r}.json", [False] * 3, encoder_commit="1" * 40)
        for r in range(2)
    ]
    treat = [
        _arm(tmp_path, f"b{r}.json", [True] * 3, encoder_commit="9" * 40)
        for r in range(2)
    ]
    data = fold_encoder_track(base, treat).to_json()
    assert data["unit_sign_test"]["p"] == pytest.approx(0.25)
    assert data["difference_ci95"] is None  # 3 units: no interval, never [100%, 100%]
    cases = _cases(1)
    base = [
        _arm(tmp_path, f"c{r}.json", [False], encoder_commit="1" * 40, cases=cases)
        for r in range(2)
    ]
    treat = [
        _arm(tmp_path, f"d{r}.json", [ok], encoder_commit="9" * 40, cases=cases)
        for r, ok in enumerate([True, False])
    ]
    data = fold_encoder_track(base, treat).to_json()
    assert data["difference_ci95"] is None and data["difference"] == 0.0
    # Any printed interval is never zero-width when the sign test is not
    # significant.
    cases = _cases(6)
    base = [
        _arm(tmp_path, f"e{r}.json", [False] * 6, encoder_commit="1" * 40, cases=cases)
        for r in range(2)
    ]
    treat = [
        _arm(
            tmp_path,
            f"f{r}.json",
            [True, True, False, False, False, False],
            encoder_commit="9" * 40,
            cases=cases,
        )
        for r in range(2)
    ]
    data = fold_encoder_track(base, treat).to_json()
    assert data["unit_sign_test"]["p"] > 0.05
    low, high = data["difference_ci95"]
    assert high - low > 0 and low <= 0


def test_p1_3_timeouts_count_as_failures_in_the_headline(tmp_path):
    base = _arm(tmp_path, "a.json", [True, True, False], encoder_commit="1" * 40)
    treat = _arm(
        tmp_path, "b.json", ["timeout", "timeout", True], encoder_commit="9" * 40
    )
    data = fold_encoder_track([base], [treat]).to_json()
    assert data["baseline_pass_rate"] == pytest.approx(2 / 3)
    assert data["treatment_pass_rate"] == pytest.approx(1 / 3)
    assert data["difference"] == pytest.approx(-1 / 3)
    assert data["broken"] == 2 and data["fixed"] == 1
    assert data["conditional_on_artifact"]["n"] == 1


def test_p2_4_fact_ingestion_uses_the_full_board_admission(tmp_path):
    from axiom_encode.harness.eval_board import EvalBoardError

    good = _arm(tmp_path, "a.json", [True, True, True], encoder_commit="1" * 40)
    payload = json.loads(Path(good).read_text())
    payload["results"] = [payload["results"][0]] * 20
    payload["coverage"]["actual_result_count"] = 20
    bad = tmp_path / "dup.json"
    bad.write_text(json.dumps(payload))
    with pytest.raises(EvalBoardError):
        load_admitted_eval_suites([bad])
    with pytest.raises(EvalBoardError, match="repeats"):
        load_admitted_eval_suites([good, good])
    assert len(load_admitted_eval_suites([good])) == 1


def test_p2_4_repeated_queue_attempts_are_refused(tmp_path):
    from axiom_encode.harness.encodebench_facts import read_queue_records

    queue = tmp_path / "results.jsonl"
    queue.write_text(json.dumps(_queue_record()) + "\n")
    with pytest.raises(ValueError, match="twice"):
        read_queue_records([queue, queue])


def test_p2_5_compile_failure_keeps_recorded_ci_findings(tmp_path):
    metrics = _metrics()
    metrics.update(
        compile_pass=False,
        compile_issues=["compile failed"],
        ci_pass=False,
        ci_issues=["[complete-source-unit:tests] No test suite"],
    )
    path = _arm(tmp_path, "a.json", [True, True, True], encoder_commit="1" * 40)
    payload = load_eval_suite_results(path)
    payload["results"][0]["metrics"] = metrics
    rows = eval_suite_facts(
        payload, lambda citation, _r: compute_tags(citation, None), run="x"
    )
    assert rows[0]["stage_compile"] == "fail"
    assert rows[0]["stage_tests"] == "fail"
    assert rows[0]["stage_values"] == "not_reached"


def test_p2_6_explicit_queue_compile_no_is_a_compile_failure():
    record = _queue_record(compile="no", validation_failure_counts={})
    row = queue_fact(record, _tags(record))
    assert row["stage_compile"] == "fail"
    assert row["stage_structure"] == "not_reached"
    assert row["first_failed_stage"] == "compile"


def test_p2_7_selector_puts_a_citation_in_the_suite_once():
    selector = _load_selector()
    taken = set()
    unit = {"citation": "us/statute/26/21", "document": "us/statute/26"}
    sample = selector.draw_sample(
        {("s",): [unit]},
        {("s",): 1},
        [unit],
        1,
        seed=1,
        per_document_cap=2,
        taken=taken,
    )
    truth = selector.pick(
        [{"citation": "us/statute/26/21"}],
        1,
        seed=1,
        group_of=lambda t: "us",
        cap=4,
        taken=taken,
    )
    assert len(sample) == 1 and truth == []


def test_selector_fills_a_stratum_shortfall():
    selector = _load_selector()
    capped = [{"citation": f"a/{i}", "document": "one-doc"} for i in range(5)]
    other = [{"citation": f"b/{i}", "document": f"doc-{i}"} for i in range(5)]
    taken = set()
    sample = selector.draw_sample(
        {("a",): capped, ("b",): other},
        {("a",): 4, ("b",): 1},
        capped + other,
        5,
        seed=3,
        per_document_cap=2,
        taken=taken,
    )
    assert len(sample) == 5
    assert sum(1 for u in sample if u["document"] == "one-doc") == 2


# -- review round 4 (Codex) regressions ----------------------------------------


def _scored_arm(tmp_path, name, ok, *, encoder_commit, body_digest):
    identity = board_tests._admission_comparison_identity()
    identity["encoder"]["commit"] = encoder_commit
    identity["source"]["body_sha256"] = body_digest
    execution = _execution_identity(encoder_commit=encoder_commit)
    execution["admission_score"] = {"enabled": True, "axiom_compose": None}
    rows = board_tests._admission_comparison_rows("terra", identity)
    for row in rows:
        row.update(CODEX_CLI)
    if not ok:
        for row in rows:
            row["metrics"] = _metrics(ungrounded=1, covered=9)
    payload = _with_run_id(
        name,
        lambda: _payload(
            [("terra", "codex", "gpt-5.6-terra")], rows, execution_identity=execution
        ),
    )
    return _write_payload(tmp_path, name, payload)


def test_r4_p1_2_admission_bindings_must_match_across_arms(tmp_path):
    base = _scored_arm(
        tmp_path, "a.json", False, encoder_commit="1" * 40, body_digest="4" * 64
    )
    other_source = _scored_arm(
        tmp_path, "b.json", True, encoder_commit="9" * 40, body_digest="6" * 64
    )
    with pytest.raises(EncoderTrackError, match="admission binding"):
        fold_encoder_track([base], [other_source])
    # Only the encoder part of the binding differs: the arms fold.
    same_source = _scored_arm(
        tmp_path, "c.json", True, encoder_commit="9" * 40, body_digest="4" * 64
    )
    assert fold_encoder_track([base], [same_source]).to_json()["fixed"] == 3


def test_r4_p2_3_rates_and_difference_use_one_weighting(tmp_path):
    base = [
        _arm(tmp_path, "a0.json", [False, False, True], encoder_commit="1" * 40)
    ] + [
        _arm(
            tmp_path,
            f"a{r}.json",
            [None, None, True],
            encoder_commit="1" * 40,
            complete=False,
        )
        for r in range(1, 4)
    ]
    treat = [
        _arm(tmp_path, f"b{r}.json", [True, True, False], encoder_commit="9" * 40)
        for r in range(4)
    ]
    data = fold_encoder_track(base, treat, allow_partial=True).to_json()
    assert data["difference"] == pytest.approx(
        data["treatment_pass_rate"] - data["baseline_pass_rate"], abs=1e-5
    )
    assert data["baseline_pass_rate"] == pytest.approx(1 / 3)
    assert data["treatment_pass_rate"] == pytest.approx(2 / 3)


def test_r4_p2_4_error_with_artifact_keeps_its_validation(tmp_path):
    path = _arm(
        tmp_path, "a.json", ["error-artifact", True, True], encoder_commit="1" * 40
    )
    payload = load_eval_suite_results(path)
    rows = eval_suite_facts(
        payload, lambda citation, _r: compute_tags(citation, None), run="x"
    )
    assert rows[0]["gate_pass"] is False
    assert rows[0]["stage_generation"] == "pass"
    assert rows[0]["stage_compile"] == "pass"
    assert rows[0]["outcome"] == "encode_error_with_artifact"
    base = _arm(tmp_path, "b.json", ["error-artifact"] * 3, encoder_commit="1" * 40)
    treat = _arm(tmp_path, "c.json", [True] * 3, encoder_commit="9" * 40)
    data = fold_encoder_track([base], [treat]).to_json()
    assert data["fixed"] == 3
    assert data["conditional_on_artifact"]["n"] == 3
    assert data["no_artifact_cells"] == {"baseline": 0, "treatment": 0}


# -- review round 5 (Codex) regressions ----------------------------------------


def test_r5_p1_arms_with_different_canonical_units_are_refused(tmp_path):
    cases = _cases(6)
    other = copy.deepcopy(cases)
    for case in other:  # same raw-citation digest, another resolved unit
        case["corpus_citation_path"] += "/a"
    base = _arm(tmp_path, "a.json", [False] * 6, encoder_commit="1" * 40, cases=cases)
    treat = _arm(tmp_path, "b.json", [True] * 6, encoder_commit="9" * 40, cases=other)
    with pytest.raises(EncoderTrackError, match="case identities"):
        fold_encoder_track([base], [treat])


def test_r5_p2_record_review_join_needs_an_unambiguous_runner():
    rows = []
    for runner in ("model-a", "model-b"):
        row = queue_fact(_queue_record(), _tags(_queue_record()))
        row.update(unit="u", run="r", attempt=1, runner=runner)
        rows.append(row)
    joined = join_record_review(
        rows,
        [
            {
                "unit": "u",
                "run": "r",
                "attempt": 1,
                "runner": "model-b",
                "verdict": "passed",
            }
        ],
    )
    assert joined == 1
    assert [r["record_review"] for r in rows] == ["not_reviewed", "passed"]
    with pytest.raises(ValueError, match="names no runner"):
        join_record_review(rows, [{"unit": "u", "run": "r", "verdict": "failed"}])


def test_r5_newcombe_reference_values():
    low, high = newcombe_paired_interval(PairedCounts(20, 12, 2, 16))
    assert low == pytest.approx(0.0561564, abs=1e-7)
    assert high == pytest.approx(0.3292070, abs=1e-7)
    low, high = newcombe_paired_interval(PairedCounts(0, 5, 0, 0))
    assert low == pytest.approx(0.385549, abs=1e-6) and high == 1.0
    assert mcnemar_exact_p(5, 0) == pytest.approx(0.0625)


def test_r5_interval_that_disagrees_with_the_exact_test_is_flagged(tmp_path):
    cases = _cases(5)
    base = _arm(tmp_path, "a.json", [False] * 5, encoder_commit="1" * 40, cases=cases)
    treat = _arm(tmp_path, "b.json", [True] * 5, encoder_commit="9" * 40, cases=cases)
    result = fold_encoder_track([base], [treat])
    data = result.to_json()
    assert data["difference_ci95"][0] > 0 and data["mcnemar_exact_p"] > 0.05
    assert data["interval_excludes_zero_but_exact_test_not_significant"] is True
    assert "read the exact test" in render_encoder_track_markdown(result)


# -- review round 6 (Codex) regressions ----------------------------------------


@pytest.mark.parametrize("retried", ["model-a", "model-b"])
def test_r6_unequal_retries_do_not_pick_a_runner(retried):
    rows = []
    for runner in ("model-a", "model-b"):
        row = queue_fact(_queue_record(), _tags(_queue_record()))
        row.update(
            unit="u", run="r", runner=runner, attempt=2 if runner == retried else 1
        )
        rows.append(row)
    with pytest.raises(ValueError, match="names no runner"):
        join_record_review(rows, [{"unit": "u", "run": "r", "verdict": "passed"}])
    with pytest.raises(ValueError, match="names no runner"):
        join_record_review(
            rows, [{"unit": "u", "run": "r", "attempt": 1, "verdict": "passed"}]
        )
    assert all(r["record_review"] == "not_reviewed" for r in rows)
    other = "model-a" if retried == "model-b" else "model-b"
    assert (
        join_record_review(
            rows, [{"unit": "u", "run": "r", "runner": other, "verdict": "passed"}]
        )
        == 1
    )
    assert {r["runner"]: r["record_review"] for r in rows}[other] == "passed"


def test_r6_one_runner_defaults_to_its_latest_attempt_and_refuses_two_verdicts():
    rows = []
    for attempt in (1, 2):
        row = queue_fact(_queue_record(), _tags(_queue_record()))
        row.update(unit="u", run="r", runner="model-a", attempt=attempt)
        rows.append(row)
    verdict = {"unit": "u", "run": "r", "verdict": "failed"}
    assert join_record_review(rows, [verdict]) == 1
    assert [r["record_review"] for r in rows] == ["not_reviewed", "failed"]
    with pytest.raises(ValueError, match="same row"):
        join_record_review(rows, [verdict, dict(verdict, attempt=2)])


# -- review round 7 (Codex) regressions ----------------------------------------


def _with_manifest_digest(digest):
    """Re-bind a payload to another suite manifest (e.g. extra allow_context)."""

    def mutate(payload):
        from axiom_encode import cli

        payload["evidence"]["manifest"]["content_sha256"] = digest
        for row in payload["results"]:
            row["admission"]["suite"]["manifest_content_sha256"] = digest
        board_tests._rebind_payload_results(payload)
        evidence = dict(payload["evidence"])
        evidence.pop("sha256", None)
        payload["evidence"]["sha256"] = cli._eval_suite_json_sha256(evidence)

    return mutate


def test_r7_p1_different_manifest_context_is_refused(tmp_path):
    cases = _cases(6)
    base = _arm(tmp_path, "a.json", [False] * 6, encoder_commit="1" * 40, cases=cases)
    treat = _arm(
        tmp_path,
        "b.json",
        [True] * 6,
        encoder_commit="9" * 40,
        cases=cases,
        mutate=_with_manifest_digest("78" * 32),
    )
    with pytest.raises(EncoderTrackError, match="manifest bytes"):
        fold_encoder_track([base], [treat])


def test_r7_p1_runner_binary_must_be_recorded_and_equal(tmp_path, monkeypatch):
    base = _arm(tmp_path, "a.json", [False] * 3, encoder_commit="1" * 40)
    treat = _arm(tmp_path, "b.json", [True] * 3, encoder_commit="9" * 40)
    data = fold_encoder_track([base], [treat]).to_json()
    assert any("not by evidence" in item for item in data["unverified_inputs"])

    def other_cli(payload):
        for row in payload["results"]:
            row["codex_cli_sha256"] = "c2" * 32
        board_tests._rebind_payload_results(payload)

    treat2 = _arm(
        tmp_path, "c.json", [True] * 3, encoder_commit="9" * 40, mutate=other_cli
    )
    with pytest.raises(EncoderTrackError, match="different CLI binaries"):
        fold_encoder_track([base], [treat2])

    def no_cli(payload):
        for row in payload["results"]:
            row.pop("codex_cli_sha256")
        board_tests._rebind_payload_results(payload)

    treat3 = _arm(
        tmp_path, "d.json", [True] * 3, encoder_commit="9" * 40, mutate=no_cli
    )
    with pytest.raises(EncoderTrackError, match="not recorded"):
        fold_encoder_track([base], [treat3])
    data = fold_encoder_track(
        [base], [treat3], allow_unrecorded_runner_binary=True
    ).to_json()
    assert any("CLI binary of runner 'terra'" in i for i in data["unverified_inputs"])


@pytest.mark.parametrize("note", ["already_cited_on_main", "review_retry_not_run"])
def test_r7_p2_queue_notes_are_not_attempts(tmp_path, note):
    from axiom_encode.harness.encodebench_facts import read_queue_records

    queue = tmp_path / "results.jsonl"
    clean = _queue_record(outcome="clean_candidate", status="standalone_validated")
    note_record = _queue_record(outcome=note, attempt=0, status=None)
    queue.write_text(json.dumps(clean) + "\n" + json.dumps(note_record) + "\n")
    notes = []
    records = read_queue_records([queue], notes=notes)
    assert [r["outcome"] for r in records] == ["clean_candidate"]
    assert [n["outcome"] for n in notes] == [note]
    rows = [queue_fact(r, _tags(r)) for r in records]
    cells = slice_rates(rows, (), "gate_pass", min_n=1)
    assert (cells[0].successes, cells[0].n) == (1, 1)
    with pytest.raises(ValueError, match="not an attempt"):
        queue_fact(note_record, _tags(note_record))


def test_r7_p2_interrupted_is_infra_and_unknown_outcomes_are_refused(tmp_path):
    from axiom_encode.harness.encodebench_facts import (
        QUEUE_OUTCOME_CLASSES,
        read_queue_records,
    )

    interrupted = _queue_record(outcome="interrupted", status=None, infra_kind=None)
    row = queue_fact(interrupted, _tags(interrupted))
    assert row["stage_infra"] == "fail" and row["outcome_class"] == "infra"
    assert slice_rates([row], (), "gate_pass", min_n=1) == []
    timeout = _queue_record(outcome="timeout", status=None)
    row = queue_fact(timeout, _tags(timeout))
    assert row["outcome_class"] == "attempt"
    assert row["first_failed_stage"] == "generation"
    assert set(QUEUE_OUTCOME_CLASSES.values()) == {"attempt", "infra", "note"}
    odd = _queue_record(outcome="something_new")
    with pytest.raises(ValueError, match="does not classify"):
        queue_fact(odd, _tags(odd))
    queue = tmp_path / "results.jsonl"
    queue.write_text(json.dumps(odd) + "\n")
    with pytest.raises(ValueError, match="does not classify"):
        read_queue_records([queue])


# -- review round 8 (Codex) regressions and the absent-field pass ---------------


def _traceless_failures(payload):
    """Rows like the producer's _suite_case_failure_results: no trace, no CLI."""
    for row in payload["results"]:
        row.update(
            success=False,
            error="[Errno 28] No space left on device",
            failure_kind="error",
            metrics=None,
            output_file="",
            generated_output_sha256=None,
            trace_file="",
            trace_sha256=None,
            context_manifest_file="",
            context_manifest_sha256=None,
        )
        row.pop("codex_cli_version", None)
        row.pop("codex_cli_sha256", None)
    board_tests._rebind_payload_results(payload)


def test_r8_p1_traceless_rows_do_not_bypass_the_binary_guard(tmp_path):
    cases = _cases(6)
    base = _arm(
        tmp_path,
        "a.json",
        [False] * 6,
        encoder_commit="1" * 40,
        cases=cases,
        mutate=_traceless_failures,
    )
    treat = _arm(tmp_path, "b.json", [True] * 6, encoder_commit="9" * 40, cases=cases)
    with pytest.raises(EncoderTrackError, match="not recorded"):
        fold_encoder_track([base], [treat])
    data = fold_encoder_track(
        [base], [treat], allow_unrecorded_runner_binary=True
    ).to_json()
    assert any("CLI binary of runner 'terra'" in i for i in data["unverified_inputs"])


def test_r8_p1_a_missing_manifest_digest_is_refused(tmp_path):
    def drop_digest(payload):
        from axiom_encode import cli

        payload["evidence"]["manifest"]["content_sha256"] = None
        evidence = dict(payload["evidence"])
        evidence.pop("sha256", None)
        payload["evidence"]["sha256"] = cli._eval_suite_json_sha256(evidence)

    base = _arm(tmp_path, "a.json", [False] * 3, encoder_commit="1" * 40)
    treat = _arm(
        tmp_path, "b.json", [True] * 3, encoder_commit="9" * 40, mutate=drop_digest
    )
    with pytest.raises(EvalBoardError):
        fold_encoder_track([base], [treat])


def test_r8_p2_queue_db_fallback_keeps_recorded_failures():
    record = _queue_record(
        outcome="refused",
        status=None,
        compile="no",
        validation_failure_counts={"compile:compile:rules-engine/failed": 1},
    )
    row = queue_fact(record, _tags(record))
    assert row["stage_compile"] == "fail"
    assert row["first_failed_stage"] == "compile"
    other = _queue_record(
        status=None,
        compile="yes",
        validation_failure_counts={"ci:complete-source-unit:tests/no-suite": 1},
    )
    row = queue_fact(other, _tags(other))
    assert row["stage_tests"] == "fail" and row["stage_compile"] == "pass"
    assert row["stage_values"] == "not_measured"


def test_r8_ci_refusal_without_a_placed_finding_is_not_a_pass():
    record = _queue_record(
        status="standalone_failed", compile="yes", ci="no", validation_failure_counts={}
    )
    row = queue_fact(record, _tags(record))
    assert (
        row["stage_tests"] == "not_measured" and row["stage_values"] == "not_measured"
    )
    assert row["first_failed_stage"] == "unlocated"


def test_r8_malformed_or_absent_fields_are_refused_or_visible(tmp_path):
    bad = _queue_record(validation_failure_counts=["ci:x"])
    with pytest.raises(ValueError, match="malformed"):
        queue_fact(bad, _tags(_queue_record()))
    path = _arm(tmp_path, "a.json", [True] * 3, encoder_commit="1" * 40)
    payload = load_eval_suite_results(path)
    del payload["results"][0]["metrics"]["ungrounded_numeric_count"]
    with pytest.raises(ValueError, match="ungrounded_numeric_count"):
        eval_suite_facts(payload, lambda c, _r: compute_tags(c, None), run="x")
    rows = [queue_fact(_queue_record(), _tags(_queue_record()))]
    unjoined = []
    joined = join_record_review(
        rows,
        [{"unit": "no/such/unit", "run": "q01-synthetic", "verdict": "passed"}],
        unjoined=unjoined,
    )
    assert joined == 0 and len(unjoined) == 1


# -- review round 9 (Codex) regressions ----------------------------------------


def test_r9_p2_1_incomplete_output_is_a_failed_attempt():
    rows = []
    for i in range(20):
        clean = _queue_record(
            citation=f"u/{i}", outcome="clean_candidate", status="standalone_validated"
        )
        rows.append(queue_fact(clean, _tags(clean)))
        incomplete = _queue_record(
            citation=f"v/{i}",
            outcome="incomplete_output",
            status="standalone_validated",
            compile="yes",
            ci="yes",
        )
        rows.append(queue_fact(incomplete, _tags(incomplete)))
    cells = slice_rates(rows, (), "gate_pass", min_n=1)
    assert (cells[0].successes, cells[0].n) == (20, 40)
    row = rows[1]
    assert row["outcome_class"] == "attempt" and row["stage_infra"] == "pass"
    assert row["stage_compile"] == "pass" and row["stage_tests"] == "fail"
    assert row["first_failed_stage"] == "tests"


def test_r9_p2_2_attempt_ordinal_is_not_summed():
    rows = []
    for index in (1, 2, 3):
        record = _queue_record(attempt=index, model_attempt_index=index)
        rows.append(queue_fact(record, _tags(record)))
    assert [r["model_attempt_index"] for r in rows] == [1, 2, 3]
    assert ops_summary_row(rows, suite="s", arm="a")["encode_invocations_total"] == 3


# -- review round 10 (Codex) regressions ---------------------------------------


def test_r10_skipped_reviews_are_not_counted_as_passes(tmp_path):
    cases = _cases(20)
    identity = _execution_identity(encoder_commit="1" * 40)
    identity["skip_reviewers"] = True
    results = [
        _result(
            "terra",
            case,
            model="gpt-5.6-terra",
            metrics=_metrics(review_pass=True, review_score=None),
        )
        for case in cases
    ]
    payload = _with_run_id(
        "skip.json",
        lambda: _payload(
            [("terra", "codex", "gpt-5.6-terra")],
            results,
            execution_identity=identity,
            case_identities=cases,
        ),
    )
    path = _write_payload(tmp_path, "skip.json", payload)
    [(_source, admitted)] = load_admitted_eval_suites([path])
    rows = eval_suite_facts(
        admitted, lambda citation, _r: compute_tags(citation, None), run="x"
    )
    assert len(rows) == 20
    assert {r["reviewer"] for r in rows} == {"skipped"}
    assert {r["stage_reviewer"] for r in rows} == {"not_measured"}
    assert slice_rates(rows, (), "reviewer_pass", min_n=1) == []
    assert slice_rates(rows, (), "gate_pass", min_n=1)[0].successes == 20


def test_r10_scoreless_review_placeholders_are_not_verdicts(tmp_path):
    def placeholders(payload):
        first, second, third = payload["results"]
        first["metrics"]["generalist_review_score"] = None  # pass, no score
        second["metrics"]["generalist_review_pass"] = False
        second["metrics"]["generalist_review_score"] = None  # reviewer error
        third["metrics"]["generalist_review_pass"] = False  # a real fail

    path = _arm(
        tmp_path, "a.json", [True] * 3, encoder_commit="1" * 40, mutate=placeholders
    )
    payload = load_eval_suite_results(path)
    rows = eval_suite_facts(
        payload, lambda citation, _r: compute_tags(citation, None), run="x"
    )
    assert [r["reviewer"] for r in rows] == ["not_run", "error", "fail"]
    [cell] = slice_rates(rows, (), "reviewer_pass", min_n=1)
    assert (cell.successes, cell.n) == (0, 1)


def test_r10_fold_refuses_arms_whose_skip_options_differ(tmp_path):
    skipped = _execution_identity(encoder_commit="9" * 40)
    skipped["skip_reviewers"] = True
    base = _arm(tmp_path, "a.json", [True] * 3, encoder_commit="1" * 40)
    treat = _arm(
        tmp_path, "b.json", [True] * 3, encoder_commit="9" * 40, identity=skipped
    )
    with pytest.raises(EncoderTrackError, match="only the encoder may differ"):
        fold_encoder_track([base], [treat])
    both = _execution_identity(encoder_commit="1" * 40)
    both["skip_reviewers"] = True
    base = _arm(tmp_path, "c.json", [True] * 3, encoder_commit="1" * 40, identity=both)
    assert fold_encoder_track([base], [treat]).to_json()["units"] == 3


# -- review round 11 (Codex) regressions ---------------------------------------


def _eval_rows(tmp_path, name, metrics_list, *, complete_source_unit=True):
    """Admitted eval-suite fact rows, one per metrics dict (built pre-digest)."""
    cases = _cases(len(metrics_list))
    results = [
        _result("terra", case, model="gpt-5.6-terra", metrics=metrics)
        for case, metrics in zip(cases, metrics_list)
    ]
    if complete_source_unit:
        for row in results:
            row["require_complete_source_unit"] = True
    payload = _with_run_id(
        name,
        lambda: _payload(
            [("terra", "codex", "gpt-5.6-terra")],
            results,
            execution_identity=_execution_identity(encoder_commit="1" * 40),
            case_identities=cases,
        ),
    )
    path = _write_payload(tmp_path, name, payload)
    [(_source, admitted)] = load_admitted_eval_suites([path])
    return eval_suite_facts(
        admitted, lambda citation, _r: compute_tags(citation, None), run="x"
    )


def _ci_metrics(issues, *, compile_pass=True, ungrounded=0, **kwargs):
    metrics = _metrics(
        compile_pass=compile_pass, ci_pass=False, ungrounded=ungrounded, **kwargs
    )
    metrics["ci_issues"] = list(issues)
    return metrics


def test_r11_malformed_companion_tests_never_read_as_passing(tmp_path):
    with_value, alone = _eval_rows(
        tmp_path,
        "a.json",
        [
            _ci_metrics(
                [
                    "RuleSpec tests must be a YAML list of cases.",
                    "Ungrounded generated numeric literal 42 in rule x",
                ],
                ungrounded=1,
            ),
            _ci_metrics(["RuleSpec tests must be a YAML list of cases."]),
        ],
    )
    assert with_value["stage_compile"] == "pass"
    assert with_value["stage_values"] == "fail"
    assert with_value["stage_tests"] == "fail"
    assert with_value["first_failed_stage"] == "values"
    assert alone["stage_compile"] == "pass"
    assert alone["stage_tests"] == "fail"
    assert alone["first_failed_stage"] == "tests"


def test_r11_every_not_run_message_is_placed_where_the_producer_means_it():
    expected = {
        "RuleSpec tests must be a YAML list of cases.": "tests",
        "No tests found.": "tests",
        "x.test.yaml YAML parse failed: bad": "tests",
        "Filing status is a derived legal classification, not a factual "
        "input: test case `t` assigns filing status via `k`.": "tests",
        "Exception test coverage missing: `r` negates `i`": "tests",
        "Zero branch test coverage missing: `n` has a formula branch": "tests",
        "Incomplete fresh scoped execution/refusal pairs.": "tests",
        "x.yaml YAML parse failed: bad": "compile",
        "RuleSpec YAML read failed: gone": "compile",
        "RuleSpec YAML artifacts are required.": "compile",
        "RuleSpec validation target is not canonical: x": "out_of_encoder",
    }
    for message, stage in expected.items():
        assert stage_for_message(message) == stage, message
    for pattern in stage_table()["message_patterns"]:
        assert pattern["stage"] in set(stages()) - {UNMAPPED}


def test_r11_ci_preflight_measures_no_ci_stage(tmp_path):
    [row] = _eval_rows(
        tmp_path, "a.json", [_ci_metrics(["x.yaml YAML parse failed: bad"])]
    )
    assert row["stage_compile"] == "fail"
    for name in ("structure", "values", "proof", "tests", "oracle_contract"):
        assert row[f"stage_{name}"] in {"not_measured", "not_reached"}, name
    for name in report_only_stages():
        assert row[f"stage_{name}"] == "not_measured", name
    [row] = _eval_rows(
        tmp_path,
        "b.json",
        [_ci_metrics(["RuleSpec validation target is not canonical: x"])],
    )
    assert row["stage_compile"] == "pass"
    for name in ("structure", "values", "proof", "tests", "oracle_contract"):
        assert row[f"stage_{name}"] == "not_measured", name
    for name in report_only_stages():
        assert row[f"stage_{name}"] == "not_measured", name
    assert row["first_failed_stage"] == "out_of_encoder"


def test_r11_ci_compile_failure_leaves_tests_not_reached(tmp_path):
    [row] = _eval_rows(
        tmp_path,
        "a.json",
        [
            _ci_metrics(
                [
                    "Axiom rules engine compile failed: boom",
                    "Ungrounded generated numeric literal 42 in rule x",
                ],
                ungrounded=1,
            )
        ],
    )
    assert row["stage_compile"] == "fail"
    assert row["stage_tests"] == "not_reached"


def test_r11_scoreless_oracle_failure_is_not_measured(tmp_path):
    def oracle(payload):
        first, second, _third = payload["results"]
        first["metrics"]["policyengine_pass"] = False  # zero comparable evidence
        second["metrics"]["policyengine_pass"] = False
        second["metrics"]["policyengine_score"] = 0.5  # a real disagreement

    path = _arm(tmp_path, "a.json", [True] * 3, encoder_commit="1" * 40, mutate=oracle)
    rows = eval_suite_facts(
        load_eval_suite_results(path),
        lambda citation, _r: compute_tags(citation, None),
        run="x",
    )
    assert [r["stage_oracle"] for r in rows] == ["not_measured", "fail", "not_measured"]


def test_r11_queue_schema_key_after_compile_pass_is_not_compile():
    record = _queue_record(
        compile="yes",
        validation_failure_counts={
            "ci:schema": 1,
            "ci:source_numeric_value_appears_time_s": 1,
        },
    )
    row = queue_fact(record, _tags(record))
    assert row["stage_compile"] == "pass"
    assert row["stage_tests"] == "not_measured"
    assert "ci:schema" in row["failed_keys"]
    alone = _queue_record(compile="yes", validation_failure_counts={"ci:schema": 1})
    row = queue_fact(alone, _tags(alone))
    assert row["stage_compile"] == "pass"
    assert row["stage_tests"] == "not_measured"
    assert row["first_failed_stage"] == "unlocated"
    compile_no = _queue_record(
        compile="no", validation_failure_counts={"compile:schema": 1, "ci:schema": 1}
    )
    row = queue_fact(compile_no, _tags(compile_no))
    assert row["stage_compile"] == "fail"


def test_r11_tests_outside_the_complete_unit_lane_are_not_assumed_to_run(tmp_path):
    finding = _ci_metrics(
        ["Ungrounded generated numeric literal 42 in rule x"], ungrounded=1
    )
    [lane] = _eval_rows(tmp_path, "a.json", [finding])
    [other] = _eval_rows(tmp_path, "b.json", [finding], complete_source_unit=False)
    assert lane["stage_tests"] == "pass"
    assert other["stage_tests"] == "not_measured"
    assert other["stage_values"] == "fail"
    [clean] = _eval_rows(tmp_path, "c.json", [_metrics()], complete_source_unit=False)
    assert clean["stage_tests"] == "pass"


# -- review round 12 (Codex) regressions ---------------------------------------

SHORT_CIRCUITS = [
    "RuleSpec validation target is not canonical: outside the repository",
    "RuleSpec YAML read failed: gone",
    "RuleSpec YAML artifacts are required.",
    "a.yaml YAML parse failed: bad",
]
#: Findings the evaluator computes outside CI and appends after its issues.
APPENDED = {
    "none": (None, None),
    "numeric_occurrence": (
        "Source numeric value 42 appears 1 time(s), but only 0 named scalar "
        "definition(s) with that value were found.",
        "values",
    ),
    "ungrounded_numeric": (
        "Ungrounded generated numeric literal 42 in rule x",
        "values",
    ),
    "citation_slice": (
        "Proof source path unsliceable: `a/b` cannot be sliced from its "
        "parent provision",
        "proof",
    ),
    "admin_aggregate": (
        "Unsupported administrative aggregate entity: `n` is declared on "
        "`Household`, but the authoritative source",
        "structure",
    ),
    "policyengine_hint": (
        "PolicyEngine hinted output `x` uses broad upstream placeholder(s)",
        "oracle_contract",
    ),
}
CI_STAGES = (
    "source_bound",
    "structure",
    "values",
    "proof",
    "tests",
    "oracle_contract",
    "stating_text",
    "importer_interface",
)


def test_r12_preflight_with_an_appended_numeric_finding(tmp_path):
    [row] = _eval_rows(
        tmp_path,
        "a.json",
        [
            _ci_metrics(
                [
                    "RuleSpec YAML artifacts are required.",
                    APPENDED["numeric_occurrence"][0],
                ]
            )
        ],
    )
    assert row["stage_values"] == "fail"
    assert row["stage_source_bound"] == "not_measured"
    assert row["stage_stating_text"] == "not_measured"
    assert row["stage_importer_interface"] == "not_measured"


@pytest.mark.parametrize("short_circuit", SHORT_CIRCUITS)
@pytest.mark.parametrize("appended", sorted(APPENDED))
def test_r12_short_circuit_with_any_appended_finding(tmp_path, short_circuit, appended):
    message, appended_stage = APPENDED[appended]
    issues = [short_circuit] + ([message] if message else [])
    [row] = _eval_rows(tmp_path, "a.json", [_ci_metrics(issues)])
    expected_fail = {stage_for_message(short_circuit)}
    if appended_stage:
        expected_fail.add(appended_stage)
    for name in CI_STAGES:
        value = row[f"stage_{name}"]
        if name in expected_fail:
            assert value == "fail", (name, value)
        else:
            assert value in {"not_measured", "not_reached"}, (name, value)


def test_r12_every_short_circuit_pattern_prevents_known_stages():
    valid = set(stages()) - {UNMAPPED}
    patterns = [p for p in stage_table()["message_patterns"] if p.get("prevents")]
    assert len(patterns) == len(SHORT_CIRCUITS)
    for pattern in patterns:
        assert set(pattern["prevents"]) <= valid
    for message, stage in APPENDED.values():
        if message:
            assert stage_for_message(message) == stage, message
            assert prevented_stages(message) == frozenset()


def test_r12_queue_short_circuit_key_with_appended_keys():
    record = _queue_record(
        compile="no",
        validation_failure_counts={
            "ci:rulespec_yaml_artifacts_are_required": 1,
            "numeric_occurrence:source_numeric_value_appears_time_s": 1,
        },
    )
    row = queue_fact(record, _tags(record))
    assert row["stage_values"] == "fail"
    for name in ("source_bound", "structure", "proof", "tests"):
        assert row[f"stage_{name}"] in {"not_measured", "not_reached"}, name
    record = _queue_record(
        compile="yes",
        validation_failure_counts={
            "ci:rulespec_validation_target_is_not_canonical": 1,
            "numeric_occurrence:source_numeric_value_appears_time_s": 1,
        },
    )
    row = queue_fact(record, _tags(record))
    assert row["stage_values"] == "fail"
    assert row["stage_out_of_encoder"] == "fail"
    for name in ("source_bound", "structure", "proof", "tests"):
        assert row[f"stage_{name}"] == "not_measured", name
