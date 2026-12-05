"""EncodeBench fact table: one row per (unit, encoder version, runner, attempt).

Every EncodeBench report is a cut of this table. A row carries the unit's
identity and tags, one column per pipeline stage, the final outcome, the
advisory verdicts, and cost. Two inputs are read:

* ``eval-suite`` ``results.json`` payloads (``eval_board.SUPPORTED_RESULTS_SCHEMA``),
  through ``eval_board.load_eval_suite_results`` so the same digest checks
  apply;
* queue attempt records (``axiom-encode-bulk/attempt/v1`` JSON lines).

Stage states
------------
``pass``         the stage ran and found nothing blocking;
``fail``         the stage ran and refused;
``not_reached``  an earlier stage stopped the run;
``not_measured`` this input does not record the stage.

Report-only stages (stating text, importer interface) use ``findings`` /
``no_findings`` / ``not_measured`` instead, and never decide
``first_failed_stage``. An ``eval-suite`` result drops an empty report list,
so for those rows ``no_findings`` also covers "the encoder had no report".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from axiom_encode.harness.encodebench_stages import (
    UNMAPPED,
    report_only_stages,
    stage_for_failure_key,
    stage_for_message,
    stages,
)
from axiom_encode.harness.encodebench_tags import UNKNOWN, UnitTags
from axiom_encode.harness.eval_board import result_gate_pass

FACT_SCHEMA = "axiom-encode/encodebench-fact/v1"
QUEUE_ATTEMPT_SCHEMA = "axiom-encode-bulk/attempt/v1"

#: Stages a validated artifact passes through, in order, before the advisory
#: verdicts. ``first_failed_stage`` is the first of these with ``fail``.
BLOCKING_STAGE_ORDER = (
    "infra",
    "source_bound",
    "compile",
    "structure",
    "values",
    "proof",
    "tests",
    "oracle_contract",
    "out_of_encoder",
)
#: ``first_failed_stage`` of a refused row with no finding the table places.
UNLOCATED = "unlocated"
ADVISORY_STAGES = ("reviewer", "record_review", "oracle")

_QUEUE_INFRA_OUTCOMES = frozenset(
    {"infra_error", "rate_limited", "timeout", "unknown", "incomplete_output"}
)

TagLookup = Callable[[str, Mapping[str, Any]], UnitTags]


def _stage_columns() -> dict[str, str]:
    return {f"stage_{name}": "not_measured" for name in stages() if name != UNMAPPED}


def _first_failed(row: Mapping[str, Any]) -> str | None:
    for name in BLOCKING_STAGE_ORDER:
        if row.get(f"stage_{name}") == "fail":
            return name
    if row.get("unmapped_keys"):
        return UNMAPPED
    if not row.get("gate_pass") and row.get("stage_infra") != "fail":
        return UNLOCATED
    return None


def _apply_validation_stages(
    row: dict[str, Any],
    failed_stages: set[str],
    *,
    compile_ran: bool,
    validation_ran: bool,
) -> None:
    """Fill the validator stages from the set of stages with a finding."""
    report_only = report_only_stages()
    if not validation_ran:
        return
    row["stage_source_bound"] = "fail" if "source_bound" in failed_stages else "pass"
    row["stage_compile"] = "fail" if "compile" in failed_stages else "pass"
    for name in ("structure", "values", "proof", "tests", "oracle_contract"):
        if not compile_ran:
            row[f"stage_{name}"] = "not_reached"
        else:
            row[f"stage_{name}"] = "fail" if name in failed_stages else "pass"
    for name in report_only:
        if name in failed_stages:
            row[f"stage_{name}"] = "findings"
    # Checks of workflow, manifest and guard gates never run in an encode;
    # a finding of one is still a refusal and is located, not dropped.
    if "out_of_encoder" in failed_stages:
        row["stage_out_of_encoder"] = "fail"


def queue_fact(record: Mapping[str, Any], tags: UnitTags) -> dict[str, Any]:
    """One fact row from one queue attempt record."""
    if record.get("schema") != QUEUE_ATTEMPT_SCHEMA:
        raise ValueError(f"Not a queue attempt record: {record.get('schema')!r}")
    outcome = str(record.get("outcome") or UNKNOWN)
    status = record.get("status")
    row: dict[str, Any] = {
        "schema": FACT_SCHEMA,
        "input": "queue",
        "run": record.get("run_name"),
        "unit": record.get("citation"),
        "attempt": record.get("attempt"),
        "encoder_version": record.get("encoder_version"),
        "encoder_commit": record.get("encoder_commit"),
        "runner": record.get("model"),
        "backend": "codex",
        "model": record.get("model"),
        "corpus_ref": record.get("corpus_ref"),
        **{f"tag_{key}": value for key, value in tags.to_dict().items()},
        **_stage_columns(),
        "outcome": outcome,
        "gate_pass": outcome in {"clean_candidate", "deferred_module"},
        "deferred_module": outcome == "deferred_module",
        "failed_keys": [],
        "unmapped_keys": [],
        "reviewer": UNKNOWN,
        "record_review": "not_reviewed",
        "oracle_class": "not_measured",
        "model_attempts": record.get("model_attempt_index"),
        "input_tokens": record.get("input_tokens"),
        "output_tokens": record.get("output_tokens"),
        "cache_read_tokens": record.get("cache_read_tokens"),
        "wall_s": record.get("wall_s"),
    }
    counts = record.get("validation_failure_counts") or {}
    keys = sorted(counts) if isinstance(counts, dict) else []
    failed_stages: set[str] = set()
    for key in keys:
        stage = stage_for_failure_key(key)
        if stage == UNMAPPED:
            row["unmapped_keys"].append(key)
        else:
            failed_stages.add(stage)
    row["failed_keys"] = keys
    if outcome in _QUEUE_INFRA_OUTCOMES or record.get("infra_kind"):
        row["stage_infra"] = "fail"
        row["gate_pass"] = False
        for name in BLOCKING_STAGE_ORDER[1:]:
            row[f"stage_{name}"] = "not_reached"
    else:
        row["stage_infra"] = "pass"
        if status == "source_unbound":
            row["stage_source_bound"] = "fail"
        else:
            validation_ran = status in {"standalone_validated", "standalone_failed"}
            compile_ran = record.get("compile") == "yes" or (
                validation_ran and "compile" not in failed_stages
            )
            _apply_validation_stages(
                row,
                failed_stages,
                compile_ran=compile_ran,
                validation_ran=validation_ran,
            )
    review = record.get("generalist_review")
    row["reviewer"] = {
        "yes": "pass",
        "no": "fail",
        "absent": "not_run",
        "error": "error",
    }.get(str(review), UNKNOWN)
    row["stage_reviewer"] = {
        "pass": "pass",
        "fail": "fail",
        "not_run": "not_reached",
    }.get(row["reviewer"], "not_measured")
    row["first_failed_stage"] = _first_failed(row)
    return row


def eval_suite_facts(
    payload: Mapping[str, Any],
    tag_lookup: TagLookup,
    *,
    run: str,
) -> list[dict[str, Any]]:
    """Fact rows from one loaded ``eval-suite`` results payload."""
    identity = payload.get("evidence", {}).get("execution_identity") or {}
    encoder = identity.get("axiom_encode") or {}
    corpus = payload.get("evidence", {}).get("corpus") or {}
    rows: list[dict[str, Any]] = []
    for result in payload.get("results") or []:
        if not isinstance(result, Mapping):
            continue
        citation = str(result.get("citation") or "")
        tags = tag_lookup(citation, result)
        metrics = (
            result.get("metrics")
            if isinstance(result.get("metrics"), Mapping)
            else None
        )
        row: dict[str, Any] = {
            "schema": FACT_SCHEMA,
            "input": "eval-suite",
            "run": run,
            "unit": citation,
            "attempt": 1 + int(result.get("retry_count") or 0),
            "encoder_version": encoder.get("version"),
            "encoder_commit": encoder.get("commit") or encoder.get("tree_sha256"),
            "runner": result.get("runner"),
            "backend": result.get("backend"),
            "model": result.get("model"),
            "corpus_ref": corpus.get("corpus_release"),
            **{f"tag_{key}": value for key, value in tags.to_dict().items()},
            **_stage_columns(),
            "outcome": UNKNOWN,
            "gate_pass": False,
            "deferred_module": False,
            "failed_keys": [],
            "unmapped_keys": [],
            "reviewer": "not_run",
            "record_review": "not_reviewed",
            "oracle_class": "not_measured",
            "model_attempts": 1 + int(result.get("retry_count") or 0),
            "input_tokens": result.get("input_tokens"),
            "output_tokens": result.get("output_tokens"),
            "cache_read_tokens": result.get("cache_read_tokens"),
            "wall_s": (
                round(result["duration_ms"] / 1000.0, 3)
                if isinstance(result.get("duration_ms"), int)
                else None
            ),
        }
        if result.get("timed_out") is True or result.get("failure_kind") in {
            "timeout",
            "error",
        }:
            row["stage_infra"] = "fail"
            row["outcome"] = "infra"
            for name in BLOCKING_STAGE_ORDER[1:]:
                row[f"stage_{name}"] = "not_reached"
        else:
            row["stage_infra"] = "pass"
        if metrics is not None and row["stage_infra"] == "pass":
            failed_stages: set[str] = set()
            messages = [("compile", m) for m in metrics.get("compile_issues") or []]
            messages += [("ci", m) for m in metrics.get("ci_issues") or []]
            for gate, message in messages:
                stage = stage_for_message(str(message))
                key = f"{gate}:{str(message)[:80]}"
                if stage == UNMAPPED:
                    row["unmapped_keys"].append(key)
                else:
                    failed_stages.add(stage)
                row["failed_keys"].append(key)
            if metrics.get("compile_pass") is not True:
                failed_stages.add("compile")
            if (metrics.get("ungrounded_numeric_count") or 0) > 0 or (
                metrics.get("missing_source_numeric_occurrence_count") or 0
            ) > 0:
                failed_stages.add("values")
            for record in metrics.get("source_statement_report") or []:
                if isinstance(record, Mapping):
                    failed_stages.add("stating_text")
            for record in metrics.get("importer_interface_report") or []:
                if isinstance(record, Mapping):
                    failed_stages.add("importer_interface")
            _apply_validation_stages(
                row,
                failed_stages,
                compile_ran=metrics.get("compile_pass") is True,
                validation_ran=True,
            )
            for name in report_only_stages():
                if row[f"stage_{name}"] == "not_measured":
                    row[f"stage_{name}"] = "no_findings"
            review = metrics.get("generalist_review_pass")
            row["reviewer"] = (
                "pass" if review is True else "fail" if review is False else "not_run"
            )
            row["stage_reviewer"] = (
                "pass"
                if review is True
                else "fail"
                if review is False
                else "not_measured"
            )
            oracle = metrics.get("policyengine_pass")
            if oracle is not None:
                row["stage_oracle"] = "pass" if oracle is True else "fail"
            row["gate_pass"] = result_gate_pass(dict(result))
            row["outcome"] = "gate_pass" if row["gate_pass"] else "refused"
        elif row["stage_infra"] == "pass":
            row["outcome"] = "no_artifact"
        row["first_failed_stage"] = _first_failed(row)
        rows.append(row)
    return rows


def read_queue_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    """All attempt records of the given ``results.jsonl`` files."""
    records: list[dict[str, Any]] = []
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("schema") == QUEUE_ATTEMPT_SCHEMA:
                    records.append(record)
    return records


def join_record_review(
    rows: Sequence[dict[str, Any]],
    verdicts: Iterable[Mapping[str, Any]],
) -> int:
    """Set ``record_review`` from ``[{unit, run, attempt?, verdict}]``.

    ``verdict`` is ``passed``, ``failed`` or ``unavailable``. A run can hold
    several attempts of one unit and the landing candidate is one of them:
    with ``attempt`` the verdict joins only that attempt's row; without it,
    only the highest attempt of that unit in that run. So one verdict joins
    at most one row. Returns the number of rows joined. A row with no verdict
    keeps ``not_reviewed``: the record review covers landing candidates only.
    """

    def as_attempt(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    rows_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        rows_by_key.setdefault((str(row.get("unit")), str(row.get("run"))), []).append(
            row
        )
    joined = 0
    for verdict in verdicts:
        candidates = rows_by_key.get((str(verdict["unit"]), str(verdict["run"])), [])
        attempt = as_attempt(verdict.get("attempt"))
        if attempt is not None:
            matches = [r for r in candidates if as_attempt(r.get("attempt")) == attempt]
        else:
            matches = sorted(
                candidates, key=lambda r: as_attempt(r.get("attempt")) or 0
            )[-1:]
        for row in matches[:1]:
            value = str(verdict["verdict"])
            row["record_review"] = value
            row["stage_record_review"] = {"passed": "pass", "failed": "fail"}.get(
                value, "not_measured"
            )
            joined += 1
    return joined


def join_oracle_classes(
    rows: Sequence[dict[str, Any]],
    classes: Mapping[str, str],
) -> int:
    """Set ``oracle_class`` from ``{unit: class}`` (an oracle-classification report)."""
    joined = 0
    for row in rows:
        oracle_class = classes.get(str(row.get("unit")))
        if oracle_class is None:
            continue
        row["oracle_class"] = oracle_class
        joined += 1
    return joined
