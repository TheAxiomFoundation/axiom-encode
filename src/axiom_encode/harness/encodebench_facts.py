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
    prevented_stages,
    prevented_stages_for_failure_key,
    report_only_stages,
    stage_for_check,
    stage_for_failure_key,
    stage_for_message,
    stages,
)
from axiom_encode.harness.encodebench_tags import UNKNOWN, UnitTags
from axiom_encode.harness.eval_board import (
    EvalBoardError,
    fold_eval_board,
    load_eval_suite_results,
    resolve_board_input_path,
    result_gate_pass,
    result_is_deferred_only,
    result_is_non_computational,
)
from axiom_encode.harness.non_computational import (
    DEFERRED_ONLY,
    DEFERRED_ONLY_STATUS,
    NON_COMPUTATIONAL,
    NON_COMPUTATIONAL_STATUS,
)
from axiom_encode.harness.repair_answer import RULES_SHARED_TEXT

FACT_SCHEMA = "axiom-encode/encodebench-fact/v1"
QUEUE_ATTEMPT_SCHEMA = "axiom-encode-bulk/attempt/v1"

#: Stages a validated artifact passes through, in order, before the advisory
#: verdicts. ``first_failed_stage`` is the first of these with ``fail``.
BLOCKING_STAGE_ORDER = (
    "infra",
    "generation",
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

#: Every outcome the queue runner emits, classified as the runner itself
#: treats it:
#: ``attempt`` it consumes the per-unit attempt budget or ends the unit
#: (``MODEL_OUTCOMES`` = refused, timeout, unknown, plus incomplete_output
#: added by the parallel runner; clean_candidate and deferred_module are
#: terminal results). An attempt counts in rates unless it ended in a module
#: with no rules (deferred_module, deferred_only, non_computational): those
#: are counted apart and are never a gate pass;
#: ``infra`` the runner repeats it (``NO_RESULT_OUTCOMES``) and it is left out
#: of encoder rates;
#: ``note`` a record with no encoder call (``NOTE_OUTCOMES`` and
#: ``CONTEXT_INCOMPLETE``), not a fact row.
#: An outcome not listed here is refused, never guessed.
QUEUE_OUTCOME_CLASSES: Mapping[str, str] = {
    "clean_candidate": "attempt",
    "deferred_module": "attempt",
    # A gate-clean empty module with structural proof that the unit states
    # nothing to compute: a terminal encoder result, but neither a gate pass
    # nor a refusal; rates leave it out (``non_computational`` column).
    "non_computational": "attempt",
    # The runner's name for a validated deferral-only encode (status
    # `standalone_deferred_only`), counted apart as `deferred_module` is.
    "deferred_only": "attempt",
    "refused": "attempt",
    "timeout": "attempt",
    "unknown": "attempt",
    "incomplete_output": "attempt",
    "infra_error": "infra",
    "rate_limited": "infra",
    "interrupted": "infra",
    "already_cited_on_main": "note",
    "review_retry_not_run": "note",
    # The pre-encode gate: the page or the parent sections are too long to show:
    # a final unit state, no encoder call.
    "context_incomplete": "note",
}


def queue_outcome_class(record: Mapping[str, Any]) -> str:
    outcome = record.get("outcome")
    if outcome not in QUEUE_OUTCOME_CLASSES:
        raise ValueError(
            f"Queue record {record.get('run_name')!r} / {record.get('citation')!r} "
            f"has outcome {outcome!r}, which the fact table does not classify"
        )
    return QUEUE_OUTCOME_CLASSES[str(outcome)]


TagLookup = Callable[[str, Mapping[str, Any]], UnitTags]


def _stage_columns() -> dict[str, str]:
    return {f"stage_{name}": "not_measured" for name in stages() if name != UNMAPPED}


def _first_failed(row: Mapping[str, Any]) -> str | None:
    for name in BLOCKING_STAGE_ORDER:
        if row.get(f"stage_{name}") == "fail":
            return name
    if row.get("unmapped_keys"):
        return UNMAPPED
    if row.get("non_computational") or (
        row.get("deferred_module") and row.get("stage_infra") != "fail"
    ):
        # Its own outcome: nothing failed.
        return None
    if not row.get("gate_pass") and row.get("stage_infra") != "fail":
        return UNLOCATED
    return None


def result_has_artifact(result: dict) -> bool:
    """Whether an eval-suite row carries a content-bound generated artifact.

    Taken from the recorded evidence (output path, its digest and the artifact
    metrics), not from the failure kind: an encode error can still carry an
    artifact that was validated.
    """
    return bool(
        result.get("output_file")
        and result.get("generated_output_sha256")
        and isinstance(result.get("metrics"), dict)
    )


def _apply_validation_stages(
    row: dict[str, Any],
    failed_stages: set[str],
    *,
    compile_ran: bool,
    validation_ran: bool,
    compile_result: str | None = None,
    ci_failed: bool = False,
) -> None:
    """Fill the validator stages from the set of stages with a finding.

    A recorded finding always marks its stage ``fail``, also after a compile
    failure (CI runs after compile whatever its result). A stage with no
    finding is ``pass`` when the compile ran and ``not_reached`` otherwise.
    """
    report_only = report_only_stages()
    if not validation_ran:
        # No record that validation ran: still keep every recorded failure
        # (and an explicit compile result); never infer a pass.
        _mark_recorded(row, failed_stages)
        if compile_result == "yes" and "compile" not in failed_stages:
            row["stage_compile"] = "pass"
        return
    row["stage_generation"] = "pass"
    row["stage_source_bound"] = "fail" if "source_bound" in failed_stages else "pass"
    row["stage_compile"] = "fail" if "compile" in failed_stages else "pass"
    for name in ("structure", "values", "proof", "tests", "oracle_contract"):
        if name in failed_stages:
            row[f"stage_{name}"] = "fail"
        else:
            row[f"stage_{name}"] = "pass" if compile_ran else "not_reached"
    if "compile" in failed_stages and row["stage_tests"] == "pass":
        # Companion cases execute only on a compiled payload: after a
        # compile failure the tests did not run.
        row["stage_tests"] = "not_reached"
    ci_stages = (
        "source_bound",
        "structure",
        "values",
        "proof",
        "tests",
        "oracle_contract",
    )
    if ci_failed and not any(name in failed_stages for name in ci_stages):
        # CI refused but no finding places the refusal: the CI stages are
        # not known to pass.
        for name in ci_stages:
            if row[f"stage_{name}"] == "pass":
                row[f"stage_{name}"] = "not_measured"
    for name in report_only:
        if name in failed_stages:
            row[f"stage_{name}"] = "findings"
    # Checks of workflow, manifest and guard gates never run in an encode;
    # a finding of one is still a refusal and is located, not dropped.
    if "out_of_encoder" in failed_stages:
        row["stage_out_of_encoder"] = "fail"


def _unmark_prevented(row: dict[str, Any], prevented: Iterable[str]) -> None:
    """A stage a CI short circuit prevented is never a pass or clean report.

    A failure (or finding) recorded independently of CI is kept.
    """
    for name in prevented:
        if row.get(f"stage_{name}") in {"pass", "no_findings"}:
            row[f"stage_{name}"] = "not_measured"


def _mark_recorded(row: dict[str, Any], failed_stages: set[str]) -> None:
    """Mark every stage with a recorded finding, whatever else is known."""
    report_only = report_only_stages()
    for name in failed_stages:
        if name in report_only:
            row[f"stage_{name}"] = "findings"
        elif f"stage_{name}" in row:
            row[f"stage_{name}"] = "fail"


def pipeline_repair_columns(record: Mapping[str, Any]) -> dict[str, Any]:
    """The pipeline repair columns of one attempt.

    ``pipeline_repair_count`` is the number of deterministic pipeline steps
    (staging and eval repairs) that changed the model's module or test bytes
    in the attempt, and ``pipeline_repairs`` their sorted distinct names. A
    gate pass with a count above 0 needed a pipeline repair. An input that
    did not record repairs gives ``None`` and ``[]``: not measured, not zero.
    The entry ``rules_shared_text`` is a note that changed no byte: it is in neither.
    An eval result carries the list (``pipeline_repairs``); a queue record may
    carry the list or only ``pipeline_repair_count``.
    """
    repairs = record.get("pipeline_repairs")
    count = record.get("pipeline_repair_count")
    if repairs is not None:
        if not isinstance(repairs, list) or not all(
            isinstance(item, Mapping) and isinstance(item.get("repair"), str)
            for item in repairs
        ):
            raise ValueError(
                f"Attempt {record.get('citation')!r} has malformed pipeline_repairs"
            )
        repairs = [item for item in repairs if item["repair"] != RULES_SHARED_TEXT]
        if (
            count is not None
            and count != len(repairs)
            and not any(
                item.get("repair") == "earlier_repairs_unknown" for item in repairs
            )
        ):
            raise ValueError(
                f"Attempt {record.get('citation')!r} has a pipeline_repair_count "
                "that does not match its pipeline_repairs"
            )
        names = sorted({str(item["repair"]) for item in repairs})
        return {
            # A kept module whose earlier repairs are unknown: not measured.
            "pipeline_repair_count": (
                None if "earlier_repairs_unknown" in names else len(repairs)
            ),
            "pipeline_repairs": names,
        }
    if count is None:
        return {"pipeline_repair_count": None, "pipeline_repairs": []}
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError(
            f"Attempt {record.get('citation')!r} has a malformed pipeline_repair_count"
        )
    return {"pipeline_repair_count": count, "pipeline_repairs": []}


def queue_fact(record: Mapping[str, Any], tags: UnitTags) -> dict[str, Any]:
    """One fact row from one queue attempt record."""
    if record.get("schema") != QUEUE_ATTEMPT_SCHEMA:
        raise ValueError(f"Not a queue attempt record: {record.get('schema')!r}")
    outcome_class = queue_outcome_class(record)
    if outcome_class == "note":
        raise ValueError(
            f"Queue note {record.get('outcome')!r} is not an attempt; "
            "read_queue_records leaves notes out"
        )
    outcome = str(record["outcome"])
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
        # A module with no rules is never a gate pass (``deferred_module`` and
        # ``deferred_only`` count apart in the ``deferred_module`` column,
        # ``non_computational`` in its own), as for eval-suite rows
        # (``eval_board.result_gate_pass``).
        "gate_pass": outcome == "clean_candidate",
        "deferred_module": outcome in {"deferred_module", DEFERRED_ONLY},
        "non_computational": outcome == NON_COMPUTATIONAL,
        "failed_keys": [],
        "unmapped_keys": [],
        "reviewer": UNKNOWN,
        "record_review": "not_reviewed",
        "oracle_class": "not_measured",
        # One queue row is one encoder invocation. ``model_attempt_index``
        # is the producer's cumulative ordinal of the model attempt for the
        # unit; it is kept as an ordinal and never summed.
        "encode_invocations": 1,
        "model_attempt_index": record.get("model_attempt_index"),
        "input_tokens": record.get("input_tokens"),
        "output_tokens": record.get("output_tokens"),
        "cache_read_tokens": record.get("cache_read_tokens"),
        "wall_s": record.get("wall_s"),
        **pipeline_repair_columns(record),
    }
    counts = record.get("validation_failure_counts")
    if counts is None:
        counts = {}
    if not isinstance(counts, dict):
        raise ValueError(
            f"Queue record {record.get('citation')!r} has malformed "
            "validation_failure_counts"
        )
    keys = sorted(counts)
    failed_stages: set[str] = set()
    # ``ci:schema`` is the class of both a rules-file schema finding and a
    # malformed companion test file (whose cases then did not run). With a
    # recorded compile pass it is not a compile failure, and the tests are
    # not known to have run.
    unplaced_schema = record.get("compile") == "yes" and "ci:schema" in counts
    for key in keys:
        if unplaced_schema and key == "ci:schema":
            continue
        stage = stage_for_failure_key(key)
        if stage == UNMAPPED:
            row["unmapped_keys"].append(key)
        else:
            failed_stages.add(stage)
    row["failed_keys"] = keys
    row["outcome_class"] = outcome_class
    if outcome_class == "infra" or record.get("infra_kind"):
        row["stage_infra"] = "fail"
        row["gate_pass"] = False
        for name in BLOCKING_STAGE_ORDER[1:]:
            row[f"stage_{name}"] = "not_reached"
    else:
        row["stage_infra"] = "pass"
        if outcome == "timeout":
            # The runner counts a timeout against the attempt budget: an
            # encoder failure with no validated artifact.
            row["stage_generation"] = "fail"
            for name in BLOCKING_STAGE_ORDER[2:]:
                row[f"stage_{name}"] = "not_reached"
            _mark_recorded(row, failed_stages)
        elif status == "source_unbound":
            row["stage_source_bound"] = "fail"
            _mark_recorded(row, failed_stages)
        else:
            validation_ran = status in {
                "standalone_validated",
                "standalone_failed",
                NON_COMPUTATIONAL_STATUS,
                DEFERRED_ONLY_STATUS,
            }
            # An explicit compile result wins over inference from findings.
            recorded_compile = record.get("compile")
            if recorded_compile == "no":
                failed_stages.add("compile")
            compile_ran = recorded_compile == "yes" or (
                recorded_compile is None
                and validation_ran
                and "compile" not in failed_stages
            )
            if outcome == "incomplete_output":
                # The runner emits it only when validation passed and the
                # companion test file is the one missing proof.
                failed_stages.add("tests")
            _apply_validation_stages(
                row,
                failed_stages,
                compile_ran=compile_ran,
                validation_ran=validation_ran,
                compile_result=recorded_compile,
                ci_failed=record.get("ci") == "no",
            )
            if unplaced_schema and row["stage_tests"] == "pass":
                row["stage_tests"] = "not_measured"
            prevented: set[str] = set()
            for key in keys:
                prevented |= prevented_stages_for_failure_key(key)
            _unmark_prevented(row, prevented)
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
    # Callers pass payloads admitted by ``load_admitted_eval_suites``; an
    # absent identity is refused here too, never read as empty.
    evidence = payload.get("evidence")
    if not isinstance(evidence, Mapping):
        raise ValueError(f"Eval-suite payload {run!r} carries no evidence")
    identity = evidence.get("execution_identity")
    encoder = identity.get("axiom_encode") if isinstance(identity, Mapping) else None
    corpus = evidence.get("corpus")
    if not isinstance(encoder, Mapping) or not isinstance(corpus, Mapping):
        raise ValueError(
            f"Eval-suite payload {run!r} lacks its encoder or corpus identity"
        )
    skip_reviewers = identity.get("skip_reviewers", False)
    if not isinstance(skip_reviewers, bool):
        raise ValueError(f"Eval-suite payload {run!r} has a malformed skip_reviewers")
    rows: list[dict[str, Any]] = []
    for result in payload.get("results") or []:
        if not isinstance(result, Mapping):
            raise ValueError(f"Eval-suite payload {run!r} has a malformed row")
        rows.append(
            eval_result_fact(
                result,
                tag_lookup,
                run=run,
                input_name="eval-suite",
                encoder_version=encoder.get("version"),
                encoder_commit=encoder.get("commit") or encoder.get("tree_sha256"),
                corpus_ref=corpus.get("corpus_release"),
                skip_reviewers=skip_reviewers,
            )
        )
    return rows


def eval_result_fact(
    result: Mapping[str, Any],
    tag_lookup: TagLookup,
    *,
    run: str,
    input_name: str,
    encoder_version: Any,
    encoder_commit: Any,
    corpus_ref: Any,
    skip_reviewers: bool,
    check_ids: Mapping[str, Sequence[str | None]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """One fact row from one eval-result-shaped row (shared by both inputs).

    ``check_ids`` gives, per issue list (``compile_issues``, ``ci_issues``),
    the declared check id of each finding when the producer recorded it; a
    known check id places the finding before its message does.
    """
    citation = str(result.get("citation") or "")
    tags = tag_lookup(citation, result)
    metrics = (
        result.get("metrics") if isinstance(result.get("metrics"), Mapping) else None
    )
    row: dict[str, Any] = {
        "schema": FACT_SCHEMA,
        "input": input_name,
        "run": run,
        "unit": citation,
        "attempt": 1 + int(result.get("retry_count") or 0),
        "encoder_version": encoder_version,
        "encoder_commit": encoder_commit,
        "runner": result.get("runner"),
        "backend": result.get("backend"),
        "model": result.get("model"),
        "corpus_ref": corpus_ref,
        **{f"tag_{key}": value for key, value in tags.to_dict().items()},
        **_stage_columns(),
        "outcome": UNKNOWN,
        "gate_pass": False,
        "deferred_module": False,
        "non_computational": False,
        "failed_keys": [],
        "unmapped_keys": [],
        "reviewer": "not_run",
        "record_review": "not_reviewed",
        "oracle_class": "not_measured",
        # The case's own encode attempts (1 + its retries): a count.
        "encode_invocations": 1 + int(result.get("retry_count") or 0),
        "model_attempt_index": None,
        "input_tokens": result.get("input_tokens"),
        "output_tokens": result.get("output_tokens"),
        "cache_read_tokens": result.get("cache_read_tokens"),
        "wall_s": (
            round(result["duration_ms"] / 1000.0, 3)
            if isinstance(result.get("duration_ms"), int)
            else None
        ),
        **pipeline_repair_columns(result),
    }
    # The eval output does not separate infrastructure failures from an
    # encoder that produced no artifact, so a timeout or an encode error
    # is an encoder failure at the generation stage, never infra.
    row["stage_infra"] = "pass"
    # Artifact presence comes from the recorded evidence, not from the
    # failure kind: an encode error can still carry a validated artifact.
    no_artifact = not result_has_artifact(dict(result))
    if no_artifact:
        row["stage_generation"] = "fail"
        row["outcome"] = (
            "timeout"
            if result.get("timed_out") is True
            or result.get("failure_kind") == "timeout"
            else "no_artifact"
        )
        for name in BLOCKING_STAGE_ORDER[2:]:
            row[f"stage_{name}"] = "not_reached"
    if not no_artifact:
        assert metrics is not None
        failed_stages: set[str] = set()
        messages: list[tuple[str, Any, str | None]] = []
        for gate, field_name in (("compile", "compile_issues"), ("ci", "ci_issues")):
            issues = list(metrics.get(field_name) or [])
            checks = list((check_ids or {}).get(field_name) or [None] * len(issues))
            if len(checks) != len(issues):
                raise ValueError(
                    f"Row {citation!r} has {len(checks)} check ids for "
                    f"{len(issues)} {field_name}"
                )
            messages += [(gate, m, c) for m, c in zip(issues, checks)]
        for gate, message, check in messages:
            stage = stage_for_message(str(message))
            if check is not None and stage_for_check(check) != UNMAPPED:
                # A pattern for a step that did not run still wins.
                if not prevented_stages(str(message)) and not _is_listed_pattern(
                    str(message)
                ):
                    stage = stage_for_check(check)
            key = f"{gate}:{str(message)[:80]}"
            if stage == UNMAPPED:
                row["unmapped_keys"].append(key)
            else:
                failed_stages.add(stage)
            row["failed_keys"].append(key)
        if metrics.get("compile_pass") is not True:
            failed_stages.add("compile")
        for count_field in (
            "ungrounded_numeric_count",
            "missing_source_numeric_occurrence_count",
        ):
            value = metrics.get(count_field)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    f"Eval-suite row {citation!r} has no integer {count_field}"
                )
            if value > 0:
                failed_stages.add("values")
        for report_field, stage_name in (
            ("source_statement_report", "stating_text"),
            ("importer_interface_report", "importer_interface"),
        ):
            for record in metrics.get(report_field) or []:
                if not isinstance(record, Mapping):
                    raise ValueError(
                        f"Eval-suite row {citation!r} has a malformed {report_field}"
                    )
                failed_stages.add(stage_name)
        _apply_validation_stages(
            row,
            failed_stages,
            compile_ran=metrics.get("compile_pass") is True,
            validation_ran=True,
            ci_failed=metrics.get("ci_pass") is not True,
        )
        if (
            metrics.get("ci_pass") is not True
            and result.get("require_complete_source_unit") is not True
            and result.get("companion_tests_present") is not True
            and row["stage_tests"] == "pass"
        ):
            # Outside the complete-source-unit lane a missing companion
            # test file next to other CI findings is silent (no
            # ``No tests found.``, no ``tests/no-suite``): the cases are
            # not known to have run. A local record that states the
            # companion was present removes that doubt.
            row["stage_tests"] = "not_measured"
        for name in report_only_stages():
            if row[f"stage_{name}"] == "not_measured":
                row[f"stage_{name}"] = "no_findings"
        # A CI short circuit anywhere in the list (findings computed
        # outside CI are appended after it) leaves every stage it
        # prevented unmeasured; recorded failures are kept.
        prevented: set[str] = set()
        for message in metrics.get("ci_issues") or []:
            prevented |= prevented_stages(str(message))
        _unmark_prevented(row, prevented)
        row["reviewer"] = _eval_reviewer_state(metrics, skip_reviewers=skip_reviewers)
        row["stage_reviewer"] = {"pass": "pass", "fail": "fail"}.get(
            row["reviewer"], "not_measured"
        )
        oracle = metrics.get("policyengine_pass")
        if oracle is True:
            row["stage_oracle"] = "pass"
        elif oracle is False:
            # A failure with no score is no comparison (zero comparable
            # evidence, or the oracle could not run): not a verdict.
            row["stage_oracle"] = (
                "fail"
                if metrics.get("policyengine_score") is not None
                else "not_measured"
            )
        row["gate_pass"] = result_gate_pass(dict(result))
        if result_is_non_computational(dict(result)):
            row["outcome"] = NON_COMPUTATIONAL
            row["non_computational"] = True
        elif result_is_deferred_only(dict(result)):
            row["outcome"] = DEFERRED_ONLY
            row["deferred_module"] = True
        elif row["gate_pass"]:
            row["outcome"] = "gate_pass"
        elif result.get("timed_out") is True or result.get("failure_kind") in {
            "timeout",
            "error",
        }:
            # Still a headline failure; its validation results are kept.
            row["outcome"] = "encode_error_with_artifact"
        else:
            row["outcome"] = "refused"
    row["first_failed_stage"] = _first_failed(row)
    if extra:
        row.update(extra)
    return row


def _is_listed_pattern(message: str) -> bool:
    """Whether a listed message pattern (a step that did not run) places it."""
    from axiom_encode.harness.encodebench_stages import _message_patterns

    return any(pattern.search(message) for pattern, _s, _p in _message_patterns())


def _eval_reviewer_state(metrics: Mapping[str, Any], *, skip_reviewers: bool) -> str:
    """The generalist-review state of one eval-suite artifact.

    A skipped reviewer is recorded by the producer as a placeholder pass with
    no score (``skip_reviewers`` in the execution identity). The recorded
    skip flag wins over the placeholder, and a pass without a score is read
    as the placeholder too, the same way the CLI reads it. A failure without
    a score is a reviewer that did not produce a review (``error``), not a
    verdict. Only ``pass`` and ``fail`` enter the reviewer-rate denominator.
    """
    if skip_reviewers:
        return "skipped"
    review = metrics.get("generalist_review_pass")
    score = metrics.get("generalist_review_score")
    if review is True:
        return "pass" if score is not None else "not_run"
    if review is False:
        return "fail" if score is not None else "error"
    return "not_run"


def load_admitted_eval_suites(
    paths: Iterable[Path], *, allow_partial: bool = False
) -> list[tuple[str, dict[str, Any]]]:
    """Eval-suite payloads that pass the full eval-board admission.

    Each input is folded alone by ``fold_eval_board`` first (schemas,
    evidence and row digests, runner and case bindings, coverage claim,
    duplicate results), so the fact table never counts a row the board would
    refuse. A repeated input file or a repeated eval-suite run is refused.
    """
    admitted: list[tuple[str, dict[str, Any]]] = []
    seen_sources: set[str] = set()
    seen_runs: set[str] = set()
    for raw in paths:
        resolved = resolve_board_input_path(Path(raw))
        fold_eval_board([resolved], allow_partial=allow_partial)
        payload = load_eval_suite_results(resolved)
        run_key = json.dumps(payload["evidence"].get("run"), sort_keys=True)
        if str(resolved) in seen_sources or run_key in seen_runs:
            raise EvalBoardError(
                f"{resolved} repeats an input or an eval-suite run already given"
            )
        seen_sources.add(str(resolved))
        seen_runs.add(run_key)
        admitted.append((str(resolved), payload))
    return admitted


def read_queue_records(
    paths: Iterable[Path], *, notes: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """All attempt records of the given ``results.jsonl`` files.

    A record repeated across inputs (same run, unit and attempt) is refused:
    it would count one attempt twice. Bookkeeping notes (no encoder call) are
    left out and appended to ``notes`` when given. An unclassified outcome is
    refused.
    """
    records: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any]] = set()
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("schema") == QUEUE_ATTEMPT_SCHEMA:
                    if queue_outcome_class(record) == "note":
                        if notes is not None:
                            notes.append(record)
                        continue
                    key = (
                        record.get("run_name"),
                        record.get("citation"),
                        record.get("attempt"),
                    )
                    if key in seen:
                        raise ValueError(
                            f"Queue attempt {key} appears twice in the inputs"
                        )
                    seen.add(key)
                    records.append(record)
    return records


def join_record_review(
    rows: Sequence[dict[str, Any]],
    verdicts: Iterable[Mapping[str, Any]],
    *,
    unjoined: list[Mapping[str, Any]] | None = None,
) -> int:
    """Set ``record_review`` from ``[{unit, run, attempt?, runner?, verdict}]``.

    ``verdict`` is ``passed``, ``failed`` or ``unavailable``. A run can hold
    several attempts of one unit, and an eval-suite run several runners; the
    landing candidate is one row. The runner is established first: the
    verdict names it, or the run has rows of exactly one runner for that
    unit; otherwise the verdict is refused. Only then is the attempt chosen
    within that runner (the named attempt, or the highest). The match must
    be exactly one row; it is never assigned by row order.
    Returns the number of rows joined. A row with no verdict keeps
    ``not_reviewed``: the record review covers landing candidates only.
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
    reviewed: set[int] = set()
    for verdict in verdicts:
        candidates = rows_by_key.get((str(verdict["unit"]), str(verdict["run"])), [])
        # Establish the runner first, then the attempt within that runner:
        # a filter must never hide an ambiguity before it is checked.
        runners = {r.get("runner") for r in candidates}
        runner = verdict.get("runner")
        if runner is None:
            if len(runners) > 1:
                raise ValueError(
                    f"Record-review verdict for {verdict['unit']!r} in run "
                    f"{verdict['run']!r} names no runner, and the run has rows "
                    f"of runners {sorted(str(r) for r in runners)}"
                )
        else:
            candidates = [r for r in candidates if r.get("runner") == runner]
        attempt = as_attempt(verdict.get("attempt"))
        if attempt is None and candidates:
            attempt = max(as_attempt(r.get("attempt")) or 0 for r in candidates)
        matches = [
            r for r in candidates if (as_attempt(r.get("attempt")) or 0) == attempt
        ]
        if not matches:
            # Visible to the caller, never silently dropped.
            if unjoined is not None:
                unjoined.append(verdict)
            continue
        if len(matches) > 1:
            raise ValueError(
                f"Record-review verdict for {verdict['unit']!r} in run "
                f"{verdict['run']!r} matches {len(matches)} rows of one runner "
                "and attempt; the input has duplicate rows"
            )
        row = matches[0]
        if id(row) in reviewed:
            raise ValueError(
                f"Two record-review verdicts join the same row: "
                f"{verdict['unit']!r} in run {verdict['run']!r}"
            )
        reviewed.add(id(row))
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
