"""EncodeBench local A/B input: unsigned per-attempt records of local encodes.

``eval-suite`` signs its evidence with a broker that holds the
``eval_ed25519`` capability, which exists only in the hosted signing
workflow; it cannot run on an owner's machine. A local encoder A/B runs the
``encode`` command per unit instead (the installed trusted runtime, or a
verification-only wrapper around a source checkout) and writes one *local
A/B attempt record* per unit attempt. This module defines that record
(``axiom-encode/encodebench-local-attempt/v1``; JSON schema in
``data/encodebench_local_attempt.schema.json``), validates it, and folds two
arms of such records with the same paired statistics, guards and output as
the ``eval-suite`` path (``encodebench_encoder_track.score_encoder_track``).

Everything the ``eval-suite`` path reads from signed evidence is an explicit
field here, and nothing is signed: every fold of these records carries
``evidence: "local-unsigned"``.

Fold rules (the same as the ``eval-suite`` path):

* every record passes ``validate_local_attempt``; one input file is one run
  of one arm (one ``run_id``, one ``arm`` label); a file or run given twice
  is refused, and the arms have the same number of runs (reps);
* the same suite name and manifest digest in every input;
* the same unit set with the same unit identity (case index and name,
  source digest, generation-context digest) in every input; a canonical
  unit is listed once and a case index names one unit;
* one runner per comparison (``runner=`` when the inputs hold several),
  with the same runners in every input;
* the same ``context`` (corpus release, rules engine, policy repo, mode,
  oracle, options, budgets) in every record: only the encoder may differ;
* one encoder commit per arm, a clean worktree, and different commits in
  the two arms;
* one recorded CLI binary per runner across every attempt record; an
  unrecorded binary of a local CLI backend is refused unless
  ``allow_unrecorded_runner_binary`` (then listed as unverified);
* attempts of a unit in a run are numbered 1..n without gaps or repeats,
  within the attempt budget; the last attempt is the unit's cell;
* a timeout or an encode error is a failure; an infrastructure failure is
  excluded and listed with the units that have only notes (not run).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from axiom_encode.harness.encodebench_encoder_track import (
    LOCAL_BINARY_BACKENDS,
    LOCAL_UNSIGNED_EVIDENCE,
    Cell,
    EncoderTrackError,
    EncoderTrackResult,
    score_encoder_track,
)
from axiom_encode.harness.encodebench_facts import (
    BLOCKING_STAGE_ORDER,
    FACT_SCHEMA,
    TagLookup,
    _first_failed,
    _stage_columns,
    eval_result_fact,
)
from axiom_encode.harness.encodebench_tags import UNKNOWN
from axiom_encode.harness.eval_board import result_gate_pass
from axiom_encode.harness.non_computational import (
    DEFERRED_ONLY,
    NON_COMPUTATIONAL,
    NON_COMPUTATIONAL_ERROR,
    NON_COMPUTATIONAL_KINDS,
)

LOCAL_ATTEMPT_SCHEMA = "axiom-encode/encodebench-local-attempt/v1"
LOCAL_ATTEMPT_SCHEMA_RESOURCE = "data/encodebench_local_attempt.schema.json"

#: ``deferred_only``: a validated module with no rule that only defers outputs
#: (exit 0); measured, but never a rule pass.
EXIT_STATUSES = (
    "ok",
    "refused",
    "error",
    "timeout",
    "infra",
    NON_COMPUTATIONAL,
    DEFERRED_ONLY,
)
#: ``exit.error`` of a ``non_computational`` exit: the typed reason.
NON_COMPUTATIONAL_EXIT_ERROR = re.compile(
    r"non_computational:(?:" + "|".join(NON_COMPUTATIONAL_KINDS) + r")"
)
REVIEWER_STATUSES = ("pass", "fail", "error", "not_run", "skipped")
ORACLE_STATUSES = ("pass", "fail", "not_measured")

#: Unicode categories refused in identifiers: controls, format characters
#: (zero-width and directional marks), separators other than an ASCII
#: space, private use and unassigned code points.
_INVISIBLE_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cn", "Zs", "Zl", "Zp"})

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


class LocalAttemptError(ValueError):
    """A local A/B attempt record is malformed."""


# -- validation ----------------------------------------------------------------

_TOP_ATTEMPT = {
    "schema",
    "evidence",
    "kind",
    "suite",
    "arm",
    "run_id",
    "unit",
    "attempt",
    "note",
    "encoder",
    "runner",
    "context",
    "exit",
    "artifact",
    "validation",
    "timing",
    "tokens",
}
_TOP_NOTE = {
    "schema",
    "evidence",
    "kind",
    "suite",
    "arm",
    "run_id",
    "unit",
    "attempt",
    "note",
    "encoder",
    "runner",
    "context",
}
_SUITE = {"name", "manifest_sha256"}
_UNIT = {
    "citation",
    "case_index",
    "case_name",
    "source_sha256",
    "generation_context_sha256",
}
_ENCODER = {"commit", "version", "worktree_clean"}
_RUNNER = {"name", "backend", "model", "cli_version", "cli_sha256"}
_CONTEXT = {
    "corpus_release",
    "corpus_sha256",
    "rules_engine_commit",
    "policy_repo_commit",
    "mode",
    "oracle",
    "require_complete_source_unit",
    "skip_reviewers",
    "reasoning_effort",
    "attempt_budget",
    "case_timeout_seconds",
}
_EXIT = {"status", "code", "error", "infra_kind"}
_ARTIFACT = {"rulespec_sha256", "tests_sha256"}
_VALIDATION = {
    "compile_pass",
    "compile_issues",
    "ci_pass",
    "ci_issues",
    "ungrounded_numeric_count",
    "source_numeric_occurrence_count",
    "missing_source_numeric_occurrence_count",
    "source_statement_report",
    "importer_interface_report",
    "companion_tests",
    "reviewer",
    "oracle",
}
_FINDING = {"message", "check"}
_COMPANION = {"present", "case_count"}
_REVIEWER = {"status", "score"}
_ORACLE = {"status", "score"}
_TIMING = {"started_at", "wall_seconds"}
_TOKENS = {"input", "output", "cache_read"}

#: Every closed object of the record and its exact key set (schema test).
RECORD_OBJECT_KEYS: dict[str, set[str]] = {
    "attempt": _TOP_ATTEMPT,
    "note": _TOP_NOTE,
    "suite": _SUITE,
    "unit": _UNIT,
    "encoder": _ENCODER,
    "runner": _RUNNER,
    "context": _CONTEXT,
    "exit": _EXIT,
    "artifact": _ARTIFACT,
    "validation": _VALIDATION,
    "finding": _FINDING,
    "companion_tests": _COMPANION,
    "reviewer": _REVIEWER,
    "oracle": _ORACLE,
    "timing": _TIMING,
    "tokens": _TOKENS,
}


def _fail(where: str, message: str) -> LocalAttemptError:
    return LocalAttemptError(f"Local attempt record {where}: {message}")


def _obj(value: Any, keys: set[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(where, "must be an object")
    missing = keys - set(value)
    extra = set(value) - keys
    if missing:
        raise _fail(where, f"lacks {sorted(missing)}")
    if extra:
        raise _fail(where, f"has unknown fields {sorted(extra)}")
    return value


def _str(
    value: Any, where: str, *, nullable: bool = False, free_text: bool = False
) -> None:
    """A non-empty string; identifiers carry no surrounding whitespace."""
    if value is None and nullable:
        return
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, "must be a non-empty string")
    if not free_text and any(
        unicodedata.category(ch) in _INVISIBLE_CATEGORIES for ch in value if ch != " "
    ):
        raise _fail(where, "must not contain control, format or invisible characters")
    if not free_text and unicodedata.normalize("NFC", value) != value:
        raise _fail(where, "must be in Unicode NFC form")
    if not free_text and value != value.strip():
        raise _fail(where, "must not start or end with whitespace")


def _hex(value: Any, pattern: re.Pattern[str], where: str, *, nullable=False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str) or not pattern.match(value):
        raise _fail(where, f"must be a lowercase hex digest ({pattern.pattern})")


def _int(value: Any, where: str, *, minimum: int = 0, nullable=False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise _fail(where, f"must be an integer >= {minimum}")


def _number(
    value: Any,
    where: str,
    *,
    positive=False,
    nullable=False,
    maximum: float | None = None,
) -> None:
    if value is None and nullable:
        return
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or value != value  # NaN
        or value in (float("inf"), float("-inf"))
        or value < 0
        or (positive and value <= 0)
        or (maximum is not None and value > maximum)
    ):
        bound = f" and <= {maximum}" if maximum is not None else ""
        raise _fail(where, f"must be a finite non-negative number{bound}")


def _bool(value: Any, where: str) -> None:
    if not isinstance(value, bool):
        raise _fail(where, "must be true or false")


def _findings(value: Any, where: str) -> None:
    if not isinstance(value, list):
        raise _fail(where, "must be a list")
    for index, finding in enumerate(value):
        item = _obj(finding, _FINDING, f"{where}[{index}]")
        _str(item["message"], f"{where}[{index}].message", free_text=True)
        _str(item["check"], f"{where}[{index}].check", nullable=True)


def validate_local_attempt(record: Any) -> None:
    """Refuse a record that is not a well-formed local A/B attempt record.

    Every field is required (``null`` where the schema allows it); unknown
    fields are refused. Cross-field rules make the record self-consistent,
    so that no absent or contradictory field can be read as a pass.
    """
    if not isinstance(record, Mapping):
        raise _fail("", "must be an object")
    kind = record.get("kind")
    if kind not in {"attempt", "note"}:
        raise _fail("kind", "must be 'attempt' or 'note'")
    _obj(record, _TOP_ATTEMPT if kind == "attempt" else _TOP_NOTE, "")
    if record["schema"] != LOCAL_ATTEMPT_SCHEMA:
        raise _fail("schema", f"must be {LOCAL_ATTEMPT_SCHEMA!r}")
    if record["evidence"] != LOCAL_UNSIGNED_EVIDENCE:
        raise _fail("evidence", f"must be {LOCAL_UNSIGNED_EVIDENCE!r}")
    suite = _obj(record["suite"], _SUITE, "suite")
    _str(suite["name"], "suite.name")
    _hex(suite["manifest_sha256"], _HEX64, "suite.manifest_sha256")
    _str(record["arm"], "arm")
    _str(record["run_id"], "run_id")
    unit = _obj(record["unit"], _UNIT, "unit")
    _str(unit["citation"], "unit.citation")
    if "  " in unit["citation"] or any(
        ch.isspace() and ch != " " for ch in unit["citation"]
    ):
        # A canonical citation may hold single ASCII spaces (for example
        # "7 AAC 45.400"); it must equal the manifest's citation byte for byte.
        raise _fail(
            "unit.citation",
            "a canonical citation path holds only single ASCII spaces",
        )
    _int(unit["case_index"], "unit.case_index", minimum=1)
    _str(unit["case_name"], "unit.case_name")
    _hex(unit["source_sha256"], _HEX64, "unit.source_sha256")
    _hex(unit["generation_context_sha256"], _HEX64, "unit.generation_context_sha256")
    encoder = _obj(record["encoder"], _ENCODER, "encoder")
    _hex(encoder["commit"], _HEX40, "encoder.commit")
    _str(encoder["version"], "encoder.version")
    _bool(encoder["worktree_clean"], "encoder.worktree_clean")
    runner = _obj(record["runner"], _RUNNER, "runner")
    for key in ("name", "backend", "model"):
        _str(runner[key], f"runner.{key}")
    _str(runner["cli_version"], "runner.cli_version", nullable=True)
    _hex(runner["cli_sha256"], _HEX64, "runner.cli_sha256", nullable=True)
    if (runner["cli_version"] is None) != (runner["cli_sha256"] is None):
        raise _fail("runner", "cli_version and cli_sha256 are recorded together")
    context = _obj(record["context"], _CONTEXT, "context")
    _str(context["corpus_release"], "context.corpus_release")
    _hex(context["corpus_sha256"], _HEX64, "context.corpus_sha256")
    _hex(context["rules_engine_commit"], _HEX40, "context.rules_engine_commit")
    _hex(context["policy_repo_commit"], _HEX40, "context.policy_repo_commit")
    _str(context["mode"], "context.mode")
    if context["oracle"] not in {"none", "policyengine"}:
        raise _fail("context.oracle", "must be 'none' or 'policyengine'")
    _bool(
        context["require_complete_source_unit"], "context.require_complete_source_unit"
    )
    _bool(context["skip_reviewers"], "context.skip_reviewers")
    _str(context["reasoning_effort"], "context.reasoning_effort", nullable=True)
    _int(context["attempt_budget"], "context.attempt_budget", minimum=1)
    _number(
        context["case_timeout_seconds"], "context.case_timeout_seconds", positive=True
    )
    if kind == "note":
        if record["attempt"] is not None:
            raise _fail("attempt", "must be null on a note (no encoder call)")
        _str(record["note"], "note", free_text=True)
        return
    if record["note"] is not None:
        raise _fail("note", "must be null on an attempt")
    _int(record["attempt"], "attempt", minimum=1)
    if record["attempt"] > context["attempt_budget"]:
        raise _fail("attempt", "exceeds context.attempt_budget")
    exit_ = _obj(record["exit"], _EXIT, "exit")
    status = exit_["status"]
    if status not in EXIT_STATUSES:
        raise _fail("exit.status", f"must be one of {EXIT_STATUSES}")
    _int(exit_["code"], "exit.code", minimum=-(2**31), nullable=True)
    if exit_["code"] is not None and exit_["code"] > 2**31 - 1:
        raise _fail("exit.code", "must fit a 32-bit exit status")
    code = exit_["code"]
    if status in {"ok", DEFERRED_ONLY} and code != 0:
        raise _fail("exit.code", f"must be 0 on an {status!r} exit")
    if status == NON_COMPUTATIONAL and (code is None or code == 0):
        raise _fail(
            "exit.code",
            "must be non-zero on a 'non_computational' exit (the encode is not "
            "a success)",
        )
    if status == "refused" and (code is None or code == 0):
        raise _fail(
            "exit.code",
            "must be non-zero on a 'refused' exit (1 under the local wrapper, "
            "2 under the signing supervisor)",
        )
    if status in {"error", "timeout", "infra"} and code == 0:
        raise _fail("exit.code", f"must be non-zero or null on a {status!r} exit")
    _str(exit_["error"], "exit.error", nullable=True, free_text=True)
    _str(exit_["infra_kind"], "exit.infra_kind", nullable=True)
    if (status == "infra") != (exit_["infra_kind"] is not None):
        raise _fail("exit.infra_kind", "is set exactly when exit.status is 'infra'")
    if status in {"error", "timeout", "infra"} and exit_["error"] is None:
        raise _fail("exit.error", f"must describe a {status!r} exit")
    if status in {"ok", "refused", DEFERRED_ONLY} and exit_["error"] is not None:
        raise _fail("exit.error", f"must be null on a {status!r} exit")
    if status == NON_COMPUTATIONAL and (
        not isinstance(exit_["error"], str)
        or NON_COMPUTATIONAL_EXIT_ERROR.fullmatch(exit_["error"]) is None
    ):
        raise _fail(
            "exit.error",
            "must name the typed reason on a 'non_computational' exit "
            "(non_computational:<kind>)",
        )
    artifact = _obj(record["artifact"], _ARTIFACT, "artifact")
    _hex(artifact["rulespec_sha256"], _HEX64, "artifact.rulespec_sha256", nullable=True)
    _hex(artifact["tests_sha256"], _HEX64, "artifact.tests_sha256", nullable=True)
    has_artifact = artifact["rulespec_sha256"] is not None
    if artifact["tests_sha256"] is not None and not has_artifact:
        raise _fail(
            "artifact.tests_sha256",
            "a companion test digest needs the RuleSpec artifact digest",
        )
    validation = record["validation"]
    if status == "infra" and validation is not None:
        raise _fail("validation", "must be null after an infrastructure failure")
    if has_artifact != (validation is not None):
        raise _fail(
            "validation",
            "is present exactly when an artifact digest is recorded "
            "(an artifact is never left unvalidated, a result never unbound)",
        )
    if status in {"ok", "refused", NON_COMPUTATIONAL, DEFERRED_ONLY} and (
        validation is None
    ):
        raise _fail("validation", f"is required on a {status!r} exit")
    if validation is not None:
        _validate_validation(validation, context, artifact)
        oracle_required = context["oracle"] == "policyengine"
        oracle_refused = oracle_required and validation["oracle"]["status"] != "pass"
        if status in {NON_COMPUTATIONAL, DEFERRED_ONLY} and not _validation_clean(
            validation
        ):
            raise _fail(
                "exit.status",
                f"{status!r} needs compile, CI and grounding to pass",
            )
        if status == "ok" and (not _validation_clean(validation) or oracle_refused):
            raise _fail(
                "exit.status",
                "'ok' needs compile, CI and grounding to pass (and the oracle, "
                "when context.oracle is policyengine)",
            )
        if status == "refused" and _validation_clean(validation) and not oracle_refused:
            raise _fail(
                "exit.status",
                "'refused' needs a recorded refusal (a compile, CI or grounding "
                "failure, or a required oracle that did not pass)",
            )
    timing = _obj(record["timing"], _TIMING, "timing")
    _str(timing["started_at"], "timing.started_at")
    try:
        started = datetime.fromisoformat(timing["started_at"].replace("Z", "+00:00"))
    except ValueError:
        raise _fail("timing.started_at", "must be an ISO 8601 time") from None
    if started.tzinfo is None:
        raise _fail("timing.started_at", "must carry a UTC offset")
    _number(timing["wall_seconds"], "timing.wall_seconds")
    tokens = _obj(record["tokens"], _TOKENS, "tokens")
    for key in ("input", "output", "cache_read"):
        _int(tokens[key], f"tokens.{key}", nullable=True)


def _validation_clean(validation: Mapping[str, Any]) -> bool:
    return bool(
        validation["compile_pass"] is True
        and validation["ci_pass"] is True
        and validation["ungrounded_numeric_count"] == 0
    )


def _validate_validation(
    value: Any, context: Mapping[str, Any], artifact: Mapping[str, Any]
) -> None:
    validation = _obj(value, _VALIDATION, "validation")
    _bool(validation["compile_pass"], "validation.compile_pass")
    _findings(validation["compile_issues"], "validation.compile_issues")
    _bool(validation["ci_pass"], "validation.ci_pass")
    _findings(validation["ci_issues"], "validation.ci_issues")
    for key in (
        "ungrounded_numeric_count",
        "source_numeric_occurrence_count",
        "missing_source_numeric_occurrence_count",
    ):
        _int(validation[key], f"validation.{key}")
    if (
        validation["missing_source_numeric_occurrence_count"]
        > validation["source_numeric_occurrence_count"]
    ):
        raise _fail("validation", "more missing numeric occurrences than occurrences")
    if validation["compile_pass"] is False and not validation["compile_issues"]:
        raise _fail(
            "validation.compile_issues", "a compile failure records its findings"
        )
    if validation["compile_pass"] is True and validation["compile_issues"]:
        raise _fail("validation.compile_issues", "must be empty when compile passed")
    if validation["ci_pass"] is True and (
        validation["ci_issues"]
        or validation["ungrounded_numeric_count"]
        or validation["missing_source_numeric_occurrence_count"]
    ):
        raise _fail(
            "validation.ci_pass",
            "true needs no CI finding and no numeric finding (the producer "
            "appends numeric findings to CI)",
        )
    for key in ("source_statement_report", "importer_interface_report"):
        items = validation[key]
        if not isinstance(items, list) or not all(
            isinstance(i, Mapping) for i in items
        ):
            raise _fail(f"validation.{key}", "must be a list of objects")
    companion = _obj(
        validation["companion_tests"], _COMPANION, "validation.companion_tests"
    )
    _bool(companion["present"], "validation.companion_tests.present")
    _int(
        companion["case_count"], "validation.companion_tests.case_count", nullable=True
    )
    if companion["present"] != (artifact["tests_sha256"] is not None):
        raise _fail(
            "validation.companion_tests.present",
            "must agree with artifact.tests_sha256",
        )
    if not companion["present"] and companion["case_count"] is not None:
        raise _fail("validation.companion_tests.case_count", "null without a file")
    reviewer = _obj(validation["reviewer"], _REVIEWER, "validation.reviewer")
    if reviewer["status"] not in REVIEWER_STATUSES:
        raise _fail("validation.reviewer.status", f"must be one of {REVIEWER_STATUSES}")
    if reviewer["status"] in {"pass", "fail"}:
        _number(reviewer["score"], "validation.reviewer.score", maximum=10)
    elif reviewer["score"] is not None:
        raise _fail("validation.reviewer.score", "is null unless the review ran")
    if (reviewer["status"] == "skipped") != context["skip_reviewers"]:
        raise _fail(
            "validation.reviewer.status",
            "is 'skipped' exactly when context.skip_reviewers is true",
        )
    oracle = _obj(validation["oracle"], _ORACLE, "validation.oracle")
    if oracle["status"] not in ORACLE_STATUSES:
        raise _fail("validation.oracle.status", f"must be one of {ORACLE_STATUSES}")
    if oracle["status"] == "not_measured":
        if oracle["score"] is not None:
            raise _fail("validation.oracle.score", "is null when not measured")
    else:
        _number(oracle["score"], "validation.oracle.score", maximum=1)
    if context["oracle"] == "none" and oracle["status"] != "not_measured":
        raise _fail("validation.oracle.status", "needs an oracle in context")


# -- loading -------------------------------------------------------------------


@dataclass
class LocalRun:
    """One input file: one run of one arm."""

    source: str
    run_id: str
    arm: str
    suite: tuple[str, str]
    records: list[dict[str, Any]]
    #: canonical unit -> identity tuple (case index, name, digests)
    units: dict[str, tuple[Any, ...]] = field(default_factory=dict)


def read_local_run(path: Path) -> LocalRun:
    """Read and validate one JSON-lines file of local attempt records."""
    resolved = Path(path).resolve()
    records: list[dict[str, Any]] = []
    with resolved.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise LocalAttemptError(f"{resolved}:{number}: not JSON ({exc})")
            try:
                validate_local_attempt(record)
            except LocalAttemptError as exc:
                raise LocalAttemptError(f"{resolved}:{number}: {exc}") from None
            records.append(record)
    if not records:
        raise LocalAttemptError(f"{resolved} holds no local attempt record")
    for key, label in (("run_id", "run"), ("arm", "arm")):
        values = {r[key] for r in records}
        if len(values) != 1:
            raise LocalAttemptError(
                f"{resolved} mixes {label}s {sorted(values)}; one file is one run "
                "of one arm"
            )
    suites = {(r["suite"]["name"], r["suite"]["manifest_sha256"]) for r in records}
    if len(suites) != 1:
        raise LocalAttemptError(f"{resolved} mixes suites or manifest digests")
    run = LocalRun(
        str(resolved),
        records[0]["run_id"],
        records[0]["arm"],
        next(iter(suites)),
        records,
    )
    by_index: dict[int, str] = {}
    by_name: dict[str, str] = {}
    by_source: dict[str, str] = {}
    for record in records:
        unit = record["unit"]
        identity = (
            unit["case_index"],
            unit["case_name"],
            unit["source_sha256"],
            unit["generation_context_sha256"],
        )
        known = run.units.setdefault(unit["citation"], identity)
        if known != identity:
            raise LocalAttemptError(
                f"{resolved}: unit {unit['citation']!r} carries two identities "
                "(case, source or generation context); a suite lists each "
                "canonical unit once"
            )
        for seen, key, label in (
            (by_index, unit["case_index"], "case #"),
            (by_name, unit["case_name"], "case name "),
            (by_source, unit["source_sha256"], "source digest "),
        ):
            other = seen.setdefault(key, unit["citation"])
            if other != unit["citation"]:
                raise LocalAttemptError(
                    f"{resolved}: {label}{key} names two units ({other!r}, "
                    f"{unit['citation']!r}); one source unit is one suite unit"
                )
    _check_attempt_sequences(run)
    return run


def _check_attempt_sequences(run: LocalRun) -> None:
    """Order and number the attempts of each unit and runner (file order).

    The file is append-only, so its line order is the invocation order.
    Measured attempts (every exit but ``infra``) are numbered 1..k in that
    order, k <= ``attempt_budget``. An infrastructure failure does not use
    the budget: it carries the ordinal of the measured attempt it was
    trying to make (measured so far + 1). Nothing may follow a passing
    (``ok``) attempt.
    """
    attempts: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in run.records:
        if record["kind"] == "attempt":
            key = (record["unit"]["citation"], record["runner"]["name"])
            attempts.setdefault(key, []).append(record)
    for (unit, runner), records in attempts.items():
        measured = 0
        passed_at: int | None = None
        for record in records:
            if passed_at is not None:
                raise LocalAttemptError(
                    f"{run.source}: unit {unit!r} (runner {runner!r}) has an "
                    f"attempt after its passing attempt {passed_at}; a pass "
                    "ends the unit"
                )
            expected = measured + 1
            if record["attempt"] != expected:
                kind = (
                    "infra attempt"
                    if record["exit"]["status"] == "infra"
                    else "attempt"
                )
                raise LocalAttemptError(
                    f"{run.source}: unit {unit!r} (runner {runner!r}): {kind} "
                    f"numbered {record['attempt']}, expected {expected}. Measured "
                    "attempts are numbered 1..k in file order; an infra attempt "
                    "carries the number of the measured attempt it was trying "
                    "to make (a repeated record would count one attempt twice)"
                )
            if record["exit"]["status"] != "infra":
                measured += 1
                if records_passed(record):
                    passed_at = record["attempt"]


def records_passed(record: Mapping[str, Any]) -> bool:
    """Whether an attempt record passed (an ``ok`` exit)."""
    return record["exit"]["status"] == "ok"


def record_is_non_computational(record: Mapping[str, Any]) -> bool:
    """Whether an attempt record is the ``non_computational`` outcome."""
    return record["exit"]["status"] == NON_COMPUTATIONAL


# -- fold ----------------------------------------------------------------------


def local_record_as_eval_result(record: Mapping[str, Any]) -> dict[str, Any]:
    """An eval-result-shaped row of one attempt record.

    The fold and the fact table then apply the same gate
    (``eval_board.result_gate_pass``) and the same stage rules as the
    ``eval-suite`` path. Reviewer and oracle states map onto the metric
    fields those rules read (a skipped or absent review carries no score).
    """
    exit_ = record["exit"]
    status = exit_["status"]
    validation = record["validation"]
    metrics: dict[str, Any] | None = None
    if validation is not None:
        reviewer = validation["reviewer"]
        oracle = validation["oracle"]
        metrics = {
            "compile_pass": validation["compile_pass"],
            "compile_issues": [f["message"] for f in validation["compile_issues"]],
            "ci_pass": validation["ci_pass"],
            "ci_issues": [f["message"] for f in validation["ci_issues"]],
            "ungrounded_numeric_count": validation["ungrounded_numeric_count"],
            "source_numeric_occurrence_count": validation[
                "source_numeric_occurrence_count"
            ],
            "missing_source_numeric_occurrence_count": validation[
                "missing_source_numeric_occurrence_count"
            ],
            "source_statement_report": list(validation["source_statement_report"]),
            "importer_interface_report": list(validation["importer_interface_report"]),
            "generalist_review_pass": {"pass": True, "fail": False, "error": False}.get(
                reviewer["status"]
            ),
            "generalist_review_score": reviewer["score"],
            "policyengine_pass": {"pass": True, "fail": False}.get(oracle["status"]),
            "policyengine_score": oracle["score"],
        }
        if status == DEFERRED_ONLY:
            metrics["deferred_only"] = True
        if status == NON_COMPUTATIONAL:
            metrics["non_computational"] = {
                "outcome": NON_COMPUTATIONAL,
                "kind": str(exit_["error"]).partition(":")[2],
            }
    rulespec = record["artifact"]["rulespec_sha256"]
    return {
        "citation": record["unit"]["citation"],
        "runner": record["runner"]["name"],
        "backend": record["runner"]["backend"],
        "model": record["runner"]["model"],
        # As eval-suite: a refused candidate is not a success, and its
        # refusal is the row's error.
        "success": status in {"ok", DEFERRED_ONLY},
        "error": (
            "Generated RuleSpec was refused by validation"
            if status == "refused"
            else NON_COMPUTATIONAL_ERROR
            if status == NON_COMPUTATIONAL
            else exit_["error"]
        ),
        "timed_out": status == "timeout",
        "failure_kind": {
            "refused": "validation",
            "timeout": "timeout",
            "error": "error",
            "infra": "error",
            NON_COMPUTATIONAL: NON_COMPUTATIONAL,
        }.get(status),
        # The output path stands for the recorded artifact digest.
        "output_file": rulespec,
        "generated_output_sha256": rulespec,
        "metrics": metrics,
        "retry_count": 0,
        "duration_ms": int(round(record["timing"]["wall_seconds"] * 1000)),
        "input_tokens": record["tokens"]["input"],
        "output_tokens": record["tokens"]["output"],
        "cache_read_tokens": record["tokens"]["cache_read"],
        "require_complete_source_unit": record["context"][
            "require_complete_source_unit"
        ],
        "companion_tests_present": (
            validation["companion_tests"]["present"] if validation else None
        ),
    }


def _attempts_by_unit(run: LocalRun, runner: str) -> dict[str, list[dict[str, Any]]]:
    """Attempt records of one runner per unit, in file (invocation) order."""
    attempts: dict[str, list[dict[str, Any]]] = {}
    for record in run.records:
        if record["kind"] == "attempt" and record["runner"]["name"] == runner:
            attempts.setdefault(record["unit"]["citation"], []).append(record)
    return attempts  # file order: the invocation order


def unit_cell(records: Sequence[Mapping[str, Any]], *, budget: int) -> Cell:
    """The paired-fold cell of a unit from its attempts in one run.

    Infrastructure failures use no budget and are not measurements. The
    unit passes when its last measured attempt passes; it fails only when
    it used the whole ``budget`` of measured attempts without a pass.
    Fewer measured attempts without a pass (an early stop, a rate-limit
    burst) is an ``incomplete`` cell, and no measured attempt at all an
    ``infra`` cell: both are partial, excluded and listed, never a failure.
    """
    measured = [r for r in records if r["exit"]["status"] != "infra"]
    if not measured:
        return Cell("infra")
    last = local_cell(measured[-1])
    if last.state in {NON_COMPUTATIONAL, DEFERRED_ONLY}:
        # Terminal, and its own bucket: never incomplete, pass or failure.
        return last
    if last.state != "pass" and len(measured) < budget:
        return Cell("incomplete", last.artifact)
    return last


def local_cell(record: Mapping[str, Any]) -> Cell:
    """The paired-fold cell of one attempt record."""
    if record["exit"]["status"] == "infra":
        return Cell("infra")
    if record_is_non_computational(record) or record["exit"]["status"] == DEFERRED_ONLY:
        return Cell(
            str(record["exit"]["status"]),
            record["artifact"]["rulespec_sha256"] is not None,
        )
    result = local_record_as_eval_result(record)
    return Cell(
        "pass" if result_gate_pass(result) else "fail",
        record["artifact"]["rulespec_sha256"] is not None,
    )


def read_suite_manifest(path: Path) -> tuple[str, str, dict[str, tuple[int, str]]]:
    """Suite name, manifest digest and units (citation -> case index, name)."""
    from axiom_encode.harness.evals import load_eval_suite_manifest

    raw = Path(path).read_bytes()
    manifest = load_eval_suite_manifest(Path(path))
    units: dict[str, tuple[int, str]] = {}
    for index, case in enumerate(manifest.cases, start=1):
        citation = case.corpus_citation_path or case.citation
        if not citation or citation in units:
            raise EncoderTrackError(
                f"Suite manifest {path} case #{index} has no citation or repeats one"
            )
        units[citation] = (index, case.name)
    return manifest.name, hashlib.sha256(raw).hexdigest(), units


def fold_local_encoder_track(
    baseline: Sequence[Path],
    treatment: Sequence[Path],
    *,
    runner: str | None = None,
    allow_unrecorded_runner_binary: bool = False,
    allow_partial: bool = False,
    suite_manifest: Path | None = None,
    allow_no_suite_manifest: bool = False,
) -> EncoderTrackResult:
    """Pair two arms of local A/B attempt records (``evidence: local-unsigned``).

    A unit without a measured result in some run (only notes, only infra
    attempts, or absent from the suite manifest's list) makes the runs
    partial: refused unless ``allow_partial``, as on the ``eval-suite``
    path; with it, the unpaired cells are listed. ``suite_manifest`` checks
    the manifest bytes against the records' digest and the units against
    the manifest's cases. It is required: without it a unit missing from
    both arms is invisible, so the fold refuses unless
    ``allow_no_suite_manifest``; the result then says so in its headline
    and cannot be published.
    """
    if suite_manifest is None and not allow_no_suite_manifest:
        raise EncoderTrackError(
            "A local fold needs the suite manifest (suite_manifest / "
            "--suite-manifest): without it a unit missing from both arms is "
            "not seen. Pass allow_no_suite_manifest (--no-suite-manifest) to "
            "fold without it; the headline then says the units are unchecked"
        )
    base = [read_local_run(p) for p in baseline]
    treat = [read_local_run(p) for p in treatment]
    if not base or not treat:
        raise EncoderTrackError("Each arm needs at least one local run")
    seen_sources: set[str] = set()
    seen_runs: set[str] = set()
    for run in [*base, *treat]:
        if run.source in seen_sources or run.run_id in seen_runs:
            raise EncoderTrackError(
                f"{run.source} repeats an input or a run already given; each "
                "rep must be a separate run"
            )
        seen_sources.add(run.source)
        seen_runs.add(run.run_id)
    for arm, label in ((base, "baseline"), (treat, "treatment")):
        labels = {run.arm for run in arm}
        if len(labels) != 1:
            raise EncoderTrackError(
                f"The {label} arm mixes arm labels {sorted(labels)}"
            )
    if base[0].arm == treat[0].arm:
        raise EncoderTrackError("Both arms carry the same arm label")
    reference = base[0]
    for run in [*base, *treat]:
        if run.suite != reference.suite:
            raise EncoderTrackError(
                f"Not comparable: suite name or manifest digest of {run.source} "
                f"differs from {reference.source}; both arms run the same manifest"
            )
        if run.units != reference.units:
            raise EncoderTrackError(
                f"Not comparable: the unit set or a unit identity (case, source "
                f"digest, generation context) of {run.source} differs from "
                f"{reference.source}"
            )
    contexts = {
        json.dumps(record["context"], sort_keys=True)
        for run in [*base, *treat]
        for record in run.records
    }
    if len(contexts) != 1:
        raise EncoderTrackError(
            "Not comparable: the recorded context (corpus, rules engine, policy "
            "repo, mode, oracle, options or budgets) differs between records; "
            "only the encoder may differ"
        )
    encoders: dict[str, Any] = {}
    for arm, label in ((base, "baseline"), (treat, "treatment")):
        identities = {
            (r["encoder"]["commit"], r["encoder"]["version"])
            for run in arm
            for r in run.records
        }
        if len(identities) != 1:
            raise EncoderTrackError(
                f"The {label} arm mixes encoder identities {sorted(identities)}; "
                "one arm is one encoder commit"
            )
        if not all(r["encoder"]["worktree_clean"] for run in arm for r in run.records):
            raise EncoderTrackError(
                f"The {label} arm ran from a worktree with uncommitted changes; "
                "the commit does not identify that encoder"
            )
        commit, version = next(iter(identities))
        encoders[label] = {"commit": commit, "version": version}
    if encoders["baseline"]["commit"] == encoders["treatment"]["commit"]:
        raise EncoderTrackError(
            "Both arms carry the same encoder identity; an encoder-version "
            "comparison needs two encoder commits"
        )
    if len(base) != len(treat):
        raise EncoderTrackError(
            f"Arms have different repetition counts ({len(base)} vs "
            f"{len(treat)}); pair rep i with rep i"
        )
    runner_sets = {
        frozenset(
            (r["runner"]["name"], r["runner"]["backend"], r["runner"]["model"])
            for r in run.records
        )
        for run in [*base, *treat]
    }
    if len(runner_sets) != 1:
        raise EncoderTrackError(
            "Not comparable: runners (name, backend, model) differ between "
            "inputs; an encoder comparison holds the model fixed"
        )
    declared = {r[0]: r for r in next(iter(runner_sets))}
    if len(declared) != len(next(iter(runner_sets))):
        raise EncoderTrackError("One runner name carries two backends or models")
    if runner is None:
        if len(declared) != 1:
            raise EncoderTrackError(
                f"The inputs hold {len(declared)} runners; name one with runner= "
                "(one comparison per runner, never pooled)"
            )
        runner = next(iter(declared))
    if runner not in declared:
        raise EncoderTrackError(f"Runner {runner!r} is not in the inputs")
    binaries: set[tuple[str, str]] = set()
    unrecorded = False
    for run in [*base, *treat]:
        for record in run.records:
            if record["kind"] != "attempt" or record["runner"]["name"] != runner:
                continue
            if record["runner"]["cli_sha256"] is not None:
                binaries.add(
                    (record["runner"]["cli_version"], record["runner"]["cli_sha256"])
                )
            elif record["runner"]["backend"] in LOCAL_BINARY_BACKENDS:
                unrecorded = True
    if len(binaries) > 1:
        raise EncoderTrackError(
            f"Not comparable: runner {runner!r} ran different CLI binaries "
            f"across the inputs ({sorted(binaries)})"
        )
    if unrecorded and not allow_unrecorded_runner_binary:
        raise EncoderTrackError(
            f"Not comparable: the CLI binary of runner {runner!r} is not recorded "
            "on an attempt, so the arms cannot be shown to share it. Pass "
            "allow_unrecorded_runner_binary to fold anyway; the result then "
            "lists it as an unverified input"
        )
    units = sorted(reference.units, key=lambda u: reference.units[u][0])
    budget = json.loads(next(iter(contexts)))["attempt_budget"]
    not_in_records: list[str] = []
    if suite_manifest is not None:
        name, digest, suite_units = read_suite_manifest(suite_manifest)
        if (name, digest) != reference.suite:
            raise EncoderTrackError(
                f"Suite manifest {suite_manifest} (name {name!r}, digest "
                f"{digest}) does not match the records' suite {reference.suite}"
            )
        for unit in units:
            expected = suite_units.get(unit)
            if expected is None:
                raise EncoderTrackError(
                    f"Unit {unit!r} is not a case of the suite manifest"
                )
            if expected != reference.units[unit][:2]:
                raise EncoderTrackError(
                    f"Unit {unit!r} records case {reference.units[unit][:2]}, "
                    f"the manifest says {expected}"
                )
        not_in_records = sorted(set(suite_units) - set(units))
    rep_cells: list[tuple[dict[str, Cell], dict[str, Cell]]] = []
    for left, right in zip(base, treat):
        sides = []
        for run in (left, right):
            attempts = _attempts_by_unit(run, runner)
            sides.append(
                {
                    unit: unit_cell(records, budget=budget)
                    for unit, records in attempts.items()
                }
            )
        rep_cells.append((sides[0], sides[1]))
    partial = list(not_in_records)
    for rep, (left, right) in enumerate(rep_cells, start=1):
        for label, side in (("baseline", left), ("treatment", right)):
            for unit in units:
                state = side.get(unit, Cell("missing")).state
                if state in {"missing", "infra", "incomplete"}:
                    # A non_computational cell is a measured result: listed
                    # as unpaired by the score, not partial.
                    partial.append(f"rep {rep} {label} unit {unit} ({state})")
    if partial and not allow_partial:
        raise EncoderTrackError(
            f"The local runs are partial: {len(partial)} cell(s) without a "
            f"measured result (first: {partial[0]}). Finish the runs or pass "
            "allow_partial (--allow-partial) to fold what exists; the unpaired "
            "cells are then listed"
        )
    result = score_encoder_track(
        evidence=LOCAL_UNSIGNED_EVIDENCE,
        suite_name=reference.suite[0],
        units=units,
        rep_cells=rep_cells,
        baseline_sources=[run.source for run in base],
        treatment_sources=[run.source for run in treat],
        baseline_encoder=encoders["baseline"],
        treatment_encoder=encoders["treatment"],
        runner=declared[runner],
        unverified_inputs=[
            *(
                [f"CLI binary of runner {runner!r} (not recorded)"]
                if unrecorded
                else []
            ),
            "every record: unsigned local measurement (no signed evidence binds "
            "the artifact, the validation result or the toolchain)",
            "runner configuration and login outside the recorded identity "
            "(held fixed by the local A/B procedure, not by evidence)",
            *(
                []
                if suite_manifest is not None
                else [
                    "suite manifest bytes (not given: units checked only between runs)"
                ]
            ),
        ],
    )
    result.suite_manifest_checked = suite_manifest is not None
    result.unpaired.extend(
        f"suite unit {unit} (no record in any run)" for unit in not_in_records
    )
    return result


# -- fact table ----------------------------------------------------------------


def local_attempt_facts(run: LocalRun, tag_lookup: TagLookup) -> list[dict[str, Any]]:
    """Fact rows of one local run: one per attempt; notes are not rows.

    Attempts use the ``eval-suite`` row rules (``eval_result_fact``) with the
    recorded check ids; an infrastructure failure is an ``infra`` row, as in
    the queue input. ``encode_invocations`` is 1 per attempt record and
    ``model_attempt_index`` keeps the attempt ordinal (never summed).
    """
    rows: list[dict[str, Any]] = []
    for record in run.records:
        if record["kind"] != "attempt":
            continue
        result = local_record_as_eval_result(record)
        extra = {
            "evidence": LOCAL_UNSIGNED_EVIDENCE,
            "arm": record["arm"],
            "attempt": record["attempt"],
            "encode_invocations": 1,
            "model_attempt_index": record["attempt"],
        }
        if record["exit"]["status"] == "infra":
            tags = tag_lookup(record["unit"]["citation"], result)
            row: dict[str, Any] = {
                "schema": FACT_SCHEMA,
                "input": "local",
                "run": run.run_id,
                "unit": record["unit"]["citation"],
                "encoder_version": record["encoder"]["version"],
                "encoder_commit": record["encoder"]["commit"],
                "runner": result["runner"],
                "backend": result["backend"],
                "model": result["model"],
                "corpus_ref": record["context"]["corpus_release"],
                **{f"tag_{key}": value for key, value in tags.to_dict().items()},
                **_stage_columns(),
                "outcome": "infra",
                "outcome_class": "infra",
                "gate_pass": False,
                "deferred_module": False,
                "failed_keys": [],
                "unmapped_keys": [],
                "reviewer": UNKNOWN,
                "record_review": "not_reviewed",
                "oracle_class": "not_measured",
                "input_tokens": result["input_tokens"],
                "output_tokens": result["output_tokens"],
                "cache_read_tokens": result["cache_read_tokens"],
                "wall_s": record["timing"]["wall_seconds"],
                # A local attempt record does not carry the repair record.
                "pipeline_repair_count": None,
                "pipeline_repairs": [],
                **extra,
            }
            row["stage_infra"] = "fail"
            for name in BLOCKING_STAGE_ORDER[1:]:
                row[f"stage_{name}"] = "not_reached"
            row["first_failed_stage"] = _first_failed(row)
            rows.append(row)
            continue
        validation = record["validation"]
        check_ids = (
            {
                "compile_issues": [f["check"] for f in validation["compile_issues"]],
                "ci_issues": [f["check"] for f in validation["ci_issues"]],
            }
            if validation is not None
            else None
        )
        row = eval_result_fact(
            result,
            tag_lookup,
            run=run.run_id,
            input_name="local",
            encoder_version=record["encoder"]["version"],
            encoder_commit=record["encoder"]["commit"],
            corpus_ref=record["context"]["corpus_release"],
            skip_reviewers=record["context"]["skip_reviewers"],
            check_ids=check_ids,
            extra={**extra, "outcome_class": "attempt"},
        )
        rows.append(row)
    return rows


def read_local_runs(paths: Iterable[Path]) -> list[LocalRun]:
    """Validated local runs; a file or a run given twice is refused."""
    runs: list[LocalRun] = []
    seen: set[str] = set()
    for path in paths:
        run = read_local_run(path)
        if run.source in seen or run.run_id in seen:
            raise LocalAttemptError(f"{run.source} repeats an input or a run")
        seen |= {run.source, run.run_id}
        runs.append(run)
    return runs


# -- public board switch -------------------------------------------------------


def site_run_record(
    result: EncoderTrackResult,
    *,
    publish_local_unsigned: bool = False,
    allow_no_suite_manifest: bool = False,
) -> dict[str, Any]:
    """The run file for the public board, with its evidence level.

    A local-unsigned fold is refused unless ``publish_local_unsigned`` is set
    (default off). When set, the run is labelled a "local run" with its
    evidence level, never presented as signed evidence.
    """
    data = result.to_json()
    if not data["suite_manifest_checked"] and not allow_no_suite_manifest:
        raise EncoderTrackError(
            "Refusing to publish a run whose units were not checked against "
            "a suite manifest; pass allow_no_suite_manifest to publish it"
        )
    if data["evidence"] == LOCAL_UNSIGNED_EVIDENCE and not publish_local_unsigned:
        raise EncoderTrackError(
            "Refusing to publish a local-unsigned run; pass "
            "publish_local_unsigned to publish it labelled as a local run"
        )
    return {
        "schema": "axiom-encode/encodebench-site-run/v1",
        "evidence": data["evidence"],
        "label": (
            "local run (unsigned local measurement)"
            if data["evidence"] == LOCAL_UNSIGNED_EVIDENCE
            else "signed eval-suite run"
        ),
        "result": data,
    }
