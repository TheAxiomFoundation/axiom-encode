"""
Supabase sync for axiom_encode encoding runs.

Syncs local SQLite encoding DB to Supabase for the public dashboard.
"""

import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Optional

from supabase import Client, create_client

from .encode_timing import iteration_timing_payload
from .harness.encoding_db import (
    ITERATION_USAGE_FIELDS,
    RUN_COST_COLUMNS,
    SESSION_LEDGER_COLUMNS,
    TOKEN_USAGE_FIELDS,
    TokenUsage,
)
from .live_run_telemetry import github_run_identity
from .supabase_keys import protect_project_key, supabase_headers
from .telemetry_privacy import (
    auth_material_in,
    machine_sensitive_tokens,
    privacy_violations,
    scrub,
    scrub_or_withhold,
    without_message_words,
)

ENCODINGS_SCHEMA = "encodings"
TELEMETRY_SCHEMA = "telemetry"

# Where a run's scores/telemetry came from. Kept as a hard allowlist to
# prevent fake data from reaching the dashboard:
#   reviewer_agent - scores from actual reviewer agent runs
#   ci_only        - only CI tests ran, no reviewer scores
#   mock           - fake/placeholder data for testing
#   manual_estimate- human-estimated scores (NOT from agents)
#   apply_manifest - reconstructed from a signed applied-rulespec manifest
#                    committed in a rulespec repo (real applied encoding;
#                    session-level telemetry was not captured)
#   local_batch    - a real `encode --no-sync` attempt of a local batch run,
#                    synced afterwards from the finished run folder by
#                    `python -m axiom_encode.local_run_sync` (no GitHub
#                    Actions run, no PR; see docs/local-run-telemetry-sync.md)
LOCAL_BATCH_DATA_SOURCE = "local_batch"
VALID_DATA_SOURCES = {
    "reviewer_agent",
    "ci_only",
    "mock",
    "manual_estimate",
    "apply_manifest",
    LOCAL_BATCH_DATA_SOURCE,
}

APPLY_MANIFEST_DIR = Path(".axiom") / "encoding-manifests"

# Migration 008: the GitHub Actions run that produced an encoding_runs row, so
# the ops dashboard joins a run to its workflow run (and PR) exactly instead of
# by citation plus a time window. Nullable remotely; absent outside Actions.
GITHUB_RUN_COLUMNS = ("github_run_id", "github_run_attempt", "github_run_url")

# ``outcome.withheld_text``: which texts of a run row were held back, and why.
WITHHELD_TEXT_KEY = "withheld_text"
WITHHELD_TEXT_SCHEMA = "axiom-encode/withheld-text/v1"
_WITHHELD_FIELDS_LOGGED = 10
_NOTE_MAX_CHARS = 2000

# What a dashboard needs of the path the encoder wrote its module to: the
# repository path behind ``/generated/<lane>/<model>/``.
_GENERATED_MODULE_RE = re.compile(r".*/(generated/[^/\s]+/[^/\s]+/[^\s]+\.ya?ml)")


def _review_results_to_scores(review_results) -> dict:
    """Convert checklist review results to the dashboard score shape."""
    scores = {
        "policyengine_match": review_results.policyengine_match,
    }
    reviewer_keys = {
        "rulespec": "rulespec",
        "rulespec_reviewer": "rulespec",
        "formula": "formula",
        "formula_reviewer": "formula",
        "parameter": "parameter",
        "parameter_reviewer": "parameter",
        "integration": "integration",
        "integration_reviewer": "integration",
    }
    for review in review_results.reviews:
        key = reviewer_keys.get(review.reviewer)
        if not key:
            continue
        if review.items_checked:
            scores[key] = review.items_passed / review.items_checked * 10
        else:
            scores[key] = 10 if review.passed else 0
    return scores


def get_supabase_client(*, require_write: bool = True) -> Client:
    """Get Supabase client using environment variables."""
    url = os.environ.get("AXIOM_ENCODE_SUPABASE_URL")
    if require_write:
        key = os.environ.get("AXIOM_ENCODE_SUPABASE_SECRET_KEY")
    else:
        key = os.environ.get("AXIOM_ENCODE_SUPABASE_SECRET_KEY") or os.environ.get(
            "AXIOM_ENCODE_SUPABASE_ANON_KEY"
        )

    if not url or not key:
        if require_write:
            raise ValueError(
                "Missing Supabase write credentials. Set AXIOM_ENCODE_SUPABASE_URL "
                "and AXIOM_ENCODE_SUPABASE_SECRET_KEY."
            )
        raise ValueError(
            "Missing Supabase credentials. Set AXIOM_ENCODE_SUPABASE_URL and "
            "AXIOM_ENCODE_SUPABASE_SECRET_KEY "
            "(or AXIOM_ENCODE_SUPABASE_ANON_KEY for read-only)."
        )

    with protect_project_key(key):
        client = create_client(url, key)
        # PostgREST copies these headers on first use, including the SDK's
        # default project bearer. Keep any user session bearer intact.
        supabase_headers(key, client.options.headers)
        return client


def _iteration_usage(iteration: object) -> dict:
    """Return the usage fields an attempt actually recorded.

    Mirrors ``EncodingDB``'s local serialization: only fields that are set are
    shipped, so remote readers see ``None`` for unmeasured attempts rather
    than a zero that would price as free.
    """
    usage = {}
    for name in ITERATION_USAGE_FIELDS:
        value = getattr(iteration, name, None)
        if value is None:
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        usage[name] = value
    return usage


def sync_run_to_supabase(
    run: "EncodingRun",
    data_source: str,  # REQUIRED: 'reviewer_agent', 'ci_only', 'mock', 'manual_estimate'
    client: Optional[Client] = None,
    *,
    github_run: Optional[Mapping[str, object]] = None,
) -> bool:
    """
    Sync a single encoding run to Supabase.

    Args:
        run: The EncodingRun to sync
        data_source: REQUIRED - one of 'reviewer_agent', 'ci_only', 'mock', 'manual_estimate'
        client: Optional Supabase client (creates one if not provided)
        github_run: GitHub Actions identity of the invocation that produced
            ``run`` (``live_run_telemetry.github_run_identity()``). Pass it
            only when syncing a run from that same invocation: a later
            backfill must not stamp its own workflow run onto older rows.

    Returns:
        True if sync succeeded
    """

    # Validate data_source - this is a hard requirement to prevent fake data
    valid_sources = VALID_DATA_SOURCES
    if data_source not in valid_sources:
        raise ValueError(
            f"data_source must be one of {valid_sources}, got: {data_source}"
        )

    from .replacement_trial import is_replacement_trial_run

    if is_replacement_trial_run(run):
        # A local replacement trial is never a production run.
        return False

    if client is None:
        client = get_supabase_client()

    data = encoding_run_payload(run, data_source, github_run=github_run)
    data, withheld = publishable_run_row(data, _upload_sensitive_tokens())
    if withheld:
        report_withheld_text(data["id"], withheld)
    return upsert_encoding_run_payload(client, data)


def encoding_run_payload(
    run: "EncodingRun",
    data_source: str,
    *,
    github_run: Optional[Mapping[str, object]] = None,
) -> dict:
    """The ``encodings.encoding_runs`` row for ``run``; builds it, sends nothing.

    The row still holds the run's text as it was recorded. Pass it through
    ``publishable_run_row`` before it leaves the machine.
    """
    if data_source not in VALID_DATA_SOURCES:
        raise ValueError(
            f"data_source must be one of {VALID_DATA_SOURCES}, got: {data_source}"
        )

    # Convert to Supabase format
    encoder_version = getattr(run, "axiom_encode_version", "") or ""
    if not isinstance(encoder_version, str):
        encoder_version = ""
    outcome = _run_outcome(run)

    data = {
        "id": run.id,
        "timestamp": run.timestamp.isoformat(),
        "citation": run.citation,
        "file_path": run.file_path,
        "complexity": {
            "cross_references": run.complexity.cross_references,
            "has_nested_structure": run.complexity.has_nested_structure,
            "has_numeric_thresholds": run.complexity.has_numeric_thresholds,
            "has_phase_in_out": run.complexity.has_phase_in_out,
            "estimated_variables": run.complexity.estimated_variables,
            "estimated_parameters": run.complexity.estimated_parameters,
        },
        # Named field by field on purpose: anyone can read this table, and a
        # failed try also records text and file names that must stay on this
        # machine (``encoding_db.ITERATION_LOCAL_ONLY_FIELDS``).
        "iterations": [
            {
                "attempt": it.attempt,
                "duration_ms": it.duration_ms,
                "success": it.success,
                "errors": [
                    {
                        "error_type": e.error_type,
                        "message": e.message,
                        "variable": e.variable,
                        "fix_applied": e.fix_applied,
                        **(
                            {"issue_document": e.issue_document}
                            if getattr(e, "issue_document", None) is not None
                            else {}
                        ),
                    }
                    for e in it.errors
                ],
                # Per-attempt usage travels with the attempt so an escalated
                # run (Terra, then Sol) can be re-priced from the remote record.
                # An attempt that reported no usage stays absent, not zero.
                **_iteration_usage(it),
                # The try's wall time and phase timeline (encode loop only);
                # `duration_ms` above stays the model call alone.
                **iteration_timing_payload(it),
            }
            for it in run.iterations
        ],
        "total_duration_ms": run.total_duration_ms,
        "agent_type": run.agent_type,
        "agent_model": run.agent_model,
        "rulespec_content": run.rulespec_content,
        "session_id": run.session_id,
        "encoder_version": encoder_version or None,
        "has_issues": _run_has_issues(run),
        "note": _run_issue_note(run),
        "synced_at": datetime.now().isoformat(),
        "data_source": data_source,
    }
    # Ship only ledger fields that were actually measured; omitted fields stay
    # NULL remotely, so "unknown" never reads as a real zero (manifest-only
    # runs, for example, carry no telemetry at all).
    tokens = getattr(run, "tokens", None)
    usage_recorded = isinstance(tokens, TokenUsage) and tokens.has_recorded_usage
    if usage_recorded:
        data.update({name: getattr(tokens, name) for name in TOKEN_USAGE_FIELDS})
    # A cost only means something next to the usage it priced: a $0 next to
    # no recorded tokens is unmeasured, not free, so it stays NULL remotely.
    for cost_field in ("estimated_cost_usd", "actual_cost_usd"):
        cost = getattr(run, cost_field, None)
        if (
            usage_recorded
            and isinstance(cost, (int, float))
            and not isinstance(cost, bool)
            and math.isfinite(cost)
        ):
            data[cost_field] = float(cost)
    generation_attempt_count = getattr(run, "generation_attempt_count", 0)
    if isinstance(generation_attempt_count, int) and (
        generation_attempt_count > 0
        # A pre-encode block is a measured zero: no model was called.
        or (outcome or {}).get("status") == "pre_encode_blocked"
    ):
        data["generation_attempt_count"] = generation_attempt_count
    for github_column in GITHUB_RUN_COLUMNS:
        value = (github_run or {}).get(github_column)
        if value is not None:
            data[github_column] = value
    if outcome:
        data["outcome"] = outcome

    if run.review_results:
        data["scores"] = _review_results_to_scores(run.review_results)
    return data


def _publishable_file_path(path: object, counts: Counter) -> object:
    """``path`` without the folders of the machine that wrote it.

    Only for the module an encode wrote. Any other path is left to the scrub.
    """
    if not isinstance(path, str) or scrub(path, Counter()) == path:
        return path
    module = _GENERATED_MODULE_RE.fullmatch(path)
    if module is None:
        return path
    counts["local_path"] += 1
    return f"local-path/{module[1]}"


def publishable_run_row(
    row: dict,
    sensitive_tokens: Iterable[str],
    counts: Optional[Counter] = None,
) -> tuple[dict, dict[str, list[str]]]:
    """``row`` as the public table may hold it, and what was held back from it.

    A run row gets the scrub and the check of an encoder session. A session with
    a finding is refused. A run row is not, because the dashboard and the run
    count need it: the text with the finding is replaced by the kinds of the
    finding, and ``outcome.withheld_text`` lists the fields. A row with nothing
    private in it comes back unchanged, except that its note is cut to length and a
    class with words that the row does not show is replaced.
    """
    withheld: dict[str, list[str]] = {}
    counts = Counter() if counts is None else counts
    tokens = frozenset(sensitive_tokens)
    # First, while the messages still say what a class was made from.
    clean = without_message_words(row, tokens)
    if "file_path" in clean:
        clean["file_path"] = _publishable_file_path(clean["file_path"], counts)
    clean = scrub_or_withhold(clean, tokens, counts, withheld)
    if clean.get("id") != row.get("id"):
        # The id is the key of the table: one text for every such run would put
        # them all on one row.
        digest = hashlib.sha256(str(row["id"]).encode()).hexdigest()[:16]
        clean["id"] = f"withheld-{digest}"
    if "rulespec_content" in withheld:
        # The site shows any text in this column as the module of a provision.
        clean["rulespec_content"] = ""
    if isinstance(clean.get("note"), str):
        # After the check: a cut can leave the half of a key that no check knows.
        clean["note"] = clean["note"][:_NOTE_MAX_CHARS]
    if withheld:
        clean["outcome"] = {
            **(clean.get("outcome") or {}),
            WITHHELD_TEXT_KEY: {
                "schema": WITHHELD_TEXT_SCHEMA,
                "fields": withheld_fields(withheld),
            },
        }
    return clean, withheld


def withheld_fields(withheld: Mapping[str, list[str]]) -> list[dict]:
    """The held-back fields as a list, for a row or a summary."""
    return [{"field": field, "kinds": kinds} for field, kinds in withheld.items()]


def report_withheld_text(run_id: str, withheld: Mapping[str, list[str]]) -> None:
    """Log which fields of a run row were held back; never their text.

    One ``key=value`` line, like the other result lines of ``encode``: a reader
    that looks for the cause of a failed run in its log skips those.
    """
    fields = [f"{field} ({', '.join(kinds)})" for field, kinds in withheld.items()]
    shown = fields[:_WITHHELD_FIELDS_LOGGED]
    if len(fields) > len(shown):
        shown.append(f"and {len(fields) - len(shown)} more")
    print(f"run_text_withheld={run_id}: {'; '.join(shown)}", file=sys.stderr)


def upsert_encoding_run_payload(client: Client, data: dict) -> bool:
    """Upsert one ``encodings.encoding_runs`` row; True when the row was written."""
    # Retry with column groups removed only when Supabase reports an unknown
    # column (a schema that predates a migration). Drops accumulate down the
    # ladder because migrations apply in order: a remote still missing the
    # 005 "outcome" column also lacks the 007 ledger and 008 GitHub run
    # columns. Any non-schema error fails the sync loudly.
    last_error: Exception | None = None
    attempted: list[dict] = []
    for dropped in (
        (),
        GITHUB_RUN_COLUMNS,
        (*GITHUB_RUN_COLUMNS, *RUN_COST_COLUMNS),
        (*GITHUB_RUN_COLUMNS, *RUN_COST_COLUMNS, "outcome"),
    ):
        payload = {key: value for key, value in data.items() if key not in dropped}
        if any(payload == prior for prior in attempted):
            continue
        attempted.append(payload)
        try:
            result = _upsert_encoding_run(client, payload)
        except Exception as e:
            last_error = e
            if _is_missing_column_error(e):
                continue
            break
        if dropped:
            omitted = [key for key in dropped if key in data]
            print(
                f"Synced run {data.get('id')} without {'/'.join(omitted)} "
                f"after Supabase rejected them: {type(last_error).__name__}"
            )
        return len(result.data) > 0
    print(f"Error syncing run {data.get('id')}: {type(last_error).__name__}")
    return False


_MISSING_COLUMN_MESSAGE = re.compile(
    r"Could not find the '[^']+' column|column \S+ (?:of relation \S+ )?does not exist"
)


def _is_missing_column_error(error: Exception) -> bool:
    """True when a Supabase/PostgREST error reports an unknown column.

    PostgREST reports a column missing from its schema cache as PGRST204 and
    Postgres as SQLSTATE 42703. A missing table or schema (PGRST205, 42P01)
    must not trigger the column fallback, so a structured code decides when
    present and only code-less errors fall back to the column message.
    """
    code = getattr(error, "code", None)
    if isinstance(code, str) and code:
        return code in ("PGRST204", "42703")
    return bool(_MISSING_COLUMN_MESSAGE.search(str(error)))


def _upsert_encoding_run(client: Client, data: dict):
    # Upsert to handle both new and updated runs.
    return client.schema(ENCODINGS_SCHEMA).table("encoding_runs").upsert(data).execute()


def _run_outcome(run: "EncodingRun") -> dict:
    outcome = getattr(run, "outcome", None)
    if isinstance(outcome, dict):
        return outcome
    return {}


def _run_has_issues(run: "EncodingRun") -> bool:
    outcome = _run_outcome(run)
    if outcome.get("outcome") == "non_computational":
        # Its own outcome (the unit states nothing to compute): not a
        # success, and not a run with validation issues either.
        return False
    if outcome.get("final_success") is False:
        return True
    skip_iteration_issues = outcome.get("final_success") is True

    iterations = getattr(run, "iterations", None)
    if isinstance(iterations, list) and not skip_iteration_issues:
        if iterations and not getattr(iterations[-1], "success", False):
            return True
        for iteration in iterations:
            errors = getattr(iteration, "errors", None)
            if isinstance(errors, list) and errors:
                return True

    review_results = getattr(run, "review_results", None)
    reviews = getattr(review_results, "reviews", None)
    if isinstance(reviews, list):
        for review in reviews:
            critical_issues = getattr(review, "critical_issues", None)
            if isinstance(critical_issues, list) and critical_issues:
                return True
            important_issues = getattr(review, "important_issues", None)
            if isinstance(important_issues, list):
                if any(
                    not _is_non_blocking_review_note(issue)
                    for issue in important_issues
                ):
                    return True
            if getattr(review, "passed", True) is False:
                return True

    return False


def _is_non_blocking_review_note(issue: object) -> bool:
    return isinstance(issue, str) and issue.lstrip().startswith("[non-blocking]")


def _run_issue_note(run: "EncodingRun") -> str | None:
    notes: list[str] = []
    outcome = _run_outcome(run)
    final_success = outcome.get("final_success")
    if final_success is True:
        if (
            outcome.get("standalone_validation_success") is False
            and outcome.get("apply_success") is True
        ):
            notes.append("Standalone validation failed; overlay apply succeeded.")
    else:
        status = outcome.get("status")
        if isinstance(status, str) and status:
            notes.append(f"status={status}")
        apply_error = outcome.get("apply_error")
        if isinstance(apply_error, str) and apply_error:
            notes.append(apply_error)

    iterations = getattr(run, "iterations", None)
    if isinstance(iterations, list) and final_success is not True:
        for iteration in iterations:
            errors = getattr(iteration, "errors", None)
            if not isinstance(errors, list):
                continue
            for error in errors:
                message = getattr(error, "message", "")
                if isinstance(message, str) and message:
                    notes.append(message)

    review_results = getattr(run, "review_results", None)
    reviews = getattr(review_results, "reviews", None)
    if isinstance(reviews, list):
        for review in reviews:
            for field in ("critical_issues", "important_issues"):
                issues = getattr(review, field, None)
                if isinstance(issues, list):
                    notes.extend(str(issue) for issue in issues if issue)

    if not notes:
        return None
    # Whole: ``publishable_run_row`` cuts it, once it has been checked.
    return "; ".join(notes)


def sync_all_runs(
    db_path: Path, data_source: str, client: Optional[Client] = None
) -> dict:
    """
    Sync all runs from local SQLite to Supabase.

    Args:
        db_path: Path to local encodings.db
        data_source: REQUIRED - one of 'reviewer_agent', 'ci_only', 'mock', 'manual_estimate'
        client: Optional Supabase client

    Returns:
        Dict with sync stats
    """
    from .harness.encoding_db import EncodingDB

    if client is None:
        client = get_supabase_client()

    db = EncodingDB(db_path)
    runs = db.get_recent_runs(limit=1000)  # Get all runs

    from .replacement_trial import is_replacement_trial_run

    synced = 0
    failed = 0
    skipped_replacement_trials = 0

    for run in runs:
        if is_replacement_trial_run(run):
            # A local replacement trial is never a production run.
            skipped_replacement_trials += 1
            continue
        if sync_run_to_supabase(run, data_source, client):
            synced += 1
        else:
            failed += 1

    return {
        "total": len(runs),
        "synced": synced,
        "failed": failed,
        "skipped_replacement_trials": skipped_replacement_trials,
    }


def _manifest_rel_key(manifest_path: Path) -> str:
    """Machine-independent identity for a manifest: its path below the
    encoding-manifests directory (absolute checkout paths differ per host)."""
    parts = list(Path(manifest_path).parts)
    if "encoding-manifests" in parts:
        index = parts.index("encoding-manifests")
        return "/".join(parts[index + 1 :])
    return Path(manifest_path).name


def find_apply_manifests(repo_path: Path) -> list[Path]:
    """List applied-rulespec manifests committed in a rulespec repo checkout."""
    manifest_root = Path(repo_path) / APPLY_MANIFEST_DIR
    if not manifest_root.is_dir():
        return []
    return sorted(manifest_root.rglob("*.json"))


def run_from_apply_manifest(manifest_path: Path, payload: dict) -> "EncodingRun":
    """
    Reconstruct an EncodingRun from a signed applied-rulespec manifest.

    Apply manifests are the durable record of encodings that landed in a
    rulespec repo. Reusing the manifest's original run_id keeps the sync
    idempotent and lets a later, richer sync of the same run (from a local
    encodings.db) upsert over the reconstruction.
    """
    from .harness.encoding_db import EncodingRun, Iteration

    if payload.get("schema_version") != "axiom-encode/applied-rulespec/v5":
        raise ValueError(f"{manifest_path}: manifest is not canonical v3")

    citation = payload.get("citation")
    generated_at = payload.get("generated_at")
    if not isinstance(citation, str) or not citation:
        raise ValueError(f"{manifest_path}: manifest has no citation")
    if not isinstance(generated_at, str) or not generated_at:
        raise ValueError(f"{manifest_path}: manifest has no generated_at")

    # Only trust run_id as an upsert key when it looks like a real per-run id
    # (uuid4 prefix). Missing, malformed, or shared values would make unrelated
    # manifest rows overwrite each other.
    run_id = payload.get("run_id")
    if not (isinstance(run_id, str) and re.fullmatch(r"[0-9a-f]{8}", run_id)):
        digest_source = (
            f"apply-manifest:{citation}:{generated_at}:"
            f"{_manifest_rel_key(manifest_path)}:{run_id or ''}"
        )
        run_id = hashlib.sha1(digest_source.encode("utf-8")).hexdigest()[:8]

    applied_files = payload.get("applied_files")
    file_path = ""
    if isinstance(applied_files, list) and applied_files:
        first = applied_files[0]
        if isinstance(first, dict):
            file_path = str(first.get("path") or "")

    backend = payload.get("backend")
    agent_type = (
        f"{backend}:encoder" if isinstance(backend, str) and backend else "encoder"
    )

    encoder_version = payload.get("axiom_encode_version")
    if not isinstance(encoder_version, str):
        encoder_version = ""

    return EncodingRun(
        id=run_id,
        timestamp=datetime.fromisoformat(generated_at),
        citation=citation,
        file_path=file_path,
        iterations=[Iteration(attempt=1, duration_ms=0, errors=[], success=True)],
        total_duration_ms=0,
        agent_type=agent_type,
        agent_model=str(payload.get("model") or ""),
        axiom_encode_version=encoder_version,
        # The manifest is only written for encodings that applied cleanly.
        outcome={"final_success": True, "status": "applied"},
        session_id=None,
    )


def sync_applied_manifest_runs(
    repo_paths: list[Path],
    *,
    client: Optional[Client] = None,
    dry_run: bool = False,
) -> dict:
    """
    Backfill encodings.encoding_runs from applied-rulespec manifests.

    Scans each rulespec repo checkout for .axiom/encoding-manifests/**/*.json
    and upserts one run per manifest with data_source="apply_manifest".
    Idempotent: rows are keyed by the manifest's original run_id.
    """
    stats = {"total": 0, "synced": 0, "failed": 0, "skipped": 0, "preserved": 0}
    runs: list["EncodingRun"] = []
    for repo_path in repo_paths:
        repo_path = Path(repo_path).resolve()
        path_migration_receipt_proof_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        for manifest_path in find_apply_manifests(repo_path):
            stats["total"] += 1
            try:
                from .cli import _load_verified_applied_encoding_manifest_payload

                payload, _root_prefix, _manifest_sha256, issues = (
                    _load_verified_applied_encoding_manifest_payload(
                        repo_path,
                        manifest_path.relative_to(repo_path).as_posix(),
                        path_migration_receipt_proof_cache=(
                            path_migration_receipt_proof_cache
                        ),
                    )
                )
                if issues or payload is None:
                    raise ValueError("; ".join(issues) or "manifest is not canonical")
                runs.append(run_from_apply_manifest(manifest_path, payload))
            except Exception as e:
                print(f"Invalid apply manifest {manifest_path}: {e}")
                stats["failed"] += 1

    if dry_run:
        for run in runs:
            print(
                f"would sync {run.id} {run.timestamp.isoformat()} "
                f"{run.citation} [{run.agent_type} {run.agent_model}]"
            )
        return stats

    if client is None:
        client = get_supabase_client()
    # Never overwrite rows that carry richer telemetry than a manifest
    # reconstruction (e.g. a reviewer_agent run with durations and a session).
    with protect_project_key(getattr(client, "supabase_key", None)):
        protected_ids = _non_manifest_run_ids(client)
    for run in runs:
        if run.id in protected_ids:
            stats["preserved"] += 1
        elif sync_run_to_supabase(run, "apply_manifest", client=client):
            stats["synced"] += 1
        else:
            stats["failed"] += 1
    return stats


def _non_manifest_run_ids(client: Client) -> set[str]:
    """Ids of encoding_runs whose data_source is anything but apply_manifest."""
    ids: set[str] = set()
    page_size = 1000
    offset = 0
    while True:
        result = (
            client.schema(ENCODINGS_SCHEMA)
            .table("encoding_runs")
            .select("id")
            .neq("data_source", "apply_manifest")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        rows = result.data or []
        ids.update(row["id"] for row in rows if isinstance(row.get("id"), str))
        if len(rows) < page_size:
            return ids
        offset += page_size


def fetch_runs_from_supabase(
    limit: int = 20,
    citation: Optional[str] = None,
    client: Optional[Client] = None,
) -> list[dict]:
    """
    Fetch encoding runs from Supabase.

    Args:
        limit: Maximum runs to fetch
        citation: Optional filter by citation
        client: Optional Supabase client

    Returns:
        List of run records
    """
    if client is None:
        client = get_supabase_client(require_write=False)

    query = client.schema(ENCODINGS_SCHEMA).table("encoding_runs").select("*")

    if citation:
        query = query.eq("citation", citation)

    query = query.order("timestamp", desc=True).limit(limit)

    with protect_project_key(getattr(client, "supabase_key", None)):
        result = query.execute()
    return result.data


# ============================================================================
# Local transcript stats and encoder session sync
# ============================================================================

TRANSCRIPT_DB = Path.home() / "TheAxiomFoundation" / "axiom-encode" / "transcripts.db"
ENCODINGS_DB = Path.home() / "TheAxiomFoundation" / "axiom-encode" / "encodings.db"


def _upload_sensitive_tokens() -> frozenset[str]:
    """The names of this machine that no uploaded text may hold."""
    hosted = bool(github_run_identity())
    # A hosted encode runs with the Python installation as its home folder, so
    # that name, like the shared Actions account, is an ordinary word there.
    tokens = machine_sensitive_tokens(include_home=not hosted)
    return tokens - {"runner"} if hosted else tokens


def _session_label(session_id: str, tokens: frozenset[str]) -> str:
    if (
        not isinstance(session_id, str)
        or not session_id.isprintable()
        or privacy_violations({"id": session_id}, tokens)
    ):
        return "<redacted>"
    return session_id


def _without_message_words(content: object, tokens: frozenset[str]) -> object:
    """The outcome that an encode stores in an event, without the classes that were
    made from a message the scrub changes. Any other content comes back as it is."""
    if not isinstance(content, str) or '"message_class"' not in content:
        return content
    try:
        outcome = json.loads(content)
    except (ValueError, RecursionError):
        return content
    safe = without_message_words(outcome, tokens)
    if safe == outcome:
        return content  # As it was stored, to the byte.
    # The layout in which the encoder stores it.
    return json.dumps(safe, indent=2, sort_keys=True)


def _check_session_row(row: dict, tokens: frozenset[str], violations: set[str]) -> dict:
    # Before the scrub: it can take half of a credential away.
    violations.update(auth_material_in(row))
    if "cwd" in row:
        row["cwd"] = None  # Clear any path stored by an earlier upload.
    if "content" in row:
        row["content"] = _without_message_words(row["content"], tokens)
    cleaned = scrub(row, Counter())
    # Refuse rather than rewriting a key or timestamp on replay.
    for key in ("id", "session_id", "timestamp", "started_at", "ended_at"):
        if cleaned.get(key) != row.get(key):
            violations.add(
                "private_identifier"
                if key in ("id", "session_id")
                else "private_timestamp"
            )
    # Before the cut: half of a JSON text can't be read decoded.
    violations.update(privacy_violations(cleaned, tokens))
    if cleaned.get("content"):
        cleaned["content"] = cleaned["content"][:10_000]
    return cleaned


def sync_agent_sessions_to_supabase(
    session_id: Optional[str] = None,
    client: Optional[Client] = None,
    db_path: Optional[Path] = None,
) -> dict:
    """Upload checked encoder sessions. An explicit id only narrows the selection."""
    import sqlite3

    source_db = Path(db_path) if db_path is not None else ENCODINGS_DB
    if not source_db.exists():
        return {"total": 0, "synced": 0, "failed": 0, "error": "No encodings.db"}

    conn = sqlite3.connect(str(source_db))
    conn.row_factory = sqlite3.Row
    session_columns = _sqlite_columns(conn, "sessions")
    tokens = _upload_sensitive_tokens()

    sessions = []
    if "run_id" in session_columns:
        query = "SELECT * FROM sessions WHERE run_id <> ''"
        params = []
        if session_id is not None:
            query += " AND id = ?"
            params.append(session_id)
        sessions = [row for row in conn.execute(query, params) if row["run_id"].strip()]

    if not sessions:
        conn.close()
        if session_id is not None:
            label = _session_label(session_id, tokens)
            print(
                f"Skipping session {label}: no matching session with a non-empty run_id"
            )
        return {"total": 0, "synced": 0, "failed": 0}

    if client is None:
        client = get_supabase_client()

    synced = 0
    failed = 0
    # Columns the remote rejected once this sync: strip them up front for the
    # remaining sessions instead of paying a failed upsert per session.
    missing_remote_columns: set[str] = set()

    for session in sessions:
        label = _session_label(session["id"], tokens)
        try:
            # Get events for this session
            events = conn.execute(
                "SELECT * FROM session_events WHERE session_id = ? ORDER BY sequence",
                (session["id"],),
            ).fetchall()

            usage_recorded = any(
                session[name] for name in TOKEN_USAGE_FIELDS if name in session_columns
            )

            # Build session data
            session_data = {
                "id": session["id"],
                "started_at": session["started_at"],
                "ended_at": session["ended_at"],
                "model": session["model"],
                "cwd": _row_value(session, "cwd"),
                "event_count": session["event_count"],
                "input_tokens": session["input_tokens"],
                "output_tokens": session["output_tokens"],
                "cache_read_tokens": session["cache_read_tokens"],
                "estimated_cost_usd": _session_cost(session, usage_recorded),
                "encoder_version": _row_value(
                    session, "axiom_encode_version", "autorac_version"
                )
                or None,
            }
            # Migration 007's session columns are nullable remotely: ship them
            # only for sessions that recorded usage, so a legacy row (created
            # before the ledger, defaulted to 0) stays NULL instead of reading
            # as a measured zero.
            if usage_recorded:
                for token_column in SESSION_LEDGER_COLUMNS:
                    if (
                        token_column in session_columns
                        and token_column not in missing_remote_columns
                    ):
                        session_data[token_column] = session[token_column]

            # Build events data
            events_data = [
                {
                    "id": e["id"],
                    "session_id": e["session_id"],
                    "sequence": e["sequence"],
                    "timestamp": e["timestamp"],
                    "event_type": e["event_type"],
                    "tool_name": e["tool_name"],
                    "content": e["content"] or None,
                    "metadata": json.loads(e["metadata_json"])
                    if e["metadata_json"]
                    else None,
                }
                for e in events
            ]

            # Preflight the entire session before even the first upsert.
            violations: set[str] = set()
            session_data = _check_session_row(session_data, tokens, violations)
            events_data = [
                _check_session_row(event, tokens, violations) for event in events_data
            ]
            if violations:
                failed += 1
                print(
                    f"WARNING: refused session {label}: {', '.join(sorted(violations))}",
                    file=sys.stderr,
                )
                continue

            # Upsert session. Retry without the migration 007 token columns
            # only when Supabase reports an unknown column (a schema that
            # predates the migration); any other failure counts the session
            # as failed.
            try:
                client.schema(TELEMETRY_SCHEMA).table("sdk_sessions").upsert(
                    session_data
                ).execute()
            except Exception as session_error:
                stripped = [
                    key for key in SESSION_LEDGER_COLUMNS if key in session_data
                ]
                if not stripped or not _is_missing_column_error(session_error):
                    raise
                fallback_session_data = {
                    key: value
                    for key, value in session_data.items()
                    if key not in stripped
                }
                client.schema(TELEMETRY_SCHEMA).table("sdk_sessions").upsert(
                    fallback_session_data
                ).execute()
                missing_remote_columns.update(stripped)
                print(
                    f"  Synced session {label} without "
                    f"{'/'.join(stripped)} after Supabase rejected them: "
                    f"{type(session_error).__name__}"
                )

            # Upsert events (in batches of 100)
            for i in range(0, len(events_data), 100):
                batch = events_data[i : i + 100]
                client.schema(TELEMETRY_SCHEMA).table("sdk_session_events").upsert(
                    batch
                ).execute()

            synced += 1
            print(f"  Synced session {label} ({len(events)} events)")

        except Exception as e:
            print(f"  Error syncing session {label}: {type(e).__name__}")
            failed += 1

    conn.close()

    return {
        "total": len(sessions),
        "synced": synced,
        "failed": failed,
    }


def _sqlite_columns(conn, table_name: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table_name})")}


def _session_cost(row, usage_recorded: bool) -> float | None:
    """A session's estimated cost, or None when it was never measured.

    Databases migrated before the ledger defaulted the column to 0, so a $0
    next to no recorded usage is the old default rather than a measurement.
    """
    value = row["estimated_cost_usd"]
    if value is None:
        return None
    cost = float(value)
    if not math.isfinite(cost) or (cost == 0 and not usage_recorded):
        return None
    return cost


def _row_value(row, *keys: str):
    available = set(row.keys())
    for key in keys:
        if key in available:
            value = row[key]
            if value not in (None, ""):
                return value
    return None


def get_local_transcript_stats() -> dict:
    """Get stats about local transcript database."""
    import sqlite3

    if not TRANSCRIPT_DB.exists():
        return {"exists": False}

    conn = sqlite3.connect(str(TRANSCRIPT_DB))

    total = conn.execute("SELECT COUNT(*) FROM agent_transcripts").fetchone()[0]
    unsynced = conn.execute(
        "SELECT COUNT(*) FROM agent_transcripts WHERE uploaded_at IS NULL"
    ).fetchone()[0]
    by_type = conn.execute(
        "SELECT subagent_type, COUNT(*) FROM agent_transcripts GROUP BY subagent_type"
    ).fetchall()

    conn.close()

    return {
        "exists": True,
        "total": total,
        "unsynced": unsynced,
        "synced": total - unsynced,
        "by_type": dict(by_type),
    }


if __name__ == "__main__":  # pragma: no cover
    # CLI usage: python -m axiom_encode.supabase_sync <db_path> <data_source>
    # data_source is REQUIRED to prevent syncing fake data

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python -m axiom_encode.supabase_sync runs <db_path> <data_source>")
        print("  python -m axiom_encode.supabase_sync stats")
        print("")
        print("data_source for runs must be one of:")
        print("  reviewer_agent  - Scores from actual reviewer agent runs")
        print("  ci_only         - Only CI tests ran, no reviewer scores")
        print("  mock            - Fake/placeholder data for testing")
        print("  manual_estimate - Human-estimated scores (NOT from agents)")
        print("  apply_manifest  - Reconstructed from signed apply manifests")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "runs":
        if len(sys.argv) < 4:
            print(
                "Usage: python -m axiom_encode.supabase_sync runs <db_path> <data_source>"
            )
            sys.exit(1)
        db_path = Path(sys.argv[2])
        data_source = sys.argv[3]
        print(f"Syncing runs from {db_path} with data_source={data_source}...")
        stats = sync_all_runs(db_path, data_source)
        print(
            f"Done! {stats['synced']} synced, {stats['failed']} failed of {stats['total']} total"
        )

    elif cmd == "stats":
        stats = get_local_transcript_stats()
        if not stats.get("exists"):
            print("No local transcript database found")
        else:
            print(
                f"Local transcripts: {stats['total']} total, {stats['unsynced']} unsynced"
            )
            print(f"By agent type: {stats['by_type']}")

    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)
