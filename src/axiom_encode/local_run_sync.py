"""
Sync finished local batch run folders to the ops telemetry.

A local batch runner calls ``axiom-encode encode ... --no-sync`` once per
unit, so neither the live-run row nor the ``encodings.encoding_runs`` row is
written and the ops dashboard does not see the work. This module reads a
finished run folder afterwards and upserts one ``encodings.encoding_runs``
row per encode attempt. It runs outside the encode process and outside the
signing supervisor, so no write credential is needed there.

    python -m axiom_encode.local_run_sync --dry-run <run folder> [...]
    python -m axiom_encode.local_run_sync --write   <run folder> [...]

``--dry-run`` opens no network connection and needs no credential. It prints
each row it would write (one JSON object per line) and then a summary line.
``--write`` needs ``AXIOM_ENCODE_SUPABASE_URL`` and
``AXIOM_ENCODE_SUPABASE_SECRET_KEY`` in the environment of this command only.

Run folder contract (read-only; nothing in the folder is created or changed):

- ``summary.json`` with ``run_state.status``; a folder without it, or one
  whose status is ``running``, is skipped whole.
- ``results.jsonl``: one object per encode attempt with ``citation``,
  ``run_id`` (the encoder's ``encoding_runs`` id), ``attempt``, ``worker``,
  ``outcome`` and ``ended_utc``.
- the encoder's own database of each attempt, ``workers/w<worker>/encodings.db``
  (``encodings.db`` in the folder for a serial run), read in SQLite's
  immutable mode.

Rows are labelled ``data_source = "local_batch"`` and keyed
``local-<encoder run id>-<hash of run name and citation>``, so a second sync
of the same folder rewrites the same rows and a local row can never replace a
hosted one. See ``docs/local-run-telemetry-sync.md`` for the field list and
for what the row leaves out.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import getpass
import hashlib
import json
import os
import re
import socket
import sqlite3
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, TextIO

from .harness.encoding_db import RUN_COLUMNS, EncodingDB, EncodingRun
from .replacement_trial import is_replacement_trial_run
from .supabase_sync import (
    ENCODINGS_SCHEMA,
    LOCAL_BATCH_DATA_SOURCE,
    encoding_run_payload,
    get_supabase_client,
    upsert_encoding_run_payload,
)

ORIGIN_SCHEMA = "axiom-encode/local-batch-origin/v1"
ORIGIN_KEY = "local_batch"
LOCAL_RUN_ID_PREFIX = "local-"
TABLE = f"{ENCODINGS_SCHEMA}.encoding_runs"

# Row columns that a local row never carries. The candidate RuleSpec stays on
# the machine: it is unreviewed, and the public site can read
# ``rulespec_content`` of a row whose ``file_path`` matches a provision.
# The session id would point at a session this sync does not upload.
OMITTED_COLUMNS = ("rulespec_content", "session_id")

_RUN_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
_ENCODER_RUN_ID_RE = re.compile(r"[0-9a-f]{8}")
_GIT_SHA_RE = re.compile(r"[0-9a-f]{7,64}")
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_MODULE_PATH_RE = re.compile(r"[a-z]{2}(?:-[a-z0-9]+)*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)+")
_ORIGIN_SHA_FIELDS = ("encoder_commit", "engine_ref", "corpus_ref", "policy_repo_head")

# Machine-local paths, wherever they sit in a string. A path under a home
# root runs to the end of its line or quote, because a user folder may hold
# spaces; any other path stops at the first space or closing mark.
_PATH_ROOTS = (
    "users|home|root|opt|private|var|tmp|usr|etc|volumes|mnt|srv|library|"
    "applications|system|nix|data|workspace|github|run|media|app|__w"
)
_PATH_TAIL = r"""[^\s"'`<>|,;)\]}]*"""
_HOME_TAIL = r"""[^"'`<>|;\r\n]*"""
_LOCAL_PATH_RE = re.compile(
    "|".join(
        (
            # file: URLs and Windows drive or UNC paths
            rf"(?<![A-Za-z0-9])file:/+{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?=[^\\/\s\"']+[\\/]){_HOME_TAIL}",
            rf"\\\\[A-Za-z0-9._$-]+\\{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9._-])\\(?:users|home)\\{_HOME_TAIL}",
            # home folders; not a ``home`` segment inside a relative path or a URL
            rf"(?<![A-Za-z0-9._-])/(?:users|home)/{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9._/-])~[A-Za-z0-9._-]*/(?=[A-Za-z0-9._-]+/){_HOME_TAIL}",
            rf"\$\{{?HOME\b\}}?(?:/{_HOME_TAIL})?",
            # other system roots
            rf"(?<![A-Za-z0-9._~/-])/(?:{_PATH_ROOTS})/{_PATH_TAIL}",
            # any other absolute path of three segments or more
            rf"(?<![A-Za-z0-9._~/:§-])/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]{_PATH_TAIL}",
        )
    ),
    re.IGNORECASE,
)
# The final check looks for these even where the scrub pattern found no path.
_HOME_ROOT_RE = re.compile(
    r"(?<![A-Za-z0-9._-])[\\/](?:users|home)[\\/]", re.IGNORECASE
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}(?:@|%40)"
    r"(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}"
    r"|(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@localhost\b"
)
_AUTH_MATERIAL_RES = (
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    (
        "api_key",
        re.compile(
            # Supabase project keys. A bare ``sb`` prefix is not a key:
            # "sb_1383_..." and "sb-1383-..." are bill names.
            r"\bsb_(?:secret|publishable)[-_][A-Za-z0-9_-]+"
            r"|\b(?:sk|sbp|sess|ghp|gho|ghu|ghs|ghr|github_pat)"
            r"[-_][A-Za-z0-9_-]{20,}"
            r"|\bAKIA[0-9A-Z]{16}\b"
            r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"
        ),
    ),
    (
        "bearer",
        # The token must hold a digit or "=": "Basic Responsibilities" is prose.
        re.compile(
            r"(?i)\b(?:bearer|basic)\s+(?=[A-Za-z._~+/-]{0,400}[0-9=])"
            r"[A-Za-z0-9._~+/=-]{16,}"
        ),
    ),
    ("token_field", re.compile(r"(?i)\b(?:access|refresh|id)_token\b")),
    (
        "credential_field",
        re.compile(
            r"(?i)(?:password|passwd|api[_-]?key|secret[_-]?key|client[_-]?secret)"
            r"[A-Za-z0-9_]{0,40}[\"']?\s*[=:]\s*(?!(?:true|false|null|none)\b)\S"
        ),
    ),
    ("url_credential", re.compile(r"://[^/\s:@]+:[^@/\s]+@")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_MIN_SENSITIVE_TOKEN_LENGTH = 4

PATH_PLACEHOLDER = "<local-path>"
EMAIL_PLACEHOLDER = "<email>"


class RunFolderError(ValueError):
    """A run folder that cannot be read as a finished local batch run."""


class UnreadableEncoderRecord(ValueError):
    """An encoder database row that the encoder's row parser rejects."""


# ``run_state.status`` values of a run that may still write its folder.
IN_FLIGHT_STATES = frozenset({"running", "in_progress", "starting", "pending"})


@dataclasses.dataclass
class SyncPlan:
    """The rows one invocation would write, and what it left out and why."""

    rows: list[dict] = dataclasses.field(default_factory=list)
    skipped: Counter = dataclasses.field(default_factory=Counter)
    scrubbed: Counter = dataclasses.field(default_factory=Counter)
    runs: dict[str, dict[str, int]] = dataclasses.field(default_factory=dict)
    refusals: list[dict] = dataclasses.field(default_factory=list)

    def summary(self) -> dict:
        return {
            "tables": {TABLE: len(self.rows)},
            "rows_by_run": {name: counts["rows"] for name, counts in self.runs.items()},
            "attempts_by_run": {
                name: counts["attempts"] for name, counts in self.runs.items()
            },
            "skipped": dict(sorted(self.skipped.items())),
            "scrubbed": dict(sorted(self.scrubbed.items())),
            "privacy_refusals": self.refusals,
        }


# -- reading the run folder ---------------------------------------------------


def run_state(run_dir: Path) -> Optional[str]:
    """``run_state.status`` of the folder's ``summary.json``, or None."""
    try:
        summary = json.loads((run_dir / "summary.json").read_text())
    except (OSError, ValueError):
        return None
    state = summary.get("run_state") if isinstance(summary, dict) else None
    status = state.get("status") if isinstance(state, dict) else None
    return status if isinstance(status, str) and status else None


def read_attempts(run_dir: Path) -> Iterator[dict]:
    """The attempt objects of ``results.jsonl``; a malformed line is an error."""
    path = run_dir / "results.jsonl"
    try:
        lines = path.read_text().splitlines()
    except OSError as error:
        raise RunFolderError(f"cannot read results.jsonl: {error.strerror}") from None
    except UnicodeDecodeError:
        raise RunFolderError("results.jsonl is not UTF-8 text") from None
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise RunFolderError(f"results.jsonl line {number} is not JSON") from None
        if not isinstance(row, dict):
            raise RunFolderError(f"results.jsonl line {number} is not an object")
        yield row


def attempt_db_path(run_dir: Path, attempt: dict) -> Path:
    """The encoder database of an attempt, from the folder layout only.

    The absolute ``worker_db`` path an attempt records is not used: the
    folder may have moved, and the layout fixes the place.
    """
    worker = attempt.get("worker")
    if isinstance(worker, int) and not isinstance(worker, bool) and worker > 0:
        return run_dir / "workers" / f"w{worker}" / "encodings.db"
    return run_dir / "encodings.db"


def load_encoder_run(db_path: Path, run_id: str) -> Optional[EncodingRun]:
    """One ``EncodingRun`` of an encoder database, read without touching it.

    ``EncodingDB(db_path)`` creates and migrates its file, so the row is read
    through an immutable read-only connection and parsed by the same row
    parser, on an instance that never opened the database.
    """
    if not db_path.is_file():
        return None
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?immutable=1", uri=True)
    try:
        available = {
            row[1] for row in connection.execute("PRAGMA table_info(encoding_runs)")
        }
        columns = ", ".join(
            name if name in available else f"NULL AS {name}" for name in RUN_COLUMNS
        )
        row = connection.execute(
            f"SELECT {columns} FROM encoding_runs WHERE id = ?", (run_id,)
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        connection.close()
    if row is None:
        return None
    parser = EncodingDB.__new__(EncodingDB)
    try:
        return parser._row_to_run(row)
    except Exception:
        # A row the encoder's own parser cannot read (malformed JSON, a
        # missing time): one such row must not stop the other attempts.
        raise UnreadableEncoderRecord from None


def has_pending_journal(db_path: Path) -> bool:
    """Whether a write-ahead log or rollback journal sits next to the database.

    The immutable read ignores both, so the database file alone may be stale
    or torn while one of them holds data.
    """
    for suffix in ("-wal", "-journal"):
        try:
            if db_path.with_name(db_path.name + suffix).stat().st_size > 0:
                return True
        except OSError:
            continue
    return False


# -- building one row ---------------------------------------------------------


def local_row_id(run_name: str, citation: str, encoder_run_id: str) -> str:
    """The stable remote id of one local attempt.

    The encoder's own id is eight hex characters, the same space hosted rows
    use. The prefix keeps a local row from ever replacing a hosted row, and
    the hash keeps two batches that drew the same eight characters apart.
    """
    digest = hashlib.sha256(f"{run_name}\0{citation}".encode()).hexdigest()[:8]
    return f"{LOCAL_RUN_ID_PREFIX}{encoder_run_id}-{digest}"


def _utc_datetime(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def attempt_finished_at(run: EncodingRun, attempt: dict) -> Optional[datetime]:
    """When the attempt ended, in UTC.

    The encoder database stores a wall-clock timestamp without a zone, which
    on a workstation is local time; the remote column is ``timestamptz`` and
    would read it as UTC. The encode loop's own ``finished_at`` and the
    runner's ``ended_utc`` both carry a zone.
    """
    outcome = run.outcome if isinstance(run.outcome, dict) else {}
    timing = outcome.get("encode_loop_timing")
    loop_finished = timing.get("finished_at") if isinstance(timing, dict) else None
    return _utc_datetime(loop_finished) or _utc_datetime(attempt.get("ended_utc"))


def portable_file_path(model: str, target_path: object) -> Optional[str]:
    """A machine-independent ``file_path`` for a local row, or None.

    Shaped ``local-batch/generated/target/<model>/<repo path>`` so a reader
    that takes the module path after ``/generated/<lane>/<model>/`` finds the
    target module, while the value can never equal a repository path.
    """
    if not isinstance(target_path, str) or not _MODULE_PATH_RE.fullmatch(target_path):
        return None
    if ".." in target_path.split("/") or not target_path.endswith((".yaml", ".yml")):
        return None
    model_part = model if _TOKEN_RE.fullmatch(model or "") else "model"
    return f"local-batch/generated/target/{model_part}/{target_path}"


def origin_record(run_name: str, encoder_run_id: str, attempt: dict) -> dict:
    """``outcome.local_batch``: which batch and attempt a row came from."""
    record: dict[str, Any] = {
        "schema": ORIGIN_SCHEMA,
        "run_name": run_name,
        "encoder_run_id": encoder_run_id,
    }
    for name in ("attempt", "worker"):
        value = attempt.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            record[name] = value
    runner_outcome = attempt.get("outcome")
    if isinstance(runner_outcome, str) and _TOKEN_RE.fullmatch(runner_outcome):
        record["runner_outcome"] = runner_outcome
    for name in _ORIGIN_SHA_FIELDS:
        value = attempt.get(name)
        if isinstance(value, str) and _GIT_SHA_RE.fullmatch(value):
            record[name] = value
    return record


def build_row(
    run_name: str, attempt: dict, run: EncodingRun, *, synced_at: datetime
) -> Optional[dict]:
    """The remote row of one attempt, before scrubbing.

    None without a UTC time, and None for a local replacement trial, which is
    never a production run.
    """
    if is_replacement_trial_run(run):
        return None
    finished_at = attempt_finished_at(run, attempt)
    if finished_at is None:
        return None
    portable = dataclasses.replace(
        run,
        timestamp=finished_at,
        file_path=portable_file_path(run.agent_model, attempt.get("target_path")) or "",
        source_text=None,
        rulespec_content="",
        session_id=None,
    )
    row = encoding_run_payload(portable, LOCAL_BATCH_DATA_SOURCE)
    for column in OMITTED_COLUMNS:
        row.pop(column, None)
    row["id"] = local_row_id(run_name, run.citation, run.id)
    row["file_path"] = row["file_path"] or None
    row["synced_at"] = synced_at.astimezone(timezone.utc).isoformat()
    row["outcome"] = {
        **(row.get("outcome") or {}),
        ORIGIN_KEY: origin_record(run_name, run.id, attempt),
    }
    return row


# -- privacy ------------------------------------------------------------------


def machine_sensitive_tokens() -> frozenset[str]:
    """This machine's user and host names, for the final check of each row."""
    tokens: set[str] = set()
    for name in ("USER", "LOGNAME", "USERNAME"):
        tokens.add(os.environ.get(name, ""))
    try:
        tokens.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    try:
        tokens.add(Path.home().name)
    except (RuntimeError, OSError):
        pass
    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = ""
    tokens.update({hostname, hostname.split(".")[0]})
    return frozenset(
        token for token in tokens if len(token) >= _MIN_SENSITIVE_TOKEN_LENGTH
    )


def _scrub_text(text: str, counts: Counter) -> str:
    text, paths = _LOCAL_PATH_RE.subn(PATH_PLACEHOLDER, text)
    text, emails = _EMAIL_RE.subn(EMAIL_PLACEHOLDER, text)
    if paths:
        counts["local_path"] += paths
    if emails:
        counts["email"] += emails
    return text


def scrub(value: Any, counts: Counter) -> Any:
    """``value`` with machine-local paths and e-mail addresses replaced.

    Walks every string, dictionary keys included. Counts the replacements in
    ``counts``.
    """
    if isinstance(value, str):
        return _scrub_text(value, counts)
    if isinstance(value, dict):
        return {
            (_scrub_text(key, counts) if isinstance(key, str) else key): scrub(
                item, counts
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [scrub(item, counts) for item in value]
    return value


def privacy_violations(row: dict, sensitive_tokens: Iterable[str]) -> list[str]:
    """Why a scrubbed row must still not be sent; empty when it may be.

    Names the kind of each finding only, never the text that matched.
    """
    text = json.dumps(row, ensure_ascii=False, sort_keys=True)
    found: list[str] = []
    if _LOCAL_PATH_RE.search(text) or _HOME_ROOT_RE.search(text):
        found.append("local_path")
    if _EMAIL_RE.search(text):
        found.append("email")
    folded = text.casefold()
    for token in sensitive_tokens:
        if len(token) >= _MIN_SENSITIVE_TOKEN_LENGTH and token.casefold() in folded:
            found.append("machine_identity")
            break
    found.extend(auth_material_kinds(text))
    return found


def auth_material_kinds(text: str) -> list[str]:
    """The kinds of auth-shaped text in ``text``, as ``auth_material:<kind>``."""
    return [
        f"auth_material:{kind}"
        for kind, pattern in _AUTH_MATERIAL_RES
        if pattern.search(text)
    ]


# -- planning and writing -----------------------------------------------------


def run_folder_name(run_dir: Path) -> str:
    """The batch name: the folder's own name when it is a plain token."""
    name = run_dir.name
    if _RUN_NAME_RE.fullmatch(name):
        return name
    return "run-" + hashlib.sha256(name.encode()).hexdigest()[:8]


def plan_sync(
    run_dirs: Iterable[Path],
    *,
    synced_at: Optional[datetime] = None,
    sensitive_tokens: Optional[Iterable[str]] = None,
) -> SyncPlan:
    """Read the run folders and build every row; sends nothing."""
    synced_at = synced_at or datetime.now(timezone.utc)
    tokens = frozenset(
        machine_sensitive_tokens() if sensitive_tokens is None else sensitive_tokens
    )
    plan = SyncPlan()
    seen_ids: set[str] = set()
    seen_dirs: set[Path] = set()
    for run_dir in run_dirs:
        # Resolved, so the batch name (and with it every row id) does not
        # depend on how the folder was spelled on the command line.
        run_dir = Path(run_dir).resolve()
        if run_dir in seen_dirs:
            plan.skipped["duplicate_run_folder"] += 1
            continue
        seen_dirs.add(run_dir)
        if not run_dir.is_dir():
            raise RunFolderError("a run folder does not exist or is not a folder")
        run_name = run_folder_name(run_dir)
        if run_name in plan.runs:
            raise RunFolderError(
                f"two run folders share the name {run_name}; sync them one at a time"
            )
        counts = plan.runs.setdefault(run_name, {"attempts": 0, "rows": 0})
        status = run_state(run_dir)
        if status is None:
            plan.skipped["run_without_summary"] += 1
            continue
        if status.casefold() in IN_FLIGHT_STATES:
            plan.skipped["run_not_finished"] += 1
            continue
        for attempt in read_attempts(run_dir):
            counts["attempts"] += 1
            citation = attempt.get("citation")
            encoder_run_id = attempt.get("run_id")
            if encoder_run_id is None or encoder_run_id == "":
                # The attempt ended before the encoder logged a run.
                plan.skipped["attempt_without_encoder_record"] += 1
                continue
            if not isinstance(encoder_run_id, str) or not _ENCODER_RUN_ID_RE.fullmatch(
                encoder_run_id
            ):
                plan.skipped["attempt_with_malformed_run_id"] += 1
                continue
            db_path = attempt_db_path(run_dir, attempt)
            if has_pending_journal(db_path):
                plan.skipped["encoder_db_has_journal"] += 1
                continue
            try:
                run = load_encoder_run(db_path, encoder_run_id)
            except UnreadableEncoderRecord:
                plan.skipped["encoder_record_unreadable"] += 1
                continue
            if run is None:
                plan.skipped["encoder_record_not_found"] += 1
                continue
            if not isinstance(citation, str) or run.citation != citation:
                plan.skipped["citation_mismatch"] += 1
                continue
            if is_replacement_trial_run(run):
                # A local replacement trial is never a production run.
                plan.skipped["replacement_trial"] += 1
                continue
            row = build_row(run_name, attempt, run, synced_at=synced_at)
            if row is None:
                plan.skipped["attempt_without_utc_time"] += 1
                continue
            if row["id"] in seen_ids:
                plan.skipped["duplicate_attempt"] += 1
                continue
            # Before the scrub too: it can replace half of a credential (the
            # ``password@host`` of a connection URL reads as an address).
            raw_auth = auth_material_kinds(
                json.dumps(row, ensure_ascii=False, sort_keys=True)
            )
            row = scrub(row, plan.scrubbed)
            violations = [*raw_auth, *privacy_violations(row, tokens)]
            if violations:
                plan.skipped["refused_privacy"] += 1
                plan.refusals.append(
                    {"id": row["id"], "kinds": sorted(set(violations))}
                )
                continue
            seen_ids.add(row["id"])
            plan.rows.append(row)
            counts["rows"] += 1
    return plan


def write_rows(plan: SyncPlan, client: Any) -> dict[str, int]:
    """Upsert the plan's rows through ``client``; counts written and failed."""
    stats = {"written": 0, "failed": 0}
    # The shared upsert reports a failure with print(); keep stdout for the
    # summary line.
    with contextlib.redirect_stdout(sys.stderr):
        for row in plan.rows:
            if upsert_encoding_run_payload(client, row):
                stats["written"] += 1
            else:
                stats["failed"] += 1
    return stats


def main(argv: Optional[list[str]] = None, *, stdout: Optional[TextIO] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m axiom_encode.local_run_sync",
        description=(
            "Sync finished local batch run folders to encodings.encoding_runs "
            "as data_source=local_batch rows."
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the rows and a summary; no network, no credential",
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help=(
            "Upsert the rows; needs AXIOM_ENCODE_SUPABASE_URL and "
            "AXIOM_ENCODE_SUPABASE_SECRET_KEY in the environment"
        ),
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="With --dry-run: print the summary line without the rows",
    )
    parser.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_FOLDER")
    args = parser.parse_args(argv)
    out = stdout or sys.stdout

    client = None
    if args.write:
        # Before the long read, and without a traceback: a missing credential
        # is the common first-run mistake.
        try:
            client = get_supabase_client()
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

    try:
        plan = plan_sync(args.run_dirs)
    except RunFolderError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    summary = {"mode": "dry-run" if args.dry_run else "write", **plan.summary()}
    if args.dry_run:
        if not args.summary_only:
            for row in plan.rows:
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=out)
        print(json.dumps({"summary": summary}, sort_keys=True), file=out)
        return 1 if plan.refusals else 0

    summary.update(write_rows(plan, client))
    print(json.dumps({"summary": summary}, sort_keys=True), file=out)
    return 1 if plan.refusals or summary["failed"] else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
