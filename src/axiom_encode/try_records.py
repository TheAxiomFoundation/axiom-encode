"""What a failed encode try said and wrote, kept on this machine.

``encode`` can run several tries. A later try writes to the path of the
earlier one, and an earlier try that only untyped validator messages rejected
kept at most the first of them. For each failed try this module

- builds ``untyped_messages``: the validator messages that carry no check id,
  bounded like the typed document (:mod:`axiom_encode.checks`), with counts of
  everything the bounds left out;
- keeps the exact module and companion test bytes under
  ``<output>/_rejected_tries/<run key>/try-<n>/`` and describes them in
  ``rejected_files`` with a SHA-256 per file;
- prints the try's messages in the encode log.

Record keeping only. Nothing here returns a value that a verdict, a retry or
an apply reads, and no error leaves this module: a failure is written into the
record (``status: failed``) and the encode goes on.

Both records stay on this machine, in the local run database and in the output
folder. A validator message can quote source text that is not public, so the
Supabase row (``supabase_sync.encoding_run_payload``), the run log and the
live-run row do not carry them. Anyone can read a GitHub Actions log, so
:func:`print_try_messages` prints text there only for a typed message that the
try's public row carries as well. Older fields and lines can still carry parts
of the same messages: ``docs/validator-checks.md`` lists them.

A kept file is named ``<original name>.rejected``. No walker that looks for
modules, companion tests or manifests (``*.yaml``, ``*.test.yaml``,
``*.json``) can match it, and the failure bundle that
``targeted-signed-reencode.yml`` uploads from the output folder copies only
``.json``, ``.log``, ``.txt``, ``.yaml`` and ``.yml`` files.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import sys
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checks import (
    MAX_RECORDED_ISSUES,
    MAX_RECORDED_ISSUES_JSON_BYTES,
    MAX_RECORDED_MESSAGE_CHARS,
    ValidationIssue,
    issue_record,
    neutral_text,
)
from .corpus_resolver import read_bounded_regular_file
from .harness.encoding_db import EncodingDB, EncodingRun
from .harness.evals import (
    _open_secure_eval_parent,
    _rulespec_test_path,
    _secure_atomic_eval_write,
    classify_validation_issue,
)

UNTYPED_MESSAGES_SCHEMA = "axiom-encode/try-untyped-messages/v1"
REJECTED_FILES_SCHEMA = "axiom-encode/try-rejected-files/v1"
REJECTED_TRIES_DIRECTORY = "_rejected_tries"
REJECTED_FILE_SUFFIX = ".rejected"
#: The largest generated file the encoder itself accepts as an artifact.
MAX_KEPT_FILE_BYTES = 32 * 1024 * 1024

#: ``(gate, messages)`` pairs, as ``checks.typed_issue_document`` takes them.
IssueGroups = Iterable[tuple[str | None, Iterable[Any]]]


def _digest(message: str) -> str:
    """``checks.message_digest``, defined for a lone surrogate as well."""
    return hashlib.sha256(message.encode("utf-8", "surrogatepass")).hexdigest()


def _json_bytes(value: Any) -> int:
    text = json.dumps(value, ensure_ascii=False)
    return len(text.encode("utf-8", "surrogatepass"))


def untyped_messages_document(labeled_issues: IssueGroups) -> dict[str, Any]:
    """The bounded record of a try's untyped messages; never raises."""
    try:
        return _untyped_messages_document(labeled_issues)
    except Exception as exc:  # noqa: BLE001 - record keeping never fails an encode
        return {
            "schema": UNTYPED_MESSAGES_SCHEMA,
            "status": "failed",
            "error": type(exc).__name__,
        }


def _untyped_messages_document(labeled_issues: IssueGroups) -> dict[str, Any]:
    """The first distinct untyped messages, in gate order, that fit the bounds.

    ``truncated`` counts the messages left out whole. A cut message says how
    many characters are missing and carries the digest of its full text.
    """
    distinct: dict[str, str | None] = {}
    for gate, issues in labeled_issues:
        for issue in issues or ():
            if not isinstance(issue, ValidationIssue):
                distinct.setdefault(str(issue), gate)
    messages: list[dict[str, Any]] = []
    document: dict[str, Any] = {
        "schema": UNTYPED_MESSAGES_SCHEMA,
        "status": "kept",
        "total": len(distinct),
        "truncated": len(distinct),
        "messages": messages,
    }
    size = _json_bytes(document)
    for message, gate in list(distinct.items())[:MAX_RECORDED_ISSUES]:
        record = _untyped_message_record(gate, message)
        size += _json_bytes(record) + 2
        if size > MAX_RECORDED_ISSUES_JSON_BYTES:
            break
        messages.append(record)
    document["truncated"] -= len(messages)
    return document


def _untyped_message_record(gate: str | None, message: str) -> dict[str, Any]:
    """The fields that ``checks.issue_record`` can fill for an untyped message.

    The record is built from the cut text: ``issue_record`` copies a leading
    ``[tag]`` whole, and ``checks.message_digest`` refuses a lone surrogate.
    Only the class of a cut message is read from the full text, as there.
    """
    shown = message[:MAX_RECORDED_MESSAGE_CHARS]
    record = issue_record(shown, gate=gate)
    if len(message) > len(shown):
        record["kind"] = classify_validation_issue(message)
        record["message_truncated"] = len(message) - len(shown)
        record["message_sha256"] = _digest(message)
    return {name: value for name, value in record.items() if value is not None}


# -- the encode log --------------------------------------------------------------------


def _log_is_public() -> bool:
    """Whether stdout is a GitHub Actions log, which anyone can read.

    The signing supervisor hands ``GITHUB_ACTIONS`` to the encode it starts.
    """
    return os.environ.get("GITHUB_ACTIONS", "").strip().lower() == "true"


def _print_line(line: str) -> None:
    try:
        print(line)
    except UnicodeEncodeError:
        # A log that is not UTF-8, or a lone surrogate.
        encoding = getattr(sys.stdout, "encoding", None) or "ascii"
        print(line.encode(encoding, "backslashreplace").decode(encoding))


def _print_quietly(line: str) -> None:
    """Print a status line; a log that cannot take it changes nothing here."""
    with contextlib.suppress(Exception):
        print(line)


def _one_line(message: str) -> str:
    """The start of ``message`` as one line that no log reader can misread.

    ``neutral_text`` drops line breaks and control characters, so a message
    cannot forge another line. Three marks that log readers look for anywhere
    in a line are broken up: ``error=`` (an error channel for outer runners),
    ``try=`` (a phase time of the encode) and ``##[`` (a workflow command).
    """
    shown = message[:MAX_RECORDED_MESSAGE_CHARS]
    # The cut is reported below, so ``neutral_text`` itself must never cut.
    text = neutral_text(shown, 8 * MAX_RECORDED_MESSAGE_CHARS)
    text = re.sub(r"(?i)(error|try)=", r"\1 =", text).replace("##[", "## [")
    cut = len(message) - len(shown)
    return f"{text} (+{cut} characters not shown)" if cut else text


def print_try_messages(
    labeled_issues: IssueGroups, *, attempt: int, sent_messages: Iterable[Any] = ()
) -> None:
    """Print a failed try's messages, typed and untyped, within the same bounds.

    ``sent_messages`` are those whose typed records go to the public run row.
    A public log shows the text of no other message.
    """
    try:
        for line in _message_lines(
            labeled_issues, attempt=attempt, sent_messages=sent_messages
        ):
            _print_line(line)
        sys.stdout.flush()
    except Exception as exc:  # noqa: BLE001 - a log line never fails an encode
        _print_quietly(
            f"  validation_messages try={attempt} status=failed {type(exc).__name__}"
        )


def _message_lines(
    labeled_issues: IssueGroups, *, attempt: int, sent_messages: Iterable[Any]
) -> list[str]:
    distinct: dict[str, tuple[str | None, Any]] = {}
    for gate, issues in labeled_issues:
        for issue in issues or ():
            message = str(issue)
            known = distinct.get(message)
            if known is None or (
                isinstance(issue, ValidationIssue)
                and not isinstance(known[1], ValidationIssue)
            ):
                distinct[message] = (gate, issue)
    public = _log_is_public()
    sent = {str(message) for message in sent_messages or ()} if public else set()
    shown: list[str] = []
    size = 0
    for message, (gate, issue) in list(distinct.items())[:MAX_RECORDED_ISSUES]:
        typed = isinstance(issue, ValidationIssue)
        label = " ".join(
            neutral_text(part, 200)
            for part in (gate, issue.check if typed else None)
            if part
        )
        if public and not (typed and message in sent):
            text = (
                f"{'typed' if typed else 'untyped'} text withheld from this public log: "
                f"{len(message)} characters, sha256={_digest(message)}"
            )
        else:
            text = _one_line(message)
        line = (
            f"  validation_message try={attempt} {len(shown) + 1}/{len(distinct)} "
            f"[{label or 'validator'}] {text}"
        )
        size += len(line.encode("utf-8", "surrogatepass")) + 1
        if size > MAX_RECORDED_ISSUES_JSON_BYTES:
            break
        shown.append(line)
    return [
        f"  validation_messages try={attempt} total={len(distinct)} "
        f"shown={len(shown)} not_shown={len(distinct) - len(shown)}",
        *shown,
    ]


# -- the files -------------------------------------------------------------------------


class RejectedTryKeeper:
    """Keeps the failed tries of one encode run under its output folder.

    One keeper is one run: its folder name is a UTC time and 16 random hex
    digits, and it is created exclusively, so two runs into one output folder
    never share it.
    """

    def __init__(self, output_root: Any) -> None:
        self._output_root = output_root
        self._run_key: str | None = None

    def keep(
        self,
        result: Any,
        *,
        attempt: int,
        labeled_issues: IssueGroups,
        sent_messages: Iterable[Any] = (),
    ) -> dict[str, Any]:
        """Print the try's messages and keep its files; never raises.

        Call it before anything can replace the try's files. Returns the
        try's ``rejected_files`` record.
        """
        print_try_messages(labeled_issues, attempt=attempt, sent_messages=sent_messages)
        record = self.keep_files(result, attempt=attempt)
        directory = record["directory"]
        _print_quietly(
            f"  rejected_files try={attempt} status={record['status']}"
            + (f" directory={directory}" if directory is not None else "")
        )
        return record

    def keep_files(self, result: Any, *, attempt: int) -> dict[str, Any]:
        """Copy the try's module and companion test; describe what was kept."""
        record: dict[str, Any] = {
            "schema": REJECTED_FILES_SCHEMA,
            "status": "failed",
            "directory": None,
            "files": [],
        }
        try:
            self._keep_files(result, attempt=attempt, record=record)
        except Exception as exc:  # noqa: BLE001 - never fails an encode
            record["status"] = "failed"
            record["error"] = _reason(exc)
        return record

    def _keep_files(self, result: Any, *, attempt: int, record: dict[str, Any]) -> None:
        raw_output = str(getattr(result, "output_file", "") or "")
        if not raw_output:
            record["status"] = "no_files"
            return
        root, module = self._locate(raw_output)
        sources = (("module", module), ("companion_test", _rulespec_test_path(module)))
        if not any(os.path.lexists(root / source) for _role, source in sources):
            record["status"] = "no_files"
            return
        directory: Path | None = None
        failed = False
        for role, source in sources:
            entry: dict[str, Any] = {"role": role, "source": source.as_posix()}
            record["files"].append(entry)
            if not os.path.lexists(root / source):
                entry["missing"] = True
                continue
            try:
                raw = read_bounded_regular_file(
                    root,
                    root / source,
                    label=f"rejected {role}",
                    max_bytes=MAX_KEPT_FILE_BYTES,
                )
                if directory is None:
                    directory = self._try_directory(root, attempt)
                    record["directory"] = directory.as_posix()
                name = source.name + REJECTED_FILE_SUFFIX
                _secure_atomic_eval_write(root, directory / name, raw)
            except Exception as exc:  # noqa: BLE001 - the other file is still kept
                failed = True
                entry["error"] = _reason(exc)
                continue
            entry.update(
                kept_as=name, sha256=hashlib.sha256(raw).hexdigest(), size=len(raw)
            )
        record["status"] = "failed" if failed else "kept"

    def _locate(self, raw_output: str) -> tuple[Path, Path]:
        """The real output folder, and the module's path inside it."""
        root = Path(self._output_root).resolve()
        module = Path(os.path.abspath(raw_output))
        for base in (root, Path(os.path.abspath(self._output_root))):
            if module.is_relative_to(base):
                return root, module.relative_to(base)
        raise ValueError(f"the module is outside the output folder: {module}")

    def _try_directory(self, root: Path, attempt: int) -> Path:
        """Create ``try-<n>`` in this run's own folder, relative to ``root``."""
        if self._run_key is None:
            key = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{secrets.token_hex(8)}"
            self._mkdir(root, Path(REJECTED_TRIES_DIRECTORY) / key)
            self._run_key = key
        directory = Path(REJECTED_TRIES_DIRECTORY) / self._run_key / f"try-{attempt}"
        self._mkdir(root, directory)
        return directory

    @staticmethod
    def _mkdir(root: Path, relative: Path) -> None:
        """Create one new folder; an existing one or a symlinked parent fails."""
        with _open_secure_eval_parent(root, relative, create=True) as (parent, name):
            os.mkdir(name, 0o755, dir_fd=parent)


def _reason(exc: BaseException) -> str:
    try:
        return f"{type(exc).__name__}: {neutral_text(exc, 300)}"
    except Exception:  # noqa: BLE001 - the type is enough
        return type(exc).__name__


# -- a run that was logged before its try was rejected ---------------------------------


def attach_rejected_try(
    run: EncodingRun,
    *,
    db_path: Path,
    labeled_issues: Sequence[tuple[str | None, Iterable[Any]]],
    rejected_files: dict[str, Any],
) -> None:
    """Add both records to the last try of a run that is already in the database.

    ``encode --no-escalation`` logs the run before the apply validators start.
    The try's verdict, errors and typed document stay as they were logged.
    """
    try:
        if not run.iterations:
            return
        run.iterations = [
            *run.iterations[:-1],
            replace(
                run.iterations[-1],
                untyped_messages=untyped_messages_document(labeled_issues),
                rejected_files=rejected_files,
            ),
        ]
        EncodingDB(db_path).update_run_iterations(run.id, run.iterations)
    except Exception as exc:  # noqa: BLE001 - record keeping never fails an encode
        _print_quietly(f"  rejected_try_record=failed:{type(exc).__name__}")
