"""Reviewed rows of the unit classification, and what they prove.

:mod:`axiom_encode.unit_classification` classifies a unit by its structure
alone. A judgment class needs a reviewed decision. This module reads those
decisions: rows with ``decided_by: review`` in the classification file of a
document, ``unit-classification/<document>.json`` in the jurisdiction
repository.

The one class that is open for decisions is
``agency_or_staff_procedure``: the text states only what an agency, or a
person for the agency, must or may do. No word test can prove that, in either
direction, so the proof is the row itself:

- it names one branch of one unit and holds the sha256 of the branch text as
  the source reader delimits it, of the unit text, and the corpus row version;
- at least two readers with high confidence, and every reader without
  exception, say that the text is a duty only. The readers had the unit, the
  sections that cite it and the rest of its part (``evidence.context``).

A row that differs in one character of text, or in the corpus version, proves
nothing. A malformed reviewed row makes the whole file unreadable: a reader
never uses the rest of such a file.

A row is never deleted. A decision that was wrong is withdrawn: the row stays
and ``withdrawn`` states the reason. So a module that was validated against
the row can still be found (:func:`module_row_issues`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from axiom_encode.unit_classification import EXCLUDED, SCHEMA

#: Top-level folder of a jurisdiction repository that holds the files.
CLASSIFICATION_ROOT = "unit-classification"
AGENCY_OR_STAFF_PROCEDURE = "agency_or_staff_procedure"
REVIEWED_CLASSES: tuple[str, ...] = (AGENCY_OR_STAFF_PROCEDURE,)
REVIEW = "review"
DUTY = "DUTY"
CONFIDENCES: tuple[str, ...] = ("high", "medium", "low")
#: Readers with high confidence that a row needs. Every other reader must
#: agree as well, whatever its confidence.
MINIMUM_HIGH_READERS = 2
MAX_FILE_BYTES = 16 * 1024 * 1024

_SHA256 = re.compile(r"[0-9a-f]{64}")
_DATE = re.compile(r"\d{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])")
_DOCUMENT = re.compile(r"[a-z]{2}(?:-[a-z0-9]+)*(?:/[A-Za-z0-9][A-Za-z0-9.:_–-]*)+")
_ROW_FIELDS = frozenset(
    {
        "citation_path",
        "branch",
        "source_sha256",
        "branch_sha256",
        "corpus_row_version",
        "status",
        "class",
        "reason",
        "decided_by",
        "evidence",
        "withdrawn",
    }
)
_EVIDENCE_FIELDS = frozenset({"packet_sha256", "context", "readers"})
_READER_FIELDS = frozenset({"model", "date", "verdict", "confidence"})


class ReviewedRowError(ValueError):
    """A classification file whose reviewed rows cannot be read."""


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ReviewedRow:
    citation_path: str
    branch: tuple[str, ...]
    source_sha256: str
    branch_sha256: str
    corpus_row_version: str
    unit_class: str
    withdrawn: str | None
    raw: Mapping[str, Any] = field(repr=False, compare=False, default_factory=dict)

    @property
    def key(self) -> tuple[str, tuple[str, ...], str]:
        """One decision for one text of one branch."""

        return self.citation_path, self.branch, self.branch_sha256


@dataclass(frozen=True)
class UnitDutyRows:
    """The duty rows that hold for one unit text of one corpus release."""

    citation_path: str
    branches: Mapping[tuple[str, ...], frozenset[str]]

    def proves(self, path: tuple[str, ...], branch_text: str) -> bool:
        """The exact branch, with exactly this text, is a reviewed duty."""

        return (
            bool(path)
            and bool(branch_text.strip())
            and text_sha256(branch_text) in self.branches.get(path, frozenset())
        )


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ReviewedRowError(f"{label} must be a non-empty trimmed string")
    return value


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ReviewedRowError(f"{label} must be a lowercase sha256")
    return value


def _fields(value: object, expected: frozenset[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ReviewedRowError(f"{label} must have exactly {sorted(expected)}")
    return value


def _check_evidence(value: object, label: str) -> None:
    evidence = _fields(value, _EVIDENCE_FIELDS, f"{label}.evidence")
    _digest(evidence["packet_sha256"], f"{label}.evidence.packet_sha256")
    context = evidence["context"]
    if not isinstance(context, list) or not context:
        raise ReviewedRowError(
            f"{label}.evidence.context must name what the readers saw beside the unit"
        )
    for item in context:
        _text(item, f"{label}.evidence.context[]")
    readers = evidence["readers"]
    if not isinstance(readers, list):
        raise ReviewedRowError(f"{label}.evidence.readers must be a list")
    high = 0
    for index, item in enumerate(readers):
        name = f"{label}.evidence.readers[{index}]"
        reader = _fields(item, _READER_FIELDS, name)
        _text(reader["model"], f"{name}.model")
        if (
            not isinstance(reader["date"], str)
            or _DATE.fullmatch(reader["date"]) is None
        ):
            raise ReviewedRowError(f"{name}.date must be YYYY-MM-DD")
        if reader["verdict"] != DUTY:
            raise ReviewedRowError(
                f"{name} does not say {DUTY}: a disputed text has no row"
            )
        if reader["confidence"] not in CONFIDENCES:
            raise ReviewedRowError(f"{name}.confidence is unknown")
        high += reader["confidence"] == "high"
    if high < MINIMUM_HIGH_READERS:
        raise ReviewedRowError(
            f"{label} needs {MINIMUM_HIGH_READERS} readers with high confidence, "
            f"it has {high}"
        )


def _parse_row(value: object, *, document: str, label: str) -> ReviewedRow:
    row = _fields(value, _ROW_FIELDS, label)
    citation = _text(row["citation_path"], f"{label}.citation_path")
    if citation != document and not citation.startswith(f"{document}/"):
        raise ReviewedRowError(f"{label}.citation_path is outside {document}")
    branch = row["branch"]
    if not isinstance(branch, str):
        raise ReviewedRowError(f"{label}.branch must be a string")
    path = tuple(branch.split("/")) if branch else ()
    if any(not part or part != part.strip().lower() for part in path):
        raise ReviewedRowError(f"{label}.branch is malformed")
    source = _digest(row["source_sha256"], f"{label}.source_sha256")
    digest = _digest(row["branch_sha256"], f"{label}.branch_sha256")
    if not path and digest != source:
        raise ReviewedRowError(f"{label} is a whole-unit row with another text hash")
    if row["status"] != EXCLUDED or row["class"] not in REVIEWED_CLASSES:
        raise ReviewedRowError(
            f"{label} must be {EXCLUDED} with a class of {list(REVIEWED_CLASSES)}"
        )
    _text(row["reason"], f"{label}.reason")
    withdrawn = row["withdrawn"]
    if withdrawn is not None:
        _text(withdrawn, f"{label}.withdrawn")
    _check_evidence(row["evidence"], label)
    return ReviewedRow(
        citation,
        path,
        source,
        digest,
        _text(row["corpus_row_version"], f"{label}.corpus_row_version"),
        row["class"],
        withdrawn,
        row,
    )


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ReviewedRowError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def parse_classification_file(raw: bytes, *, document: str) -> tuple[ReviewedRow, ...]:
    """The reviewed rows of one classification file.

    Records of the structural classifier (``decided_by`` is not ``review``)
    are not read here: they state no reviewed decision.
    """

    if len(raw) > MAX_FILE_BYTES:
        raise ReviewedRowError("the classification file is too large")
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ReviewedRowError(
            f"the classification file is not JSON in UTF-8: {exc}"
        ) from exc
    if not isinstance(payload, dict) or payload.get("schema") != SCHEMA:
        raise ReviewedRowError(f"the classification file must have schema {SCHEMA}")
    if payload.get("document") != document:
        raise ReviewedRowError(f"the classification file must name {document}")
    units = payload.get("units")
    if not isinstance(units, list):
        raise ReviewedRowError("units must be a list")
    rows: list[ReviewedRow] = []
    seen: set[tuple[str, tuple[str, ...], str]] = set()
    for index, item in enumerate(units):
        label = f"units[{index}]"
        if not isinstance(item, dict):
            raise ReviewedRowError(f"{label} must be a mapping")
        if item.get("decided_by") != REVIEW:
            continue
        row = _parse_row(item, document=document, label=label)
        if row.key in seen:
            raise ReviewedRowError(f"{label} repeats the row of the same branch text")
        seen.add(row.key)
        rows.append(row)
    return tuple(rows)


# -- files ----------------------------------------------------------------------


def classification_document(relative: str) -> str | None:
    """The document of a classification file path, ``None`` for another path."""

    parts = PurePosixPath(relative).parts
    if (
        len(parts) < 3
        or parts[0] != CLASSIFICATION_ROOT
        or PurePosixPath(relative).as_posix() != relative
        or not relative.endswith(".json")
    ):
        return None
    document = "/".join(parts[1:]).removesuffix(".json")
    return document if _DOCUMENT.fullmatch(document) else None


def classification_paths(citation_path: str) -> tuple[str, ...]:
    """Every file that may hold a row of this unit, the widest document first."""

    parts = citation_path.split("/")
    return tuple(
        f"{CLASSIFICATION_ROOT}/{'/'.join(parts[:length])}.json"
        for length in range(2, len(parts) + 1)
        if _DOCUMENT.fullmatch("/".join(parts[:length]))
    )


def _read_plain(root: Path, relative: str) -> bytes | None:
    """The bytes of a regular file under ``root``; no component is a link."""

    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink():
            raise ReviewedRowError(f"{relative} goes through a symbolic link")
    if not current.exists():
        return None
    if not current.is_file():
        raise ReviewedRowError(f"{relative} is not a regular file")
    return current.read_bytes()


def unit_rows(
    files: Mapping[str, bytes], citation_path: str
) -> tuple[ReviewedRow, ...]:
    """The rows of one unit from the files that may hold it.

    Two files with rows of one unit are refused: a unit belongs to one
    document.
    """

    found: list[tuple[str, tuple[ReviewedRow, ...]]] = []
    for relative in classification_paths(citation_path):
        raw = files.get(relative)
        if raw is None:
            continue
        document = classification_document(relative)
        rows = tuple(
            row
            for row in parse_classification_file(raw, document=document or "")
            if row.citation_path == citation_path
        )
        if rows:
            found.append((relative, rows))
    if len(found) > 1:
        raise ReviewedRowError(
            f"{citation_path} has rows in {[relative for relative, _ in found]}"
        )
    return found[0][1] if found else ()


def load_unit_duty_rows(
    checkout_root: Path,
    citation_path: str,
    *,
    source_sha256: str,
    corpus_row_version: str,
) -> UnitDutyRows | None:
    """The duty rows of a checkout that bind this text and corpus version."""

    files = {
        relative: raw
        for relative in classification_paths(citation_path)
        if (raw := _read_plain(checkout_root, relative)) is not None
    }
    branches: dict[tuple[str, ...], set[str]] = {}
    for row in unit_rows(files, citation_path):
        if (
            row.withdrawn is None
            and row.unit_class == AGENCY_OR_STAFF_PROCEDURE
            and row.source_sha256 == source_sha256
            and row.corpus_row_version == corpus_row_version
        ):
            branches.setdefault(row.branch, set()).add(row.branch_sha256)
    if not branches:
        return None
    return UnitDutyRows(
        citation_path, {path: frozenset(found) for path, found in branches.items()}
    )


# -- guard ----------------------------------------------------------------------


def _decision(row: ReviewedRow) -> str:
    return json.dumps(
        {key: value for key, value in row.raw.items() if key != "withdrawn"},
        sort_keys=True,
    )


def classification_change_issues(
    relative: str, base: bytes | None, head: bytes | None
) -> list[str]:
    """A change may add a row or withdraw one; it may not delete or edit one."""

    document = classification_document(relative)
    if document is None:
        return [f"{relative}: not the path of a classification file"]
    try:
        before = parse_classification_file(base, document=document) if base else ()
    except ReviewedRowError:
        # The base file was already unusable; only the new state is judged.
        before = ()
    if head is None:
        return [f"{relative}: a file with reviewed rows is not deleted"] * bool(before)
    try:
        after = {
            row.key: row for row in parse_classification_file(head, document=document)
        }
    except ReviewedRowError as exc:
        return [f"{relative}: {exc}"]
    issues = []
    for row in before:
        now = after.get(row.key)
        branch = "/".join(row.branch) or "<whole unit>"
        if now is None:
            issues.append(
                f"{relative}: the row of {row.citation_path} branch {branch} was "
                "deleted; withdraw it instead"
            )
        elif _decision(now) != _decision(row):
            issues.append(
                f"{relative}: the row of {row.citation_path} branch {branch} was "
                "edited; withdraw it and add a row for the new text"
            )
        elif row.withdrawn is not None and now.withdrawn != row.withdrawn:
            issues.append(
                f"{relative}: the withdrawal of {row.citation_path} branch {branch} "
                "was changed; a withdrawn decision stays withdrawn"
            )
    return issues


def module_row_issues(
    module: str,
    *,
    citation_path: str,
    deferred_branches: Iterable[tuple[str, ...]],
    base_files: Mapping[str, bytes],
    changed_paths: Sequence[str],
) -> list[str]:
    """Issues of one new or changed module with the rows at the protected base.

    - A change that touches a classification file of the module's document may
      not bring the module as well: the rows are reviewed before their use.
    - A deferral of a branch whose only decisions are withdrawn is refused,
      also when the module was signed before the withdrawal.
    """

    paths = classification_paths(citation_path)
    own = sorted(set(paths) & set(changed_paths))
    if own:
        return [
            f"{module}: the same change edits {own[0]}; land the classification "
            "rows first, then the module that uses them"
        ]
    try:
        rows = unit_rows(base_files, citation_path)
    except ReviewedRowError as exc:
        return [f"{module}: {exc}"]
    states: dict[tuple[str, ...], list[str | None]] = {}
    for row in rows:
        states.setdefault(row.branch, []).append(row.withdrawn)
    return [
        f"{module}: the reviewed duty row of branch {'/'.join(branch)} was "
        f"withdrawn: {states[branch][-1]}"
        for branch in dict.fromkeys(deferred_branches)
        if branch in states and None not in states[branch]
    ]
