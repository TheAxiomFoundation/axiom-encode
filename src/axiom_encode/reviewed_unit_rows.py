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
nothing. After a new corpus version the same decision needs a new row; the old
row stays. A malformed reviewed row makes the whole file unreadable: a reader
never uses the rest of such a file.

A row is never deleted. A decision that was wrong is withdrawn: the row stays
and ``withdrawn`` states the reason. The withdrawal is for the text: every row
of that branch text is withdrawn with it. The resolver can cut a paragraph out
of a stored section, so one text has a name in the section and one in the
slice; a withdrawal under either name counts for both. This holds where the
source reader delimits the same text in both. A slice branch can also be a wider
text that contains a withdrawn one: its row is a new decision on that wider
text, so its readers must see the withdrawn rows of the units above and below.
A module that was validated against a withdrawn row can still be found
(:func:`module_row_issues`).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

from yaml import YAMLError

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.corpus_resolver import require_canonical_corpus_citation_path
from axiom_encode.unit_classification import EXCLUDED, SCHEMA

#: Top-level folder of a jurisdiction repository that holds the files.
CLASSIFICATION_ROOT = "unit-classification"
AGENCY_OR_STAFF_PROCEDURE = "agency_or_staff_procedure"
REVIEWED_CLASSES: tuple[str, ...] = (AGENCY_OR_STAFF_PROCEDURE,)
REVIEW = "review"
#: Values of ``decided_by`` that the structural classifier writes.
STRUCTURAL_DECISIONS: tuple[str | None, ...] = ("structure", None)
DUTY = "DUTY"
CONFIDENCES: tuple[str, ...] = ("high", "medium", "low")
#: Readers with high confidence that a row needs. Every other reader must
#: agree as well, whatever its confidence.
MINIMUM_HIGH_READERS = 2
MAX_FILE_BYTES = 16 * 1024 * 1024

_SHA256 = re.compile(r"[0-9a-f]{64}")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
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


CHECK_CHANGE = declare_check(
    "reviewed-unit-rows:change",
    title="Reviewed unit row deleted, edited or malformed",
    requires=(
        "A change to `unit-classification/` keeps every reviewed row of the "
        "base: it adds rows, or it withdraws the rows of a text. Each file can "
        "be read, and a unit has its rows in one file."
    ),
    why=(
        "A signed module does not name the rows that it was validated against. "
        "A deleted or edited row would hide that its deferral lost its proof."
    ),
    fix=(
        "Restore the row. To correct a wrong decision set `withdrawn` to the "
        "reason in every row of that branch text; for a new text or corpus "
        "version add a new row."
    ),
    cause="infra",
    gate="guard-generated",
    site="axiom_encode/reviewed_unit_rows.py:classification_change_issues",
)
CHECK_MODULE = declare_check(
    "reviewed-unit-rows:module",
    title="Changed module relies on an unlanded or withdrawn reviewed row",
    requires=(
        "A changed module comes after the reviewed rows of its unit. After a "
        "withdrawal in the unit, each of its deferrals holds without that row."
    ),
    why=(
        "The row is the only proof that a deferred branch states no rule. A "
        "change that brings the module and its proof together, or a module "
        "that was signed before the withdrawal, has no reviewed proof."
    ),
    fix=(
        "Land the change of the classification rows first, then the module. For "
        "a withdrawn row encode the branch, or defer it for an exact missing "
        "dependency, and sign the module again."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/reviewed_unit_rows.py:module_row_issues",
)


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
    label: str = field(repr=False, compare=False, default="")
    raw: Mapping[str, Any] = field(repr=False, compare=False, default_factory=dict)

    @property
    def text_key(self) -> tuple[str, tuple[str, ...], str]:
        """The text that the decision is about."""

        return self.citation_path, self.branch, self.branch_sha256

    @property
    def key(self) -> tuple[str, tuple[str, ...], str, str, str]:
        """The text in one unit text of one corpus version."""

        return *self.text_key, self.source_sha256, self.corpus_row_version


@dataclass(frozen=True)
class UnitDutyRows:
    """The duty rows that hold for one unit text of one corpus release."""

    citation_path: str
    branches: Mapping[tuple[str, ...], frozenset[str]]
    #: Hashes of the unit's withdrawn texts, of every corpus version.
    withdrawn: frozenset[str] = frozenset()

    def proves(self, path: tuple[str, ...], branch_text: str) -> bool:
        """The exact branch, with exactly this text, is a reviewed duty."""

        return (
            bool(path)
            and bool(branch_text.strip())
            and text_sha256(branch_text) in self.branches.get(path, frozenset())
            and not self.withdraws(branch_text)
        )

    def withdraws(self, branch_text: str) -> bool:
        """The decision on this text was withdrawn, in any version or branch.

        A deferral covers the descendants of its branch as well, so a valid
        row of a parent does not cover a child with a withdrawn text.
        """

        return text_sha256(branch_text) in self.withdrawn


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ReviewedRowError(f"{label} must be a non-empty trimmed string")
    return value


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ReviewedRowError(f"{label} must be a lowercase sha256")
    return value


def _is_date(value: object) -> bool:
    if not isinstance(value, str) or _DATE.fullmatch(value) is None:
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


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
        if not _is_date(reader["date"]):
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
    try:
        # A row under another spelling would never be found.
        require_canonical_corpus_citation_path(citation)
    except (TypeError, ValueError) as exc:
        raise ReviewedRowError(f"{label}.citation_path: {exc}") from exc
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
        label,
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

    Records of the structural classifier (:data:`STRUCTURAL_DECISIONS`) are not
    read here: they state no reviewed decision.
    """

    if len(raw) > MAX_FILE_BYTES:
        raise ReviewedRowError("the classification file is too large")
    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    except ReviewedRowError:
        raise
    except (ValueError, RecursionError) as exc:
        # Also a number with too many digits, which is a plain ValueError.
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
    seen: set[tuple[str, tuple[str, ...], str, str, str]] = set()
    for index, item in enumerate(units):
        label = f"units[{index}]"
        if not isinstance(item, dict):
            raise ReviewedRowError(f"{label} must be a mapping")
        decided_by = item.get("decided_by")
        if decided_by != REVIEW:
            if decided_by not in STRUCTURAL_DECISIONS:
                raise ReviewedRowError(f"{label}.decided_by is unknown")
            continue
        row = _parse_row(item, document=document, label=label)
        if row.key in seen:
            raise ReviewedRowError(f"{label} repeats the row of the same branch text")
        seen.add(row.key)
        rows.append(row)
    withdrawn = {row.text_key for row in rows if row.withdrawn is not None}
    for row in rows:
        if row.withdrawn is None and row.text_key in withdrawn:
            raise ReviewedRowError(
                f"{row.label}: this branch text has a withdrawn row, so no "
                "other row of the same text can hold; withdraw it as well"
            )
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
    try:
        return current.read_bytes()
    except OSError as exc:
        raise ReviewedRowError(f"{relative} cannot be read: {exc}") from exc


class RowFiles:
    """The classification files of one tree, each read and parsed once.

    ``names`` lists every path below :data:`CLASSIFICATION_ROOT`.
    """

    def __init__(
        self,
        read: Callable[[str], bytes | None],
        names: Callable[[], Iterable[str]],
    ) -> None:
        self._read = read
        self._list = names
        self._names: list[str] | None = None
        self._raw: dict[str, bytes | None] = {}
        self._rows: dict[str, tuple[ReviewedRow, ...]] = {}

    def raw(self, relative: str) -> bytes | None:
        if relative not in self._raw:
            self._raw[relative] = self._read(relative)
        return self._raw[relative]

    def rows(self, relative: str) -> tuple[ReviewedRow, ...]:
        if relative not in self._rows:
            raw = self.raw(relative)
            document = classification_document(relative)
            if document is None:
                raise ReviewedRowError("not the path of a classification file")
            self._rows[relative] = (
                () if raw is None else parse_classification_file(raw, document=document)
            )
        return self._rows[relative]

    def unit(self, citation_path: str) -> tuple[ReviewedRow, ...]:
        """The rows of one unit. Two files with rows of one unit are refused."""

        found: dict[str, tuple[ReviewedRow, ...]] = {}
        for relative in classification_paths(citation_path):
            rows = tuple(
                row for row in self.rows(relative) if row.citation_path == citation_path
            )
            if rows:
                found[relative] = rows
        if len(found) > 1:
            raise ReviewedRowError(f"{citation_path} has rows in {sorted(found)}")
        return next(iter(found.values()), ())

    def line(self, citation_path: str) -> tuple[ReviewedRow, ...]:
        """The rows of the unit, of the units above it and of those below it.

        Their texts can be the same text: a slice repeats a branch of its
        stored parent.
        """

        self.unit(citation_path)
        below = f"{CLASSIFICATION_ROOT}/{citation_path}/"
        files = dict.fromkeys(classification_paths(citation_path))
        if self._names is None:
            self._names = sorted(self._list())
        for relative in self._names:
            if relative.startswith(below) and classification_document(relative):
                files[relative] = None
        return tuple(
            row
            for relative in files
            for row in self.rows(relative)
            if f"{citation_path}/".startswith(f"{row.citation_path}/")
            or row.citation_path.startswith(f"{citation_path}/")
        )


def _checkout_names(root: Path) -> list[str]:
    """Every entry below the folder; ``_read_plain`` refuses what is no file."""

    folder = root / CLASSIFICATION_ROOT
    if folder.is_symlink():
        raise ReviewedRowError(f"{CLASSIFICATION_ROOT} is a symbolic link")

    def fail(exc: OSError) -> None:
        raise ReviewedRowError(f"{CLASSIFICATION_ROOT} cannot be listed: {exc}")

    return [
        (Path(parent) / name).relative_to(root).as_posix()
        for parent, folders, files in (
            os.walk(folder, onerror=fail) if folder.exists() else ()
        )
        for name in (*folders, *files)
    ]


def checkout_row_files(checkout_root: Path) -> RowFiles:
    return RowFiles(
        lambda relative: _read_plain(checkout_root, relative),
        lambda: _checkout_names(checkout_root),
    )


def unit_duty_rows(
    rows: Iterable[ReviewedRow],
    citation_path: str,
    *,
    source_sha256: str,
    corpus_row_version: str,
) -> UnitDutyRows | None:
    """The duty rows of one unit that bind this text and corpus version.

    ``rows`` are those of :meth:`RowFiles.line`. A row of another unit proves
    nothing here, but its withdrawal counts.
    """

    branches: dict[tuple[str, ...], set[str]] = {}
    withdrawn: set[str] = set()
    for row in rows:
        if row.withdrawn is not None:
            withdrawn.add(row.branch_sha256)
        elif (
            row.citation_path == citation_path
            and row.unit_class == AGENCY_OR_STAFF_PROCEDURE
            and row.source_sha256 == source_sha256
            and row.corpus_row_version == corpus_row_version
        ):
            branches.setdefault(row.branch, set()).add(row.branch_sha256)
    if not branches:
        return None
    return UnitDutyRows(
        citation_path,
        {path: frozenset(found) for path, found in branches.items()},
        frozenset(withdrawn),
    )


def load_unit_duty_rows(
    checkout_root: Path,
    citation_path: str,
    *,
    source_sha256: str,
    corpus_row_version: str,
) -> UnitDutyRows | None:
    """:func:`unit_duty_rows` from the files of a checkout."""

    return unit_duty_rows(
        checkout_row_files(checkout_root).line(citation_path),
        citation_path,
        source_sha256=source_sha256,
        corpus_row_version=corpus_row_version,
    )


# -- guard ----------------------------------------------------------------------


def _decision(row: ReviewedRow) -> str:
    return json.dumps(
        {key: value for key, value in row.raw.items() if key != "withdrawn"},
        sort_keys=True,
    )


def is_classification_path(relative: str) -> bool:
    """Any spelling of the folder: a case-insensitive disk reads them all."""

    return relative.split("/", 1)[0].casefold() == CLASSIFICATION_ROOT


def classification_change_issues(
    relative: str, base: RowFiles, head: RowFiles
) -> list[ValidationIssue]:
    """A change may add a row or withdraw one; it may not delete or edit one.

    A file on the base that this parser cannot read refuses every change of it,
    a repair as well. Such a file cannot land through this check. A later,
    stricter parser must therefore still read the rows that landed before it,
    or come with a reviewed migration of the files.
    """

    def issue(message: str, row: ReviewedRow | None = None) -> ValidationIssue:
        return ValidationIssue(
            f"{relative}: {message}",
            check=CHECK_CHANGE,
            subject=IssueSubject(
                module=relative,
                citation=row.citation_path if row else None,
                branch="/".join(row.branch) if row else None,
            ),
        )

    if classification_document(relative) is None:
        try:
            deleted = head.raw(relative) is None
        except ReviewedRowError:
            deleted = False
        if deleted:
            return []
        return [
            issue(
                f"not a classification file; {CLASSIFICATION_ROOT}/ holds only "
                "<document>.json"
            )
        ]
    try:
        before = base.rows(relative)
    except ReviewedRowError as exc:
        # Without the base rows nothing shows that the change keeps them.
        return [issue(f"the file on the base cannot be read: {exc}")]
    try:
        after = {row.key: row for row in head.rows(relative)}
        for citation in sorted({row.citation_path for row in after.values()}):
            head.unit(citation)
    except ReviewedRowError as exc:
        return [issue(str(exc))]
    found = []
    for row in before:
        now = after.get(row.key)
        name = f"{row.citation_path} branch {'/'.join(row.branch) or '<whole unit>'}"
        if now is None:
            found.append((row, f"the row of {name} was deleted; withdraw it instead"))
        elif _decision(now) != _decision(row):
            found.append(
                (row, f"the row of {name} was edited; only `withdrawn` can change")
            )
        elif row.withdrawn is not None and now.withdrawn != row.withdrawn:
            found.append(
                (
                    row,
                    f"the withdrawal of {name} was changed; a withdrawn decision "
                    "stays withdrawn",
                )
            )
    return [issue(message, row) for row, message in found]


def unreadable_module_issue(module: str, error: Exception) -> ValidationIssue:
    """A changed module whose deferrals cannot be compared with the rows."""

    reason = " ".join(str(error).split())
    if isinstance(error, YAMLError):
        # The generated-change guard uses these words for the same fault.
        reason = f"it is not valid YAML: {reason}"
    return ValidationIssue(
        f"{module}: the module cannot be read: {reason}",
        check=CHECK_MODULE,
        subject=IssueSubject(module=module),
    )


def module_row_issues(
    module: str,
    *,
    citation_path: str,
    base: RowFiles,
    head: RowFiles,
    unproven_deferrals: Callable[[tuple[ReviewedRow, ...]], Sequence[tuple[str, ...]]],
) -> list[ValidationIssue]:
    """Issues of one new or changed module with the rows at the protected base.

    - The rows of the module's unit, and of the units above and below it
      (:meth:`RowFiles.line`), may not change with the module: they are
      reviewed and landed before their use.
    - When one of these units has a withdrawn row, each deferral of the module
      must hold with the rows that are left. This also finds a module that was
      signed before the withdrawal.

    A deferral that has no row at all is not judged here: the complete-source
    check refuses it before a module is signed. ``unproven_deferrals`` gives the
    deferred branches that this check does not accept with these rows. It is
    called only after a withdrawal, and an error in it is a refusal.
    """

    def issue(message: str, branch: tuple[str, ...] = ()) -> ValidationIssue:
        return ValidationIssue(
            f"{module}: {message}",
            check=CHECK_MODULE,
            subject=IssueSubject(
                module=module,
                citation=citation_path,
                branch="/".join(branch) or None,
            ),
        )

    if not isinstance(citation_path, str):
        # The value may stand for much text, so no message repeats it.
        kind = type(citation_path).__name__
        citation_path = ""
        return [issue(f"the unit of a module with deferrals is not named: {kind}")]
    try:
        # Another spelling of the unit would find no row of it.
        require_canonical_corpus_citation_path(citation_path)
    except (TypeError, ValueError) as exc:
        return [issue(f"the unit of a module with deferrals is not named: {exc}")]
    try:
        rows = base.line(citation_path)
        now = head.line(citation_path)
    except ReviewedRowError as exc:
        return [issue(f"the reviewed unit rows cannot be read: {exc}")]
    if {(_decision(row), row.withdrawn) for row in rows} != {
        (_decision(row), row.withdrawn) for row in now
    }:
        return [
            issue(
                f"the same change edits the reviewed rows of {citation_path}; land "
                "the rows first, then the module"
            )
        ]
    reasons = sorted(
        {
            f"{row.citation_path} branch {'/'.join(row.branch) or '<whole unit>'}: "
            f"{row.withdrawn}"
            for row in rows
            if row.withdrawn is not None
        }
    )
    if not reasons:
        return []
    try:
        unproven = unproven_deferrals(rows)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return [
            issue(
                "a reviewed row of the unit was withdrawn, and the deferrals "
                f"cannot be judged again: {exc}"
            )
        ]
    return [
        issue(
            f"the deferral of branch {'/'.join(branch) or '<whole unit>'} does not "
            f"hold after a reviewed row was withdrawn ({'; '.join(reasons)})",
            branch,
        )
        for branch in unproven
    ]
