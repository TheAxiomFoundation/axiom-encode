"""Published lists in shards: one index file and content-named shard files.

GitHub refuses a ``createCommitOnBranch`` request with a file of about 8 MB
(measured: 4.1 MB is stored, 8.3 MB is refused), and the hold list for
every citation is about 12 MB. So a published list (the hold list, the
attempt list and the list of direct claims) is stored as:

- **Shards**, ``lists/<name>/<jurisdiction>[.<n>].<sha256[:16]>.json``. The
  rows are sorted stably by jurisdiction (the first segment of the citation;
  a list sorted by citation keeps its order), one run per jurisdiction; a
  run over :data:`MAX_SHARD_BYTES` is cut, in order, into numbered parts (``.1``, ``.2``, ...) of at most that size. The name ends in
  the digest of the file's bytes, so a shard never changes: a new list
  writes new names, and an older index still points at intact files.
- **One index**, ``lists/<name>.json`` (the path of the single-file list it
  replaces), with the list's header (schema, publish time and person,
  sources, scope, checked digests and so on), and per shard its path, its
  jurisdiction and part, its full sha256 and its row count.

A publish writes the shards first and the index last, each commit on the
revision that the one before it made: a crash in between leaves the old
index, which reads the old shards. The index commit deletes every shard of
the list that the new index does not name. The reader goes only
through the index and refuses the whole list (fail closed) when the index or
a shard is missing, over :data:`MAX_FILE_BYTES`, or does not match the
digest, the row count or the jurisdiction that the index names.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from typing import Any

from axiom_encode.encode_queue.model import QueueError, document_text

INDEX_SCHEMA = "axiom-encode/central-queue/list-index/v1"
SHARD_SCHEMA = "axiom-encode/central-queue/list-shard/v1"
# One file of the queue, as the store writes it (UTF-8 bytes). Shards,
# indexes and every other document stay under it.
MAX_FILE_BYTES = 4_000_000
# The additions of one commit together (UTF-8 bytes, before base64). GitHub
# stored a 4.1 MB file (5.5 MB in base64) and refused 8.3 MB: keep a margin.
MAX_COMMIT_BYTES = 3_500_000
# One shard. Below the file limit, so that a shard and an index fit in one
# commit.
MAX_SHARD_BYTES = 3_000_000
SHARD_RULE = (
    "a list is stored in shards of at most "
    f"{MAX_SHARD_BYTES:,} bytes, one jurisdiction each, cut in order into "
    "numbered parts"
)

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_JURISDICTION_RE = re.compile(r"[a-z]{2}(-[a-z0-9]{2,8})?")
_INDEX_KEYS = {"schema", "list", "header", "rows", "shards"}
_SHARD_KEYS = {"schema", "list", "jurisdiction", "part", "rows"}
_ENTRY_KEYS = {"path", "jurisdiction", "part", "sha256", "rows"}


def text_bytes(text: str) -> int:
    return len(text.encode("utf-8"))


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shard_path(name: str, jurisdiction: str, part: int, sha256: str) -> str:
    suffix = f".{part}" if part else ""
    return f"lists/{name}/{jurisdiction}{suffix}.{sha256[:16]}.json"


def is_index(document: Any) -> bool:
    return isinstance(document, dict) and document.get("schema") == INDEX_SCHEMA


def _jurisdiction(row: Any, where: str) -> str:
    citation = row.get("citation") if isinstance(row, dict) else None
    if not isinstance(citation, str) or "/" not in citation:
        raise QueueError(f"{where} has a row with no citation")
    jurisdiction = citation.split("/", 1)[0]
    if not _JURISDICTION_RE.fullmatch(jurisdiction):
        raise QueueError(f"{where} has a row with an invalid jurisdiction")
    return jurisdiction


def _row_bytes(row: dict[str, Any]) -> int:
    """The bytes a row takes inside a shard: indented two more spaces per
    line than alone, plus the comma and the line break after it."""

    alone = json.dumps(row, indent=1, sort_keys=True, ensure_ascii=False)
    return text_bytes(alone) + 2 * (alone.count("\n") + 1) + 2


def _shard(name: str, jurisdiction: str, part: int, rows: list) -> dict[str, Any]:
    return {
        "schema": SHARD_SCHEMA,
        "list": name,
        "jurisdiction": jurisdiction,
        "part": part,
        "rows": rows,
    }


def ordered(name: str, document: dict[str, Any], rows_key: str) -> dict[str, Any]:
    """``document`` with its rows in the order that its shards hold them:
    sorted stably by jurisdiction. A list sorted by citation keeps its
    order (``us-tx/`` sorts before ``us/`` both ways). No reader depends on
    the row order."""

    rows = document[rows_key]
    keys = [_jurisdiction(row, f"lists/{name}") + "/" for row in rows]
    if keys == sorted(keys):
        return document
    order = sorted(range(len(rows)), key=keys.__getitem__)
    return {**document, rows_key: [rows[i] for i in order]}


def is_shard_path(name: str, path: str) -> bool:
    """``path`` has the form of a shard of list ``name``."""

    return bool(
        re.fullmatch(
            rf"lists/{re.escape(name)}/[a-z]{{2}}(-[a-z0-9]{{2,8}})?"
            r"(\.[1-9][0-9]*)?\.[0-9a-f]{16}\.json",
            path,
        )
    )


def split(
    name: str, document: dict[str, Any], rows_key: str
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The index and the shards (path -> document) of one list.

    The same list always gives the same files: one run per jurisdiction
    (see :func:`ordered`). Joining the shards in the order of the index
    gives the ordered list back.
    """

    rows = ordered(name, document, rows_key)[rows_key]
    header = {k: v for k, v in document.items() if k != rows_key}
    base = text_bytes(document_text(_shard(name, "zz-zzzzzzzz", 10**6, [])))
    runs: list[tuple[str, list[dict[str, Any]]]] = []
    for row in rows:
        jurisdiction = _jurisdiction(row, f"lists/{name}")
        if not runs or runs[-1][0] != jurisdiction:
            runs.append((jurisdiction, []))
        runs[-1][1].append(row)
    parts: dict[str, int] = {}
    shards: dict[str, dict[str, Any]] = {}
    entries = []

    def close(jurisdiction: str, chunk: list[dict[str, Any]]) -> None:
        part = parts.get(jurisdiction, 0)
        parts[jurisdiction] = part + 1
        shard = _shard(name, jurisdiction, part, chunk)
        text = document_text(shard)
        if text_bytes(text) > MAX_SHARD_BYTES:  # pragma: no cover - sizes add up
            raise QueueError(f"a shard of lists/{name} is over {MAX_SHARD_BYTES:,}")
        sha = digest(text)
        path = shard_path(name, jurisdiction, part, sha)
        shards[path] = shard
        entries.append(
            {
                "path": path,
                "jurisdiction": jurisdiction,
                "part": part,
                "sha256": sha,
                "rows": len(chunk),
            }
        )

    for jurisdiction, run in runs:
        chunk: list[dict[str, Any]] = []
        size = base
        for row in run:
            row_size = _row_bytes(row)
            if base + row_size > MAX_SHARD_BYTES:
                raise QueueError(
                    f"a row of lists/{name} is over {MAX_SHARD_BYTES:,} bytes"
                )
            if chunk and size + row_size > MAX_SHARD_BYTES:
                close(jurisdiction, chunk)
                chunk, size = [], base
            chunk.append(row)
            size += row_size
        close(jurisdiction, chunk)
    index = {
        "schema": INDEX_SCHEMA,
        "list": name,
        "header": header,
        "rows": len(rows),
        "shards": entries,
    }
    if text_bytes(document_text(index)) > MAX_FILE_BYTES:
        raise QueueError(
            f"the index of lists/{name} is over {MAX_FILE_BYTES:,} bytes; {SHARD_RULE}"
        )
    return index, shards


def referenced(name: str, index: Any) -> set[str]:
    """The shard paths of list ``name`` that an index names (none when it is
    not an index). Only names in the shard form count: an index edited by
    hand can never make a write delete another file of the queue."""

    if not is_index(index) or not isinstance(index.get("shards"), list):
        return set()
    return {
        e["path"]
        for e in index["shards"]
        if isinstance(e, dict)
        and isinstance(e.get("path"), str)
        and is_shard_path(name, e["path"])
    }


def check_file(text: str | None, path: str) -> str:
    """Refuse a list file that is missing or over :data:`MAX_FILE_BYTES`."""

    if text is None:
        raise QueueError(f"{path} is missing")
    size = text_bytes(text)
    if size > MAX_FILE_BYTES:
        raise QueueError(
            f"{path} is {size:,} bytes, over the file limit of "
            f"{MAX_FILE_BYTES:,}; {SHARD_RULE}"
        )
    return text


def join(
    name: str,
    index: dict[str, Any],
    rows_key: str,
    text_of: Callable[[str], str | None],
) -> dict[str, Any]:
    """The list that ``index`` names, from its shards. Any mismatch refuses
    the whole list: a claim must never be checked against part of it."""

    where = f"lists/{name}.json"
    if set(index) != _INDEX_KEYS or index["list"] != name:
        raise QueueError(f"{where} is not the index of lists/{name}")
    header, entries = index["header"], index["shards"]
    if not isinstance(header, dict) or rows_key in header:
        raise QueueError(f"{where} has no valid header")
    if not isinstance(entries, list) or not isinstance(index["rows"], int):
        raise QueueError(f"{where} has no valid shard list")
    rows: list[Any] = []
    seen: set[str] = set()
    for number, entry in enumerate(entries):
        label = f"{where} shard {number}"
        if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
            raise QueueError(f"{label} is not a shard entry")
        jurisdiction, part, sha, count = (
            entry["jurisdiction"], entry["part"], entry["sha256"], entry["rows"],
        )  # fmt: skip
        if (
            not isinstance(jurisdiction, str)
            or not _JURISDICTION_RE.fullmatch(jurisdiction)
            or not isinstance(part, int)
            or isinstance(part, bool)
            or part < 0
            or not isinstance(sha, str)
            or not _DIGEST_RE.fullmatch(sha)
            or not isinstance(count, int)
            or isinstance(count, bool)
            or count < 1
            or entry["path"] != shard_path(name, jurisdiction, part, sha)
            or entry["path"] in seen
        ):
            raise QueueError(f"{label} is not a valid shard entry")
        seen.add(entry["path"])
        text = check_file(text_of(entry["path"]), entry["path"])
        if digest(text) != sha:
            raise QueueError(
                f"{entry['path']} does not hold the bytes that {where} names "
                "(sha256 differs)"
            )
        try:
            shard = json.loads(text)
        except ValueError:
            raise QueueError(f"{entry['path']} is not JSON") from None
        if (
            not isinstance(shard, dict)
            or set(shard) != _SHARD_KEYS
            or shard["schema"] != SHARD_SCHEMA
            or shard["list"] != name
            or shard["jurisdiction"] != jurisdiction
            or shard["part"] != part
            or not isinstance(shard["rows"], list)
        ):
            raise QueueError(f"{entry['path']} is not the shard that {where} names")
        if len(shard["rows"]) != count:
            raise QueueError(
                f"{entry['path']} has {len(shard['rows'])} rows, not {count}"
            )
        for row in shard["rows"]:
            if _jurisdiction(row, entry["path"]) != jurisdiction:
                raise QueueError(
                    f"{entry['path']} holds a row outside jurisdiction {jurisdiction}"
                )
        rows.extend(shard["rows"])
    if len(rows) != index["rows"]:
        raise QueueError(
            f"{where} names {index['rows']} rows, the shards hold {len(rows)}"
        )
    return {**header, rows_key: rows}
