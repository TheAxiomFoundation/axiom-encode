#!/usr/bin/env python3
"""Count what the start forms of #2941 change on the manual, policy and guidance rows.

    uv run python scripts/count_manual_printed_starts.py <corpus checkout> \
        --release <name> --content-sha256 <sha256> [--examples N] [--workers N]

The script only reads. It takes the provision files that the release object
``releases/<name>/<sha256>.json`` of the checkout lists for the document classes
manual, policy and guidance, checks the sha256 of each file, and reads each row
with text alone. For each day that the text prints, it asks whether the text
gives it a ``printed`` start without the forms (main) and with them
(:func:`start_date_evidence._in_start_form`). It prints JSON: the counts, and the
removed places grouped by the last words in front of the day (40 characters of
folded text before each place).

A row with the same citation path and text as an earlier one counts once. A
start-date proof text from outside the unit is not read: the forms do not apply
to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from datetime import date
from pathlib import Path
from typing import Any

from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.text_number_forms import (
    manual_prefixes,
    without_manual_numbers,
)

CLASSES = ("manual", "policy", "guidance")
_FRONT = 40


def release_files(root: Path, name: str, content_sha256: str) -> list[tuple[str, str]]:
    """The provision files of the release for :data:`CLASSES`, with their sha256."""

    payload = json.loads(
        (root / "releases" / name / f"{content_sha256}.json").read_text("utf-8")
    )
    if payload.get("content_sha256") != content_sha256:
        raise SystemExit("the release object names another content sha256")
    files = []
    for artifact in payload["content"]["artifacts"]:
        parts = str(artifact.get("path", "")).split("/")
        if parts[:3] == ["data", "corpus", "provisions"] and len(parts) > 5:
            if parts[4] in CLASSES and parts[-1].endswith(".jsonl"):
                files.append((artifact["path"], artifact["sha256"]))
    return sorted(files)


def _days(text: str) -> set[date]:
    """Every day that ``text`` prints, in the forms of the start check."""

    days = set()
    for start, end in sde.printed_date_spans(text):
        for year, month, day in sde._date_parts(text[start:end]):
            if year is None or month is None or not 1 <= month <= 12:
                continue
            if year < 100:
                year += 2000 if year <= 40 else 1900
            try:
                value = date(year, month, day or 1)
            except ValueError:
                continue
            if sde.text_prints_date(text, value):
                days.add(value)
    return days


def _group(front: str) -> str:
    """The last two words in front of a day, in lower case, digits as ``#``."""

    words = re.findall(r"[^\W\d_]+\.?|\d+|[^\w\s]", front.lower())
    tail = [re.sub(r"\d+", "#", word) for word in words[-2:]]
    return " ".join(tail) or "(start of text)"


def row_changes(row: Mapping[str, Any]) -> tuple[int, int, list[tuple[str, str]]]:
    """Printed days on main, printed days with the forms, removed places."""

    text = row["body"]
    path = str(row.get("citation_path"))
    metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    prefixes = manual_prefixes(metadata)
    reader = {"prefixes": prefixes, "manual": sde.is_manual_citation(path)}
    main = forms = 0
    removed = []
    read = sde.without_register_citation_dates(without_manual_numbers(text, prefixes))
    for value in sorted(_days(text)):
        if not sde._prints_start(text, value, **reader):
            continue
        main += 1
        if sde._prints_start(text, value, forms=True, **reader):
            forms += 1
            continue
        for place in sde._printed_date_starts(read, value):
            front = " ".join(read[max(0, place - _FRONT) : place].split())
            removed.append((_group(front), f"{path} {value}: ...{front}|"))
    return main, forms, removed


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line) if line.strip() else None
            if isinstance(row, dict) and isinstance(row.get("body"), str):
                if row["body"].strip():
                    yield row


def count_file(item: tuple[str, str, str]) -> dict[str, Any]:
    root, relative, sha256 = item
    path = Path(root) / relative
    if not path.is_file():
        return {"file": relative, "problem": "missing"}
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        return {"file": relative, "problem": "sha256 differs from the release"}
    rows = []
    for row in _rows(path):
        citation = str(row.get("citation_path"))
        digest = hashlib.sha256(f"{citation}\0{row['body']}".encode()).hexdigest()
        klass = sde.citation_document_class(citation) or "none"
        rows.append((digest, klass, *row_changes(row)))
    return {"file": relative, "rows": rows}


def report(
    root: Path, name: str, content_sha256: str, *, examples: int, workers: int
) -> dict[str, Any]:
    files = release_files(root, name, content_sha256)
    seen: set[str] = set()
    totals: Counter[str] = Counter()
    by_class: dict[str, Counter[str]] = {}
    groups: Counter[str] = Counter()
    named: dict[str, list[str]] = {}
    problems = []
    items = [(str(root), relative, sha256) for relative, sha256 in files]
    pool = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with pool as executor:
        for result in (executor.map if executor else map)(count_file, items):
            if "problem" in result:
                problems.append(result)
                continue
            for digest, klass, main, forms, removed in result["rows"]:
                if digest in seen:
                    continue
                seen.add(digest)
                counts = by_class.setdefault(klass, Counter())
                for counter in (totals, counts):
                    counter["rows"] += 1
                    counter["printed_starts_main"] += main
                    counter["printed_starts_with_forms"] += forms
                    counter["rows_with_a_removed_start"] += main > forms
                for group, place in removed:
                    groups[group] += 1
                    if len(named.setdefault(group, [])) < examples:
                        named[group].append(place)
    return {
        "release": name,
        "content_sha256": content_sha256,
        "files": len(files),
        "file_problems": problems,
        "distinct_rows_with_text": len(seen),
        **dict(totals),
        "by_class": {klass: dict(counts) for klass, counts in sorted(by_class.items())},
        "removed_places_by_front": [
            {"front": group, "places": count, "examples": named[group]}
            for group, count in groups.most_common()
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--content-sha256", required=True)
    parser.add_argument("--examples", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    arguments = parser.parse_args()
    result = report(
        arguments.corpus,
        arguments.release,
        arguments.content_sha256,
        examples=arguments.examples,
        workers=arguments.workers,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
