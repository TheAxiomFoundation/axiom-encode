#!/usr/bin/env python3
"""Count what the start-date number forms change on a folder of corpus rows.

    uv run python scripts/count_start_date_forms.py <folder> [--examples N]

The folder holds provision files (``*.jsonl``, one corpus row per line, at any
depth). The script only reads them and prints JSON:

* ``manual_numbers`` (#2781): rows whose text holds a manual number with a
  prefix that the row names, the rows for which the snapshot opens, and the
  rows where another number of the same shape stays a date;
* ``year_ranges`` (#2790): rows whose text prints a range of years, and the
  rows for which only that range closes the snapshot;
* ``printed_dates`` (#2941): rows of a manual whose text prints a date with its day, the
  rows in which no such date says at any place that something begins, the rows
  in which none says it at every place (the rule), and how many of these have
  no metadata basis either.

Each row is judged alone, as a unit of its own, with the readers of the start
check. The witnessed heading is not computed: the recorded one bars the
snapshot already. A row with the same citation path and text as an earlier one
counts once.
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
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.text_number_forms import (
    manual_prefixes,
    prints_year_range,
    without_manual_numbers,
)
from axiom_encode.harness.text_start_forms import FULL_DATE, says_start

_MONTHS = {
    name: index
    for index, name in enumerate(
        "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1
    )
}
_SHAPE = re.compile(r"(?<![\d/-])\d{2}-\d{2}-\d{2}(?![\d/-])")


def _date(value: object) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def row_evidence(row: Mapping[str, Any]) -> sde.StartDateEvidence:
    """The start-date evidence of one row, read alone."""

    metadata = row.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    as_of, expression = (
        _date(row.get("source_as_of")),
        _date(row.get("expression_date")),
    )
    heading = row.get("heading")
    heading = heading if isinstance(heading, str) and heading.strip() else None
    return sde.StartDateEvidence(
        as_of,
        expression,
        () if as_of and expression else ("a snapshot date is not readable",),
        basis_rule=True,
        stated_metadata=sde.metadata_start_dates(
            metadata,
            source_as_of=as_of,
            source_url=row.get("source_url"),
            citation_path=row.get("citation_path"),
            row_heading=heading,
        ),
        row_heading=heading,
        unit_citation_paths=(str(row.get("citation_path")),),
        effective_phrases=sde.effective_date_phrases(row["body"]),
        manual_prefixes=manual_prefixes(metadata),
    )


def _date_places(text: str) -> dict[date, list[bool]]:
    """Per printed date with its day: whether each place says that it is a start.

    The check's own reader decides whether a place prints the date.
    """

    places: dict[date, list[bool]] = {}
    for found in FULL_DATE.finditer(text):
        value = _printed_day(found.group(0))
        if value is not None and sde.text_prints_date(found.group(0), value):
            places.setdefault(value, []).append(says_start(text, *found.span()))
    return places


def _printed_day(printed: str) -> date | None:
    numbers = [int(number) for number in re.findall(r"\d+", printed)]
    words = re.findall(r"[A-Za-z]{3,}", printed)
    month = next((w for w in words if w[:3].lower() in _MONTHS), None)
    if month is not None:
        day, year, number = numbers[0], numbers[1], _MONTHS[month[:3].lower()]
    elif numbers[0] > 999:
        year, number, day = numbers
    else:
        number, day, year = numbers
    if year < 100:
        year += 2000 if year < 50 else 1900
    try:
        return date(year, number, day)
    except ValueError:
        return None


def row_findings(row: Mapping[str, Any]) -> set[str]:
    """What holds for one row; the names are the keys of the report."""

    text = row["body"]
    found: set[str] = set()
    ranged = prints_year_range(text)
    if not ranged and not FULL_DATE.search(text):
        return found
    evidence = row_evidence(row)
    blanked = without_manual_numbers(text, evidence.manual_prefixes)
    places = _date_places(blanked)
    if places and sde.is_manual_citation(evidence.unit_citation_paths[0]):
        found.add("printed_dates.rows")
        other = bool(evidence.metadata_dates)
        for name, says in (("at_any_place", any), ("at_every_place", all)):
            if not any(says(forms) for forms in places.values()):
                found.add(f"printed_dates.no_start_form_{name}")
                if not other:
                    found.add(f"printed_dates.no_start_form_{name}_and_no_other_basis")
    if blanked != text:
        found.add("manual_numbers.rows")
        if _SHAPE.search(blanked):
            found.add("manual_numbers.rows_where_another_number_stays_a_date")
        if not evidence.snapshot_barriers(text) and replace(
            evidence, manual_prefixes=()
        ).snapshot_barriers(text):
            found.add("manual_numbers.snapshot_opens")
    if ranged:
        found.add("year_ranges.rows")
        # Nothing else may bar the snapshot.
        with patch.object(sde, "prints_year_range", return_value=False):
            if not evidence.snapshot_barriers(text):
                found.add("year_ranges.snapshot_closes")
    return found


def _rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line) if line.strip() else None
            if isinstance(row, dict) and isinstance(row.get("body"), str):
                if row["body"].strip():
                    yield row


def count_file(path: Path) -> list[tuple[str, str, tuple[str, ...]]]:
    """Per row with text: its digest, its citation path and its findings."""

    result = []
    for row in _rows(path):
        citation = str(row.get("citation_path"))
        digest = hashlib.sha256(f"{citation}\0{row['body']}".encode()).hexdigest()
        result.append((digest, citation, tuple(sorted(row_findings(row)))))
    return result


def report(folder: Path, *, examples: int = 5, workers: int = 3) -> dict[str, Any]:
    files = sorted(folder.rglob("*.jsonl"))
    seen: set[str] = set()
    totals: Counter[str] = Counter()
    families: dict[str, Counter[str]] = {}
    named: dict[str, list[str]] = {}
    # One worker needs no other process: a fork in a test run would drop the
    # temporary folders of the parent.
    pool = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with pool as executor:
        for rows in (executor.map if executor else map)(count_file, files):
            for digest, citation, findings in rows:
                if digest in seen:
                    continue
                seen.add(digest)
                for finding in findings:
                    totals[finding] += 1
                    family = "/".join(citation.split("/")[:2])
                    families.setdefault(finding, Counter())[family] += 1
                    if len(named.setdefault(finding, [])) < examples:
                        named[finding].append(citation)
    return {
        "files": len(files),
        "distinct_rows_with_text": len(seen),
        **{
            finding: {
                "rows": totals[finding],
                "families": dict(families[finding].most_common(20)),
                "examples": named[finding],
            }
            for finding in sorted(totals)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--workers", type=int, default=3)
    arguments = parser.parse_args()
    if not any(arguments.folder.rglob("*.jsonl")):
        parser.error(f"no .jsonl file under {arguments.folder}")
    result = report(
        arguments.folder, examples=arguments.examples, workers=arguments.workers
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
