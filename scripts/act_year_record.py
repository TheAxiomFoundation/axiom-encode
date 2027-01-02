#!/usr/bin/env python3
"""Make reader packets for pages that print Act years, and records from verdicts.

``packet`` writes one folder with ``PACKET.md`` and ``pages.json`` for the readers,
and a key that the readers never get. The folder holds the pages to read and the
planted pages: texts in which an Act does start or change a rule. The readers are
not told that there are planted pages.

``record`` takes the key and the verdict files of two or more readers and adds
the records to the file of the document. It refuses

- a reader who calls a planted page NAME_ONLY, with every verdict of that reader,
- a page whose stored text has another sha256 than the reader's page,
- readers who do not agree, and a confidence that is not high,
- a year that the code refuses (``axiom_encode.act_year_pages.year_problems``),
- a page on which the encoder still sees a date without the recorded years.

A page that is refused gets no record; the reason is printed and the exit is 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from axiom_encode import act_year_pages as pages
from axiom_encode.harness.start_date_evidence import (
    section_number_years,
    text_prints_any_date,
)

KEY_SCHEMA = "axiom-encode/act-year-packet-key/v1"
VERDICT_SCHEMA = "axiom-encode/act-year-verdicts/v1"
_YEAR_WORD = re.compile(r"(?<![\d.])(?:19|20)\d{2}(?![\d.]\d|\d)")
_VERDICT_FIELDS = {"schema", "model", "date", "pages"}
_VERDICT_PAGE_FIELDS = {
    "id",
    "source_text_sha256",
    "verdict",
    "confidence",
    "years",
    "why",
}
_VERDICT_YEAR_FIELDS = {"number", "act"}

BRIEF = (
    """# Reader brief: what do the printed years say?

Each page below is a page of a benefit manual. It prints one or more years that
stand in the name of an Act. An encoder turns the page into rules, and each rule
needs a date from which it applies. For each page, say what the years tell about
that date. Read every sentence of the page.

Verdicts:

- NAME_ONLY: every numbered year only belongs to the name of an Act. The name says
  which law, program or thing is meant. The page does not say or imply that a rule
  on it began, changed or ended with that Act or in that year.
- STARTS_A_RULE: a sentence ties a rule, an amount, a condition or its end to the
  Act or to a year.
- NOT_SURE: everything else. If you hesitate, choose NOT_SURE. A wrong NAME_ONLY
  puts a false date on a legal rule; a wrong NOT_SURE costs little.

Confidence: high, medium or low.

Work alone. Do not ask another reader, and do not look for other files.

Write one JSON file and nothing else:

    {"schema": "%s", "model": "<your model>", "date": "YYYY-MM-DD",
     "pages": [{"id": "P01", "source_text_sha256": "<copy it from the page>",
                "verdict": "<one of the three>", "confidence": "<one of the three>",
                "years": [{"number": 1, "act": "<the name of the Act with its year, exactly as printed>"}],
                "why": "<one sentence, in your own words>"}]}

Give every page and every numbered year. Copy the name of an Act character by
character, up to and with the year. If a year does not end the name of an Act,
write null for ``act``.
"""
    % VERDICT_SCHEMA
)


def _read_json(path: Path) -> Any:
    return pages.load_json(path.read_bytes(), path.name)


def _dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", "utf-8")


def _stored_texts(provisions: list[Path], wanted: set[str]) -> dict[str, str]:
    """The stored text of each wanted page. A page in two rows is refused."""

    found: dict[str, str] = {}
    for path in provisions:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                citation = row.get("citation_path")
                if citation in wanted:
                    if citation in found:
                        raise pages.ActYearRecordError(f"{citation} has two rows")
                    found[citation] = pages.scanned_text(row.get("body") or "")
    for citation in sorted(wanted - set(found)):
        raise pages.ActYearRecordError(f"{citation} is not in the provision files")
    return found


def printed_years(text: str) -> list[tuple[int, str]]:
    """The years that a reader judges, numbered from 1 in this order.

    The number of a section ("7 U.S.C. 2014(d)") is no year for the encoder.
    """

    sections = section_number_years(text)
    return [
        (match.start(), match.group())
        for match in _YEAR_WORD.finditer(text)
        if match.span() not in sections
    ]


def make_packet(
    texts: dict[str, str], planted: list[str], *, seed: int
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """``PACKET.md``, ``pages.json`` and the hidden key."""

    if not planted:
        raise pages.ActYearRecordError("a packet needs at least one planted page")
    items: list[tuple[str | None, str]] = [
        *((citation, text) for citation, text in sorted(texts.items())),
        *((None, pages.scanned_text(text)) for text in planted),
    ]
    random.Random(seed).shuffle(items)
    shown, key, blocks = [], {}, [BRIEF]
    for number, (citation, text) in enumerate(items, 1):
        name = f"P{number:02}"
        years = printed_years(text)
        if not years:
            raise pages.ActYearRecordError(f"{citation or 'a planted page'}: no year")
        digest = pages.text_sha256(text)
        marked = text
        for index, (start, year) in reversed(list(enumerate(years, 1))):
            end = start + len(year)
            marked = f"{marked[:end]} [year {index}]{marked[end:]}"
        shown.append(
            {
                "id": name,
                "source_text_sha256": digest,
                "text": text,
                "years": [
                    {"number": index, "physical_start": start, "text": year}
                    for index, (start, year) in enumerate(years, 1)
                ],
            }
        )
        key[name] = {"citation_path": citation, "source_text_sha256": digest}
        blocks.append(
            f"## {name}\n\nsource_text_sha256: {digest}\n\n"
            "The marks [year 1], [year 2] are not in the page.\n\n"
            f"---- start of the page ----\n{marked}\n---- end of the page ----\n"
        )
    packet = "\n".join(blocks)
    return (
        packet,
        shown,
        {
            "schema": KEY_SCHEMA,
            "packet_sha256": hashlib.sha256(packet.encode()).hexdigest(),
            "pages": key,
        },
    )


def _verdicts(raw: bytes, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = pages.load_json(raw, label)
    if not isinstance(payload, dict) or set(payload) != _VERDICT_FIELDS:
        raise pages.ActYearRecordError(f"{label} must have {sorted(_VERDICT_FIELDS)}")
    if payload["schema"] != VERDICT_SCHEMA or not isinstance(payload["pages"], list):
        raise pages.ActYearRecordError(f"{label} is no verdict file")
    pages.check_day(payload["date"], f"{label}.date")
    found: dict[str, Any] = {}
    for item in payload["pages"]:
        if not isinstance(item, dict) or set(item) != _VERDICT_PAGE_FIELDS:
            raise pages.ActYearRecordError(
                f"{label}: a page must have {sorted(_VERDICT_PAGE_FIELDS)}"
            )
        if (
            not isinstance(item["id"], str)
            or not isinstance(item["why"], str)
            or not item["why"].strip()
            or item["id"] in found
            or item["verdict"] not in pages.VERDICTS
            or item["confidence"] not in pages.CONFIDENCES
            or not isinstance(item["years"], list)
            or any(
                not isinstance(year, dict) or set(year) != _VERDICT_YEAR_FIELDS
                for year in item["years"]
            )
        ):
            raise pages.ActYearRecordError(f"{label}: page {item['id']} is malformed")
        found[item["id"]] = item
    return payload, found


def _reasons(found: dict[str, Any]) -> dict[str, str]:
    """The words of a reader's reasons; spaces, case and marks are no words."""

    return {
        name: " ".join(re.findall(r"\w+", item["why"].lower()))
        for name, item in found.items()
    }


def _page_problems(
    name: str, text: str, digest: str, readings: list[tuple[str, dict[str, Any]]]
) -> tuple[list[str], tuple[pages.ActYear, ...]]:
    """Why this page gets no record, and its years when it gets one."""

    if pages.text_sha256(text) != digest:
        return ["the stored text is not the text of the packet"], ()
    problems = []
    for label, item in readings:
        if item["source_text_sha256"] != digest:
            problems.append(f"{label} read another text (sha256 differs)")
        if item["verdict"] != pages.NAME_ONLY:
            problems.append(f"{label} says {item['verdict']}")
        if item["confidence"] != pages.HIGH:
            problems.append(f"{label} has {item['confidence']} confidence")
    named = [
        [(year["number"], year["act"]) for year in item["years"]]
        for _label, item in readings
    ]
    if any(years != named[0] for years in named[1:]):
        problems.append("the readers name different Acts")
    printed = printed_years(text)
    if [number for number, _act in named[0]] != list(range(1, len(printed) + 1)):
        problems.append("the readers do not name every printed year once")
    if problems:
        return problems, ()
    years = tuple(
        pages.ActYear(start, year, act)
        for (start, year), (_number, act) in zip(printed, named[0], strict=True)
        if isinstance(act, str)
    )
    if len(years) != len(printed):
        return ["a year does not end the name of an Act"], ()
    problems = pages.year_problems(text, years)
    if not problems:
        record = pages.ActYearPage(name, digest, years)
        if text_prints_any_date(record.without_years(text)):
            problems.append("the page prints a date beside the recorded years")
    return problems, years


def make_records(
    key: dict[str, Any], texts: dict[str, str], verdict_files: list[tuple[str, bytes]]
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """The records of the pages that pass, and the reasons for the others."""

    if key.get("schema") != KEY_SCHEMA:
        raise pages.ActYearRecordError("the key is no packet key")
    entries = key["pages"]
    planted = {name for name, item in entries.items() if item["citation_path"] is None}
    if not planted:
        raise pages.ActYearRecordError("the packet has no planted page")
    digests = [hashlib.sha256(raw).hexdigest() for _label, raw in verdict_files]
    if len(set(digests)) != len(digests) or len(digests) < pages.MINIMUM_READERS:
        raise pages.ActYearRecordError(
            f"{pages.MINIMUM_READERS} different verdict files are needed"
        )
    readers = []
    for (label, raw), digest in zip(verdict_files, digests, strict=True):
        payload, found = _verdicts(raw, label)
        if set(found) != set(entries):
            raise pages.ActYearRecordError(f"{label} does not judge every page once")
        missed = sorted(
            name for name in planted if found[name]["verdict"] == pages.NAME_ONLY
        )
        if missed:
            raise pages.ActYearRecordError(
                f"{label} calls planted pages {pages.NAME_ONLY} ({', '.join(missed)}): "
                "no verdict of this reader counts"
            )
        reasons = _reasons(found)
        if any(reasons == _reasons(other) for _label, _payload, other, _ in readers):
            raise pages.ActYearRecordError(
                f"{label} repeats every word of another verdict file; "
                "two readers do not write the same reasons"
            )
        readers.append((label, payload, found, digest))
    records, refused = [], {}
    for name, item in entries.items():
        if name in planted:
            continue
        citation, digest = item["citation_path"], item["source_text_sha256"]
        problems, years = _page_problems(
            citation,
            texts[citation],
            digest,
            [(label, found[name]) for label, _payload, found, _digest in readers],
        )
        if problems:
            refused[citation] = problems
            continue
        records.append(
            {
                "citation_path": citation,
                "source_text_sha256": digest,
                "act_years": [
                    {
                        "physical_start": year.physical_start,
                        "text": year.text,
                        "act": year.act,
                    }
                    for year in years
                ],
                "evidence": {
                    "packet_sha256": key["packet_sha256"],
                    "planted_pages": len(planted),
                    "readers": [
                        {
                            "model": payload["model"],
                            "date": payload["date"],
                            "verdict": found[name]["verdict"],
                            "confidence": found[name]["confidence"],
                            "verdict_file_sha256": file_digest,
                        }
                        for _label, payload, found, file_digest in readers
                    ],
                },
                "withdrawn": None,
            }
        )
    return sorted(records, key=lambda row: row["citation_path"]), refused


def add_records(
    existing: bytes | None, records: list[dict[str, Any]], *, document: str
) -> bytes:
    """The file with the new records behind the old ones, which stay as they are."""

    rows: list[Any] = []
    if existing is not None:
        rows = [
            dict(page.raw) for page in pages.parse_file(existing, document=document)
        ]
    payload = {"schema": pages.SCHEMA, "document": document, "pages": [*rows, *records]}
    raw = (json.dumps(payload, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    pages.parse_file(raw, document=document)
    return raw


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    packet = commands.add_parser("packet", help="write a packet and its hidden key")
    packet.add_argument("citations", nargs="+")
    packet.add_argument(
        "--planted", type=Path, required=True, help="JSON list of texts"
    )
    packet.add_argument("--seed", type=int, required=True)
    packet.add_argument("--out", type=Path, required=True, help="new folder")
    packet.add_argument("--key", type=Path, required=True, help="outside of --out")
    record = commands.add_parser("record", help="write records from verdict files")
    record.add_argument("--key", type=Path, required=True)
    record.add_argument("--verdicts", type=Path, action="append", required=True)
    record.add_argument("--document", required=True)
    record.add_argument("--file", type=Path, required=True)
    for command in (packet, record):
        command.add_argument("--provisions", type=Path, action="append", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "packet":
            if args.out.resolve() in args.key.resolve().parents:
                raise pages.ActYearRecordError("the key must stand outside the packet")
            planted = _read_json(args.planted)
            if not isinstance(planted, list) or not all(
                isinstance(text, str) for text in planted
            ):
                raise pages.ActYearRecordError("--planted must be a list of texts")
            text, shown, key = make_packet(
                _stored_texts(args.provisions, set(args.citations)),
                planted,
                seed=args.seed,
            )
            args.out.mkdir(parents=True)
            (args.out / "PACKET.md").write_text(text, "utf-8")
            _dump(args.out / "pages.json", shown)
            _dump(args.key, key)
            return 0
        key = _read_json(args.key)
        wanted = {
            item["citation_path"]
            for item in key["pages"].values()
            if item["citation_path"] is not None
        }
        records, refused = make_records(
            key,
            _stored_texts(args.provisions, wanted),
            [(path.name, path.read_bytes()) for path in args.verdicts],
        )
        if records:
            raw = add_records(
                args.file.read_bytes() if args.file.exists() else None,
                records,
                document=args.document,
            )
            args.file.parent.mkdir(parents=True, exist_ok=True)
            args.file.write_bytes(raw)
    except (pages.ActYearRecordError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for row in records:
        print(f"record: {row['citation_path']}")
    for citation, problems in sorted(refused.items()):
        print(f"no record: {citation}: {'; '.join(problems)}")
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
