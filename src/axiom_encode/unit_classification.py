"""Unit classification: one recorded status for every unit of a program document.

A program document is finished when every unit of it is encoded or excluded
with a recorded reason. This module decides, without a model and without an
encode, the part of that classification that the unit's own structure proves.
It never decides by the absence of words.

Statuses

``excluded``
    The whole unit text parses, with nothing left over, as one structural
    class of document furniture. Only the classes in
    :data:`STRUCTURAL_CLASSES` can exclude a unit. Each is a positive grammar
    over the whole text; the unit heading and the sibling headings come from
    the corpus release, never from a model.
``needs_decision``
    A structural signal suggests a class that structure alone cannot prove
    (:data:`JUDGMENT_CLASSES`). The record names the suspected class for a
    reviewed decision. This module never excludes such a unit.
``encode``
    Everything else. It is the default, and the value guard forces it: a unit
    that prints an amount, a rate, a count or a date outside the grammar of a
    structural class is never ``excluded`` and never ``needs_decision``.

A record binds the unit's citation path and the sha256 of its body text, so a
text change voids the record. Program relevance ("a rule that no output of
program P needs") is a different question and has no status here: it is
decided for each program from the program's outputs, never from unit text.

The structural proofs of :mod:`axiom_encode.harness.non_computational` are
reused unchanged; this module adds two forms (``reserved_section`` and
``heading_only``) and the record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from axiom_encode.harness.non_computational import prove_non_computational

SCHEMA = "axiom-encode/unit-classification/v1"

ENCODE = "encode"
EXCLUDED = "excluded"
NEEDS_DECISION = "needs_decision"

#: Classes that structure alone proves. Only these exclude a unit.
STRUCTURAL_CLASSES: tuple[str, ...] = (
    "blank_page",
    "reference_list",
    "document_header",
    "authority_note",
    "navigation_list",
    "reserved_section",
    "heading_only",
)

#: Classes that need a reviewed decision. A signal names one as a suspicion.
JUDGMENT_CLASSES: tuple[str, ...] = (
    "page_frame",
    "page_fragment",
    "history_note",
    "table_of_contents",
    "citation_list",
    "rule_of_construction",
    "purpose_or_scope",
    "glossary",
    "form_or_screen",
    "worked_example",
)

_REASONS: Mapping[str, str] = {
    "blank_page": "The unit is a blank-page notice.",
    "reference_list": "The unit is a list of manual references and titles.",
    "document_header": "The unit is the header block of its own document.",
    "authority_note": "The unit is an authority note with citations only.",
    "navigation_list": "The unit is a list of pointers to sibling units.",
    "reserved_section": "The unit is a reserved or repealed section marker.",
    "heading_only": "The unit text only repeats its own corpus heading.",
}


@dataclass(frozen=True)
class UnitClassification:
    """The classification of one corpus unit."""

    citation_path: str
    source_sha256: str
    status: str
    unit_class: str | None
    reason: str
    value_signal: bool
    items: int = 0
    suspected_class: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "citation_path": self.citation_path,
            "source_sha256": self.source_sha256,
            "status": self.status,
            "class": self.unit_class,
            "reason": self.reason,
            "decided_by": "structure" if self.status == EXCLUDED else None,
            "value_signal": self.value_signal,
            "suspected_class": self.suspected_class,
            "items": self.items,
        }


def source_sha256(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> list[str]:
    # A dotted or colon-joined designator (`273.9`, `10:87-3.19`) is one token.
    return [
        word.casefold()
        for word in re.findall(r"[A-Za-z0-9]+(?:[.:-][A-Za-z0-9]+)*", text)
    ]


# -- the value guard ------------------------------------------------------------

_MONEY_OR_RATE = re.compile(r"[$%]|\bpercent(?:age)?\b|\bper\s?cent\b", re.IGNORECASE)
_NUMBER_WORD = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"twenty|thirty|forty|fifty|sixty|ninety|hundred|thousand|half|"
    r"first|second|third)\b",
    re.IGNORECASE,
)
_DIGIT = re.compile(r"\d")


def has_value_signal(body: str) -> bool:
    """Whether the unit prints something a rule could hold.

    A digit, a money or rate mark, or a spelled-out number. The guard is
    deliberately wide: it only ever moves a unit toward ``encode``. A
    structural class that is proven first may contain digits that its own
    grammar accounts for (a manual designator, a date in a header).
    """

    return bool(
        _DIGIT.search(body) or _MONEY_OR_RATE.search(body) or _NUMBER_WORD.search(body)
    )


_FURNITURE_NUMBER = re.compile(
    r"\(?\b\d{1,2}/(?:\d{1,2}/)?\d{2,4}\b\)?"  # a date, with or without a day
    r"|\b(?:19|20)\d{2}\b"  # a year
    r"|\b(?:Page|Chapter|Section|Part|Subchapter|Appendix)[ ][\dIVXivx]+(?:\.\d+)*"
    r"(?:[ ]of[ ]\d+)?"
)


def prints_amount(body: str) -> bool:
    """Whether the unit prints an amount, a rate or a count.

    Narrower than :func:`has_value_signal`: dates, years and the page,
    chapter and section numbers of document furniture are not amounts, and a
    spelled-out number is not taken as one. It only decides whether a unit
    with a structural signal goes to a reviewed decision or straight to
    ``encode``; it never excludes a unit.
    """

    text = _FURNITURE_NUMBER.sub(" ", body)
    return bool(_DIGIT.search(text) or _MONEY_OR_RATE.search(text))


# -- added structural forms -----------------------------------------------------

_RESERVED = re.compile(
    r"[\[(]?(?:Reserved|RESERVED|Repealed|REPEALED)[\])]?\.?",
)


def _reserved_section(body: str, heading: str | None) -> int:
    """1 when the whole text is a reserved or repealed marker, else 0.

    The marker may follow the unit's own heading, repeated word for word.
    """

    text = _normalized(body)
    if heading:
        head = _normalized(heading)
        if head and text.casefold().startswith(head.casefold()):
            rest = text[len(head) :].lstrip(" .:-–—")
            if rest:
                text = rest
    return 1 if _RESERVED.fullmatch(text) else 0


def _heading_only(body: str, heading: str | None) -> int:
    """1 when the text is its own corpus heading and nothing else, else 0.

    The word sequence of the text equals the word sequence of the heading, or
    of the heading without a leading designator that the text also lacks.
    A text that adds one word to its heading has no proof.
    """

    if not heading:
        return 0
    text_words = _words(body)
    heading_words = _words(heading)
    if not text_words or not heading_words:
        return 0
    if text_words == heading_words:
        return 1
    # The heading may carry a leading designator (`A.`, `273.9`) that the
    # body omits, or the body may carry it and the heading omit it. Only one
    # leading token may differ, and it must be a designator: a single letter
    # or a token with a digit.
    for longer, shorter in ((heading_words, text_words), (text_words, heading_words)):
        if len(longer) == len(shorter) + 1 and longer[1:] == shorter:
            lead = longer[0]
            if len(lead) == 1 or any(character.isdigit() for character in lead):
                return 1
    return 0


def _title_prints_value(body: str) -> bool:
    """Whether a heading-only text prints a value outside a leading designator.

    A heading such as ``Maximum allotment $291`` states an amount; a unit
    that repeats it is not furniture. The one leading token of a designator
    (``273.9``, ``A.``) is not a value.
    """

    text = _normalized(body)
    lead = re.match(r"[\w.:()-]+[ ]", text)
    if lead and (_DIGIT.search(lead.group()) or len(lead.group().strip(". ")) == 1):
        text = text[lead.end() :]
    return has_value_signal(text)


# -- structural signals for a reviewed decision ---------------------------------

_PAGE_HEADING = re.compile(r"Page \d+", re.IGNORECASE)
_HEADING_SIGNALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("history_note", re.compile(r"\(Reserved\)|\bHistor(?:y|ical Note)\b")),
    (
        "table_of_contents",
        re.compile(r"(?:Table of )?Contents|Index", re.IGNORECASE),
    ),
    (
        "citation_list",
        re.compile(
            r"(?:[A-Z]\. )?(?:References|Related references|Citations|Authority)",
            re.IGNORECASE,
        ),
    ),
    (
        "glossary",
        re.compile(r"(?:[A-Z]\. )?(?:Definitions|Glossary|Acronyms)", re.IGNORECASE),
    ),
    (
        "purpose_or_scope",
        re.compile(
            r"(?:[A-Z]\. )?(?:Purpose|Scope|Overview|Introduction|Background)",
            re.IGNORECASE,
        ),
    ),
    ("worked_example", re.compile(r"(?:[A-Z]\. )?Examples?\b.*", re.IGNORECASE)),
)
_FULL_HEADING_SIGNALS = frozenset(
    {"table_of_contents", "citation_list", "glossary", "purpose_or_scope"}
)
_DOTTED_LEADER = re.compile(r"\.{4,}\s*\d+\s*$")
_CONSTRUCTION = re.compile(
    r"Nothing in (?:this|paragraphs?|sections?|subsections?|subchapter|chapter|part)\b"
    r".{0,200}?\bshall be construed\b",
    re.DOTALL,
)
_CITATIONS_LEAD = re.compile(r"(?:CITATIONS|Citations):")


def suspected_class(body: str, heading: str | None) -> str | None:
    """A judgment class that the unit's structure suggests, or ``None``.

    A suggestion routes the unit to a reviewed decision. It never excludes.
    """

    text = body.strip()
    head = _normalized(heading) if heading else ""
    lines = [line for line in text.splitlines() if line.strip()]
    if head and _PAGE_HEADING.fullmatch(head):
        if text[:1].islower():
            return "page_fragment"
        if len(lines) <= 6 and not re.search(r"[a-z)][.;:](?:\s|$)", text):
            return "page_frame"
    if len(lines) >= 3 and sum(1 for line in lines if _DOTTED_LEADER.search(line)) >= 3:
        return "table_of_contents"
    if _CITATIONS_LEAD.match(text):
        return "citation_list"
    if _CONSTRUCTION.match(text):
        return "rule_of_construction"
    for name, pattern in _HEADING_SIGNALS:
        if not head:
            break
        if name in _FULL_HEADING_SIGNALS:
            if pattern.fullmatch(head):
                return name
        elif name == "worked_example":
            if pattern.fullmatch(head):
                return name
        elif pattern.search(head):
            return name
    return None


#: The most words of one reference item for a structural exclusion. A section
#: title is short; a longer item reads as a sentence.
MAX_REFERENCE_ITEM_WORDS = 12


def _long_item(body: str) -> bool:
    return any(
        len(re.findall(r"[A-Za-z][A-Za-z'’/-]*", line)) > MAX_REFERENCE_ITEM_WORDS
        for line in body.splitlines()
    )


# -- classification -------------------------------------------------------------


def classify_unit(
    citation_path: str,
    body: str,
    *,
    heading: str | None = None,
    sibling_headings: Sequence[str] | None = None,
) -> UnitClassification:
    """Classify one unit from its own text and the release's headings."""

    digest = source_sha256(body)
    value = has_value_signal(body)

    proof = prove_non_computational(
        body,
        corpus_citation_path=citation_path,
        unit_heading=heading,
        sibling_headings=sibling_headings,
    )
    if proof is not None and proof.kind == "reference_list" and _long_item(body):
        # A reference whose title runs as long as a sentence can restate the
        # rule of the section it points to. Structure does not prove that it
        # states none: a reviewed decision decides.
        return UnitClassification(
            citation_path,
            digest,
            NEEDS_DECISION,
            "citation_list",
            "A reference item is as long as a sentence; a reviewed decision "
            "is required.",
            value,
            suspected_class="citation_list",
        )
    if proof is not None:
        return UnitClassification(
            citation_path,
            digest,
            EXCLUDED,
            proof.kind,
            _REASONS[proof.kind],
            value,
            proof.items,
        )
    for name, form in (
        ("reserved_section", _reserved_section),
        ("heading_only", _heading_only),
    ):
        items = form(body, heading)
        if items and name == "heading_only" and _title_prints_value(body):
            items = 0
        if items:
            return UnitClassification(
                citation_path, digest, EXCLUDED, name, _REASONS[name], value, items
            )

    suspicion = suspected_class(body, heading)
    if suspicion is not None and not prints_amount(body):
        return UnitClassification(
            citation_path,
            digest,
            NEEDS_DECISION,
            suspicion,
            f"Structure suggests {suspicion.replace('_', ' ')}; a reviewed "
            "decision is required.",
            value,
            suspected_class=suspicion,
        )
    if suspicion is not None:
        reason = (
            f"Structure suggests {suspicion.replace('_', ' ')}, but the unit "
            "prints an amount: encode."
        )
    else:
        reason = "No structural class is proven: encode."
    return UnitClassification(
        citation_path, digest, ENCODE, None, reason, value, suspected_class=suspicion
    )


# -- corpus rows ----------------------------------------------------------------


@dataclass(frozen=True)
class CorpusRow:
    citation_path: str
    heading: str | None
    body: str


def read_provision_rows(paths: Iterable[Path]) -> Iterator[CorpusRow]:
    """Rows with body text from provisions JSONL files of a corpus checkout."""

    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                body = row.get("body")
                citation = row.get("citation_path")
                if not isinstance(body, str) or not body.strip():
                    continue
                if not isinstance(citation, str) or not citation:
                    continue
                heading = row.get("heading")
                yield CorpusRow(
                    citation, heading if isinstance(heading, str) else None, body
                )


def _parent(citation_path: str) -> str:
    return citation_path.rsplit("/", 1)[0] if "/" in citation_path else ""


def classify_rows(
    rows: Sequence[CorpusRow], *, scope_prefixes: Sequence[str] = ()
) -> list[UnitClassification]:
    """Classify every row under one of ``scope_prefixes`` (all rows if empty).

    Sibling headings are the headings of the other rows under the same parent
    path in the same row set.
    """

    by_parent: dict[str, list[CorpusRow]] = {}
    for row in rows:
        by_parent.setdefault(_parent(row.citation_path), []).append(row)

    def in_scope(citation_path: str) -> bool:
        if not scope_prefixes:
            return True
        return any(
            citation_path == prefix or citation_path.startswith(prefix + "/")
            for prefix in scope_prefixes
        )

    result: list[UnitClassification] = []
    for row in rows:
        if not in_scope(row.citation_path):
            continue
        siblings = [
            other.heading
            for other in by_parent[_parent(row.citation_path)]
            if other.citation_path != row.citation_path and other.heading
        ]
        result.append(
            classify_unit(
                row.citation_path,
                row.body,
                heading=row.heading,
                sibling_headings=siblings,
            )
        )
    return result


def summarize(records: Sequence[UnitClassification]) -> dict[str, object]:
    counts: dict[str, int] = {ENCODE: 0, EXCLUDED: 0, NEEDS_DECISION: 0}
    by_class: dict[str, int] = {}
    for record in records:
        counts[record.status] += 1
        if record.unit_class is not None:
            key = f"{record.status}:{record.unit_class}"
            by_class[key] = by_class.get(key, 0) + 1
    return {"units": len(records), **counts, "by_class": dict(sorted(by_class.items()))}


def document_record(
    document: str,
    records: Sequence[UnitClassification],
    *,
    release: str | None = None,
) -> dict[str, object]:
    return {
        "schema": SCHEMA,
        "document": document,
        "corpus_release": release,
        "summary": summarize(records),
        "units": [record.to_dict() for record in records],
    }


# -- command --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m axiom_encode.unit_classification",
        description=(
            "Classify the units of a document from provisions JSONL files. "
            "Reads only; calls no model."
        ),
    )
    parser.add_argument(
        "provisions", nargs="+", type=Path, help="provisions JSONL files"
    )
    parser.add_argument(
        "--document",
        action="append",
        default=[],
        help="citation-path prefix of a document in scope (repeatable)",
    )
    parser.add_argument("--release", help="corpus release name, for the record")
    parser.add_argument("--out", type=Path, help="write the record here (JSON)")
    args = parser.parse_args(argv)

    rows = list(read_provision_rows(args.provisions))
    records = classify_rows(rows, scope_prefixes=args.document)
    name = args.document[0] if len(args.document) == 1 else ",".join(args.document)
    record = document_record(name, records, release=args.release)
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps(record["summary"], sort_keys=True))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
