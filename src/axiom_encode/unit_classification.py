"""Unit classification: one recorded status for every unit of a program document.

A program document is finished when every unit of it is encoded or excluded
with a recorded reason. This module decides, without a model and without an
encode, the small part of that classification that the unit's own structure
proves. It never decides by the absence of words, and when in doubt it does
not exclude: ``encode`` is the default.

Statuses

``excluded``
    The whole unit text parses, with nothing left over, as one structural
    class of document furniture, and every part of the text is accounted for
    by the grammar or by a heading of the bound corpus release. Only the
    classes in :data:`STRUCTURAL_CLASSES` can exclude a unit.
``needs_decision``
    A structural signal suggests a class that structure alone cannot prove
    (:data:`JUDGMENT_CLASSES`), and the unit prints no value. The record
    names the suspected class for a reviewed decision. This module never
    excludes such a unit, and such a record has no ``class``.
``encode``
    Everything else. The value guard forces it: a unit with a signal that
    prints any digit, number word, currency or rate mark, date or fraction
    is ``encode``, never ``needs_decision``. So is a unit with a character
    outside the alphabet that this module reads (:func:`is_readable`).

Two things are deliberately NOT structural proofs here:

- A text equal to its own corpus heading. In several ingests the heading of
  a leaf paragraph is the paragraph's own text, so equality proves nothing.
  ``heading_only`` is a judgment class.
- A reference list whose titles this module cannot find. A title is
  accounted for only when it is the corpus heading (or its leading words, in
  order) of the unit that its designator names. A title that is not found
  can restate a rule, so the unit goes to a decision or to ``encode``.

Three more limits hold for every structural class:

- A title that prints a value (a digit, a number word, a money or rate
  mark) is never furniture: a reference list, a navigation list or a
  document header with such a title is not excluded.
- A pointer is furniture only when the unit it names is in the release with
  body text and inside the scope of the classified documents, so that the
  named unit gets a record of its own.
- A document header is excluded only with its effective date parsed into
  the record (``effective_date``): the header is often the only statement
  of the date from which the other units of the document apply.

A reserved or repealed marker is read on a US citation path only, like the
reused forms. Its limit: a heading that opens with a number is taken as the
unit's designator, so ``65 Repealed.`` under a heading ``65 ...`` is a
marker; a number anywhere else in the heading is not a designator.

A record binds the unit's citation path, the sha256 of its body text, the
sha256 of its heading, the sha256 of the release headings that the proof
read, and :data:`RULES_VERSION`. A change of the text, of a heading the
proof read, or of these rules voids the record. Program relevance ("a rule
that no output of program P needs") is a different question and has no
status here: it is decided for each program from the program's outputs,
never from unit text.

A row without body text is a container (a section row that holds only a
heading); it gets no record and is counted in the document record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator, Mapping, Sequence

from axiom_encode.harness.non_computational import (
    _DESIGNATOR,
    _DESIGNATOR_TITLE_SEPARATOR,
    _DESIGNATORS,
    _GEORGIA_HEADER,
    _MONTH,
    _REFERENCE_LEAD_IN,
    _TITLE,
    _is_us_citation_path,
    _lines,
    _ordered_title_words,
    prove_non_computational,
)

SCHEMA = "axiom-encode/unit-classification/v1"
#: Version of the rules in this file. A record made by other rules is void.
RULES_VERSION = "3"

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
    "heading_only",
)

_REASONS: Mapping[str, str] = {
    "blank_page": "The unit is a blank-page notice.",
    "reference_list": "The unit is a list of manual references and titles.",
    "document_header": "The unit is the header block of its own document.",
    "authority_note": "The unit is an authority note with citations only.",
    "navigation_list": "The unit is a list of pointers to sibling units.",
    "reserved_section": "The unit is a reserved or repealed section marker.",
}


@dataclass(frozen=True)
class UnitClassification:
    """The classification of one corpus unit.

    ``unit_class`` is set only for ``excluded``; a suspicion lives in
    ``suspected_class`` alone, so a reader that tests ``class`` never counts
    an undecided unit as classified.
    """

    citation_path: str
    source_sha256: str
    status: str
    unit_class: str | None
    reason: str
    value_signal: bool
    items: int = 0
    suspected_class: str | None = None
    heading_sha256: str | None = None
    proof_inputs_sha256: str | None = None
    #: ``YYYY-MM`` of a document header; set for that class and no other.
    effective_date: str | None = None

    def __post_init__(self) -> None:
        if self.status == EXCLUDED:
            if self.unit_class not in STRUCTURAL_CLASSES:
                raise ValueError(
                    f"excluded needs a structural class, not {self.unit_class!r}"
                )
            if self.suspected_class is not None:
                raise ValueError("an excluded unit has no suspected class")
            if self.unit_class == "document_header" and not (
                self.effective_date and _YEAR_MONTH.fullmatch(self.effective_date)
            ):
                raise ValueError("a document header record keeps its effective date")
        elif self.status in (ENCODE, NEEDS_DECISION):
            if self.unit_class is not None:
                raise ValueError(f"{self.status} carries no class")
            if self.status == NEEDS_DECISION and (
                self.suspected_class not in JUDGMENT_CLASSES
            ):
                raise ValueError("needs_decision names a judgment class")
        else:
            raise ValueError(f"unknown status {self.status!r}")
        if self.effective_date is not None and self.unit_class != "document_header":
            raise ValueError("only a document header record has an effective date")

    def to_dict(self) -> dict[str, object]:
        return {
            "citation_path": self.citation_path,
            "source_sha256": self.source_sha256,
            "heading_sha256": self.heading_sha256,
            "proof_inputs_sha256": self.proof_inputs_sha256,
            "rules_version": RULES_VERSION,
            "status": self.status,
            "class": self.unit_class,
            "reason": self.reason,
            "decided_by": "structure" if self.status == EXCLUDED else None,
            "value_signal": self.value_signal,
            "suspected_class": self.suspected_class,
            "items": self.items,
            "effective_date": self.effective_date,
        }


_YEAR_MONTH = re.compile(r"(?:19|20)\d{2}-(?:0[1-9]|1[0-2])")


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

_MONEY_OR_RATE = re.compile(
    r"[$%\u00a2\u00a3\u20ac]|\bpercent(?:age)?\b|\bper\s?cent\b|\bdollars?\b|\bcents?\b",
    re.IGNORECASE,
)
_NUMBER_WORD = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million|billion|dozen|"
    r"half|halves|quarter|quarters|thirds?|fourths?|fifths?|sixths?|tenths?|"
    r"first|second|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"once|twice|thrice|double|triple|single|both)\b",
    re.IGNORECASE,
)
_DIGIT = re.compile(r"\d")

#: The characters this module reads. A unit with any other character is
#: opaque to the forms and the guard below: it is never excluded and never
#: sent to a decision.
_ALPHABET = re.compile(
    r"[\x20-\x7e\t\n\r\u2022\u25aa\u25e6\u00b7\u25cf\u2013\u2014\u2018\u2019\u201c\u201d\u00a7]*"
)


def is_readable(text: str) -> bool:
    """Whether every character of ``text`` is in the alphabet this module reads."""

    return _ALPHABET.fullmatch(text) is not None


def has_value_signal(body: str) -> bool:
    """Whether the unit prints something a rule could hold.

    Any digit (so every amount, count, date and fraction), a money or rate
    mark or word, or a spelled-out number. The guard is deliberately wide and
    only ever moves a unit toward ``encode``. A structural class that is
    proven first may contain digits that its own grammar accounts for (a
    manual designator, a date in a document header).
    """

    return bool(
        _DIGIT.search(body) or _MONEY_OR_RATE.search(body) or _NUMBER_WORD.search(body)
    )


# -- added structural forms -----------------------------------------------------

# Case is part of the form: the marker as a title-case or upper-case word.
_RESERVED = re.compile(r"[\[(]?(?:Reserved|RESERVED|Repealed|REPEALED)[\])]?\.?")
# A section designator: digit groups and single letters joined by `.`, `:`
# or `-`, with optional parenthesised parts (`10:87-3.19`, `65A-1.204`,
# `605-3`, `385.7(a)`), or one lettered marker (`A.`, `(a)`). No word: two
# letters in a row are never part of it.
_DESIGNATOR_PART = r"(?:\d+[A-Za-z]?|[A-Za-z]\d*)"
_NUMBERED_DESIGNATOR = re.compile(
    rf"\u00a7{{0,2}}{_DESIGNATOR_PART}"
    rf"(?:[.:\-]{_DESIGNATOR_PART}|\([0-9A-Za-z]{{1,3}}\))*\.?"
)
_LETTER_MARKER = re.compile(r"(?:[A-Za-z]\.|\([0-9A-Za-z]{1,3}\))")
_MAX_DESIGNATOR_TOKENS = 3


def _is_designator(token: str) -> bool:
    if _LETTER_MARKER.fullmatch(token):
        return True
    return (
        _NUMBERED_DESIGNATOR.fullmatch(token) is not None
        and _DIGIT.search(token) is not None
    )


def _designator_key(token: str) -> str:
    return token.strip("\u00a7().[]:").casefold()


def _heading_lead_designators(heading: str) -> list[str]:
    """The designators a heading opens with, before its first word."""

    lead: list[str] = []
    for part in heading.split():
        if not _is_designator(part):
            break
        lead.append(_designator_key(part))
    return lead


def _names_this_unit(token: str, citation_path: str, heading: str | None) -> bool:
    """Whether a leading designator is the unit's own, per the release.

    It is one of the designators that the unit's corpus heading opens with
    (``605-3`` and ``A.`` in ``605-3 A. Reserved``), or it stands in the
    unit's citation path between separators (``452-2`` in
    ``.../452-452-2-.../``, ``1435`` in ``.../keesm1435/``). A number that
    the release does not hold for this unit in one of these two places is
    not a designator: it can be a value (``65`` in ``Age 65``, ``2750`` in
    ``Resource limit 2750``, a date after the heading's words).
    """

    key = _designator_key(token)
    if not key:
        return False
    if heading and key in _heading_lead_designators(heading):
        return True
    before = r"(?<![0-9])" if key[0].isdigit() else r"(?<![0-9a-z])"
    return (
        re.search(before + re.escape(key) + r"(?![0-9a-z])", citation_path.casefold())
        is not None
    )


def _reserved_section(body: str, citation_path: str, heading: str | None) -> int:
    """1 when the whole text is a reserved or repealed marker, else 0.

    The marker may follow at most three section designators and nothing
    else, and each designator must be the unit's own in the release. A
    heading in words before the marker (``Strikers are ineligible:
    Repealed.``) is not a designator, so that text has no proof: the words
    stay visible to an encode or a decision. Read on a US citation path
    only: the marker words are English.
    """

    if not _is_us_citation_path(citation_path):
        return 0
    tokens = _normalized(body).split(" ")
    lead = 0
    while lead < len(tokens) - 1 and _is_designator(tokens[lead]):
        lead += 1
    if lead > _MAX_DESIGNATOR_TOKENS:
        return 0
    if not all(
        _names_this_unit(token, citation_path, heading) for token in tokens[:lead]
    ):
        return 0
    return 1 if _RESERVED.fullmatch(" ".join(tokens[lead:])) else 0


def _header_title_is_the_heading(body: str, heading: str | None) -> bool:
    """Whether a document header's policy title stands, in order, in the heading.

    The reused form accepts a title whose words are a subset of the heading
    words. Here the title's word sequence must be one run of the heading.
    """

    match = _GEORGIA_HEADER.fullmatch(_normalized(body))
    if match is None or not heading:
        return False
    title = _words(match.group("title"))
    words = _words(heading)
    return bool(title) and any(
        words[start : start + len(title)] == title
        for start in range(len(words) - len(title) + 1)
    )


_MONTH_NUMBER = {
    name: number
    for number, name in enumerate(
        (
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ),
        start=1,
    )
}
_HEADER_EFFECTIVE_DATE = re.compile(
    rf" Effective Date: (?P<month>{_MONTH}) (?P<year>(?:19|20)\d{{2}}) Chapter: "
)


def header_effective_date(body: str) -> str | None:
    """``YYYY-MM`` of a document header's one effective date, or ``None``.

    Strict: the header's own field, a month name and a four-digit year of
    this or the last century, exactly once.
    """

    found = _HEADER_EFFECTIVE_DATE.findall(_normalized(body))
    if len(found) != 1:
        return None
    month, year = found[0]
    return f"{year}-{_MONTH_NUMBER[month]:02d}"


def _header_title(body: str) -> str | None:
    match = _GEORGIA_HEADER.fullmatch(_normalized(body))
    return match.group("title") if match is not None else None


# An authority note may name a statute or an agency interpretation in words.
# Words are accepted only from these closed tables: a name that is not here
# can state anything (``Limit Is Doubled Act of 2025``).
_NAMED_AUTHORITY = re.compile(
    r"(?:[A-Z][a-z]+[ ]){1,4}Act[ ]of[ ]\d{4}"
    r"|(?:[A-Z][a-z]+[ ]){1,3}Office,[ ](?:[A-Z][a-z]+[ ]|and[ ]){1,6}Interpretation"
)
_KNOWN_ACTS = frozenset({"Food Stamp Act of 1977", "Food and Nutrition Act of 2008"})
_KNOWN_INTERPRETATION = re.compile(
    r"(?:Northeast|Mid-Atlantic|Southeast|Midwest|Southwest|Mountain Plains|Western)"
    r" Region Office, Food and Nutrition Service Interpretation"
)


def _authority_names_are_known(body: str) -> bool:
    """Whether every authority that the note names in words is a known one."""

    for line in body.splitlines():
        line = _normalized(line)
        if not line.startswith("Statutory Authority: "):
            continue
        for name in _NAMED_AUTHORITY.findall(line):
            if name not in _KNOWN_ACTS and not _KNOWN_INTERPRETATION.fullmatch(name):
                return False
    return True


# One reference item: titles first, each with its designators; or designators
# first and one title; or designators alone. Same pieces as the reused form.
_ITEM_LABEL = re.compile(r"[A-Z][a-z]+:[ ]")
_TITLE_FIRST = re.compile(
    rf"(?P<title>{_TITLE})[ ]?,[ ](?P<designators>{_DESIGNATORS})"
)
_DESIGNATORS_FIRST = re.compile(
    rf"(?P<designators>{_DESIGNATORS}){_DESIGNATOR_TITLE_SEPARATOR}(?P<title>{_TITLE})"
)
_DESIGNATORS_ONLY = re.compile(_DESIGNATORS)
_ONE_DESIGNATOR = re.compile(_DESIGNATOR)
_SECTION_OF_DESIGNATOR = re.compile(r"(?P<part>[A-Z]{2})[ ](?P<section>\d{5}\.\d{3})")
# The designator a corpus heading opens with (`POMS SI 00830.500:`, `B.`).
_HEADING_LEAD = re.compile(
    r"(?:POMS[ ])?[A-Z]{2}[ ]\d{5}\.\d{3}[A-Z]?[:.]?[ ]|[A-Z0-9]{1,3}\.[ ]"
)

ReferenceHeadings = Callable[[str], Sequence[str]]


def _reference_pairs(item: str) -> list[tuple[str | None, list[str]]] | None:
    """(title, designators) pairs of one reference item, or None."""

    text = item
    label = _ITEM_LABEL.match(text)
    if label:
        text = text[label.end() :]
    text = (
        re.sub(r"[ ]?[.,]$", "", text) if not _ONE_DESIGNATOR.fullmatch(text) else text
    )
    pairs: list[tuple[str | None, list[str]]] = []
    position = 0
    while position < len(text):
        match = _TITLE_FIRST.match(text, position)
        if match is None:
            break
        pairs.append(
            (match.group("title"), _ONE_DESIGNATOR.findall(match.group("designators")))
        )
        position = match.end()
        if position < len(text):
            if text[position] != " ":
                return None
            position += 1
    if pairs and position >= len(text):
        return pairs
    match = _DESIGNATORS_FIRST.fullmatch(text)
    if match is not None:
        return [
            (match.group("title"), _ONE_DESIGNATOR.findall(match.group("designators")))
        ]
    if _DESIGNATORS_ONLY.fullmatch(text) or _DESIGNATORS_ONLY.fullmatch(item):
        return [(None, _ONE_DESIGNATOR.findall(item))]
    return None


def _heading_title_words(heading: str) -> tuple[str, ...]:
    text = _normalized(heading)
    lead = _HEADING_LEAD.match(text)
    if lead:
        text = text[lead.end() :]
    return _ordered_title_words(text)


def reference_titles_proof(
    body: str, reference_headings: ReferenceHeadings | None
) -> tuple[int, dict[str, list[str]]] | None:
    """The proof that every title of a reference list is a release heading.

    Each title must be the corpus heading, or its leading words in order, of
    a unit that one of its own designators names, and ``reference_headings``
    gives only headings of units that are in the release with body text and
    in scope (see :func:`manual_reference_headings`). A title that prints a
    value is never proven. An item of designators alone has no title to
    prove. Returns the item count and the headings
    read (for the record), or ``None`` when any title is not found: a title
    that the release does not hold can restate a rule.
    """

    items = _lines(body)
    if items and _REFERENCE_LEAD_IN.fullmatch(items[0]):
        items = items[1:]
    if not items:
        return None
    read: dict[str, list[str]] = {}
    for item in items:
        pairs = _reference_pairs(item)
        if pairs is None:
            return None
        for title, designators in pairs:
            if not designators:
                return None
            if title is None:
                continue
            if reference_headings is None:
                return None
            words = _ordered_title_words(title)
            if not words:
                return None
            if has_value_signal(title):
                return None
            found = False
            for designator in designators:
                section = _SECTION_OF_DESIGNATOR.match(designator)
                if section is None:
                    return None
                key = f"{section.group('part')} {section.group('section')}"
                if key not in read:
                    read[key] = sorted(set(reference_headings(key)))
                for heading in read[key]:
                    heading_words = _heading_title_words(heading)
                    if heading_words and heading_words[: len(words)] == words:
                        found = True
            if not found:
                return None
    return len(items), read


def _heading_only(body: str, heading: str | None) -> bool:
    """Whether the text is its own corpus heading and nothing else.

    A SIGNAL for a reviewed decision, never a proof: in several ingests the
    corpus heading of a leaf paragraph is the paragraph's own text. The word
    sequence of the text equals the word sequence of the heading, or of the
    heading without one leading designator that the text also lacks.
    """

    if not heading:
        return False
    text_words = _words(body)
    heading_words = _words(heading)
    if not text_words or not heading_words:
        return False
    if text_words == heading_words:
        return True
    for longer, shorter in ((heading_words, text_words), (text_words, heading_words)):
        if len(longer) == len(shorter) + 1 and longer[1:] == shorter:
            lead = longer[0]
            if len(lead) == 1 or any(character.isdigit() for character in lead):
                return True
    return False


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
    if _heading_only(body, heading):
        return "heading_only"
    return None


# -- classification -------------------------------------------------------------


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _without_designators(body: str) -> str:
    return _ONE_DESIGNATOR.sub(" ", body)


def classify_unit(
    citation_path: str,
    body: str,
    *,
    heading: str | None = None,
    sibling_headings: Sequence[str] | None = None,
    reference_headings: ReferenceHeadings | None = None,
) -> UnitClassification:
    """Classify one unit from its own text and the release's headings.

    ``reference_headings`` maps a manual designator (``SI 00830.500``) to the
    release headings of that section and of its units; a reference list is
    proven only through it. ``sibling_headings`` and ``reference_headings``
    must hold only units that are in the release with body text and inside
    the scope of the classified documents: :func:`classify_rows` builds both
    that way.
    """

    digest = source_sha256(body)
    heading_digest = source_sha256(heading) if heading is not None else None
    value = has_value_signal(body)
    readable = is_readable(body) and (heading is None or is_readable(heading))
    siblings = sorted(sibling_headings or ())

    def record(
        status,
        unit_class,
        reason,
        *,
        items=0,
        suspected=None,
        inputs=None,
        effective=None,
    ):
        return UnitClassification(
            citation_path,
            digest,
            status,
            unit_class,
            reason,
            value,
            items,
            suspected,
            heading_digest,
            _sha256_json(inputs) if inputs is not None else None,
            effective,
        )

    if readable:
        proof = prove_non_computational(
            body,
            corpus_citation_path=citation_path,
            unit_heading=heading,
            sibling_headings=siblings,
        )
        if proof is not None and proof.kind == "reference_list":
            titles = reference_titles_proof(body, reference_headings)
            if titles is not None:
                return record(
                    EXCLUDED,
                    "reference_list",
                    _REASONS["reference_list"],
                    items=titles[0],
                    inputs={"heading": heading, "reference_headings": titles[1]},
                )
            # A title that the release does not hold, or that prints a
            # value, can restate a rule.
            if has_value_signal(_without_designators(body)):
                return record(
                    ENCODE,
                    None,
                    "A reference title is not proven as the heading of the unit "
                    "it names, and the unit prints a value: encode.",
                    suspected="citation_list",
                )
            return record(
                NEEDS_DECISION,
                None,
                "A reference title is not a heading of the unit its designator "
                "names; a reviewed decision is required.",
                suspected="citation_list",
            )
        if (
            proof is not None
            and proof.kind == "document_header"
            and not _header_title_is_the_heading(body, heading)
        ):
            proof = None
        effective = None
        if proof is not None and proof.kind == "document_header":
            # The header is the statement of the document's effective date:
            # no parsed date in the record, no exclusion. A title that
            # prints a value is not furniture either.
            effective = header_effective_date(body)
            if effective is None or has_value_signal(_header_title(body) or ""):
                proof = None
        if proof is not None and proof.kind == "navigation_list" and value:
            # A pointer whose title prints a value is not furniture.
            proof = None
        if (
            proof is not None
            and proof.kind == "authority_note"
            and not _authority_names_are_known(body)
        ):
            proof = None
        if proof is not None and proof.kind in STRUCTURAL_CLASSES:
            inputs = {"heading": heading, "sibling_headings": siblings}
            if effective is not None:
                inputs["effective_date"] = effective
            return record(
                EXCLUDED,
                proof.kind,
                _REASONS[proof.kind],
                items=proof.items,
                inputs=inputs,
                effective=effective,
            )
        if _reserved_section(body, citation_path, heading):
            return record(
                EXCLUDED,
                "reserved_section",
                _REASONS["reserved_section"],
                items=1,
                inputs={"heading": heading},
            )

    suspicion = suspected_class(body, heading)
    if suspicion is not None and readable and not value:
        return record(
            NEEDS_DECISION,
            None,
            f"Structure suggests {suspicion.replace('_', ' ')}; a reviewed "
            "decision is required.",
            suspected=suspicion,
        )
    if not readable:
        reason = "The unit has a character this classifier does not read: encode."
    elif suspicion is not None:
        reason = (
            f"Structure suggests {suspicion.replace('_', ' ')}, but the unit "
            "prints a value: encode."
        )
    else:
        reason = "No structural class is proven: encode."
    return record(ENCODE, None, reason, suspected=suspicion)


# -- corpus rows ----------------------------------------------------------------


@dataclass(frozen=True)
class CorpusRow:
    citation_path: str
    heading: str | None
    body: str


def _json_rows(paths: Iterable[Path]) -> Iterator[dict]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        yield row


def read_provision_rows(paths: Iterable[Path]) -> Iterator[CorpusRow]:
    """Rows with body text from provisions JSONL files of a corpus checkout."""

    for row in _json_rows(paths):
        body = row.get("body")
        citation = row.get("citation_path")
        if not isinstance(body, str) or not body.strip():
            continue
        if not isinstance(citation, str) or not citation:
            continue
        heading = row.get("heading")
        yield CorpusRow(citation, heading if isinstance(heading, str) else None, body)


def read_headings(paths: Iterable[Path]) -> dict[str, str]:
    """The heading of every row, with or without body text."""

    headings: dict[str, str] = {}
    for row in _json_rows(paths):
        citation = row.get("citation_path")
        heading = row.get("heading")
        if isinstance(citation, str) and citation and isinstance(heading, str):
            if heading.strip():
                headings.setdefault(citation, heading)
    return headings


def _parent(citation_path: str) -> str:
    return citation_path.rsplit("/", 1)[0] if "/" in citation_path else ""


def manual_reference_headings(
    headings: Mapping[str, str], *, names_a_unit: Callable[[str], bool]
) -> ReferenceHeadings:
    """Headings of an SSA POMS section and of its units, by designator.

    ``names_a_unit`` says whether a citation path is a unit that a pointer
    may name: in the release with body text (its own or of a unit under it)
    and inside the scope of the classified documents. A heading of any other
    row proves no title.
    """

    children: dict[str, list[str]] = {}
    for citation_path, heading in headings.items():
        if names_a_unit(citation_path):
            children.setdefault(_parent(citation_path), []).append(heading)

    def lookup(designator: str) -> Sequence[str]:
        match = _SECTION_OF_DESIGNATOR.fullmatch(designator)
        if match is None:
            return ()
        path = (
            f"us/manual/ssa/poms/{match.group('part').lower()}/{match.group('section')}"
        )
        found = list(children.get(path, ()))
        if path in headings and names_a_unit(path):
            found.append(headings[path])
        return found

    return lookup


def classify_rows(
    rows: Sequence[CorpusRow],
    *,
    scope_prefixes: Sequence[str] = (),
    headings: Mapping[str, str] | None = None,
) -> list[UnitClassification]:
    """Classify every row under one of ``scope_prefixes`` (all rows if empty).

    Sibling headings are the headings of the other rows under the same parent
    path in the same row set. ``headings`` holds the heading of every row of
    the release, also of rows without a body; a reference list is proven
    against the headings of units that have body text and are in scope, and
    a navigation list against sibling rows in scope (every row here has a
    body). Two rows with one citation path and different text have no
    single record: that is refused. An exact duplicate is read once.
    """

    unique: dict[str, CorpusRow] = {}
    for row in rows:
        seen = unique.get(row.citation_path)
        if seen is None:
            unique[row.citation_path] = row
        elif seen.body != row.body or seen.heading != row.heading:
            raise ValueError(
                f"two rows with different text share {row.citation_path!r}"
            )
    rows = list(unique.values())
    by_parent: dict[str, list[CorpusRow]] = {}
    for row in rows:
        by_parent.setdefault(_parent(row.citation_path), []).append(row)
    known = dict(headings or {})
    for row in rows:
        if row.heading:
            known.setdefault(row.citation_path, row.heading)

    def in_scope(citation_path: str) -> bool:
        if not scope_prefixes:
            return True
        return any(
            citation_path == prefix or citation_path.startswith(prefix + "/")
            for prefix in scope_prefixes
        )

    # A path has text when a row with a body is at it or under it.
    with_text: set[str] = set()
    for row in rows:
        path = row.citation_path
        while path and path not in with_text:
            with_text.add(path)
            path = _parent(path)

    def names_a_unit(citation_path: str) -> bool:
        return citation_path in with_text and in_scope(citation_path)

    lookup = manual_reference_headings(known, names_a_unit=names_a_unit)

    result: list[UnitClassification] = []
    for row in rows:
        if not in_scope(row.citation_path):
            continue
        siblings = [
            other.heading
            for other in by_parent[_parent(row.citation_path)]
            if other.citation_path != row.citation_path
            and other.heading
            and in_scope(other.citation_path)
        ]
        result.append(
            classify_unit(
                row.citation_path,
                row.body,
                heading=row.heading,
                sibling_headings=siblings,
                reference_headings=lookup,
            )
        )
    return result


def summarize(records: Sequence[UnitClassification]) -> dict[str, object]:
    counts: dict[str, int] = {ENCODE: 0, EXCLUDED: 0, NEEDS_DECISION: 0}
    by_class: dict[str, int] = {}
    by_suspected: dict[str, int] = {}
    for record in records:
        counts[record.status] += 1
        if record.status == EXCLUDED:
            by_class[record.unit_class] = by_class.get(record.unit_class, 0) + 1
        elif record.status == NEEDS_DECISION:
            name = record.suspected_class
            by_suspected[name] = by_suspected.get(name, 0) + 1
    return {
        "units": len(records),
        **counts,
        "excluded_by_class": dict(sorted(by_class.items())),
        "needs_decision_by_suspected_class": dict(sorted(by_suspected.items())),
    }


def document_record(
    document: str,
    records: Sequence[UnitClassification],
    *,
    release: str,
    rows_without_body: int = 0,
) -> dict[str, object]:
    if not release or not release.strip():
        raise ValueError("a record names its corpus release")
    return {
        "schema": SCHEMA,
        "rules_version": RULES_VERSION,
        "document": document,
        "corpus_release": release,
        "rows_without_body": rows_without_body,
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
    parser.add_argument(
        "--release", required=True, help="corpus release name, bound in the record"
    )
    parser.add_argument("--out", type=Path, help="write the record here (JSON)")
    args = parser.parse_args(argv)

    rows = list(read_provision_rows(args.provisions))
    headings = read_headings(args.provisions)
    records = classify_rows(rows, scope_prefixes=args.document, headings=headings)
    name = args.document[0] if len(args.document) == 1 else ",".join(args.document)
    with_body = {row.citation_path for row in rows}

    def in_scope(citation_path: str) -> bool:
        return not args.document or any(
            citation_path == prefix or citation_path.startswith(prefix + "/")
            for prefix in args.document
        )

    containers = sum(1 for path in headings if path not in with_body and in_scope(path))
    record = document_record(
        name, records, release=args.release, rows_without_body=containers
    )
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
        print(json.dumps(record["summary"], sort_keys=True))
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
