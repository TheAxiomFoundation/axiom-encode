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

Two forms are read with the complete-source analyzers (the same readers the
complete-source gate runs), on a US path only. Neither excludes: each was
tried as an exclusion class and refused, because neither can be proven
strictly by structure.

``notice_contents``
    The whole text is a notice-contents list: a lead-in that says a notice
    includes "the following", then lettered or numbered items in sequence,
    each a statement or an explanation the notice gives. With no value
    outside its section-sign citations (the wide guard plus month names)
    and nothing that numeric recall demands, the analyzers find no number,
    formula, computation or imperative operation, it is ``needs_decision``:
    an eligibility condition (``households with an elderly member are
    exempt``) or a time limit (``benefits end on the last day``) can be
    stated without a condition word or a digit. Otherwise ``encode``. A
    procedure paragraph without this form is never routed for printing no
    value.
``worked_example``
    The release or the block itself marks it as an example, the block is
    about persons (a personal pronoun), every sentence names one of the
    example's persons or is arithmetic on the example's own figures (see
    :func:`worked_example_sentences`), and the analyzers read no condition
    and no imperative operation. Such a block is still ``encode`` when it
    prints a value, with ``worked_example`` as its suspected class: a rule
    value or a rule sentence can sit in a sentence that names a person
    (``the gross limit for Ann's size is $2,152``). Without a value it is
    ``needs_decision``.
"""

from __future__ import annotations

import argparse
import functools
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
    NON_COMPUTATIONAL_KINDS,
    _is_us_citation_path,
    _lines,
    _ordered_title_words,
    prove_non_computational,
)

SCHEMA = "axiom-encode/unit-classification/v1"
#: Version of the rules in this file. A record made by other rules is void.
RULES_VERSION = "4"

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

#: The classes that :func:`prove_non_computational` proves. A proof of any
#: other kind never excludes here.
_PROOF_FORM_CLASSES = frozenset(NON_COMPUTATIONAL_KINDS)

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
    "notice_contents",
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


# -- what the computation analyzers read ------------------------------------------


@dataclass(frozen=True)
class _ComputationEvidence:
    """What the complete-source analyzers find in a unit text.

    The same readers that the complete-source gate runs on an encode, with
    every condition counted: ``conditions`` uses the control-branch reader
    with its US-manual numeric-only filter off, so a nonnumeric ``if``,
    ``when`` or ``unless`` sentence counts too.
    """

    formulas: int
    conditions: int
    explicit_computation: bool
    imperative_operations: int
    numbers: int


def _computation_evidence(body: str, citation_path: str) -> _ComputationEvidence | None:
    """The analyzers' reading of ``body``, or ``None`` when they cannot read it.

    ``None`` never excludes: the caller treats an unreadable text as one that
    may compute.
    """

    from axiom_encode.harness import source_completeness as completeness
    from axiom_encode.harness.validator_pipeline import (
        _numeric_profile_for_citation_path,
        extract_typed_numeric_inventory_occurrences_from_text,
    )

    extract = functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text,
        profile=_numeric_profile_for_citation_path(citation_path),
    )
    try:
        branches = completeness.recognize_source_structure(
            body, corpus_citation_path=citation_path
        )
        formulas = completeness._source_formula_branches(
            body,
            corpus_citation_path=citation_path,
            branches=branches,
            active_branches=branches,
            deferred_paths=set(),
        )
        conditions = completeness._source_control_branches(
            body,
            branches=branches,
            active_branches=branches,
            deferred_paths=set(),
            formula_branches=formulas,
            extract_numeric_occurrences=extract,
            numeric_exception_controls_only=False,
            corpus_citation_path=citation_path,
        )
        explicit = completeness.source_states_explicit_computation(
            body, corpus_citation_path=citation_path
        )
        imperative = completeness._source_imperative_arithmetic_operations(body)
        numbers = completeness.complete_source_numeric_recall_occurrences(
            body,
            corpus_citation_path=citation_path,
            extract_numeric_occurrences=extract,
        )
    except Exception:  # noqa: BLE001 - an unread text is never excluded
        return None
    return _ComputationEvidence(
        len(formulas), len(conditions), bool(explicit), len(imperative), len(numbers)
    )


# -- notice_contents: the statements a notice must contain -----------------------
#
# One positive form: a lead-in sentence that names a notice and says that it
# includes "the following", then two or more lettered or numbered items, in
# sequence, each one a statement or an explanation that the notice gives.
# It never excludes (see the module docstring): with no value it goes to a
# decision, with a value it is ``encode``.

_LEAD_WORD = r"[A-Za-z][A-Za-z'’-]*"
_NOTICE_NAME = rf"(?:{_LEAD_WORD}[ ]){{0,4}}notices?(?:[ ]\([A-Z]{{1,6}}\))?"
_CONTAINS_THE_FOLLOWING = (
    r"(?:includes|contains|(?:must|shall)[ ](?:include|contain))"
    r"[ ]the[ ]following(?:[ ]information)?:"
)
_NOTICE_CONTENTS_LEAD_IN = re.compile(
    rf"(?:The|Each|An?)[ ](?:{_LEAD_WORD}[ ]){{0,5}}(?:must|shall|will)[ ]"
    rf"(?:issue|send|provide|mail|give)[ ](?:an?|the)[ ]{_NOTICE_NAME}"
    rf"(?:[ ]to[ ](?:the|each|an?)[ ](?:{_LEAD_WORD}[ ]){{0,2}}{_LEAD_WORD})?"
    rf"[ ](?:that|which)[ ]{_CONTAINS_THE_FOLLOWING}"
    rf"|(?:The|Each|An?)[ ]{_NOTICE_NAME}[ ]{_CONTAINS_THE_FOLLOWING}"
)
_NOTICE_ITEM = re.compile(
    r"\((?P<marker>[a-z]|[1-9][0-9]?)\)[ ](?:A[ ]statement|An[ ]explanation)\b.*"
)
_SECTION_SIGN_CITATION = re.compile(r"§{1,2}[ ]?\d+(?:\.\d+)*(?:\([0-9A-Za-z]{1,4}\))*")
_MONTH_NAME = re.compile(rf"\b{_MONTH}\b")


def _items_in_sequence(markers: Sequence[str]) -> bool:
    if all(marker.isdigit() for marker in markers):
        return [int(marker) for marker in markers] == list(range(1, len(markers) + 1))
    return list(markers) == [chr(ord("a") + index) for index in range(len(markers))]


def notice_contents_items(body: str) -> int:
    """The item count when the whole text is a notice-contents list, else 0.

    The first line is the lead-in; every other non-empty line is one item.
    Each item but the last ends with ``;`` (optionally ``and`` or ``or``),
    the last with a period.
    """

    lines = [_normalized(line) for line in body.splitlines() if line.strip()]
    if len(lines) < 3 or not _NOTICE_CONTENTS_LEAD_IN.fullmatch(lines[0]):
        return 0
    markers: list[str] = []
    for index, line in enumerate(lines[1:], start=1):
        match = _NOTICE_ITEM.fullmatch(line)
        if match is None:
            return 0
        last = index == len(lines) - 1
        if last != line.endswith(".") or (
            not last and not re.search(r";(?:[ ](?:and|or))?$", line)
        ):
            return 0
        markers.append(match.group("marker"))
    return len(markers) if _items_in_sequence(markers) else 0


def _prints_a_value_outside_citations(body: str) -> bool:
    """Whether the text prints a value once its legal citations are removed.

    The wide value guard, plus a month name, read on the text without its
    section-sign citations and item markers. Only a section-sign citation
    is removed, never a following comma and number (``§ 273.15(g), 90
    days`` keeps the ``90``).
    """

    text = _SECTION_SIGN_CITATION.sub(" ", body)
    text = re.sub(r"(?m)^[ \t]*\((?:[a-z]|[1-9][0-9]?)\)", " ", text)
    return has_value_signal(text) or _MONTH_NAME.search(text) is not None


# -- worked_example: a block that is wholly an example ---------------------------
#
# A worked example is marked as one by the release (an ``Examples`` or
# ``Example 2: ...`` corpus heading) or by its own first word (``Example:``).
# It is wholly an example when every sentence is anchored to the example
# itself: it names one of the example's persons, or each figure it prints is
# a figure the example already stated, a count no larger than the example's
# cast, or the sum, difference, product or quotient of two figures the
# sentence or the one before it states. A sentence with none of these is a
# rule sentence (``The standard deduction is $198.``), and so is any
# condition or imperative operation the analyzers find. The block must also
# use a personal pronoun: a place or program word can pass the name test
# (``Texas``, ``Medicaid``), a block about persons refers to them. Even then
# the form only routes (see the module docstring). A person's name is a positive structure, not a vocabulary: a
# capitalized word that stands alone (no capitalized neighbour, no
# determiner before it, no number after it), at least twice, at least once
# inside a sentence, never in lower case in the block, and not a word of the
# heading or a month; or an honorific with a name or an initial (``Ms. T``),
# at least twice.

_EXAMPLE_HEADING = re.compile(
    r"(?:[A-Z]\.[ ])?(?:Examples?|EXAMPLES?)(?:[ ][1-9][0-9]?)?(?:[ ]?[:–—-][ ]?.+)?"
)
_EXAMPLE_LEAD = re.compile(r"(?:Examples?|EXAMPLES?)(?:[ ][1-9][0-9]?)?:[ \t]+")
_EXAMPLE_ITEM_LABEL = re.compile(
    r"(?:[1-9][0-9]?\)|\([1-9][0-9]?\)|[1-9][0-9]?\.|Step[ ][1-9][0-9]?:)[ \t]+"
)
_HONORIFIC = re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.[ ](?P<name>[A-Z](?:[a-z]+)?)\b")
_HONORIFIC_TITLE = re.compile(r"Mr|Mrs|Ms|Miss|Dr")
_PERSONAL_PRONOUN = re.compile(
    r"\b(?:he|she|him|her|his|hers|himself|herself)\b", re.IGNORECASE
)
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z$(0-9])")
_NAME_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
_DETERMINERS = frozenset({"the", "a", "an", "this", "that", "each", "any", "every"})
_CALENDAR_WORDS = frozenset(
    {
        *_MONTH_NUMBER,
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    }
)
_SMALL_NUMBERS = {
    word: value
    for value, word in enumerate(
        (
            "zero one two three four five six seven eight nine ten eleven twelve "
            "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
        ).split()
    )
}
_FIGURE = re.compile(
    r"\$?\d[\d,]*(?:\.\d+)?%?|\b(?:" + "|".join(_SMALL_NUMBERS) + r")\b",
    re.IGNORECASE,
)


def _example_sentences(body: str) -> list[str]:
    text = body.strip()
    lead = _EXAMPLE_LEAD.match(text)
    if lead:
        text = text[lead.end() :]
    sentences: list[str] = []
    for line in text.splitlines():
        line = _normalized(line)
        label = _EXAMPLE_ITEM_LABEL.match(line)
        if label:
            line = line[label.end() :]
        # An honorific's period does not end a sentence.
        protected = re.sub(r"\b(Mr|Mrs|Ms|Miss|Dr)\.(?=[ ])", "\\1\x00", line)
        for piece in _SENTENCE_BREAK.split(protected):
            piece = piece.replace("\x00", ".").strip()
            if piece:
                sentences.append(piece)
    return sentences


def _example_names(sentences: Sequence[str], heading: str | None) -> set[str]:
    """The names of the example's persons (see the section comment)."""

    heading_words = {word.casefold() for word in _NAME_WORD.findall(heading or "")}
    lower_words = {
        word.casefold()
        for sentence in sentences
        for word in _NAME_WORD.findall(sentence)
        if word[:1].islower()
    }
    seen: dict[str, list[bool]] = {}
    for sentence in sentences:
        words = list(_NAME_WORD.finditer(sentence))
        for index, match in enumerate(words):
            base = re.sub(r"['’]s$", "", match.group(0))
            if not re.fullmatch(r"[A-Z][a-z]+", base):
                continue
            if base in _CALENDAR_WORDS or base.casefold() in heading_words:
                continue
            if base.casefold() in lower_words:
                continue
            if re.match(r"[ \t]*\d", sentence[match.end() :]):
                continue
            if index + 1 < len(words) and words[index + 1].group(0)[:1].isupper():
                continue
            if index > 0:
                previous = words[index - 1].group(0)
                if previous.casefold() in _DETERMINERS:
                    continue
                if previous[:1].isupper() and index - 1 != 0:
                    continue
            seen.setdefault(base, []).append(index > 0)
    names = {
        name
        for name, inside in seen.items()
        if len(inside) >= 2 and any(inside) and not _HONORIFIC_TITLE.fullmatch(name)
    }
    honorific: dict[str, int] = {}
    for sentence in sentences:
        for match in _HONORIFIC.finditer(sentence):
            key = match.group(0)
            honorific[key] = honorific.get(key, 0) + 1
    names.update(key for key, count in honorific.items() if count >= 2)
    return names


def _names_a_person(sentence: str, names: set[str]) -> bool:
    for name in names:
        if " " in name:
            if re.search(rf"\b{re.escape(name)}\b", sentence):
                return True
        elif re.search(rf"\b{re.escape(name)}(?:['’]s)?\b", sentence):
            return True
    return False


def _figure_value(token: str) -> float | None:
    word = token.casefold()
    if word in _SMALL_NUMBERS:
        return float(_SMALL_NUMBERS[word])
    try:
        return float(token.strip("$%").replace(",", ""))
    except ValueError:
        return None


def _figures(sentence: str) -> list[float]:
    values = [_figure_value(match.group(0)) for match in _FIGURE.finditer(sentence)]
    return [value for value in values if value is not None]


def _same(left: float, right: float) -> bool:
    return abs(left - right) < 0.005


def _derived(value: float, operands: Sequence[float]) -> bool:
    for left in operands:
        for right in operands:
            results = [left + right, left - right, left * right]
            if right:
                results.append(left / right)
            if any(_same(value, result) for result in results):
                return True
    return False


def worked_example_sentences(body: str, heading: str | None) -> tuple[int, set[str]]:
    """``(sentences, names)`` when the whole text is a worked example, else ``(0, ∅)``.

    The structure alone: the caller also requires that the analyzers find no
    condition and no imperative operation. The result never excludes.
    """

    head = _normalized(heading) if heading else ""
    if not (_EXAMPLE_HEADING.fullmatch(head) or _EXAMPLE_LEAD.match(body.strip())):
        return 0, set()
    sentences = _example_sentences(body)
    if not sentences or not _PERSONAL_PRONOUN.search(body):
        return 0, set()
    names = _example_names(sentences, heading)
    stated: list[float] = []
    previous: list[float] = []
    for sentence in sentences:
        figures = _figures(sentence)
        if not _names_a_person(sentence, names):
            # Example arithmetic: every figure accounted for by the example's
            # own figures or cast, and at least one by its figures.
            if not figures or has_value_signal(_FIGURE.sub(" ", sentence)):
                return 0, set()
            linked = False
            for position, value in enumerate(figures):
                if any(_same(value, known) for known in stated) or _derived(
                    value, [*previous, *figures[:position]]
                ):
                    linked = True
                elif not (names and value.is_integer() and 1 <= value <= len(names)):
                    return 0, set()
            if not linked:
                return 0, set()
        stated.extend(figures)
        previous = figures
    return len(sentences), names


# -- classification -------------------------------------------------------------


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _without_designators(body: str) -> str:
    return _ONE_DESIGNATOR.sub(" ", body)


def _imperative_sentences(body: str) -> int:
    """Imperative operations in the example's sentences, read one at a time.

    The reader refuses a text with an unbalanced bracket or quote (an item
    label ``1)`` is one); such a sentence counts as one, never as none.
    """

    from axiom_encode.harness import source_completeness as completeness

    found = 0
    for sentence in _example_sentences(body):
        if completeness._annual_source_quoted_spans(sentence) is None:
            found += 1
        else:
            found += len(
                completeness._source_imperative_arithmetic_operations(sentence)
            )
    return found


def _prescriptive_or_example(
    body: str,
    citation_path: str,
    heading: str | None,
    record: Callable[..., UnitClassification],
) -> UnitClassification | None:
    """The record of a notice-contents list or a worked example, or ``None``.

    Neither form excludes: a condition or a time limit can be stated without
    a condition word or a digit, and a rule value or a rule sentence can sit
    in a sentence that names an example's person. ``None`` lets the caller go
    on to the signals and the value guard.
    """

    items = notice_contents_items(body)
    if items:
        if _prints_a_value_outside_citations(body):
            return record(
                ENCODE,
                None,
                "The unit lists the contents of a notice and prints a value: encode.",
                suspected="notice_contents",
            )
        evidence = _computation_evidence(body, citation_path)
        if evidence is None:
            return record(
                ENCODE,
                None,
                "The unit lists the contents of a notice, but the analyzers "
                "cannot read it: encode.",
                suspected="notice_contents",
            )
        if (
            evidence.numbers
            or evidence.formulas
            or evidence.explicit_computation
            or evidence.imperative_operations
        ):
            return record(
                ENCODE,
                None,
                "The unit lists the contents of a notice, but the analyzers read "
                "a number or a computation in it: encode.",
                suspected="notice_contents",
            )
        return record(
            NEEDS_DECISION,
            None,
            "The unit lists the contents of a notice and prints no value. The "
            f"analyzers read {evidence.conditions} condition sentence(s), but an "
            "eligibility condition or a time limit can be stated without a "
            "condition word or a digit, so structure cannot prove that the list "
            "computes nothing; a reviewed decision is required.",
            items=items,
            suspected="notice_contents",
            inputs={"heading": heading, "form": "notice_contents"},
        )
    sentences, names = worked_example_sentences(body, heading)
    if not sentences:
        return None
    inputs = {"heading": heading, "names": sorted(names)}
    evidence = _computation_evidence(body, citation_path)
    if evidence is None:
        reason = (
            "The unit is marked as an example, but the analyzers cannot read "
            "it: encode."
        )
    elif (
        evidence.conditions
        or evidence.imperative_operations
        or _imperative_sentences(body)
    ):
        reason = (
            "The unit is marked as an example, but the analyzers read a "
            "condition or an imperative operation in it: encode."
        )
    elif not has_value_signal(body):
        return record(
            NEEDS_DECISION,
            None,
            "Every sentence names one of the example's persons; a reviewed "
            "decision is required.",
            items=sentences,
            suspected="worked_example",
            inputs=inputs,
        )
    else:
        reason = (
            "Every sentence names one of the example's persons or is arithmetic "
            "on the example's own figures, but a rule value or a rule sentence "
            "can sit in a sentence that names a person, and the unit prints "
            "values: encode."
        )
    if not has_value_signal(body):
        return None
    return record(
        ENCODE,
        None,
        reason,
        items=sentences,
        suspected="worked_example",
        inputs=inputs,
    )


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
        if proof is not None and proof.kind in _PROOF_FORM_CLASSES:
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
        if _is_us_citation_path(citation_path):
            decided = _prescriptive_or_example(body, citation_path, heading, record)
            if decided is not None:
                return decided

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
