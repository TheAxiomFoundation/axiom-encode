"""Reference numbers of the Code of Maryland Regulations (COMAR).

Complete-source numeric recall asks for a named scalar for every number of a unit.
A COMAR regulation points to its neighbours by number: ``Regulation .45 of this
chapter``. This module names such numbers. It reads only units under
``us-md/regulation/``. Each rule is one closed printed form:

``maryland-regulation/chapter-reference``
    ``Regulation .45 of this chapter``, also with paragraphs (``Regulation
    .04B(2)(b)—(d) of this chapter``), with a schedule (``Regulation .45, Schedule A, of
    this chapter``) and as a list or range (``Regulations .04B and .05 of this
    chapter``).
``maryland-regulation/paragraph-reference``
    ``§A(3)(d) of this regulation``, also as a list or range (``§A(1)—(3) of this
    regulation``).
``maryland-regulation/inserted-paragraph``
    The label ``B-1.`` at the start of a line, before a capital. An earlier line starts
    with the label before it: ``B.`` for ``B-1.``, ``B-1.`` for ``B-2.``.

Between the first word and ``of this chapter`` or ``of this regulation`` a reference holds
only labels: numbers of regulations with a point and two digits, capital letters,
paragraph marks in brackets, the word ``Schedule``, and the words and signs that join
them. So no value can
stand inside. A reference without its last words is not read.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

RULE_CHAPTER_REFERENCE = "maryland-regulation/chapter-reference"
RULE_PARAGRAPH_REFERENCE = "maryland-regulation/paragraph-reference"
RULE_INSERTED_PARAGRAPH = "maryland-regulation/inserted-paragraph"

#: Every rule id and what it proves.
MARYLAND_RULES = {
    RULE_CHAPTER_REFERENCE: "the regulation and paragraph numbers of a reference",
    RULE_PARAGRAPH_REFERENCE: "the paragraph numbers of a reference to this regulation",
    RULE_INSERTED_PARAGRAPH: "the number of a paragraph that was put in later",
}

_Span = tuple[int, int]
_Found = tuple[str, _Span, _Span]

_PREFIX = "us-md/regulation/"
# One mark matches one branch only. Two readings of ``(i)`` would double the time.
_MARKS = r"(?:\((?:[0-9][0-9]?|[a-z][a-z]?|[ivxl]{3,})\))"
_PARAGRAPH = rf"[A-Z](?:-[0-9])?{_MARKS}*"
_REGULATION = rf"\.[0-9]{{2}}(?:{_PARAGRAPH})?"
_JOIN = r"(?:,\s(?:and\s|or\s)?|\s(?:and|or|through|to)\s|[—–-])"
_CHAPTER_REFERENCE = re.compile(
    rf"\bRegulations?\s{_REGULATION}(?:{_JOIN}(?:{_REGULATION}|{_PARAGRAPH}|{_MARKS}+))*"
    r"(?:,\sSchedule\s[A-Z],)?\sof\sthis\schapter\b"
)
_PARAGRAPH_REFERENCE = re.compile(
    rf"§§?\s?{_PARAGRAPH}(?:{_JOIN}(?:{_PARAGRAPH}|{_MARKS}+))*\sof\sthis\sregulation\b"
)
_NUMBER = re.compile(r"\.?[0-9]+")
_LABEL = re.compile(r"^(?P<label>[A-Z](?:-(?P<number>[1-9]))?)\. (?=[A-Z])", re.M)


def maryland_regulation_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[_Found]:
    """The rule, the span of the number and the whole match of each form."""

    if not corpus_citation_path.startswith(_PREFIX):
        return
    for rule, pattern in (
        (RULE_CHAPTER_REFERENCE, _CHAPTER_REFERENCE),
        (RULE_PARAGRAPH_REFERENCE, _PARAGRAPH_REFERENCE),
    ):
        for match in pattern.finditer(text):
            for number in _NUMBER.finditer(text, *match.span()):
                yield rule, number.span(), match.span()
    seen = set()
    for match in _LABEL.finditer(text):
        label, number = match["label"], match["number"]
        if number:
            before = f"{label[0]}-{int(number) - 1}" if number != "1" else label[0]
            if before in seen:
                yield RULE_INSERTED_PARAGRAPH, match.span("number"), match.span()
        seen.add(label)
