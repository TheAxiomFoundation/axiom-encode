"""Labels and citations of the Rhode Island Code of Regulations (RICR).

Complete-source numeric recall asks for a named scalar for every number of a unit. A page
of the RICR prints the labels of its outline in running text: ``1.12 Quality Control
Sanctions A. A household ... 2. The agency``. This module names such labels, and the
numbers of a few whole citations. It reads only units under ``us-ri/regulation/`` that are
a part of the RICR (``218-ricr/20/00/1``). Each rule is one closed printed form:

``rhode-island-rule/list-label``
    ``... by the household. 2. The agency ...``. The outline of a section goes ``A.``,
    ``1.``, ``a.``. A label stands behind the end of a sentence or of a list item. An
    ``A.`` can also stand behind the title of its section, and a ``1.`` behind the title
    of its letter (``B. Social Security Numbers 1. The``). A list opens with a ``1.``
    behind a letter and goes up by one; the outline is read from the pages before. An
    item follows each label: a clause, or a title with its ``a.``. The sentence or title
    in front of the ``1.`` does not count or measure.
``rhode-island-rule/section-heading``
    ``1.12 Quality Control Sanctions A.``: the number of the part, as the citation path
    names it, the number of the section, a title, and the first label of the section.
``rhode-island-rule/public-law``
    ``Pub. Law 103-322``, also with its place in the Statutes at Large (``Pub. Law
    101-201, 103 Stat. 1795``).
``rhode-island-rule/code-citation``
    The parts, chapters or sections of a whole citation before a mark: ``7 C.F.R. Parts
    250, 253, and 254)``, ``42 U.S.C. §§ 8621 through 8630,``, ``R.I. Gen. Laws Chapter
    40-6.``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from .running_header_witness import bound_document_pages, page_document

RULE_LIST_LABEL = "rhode-island-rule/list-label"
RULE_SECTION_HEADING = "rhode-island-rule/section-heading"
RULE_PUBLIC_LAW = "rhode-island-rule/public-law"
RULE_CODE_CITATION = "rhode-island-rule/code-citation"

#: Every rule id and what it proves.
RHODE_ISLAND_RULES = {
    RULE_LIST_LABEL: "the number of a list label that fits the outline of its section",
    RULE_SECTION_HEADING: "the number of a section of the part before its title",
    RULE_PUBLIC_LAW: "the number of a public law",
    RULE_CODE_CITATION: "the numbers of a whole citation of a code",
}

_Span = tuple[int, int]
_Found = tuple[str, _Span, _Span]

_PART = re.compile(
    r"us-ri/regulation/[0-9]{3}-ricr/[0-9]+/[0-9]+/(?P<part>[1-9][0-9]*)(?:/page-[0-9]+)?\Z"
)
#: How many pages before are read for the label in front of the first one of a page.
_PAGES_BACK = 12
#: The most characters of these pages.
_PAGES_LENGTH = 200_000
#: The fewest words of a clause, and the most words of a heading.
_ITEM_WORDS = 4
_HEADING_WORDS = 14
_HEADING_LENGTH = 150

# A label of the outline: a section number, a capital letter or a list number.
_LABEL = re.compile(
    r"(?<!\S)(?:(?P<section>[1-9][0-9]?\.[1-9][0-9]?(?:\.[1-9][0-9]?)?)"
    r"|(?P<letter>[A-Z])\.|(?P<number>[1-9][0-9]?)\.)\s(?=[A-Z])"
)
# What stands before a label: nothing, or the end of a sentence or of a list item.
_ITEM_END = re.compile(r"(?:\A|[.?!:;]|[.?!][)”\"]|[;,]\s(?:and|or),?)\s*\Z")
# A stop behind these words ends no sentence: ``Form No. 3.``.
_ABBREVIATION = re.compile(
    r"(?:\b(?:Nos?|Secs?|Pub|Stat|Arts?|Chs?|Vols?|Rev|Figs?|Pts?|Pars?|Subsecs?|Cf|vs|approx"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec|St|Dr|Mr|Mrs|Ms|Jr|Sr|Inc|Co|Corp)"
    r"|[\s.(][A-Za-z])\.\s*\Z",
    re.IGNORECASE,
)
_WORD = re.compile(r"[^\W\d_]+(?:[’'/&-][^\W\d_]+)*")
_TITLE_AND_LETTER = re.compile(r"[A-Z][^.:;?!]{0,120}\sa\.\s[A-Z]")
_SMALL_WORDS = frozenset(
    "a an and by during for from in of on or the through to with without".split()
)
# A heading that counts or measures, and a last word that takes the number.
_COUNTS = re.compile(r"\b(?:number|size|count|how many|times)\b", re.IGNORECASE)
_TAKES_A_NUMBER = re.compile(
    r"\b(?:level|tier|step|class|category|phase|part|section|chapter|table|form|group|type"
    r"|code|schedule|page|appendix|title|item|line|unit|zone|region|stage|option|round|grade"
    r"|violation|offense|occurrence|age|day|month|year|week|than|least|most|exceeds?|equals?"
    r"|is|are|a|an|the|and|or|of|to|by|for|from|in|at|on|with|over|under|above|below|per"
    r"|until)\s*\Z",
    re.IGNORECASE,
)
_SECTION_HEADING = re.compile(
    r"(?P<section>(?P<part>[1-9][0-9]?)\.[1-9][0-9]?)\s(?P<title>[A-Z][^.:;?!]{2,120})\s"
    r"(?:A\.|(?P=section)\.1)\s[A-Z]"
)
# A mark ends the citation, and no digit goes on behind it.
_END = r"(?=[,.;)])(?![.,][0-9])"
_PUBLIC_LAW = re.compile(
    r"\bPub\.\sLaw\s[1-9][0-9]{1,2}-\s?[0-9]{1,3}(?![\w%-]|[.,][0-9])"
    rf"(?:,\s[1-9][0-9]{{1,2}}\sStat\.\s[1-9][0-9]{{0,3}}{_END})?"
)
_CODE_NUMBER = r"[1-9][0-9]{2,4}"
_CODE_LIST = rf"{_CODE_NUMBER}(?:(?:,\s(?:and\s)?|\s(?:and|through)\s){_CODE_NUMBER})*"
_CODE_CITATION = re.compile(
    rf"\b(?:[1-9][0-9]?\s(?:U\.S\.C\.\s§§|C\.F\.R\.\sParts?)\s?{_CODE_LIST}"
    rf"|R\.I\.\sGen\.\sLaws\sChapter\s[1-9][0-9]?-[1-9][0-9]?){_END}"
)
_NUMBER = re.compile(r"[0-9]+")
_PAGE_END = "\f"


def _is_a_heading(title: str) -> bool:
    """A title in title case that does not count, measure or take the number behind it."""

    if len(title) > _HEADING_LENGTH:
        return False
    words = _WORD.findall(title)
    return (
        0 < len(words) <= _HEADING_WORDS
        and all(word[0].isupper() or word in _SMALL_WORDS for word in words)
        and not re.search(r"[.:;?!]", title)
        and not _COUNTS.search(title)
        and not _TAKES_A_NUMBER.search(title)
    )


def _labels(text: str) -> list[re.Match[str]]:
    """The labels of the outline, in the order of the text."""

    found: list[re.Match[str]] = []
    for match in _LABEL.finditer(text):
        before = text[max(0, match.start() - 12) : match.start()]
        opens_a_page = before[-1:] in ("", _PAGE_END)
        if (_ITEM_END.search(before) and not _ABBREVIATION.search(before)) or (
            match["section"] and opens_a_page
        ):
            found.append(match)
        elif found and (
            match["number"] == "1"
            and found[-1]["letter"]
            or match["letter"] == "A"
            and found[-1]["section"]
        ):
            if _is_a_heading(text[found[-1].end() : match.start()]):
                found.append(match)
    return found


def _opens_an_item(text: str, start: int) -> bool:
    if _TITLE_AND_LETTER.match(text, start):
        return True
    clause = re.split(r"[.:;?!](?=\s|\Z)", text[start : start + 400], maxsplit=1)[0]
    return len(_WORD.findall(clause)) >= _ITEM_WORDS


def _pages_before(corpus_citation_path: str) -> str:
    """The text of the pages before this one, without a gap and within both limits."""

    place = page_document(corpus_citation_path)
    pages = bound_document_pages(corpus_citation_path) if place else None
    before = ""
    for back in range(1, _PAGES_BACK + 1) if pages else ():
        text = pages.get(place[1] - back)
        if not text or len(before) + len(text) > _PAGES_LENGTH:
            break
        before = f"{text.strip()}{_PAGE_END}{before}"
    return before


def _list_labels(text: str, labels: list[re.Match[str]]) -> Iterator[re.Match[str]]:
    """The list labels that go up by one from a ``1.`` behind a letter."""

    front, last = None, 0
    for label in labels:
        number = int(label["number"] or 0)
        if number == 1:
            lead = text[front.end() : label.start()] if front else ""
            sentence = re.split(r"[.?!]\s", lead.rstrip(" .:?!"))[-1]
            fits = bool(front and front["letter"]) and not _COUNTS.search(sentence)
        else:
            fits = last == number - 1
        # A label that does not fit ends the list: the next one has no label before it.
        last = number if fits and _opens_an_item(text, label.end()) else 0
        front = label
        if last:
            yield label


def rhode_island_rule_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[_Found]:
    """The rule, the span of the number and the whole match of each form."""

    path = _PART.match(corpus_citation_path)
    if path is None:
        return
    before = _pages_before(corpus_citation_path)
    outline, shift = before + text, len(before)
    labels = _labels(outline)
    found = [
        (RULE_LIST_LABEL, label.span("number"), label.span())
        for label in _list_labels(outline, labels)
    ]
    for label in labels:
        match = _SECTION_HEADING.match(outline, label.start())
        if match and match["part"] == path["part"] and _is_a_heading(match["title"]):
            found.append((RULE_SECTION_HEADING, label.span("section"), match.span()))
    for rule, number, matched in found:
        if matched[0] >= shift:
            yield (
                rule,
                (number[0] - shift, number[1] - shift),
                (matched[0] - shift, matched[1] - shift),
            )
    for rule, pattern in (
        (RULE_PUBLIC_LAW, _PUBLIC_LAW),
        (RULE_CODE_CITATION, _CODE_CITATION),
    ):
        for match in pattern.finditer(text):
            for part in _NUMBER.finditer(text, *match.span()):
                yield rule, part.span(), match.span()
