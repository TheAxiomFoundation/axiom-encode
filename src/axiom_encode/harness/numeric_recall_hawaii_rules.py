"""Reference numbers of the Hawaii human services rules (HAR title 17).

Complete-source numeric recall asks for a named scalar for every number of a unit.
The pages of these rules print numbers that only point to a page, a chapter, a
subchapter or a section. This module names them. It reads only units under
``us-hi/regulation/har/17/``. Each rule is one closed printed form:

``hawaii-rule/page-head``
    ``§17-663-87 663-54`` at the start of the page text. The chapter must be the one of
    the unit path (``har/17/663``; ``684-1`` in the path is ``684.1`` in print) in both
    parts, and the last number must be the page of the path (``page-54``). So the form
    proves itself. The same pair at another place is not read.
``hawaii-rule/title-chapter``
    ``chapter 17-647`` and ``chapters 17-794.1 and 17-798.2``. Each member of a list
    repeats ``17-``. A member with a known unit or count word, a currency sign, a percent
    sign or an operator beside it is not read.
``hawaii-rule/subchapter``
    ``subchapter 5`` before a closing mark, ``subchapter 12 of chapter 17-663``, and the
    heading ``SUBCHAPTER 4`` with its title on a later line. The whole title line is in capitals.
``hawaii-rule/reserved-range``
    ``§§17-648-8 to 17-648-11 (Reserved)``: two sections of one chapter, the second one
    higher. The numbers of the first section have no demand: the number extractor does
    not read them.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from axiom_encode.harness.numeric_recall_reference_numbers import (
    _COUNT_FOLLOWS,
    _VALUE_AFTER,
)

RULE_PAGE_HEAD = "hawaii-rule/page-head"
RULE_TITLE_CHAPTER = "hawaii-rule/title-chapter"
RULE_SUBCHAPTER = "hawaii-rule/subchapter"
RULE_RESERVED_RANGE = "hawaii-rule/reserved-range"

#: Every rule id and what it proves.
HAWAII_RULES = {
    RULE_PAGE_HEAD: "the chapter and page number that a page repeats from its path",
    RULE_TITLE_CHAPTER: "the number of a chapter of title 17",
    RULE_SUBCHAPTER: "the number of a subchapter",
    RULE_RESERVED_RANGE: "the sections of a reserved range",
}

_Span = tuple[int, int]
_Found = tuple[str, _Span, _Span]

_PREFIX = "us-hi/regulation/har/17/"
_PAGE_PATH = re.compile(r"(?P<chapter>[0-9]+(?:-[0-9])?)/page-(?P<page>[0-9]+)")
_PAGE_HEAD = re.compile(
    r"\s*§17-(?P<own>[0-9.]+)-[0-9]+(?:\.[0-9]+)?\s{1,6}"
    r"(?P<chapter>[0-9.]+)-(?P<page>[0-9]+)(?=\s|\Z)"
)
_CHAPTER = r"17-[ ]?[1-9][0-9]{2,3}(?:\.[0-9]+)?(?![\w-])"
_CHAPTERS = re.compile(
    rf"\b(?i:chapters?)\s{{1,3}}{_CHAPTER}(?:(?:,|,?\s{{1,3}}(?:and|or))\s{{1,3}}{_CHAPTER})*"
)
_ONE_CHAPTER = re.compile(r"(?P<title>17)-[ ]?(?P<chapter>[0-9]+(?:\.[0-9]+)?)")
_SUBCHAPTER = re.compile(
    r"\bsubchapter\s{1,3}(?P<number>[1-9][0-9]?)(?=[.,;)](?![0-9])|\s{1,3}of\s{1,3}chapter\s{1,3}17-)"
    r"|\bSUBCHAPTER[ ](?P<heading>[1-9][0-9]?)(?=[ ]?\n\s{0,3}[A-Z]{3}[^a-z\n]*(?:\n|\Z))"
)
_RESERVED = re.compile(
    r"§§\s?17-(?P<one>[0-9]+(?:\.[0-9])?)-(?P<first>[0-9]{1,4})\s{1,3}to\s{1,3}"
    r"(?P<title>17)-(?P<chapter>[0-9]+(?:\.[0-9])?)-(?P<last>[0-9]{1,4})\s{1,3}\(Reserved\)"
)


def hawaii_rule_spans(text: str, *, corpus_citation_path: str) -> Iterator[_Found]:
    """The rule, the span of the number and the whole match of each form."""

    if not corpus_citation_path.startswith(_PREFIX):
        return
    from axiom_encode.harness.source_completeness import _us_locator_is_bound

    def value_beside(start: int, end: int) -> bool:
        return bool(
            _us_locator_is_bound(text, start, end)
            or _VALUE_AFTER.match(text, end)
            or _COUNT_FOLLOWS.match(text, end)
        )

    path = _PAGE_PATH.fullmatch(corpus_citation_path[len(_PREFIX) :])
    head = _PAGE_HEAD.match(text)
    if path and head:
        chapter = path["chapter"].replace("-", ".")
        if head["own"] == head["chapter"] == chapter and head["page"] == path["page"]:
            yield RULE_PAGE_HEAD, head.span("chapter"), head.span()
            yield RULE_PAGE_HEAD, head.span("page"), head.span()
    for match in _CHAPTERS.finditer(text):
        for one in _ONE_CHAPTER.finditer(text, match.start(), match.end()):
            if not value_beside(*one.span()):
                yield RULE_TITLE_CHAPTER, one.span("title"), match.span()
                yield RULE_TITLE_CHAPTER, one.span("chapter"), match.span()
    for match in _SUBCHAPTER.finditer(text):
        group = "number" if match["number"] else "heading"
        yield RULE_SUBCHAPTER, match.span(group), match.span()
    for match in _RESERVED.finditer(text):
        if match["one"] == match["chapter"] and int(match["first"]) < int(
            match["last"]
        ):
            for group in ("title", "chapter", "last"):
                yield RULE_RESERVED_RANGE, match.span(group), match.span()
