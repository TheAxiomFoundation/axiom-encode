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
    item follows each label: a clause, or a title with its ``a.``.

    A list keeps its demand when it shows one of these signs, also on the next page: a
    word like ``number`` or ``size`` or a phrase like ``per violation`` between the
    letter and the ``1.``, a title that names a key of a schedule (``Prior Violations``)
    or opens with what a schedule counts (``Persons in the Home``), items that count
    (``1. First violation``, ``1. Person ... 2. Persons``), that open with a penalty
    (``1. Ineligible for twelve (12) months.``) or that repeat one sentence with other
    amounts, in digits or in words (``one (1) month``, ``three (3) months``).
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
from itertools import takewhile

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
# Words in front of a list that count, measure or name what the numbers stand for.
_COUNTS = re.compile(r"\b(?:number|size|count|how many|times)\b", re.IGNORECASE)
# A heading that opens with what a schedule counts: ``Persons in the Home``.
_COUNTED = re.compile(r"(?:Persons|People|Members|Months|Years)\b")
# A key that the older rule for titles does not know: ``Co-Payment Levels``.
_LEVEL = re.compile(r"\bLevels?\b")
# The first word of an item of a list of penalties, whose numbers count violations:
# ``Disqualification Periods 1. Ineligible for twelve (12) months.``.
_DISQUALIFIES = re.compile(r"ineligib|permanent|disqualif|barred")
_KEYED = re.compile(
    r"\b(?:by|per|for\s(?:each|every))\s(?:[a-z]+\s){0,3}(?:persons?|members?|homes?|households?"
    r"|child|children|adults?|bedrooms?|violations?|offenses?|occurrences?|months?|years?)\b",
    re.IGNORECASE,
)
# A last word that takes the number, beside the ones of the older heading rule.
_ALSO_TAKES_A_NUMBER = re.compile(
    r"(?:code|day|least|most|occurrence|offense|option|region|round|stage|through"
    r"|violation)",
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
# This code writes a value as words and digits: ``three hundred (300)``.
_NUMBER_WORDS = re.compile(
    r"\b(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|(?:thir|four|fif|six|seven|eigh|nine)teen"
    r"|(?:twen|thir|for|fif|six|seven|eigh|nine)ty|hundred|thousand|million)"
    r"(?:[\s-]+(?:and\s+)?|\b))+",
    re.IGNORECASE,
)
_PAGE_END = "\f"


def _is_in_title_case(title: str) -> bool:
    if len(title) > _HEADING_LENGTH:
        return False
    words = _WORD.findall(title)
    return (
        0 < len(words) <= _HEADING_WORDS
        and all(word[0].isupper() or word in _SMALL_WORDS for word in words)
        and not re.search(r"[.:;?!]", title)
    )


def _is_a_heading(title: str) -> bool:
    """A title in title case that does not count, measure or take the number behind it."""

    if not _is_in_title_case(title):
        return False
    from .numeric_recall_structural_labels import _TAKES_A_NUMBER

    words = _WORD.findall(title)
    return (
        not _COUNTS.search(title)
        and not _TAKES_A_NUMBER.fullmatch(words[-1])
        and not _ALSO_TAKES_A_NUMBER.fullmatch(words[-1])
    )


def _labels(text: str) -> list[re.Match[str]]:
    """The labels of the outline, in the order of the text."""

    found: list[re.Match[str]] = []
    for match in _LABEL.finditer(text):
        # Bounds in place of a slice: a wide gap is no start of the text.
        window = max(0, match.start() - 12), match.start()
        opens_a_page = text[window[0] : window[1]][-1:] in ("", _PAGE_END)
        # `Household members: 2. The`: behind a colon only the first number is a label.
        if match["number"] not in (None, "1") and re.search(
            r":\s*\Z", text[window[0] : window[1]]
        ):
            continue
        if (
            _ITEM_END.search(text, *window) and not _ABBREVIATION.search(text, *window)
        ) or (match["section"] and opens_a_page):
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


def _pages_around(corpus_citation_path: str) -> tuple[str, str]:
    """The pages before this one, without a gap and within both limits, and the next."""

    place = page_document(corpus_citation_path)
    pages = bound_document_pages(corpus_citation_path) if place else None
    if not pages:
        return "", ""
    before = ""
    for back in range(1, _PAGES_BACK + 1):
        text = pages.get(place[1] - back)
        if not text or len(before) + len(text) > _PAGES_LENGTH:
            break
        before = f"{text.strip()}{_PAGE_END}{before}"
    after = (pages.get(place[1] + 1) or "").strip()[:_PAGES_LENGTH]
    return before, f"{_PAGE_END}{after}"


def _without_amounts(sentence: str) -> str:
    """The sentence without its number words, and with each word in the singular."""

    return re.sub(r"(?<=\w\w)s\b", "", _NUMBER_WORDS.sub("0 ", sentence))


def _items_are_keyed(text: str, run: list[re.Match[str]]) -> bool:
    """Whether the numbers can count the items or be the keys of a schedule."""

    from .numeric_recall_structural_labels import (
        _LIST_FORMS,
        _NUMBER_OPENS_ITEM,
        _inline_label,
        _words_agree_in_number,
    )

    items = [
        _inline_label(text, _LIST_FORMS["dot"].match(text, label.start()), "stop")
        for label in run
    ]
    # `Under Pub. Law 101-201`: the text up to `Pub.` is no sentence.
    sentences = [
        _without_amounts(i.template) for i in items if not i.template.endswith("Pub.")
    ]
    numbered = [bool(_NUMBER_OPENS_ITEM.match(text, item.label[1])) for item in items]
    return (
        numbered[0]
        or sum(numbered) > 1
        or any(_DISQUALIFIES.match(item.word) for item in items)
        or len(set(sentences)) < len(sentences)
        # `a` and `as` are no forms of one word.
        or _words_agree_in_number([item.word for item in items if len(item.word) > 2])
    )


def _list_labels(text: str, labels: list[re.Match[str]]) -> Iterator[re.Match[str]]:
    """The labels of each list that goes up by one from a ``1.`` behind a letter."""

    from .numeric_recall_structural_labels import _NAMES_A_SCHEDULE_KEY

    flat = re.sub(r"\s", " ", text)
    runs: list[list[re.Match[str]]] = []
    run: list[re.Match[str]] = []
    front = None
    for label in labels:
        number = int(label["number"] or 0)
        if number == 1 and front and front["letter"]:
            lead = flat[front.end() : label.start()]
            title = re.split(r"[.:;?!]", lead)[0]
            fits = not (
                _COUNTS.search(lead)
                or _KEYED.search(lead)
                or _is_in_title_case(title)
                and (
                    _COUNTED.match(title)
                    or _LEVEL.search(title)
                    or _NAMES_A_SCHEDULE_KEY.search(title)
                )
            )
            runs.append(run)
        else:
            fits = number == len(run) + 1
        # A label that does not fit ends the list: the next one has no label before it.
        if fits:
            run.append(label)
        else:
            run = []
        front = label
    for run in runs:
        if run and not _items_are_keyed(flat, run):
            yield from takewhile(lambda label: _opens_an_item(text, label.end()), run)


def rhode_island_rule_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[_Found]:
    """The rule, the span of the number and the whole match of each form."""

    path = _PART.match(corpus_citation_path)
    if path is None:
        return
    before, after = _pages_around(corpus_citation_path)
    outline, shift = before + text, len(before)
    labels = _labels(outline)
    # The next page adds no label. It can show that the numbers of a list are keys.
    longer = outline + after
    proven = {label.start() for label in _list_labels(longer, _labels(longer))}
    found = [
        (RULE_LIST_LABEL, label.span("number"), label.span())
        for label in _list_labels(outline, labels)
        if label.start() in proven
    ]
    for label in labels:
        match = _SECTION_HEADING.match(outline, label.start())
        # `this factor: 1.5 Pay Periods A.`
        if re.search(r"[:;]\s*\Z", outline[max(0, label.start() - 12) : label.start()]):
            continue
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
