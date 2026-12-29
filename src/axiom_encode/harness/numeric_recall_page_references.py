"""Page headers and section references that complete-source numeric recall discharges.

A manual prints its page number and its chapter at the head of each page, and it
names its own sections by number. Such a number places the page or points to a
section; it is no value of the law. Each rule reads one closed form, and each
form carries its own proof: the citation path of the unit, the other pages of the
same document, a second number in the same header, or the name of the act. There is no
list of words to ignore. A number that no form covers keeps its demand, and so does
a number with a currency sign, an operator, a percent sign or a unit directly beside
it.

Rules (US units; registered in ``numeric_recall_structural_labels``):

``running-header/run-in-page-counter``
    ``Page | <n>`` at the head of a page unit, also when the text of the page
    follows on the same line. Proof: at least ``MIN_SUPPORTING_PAGES`` of the
    nearest pages of the document open in the same form, and the number less the
    page ordinal of the citation path is the same on each.
``running-header/chapter-and-section``
    ``CHAPTER: <4 digits> SECTION: <4 digits>`` at the head of a unit, with the
    section also as ``3200.00.00``. Proof: both labels stand there, and the section
    starts with the two digits of the chapter.
``reference/own-chapter-passage``
    ``<4 digits>.<4 digits>``, a passage of the manual chapter that the citation path
    names (``800-...`` owns ``0840.0101``), where a title and a program tag follow
    (``0840.0101 Face-To-Face Interview (MSSI)``), or in a list after ``passage`` or
    ``Refer to``.
``heading/letter-spaced-behind-header``
    The page number of the unit's own header and the section number of the
    letter-spaced heading directly behind it (``310 1 2 . 6 D E P E N D E N T``), also
    with the ``Chapter <n>`` title of the same chapter between them. Proof: a
    table of contents on another page of the document prints that number with the
    same title and a dot leader (``12.6 Dependent Care Deduction ..... 165``), and no
    amount, operator, percent sign or unit stands beside that print.
``reference/titled-section-of-document``
    ``See 11.5 Unearned Income``: a section number with its title behind ``see``,
    ``section``, ``in``, ``with`` or ``of``, an opening bracket, or a sentence end.
    Proof: another page of the document prints that number and the same title as a
    letter-spaced heading.
``citation/named-act-section``
    ``Section 101(a) 15 and 101 (a) 20 of the INA``: every number of the citation,
    also with a space before or behind a paragraph; and ``1619 status``, the status
    under section 1619 of the Social Security Act, in a unit that also names
    ``1619(a)``, ``1619(b)`` or ``section 1619``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from axiom_encode.harness.numeric_recall_reference_numbers import (
    _COUNT_FOLLOWS,
    _VALUE_AFTER,
)
from axiom_encode.harness.running_header_witness import (
    MIN_SUPPORTING_PAGES,
    bound_document_pages,
    page_document,
)

RULE_RUN_IN_PAGE_COUNTER = "running-header/run-in-page-counter"
RULE_CHAPTER_AND_SECTION = "running-header/chapter-and-section"
RULE_OWN_CHAPTER_PASSAGE = "reference/own-chapter-passage"
RULE_SPACED_BEHIND_HEADER = "heading/letter-spaced-behind-header"
RULE_TITLED_SECTION = "reference/titled-section-of-document"
RULE_NAMED_ACT_SECTION = "citation/named-act-section"

#: The registered rules and what each proves.
PAGE_REFERENCE_RULES = {
    RULE_RUN_IN_PAGE_COUNTER: "the page counter that opens the pages of a document",
    RULE_CHAPTER_AND_SECTION: "the chapter and the section of a page header",
    RULE_OWN_CHAPTER_PASSAGE: "a passage number of the unit's own manual chapter",
    RULE_SPACED_BEHIND_HEADER: "a letter-spaced section number behind its header",
    RULE_TITLED_SECTION: "a section number whose heading another page prints",
    RULE_NAMED_ACT_SECTION: "a section of a named act",
}

_Span = tuple[int, int]

#: How many of the nearest pages the counter proof reads.
_NEAREST_PAGES = 12
_PAGE_COUNTER = re.compile(r"\A\s*Page[ \t]*\|[ \t]*(?P<number>[1-9][0-9]{0,3})(?=\s)")
_CHAPTER_AND_SECTION = re.compile(
    r"\A[^\n]{0,80}?\bCHAPTER:[ \t]*(?P<chapter>(?P<lead>[1-9][0-9])[0-9]{2})"
    r"(?:[ \t]+[A-Z]{2,}){0,4}[ \t]+SECTION:[ \t]*"
    r"(?P<section>(?P=lead)[0-9]{2}(?:\.[0-9]{2}){0,3})(?=[ \t]+[A-Z]{2,}|\s*\n)"
)
_PATH_CHAPTER = re.compile(r"(?P<lead>[1-9][0-9]?)00-(?!percent)[a-z]")
# Every chapter of the manual that this form reads tags a passage with programs.
_PROGRAM = r"(?:FS|TCA|MSSI|SFP|MFAM|CIC|RAP)"
_PROGRAM_TAG = rf"\({_PROGRAM}(?:,[ \t]*{_PROGRAM}){{0,6}}\)"
_SPACED_LABEL = (
    r"(?P<number>(?P<whole>[1-9](?: [0-9])?) ?\. ?(?P<part>[1-9](?: [0-9])?))"
)
_SPACED_WORDS = r"(?P<title>[A-Z](?: [A-Z&/,'’()-]){4,})(?![A-Za-z])"
_BEHIND_PAGE = re.compile(
    rf"\A\s*(?:[A-Z&] )+M A N U A L[ \t]*\r?\n[ \t]*\r?\n\s*(?P<page>[1-9][0-9]{{0,3}})[ \t]+"
    rf"(?:Chapter[ \t]+(?P<chapter>[1-9][0-9]?)[ \t]+[A-Z][^\n0-9.]{{2,90}}?[ \t]+)?"
    rf"{_SPACED_LABEL} {_SPACED_WORDS}"
)
_SPACED_HEADING = re.compile(rf"(?<!\S){_SPACED_LABEL} {_SPACED_WORDS}")
# What opens a reference to a section; `Percent 7.5 Medical Deduction` is a row.
_REFERENCE_OPENS = re.compile(
    r"(?:\A|[(.]|(?<![A-Za-z])(?:[Ss]ee|[Ss]ections?|in|with|of))[ \t]*\Z"
)
# Operators that `_us_locator_is_bound` does not read: `x 11.5`, `20 % 11.5`.
_OPERATOR_BEFORE = re.compile(r"(?:(?<![A-Za-z])[xX]|%)\s*\Z")
_TITLED_SECTION = re.compile(
    r"(?<![\w.,/$-])(?P<number>[1-9][0-9]?\.[1-9][0-9]?)[ \t]+"
    r"(?P<title>[A-Z][A-Za-z’'/-]*(?:[ \t]+[A-Za-z&][A-Za-z’'/-]*){0,9})"
)
_CONTENTS_ENTRY = re.compile(
    r"(?<![\w.,/$-])(?P<number>[1-9][0-9]?\.[1-9][0-9]?)[ \t]+"
    r"(?P<title>[A-Z][^\n.]{3,160}?)[ \t]*\.{4}"
)
#: The fewest letters of a title that the two prints must share.
_MIN_TITLE_LETTERS = 10
_ACT_PARAGRAPH = r"(?:[ \t]?\([A-Za-z0-9]{1,5}\))"
# A number parts the two paragraph runs, so a run can be read in one way only.
_ACT_SECTION = (
    rf"[1-9][0-9]{{2,3}}{_ACT_PARAGRAPH}+"
    rf"(?:[ \t]?[1-9][0-9]?(?![0-9]){_ACT_PARAGRAPH}*)?"
)
_NAMED_ACT_SECTION = re.compile(
    rf"(?<![A-Za-z])[Ss]ections?[ \t]+(?P<number>{_ACT_SECTION}"
    rf"(?:(?:,[ \t]*(?:and[ \t]+|or[ \t]+)?|[ \t]+(?:and|or)[ \t]+){_ACT_SECTION})*)"
    r"(?=,?[ \t]+of[ \t]+the[ \t]+(?:INA\b|Immigration[ \t]+and[ \t]+Nationality[ \t]+Act\b))"
)
_STATUS_1619 = re.compile(
    r"(?<![\w.,/$-])(?P<number>1619)(?=[ \t]?(?:-[ \t]?SSI[ \t]+)?[ \t]?(?i:status)\b)"
)
_SECTION_1619 = re.compile(
    r"(?<![\w.,/$-])1619[ \t]?\([ab]\)|(?i:\bsection)[ \t]+1619\b"
)


def _letters(text: str) -> str:
    return "".join(char for char in text.upper() if "A" <= char <= "Z")


def _same_title(one: str, other: str) -> bool:
    """Whether two prints share the title; a print can hold a letter more."""

    return min(len(one), len(other)) >= _MIN_TITLE_LETTERS and (
        one.startswith(other) or other.startswith(one)
    )


def _spaced_number(match: re.Match[str]) -> str:
    return re.sub(r"\s", "", match["number"])


def _page_counter(text: str, corpus_citation_path: str) -> Iterator[re.Match[str]]:
    """The counter of the unit's page, when the nearest pages prove it."""

    match = _PAGE_COUNTER.match(text)
    place = page_document(corpus_citation_path)
    if match is None or place is None:
        return
    ordinal = place[1]
    pages = bound_document_pages(corpus_citation_path) or {}
    nearest = sorted(
        (page for page in pages if page != ordinal),
        key=lambda page: (abs(page - ordinal), page),
    )[:_NEAREST_PAGES]
    offset = int(match["number"]) - ordinal
    support = sum(
        other is not None and int(other["number"]) - page == offset
        for page in nearest
        for other in (_PAGE_COUNTER.match(pages[page] or ""),)
    )
    if support >= MIN_SUPPORTING_PAGES:
        yield match


def _own_chapter_passages(corpus_citation_path: str) -> tuple[re.Pattern[str], ...]:
    """The passage labels of the chapter that a segment of the path names."""

    leads = {
        found["lead"].zfill(2)
        for segment in corpus_citation_path.split("/")[3:]
        if (found := _PATH_CHAPTER.match(segment)) is not None
    }
    if len(leads) != 1:
        return ()
    label = rf"{leads.pop()}[0-9]{{2}}\.[0-9]{{4}}(?:\.[0-9]{{2}})?(?![0-9])"
    joined = r"(?:,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through|-|–)[ \t]+)"
    return (
        re.compile(
            rf"(?<![\w.,/$-])(?P<number>{label})[ \t]+[A-Z][^\n.$%]{{2,120}}?{_PROGRAM_TAG}"
        ),
        re.compile(
            r"(?<![A-Za-z])(?:(?i:passages?|refer[ \t]+to(?:[ \t]+passages?)?))[ \t]+"
            rf"(?P<number>{label}(?:{joined}{label})*)(?![\w%])"
        ),
    )


def _spaced_behind_header(
    text: str, corpus_citation_path: str
) -> Iterator[re.Match[str]]:
    """The spaced section number that follows the unit's own page header."""

    from axiom_encode.harness.source_completeness import (
        _us_locator_is_bound as is_bound,
    )

    match = _BEHIND_PAGE.match(text)
    place = page_document(corpus_citation_path)
    if match is None or place is None or int(match["page"]) != place[1]:
        return
    whole = match["whole"].replace(" ", "")
    if match["chapter"] is not None and match["chapter"] != whole:
        return
    number, title = _spaced_number(match), _letters(match["title"])
    for page, body in (bound_document_pages(corpus_citation_path) or {}).items():
        if page != place[1] and any(
            entry["number"] == number
            and _same_title(_letters(entry["title"]), title)
            and not is_bound(body, entry.start(), entry.end("number"))
            and not _VALUE_AFTER.match(body, entry.end("number"))
            for entry in _CONTENTS_ENTRY.finditer(body or "")
        ):
            yield match
            return


def _titled_sections(text: str, corpus_citation_path: str) -> Iterator[re.Match[str]]:
    """The titled section numbers whose heading another page of the document prints."""

    wanted = [
        match
        for match in _TITLED_SECTION.finditer(text)
        if _REFERENCE_OPENS.search(text, max(0, match.start() - 12), match.start())
    ]
    place = page_document(corpus_citation_path)
    if not wanted or place is None:
        return
    numbers = {match["number"] for match in wanted}
    headings: dict[str, set[str]] = {}
    for page, body in (bound_document_pages(corpus_citation_path) or {}).items():
        if page == place[1]:
            continue
        for heading in _SPACED_HEADING.finditer(body or ""):
            if (number := _spaced_number(heading)) in numbers:
                headings.setdefault(number, set()).add(_letters(heading["title"]))
    for match in wanted:
        title = _letters(match["title"])
        if any(
            _same_title(title, heading) for heading in headings.get(match["number"], ())
        ):
            yield match


def page_reference_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule, the discharged span and the whole match of each closed form."""

    from axiom_encode.harness.source_completeness import _us_locator_is_bound

    def found() -> Iterator[tuple[str, re.Match[str], str]]:
        for match in _page_counter(text, corpus_citation_path):
            yield RULE_RUN_IN_PAGE_COUNTER, match, "number"
        header = _CHAPTER_AND_SECTION.match(text)
        if header is not None:
            yield RULE_CHAPTER_AND_SECTION, header, "chapter"
            yield RULE_CHAPTER_AND_SECTION, header, "section"
        for pattern in _own_chapter_passages(corpus_citation_path):
            for match in pattern.finditer(text):
                # `Refer to 0840.0101 3 persons`, `Refer to 0840.0101 per month`.
                if not (
                    _COUNT_FOLLOWS.match(text, match.end())
                    or _VALUE_AFTER.match(text, match.end())
                ):
                    yield RULE_OWN_CHAPTER_PASSAGE, match, "number"
        for match in _spaced_behind_header(text, corpus_citation_path):
            yield RULE_SPACED_BEHIND_HEADER, match, "page"
            yield RULE_SPACED_BEHIND_HEADER, match, "number"
        for match in _titled_sections(text, corpus_citation_path):
            yield RULE_TITLED_SECTION, match, "number"
        for match in _NAMED_ACT_SECTION.finditer(text):
            yield RULE_NAMED_ACT_SECTION, match, "number"
        if _SECTION_1619.search(text) is not None:
            for match in _STATUS_1619.finditer(text):
                yield RULE_NAMED_ACT_SECTION, match, "number"

    for rule, match, group in found():
        start, end = match.span(group)
        # The bar of `Page | 69` is part of the form, no operator.
        if rule == RULE_RUN_IN_PAGE_COUNTER:
            start = match.start()
        if not _us_locator_is_bound(text, start, end) and not _OPERATOR_BEFORE.search(
            text, max(0, start - 80), start
        ):
            yield rule, match.span(group), match.span()
