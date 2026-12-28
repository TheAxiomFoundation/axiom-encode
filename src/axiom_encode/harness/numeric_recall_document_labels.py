"""Labels of a document that numeric recall discharges when the module does not use them.

A flattened manual or regulation prints labels in running text: ``C. Joint Application
Procedure 1. To facilitate``. The older rules read such a label only in a run of two or
three members. These rules read one label by its position and by what stands before it,
in the unit or on another page of the document.

Every rule has one more condition: **the module does not use the number.** When a formula
or a parameter of the module holds the same number, the number can be a value that the
module takes from this place, so it keeps its demand. Without a module nothing is
discharged.

Rules (US units; registered in ``numeric_recall_structural_labels``):

``list-ordinal/first-behind-lettered-heading``
    ``C. Joint Application Procedure 1. To facilitate``. Proof: a capital letter with a
    full stop opens the text, a line, a sentence or the body of a numbered section; a
    title-case heading of up to ``HEADING_WORDS`` words follows; then ``1.`` and an item
    that is a clause. A heading with a word that names a quantity or a schedule key
    (``C. Household Size 1. ...``) proves nothing.
``reference/lettered-table``
    ``Table 25.2.a, Treatment of Assets``: ``Table``, the number, and a letter directly
    behind the second full stop.
``citation/federal-code-named-division``
    The title number of ``42 U.S.C. Chapter 7``, ``11 U.S.C. Section 1301`` and ``42 CFR
    section 435.1010``. Proof: the Code has a title of that number, a word or a mark that
    leads to a citation stands in front, and no unit word follows.
``running-header/repeated-head-page-counter``
    ``<head> <n>`` at the head of a page unit, where ``<head>`` is two to eight words of
    a title. Proof: at least ``MIN_SUPPORTING_PAGES`` of the nearest pages of the document
    open with the same words, and the number less the page ordinal of the citation path is
    the same on each. A page without such neighbours keeps its demand, and so does a head
    with a word that names a quantity or a schedule key (``Household Size 4``).
"""

from __future__ import annotations

import re
from collections.abc import Iterator

import yaml

from .numeric_recall_closed_forms import _ONE_GAP, _is_free
from .numeric_recall_page_references import _NEAREST_PAGES
from .numeric_recall_structural_labels import (
    _LIMIT_OPENS_ITEM,
    _LIST_FORMS,
    _NUMBER_OPENS_ITEM,
    _TAKES_A_NUMBER,
    HEADING_WORDS,
    RULE_FIRST_BEHIND_HEADING,
    RULE_LETTERED_TABLE,
    RULE_NAMED_DIVISION,
    RULE_REPEATED_HEAD_COUNTER,
    StructuralLabelDischarge,
    _is_us,
    _names_a_quantity_or_key,
)
from .running_header_witness import (
    MIN_SUPPORTING_PAGES,
    bound_document_pages,
    page_document,
)

_Span = tuple[int, int]
_Found = tuple[str, _Span, _Span]

#: The fewest words of a clause: `1. Individual.` is a row of a schedule.
ITEM_WORDS = 4
#: How far before a label its heading is read.
_HEADING_WINDOW = 200

_TITLE_WORD = r"[A-Z][\w’'/&-]*"
_SMALL_WORD = r"(?:a|an|and|by|for|from|in|of|on|or|the|to|with)"
_TITLE = (
    rf"{_TITLE_WORD}(?:[ \t]+(?:{_TITLE_WORD}|{_SMALL_WORD})){{0,{HEADING_WORDS - 1}}}"
)
_LETTERED_HEADING = re.compile(
    rf"(?:\A|\n[ \t]*|[.;:][)\]\"”’]?[ \t]+|(?<![\w.])[0-9]+(?:\.[0-9]+)+[ \t]+{_TITLE}[ \t]+)"
    rf"(?P<heading>(?<![\w.])[A-Z]\.[ \t]+(?P<title>{_TITLE}))[ \t]*\Z"
)
_ITEM = re.compile(r"[ \t]+[\"“‘'(]?[A-Z][^\n]*")
_WORD = re.compile(r"[^\W\d_]+(?:[’'/-][^\W\d_]+)*")
_LETTERED_TABLE = re.compile(
    r"(?<![A-Za-z])Table[ \t]+(?P<number>[1-9][0-9]{0,2}\.[1-9][0-9]?)[ \t]?\.[a-z]"
    r"(?=[.,]?\s+[A-Z])"
)
# The U.S. Code has 54 titles and the Code of Federal Regulations has 50.
_NAMED_DIVISION = re.compile(
    r"(?<![\w.,/$-])(?P<number>(?:[1-9]|[1-4][0-9]|50)(?= C)|(?:[1-9]|[1-4][0-9]|5[0-4])(?= U)) "
    rf"(?:U\.? ?S\.? ?C\.?|C\.?F\.?R\.?){_ONE_GAP}(?:[Cc]hapter|[Ss]ections?|[Pp]art){_ONE_GAP}"
    r"[1-9][0-9]*(?:\.[0-9]+)?(?![0-9])"
)
# What stands in front of a citation: an opening bracket, a mark behind a word, the
# start of a line, or a word that leads to it.
_CITATION_LEAD = re.compile(
    r"(?:[(\[]|[A-Za-z)][.,;:]\s+|\n[ \t]*|\A[ \t]*"
    r"|(?<![A-Za-z])(?:at|by|in|of|per|see|to|under|with)\s+)\Z",
    re.IGNORECASE,
)
_HEAD_COUNTER = re.compile(
    r"\A\s*(?P<head>[A-Z][A-Za-z&’'-]*(?:[ \t]+[A-Z][A-Za-z&’'-]*){1,7})[ \t]+"
    r"(?P<number>[1-9][0-9]{0,3})(?=\s)"
)
_NUMBER = re.compile(r"(?<![\w.])[0-9]+(?:\.[0-9]+)?(?![\w.]*[A-Za-z_])")


def _module_numbers(content: str | None) -> frozenset[float] | None:
    """Every number in a version of a rule, or ``None`` without a readable module."""

    try:
        payload = yaml.safe_load(content) if content else None
    except (yaml.YAMLError, ValueError):
        return None
    rules = payload.get("rules", []) if isinstance(payload, dict) else None
    if not isinstance(rules, list):
        return None
    found: set[float] = set()
    seen: set[int] = set()

    def read(value: object) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (dict, list)):
            if id(value) in seen:
                return  # an alias of the YAML that holds itself
            seen.add(id(value))
        if isinstance(value, (int, float)):
            found.add(float(value) if abs(value) < 1e300 else float("inf"))
        elif isinstance(value, str):
            text = re.sub(r"(?<=[0-9])[,_](?=[0-9]{3})", "", value)
            found.update(float(number) for number in _NUMBER.findall(text))
        elif isinstance(value, dict):
            for key, item in value.items():
                read(key)
                read(item)
        elif isinstance(value, list):
            for item in value:
                read(item)

    for rule in rules:
        versions = rule.get("versions") if isinstance(rule, dict) else None
        for version in versions if isinstance(versions, list) else ():
            if isinstance(version, dict):
                read({k: v for k, v in version.items() if k != "effective_from"})
    return frozenset(found)


def _opens_a_clause(text: str, label: _Span) -> bool:
    """Whether a clause of the document's own prose follows the ``label``.

    `5. Days later the case closes` opens with a unit word: the number can count it.
    """

    end = label[1]
    item = _ITEM.match(text, end)
    if (
        item is None
        or not _is_free(text, *label)
        or _NUMBER_OPENS_ITEM.match(text, end)
        or _LIMIT_OPENS_ITEM.match(text, end)
    ):
        return False
    sentence = re.split(r"[.!?;:](?=\s|\Z)", item.group())[0]
    return len(_WORD.findall(sentence)) >= ITEM_WORDS


def _first_labels_behind_a_heading(text: str) -> Iterator[_Found]:
    for label in _LIST_FORMS["dot"].finditer(text):
        if int(label["n"]) != 1 or not _opens_a_clause(text, label.span()):
            continue
        start = max(0, label.start() - _HEADING_WINDOW)
        heading = _LETTERED_HEADING.search(text[start : label.start()])
        # `Households With Less Than 1.`: the last word takes the number.
        if (
            heading is not None
            and not _names_a_quantity_or_key(heading["title"])
            and not _TAKES_A_NUMBER.fullmatch(heading["title"].split()[-1])
        ):
            matched = (start + heading.start("heading"), label.end())
            yield RULE_FIRST_BEHIND_HEADING, label.span("n"), matched


def _reference_forms(text: str) -> Iterator[_Found]:
    from .source_completeness import _us_cfr_title_is_bound

    for rule, pattern in (
        (RULE_LETTERED_TABLE, _LETTERED_TABLE),
        (RULE_NAMED_DIVISION, _NAMED_DIVISION),
    ):
        for match in pattern.finditer(text):
            # `Under 5 U.S.C. chapter 85 dollars are paid`: a unit word behind it.
            # `At least 7 CFR Part 273 applies`: no word that leads to a citation.
            if _is_free(text, match.start(), match.end()) and (
                rule != RULE_NAMED_DIVISION
                or _CITATION_LEAD.search(
                    text, max(0, match.start() - 24), match.start()
                )
                and not _us_cfr_title_is_bound(text, match.start())
            ):
                yield rule, match.span("number"), match.span()


def _repeated_head_counter(text: str, corpus_citation_path: str) -> Iterator[_Found]:
    """The page number behind a head that the nearest pages of the document repeat."""

    match = _HEAD_COUNTER.match(text)
    place = page_document(corpus_citation_path)
    # `Household Size 4`: the key of a schedule can go up with the page.
    if match is None or place is None or _names_a_quantity_or_key(match["head"]):
        return
    ordinal = place[1]
    pages = bound_document_pages(corpus_citation_path) or {}
    nearest = sorted(
        (page for page in pages if page != ordinal),
        key=lambda page: (abs(page - ordinal), page),
    )[:_NEAREST_PAGES]
    support = sum(
        other is not None
        and other["head"].split() == match["head"].split()
        and int(other["number"]) - page == int(match["number"]) - ordinal
        for page in nearest
        for other in (_HEAD_COUNTER.match(pages[page] or ""),)
    )
    if support >= MIN_SUPPORTING_PAGES:
        yield RULE_REPEATED_HEAD_COUNTER, match.span("number"), match.span()


def document_label_discharges(
    source_text: str, content: str | None, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    """The labels that a rule above proves and that the module does not use."""

    if not _is_us(corpus_citation_path):
        return ()
    used = _module_numbers(content)
    if used is None:
        return ()
    found = [
        *_first_labels_behind_a_heading(source_text),
        *_reference_forms(source_text),
        *_repeated_head_counter(source_text, corpus_citation_path),
    ]
    return tuple(
        StructuralLabelDischarge(rule, span, matched)
        for rule, span, matched in sorted(found, key=lambda item: item[1])
        if float(source_text[slice(*span)]) not in used
    )
