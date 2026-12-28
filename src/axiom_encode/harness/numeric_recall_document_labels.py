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
``list-ordinal/behind-a-sentence``
    ``... as separate households. 2. Categories of ineligible persons include``. Proof:
    the label stands directly behind the end of a sentence or an item separator, and a
    clause follows. A label above 1 needs the label before it: the last label in front of
    it, in the unit (at most ``LONG_RUN_WINDOW`` characters away) or on the page before,
    has the number less one. A list from a page before is read back to its ``1.``, over
    at most twelve pages. A sentence in front that ends in a quantity or names a schedule
    key proves nothing. In front of a ``1.`` a word of the lists for quantities and keys
    refuses at any place of the sentence (``apply by the number of children in the home.
    1. ...``). Limit: a full sentence between that one and the label hides it. No label of
    a run is released when the lead of its first label names a quantity or a key
    (``Number of violations: 1. ... 2. ...``) or when its items look like steps of one
    schedule.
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
from typing import NamedTuple

import yaml

from .numeric_recall_closed_forms import _ONE_GAP, _is_free
from .numeric_recall_page_references import _NEAREST_PAGES
from .numeric_recall_structural_labels import (
    _ITEM_LETTER,
    _KEYS_TWO_ITEMS,
    _LIMIT_OPENS_ITEM,
    _LIST_FORMS,
    _NAMES_A_SCHEDULE_KEY,
    _NUMBER_OPENS_ITEM,
    _REFERENCE_ABBREVIATION,
    _TAKES_A_NUMBER,
    HEADING_WORDS,
    LONG_RUN_WINDOW,
    RULE_BEHIND_A_SENTENCE,
    RULE_FIRST_BEHIND_HEADING,
    RULE_LETTERED_TABLE,
    RULE_NAMED_DIVISION,
    RULE_REPEATED_HEAD_COUNTER,
    StructuralLabelDischarge,
    _inline_label,
    _inline_position,
    _inline_run_counts_its_items,
    _InlineLabel,
    _is_us,
    _items_share_their_first_word,
    _lead_names_quantity,
    _names_a_quantity_or_key,
    _words_agree_in_number,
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
#: How far before a label its sentence is read.
_SENTENCE_WINDOW = 1000

#: How many first words of a run are compared (each with each).
_RUN_READ = 40

_TITLE_WORD = r"[A-Z][\w’'/&-]*"
_SMALL_WORD = r"(?:a|an|and|by|for|from|in|of|on|or|the|to|with)"
_TITLE = (
    rf"{_TITLE_WORD}(?:[ \t]+(?:{_TITLE_WORD}|{_SMALL_WORD})){{0,{HEADING_WORDS - 1}}}"
)
_LETTERED_HEADING = re.compile(
    rf"(?:\A|\n[ \t]*|[.;:][)\]\"”’]?[ \t]+|(?<![\w.])[0-9]+(?:\.[0-9]+)+[ \t]+{_TITLE}[ \t]+)"
    rf"(?P<heading>(?<![\w.])[A-Z]\.[ \t]+(?P<title>{_TITLE}))[ \t]*\Z"
)
_SENTENCE_END = re.compile(r"[.!?;][)\]\"”’]?\s+")
# `; and 2.`: the item in front ends before the conjunction.
_ITEM_CONJUNCTION = re.compile(r"[;,]\s+(?:and|or)\Z")
# The end of the sentence in front of a `1.`. A semicolon ends none, nor does a full stop
# before a small letter (`the U.S. home`) or behind a short capital word (`St. Louis`) or
# an abbreviation (`under sec. 5`).
_LEAD_END = re.compile(
    r"(?<![^A-Za-z][A-Z]\.)(?<![^A-Za-z][A-Z][A-Za-z]\.)"
    r"(?<![^A-Za-z][A-Z][A-Za-z]{2}\.)"
    + "".join(
        rf"(?<![^A-Za-z]{re.escape(word)}\.)"
        for word in "art ch cf e.g i.e no nos par pars pt sec secs subsec vs".split()
    )
    + r"(?<=[.!?])[)\]\"”’]?\s+(?![a-z])"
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


def _sets_a_schedule(sentence: str) -> bool:
    """Whether the sentence in front of a label above 1 can say what the number counts.

    The sentence belongs to the item before, so an amount counts only at its end
    (`1. The office takes $20 from the grant and signs the form. 2. ...`). A key counts
    anywhere.
    """

    return bool(
        _lead_names_quantity(sentence.rstrip(".;"))
        or _NAMES_A_SCHEDULE_KEY.search(sentence)
    )


def _last_sentence(before: str) -> tuple[str, bool, bool]:
    """The last sentence of ``before``, whether it opens the text, and whether it is cut.

    A piece of fewer than ``ITEM_WORDS`` words (`See below.`) is read with the sentence
    before it.
    """

    cut = len(before) > _SENTENCE_WINDOW
    parts = _LEAD_END.split(" ".join(before[-_SENTENCE_WINDOW:].split()))
    last = parts.pop()
    while parts and len(_WORD.findall(last)) < ITEM_WORDS:
        last = f"{parts.pop()} {last}"
    return last, not parts and not cut, not parts and cut


def _opens_a_schedule(text: str, label: _Span, page_before: str) -> bool:
    """Whether the words in front of a `1.` can say what the numbers of its list count.

    No word of the sentence may name a quantity or a key, wherever it stands: `The rules
    below apply by the number of children in the home. 1. ...`. The sentence that opens
    a page is read with the end of the page before: it can be a header, or the rest of a
    sentence of that page. A sentence that is too long to be read whole opens a schedule.
    """

    before = text[max(0, label[0] - _SENTENCE_WINDOW - 1) : label[0]]
    lead, opens_the_page, cut = _last_sentence(before)
    if opens_the_page and page_before:
        foot, _, cut = _last_sentence(page_before)
        lead = f"{foot} {lead}"
    return bool(cut or _names_a_quantity_or_key(lead) or _KEYS_TWO_ITEMS.search(lead))


def _sentence_before(text: str, label: _Span | None = None) -> str:
    """The sentence or lead that ends at the label, or at the end of the text."""

    end = label[0] if label else len(text)
    before = text[max(0, end - _SENTENCE_WINDOW) : end].rstrip()
    return _SENTENCE_END.split(_ITEM_CONJUNCTION.sub(";", before))[-1]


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


class _Run(NamedTuple):
    """Labels whose numbers go up by one, in the order of the text."""

    labels: list[_InlineLabel]
    #: The numbers can count or key the items.
    keyed: bool
    #: The run starts above 1, and no `1.` stands in front of it in the text.
    open: bool


def _runs_in_order(text: str, page_before: str = "") -> list[_Run]:
    """The runs of list labels of the text.

    `Number of violations: 1. ... 2. ... 3. ...`: the lead of the first label names a
    key, so the whole ladder is one. A run above 1 whose own `1.` is no list label
    (`Household Size 1. ...`) or stands in another run (a nested list) is a ladder when
    any `1.` in front of it has such a lead. A lead that ends inside a run (`2. ...
    Number of violations: 3. ...`) keys the run.
    """

    from .source_completeness import _US_MANUAL_ABBREVIATION_BEFORE

    headed = {
        digits for _rule, digits, _matched in _first_labels_behind_a_heading(text)
    }
    one_seen = one_keyed = False
    runs: list[_Run] = []
    for match in _LIST_FORMS["dot"].finditer(text):
        line = text[text.rfind("\n", 0, match.start()) + 1 : match.start()]
        last = line[-12:].rstrip(" \t")
        position = "heading" if match.span("n") in headed else _inline_position(line)
        lead = _sentence_before(text, match.span()) or (
            "" if text[: match.start()].strip() else _sentence_before(page_before)
        )
        value = int(match["n"])
        if position == "heading":
            keyed = False
        elif value == 1:
            keyed = _opens_a_schedule(text, match.span(), page_before)
        elif position in ("stop", "semicolon"):
            keyed = _sets_a_schedule(lead)
        else:
            keyed = _names_a_quantity_or_key(lead)
        if value == 1:
            one_seen, one_keyed = True, one_keyed or keyed
        if (
            position is None
            or _ITEM_LETTER.match(text, match.end()) is None
            or _US_MANUAL_ABBREVIATION_BEFORE.search(last)
            or _REFERENCE_ABBREVIATION.search(last)
        ):
            continue
        label = _inline_label(text, match, position)
        if runs and value == runs[-1].labels[-1].value + 1:
            labels, before, is_open = runs[-1]
            # A sentence that ends in a quantity refuses the label behind it only.
            keyed = before or keyed and position not in ("stop", "semicolon")
            runs[-1] = _Run(labels + [label], keyed, is_open)
        else:
            above = value > 1
            runs.append(
                _Run([label], keyed or above and one_keyed, above and not one_seen)
            )
    return [
        run._replace(keyed=run.keyed or _items_key_a_schedule(run.labels))
        for run in runs
    ]


def _items_key_a_schedule(run: list[_InlineLabel]) -> bool:
    words = [label.word for label in run[:_RUN_READ]]
    return len(run) > 1 and (
        _inline_run_counts_its_items(run)
        or _words_agree_in_number(words)
        or _items_share_their_first_word(words)
    )


def _goes_on_from_a_list(first: int, corpus_citation_path: str) -> bool:
    """Whether the pages before show the list that the label ``first`` goes on.

    Read back page by page, to the page that holds the `1.` of the list. Each page ends
    in the label before, and no part of the list is a ladder.
    """

    place = page_document(corpus_citation_path)
    pages = (bound_document_pages(corpus_citation_path) or {}) if place else {}
    for back in range(1, _NEAREST_PAGES + 1) if place else ():
        text = pages.get(place[1] - back) or ""
        runs = _runs_in_order(text, pages.get(place[1] - back - 1) or "")
        if not runs or runs[-1].keyed or runs[-1].labels[-1].value != first - 1:
            return False
        if not runs[-1].open:
            return True
        first = runs[-1].labels[0].value
    return False


def _labels_behind_a_sentence(text: str, corpus_citation_path: str) -> Iterator[_Found]:
    place = page_document(corpus_citation_path)
    pages = (bound_document_pages(corpus_citation_path) or {}) if place else {}
    runs = _runs_in_order(text, pages.get(place[1] - 1) or "" if place else "")
    for number, run in enumerate(runs):
        if run.keyed or not any(
            label.position in ("stop", "semicolon") for label in run.labels
        ):
            continue
        goes_on = False
        if run.open:
            goes_on = number == 0 and _goes_on_from_a_list(
                run.labels[0].value, corpus_citation_path
            )
            if not goes_on:
                continue
        for index, label in enumerate(run.labels):
            if label.position not in ("stop", "semicolon"):
                continue
            if index:
                gap = label.label[0] - run.labels[index - 1].label[1]
                proven = gap <= LONG_RUN_WINDOW
            else:
                proven = label.value == 1 or goes_on
            if (
                proven
                and _opens_a_clause(text, label.label)
                # The run is keyed when the words in front of its `1.` set a schedule.
                and (
                    label.value == 1
                    or not _sets_a_schedule(_sentence_before(text, label.label))
                )
            ):
                yield RULE_BEHIND_A_SENTENCE, label.digits, label.label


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
        *_labels_behind_a_sentence(source_text, corpus_citation_path),
        *_reference_forms(source_text),
        *_repeated_head_counter(source_text, corpus_citation_path),
    ]
    return tuple(
        StructuralLabelDischarge(rule, span, matched)
        for rule, span, matched in sorted(found, key=lambda item: item[1])
        if float(source_text[slice(*span)]) not in used
    )
