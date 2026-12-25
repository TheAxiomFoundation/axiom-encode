"""Labels of a numbered list that runs over the pages of one document.

The corpus stores a manual page by page, so a page often holds ``7.`` and ``8.`` of
a list that opened two pages before. The page alone cannot prove that they are
labels. The other pages of the same document, from the bound corpus release, can.

``list-ordinal/document-run``
    A label ``N.`` or ``N)`` of a run ``1, 2, ..., k`` (k >= 3) that is read over
    the unit's page and at most `PAGES_AROUND` pages before and after it. All of
    these hold:

    1. **Pages.** The pages follow each other without a gap. A missing page cuts
       the text. The proven running header and footer items of each page are left
       out, and a counter ``Page | N`` before the text of a page when a page beside
       it counts on by one.
    2. **Position.** Label 1 follows the colon of a lead-in that names no quantity,
       a heading phrase, or the end of a sentence. Each later label follows the end
       of a sentence or an item separator, or closed brackets or quotes when it is
       the next number of an open list. The first text of a page counts only when
       the page before it ends a sentence. A number behind a word (``size is 2.
       Bob``) is no label.
    3. **Series.** Only a nested list, which opens with its own 1, may stand
       between two labels. A label that skips or repeats a number voids every list
       that is open there.
    4. **Items.** Each item starts with a capital letter, and none with a number
       word or a word that a number counts. The items do not count or key their
       numbers (the tests of ``list-ordinal/whole-run``).

    Only labels of the unit's own page are released. Without bound pages the rule
    releases nothing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from axiom_encode.harness.running_header_witness import (
    bound_document_pages,
    page_document,
    running_header_items,
)

if TYPE_CHECKING:
    from axiom_encode.harness.numeric_recall_structural_labels import _RunToken

RULE_DOCUMENT_RUN = "list-ordinal/document-run"
DOCUMENT_RUN_RULES: Mapping[str, str] = {
    RULE_DOCUMENT_RUN: (
        "a label of a list run 1..k, k >= 3, over consecutive pages of the document"
    ),
}

#: How many pages before and after the unit's page the rule reads.
PAGES_AROUND = 6
#: The fewest labels of a run that this rule proves.
DOCUMENT_RUN_MINIMUM = 3

_Span = tuple[int, int]
_PAGE_COUNTER = re.compile(r"Page[ \t]*\|[ \t]*(?P<count>[1-9][0-9]{0,4})(?=\s)")
_CLOSED_BRACKET_BEFORE = re.compile(r"[)\]”\"][ \t]*\Z")
_SENTENCE_ENDS = re.compile(r"[.!?;:][)\]\"”’]?\Z")


def _page_count(text: str) -> int | None:
    counter = _PAGE_COUNTER.match(text)
    return int(counter["count"]) if counter else None


def _without_headers(
    text: str, *, document: str, page: int, pages: Mapping[int, str]
) -> str:
    """`text` with its proven header and footer items as line breaks."""

    spans = [
        item.span
        for item in running_header_items(
            text, corpus_citation_path=f"{document}/page-{page}"
        )
    ]
    counter = _PAGE_COUNTER.match(text)
    if counter is not None and any(
        _page_count(pages.get(page + step, "").strip()) == int(counter["count"]) + step
        for step in (-1, 1)
    ):
        spans.append(counter.span())
    for start, end in spans:
        text = text[:start] + "\n" * (end - start) + text[end:]
    return text


def _joined_pages(
    text: str, *, document: str, page: int, pages: Mapping[int, str]
) -> tuple[str, int, frozenset[int]]:
    """The pages around the unit, where its text starts, and each page start."""

    first = page
    while first > page - PAGES_AROUND and pages.get(first - 1, "").strip():
        first -= 1
    joined, own, starts = "", 0, set()
    for number in range(first, page + PAGES_AROUND + 1):
        body = text if number == page else pages.get(number, "").strip()
        if not body:
            break
        if number == page:
            own = len(joined)
        starts.add(len(joined))
        joined += (
            _without_headers(body, document=document, page=number, pages=pages) + "\n"
        )
    return joined, own, frozenset(starts)


def _stands_as_label(text: str, token: _RunToken, starts: frozenset[int]) -> bool:
    start = token.label.label[0]
    before = text[:start].rstrip()
    if any(len(before) <= top <= start for top in starts):
        # The first text of a page: the page before must end a sentence.
        return not before or _SENTENCE_ENDS.search(before) is not None
    return token.ended or token.label.position in {"lead", "stamp"}


def _runs(text: str, form: str, starts: frozenset[int]) -> list[list[_RunToken]]:
    from axiom_encode.harness.numeric_recall_structural_labels import (
        _LIST_FORMS,
        _heading_opens_run,
        _run_tokens,
    )

    found: list[list[_RunToken]] = []
    void: set[int] = set()
    open_runs: list[int] = []
    for token in _run_tokens(text, _LIST_FORMS[form]):
        value = token.label.value
        stands = _stands_as_label(text, token, starts)
        if value == 1:
            if stands or _heading_opens_run(token.line):
                open_runs.append(len(found))
                found.append([token])
            continue
        fits = next(
            (i for i in reversed(open_runs) if found[i][-1].label.value == value - 1),
            None,
        )
        if not stands and (
            fits is None or _CLOSED_BRACKET_BEFORE.search(token.line) is None
        ):
            continue  # a number in the text
        if fits is None:
            void.update(open_runs)
            open_runs.clear()
            continue
        del open_runs[open_runs.index(fits) + 1 :]
        found[fits].append(token)
    return [run for index, run in enumerate(found) if index not in void]


def _is_proven(run: Sequence[_RunToken]) -> bool:
    from axiom_encode.harness.numeric_recall_structural_labels import (
        _inline_run_counts_its_items,
        _items_share_their_first_word,
        _lead_opens_run,
        _words_agree_in_number,
    )

    words = [token.label.word for token in run]
    return (
        len(run) >= DOCUMENT_RUN_MINIMUM
        and all(
            token.label.item and not token.counted and not token.numbered
            for token in run
        )
        and (run[0].label.position != "lead" or _lead_opens_run(run[0].line))
        and not _inline_run_counts_its_items([token.label for token in run])
        and not _words_agree_in_number(words)
        and not _items_share_their_first_word(words)
    )


def document_run_labels(
    text: str, *, corpus_citation_path: str
) -> tuple[tuple[_Span, _Span], ...]:
    """The digits and the label of each proven list number of the unit's page."""

    located = page_document(corpus_citation_path)
    pages = bound_document_pages(corpus_citation_path) if located else None
    if located is None or not pages:
        return ()
    joined, own, starts = _joined_pages(
        text, document=located[0], page=located[1], pages=pages
    )
    return tuple(
        (
            (token.label.digits[0] - own, token.label.digits[1] - own),
            (token.label.label[0] - own, token.label.label[1] - own),
        )
        for form in ("dot", "close")
        for run in _runs(joined, form, starts)
        if _is_proven(run)
        for token in run
        if own <= token.label.label[0] < own + len(text)
    )
