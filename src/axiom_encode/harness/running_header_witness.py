"""A running page header or footer, proven against the other pages of its document.

A source unit that is one PDF page (``<document>/page-<n>``) holds the lines
that the document prints at the top or the foot of every page: a title with a
page counter (``BEM 554 12 of 37 FAP ALLOWABLE EXPENSES ...``), a page label
(``676-24``), a running footer (``Page 3 of 9``). Their numbers place the page
in the document; they state no rule. The gates that read numbers from source
text (numeric recall and the arithmetic reading of complete-source units)
must not demand them.

The witness is positive and structural. It reads the other page units of the
same document (the ``page-<m>`` rows under the same parent path in the bound
corpus release) and proves an *edge item* of the unit when all of these hold:

1. The item is a whole line among the first `EDGE_LINES` or the last
   `EDGE_LINES` lines with text of the page (the top or the bottom edge; the
   two edges do not overlap). It has no ``$`` and no ``%``, no date with a
   month name and no word "effective", and at most `MAX_ITEM_CHARS`
   characters.
2. Its *shape* is the item with one run of ASCII digits replaced by a slot;
   the rest of the shape holds a letter or a digit.
3. At least `MIN_SUPPORTING_PAGES` other pages of the document hold exactly
   one item of the same shape at the same edge, and on each of them the slot
   value minus the page ordinal is the same as on the unit. The slot is a
   page counter: it advances with the page, one for one.
4. The unit holds that shape once at that edge, and the item's text occurs
   once in the unit (as a token: ``676-24`` inside ``17-676-24`` is not an
   occurrence).
5. One proven item per edge. Two proven items at one edge prove neither.

A *head token* (the first run of characters without a space of an edge line,
with a digit) is an item too, for a page label that the text extraction joined
to the first line of the page body (``676-24 (e) In the food stamp program``).
It must meet 1-5, and at least one supporting page must hold the same shape as
a whole line at that edge (the label printed alone). Only the token is
proven; the rest of the line keeps its reading.

A dated edge line (``Effective Date: March 1, 2020 Page 3``, ``Revised
February 13, 2026``) proves nothing even with a page counter: its date can be
the start date of the rules on the page, so each of its numbers keeps its
demand.

Identical lines with no counter prove nothing: repeated form blocks and
duplicated pages print real values the same way on many pages. A counter that
does not advance with the page (a section number) proves nothing either.

The ``N of N`` counter of a document's last page (``BEM 554 37 of 37``) needs
no special case: the slot is the first ``37``, and the rest of the line is the
same text as on every other page.

Without the other pages there is no proof: when no document-pages provider is
bound (`document_pages_scope`), or the provider fails or returns too few
pages, nothing is proven and every number keeps its demand. The validator binds
the provider from its pinned corpus release (`corpus_document_pages`), so the
proof is the same in an encode, in CI, in signing and in a replay of the same
release.
"""

from __future__ import annotations

import contextlib
import contextvars
import re
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass

#: Lines with text that make up the top edge, and the bottom edge, of a page.
EDGE_LINES = 3
#: Other pages of the document that must carry the same shape at the same
#: edge with the same counter offset.
MIN_SUPPORTING_PAGES = 4
#: The longest edge item that can be proven; longer lines are page body.
MAX_ITEM_CHARS = 240

KIND_LINE = "line"
KIND_HEAD = "head"
EDGE_TOP = "top"
EDGE_BOTTOM = "bottom"

#: Given a unit's citation path, the page bodies of its document by page
#: ordinal (the unit's own page may be included), or None when unknown.
DocumentPagesProvider = Callable[[str], Mapping[int, str] | None]

_DOCUMENT_PAGES_PROVIDER: contextvars.ContextVar[DocumentPagesProvider | None] = (
    contextvars.ContextVar("_DOCUMENT_PAGES_PROVIDER", default=None)
)

_PAGE_PATH = re.compile(r"(?P<document>[^\s]+)/page-(?P<page>[1-9][0-9]{0,5})")
_DIGIT_RUN = re.compile(r"[0-9]+")
_HEAD_TOKEN = re.compile(r"(?P<token>[^ \t]+)[ \t]+[^ \t]")
_SHAPE_TEXT = re.compile(r"[A-Za-z0-9]")
_SLOT = "\x00"
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?"
    r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
#: A date with a month name, or the word "effective": a dated edge line.
_DATED = re.compile(
    rf"\b{_MONTH}\.?[ \t]+[0-9]{{1,2}}(?:st|nd|rd|th)?,?[ \t]+[0-9]{{4}}\b"
    rf"|\b[0-9]{{1,2}}[ \t]+{_MONTH}\.?,?[ \t]+[0-9]{{4}}\b"
    r"|\beffective\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RunningHeaderItem:
    """One proven edge item of a page unit."""

    edge: str
    kind: str
    #: Position of the item in the text that was read.
    span: tuple[int, int]
    text: str


@dataclass(frozen=True)
class _EdgeItem:
    edge: str
    kind: str
    span: tuple[int, int]
    text: str


@contextlib.contextmanager
def document_pages_scope(provider: DocumentPagesProvider | None) -> Iterator[None]:
    """Bind the source of a page unit's sibling pages for the whole scope."""

    token = _DOCUMENT_PAGES_PROVIDER.set(provider)
    try:
        yield
    finally:
        _DOCUMENT_PAGES_PROVIDER.reset(token)


def page_document(corpus_citation_path: str) -> tuple[str, int] | None:
    """The document path and the page ordinal of a page unit, or None."""

    match = _PAGE_PATH.fullmatch(corpus_citation_path.strip().strip("/"))
    if match is None:
        return None
    return match.group("document"), int(match.group("page"))


_PAGES_MEMO: OrderedDict[tuple[object, ...], Mapping[int, str]] = OrderedDict()
_PAGES_MEMO_SIZE = 32


def corpus_document_pages(release: object) -> DocumentPagesProvider:
    """A provider that reads a unit's document pages from a bound corpus release.

    The pages are the active ``page-<m>`` rows whose citation path has the
    unit's document as parent. A release that is not a ``LocalCorpusRelease``
    provides nothing.
    """

    from axiom_encode.corpus_resolver import (
        LocalCorpusRelease,
        iter_active_local_corpus_rows,
    )

    def pages(corpus_citation_path: str) -> Mapping[int, str] | None:
        if not isinstance(release, LocalCorpusRelease):
            return None
        located = page_document(corpus_citation_path)
        if located is None:
            return None
        document = located[0]
        parts = document.split("/")
        if len(parts) < 3:
            return None
        key = (
            release.name,
            release.content_sha256,
            str(release.root),
            document,
        )
        cached = _PAGES_MEMO.get(key)
        if cached is not None:
            _PAGES_MEMO.move_to_end(key)
            return cached
        found: dict[int, str] = {}
        for record in iter_active_local_corpus_rows(
            release, jurisdiction=parts[0], document_class=parts[1]
        ):
            row = page_document(record.row.citation_path)
            if row is not None and row[0] == document:
                found[row[1]] = record.body
        _PAGES_MEMO[key] = found
        while len(_PAGES_MEMO) > _PAGES_MEMO_SIZE:
            _PAGES_MEMO.popitem(last=False)
        return found

    return pages


def _edge_lines(text: str) -> list[tuple[int, int, str]]:
    """Lines with text as (start, end, stripped text), split at ``\\n`` only."""

    lines: list[tuple[int, int, str]] = []
    position = 0
    for raw in text.split("\n"):
        stripped = raw.strip(" \t")
        if stripped:
            start = position + (len(raw) - len(raw.lstrip(" \t")))
            lines.append((start, start + len(stripped), stripped))
        position += len(raw) + 1
    return lines


def _edge_items(text: str) -> list[_EdgeItem]:
    lines = _edge_lines(text)
    items: list[_EdgeItem] = []
    for edge, window in (
        (EDGE_TOP, lines[:EDGE_LINES]),
        (EDGE_BOTTOM, lines[EDGE_LINES:][-EDGE_LINES:]),
    ):
        for start, end, line in window:
            items.append(_EdgeItem(edge, KIND_LINE, (start, end), line))
            head = _HEAD_TOKEN.match(line)
            if head is not None and _DIGIT_RUN.search(head.group("token")):
                token = head.group("token")
                items.append(
                    _EdgeItem(edge, KIND_HEAD, (start, start + len(token)), token)
                )
    return items


def _shapes(text: str) -> list[tuple[str, int]]:
    """Each one-slot shape of an item, with the slot's value."""

    if "$" in text or "%" in text or len(text) > MAX_ITEM_CHARS:
        return []
    if _DATED.search(text) is not None:
        return []
    shapes = []
    for run in _DIGIT_RUN.finditer(text):
        fixed = text[: run.start()] + text[run.end() :]
        if _SHAPE_TEXT.search(fixed) is None:
            continue
        shapes.append(
            (text[: run.start()] + _SLOT + text[run.end() :], int(run.group()))
        )
    return shapes


def token_occurrences(text: str, item: str) -> int:
    """How often ``item`` stands in ``text`` as a token of its own."""

    return len(
        re.findall(
            r"(?<![A-Za-z0-9\-./\u00a7])"
            + re.escape(item)
            + r"(?![A-Za-z0-9])(?![\-./][A-Za-z0-9])",
            text,
        )
    )


def _page_shapes(
    text: str,
) -> dict[tuple[str, str], list[tuple[int, str]]]:
    """(edge, shape) -> [(slot value, item kind)] for one page."""

    found: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for item in _edge_items(text):
        for shape, value in _shapes(item.text):
            found.setdefault((item.edge, shape), []).append((value, item.kind))
    return found


def _proven_items(
    text: str, page: int, pages: Mapping[int, str]
) -> tuple[RunningHeaderItem, ...]:
    if "\r" in text:
        return ()
    others = {
        ordinal: _page_shapes(body)
        for ordinal, body in pages.items()
        if ordinal != page and isinstance(body, str)
    }
    if len(others) < MIN_SUPPORTING_PAGES:
        return ()
    own = _page_shapes(text)
    proven: dict[tuple[str, tuple[int, int]], RunningHeaderItem] = {}
    for item in _edge_items(text):
        for shape, value in _shapes(item.text):
            if len(own[(item.edge, shape)]) != 1:
                continue
            offset = value - page
            support = []
            for ordinal, shapes in others.items():
                found = shapes.get((item.edge, shape), [])
                if len(found) == 1 and found[0][0] - ordinal == offset:
                    support.append(found[0][1])
            if len(support) < MIN_SUPPORTING_PAGES:
                continue
            if item.kind == KIND_HEAD and KIND_LINE not in support:
                continue
            if token_occurrences(text, item.text) != 1:
                continue
            proven[(item.edge, item.span)] = RunningHeaderItem(
                item.edge, item.kind, item.span, item.text
            )
            break
    lines = [item for item in proven.values() if item.kind == KIND_LINE]
    kept = [
        item
        for item in proven.values()
        if item.kind == KIND_LINE
        or not any(
            line.span[0] <= item.span[0] and item.span[1] <= line.span[1]
            for line in lines
        )
    ]
    per_edge: dict[str, int] = {}
    for item in kept:
        per_edge[item.edge] = per_edge.get(item.edge, 0) + 1
    return tuple(
        sorted(
            (item for item in kept if per_edge[item.edge] == 1),
            key=lambda item: item.span,
        )
    )


def running_header_items(
    text: str, *, corpus_citation_path: str
) -> tuple[RunningHeaderItem, ...]:
    """The proven running header and footer items of a page unit's text.

    ``text`` is the unit text as the caller reads it; spans are positions in
    it. Nothing is proven without a bound document-pages provider.
    """

    provider = _DOCUMENT_PAGES_PROVIDER.get()
    located = page_document(corpus_citation_path)
    if provider is None or located is None:
        return ()
    try:
        pages = provider(corpus_citation_path)
    except Exception:  # noqa: BLE001 - no pages means no proof, never a pass
        return ()
    if not pages:
        return ()
    return _proven_items(text, located[1], pages)
