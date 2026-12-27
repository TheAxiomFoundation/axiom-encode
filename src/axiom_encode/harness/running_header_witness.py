"""A running page header or footer, proven against the other pages of its document.

A source unit that is one PDF page (``<document>/page-<n>``) holds the lines
that the document prints at the top or the foot of every page: a title with a
page counter (``ITEM 900 12 of 37 SAMPLE TOPIC ...``), a page label
(``500-24``), a running footer (``Page 3 of 9``). Their numbers place the page
in the document; they state no rule. The gates that read numbers from source
text (numeric recall and the arithmetic reading of complete-source units)
must not demand them.

The witness is positive and structural. It reads the other page units of the
same document (the ``page-<m>`` rows under the same parent path in the bound
corpus release) and proves an *edge item* of the unit when all of these hold:

1. The item is a whole line among the first `EDGE_LINES` or the last
   `EDGE_LINES` lines with text of the page (the top or the bottom edge; the
   two edges do not overlap). It has no ``$`` and no ``%``, no date with a
   month name (``March 1, 2020``, ``March 2020``) and no word "effective",
   and at most `MAX_ITEM_CHARS` characters.
2. Its *shape* is the item with one run of ASCII digits replaced by a slot.
   The slot reads as a page counter: a page word before it (``Page 4``), a
   page total after it (``4 of 9``), or a designator prefix that is a number
   of the last segment of the document's path before it (``500-4`` on the
   pages of
   ``.../chapter-500``). A number that only advances with the page (a table
   for household size N on page N) is no page counter.
3. At least `MIN_SUPPORTING_PAGES` other pages of the document hold exactly
   one item of the same shape at the same edge, and on each of them the slot
   value minus the page ordinal is the same as on the unit. The slot is a
   page counter: it advances with the page, one for one.
4. The unit holds that shape once at that edge, and the item's text occurs
   once in the unit (as a token: ``500-24`` inside ``9-500-24`` is not an
   occurrence).
5. One proven item per edge. Two proven items at one edge prove neither.

The proof releases only the page counter, the page total after it, the
designator prefix before it, and a number of the document's path after its
path word (``900`` in ``ITEM 900 4 of 9`` on the pages of ``.../item-900``);
never a run of a numeric date and never a year. Every other number of a
proven item (a revision date, an amount) keeps its demand. The arithmetic
reading masks the whole item, unless the item reads as arithmetic once those
runs and its numeric dates are blanked, or states an operation in words.

A *head token* (the first run of characters without a space of an edge line,
with a digit) is an item too, for a page label that the text extraction joined
to the first line of the page body (``500-24 (e) The office keeps ...``).
It must meet 1-5, and at least one supporting page must hold the same shape as
a whole line at that edge (the label printed alone). Only the token is
proven; the rest of the line keeps its reading.

A dated whole-line item (``Effective Date: March 1, 2020 Page 3``, ``Revised
February 13, 2026``, ``Rev. Mar 2020``) proves nothing even with a page
counter: its date can be the start date of the rules on the page, so each of
its numbers keeps its demand. One form is an exception (`KIND_DATE_LABELS`):
the bare page counter of a CMS state plan footer, ``Effective Date: March 1,
2020 5 Approval Date: ...``. The whole line must be that footer as the stored
plan pages print it (`_PLAN_FOOTER`): nothing before the first label, a whole
effective date, each label once, and every date a day that exists. Without
an effective date only the Oklahoma CHIP first-line form can qualify, under
the additional page checks in `_ok_footer`. For both forms, 1 holds except that
the item contains the word "effective" and may contain a month name; the two
labels take the place of the page word of
2; 3 and 4 hold as they are; and 5 holds except that the item yields to an
ordinary proven item at its edge, which keeps its proof. Only the counter is
released, never a year.
The dates and every other number keep their demand, and the arithmetic reading
of the line does not change. A head token on such a line is judged alone, and
the rest of the line keeps its reading. A numeric date (``5-1-2026``) does not
block the proof, but none of its runs is released.

Identical lines with no counter prove nothing: repeated form blocks and
duplicated pages print real values the same way on many pages. A counter that
does not advance with the page (a section number) proves nothing either.

The ``N of N`` counter of a document's last page (``ITEM 900 37 of 37``) needs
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
import datetime
import functools
import re
import threading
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
#: A dated line whose page counter stands between its two date labels.
KIND_DATE_LABELS = "date-labels"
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
_SLOT = "\x00"
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?"
    r"|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
#: A date with a month name, or the word "effective": a dated edge line.
_DATED = re.compile(
    rf"\b{_MONTH}\.?[ \t]+[0-9]{{1,2}}(?:st|nd|rd|th)?,?"
    r"[ \t]+[0-9]{2}(?:[0-9]{2})?\b"
    rf"|\b{_MONTH}\.?,?[ \t]+[0-9]{{4}}\b"
    rf"|\b[0-9]{{1,2}}[ \t]+{_MONTH}\.?,?[ \t]+[0-9]{{4}}\b"
    r"|\beffective\b",
    re.IGNORECASE,
)
#: A whole calendar date in a plan footer: a month name (as in `_DATED`), a
#: day with or without its ordinal suffix and a year, or month, day and year in
#: digits. The year has four digits: after a shorter one a number can be the
#: rest of a split year (``3/1/20 20``). `_is_calendar_date` checks the day.
_FOOTER_DATE = (
    rf"(?:{_MONTH}\.?[ \t]+[0-9]{{1,2}}(?:st|nd|rd|th)?,?[ \t]+[0-9]{{4}}"
    r"|[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}|[0-9]{1,2}-[0-9]{1,2}-[0-9]{4})"
)
#: What the stored state plan pages print after the approval date.
_FOOTER_TITLES = (
    "Model Application Template for the State Children's Health Insurance Program",
    "State Plan for the Idaho State Children's Health Insurance Program",
)
#: The whole footer line of a CMS state plan page with a bare page counter, as
#: the stored CHIP plan pages print it: ``Effective Date:``, a whole date, the
#: counter, ``Approval Date:``, then a date, a blank to fill in or nothing, and
#: at most one of the titles above. Each label stands once, and
#: nothing stands before the first one.
_PLAN_FOOTER = re.compile(
    rf"Effective Date:[ \t]+(?P<effective>{_FOOTER_DATE})"
    r"[ \t]+(?P<counter>[0-9]{1,3})[ \t]+"
    rf"Approval Date:(?:[ \t]+(?P<approval>{_FOOTER_DATE})|[ \t]*_{{2,}})?"
    r"(?:[ \t]+(?:"
    + "|".join(re.escape(t).replace("'", "['\u2019]") for t in _FOOTER_TITLES)
    + r"))?"
)
#: Cues that name the slot a page counter: a page word before it, a page
#: total after it, or a designator prefix from the document's path before it.
_PAGE_WORD_BEFORE = re.compile(r"(?:\bpages?|\bpg\.?|\bp\.)[ \t]*$", re.IGNORECASE)
_PAGE_TOTAL_AFTER = re.compile(
    r"[ \t]+of[ \t]+(?P<total>[0-9]+)(?![0-9])", re.IGNORECASE
)
_DESIGNATOR_BEFORE = re.compile(r"(?:^|[ \t])(?P<prefix>[0-9]+)-$")
#: A numeric date (``5-1-2026``, ``10/24``): no run of it is a page counter
#: or a document number.
_NUMERIC_DATE = re.compile(
    r"(?<![0-9])[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{2,4}(?![0-9])"
    r"|(?<![0-9])[0-9]{1,2}/[0-9]{2,4}(?![0-9])"
)
_MONTH_STARTS = tuple("jan feb mar apr may jun jul aug sep oct nov dec".split())
_PATH_WORD_NUMBER = re.compile(r"(?P<word>[A-Za-z]+)[-_]?(?P<number>[0-9]+)")


@dataclass(frozen=True)
class RunningHeaderItem:
    """One proven edge item of a page unit."""

    edge: str
    kind: str
    #: Position of the item in the text that was read.
    span: tuple[int, int]
    text: str
    #: Positions of the numbers the proof releases: the page counter, the page
    #: total after it (``of 37``), the designator prefix before it (``500-``)
    #: and a number of the document's path after its path word (``ITEM 900``
    #: on the pages of ``.../item-900``). Every other number of the item keeps
    #: its demand.
    released: tuple[tuple[int, int], ...] = ()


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


def bound_document_pages(corpus_citation_path: str) -> Mapping[int, str] | None:
    """The pages of the unit's document from the bound provider, or None.

    None also when no provider is bound or the provider fails: no pages means
    no proof, never a pass.
    """

    provider = _DOCUMENT_PAGES_PROVIDER.get()
    if provider is None:
        return None
    try:
        return provider(corpus_citation_path)
    except Exception:  # noqa: BLE001
        return None


def page_document(corpus_citation_path: str) -> tuple[str, int] | None:
    """The document path and the page ordinal of a page unit, or None."""

    match = _PAGE_PATH.fullmatch(corpus_citation_path.strip().strip("/"))
    if match is None:
        return None
    return match.group("document"), int(match.group("page"))


_BUCKET_MEMO: OrderedDict[tuple[object, ...], Mapping[str, Mapping[int, str]]] = (
    OrderedDict()
)
_BUCKET_MEMO_SIZE = 8
_BUCKET_MEMO_LOCK = threading.Lock()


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
        # One scan of the bucket serves every document in it.
        key = (
            release.name,
            release.content_sha256,
            str(release.root),
            parts[0],
            parts[1],
        )
        with _BUCKET_MEMO_LOCK:
            documents = _BUCKET_MEMO.get(key)
            if documents is not None:
                _BUCKET_MEMO.move_to_end(key)
        if documents is None:
            found: dict[str, dict[int, str]] = {}
            try:
                for record in iter_active_local_corpus_rows(
                    release, jurisdiction=parts[0], document_class=parts[1]
                ):
                    row = page_document(record.row.citation_path)
                    if row is not None:
                        found.setdefault(row[0], {})[row[1]] = record.body
            except Exception:  # noqa: BLE001 - an unreadable bucket proves nothing
                # Kept, so every gate of the process reads the same (empty)
                # pages instead of one call failing and another passing.
                found = {}
            documents = found
            with _BUCKET_MEMO_LOCK:
                _BUCKET_MEMO[key] = documents
                while len(_BUCKET_MEMO) > _BUCKET_MEMO_SIZE:
                    _BUCKET_MEMO.popitem(last=False)
        return documents.get(document)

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


def _shapes(text: str) -> list[tuple[str, int, int, int]]:
    """Each one-slot shape of an item, with the slot's value and position."""

    if "$" in text or "%" in text or len(text) > MAX_ITEM_CHARS:
        return []
    runs = list(_DIGIT_RUN.finditer(text))
    if _DATED.search(text) is not None:
        counter = _date_label_counter(text)
        runs = [run for run in runs if run.span() == counter]
    shapes = []
    for run in runs:
        shapes.append(
            (
                text[: run.start()] + _SLOT + text[run.end() :],
                int(run.group()),
                run.start(),
                run.end(),
            )
        )
    return shapes


def _date_label_counter(text: str) -> tuple[int, int] | None:
    """The page counter of a line that is a whole state plan footer, or None."""

    footer = _PLAN_FOOTER.fullmatch(text)
    if footer is None or not all(
        date is None or _is_calendar_date(date)
        for date in footer.group("effective", "approval")
    ):
        return None
    return footer.span("counter")


def _is_calendar_date(text: str) -> bool:
    """Whether a text of the form `_FOOTER_DATE` names a day that exists.

    An ordinal suffix must be the one of its day (``1st``, ``12th``, ``22nd``).
    """

    numbers = [int(number) for number in _DIGIT_RUN.findall(text)]
    if len(numbers) == 3:
        month, day, year = numbers
    else:
        day, year = numbers
        month = _MONTH_STARTS.index(text[:3].lower()) + 1
        suffix = re.search(r"[0-9](st|nd|rd|th)", text)
        expected = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        if 11 <= day <= 13:
            expected = "th"
        if suffix is not None and suffix.group(1) != expected:
            return False
    try:
        datetime.date(year, month, day)
    except ValueError:
        return False
    return True


def numeric_date_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Spans of the numeric dates (``5-1-2026``, ``10/24``) in ``text``."""

    return tuple(match.span() for match in _NUMERIC_DATE.finditer(text))


def _path_designators(document: str) -> frozenset[tuple[str, int]]:
    """(word, number) designators of a document path.

    ``item-900`` gives (item, 900); ``bem/554`` gives (bem, 554). A year
    (``standards/2026``, ``fy-2026``, ``fy-26``) is no designator: it can
    state the period the page's rules apply to.
    """

    found: set[tuple[str, int]] = set()
    segments = document.split("/")
    for index, segment in enumerate(segments):
        joined = _PATH_WORD_NUMBER.fullmatch(segment)
        if joined is not None:
            found.add((joined.group("word").lower(), int(joined.group("number"))))
        elif segment.isdigit() and index and segments[index - 1].isalpha():
            found.add((segments[index - 1].lower(), int(segment)))
    return frozenset(
        (word, number)
        for word, number in found
        if not _is_year(number) and word not in _YEAR_WORDS
    )


_YEAR_WORDS = frozenset({"fy", "sfy", "ffy", "cy", "py", "year"})


def _is_year(number: int) -> bool:
    return 1900 <= number <= 2099


def _released_runs(
    text: str,
    start: int,
    end: int,
    path_numbers: frozenset[int],
    designators: frozenset[tuple[str, int]],
) -> tuple[tuple[int, int], ...] | None:
    """The runs a page counter at ``text[start:end]`` releases, or None.

    The slot must read as a page counter: a page word before it, a page
    total after it, or a designator prefix that is the number of the last
    segment of the document's path (``500-`` on the pages of
    ``.../chapter-500``). A number that only advances with the page (a
    table for household size N on page N) is no page counter, and no run of
    a numeric date is one.

    Released: the counter, the page total, the designator prefix, and a
    number of the document's path where its path word stands before it
    (``ITEM 900`` on the pages of ``.../item-900``).
    """

    dates = numeric_date_spans(text)

    def dated(span: tuple[int, int]) -> bool:
        return any(a <= span[0] and span[1] <= b for a, b in dates)

    if dated((start, end)):
        return None
    before, after = text[:start], text[end:]
    total = _PAGE_TOTAL_AFTER.match(after)
    prefix = _DESIGNATOR_BEFORE.search(before)
    if prefix is not None and int(prefix.group("prefix")) not in path_numbers:
        prefix = None
    if not (_PAGE_WORD_BEFORE.search(before) or total or prefix):
        return None
    runs = {(start, end)}
    if total:
        runs.add((end + total.start("total"), end + total.end("total")))
    if prefix:
        runs.add(prefix.span("prefix"))
    for run in _DIGIT_RUN.finditer(text):
        for word, number in designators:
            if int(run.group()) == number and re.search(
                rf"\b{re.escape(word)}[ \t-]*$", text[: run.start()], re.IGNORECASE
            ):
                runs.add(run.span())
    return tuple(sorted(run for run in runs if not dated(run)))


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


@functools.lru_cache(maxsize=16384)
def _page_shapes(
    text: str,
) -> Mapping[tuple[str, str], tuple[tuple[int, str], ...]]:
    """(edge, shape) -> ((slot value, item kind), ...) for one page."""

    found: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for item in _edge_items(text):
        for shape, value, _start, _end in _shapes(item.text):
            found.setdefault((item.edge, shape), []).append((value, item.kind))
    return {key: tuple(values) for key, values in found.items()}


_OK_FOOTER = re.compile(
    r"Effective Date: ([1-9][0-9]{0,2}) Approval Date: Oklahoma Title XXI Revised"
)


def _ok_footer(text: str) -> re.Match[str] | None:
    """Apply the same whole-page exclusions to the target and every witness."""

    first, _, rest = text.partition("\n")
    footer = _OK_FOOTER.fullmatch(first)
    if footer is None or "\r" in text or _OK_FOOTER.search(rest):
        return None
    # A nearby field label or explanation can make the number part of a date.
    following = rest.lstrip().partition("\n")[0]
    if re.search(r"\b(?:year|yy|yyyy|digits?|month|day)\b", following, re.I):
        return None
    if re.search(r"\beffective\s+date\s+above\b", rest, re.I):
        return None
    return footer


def _ok_counter(
    text: str, page: int, pages: Mapping[int, str]
) -> RunningHeaderItem | None:
    footer = _ok_footer(text)
    if footer is None:
        return None
    offset = int(footer[1]) - page
    support = sum(
        1
        for ordinal, body in pages.items()
        if ordinal != page
        and isinstance(body, str)
        and (other := _ok_footer(body)) is not None
        and int(other[1]) - ordinal == offset
    )
    if support < MIN_SUPPORTING_PAGES:
        return None
    return RunningHeaderItem(
        EDGE_TOP, KIND_DATE_LABELS, footer.span(), footer[0], (footer.span(1),)
    )


def _proven_items(
    text: str, page: int, pages: Mapping[int, str], document: str = ""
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
    # A designator prefix must be the number of the document's last path
    # segment (``500`` of ``.../chapter-500``, ``676`` of ``.../17/676``).
    path_numbers = frozenset(
        number
        for number in map(int, _DIGIT_RUN.findall(document.rsplit("/", 1)[-1]))
        if not _is_year(number)
    )
    designators = _path_designators(document)
    proven: dict[tuple[str, tuple[int, int]], RunningHeaderItem] = {}
    for item in _edge_items(text):
        for shape, value, run_start, run_end in _shapes(item.text):
            if len(own[(item.edge, shape)]) != 1:
                continue
            offset = value - page
            support = []
            for ordinal, shapes in others.items():
                found = shapes.get((item.edge, shape), ())
                if len(found) == 1 and found[0][0] - ordinal == offset:
                    support.append(found[0][1])
            if len(support) < MIN_SUPPORTING_PAGES:
                continue
            if item.kind == KIND_HEAD and KIND_LINE not in support:
                continue
            if token_occurrences(text, item.text) != 1:
                continue
            kind = item.kind
            if _DATED.search(item.text) is not None:
                # `_shapes` gave this line only the counter between its labels.
                kind = KIND_DATE_LABELS
                runs = ((run_start, run_end),)
            else:
                runs = _released_runs(
                    item.text, run_start, run_end, path_numbers, designators
                )
            if runs is None:
                continue
            proven[(item.edge, item.span)] = RunningHeaderItem(
                item.edge,
                kind,
                item.span,
                item.text,
                tuple((item.span[0] + a, item.span[0] + b) for a, b in runs),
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
    # A counter between date labels never takes the proof of another item away.
    undated_edges = {item.edge for item in kept if item.kind != KIND_DATE_LABELS}
    kept = [
        item
        for item in kept
        if item.kind != KIND_DATE_LABELS or item.edge not in undated_edges
    ]
    if document.startswith("us-ok/policy/cms/chip-state-plan/") and not any(
        item.edge == EDGE_TOP for item in kept
    ):
        counter = _ok_counter(text, page, pages)
        if counter is not None:
            kept.append(counter)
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

    located = page_document(corpus_citation_path)
    if located is None:
        return ()
    pages = bound_document_pages(corpus_citation_path)
    if not pages:
        return ()
    return _proven_items(text, located[1], pages, located[0])
