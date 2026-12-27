"""Text around a source unit that decides how the unit applies.

A unit's row holds its own text only. Text outside it can decide what the unit
does, and to whom, and a page break can cut a sentence in two. This module finds
such text for the encoder and the reviewer.

**Ancestors of a statute or regulation unit.** The words that say what a child
paragraph does ("The following are excluded:") often stand in the row above
it, before the first child paragraph or after the last one. The *own text* of
an ancestor row is its stored text that is inside no child row. It is found by
position, never by wording:

1. A row that carries the publisher's paragraph spans (``own_char_spans``)
   gives them directly. A section whose child rows all carry their span in
   the section text gives the rest of the section text.
2. Any other row gives its text less the printed extent of each child row:
   the child's text, with its heading and its printed marker when they stand
   directly before it. Each child must be found at one place. A child row
   without text stands for the rows under it.

Text that is not proven to be own text is never given. It is reported with a
reason instead: a child that is not found, extents that overlap, a piece that
prints a paragraph marker for which no row exists (at the start of a line, or
after a closed sentence or item), a piece directly after a child row that has
no text of its own, a piece that starts in the middle of a line after a child
whose row stops in the middle of its sentence (or the same before an unmarked
child), text between the rows that stand for a child without text, and a
federal section with too many paragraphs to read its layout.

The ancestor's own printed marker ("(c)") is left out of its text: the
citation path above the text names the paragraph, and the proof check refuses
an excerpt that starts with a marker outside the unit.

**Ancestors that only the printed number states.** Some state regulations are
stored as one flat list per document: the paths of 006.02(G) and 006.02(G)(iii)
are ``<chapter>/006.02.g`` and ``<chapter>/006.02.g.iii``, and no path segment
separates them. The rows state the printed number (``section_label``). A row is
an ancestor of another when both come from the same source document, the number
of the lower one is the number of the upper one plus one or more printed steps
(".3", "(iii)"), and the path of the lower one continues the path of the upper
one after a dot. A number with a colon or a hyphen (340:50-5-7.1) is the number
of a section of a code: a step added to it names an inserted section, not a
part, so it has no ancestor here.

An ancestor can print a list of its own: "(1) ...; (2) ..." in 004.07(D), whose
rows below are (i) and (ii). That list is given. The text is not given when it
shows a sign of a paragraph that has no row: the ancestor's number with one more
step where a sentence or a line opens or before a heading ("9034. 1 Evidence" in
9034), or a marker in the style (digits, capitals, small letters) of the steps
to the rows below, in parentheses or at the start of a line. It is not given
either when it prints the text of a row below it.

**The other blocks of a manual page.** A manual page is stored as one row per
heading (``<page>/block-N``). One block often limits the whole page ("for
elderly participants only"), and it can stand before or after the unit. Which
block does so is a question of meaning, so no block is selected: a block unit
gets every other block of its page in page order. When their text is longer
than ``PAGE_BLOCK_TEXT_LIMIT`` it gets none, and the context is *incomplete*:
the pre-encode gate then stops the encode before any model call.

**The next or the previous PDF page of a manual.** A unit that is one page
(``<document>/page-<n>``) can start or end in the middle of a sentence or a
list. It gets the neighbour page, whole and as stored, on a side whose break is
proven open (``page_breaks.py``), and nothing on the other side. The two pages
must be neighbours in print: the same document, source file and version, each
with the page number of its path in its metadata, and both given by the ordinary
resolver as one row. A side where one of these is missing, or where the break is
not proven, is reported with a reason. A closed break gives nothing and
reports nothing: an exception that the next page states in a new sentence is not
shown. The neighbour helps to read the unit: a number that only the neighbour
states is not proven by it (:func:`neighbour_page_paths`).

The result is context. It is not part of the unit: it never enters
``source.txt``, the unit body, the source attestation or the reviewed source
excerpt. A proof atom may quote it only under the citation path that prints
it; under the unit's path the excerpt check refuses it.

A unit whose ancestors have no own text, and a unit with no other block on its
page, get nothing at all; so does a page whose breaks are both closed. A heading
is a label of text that is given; a heading alone is not given.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial

from axiom_encode.cfr_block_outline import (
    CfrBlockSliceRefusal,
    cfr_section_note_start,
)
from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    CorpusResolutionError,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
    parent_citation_paths,
    resolve_local_corpus_source,
)

from .page_breaks import CLOSED, OPEN, state_after

SURROUNDING_CONTEXT_FILE_NAME = "surrounding-context.txt"

#: Reasons for text that is not given (``UnprovenText.reason``).
CHILD_NOT_FOUND = "child-text-not-found"
CHILD_REPEATED = "child-text-found-more-than-once"
CHILDREN_OVERLAP = "child-texts-overlap"
CHILD_WITHOUT_TEXT = "text-after-child-without-text"
CHILD_CUT_SHORT = "child-row-cuts-a-line"
TEXT_INSIDE_CHILD = "text-inside-child-without-text"
MARKER_WITHOUT_ROW = "paragraph-marker-without-row"
SPANS_DO_NOT_FIT = "publisher-spans-do-not-fit"
SECTION_NOT_READ = "section-layout-not-read"
UNIT_HAS_NO_ROW = "unit-is-a-slice-of-this-row"
PAGE_BREAK_NOT_PROVEN = "page-break-not-proven-open"
PAGES_TOO_LONG = "neighbour-pages-too-long"
PAGE_NOT_STORED = "page-not-stored"
PAGE_OF_ANOTHER_EDITION = "page-of-another-source-file-or-version"
PAGE_NUMBER_DIFFERS = "page-number-of-path-and-metadata-differ"
PAGE_REFUSED = "page-refused-by-the-resolver"
PAGE_TEXT_IN_LOWER_ROWS = "page-text-stands-in-lower-rows"
CHILD_TEXT_PRINTED = "text-of-a-lower-row-inside-this-row"

#: The most text of other page blocks that a unit gets, in characters. It
#: counts the stored bodies; headings and labels come on top.
PAGE_BLOCK_TEXT_LIMIT = 40_000
_PAGE_PATH = re.compile(r"(?P<document>[^/]+/manual/.+)/page-(?P<number>[1-9][0-9]*)")
_PAGE_BLOCK_PATH = re.compile(r"(?P<page>[^/]+/manual/.+)/block-(?P<number>[0-9]+)")

# A printed paragraph marker: digits, one or two letters, or a roman numeral,
# in parentheses or before a full stop or a closing parenthesis. An inserted
# paragraph can add letters or a part after a dash: "(8a)", "(A-1)".
_TOKEN = (
    r"(?:[0-9]{1,3}(?:\.[0-9]{1,3})*[A-Za-z]{0,2}|[A-Za-z]{1,2}|[ivxlcdmIVXLCDM]{1,7})"
    r"(?:[-–][0-9A-Za-z]{1,4})?"
)
_MARKER = re.compile(
    rf"[\[“\"\s]*(?:\((?P<a>{_TOKEN})\)|(?P<b>{_TOKEN})(?:\.(?=\s|$)|\)))"
)
_INLINE_MARKER = re.compile(rf"\({_TOKEN}\)")
# Markers that stand apart from a word: "(1)(i)", not "member(s)" or "273.2(d)".
_DETACHED_MARKERS = re.compile(rf"(?<![0-9A-Za-z)])\({_TOKEN}\)(?:\s*\({_TOKEN}\))*")
# The printed number of a paragraph in a flat list: "3.606.1", "006.02(G)(iii)".
_NUMBER_STEP = r"(?:\.[0-9]+|\([0-9A-Za-z]+\))"
_NUMBER = re.compile(rf"[0-9]+{_NUMBER_STEP}*")
_NUMBER_STEP_PATTERN = re.compile(r"\.[0-9]+|\(([0-9A-Za-z]+)\)")
_NUMBER_STEPS = re.compile(rf"{_NUMBER_STEP}+")
# A marker inside a line opens an item when the sentence or item before it is
# closed. After an abbreviation ("under par. (a)") or a numbered part ("under
# par. (am) 6. and (ar)") it is a cross-reference.
_ABBREVIATIONS = "par pars subpar subpars sub subs subd subds s ss sec secs art ch cl"
_INLINE_ITEM = re.compile(
    "".join(rf"(?<!(?<![’'])\b{word})" for word in _ABBREVIATIONS.split())
    + r"(?<!\)\s[0-9])(?<!\)\s[0-9]{2})"
    + rf"[.;:!?—–][\"”’')\]]*\s*(?:(?:and|or)\s+)?\({_TOKEN}\)",
    re.IGNORECASE,
)
_LINE_START = re.compile(r"(?:\A|\n)")
# A child row that ends like this ends its sentence or its list item.
_CLOSED_TEXT = re.compile(r"[.;:,!?—–](?:\s*(?:and|or))?[\"”’')\]]*\Z")


@dataclass(frozen=True)
class AncestorText:
    """The proven own text of one ancestor: its pieces in printed order.

    ``pieces[i]`` and ``pieces[i + 1]`` stand on two sides of child units.
    """

    citation_path: str
    pieces: tuple[str, ...]
    #: Another part of this row's text is not proven and is not given.
    partial: bool = False
    #: The row's heading when its own text does not print it.
    heading: str = ""


@dataclass(frozen=True)
class UnprovenText:
    citation_path: str
    reason: str


@dataclass(frozen=True)
class PageBlock:
    """Another block of the unit's page, or a neighbour page; whole, as stored."""

    citation_path: str
    heading: str
    body: str
    after_unit: bool
    #: The digest of the row's stored body.
    body_sha256: str | None = None


@dataclass(frozen=True)
class IncompleteContext:
    """The other blocks of a page are too long to give."""

    page: str
    characters: int

    @property
    def message(self) -> str:
        return (
            f"the other blocks of this unit's page have {self.characters} "
            f"characters (limit {PAGE_BLOCK_TEXT_LIMIT}), so a limit that one "
            "of them states cannot be shown to the encoder"
        )


@dataclass(frozen=True)
class SurroundingContext:
    """The text around one unit: ancestors outermost first, or page blocks, or
    the neighbour pages that the unit's sentence or list runs on to."""

    ancestors: tuple[AncestorText, ...] = ()
    unproven: tuple[UnprovenText, ...] = ()
    page_blocks: tuple[PageBlock, ...] = ()
    incomplete: IncompleteContext | None = None
    neighbour_pages: tuple[PageBlock, ...] = ()

    def __bool__(self) -> bool:
        return self != SurroundingContext()

    @property
    def text(self) -> str:
        """The labelled text; empty when no text is given."""

        parts = []
        for ancestor in self.ancestors:
            body = "\n[child units stand here]\n".join(ancestor.pieces)
            note = (
                "\n[another part of this unit's own text is not shown]"
                if ancestor.partial
                else ""
            )
            parts.append(
                _labelled(ancestor.citation_path, ancestor.heading, body + note)
            )
        around = self.page_blocks + self.neighbour_pages
        before = [block for block in around if not block.after_unit]
        after = [block for block in around if block.after_unit]
        if around:
            parts += [
                *(_labelled(b.citation_path, b.heading, b.body) for b in before),
                "[the unit to encode stands here]",
                *(_labelled(b.citation_path, b.heading, b.body) for b in after),
            ]
        return "\n\n".join(parts) + "\n" if parts else ""

    def manifest_payload(self) -> dict[str, object]:
        """The record for ``context-manifest.json``.

        It repeats the ancestor text, which no row holds on its own. A page or
        a block is a row of the pinned release, so its digest identifies it.
        """

        payload: dict[str, object] = {}
        text = self.text
        if text:
            payload["file"] = SURROUNDING_CONTEXT_FILE_NAME
            payload["sha256"] = _sha256(text)
        if self.ancestors:
            payload["ancestors"] = [
                {
                    "corpus_citation_path": item.citation_path,
                    "own_text": list(item.pieces),
                }
                for item in self.ancestors
            ]
        if self.unproven:
            payload["not_proven"] = [
                {"corpus_citation_path": item.citation_path, "reason": item.reason}
                for item in self.unproven
            ]
        for key in ("page_blocks", "neighbour_pages"):
            if items := getattr(self, key):
                payload[key] = [
                    {
                        "corpus_citation_path": item.citation_path,
                        "body_sha256": item.body_sha256,
                    }
                    for item in items
                ]
        if self.incomplete:
            payload["context_incomplete"] = {
                "page": self.incomplete.page,
                "characters": self.incomplete.characters,
                "limit": PAGE_BLOCK_TEXT_LIMIT,
            }
        return payload


def _labelled(citation_path: str, heading: str, text: str) -> str:
    label = f"\n[heading: {heading}]" if heading else ""
    return f"--- {citation_path} ---{label}\n{text}"


def _one_line(text: str | None) -> str:
    return " ".join((text or "").split())


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class _Extent:
    start: int
    end: int
    #: The child has no text of its own, so text after it is not attributed.
    without_text: bool = False
    #: Text stands between the rows that stand for a child without text.
    gap: bool = False
    #: The child's printed marker proves where it starts.
    marked: bool = True


@dataclass(frozen=True)
class _Span:
    """A span outside every child; ``reason`` says why it is not proven."""

    start: int
    end: int
    reason: str = ""


class _NotProven(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Squashed:
    """A text without whitespace, with the offset of each kept character."""

    def __init__(self, text: str) -> None:
        kept = [(char, at) for at, char in enumerate(text) if not char.isspace()]
        self.text = "".join(char for char, _ in kept)
        self.offsets = [at for _, at in kept]
        self._source = text

    def marker_length(
        self, markers: Sequence[str], start: int, opening: int
    ) -> int | None:
        """How much of a printed marker stands before ``opening``.

        ``0`` when the text at ``start`` opens with its marker itself, and
        ``None`` when no marker is printed. The text's own opening decides
        first: the text before it can end with a reference to this very marker
        ("under paragraph (i)."). The exact form decides before the other case
        ("(L)" for a path segment ``l``), because "(i)" can hold a first child
        "(I)".
        """

        for same in (str, str.casefold):
            if any(
                same(self.text[start : start + len(marker)]) == same(marker)
                for marker in markers
            ):
                return 0
            for marker in markers:
                at = opening - len(marker)
                if at < 0 or same(self.text[at:opening]) != same(marker):
                    continue
                source_at = self.offsets[at]
                if not self._source[max(0, source_at - 1) : source_at].isalnum():
                    return len(marker)
        return None


def _squash(text: str) -> str:
    return "".join(text.split())


def _nearest_children(path: str, rows: Mapping[str, ActiveCorpusBodyRow]) -> list[str]:
    """Rows under ``path`` with no other row between, in path order."""

    children = []
    for candidate in rows:
        if not candidate.startswith(path + "/"):
            continue
        parent = candidate.rpartition("/")[0]
        while parent != path and parent not in rows:
            parent = parent.rpartition("/")[0]
        if parent == path:
            children.append(candidate)
    return children


def _printed_number(row: ActiveCorpusBodyRow) -> str:
    """The number that the publisher prints for a row of a flat list, or ''."""

    if row.row.document_class != "regulation":
        return ""
    label = row.metadata.get("section_label")
    if not isinstance(label, str) or _NUMBER.fullmatch(label) is None:
        return ""
    return label


def _contains_by_number(upper: ActiveCorpusBodyRow, lower: ActiveCorpusBodyRow) -> bool:
    """The printed numbers of two rows of one document state containment."""

    above, below = _printed_number(upper), _printed_number(lower)
    return (
        above != ""
        and below.startswith(above)
        and _NUMBER_STEPS.fullmatch(below[len(above) :]) is not None
        and upper.row.source_path == lower.row.source_path
        and lower.row.citation_path.startswith(upper.row.citation_path + ".")
    )


def _ancestors_by_number(
    path: str, rows: Mapping[str, ActiveCorpusBodyRow]
) -> list[str]:
    """The rows of a flat list that contain ``path``, nearest first."""

    folder, _, segment = path.rpartition("/")
    found = []
    while path in rows and "." in segment:
        segment = segment.rpartition(".")[0]
        above = rows.get(f"{folder}/{segment}")
        if above is not None and _contains_by_number(above, rows[path]):
            found.append(above.row.citation_path)
    return found


def _ancestor_paths(
    citation_path: str, rows: Mapping[str, ActiveCorpusBodyRow]
) -> list[str]:
    """Every path above a unit, nearest first: by path segment and by number."""

    found = _ancestors_by_number(citation_path, rows)
    for path in parent_citation_paths(citation_path):
        found += [path, *_ancestors_by_number(path, rows)]
    return found


def _rows_below_by_number(
    row: ActiveCorpusBodyRow, rows: Mapping[str, ActiveCorpusBodyRow]
) -> list[ActiveCorpusBodyRow]:
    return [lower for lower in rows.values() if _contains_by_number(row, lower)]


def _marker_style(token: str) -> str:
    if token[0].isdigit():
        return "digits"
    return "capitals" if token.isupper() else "small letters"


def _can_print_a_row_below(
    piece: str, row: ActiveCorpusBodyRow, below: Sequence[ActiveCorpusBodyRow]
) -> bool:
    """``piece`` shows a sign of a numbered paragraph that has no row of its own.

    The signs: the row's number with one more step where a sentence or a line
    opens, or before a heading ("9034. 1 Evidence", "006.02(G)(i) FIRST"); and a
    marker in the style of the steps to the rows below ("(i)").
    """

    number = _printed_number(row)
    full = r"\s*".join(re.escape(character) for character in number)
    step = r"\s*(?:\.\s*[0-9]+|\(\s*[0-9A-Za-z]+\s*\))"
    more = r"(?:\.[0-9]+|\s*\(\s*[0-9A-Za-z]+\s*\))"
    if re.search(
        rf"(?:\A|\n|[.;:!?—–][\"”’')\]]*)\s*{full}{step}"
        rf"|(?<![0-9.]){full}{step}{more}*[\s\"“]+[A-Z]",
        piece,
    ):
        return True
    steps = [
        _NUMBER_STEP_PATTERN.match(_printed_number(lower), len(number))
        for lower in below
    ]
    styles = {_marker_style(at.group(1)) for at in steps if at and at.group(1)}
    printed = [
        token
        for run in _DETACHED_MARKERS.finditer(piece)
        for token in re.findall(r"[0-9A-Za-z]+", run.group(0))
    ]
    printed += [
        found.group("a") or found.group("b")
        for at in _LINE_START.finditer(piece)
        if (found := _MARKER.match(piece, at.end()))
    ]
    return any(_marker_style(token) in styles for token in printed)


def _child_extent(
    path: str, rows: Mapping[str, ActiveCorpusBodyRow], parent: _Squashed
) -> _Extent:
    """The printed extent of one child row in the squashed parent text."""

    row = rows[path]
    heading = _squash(row.heading or "")
    markers = tuple(
        form.format(path.rpartition("/")[2]) for form in ("({})", "{}.", "({}).")
    )
    body = _squash(row.body)
    inner = (
        []
        if body
        else [
            _child_extent(child, rows, parent)
            for child in _nearest_children(path, rows)
        ]
    )
    places: list[tuple[int, int]] = []
    gap = False
    if inner:
        ordered = _require_apart(inner)
        gap = any(item.gap for item in ordered) or any(
            re.search(r"\w", parent.text[one.end : two.start])
            for one, two in zip(ordered, ordered[1:])
        )
        places.append(
            (min(item.start for item in inner), max(item.end for item in inner))
        )
    elif body or heading:
        # A row with a heading only ("(h) Repealed.") is printed as that
        # heading; its marker must prove the place (see below).
        printed_text = body or heading
        at = parent.text.find(printed_text)
        while at >= 0:
            places.append((at, at + len(printed_text)))
            at = parent.text.find(printed_text, at + 1)
    if not places:
        raise _NotProven(CHILD_NOT_FOUND)
    marked: list[_Extent] = []
    plain: list[_Extent] = []
    for start, end in places:
        opening = start
        if heading and parent.text.endswith(heading, 0, opening):
            opening -= len(heading)
        printed = parent.marker_length(markers, start, opening)
        opening -= printed or 0
        (marked if printed is not None else plain).append(
            _Extent(
                opening,
                end,
                without_text=not body,
                gap=gap,
                marked=printed is not None,
            )
        )
    # A marker proves the place; without one the text must occur once.
    found = marked if marked or not (body or inner) else plain
    if not found:
        raise _NotProven(CHILD_NOT_FOUND)
    if len(found) != 1:
        raise _NotProven(CHILD_REPEATED)
    return found[0]


def _require_apart(extents: Sequence[_Extent]) -> list[_Extent]:
    ordered = sorted(extents, key=lambda item: (item.start, item.end))
    if any(one.end > two.start for one, two in zip(ordered, ordered[1:])):
        raise _NotProven(CHILDREN_OVERLAP)
    return ordered


def _subtracted_pieces(
    row: ActiveCorpusBodyRow,
    children: Sequence[str],
    rows: Mapping[str, ActiveCorpusBodyRow],
) -> tuple[list[_Span], list[str]]:
    """The spans of ``row.body`` outside every child, and what is lost."""

    squashed = _Squashed(row.body)
    extents = _require_apart(
        [_child_extent(child, rows, squashed) for child in children]
    )
    pieces: list[_Span] = []
    cursor, reason = 0, ""
    for item in [*extents, _Extent(len(squashed.text), len(squashed.text))]:
        if item.start > cursor:
            start = squashed.offsets[cursor]
            end = squashed.offsets[item.start - 1] + 1
            if not reason and cursor:
                reason = _cut_short(row.body, squashed.offsets[cursor - 1] + 1, end)
            if not reason and not item.marked:
                _, _, line = row.body[start : squashed.offsets[item.start]].rpartition(
                    "\n"
                )
                if line.strip() and not _CLOSED_TEXT.search(line.rstrip()):
                    reason = CHILD_CUT_SHORT
            pieces.append(_Span(start, end, reason))
        cursor, reason = item.end, CHILD_WITHOUT_TEXT if item.without_text else ""
    return pieces, [TEXT_INSIDE_CHILD] if any(item.gap for item in extents) else []


def _cut_short(text: str, child_end: int, piece_end: int) -> str:
    """Why the text on the child's last line may still be the child's text.

    A line break after the child ends it. On the same line the child's row
    must end its sentence or item, and the rest must open no other item.
    """

    line, _, _ = text[child_end:piece_end].partition("\n")
    if re.search(r"\w", line) is None:
        return ""
    if _CLOSED_TEXT.search(text[:child_end]) and not _INLINE_MARKER.search(line):
        return ""
    return CHILD_CUT_SHORT


def _int_pair(value: object) -> tuple[int, int] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(type(item) is int for item in value)
        and 0 <= value[0] <= value[1]
    ):
        return value[0], value[1]
    return None


def _publisher_span(
    row: ActiveCorpusBodyRow, frontier: ActiveCorpusBodyRow | None
) -> tuple[int, int] | None:
    """The row's place in its section text, checked; ``None`` when absent."""

    metadata = row.metadata
    if frontier is None or not frontier.body:
        return None
    span = _int_pair([metadata.get("char_start"), metadata.get("char_end")])
    if (
        span is None
        or metadata.get("parent_body_sha256") != frontier.row.body_sha256
        or frontier.body[span[0] : span[1]] != row.body
    ):
        return None
    return span


def _publisher_own_spans(
    row: ActiveCorpusBodyRow, rows: Mapping[str, ActiveCorpusBodyRow]
) -> tuple[str, int, list[_Span]] | None:
    """The section text, where the row starts in it, and its stated own spans."""

    stated = row.metadata.get("own_char_spans")
    if stated is None:
        return None
    frontier = rows.get(str(row.metadata.get("assertion_frontier")))
    place = _publisher_span(row, frontier)
    spans = [_int_pair(item) for item in stated] if isinstance(stated, list) else [None]
    if place is None or frontier is None or any(span is None for span in spans):
        raise _NotProven(SPANS_DO_NOT_FIT)
    checked = [span for span in spans if span is not None]
    bounds = [place[0], *(edge for span in checked for edge in span), place[1]]
    if bounds != sorted(bounds):
        raise _NotProven(SPANS_DO_NOT_FIT)
    return frontier.body, place[0], [_Span(start, end) for start, end in checked]


def _section_spans(
    row: ActiveCorpusBodyRow,
    children: Sequence[str],
    rows: Mapping[str, ActiveCorpusBodyRow],
) -> list[_Span] | None:
    """Own spans of a section whose child rows all state their place in it."""

    places = []
    for child in children:
        if rows[child].metadata.get("assertion_frontier") != row.row.citation_path:
            return None
        place = _publisher_span(rows[child], row)
        if place is None:
            return None
        places.append(_Extent(*place))
    pieces = []
    cursor = 0
    for item in [*_require_apart(places), _Extent(len(row.body), len(row.body))]:
        pieces.append(_Span(cursor, item.start))
        cursor = item.end
    return pieces


def _without_own_marker(piece: str, segment: str) -> str:
    """``piece`` without the ancestor's printed marker that opens it.

    ``segment`` is the ancestor's last path segment. A path can hold a capital
    marker in lower case, but "(I)" under a path that ends in ``i`` can also
    be a first child: a roman numeral must have the same case.
    """

    found = _MARKER.match(piece)
    if found is None:
        return piece
    token = found.group("a") or found.group("b")
    roman = re.fullmatch(r"[ivxlcdm]+", segment, re.IGNORECASE) is not None
    if token == segment or (not roman and token.casefold() == segment.casefold()):
        return piece[found.end() :].strip()
    return piece


def _opens_paragraph(piece: str) -> bool:
    """``piece`` prints a paragraph marker that opens a line or an item."""

    return _INLINE_ITEM.search(piece) is not None or any(
        _MARKER.match(piece, at.end()) for at in _LINE_START.finditer(piece)
    )


def _own_text(
    path: str, rows: Mapping[str, ActiveCorpusBodyRow]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The proven own pieces of one ancestor row, and the reasons for the rest."""

    row = rows[path]
    children = _nearest_children(path, rows)
    text, row_start = row.body, 0
    reasons: list[str] = []
    try:
        stated = _publisher_own_spans(row, rows)
        if stated is not None:
            text, row_start, spans = stated
        else:
            section = _section_spans(row, children, rows)
            if section is not None:
                spans = section
            else:
                spans, reasons = _subtracted_pieces(row, children, rows)
        below = _rows_below_by_number(row, rows)
        printed = _squash(row.body) if below else ""
        if any(
            lower.body.strip() and _squash(lower.body) in printed for lower in below
        ):
            raise _NotProven(CHILD_TEXT_PRINTED)
        limit = len(text)
        if row.row.jurisdiction == "us" and row.row.document_class == "regulation":
            # Trailing section notes are publisher apparatus, not section text.
            # They are not reported: no part of the law is lost.
            limit = cfr_section_note_start(text) or limit
    except _NotProven as exc:
        return (), (exc.reason,)
    except CfrBlockSliceRefusal:
        return (), (SECTION_NOT_READ,)
    pieces: list[str] = []
    for span in spans:
        piece = text[span.start : min(span.end, limit)].strip()
        if not text[row_start : span.start].strip():
            # Only the text that opens the row can print the row's own marker.
            piece = _without_own_marker(piece, path.rpartition("/")[2])
        if re.search(r"\w", piece) is None:
            continue
        if span.reason:
            reasons.append(span.reason)
        elif (children and _opens_paragraph(piece)) or (
            below and _can_print_a_row_below(piece, row, below)
        ):
            reasons.append(MARKER_WITHOUT_ROW)
        else:
            pieces.append(piece)
    return tuple(pieces), tuple(dict.fromkeys(reasons))


def ancestor_texts(
    citation_path: str, rows: Mapping[str, ActiveCorpusBodyRow]
) -> SurroundingContext:
    """The own text above ``citation_path`` in ``rows`` (path to active row)."""

    ancestors: list[AncestorText] = []
    unproven: list[UnprovenText] = []
    held = citation_path in rows
    for path in _ancestor_paths(citation_path, rows):
        if path not in rows:
            continue
        if not held:
            # The unit is cut out of this row: the row's own text is not
            # separated from the unit by any child row.
            held = True
            unproven.append(UnprovenText(path, UNIT_HAS_NO_ROW))
            continue
        if not rows[path].body:
            continue
        pieces, reasons = _own_text(path, rows)
        if pieces:
            heading = _one_line(rows[path].heading)
            if _squash(heading) in _squash("".join(pieces)):
                heading = ""
            ancestors.append(
                AncestorText(path, pieces, partial=bool(reasons), heading=heading)
            )
        unproven.extend(UnprovenText(path, reason) for reason in reasons)
    return SurroundingContext(
        ancestors=tuple(reversed(ancestors)), unproven=tuple(reversed(unproven))
    )


def page_blocks(
    citation_path: str, rows: Mapping[str, ActiveCorpusBodyRow]
) -> SurroundingContext:
    """The other blocks of the manual page of a block unit."""

    unit = _PAGE_BLOCK_PATH.fullmatch(citation_path)
    if unit is None or citation_path not in rows:
        return SurroundingContext()
    page, number = unit.group("page"), int(unit.group("number"))
    others: list[tuple[int, ActiveCorpusBodyRow]] = []
    for path, row in rows.items():
        other = _PAGE_BLOCK_PATH.fullmatch(path)
        if other is None or other.group("page") != page or path == citation_path:
            continue
        if row.body.strip():
            others.append((int(other.group("number")), row))
    others.sort(key=lambda item: item[0])
    characters = sum(len(row.body) for _, row in others)
    if characters > PAGE_BLOCK_TEXT_LIMIT:
        return SurroundingContext(incomplete=IncompleteContext(page, characters))
    return SurroundingContext(
        page_blocks=tuple(
            PageBlock(
                citation_path=row.row.citation_path,
                heading=_one_line(row.heading),
                body=row.body.strip(),
                after_unit=other_number > number,
                body_sha256=row.row.body_sha256,
            )
            for other_number, row in others
        )
    )


def _page_refusal(
    page: ActiveCorpusBodyRow, unit: ActiveCorpusBodyRow, release: LocalCorpusRelease
) -> str | None:
    """Why a page is no page of the unit's print, or ``None``."""

    edition = (unit.row.source_path, unit.row.version)
    if (page.row.source_path, page.row.version) != edition:
        return PAGE_OF_ANOTHER_EDITION
    path = page.row.citation_path
    if str(page.metadata.get("page_number")) != path.rpartition("/page-")[2]:
        return PAGE_NUMBER_DIFFERS
    try:
        resolved = resolve_local_corpus_source(path, release, _exact_only=True)
    except CorpusResolutionError:
        return PAGE_REFUSED
    return PAGE_TEXT_IN_LOWER_ROWS if resolved.component_rows else None


def neighbour_pages(
    citation_path: str,
    rows: Mapping[str, ActiveCorpusBodyRow],
    *,
    release: LocalCorpusRelease,
) -> SurroundingContext:
    """The page before and the page after a page unit, each only when the
    sentence or list at that break is proven to run on."""

    path = _PAGE_PATH.fullmatch(citation_path)
    if path is None or citation_path not in rows:
        return SurroundingContext()
    number, unit = int(path["number"]), rows[citation_path]
    pages = {
        int(page["number"]): row
        for page, row in ((_PAGE_PATH.fullmatch(at), rows[at]) for at in rows)
        if page is not None and page["document"] == path["document"]
    }
    # The pages at one break, and the two on each side that show its headers.
    near = {at: pages[at] for at in range(number - 3, number + 4) if at in pages}
    refused = {at: _page_refusal(row, unit, release) for at, row in near.items()}
    texts = {at: row.body for at, row in near.items() if refused[at] is None}
    given: list[PageBlock] = []
    unproven: list[UnprovenText] = []
    for at in (number - 1, number + 1):
        row = near.get(at)
        if row is None:
            if min(pages) < at < max(pages):
                missing = f"{path['document']}/page-{at}"
                unproven.append(UnprovenText(missing, PAGE_NOT_STORED))
            continue
        reason = refused[number] or refused[at]
        if reason is None:
            state = state_after(texts, min(at, number))
            if state == OPEN:
                given.append(
                    PageBlock(
                        citation_path=row.row.citation_path,
                        heading=_one_line(row.heading),
                        body=row.body.strip(),
                        after_unit=at > number,
                        body_sha256=row.row.body_sha256,
                    )
                )
            reason = None if state in (OPEN, CLOSED) else PAGE_BREAK_NOT_PROVEN
        if reason is not None:
            unproven.append(UnprovenText(row.row.citation_path, reason))
    if sum(len(page.body) for page in given) > PAGE_BLOCK_TEXT_LIMIT:
        unproven += [UnprovenText(page.citation_path, PAGES_TOO_LONG) for page in given]
        given = []
    return SurroundingContext(unproven=tuple(unproven), neighbour_pages=tuple(given))


def surrounding_context(
    citation_path: str | None, release: LocalCorpusRelease
) -> SurroundingContext:
    """The text around one unit of ``release``.

    ``citation_path`` is the requested canonical corpus path of the unit. The
    encoder input and every review of the unit call this function with the
    same two values, so they read the same text.
    """

    if citation_path is None:
        return SurroundingContext()
    parents = parent_citation_paths(citation_path)
    block = _PAGE_BLOCK_PATH.fullmatch(citation_path)
    if parents:
        top, build = parents[-1], ancestor_texts
    elif block is not None:
        top, build = block.group("page"), page_blocks
    elif page := _PAGE_PATH.fullmatch(citation_path):
        top, build = page["document"], partial(neighbour_pages, release=release)
    else:
        return SurroundingContext()
    jurisdiction, document_class = citation_path.split("/")[:2]
    rows = {
        row.row.citation_path: row
        for row in iter_active_local_corpus_rows(
            release,
            jurisdiction=jurisdiction,
            document_class=document_class,
            include_bodyless=True,
        )
        if (row.row.citation_path + "/").startswith(top + "/")
    }
    return build(citation_path, rows)


def neighbour_page_paths(
    citation_path: str | None, release: LocalCorpusRelease
) -> frozenset[str]:
    """The pages that a page unit gets beside it. An amount that only one of them
    states belongs to that page's own module and proves no number of the unit."""

    if citation_path is None or _PAGE_PATH.fullmatch(citation_path) is None:
        return frozenset()
    context = surrounding_context(citation_path, release)
    return frozenset(page.citation_path for page in context.neighbour_pages)


_SCOPE = """\
- The unit to encode is still `./source.txt` alone. Do not encode the other
  items, amounts or results that the surrounding context states."""
_ANCESTOR_USE = """\
- Give this unit's rule the effect and direction that the ancestor text states:
  whether it includes or excludes, requires or exempts, to whom, when, and
  "only" or "unless". Never encode an exclusion as an inclusion or an exemption
  as a requirement."""
_PAGE_BLOCK_USE = """\
- Read which people, cases and costs this unit covers. When another block limits
  the whole page or this unit's item (for example to elderly participants, or
  to costs that nobody else pays), this unit's rule must carry that limit:
  import that block's rule when the workspace has it, or else use an input that
  names the real fact (the participant is elderly or disabled), never the block
  that states it. A limit that a block states for its own item only does not
  apply to this unit."""
_NEIGHBOUR_PAGE_USE = """\
- Read only the sentence or list that the page break cuts. When its other part
  limits a rule of this unit, that rule must carry the limit: a condition, an
  exception, a direction, or an item of the cut list that the rule needs ("all of
  the following", "any of", "unless"). Use an input that names the real fact.
- All else on the neighbour page belongs to that page: an item of the cut list
  that is a rule of its own, every other sentence, and every amount. Never state
  such an amount in this unit's module, also when the cut sentence leads to it:
  import that page's rule when the workspace has it, or else use an input that
  names the amount."""
_NEIGHBOUR_PAGE_SCOPE = """\
- The unit to encode is still `./source.txt` alone. Encode no rule, amount or
  result of the neighbour page; the next line says which limits count."""


def encoder_guidance(context: SurroundingContext | None) -> str:
    """The encoder prompt section; empty when there is no text to give."""

    text = context.text if context is not None else ""
    if context is not None and context.incomplete:
        return f"""
Surrounding context: NOT SHOWN. This unit is one block of a manual page, and
{context.incomplete.message}.
Another block can limit whom or what this unit covers. Say in `module.summary`
that the page was not shown, and do not state that no such limit exists.
"""
    if context is None or not text:
        return ""
    scope = _SCOPE
    if context.page_blocks:
        what = "the other blocks of this unit's manual page, in page order"
        use, owner = _PAGE_BLOCK_USE, "block"
    elif context.neighbour_pages:
        what = (
            "the PDF page before or after this page, where a sentence or list runs on"
        )
        scope, use, owner = _NEIGHBOUR_PAGE_SCOPE, _NEIGHBOUR_PAGE_USE, "page"
    else:
        what = "the own text of the units that contain this unit, outermost first"
        use, owner = _ANCESTOR_USE, "ancestor"
    return f"""
Surrounding context (`./{SURROUNDING_CONTEXT_FILE_NAME}`): {what}.
Each part stands under its corpus citation path. It is authoritative for how this
unit applies.
{scope}
{use}
- Each rule still needs its proof excerpt from this unit. When the surrounding
  context decides the effect of a rule, add one more source proof atom that
  quotes it verbatim, with `corpus_citation_path` set to that {owner}'s path
  below. Never quote it under this unit's own path: that excerpt is refused.
  Text in square brackets on a line of its own is a label, not source text.
- For this text only, these lines decide where a later rule of this prompt says
  otherwise, with one exception: they give no `effective_from`. Take every start
  from the other instructions of this prompt. That this text prints a date is no
  basis for a start, also when a label calls it "effective" or "revised"; the
  same date stays valid when those instructions give it. A date that limits
  which cases this unit covers is still a condition. The quote is allowed although
  this unit does not cite that {owner}; it supports a direction or a condition,
  not an amount, not a start date and not an `else: 0`. Do not defer a rule, and
  do not require an import, only because its direction or condition is printed
  here and not in `./source.txt`.
=== BEGIN {SURROUNDING_CONTEXT_FILE_NAME} ===
{text.rstrip()}
=== END {SURROUNDING_CONTEXT_FILE_NAME} ===
"""


def reviewer_guidance(context: SurroundingContext | None) -> str:
    """The reviewer's context section; empty when there is no text to give."""

    text = context.text if context is not None else ""
    if context is not None and context.incomplete:
        return f"""

Surrounding context: NOT SHOWN. The source slice is one block of a manual page, and {context.incomplete.message}. Do not state that the RuleSpec carries every limit of the page. Name this gap as a non-blocking note."""
    if context is None or not text:
        return ""
    if context.page_blocks:
        what = "the other blocks of the manual page of this source slice, in page order"
        blocking = (
            "the RuleSpec gives the slice's effect to a person, case or cost that "
            "another block excludes from it, and no condition, import or input "
            "carries that limit. Example: a block limits the page to elderly "
            "participants and the RuleSpec allows the item for every participant. "
            "A limit that a block states for its own item only does not count."
        )
        whole = "the other blocks, or omits their items, conditions or amounts"
    elif context.neighbour_pages:
        what = (
            "the PDF page before or after this source slice, where the page break "
            "cuts a sentence or a list"
        )
        blocking = (
            "the RuleSpec contradicts or drops a condition, exception or direction "
            "that the other part of the cut sentence or list states for a rule of "
            "this slice, also when it is an item of the cut list that this rule needs "
            '("all of the following", "any of", "unless"); or it states an amount '
            "that only the neighbour page prints as a value of this slice."
        )
        whole = (
            "the neighbour page, or omits its amounts, its other sentences or an "
            "item of the cut list that is a rule of its own"
        )
    else:
        what = (
            "the own text of the units that contain this source slice, outermost first"
        )
        blocking = (
            "the direction that the RuleSpec encodes for this slice contradicts the "
            "ancestor text. Examples: the ancestor text excludes the item and the "
            "RuleSpec includes it; the ancestor text exempts the person and the "
            "RuleSpec imposes the requirement; or the reverse of either."
        )
        whole = (
            "the whole parent rule, omits the parent's other items, conditions or "
            "amounts, or states the slice's condition without its effect"
        )
    return f"""

Surrounding context: {what}, each part under its corpus citation path. It is authoritative for how the slice applies, and it is NOT part of the slice.
- BLOCKING: {blocking}
- NOT blocking: the RuleSpec does not restate {whole}.
- For the blocking point above, this section decides over a general rule on omitted siblings or parent consequences.
- A proof atom may quote this text under the citation path that prints it, in addition to an excerpt from the slice.
=== BEGIN SURROUNDING CONTEXT ===
{text.rstrip()}
=== END SURROUNDING CONTEXT ==="""
