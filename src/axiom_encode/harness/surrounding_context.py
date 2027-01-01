"""Text around a source unit that decides how the unit applies.

A unit's row holds its own text only. Two kinds of text outside it can decide
what the unit does, and to whom. This module finds both for the encoder and
the reviewer.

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

**Other text that can limit the unit.** A limit can stand in none of these places:
"(b) Paragraph (a)(1) does not apply to ..." beside the unit, an exception that
opens the next page, a condition in the other part of a manual. ``limiting_text``
selects such text in groups. A group is given whole or not at all: it is left out
when all text around the unit would be longer than ``CONTEXT_TEXT_LIMIT``. A group
that is left out is named in the prompt, with its paths, so it is never cut in
silence; it does not stop the encode. A row whose own text is not proven is named
in the same way. A row that stands inside another given row is given once.

A unit of a manual with printed page numbers gets more pages: whole pages, in the
order of ``subject_pages``, while all given pages stay within
``SUBJECT_TEXT_LIMIT``. A page that does not fit is named with its heading.

A reviewed entry can name one more page of the release for a unit
(``reviewed_context_pages``). Its row is given whole, after the other text that can
limit the unit. A changed text of the unit or of the page stops the run.

The result is context. It is not part of the unit: it never enters
``source.txt``, the unit body, the source attestation or the reviewed source
excerpt. A proof atom may quote it only under the citation path that prints
it; under the unit's path the excerpt check refuses it.

A unit for which none of this text exists gets nothing at all. A heading is a label of text that is given; a heading
alone is not given.

**The unit's own heading, for the reviewer.** The encoder reads the unit's
publisher heading in ``provision-metadata.txt`` when the corpus record shows
that the heading is the unit's own (``start_date_evidence``). It can limit the
unit ("... Simplified SNAP work requirements") although no block states the
limit. ``evals.review_surrounding_context`` gives the reviewer the same heading
in ``unit_heading``. It is no part of ``text``, so the encoder input and its
record do not change.

The reviewer gets the heading only together with all other text of the page.
Another part can say that the rule covers more than the heading suggests
("follow the verification requirements in application"). Without that part, a
reviewer could refuse a right module. So the heading stays out for a page that
is too long to show, for a page of one block (its manual can be stored in
sections), for a page with text outside its blocks, and for a unit outside a
manual.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from axiom_encode.cfr_block_outline import (
    CfrBlockSliceRefusal,
    cfr_section_note_start,
)
from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
    parent_citation_paths,
)
from axiom_encode.generalist_review_chunks import quoted_block

from . import reviewed_context_pages
from .limiting_text import GROUP_NAMES, SUBJECT, limiting_groups, subject_pages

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
CHILD_TEXT_PRINTED = "text-of-a-lower-row-inside-this-row"

#: The most text of other page blocks that a unit gets, in characters. It
#: counts the stored bodies; headings and labels come on top.
PAGE_BLOCK_TEXT_LIMIT = 40_000
#: The most text around a unit when other limiting text joins it, counted the same.
CONTEXT_TEXT_LIMIT = PAGE_BLOCK_TEXT_LIMIT
#: The most paths of a group that the prompt names when the group is left out.
_NAMED_PATHS = 40
#: The most characters of other manual pages that ``subject_pages`` may fill, with
#: the pages of the two groups before it. 0 gives none of these pages.
SUBJECT_TEXT_LIMIT = 60_000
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
    """Another block of the unit's manual page, whole and as stored."""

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
class LimitingText:
    """A row beside the unit that can limit it: whole, or only its own text."""

    citation_path: str
    heading: str
    pieces: tuple[str, ...]
    #: Another part of this row's own text is not proven and is not given.
    partial: bool = False
    #: The digest of the row's stored body when the row is given whole.
    body_sha256: str | None = None


@dataclass(frozen=True)
class LeftOutText:
    """Limiting text that is not given: a group that is too long, or rows whose own
    text is not proven (``characters`` is then ``None``)."""

    group: str
    citation_paths: tuple[str, ...]
    characters: int | None = None
    limit: int = CONTEXT_TEXT_LIMIT
    #: The heading of each path, where the prompt names it.
    headings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReviewedPage:
    """A page that a reviewed entry names, with the digest of its stored body."""

    citation_path: str
    body_sha256: str | None


@dataclass(frozen=True)
class SurroundingContext:
    """The text around one unit: ancestors outermost first, or page blocks, and
    then other text that can limit the unit."""

    ancestors: tuple[AncestorText, ...] = ()
    unproven: tuple[UnprovenText, ...] = ()
    page_blocks: tuple[PageBlock, ...] = ()
    incomplete: IncompleteContext | None = None
    limiting: tuple[LimitingText, ...] = ()
    left_out: tuple[LeftOutText, ...] = ()
    #: The pages that a reviewed entry names. Their text stands in the parts above.
    reviewed_pages: tuple[ReviewedPage, ...] = ()
    #: The unit's own publisher heading as the encoder input shows it. Only a
    #: review has it; empty otherwise.
    unit_heading: str = ""
    #: The page has text outside its blocks (a section below it, for example),
    #: which ``page_blocks`` does not give. Never set without ``page_blocks``.
    text_outside_blocks: bool = False

    def __bool__(self) -> bool:
        return self != SurroundingContext()

    @property
    def shows_whole_page(self) -> bool:
        """Whether all other text of the unit's manual page is given."""

        return bool(self.page_blocks) and not self.text_outside_blocks

    @property
    def text(self) -> str:
        """The labelled text; empty when no text is given."""

        parts = [_labelled_own_text(ancestor) for ancestor in self.ancestors]
        before = [block for block in self.page_blocks if not block.after_unit]
        after = [block for block in self.page_blocks if block.after_unit]
        if self.page_blocks:
            parts += [
                *(_labelled(b.citation_path, b.heading, b.body) for b in before),
                "[the unit to encode stands here]",
                *(_labelled(b.citation_path, b.heading, b.body) for b in after),
            ]
        if self.limiting:
            parts += [
                f"[{LIMITING_LABEL}]",
                *(_labelled_own_text(item) for item in self.limiting),
            ]
        return "\n\n".join(parts) + "\n" if parts else ""

    def manifest_payload(self) -> dict[str, object]:
        """The record for ``context-manifest.json``.

        It repeats the ancestor text, which no row holds on its own. A page
        block is a row of the pinned release, so its digest identifies it.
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
        if self.page_blocks:
            payload["page_blocks"] = [
                {
                    "corpus_citation_path": item.citation_path,
                    "body_sha256": item.body_sha256,
                }
                for item in self.page_blocks
            ]
        if self.limiting:
            payload["limiting_text"] = [
                {
                    "corpus_citation_path": item.citation_path,
                    **(
                        {"body_sha256": item.body_sha256}
                        if item.body_sha256
                        else {"own_text": list(item.pieces)}
                    ),
                }
                for item in self.limiting
            ]
        if self.reviewed_pages:
            payload["reviewed_context_pages"] = [
                {
                    "corpus_citation_path": page.citation_path,
                    "body_sha256": page.body_sha256,
                }
                for page in self.reviewed_pages
            ]
        if self.left_out:
            payload["left_out"] = [
                {
                    "group": item.group,
                    "corpus_citation_paths": list(item.citation_paths),
                    **(
                        {}
                        if item.characters is None
                        else {
                            "characters": item.characters,
                            "limit": item.limit,
                        }
                    ),
                }
                for item in self.left_out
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


def _labelled_own_text(item: AncestorText | LimitingText) -> str:
    body = "\n[child units stand here]\n".join(item.pieces)
    note = (
        "\n[another part of this unit's own text is not shown]" if item.partial else ""
    )
    return _labelled(item.citation_path, item.heading, body + note)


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
    outside = False
    for path, row in rows.items():
        if path == citation_path:
            continue
        other = _PAGE_BLOCK_PATH.fullmatch(path)
        if other is None or other.group("page") != page:
            on_page = path == page or path.startswith(f"{page}/")
            outside = outside or (on_page and bool(row.body.strip()))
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
        ),
        text_outside_blocks=outside and bool(others),
    )


def _limiting_text(
    path: str, whole: bool, rows: Mapping[str, ActiveCorpusBodyRow]
) -> tuple[LimitingText | None, tuple[str, ...]]:
    """One selected row as it is given, and the reasons for what is not."""

    row = rows[path]
    reasons: tuple[str, ...] = ()
    if whole:
        pieces = (_without_own_marker(row.body.strip(), path.rpartition("/")[2]),)
    else:
        pieces, reasons = _own_text(path, rows)
    if not any(pieces):
        return None, reasons
    heading = _one_line(row.heading)
    if _squash(heading) in _squash("".join(pieces)):
        heading = ""
    return (
        LimitingText(
            path,
            heading,
            pieces,
            partial=bool(reasons),
            body_sha256=row.row.body_sha256 if whole else None,
        ),
        reasons,
    )


def _with_subject_pages(
    citation_path: str,
    rows: Mapping[str, ActiveCorpusBodyRow],
    given: dict[str, LimitingText],
) -> LeftOutText | None:
    """Add whole pages to ``given`` while they fit; the pages that do not fit."""

    if not SUBJECT_TEXT_LIMIT:
        return None
    used = sum(len(piece) for item in given.values() for piece in item.pieces)
    total, too_long = used, []
    for page in subject_pages(citation_path, rows):
        items = [
            item
            for path in page
            if path not in given
            and (item := _limiting_text(path, True, rows)[0]) is not None
        ]
        size = sum(len(piece) for item in items for piece in item.pieces)
        total += size
        if used + size <= SUBJECT_TEXT_LIMIT:
            given.update((item.citation_path, item) for item in items)
            used += size
        elif items:
            too_long.append(items[0].citation_path)
    if not too_long:
        return None
    names = []
    for path in too_long:
        block = _PAGE_BLOCK_PATH.fullmatch(path)
        names.append(block.group("page") if block else path)
    return LeftOutText(
        SUBJECT,
        tuple(names),
        total,
        SUBJECT_TEXT_LIMIT,
        tuple(_one_line(rows[name].heading) if name in rows else "" for name in names),
    )


def with_limiting_text(
    citation_path: str,
    rows: Mapping[str, ActiveCorpusBodyRow],
    context: SurroundingContext,
) -> SurroundingContext:
    """``context`` with the groups of ``limiting_text`` that fit beside it."""

    if context.incomplete:
        return context
    used = sum(len(piece) for item in context.ancestors for piece in item.pieces)
    used += sum(len(block.body) for block in context.page_blocks)
    given: dict[str, LimitingText] = {}
    left_out: list[LeftOutText] = []
    unproven = list(context.unproven)
    for group in limiting_groups(citation_path, rows, _own_text):
        joined, not_proven = dict(given), []
        for selected in group.items:
            item, reasons = _limiting_text(selected.citation_path, selected.whole, rows)
            unproven += [UnprovenText(selected.citation_path, r) for r in reasons]
            if item is None:
                not_proven.append(selected.citation_path)
            else:
                joined[selected.citation_path] = item
        whole = [path for path, item in joined.items() if item.body_sha256]
        joined = {
            path: item
            for path, item in joined.items()
            if not any(path.startswith(f"{outer}/") for outer in whole)
        }
        size = sum(len(piece) for item in joined.values() for piece in item.pieces)
        if not_proven:
            left_out.append(LeftOutText(group.name, tuple(not_proven)))
        if used + size <= CONTEXT_TEXT_LIMIT:
            given = joined
            continue
        # A row of which only the own text is given is still missing.
        missing = [path for path, item in joined.items() if given.get(path) != item]
        left_out.append(LeftOutText(group.name, tuple(missing), used + size))
    more = _with_subject_pages(citation_path, rows, given)
    if more is not None:
        left_out.append(more)
    # Another group can give a row whole, or the row around it. The own text of a
    # row is the whole row when no row with text stands below it.
    whole = [
        path
        for path, item in given.items()
        if item.body_sha256
        or not (
            item.partial
            or any(
                other.startswith(f"{path}/") and row.body.strip()
                for other, row in rows.items()
            )
        )
    ]
    left_out = [
        replace(
            item,
            citation_paths=missing,
            headings=tuple(
                title
                for path, title in zip(item.citation_paths, item.headings)
                if path in missing
            ),
        )
        for item in left_out
        if (
            missing := tuple(
                path
                for path in item.citation_paths
                if not any(f"{path}/".startswith(f"{outer}/") for outer in whole)
            )
        )
    ]
    return replace(
        context,
        unproven=tuple(unproven),
        limiting=tuple(given.values()),
        left_out=tuple(left_out),
    )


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
    entries = reviewed_context_pages.on_path(citation_path)
    context = _text_by_position(citation_path, release)
    if not entries:
        return context
    return _with_reviewed_pages(citation_path, entries, release, context)


def _with_reviewed_pages(
    citation_path: str,
    entries: Sequence[Mapping[str, object]],
    release: LocalCorpusRelease,
    context: SurroundingContext,
) -> SurroundingContext:
    """``context`` with the pages that reviewed entries name for the unit."""

    wanted = {citation_path, *(str(row["page_citation_path"]) for row in entries)}
    named = [path for item in context.left_out for path in item.citation_paths]
    rows = {
        row.row.citation_path: row
        for jurisdiction, document_class in sorted(
            {tuple(path.split("/")[:2]) for path in wanted}
        )
        for row in iter_active_local_corpus_rows(
            release, jurisdiction=jurisdiction, document_class=document_class
        )
        if row.row.citation_path in wanted
        or any(f"{row.row.citation_path}/".startswith(f"{path}/") for path in named)
    }
    pages = reviewed_context_pages.checked_pages(
        citation_path,
        entries,
        {
            path: row.body
            for path, row in rows.items()
            if (row.metadata or {}).get("status") not in ("repealed", "reserved")
        },
    )
    if context.incomplete:
        # Only the gate stops such a unit, and only when it enforces. A review has
        # no gate, so the missing page would pass in silence.
        raise reviewed_context_pages.ReviewedContextPageError(
            citation_path, pages[0], context.incomplete.message
        )
    limiting = list(context.limiting)
    for page in pages:
        item, _reasons = _limiting_text(page, True, rows)
        if item is None:
            raise reviewed_context_pages.ReviewedContextPageError(
                citation_path, page, "the page has no text of its own"
            )
        # A row above a page can hold its heading only, so the text decides.
        whole = {
            other.citation_path: "".join(other.pieces)
            for other in limiting
            if other.body_sha256
        } | {block.citation_path: block.body for block in context.page_blocks}
        if any(
            f"{page}/".startswith(f"{path}/") and item.pieces[0] in text
            for path, text in whole.items()
        ):
            continue
        limiting = [
            other
            for other in limiting
            if other.citation_path != page
            and not (
                other.citation_path.startswith(f"{page}/")
                and all(piece in item.pieces[0] for piece in other.pieces)
            )
        ] + [item]

    # A path is still missing unless each text at and under it is part of a page:
    # the row stands at or under the page, and the page's text holds it. The same
    # words in an unrelated row are another text.
    def held(path: str) -> bool:
        texts = {
            other: row.body.strip()
            for other, row in rows.items()
            if f"{other}/".startswith(f"{path}/") and row.body.strip()
        }
        return bool(texts) and all(
            any(
                f"{other}/".startswith(f"{page}/") and text in rows[page].body
                for page in pages
            )
            for other, text in texts.items()
        )

    missing = {path for path in named if not held(path)}
    left_out = [
        replace(
            item,
            citation_paths=tuple(p for p in item.citation_paths if p in missing),
            headings=tuple(
                title
                for path, title in zip(item.citation_paths, item.headings)
                if path in missing
            ),
        )
        for item in context.left_out
    ]
    return replace(
        context,
        limiting=tuple(limiting),
        left_out=tuple(item for item in left_out if item.citation_paths),
        reviewed_pages=tuple(
            ReviewedPage(page, rows[page].row.body_sha256) for page in pages
        ),
    )


def _text_by_position(
    citation_path: str, release: LocalCorpusRelease
) -> SurroundingContext:
    """The text around one unit that position and printed references select."""

    parents = parent_citation_paths(citation_path)
    if parents:
        top, build = parents[-1], ancestor_texts
    elif citation_path.split("/")[1:2] == ["manual"]:
        block = _PAGE_BLOCK_PATH.fullmatch(citation_path)
        page = block.group("page") if block is not None else citation_path
        top, build = page.rpartition("/")[0], page_blocks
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
    return with_limiting_text(citation_path, rows, build(citation_path, rows))


LIMITING_LABEL = "other text that can limit this unit"
_ANCESTOR_USE = """\
- Give this unit's rule the effect and direction that the ancestor text states:
  whether it includes or excludes, requires or exempts, to whom, when, and
  "only" or "unless". Never encode an exclusion as an inclusion or an exemption
  as a requirement."""
_PAGE_BLOCK_USE = """\
- Read which people, cases and costs this unit covers. Another block can limit
  the whole page or this unit's item, for example to elderly participants."""
_LIMITING_USE = f"""\
- The parts under the label "[{LIMITING_LABEL}]" have rules of their
  own; do not encode those rules here. Read them for one question: does a
  statement there limit a rule of this unit?"""
#: One text for the limits that all shown text states. A module refers to the rule
#: of another paragraph and never restates it: a rule stands in one place.
_REFER_TO_LIMITS = """\
- The shown text can state a limit for this unit: a statement that, for a case
  that this unit's text covers, gives another result, allows the result only
  under a condition, or changes an amount or a period. A definition that narrows
  or widens a word of this unit is a limit too. Read the shown text to the end.
  Test each statement and each list item on its own; one part, one sentence or one
  list can hold several limits.
- Refer to a limit. Do not restate it. The other rule stands in its own module;
  this module only asks for its outcome. Import the exact output of that rule when
  the context has it. Otherwise declare one local input for each limit:
  - its name says the outcome in the text's own words and then the place as the
    text prints it (a paragraph, a page number or a heading), for example
    `late_filing_excused_under_paragraph_c_2` or
    `interview_waived_under_wag_04_07_02`. When the note on modules that are not
    import targets lists a name for exactly this outcome, the input has that name.
    One case goes before both, also when that note or a later rule gives another
    name: when this unit's own text cites the paragraph in an exception, the name
    says in this unit's words that the paragraph takes the case out. For "except as provided in subsection (c)" it is
    `credit_excepted_as_provided_in_subsection_c`. For another wording, such as
    "unless paragraph (h) applies" or "except as specified in paragraph (h)", it is
    `paragraph_h_applies`;
  - its type follows the limit. A limit that takes a case out or lets a case in is
    a Boolean: `and not` it, `and` it, or `or` it. A limit that is an amount, a
    period or a defined quantity is an input of that type;
  - one more source proof atom quotes the limit under the path of the part that
    states it;
  - two test cases differ only in this input and show both results.
- No fact, amount, comparison, list item or step of the other rule comes into this
  module. One input never stands for this unit's own rule: every condition and
  amount that this unit's text states stays here.
- Use the outcome in every output that the limit governs. When the limit takes a
  case out of an amount, give the amount before the limit, with a name that says
  so, and one Judgment output that says whether the amount applies.
- When this unit's text cites the limiting paragraph of its own section and there
  is no output of it to import, also give the result before the limit as its own
  output. Its name ends with the paragraph, as in
  `credit_allowed_before_subsection_c_limit` or
  `household_may_appeal_before_paragraph_h_2_limit`.
- When this unit itself cites the limiting paragraph or provision, and another
  rule of this prompt gives an import or input form for it, use that form; it is a
  reference too. Only the name of an input for a cited exception comes from the
  naming rule above. In every other case use the form above, also where a later rule
  says to defer, or not to create a local input, because a provision is not
  encoded, or is encoded without an output for this limit.
- These are no limits: a statement that does not mention the case, a duty of
  staff, a later calculation that uses this unit's result, and a limit that a part
  states for its own item only. The words above this unit that its own sentence
  completes are not another rule: their conditions belong to this unit.
"""


def _left_out_note(context: SurroundingContext) -> str:
    """The groups that are too long to give, by name and path."""

    notes = []
    for item in context.left_out:
        titles = item.headings or ("",) * len(item.citation_paths)
        paths = ", ".join(
            f"{path} ({title})" if title else path
            for path, title in list(zip(item.citation_paths, titles))[:_NAMED_PATHS]
        )
        more = len(item.citation_paths) - _NAMED_PATHS
        rest = f", and {more} more" if more > 0 else ""
        notes.append(f"{GROUP_NAMES[item.group]} ({paths}{rest})")
    return "; ".join(notes)


_PAGE_LINE_USE = """\
- One line of this text gives a start: `{line}` under
  `{path}`. The start-date rule of this prompt names its
  date and its proof atom. For that line only, it decides over the two rules
  above that this text gives no `effective_from` and that a quote of it does not
  support a start date.
"""


def encoder_guidance(
    context: SurroundingContext | None,
    *,
    page_line: tuple[str, str] | None = None,
) -> str:
    """The encoder prompt section; empty when there is nothing to say.

    ``page_line`` is ``(path of the page's last block, line)`` when the last
    line of the unit's Arizona manual page gives its start
    (``start_date_evidence.PageLine``). Without it the section is unchanged.
    """

    if context is not None and context.incomplete:
        return f"""
Surrounding context: NOT SHOWN. This unit is one block of a manual page, and
{context.incomplete.message}.
Another block can limit whom or what this unit covers. Say in `module.summary`
that the page was not shown, and do not state that no such limit exists.
"""
    if context is None:
        return ""
    left_out = _left_out_note(context)
    if left_out:
        left_out = f"""
Text beside this unit that is NOT SHOWN, because it is too long or cannot be
separated from other text: {left_out}.
It can limit this unit. Do not state that no such limit exists.
"""
    text = context.text
    if not text:
        return left_out
    whats, uses, owners = [], [], []
    if context.page_blocks:
        whats.append("the other blocks of this unit's manual page, in page order")
        uses.append(_PAGE_BLOCK_USE)
        owners.append("block")
    elif context.ancestors:
        whats.append(
            "the own text of the units that contain this unit, outermost first"
        )
        uses.append(_ANCESTOR_USE)
        owners.append("ancestor")
    if context.limiting:
        manual = context.limiting[0].citation_path.split("/")[1] == "manual"
        where = "other pages of the manual" if manual else "other text of the section"
        if context.reviewed_pages:
            # A reviewed page can stand in another document than the unit.
            where = "other text of the corpus"
        whats.append(f"{where} that can limit this unit")
        uses.append(_LIMITING_USE)
        owners.append("part")
    what, owner = ", and then ".join(whats), " or ".join(owners)
    use = "\n".join(uses)
    line_use = (
        _PAGE_LINE_USE.format(path=page_line[0], line=page_line[1]) if page_line else ""
    )
    return f"""
Surrounding context (`./{SURROUNDING_CONTEXT_FILE_NAME}`): {what}.
Each part stands under its corpus citation path. It is authoritative for how this
unit applies.
- The unit to encode is still `./source.txt` alone. Do not encode the other
  items, amounts or results that the surrounding context states.
{use}
{_REFER_TO_LIMITS}- Each rule still needs its proof excerpt from this unit. When the surrounding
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
  this unit does not cite that {owner}; it supports a direction, a condition
  or a reference to a limit, not a printed amount, not a start date and not an
  `else: 0`. Do not defer a rule only because its direction, its condition or its
  limit is printed here and not in `./source.txt`: import when the context has the
  output, otherwise use the input.
{line_use}=== BEGIN {SURROUNDING_CONTEXT_FILE_NAME} ===
{text.rstrip()}
=== END {SURROUNDING_CONTEXT_FILE_NAME} ===
{left_out}"""


def reviewer_guidance(
    context: SurroundingContext | None, *, marked: bool = False
) -> str:
    """The reviewer's context section; empty when there is nothing to give.

    ``marked`` puts the text and the heading each into a block that carries its
    digest. Without it, the heading is one quoted line.
    """

    if context is None:
        return ""
    return _reviewer_text_guidance(context, marked=marked) + _reviewer_heading_guidance(
        context, marked=marked
    )


def _reviewer_heading_guidance(context: SurroundingContext, *, marked: bool) -> str:
    if not context.unit_heading:
        return ""
    heading = json.dumps(context.unit_heading, ensure_ascii=False)
    block = ""
    if marked:
        heading = "the text of the PUBLISHER HEADING block below"
        block = "\n" + quoted_block(
            "PUBLISHER HEADING", context.unit_heading.rstrip()
        ).rstrip("\n")
    return f"""

Publisher heading of the source slice: {heading}. It stands over the slice, or over the section that holds it, in the source document. It is not part of the slice text. Use it for one question only: does the heading state a condition or a scope that the RuleSpec lacks? For this question the rules that ask you to judge the slice text alone do not apply. Where the slice text or the surrounding context states its own coverage, that text decides.
- A scope says for whom, where, when or under which program the slice applies: a program, a group of people, a State or an area, a kind of case, a stage of a case, an old or a new process. A subject says what the slice is about: a fact, an item, a document, an action, or a term that the slice defines. When you can read the heading both ways, treat it as a subject and give at most a non-blocking note. A word such as "Application" is a stage only when the page has a heading for another stage.
- BLOCKING only when your issue gives all three: (1) a quote of the words of the heading that state the condition or the scope; (2) one concrete case outside it to which the RuleSpec gives the slice's effect and no other shown text gives the same effect; (3) that nothing in the RuleSpec carries the condition or the scope: no condition, import or input, and no name, label or entity. Example: the heading "Self-employed applicants" over a deduction that the RuleSpec gives to an employee.
- NOT blocking: the heading names the subject of the slice ("Vehicles", "Proof of age"), its position in the document or its type of text ("Exceptions", "Procedures", "Part 3"). A case about another fact, item or document is no concrete case for (2). What the citation of the source already says (its State, a manual for one program) needs no other carrier. Do not ask that a name, a label or the summary repeats a word of the heading. An effective date, a revision date or a section number in the heading is by itself no condition (other checks decide the start date); judge the rest of the heading. Do not ask for a proof excerpt of the heading.{block}"""


def _reviewer_text_guidance(context: SurroundingContext, *, marked: bool) -> str:
    text = context.text
    if context.incomplete:
        return f"""

Surrounding context: NOT SHOWN. The source slice is one block of a manual page, and {context.incomplete.message}. Do not state that the RuleSpec carries every limit of the page. Name this gap as a non-blocking note."""
    left_out = _left_out_note(context)
    if left_out:
        left_out = f"""

Text beside the source slice that is NOT SHOWN, because it is too long or cannot be separated from other text: {left_out}. It can limit the slice. Do not state that the RuleSpec carries every limit."""
    if not text:
        return left_out
    whats, blockings, wholes = [], [], []
    if context.page_blocks:
        whats.append(
            "the other blocks of the manual page of this source slice, in page order"
        )
        blockings.append(
            "the RuleSpec gives the slice's effect to a person, case or cost that "
            "another block excludes from it, and no condition, import or input "
            "carries that limit. Example: a block limits the page to elderly "
            "participants and the RuleSpec allows the item for every participant. "
            "A limit that a block states for its own item only does not count."
        )
        wholes.append("the other blocks, or omits their items, conditions or amounts")
    elif context.ancestors:
        whats.append(
            "the own text of the units that contain this source slice, outermost first"
        )
        blockings.append(
            "the direction that the RuleSpec encodes for this slice contradicts the "
            "ancestor text. Examples: the ancestor text excludes the item and the "
            "RuleSpec includes it; the ancestor text exempts the person and the "
            "RuleSpec imposes the requirement; or the reverse of either."
        )
        wholes.append(
            "the whole parent rule, omits the parent's other items, conditions or "
            "amounts, or states the slice's condition without its effect"
        )
    if context.limiting:
        whats.append(
            f'under the label "[{LIMITING_LABEL}]", other paragraphs or pages that can '
            "limit the slice"
        )
        blockings.append(
            "a part under that label excepts a person, case, time or amount from the "
            "slice's rule, or allows the rule only under a condition, and the RuleSpec "
            "gives the slice's effect without it: no condition, import or input, and "
            "no input name, carries that limit. Your issue must quote the words of the "
            "limit and give one concrete case with the result by the text and the "
            "result by the RuleSpec. A limit that a part states for its own item only, "
            "a duty of staff (what to ask for, record or send), and a later calculation "
            "that uses the slice's result do not count."
        )
        wholes.append(
            "the rules of those parts, or the conditions and amounts of their own items"
        )
    what, blocking = ", and ".join(whats), " Also blocking: ".join(blockings)
    whole = "; or ".join(wholes)
    given = f"""=== BEGIN SURROUNDING CONTEXT ===
{text.rstrip()}
=== END SURROUNDING CONTEXT ==="""
    if marked:
        given = quoted_block("SURROUNDING CONTEXT", text.rstrip()).rstrip("\n")
    return f"""

Surrounding context: {what}, each part under its corpus citation path. It is authoritative for how the slice applies, and it is NOT part of the slice.
- BLOCKING: {blocking}
- NOT blocking: the RuleSpec does not restate {whole}.
- For the blocking point above, this section decides over a general rule on omitted siblings or parent consequences.
- A limit is carried by an import, or by an input whose name gives the outcome and the place of the limit, or is the name that a module outside the import targets gives to that outcome. When the slice itself cites the paragraph in an exception, a name such as `paragraph_h_applies` or `credit_excepted_as_provided_in_subsection_c` carries it too. Do not ask for the facts, amounts or steps of that other rule, and do not refuse the place in the name.
- A proof atom may quote this text under the citation path that prints it, in addition to an excerpt from the slice.
{given}{left_out}"""
