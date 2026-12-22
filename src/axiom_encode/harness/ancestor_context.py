"""The own text of the units above a source unit, as labelled context.

A child paragraph row of a statute or regulation holds only its own text. The
words that say what the paragraph does ("The following are excluded:") often
stand in the row above it, before the first child paragraph or after the last
one. This module finds that text for the encoder and the reviewer.

The *own text* of an ancestor row is its stored text that is inside no child
row. It is found by position, never by wording:

1. A row that carries the publisher's paragraph spans (``own_char_spans``)
   gives them directly. A section whose child rows all carry their span in
   the section text gives the rest of the section text.
2. Any other row gives its text less the printed extent of each child row:
   the child's text, with its heading and its printed marker when they stand
   directly before it. Each child must be found at one place. A child row
   without text stands for the rows under it.

Text that is not proven to be own text is never given. It is reported with a
reason instead: a child that is not found, extents that overlap, a piece that
opens with a paragraph marker for which no row exists, and a piece directly
after a child row that has no text of its own.

The result is context. It is not part of the unit: it never enters
``source.txt``, the unit body, the source attestation or the reviewed source
excerpt. A proof atom may quote it only under the ancestor's own citation
path; under the unit's path the excerpt check refuses it.

Units with no ancestors by path (manual, policy, guidance and form units) and
units whose ancestors have no own text get nothing at all.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from axiom_encode.cfr_block_outline import cfr_section_note_start
from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
    parent_citation_paths,
)

ANCESTOR_CONTEXT_FILE_NAME = "ancestor-context.txt"

#: Reasons for text that is not given (``UnprovenAncestorText.reason``).
CHILD_NOT_FOUND = "child-text-not-found"
CHILD_REPEATED = "child-text-found-more-than-once"
CHILDREN_OVERLAP = "child-texts-overlap"
CHILD_WITHOUT_TEXT = "text-after-child-without-text"
MARKER_WITHOUT_ROW = "paragraph-marker-without-row"
SPANS_DO_NOT_FIT = "publisher-spans-do-not-fit"
UNIT_HAS_NO_ROW = "unit-is-a-slice-of-this-row"

# A printed paragraph marker: digits, one or two letters, or a roman numeral,
# in parentheses or before a full stop.
_TOKEN = r"(?:[0-9]{1,3}(?:\.[0-9]{1,3})*|[A-Za-z]{1,2}|[ivxlcdmIVXLCDM]{1,7})"
_MARKER = re.compile(rf"[\[“\"\s]*(?:\((?P<a>{_TOKEN})\)|(?P<b>{_TOKEN})\.(?=\s|$))")
_LINE_START = re.compile(r"(?:\A|\n)")


@dataclass(frozen=True)
class AncestorText:
    """The proven own text of one ancestor: its pieces in printed order.

    ``pieces[i]`` and ``pieces[i + 1]`` stand on two sides of child units.
    """

    citation_path: str
    pieces: tuple[str, ...]
    #: Another part of this row's text is not proven and is not given.
    partial: bool = False


@dataclass(frozen=True)
class UnprovenAncestorText:
    citation_path: str
    reason: str


@dataclass(frozen=True)
class AncestorContext:
    """The own text above one unit, outermost ancestor first."""

    ancestors: tuple[AncestorText, ...] = ()
    unproven: tuple[UnprovenAncestorText, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.ancestors or self.unproven)

    @property
    def text(self) -> str:
        """The labelled text; empty when no ancestor text is given."""

        blocks = []
        for ancestor in self.ancestors:
            body = "\n[child units stand here]\n".join(ancestor.pieces)
            note = (
                "\n[another part of this unit's own text is not shown]"
                if ancestor.partial
                else ""
            )
            blocks.append(f"--- {ancestor.citation_path} ---\n{body}{note}")
        return "\n\n".join(blocks) + "\n" if blocks else ""

    def manifest_payload(self) -> dict[str, object]:
        """The record for ``context-manifest.json``.

        It repeats the text: an evidence copy may keep the manifest only.
        """

        payload: dict[str, object] = {}
        text = self.text
        if text:
            payload["file"] = ANCESTOR_CONTEXT_FILE_NAME
            payload["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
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
        return payload


@dataclass(frozen=True)
class _Extent:
    start: int
    end: int
    #: The child has no text of its own, so text after it is not attributed.
    without_text: bool = False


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
    if inner:
        _require_apart(inner)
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
            _Extent(opening, end, without_text=not body)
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
) -> list[tuple[int, int, bool]]:
    """The spans of ``row.body`` outside every child, with a flag.

    The flag is true for a span directly after a child without own text.
    """

    squashed = _Squashed(row.body)
    extents = _require_apart(
        [_child_extent(child, rows, squashed) for child in children]
    )
    pieces: list[tuple[int, int, bool]] = []
    cursor, after_empty = 0, False
    for item in [*extents, _Extent(len(squashed.text), len(squashed.text))]:
        if item.start > cursor:
            pieces.append(
                (
                    squashed.offsets[cursor],
                    squashed.offsets[item.start - 1] + 1,
                    after_empty,
                )
            )
        cursor, after_empty = item.end, item.without_text
    return pieces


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
) -> tuple[str, list[tuple[int, int, bool]]] | None:
    """Own spans that the row's metadata states, in its section text."""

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
    return frontier.body, [(start, end, False) for start, end in checked]


def _section_spans(
    row: ActiveCorpusBodyRow,
    children: Sequence[str],
    rows: Mapping[str, ActiveCorpusBodyRow],
) -> list[tuple[int, int, bool]] | None:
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
        pieces.append((cursor, item.start, False))
        cursor = item.end
    return pieces


def _opens_unknown_paragraph(piece: str, own_marker: str | None) -> bool:
    """A line of ``piece`` opens with a paragraph marker.

    ``own_marker`` is the ancestor's last path segment for the piece that
    opens the ancestor's text: its own printed marker is expected there.
    """

    for line in _LINE_START.finditer(piece):
        at = line.end()
        found = _MARKER.match(piece, at)
        if found is None:
            continue
        token = found.group("a") or found.group("b")
        if (
            at == 0
            and own_marker is not None
            and token.casefold() == own_marker.casefold()
        ):
            if _MARKER.match(piece, found.end()) is None:
                continue
        return True
    return False


def _own_text(
    path: str, rows: Mapping[str, ActiveCorpusBodyRow]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The proven own pieces of one ancestor row, and the reasons for the rest."""

    row = rows[path]
    children = _nearest_children(path, rows)
    text = row.body
    try:
        stated = _publisher_own_spans(row, rows)
        if stated is not None:
            text, spans = stated
        else:
            section = _section_spans(row, children, rows)
            spans = (
                section
                if section is not None
                else _subtracted_pieces(row, children, rows)
            )
    except _NotProven as exc:
        return (), (exc.reason,)
    limit = len(text)
    if row.row.jurisdiction == "us" and row.row.document_class == "regulation":
        # Trailing section notes are publisher apparatus, not section text.
        limit = cfr_section_note_start(text) or limit
    pieces: list[str] = []
    reasons: list[str] = []
    own_marker: str | None = path.rpartition("/")[2]
    for start, end, after_child_without_text in spans:
        piece = text[start : min(end, limit)].strip()
        first, own_marker = own_marker, None
        if re.search(r"\w", piece) is None:
            continue
        if after_child_without_text:
            reasons.append(CHILD_WITHOUT_TEXT)
        elif _opens_unknown_paragraph(piece, first):
            reasons.append(MARKER_WITHOUT_ROW)
        else:
            pieces.append(piece)
    return tuple(pieces), tuple(dict.fromkeys(reasons))


def build_ancestor_context(
    citation_path: str, rows: Mapping[str, ActiveCorpusBodyRow]
) -> AncestorContext:
    """The own text above ``citation_path`` in ``rows`` (path to active row)."""

    ancestors: list[AncestorText] = []
    unproven: list[UnprovenAncestorText] = []
    held = citation_path in rows
    for path in parent_citation_paths(citation_path):
        if path not in rows:
            continue
        if not held:
            # The unit is cut out of this row: the row's own text is not
            # separated from the unit by any child row.
            held = True
            unproven.append(UnprovenAncestorText(path, UNIT_HAS_NO_ROW))
            continue
        if not rows[path].body:
            continue
        pieces, reasons = _own_text(path, rows)
        if pieces:
            ancestors.append(AncestorText(path, pieces, partial=bool(reasons)))
        unproven.extend(UnprovenAncestorText(path, reason) for reason in reasons)
    return AncestorContext(tuple(reversed(ancestors)), tuple(reversed(unproven)))


def ancestor_context(
    citation_path: str | None, release: LocalCorpusRelease
) -> AncestorContext:
    """The own text above one unit of ``release``.

    ``citation_path`` is the requested canonical corpus path of the unit. The
    encoder input and every review of the unit call this function with the
    same two values, so they read the same text.
    """

    if citation_path is None or not parent_citation_paths(citation_path):
        return AncestorContext()
    jurisdiction, document_class = citation_path.split("/")[:2]
    top = parent_citation_paths(citation_path)[-1]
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
    return build_ancestor_context(citation_path, rows)


def encoder_guidance(text: str | None) -> str:
    """The encoder prompt section; empty when there is no ancestor text."""

    if not text:
        return ""
    return f"""
Ancestor context (`./{ANCESTOR_CONTEXT_FILE_NAME}`): the own text of the units that contain
this unit, outermost first, each under its corpus citation path. It is law and
it says how this unit applies: whether the unit includes or excludes, requires
or exempts, to whom, when, and "only" or "unless".
- The unit to encode is still `./source.txt` alone. Do not encode the other
  items, the amounts or the complete result of an ancestor.
- Give this unit's rule the effect and direction that the ancestor text states.
  Never encode an exclusion as an inclusion or an exemption as a requirement.
- Each rule still needs its proof excerpt from this unit. When the ancestor
  text decides the effect of a rule, add one more source proof atom that quotes
  it verbatim, with `corpus_citation_path` set to that ANCESTOR's path below.
  This is allowed in addition to the proof rules below. Never quote ancestor
  text under this unit's own path: that excerpt is refused.
=== BEGIN {ANCESTOR_CONTEXT_FILE_NAME} ===
{text.rstrip()}
=== END {ANCESTOR_CONTEXT_FILE_NAME} ===
"""


def reviewer_guidance(text: str | None) -> str:
    """The reviewer's context section; empty when there is no ancestor text."""

    if not text:
        return ""
    return f"""

Ancestor context: the own text of the units that contain this source slice, outermost first, each under its corpus citation path. It is authoritative law for how the slice applies, and it is NOT part of the slice.
- BLOCKING: the direction that the RuleSpec encodes for this slice contradicts the ancestor text. Examples: the ancestor text excludes the item and the RuleSpec includes it; the ancestor text exempts the person and the RuleSpec imposes the requirement; or the reverse of either.
- NOT blocking: the RuleSpec does not restate the whole parent rule, omits the parent's other items, conditions or amounts, or states the slice's condition without its effect.
- A proof atom may quote this text under the ancestor's own citation path, in addition to an excerpt from the slice.
=== BEGIN ANCESTOR CONTEXT ===
{text.rstrip()}
=== END ANCESTOR CONTEXT ==="""
