"""Block-anchored paragraph slicing for eCFR section bodies.

eCFR section rows store each printed paragraph as its own block: blocks are
separated by a blank line (``\\n\\n``) and a paragraph's designation opens its
block (``(c) Heading.``, ``(2)(i) Text``, ``(i) (A) Text``).  The only other
place where a paragraph starts is a *run-in* first child inside its parent's
opening block, after the parent's heading (``(b) Heading—(1) Heading.`` or
``(e) Interviews. (1) Except ...``).  Cross-references inside a line, inline
enumerations and single-newline table rows are never block starts.

What the stored format does not guarantee, the walk treats as uncertain:

* a block-start designation may be text: a cross-reference wrapped onto a new
  block (``Paragraph\\n\\n(c) of this section applies``), a designation-led
  table row (``(1) Apples | permitted``), or a list item inside an open
  quotation;
* a run-in candidate may be quoted text or one of several candidates;
* printed text can repeat a designation or omit a first child.

The walk assigns every designation a level by the CFR cycle ``(a)`` / ``(1)``
/ ``(i)`` / ``(A)`` / italic ``(1)`` / italic ``(i)`` and enumerates every
complete reading of the section that needs the fewest printed defects,
branching wherever a token fits more than one level, a run-in may or may not
be a paragraph, or an uncertain block may be text.  A paragraph is returned
only when every reading places it at the same span, no reading marks it or the
designation that ends it uncertain, no inline designation could end it, and no
unlabeled text after its last subparagraph could belong to an ancestor.
Trailing section notes are outside every paragraph.  Every other case is a
refusal with a reason; exceeding a bound is a refusal too.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import Any

__all__ = [
    "CfrBlockOutline",
    "CfrBlockSliceRefusal",
    "CfrNoBlockReading",
    "cfr_block_outline",
    "cfr_section_note_start",
    "check_old_walk_slice",
    "slice_cfr_block_path",
]

# Kind of designation at each CFR paragraph depth (italic levels 5 and 6 print
# like levels 2 and 3 in stored text).
_LEVEL_KINDS = ("alpha", "arabic", "roman", "upper", "arabic", "roman")
_FIRST_TOKEN = {"alpha": "a", "arabic": "1", "roman": "i", "upper": "A"}
_MAX_DEPTH = len(_LEVEL_KINDS)

# Any whitespace except a newline (covers U+00A0, U+2009, U+202F, U+3000).
_SP = r"[^\S\n]"
_SECTION_NOTE = re.compile(
    r"(?:Editorial"
    + _SP
    + r"+Notes?:|Effective"
    + _SP
    + r"+Date"
    + _SP
    + r"+Notes?:|Note"
    + _SP
    + r"+to"
    + _SP
    + r"+§|Authority:|For"
    + _SP
    + r"+Federal"
    + _SP
    + r"+Register"
    + _SP
    + r"+citations"
    + _SP
    + r"+affecting"
    + _SP
    + r"*§)"
)
# A block ends a sentence: terminal punctuation, or a list separator with an
# optional conjunction (``...; and``, ``...,``), then optional closing quotes or
# brackets; or it is a reserved heading (``(c) [Reserved]``).
_ENDS_SENTENCE = re.compile(
    r"(?:[.:;?!—]|[;,](?:" + _SP + r"*(?:and|or|and/or))?|\[Reserved\])"
    r"[”’\")\]]*\s*\Z"
)
_MARKER = re.compile(r"\[?\((?P<token>[A-Za-z0-9]{1,8})\)")
# A run-in child follows its parent's heading on the same line: an em dash,
# or a period or colon and spaces.  A newline after a colon starts a table
# row or a printed list line, which eCFR does not publish as a paragraph.
_RUN_IN_LEAD = re.compile(r"(?:—" + _SP + r"*|[.:]" + _SP + r"+)")
# An inline designation after a sentence or list boundary could be a
# flattened sibling (``... text. (b) Heading.`` or ``...; (ii) Funds``).
_INLINE_SIBLING = re.compile(
    r"(?:[.;:][”\"’)\]]?" + _SP + r"+|—" + _SP + r"*)(?:(?:and|or)" + _SP + r"+)?"
    r"(?P<marker>\[?\((?P<token>[A-Za-z0-9]{1,8})\))(?=[\s(\[—]|\Z)"
)
_TABLE_CELL = re.compile(r"\s\|\s")
# Text after a block-start designation that continues a cross-reference.
_REFERENCE_CONTINUATION = re.compile(
    r"\s*(?:[,;)\]]|(?:of|through|and|or|to|in|under|and/or)\b)", re.IGNORECASE
)
# A previous block that lets a trailing note-like block be cut as a section
# note: it ends a sentence and does not lead in to more text.
_ENDS_PLAIN_SENTENCE = re.compile(r"[.?!][”’\"')\]]*\s*\Z")
_LEADS_IN = re.compile(r"\bfollowing\b[^.?!]*[.?!]?[”’\"')\]]*\s*\Z", re.IGNORECASE)
# A block that stops on a reference word or a bare conjunction
# (``... in paragraph``, ``Paragraphs (a) and``) may continue in the next one.
_REFERENCE_LEAD_IN = re.compile(
    r"(?:(?<![;,])" + _SP + r"(?:and|or|and/or)|\b(?:paragraphs?|sections?|through|"
    r"of|in|under|to)|§§?)\Z",
    re.IGNORECASE,
)
_ROMAN = re.compile(
    r"(?=[ivxlcdm]+\Z)m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})\Z"
)
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}

# Bounds keep a hostile or damaged body from making the walk expensive.
_MAX_EVENTS = 4000
_MAX_READINGS = 1024
_MAX_STEPS = 60_000
_MAX_DEFECTS = 3
_MAX_RUN_IN_VARIANTS = 16


class CfrBlockSliceRefusal(ValueError):
    """The block walk cannot place the requested paragraph unambiguously."""


class CfrNoBlockReading(CfrBlockSliceRefusal):
    """The body is in the block layout but has no complete reading."""


@dataclass(frozen=True)
class _Node:
    path: tuple[str, ...]
    start: int
    level: int
    # The designation itself may be text (quoted, a cross-reference, a table
    # row) or this is a descendant of such a designation.
    uncertain: bool = False
    # Only this designation is uncertain (not inherited); a span that ends at
    # it is not proven.
    self_uncertain: bool = False


@dataclass(frozen=True)
class _Block:
    start: int
    end: int
    # Empty for an unlabeled (flush) block.
    chain: tuple[tuple[int, str], ...]
    # Not proven a designation by the layout (invariant I1): the walk also
    # reads it as text.
    uncertain: bool
    # Evidence that it is text: a span that rests on it or ends at it is
    # refused even when every text reading fails.
    suspect: bool = False
    # An unlabeled block that prints run-in designations: an omitted
    # paragraph with children of its own.
    structured: bool = False
    # The block starts inside a quotation that an earlier block opened.
    quoted: bool = False


@dataclass(frozen=True)
class CfrBlockOutline:
    """Every minimum-defect complete reading of a section body."""

    readings: tuple[tuple[_Node, ...], ...]
    # Per reading: (offset, level) of an inline designation that reads as the
    # next sibling of an open paragraph at ``level``.
    inline_siblings: tuple[tuple[tuple[int, int], ...], ...]
    # Per reading: starts of blocks read as unlabeled text.
    flush_starts: tuple[tuple[int, ...], ...]
    # Per reading: paths that an untaken run-in candidate also claims.
    shadows: tuple[frozenset[tuple[str, ...]], ...]
    limit: int

    @cached_property
    def path_index(self) -> tuple[dict[tuple[str, ...], list[int]], ...]:
        """Per reading: node indexes by path, so a lookup does not scan."""

        indexes = []
        for nodes in self.readings:
            index: dict[tuple[str, ...], list[int]] = {}
            for position, node in enumerate(nodes):
                index.setdefault(node.path, []).append(position)
            indexes.append(index)
        return tuple(indexes)


def _ordinal(token: str, kind: str) -> int | None:
    if kind == "arabic":
        if re.fullmatch(r"[1-9][0-9]{0,2}", token):
            return int(token)
        return None
    if kind == "alpha":
        if re.fullmatch(r"[a-z]", token):
            return ord(token) - 96
        if re.fullmatch(r"([a-z])\1", token):
            return 26 + ord(token[0]) - 96
        return None
    if kind == "upper":
        if re.fullmatch(r"[A-Z]", token):
            return ord(token) - 64
        if re.fullmatch(r"([A-Z])\1", token):
            return 26 + ord(token[0]) - 64
        return None
    if kind == "roman":
        if not token or _ROMAN.fullmatch(token) is None:
            return None
        total = 0
        for index, char in enumerate(token):
            value = _ROMAN_VALUES[char]
            following = _ROMAN_VALUES[token[index + 1]] if index + 1 < len(token) else 0
            total += -value if value < following else value
        return total
    return None


def _is_designation(token: str) -> bool:
    return any(_ordinal(token, kind) is not None for kind in _FIRST_TOKEN)


def _chain_at(text: str, offset: int) -> tuple[tuple[int, str], ...]:
    """Read ``(x)(y)`` or ``(x) (y)`` designations that start at ``offset``."""

    chain: list[tuple[int, str]] = []
    position = offset
    while True:
        match = _MARKER.match(text, position)
        if match is None:
            break
        after = match.end()
        following = text[after : after + 1]
        if following and not following.isspace() and following not in "—([":
            break
        token = match.group("token")
        if not _is_designation(token):
            # ``(Reserved)`` or ``(SSI)`` is text, not a designation.
            break
        chain.append((match.start(), token))
        position = after
        if following.isspace() and following != "\n":
            gap = re.match(_SP + r"+", text[position:])
            if gap and text.startswith(("(", "[("), position + gap.end()):
                position += gap.end()
    return tuple(chain)


class _QuoteState:
    """Whether an offset lies inside a quotation, across the whole body.

    Double quotes: ``“`` opens and ``”`` closes (printed text repeats ``“`` at
    each quoted paragraph, so an opening mark does not nest); ``"`` toggles.
    Single quotes: ``‘`` opens; ``’`` closes unless it sits between letters
    (an apostrophe); a straight ``'`` opens at the start of a word and closes
    at the end of one while a single quotation is open.
    """

    def __init__(self, text: str) -> None:
        self._offsets: list[int] = []
        self._open: list[bool] = []
        curly = False
        ascii_open = False
        single = False
        for index, char in enumerate(text):
            before = text[index - 1] if index else " "
            after = text[index + 1] if index + 1 < len(text) else " "
            if char == "“":
                curly = True
            elif char == "”":
                curly = False
            elif char == '"':
                ascii_open = not ascii_open
            elif char == "‘":
                single = True
            elif char == "’":
                if before.isalnum() and after.isalnum():
                    continue
                single = False
            elif char == "'":
                if not before.isalnum() and after.isalnum():
                    single = True
                elif single and not after.isalnum():
                    single = False
                else:
                    continue
            else:
                continue
            self._offsets.append(index)
            self._open.append(curly or ascii_open or single)

    def inside(self, offset: int) -> bool:
        index = bisect_left(self._offsets, offset)
        return bool(index) and self._open[index - 1]


@dataclass(frozen=True)
class _Layout:
    blocks: tuple[_Block, ...]
    limit: int
    quotes: _QuoteState


def _raw_blocks(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    position = 0
    while position < len(text):
        next_break = text.find("\n\n", position)
        end = len(text) if next_break < 0 else next_break
        if text[position:end].strip():
            spans.append((position, end))
        position = end + 2
    return spans


def _layout(text: str) -> _Layout:
    """Blocks before the trailing section notes, with their certainty.

    Invariant I1: a block-start designation is certain only outside an open
    quotation (tracked across the whole body), when it is not a table row
    or a cross-reference continuation, and when the previous block ends a
    sentence.  Invariant I4: a note block is cut only as trailing material,
    after the last designated block and outside any quotation.
    """

    quotes = _QuoteState(text)
    raw = _raw_blocks(text)
    chains = [
        _chain_at(text, start) if text.startswith(("(", "[("), start) else ()
        for start, _ in raw
    ]
    last_designated = max(
        (index for index, chain in enumerate(chains) if chain), default=-1
    )
    limit = len(text)
    cut = len(raw)
    for index in range(last_designated + 1, len(raw)):
        start = raw[index][0]
        previous_text = text[raw[index - 1][0] : raw[index - 1][1]].rstrip()
        introduced = not _ENDS_PLAIN_SENTENCE.search(previous_text) or bool(
            _LEADS_IN.search(previous_text)
        )
        if (
            _SECTION_NOTE.match(text, start)
            and not quotes.inside(start)
            and not introduced
        ):
            limit = start
            cut = index
            break
    blocks: list[_Block] = []
    previous = ""
    for index in range(cut):
        start, end = raw[index]
        body = text[start:end]
        chain = chains[index]
        first_line = body.split("\n", 1)[0]
        if chain:
            marker = _MARKER.match(text, chain[-1][0])
            chain_end = marker.end() if marker is not None else start
            previous_last_line = previous.rstrip().rsplit("\n", 1)[-1]
            # No sentence end before it: not proven by the layout alone.
            unproven = bool(
                previous
                and not _ENDS_SENTENCE.search(previous)
                and not _TABLE_CELL.search(previous_last_line)
            )
            # Evidence that the designation is text: inside a quotation, a
            # table row, after a block that stops on a reference word or a
            # bare conjunction, or an unproven one that reads as a
            # cross-reference continuation (``(c) of this section``).
            suspect = bool(
                quotes.inside(start)
                or _TABLE_CELL.search(first_line)
                or _REFERENCE_LEAD_IN.search(previous.rstrip())
                or (
                    _REFERENCE_CONTINUATION.match(text, chain_end, end)
                    and not previous.rstrip().endswith((".", ";", ":"))
                )
            )
            blocks.append(
                _Block(
                    start,
                    end,
                    chain,
                    suspect or unproven,
                    suspect,
                    quoted=quotes.inside(start),
                )
            )
        elif blocks:
            # Unlabeled text after the first designation, tables included:
            # it may continue the open paragraph, belong to an ancestor, or be
            # a paragraph whose designation was omitted.
            structured = any(
                _chain_at(text, lead.end())
                for lead in _RUN_IN_LEAD.finditer(text, start, end)
            )
            blocks.append(
                _Block(
                    start,
                    end,
                    (),
                    False,
                    structured=structured,
                    quoted=quotes.inside(start),
                )
            )
        if len(blocks) > _MAX_EVENTS:
            raise CfrBlockSliceRefusal(
                f"section body has more than {_MAX_EVENTS} blocks"
            )
        previous = body
    return _Layout(tuple(blocks), limit, quotes)


def cfr_section_note_start(text: str) -> int | None:
    """Offset of the trailing section notes, which no paragraph contains."""

    layout = _layout(text)
    return layout.limit if layout.limit < len(text) else None


_Variant = tuple[
    tuple[tuple[int, str, bool], ...],
    tuple["_Node", ...],
    frozenset[int],
    frozenset[tuple[str, ...]],
]


def _run_in_variants(
    text: str,
    quotes: _QuoteState,
    start: int,
    end: int,
    stack: tuple[tuple[int, str, bool], ...],
) -> list[_Variant]:
    """Every way to read run-in first children in one block.

    Each candidate is optional and every candidate at a level is an
    alternative; a quoted candidate is uncertain.  A variant that leaves a
    candidate untaken records its path as a *shadow*: a block elsewhere that
    claims the same path is then not proven to be that paragraph.
    """

    variants: list[_Variant] = []

    def extend(stack, nodes, position, taken, shadows):
        depth = len(stack)
        candidates: list[tuple[tuple[int, str], ...]] = []
        if depth < _MAX_DEPTH:
            expected = _FIRST_TOKEN[_LEVEL_KINDS[depth]]
            for lead in _RUN_IN_LEAD.finditer(text, position, end):
                chain = _chain_at(text, lead.end())
                if chain and chain[0][1] == expected:
                    candidates.append(chain)
        here = shadows
        if candidates:
            here = shadows | {tuple(entry[1] for entry in stack) + (expected,)}
        variants.append((stack, nodes, taken, here))
        if len(variants) > _MAX_RUN_IN_VARIANTS:
            raise _WalkLimitError
        for chain in candidates:
            new_stack, new_nodes, new_taken = stack, nodes, set(taken)
            for offset, token in chain:
                level = len(new_stack)
                if level >= _MAX_DEPTH or token != _FIRST_TOKEN[_LEVEL_KINDS[level]]:
                    break
                quoted = quotes.inside(offset)
                inherited = quoted or (new_stack[-1][2] if new_stack else False)
                new_stack = new_stack + ((1, token, inherited),)
                new_nodes = new_nodes + (
                    _Node(
                        path=tuple(entry[1] for entry in new_stack),
                        start=offset,
                        level=level,
                        uncertain=inherited,
                        self_uncertain=quoted,
                    ),
                )
                new_taken.add(offset)
            extend(
                new_stack,
                new_nodes,
                chain[-1][0] + 1,
                frozenset(new_taken),
                shadows
                | (
                    {tuple(entry[1] for entry in stack) + (expected,)}
                    if len(candidates) > 1
                    else frozenset()
                ),
            )

    extend(stack, (), start, frozenset(), frozenset())
    return variants


class _WalkLimitError(Exception):
    """The walk exceeded a bound."""


def _options(
    stack: tuple[tuple[int, str, bool], ...], token: str, *, allow_defects: bool
) -> list[tuple[int, int, int]]:
    """``(level, ordinal, defect)`` readings of a block-start ``token``.

    Ordinary readings: the first child of the deepest open paragraph or the
    next sibling of an open paragraph.  Printed defects cost 1: a missing
    first child (``(ii)`` with no ``(i)``), a repeated designation, and an
    unprinted intermediate paragraph (``(h)`` then ``(i)`` read as the Roman
    child of an omitted ``(h)(1)``; level ``depth + 1``).  The outline keeps
    every reading within one defect of the minimum, so each of these is
    always weighed against the ordinary readings (invariant I2).
    """

    options: list[tuple[int, int, int]] = []
    depth = len(stack)
    if depth < _MAX_DEPTH and token == _FIRST_TOKEN[_LEVEL_KINDS[depth]]:
        options.append((depth, 1, 0))
    for level in range(depth):
        ordinal = _ordinal(token, _LEVEL_KINDS[level])
        if ordinal is not None and ordinal == stack[level][0] + 1:
            options.append((level, ordinal, 0))
    if depth + 1 < _MAX_DEPTH and token == _FIRST_TOKEN[_LEVEL_KINDS[depth + 1]]:
        options.append((depth + 1, 1, 1))
    if allow_defects:
        if depth < _MAX_DEPTH and _ordinal(token, _LEVEL_KINDS[depth]) == 2:
            options.append((depth, 2, 1))
        for level in range(depth):
            ordinal = _ordinal(token, _LEVEL_KINDS[level])
            if ordinal is not None and ordinal == stack[level][0]:
                options.append((level, ordinal, 1))
    return [option for option in options if option[2] == 0 or allow_defects]


def _inline_siblings(
    text: str,
    start: int,
    end: int,
    stack: tuple[tuple[int, str, bool], ...],
    skip: frozenset[int],
) -> tuple[tuple[int, int], ...]:
    found: list[tuple[int, int]] = []
    for match in _INLINE_SIBLING.finditer(text, start, end):
        offset = match.start("marker")
        if offset in skip:
            continue
        token = match.group("token")
        for level in range(len(stack)):
            ordinal = _ordinal(token, _LEVEL_KINDS[level])
            if ordinal is not None and ordinal == stack[level][0] + 1:
                found.append((offset, level))
                break
    return tuple(found)


_Reading = tuple[
    tuple[_Node, ...],
    tuple[tuple[int, int], ...],
    tuple[int, ...],
    frozenset[tuple[str, ...]],
]


def _push(cons: Any, items: Iterable[Any]) -> Any:
    """Prepend items to a persistent list ``(item, rest)``: O(1) per item."""

    for item in items:
        cons = (item, cons)
    return cons


def _unroll(cons: Any) -> tuple[Any, ...]:
    items: list[Any] = []
    while cons is not None:
        items.append(cons[0])
        cons = cons[1]
    return tuple(reversed(items))


@dataclass
class _Steps:
    """A step budget shared by every walk of one body."""

    left: int = _MAX_STEPS


def _walk(
    layout: _Layout, text: str, *, defect_budget: int, steps: _Steps
) -> list[_Reading]:
    blocks = layout.blocks
    quotes = layout.quotes
    readings: list[_Reading] = []
    # Nodes, inline siblings and flush starts are persistent linked lists, so
    # a step costs the same however long the reading already is.
    work: list[
        tuple[
            int,
            tuple[tuple[int, str, bool], ...],
            Any,
            int,
            Any,
            Any,
            frozenset[tuple[str, ...]],
        ]
    ] = [(0, (), None, 0, None, None, frozenset())]
    while work:
        index, stack, nodes, defects, inline, flush, shadows = work.pop()
        steps.left -= 1
        if steps.left < 0:
            raise _WalkLimitError
        if index == len(blocks):
            readings.append((_unroll(nodes), _unroll(inline), _unroll(flush), shadows))
            if len(readings) > _MAX_READINGS:
                raise _WalkLimitError
            continue
        block = blocks[index]
        chain = block.chain
        if not chain:
            # Unlabeled text (flush text, a table, a note-like block that is
            # not trailing, or a paragraph whose designation was omitted, at
            # any depth) can shift how every later designation reads up to
            # the next top-level paragraph.  Only the strict form of a
            # top-level paragraph, designated blocks alone, is accepted: the
            # whole open top-level paragraph is unproven.
            open_path = tuple(entry[1] for entry in stack)[:1]
            work.append(
                (
                    index + 1,
                    stack,
                    nodes,
                    defects,
                    inline,
                    (block.start, flush),
                    shadows | ({open_path} if open_path else frozenset()),
                )
            )
            continue
        if block.quoted and stack:
            # A quotation open across a block boundary: the open top-level
            # paragraph is not in the strict form.
            shadows = shadows | {(stack[0][1],)}
        if block.uncertain:
            # The designation may be text that continues the open paragraph.
            work.append(
                (
                    index + 1,
                    stack,
                    nodes,
                    defects,
                    inline,
                    (block.start, flush),
                    shadows,
                )
            )
        first_offset, first_token = chain[0]
        for level, ordinal, cost in dict.fromkeys(
            _options(stack, first_token, allow_defects=defects < defect_budget)
        ):
            if level > len(stack):
                # An unprinted intermediate paragraph: everything below it is
                # uncertain.
                base = stack + ((1, _FIRST_TOKEN[_LEVEL_KINDS[len(stack)]], True),)
                if tuple(entry[1] for entry in base) in shadows:
                    # The parent's block prints that designation as a run-in
                    # candidate; the run-in readings already cover it.
                    continue
            else:
                base = stack[:level]
            inherited = block.suspect or (base[level - 1][2] if level else False)
            new_stack = base + ((ordinal, first_token, inherited),)
            new_nodes = (
                _Node(
                    path=tuple(entry[1] for entry in new_stack),
                    start=first_offset,
                    level=level,
                    uncertain=inherited,
                    self_uncertain=block.suspect,
                ),
                nodes,
            )
            valid = True
            for offset, token in chain[1:]:
                depth = len(new_stack)
                if depth >= _MAX_DEPTH or token != _FIRST_TOKEN[_LEVEL_KINDS[depth]]:
                    valid = False
                    break
                new_stack = new_stack + ((1, token, inherited),)
                new_nodes = (
                    _Node(
                        path=tuple(entry[1] for entry in new_stack),
                        start=offset,
                        level=depth,
                        uncertain=inherited,
                    ),
                    new_nodes,
                )
            if not valid:
                continue
            for variant_stack, run_nodes, skip, run_shadows in _run_in_variants(
                text, quotes, chain[-1][0] + 1, block.end, new_stack
            ):
                found = _inline_siblings(
                    text, chain[-1][0] + 1, block.end, variant_stack, skip
                )
                work.append(
                    (
                        index + 1,
                        variant_stack,
                        _push(new_nodes, run_nodes),
                        defects + cost,
                        _push(inline, found),
                        flush,
                        shadows | run_shadows,
                    )
                )
    return readings


def cfr_block_outline(text: str) -> CfrBlockOutline:
    """Return the block outline of ``text``; refusals are cached as well."""

    outcome = _cached_outline(text)
    if isinstance(outcome, CfrBlockSliceRefusal):
        raise type(outcome)(*outcome.args)
    return outcome


@lru_cache(maxsize=16)
def _cached_outline(text: str) -> CfrBlockOutline | CfrBlockSliceRefusal:
    try:
        return _build_outline(text)
    except CfrBlockSliceRefusal as exc:
        return exc


def _build_outline(text: str) -> CfrBlockOutline:
    """Return the minimum-defect complete block readings of ``text``.

    A body with no designated block, or with no complete reading, raises
    :class:`CfrNoBlockReading`; one that exceeds the walk's bounds raises
    :class:`CfrBlockSliceRefusal`.  Every reading is enumerated for the
    smallest defect count that has any (invariant I2); omitted designations
    cost nothing, so their readings are always among them.
    """

    layout = _layout(text)
    if not any(block.chain for block in layout.blocks):
        raise CfrNoBlockReading("section body has no designated block")
    steps = _Steps()
    for budget in range(_MAX_DEFECTS + 1):
        try:
            readings = _walk(layout, text, defect_budget=budget, steps=steps)
            if readings:
                # Every complete reading within one defect of the minimum is
                # a candidate (invariant I2): a correct reading that needs
                # one more printed defect is not discarded.
                readings = _walk(layout, text, defect_budget=budget + 1, steps=steps)
        except _WalkLimitError:
            raise CfrBlockSliceRefusal(
                "section body has too many block readings to prove a span"
            ) from None
        if readings:
            return CfrBlockOutline(
                readings=tuple(reading[0] for reading in readings),
                inline_siblings=tuple(reading[1] for reading in readings),
                flush_starts=tuple(tuple(sorted(reading[2])) for reading in readings),
                shadows=tuple(reading[3] for reading in readings),
                limit=layout.limit,
            )
    raise CfrNoBlockReading(
        f"no complete block reading with at most {_MAX_DEFECTS} printed defects"
    )


def check_old_walk_slice(text: str, sliced: str) -> None:
    """Apply the block rules to a span that the older walk returned.

    Invariant I3: the span must occur once before the trailing notes, start
    at a certain block-start designation, end at a certain block-start
    designation or at the trailing notes, not end in unlabeled text, and
    hold no inline designation after a sentence boundary.  Otherwise raise
    :class:`CfrBlockSliceRefusal`.
    """

    layout = _layout(text)
    body = text[: layout.limit]
    if not sliced or body.count(sliced) != 1:
        raise CfrBlockSliceRefusal("older-walk span is not unique in the body")
    start = body.index(sliced)
    end = start + len(sliced)
    by_start = {block.start: block for block in layout.blocks}
    opening = by_start.get(start)
    if opening is None or not opening.chain or opening.uncertain:
        raise CfrBlockSliceRefusal(
            "older-walk span does not start at a certain block designation"
        )
    rest = body[end:]
    following_start = end + (len(rest) - len(rest.lstrip()))
    if following_start < len(body):
        closing = by_start.get(following_start)
        if closing is None or not closing.chain or closing.uncertain:
            raise CfrBlockSliceRefusal(
                "older-walk span does not end at a certain block designation"
            )
    inner = [block for block in layout.blocks if start <= block.start < end]
    if inner and not inner[-1].chain:
        raise CfrBlockSliceRefusal("older-walk span ends in unlabeled text")
    if any(block.chain and block.uncertain for block in inner):
        raise CfrBlockSliceRefusal(
            "older-walk span contains an uncertain block designation"
        )
    if _INLINE_SIBLING.search(body, start, end):
        raise CfrBlockSliceRefusal(
            "older-walk span holds an inline designation after a sentence boundary"
        )


def _span(
    nodes: tuple[_Node, ...], index: int, limit: int
) -> tuple[int, int, int, _Node | None]:
    """Return ``(start, end, last_inner_start, boundary_node)``."""

    node = nodes[index]
    last_inner = node.start
    for later in nodes[index + 1 :]:
        if later.level <= node.level:
            return node.start, later.start, last_inner, later
        last_inner = later.start
    return node.start, limit, last_inner, None


def slice_cfr_block_path(
    text: str, fragments: tuple[str, ...], *, outline: CfrBlockOutline
) -> str:
    """Return the paragraph at ``fragments`` or raise :class:`CfrBlockSliceRefusal`."""

    label = "/".join(fragments)
    spans: set[tuple[int, int]] = set()
    missing = 0
    for nodes, inline, flush, shadows, by_path in zip(
        outline.readings,
        outline.inline_siblings,
        outline.flush_starts,
        outline.shadows,
        outline.path_index,
        strict=True,
    ):
        matches = by_path.get(fragments, [])
        if len(matches) > 1:
            raise CfrBlockSliceRefusal(
                f"structural marker path {label!r} occurs "
                f"{len(matches)} times in one block reading"
            )
        if not matches:
            missing += 1
            continue
        node = nodes[matches[0]]
        if node.uncertain:
            raise CfrBlockSliceRefusal(
                f"structural marker path {label!r} rests on a designation that "
                "may be quoted, cross-reference or table text"
            )
        if any(fragments[:depth] in shadows for depth in range(1, len(fragments) + 1)):
            raise CfrBlockSliceRefusal(
                f"structural marker path {label!r} is unproven: unlabeled text "
                "inside it, or an untaken run-in in its parent, may change it"
            )
        start, end, last_inner, boundary = _span(nodes, matches[0], outline.limit)
        if boundary is not None and boundary.self_uncertain:
            raise CfrBlockSliceRefusal(
                f"the designation that would end structural marker path "
                f"{label!r} may be quoted, cross-reference or table text"
            )
        boundary_level = -1 if boundary is None else boundary.level
        if boundary_level < node.level and any(
            last_inner < offset < end for offset in flush
        ):
            # Unlabeled text after the last subparagraph of a list can belong
            # to an ancestor (or to the section) as much as to this paragraph.
            raise CfrBlockSliceRefusal(
                f"unlabeled text closes structural marker path {label!r} before "
                "a higher-level boundary; it may belong to an ancestor"
            )
        for offset, level in inline:
            if start < offset < end and level <= node.level:
                raise CfrBlockSliceRefusal(
                    f"inline designation at offset {offset} could end structural "
                    f"marker path {label!r}; its end is not proven"
                )
        spans.add((start, end))
    if not spans:
        raise CfrBlockSliceRefusal(
            f"missing structural marker path {label!r} in every block reading"
        )
    if missing or len(spans) > 1:
        raise CfrBlockSliceRefusal(
            f"ambiguous structural target {label!r}: "
            f"{len(outline.readings)} block readings place it "
            f"{len(spans) + (1 if missing else 0)} different ways"
        )
    start, end = spans.pop()
    sliced = text[start:end].strip()
    if not sliced:
        raise CfrBlockSliceRefusal(
            f"empty block span for structural marker path {label!r}"
        )
    return sliced
