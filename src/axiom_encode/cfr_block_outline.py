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
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "CfrBlockOutline",
    "CfrBlockSliceRefusal",
    "CfrNoBlockReading",
    "cfr_block_outline",
    "cfr_section_note_start",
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
    r"\n\n(?=Editorial"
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
_MARKER = re.compile(r"\[?\((?P<token>[A-Za-z0-9]{1,8})\)")
# A run-in child follows its parent's heading on the same line: an em dash,
# or a period or colon and spaces.  A newline after a colon starts a table
# row or a printed list line, which eCFR does not publish as a paragraph.
_RUN_IN_LEAD = re.compile(r"(?:—|[.:]" + _SP + r"+)")
# An inline designation after a sentence or list boundary could be a
# flattened sibling (``... text. (b) Heading.`` or ``...; (ii) Funds``).
_INLINE_SIBLING = re.compile(
    r"(?:[.;:][”\"’)\]]?" + _SP + r"+|—" + _SP + r"?)(?:(?:and|or)" + _SP + r"+)?"
    r"(?P<marker>\[?\((?P<token>[A-Za-z0-9]{1,8})\))(?=[\s(\[—]|\Z)"
)
_TABLE_CELL = re.compile(r"\s\|\s")
# Text after a block-start designation that continues a cross-reference.
_REFERENCE_CONTINUATION = re.compile(
    r"\s*(?:[,;)\]]|(?:of|through|and|or|to|in|under|and/or)\b)"
)
_CLOSES_QUOTATION = re.compile(r"[”\"][.;,]?(?:\s+(?:and|or))?\s*\Z")
# A block that ends mid-reference (``... in paragraph``) may continue in the
# next block. A bare conjunction (``... and``) counts only when the next block
# reads as a continuation (``(c) of this section``).
_REFERENCE_LEAD_IN = re.compile(
    r"(?:\b(?:paragraphs?|sections?|through|of|in|under|to|and/or)|§§?)\Z",
    re.IGNORECASE,
)
_ROMAN = re.compile(
    r"(?=[ivxlcdm]+\Z)m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})\Z"
)
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}

# Bounds keep a hostile or damaged body from making the walk expensive.
_MAX_EVENTS = 4000
_MAX_READINGS = 1024
_MAX_STEPS = 400_000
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
    chain: tuple[tuple[int, str], ...]
    uncertain: bool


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
        if (
            following.isspace()
            and following != "\n"
            and text.startswith(("(", "[("), position + 1)
        ):
            position += 1
    return tuple(chain)


def cfr_section_note_start(text: str) -> int | None:
    """Offset of the trailing section notes, which no paragraph contains."""

    note = _SECTION_NOTE.search(text)
    return note.start() if note is not None else None


class _QuoteState:
    """Quotation marks of a body, to tell whether an offset is quoted."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._offsets = [index for index, char in enumerate(text) if char in '“”"']

    def inside(self, offset: int, block_start: int) -> bool:
        """Whether ``offset`` lies in a quotation opened in its own block."""

        index = bisect_left(self._offsets, offset)
        first = bisect_left(self._offsets, block_start)
        curly = 0
        ascii_open = False
        for char_offset in self._offsets[first:index]:
            char = self._text[char_offset]
            if char == "“":
                curly += 1
            elif char == "”":
                curly = max(0, curly - 1)
            else:
                ascii_open = not ascii_open
        return curly > 0 or ascii_open


def _opens_quotation(text: str) -> bool:
    """Whether a block leaves a quotation open for the next block."""

    if _CLOSES_QUOTATION.search(text):
        # A block that ends with a closing quotation mark (``...”; and``)
        # closes its quotation whatever it printed before.
        return False
    return text.count("“") > text.count("”") or text.count('"') % 2 == 1


def _blocks(text: str, limit: int) -> tuple[list[_Block], list[int]]:
    blocks: list[_Block] = []
    unlabeled: list[int] = []
    previous_text = ""
    position = 0
    while position < limit:
        next_break = text.find("\n\n", position)
        end = limit if next_break < 0 or next_break > limit else next_break
        body = text[position:end]
        chain = _chain_at(text, position) if body.startswith(("(", "[(")) else ()
        if chain:
            marker = _MARKER.match(text, chain[-1][0])
            chain_end = marker.end() if marker is not None else position
            previous_tail = previous_text.rstrip()
            uncertain = (
                _opens_quotation(previous_text)
                or bool(_TABLE_CELL.search(body.split("\n", 1)[0]))
                or _REFERENCE_LEAD_IN.search(previous_tail) is not None
                or (
                    _REFERENCE_CONTINUATION.match(text, chain_end, end) is not None
                    and not previous_tail.endswith(tuple(".;:—)]”"))
                )
            )
            blocks.append(_Block(position, end, chain, uncertain))
            if len(blocks) > _MAX_EVENTS:
                raise CfrBlockSliceRefusal(
                    f"section body has more than {_MAX_EVENTS} designated blocks"
                )
        elif blocks and body.strip():
            first_line = body.split("\n", 1)[0]
            if not _TABLE_CELL.search(first_line):
                # A table (cells joined by " | ") belongs to the paragraph
                # that introduces it; other unlabeled text is flush text.
                unlabeled.append(position)
        if body.strip():
            previous_text = body
        position = end + 2
    return blocks, unlabeled


_Variant = tuple[
    tuple[tuple[int, str, bool], ...],
    tuple["_Node", ...],
    frozenset[int],
    frozenset[tuple[str, ...]],
]


def _run_in_variants(
    text: str,
    quotes: _QuoteState,
    block_start: int,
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
                quoted = quotes.inside(offset, block_start)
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
    next sibling of an open paragraph.  Defect readings (cost 1): a missing
    first child (``(ii)`` with no ``(i)``), a repeated designation, or a
    missing intermediate paragraph (``(h)`` followed by ``(i)`` read as the
    Roman child of an unprinted ``(h)(1)``; level ``depth + 1``).
    """

    options: list[tuple[int, int, int]] = []
    depth = len(stack)
    if depth < _MAX_DEPTH and token == _FIRST_TOKEN[_LEVEL_KINDS[depth]]:
        options.append((depth, 1, 0))
    for level in range(depth):
        ordinal = _ordinal(token, _LEVEL_KINDS[level])
        if ordinal is not None and ordinal == stack[level][0] + 1:
            options.append((level, ordinal, 0))
    if allow_defects:
        if depth < _MAX_DEPTH and _ordinal(token, _LEVEL_KINDS[depth]) == 2:
            options.append((depth, 2, 1))
        for level in range(depth):
            ordinal = _ordinal(token, _LEVEL_KINDS[level])
            if ordinal is not None and ordinal == stack[level][0]:
                options.append((level, ordinal, 1))
        if depth + 1 < _MAX_DEPTH and token == _FIRST_TOKEN[_LEVEL_KINDS[depth + 1]]:
            options.append((depth + 1, 1, 1))
    return options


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


def _walk(text: str, blocks: list[_Block], *, defect_budget: int) -> list[_Reading]:
    quotes = _QuoteState(text)
    readings: list[_Reading] = []
    steps = 0
    work: list[
        tuple[
            int,
            tuple[tuple[int, str, bool], ...],
            tuple[_Node, ...],
            int,
            tuple[tuple[int, int], ...],
            tuple[int, ...],
            frozenset[tuple[str, ...]],
        ]
    ] = [(0, (), (), 0, (), (), frozenset())]
    while work:
        index, stack, nodes, defects, inline, flush, shadows = work.pop()
        steps += 1
        if steps > _MAX_STEPS:
            raise _WalkLimitError
        if index == len(blocks):
            readings.append((nodes, inline, flush, shadows))
            if len(readings) > _MAX_READINGS:
                raise _WalkLimitError
            continue
        block = blocks[index]
        chain = block.chain
        if block.uncertain:
            # The designation may be text that continues the open paragraph.
            work.append(
                (
                    index + 1,
                    stack,
                    nodes,
                    defects,
                    inline,
                    flush + (block.start,),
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
            else:
                base = stack[:level]
            inherited = block.uncertain or (base[level - 1][2] if level else False)
            new_stack = base + ((ordinal, first_token, inherited),)
            new_nodes = nodes + (
                _Node(
                    path=tuple(entry[1] for entry in new_stack),
                    start=first_offset,
                    level=level,
                    uncertain=inherited,
                    self_uncertain=block.uncertain,
                ),
            )
            valid = True
            for offset, token in chain[1:]:
                depth = len(new_stack)
                if depth >= _MAX_DEPTH or token != _FIRST_TOKEN[_LEVEL_KINDS[depth]]:
                    valid = False
                    break
                new_stack = new_stack + ((1, token, inherited),)
                new_nodes = new_nodes + (
                    _Node(
                        path=tuple(entry[1] for entry in new_stack),
                        start=offset,
                        level=depth,
                        uncertain=inherited,
                    ),
                )
            if not valid:
                continue
            for variant_stack, run_nodes, skip, run_shadows in _run_in_variants(
                text, quotes, block.start, chain[-1][0] + 1, block.end, new_stack
            ):
                found = _inline_siblings(
                    text, chain[-1][0] + 1, block.end, variant_stack, skip
                )
                work.append(
                    (
                        index + 1,
                        variant_stack,
                        new_nodes + run_nodes,
                        defects + cost,
                        inline + found,
                        flush,
                        shadows | run_shadows,
                    )
                )
    return readings


@lru_cache(maxsize=16)
def cfr_block_outline(text: str) -> CfrBlockOutline | None:
    """Return the minimum-defect complete block readings of ``text``.

    ``None`` means the body has fewer than two designated blocks: flattened
    text, not the block layout.  A body in the block layout with no complete
    reading raises :class:`CfrNoBlockReading`; one that exceeds the walk's
    bounds raises :class:`CfrBlockSliceRefusal`.
    """

    note = cfr_section_note_start(text)
    limit = note if note is not None else len(text)
    blocks, unlabeled = _blocks(text, limit)
    if len(blocks) < 2:
        return None
    for budget in range(_MAX_DEFECTS + 1):
        try:
            readings = _walk(text, blocks, defect_budget=budget)
        except _WalkLimitError:
            raise CfrBlockSliceRefusal(
                "section body has too many block readings to prove a span"
            ) from None
        if readings:
            return CfrBlockOutline(
                readings=tuple(reading[0] for reading in readings),
                inline_siblings=tuple(reading[1] for reading in readings),
                flush_starts=tuple(
                    tuple(sorted(set(unlabeled) | set(reading[2])))
                    for reading in readings
                ),
                shadows=tuple(reading[3] for reading in readings),
                limit=limit,
            )
    raise CfrNoBlockReading(
        f"no complete block reading with at most {_MAX_DEFECTS} printed defects"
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
    for nodes, inline, flush, shadows in zip(
        outline.readings,
        outline.inline_siblings,
        outline.flush_starts,
        outline.shadows,
        strict=True,
    ):
        matches = [index for index, node in enumerate(nodes) if node.path == fragments]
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
                f"structural marker path {label!r} is also claimed by a run-in "
                "designation in its parent's opening block"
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
