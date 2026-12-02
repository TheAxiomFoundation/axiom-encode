"""Block-anchored paragraph slicing for eCFR section bodies.

eCFR section rows store each printed paragraph as its own block: blocks are
separated by a blank line (``\\n\\n``) and a paragraph's designation opens its
block (``(c) Heading.``, ``(2)(i) Text``, ``(i) (A) Text``).  The only other
place where a paragraph starts is a *run-in* first child inside its parent's
opening block, after the parent's heading (``(b) Heading—(1) Heading.`` or
``(e) Interviews. (1) Except ...``).  Cross-references (``paragraph (c) of this
section``), inline enumerations and table rows (single-newline lines) are never
block starts, so this walk never reads them as markers.

The walk assigns every block-start designation a level by the CFR cycle
``(a)`` / ``(1)`` / ``(i)`` / ``(A)`` / italic ``(1)`` / italic ``(i)``.  A
designation must be the first child of the deepest open paragraph or the next
sibling of an open paragraph.  Tokens such as ``(i)``, ``(v)`` or ``(x)`` can
fit more than one level, and a run-in candidate may or may not be a paragraph,
so the walk enumerates every complete reading of the whole section.  A target
is returned only when every complete reading places it at the same span;
otherwise the caller gets a precise refusal.  Trailing section notes
(``Editorial Note:``, ``Effective Date Note:``, ``For Federal Register
citations affecting ...``) are outside every paragraph.

A body that has no complete reading is not in this layout (or is damaged);
:func:`cfr_block_outline` returns ``None`` for it so the caller can keep its
older behaviour.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "CfrBlockOutline",
    "CfrBlockSliceRefusal",
    "cfr_block_outline",
    "slice_cfr_block_path",
]

# Kind of designation at each CFR paragraph depth (italic levels 5 and 6 print
# like levels 2 and 3 in stored text).
_LEVEL_KINDS = ("alpha", "arabic", "roman", "upper", "arabic", "roman")
_FIRST_TOKEN = {"alpha": "a", "arabic": "1", "roman": "i", "upper": "A"}
_MAX_DEPTH = len(_LEVEL_KINDS)

_SECTION_NOTE = re.compile(
    r"\n\n(?=Editorial Notes?:|Effective Date Notes?:|Note to §|Authority:|"
    r"For Federal Register citations affecting §[ \u00a0])"
)
# Blocks are split on blank lines; a block opens with a designation when it
# starts with "(" or an editorial "[(".
_BLOCK_START = re.compile(r"\[?\(")
_MARKER = re.compile(r"\[?\((?P<token>[A-Za-z0-9]{1,8})\)")
# A run-in child follows its parent's heading on the same line: an em dash,
# or a period or colon and spaces.  A newline after a colon starts a table
# row or a printed list line, which eCFR does not publish as a paragraph.
_RUN_IN_LEAD = re.compile(r"(?:—|[.:] +)")
# An inline designation after a sentence or list boundary could be a
# flattened sibling (``... text. (b) Heading.`` or ``...; (ii) Funds``).
_INLINE_SIBLING = re.compile(
    r"(?:[.;:][”\"’)\]]? +|— ?)(?:and +|or +)?"
    r"(?P<marker>\[?\((?P<token>[A-Za-z0-9]{1,8})\))(?=[ (\[—])"
)
_ROMAN = re.compile(
    r"(?=[ivxlcdm]+\Z)m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})\Z"
)
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}

# Bounds keep a hostile or damaged body from making the walk expensive.
_MAX_EVENTS = 4000
_MAX_READINGS = 64
_MAX_STEPS = 200_000
_MAX_DEFECTS = 3


class CfrBlockSliceRefusal(ValueError):
    """The block walk cannot place the requested paragraph unambiguously."""


@dataclass(frozen=True)
class _Node:
    path: tuple[str, ...]
    start: int
    level: int


@dataclass(frozen=True)
class CfrBlockOutline:
    """Every complete reading of a section body, as ordered paragraph nodes."""

    readings: tuple[tuple[_Node, ...], ...]
    # Per reading: (offset, level) of an inline designation that reads as the
    # next sibling of an open paragraph at ``level``.  Such a designation
    # could end every open paragraph at that level or deeper, so their ends
    # are not proven.
    inline_siblings: tuple[tuple[tuple[int, int], ...], ...]
    # Starts of blocks without a designation (flush text) after the first
    # designated block.
    flush_starts: tuple[int, ...]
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
        if following not in {"", " ", "\n", "—", "(", "["}:
            break
        token = match.group("token")
        if all(_ordinal(token, kind) is None for kind in _FIRST_TOKEN):
            # ``(Reserved)`` or ``(SSI)`` is text, not a designation.
            break
        chain.append((match.start(), token))
        position = after
        if text.startswith(" (", position) or text.startswith(" [(", position):
            position += 1
    return tuple(chain)


def _run_in_candidates(
    text: str, start: int, end: int, chain_end_level: int
) -> tuple[tuple[tuple[int, str], ...], ...]:
    """Find run-in first children after headings inside one block."""

    candidates: list[tuple[tuple[int, str], ...]] = []
    level = chain_end_level
    position = start
    while level + 1 < _MAX_DEPTH:
        expected = _FIRST_TOKEN[_LEVEL_KINDS[level + 1]]
        found: tuple[tuple[int, str], ...] | None = None
        for lead in _RUN_IN_LEAD.finditer(text, position, end):
            chain = _chain_at(text, lead.end())
            if chain and chain[0][1] == expected:
                found = chain
                break
        if found is None:
            break
        accepted: list[tuple[int, str]] = []
        for offset, token in found:
            if level + 1 >= _MAX_DEPTH:
                break
            if token != _FIRST_TOKEN[_LEVEL_KINDS[level + 1]]:
                break
            accepted.append((offset, token))
            level += 1
        candidates.append(tuple(accepted))
        position = accepted[-1][0] + 1
    return tuple(candidates)


class _WalkLimitError(Exception):
    """The walk exceeded a bound; the body is treated as unreadable."""


def _interpretations(stack: tuple[tuple[int, str], ...], token: str) -> list[int]:
    """Levels at which ``token`` can open a block after ``stack``."""

    levels: list[int] = []
    depth = len(stack)
    if depth < _MAX_DEPTH and token == _FIRST_TOKEN[_LEVEL_KINDS[depth]]:
        levels.append(depth)
    for level in range(depth):
        ordinal = _ordinal(token, _LEVEL_KINDS[level])
        if ordinal is not None and ordinal == stack[level][0] + 1:
            levels.append(level)
    return levels


def _defect_interpretations(
    stack: tuple[tuple[int, str], ...], token: str
) -> list[tuple[int, int]]:
    """Readings that need one printed defect: ``(level, ordinal)`` pairs.

    Two defects occur in printed CFR text: a missing first child (``(3)
    Interview. ...`` followed by ``(ii)``, or a first child run into a heading
    without punctuation) and a repeated designation (``(iv)`` printed twice).
    """

    readings: list[tuple[int, int]] = []
    depth = len(stack)
    if depth < _MAX_DEPTH and _ordinal(token, _LEVEL_KINDS[depth]) == 2:
        readings.append((depth, 2))
    for level in range(depth):
        ordinal = _ordinal(token, _LEVEL_KINDS[level])
        if ordinal is not None and ordinal == stack[level][0]:
            readings.append((level, ordinal))
    return readings


def _inline_siblings(
    text: str,
    start: int,
    end: int,
    stack: tuple[tuple[int, str], ...],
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


def _walk(
    text: str,
    blocks: list[tuple[tuple[tuple[int, str], ...], int]],
    *,
    defect_budget: int,
) -> list[tuple[_Node, ...]]:
    readings: list[tuple[tuple[_Node, ...], tuple[tuple[int, int], ...]]] = []
    steps = 0
    # Iterative DFS over (block index, stack of (ordinal, token), nodes,
    # defects used).  A stack entry's level is its index.
    work: list[
        tuple[
            int,
            tuple[tuple[int, str], ...],
            tuple[_Node, ...],
            int,
            tuple[tuple[int, int], ...],
        ]
    ] = [(0, (), (), 0, ())]
    while work:
        index, stack, nodes, defects, inline = work.pop()
        steps += 1
        if steps > _MAX_STEPS:
            raise _WalkLimitError
        if index == len(blocks):
            readings.append((nodes, inline))
            if len(readings) > _MAX_READINGS:
                raise _WalkLimitError
            continue
        chain, block_end = blocks[index]
        first_offset, first_token = chain[0]
        options: list[tuple[int, int, int]] = []
        for level in _interpretations(stack, first_token):
            ordinal = _ordinal(first_token, _LEVEL_KINDS[level])
            if ordinal is not None:
                options.append((level, ordinal, defects))
        if not options and defects < defect_budget:
            options = [
                (level, ordinal, defects + 1)
                for level, ordinal in _defect_interpretations(stack, first_token)
            ]
        for level, ordinal, used in options:
            new_stack = stack[:level] + ((ordinal, first_token),)
            new_nodes = nodes + (
                _Node(
                    path=tuple(entry[1] for entry in new_stack),
                    start=first_offset,
                    level=level,
                ),
            )
            valid = True
            for offset, token in chain[1:]:
                depth = len(new_stack)
                if depth >= _MAX_DEPTH or token != _FIRST_TOKEN[_LEVEL_KINDS[depth]]:
                    valid = False
                    break
                new_stack = new_stack + ((1, token),)
                new_nodes = new_nodes + (
                    _Node(
                        path=tuple(entry[1] for entry in new_stack),
                        start=offset,
                        level=depth,
                    ),
                )
            if not valid:
                continue
            run_ins = _run_in_candidates(
                text, chain[-1][0] + 1, block_end, len(new_stack) - 1
            )
            # Each run-in candidate is optional, but a later one can only be
            # taken when every earlier one is (it nests under it).
            variants = [(new_stack, new_nodes, frozenset[int]())]
            run_stack, run_nodes = new_stack, new_nodes
            taken: set[int] = set()
            for candidate in run_ins:
                for offset, token in candidate:
                    run_stack = run_stack + ((1, token),)
                    run_nodes = run_nodes + (
                        _Node(
                            path=tuple(entry[1] for entry in run_stack),
                            start=offset,
                            level=len(run_stack) - 1,
                        ),
                    )
                    taken.add(offset)
                variants.append((run_stack, run_nodes, frozenset(taken)))
            for variant_stack, variant_nodes, skip in variants:
                found = _inline_siblings(
                    text, chain[-1][0] + 1, block_end, variant_stack, skip
                )
                work.append(
                    (index + 1, variant_stack, variant_nodes, used, inline + found)
                )
    return readings


@lru_cache(maxsize=16)
def cfr_block_outline(text: str) -> CfrBlockOutline | None:
    """Return the complete block readings of ``text``, or ``None``.

    Readings that need no printed defect win. Only when there is none does the
    walk admit up to :data:`_MAX_DEFECTS` defects, keeping the readings that
    need the fewest. ``None`` means the body is not in the block layout (no
    complete reading, or fewer than two designated blocks). A body that
    exceeds the walk's bounds raises :class:`CfrBlockSliceRefusal`: it is in
    the block layout, so no older walk may guess instead.
    """

    note = _SECTION_NOTE.search(text)
    limit = note.start() if note is not None else len(text)
    blocks: list[tuple[tuple[tuple[int, str], ...], int]] = []
    flush_starts: list[int] = []
    position = 0
    while position < limit:
        next_break = text.find("\n\n", position)
        end = limit if next_break < 0 or next_break > limit else next_break
        chain = _chain_at(text, position) if _BLOCK_START.match(text, position) else ()
        if chain:
            blocks.append((chain, end))
            if len(blocks) > _MAX_EVENTS:
                raise CfrBlockSliceRefusal(
                    f"section body has more than {_MAX_EVENTS} designated blocks"
                )
        elif blocks and text[position:end].strip():
            first_line = text[position:end].split("\n", 1)[0]
            if " | " not in first_line:
                # A table (cells joined by " | ") belongs to the paragraph
                # that introduces it; other unlabeled text is flush text.
                flush_starts.append(position)
        position = end + 2
    if len(blocks) < 2:
        # One designated block is a flattened body, not the block layout.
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
                readings=tuple(nodes for nodes, _ in readings),
                inline_siblings=tuple(inline for _, inline in readings),
                flush_starts=tuple(flush_starts),
                limit=limit,
            )
    return None


def _span(
    nodes: tuple[_Node, ...], index: int, limit: int
) -> tuple[int, int, int, int]:
    """Return ``(start, end, last_inner_start, boundary_level)``.

    ``boundary_level`` is the level of the block that ends the span, or -1
    at the end of the section.
    """

    node = nodes[index]
    last_inner = node.start
    for later in nodes[index + 1 :]:
        if later.level <= node.level:
            return node.start, later.start, last_inner, later.level
        last_inner = later.start
    return node.start, limit, last_inner, -1


def slice_cfr_block_path(
    text: str, fragments: tuple[str, ...], *, outline: CfrBlockOutline
) -> str:
    """Return the paragraph at ``fragments`` or raise :class:`CfrBlockSliceRefusal`."""

    spans: set[tuple[int, int]] = set()
    missing = 0
    for nodes, inline in zip(outline.readings, outline.inline_siblings, strict=True):
        matches = [index for index, node in enumerate(nodes) if node.path == fragments]
        if len(matches) > 1:
            raise CfrBlockSliceRefusal(
                f"structural marker path {'/'.join(fragments)!r} occurs "
                f"{len(matches)} times in one block reading"
            )
        if not matches:
            missing += 1
            continue
        node = nodes[matches[0]]
        start, end, last_inner, boundary_level = _span(nodes, matches[0], outline.limit)
        if boundary_level < node.level and any(
            last_inner < flush < end for flush in outline.flush_starts
        ):
            # Unlabeled text after the last subparagraph of a list can belong
            # to an ancestor (or to the section) as much as to this paragraph.
            raise CfrBlockSliceRefusal(
                f"unlabeled text closes structural marker path "
                f"{'/'.join(fragments)!r} before a higher-level boundary; "
                "it may belong to an ancestor"
            )
        for offset, level in inline:
            if start < offset < end and level <= node.level:
                raise CfrBlockSliceRefusal(
                    f"inline designation at offset {offset} could end structural "
                    f"marker path {'/'.join(fragments)!r}; its end is not proven"
                )
        spans.add((start, end))
    if not spans:
        raise CfrBlockSliceRefusal(
            f"missing structural marker path {'/'.join(fragments)!r} "
            "in every block reading"
        )
    if missing or len(spans) > 1:
        raise CfrBlockSliceRefusal(
            f"ambiguous structural target {'/'.join(fragments)!r}: "
            f"{len(outline.readings)} block readings place it "
            f"{len(spans) + (1 if missing else 0)} different ways"
        )
    start, end = spans.pop()
    sliced = text[start:end].strip()
    if not sliced:
        raise CfrBlockSliceRefusal(
            f"empty block span for structural marker path {'/'.join(fragments)!r}"
        )
    return sliced
