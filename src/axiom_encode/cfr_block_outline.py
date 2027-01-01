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
* printed text can repeat a designation (or misprint the next one), omit a
  first child, or omit an intermediate paragraph.

The walk assigns every designation a level by the CFR cycle ``(a)`` / ``(1)``
/ ``(i)`` / ``(A)`` / italic ``(1)`` / italic ``(i)`` and builds a layered
graph of every complete reading of the section, whatever its number of
printed defects, branching wherever a token fits more than one level, a
run-in may or may not be a paragraph, or an uncertain block may be text.
Equal stacks of open paragraphs share one node, so independent ambiguities
do not multiply.  A paragraph is returned only when every reading places it
at the same span, no reading marks it or the designation that ends it
uncertain, no inline designation could end it, and no unlabeled text,
quotation or untaken run-in leaves it unproven.  Trailing section notes are
outside every paragraph, but a span that would end at them is refused.
Every other case is a refusal with a reason; exceeding a bound is a refusal
too.

Known limits (owner override 2026-12-06).  For a body of one of these shapes
the slicer can return a wrong span; each is a strict expected-failure test:

* the label of a chained parent omitted (``(2)(i) ...`` printed as
  ``(i) ...``), accepted earlier;
* a parenthetical heading before printed run-ins (``Reports (annual)(1)``);
* a run-in that begins at the third child, the first two absent;
* a nested quotation whose inner close clears the still-open outer one;
* a curly measurement mark (``12”``, ``5’``) read as a closing quotation mark;
* a cross-reference wrapped after a colon with other wording (``above``,
  ``below``, ``hereof``);
* a table whose first row has one cell, read as a paragraph.

Every case is a constructed input.  None occurs in the 2,615 publisher
paragraph ids of 7 CFR part 273 (2,212 exact, 402 refused, 0 mismatches) or
in the 45 Arizona targets.  The resolver prefers a publisher-confirmed corpus
paragraph row where one exists, as for 7 CFR part 273, so the slicer is the
fallback only for sections without such rows.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property, lru_cache

__all__ = [
    "CfrBlockOutline",
    "CfrBlockSliceRefusal",
    "CfrNoBlockReading",
    "bound_paragraph_row_slice",
    "cfr_block_outline",
    "cfr_block_path_span",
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
# A run-in child follows its parent's heading on the same line.  Any
# designation that does not follow a letter, a digit or another designation
# may be one, whatever ends the heading (``.``, ``:``, ``?``, ``!``, ``;``,
# a dash, a closing quotation mark or bracket, or nothing, with or without
# a space); every candidate is only an alternative reading.  A designation
# right after another one (``(b)(1)``) continues a chain, and a newline
# starts a table row or a printed list line, which eCFR does not publish as
# a paragraph.
_RUN_IN_LEAD = re.compile(r"(?<![\w)\]\n])(?=\[?\()")
# An inline designation after a sentence or list boundary could be a
# flattened sibling (``... text. (b) Heading.``, ``...; (ii) Funds``,
# ``... report? (b)``): any sentence-final punctuation, closing marks after
# it, or a dash.
_INLINE_SIBLING = re.compile(
    r"(?:[.;:?!][”\"’'»›)\]]*"
    + _SP
    + r"+|[—–]"
    + _SP
    + r"*|"
    + _SP
    + r"-{1,2}"
    + _SP
    + r"*)(?:(?:and|or)"
    + _SP
    + r"+)?"
    r"(?P<marker>\[?\((?P<token>[A-Za-z0-9]{1,8})\))(?=[\s(\[—]|\Z)"
)
_TABLE_CELL = re.compile(r"\s\|\s")
# Text after a block-start designation that continues a cross-reference.
_REFERENCE_CONTINUATION = re.compile(
    r"\s*(?:[,;)\]]|(?:of|through|and|or|to|in|under|and/or)\b)", re.IGNORECASE
)
# A continuation that reads as a cross-reference whatever the previous block
# ends with: punctuation or a dash (``(b), (c)``, ``(b)–(d)``), a continuation word that is not in sentence case
# (``(b) and (c)``, ``(c) OF THIS SECTION``), a continuation word followed by
# another designation (``(b) And (c)``), or ``of this section``.
_STRONG_CONTINUATION = re.compile(
    r"\s*(?:[,;)\]—–-]|(?P<word>of|through|and|or|to|in|under|and/or)\b"
    r"(?:"
    + _SP
    + r"*\[?\(|"
    + _SP
    + r"+(?:this|that|such)"
    + _SP
    + r"+(?:section|part|subpart|chapter|title|paragraph|subparagraph)\b|"
    + _SP
    + r"*§)?)",
    re.IGNORECASE,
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
# Open-paragraph stacks before one block, and edges in the whole graph.
_MAX_STATES = 2_000
_MAX_EDGES = 200_000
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
    ordered_rows: bool = False


@dataclass(frozen=True)
class _Edge:
    """One way to read a block from one stack of open paragraphs."""

    target: int
    # Nodes opened by the block, in order (the chain, then run-in children).
    nodes: tuple[_Node, ...]
    # (offset, level) of an inline designation that reads as the next sibling
    # of an open paragraph at ``level``.
    inline: tuple[tuple[int, int], ...]
    cost: int


@dataclass(frozen=True)
class CfrBlockOutline:
    """Every complete reading of a section body, as a layered graph.

    ``layers[i][s]`` holds the edges that leave stack ``s`` before block
    ``i``; only edges on a complete reading are kept.  A reading is a path
    from the empty stack before the first block to any stack after the last
    one, so the graph holds every complete reading with any number of
    printed defects (invariant I2) without listing them one by one.
    """

    layers: tuple[tuple[tuple[_Edge, ...], ...], ...]
    # Paths that unlabeled text, a quotation open across a block boundary or
    # an untaken run-in candidate leaves unproven in some complete reading.
    shadows: frozenset[tuple[str, ...]]
    # Number of complete readings.
    reading_count: int
    limit: int

    @cached_property
    def creations(self) -> dict[tuple[str, ...], tuple[tuple[int, int, int], ...]]:
        """Per path: ``(layer, state, edge)`` of every edge that opens it."""

        found: dict[tuple[str, ...], list[tuple[int, int, int]]] = {}
        for layer, states in enumerate(self.layers):
            for state, edges in enumerate(states):
                for position, edge in enumerate(edges):
                    for node in edge.nodes:
                        found.setdefault(node.path, []).append((layer, state, position))
        return {path: tuple(items) for path, items in found.items()}

    @cached_property
    def openings(self) -> tuple[tuple[int, tuple[str, ...]], ...]:
        """``(offset, path)`` of each designation in a complete reading."""

        return tuple(
            sorted(
                {
                    (node.start, node.path)
                    for states in self.layers
                    for edges in states
                    for edge in edges
                    for node in edge.nodes
                }
            )
        )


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


# Quotation families: marks of one family open and close one quotation.
_QUOTE_FAMILY = {
    "“": "double",
    "”": "double",
    "„": "double",
    '"': "straight",
    "″": "straight",
    "‘": "single",
    "’": "single",
    "‚": "single",
    "'": "single",
    "′": "single",
    "«": "angle",
    "»": "angle",
    "‹": "angle",
    "›": "angle",
}
_ALWAYS_OPENS = frozenset("“„‘‚")
# Primes are never a certain closing mark.
_PRIMES = frozenset("′″")
# Characters after which a mark can open a quotation.
_OPENS_AFTER = frozenset("([{—–-/“„‘‚\"'«‹")


class _QuoteState:
    """Whether an offset may lie inside a quotation, across the whole body.

    Each family of marks keeps the set of states it may be in (open,
    closed).  A mark that only opens adds "open"; a mark that only closes
    sets "closed" when the reading is certain, and adds "closed" when the
    mark may also be a plural possessive, a prime or a foot or inch mark
    (``workers’``, ``5"``).  A mark that may open or close, a mark between spaces, and a
    guillemet (whose direction depends on the language) make both states
    possible.  An offset is inside a quotation when any family may be open,
    so every quotation ambiguity counts as quoted text (invariant I1).
    """

    def __init__(self, text: str) -> None:
        self._offsets: list[int] = []
        self._open: list[bool] = []
        states = {family: frozenset({False}) for family in set(_QUOTE_FAMILY.values())}
        for index, char in enumerate(text):
            family = _QUOTE_FAMILY.get(char)
            if family is None:
                continue
            before = text[index - 1] if index else " "
            after = text[index + 1] if index + 1 < len(text) else " "
            if before.isalnum() and after.isalnum():
                # Inside a word: an apostrophe (``don’t``, ``O'Brien``).
                continue
            current = states[family]
            can_open = (before.isspace() or before in _OPENS_AFTER) and not (
                after.isspace()
            )
            can_close = not before.isspace() and not after.isalnum()
            if family == "angle":
                current = frozenset({True, False})
            elif char in _ALWAYS_OPENS:
                current = frozenset({True})
            elif can_open and not can_close:
                current = current | {True}
            elif can_close and not can_open:
                # A closing mark may also be a plural possessive
                # (``workers’``), a prime, or a foot or inch mark (``5"``).
                uncertain = (
                    char in _PRIMES
                    or (char in "’'" and before in "sS")
                    or (char in "'\"" and before.isdigit())
                )
                if not uncertain:
                    current = frozenset({False})
                elif True in current:
                    current = current | {False}
            else:
                current = frozenset({True, False})
            states[family] = current
            self._offsets.append(index)
            self._open.append(any(True in value for value in states.values()))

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


def _strong_continuation(text: str, position: int, end: int) -> bool:
    """Whether the text after a designation is a cross-reference whatever
    precedes the block (a colon does not protect ``(b) and (c) of this
    section``)."""

    match = _STRONG_CONTINUATION.match(text, position, end)
    if match is None:
        return False
    word = match.group("word")
    if word is None or match.end() > match.end("word"):
        return True
    # A sentence-case word starts a sentence (``(1) In general.``).
    return word != word.capitalize()


def _ordered_upper_rows(body: str) -> bool:
    """A header and consecutive child rows starting at (A)."""
    rows = body.split("\n")[1:]
    return len(rows) >= 2 and all(
        (marker := _MARKER.match(row))
        and _ordinal(marker["token"], "upper") == number
        and row[marker.end() :].startswith(" ")
        for number, row in enumerate(rows, 1)
    )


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
                or _strong_continuation(text, chain_end, end)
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
                    ordered_rows=_ordered_upper_rows(body),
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
    int,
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
    alternative; a quoted candidate is uncertain.  A candidate is the first
    child of the deepest open paragraph, or its second child when the first
    is absent from the printed text (a printed defect, cost 1).  A variant
    that leaves a candidate untaken records its path as a *shadow*: a block
    elsewhere that claims the same path is then not proven to be that
    paragraph.
    """

    variants: list[_Variant] = []

    def extend(stack, nodes, position, taken, shadows, cost):
        depth = len(stack)
        prefix = tuple(entry[1] for entry in stack)
        candidates: list[tuple[int, tuple[tuple[int, str], ...]]] = []
        if depth < _MAX_DEPTH:
            kind = _LEVEL_KINDS[depth]
            for lead in _RUN_IN_LEAD.finditer(text, position, end):
                chain = _chain_at(text, lead.end())
                if chain and _ordinal(chain[0][1], kind) in (1, 2):
                    candidates.append((_ordinal(chain[0][1], kind), chain))
        claimed = frozenset(prefix + (chain[0][1],) for _, chain in candidates)
        variants.append((stack, nodes, taken, shadows | claimed, cost))
        if len(variants) > _MAX_RUN_IN_VARIANTS:
            raise _WalkLimitError
        for ordinal, chain in candidates:
            new_stack, new_nodes, new_taken = stack, nodes, set(taken)
            added = ordinal - 1
            for position_in_chain, (offset, token) in enumerate(chain):
                level = len(new_stack)
                chained = (
                    _ordinal(token, _LEVEL_KINDS[level]) if level < _MAX_DEPTH else None
                )
                if chained not in (1, 2):
                    # The rest of the chain stays text in this reading.
                    break
                if position_in_chain:
                    added += chained - 1
                quoted = quotes.inside(offset)
                inherited = quoted or (new_stack[-1][2] if new_stack else False)
                new_stack = new_stack + ((chained, token, inherited),)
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
                shadows | (claimed if len(candidates) > 1 else frozenset()),
                cost + added,
            )

    extend(stack, (), start, frozenset(), frozenset(), 0)
    return variants


class _WalkLimitError(Exception):
    """The walk exceeded a bound."""


def _options(
    stack: tuple[tuple[int, str, bool], ...], token: str
) -> list[tuple[int, int, int]]:
    """``(level, ordinal, defect)`` readings of a block-start ``token``.

    Ordinary readings: the first child of the deepest open paragraph or the
    next sibling of an open paragraph.  Printed defects cost 1: a missing
    first child (``(ii)`` with no ``(i)``), a repeated designation (read
    either as printed or as a misprint of the next designation), and an
    unprinted intermediate paragraph (``(h)`` then ``(i)`` read as the Roman
    child of an omitted ``(h)(1)``; level ``depth + 1``).  Every reading is
    kept whatever it costs (invariant I2); the cost only decides whether the
    body has a plausible reading at all.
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
    if depth < _MAX_DEPTH and _ordinal(token, _LEVEL_KINDS[depth]) == 2:
        options.append((depth, 2, 1))
    for level in range(depth):
        ordinal = _ordinal(token, _LEVEL_KINDS[level])
        if ordinal is not None and ordinal == stack[level][0]:
            # A repeated designation, or a misprint of the next one.
            options.append((level, ordinal, 1))
            options.append((level, ordinal + 1, 1))
    return options


def _inline_siblings(
    text: str,
    start: int,
    end: int,
    stack: tuple[tuple[int, str, bool], ...],
    skip: frozenset[int],
) -> tuple[tuple[int, int], ...]:
    found: list[tuple[int, int]] = []
    # A single newline alone does not establish a paragraph, but a line that
    # opens with the next Roman numeral can also read as the open item's
    # sibling. Neither reading proves the Roman item's end.
    if len(stack) > 2:
        for line in re.finditer(r"\n" + _MARKER.pattern, text[start:end]):
            if _ordinal(line["token"], "roman") == stack[2][0] + 1:
                found.append((start + line.start() + 1, 2))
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


def _transitions(
    layout: _Layout,
    text: str,
    block: _Block,
    following_block: _Block | None,
    stack: tuple[tuple[int, str, bool], ...],
    shadowed: frozenset[tuple[str, ...]],
) -> list[tuple[tuple[tuple[int, str, bool], ...], _Edge, frozenset[tuple[str, ...]]]]:
    """Every reading of ``block`` from ``stack``: ``(new_stack, edge, shadows)``.

    The edge's ``target`` is filled in by the caller.
    """

    chain = block.chain
    if not chain:
        # Unlabeled text (flush text, a table, a note-like block that is not
        # trailing, or a paragraph whose designation was omitted, at any
        # depth) can shift how every later designation reads up to the next
        # top-level paragraph. An ordered table under a Roman item can
        # belong to that item or its ancestors. If the next block uniquely
        # advances the outer letter, only the open child stays unproven.
        open_path = tuple(entry[1] for entry in stack)[:1]
        if (
            len(stack) == 3
            and block.ordered_rows
            and not block.structured
            and not block.quoted
            and following_block
            and following_block.chain
            and not following_block.uncertain
            and _options(stack, following_block.chain[0][1])
            == [(0, stack[0][0] + 1, 0)]
        ):
            open_path = open_path + (stack[1][1],)
        return [
            (
                stack,
                _Edge(0, (), (), 0),
                frozenset({open_path}) if open_path else frozenset(),
            )
        ]
    found: list[
        tuple[tuple[tuple[int, str, bool], ...], _Edge, frozenset[tuple[str, ...]]]
    ] = []
    shadows: frozenset[tuple[str, ...]] = frozenset()
    if block.quoted and stack:
        # A quotation open across a block boundary: the open top-level
        # paragraph is not in the strict form.
        shadows = frozenset({(stack[0][1],)})
    if block.uncertain:
        # The designation may be text that continues the open paragraph.
        found.append((stack, _Edge(0, (), (), 0), shadows))
    first_offset, first_token = chain[0]
    for level, ordinal, cost in dict.fromkeys(_options(stack, first_token)):
        if level > len(stack):
            # An unprinted intermediate paragraph: everything below it is
            # uncertain.
            base = stack + ((1, _FIRST_TOKEN[_LEVEL_KINDS[len(stack)]], True),)
            if tuple(entry[1] for entry in base) in shadowed:
                # The parent's block prints that designation as a run-in
                # candidate; the run-in readings already cover it.
                continue
        else:
            base = stack[:level]
        # A repeated designation may instead be a misprint of the next one,
        # so the path of the paragraph it opens, and of everything below it,
        # is not proven; nor is the end of a span that it closes.
        misprint = cost > 0 and level < len(stack)
        inherited = (
            block.suspect or misprint or (base[level - 1][2] if level else False)
        )
        new_stack = base + ((ordinal, first_token, inherited),)
        nodes = [
            _Node(
                path=tuple(entry[1] for entry in new_stack),
                start=first_offset,
                level=level,
                uncertain=inherited,
                self_uncertain=block.suspect or misprint,
            )
        ]
        valid = True
        for offset, token in chain[1:]:
            depth = len(new_stack)
            # A chained child is the first child, or the second when the
            # first is absent from the printed text (cost 1).
            chained = (
                _ordinal(token, _LEVEL_KINDS[depth]) if depth < _MAX_DEPTH else None
            )
            if chained not in (1, 2):
                valid = False
                break
            cost += chained - 1
            new_stack = new_stack + ((chained, token, inherited),)
            nodes.append(
                _Node(
                    path=tuple(entry[1] for entry in new_stack),
                    start=offset,
                    level=depth,
                    uncertain=inherited,
                )
            )
        if not valid:
            continue
        for variant_stack, run_nodes, skip, run_shadows, run_cost in _run_in_variants(
            text, layout.quotes, chain[-1][0] + 1, block.end, new_stack
        ):
            inline = _inline_siblings(
                text, chain[-1][0] + 1, block.end, variant_stack, skip
            )
            found.append(
                (
                    variant_stack,
                    _Edge(0, tuple(nodes) + run_nodes, inline, cost + run_cost),
                    shadows | run_shadows,
                )
            )
    return found


def cfr_block_outline(text: str, row: tuple[str, ...] = ()) -> CfrBlockOutline:
    """Return the block outline of ``text``; refusals are cached as well.

    ``row`` is the paragraph that ``text`` prints (``("j", "4")``), empty for
    a whole section.  Its parents count as open before the first block.
    """

    outcome = _cached_outline(text, row)
    if isinstance(outcome, CfrBlockSliceRefusal):
        raise type(outcome)(*outcome.args)
    return outcome


@lru_cache(maxsize=16)
def _cached_outline(
    text: str, row: tuple[str, ...]
) -> CfrBlockOutline | CfrBlockSliceRefusal:
    try:
        return _build_outline(text, row)
    except CfrBlockSliceRefusal as exc:
        return exc


def _row_start(
    row: tuple[str, ...], chain: tuple[tuple[int, str], ...]
) -> tuple[tuple[tuple[int, str, bool], ...], tuple[str, ...]]:
    """The open paragraphs before a row's first block, and the path it opens.

    The first block prints the row's own designation (``(4) ...`` for
    ``j/4``), or parents and own designation (``(j)(4) ...``).  Otherwise the
    row leaves its designation out, and the block opens a child of it (empty
    path: any reading).
    """

    if len(row) > _MAX_DEPTH:
        raise CfrNoBlockReading("paragraph row is deeper than the CFR levels")
    stack = []
    for token, kind in zip(row, _LEVEL_KINDS, strict=False):
        ordinal = _ordinal(token, kind)
        if ordinal is None:
            raise CfrNoBlockReading(f"({token}) is no CFR designation at its level")
        stack.append((ordinal, token, False))
    tokens = tuple(token for _, token in chain)
    for depth in range(len(row) - 1, -1, -1):
        if tokens[: len(row) - depth] == row[depth:]:
            ordinal, token, _ = stack[depth]
            # The previous sibling is open, so the designation follows it.
            previous = [(ordinal - 1, f"before {token}", False)] if ordinal > 1 else []
            return tuple(stack[:depth] + previous), row[: depth + 1]
    return tuple(stack), ()


def _build_outline(text: str, row: tuple[str, ...] = ()) -> CfrBlockOutline:
    """Return the graph of every complete block reading of ``text``.

    Invariant I2: every complete reading counts, whatever its number of
    printed defects, so no correct reading is discarded for needing more
    defects than another.  A body with no designated block, with no
    complete reading, or whose cheapest reading needs more than
    ``_MAX_DEFECTS`` printed defects raises :class:`CfrNoBlockReading`;
    one that exceeds the graph bounds raises :class:`CfrBlockSliceRefusal`.
    """

    layout = _layout(text)
    blocks = layout.blocks
    if not any(block.chain for block in blocks):
        raise CfrNoBlockReading("section body has no designated block")
    too_many = CfrBlockSliceRefusal(
        "section body has too many block readings to prove a span"
    )
    # A state is the stack of open paragraphs and the shadowed paths that can
    # still change a later reading.
    _State = tuple[tuple[tuple[int, str, bool], ...], frozenset[tuple[str, ...]]]
    open_parents, opened = _row_start(row, blocks[0].chain)
    stacks: list[list[_State]] = [[(open_parents, frozenset())]]
    raw: list[list[list[tuple[_Edge, frozenset[tuple[str, ...]]]]]] = []
    edge_count = 0
    for index_in_body, block in enumerate(blocks):
        successor = (
            blocks[index_in_body + 1] if index_in_body + 1 < len(blocks) else None
        )
        index: dict[_State, int] = {}
        following: list[_State] = []
        layer: list[list[tuple[_Edge, frozenset[tuple[str, ...]]]]] = []
        for stack, shadowed in stacks[-1]:
            try:
                readings = _transitions(layout, text, block, successor, stack, shadowed)
            except _WalkLimitError:
                raise too_many from None
            if opened and index_in_body == 0:
                readings = [
                    reading
                    for reading in readings
                    if reading[1].nodes and reading[1].nodes[0].path == opened
                ]
            edges = []
            for new_stack, edge, shadows in readings:
                # Only a shadow of the first child of the deepest open
                # paragraph can still matter (it stops an unprinted
                # intermediate reading); dropping the rest only adds readings.
                path = tuple(entry[1] for entry in new_stack)
                state = (
                    new_stack,
                    frozenset(
                        item
                        for item in shadowed | shadows
                        if len(item) == len(path) + 1 and item[:-1] == path
                    ),
                )
                target = index.get(state)
                if target is None:
                    target = index[state] = len(following)
                    following.append(state)
                edges.append(
                    (_Edge(target, edge.nodes, edge.inline, edge.cost), shadows)
                )
            layer.append(edges)
            edge_count += len(edges)
        if edge_count > _MAX_EDGES or len(following) > _MAX_STATES:
            raise too_many
        raw.append(layer)
        stacks.append(following)
    # Keep only edges on a complete reading; count readings and the cheapest
    # cost to finish from each state.
    finish = [1] * len(stacks[-1])
    cheapest = [0] * len(stacks[-1])
    kept_raw: list[list[list[tuple[_Edge, frozenset[tuple[str, ...]]]]]] = []
    for layer in reversed(raw):
        counts: list[int] = []
        costs: list[int] = []
        kept_layer: list[list[tuple[_Edge, frozenset[tuple[str, ...]]]]] = []
        for edges in layer:
            kept = [item for item in edges if finish[item[0].target]]
            counts.append(sum(finish[edge.target] for edge, _ in kept))
            costs.append(
                min((edge.cost + cheapest[edge.target] for edge, _ in kept), default=0)
            )
            kept_layer.append(kept)
        kept_raw.append(kept_layer)
        finish, cheapest = counts, costs
    kept_raw.reverse()
    if not finish[0]:
        raise CfrNoBlockReading("no complete block reading")
    if cheapest[0] > _MAX_DEFECTS:
        raise CfrNoBlockReading(
            f"no complete block reading with at most {_MAX_DEFECTS} printed defects"
        )
    # Shadows of the edges on a complete reading (every state the start
    # reaches through kept edges is on one).
    shadows: set[tuple[str, ...]] = set()
    reached = {0}
    for layer in kept_raw:
        following_states: set[int] = set()
        for state in reached:
            for edge, extra in layer[state]:
                following_states.add(edge.target)
                shadows |= extra
        reached = following_states
    layers = tuple(
        tuple(tuple(edge for edge, _ in edges) for edges in layer) for layer in kept_raw
    )
    return CfrBlockOutline(
        layers=layers,
        shadows=frozenset(shadows),
        reading_count=finish[0],
        limit=layout.limit,
    )


# Invariant I4: no wording proves that a note-like block after the last
# paragraph is publisher apparatus and not text that the paragraph
# introduces (``... reproduce the text below.``), so a span that would end
# where the trailing notes are cut is refused.
_NOTE_END_REFUSAL = (
    "ends where trailing note-like text is cut; that text may belong to it"
)


def check_old_walk_slice(text: str, sliced: str) -> None:
    """Apply the block rules to a span that the older walk returned.

    Invariant I3: the span must occur once before the trailing notes, start
    at a certain block-start designation, end at a certain block-start
    designation or at the end of a body without trailing notes (I4), not
    end in unlabeled text, and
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
    if following_start >= len(body) and layout.limit < len(text):
        raise CfrBlockSliceRefusal(f"older-walk span {_NOTE_END_REFUSAL}")


def _agreed_span(
    text: str, outline: CfrBlockOutline, fragments: tuple[str, ...]
) -> tuple[int, int] | None:
    """The stripped span that every complete reading gives ``fragments``.

    ``None`` when readings differ or none opens the path.  Unlike
    :func:`slice_cfr_block_path` it also counts an end at an uncertain or an
    inline designation, and it does not ask whether the span is proven.
    """

    agreed: tuple[int, int] | None = None
    layers = outline.layers
    seen: set[tuple[int, int, int]] = set()
    for layer_index, state, position in outline.creations.get(fragments, ()):
        edge = layers[layer_index][state][position]
        node = next(node for node in edge.nodes if node.path == fragments)
        pending = [(layer_index + 1, edge)]
        while pending:
            depth, taken = pending.pop()
            ends = [offset for offset, level in taken.inline if level <= node.level]
            if (node.start, depth, taken.target) not in seen:
                seen.add((node.start, depth, taken.target))
                if depth == len(layers):
                    ends.append(outline.limit)
                else:
                    for later in layers[depth][taken.target]:
                        boundary = next(
                            (item for item in later.nodes if item.level <= node.level),
                            None,
                        )
                        if boundary is None:
                            pending.append((depth + 1, later))
                        else:
                            ends.append(boundary.start)
            for end in ends:
                span = _stripped(text, node.start, end)
                if agreed is None:
                    agreed = span
                elif span != agreed:
                    return None
    return agreed


def _stripped(text: str, start: int, end: int) -> tuple[int, int]:
    body = text[start:end]
    return start + len(body) - len(body.lstrip()), start + len(body.rstrip())


def bound_paragraph_row_slice(
    text: str,
    row: tuple[str, ...],
    fragments: tuple[str, ...],
    span: tuple[int, int],
) -> str:
    """Bound the older walk's ``span`` of ``fragments`` in the row of ``row``.

    The older walk can pass a designation that opens a block, and then holds
    the next paragraphs.  The block readings of the row decide.  A span that
    every reading gives stays, unless no reading is sure of its designation or a
    later block of it opens with a designation that the readings take as text
    (``(2)-(4) [Reserved]``, ``(2)Two``).  A proven span with the same start
    may shorten the walk's span.  Everything else is refused, also a proven
    span that is longer, so the result never holds more text than the walk's.

    Known limit: closing words of a parent after its last child stay in that
    child, as the readings cannot place unlabeled text.
    """

    label = "/".join(fragments)
    start, end = _stripped(text, *span)
    outline = cfr_block_outline(text, row)
    agreed = _agreed_span(text, outline, fragments)
    if agreed != (start, end):
        # Raises unless one span is proven.
        slice_cfr_block_path(text, fragments, outline=outline)
        if agreed is None or agreed[0] != start or agreed[1] > end:
            raise CfrBlockSliceRefusal(
                f"the block reading places structural marker path {label!r} at "
                "another span than the older walk"
            )
        end = agreed[1]
    if all(
        node.self_uncertain
        for layer, state, position in outline.creations[fragments]
        for node in outline.layers[layer][state][position].nodes
        if node.path == fragments
    ):
        raise CfrBlockSliceRefusal(
            f"structural marker path {label!r} rests on a designation that may be "
            "quoted, cross-reference or table text, or a misprinted repeat"
        )
    for block_start, block_end in _raw_blocks(text[start:end])[1:]:
        marker = _MARKER.match(text, start + block_start, start + block_end)
        if (
            marker is not None
            and _is_designation(marker["token"])
            and not _chain_at(text, marker.start())
        ):
            raise CfrBlockSliceRefusal(
                f"structural marker path {label!r} holds a block that opens with "
                f"({marker['token']}), which may end it"
            )
    return text[start:end]


def slice_cfr_block_path(
    text: str, fragments: tuple[str, ...], *, outline: CfrBlockOutline
) -> str:
    """Return the text of the paragraph at ``fragments`` (:func:`cfr_block_path_span`)."""

    start, end = cfr_block_path_span(text, fragments, outline=outline)
    return text[start:end]


def cfr_block_path_span(
    text: str, fragments: tuple[str, ...], *, outline: CfrBlockOutline
) -> tuple[int, int]:
    """Return the span of ``fragments`` or raise :class:`CfrBlockSliceRefusal`.

    The span must be the same in every complete reading: the path occurs
    once in each, rests on no uncertain designation, lies under no shadowed
    path, ends at no uncertain designation, and holds no inline designation
    that could end it.
    """

    label = "/".join(fragments)
    layers = outline.layers
    creations = outline.creations.get(fragments, ())
    if not creations:
        raise CfrBlockSliceRefusal(
            f"missing structural marker path {label!r} in every block reading"
        )
    # Fewest and most times a complete reading opens the path.
    fewest: list[int] = [0]
    most: list[int] = [0]
    for depth, layer in enumerate(layers):
        width = (
            len(layers[depth + 1])
            if depth + 1 < len(layers)
            else 1 + max((edge.target for edges in layer for edge in edges))
        )
        next_fewest: list[int | None] = [None] * width
        next_most: list[int | None] = [None] * width
        for state, edges in enumerate(layer):
            low, high = fewest[state], most[state]
            if low is None or high is None:
                continue
            for edge in edges:
                opened = sum(1 for node in edge.nodes if node.path == fragments)
                current_low = next_fewest[edge.target]
                current_high = next_most[edge.target]
                next_fewest[edge.target] = (
                    low + opened
                    if current_low is None
                    else min(current_low, low + opened)
                )
                next_most[edge.target] = (
                    high + opened
                    if current_high is None
                    else max(current_high, high + opened)
                )
        fewest, most = next_fewest, next_most  # type: ignore[assignment]
    final_most = max(value for value in most if value is not None)
    final_fewest = min(value for value in fewest if value is not None)
    if final_most > 1:
        raise CfrBlockSliceRefusal(
            f"structural marker path {label!r} occurs "
            f"{final_most} times in one block reading"
        )
    spans: set[tuple[int, int]] = set()
    for layer_index, state, position in creations:
        edge = layers[layer_index][state][position]
        node = next(node for node in edge.nodes if node.path == fragments)
        if node.uncertain:
            raise CfrBlockSliceRefusal(
                f"structural marker path {label!r} rests on a designation that "
                "may be quoted, cross-reference or table text, or a misprinted "
                "repeat"
            )
        for offset, level in edge.inline:
            if level <= node.level:
                raise CfrBlockSliceRefusal(
                    f"inline designation at offset {offset} could end structural "
                    f"marker path {label!r}; its end is not proven"
                )
        # Follow every complete reading from here to the end of the span.
        seen: set[tuple[int, int]] = set()
        pending = [(layer_index + 1, edge.target)]
        while pending:
            here = pending.pop()
            if here in seen:
                continue
            seen.add(here)
            depth, current = here
            if depth == len(layers):
                spans.add((node.start, outline.limit))
                continue
            for later in layers[depth][current]:
                boundary = next(
                    (item for item in later.nodes if item.level <= node.level), None
                )
                if boundary is not None:
                    if boundary.self_uncertain:
                        raise CfrBlockSliceRefusal(
                            f"the designation that would end structural marker "
                            f"path {label!r} may be quoted, cross-reference or "
                            "table text, or a misprinted repeat"
                        )
                    spans.add((node.start, boundary.start))
                    continue
                for offset, level in later.inline:
                    if level <= node.level:
                        raise CfrBlockSliceRefusal(
                            f"inline designation at offset {offset} could end "
                            f"structural marker path {label!r}; its end is not "
                            "proven"
                        )
                pending.append((depth + 1, later.target))
    if final_fewest == 0 or len(spans) > 1:
        raise CfrBlockSliceRefusal(
            f"ambiguous structural target {label!r}: "
            f"{outline.reading_count} block readings place it "
            f"{len(spans) + (1 if final_fewest == 0 else 0)} different ways"
        )
    if any(
        fragments[:depth] in outline.shadows for depth in range(1, len(fragments) + 1)
    ):
        raise CfrBlockSliceRefusal(
            f"structural marker path {label!r} is unproven: unlabeled text "
            "inside it, or an untaken run-in in its parent, may change it"
        )
    start, end = spans.pop()
    if end == outline.limit and outline.limit < len(text):
        raise CfrBlockSliceRefusal(
            f"structural marker path {label!r} {_NOTE_END_REFUSAL}"
        )
    start, end = _stripped(text, start, end)
    if start >= end:
        raise CfrBlockSliceRefusal(
            f"empty block span for structural marker path {label!r}"
        )
    return start, end
