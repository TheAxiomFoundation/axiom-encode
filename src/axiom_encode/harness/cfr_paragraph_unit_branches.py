"""The own text of a branch of a CFR paragraph unit, read by the block slicer.

A CFR paragraph unit (``us/regulation/<title>/<part>/<section>/<a>/<1>/...``)
holds the text of one paragraph only: its body starts at its own marker and
holds no ancestor heading and no earlier sibling. The section slicer
(`axiom_encode.cfr_block_outline`) reads a whole section body by the CFR level
order ``(a)`` / ``(1)`` / ``(i)`` / ``(A)`` / italic ``(1)`` / italic ``(i)``
and refuses every uncertain case (a designation that may be a cross-reference,
table or quotation text, a repeated designation, an inline designation that
could end a span, unlabeled text, more than one reading).

The unit's citation path proves what the body omits: the paragraph's
ancestors and its position among its siblings. This module prints that proof
in front of the body as empty paragraphs (each earlier sibling as
``(x) [Reserved]``, each ancestor glued to the next level) and asks the
section slicer for the branch. A branch's text is its own text: the slice,
cut where its first child starts.

The slicer documents shapes for which it can return a wrong span (its "Known
limits"). Its callers elsewhere prefer publisher paragraph rows; this
fallback has none, so it refuses a whole body that has one of those shapes or
anything that the slicer reads loosely:

* a body that only a reading with a printed defect (an omitted or absent
  paragraph) reads;
* a designation in running text after ``.``, ``:``, ``;``, ``?`` or ``!``
  and a space, or after a dash, that is not a
  first label ``(1)``, ``(i)`` or ``(A)`` (a run-in that starts at a later
  child, an inline sibling, or a cross-reference that cannot be told apart);
* a quotation mark of any of the slicer's quotation families outside a word
  (a mark between two letters or digits is an apostrophe), or a table cell
  delimiter ``|``;
* a block that ends in a colon and is not followed by a block that starts
  with a first label ``(1)``, ``(i)`` or ``(A)`` (or is the last block);
* a parenthetical word glued to a designation (``Reports (annual)(1)``);
* a line break other than a newline (``\\r``, a form feed, ``\\u2028``...).

These also have no text: a branch the slicer refuses; a branch with
descendants whose first child the slicer does not place; and own text that
spans more than one line (a line the slicer did not place as a paragraph).

Nothing else opens the rule: not a word in the text, and not a section-level,
statute or non-federal path.
"""

from __future__ import annotations

import functools
import re

from axiom_encode.cfr_block_outline import (
    _QUOTE_FAMILY,
    CfrBlockSliceRefusal,
    cfr_block_outline,
    slice_cfr_block_path,
)

# us/regulation/<title>/<part>/<section>/<paragraph labels...>
_CFR_PARAGRAPH_UNIT = re.compile(
    r"us/regulation/\d+/\d+/\d+/(?P<labels>[a-z0-9]+(?:/[a-z0-9]+)*)"
)
_MAX_RUN = 60
# Every line boundary of `str.splitlines` except the newline.
_OTHER_LINE_BREAKS = frozenset("\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029")
# A table cell delimiter. The slicer marks table rows suspect itself; this
# guard is defense in depth.
_TABLE_CELL = "|"
# A parenthetical that is not a designation, glued to the next designation.
_GLUED_PARENTHETICAL = re.compile(
    r"\((?![a-z]{1,2}\)|[A-Z]{1,2}\)|\d{1,3}\)|[ivxl]+\)|[IVXL]+\))[^()\n]*\)\("
)
_LEADING_LABEL = re.compile(r"\((?P<label>[A-Za-z0-9]+)\)")
_FIRST_LABELS = frozenset({"1", "i", "A"})
_INLINE_DESIGNATION = re.compile(
    r"(?:[.:;?!][^\S\n]+|[\u2013\u2014][^\S\n]*)"
    r"\((?P<label>[a-z]{1,2}|[A-Z]{1,2}|\d{1,3}|[ivxl]+)\)"
)
_ROMAN_NUMERALS = (
    (50, "l"),
    (40, "xl"),
    (10, "x"),
    (9, "ix"),
    (5, "v"),
    (4, "iv"),
    (1, "i"),
)


def _roman(value: int) -> str:
    rendered = []
    remainder = value
    for number, numeral in _ROMAN_NUMERALS:
        count, remainder = divmod(remainder, number)
        rendered.append(numeral * count)
    return "".join(rendered)


def _render(level: int, index: int) -> str:
    """The printed label of item ``index`` (from 1) at ``level`` (1 to 6)."""

    if level in {1, 4}:
        letter = chr(ord("a") + index - 1) if index <= 26 else ""
        return letter.upper() if level == 4 else letter
    if level in {2, 5}:
        return str(index)
    if level in {3, 6}:
        return _roman(index)
    return ""


def _index(level: int, label: str) -> int | None:
    """The item number of a printed ``label`` at ``level``, else ``None``."""

    for index in range(1, _MAX_RUN + 1):
        if _render(level, index) == label:
            return index
    return None


def _printed(path: tuple[str, ...], *, first_level: int) -> tuple[str, ...] | None:
    """Print lowercased path labels from ``first_level`` on, else ``None``."""

    printed = []
    for level, label in enumerate(path, start=first_level):
        shown = label.upper() if level == 4 else label
        if _index(level, shown) is None:
            return None
        printed.append(shown)
    return tuple(printed)


def _unit_context(corpus_citation_path: str) -> tuple[tuple[str, ...], str] | None:
    """Return the unit's printed labels and the context printed before its body."""

    if not isinstance(corpus_citation_path, str):
        return None
    match = _CFR_PARAGRAPH_UNIT.fullmatch(corpus_citation_path.strip("/"))
    if match is None:
        return None
    labels = _printed(tuple(match.group("labels").split("/")), first_level=1)
    if labels is None:
        return None
    context = ""
    for level, label in enumerate(labels, start=1):
        index = _index(level, label)
        assert index is not None
        context += "".join(
            f"({_render(level, earlier)}) [Reserved]\n\n" for earlier in range(1, index)
        )
        if level < len(labels):
            context += f"({label})"
    return labels, context


def _slice(text: str, path: tuple[str, ...]) -> str:
    try:
        return slice_cfr_block_path(text, path, outline=cfr_block_outline(text))
    except CfrBlockSliceRefusal:
        return ""


def _quotation_mark_outside_a_word(body: str) -> bool:
    """Whether a mark of the slicer's quotation families stands outside a word.

    A mark between two letters or digits is an apostrophe (``don’t``); every
    other mark may open or close a quotation, or be a measurement mark.
    """

    for index, character in enumerate(body):
        if character not in _QUOTE_FAMILY:
            continue
        before = body[index - 1] if index else " "
        after = body[index + 1] if index + 1 < len(body) else " "
        if not (before.isalnum() and after.isalnum()):
            return True
    return False


def _plain_body(body: str) -> bool:
    """Whether ``body`` has none of the shapes the slicer can misread."""

    if any(character in _OTHER_LINE_BREAKS for character in body):
        return False
    if _TABLE_CELL in body or _quotation_mark_outside_a_word(body):
        return False
    if _GLUED_PARENTHETICAL.search(body):
        return False
    if any(
        match.group("label") not in _FIRST_LABELS
        for match in _INLINE_DESIGNATION.finditer(body)
    ):
        return False
    blocks = [block.strip() for block in body.split("\n\n") if block.strip()]
    for position, block in enumerate(blocks):
        if not block.endswith(":"):
            continue
        following = blocks[position + 1] if position + 1 < len(blocks) else ""
        first = _LEADING_LABEL.match(following)
        if first is None or first.group("label") not in _FIRST_LABELS:
            return False
    return True


def cfr_paragraph_unit_branch_text(
    source_text: str, corpus_citation_path: str, path: tuple[str, ...]
) -> str:
    """Return the own text of branch ``path`` (relative to the unit), else ``""``.

    ``""`` for any unit that is not a CFR paragraph unit, an empty path, a
    path label of the wrong level, a body that is not plain
    (`_plain_body`), and every refusal of the section slicer.
    """

    if not isinstance(source_text, str) or not path:
        return ""
    unit = _unit_context(corpus_citation_path)
    if unit is None:
        return ""
    labels, context = unit
    relative = _printed(path, first_level=len(labels) + 1)
    if relative is None:
        return ""
    body = source_text.strip()
    if not _plain_body(body):
        return ""
    return _own_text(context + body, labels + relative)


def _reads_without_defect(outline) -> bool:
    """Whether some complete reading of the body needs no printed defect."""

    reached = {0}
    for states in outline.layers:
        reached = {
            edge.target
            for state in reached
            if state < len(states)
            for edge in states[state]
            if edge.cost == 0
        }
        if not reached:
            return False
    return True


@functools.lru_cache(maxsize=256)
def _own_text(text: str, full: tuple[str, ...]) -> str:
    try:
        outline = cfr_block_outline(text)
    except CfrBlockSliceRefusal:
        return ""
    if not _reads_without_defect(outline):
        return ""
    sliced = _slice(text, full)
    if not sliced:
        return ""
    if any(
        len(opened) > len(full) and opened[: len(full)] == full
        for opened in outline.creations
    ):
        # The branch has descendants: its own text ends where its first child
        # starts. A first child the slicer does not place (absent, or read
        # through an omitted level) leaves the branch without text.
        child = _slice(text, full + (_render(len(full) + 1, 1),))
        cut = sliced.find(child) if child else -1
        if cut <= 0:
            return ""
        sliced = sliced[:cut]
    own = sliced.strip()
    if "\n" in own:
        # A line inside the own text is text the slicer did not place: a
        # child, a flush sentence or a note on a single line break.
        return ""
    return own
