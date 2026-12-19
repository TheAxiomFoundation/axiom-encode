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
section slicer for the branch. It adds no reading rule of its own. A branch's
text is its own text: the slice, cut where its first child starts. A branch
whose first child the slicer cannot place, and a branch the slicer refuses,
have no text.

Nothing else opens the rule: not a word in the text, and not a section-level,
statute or non-federal path.
"""

from __future__ import annotations

import functools
import re

from axiom_encode.cfr_block_outline import (
    CfrBlockSliceRefusal,
    cfr_block_outline,
    slice_cfr_block_path,
)

# us/regulation/<title>/<part>/<section>/<paragraph labels...>
_CFR_PARAGRAPH_UNIT = re.compile(
    r"us/regulation/\d+/\d+/\d+/(?P<labels>[a-z0-9]+(?:/[a-z0-9]+)*)"
)
_MAX_RUN = 60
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


@functools.lru_cache(maxsize=256)
def cfr_paragraph_unit_branch_text(
    source_text: str, corpus_citation_path: str, path: tuple[str, ...]
) -> str:
    """Return the own text of branch ``path`` (relative to the unit), else ``""``.

    ``""`` for any unit that is not a CFR paragraph unit, an empty path, a
    path label of the wrong level, and every refusal of the section slicer.
    """

    unit = _unit_context(corpus_citation_path)
    if unit is None or not path or not isinstance(source_text, str):
        return ""
    labels, context = unit
    relative = _printed(path, first_level=len(labels) + 1)
    if relative is None:
        return ""
    text = context + source_text.strip()
    full = labels + relative
    sliced = _slice(text, full)
    if not sliced:
        return ""
    try:
        outline = cfr_block_outline(text)
    except CfrBlockSliceRefusal:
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
    if any(separator in own for separator in "\n\r"):
        # A line inside the own text is text the slicer did not place: a
        # child, a flush sentence or a note on a single line break.
        return ""
    return own
