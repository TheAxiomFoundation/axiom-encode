"""The paragraph designators of a CFR paragraph unit, read by their grammar.

A CFR section numbers its paragraphs at six levels, in a fixed order:
``(a)``, ``(1)``, ``(i)``, ``(A)``, then an italic ``(1)`` and an italic
``(i)``. The corpus citation path of a paragraph unit
(``us/regulation/<title>/<part>/<section>/<a>/<1>/...``) names the level and
the label of the unit's own paragraph, so the body that starts with that
marker has only deeper levels below it.

This module states one positive structural rule on that proof. Every marker
in a marker position of the body must take exactly one place in the outline:
the next label of an open level below the root, or the first label of the
level directly below the deepest open one. A run starts at its first label
and never skips a label. A marker position is the start of a line, a marker
glued to the marker before it (``(ii)(A)``, ``(3)(i)``), or a first label
(``(1)``, ``(i)``, ``(A)``) after ``.``, ``:`` or a dash on a line, when the
outline cannot be read without it.

The reader returns nothing when any marker has no place, or more than one
place (an italic ``(2)`` that can also continue a plain ``(2)``; a label
that can continue the root's own level, as a sibling of the unit, as well
as open a child), when a marker continues the root's own level, when a
non-empty line does not start with a marker (unlabeled text, a note, an
example or a table row), or when the body does not start with the unit's
own marker. Paths are relative to the
unit, as the other readers give them: the root has no branch, a child is
``(label,)``. Each branch holds its own text only, up to the next marker.

Nothing else opens the rule: not a word in the text, and not a section-level,
statute or non-federal path.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

# us/regulation/<title>/<part>/<section>/<paragraph labels...>
_CFR_PARAGRAPH_UNIT = re.compile(
    r"us/regulation/\d+/\d+/\d+/(?P<labels>[a-z0-9]+(?:/[a-z0-9]+)*)"
)
_DEEPEST_LEVEL = 6
_MAX_RUN = 60
_LINE_CHAIN = re.compile(r"(?m)^[ \t]*(?P<chain>(?:\([A-Za-z0-9]+\))+)(?=[ \t]|$)")
_CHAIN_MARKER = re.compile(r"\((?P<label>[A-Za-z0-9]+)\)")
# A first label after the end of a heading or chapeau on the same line.
_INLINE_FIRST = re.compile(
    "(?<=[.:\u2014])" r"[ \t]+(?P<marker>\((?P<label>1|i|A)\))(?=[ \t])"
)
_ROMAN_NUMERALS = (
    (1000, "m"),
    (900, "cm"),
    (500, "d"),
    (400, "cd"),
    (100, "c"),
    (90, "xc"),
    (50, "l"),
    (40, "xl"),
    (10, "x"),
    (9, "ix"),
    (5, "v"),
    (4, "iv"),
    (1, "i"),
)


@dataclass(frozen=True)
class CfrDesignatorBranch:
    """One paragraph below the root of a CFR paragraph unit."""

    path: tuple[str, ...]
    label: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class _Marker:
    start: int
    end: int
    label: str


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


def _unit_root(corpus_citation_path: str) -> tuple[int, int] | None:
    """Return ``(level, index)`` of the unit's own paragraph, else ``None``."""

    if not isinstance(corpus_citation_path, str):
        return None
    match = _CFR_PARAGRAPH_UNIT.fullmatch(corpus_citation_path.strip("/"))
    if match is None:
        return None
    labels = match.group("labels").split("/")
    index = None
    for level, label in enumerate(labels, start=1):
        printed = label.upper() if level == 4 else label
        index = _index(level, printed)
        if index is None:
            return None
    assert index is not None
    return len(labels), index


def _place(stack: list[tuple[int, int]], label: str) -> list[tuple[int, int, int]]:
    """Every place of ``label``: ``(stack depth kept, level, index)``.

    Depth 0 is the root: a label that continues the root's own level would be
    a sibling of the unit. It counts as a place, so that a label that could
    be either a sibling or a child has two places.
    """

    places = []
    for depth in range(len(stack)):
        level, index = stack[depth]
        if _render(level, index + 1) == label:
            places.append((depth, level, index + 1))
    level = stack[-1][0] + 1
    if level <= _DEEPEST_LEVEL and _render(level, 1) == label:
        places.append((len(stack), level, 1))
    return places


def _parse(
    markers: list[_Marker], root: tuple[int, int]
) -> list[tuple[_Marker, tuple[str, ...]]] | None:
    stack: list[tuple[int, int]] = [root]
    labels: list[str] = []
    placed = []
    for marker in markers:
        places = _place(stack, marker.label)
        if len(places) != 1 or places[0][0] == 0:
            return None
        depth, level, index = places[0]
        del stack[depth:]
        del labels[depth - 1 :]
        stack.append((level, index))
        labels.append(marker.label.lower())
        placed.append((marker, tuple(labels)))
    return placed


def _line_markers(text: str) -> tuple[list[_Marker], list[tuple[int, int]]]:
    """Line-leading markers (with glued ones) and each chain's line span."""

    markers: list[_Marker] = []
    lines: list[tuple[int, int]] = []
    for chain in _LINE_CHAIN.finditer(text):
        for marker in _CHAIN_MARKER.finditer(text, chain.start("chain"), chain.end()):
            markers.append(_Marker(marker.start(), marker.end(), marker.group("label")))
        line_end = text.find("\n", chain.end())
        lines.append((chain.end(), len(text) if line_end < 0 else line_end))
    return markers, lines


@functools.lru_cache(maxsize=256)
def cfr_designator_branches(
    text: str, corpus_citation_path: str
) -> tuple[CfrDesignatorBranch, ...]:
    """Return the paragraphs below the root of a CFR paragraph unit.

    The result is empty unless every part of the rule in the module docstring
    holds. Offsets are offsets of ``text``.
    """

    root = _unit_root(corpus_citation_path)
    if root is None or not isinstance(text, str):
        return ()
    if any(
        line.strip() and _LINE_CHAIN.match(line) is None for line in text.splitlines()
    ):
        # Unlabeled text (a flush sentence, a note, an example, a table row)
        # has no place in the outline and would widen the branch before it.
        return ()
    markers, lines = _line_markers(text)
    if not markers:
        return ()
    if markers[0].label != _render(*root):
        return ()
    body = markers[1:]
    inline: list[_Marker] = []
    for line_start, line_end in lines:
        found = list(_INLINE_FIRST.finditer(text, line_start, line_end))
        if len(found) == 1:
            marker = found[0]
            inline.append(
                _Marker(
                    marker.start("marker"), marker.end("marker"), marker.group("label")
                )
            )
    placed = _parse(body, root)
    if placed is None and inline:
        # Each inline first label must be needed: without it the outline has
        # no reading.
        with_inline = sorted([*body, *inline], key=lambda marker: marker.start)
        placed = _parse(with_inline, root)
        if placed is not None and any(
            _parse([item for item in with_inline if item is not marker], root)
            is not None
            for marker in inline
        ):
            placed = None
    if not placed:
        return ()
    branches = []
    for position, (marker, path) in enumerate(placed):
        end = placed[position + 1][0].start if position + 1 < len(placed) else len(text)
        branches.append(
            CfrDesignatorBranch(
                path,
                f"({marker.label})",
                marker.start,
                end,
                text[marker.start : end].strip(),
            )
        )
    return tuple(branches)
