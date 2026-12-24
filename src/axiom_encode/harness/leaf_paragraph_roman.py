"""Roman items directly under the root of a leaf CFR paragraph unit.

A leaf unit such as ``us/regulation/7/273/4/c/3`` holds the text of paragraph
(c)(3) only. Its body starts at its own marker ``(3)`` and holds no ``(c)``
heading and no sibling paragraph, so a reader that looks for an ancestor
heading or a sequence of root markers in the text finds neither. The unit's
own corpus citation path supplies what the text omits: it proves that the
body's first marker is paragraph (x)(N) of the section.

This module states one positive structural rule on that proof. In a body
whose first marker is the unit's own paragraph number, a run of line-leading
markers that opens with ``(i)`` directly after the root and continues with
``(ii)``, ``(iii)``, ... at one indent, in sequence, is the roman level of
paragraph (x)(N). Uppercase markers ``(A)``, ``(B)``, ... in sequence after
an item are that item's own children. Any other marker ends the run. A run
needs at least ``(i)`` and ``(ii)``: a lone ``(i)`` stays what the other
readers make of it. The ``(i)`` can also stand on the root's own line, after a
stop, colon or dash, when the next line marker is ``(ii)``.

Paths are relative to the unit, as the flat reader already gives ``(i)``:
a roman item is ``(label,)`` and its uppercase child is ``(label, letter)``.

Nothing else opens the rule: not a word in the text, not a section-level or
statute path, and not a body that starts at another marker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# us/regulation/<title>/<part>/<section>/<paragraph letter>/<paragraph number>
_LEAF_PARAGRAPH_UNIT = re.compile(
    r"us/regulation/(?P<title>\d+)/(?P<part>\d+)/(?P<section>\d+)/"
    r"(?P<alpha>[a-z])/(?P<paragraph>[1-9]\d*)"
)
# A CFR section citation in a rule's `source`: the canonical path, the display
# form or the section sign (whose title is the unit's).
_RULE_SOURCE_CFR_SECTION = re.compile(
    r"(?<![A-Za-z0-9_:/-])us/regulation/(?P<path_title>\d+)/(?P<path_part>\d+)/"
    r"(?P<path_section>\d+)(?![0-9A-Za-z.-])"
    r"|\b(?P<display_title>\d+)\s+C\.?\s?F\.?\s?R\.?\s*(?:§\s*)?"
    r"(?P<display_part>\d+)\.(?P<display_section>\d+)(?![0-9A-Za-z])"
    r"|(?<![§\w])§\s*(?P<sign_part>\d+)\.(?P<sign_section>\d+)(?![0-9A-Za-z])"
)
_RULE_SOURCE_OTHER_CITATION = re.compile(
    r"\b\d+\s+U\.?\s?S\.?\s?C\b|(?<![A-Za-z0-9_:/-])[a-z]{2}(?:-[a-z0-9-]+)?/"
    r"(?:statute|guidance|manual|form|legislation)/"
    r"|(?<![A-Za-z0-9_:/-])[a-z]{2}-[a-z0-9-]+/regulation/",
    flags=re.IGNORECASE,
)
_LINE_MARKER = re.compile(
    r"(?m)^(?P<indent>[ \t]*)\((?P<label>[A-Za-z0-9]+)\)(?=[ \t]|$|\(i\)[ \t])"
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
_MAX_ROMAN_ITEMS = 60


@dataclass(frozen=True)
class LeafRomanItem:
    """One roman item of the root paragraph of a leaf unit."""

    line_start: int
    marker_start: int
    marker_end: int
    label: str
    path: tuple[str, ...]


def _roman(value: int) -> str:
    rendered = []
    remainder = value
    for number, numeral in _ROMAN_NUMERALS:
        count, remainder = divmod(remainder, number)
        rendered.append(numeral * count)
    return "".join(rendered)


def leaf_paragraph_unit_chain(corpus_citation_path: str) -> tuple[str, str] | None:
    """Return ``(letter, number)`` of a leaf CFR paragraph unit, else ``None``."""

    if not isinstance(corpus_citation_path, str):
        return None
    match = _LEAF_PARAGRAPH_UNIT.fullmatch(corpus_citation_path)
    if match is None:
        return None
    return match.group("alpha"), match.group("paragraph")


_OPENER_ON_ROOT_LINE = re.compile(
    r"(?<=[.:;)\u2014\u2013-])(?P<indent>)[ \t]*\((?P<label>i)\)(?=[ \t])"
)


def _opener_on_root_line(
    text: str, markers: list[re.Match[str]], stop: int
) -> list[re.Match[str]]:
    """Return the ``(i)`` of ``(1) Income includes: (i) Wages.`` before a ``(ii)`` line.

    Two candidates on the line prove nothing.
    """

    if len(markers) < 2 or markers[1].group("label") != "ii":
        return []
    line_end = text.find("\n", markers[0].end(), stop)
    openers = [
        opener
        for opener in _OPENER_ON_ROOT_LINE.finditer(text, markers[0].end(), line_end)
        if text[opener.start() - 1] != ")" or opener.start() == markers[0].end()
    ]
    return openers if len(openers) == 1 else []


_RULE_SOURCE_COORDINATES = r"(?:\s*\([A-Za-z0-9]+\))+"
_RULE_SOURCE_SUBSECTION_SCOPE = re.compile(
    _RULE_SOURCE_COORDINATES
    + r"(?:\s*(?:,|-|\u2013|\bthrough\b|\band\b|\bor\b)\s*(?:and\s+)?"
    + _RULE_SOURCE_COORDINATES
    + r")*\s*[.;]?\s*"
)
_RULE_SOURCE_SECTION_TOKEN = re.compile(r"(?<![\d.])\d+\.\d+(?![\d.]*\d)|§§")


def rule_source_unit_scope(rule_source: str, corpus_citation_path: str) -> str | None:
    """Return the part of ``rule_source`` after the leaf unit's own section citation.

    ``None`` unless ``rule_source`` cites the unit's own CFR section exactly
    once and cites nothing else: no other CFR section (also a bare ``P.S``
    continuation or a ``§§`` list), no statute, other document or
    non-federal regulation, and only subsection coordinates (with ranges or
    lists of them) follow the citation. The scope chains of the rule are read from the
    returned text only, so no coordinate of another citation can widen them.
    """

    match = _LEAF_PARAGRAPH_UNIT.fullmatch(corpus_citation_path or "")
    if match is None or not isinstance(rule_source, str):
        return None
    if _RULE_SOURCE_OTHER_CITATION.search(rule_source):
        return None
    citations = list(_RULE_SOURCE_CFR_SECTION.finditer(rule_source))
    if len(citations) != 1 or not rule_source_cites_only_unit_section(
        rule_source, corpus_citation_path
    ):
        return None
    citation = citations[0]
    covered = set(range(citation.start(), citation.end()))
    for token in _RULE_SOURCE_SECTION_TOKEN.finditer(rule_source):
        if not set(range(token.start(), token.end())) <= covered:
            return None
    remainder = rule_source[citation.end() :]
    # Only subsection coordinates, and ranges or lists of them, may follow.
    if _RULE_SOURCE_SUBSECTION_SCOPE.fullmatch(remainder) is None:
        return None
    return remainder


def rule_source_cites_only_unit_section(
    rule_source: str, corpus_citation_path: str
) -> bool:
    """Whether every citation in ``rule_source`` is the leaf unit's own CFR section.

    At least one CFR section citation must name the unit's title, part and
    section, no CFR section citation may name another, and no statute, other
    document or non-federal regulation citation may stand beside it.
    """

    match = _LEAF_PARAGRAPH_UNIT.fullmatch(corpus_citation_path or "")
    if match is None or not isinstance(rule_source, str):
        return False
    unit = tuple(int(match.group(name)) for name in ("title", "part", "section"))
    if _RULE_SOURCE_OTHER_CITATION.search(rule_source):
        return False
    cited = []
    for citation in _RULE_SOURCE_CFR_SECTION.finditer(rule_source):
        groups = citation.groupdict()
        if groups["path_title"] is not None:
            cited.append(
                (
                    int(groups["path_title"]),
                    int(groups["path_part"]),
                    int(groups["path_section"]),
                )
            )
        elif groups["display_title"] is not None:
            cited.append(
                (
                    int(groups["display_title"]),
                    int(groups["display_part"]),
                    int(groups["display_section"]),
                )
            )
        else:
            cited.append(
                (unit[0], int(groups["sign_part"]), int(groups["sign_section"]))
            )
    return bool(cited) and all(identity == unit for identity in cited)


def leaf_paragraph_roman_items(
    text: str,
    corpus_citation_path: str,
    *,
    start: int = 0,
    end: int | None = None,
) -> tuple[LeafRomanItem, ...]:
    """Return the roman items of a leaf unit's root paragraph in ``text[start:end]``.

    Offsets are offsets of ``text``. The result is empty unless every part of
    the rule in the module docstring holds.
    """

    chain = leaf_paragraph_unit_chain(corpus_citation_path)
    if chain is None or not isinstance(text, str):
        return ()
    stop = len(text) if end is None else end
    markers = [
        marker
        for index, marker in enumerate(_LINE_MARKER.finditer(text, start, stop))
        # Only the root can introduce (i) without a space.
        if index == 0 or not text.startswith("(i)", marker.end())
    ]
    markers[1:1] = _opener_on_root_line(text, markers, stop)
    if len(markers) < 3:
        return ()
    root = markers[0]
    if text[start : root.start("label") - 1].strip() or root.group("label") != chain[1]:
        return ()
    items: list[LeafRomanItem] = []
    roman_count = 0
    child_count = 0
    item_indent: str | None = None
    for marker in markers[1:]:
        label = marker.group("label")
        if roman_count < _MAX_ROMAN_ITEMS and label == _roman(roman_count + 1):
            if item_indent is not None and marker.group("indent") != item_indent:
                break
            item_indent = marker.group("indent")
            roman_count += 1
            child_count = 0
            path: tuple[str, ...] = (label,)
        elif (
            roman_count
            and child_count < 26
            and label == chr(ord("A") + child_count)
            and item_indent is not None
            and len(marker.group("indent").expandtabs(2))
            >= len(item_indent.expandtabs(2))
        ):
            child_count += 1
            path = (_roman(roman_count), label.lower())
        else:
            break
        items.append(
            LeafRomanItem(
                marker.start(),
                marker.start("label") - 1,
                marker.end("label") + 1,
                label,
                path,
            )
        )
    return tuple(items) if roman_count >= 2 else ()
