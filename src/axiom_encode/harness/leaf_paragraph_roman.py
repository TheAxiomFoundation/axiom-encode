"""Roman items directly under the root of a leaf CFR paragraph or U.S. Code unit.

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

Nothing else opens the rule for a regulation: not a word in the text, not a
section-level path, and not a body that starts at another marker.

A U.S. Code unit opens the same rule by its depth. The Code's levels are
subsection (a), paragraph (1), subparagraph (A), clause (i), subclause (I),
item (aa) and subitem (AA). So the list directly under
``us/statute/20/9999/z/1/E`` can only be clauses and the list under
``.../z/1/E/i`` only subclauses. The address must give those levels in that
order. A section whose paragraphs stand directly under it has no subsection, as
in ``us/statute/38/101/4/B/i``: a number there is never a subsection, so that
address proves the same levels. Any other address opens nothing. Three things differ
from a regulation:

- The body need not hold the unit's own marker, because the stored text of a
  Code unit leaves it out. It may open with it.
- Labels of the next level belong to the item before them, down to (AA). A
  separate unlabelled line between that item and its first label may belong to
  the unit instead, as in a second list after flush text, so it proves nothing.
- Every label that leads a line must take its place: the first or the next of
  exactly one level, at the indent of its list, in a list of two or more. One
  that does not (skipped, repeated, attached as ``(ii)(I)``, bracketed) proves
  the reading wrong or partial, so the whole unit keeps the other readers'
  reading.

A subsection or a paragraph of the Code opens it one or two levels higher, where a
clause of it has subclauses (``us_code_upper_unit_items``). The list of
``us/statute/20/9999/z`` can only be paragraphs, and that of ``.../z/1`` only
subparagraphs. The other readers take a capital for a letter, so they put a subclause
(I) beside the subparagraphs.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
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
# The stored rows write a dashed section with an en dash, as in 1395w–4.
# us/statute/<title>/<section>[/<subsection>]/<paragraph>/<subparagraph>[/<clause>]
_US_CODE_UNIT = re.compile(
    r"us/statute/(?P<title>\d+)/(?P<section>\d[0-9A-Za-z\u2013-]*)/"
    r"(?:(?P<subsection>(?P<letter>[a-z])(?P=letter){0,2})/)?"
    r"(?P<paragraph>[1-9]\d*)/"
    r"(?P<subparagraph>(?P<capital>[A-Z])(?P=capital)?)(?:/(?P<clause>[ivxl]+))?"
)
# The units above those: us/statute/<title>/<section>/<subsection>[/<paragraph>], or a
# paragraph that stands directly under its section.
_US_CODE_UPPER_UNIT = re.compile(
    r"us/statute/\d+/\d[0-9A-Za-z\u2013-]*/"
    r"(?:(?P<subsection>(?P<letter>[a-z])(?P=letter){0,2})(?:/(?P<paragraph>[1-9]\d*))?"
    r"|(?P<alone>[1-9]\d*))"
)
# Any label that leads a line, with whatever follows it.
_US_CODE_LINE_LABEL = re.compile(
    r"(?m)^(?P<indent>[^\S\r\n]*)(?P<open>\[?)\((?P<label>[A-Za-z0-9]+)\)(?P<plain>(?=\s|\Z))?"
)
# A cross-reference that wrapped onto a new line, as in "clause" / "(iii) of
# subparagraph (D)": the words after the label, or those before it.
_REFERENCE_AFTER_LABEL = re.compile(
    r"\s+(?:of\s+(?:(?:this|such|the)\s+)?(?:sub)?(?:section|paragraph|clause|title)\b"
    r"|(?:and|or|to|through)\s+\()"
)
_REFERENCE_BEFORE_LABEL = re.compile(
    r"\b(?:(?:sub)?(?:section|paragraph|clause)s?|under)\s*\Z", flags=re.IGNORECASE
)
# The same for a list of labels that wrapped before its last one, as in "clause
# (i), (ii), or" / "(iii) who is not a parent".
_REFERENCE_LIST_BEFORE_LABEL = re.compile(
    r"\b(?P<this>this\s+)?(?:(?:sub)?clause|(?:sub)?item)s?\s+"
    r"(?:\([A-Za-z0-9]+\)(?:\s*,|\s+(?:and|or|to|through)\b)+\s*)*"
    r"\((?P<label>[A-Za-z0-9]+)\)(?:\s*,|\s+(?:and|or|to|through)\b)+\s*\Z",
    flags=re.IGNORECASE,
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
    """One item of the list under the root of a leaf unit.

    ``path`` is lowercase, as every branch path; ``printed`` keeps the case.
    """

    line_start: int
    marker_start: int
    marker_end: int
    label: str
    path: tuple[str, ...]
    printed: tuple[str, ...]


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


def _clause(ordinal: int) -> str:
    return _roman(ordinal) if ordinal <= _MAX_ROMAN_ITEMS else ""


def _subclause(ordinal: int) -> str:
    return _clause(ordinal).upper()


def _capital(ordinal: int) -> str:
    return chr(ord("A") + ordinal - 1) if ordinal <= 26 else ""


def _number(ordinal: int) -> str:
    return str(ordinal)


def _item(ordinal: int) -> str:
    return _capital(ordinal).lower() * 2


def _subitem(ordinal: int) -> str:
    return _capital(ordinal) * 2


# The label of the n-th entry of each level, from the unit's own list down.
_Levels = tuple[Callable[[int], str], ...]
_CFR_LEVELS: _Levels = (_clause, _capital)
_US_CODE_LEVELS: _Levels = (_clause, _subclause, _item, _subitem)


def us_code_unit_chain(corpus_citation_path: str) -> tuple[str, ...] | None:
    """Return the levels of a U.S. Code unit whose own list is roman, or ``None``.

    ``("z", "1", "E")`` for a subparagraph, whose list is clauses, and
    ``("z", "1", "E", "i")`` for a clause, whose list is subclauses. The first
    level is absent when the section has no subsections: ``("4", "B")``.
    """

    if not isinstance(corpus_citation_path, str):
        return None
    match = _US_CODE_UNIT.fullmatch(corpus_citation_path)
    if match is None:
        return None
    clause = match.group("clause")
    if clause is not None and clause not in map(
        _clause, range(1, _MAX_ROMAN_ITEMS + 1)
    ):
        return None
    levels = match.group("subsection", "paragraph", "subparagraph", "clause")
    return tuple(level for level in levels if level is not None)


def _us_code_clause_depth(chain: tuple[str, ...]) -> int:
    """Return the place of the clause: 3 in ``(z)(1)(E)(i)``, 2 in ``(4)(B)(i)``."""

    return 2 if chain[0].isdigit() else 3


def rule_source_us_code_chains(
    rule_source: str, corpus_citation_path: str
) -> tuple[tuple[str, ...], ...]:
    """Return the level chains that ``rule_source`` cites in the unit's section.

    Empty unless the whole of ``rule_source`` is one U.S.C. citation of that
    section, such as ``20 U.S.C. 9999(z)(1)(E)(ii)``. A list or range may
    follow a citation of an item of the unit's own list, as in ``(E)(i), (ii)``
    or ``(E)(i)-(iii)``. Chains are lowercase, as the repair hint writes them. A
    capital where a clause belongs, or a list that mixes cases, names no level.
    """

    unit = _US_CODE_UNIT.fullmatch(corpus_citation_path or "")
    unit_chain = us_code_unit_chain(corpus_citation_path)
    if unit is None or unit_chain is None or not isinstance(rule_source, str):
        return ()
    # The repair hint writes the section with a hyphen, whatever the row has.
    section = "[-\u2013]".join(
        re.escape(part) for part in re.split(r"[-\u2013]", unit.group("section"))
    )
    citation = re.fullmatch(
        rf"\s*{unit.group('title')}\s+U\.?\s?S\.?\s?C\.?\s*(?:§\s*)?"
        rf"{section}\s*"
        rf"(?P<levels>{_RULE_SOURCE_SUBSECTION_SCOPE.pattern})",
        rule_source,
    )
    if citation is None:
        return ()
    levels = citation.group("levels")
    printed = re.findall(r"\(([A-Za-z0-9]+)\)", levels)
    clause_at = _us_code_clause_depth(unit_chain)
    if printed[clause_at : clause_at + 1] != [
        label.lower() for label in printed[clause_at : clause_at + 1]
    ]:
        return ()
    levels = levels.lower()
    first = re.match(_RULE_SOURCE_COORDINATES, levels)
    assert first is not None
    chain = tuple(re.findall(r"\(([a-z0-9]+)\)", first.group()))
    rest = levels[first.end() :]
    if len({label.isupper() for label in printed[len(chain) - 1 :]}) > 1:
        return ()
    chains = [chain]
    order = [_clause(ordinal) for ordinal in range(1, _MAX_ROMAN_ITEMS + 1)]
    for gap, following in re.findall(rf"([^()]*)({_RULE_SOURCE_COORDINATES})", rest):
        labels = re.findall(r"\(([a-z0-9]+)\)", following)
        previous = chains[-1][-1]
        if (
            len(chain) != len(unit_chain) + 1
            or len(labels) != 1
            or labels[0] not in order
            or previous not in order
        ):
            return ()
        ordinal = order.index(labels[0])
        if re.search(r"-|\u2013|through", gap):
            opened = order.index(previous) + 1
            if ordinal < opened:
                return ()
        else:
            opened = ordinal
        chains.extend((*chain[:-1], x) for x in order[opened : ordinal + 1])
    return tuple(chains)


def _width(marker: re.Match[str]) -> int:
    return len(marker.group("indent").expandtabs(2))


def _read_run(
    markers: Iterable[re.Match[str]], levels: _Levels, *, whole: bool
) -> tuple[LeafRomanItem, ...]:
    """Read the run of ``markers`` that starts with the first label of ``levels``.

    A marker that does not take its place ends the run. With ``whole`` it
    refuses the run instead, as does a list of one entry.
    """

    items: list[LeafRomanItem] = []
    # The open entry of each level: its marker, its label and its ordinal.
    active: list[tuple[re.Match[str], str, int]] = []
    sizes: Counter[tuple[str, ...]] = Counter()
    for marker in markers:
        label = marker.group("label")
        places = [
            (depth, ordinal)
            for depth, level in enumerate(levels[: len(active) + 1])
            if label
            == level(ordinal := active[depth][2] + 1 if depth < len(active) else 1)
        ]
        placed = len(places) == 1
        if placed:
            depth, ordinal = places[0]
            if depth < len(active) and (whole or depth == 0):
                placed = marker.group("indent") == active[depth][0].group("indent")
            if whole and depth and depth == len(active):
                # The list opens on the line after its item's own.
                lead = marker.string[active[-1][0].end() : marker.start()]
                placed = "\n" not in lead.strip()
            if depth:
                placed = placed and _width(marker) >= _width(active[depth - 1][0])
        if not placed:
            if whole:
                return ()
            break
        active[depth:] = [(marker, label, ordinal)]
        printed = tuple(entry[1] for entry in active)
        path = tuple(part.lower() for part in printed)
        sizes[path[:-1]] += 1
        items.append(
            LeafRomanItem(
                marker.start(),
                marker.start("label") - 1,
                marker.end("label") + 1,
                label,
                path,
                printed,
            )
        )
    if sizes[()] < 2 or (whole and min(sizes.values()) < 2):
        return ()
    return tuple(items)


def us_code_upper_unit_items(
    text: str, corpus_citation_path: str
) -> tuple[LeafRomanItem, ...]:
    """Return every item of a U.S. Code subsection or paragraph, or nothing.

    The address proves the level of the unit's own list: ``us/statute/20/9999/z`` can
    only list paragraphs, and ``.../z/1`` only subparagraphs. The rule for the lower units
    holds from there down, so every label that leads a line takes its place or the result
    is empty. It is empty too unless a clause has subclauses, which is where a reader that
    knows no subclauses goes wrong.
    """

    match = _US_CODE_UPPER_UNIT.fullmatch(corpus_citation_path)
    if match is None:
        return ()
    paragraph = match.group("paragraph") or match.group("alone")
    levels = (_capital, *_US_CODE_LEVELS)
    items = _us_code_unit_items(
        text,
        paragraph or match.group("subsection"),
        levels if paragraph else (_number, *levels),
        0,
        len(text),
    )
    subclause = 3 if paragraph else 4
    return items if any(len(item.path) == subclause for item in items) else ()


def _us_code_unit_items(
    text: str, own_label: str, levels: _Levels, start: int, stop: int
) -> tuple[LeafRomanItem, ...]:
    markers = list(_US_CODE_LINE_LABEL.finditer(text, start, stop))
    if any(m.group("open") or m.group("plain") is None for m in markers):
        return ()
    if any(
        _REFERENCE_AFTER_LABEL.match(text, m.end())
        or _REFERENCE_BEFORE_LABEL.search(text, max(start, m.start() - 40), m.start())
        for m in markers
    ):
        return ()
    own = None
    if (
        markers
        and markers[0].group("label") == own_label
        and not text[start : markers[0].start()].strip()
    ):
        own = markers.pop(0).group("label").lower()
    items = _read_run(markers, levels, whole=True)
    # The flat reader gives the unit's own marker a path beside its items'. One
    # that reads like an item's, as clause (i) and its (I), would share it.
    if any(item.path == (own,) for item in items):
        return ()
    previous: dict[tuple[str, ...], LeafRomanItem] = {}
    for item in items:
        before = previous.get(item.path[:-1])
        if before is not None:
            # In (ii), "clause (i), (ii), or" suggests a wrapped list of
            # references. "This clause (ii), or" names the item itself.
            wrapped = _REFERENCE_LIST_BEFORE_LABEL.search(
                text, before.marker_end, item.line_start
            )
            if (
                wrapped is not None
                and not wrapped.group("this")
                and wrapped.group("label") == before.label
            ):
                return ()
        previous[item.path[:-1]] = item
    return items


def leaf_paragraph_roman_items(
    text: str,
    corpus_citation_path: str,
    *,
    start: int = 0,
    end: int | None = None,
) -> tuple[LeafRomanItem, ...]:
    """Return the items of a leaf unit's own roman list in ``text[start:end]``.

    Offsets are offsets of ``text``. The result is empty unless every part of
    the rule in the module docstring holds.
    """

    if not isinstance(text, str):
        return ()
    stop = len(text) if end is None else end
    us_code_chain = us_code_unit_chain(corpus_citation_path)
    if us_code_chain is not None:
        depth = len(us_code_chain) - _us_code_clause_depth(us_code_chain)
        return _us_code_unit_items(
            text, us_code_chain[-1], _US_CODE_LEVELS[depth:], start, stop
        )
    chain = leaf_paragraph_unit_chain(corpus_citation_path)
    if chain is None:
        return ()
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
    return _read_run(markers[1:], _CFR_LEVELS, whole=False)
