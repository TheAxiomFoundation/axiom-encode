"""Whether a proof excerpt of a federal regulation stands in what the rule cites.

`cfr_block_outline` proves where a paragraph such as ``(c)(1)(i)(D)`` begins and ends
in the text of a unit, or refuses. This module reads the paragraphs that the source of
a rule cites and compares their places with the place of the excerpt.

The source is read whole or not at all. If a place or the source isn't plain, this
module says nothing.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from axiom_encode.cfr_block_outline import (
    CfrBlockOutline,
    CfrBlockSliceRefusal,
    cfr_block_outline,
    cfr_block_path_span,
)

Chain = tuple[str, ...]
Span = tuple[int, int]

_ROMAN = tuple(
    "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx "
    "xxi xxii xxiii xxiv xxv xxvi xxvii xxviii xxix xxx".split()
)
_ALPHABET = tuple("abcdefghijklmnopqrstuvwxyz")
# A long list goes on after (z) with (aa), (bb).
_LOWER = (*_ALPHABET, *(letter * 2 for letter in _ALPHABET))
_UPPER = tuple(label.upper() for label in _LOWER)
_NUMBERS = tuple(str(number) for number in range(1, 100))
_LEVELS = (_LOWER, _NUMBERS, _ROMAN, _UPPER, _NUMBERS, _ROMAN)

_LABEL = r"\([A-Za-z0-9]{1,6}\)"
_UNIT = re.compile(
    r"us/regulation/(?P<title>\d+)/(?P<part>\d+)/(?P<section>\d[0-9A-Za-z.-]*)"
    r"(?P<path>(?:/[A-Za-z0-9]{1,6})*)"
)
_RANGE = re.compile(rf"\s*(?:[-–—]|through|to)\s*(?P<last>{_LABEL})")
_SEPARATOR = re.compile(r"\s*(?:[,;]\s*(?:and\s+|or\s+)?|\s(?:and|or)\s+)")
_BLANK = re.compile(r"\s+")
_ITEM = re.compile(
    rf"(?P<including>including\s+)?(?:paragraphs?\s+)?(?P<chain>(?:{_LABEL})+)"
)
_ORDINAL = r"(?:first|second|third|fourth|fifth|sixth|last|final)"
# "in paragraph (ii)" and "(ii) of this section" name an item and don't begin one. In
# "under this paragraph (ii)" the label can do both.
_IN_PARAGRAPH = re.compile(
    r"\b(?:at|by|in|of|see|to|under|with|and|or)\s+paragraphs?\s\Z", re.IGNORECASE
)
_OF_THIS_SECTION = re.compile(rf"(?:{_LABEL})+\s+of\s+this\s+section\b")
# Words for a part of the provision before them.
_PART = re.compile(
    rf"(?:(?:the\s+)?{_ORDINAL}(?:(?:,\s*(?:and\s+)?|\s+and\s+){_ORDINAL})*\s+sentences?"
    r"|chapeau|introductory\s+text)"
)
# The part that the label of the provision stands in.
_OPENING = re.compile(r"first|chapeau|introductory")


@dataclass(frozen=True)
class CitedProvision:
    """A paragraph that a source names, with its full chain below the section."""

    chain: Chain
    # Words that name only a part of it, such as "introductory text".
    part: str = ""


def _labels(chain: str) -> Chain:
    return tuple(re.findall(r"\(([A-Za-z0-9]+)\)", chain))


def _is_chain(labels: Sequence[str], first_level: int = 0) -> bool:
    return first_level + len(labels) <= len(_LEVELS) and all(
        label in _LEVELS[first_level + depth] for depth, label in enumerate(labels)
    )


def _is_under(chain: Chain, above: Chain) -> bool:
    return chain[: len(above)] == above


def _unit(corpus_citation_path: str) -> tuple[re.Match[str], Chain] | None:
    match = _UNIT.fullmatch(corpus_citation_path or "")
    if match is None:
        return None
    return match, tuple(part for part in match["path"].split("/") if part)


def _place_after(
    anchor: Chain, item: re.Match[str], span: re.Match[str] | None
) -> int | None:
    """Return the level of a label that a source cites without its section.

    The label stands at most one level below ``anchor``, the provision before it. If
    its form fits two levels, it must be the next label of a list, or the first one
    under ``anchor``, at one of them only: in "(c)(1)(iv), (v)" and in "(c)(1), (i)" it
    is a clause. A list below that level must not go on to the label either: in
    "(c)(2)(i)(B)(1), (3)" it can be (c)(3) or (c)(2)(i)(B)(3).
    """

    labels = _labels(item["chain"])
    lowest = len(anchor) if item["including"] else 0
    places = [
        level
        for level in range(lowest, len(anchor) + 1)
        if _is_chain(labels, level)
        and (
            span is None or span["last"].strip("()") in _LEVELS[level + len(labels) - 1]
        )
    ]
    if len(places) < 2:
        return places[0] if places else None
    steps = {
        level: _LEVELS[level].index(labels[0])
        - (_LEVELS[level].index(anchor[level]) if level < len(anchor) else -1)
        for level in places
    }
    later = [level for level, step in steps.items() if step > 0]
    following = [level for level in later if steps[level] == 1]
    return later[-1] if later and following == later[-1:] else None


def cited_provisions(
    rule_source: str, corpus_citation_path: str
) -> tuple[CitedProvision, ...]:
    """Return the provisions that ``rule_source`` names.

    The source begins with a full citation of the unit's section. Then come more
    full citations, or labels that have one possible place at most one level below
    the provision before them. Each provision is the unit, one above it or one
    inside it. Words can only name a part of a provision, such as "first sentence".
    """

    unit = _unit(corpus_citation_path)
    if unit is None:
        return ()
    match, own = unit
    title, part, section = (re.escape(match[g]) for g in ("title", "part", "section"))
    citation = re.compile(
        rf"(?:{title}\s+(?:CFR|C\.F\.R\.)\s+(?:§\s*)?{part}\.{section}"
        rf"|us/regulation/{title}/{part}/{section})"
        rf"(?P<path>(?:/[A-Za-z0-9]{{1,6}})*)(?P<chain>(?:{_LABEL})*)"
    )
    text = rule_source.strip().rstrip(".")
    found: list[CitedProvision] = []

    def add(chain: Chain) -> bool:
        depth = min(len(chain), len(own))
        if not _is_chain(chain) or chain[:depth] != own[:depth]:
            return False
        found.append(CitedProvision(chain))
        return True

    position = 0
    anchor: Chain | None = None
    while position < len(text):
        if anchor is not None:
            separator = _SEPARATOR.match(text, position)
            gap = separator or _BLANK.match(text, position)
            if gap is None:
                return ()
            position = gap.end()
            if (words := _PART.match(text, position)) is not None:
                # A provision keeps the words that already stand after it.
                found = [
                    CitedProvision(each.chain, each.part or words[0]) for each in found
                ]
                position = words.end()
                continue
            if separator is None:
                return ()
        if (full := citation.match(text, position)) is not None:
            path = tuple(label for label in full["path"].split("/") if label)
            anchor = (*path, *_labels(full["chain"]))
            position = full.end()
        else:
            item = _ITEM.match(text, position)
            if item is None or anchor is None:
                return ()
            place = _place_after(anchor, item, _RANGE.match(text, item.end()))
            if place is None:
                return ()
            anchor = (*anchor[:place], *_labels(item["chain"]))
            position = item.end()
        if not add(anchor):
            return ()
        if (span := _RANGE.match(text, position)) is not None:
            last = span["last"].strip("()")
            if not anchor or last not in _LEVELS[len(anchor) - 1]:
                return ()
            level = _LEVELS[len(anchor) - 1]
            between = level[level.index(anchor[-1]) + 1 : level.index(last) + 1]
            if not between or not all(add((*anchor[:-1], one)) for one in between):
                return ()
            anchor = (*anchor[:-1], last)
            position = span.end()
    return tuple(dict.fromkeys(found))


@dataclass(frozen=True)
class _Reading:
    """The places of an excerpt in its unit, and the provisions that a source cites."""

    text: str
    unit: Chain
    outline: CfrBlockOutline
    places: tuple[Span, ...]
    cited: tuple[CitedProvision, ...]

    def proves(self, item: Chain) -> bool:
        """Tell whether the place of an item is proven, up to the next one.

        A lone label that fits two levels, such as a single "(i)", can be a clause or
        the paragraph after (h).
        """

        is_lone = item[-1] in _ROMAN and not any(
            path[:-1] == item[:-1] and path != item for _, path in self.outline.openings
        )
        return (
            not is_lone
            and bool(self.spans(item))
            and self.sees_each_list
            and not self.can_begin_elsewhere(item)
        )

    def can_begin_elsewhere(self, item: Chain) -> bool:
        """Tell whether the item, or a level above it, can begin unseen elsewhere.

        In "(1)(i) a car; / (ii) a boat; / (B) a hut, or (ii) a tip" the outline can
        take the boat for the clause that begins in the last line.
        """

        for depth in range(len(self.unit), len(item)):
            above = self.spans(item[:depth]) or [(0, len(self.text))]
            if self.prints_unread(item[depth], *above[-1]):
                return True
        return False

    def hides_the_next_item(self, chain: Chain, end: int) -> bool:
        """Tell whether ``chain`` or a level above it can end unseen before ``end``.

        In "(i) A house, or (ii) a car, if:" the list that comes next belongs to (ii).
        So the label after each level must not stand as plain text between the start of
        that level and ``end``. The unit itself is always read this way.
        """

        chain = max(self.unit, chain, key=len)
        for depth in range(max(len(self.unit), 1), len(chain) + 1):
            order, label = _LEVELS[depth - 1], chain[depth - 1]
            if label not in order[:-1]:
                return True
            above = chain[:depth]
            start = next((at for at, path in self.outline.openings if path == above), 0)
            if self.prints_unread(order[order.index(label) + 1], start, end):
                return True
        return False

    def spans(self, chain: Chain) -> list[Span] | None:
        """Return the spans of ``chain`` and the levels above it inside the unit.

        If the end of one of them isn't proven, the next item may stand on its line,
        and the items under it may belong to that one.
        """

        try:
            return [
                cfr_block_path_span(self.text, chain[:depth], outline=self.outline)
                for depth in range(len(self.unit) + 1, len(chain) + 1)
            ]
        except CfrBlockSliceRefusal:
            return None

    @cached_property
    def read(self) -> frozenset[int]:
        """Return the places of the labels that the outline reads as items."""

        return frozenset(start for start, _ in self.outline.openings)

    def stands_in_a_reference(self, start: int) -> bool:
        """Tell whether the label at this place only names an item."""

        return bool(
            _IN_PARAGRAPH.search(self.text, max(0, start - 40), start)
            or _OF_THIS_SECTION.match(self.text, start)
        )

    def prints_unread(self, label: str, start: int, end: int) -> bool:
        """Tell whether an item with this label can begin unseen from start to end.

        The outline sees no item after "or" or a comma.
        """

        labels = re.compile(rf"(?<![\w)])\({label}\)").finditer(self.text, start, end)
        return any(
            match.start() not in self.read
            and not self.stands_in_a_reference(match.start())
            for match in labels
        )

    def can_begin_elsewhere(self, item: Chain) -> bool:
        """Tell whether the item, or a level above it, can begin unseen elsewhere.

        In "(1)(i) a car; / (ii) a boat; / (B) a hut, or (ii) a tip" the outline can
        take the boat for the clause that begins in the last line.
        """

        for depth in range(len(self.unit), len(item)):
            above = self.spans(item[:depth]) or [(0, len(self.text))]
            if self.prints_unread(item[depth], *above[-1]):
                return True
        return False

    @cached_property
    def sees_each_list(self) -> bool:
        """Tell whether the outline reads each list from its first item without a gap.

        If "(1) old; or (2) new;" stands in one line and "(3) lent." in the next one,
        the outline can take (3) for a paragraph far above. Then items before and after
        it can also have a wrong place, so one gap makes the whole text unsure. The
        list that the unit stands in is read from the unit on.
        """

        begins: dict[Chain, int] = {}
        for start, path in self.outline.openings:
            begins[path] = start
            order, label = _LEVELS[len(path) - 1], path[-1]
            if _is_under(self.unit, path) or label == order[0]:
                continue
            if label not in order:
                return False
            before = (*path[:-1], order[order.index(label) - 1])
            # The text begins with the unit, also if its label isn't printed.
            begin = 0 if _is_under(self.unit, before) else begins.get(before)
            if begin is None or self.prints_unread(before[-1], begin, start):
                return False
        return True


def _read(
    source_text: str, evidence_text: str, rule_source: str, corpus_citation_path: str
) -> _Reading | None:
    unit = _unit(corpus_citation_path)
    cited = cited_provisions(rule_source, corpus_citation_path)
    if unit is None or not cited:
        return None
    pattern = r"\s+".join(map(re.escape, evidence_text.split()))
    places = tuple(match.span() for match in re.finditer(pattern, source_text))
    try:
        outline = cfr_block_outline(source_text, unit[1])
    except CfrBlockSliceRefusal:
        return None
    return _Reading(source_text, unit[1], outline, places, cited) if places else None


def item_that_the_regulation_source_leaves_out(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> str | None:
    """Return the label of the item that the excerpt opens if the source cites others.

    At each place where the excerpt stands, an item begins. The place is outside each
    cited provision, and no cited provision stands under that item.
    """

    reading = _read(source_text, evidence_text, rule_source, corpus_citation_path)
    if reading is None:
        return None
    openings = reading.outline.openings
    labels = {start: path[-1] for start, path in openings}
    # The unit's own first words, or a level above it, in one of the readings.
    above = {start for start, path in openings if _is_under(reading.unit, path)}
    starts = [start for start, _ in reading.places]
    if any(start not in labels or start in above for start in starts):
        return None
    if not reading.sees_each_list:
        return None
    for provision in reading.cited:
        spans = reading.spans(provision.chain)
        if not spans or any(start in starts for start, _ in spans):
            return None
        if reading.can_begin_elsewhere(provision.chain):
            return None
        first, end = spans[-1]
        if any(first < start < end for start in starts):
            return None
    return labels[starts[0]]


def stands_in_what_the_regulation_source_cites(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> bool:
    """Tell whether the excerpt opens at an item that the source cites and ends in it.

    A provision that the source cites only in part, or together with a paragraph under
    it, stands for its own opening line: with "(c)(1), (c)(1)(i)" the source doesn't
    cite (c)(1)(ii).
    """

    reading = _read(source_text, evidence_text, rule_source, corpus_citation_path)
    return reading is not None and any(
        _stands_in_a_cited_provision(reading, place) for place in reading.places
    )


def _stands_in_a_cited_provision(reading: _Reading, place: Span) -> bool:
    first, last = place
    one_line = "\n" not in reading.text[first:last]
    printed = [
        (start, path)
        for start, path in reading.outline.openings
        if first <= start < last and not _is_under(reading.unit, path)
    ]
    items = [path for _, path in printed]
    if reading.unit and one_line and not reading.text[:first].strip():
        # The first line of the unit, with the items that open on it.
        items.insert(0, reading.unit)
    elif not printed or printed[0][0] != first or not all(map(reading.proves, items)):
        return False
    if not _is_under(items[0], reading.unit):
        return False
    below = _LEVELS[len(items[0]) : len(items[0]) + 1]
    prints_a_list = any(reading.prints_unread(level[0], first, last) for level in below)
    for cited in reading.cited:
        is_opening_line = (
            cited.chain == items[0]
            and one_line
            and len(items) == 1
            and not prints_a_list
            and (not cited.part or _OPENING.search(cited.part) is not None)
        )
        is_inside = (
            not cited.part
            and all(_is_under(item, cited.chain) for item in items)
            and not any(
                other.chain != cited.chain and _is_under(other.chain, cited.chain)
                for other in reading.cited
            )
        )
        if (is_opening_line or is_inside) and not reading.hides_the_next_item(
            cited.chain, last
        ):
            return True
    return False
