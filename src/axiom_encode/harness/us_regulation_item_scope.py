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
# Words for a part of the provision before them.
_PART = re.compile(
    rf"(?:(?:the\s+)?{_ORDINAL}(?:(?:,\s*(?:and\s+)?|\s+and\s+){_ORDINAL})*\s+sentences?"
    r"|chapeau|introductory\s+text)"
)


@dataclass(frozen=True)
class CitedProvision:
    """A paragraph that a source names, with its full chain below the section."""

    chain: Chain
    # The source names only a part of it, such as its introductory text.
    in_part: bool = False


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
    its form fits two levels, it must go on from ``anchor`` or open the list under it
    at one of them only: in "(c)(1)(iv), (v)" and in "(c)(1), (i)" it is a clause.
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
    if len(places) > 1:
        places = [
            level
            for level in places
            if _LEVELS[level].index(labels[0])
            == (_LEVELS[level].index(anchor[level]) + 1 if level < len(anchor) else 0)
        ]
    return places[0] if len(places) == 1 else None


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
                found = [CitedProvision(each.chain, in_part=True) for each in found]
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

    def is_a_lone_item(self, place: int) -> bool:
        """Tell whether a label that fits two levels has no other item beside it.

        A single "(i)" can be a clause or the paragraph after (h).
        """

        return any(
            path[-1] in _ROMAN
            and not _is_under(self.unit, path)
            and not any(
                other[:-1] == path[:-1] and other != path
                for _, other in self.outline.openings
            )
            for start, path in self.outline.openings
            if start == place
        )

    def unit_span(self) -> Span:
        """Return the unit's own text, which ends where the outline leaves the unit."""

        outside = [
            start
            for start, path in self.outline.openings
            if not _is_under(path, self.unit) and not _is_under(self.unit, path)
        ]
        start = len(self.text) - len(self.text.lstrip())
        return start, min(outside, default=len(self.text))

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
    for provision in reading.cited:
        spans = reading.spans(provision.chain)
        if not spans or any(start in starts for start, _ in spans):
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
    """Tell whether the excerpt stands inside a provision that ``rule_source`` cites.

    A provision that the source cites only in part, or together with a paragraph under
    it, stands for its own opening line: with "(c)(1), (c)(1)(i)" the source doesn't
    cite (c)(1)(ii).
    """

    reading = _read(source_text, evidence_text, rule_source, corpus_citation_path)
    if reading is None:
        return False
    for provision in reading.cited:
        chain = provision.chain
        whole = not provision.in_part and not any(
            other.chain != chain and _is_under(other.chain, chain)
            for other in reading.cited
        )
        if _is_under(reading.unit, chain):
            if not whole and chain != reading.unit:
                continue
            start, end = reading.unit_span()
        elif spans := reading.spans(chain):
            start, end = spans[-1]
        else:
            continue
        for first, last in reading.places:
            if reading.is_a_lone_item(first):
                continue
            opens = first == start and "\n" not in source_text[first:last]
            if start <= first and last <= end and (whole or opens):
                return True
    return False
