"""The item of a federal regulation that a proof excerpt opens, and what the rule cites.

The Code of Federal Regulations numbers the parts of a section in one order:
(a), (1), (i), (A), (1), (i). A form such as (1) or (i) stands at more than one level,
so a label is read by its place: it goes on from the item before it, or it opens the
list under that item. Where each label of a unit has exactly one such place, each
item has its full chain, such as ``(c)(1)(i)(D)``.

The source of a rule is read whole or not at all. If the unit, the excerpt or the
source isn't plain, this module says nothing.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .us_code_item_scope import _LINE_BREAK, _a_quotation_can_be_open

Chain = tuple[str, ...]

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
_LINE = re.compile(rf"(?m)^[ \t]*(?P<labels>{_LABEL}(?:[ \t]*{_LABEL})*)(?=\s)")
_CROSS_REFERENCE = re.compile(rf"\b[Pp]aragraphs?\s+(?:{_LABEL})+")
_UNIT = re.compile(
    r"us/regulation/(?P<title>\d+)/(?P<part>\d+[a-z]?)/(?P<section>\d[0-9A-Za-z.-]*)"
    r"(?P<path>(?:/[A-Za-z0-9]{1,6})*)"
)
_RANGE = re.compile(rf"\s*(?:[-–—]|through|to)\s*(?P<last>{_LABEL})")
_SEPARATOR = re.compile(r"\s*(?:[,;]\s*(?:and\s+|or\s+)?|\s(?:and|or)\s+)")
_BLANK = re.compile(r"\s+")
_ITEM = re.compile(
    rf"(?P<including>including\s+)?(?:paragraphs?\s+)?(?P<chain>(?:{_LABEL})+)"
)
_ORDINAL = r"(?:first|second|third|fourth|fifth|sixth|last|final)"
# The part of the cited provision that a rule reads. It doesn't change the provision.
_PART = re.compile(
    rf"(?:(?:the\s+)?{_ORDINAL}(?:(?:,\s*(?:and\s+)?|\s+and\s+){_ORDINAL})*\s+sentences?"
    r"|chapeau|introductory\s+text)(?![A-Za-z0-9-])"
)


@dataclass(frozen=True)
class _Item:
    start: int
    chain: Chain
    # More than one label opens the line, as in "(1)(i) The household".
    shares_its_line: bool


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
    chain = tuple(part for part in match["path"].split("/") if part)
    return (match, chain) if _is_chain(chain) else None


def _lists_that_open(text: str, start: int, chain: Chain) -> list[_Item]:
    """Return the first items that stand on the line of the item ``chain``.

    In "(b) Income. (1) Wages count. (i) Tips" and in "(1) Income is: (i) wages", the
    list under an item opens on its own line, after the end of a heading or a sentence.
    """

    end = text.find("\n", start)
    end = len(text) if end < 0 else end
    found: list[_Item] = []
    while len(chain) < len(_LEVELS):
        first = _LEVELS[len(chain)][0]
        places = list(
            re.compile(rf"[.:—]\s?(?P<label>\({first}\))(?=\s)").finditer(
                text, start, end
            )
        )
        if len(places) != 1:
            break
        start, chain = places[0].start("label"), (*chain, first)
        found.append(_Item(start, chain, False))
    return found


def _items(text: str, unit: Chain) -> list[_Item] | None:
    """Return the items of a unit in their order, or None if a label has no one place.

    A label that opens a line goes on from the item before it, or it opens the list
    under that item. A list that opens inside the line before counts only if the label
    has no place without it. If the label has a place with it and one without it,
    there is no answer.
    """

    items: list[_Item] = []
    here = unit
    inside: list[_Item] = []
    for line in _LINE.finditer(text):
        labels = _labels(line["labels"])
        start = line.start("labels")
        shares = len(labels) > 1
        if unit and labels[0] == unit[-1] and not text[:start].strip():
            items.append(_Item(start, unit, shares))
            labels = labels[1:]
        for label in labels:
            places = {
                (*before[:level], label): opened
                for opened in range(len(inside), -1, -1)
                for before in [inside[opened - 1].chain if opened else here]
                for level in range(len(unit), min(len(before) + 1, len(_LEVELS)))
                if label in _LEVELS[level]
                and _LEVELS[level].index(label)
                == (
                    _LEVELS[level].index(before[level]) + 1
                    if level < len(before)
                    else 0
                )
            }
            if len(places) != 1:
                return None
            ((here, opened),) = places.items()
            items.extend(inside[:opened])
            inside = []
            items.append(_Item(start, here, shares))
        inside = _lists_that_open(text, line.end(), here)
    return items


def _next_label(chain: Chain) -> str | None:
    labels = _LEVELS[len(chain) - 1]
    return next(iter(labels[labels.index(chain[-1]) + 1 :]), None)


def items_that_open(
    source_text: str, evidence_text: str, corpus_citation_path: str
) -> tuple[Chain, ...]:
    """Return the chain of the item at each place where the excerpt stands.

    At each place the excerpt begins where an item begins and ends inside that item.
    No quotation mark is open there. Neither the first line of the item nor the
    excerpt holds the next label of the list outside a reference such as
    "paragraph (b)". If one place doesn't fit, there is no answer.
    """

    unit = _unit(corpus_citation_path)
    words = evidence_text.split()
    if unit is None or not words:
        return ()
    text = _LINE_BREAK.sub("\n", source_text)
    items = _items(text, unit[1])
    if not items:
        return ()
    found: list[Chain] = []
    for place in re.finditer(r"\s+".join(map(re.escape, words)), text):
        start, end = place.span()
        at = next((i for i, item in enumerate(items) if item.start == start), None)
        if at is None or items[at].shares_its_line:
            return ()
        chain = items[at].chain
        if any(
            later.start < end and not _is_under(later.chain, chain)
            for later in items[at + 1 :]
        ):
            return ()
        if _a_quotation_can_be_open(text[:start]):
            return ()
        line_end = text.find("\n", start)
        read = text[start : max(end, len(text) if line_end < 0 else line_end)]
        # In "435.116(d)(2)", the (2) is a part of a citation.
        following = rf"(?<![\w)])\({_next_label(chain)}\)"
        if re.search(following, _CROSS_REFERENCE.sub("", read)):
            return ()
        found.append(chain)
    return tuple(found)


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
    places = []
    for level in range(lowest, len(anchor) + 1):
        if not _is_chain(labels, level):
            continue
        if span and span["last"].strip("()") not in _LEVELS[level + len(labels) - 1]:
            continue
        places.append(level)
    if len(places) > 1:
        places = [
            level
            for level in places
            if (
                _next_label(anchor[: level + 1])
                if level < len(anchor)
                else _LEVELS[level][0]
            )
            == labels[0]
        ]
    return places[0] if len(places) == 1 else None


def cited_chains(rule_source: str, corpus_citation_path: str) -> tuple[Chain, ...]:
    """Return the provisions that ``rule_source`` names, each with its full chain.

    The source begins with a full citation of the unit's section. Then come more
    full citations, or labels that have one possible place at most one level below
    the provision before them. Each provision is the unit, one above it or one
    inside it. Words can only name a part of the provision, such as "first sentence".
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
    chains: list[Chain] = []

    def add(chain: Chain) -> bool:
        depth = min(len(chain), len(own))
        if not _is_chain(chain) or chain[:depth] != own[:depth]:
            return False
        chains.append(chain)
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
    return tuple(dict.fromkeys(chains))


def item_that_the_regulation_source_leaves_out(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> str | None:
    """Return the item that the excerpt opens if ``rule_source`` cites only others.

    A source covers an item if it cites the item, a level above it or a level under it.
    """

    opened = items_that_open(source_text, evidence_text, corpus_citation_path)
    if not opened:
        return None
    cited = cited_chains(rule_source, corpus_citation_path)
    if not cited or any(
        _is_under(chain, item) or _is_under(item, chain)
        for item in opened
        for chain in cited
    ):
        return None
    return opened[0][-1]


def cites_the_regulation_item_that_opens(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> bool:
    """Tell whether ``rule_source`` cites the item that the excerpt opens.

    It names the item itself, or a level above it and nothing under that level: with
    ``(c)(1), (c)(1)(i)`` the rule doesn't cite item (ii).
    """

    cited = cited_chains(rule_source, corpus_citation_path)
    whole = [
        chain
        for chain in cited
        if not any(other != chain and _is_under(other, chain) for other in cited)
    ]
    return any(
        item in cited or any(_is_under(item, chain) for chain in whole)
        for item in items_that_open(source_text, evidence_text, corpus_citation_path)
    )
