"""The item of a U.S. Code unit that a proof excerpt opens must be one that the rule cites.

The address of a unit gives the level of the list directly under it: capital letters
under ``us/statute/20/9999/o/3``, small Roman numerals under ``.../o/3/A``. Where the
unit prints that list plainly, an excerpt that opens at an item belongs to that item.
The rule's source must then cite the item, a level under it or the whole unit.

If the list or the citation isn't plain, this module says nothing.
"""

from __future__ import annotations

import re

from axiom_encode.edition_address import place_in_the_law

from .us_code_source_labels import read_unit_source_label

_CAPITALS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
_CLAUSES = tuple(
    "i ii iii iv v vi vii viii ix x xi xii xiii xiv xv xvi xvii xviii xix xx".split()
)
_SECTION = r"us/statute/\d+/\d[0-9A-Za-z–-]*/(?:[a-z]{1,2}/)?"
# The address of a unit, and the labels of the list directly under it.
_LEVELS = (
    (re.compile(_SECTION + r"[1-9]\d*[A-Z]?"), _CAPITALS),
    (re.compile(_SECTION + r"[1-9]\d*[A-Z]?/[A-Z]{1,2}"), _CLAUSES),
)
_LINE_BREAK = re.compile(r"\r\n|[\r\v\f\x1c-\x1e\x85\u2028\u2029]")
_LINE_LABEL = re.compile(r"(?m)^(?P<indent>[ \t]*)\((?P<label>[A-Za-z0-9]+)\)(?=\s)")
_CLAUSE_LABEL = re.compile(r"\([ivx]+\)")
_LONGER_NUMERAL = re.compile(r"\([IVX]{2,}\)")
_TWO_LABELS_OPEN_A_LINE = re.compile(r"(?m)^[ \t]*\([A-Za-z0-9]+\)\(")
_ITEM_ENDS = re.compile(r"[.;,](?:\s+(?:and|or))?\s*\Z")
_DOUBLE_MARK = re.compile('[“”"]')
_OTHER_MARK_OPENS = re.compile(r"[‘‚‛„‟«‹]|``|(?<!\w)'")


def _labels_under(corpus_citation_path: str) -> tuple[str, ...]:
    for address, labels in _LEVELS:
        if address.fullmatch(place_in_the_law(corpus_citation_path or "")):
            return labels
    return ()


def _a_quotation_can_be_open(text: str) -> bool:
    """Tell whether a quotation in ``text`` can still be open at its end.

    Double marks must open and close in turn. A straight mark opens after a space, a
    bracket or a dash. A single mark can be an apostrophe too, so each other mark that
    can open a quotation counts as open.
    """

    if _OTHER_MARK_OPENS.search(text):
        return True
    depth = 0
    for mark in _DOUBLE_MARK.finditer(text):
        before = text[mark.start() - 1 : mark.start()]
        opens = mark[0] == "“" or (mark[0] == '"' and (before or " ") in " \t\n([—–-")
        depth += 1 if opens else -1
        if depth < 0:
            return True
    return depth > 0


def item_that_opens(
    source_text: str, evidence_text: str, corpus_citation_path: str
) -> tuple[str, bool] | None:
    """Return the label of the unit's own item at which the excerpt begins.

    The second value tells whether the excerpt ends on the first line of the item.

    The unit prints its list once, from the first label on, without a gap and at one
    indent. Before the list, no line opens with a label but the unit's own. The excerpt
    stands once in the unit and begins where an item begins. No quotation mark is open
    at that place. Neither the item's first line nor the excerpt holds the next label
    of the list.

    A list of clauses under an item can hold subclauses (I), (V) and (X). So for these
    letters, the item before must end with a full stop, a semicolon or a comma (then
    perhaps "and" or "or"). It may hold no clause label, and the unit may hold no
    longer numeral such as (II) at any place.
    """

    labels = _labels_under(corpus_citation_path)
    text = _LINE_BREAK.sub("\n", source_text)
    lines = list(_LINE_LABEL.finditer(text))
    items = [line for line in lines if line["label"] in labels]
    found = tuple(item["label"] for item in items)
    if (
        len(items) < 2
        or found != labels[: len(items)]
        or len({item["indent"] for item in items}) != 1
    ):
        return None
    before = text[: items[0].start()]
    own = place_in_the_law(corpus_citation_path).rsplit("/", 1)[1]
    if any(line["label"] != own for line in _LINE_LABEL.finditer(before)):
        return None
    if _TWO_LABELS_OPEN_A_LINE.search(before):
        return None
    excerpt = r"\s+".join(map(re.escape, evidence_text.split()))
    places = [match.span() for match in re.finditer(excerpt, text)]
    starts = [item.end("indent") for item in items]
    if len(places) != 1 or places[0][0] not in starts:
        return None
    start, end = places[0]
    at = starts.index(start)
    if _a_quotation_can_be_open(text[:start]):
        return None
    line_end = text.find("\n", start) if "\n" in text[start:] else len(text)
    following = labels[at + 1 : at + 2]
    if any(f"({label})" in text[start : max(line_end, end)] for label in following):
        return None
    if (
        labels is _CAPITALS
        and found[at] in ("I", "V", "X")
        and (
            _CLAUSE_LABEL.search(text, items[at - 1].start(), items[at].start())
            or _LONGER_NUMERAL.search(text)
            or not _ITEM_ENDS.search(text[: items[at].start()])
        )
    ):
        return None
    return found[at], end <= line_end


def item_that_the_source_leaves_out(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> str | None:
    """Return the item that the excerpt opens if ``rule_source`` cites only others.

    A source that `read_unit_source_label` can't read in full says nothing here.
    """

    opened = item_that_opens(source_text, evidence_text, corpus_citation_path)
    if opened is None:
        return None
    item = opened[0]
    cited = read_unit_source_label(rule_source, corpus_citation_path)
    if cited is None or cited.remarks:
        return None
    if any(not path or path[0] == item.lower() for path in cited.paths):
        return None
    return item


def cites_the_capital_letter_that_opens(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> bool:
    """Tell whether ``rule_source`` names the lettered item that the excerpt opens.

    The letters C, D, I, L, M, V and X are Roman numerals too. The list directly under a
    paragraph can only be subparagraphs (A), (B), (C), so there "(C)" is the third
    letter. The excerpt must end on the line of its item, and the source must name that
    item itself with a capital letter. If one part doesn't fit, the caller keeps the
    reading that it has.
    """

    if _labels_under(corpus_citation_path) is not _CAPITALS:
        return False
    opened = item_that_opens(source_text, evidence_text, corpus_citation_path)
    if opened is None:
        return False
    letter, on_one_line = opened
    if not on_one_line or not (
        f"({letter})" in rule_source or rule_source.endswith(f"/{letter}")
    ):
        return False
    cited = read_unit_source_label(rule_source, corpus_citation_path)
    return cited is not None and not cited.remarks and (letter.lower(),) in cited.paths
