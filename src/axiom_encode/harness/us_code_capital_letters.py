"""A capital letter under a U.S. Code paragraph is a subparagraph, not a numeral.

The letters C, D, I, L, M, V and X are Roman numerals too. The list directly under
``us/statute/20/9999/z/3`` can only be subparagraphs (A), (B), (C), so in that unit
"(C)" is the third letter. This is read from the unit's address and from the printed
list. If one part doesn't fit, the caller keeps the reading that it has.
"""

from __future__ import annotations

import re

from .us_code_source_labels import read_unit_source_label

# us/statute/<title>/<section>[/<subsection>]/<paragraph>
_PARAGRAPH_UNIT = re.compile(
    r"us/statute/\d+/\d[0-9A-Za-z–-]*/(?:[a-z]{1,2}/)?[1-9]\d*[A-Z]?"
)
_CAPITAL_LINE = re.compile(r"(?m)^(?P<indent>[ \t]*)\((?P<letter>[A-Z])\)(?=\s)")
_ANY_LINE_LABEL = re.compile(r"(?m)^[ \t]*\([A-Za-z0-9]+\)")


def cites_capital_letter_of_unit(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> bool:
    """Tell whether ``rule_source`` names the lettered item that the excerpt opens.

    The unit prints the list (A), (B), ... once, without a gap and at one indent. The
    excerpt stands once in the unit, opens with the letter of one item and ends before
    the next item. The source is a citation of this unit only and names that item.

    A list of clauses under an item can hold subclauses (I), (V) and (X). So for these
    three letters, no line with another label may stand between the item before and
    this one.
    """

    if not _PARAGRAPH_UNIT.fullmatch(corpus_citation_path or ""):
        return False
    opening = re.match(r"\s*\(([A-Z])\)\s", evidence_text)
    if opening is None:
        return False
    items = list(_CAPITAL_LINE.finditer(source_text))
    letters = "".join(item["letter"] for item in items)
    if (
        len(items) < 2
        or not "ABCDEFGHIJKLMNOPQRSTUVWXYZ".startswith(letters)
        or len({item["indent"] for item in items}) != 1
        or opening[1] not in letters
    ):
        return False
    at = letters.index(opening[1])
    excerpt = r"\s+".join(map(re.escape, evidence_text.split()))
    places = list(re.finditer(rf"{excerpt}(?!\w)", source_text))
    if len(places) != 1 or places[0].start() != items[at].end("indent"):
        return False
    if opening[1] in "IVX" and _ANY_LINE_LABEL.search(
        source_text, items[at - 1].end(), items[at].start()
    ):
        return False
    if at + 1 < len(items) and places[0].end() > items[at + 1].start():
        return False
    if f"({opening[1]})" not in rule_source and not rule_source.endswith(
        f"/{opening[1]}"
    ):
        return False
    cited = read_unit_source_label(rule_source, corpus_citation_path)
    return (
        cited is not None and not cited.remarks and (opening[1].lower(),) in cited.paths
    )
