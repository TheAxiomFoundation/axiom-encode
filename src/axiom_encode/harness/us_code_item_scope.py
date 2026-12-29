"""The item of a U.S. Code unit that a proof excerpt opens must be one that the rule cites.

The address of a unit gives the level of the list directly under it: capital letters
under ``us/statute/20/9999/o/3``, small Roman numerals under ``.../o/3/A``. Where the
unit prints that list plainly, an excerpt that opens at an item belongs to that item.
The rule's source must then cite the item, a level under it or the whole unit.

If the list or the citation isn't plain, this module says nothing.
"""

from __future__ import annotations

import re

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
_LINE_LABEL = re.compile(r"(?m)^(?P<indent>[ \t]*)\((?P<label>[A-Za-z0-9]+)\)(?=\s)")
_CLAUSE_LABEL = re.compile(r"\([ivx]+\)")
_LONGER_NUMERAL = re.compile(r"[IVX]{2,}")


def _labels_under(corpus_citation_path: str) -> tuple[str, ...]:
    for address, labels in _LEVELS:
        if address.fullmatch(corpus_citation_path or ""):
            return labels
    return ()


def _item_that_opens(
    source_text: str, evidence_text: str, corpus_citation_path: str
) -> str | None:
    """Return the label of the unit's own item at which the excerpt begins.

    The unit prints its list once, from the first label on, without a gap and at one
    indent. Before the list stands no label but the unit's own, and no open quotation
    mark. The excerpt stands once in the unit and begins where an item begins.

    A list of clauses under an item can hold subclauses (I), (V) and (X). So for these
    letters, no clause label may stand between the start of the item before and the
    item, and no line may begin with a longer numeral such as (II).
    """

    labels = _labels_under(corpus_citation_path)
    lines = list(_LINE_LABEL.finditer(source_text))
    items = [line for line in lines if line["label"] in labels]
    found = tuple(item["label"] for item in items)
    if (
        len(items) < 2
        or found != labels[: len(items)]
        or len({item["indent"] for item in items}) != 1
    ):
        return None
    before = source_text[: items[0].start()]
    own = corpus_citation_path.rsplit("/", 1)[1]
    if any(line["label"] != own for line in _LINE_LABEL.finditer(before)):
        return None
    if before.count("“") != before.count("”") or before.count('"') % 2:
        return None
    excerpt = r"\s+".join(map(re.escape, evidence_text.split()))
    places = [match.start() for match in re.finditer(excerpt, source_text)]
    starts = [item.end("indent") for item in items]
    if len(places) != 1 or places[0] not in starts:
        return None
    at = starts.index(places[0])
    if (
        labels is _CAPITALS
        and found[at] in ("I", "V", "X")
        and (
            _CLAUSE_LABEL.search(source_text, items[at - 1].start(), items[at].start())
            or any(_LONGER_NUMERAL.fullmatch(line["label"]) for line in lines)
        )
    ):
        return None
    return found[at]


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

    if not evidence_text.strip():
        return None
    item = _item_that_opens(source_text, evidence_text, corpus_citation_path)
    if item is None:
        return None
    cited = read_unit_source_label(rule_source, corpus_citation_path)
    if cited is None or cited.remarks or not cited.paths:
        return None
    if any(not path or path[0] == item.lower() for path in cited.paths):
        return None
    return item
