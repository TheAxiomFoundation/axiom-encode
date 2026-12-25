"""Which sentences of a deferred branch its deferral leaves owed.

A deferral names the provision that its branch waits for. It accounts for the
sentences that need this provision: those that cite it, and those that lean on
such a sentence, because they point to it or use the quantity it sets. In doubt
a sentence counts as leaning. Every other sentence can be encoded now, so it is
owed: it keeps the demands of the whole-source check.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence

Span = tuple[int, int]


class DeferredPaths(set[tuple[str, ...]]):
    """Deferred branch paths, and the owed text inside those branches."""

    owed_spans: tuple[Span, ...] = ()


def owed_spans(deferred_paths: set[tuple[str, ...]]) -> tuple[Span, ...]:
    return getattr(deferred_paths, "owed_spans", ())


def span_is_owed(start: int, end: int, deferred_paths: set[tuple[str, ...]]) -> bool:
    return any(a <= start and end <= b for a, b in owed_spans(deferred_paths))


def remaining_spans(
    deferred: Iterable[Span], released: Iterable[Span], *, source_text: str
) -> tuple[Span, ...]:
    """Return the deferred text that is not released, joined over white space."""

    owed = bytearray(len(source_text))
    for start, end in deferred:
        owed[start:end] = b"x" * (end - start)
    for start, end in released:
        owed[start:end] = bytes(end - start)
    spans: list[Span] = []
    for run in re.finditer(rb"x+", owed):
        if spans and not source_text[spans[-1][1] : run.start()].strip():
            spans[-1] = (spans[-1][0], run.end())
        else:
            spans.append(run.span())
    return tuple(spans)


_LABEL = r"\(\s*[A-Za-z0-9]{1,5}\s*\)"
_LEADING_LABELS = re.compile(rf"\s*(?:{_LABEL}\s*)+")
_LABEL_NAME = re.compile(r"\(\s*(\w+)\s*\)")
_OPENING_LABEL = re.compile(rf"(?<![\w.]){_LABEL}")
_LIST_LEAD = re.compile(r"[:\u2014\u2013-]\s*(?=\(\s*([1aAiI])\s*\))")
_LIST_ITEMS = {
    "1": r"\d+",
    "a": r"[a-z]|([a-z])\1",
    "A": r"[A-Z]|([A-Z])\1",
    "i": r"[ivxl]+",
    "I": r"[IVXL]+",
}
_FINITE_VERB = re.compile(
    r"\b(?:is|are|was|were|be|has|have|does|do|shall|must|may|will|can|cannot|"
    r"means?|equals?|appl(?:y|ies)|includes?|receives?)\b",
    re.IGNORECASE,
)
_SUBORDINATE_CLAUSE = re.compile(
    r"\b(?:that|which|who|if|unless)\b[^,;.]*", re.IGNORECASE
)
_SENTENCE_END = re.compile("[.!?][\"'\u201d\u2019)\\]]*$")
_ABBREVIATION_END = re.compile(
    r"\b(?:[A-Z]|[Ss]ecs?|[Nn]os?|[Aa]rts?|[Pp]ars?|[Pp]ub|[Ss]tat|[Rr]egs?|[Rr]ev|"
    r"[Pp]roc|[Ss]upp|[Aa]pp|[Vv]s?|[Dd]ept|Inc|Corp|Co|St|Jan|Feb|Aug|Sept?|Oct|Nov|"
    r"Dec|[Ee]tc)\.$"
)


def sentence_spans(
    clauses: Iterable[tuple[int, int, str]], *, source_text: str
) -> tuple[Span, ...]:
    """Join clauses into sentences.

    The items of a list stay with the words that open it, unless an item that
    follows a full stop is a sentence of its own.
    """

    sentences: list[Span] = []
    open_lists: list[tuple[str, int]] = []
    closed = True
    for start, end, _text in clauses:
        piece = source_text[start:end].rstrip()
        label = _LEADING_LABELS.match(piece)
        if label is not None:
            first = _LABEL_NAME.findall(label.group())[0]
            while open_lists and not re.fullmatch(open_lists[-1][0], first):
                open_lists.pop()
        # "Tips that the worker receives" and "$90 if the worker is a veteran" are
        # items, not sentences.
        if (
            label
            and open_lists
            and not (
                closed and _FINITE_VERB.search(_SUBORDINATE_CLAUSE.sub(" ", piece))
            )
        ):
            opener = open_lists[-1][1]
            sentences[opener:] = [(sentences[opener][0], end)]
        elif closed:
            sentences.append((start, end))
        else:
            sentences[-1] = (sentences[-1][0], end)
        # The first label can be the next clause.
        from_ = max(sentences[-1][0], start - 3)
        for lead in _LIST_LEAD.finditer(source_text, from_, end + 6):
            open_lists.append((_LIST_ITEMS[lead.group(1)], len(sentences) - 1))
        closed = bool(_SENTENCE_END.search(piece)) and not _ABBREVIATION_END.search(
            piece
        )
    return tuple(sentences)


_SECTION_NUMBER = re.compile(
    r"(?:§{1,2}|\b(?:sections?|secs?\.|U\.?\s*S\.?\s*C\.?|C\.?\s*F\.?\s*R\.?)|"
    r"\bus[:/]statutes?/\d+/)\s*(\d\w{1,4}(?:[-.:]\d+[A-Za-z]{0,3})*)"
    r"(?!\w|\s*(?:%|percent|[UC]\.?\s?[SF]\.?))",
    re.IGNORECASE,
)
_UNIT_REFERENCE = re.compile(
    r"\b(?P<this>this\s+)?"
    r"(?P<unit>(?:sub)?(?:section|paragraph|clause|division|part|item|sentence))s?\b"
    rf"(?P<labels>\s*{_LABEL}(?:\s*(?:(?:,|and|or|through|to)\s*)?{_LABEL})*)?",
    re.IGNORECASE,
)
# Before a reference: the sentence states its own rule in full beside the other.
_FREE_REFERENCE = re.compile(
    r"\b(?:purposes\s+of|subject\s+to|provided\s+(?:in|by|under)|used\s+in|"
    r"notwithstanding)\s*$",
    re.IGNORECASE,
)
_OWN_RULE = re.compile(
    r"\b(?:if|unless|when|whenever|provided\s+that|only\s+where)\b|"
    r"[$£€]|\b\d[\d,.]*\s*(?:%|percent\b|dollars?\b)",
    re.IGNORECASE,
)
# "The amount determined (for any month) under this subsection" isn't known without
# the rest of it.
_DETERMINED = re.compile(
    r"\b(?:determined|computed|calculated)\s+(?:[^,;.]{1,40}\s)?under\s*$",
    re.IGNORECASE,
)
_POINTS_BACK = re.compile(
    r"\bso\s+(?:determined|computed|calculated|obtained|adjusted)\b|"
    r"\bthe\s+(?:foregoing|preceding|previous|above|aforementioned|resulting|result|"
    r"remaining|remainder|latter|former|same)\b|"
    r"\b(?:thereof|therefrom|thereto|thereby|thereunder|therein)\b|"
    rf"^\s*(?:{_LABEL}\s*)*(?:it|they|this(?!\s+(?:sub)?section\b)|that|these|those)\b",
    re.IGNORECASE,
)
_SUCH = re.compile(r"\b(?:such|said)\s+(?:an?\s+)?(?!as\b)([\w-]+)", re.IGNORECASE)
_QUANTITY_NOUN = (
    r"(?:amount|credit|deduction|benefit|allotment|"
    r"allowance|payment|tax|rate|percentage|limit|limitation|threshold|exemption|"
    r"exclusion|reduction|increase|adjustment|excess|maximum|minimum|sum|total|value|"
    r"cost|fee|premium|contribution|interest|subsidy|grant|award|supplement|refund|"
    r"standard|level|ratio|income|earnings|resources|assets|expenses|wages|period|"
    r"date|age)s?"
)
_QUANTITY = rf"((?:[\w'\u2019-]+\s+){{0,4}}?{_QUANTITY_NOUN})"
_USED_QUANTITY = re.compile(rf"\b(?:the|that|this|its|their)\s+{_QUANTITY}\b", re.I)
# "No credit shall be allowed under this subsection" uses the credit set before it.
_UNDER_THIS = re.compile(
    rf"\b({_QUANTITY_NOUN})\s+(?:(?:is|shall\s+be|may\s+be)\s+)?(?:not\s+)?"
    r"(?:(?:allowed|allowable|payable|paid|provided|made)\s+)?"
    r"under\s+this\s+(?:sub)?section\b",
    re.IGNORECASE,
)
# `the amount of wages` says itself which amount it means; `the amount` does not.
_OWN_MEANING = re.compile(
    r"\s+(?:of|by|in|that|which|determined|described|specified|paid|equal)\b", re.I
)
_SET_QUANTITY = re.compile(
    rf"\b(?:the|an?)\s+{_QUANTITY}\s+(?:(?:for|of|in)\s+[^,.;]{{0,80}}?\s+)?"
    r"(?:is|are|means?|equals?|shall\s+be|shall\s+equal)\b"
    r"(?!\s+(?:increased|reduced|rounded|adjusted|limited))|"
    '["\u201c]([^"\u201c\u201d]{2,80})["\u201d],?\\s+'
    r"(?:means?|includes?|is|are|has|shall)\b",
    re.IGNORECASE,
)


def _says(text: str, name: str) -> bool:
    pattern = r"\s+".join(re.escape(word) for word in name.split())
    return re.search(rf"(?<!\w){pattern}(?!\w)", text, re.IGNORECASE) is not None


def _reads(text: str) -> tuple[bool, set[str], bool, list[str], list[str]]:
    """Read once: this unit, labels, words that point back, quantities used and set."""

    this_unit, labels = False, set()
    for reference in _UNIT_REFERENCE.finditer(text):
        if not _FREE_REFERENCE.search(text, 0, reference.start()):
            names = _LABEL_NAME.findall(reference.group("labels") or "")
            labels.update(name.lower() for name in names)
            this_unit |= bool(
                reference["this"]
                and not names
                and not (
                    reference["unit"].lower() in {"section", "subsection"}
                    and _OWN_RULE.search(text)
                    and not _DETERMINED.search(text, 0, reference.start())
                )
            )
    # "Such worker" after "if a worker" means the worker of its own sentence.
    such = [
        match[1]
        for match in _SUCH.finditer(text)
        if match[1].lower().rstrip("s") not in text[: match.start()].lower()
    ]
    points_back = _POINTS_BACK.search(text) is not None or bool(such)
    used = [
        match.group(1)
        for match in _USED_QUANTITY.finditer(text)
        if " " in match.group(1) or not _OWN_MEANING.match(text, match.end())
    ]
    used.extend(such)
    used.extend(match[1] for match in _UNDER_THIS.finditer(text))
    set_ = [quantity or term for quantity, term in _SET_QUANTITY.findall(text)]
    return this_unit, labels, points_back, used, [name for name in set_ if " " in name]


def awaited_sections(reason: str, *, corpus_citation_path: str) -> set[str]:
    """Return the section numbers a reason names, without the unit's own."""

    unit = corpus_citation_path.split("/")
    own = {*unit, *map(".".join, zip(unit, unit[1:], strict=False))}
    return set(_SECTION_NUMBER.findall(reason)) - own


def released_sentences(
    spans: Sequence[Span],
    *,
    source_text: str,
    awaited: set[str],
    path: tuple[str, ...],
    needs_dependency: Callable[[str], bool],
) -> tuple[Span, ...]:
    """Return the sentences of one deferred branch that its deferral accounts for.

    All of them when no single sentence binds the reason (a runtime gap, a
    repeal): then nothing tells the sentences apart.
    """

    texts = [source_text[start:end] for start, end in spans]
    released = {index for index, text in enumerate(texts) if needs_dependency(text)}
    if not released:
        return tuple(spans)
    # The branch can cite an awaited section again in other words.
    released |= {
        index
        for index, text in enumerate(texts)
        if any(_says(text, number) for number in awaited)
    }
    reads = [_reads(text) for text in texts]
    # The labels that a reference to a sentence can use.
    labels: list[set[str]] = []
    for text in texts:
        # A heading or a list lead can precede the first paragraph. Skip
        # labels in references, including chains like paragraph (2)(A).
        unreferenced = _UNIT_REFERENCE.sub(" ", text)
        unreferenced = re.sub(rf"\b\d\w*(?:\s*{_LABEL})+", " ", unreferenced)
        own = {
            label.strip("() ").lower() for label in _OPENING_LABEL.findall(unreferenced)
        }
        if not own and labels:
            own = labels[-1]
        labels.append(own | set(path[-1:]))
    pending = sorted(released)
    while pending:
        origin = pending.pop()
        for index, (this_unit, named, points_back, used, _set) in enumerate(reads):
            if index not in released and (
                this_unit
                or named & labels[origin]
                or (index == origin + 1 and points_back)
                or any(_says(texts[index], name) for name in reads[origin][4])
                or (index > origin and any(_says(texts[origin], name) for name in used))
            ):
                released.add(index)
                pending.append(index)
    return tuple(spans[index] for index in sorted(released))
