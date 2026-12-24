"""Read a statute outline that has upper-roman items, when only one reading fits.

``(I)`` is the letter after ``(H)`` and the first upper-case roman numeral. The
general outline reader takes it as a letter. This reader takes it as a roman
numeral, and only for a text in which every marker leaves no choice. It returns
nothing for any other text, and the caller then keeps its earlier reading.

A text is read only when all of this holds:

* The citation path is under a jurisdiction whose order of levels is known.
* Every line that opens with a label opens with parenthesized labels only.
* The first label of every list is the first of its kind, every later label is
  the next one, and every list sits one level below the label before it.
* Exactly one assignment of labels to levels satisfies that.
* At least one list of upper-case roman numerals has a second item.
* No list of roman numerals or doubled letters has only one item, which could
  also be the next letter of a shallower list.
* No list opens after an unlabelled line, which may close the level above it.
* No labelled line can be the rest of a wrapped cross-reference. A line that
  names a provision and ends in a comma, or ends in an abbreviation such as
  "No.", may run on into the next line.
* No label inside a line can be the next item of the outline, and none that
  follows a sentence stop, a dash or its line's own label can be an item at all.
* No label stands inside double quotes.
* The text has at most ``_MAX_LABELS`` labels at the start of its lines.

The recognizer uses this reader only for records that somebody has compared
(``_STRICT_STATUTE_OUTLINE_RECORDS`` in ``source_completeness``).
"""

from __future__ import annotations

import re
from typing import NamedTuple

_US_CODE_LEVELS = (
    "lower-alpha",
    "numeric",
    "upper-alpha",
    "roman",
    "upper-roman",
    "item",
    "subitem",
)
_COLORADO_LEVELS = ("numeric", "lower-alpha", "upper-roman", "upper-alpha")
# The levels at which a stored body may start, by citation path prefix. A body
# holds a section, or one subsection of it without its own label.
_LEVELS_BY_PREFIX = (
    ("us/statute/", _US_CODE_LEVELS, (0, 1)),
    ("us-co/statute/", _COLORADO_LEVELS, (0,)),
)

_LINE_MARKER = re.compile(
    r"[ \t]*(?P<marker>\([A-Za-z0-9]+\)(?:[ \t]*\([A-Za-z0-9]+\))*)"
)
_LABEL = re.compile(r"\(([A-Za-z0-9]+)\)")
# A line that opens with some other label, such as "a)", "1.", "(1.5)", "(A-1)".
_OTHER_LINE_LABEL = re.compile(
    r"\s*(?:\(\s|[(\[][^\s()]{1,12}[)\]]|[A-Za-z0-9]{1,5}[.)](?:\s|$)|[-*•–§])"
)
_CLOSED_LINE = re.compile(
    r"(?:[.!?]|(?:[;:,—–]|(?<![A-Za-z0-9])-)(?:[ \t]*(?:and|or))?)[ \t]*$"
)
_CONTINUES_REFERENCE = re.compile(
    r"[ \t]*(?:[,;.)]|(?:of|or|and|through|above|below)\b|to[ \t]*\()"
)
_CITATION_NOUN = (
    r"\b(?:sub)?(?:section|paragraph|subparagraph|clause|item|title|part|chapter|"
    r"division)s?\b"
)
_ENDS_IN_COMMA = re.compile(r",(?:[ \t]*(?:and|or))?[ \t]*$")
_NAMES_A_PROVISION = re.compile(
    rf"{_CITATION_NOUN}|§|\([A-Za-z0-9]+\)", flags=re.IGNORECASE
)
_ENDS_IN_NUMBER = re.compile(r"\b\d[\w.-]{0,12}[ \t]*,(?:[ \t]*(?:and|or))?[ \t]*$")
_ENDS_IN_ABBREVIATION = re.compile(
    r"(?:\b(?:nos?|(?:sub)?(?:secs?|pars?|paras?|cls?|chs?|chap|pts?|divs?)|arts?|"
    r"tit|pp?|cf|vs?|seq|stat|pub|supp|(?:[a-z]\.)+[a-z])|§)\.[ \t]*$",
    flags=re.IGNORECASE,
)
_STOPS = frozenset(".!?;:—–")
# A label inside a line is a reference when a citation noun, a section number or
# another label of the same reference stands right before it.
_REFERENCE_BEFORE = re.compile(
    rf"(?:{_CITATION_NOUN}\s+|\b\d[\w.-]{{0,12}}|\([A-Za-z0-9]+\))$",
    flags=re.IGNORECASE,
)
_ROMAN = re.compile(r"(?=[ivxlc])(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})")
_SINGLE_ITEM_IS_DOUBTFUL = frozenset({"roman", "upper-roman", "item", "subitem"})
_REFERENCE_WINDOW = 32
_MAX_READINGS = 8
_MAX_LABELS = 5000


_State = tuple[tuple[int, int], ...]


class _Reading(NamedTuple):
    """The open levels after a label, linked to the reading of the label before."""

    state: _State
    before: _Reading | None


class StrictOutlineLabel(NamedTuple):
    marker_start: int
    path: tuple[str, ...]
    label: str
    category: str


def _ordinal(label: str, category: str) -> int | None:
    """The place of ``label`` in a list of ``category``, from 1, or ``None``."""

    if category == "numeric":
        return int(label) if re.fullmatch(r"[1-9][0-9]{0,3}", label) else None
    if category in {"lower-alpha", "upper-alpha"}:
        right_case = label.islower() if category == "lower-alpha" else label.isupper()
        if not right_case or label != label[0] * len(label) or len(label) > 2:
            return None
        return ord(label[0].lower()) - 96 + 26 * (len(label) - 1)
    if category in {"item", "subitem"}:
        right_case = label.islower() if category == "item" else label.isupper()
        if len(label) != 2 or label[0] != label[1] or not right_case:
            return None
        return ord(label[0].lower()) - 96
    if not (label.islower() if category == "roman" else label.isupper()):
        return None
    lowered = label.lower()
    if _ROMAN.fullmatch(lowered) is None:
        return None
    values = [{"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}[c] for c in lowered]
    return sum(
        -value if any(later > value for later in values[index + 1 :]) else value
        for index, value in enumerate(values)
    )


def _next_states(
    state: _State,
    label: str,
    levels: tuple[str, ...],
    root_levels: tuple[int, ...],
) -> list[_State]:
    """Each way ``label`` can follow ``state``, the open (level, ordinal) pairs."""

    if not state:
        return [
            ((level, 1),)
            for level in root_levels
            if _ordinal(label, levels[level]) == 1
        ]
    states = [
        (*state[:depth], (level, ordinal + 1))
        for depth, (level, ordinal) in enumerate(state)
        if _ordinal(label, levels[level]) == ordinal + 1
    ]
    child = state[-1][0] + 1
    if child < len(levels) and _ordinal(label, levels[child]) == 1:
        states.append((*state, (child, 1)))
    return states


def _line_is_closed(line: str, names_a_provision: bool) -> bool:
    """Whether a labelled line can follow ``line``, or continues its sentence.

    ``names_a_provision`` says whether the text since the last label at the start
    of a line cites one, so that a reference may still be open at a comma.
    """

    marker = _LINE_MARKER.match(line)
    body_start = 0 if marker is None else marker.end()
    if _ENDS_IN_COMMA.search(line, body_start) and (
        names_a_provision or _ENDS_IN_NUMBER.search(line, body_start)
    ):
        return False
    if _ENDS_IN_ABBREVIATION.search(line, body_start):
        return False
    return (marker is not None and marker.end() == len(line)) or (
        _CLOSED_LINE.search(line) is not None
    )


def _label_can_be_inline_item(line: str, body_start: int, label_start: int) -> bool:
    """Whether a label inside a line stands where a new item could start."""

    before = label_start - 1
    while before >= body_start and line[before].isspace():
        before -= 1
    while before >= body_start and line[before] in "\"'”’":
        before -= 1
    return before < body_start or line[before] in _STOPS


def strict_statute_outline(
    source_text: str, corpus_citation_path: str
) -> tuple[StrictOutlineLabel, ...]:
    """Return the labels of the one outline ``source_text`` can have, or nothing."""

    scheme = next(
        (
            (levels, roots)
            for prefix, levels, roots in _LEVELS_BY_PREFIX
            if corpus_citation_path.startswith(prefix)
        ),
        None,
    )
    if scheme is None or "(II)" not in source_text:
        return ()
    levels, root_levels = scheme

    readings = [_Reading((), None)]
    labels: list[tuple[int, str]] = []
    previous_line = ""
    names_a_provision = False  # since the last label at the start of a line
    loose_line = False  # an unlabelled line stands after the last labelled one
    quote_depth = 0
    straight_quote_open = False
    offset = 0
    # Only a line feed starts a line for the general reader's markers.
    for line in source_text.split("\n"):
        line_start, offset = offset, offset + len(line) + 1
        if not line.strip():
            continue
        match = _LINE_MARKER.match(line)
        body_start = 0
        if match is None:
            if _OTHER_LINE_LABEL.match(line):
                return ()
            loose_line = True
        else:
            body_start = match.end()
            after = line[body_start:]
            if (
                quote_depth
                or straight_quote_open
                or (
                    previous_line
                    and not _line_is_closed(previous_line, names_a_provision)
                )
                or (after and not after[0].isspace())
                or _CONTINUES_REFERENCE.match(after)
            ):
                return ()
            for label in _LABEL.findall(match["marker"]):
                extended = []
                for reading in readings:
                    state = reading.state
                    for following in _next_states(state, label, levels, root_levels):
                        if loose_line and len(following) > len(state) > 0:
                            return ()
                        extended.append(_Reading(following, reading))
                if not extended or len(extended) > _MAX_READINGS:
                    return ()
                readings = extended
                labels.append((line_start + match.start("marker"), label))
                if len(labels) > _MAX_LABELS:
                    return ()
                loose_line = False
            names_a_provision = False
        names_a_provision = names_a_provision or (
            _NAMES_A_PROVISION.search(line, body_start) is not None
        )
        for inline in _LABEL.finditer(line, body_start):
            if _label_can_be_inline_item(line, body_start, inline.start()):
                return ()
            window_start = max(body_start, inline.start() - _REFERENCE_WINDOW)
            if _REFERENCE_BEFORE.search(line, window_start, inline.start()):
                continue
            if any(
                _next_states(reading.state, inline[1], levels, root_levels)
                for reading in readings
            ):
                return ()
        for quote in re.findall(r'["“”]', line):
            if quote == '"':
                straight_quote_open = not straight_quote_open
            else:
                quote_depth = max(0, quote_depth + (1 if quote == "“" else -1))
        previous_line = line.rstrip()

    if len(readings) != 1:
        return ()
    states: list[_State] = []
    link: _Reading | None = readings[0]
    while link is not None and link.state:
        states.append(link.state)
        link = link.before
    states.reverse()
    if not any(levels[state[-1][0]] == "upper-roman" for state in states):
        return ()

    for state, following in zip(states, (*states[1:], ()), strict=True):
        # The lists that the next label closes, and the text closes the rest.
        for depth, (level, ordinal) in enumerate(state):
            closes = len(following) <= depth or following[depth][0] != level
            if closes and ordinal == 1 and levels[level] in _SINGLE_ITEM_IS_DOUBTFUL:
                return ()

    outline: list[StrictOutlineLabel] = []
    path: tuple[str, ...] = ()
    for (start, label), state in zip(labels, states, strict=True):
        path = (*path[: len(state) - 1], label.lower())
        outline.append(
            StrictOutlineLabel(start, path, f"({label})", levels[state[-1][0]])
        )
    return tuple(outline)
