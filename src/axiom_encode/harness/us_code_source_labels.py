"""Read the ``source:`` of a rule as a citation inside one unit of the U.S. Code.

The Code numbers the parts of a section in one order: (a), (1), (A), (i), (I),
(aa), (AA). So the form of a label says at which level it stands. In
``42 USC 18795a(c)(4), (A)(i)-(ii), (C)(i)(I)``, (A) can only be a subparagraph,
and the subparagraph of the provision cited last is (c)(4)(A).

A source is read whole or not at all. Anything that this grammar does not know
gives ``None``, and the caller keeps the reading that it has.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from axiom_encode.edition_address import own_address_as_place, place_in_the_law

_LEVEL_COUNT = 7
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10}
_RANGE_LIMIT = 25

_CHAIN = r"(?:\([A-Za-z0-9]{1,6}\))+"
_RANGE = r"(?:\s*(?:[-–—]|through|thru|to)\s*(?P<last>\([A-Za-z0-9]{1,6}\)))?"
_LEVEL_NAMES = (
    "subsection",
    "paragraph",
    "subparagraph",
    "clause",
    "subclause",
    "item",
    "subitem",
)
# "(A)(i)-(ii)", "paragraph (1)", "including paragraphs (1) and (2)".
_ITEM = re.compile(
    r"(?P<including>including\s+)?"
    rf"(?:(?P<level>{'|'.join(_LEVEL_NAMES)})s?\s+)?(?P<chain>{_CHAIN}){_RANGE}"
)
# The words of a provision before its first label. They are part of the provision.
_CHAPEAU = re.compile(r"\s*chapeau(?![A-Za-z0-9-])")
_SEPARATOR = re.compile(r"\s*(?:[,;]\s*(?:and\s+|or\s+)?|\s(?:and|or)\s+|\n\s*)")
# A remark on the citation in lower case: "proviso", "second sentence". It holds no
# number, no label and none of the usual words below for a part of the law ("section
# twelve"). A bare word that names other law ("hipaa") still passes.
_REMARK = re.compile(r"[a-z]+(?:[ -][a-z]+)*")
_PART_OF_THE_LAW = re.compile(
    rf"(?:{'|'.join(_LEVEL_NAMES)}|section|part|subpart|chapter|subchapter|title"
    r"|subtitle|act|law|code|note|rule|regulation|order)s?"
)
_CODE_NAME = r"(?:USC|U\.\s?S\.\s?C\.)"


@dataclass(frozen=True)
class UnitSourceLabel:
    """The provisions that a source names, relative to the unit.

    ``()`` is the unit itself. ``remarks`` tells that words follow the citation.
    """

    paths: tuple[tuple[str, ...], ...]
    remarks: bool


def _roman(label: str) -> int | None:
    text = label.lower()
    if not text or any(letter not in _ROMAN_VALUES for letter in text):
        return None
    total = 0
    for letter, following in zip(text, [*text[1:], ""], strict=True):
        value = _ROMAN_VALUES[letter]
        total += -value if value < _ROMAN_VALUES.get(following, 0) else value
    return total if _roman_text(total) == text else None


def _roman_text(value: int) -> str:
    text = ""
    for size, numeral in ((10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while value >= size:
            text += numeral
            value -= size
    return text


def _levels(label: str) -> frozenset[int]:
    """Return the levels (1 to 7) at which the Code prints a label of this form."""

    if re.fullmatch(r"\d+[A-Z]*", label):
        return frozenset({2})
    if not label.isalpha() or not (label.islower() or label.isupper()):
        return frozenset()
    lower = label.islower()
    levels = set()
    if len(label) == 1:
        levels.add(1 if lower else 3)
    if len(label) == 2 and label[0] == label[1]:
        # A long section goes on after (z) with (aa), and a long paragraph after (Z).
        levels.update({1, 6} if lower else {3, 7})
    if _roman(label) is not None:
        levels.add(4 if lower else 5)
    return frozenset(levels)


def _chain_level(labels: Sequence[str]) -> frozenset[int]:
    """Return the levels at which a chain such as ``(A)(i)`` can begin."""

    return frozenset(
        start
        for start in range(1, _LEVEL_COUNT + 2 - len(labels))
        if all(start + step in _levels(label) for step, label in enumerate(labels))
    )


def _siblings(first: str, last: str, level: int) -> tuple[str, ...] | None:
    """Return the labels after ``first`` up to ``last`` at one level."""

    def value(label: str) -> int | None:
        if level not in _levels(label):
            return None
        if level == 2:
            return int(label) if label.isdigit() else None
        if level in {4, 5}:
            return _roman(label)
        return ord(label.lower()) if len(label) == 1 else None

    low, high = value(first), value(last)
    if low is None or high is None or not 0 < high - low < _RANGE_LIMIT:
        return None
    if level == 2:
        return tuple(str(number) for number in range(low + 1, high + 1))
    if level in {4, 5}:
        return tuple(_roman_text(number) for number in range(low + 1, high + 1))
    return tuple(chr(number) for number in range(low + 1, high + 1))


def read_unit_source_label(source: str, unit_path: str) -> UnitSourceLabel | None:
    """Read ``source`` if it names provisions of the unit ``unit_path`` only.

    The source has to begin with a full citation of the unit or of a provision in
    it. Then come more labels, each with one possible place, and at the end
    remarks in words.
    """

    source = own_address_as_place(source, unit_path.strip().rstrip("/"))
    parts = place_in_the_law(unit_path.strip().rstrip("/")).split("/")
    if len(parts) < 4 or parts[:2] != ["us", "statute"] or not parts[2].isdigit():
        return None
    title, section, *scope = parts[2:]
    unit = tuple(label.lower() for label in scope)
    if not re.fullmatch(r"\d[A-Za-z0-9-]*", section):
        return None
    spelled = "[-–]".join(re.escape(piece) for piece in section.split("-"))
    citation = re.compile(
        rf"(?:{title}\s+{_CODE_NAME}\s+(?:§\s*)?{spelled}"
        rf"|us/statutes?/{title}/{spelled}|us:statutes/{title}/{spelled})"
        rf"(?P<path>(?:/[A-Za-z0-9]{{1,6}})*)(?P<chain>(?:{_CHAIN})?)(?![A-Za-z0-9/(])"
        r"(?![-–][A-Za-z0-9])"
    )

    def cited_labels(match: re.Match[str]) -> tuple[str, ...]:
        return (
            *(part for part in match.group("path").split("/") if part),
            *re.findall(r"\(([A-Za-z0-9]+)\)", match.group("chain")),
        )

    text = source.strip().rstrip(".")
    head = citation.match(text)
    if head is None:
        return None
    labels = cited_labels(head)
    # A section without subsections begins with (1), so (1) is its first level. The
    # first label that is printed tells which of the two the section is.
    base: int | None = None

    def fits(path: tuple[str, ...]) -> bool:
        """Tell whether each label of a full citation has the form of its level."""

        nonlocal base
        if not path:
            return True
        if base is None:
            base = 2 if path[0][0].isdigit() else 1
        return all(
            base + depth in _levels(label.lower()) | _levels(label.upper())
            for depth, label in enumerate(path)
        )

    if not fits(tuple(scope)) or not fits(labels):
        return None
    paths: list[tuple[str, ...]] = []
    anchor = labels

    def add(path: tuple[str, ...]) -> bool:
        lowered = tuple(label.lower() for label in path)
        if lowered[: len(unit)] != unit:
            return False
        paths.append(lowered[len(unit) :])
        return True

    def add_range(path: tuple[str, ...], last: str | None) -> tuple[str, ...] | None:
        if last is None:
            return path
        siblings = None
        if path and base is not None:
            siblings = _siblings(path[-1], last, base + len(path) - 1)
        if siblings is None or not all(add((*path[:-1], s)) for s in siblings):
            return None
        return (*path[:-1], last)

    if not add(anchor):
        return None
    position = head.end()
    first_range = re.compile(_RANGE).match(text, position)
    if first_range.group("last") is not None:
        moved = add_range(anchor, first_range.group("last").strip("()"))
        if moved is None:
            return None
        anchor, position = moved, first_range.end()
    remarks = False
    # After "including", each label stands below the provision before that word.
    top = 1
    while position < len(text):
        separator = _SEPARATOR.match(text, position)
        if separator is None:
            chapeau = _CHAPEAU.match(text, position)
            if chapeau is None or remarks:
                return None
            position = chapeau.end()
            continue
        position = separator.end()
        if not remarks:
            if (chapeau := _CHAPEAU.match(text, position)) is not None:
                position = chapeau.end()
                continue
            if (again := citation.match(text, position)) is not None:
                path, last, position = cited_labels(again), None, again.end()
                tail = re.compile(_RANGE).match(text, position)
                if tail.group("last") is not None:
                    last, position = tail.group("last"), tail.end()
                if not fits(path):
                    return None
                top = 1
            elif (item := _ITEM.match(text, position)) is not None:
                chain = tuple(re.findall(r"\(([A-Za-z0-9]+)\)", item.group("chain")))
                if base is None:
                    starts = _chain_level(chain) & {1, 2}
                else:
                    # A label stands at most one level below the last citation.
                    below = base + len(anchor)
                    if item.group("including"):
                        top = below
                    starts = _chain_level(chain) & set(range(max(base, top), below + 1))
                if name := item.group("level"):
                    starts &= {_LEVEL_NAMES.index(name) + 1}
                if len(starts) != 1:
                    return None
                (start,) = starts
                base = start if base is None else base
                path = (*anchor[: start - base], *chain)
                last, position = item.group("last"), item.end()
            else:
                path = None
            if path is not None:
                if not add(path):
                    return None
                moved = add_range(path, last.strip("()") if last else None)
                if moved is None:
                    return None
                anchor = moved
                continue
        remark = _REMARK.match(text, position)
        # In "subsection b", the "b" is a label without its brackets.
        if remark is None or any(
            _levels(word) or _PART_OF_THE_LAW.fullmatch(word)
            for word in re.split("[ -]", remark.group(0))
        ):
            return None
        remarks = True
        position = remark.end()
    return UnitSourceLabel(tuple(dict.fromkeys(paths)), remarks)
