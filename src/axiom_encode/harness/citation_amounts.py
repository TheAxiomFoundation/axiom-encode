"""Where a citation's list of numbers ends and an amount begins.

`Under chapter 51 and 100 hours of work` cites one chapter and states an amount.
The citation patterns of the tokenizer and of numeric recall also read lists
(`chapters 51 and 100`), so they take the 100 along. `citation_end` finds the first
number of such a match that is an amount. A number of a citation must never be asked
for or be evidence: where the text leaves it open, the number stays in the citation.

A citation needs the second number of a plural (`sections 3101 and 3111`), the number
that `and` or `or` closes a list with, and the end of a range (`parts 2 to 4`). Such a
number is an amount only

- before a rate or money: `sections 651, 661, and 60 percent`, `§§ 8, 9 und 100 €`;
- before a time with a word that orders time: `sections 3, 4, and 90 days after the
  notice`, but not `sections 206 and 207 hours worked are paid`;
- in `5 or more members`.

A singular has one number (`chapter 51`), and a list is complete once `and` or `or`
closed it. After a section with a point no whole number is a section (`§ 273.2, 30
days`). There a number is an amount before any unit of time too, and so are the
numbers that share its unit: `100 to 120 hours`, `30, 60, and 90 days`.

People are the subject of a sentence as often as they are counted: `part 271 and 273
households must report`. So a count of people is an amount only where the citation
needs no number and a comma stands before it: `7 CFR § 273.9, 7 persons`.
"""

from __future__ import annotations

import re
from typing import NamedTuple

_BLANKS = r"[ \t\u00a0\u2007\u2009\u202f]{0,8}"
_GAP = rf"{_BLANKS}(?:\r?\n{_BLANKS})?"
# An English unit starts with a small letter: `273.4 Days of absence` is a heading.
_SMALL = r"(?-i:(?![A-Z]))"
_PERIOD = r"(?:minute|hour|day|week|month|quarter|year)"
_PEOPLE = (
    rf"{_SMALL}(?:persons|people|members|children|adults|households|dependents"
    r"|individuals|families)\b"
)
_FOREIGN_RATE_OR_MONEY = (
    r"(?:€|(?:euros?|EUR|DKK|kroner)\b(?!-))(?!\s*\d)"
    r"|(?:Prozent|vom\s{1,8}Hundert|(?-i:pct)|procent|pour\s{1,8}cent)\b"
)
_FOREIGN_TIME = (
    r"(?:(?:Arbeits|Kalender|Werk)?tage?n?|Stunden?|Wochen?|Monate?n?|Jahre?n?"
    r"|dage|uger|måneder|år|jours?|semaines?|mois|ans|dagen|weken|maanden|jaar)\b"
)
#: The unit after a number. `sure` says so in every place, `time` and `people` do
#: only where the citation does not need the number.
_UNIT = re.compile(
    rf"{_GAP}(?:(?P<sure>%|{_FOREIGN_RATE_OR_MONEY}"
    # In `4 $500` and `273.4 USD 500` the currency belongs to the next number.
    rf"|(?:[$£¥]|-?(?:USD|GBP|CAD|AUD|NZD|{_SMALL}(?:dollars?|cents?|pounds?|pence))\b)"
    rf"(?!\s*\d)|-?{_SMALL}(?:percent|per\s{{1,8}}cent(?:um)?|hundred|thousand|million"
    # `6 or more members`, but not `273.4 or more stringent law`.
    r"|billion)\b|or\s{1,8}(?:more|less|fewer)\s{1,8}"
    rf"(?:{_PEOPLE}|{_SMALL}(?:{_PERIOD}s|dollars|percent)\b))"
    # `30 days`, `10 day notice` and `100-hour weeks`, but no `226 day care homes`.
    rf"|(?P<time>{_FOREIGN_TIME}|-{_PERIOD}s?\b|{_SMALL}"
    r"(?:(?:business|calendar|consecutive|full|school|working)\s{1,8})?"
    rf"{_PERIOD}(?:s\b|(?=\s{{1,8}}(?:period|limit|notice|week|workweek)s?\b)))"
    r"(?P<order>\s{1,8}(?:after|before|from|following|prior|later|earlier|nach|vor|ab"
    rf"|seit)\b)?|(?P<people>{_PEOPLE}))",
    re.IGNORECASE,
)
_ONE_PERIOD = re.compile(rf"{_GAP}{_PERIOD}\b", re.IGNORECASE)
_WORDS = {"one": 1, "two": 2, "four": 4, "five": 5, "six": 6, "nine": 9, "ten": 10}
_NUMBER = re.compile(
    # Only the euro reader combines the groups of `1 000 Euro`.
    rf"(?P<grouped>\d{{1,3}}(?:[ \u00a0\u202f]\d{{3}})+)(?={_GAP}(?:€|euros?\b|EUR\b))"
    r"|(?P<decimal>\d+(?:\.\d{3})*,\d+)"
    rf"(?={_GAP}(?:{_FOREIGN_RATE_OR_MONEY}|{_FOREIGN_TIME}))"
    r"|(?P<figure>\d+(?:,\d{3}(?!\d))*(?:\.\d+)*)"
    # The number words that the reference patterns read as a label (`Part IV`).
    r"|(?P<word>" + "|".join(_WORDS) + r")\b",
    re.IGNORECASE,
)
_HEAD = re.compile(
    r"\s*(?:\d+\s+(?:U\.?\s*S\.?\s*C\.?|USC|C\.?\s*F\.?\s*R\.?|CFR|C\.?\s*C\.?\s*R\.?"
    r"|CCR)\s+)?(?P<name>§{1,2}|(?:sub-)?[^\W\d_]+)?\.?\s*",
    re.IGNORECASE,
)
_SINGULAR = frozenset(
    "§ s sec section article regulation paragraph part chapter schedule subparagraph "
    "sub-paragraph subsection column step".split()
)
_PLURAL = frozenset({"§§"} | {f"{name}s" for name in _SINGULAR - {"§", "s"}})
_SECTION = re.compile(r"(\d+[a-z]*(?:[.-]\d+[a-z]*)*)(?:\([a-z0-9]+\))*", re.IGNORECASE)
_THOUSANDS = re.compile(r"\d{1,3}(?:,\d{3}(?!\d))+")
_LABEL = re.compile(r"(?:\([a-z0-9]+\))+|[a-z]{1,4}\b", re.IGNORECASE)
_JOINT = re.compile(
    r"\s*(?:(?P<comma>,)(?P<blank>\s*)(?:(?P<last>and|or|und|oder)\s+)?"
    r"|(?P<closing>and|or|und|oder)\s*|(?P<range>to|through|bis)\s+|(?P<dash>[-–—])\s*)",
    re.IGNORECASE,
)
_MEASURED = frozenset({"sure", "time"})


class _Number(NamedTuple):
    """A further number of a citation's list, or a label (`IV`), which has no value."""

    #: What joins it to the one before: `comma`, `closing` (`and`, `or`) or `range`.
    joint: str
    #: Where the citation ends if this number is an amount.
    cut: int
    #: Whether the number before can share its unit: `30, 60 days`, but not `30,60
    #: days`, which would read as 30.6.
    apart: bool
    #: Joined by `or` or a range.
    alternative: bool
    end: int
    value: float | None = None
    #: The unit that follows it, `dash` for the 7 of `273.9-7 days`, or nothing.
    unit: str = ""


def _is_whole(value: float | None) -> bool:
    return value is not None and value == int(value)


def _number_and_unit(text: str, start: int) -> tuple[int, float, str] | None:
    """The end, the value and the unit of the number at `start`."""

    number = _NUMBER.match(text, start)
    if number is None:
        return None
    raw, end = number.group().lower(), number.end()
    if number["word"]:
        value = float(_WORDS[raw])
    elif number["decimal"]:
        value = float(raw.replace(".", "").replace(",", "."))
    else:
        whole, *decimals = re.sub(r"[ ,\u00a0\u202f]", "", raw).split(".")
        value = float(f"{whole}.{''.join(decimals)}")
    unit = _UNIT.match(text, end)
    if unit is None:
        one_period = value == 1 and _ONE_PERIOD.match(text, end) is not None
        return end, value, "time" if one_period else ""
    if unit["people"]:
        return end, value, "people"
    # `Nummern 1 und 2 100 Euro` states 100, not 2100, if the list needs its 2.
    sure = (unit["sure"] or unit["order"]) and not number["grouped"]
    return end, value, "sure" if sure else "time"


def _amount_after_dash(text: str, section: re.Match[str]) -> int | None:
    """Where the 7 of `273.9-7 days` starts. `10 CCR 2506-1` has no point."""

    front, dash, _tail = section[1].rpartition("-")
    if not dash or "." not in front:
        return None
    start = section.start() + len(front) + 1
    number = _number_and_unit(text, start)
    return start if number is not None and number[2] in _MEASURED else None


def _further_numbers(text: str, position: int) -> list[_Number]:
    """The list from `position` to the first number with a unit, which can stand after
    the end of the pattern's match."""

    numbers: list[_Number] = []
    while (joint := _JOINT.match(text, position)) is not None:
        start = joint.end()
        closing = joint["last"] or joint["closing"]
        kind = "closing" if closing else "comma" if joint["comma"] else "range"
        joined = {
            "joint": kind,
            "cut": start if joint["dash"] else position,
            "apart": kind != "comma" or bool(joint["blank"]),
            "alternative": kind == "range" or (closing or "").lower() in {"or", "oder"},
        }
        read = _number_and_unit(text, start)
        if read is None:
            label = _LABEL.match(text, start)
            if label is None:
                break
            numbers.append(_Number(**joined, end=label.end()))
        else:
            stop, value, unit = read
            section = _SECTION.match(text, start)
            if section is not None and (cut := _amount_after_dash(text, section)):
                numbers.append(_Number(kind, cut, False, False, cut, unit="dash"))
                break
            if section is not None and section.end() > stop:  # `1396b`, `26-2-109`
                stop, value = section.end(), None
            numbers.append(_Number(**joined, end=stop, value=value, unit=unit))
            if unit:
                break
        position = numbers[-1].end
    return numbers


def citation_end(match: re.Match[str]) -> int:
    """Where the citation that a pattern matched ends: at its end, or before the first
    number that is an amount."""

    text, end = match.string, match.end()
    head = _HEAD.match(text, match.start())
    assert head is not None  # every part of it is optional
    name = (head["name"] or "").lower()
    singular, plural = name in _SINGULAR, name in _PLURAL
    first = _SECTION.match(text, head.end())
    point = first is not None and "." in first[1]
    if first is not None and (cut := _amount_after_dash(text, first)) is not None:
        return min(cut, end)
    # Numeric recall deletes the section of `7 CFR § 273.10`, new line, `1,751 dollars`.
    # What then stands in its place is one number.
    opening = (
        _THOUSANDS.match(text, head.end()) or first or _LABEL.match(text, head.end())
    )
    numbers = _further_numbers(text, opening.end() if opening else head.end())

    # The unit that each number has or shares, and shares with the next one directly.
    shared = [number.unit for number in numbers]
    near = list(shared)
    for index in range(len(numbers) - 2, -1, -1):
        number, following = numbers[index], numbers[index + 1]
        if (
            not _is_whole(number.value)
            or not following.apart
            # `chapter 7 or 13, 180 days`: the comma stands after a closed list.
            or (number.joint, following.joint) == ("closing", "comma")
            and following.unit
            # `lower the tax in section 3101 and 3111 to 5 percent` names no range.
            or (following.joint == "range" and number.value > (following.value or 0))
        ):
            continue
        shared[index] = shared[index + 1]
        if following.alternative:
            near[index] = following.unit

    closed = False
    for index, number in enumerate(numbers):
        if point and not _is_whole(number.value):
            amount = number.unit == "sure"
        elif singular or plural and closed or point:
            unit = shared[index]
            amount = unit in _MEASURED or (
                unit == "people"
                and number.joint == "comma"
                # `section 1612, 1613, or 1641 individuals` can be three sections.
                and (point or number.unit == "people")
            )
        elif closed:
            # Without a plural word a comma after `and` can go on with the list: `7 CFR
            # 273 and 274, 275, and 90 days`.
            amount = near[index] in _MEASURED
        elif number.joint != "comma" or (plural and index == 0):
            amount = number.unit == "sure"
        else:
            amount = number.unit in _MEASURED
        if amount or number.unit == "dash":
            return min(number.cut, end)
        closed = closed or number.joint == "closing"
    return end


def blank_citation(match: re.Match[str]) -> str:
    """The citation as blanks. An amount at the end of its list stays."""

    kept = citation_end(match) - match.start()
    return " " * kept + match.group()[kept:]


def delete_citation(match: re.Match[str]) -> str:
    """Nothing, or the amount at the end of the list in its place."""

    return "" if citation_end(match) == match.end() else blank_citation(match)
