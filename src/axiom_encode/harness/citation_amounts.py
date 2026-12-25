"""Where a citation's list of numbers ends and an amount begins.

`Under chapter 51 and 100 hours of work` cites one chapter and states an amount.
The citation patterns of the tokenizer and of numeric recall also read lists
(`chapters 51 and 100`), so they take the 100 along. `citation_end` finds the first
number of such a match that is an amount. The unit after the number decides first:

- A rate makes its number an amount in every place: `sections 651, 661, and 60 percent`.
- A time or a currency can also belong to the words that follow: `parts 206 and 207
  hours worked are paid`. It makes an amount only where the citation needs no further
  number (`_starts_an_amount`).
- People are the subject as often as they are counted: `part 271 and 273 households must
  report`. They make an amount only after a comma, of a number that is much lower than
  the one before it: `7 CFR § 273.9, 7 persons`.

The numbers of a rising series go with the last one: `30, 60, and 90 days`. Where the
text leaves it open, the number stays in the citation. A number of a citation that is
asked for, or that counts as evidence, is worse than an amount that is still missed.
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
_PERCENT = rf"{_SMALL}(?:percent|per\s{{1,8}}cent(?:um)?)\b"
_FOREIGN_PERCENT = r"(?:Prozent|vom\s{1,8}Hundert|(?-i:pct)|procent|pour\s{1,8}cent)\b"
_EURO = r"(?:€|(?:euros?|EUR)\b)"
_FOREIGN_TIME = (
    r"(?:(?:Arbeits|Kalender|Werk)?tage?n?|Stunden?|Wochen?|Monate?n?|Jahre?n?"
    r"|dage|uger|måneder|år|jours?|semaines?|mois|ans|dagen|weken|maanden|jaar)\b"
)
#: The unit after a number, by what it says about the number.
_UNIT = re.compile(
    # On the next line, a sign or `million dollars` is the head of a table.
    rf"{_BLANKS}(?P<rate>%|-?{_PERCENT}|{_FOREIGN_PERCENT}|€(?!\s*\.?\d)"
    rf"|{_SMALL}(?:hundred|thousand|million|billion)\b"
    # `6 or more members`, but not `273.4 or more stringent law`.
    rf"|or\s{{1,8}}(?:more|less|fewer)\s{{1,8}}(?:{_PEOPLE}|{_PERIOD}s\b|dollars\b))"
    rf"|{_GAP}(?:(?P<people>{_PEOPLE})|(?P<count>{_PERCENT}|{_FOREIGN_TIME}"
    # `30 days`, `10 day notice` and `100-hour weeks`.
    rf"|-?{_SMALL}(?:(?:business|calendar|consecutive|full|school|working)\s{{1,8}})?"
    rf"(?:(?:{_PERIOD}|dollar|cent|pound)s?|pence)\b"
    # In `4 $500`, `273.4 USD 500` and `108 $.25` the currency belongs to the next number.
    rf"|(?:[$£¥]|{_EURO}|(?:DKK|kroner|USD|GBP|CAD|AUD|NZD)\b)(?!\s*\.?[\d_])))",
    re.IGNORECASE,
)
_WORDS = {"one": 1, "two": 2, "four": 4, "five": 5, "six": 6, "nine": 9, "ten": 10}
_NUMBER = re.compile(
    # Only the euro reader combines the groups of `1 000 Euro`.
    rf"(?P<euros>\d{{1,3}}(?:[ \u00a0\u202f]\d{{3}})+)(?={_GAP}{_EURO})"
    r"|(?P<comma>\d+(?:\.\d{3})*,\d+)"
    rf"(?={_GAP}(?:{_FOREIGN_PERCENT}|{_EURO}|(?:DKK|kroner)\b|{_FOREIGN_TIME}))"
    r"|(?P<figure>\d+(?:,\d{3}(?!\d))*(?:\.\d+)*)(?P<fraction> \d/\d(?!\d))?"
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
    "sub-paragraph subsection column step absatz satz nummer".split()
)
_PLURAL = frozenset({"§§"} | {f"{name}s" for name in _SINGULAR - {"§", "s"}})
_SECTION = re.compile(
    r"(?P<lead>\d+)(?:(?:,\d{3}(?!\d))+|[a-z]*(?:[.-]\d+[a-z]*)*(?:\([a-z0-9]+\))*)",
    re.IGNORECASE,
)
_LABEL = re.compile(
    r"(?!(?:and|or|to|und|oder|bis)\b)(?:(?:\([a-z0-9]+\))+|[a-z]{1,4}\b)?",
    re.IGNORECASE,
)
_JOINT = re.compile(
    r"\s*(?:,(?P<blank>\s*)(?:(?P<last>and|or|und|oder)\s+)?(?:up\s+to\s+)?"
    r"|(?P<closing>and|or|und|oder)\s*(?:up\s+to\s+)?"
    r"|(?P<range>to|through|bis)\s+|(?P<dash>[-–—])(?P<gap>\s*))",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"\s*(?:$|[.,;:)])")


class _Item(NamedTuple):
    """A number or a label (`IV`) of a citation's list."""

    #: What joins it to the one before: `,`, `and`, `or`, `to`, `-` or, for a dash with
    #: blanks, `–`.
    joint: str
    #: Where the citation ends if an amount starts here.
    cut: int
    #: Whether the readers take it as a number of its own. They read `51,30 days` as
    #: 51.3 and `45–60 days` as 45.
    apart: bool
    end: int
    #: The digits that it starts with.
    lead: float | None = None
    #: What it is worth, if it is a number and nothing else.
    value: float | None = None
    #: Whether it has a point: `273.9`.
    point: bool = False
    #: The unit after it: `rate`, `count`, `euros`, `people` or nothing.
    unit: str = ""


def _number_with_unit(text: str, start: int) -> tuple[int, float, bool, str] | None:
    """The end, the value and the unit of a number, and whether it has a point."""

    number = _NUMBER.match(text, start)
    if number is None:
        return None
    raw = (number["figure"] or number.group()).lower()
    if number["word"]:
        if raw not in _WORDS:  # `sıx`, because case is ignored
            return None
        value = float(_WORDS[raw])
    elif number["euros"]:  # The 67 of `§ 66 und 67 250 Euro` can be a section.
        return number.end(), float(re.split(r"\D", raw)[0]), False, "euros"
    elif number["comma"]:
        value = float(raw.replace(".", "").replace(",", "."))
    else:
        whole, *decimals = raw.replace(",", "").split(".")
        value = float(f"{whole}.{''.join(decimals)}")
    unit = _UNIT.match(text, number.end())
    if unit is None:
        return None
    # `sections 3101 and 3111 1/2 percent` states one half.
    kind = "count" if number["fraction"] else unit.lastgroup or ""
    return number.end(), value, "." in raw and not number["comma"], kind


def _rises(before: _Item, item: _Item) -> bool:
    """Whether `before` can share the unit of `item`: `30, 60 days`."""

    return (
        item.apart
        and before.value is not None
        and item.value is not None
        and before.value < item.value
    )


def _items(text: str, start: int, end: int) -> list[_Item]:
    """The first number of a citation and its list, up to the first number with a unit.

    That one can stand after `end`, the end of the pattern's match."""

    items: list[_Item] = []
    joint, cut, apart = "", start, False
    while True:
        amount = _number_with_unit(text, start)
        section = _SECTION.match(text, start)
        if amount is not None:
            position, value, point, unit = amount
            item = _Item(joint, cut, apart, position, value, value, point, unit)
        elif section is not None:
            raw = section.group()
            front, dash, tail = raw.rpartition("-")
            if dash and _number_with_unit(text, section.end() - len(tail)) is not None:
                raw = front  # `273.9-7 days`
            plain = re.fullmatch(r"\d+(?:\.\d+)?|\d+(?:,\d+)+", raw)
            value = float(raw.replace(",", "")) if plain else None
            lead = float(section["lead"])
            position = start + len(raw)
            item = _Item(joint, cut, apart, position, lead, value, "." in raw)
        else:
            label = _LABEL.match(text, start)
            # A label can be masked: `paragraphs     and    , 45 days`.
            position = label.end() if label else start
            item = _Item(joint, cut, apart, position)
        if items and cut > end and not _rises(items[-1], item):
            return items  # No number of the match can share a unit that comes later.
        items.append(item)
        link = _JOINT.match(text, position)
        if amount is not None or link is None:
            return items
        start, cut, apart = link.end(), position, True
        word = (link["last"] or link["closing"] or "").lower()
        if word:
            joint = "and" if word in {"and", "und"} else "or"
        elif link["range"]:
            joint = "to"
        elif link["dash"]:
            joint, cut = "–" if link["gap"] else "-", start
            apart = bool(link["gap"]) or link.group() == "-"
        else:
            joint, apart = ",", bool(link["blank"])


def _is_lower(items: list[_Item], place: int, singular: bool) -> bool:
    """Whether the number is so much lower than the one before it that it cannot go on
    with the list. Lists need not be sorted (`42 U.S.C. 1396a and 608 hours`), so it has
    to be less than a fifth of it. Less than half is enough after a section with a point,
    and any lower number is a time after `chapter 51`."""

    item, before = items[place], items[place - 1]
    if item.value is None or before.lead is None:
        return False
    if singular and place == 1 and items[-1].unit != "people":
        return item.value < before.lead
    return (2 if before.point else 5) * item.value < before.lead


def _starts_an_amount(
    items: list[_Item], place: int, singular: bool, plural: bool, closed: str
) -> bool:
    """Whether an amount can start at this number, so that the citation ends before it.

    `closed`: the `and` or `or` that already stands before an earlier number."""

    item, before, unit = items[place], items[place - 1], items[-1].unit
    alone = item is items[-1]
    if not item.apart or item.joint == "–":
        return False  # The German reader takes `§ 10 – 30 Tage` for -30.
    if alone and unit == "rate":
        # `HUD Section 8-30 percent`, but not the 15 of `Abs. 2, 10-15 Prozent`
        return item.joint != "-" or place == 1
    if item.joint == "-" or (place == 1 and plural) or (item.point and before.point):
        return False
    if unit == "people" and item.joint != ",":
        return False
    if _is_lower(items, place, singular):
        # `chapter 13 or 7, 10 days after the order`
        return alone or item.joint in {",", "and"}
    if unit == "people":
        return False
    if closed and item.joint == ",":
        return True
    # `part 206 and 207 hours worked`: the next number is the next provision.
    value, lead = item.value or 0.0, before.lead
    if lead is not None and value.is_integer() and 0 <= value - lead <= 3:
        return False
    if unit == "euros":
        return False
    if closed == item.joint == "and" or (before.point and item.joint == ","):
        return True
    if place > 1 or not singular or item.joint == "or":
        return False
    # `chapter 51 and 100 hours`, but not `chapter 7, 12, and 13` or `the limit in part
    # 2 and 6 to 40 hours`.
    allowed = {"-", "–", "and", "or"} if item.joint == "and" else {"-", "–", "to"}
    return {other.joint for other in items[2:]} <= allowed


def citation_end(match: re.Match[str]) -> int:
    """Where the citation that a pattern matched ends: at its end, or before the first
    number that is an amount."""

    text, end = match.string, match.end()
    # The English mask takes the dash of `section 273.9-7 days` along.
    stop = match.start("dash") if match.lastgroup == "dash" else end
    head = _HEAD.match(text, match.start())
    assert head is not None  # every part of it is optional
    name = (head["name"] or "").lower()
    singular, plural = name in _SINGULAR, name in _PLURAL
    items = _items(text, head.end(), end)
    last = items[-1]
    if len(items) == 1 or not last.unit:
        return stop
    if last.joint == "-" and last.unit == "count" and items[-2].point:
        # `273.9-7 days`, but not `29 CFR 785.11-785.13 hours worked`
        unit = _UNIT.match(text, last.end)
        ends = unit is not None and _CLAUSE_END.match(text, unit.end()) is not None
        amount = ends and _is_lower(items, len(items) - 1, False)
        return min(last.cut, end) if amount else stop
    # The numbers of a rising series share the unit of the last one, and only that one
    # stands after `and`, `or` or `to`: `30, 60, and 90 days`.
    first = len(items) - 1
    while first > 1 and _rises(items[first - 1], items[first]):
        first -= 1
        if items[first].joint not in {",", "-"}:
            break
    closed = ""
    for place, item in enumerate(items[1:], 1):
        if place >= first and _starts_an_amount(items, place, singular, plural, closed):
            return min(item.cut, end)
        closed = item.joint if item.joint in {"and", "or"} else closed
    return stop


def blank_citation(match: re.Match[str]) -> str:
    """The citation as blanks. An amount at the end of its list stays."""

    text, end = match.string, citation_end(match)
    width, rest = end - match.start(), match.group()[end - match.start() :]
    if text[end - 1] in "-–—" and text[end : end + 1].isdigit():
        # `HUD Section 8-30 percent` reads like `HUD Section 8, 30 percent`.
        return " " * (width - 2) + ", " + rest
    return " " * width + rest


def delete_citation(match: re.Match[str]) -> str:
    """Nothing, or the amount at the end of the list in its place. The dash that the
    English mask takes along stays if no amount follows it."""

    kept = blank_citation(match)
    return kept if kept.strip(" -–—") else kept.strip()
