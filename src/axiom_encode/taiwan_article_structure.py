"""Paragraph reader for Taiwanese law articles (corpus jurisdiction `tw`).

A Taiwanese article (條) is the source unit. Its paragraphs (項) carry no
printed label: the corpus prints each 項 as its own line, and a citation
numbers them by position (第10條之1第9項). A 項 may list subparagraphs (款),
printed `一、`, `二、`, and a 款 may list items (目), printed `（一）` or
`(一)`.

The walk authenticates the whole article before it exposes a branch. A 款
with no 項 line before it, a 目 with no 款 before it, a label that is not a
well-formed Chinese numeral, or a list that does not count 1, 2, 3, ... from
one makes the reader return no branches at all: a partial reading could give
a deferral the text of the wrong paragraph.

Paths follow Taiwanese citation practice:

- Several 項: `("9",)` is 第9項, `("1", "2")` is 第1項第2款, and
  `("1", "2", "3")` is 第1項第2款第3目.
- One 項: Taiwanese practice cites 第X條第N款 without the 項, so the 款 are
  the top level: `("2",)` is 第2款 and `("2", "3")` is 第2款第3目.
- One 項 and no 款: no branches. The article is one paragraph, as before.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TAIWAN_LEVEL_NAMES = ("項", "款", "目")
TAIWAN_LEVEL_KINDS = ("paragraph", "subparagraph", "item")

_DIGITS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_NUMERAL_CHARS = "一二三四五六七八九十百零〇"
# Closed grammar for 1..999: [d百][零][[d]十][d]. A bare 十 is ten; 一十 is
# accepted only after a hundred (一百一十). 零 marks a skipped tens place and
# must be followed by a unit digit (一百零五).
_NUMERAL = re.compile(
    r"(?:(?P<hundreds>[一二三四五六七八九])百)?"
    r"(?P<zero>[零〇])?"
    r"(?:(?P<tens>[一二三四五六七八九])?(?P<ten>十))?"
    r"(?P<units>[一二三四五六七八九])?"
)
# Bounded label prefixes: a label is at most 7 numeral characters, so the
# reader inspects a fixed number of characters on each line.
_SUBPARAGRAPH_MARKER = re.compile(rf"([{_NUMERAL_CHARS}]{{1,7}})、")
_ITEM_MARKER = re.compile(rf"[（(]([{_NUMERAL_CHARS}]{{1,7}})[）)]")
_LEADING_SPACE = re.compile(r"[ \t　]*")
_LINE = re.compile(r"[^\n]*")


def chinese_label_number(text: str) -> int | None:
    """Read a 款 or 目 label (一 ... 九百九十九) as an integer.

    十 is 10, 十一 is 11, 二十 is 20, 二十一 is 21, 一百零五 is 105 and
    一百十 is 110. Anything outside the closed grammar returns None.
    """

    match = _NUMERAL.fullmatch(text)
    if match is None or not text:
        return None
    hundreds, zero, tens, ten, units = match.group(
        "hundreds", "zero", "tens", "ten", "units"
    )
    if zero is not None and (hundreds is None or ten is not None or units is None):
        return None
    if tens == "一" and hundreds is None:
        return None
    value = 0
    if hundreds is not None:
        value += _DIGITS[hundreds] * 100
    if ten is not None:
        value += (_DIGITS[tens] if tens is not None else 1) * 10
    if units is not None:
        value += _DIGITS[units]
    return value or None


@dataclass(frozen=True)
class TaiwanArticleBranch:
    """One 項, 款 or 目; `text` is exactly `source_text[start:end]`."""

    path: tuple[str, ...]
    kind: str
    start: int
    end: int


@dataclass
class _Block:
    level: int  # 0 = 項, 1 = 款, 2 = 目
    number: int
    start: int
    end: int  # end of the last non-blank line the block owns


def _article_blocks(source_text: str) -> list[_Block] | None:
    blocks: list[_Block] = []
    for line in _LINE.finditer(source_text):
        content = line.group(0).rstrip()
        if not content.strip(" \t　"):
            continue
        indent = _LEADING_SPACE.match(content)
        offset = indent.end() if indent is not None else 0
        start = line.start() + offset
        end = line.start() + len(content)
        item = _ITEM_MARKER.match(content, offset)
        subparagraph = _SUBPARAGRAPH_MARKER.match(content, offset)
        marker = item or subparagraph
        if marker is None:
            blocks.append(_Block(0, 0, start, end))
            continue
        number = chinese_label_number(marker.group(1))
        if number is None:
            return None
        blocks.append(_Block(2 if item else 1, number, start, end))
    return blocks


def taiwan_article_branches(source_text: str) -> tuple[TaiwanArticleBranch, ...]:
    """Return the 項/款/目 branches of one article, or () when unproven."""

    blocks = _article_blocks(source_text)
    if not blocks:
        return ()
    # Number every block by its position and check each list counts from 1.
    numbered: list[tuple[tuple[int, ...], _Block]] = []
    counters = [0, 0, 0]
    for block in blocks:
        if block.level == 0:
            counters = [counters[0] + 1, 0, 0]
            numbered.append(((counters[0],), block))
            continue
        if counters[block.level - 1] == 0:
            return ()  # a 款 with no 項 line, or a 目 with no 款, before it
        counters[block.level] += 1
        if block.number != counters[block.level]:
            return ()
        if block.level == 1:
            counters[2] = 0
        numbered.append((tuple(counters[: block.level + 1]), block))

    # One 項: its 款 are the top level, and an article with no 款 has no
    # branches at all.
    drop_paragraph = counters[0] == 1

    branches: list[TaiwanArticleBranch] = []
    for index, (numbers, block) in enumerate(numbered):
        if drop_paragraph and block.level == 0:
            continue
        # A block owns every later block of a deeper level.
        end = block.end
        later_index = index + 1
        while (
            later_index < len(numbered) and numbered[later_index][1].level > block.level
        ):
            end = numbered[later_index][1].end
            later_index += 1
        path_numbers = numbers[1:] if drop_paragraph else numbers
        branches.append(
            TaiwanArticleBranch(
                tuple(str(number) for number in path_numbers),
                TAIWAN_LEVEL_KINDS[block.level],
                block.start,
                end,
            )
        )
    return tuple(branches)
