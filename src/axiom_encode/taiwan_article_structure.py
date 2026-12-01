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


# --- Chinese citations of this article's own branches ------------------------

_CITATION_NUMBER = r"(?:[0-9０-９]{1,3}|[一二三四五六七八九十百零〇]{1,7})"
_CITATION_SPACE = r"[ \t　]{0,3}"
# 第N條(之M)? then 第K項, 第J款 and 第I目, each optional, in that order. The
# whole run is read as one citation, so `第10條之1第1項第2款` names 款 2 of
# 項 1, never 項 1 alone.
_TAIWAN_CITATION = re.compile(
    rf"第{_CITATION_SPACE}(?P<article>{_CITATION_NUMBER}){_CITATION_SPACE}條"
    rf"(?:{_CITATION_SPACE}之{_CITATION_SPACE}(?P<sub>{_CITATION_NUMBER}))?"
    rf"(?:{_CITATION_SPACE}第{_CITATION_SPACE}(?P<paragraph>{_CITATION_NUMBER})"
    rf"{_CITATION_SPACE}項)?"
    rf"(?:{_CITATION_SPACE}第{_CITATION_SPACE}(?P<subparagraph>{_CITATION_NUMBER})"
    rf"{_CITATION_SPACE}款)?"
    rf"(?:{_CITATION_SPACE}第{_CITATION_SPACE}(?P<item>{_CITATION_NUMBER})"
    rf"{_CITATION_SPACE}目)?"
)
_UNIT_ARTICLE = re.compile(r"(?P<article>[1-9]\d{0,3})(?:-(?P<sub>[1-9]\d{0,2}))?")


def _citation_number(text: str) -> int | None:
    if text[0] in "0123456789０１２３４５６７８９":
        value = int(text)  # int() reads full-width digits too
        return value if value and not text.startswith(("0", "０")) else None
    return chinese_label_number(text)


def taiwan_unit_article(corpus_citation_path: str) -> tuple[int, int | None] | None:
    """The article a `tw/...` unit path names: `10-1` is 第10條之1."""

    match = _UNIT_ARTICLE.fullmatch(corpus_citation_path.rstrip("/").rsplit("/", 1)[-1])
    if match is None:
        return None
    sub = match.group("sub")
    return int(match.group("article")), int(sub) if sub else None


@dataclass(frozen=True)
class TaiwanCitation:
    """One `第N條…` citation of the unit's own article.

    `levels` names the cited levels in order (`("項", "款")`); `numbers` holds
    their numbers. A citation that names the article only, skips a level
    (第N條第K項第I目) or names another article is not returned.
    """

    levels: tuple[str, ...]
    numbers: tuple[int, ...]
    start: int
    end: int


_ALLOWED_LEVELS = frozenset(
    {("項",), ("項", "款"), ("項", "款", "目"), ("款",), ("款", "目")}
)


def taiwan_article_citations(
    text: str, corpus_citation_path: str
) -> tuple[TaiwanCitation, ...]:
    """Chinese-form citations in `text` of the article `corpus_citation_path`."""

    article = taiwan_unit_article(corpus_citation_path)
    if article is None:
        return ()
    citations: list[TaiwanCitation] = []
    for match in _TAIWAN_CITATION.finditer(text):
        cited_article = _citation_number(match.group("article"))
        cited_sub = _citation_number(match.group("sub")) if match.group("sub") else None
        if (cited_article, cited_sub) != article:
            continue
        levels: list[str] = []
        numbers: list[int] = []
        for group, level in (
            ("paragraph", "項"),
            ("subparagraph", "款"),
            ("item", "目"),
        ):
            raw = match.group(group)
            if raw is None:
                continue
            number = _citation_number(raw)
            if number is None:
                break
            levels.append(level)
            numbers.append(number)
        else:
            if tuple(levels) in _ALLOWED_LEVELS:
                citations.append(
                    TaiwanCitation(
                        tuple(levels), tuple(numbers), match.start(), match.end()
                    )
                )
    return tuple(citations)


def taiwan_chinese_citation(
    corpus_citation_path: str, path: tuple[str, ...], kind: str
) -> str | None:
    """Render `第10條之1第1項第2款` for a branch, or None without an article."""

    article = taiwan_unit_article(corpus_citation_path)
    if article is None or kind not in TAIWAN_LEVEL_KINDS:
        return None
    depth = TAIWAN_LEVEL_KINDS.index(kind) + 1
    if not path or len(path) > depth:
        return None
    levels = TAIWAN_LEVEL_NAMES[depth - len(path) : depth]
    head = f"第{article[0]}條" + (f"之{article[1]}" if article[1] else "")
    return head + "".join(
        f"第{number}{level}" for number, level in zip(path, levels, strict=True)
    )
