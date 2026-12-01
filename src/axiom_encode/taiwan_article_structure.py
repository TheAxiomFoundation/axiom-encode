"""Paragraph reader for Taiwanese law articles (corpus jurisdiction `tw`).

A Taiwanese article (條) is the source unit. Its paragraphs (項) carry no
printed label; a citation numbers them by position (第10條之1第9項). A 項 may
list subparagraphs (款), printed `一、`, `二、`, and a 款 may list items (目),
printed `（一）` or `(一)`. Below a 目, Arabic sub-items (`1.`) may follow
(中央法規標準法第8條); they are read as text of their 目, not as branches.

Boundary contract. The reader does not infer paragraphs from physical lines.
The `tw` corpus ingests the Ministry of Justice database (law.moj.gov.tw),
where each 項, 款, 目 or sub-item is its own `.law-article > div`; ingestion
reads each div as one whitespace-normalized block and joins the blocks with
one blank line. The reader accepts exactly that shape and returns NO branches
for any text that departs from it:

- the stripped text is blocks joined by exactly `\\n\\n`; no other line break,
  and no block with leading or trailing white space;
- every block ends with `。`, `：` or `；` (a heading, a table row, a wrapped
  fragment or a deleted-article notice does not);
- a block may not start with an unsupported label or a look-alike: Arabic or
  full-width digits outside the sub-item form, a Chinese numeral followed by
  `､`, `,`, `，`, `.`, `．` or `:`, an opening quote, or a 但書 (`但`); a
  block may not hold a table separator or an unbalanced quote;
- a 款 list opens only after its 項 ends with `：`, a 目 list only after its 款
  ends with `：`, and sub-items only after their 目 ends with `：`; every list
  counts 1, 2, 3, ... from one.

A wrong paragraph number is worse than none: a deferral or a citation would
bind to the wrong text. Paths follow Taiwanese citation practice:

- Several 項: `("9",)` is 第9項, `("1", "2")` is 第1項第2款, and
  `("1", "2", "3")` is 第1項第2款第3目.
- One 項: Taiwanese practice cites 第X條第N款 without the 項, so the 款 are
  the top level: `("2",)` is 第2款 and `("2", "3")` is 第2款第3目.
- One 項 and no 款: no branches. The article is one paragraph.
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
# Label prefixes are bounded (at most 7 numeral characters), so the reader
# inspects a fixed number of characters at the start of each block.
_SUBPARAGRAPH_MARKER = re.compile(rf"([{_NUMERAL_CHARS}]{{1,7}})、(?=\S)")
_ITEM_MARKER = re.compile(rf"[（(]([{_NUMERAL_CHARS}]{{1,7}})[）)](?=\S)")
_SUB_ITEM_MARKER = re.compile(r"([1-9][0-9]{0,2})\.(?=\S)")
# Fail-safe rejections: a block that starts like this makes the whole reading
# unproven.
_UNSUPPORTED_BLOCK_START = re.compile(
    r"[0-9０-９]"
    r"|[（(][0-9０-９]"
    rf"|[{_NUMERAL_CHARS}]{{1,7}}[､,，.．:：]"
    r"|[「『“‘\"']"
    r"|但"
)
_BLOCK_TERMINATORS = ("。", "：", "；")
_TABLE_MARKS = re.compile(r"[|｜\t]")
_SEPARATOR = "\n\n"

_ARTICLE_SEGMENT = re.compile(r"(?P<article>[1-9]\d{0,3})(?:-(?P<sub>[1-9]\d{0,2}))?")
_ARTICLE_PATH = re.compile(
    r"tw/(?P<document_class>[a-z]+)/[a-z0-9]{1,24}/"
    r"(?P<segment>[1-9]\d{0,3}(?:-[1-9]\d{0,2})?)"
)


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


def is_taiwan_article_path(corpus_citation_path: object) -> bool:
    """True only for `tw/<class>/<instrument>/<article>`, e.g. `.../10-1`."""

    return (
        isinstance(corpus_citation_path, str)
        and _ARTICLE_PATH.fullmatch(corpus_citation_path) is not None
    )


@dataclass(frozen=True)
class TaiwanArticleBranch:
    """One 項, 款 or 目; `text` is exactly `source_text[start:end]`."""

    path: tuple[str, ...]
    kind: str
    start: int
    end: int


@dataclass
class _Block:
    level: int  # 0 = 項, 1 = 款, 2 = 目, 3 = Arabic sub-item (not a branch)
    number: int
    start: int
    end: int
    text: str


def _article_blocks(source_text: str) -> list[_Block] | None:
    """Split on the corpus block contract, or None when the text departs."""

    if not source_text or source_text != source_text.strip():
        return None
    blocks: list[_Block] = []
    start = 0
    for raw in source_text.split(_SEPARATOR):
        end = start + len(raw)
        if (
            not raw
            or raw != raw.strip()
            or "\n" in raw
            or "\r" in raw
            or not raw.endswith(_BLOCK_TERMINATORS)
            or _TABLE_MARKS.search(raw)
            or raw.count("「") != raw.count("」")
            or raw.count("『") != raw.count("』")
        ):
            return None
        item = _ITEM_MARKER.match(raw)
        subparagraph = _SUBPARAGRAPH_MARKER.match(raw)
        sub_item = _SUB_ITEM_MARKER.match(raw)
        marker = item or subparagraph or sub_item
        if marker is None:
            if _UNSUPPORTED_BLOCK_START.match(raw):
                return None
            blocks.append(_Block(0, 0, start, end, raw))
        else:
            number = (
                int(marker.group(1))
                if sub_item is not None and marker is sub_item
                else chinese_label_number(marker.group(1))
            )
            if number is None:
                return None
            level = 2 if item else 1 if subparagraph else 3
            blocks.append(_Block(level, number, start, end, raw))
        start = end + len(_SEPARATOR)
    return blocks


def taiwan_article_branches(source_text: str) -> tuple[TaiwanArticleBranch, ...]:
    """Return the 項/款/目 branches of one article, or () when unproven."""

    blocks = _article_blocks(source_text)
    if not blocks:
        return ()
    numbered: list[tuple[tuple[int, ...], _Block]] = []
    counters = [0, 0, 0, 0]
    previous: _Block | None = None
    for block in blocks:
        if block.level == 0:
            counters = [counters[0] + 1, 0, 0, 0]
        else:
            parent_level = block.level - 1
            if counters[parent_level] == 0 or previous is None:
                return ()  # a list with no owner before it
            opens_list = counters[block.level] == 0
            if opens_list and (
                previous.level != parent_level or not previous.text.endswith("：")
            ):
                return ()  # a list opens only after its owner ends with ：
            counters[block.level] += 1
            if block.number != counters[block.level]:
                return ()
            for deeper in range(block.level + 1, len(counters)):
                counters[deeper] = 0
        previous = block
        numbered.append((tuple(counters[: block.level + 1]), block))

    # One 項: its 款 are the top level, and an article with no 款 has no
    # branches at all.
    drop_paragraph = counters[0] == 1
    branches: list[TaiwanArticleBranch] = []
    for index, (numbers, block) in enumerate(numbered):
        if block.level == 3 or (drop_paragraph and block.level == 0):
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
# A citation that continues past what the grammar reads (第1目之1, a further
# 第…項/款/目/條, a 之 suffix) names a different provision: reject it whole.
_UNREAD_CONTINUATION = re.compile(
    rf"{_CITATION_SPACE}(?:之|第{_CITATION_SPACE}{_CITATION_NUMBER}"
    rf"{_CITATION_SPACE}[條項款目])"
)
# Citations listed together share the instrument named before the first one.
_CITATION_JOIN = re.compile(r"[ \t　、，,及或與和暨]*")
# The text before a chain may end only like this (after optional space).
_NEUTRAL_PRECEDERS = frozenset("、，,;；:：（(「『。．.!?！？依按及或與")
# Endings of an instrument name: a citation after one names another law.
_INSTRUMENT_NAME_ENDINGS = (
    "法",
    "條例",
    "辦法",
    "規則",
    "細則",
    "標準",
    "準則",
    "通則",
    "律",
    "章程",
    "要點",
    "綱要",
    "條文",
)
# `本法`/`本條例` … name the current instrument, by its document class.
_CURRENT_INSTRUMENT = {
    "statute": ("本法", "本條例", "本律", "本通則"),
    "regulation": ("本辦法", "本細則", "本規則", "本標準", "本準則"),
}
_UNIT_ARTICLE = _ARTICLE_SEGMENT


def _citation_number(text: str) -> int | None:
    if text[0] in "0123456789０１２３４５６７８９":
        value = int(text)  # int() reads full-width digits too
        return value if value and not text.startswith(("0", "０")) else None
    return chinese_label_number(text)


def taiwan_unit_article(corpus_citation_path: str) -> tuple[int, int | None] | None:
    """The article a `tw/...` unit path names: `10-1` is 第10條之1."""

    if not is_taiwan_article_path(corpus_citation_path):
        return None
    match = _UNIT_ARTICLE.fullmatch(corpus_citation_path.rsplit("/", 1)[-1])
    if match is None:
        return None
    sub = match.group("sub")
    return int(match.group("article")), int(sub) if sub else None


@dataclass(frozen=True)
class TaiwanCitation:
    """One `第N條…` citation of the unit's own article.

    `levels` names the cited levels in order (`("項", "款")`); `numbers` holds
    their numbers. A citation that names the article only, skips a level
    (第N條第K項第I目), continues past the grammar, names another article, or
    follows another instrument's name is not returned.
    """

    levels: tuple[str, ...]
    numbers: tuple[int, ...]
    start: int
    end: int


_ALLOWED_LEVELS = frozenset(
    {("項",), ("項", "款"), ("項", "款", "目"), ("款",), ("款", "目")}
)


def _names_current_instrument(prefix: str, document_class: str) -> bool:
    """The text before a citation chain leaves the instrument as this unit's."""

    stripped = prefix.rstrip(" \t　")
    if stripped.endswith(_CURRENT_INSTRUMENT.get(document_class, ())):
        return True
    if stripped.endswith(_INSTRUMENT_NAME_ENDINGS):
        return False
    if not stripped:
        return True
    return len(stripped) < len(prefix) or stripped[-1] in _NEUTRAL_PRECEDERS


def taiwan_article_citations(
    text: str, corpus_citation_path: str
) -> tuple[TaiwanCitation, ...]:
    """Chinese-form citations in `text` of the article `corpus_citation_path`."""

    article = taiwan_unit_article(corpus_citation_path)
    if article is None or not isinstance(text, str):
        return ()
    document_class = corpus_citation_path.split("/", 2)[1]
    citations: list[TaiwanCitation] = []
    chain_start = 0
    previous_end: int | None = None
    for match in _TAIWAN_CITATION.finditer(text):
        joined = (
            previous_end is not None
            and _CITATION_JOIN.fullmatch(text, previous_end, match.start()) is not None
        )
        if not joined:
            chain_start = match.start()
        previous_end = match.end()
        if not _names_current_instrument(text[:chain_start], document_class):
            continue
        if _UNREAD_CONTINUATION.match(text, match.end()):
            continue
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
