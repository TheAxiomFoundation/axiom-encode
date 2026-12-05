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
  fragment or a deleted-article notice does not), and holds no table mark, no
  run of spaces, no Unicode space other than a single ASCII space, and no
  unbalanced quote;
- every block is first classified as label-like or not (a numeral, optionally
  bracketed, followed by a separator, bracket or space). A label-like block
  must be exactly a supported label (`一、`, `（一）`/`(一)`, or `1.` below a
  目, optionally followed by one space); anything else makes the reading
  unproven. Only a block that is not label-like can be a 項, and not when it
  opens with a quote or a closed continuation word (但, 惟, 而, 且, 並, 又,
  亦, 或, 及, 與, 則);
- a block ending with `：` must be followed by a block one level deeper; a 款
  list opens only after its 項 ends with `：` (and likewise for 目 and
  sub-items); every list counts 1, 2, 3, ... from one.

Limit (boundary provenance). The contract is syntactic: it trusts that each
block is one div of the official page. A layout that breaks that provenance
but stays well formed, such as one legal 項 split into two blank-separated
complete sentences, a punctuation-ended single-space table row, or a
separately blocked continuation that starts with a word not on the closed
list (其…), is still numbered as extra 項: wrong numbering, not a refusal. The
real fix is provenance, not more syntax: ingestion records, per article row,
the authoritative 項 count read from the page structure (for example
`metadata.paragraph_count`, the number of `.law-article > div` nodes at the
paragraph level, next to the existing `citation_suffix`), the resolver carries
it into the source attestation, and the reader refuses when its 項 count
differs.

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
import unicodedata
from dataclasses import dataclass

from axiom_encode.pack_registry import ReaderResult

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
# Every block is first classified as label-like or not, positively on the
# numeral, by Unicode property rather than a list. After an optional opening
# bracket (Unicode Ps or Pi) and optional white space, a block is label-like
# when its first character is a numeral that is not a letter (Unicode No or
# Nl: `①`, `⑴`, `⒈`, `㈠`, `Ⅰ`, Suzhou `〢`), or when it starts with a run of
# characters that have a Unicode numeric value (CJK numerals including the
# financial forms `壹`, `貮`, digits of every script) followed by any
# punctuation, symbol or space (Unicode P*, S*, Z*) or the end. So every
# numeral variant and every separator variant is caught without a list. A
# numeral run followed by an ideograph, letter or digit is text: `一百十三年`,
# `二人以上`, `三年內` stay 項. A label-like block must match one supported
# label exactly; otherwise the whole reading is unproven. Only a block that is
# not label-like can be a 項.
#
# Python's Unicode database gives every CJK numeral a value (〇, 零, 十, 百,
# 千, 萬, 万, 億, 兩, 两, 廿, 卅, 卌 included); the set below only keeps them
# label numerals should a database without Unihan values be used.
_CJK_NUMERALS = frozenset("〇零一二三四五六七八九十百千萬万億兩两廿卅卌")


def _is_numeral(char: str) -> bool:
    return char in _CJK_NUMERALS or unicodedata.numeric(char, None) is not None


def _is_label_like(block: str) -> bool:
    position = 0
    if block and unicodedata.category(block[0]) in ("Ps", "Pi"):
        position = 1
        while position < len(block) and block[position].isspace():
            position += 1
    if position == len(block) or not _is_numeral(block[position]):
        return False
    if unicodedata.category(block[position]) in ("No", "Nl"):
        return True
    numeral_end = position
    while numeral_end < len(block) and _is_numeral(block[numeral_end]):
        numeral_end += 1
    if numeral_end == len(block):
        return True
    return unicodedata.category(block[numeral_end])[0] in ("P", "S", "Z")


# The supported labels, exactly; one ASCII space may follow a label.
_SUBPARAGRAPH_MARKER = re.compile(rf"([{_NUMERAL_CHARS}]{{1,7}})、 ?(?=\S)")
_ITEM_MARKER = re.compile(rf"[（(]([{_NUMERAL_CHARS}]{{1,7}})[）)] ?(?=\S)")
_SUB_ITEM_MARKER = re.compile(r"([1-9][0-9]{0,2})\. ?(?=\S)")
# A block that is not label-like is still unproven when it opens with a quote
# or with a word that continues the preceding sentence. This continuation list
# is closed and negative: no opener of the 108 pilot articles' 項 is on it,
# but a 項 is not proven by its first character (a limit).
_UNPROVEN_BLOCK_START = re.compile(r"[「『“‘\"']|[但惟而且並又亦或及與則]")
# Only single ASCII spaces may separate text inside a block: a run of spaces,
# a full-width or other Unicode space marks a table or a layout.
_LAYOUT_SPACE = re.compile(r"  |[^\S ]")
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
            or _LAYOUT_SPACE.search(raw)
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
            if _is_label_like(raw) or _UNPROVEN_BLOCK_START.match(raw):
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


# Positive allow-list of what Taiwanese law text may contain, as explicit
# code-point ranges (not Unicode categories: a default-ignorable character
# such as U+3164 HANGUL FILLER is a letter by category, and Python has no
# Default_Ignorable_Code_Point property). Derived from the 110 local `tw`
# corpus rows (108 article bodies, 949 distinct characters: 892 URO
# ideographs, 47 printable ASCII characters including the space, and
# `、。〔〕（），／：；`). Every other code point makes the text unproven.
_ALLOWED_RANGES = (
    (0x000A, 0x000A),  # line feed: the block separator
    (0x0020, 0x007E),  # printable ASCII, incl. the space (paths, digits)
    (0x3000, 0x3000),  # ideographic space: allowed in a citation string; the
    # block contract still refuses it inside an article
    (0x3001, 0x3002),  # 、。 (in the corpus)
    (0x3008, 0x3011),  # 〈〉《》「」『』【】: quotes and brackets the
    # block contract checks
    (0x3014, 0x3015),  # 〔〕 (in the corpus)
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs (URO; 892 corpus characters)
    (0xFF01, 0xFF5E),  # full-width ASCII forms (（），／：； in the corpus,
    # full-width digits in citations)
)


def _allowed_char(char: str) -> bool:
    code = ord(char)
    return any(low <= code <= high for low, high in _ALLOWED_RANGES)


def taiwan_text_is_clean(text: str) -> bool:
    """True when `text` is NFC and every character is on the allow-list.

    The Taiwan readers (paragraphs and `source:` citations) read nothing in a
    text that fails this, before any block or citation logic.
    """

    if not unicodedata.is_normalized("NFC", text):
        return False
    return all(_allowed_char(char) for char in set(text))


def taiwan_article_branches(source_text: str) -> tuple[TaiwanArticleBranch, ...]:
    """Return the 項/款/目 branches of one article, or () when there are none.

    `()` has two meanings here: the article is one paragraph with no list, or
    the reading is unproven. `read_structure` keeps the two apart.
    """

    return _read_article(source_text)[0]


_UNPROVEN_CHARACTERS = (
    "the text is not NFC or holds a character outside the allow-list of "
    "Taiwanese law text"
)
_UNPROVEN_BLOCKS = (
    "the text departs from the ingested block shape (one block for each 項, "
    "款 or 目, joined by one blank line, each ending with 。, ： or ；)"
)
_UNPROVEN_COLON = "a block that ends with ： is not followed by a deeper block"
_UNPROVEN_OWNER = "a 款 or 目 list has no owner that ends with ： before it"
_UNPROVEN_COUNT = "a 款 or 目 list does not count from one without a gap"


def _read_article(
    source_text: str,
) -> tuple[tuple[TaiwanArticleBranch, ...], str]:
    """The branches and, when the reading is unproven, the reason.

    A proven reading has the reason `""`; its branches can still be empty
    (one 項 and no 款). An unproven reading has no branches and a reason.
    """

    if not taiwan_text_is_clean(source_text):
        return (), _UNPROVEN_CHARACTERS
    blocks = _article_blocks(source_text)
    if not blocks:
        return (), _UNPROVEN_BLOCKS
    numbered: list[tuple[tuple[int, ...], _Block]] = []
    counters = [0, 0, 0, 0]
    previous: _Block | None = None
    for index, block in enumerate(blocks):
        # A block ending with ： opens a list: the next block is one level
        # deeper (a colon-ended heading or table row is not a 項).
        if block.text.endswith("：") and (
            index + 1 == len(blocks) or blocks[index + 1].level != block.level + 1
        ):
            return (), _UNPROVEN_COLON
        if block.level == 0:
            counters = [counters[0] + 1, 0, 0, 0]
        else:
            parent_level = block.level - 1
            if counters[parent_level] == 0 or previous is None:
                return (), _UNPROVEN_OWNER  # a list with no owner before it
            opens_list = counters[block.level] == 0
            if opens_list and (
                previous.level != parent_level or not previous.text.endswith("：")
            ):
                # a list opens only after its owner ends with ：
                return (), _UNPROVEN_OWNER
            counters[block.level] += 1
            if block.number != counters[block.level]:
                return (), _UNPROVEN_COUNT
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
    return tuple(branches), ""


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
# `本法`/`本條例` … name the current instrument, by its document class.
_CURRENT_INSTRUMENT = {
    "statute": ("本法", "本條例", "本律", "本通則"),
    # 中央法規標準法第3條: 規程、規則、細則、辦法、綱要、標準、準則.
    "regulation": (
        "本規程",
        "本規則",
        "本細則",
        "本辦法",
        "本綱要",
        "本標準",
        "本準則",
    ),
}

# Whole-string grammars. Three rounds of local context rules each left a hole,
# so a Chinese-form citation is no longer judged by what is near it.
#
# `source:` field: the ENTIRE trimmed string must parse, with nothing left
# over, as items joined by one closed separator. Each item is either a
# path-form citation of this unit (its own corpus path, with an optional
# branch suffix) or an optional current-instrument token, a Chinese-form
# citation of this unit's article, and an optional part word; after a Chinese
# item, an abbreviated item (`第3項`, `第2款`) resolves against it (see
# `_resolve_relative`). Anything else anywhere in the string (another unit's
# path, ASCII words, brackets, another article, a range, an unresolvable
# abbreviated item) means no Chinese-form citation in it is read.
#
# A deferral `reason` reads no Chinese-form citation at all; it cites a branch
# in the path form (`tw/statute/j0040051/10-1(2)`).
_SOURCE_SEPARATOR = re.compile(r"\s*(?:[、，,;；及或與]|\n)\s*")
_SOURCE_PART_SUFFIX = re.compile(r"\s*(?:本文|但書|前段|中段|後段|規定)")
_PATH_SUFFIX = r"(?:(?:\([A-Za-z0-9-]+\))+|(?:/[A-Za-z0-9-]+)+)?"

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
    # An abbreviated list item (`第2項` after `第10條之1第1項`): it covers its
    # branch only for a principal output, like a U.S. `(a), (b)` list.
    abbreviated: bool = False

    @property
    def path(self) -> tuple[str, ...]:
        """The cited branch path, as `TaiwanArticleBranch.path` writes it."""

        return tuple(str(number) for number in self.numbers)

    @property
    def kind(self) -> str:
        """The kind of the cited branch: that of its last level."""

        return TAIWAN_LEVEL_KINDS[TAIWAN_LEVEL_NAMES.index(self.levels[-1])]


_ALLOWED_LEVELS = frozenset(
    {("項",), ("項", "款"), ("項", "款", "目"), ("款",), ("款", "目")}
)


def _current_instrument_tokens(corpus_citation_path: str) -> tuple[str, ...]:
    return _CURRENT_INSTRUMENT.get(corpus_citation_path.split("/", 2)[1], ())


def _match_token(text: str, position: int, tokens: tuple[str, ...]) -> int:
    """Position after a current-instrument token at `position` (and spaces)."""

    for token in tokens:
        if text.startswith(token, position):
            position += len(token)
            while position < len(text) and text[position] in " \t\u3000":
                position += 1
            return position
    return position


def _own_citation(
    match: re.Match[str], article: tuple[int, int | None]
) -> TaiwanCitation | None:
    """The citation if it names this article at a supported level shape."""

    cited_article = _citation_number(match.group("article"))
    cited_sub = _citation_number(match.group("sub")) if match.group("sub") else None
    if (cited_article, cited_sub) != article:
        return None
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
            return None
        levels.append(level)
        numbers.append(number)
    if tuple(levels) not in _ALLOWED_LEVELS:
        return None
    return TaiwanCitation(tuple(levels), tuple(numbers), match.start(), match.end())


_LEVEL_ORDER = {"項": 0, "款": 1, "目": 2}
# An abbreviated item after a full citation of this article omits leading
# levels: `第3項`, `第2款`, `第2款第1目`, `第1目`. Levels must be in order.
_RELATIVE_CITATION = re.compile(
    rf"第{_CITATION_SPACE}(?P<n1>{_CITATION_NUMBER}){_CITATION_SPACE}(?P<l1>[項款目])"
    rf"(?:{_CITATION_SPACE}第{_CITATION_SPACE}(?P<n2>{_CITATION_NUMBER})"
    rf"{_CITATION_SPACE}(?P<l2>[款目]))?"
    rf"(?:{_CITATION_SPACE}第{_CITATION_SPACE}(?P<n3>{_CITATION_NUMBER})"
    rf"{_CITATION_SPACE}(?P<l3>目))?"
)


def _resolve_relative(
    match: re.Match[str], previous: TaiwanCitation
) -> TaiwanCitation | None:
    """Resolve `第2款` against the immediately preceding item, as drafted.

    The abbreviated item starts at the preceding item's last level (a sibling:
    `第1項、第3項`, `第1款及第2款`) or one level deeper (a child: `第1項本文、
    第1款`), or is a 項, which needs only the article. Anything else (a 款
    after a 目, or a skipped level) is not resolved.
    """

    levels: list[str] = []
    numbers: list[int] = []
    for number_group, level_group in (("n1", "l1"), ("n2", "l2"), ("n3", "l3")):
        level = match.group(level_group)
        if level is None:
            continue
        number = _citation_number(match.group(number_group))
        if number is None:
            return None
        levels.append(level)
        numbers.append(number)
    last = _LEVEL_ORDER[previous.levels[-1]]
    first = _LEVEL_ORDER[levels[0]]
    if levels[0] == "項" and previous.levels[0] == "項":
        # A 項 depends only on the article, which the string already fixed:
        # `第1項第1款及第2款；第2項` is 第2項 of the same article.
        keep = 0
    elif first == last:
        keep = len(previous.levels) - 1  # a sibling
    else:
        keep = len(previous.levels)  # a child
    resolved_levels = (*previous.levels[:keep], *levels)
    # Rejects every other shape: a skipped level (`第1項、第1目`), a 款 after a
    # 目, an out-of-order item (`第1款第1款`).
    if resolved_levels not in _ALLOWED_LEVELS:
        return None
    return TaiwanCitation(
        resolved_levels,
        (*previous.numbers[:keep], *numbers),
        match.start(),
        match.end(),
        abbreviated=True,
    )


def _source_citations(
    text: str, corpus_citation_path: str, article: tuple[int, int | None]
) -> tuple[TaiwanCitation, ...]:
    """Parse the whole `source:` string, or read nothing (one linear pass).

    An abbreviated item (`第3項`, `第2款`) resolves against the immediately
    preceding Chinese item; after a path-form item, or as the first item, it
    makes the whole string unread. Ranges (`第1項至第3項`) are not items: a
    string holding one reads nothing.
    """

    tokens = _current_instrument_tokens(corpus_citation_path)
    path_item = re.compile(re.escape(corpus_citation_path) + _PATH_SUFFIX)
    citations: list[TaiwanCitation] = []
    previous: TaiwanCitation | None = None
    position = len(text) - len(text.lstrip())
    end = len(text.rstrip())
    if position >= end:
        return ()
    while True:
        # Whatever follows an item must be a separator or the end, so a
        # longer path (`…/10-12`) or a trailing word fails below.
        path_match = path_item.match(text, position)
        if path_match is not None:
            position = path_match.end()
            previous = None
        else:
            item_start = _match_token(text, position, tokens)
            citation_match = _TAIWAN_CITATION.match(text, item_start)
            if citation_match is not None:
                citation = _own_citation(citation_match, article)
                item_end = citation_match.end()
            else:
                relative = (
                    _RELATIVE_CITATION.match(text, position)
                    if previous is not None
                    else None
                )
                if relative is None:
                    return ()
                citation = _resolve_relative(relative, previous)
                item_end = relative.end()
            if citation is None:
                return ()
            citations.append(citation)
            previous = citation
            position = item_end
            suffix = _SOURCE_PART_SUFFIX.match(text, position)
            if suffix is not None:
                position = suffix.end()
        if position >= end:
            return tuple(citations)
        separator = _SOURCE_SEPARATOR.match(text, position)
        if separator is None:
            return ()
        position = separator.end()


def taiwan_source_citations(
    text: str, corpus_citation_path: str
) -> tuple[TaiwanCitation, ...]:
    """Chinese-form citations of this article in a rule's `source:` string.

    The whole string must parse (see the grammar above), or nothing is read.
    A deferral `reason` never reads the Chinese form: prose has no whole-string
    grammar, so a reason cites a branch only in the path form, which carries
    the instrument in the path itself.
    """

    article = taiwan_unit_article(corpus_citation_path)
    if article is None or not isinstance(text, str) or not taiwan_text_is_clean(text):
        return ()
    return _source_citations(text, corpus_citation_path, article)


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


# --- The reader interface (docs/packs/interface.md) --------------------------
#
# The core calls only the functions below, on the module that the pack
# registry names for a capability. Each one returns data; none decides a
# verdict.


def reads_path(corpus_citation_path: object) -> bool:
    """True when this reader reads the unit: a Taiwanese article path.

    The pack is selected by the prefix `tw`, which also holds paths that are
    not articles (an appendix, an instrument root). The reader does not read
    those; the core reads them as it reads a target with no pack.
    """

    return is_taiwan_article_path(corpus_citation_path)


def read_structure(source_text: str, corpus_citation_path: str) -> ReaderResult:
    """Capability `structure`: the 項, 款 and 目 of one article, in three states.

    `branches`: the reading is proven and the article has branches.
    `no-branches`: the reading is proven and the article is one paragraph
    with no list. `unsupported`: the reading is not proven (see the boundary
    contract above); the reason says which rule the text breaks.
    """

    if not reads_path(corpus_citation_path):
        return ReaderResult("unsupported", reason="the path is not an article path")
    if not isinstance(source_text, str):
        return ReaderResult("unsupported", reason="the source text is not text")
    branches, reason = _read_article(source_text)
    if reason:
        return ReaderResult("unsupported", reason=reason)
    if not branches:
        return ReaderResult("no-branches")
    return ReaderResult("branches", value=branches)


def read_source_citations(text: str, corpus_citation_path: str) -> ReaderResult:
    """Capability `citation_grammar`: the branches a `source:` string cites.

    `branches` holds `TaiwanCitation` values (`path`, `kind`, `abbreviated`).
    `no-branches` means that the string holds no citation in the Chinese
    form that this reader reads; a string in another form is not an error,
    so this capability never returns `unsupported`.
    """

    citations = taiwan_source_citations(text, corpus_citation_path)
    if not citations:
        return ReaderResult("no-branches")
    return ReaderResult("branches", value=citations)


def branch_citation(
    corpus_citation_path: str, path: tuple[str, ...], kind: str
) -> str | None:
    """Capability `branch_citation`: `第10條之1第1項第2款`, or None."""

    return taiwan_chinese_citation(corpus_citation_path, path, kind)


def branch_level_label(path: tuple[str, ...], kind: str) -> str | None:
    """Capability `branch_citation`: `第1項第2款`, the levels without the article.

    None when the path is longer than the levels above its kind allow.
    """

    if kind not in TAIWAN_LEVEL_KINDS:
        return None
    depth = TAIWAN_LEVEL_KINDS.index(kind) + 1
    if not path or len(path) > depth:
        return None
    levels = TAIWAN_LEVEL_NAMES[depth - len(path) : depth]
    return "".join(
        f"第{component}{level}" for component, level in zip(path, levels, strict=True)
    )
