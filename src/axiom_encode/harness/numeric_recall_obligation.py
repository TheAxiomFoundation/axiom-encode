"""Positive-obligation reading of numeric recall (report-only shadow).

Numeric recall works by exclusion: every source number is an obligation
unless a shape rule proves it is layout. This module reads every number that
recall still demands, for report only, and asks whether a layout proof would
release it. The default is strict: a number is an obligation unless a
positive LAYOUT proof holds.

Value signals are read first and only name the reason for the obligation:

1. ``unit``: a currency sign or word, a percent or rate marker, or a unit or
   quantity noun bound to the number (before or after it).
2. ``operand``: an operand of a comparison, limit, range, fraction or
   arithmetic phrase, or the complement of a verb, function word or person
   attribute.
3. ``date``: a date component.
4. ``table``: a cell in a table whose header names a quantity, a table
   without a header, or a table whose header is not all layout words.
5. ``ambiguous``: an unmapped position, a number joined to a word by a
   hyphen, or a noun or abbreviation after the number that the reader cannot
   type.

A number with no value signal is still an obligation (``default``) unless a
layout proof holds:

- ``layout:reference``: the number is inside a reference or locator the
  reader already recognizes (section, paragraph, part, chapter, schedule,
  article, subsection, column, step and title references, statute and code
  citations, form numbers and form lines, page counters, Federal Register,
  Public Law and Statutes at Large citations).
- ``layout:table-header``: a table cell whose header line (the first
  non-table line directly above the block, with no digit and no sentence
  punctuation at its end) holds only layout words.

These are not references: a comma-list element that no closing
``and``/``or`` element follows (``section 5, 200 shall be excluded``); an
``and``/``or`` element without the head element's shape, with a thousands
separator, or in a ``whichever``/``greater of``/``lesser of`` choice
(``paragraph (1) or 20, whichever is greater``); a number glued to ``(N)``
with no code marker (``597(1)``); an amount inside a reference's brackets
(``section 5(2,000)``); a number after ``Act``/``Order`` that is not the year
of a named title (``Order 2500``).

Context is a bounded window around the number (`_WINDOW` characters each
side, clipped at the paragraph), so the cost per number does not grow with
the source.

`numeric_recall_obligation_shadow` builds the per-attempt record. It never
raises and never changes an issue, a check outcome or a refusal.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

SHADOW_SCHEMA = "numeric-recall-obligation-shadow/v1"
# At most this many demanded numbers and values are listed; the counts cover
# all.
SHADOW_ITEM_LIMIT = 400
# The shadow stops reading after this many seconds; every number left is
# recorded as an obligation (`ambiguous:budget`).
SHADOW_TIME_BUDGET_SECONDS = 5.0
# Characters of context read on each side of a number, before the paragraph
# clip.
_WINDOW = 250
# Header words that only name a layout column (from the review of the
# shadow: page, section, line, code, item number), and the function words a
# header may join them with.
_LAYOUT_HEADER_WORDS = frozenset(
    {
        "code",
        "codes",
        "item",
        "items",
        "line",
        "lines",
        "no",
        "number",
        "numbers",
        "page",
        "pages",
        "section",
        "sections",
    }
)
_HEADER_FUNCTION_WORDS = frozenset({"and", "of", "the"})
# The context of a choice between a reference and a value.
_ALTERNATIVE_CONTEXT = re.compile(
    r"\bwhichever\b|\b(?:greater|lesser|larger|smaller|higher|lower)\s+of\b",
    re.IGNORECASE,
)
# A year, and a capitalized title word directly before `Act`/`Order`.
_YEAR = re.compile(r"(?:19|20)\d{2}")
_NAMED_TITLE_BEFORE = re.compile(r"[A-Z][A-Za-z'’.-]+\s+\Z")
# A code citation marker (`U.S.C.`, `CFR`, `CCR`).
_CODE_MARKER = re.compile(
    r"U\.?\s*S\.?\s*C\.?|USC|C\.?\s*F\.?\s*R\.?|CFR|CCR", re.IGNORECASE
)


@dataclass(frozen=True)
class ObligationReading:
    obligation: bool
    signal: str  # e.g. "unit:currency", "layout:reference", "default:..."


@lru_cache(maxsize=1)
def _structures() -> dict[str, Any]:
    from axiom_encode.harness import source_completeness as sc
    from axiom_encode.harness import validator_pipeline as vp

    preceding = {w.lower() for w in sc._US_LOCATOR_PRECEDING_QUANTITY_WORDS} | {
        w.lower() for w in sc._US_LOCATOR_ARITHMETIC_WORDS
    }
    unit_word = re.compile(
        rf"(?:{sc._RECALL_UNIT_WORD}|{sc._US_MANUAL_QUANTITY_WORD})\Z"
    )
    month_year = re.compile(
        rf"(?<![\d/])(?:0?[1-9]|1[0-2])/{vp._TEMPORAL_YEAR_BODY}{vp._TEMPORAL_YEAR_END}"
    )
    numerator_words = "|".join(
        re.escape(word)
        for word in sorted(vp._CARDINAL_WORD_VALUES, key=len, reverse=True)
        if word.isalpha()
    )
    fraction_numerator = re.compile(
        rf"(?:\b(?:{numerator_words})|\d+)-\Z", re.IGNORECASE
    )
    return {
        "sc": sc,
        "vp": vp,
        "fraction_numerator": fraction_numerator,
        "preceding": frozenset(preceding),
        # Words that cannot head a noun (function words, linking verbs) and
        # the condition predicates and nominal attributes the reader knows.
        # The coordinators are read by the coordination rule instead.
        "non_noun_before": frozenset(sc._EXCEPTED_ITEM_NON_NOUNS)
        - _COORDINATION_WORDS
        - {"nor"},
        "predicate": sc._SOURCE_GATE_PREDICATE_LANGUAGE,
        "attribute": frozenset(sc._SOURCE_GATE_NOMINAL_PREDICATES),
        "can_head_noun": sc._excepted_item_can_head_noun,
        "following_ok": frozenset(sc._US_LOCATOR_FOLLOWING_WORDS),
        "unit_word_before": unit_word,
        # References and locators the reader already recognizes. The
        # all-capitals designator form (`[A-Z]{2,6} N`) is left out: an
        # abbreviation before a number can name an amount.
        # Each with whether it must hold a code marker: the bare
        # `N(...)` form has no designator word of its own.
        "layout_patterns": tuple(
            (
                pattern,
                "code"
                if "U\\.?\\s*S" in pattern.pattern
                else "act-year"
                if "Act|Order" in pattern.pattern
                else "plain",
            )
            for pattern in vp._SOURCE_REFERENCE_PATTERNS
            if "[A-Z]{2,6}" not in pattern.pattern
        )
        + tuple(
            (pattern, "plain")
            for pattern in (
                vp._STRUCTURAL_SOURCE_SECTION_PATTERN,
                vp._STRUCTURAL_SOURCE_FORM_NUMBER_PATTERN,
                vp._STRUCTURAL_SOURCE_FORM_LINE_PATTERN,
                vp._STRUCTURAL_SOURCE_FORM_LINES_PATTERN,
                vp._STRUCTURAL_SOURCE_PAGE_COUNTER_PATTERN,
                *sc._US_BIBLIOGRAPHIC_NUMERIC_RECALL_LOCATORS,
            )
        ),
        "date_patterns": (
            vp._ENGLISH_MONTH_DAY_YEAR_PATTERN,
            vp._ENGLISH_DAY_MONTH_YEAR_PATTERN,
            vp._ENGLISH_MONTH_YEAR_PATTERN,
            vp._MONTH_NAME_DATE_PATTERN,
            vp._SLASH_DATE_PATTERN,
            vp._TEMPORAL_YEAR_RANGE_PATTERN,
            vp._TEMPORAL_YEAR_TOKEN_PATTERN,
            month_year,
        ),
    }


# The word directly before the number, in the same clause: only blanks, a
# currency sign, an opening bracket or a hyphen may stand between (never a
# sentence stop, colon or semicolon).
_WORD_BEFORE = re.compile(r"([A-Za-z]+)[ \t$(\-]{0,3}\Z")
_TWO_WORDS_BEFORE = re.compile(r"([A-Za-z]+)[ \t]+([A-Za-z]+)[ \t$(\-]{0,3}\Z")
# A range or list endpoint: `1 to 3`, `10 through 15`, `2 or 3`, `5 - 9`. A
# dash glued to both numbers (`100-2`, `01-20`) is a compound token, not a
# range word, and gives no signal.
_RANGE_END_BEFORE = re.compile(
    r"(?:\$[ \t]*)?(?P<num>\d[\d,]*(?:\.\d+)?)%?"
    r"(?:[ \t]*\(?[ \t]*(?P<word>to|through|thru|or|and)[ \t]+|[ \t]+[-–—][ \t]+)"
    r"(?:\$[ \t]*)?\Z",
    re.IGNORECASE,
)
# The same range read forward: `1 to 3`, `21 (or 25`.
_RANGE_START_AFTER = re.compile(
    r"[ \t]*\(?[ \t]*(?P<word>to|through|thru|or|and)[ \t]+\$?(?P<num>\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
# `to`, `through` and a spaced dash make a range of values. `and`/`or` only
# coordinate: a coordinated number is an obligation when its partner is
# (`2 or 3 persons`), not by itself (`Parts 1 and 2`, `pages 5 and 6`).
_COORDINATION_WORDS = frozenset({"and", "or"})
# Coordinated numerals that share the unit of the last one: `27th, 28th, or
# 29th day`, `3, 6 or 12 months`.
_COORDINATED_NUMERALS = re.compile(
    r"(?:[ \t]*,[ \t]*(?:(?:or|and)[ \t]+)?\d+(?:\.\d+)?(?:st|nd|rd|th)?)+"
    r"(?:[ \t]*,?[ \t]*(?:or|and)[ \t]+\d+(?:\.\d+)?(?:st|nd|rd|th)?)?",
    re.IGNORECASE,
)
# A number joined by a hyphen to a following word (`12-XY rule`,
# `3-person household`) is a measured compound whose noun the unit
# vocabulary may not know: the context cannot be read, so it is an
# obligation.
_HYPHEN_COMPOUND_AFTER = re.compile(r"-[A-Za-z]")
# The word directly after the number in the same clause, and an abbreviation
# shape (two or more capitals, optional plural `s`).
_FOLLOWING_WORD = re.compile(r"[ \t]+([A-Za-z][A-Za-z'’]*)")
_ABBREVIATION = re.compile(r"[A-Z]{2,}s?")
# What the number token itself carries after its digits: an ordinal suffix
# and the closing bracket of a restated numeral (`tenth (10th) day`).
_ORDINAL_TAIL = re.compile(r"(?:st|nd|rd|th)?", re.IGNORECASE)
_RESTATED_NUMERAL = re.compile(
    r"[ \t]*\([ \t]*\d+(?:st|nd|rd|th)?[ \t]*\)", re.IGNORECASE
)
_OPERATOR_SIGNS = "+=×÷*<>≤≥±−"
_PURE_NUMBER_TOKEN = re.compile(r"\(?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?\)?")
_CURRENCY_IN_TOKEN = re.compile(r"[$¢£¥€]")


def _paragraph_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = text.rfind("\n\n", 0, start)
    right = text.find("\n\n", end)
    return (0 if left < 0 else left + 2), (len(text) if right < 0 else right)


def _line_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = text.rfind("\n", 0, start)
    right = text.find("\n", end)
    return (0 if left < 0 else left + 1), (len(text) if right < 0 else right)


def _cells(line: str) -> list[str]:
    """Whitespace tokens of a line without separator-only tokens (`|`)."""
    return [token for token in line.split() if any(ch.isalnum() for ch in token)]


def _numeric_flags(line: str) -> list[bool]:
    return [bool(_PURE_NUMBER_TOKEN.fullmatch(token)) for token in _cells(line)]


def _is_numeric_row(line: str) -> bool:
    """A line with a run of two adjacent bare number cells (`100.00 25.50`,
    `| 1 | 2 |`, `1 $1,000`)."""
    flags = _numeric_flags(line)
    return any(a and b for a, b in zip(flags, flags[1:]))


def _neighbour_lines(text: str, line_start: int, line_end: int) -> list[str]:
    out = []
    prev_end = line_start - 1
    while prev_end > 0:
        prev_start = text.rfind("\n", 0, prev_end) + 1
        if text[prev_start:prev_end].strip():
            out.append(text[prev_start:prev_end])
            break
        prev_end = prev_start - 1
    next_start = line_end + 1
    while next_start < len(text):
        next_end = text.find("\n", next_start)
        next_end = len(text) if next_end < 0 else next_end
        if text[next_start:next_end].strip():
            out.append(text[next_start:next_end])
            break
        next_start = next_end + 1
    return out


def _table_header(
    text: str, start: int, end: int, *, left_clipped: bool = False
) -> tuple[bool, str | None, str | None]:
    """(in_table, header, layout_header) for the number at text[start:end].

    A table line holds a run of two adjacent bare number cells; a line with
    two or more number cells next to a table line belongs to the same block.
    ``header`` (read only to name a quantity signal) is the row's text before
    its first number plus the nearest non-table line above the block and the
    line above that, digits included. ``layout_header`` (the only text a
    layout proof may read) is the first non-blank, non-table line directly
    above the block. It is ``None`` when that line holds a digit (a dated
    caption, page furniture such as ``Page 14``), ends with sentence
    punctuation (prose), or is cut at the start of a clipped window; the row's
    own label is never read.
    """

    line_start, line_end = _line_bounds(text, start, end)
    line = text[line_start:line_end]
    if not _is_numeric_row(line):
        if sum(_numeric_flags(line)) < 2 or not any(
            _is_numeric_row(neighbour)
            for neighbour in _neighbour_lines(text, line_start, line_end)
        ):
            return False, None, None
    first = re.search(r"\d", line)
    prefix = line[: first.start()] if first else ""
    header_lines: list[str] = []
    layout_header: str | None = None
    cursor = line_start - 1
    while cursor > 0 and len(header_lines) < 2:
        prev_start = text.rfind("\n", 0, cursor) + 1
        prev = text[prev_start:cursor]
        cursor = prev_start - 1
        if not prev.strip():
            continue
        if _is_numeric_row(prev) and not header_lines:
            continue  # still inside the table block
        if not header_lines:
            cut = prev_start == 0 and left_clipped
            stripped = prev.strip()
            if not (cut or re.search(r"\d", stripped) or stripped[-1] in ".:;!?"):
                layout_header = stripped
        header_lines.append(prev)
    header = " ".join(part.strip() for part in [prefix, *header_lines] if part.strip())
    return True, (header or None), layout_header


def classify_numeric_occurrence(
    source_text: str,
    span: tuple[int, int] | None,
    *,
    profile: str = "legacy",
    occurrence: object | None = None,
    _coordination: bool = True,
    _left_clipped: bool = False,
) -> ObligationReading:
    """Read whether the source number at ``span`` is a legal-value obligation."""

    if span is None:
        return ObligationReading(True, "ambiguous:unmapped")
    start, end = span
    if not (0 <= start < end <= len(source_text)):
        return ObligationReading(True, "ambiguous:unmapped")
    low = max(0, start - _WINDOW)
    high = min(len(source_text), end + _WINDOW)
    if low or high < len(source_text):
        # Read only a bounded window: the cost per number stays constant.
        return classify_numeric_occurrence(
            source_text[low:high],
            (start - low, end - low),
            profile=profile,
            occurrence=occurrence,
            _coordination=_coordination,
            _left_clipped=_left_clipped or low > 0,
        )
    s = _structures()
    sc, vp = s["sc"], s["vp"]
    raw = source_text[start:end]
    para_start, para_end = _paragraph_bounds(source_text, start, end)
    # Paragraph-bounded context; single line breaks read as spaces.
    before = source_text[para_start:start].replace("\n", " ")
    after = source_text[end:para_end].replace("\n", " ")
    window = before + raw + after
    offset = len(before)
    # Read past the token's own ordinal suffix and a restated numeral.
    unit_after = after[_ORDINAL_TAIL.match(after).end() :]
    if before.endswith("(") and unit_after.startswith(")"):
        unit_after = unit_after[1:]
    restated = _RESTATED_NUMERAL.match(unit_after)
    if restated:
        unit_after = unit_after[restated.end() :]
    coordinated = _COORDINATED_NUMERALS.match(unit_after)
    if coordinated:
        unit_after = unit_after[coordinated.end() :]
        unit_after = unit_after[_ORDINAL_TAIL.match(unit_after).end() :]

    # 1. Currency, rate or unit bound to the number.
    if getattr(occurrence, "has_rate_context", False) or "%" in raw:
        return ObligationReading(True, "unit:rate")
    if _CURRENCY_IN_TOKEN.search(raw):
        return ObligationReading(True, "unit:currency")
    if vp._currency_marker_before_number(
        window, offset, profile=profile
    ) or vp._currency_marker_after_number(window, offset + len(raw), profile=profile):
        return ObligationReading(True, "unit:currency")
    if vp._local_rate_context_after_number(window, offset + len(raw), profile=profile):
        return ObligationReading(True, "unit:rate")
    if re.match(sc._RECALL_UNIT_FOLLOWS, unit_after) or re.match(
        rf"[ \t]*-?{sc._US_LOCATOR_UNIT_AFTER.pattern}", unit_after
    ):
        return ObligationReading(True, "unit:after")
    continuation = sc._LEADING_PAGE_NUMBER_QUANTITY_CONTINUATION.match(unit_after)
    if continuation and not re.match(
        r"\s*(?:or|and)\s+\$?\d", continuation.group(0), re.IGNORECASE
    ):
        # (`or`/`and` before a number is coordination, read below.)
        return ObligationReading(True, "operand:continuation")
    word = _WORD_BEFORE.search(before)
    if word and s["unit_word_before"].match(word.group(1)):
        return ObligationReading(True, "unit:before")
    if word and sc._MANUAL_QUANTITY_CAPTION.fullmatch(word.group(1)):
        # A quantity noun directly before the number (`ages 10`, `limit 3`).
        return ObligationReading(True, "unit:before-quantity-noun")

    # 2. Operand of a comparison, limit, range or arithmetic phrase.
    if word and word.group(1).lower() in s["preceding"]:
        return ObligationReading(True, "operand:before")
    two = _TWO_WORDS_BEFORE.search(before)
    if two and (two.group(1) + two.group(2)).lower() in s["preceding"]:
        return ObligationReading(True, "operand:before")
    if vp._LIMITATION_PHRASE_PATTERN.search(before[-40:]) and re.search(
        r"(?:limited\s+to|exceed|lesser\s+of|greater\s+of|reduced\s+by)[\s$]*\Z",
        before,
        re.IGNORECASE,
    ):
        return ObligationReading(True, "operand:limitation")
    for match, base in (
        (_RANGE_END_BEFORE.search(before), para_start),
        (_RANGE_START_AFTER.match(after), end),
    ):
        if not match:
            continue
        word_ = (match.group("word") or "").lower()
        if word_ not in _COORDINATION_WORDS:
            return ObligationReading(True, "operand:range")
        if _coordination:
            partner = (base + match.start("num"), base + match.end("num"))
            if classify_numeric_occurrence(
                source_text,
                partner,
                profile=profile,
                _coordination=False,
                _left_clipped=_left_clipped,
            ).obligation:
                return ObligationReading(True, "operand:coordinated")
    if raw.isalpha() and s["fraction_numerator"].search(before):
        return ObligationReading(True, "operand:fraction")
    if vp._WORD_QUANTITY_FRACTION_PATTERN.search(
        window[max(0, offset - 12) : offset + len(raw) + 12]
    ):
        for match in vp._WORD_QUANTITY_FRACTION_PATTERN.finditer(
            window, max(0, offset - 40), offset + len(raw) + 40
        ):
            if match.start() <= offset and offset + len(raw) <= match.end():
                return ObligationReading(True, "operand:fraction")
    stripped_before = before.rstrip(" \t")
    stripped_after = after.lstrip(" \t")
    if (stripped_before and stripped_before[-1] in _OPERATOR_SIGNS) or (
        stripped_after and stripped_after[0] in _OPERATOR_SIGNS
    ):
        return ObligationReading(True, "operand:sign")
    for pattern in (sc._ARITHMETIC_EXPRESSION, sc._WORDED_ARITHMETIC_EXPRESSION):
        for match in pattern.finditer(
            window, max(0, offset - 40), offset + len(raw) + 40
        ):
            if match.start() <= offset and offset + len(raw) <= match.end():
                operator = match.group(0)
                # A hyphen glued to letters is a compound word, not minus.
                if re.search(
                    r"[+*/=×·∙∗]|\s[−–-]\s|plus|minus|less", operator, re.IGNORECASE
                ):
                    return ObligationReading(True, "operand:arithmetic")

    # 3. Date component (date of effect, year, month/year).
    if getattr(occurrence, "has_temporal_context", False):
        return ObligationReading(True, "date:typed")
    for pattern in s["date_patterns"]:
        for match in pattern.finditer(
            window, max(0, offset - 30), min(len(window), offset + len(raw) + 30)
        ):
            if match.start() <= offset and offset + len(raw) <= match.end():
                return ObligationReading(True, "date")

    if _HYPHEN_COMPOUND_AFTER.match(after):
        return ObligationReading(True, "ambiguous:hyphen-compound")

    # A number that a verb, function word or person attribute directly
    # precedes is a complement value (`turns 21`, `is 70`, `on the 10th`), not
    # a label: a label follows its noun (`Part 5`, `Example 1`).
    if word:
        lowered = word.group(1).lower()
        if (
            lowered in s["non_noun_before"]
            or lowered in s["attribute"]
            or s["predicate"].fullmatch(word.group(1))
        ):
            return ObligationReading(True, "operand:after-predicate")
    # A number that a noun or abbreviation the reader cannot type directly
    # follows (`4 XYs`, `3 meals`) may carry an unknown unit: strict.
    following = _FOLLOWING_WORD.match(unit_after)
    if following:
        token = following.group(1)
        if _ABBREVIATION.fullmatch(token):
            return ObligationReading(True, "ambiguous:untyped-abbreviation-after")
        if (
            token[0].islower()
            and token.lower() not in s["following_ok"]
            and s["can_head_noun"](token)
        ):
            return ObligationReading(True, "ambiguous:untyped-noun-after")

    # 4. Table cell: only a header of layout words releases it.
    in_table, header, layout_header = _table_header(
        source_text, start, end, left_clipped=_left_clipped
    )
    if in_table:
        if header is None:
            return ObligationReading(True, "ambiguous:table-without-header")
        if sc._MANUAL_QUANTITY_CAPTION.search(
            header
        ) or vp._TABLE_RATE_HEADER_PATTERN.search(header):
            return ObligationReading(True, "table:quantity-header")
        if layout_header is not None and _is_layout_header(layout_header):
            return ObligationReading(False, "layout:table-header")
        return ObligationReading(True, "table:value-header")

    # 5. Layout proofs. Without one the number is an obligation.
    for pattern, kind in s["layout_patterns"]:
        for match in pattern.finditer(
            window, max(0, offset - 80), min(len(window), offset + len(raw) + 80)
        ):
            if not (match.start() <= offset and offset + len(raw) <= match.end()):
                continue
            reference = match.group(0)
            local = (offset - match.start(), offset + len(raw) - match.start())
            if kind == "code" and not _CODE_MARKER.search(reference):
                continue  # `597(1)`: a number glued to `(N)`, no designator
            if kind == "act-year" and not (
                _YEAR.fullmatch(raw)
                and _NAMED_TITLE_BEFORE.search(window[: match.start()])
            ):
                continue  # `Order 2500`: no named title, or not a year
            if "," in raw and "(" in reference[: local[0]]:
                continue  # `section 5(2,000)`: an amount inside the brackets
            if _open_list_element(reference, *local, window[match.end() :]):
                continue
            if _unproven_alternative(
                reference,
                *local,
                window[max(0, match.start() - 60) : match.start()],
                window[match.end() : match.end() + 60],
            ):
                continue
            return ObligationReading(False, "layout:reference")
    return ObligationReading(True, "default:no-layout-proof")


def _open_list_element(reference: str, start: int, end: int, rest: str) -> bool:
    """Whether the number at reference[start:end] is a comma-list element that
    the reference does not prove.

    A comma element counts only when the list closes with an `and`/`or`
    element and no clause follows the reference: `sections 1, 2 and 3.`
    keeps `2`; `section 5, 200 shall be excluded` and `paragraph (b), 175 is
    deducted` read a value after an introductory reference.
    """

    if not re.search(r",\s*\Z", reference[:start]):
        return False
    closes = re.search(r"(?:,\s*)?\b(?:and|or)\s+\S", reference[end:], re.IGNORECASE)
    ends = re.match(r"\s*(?:[.;:,)\]]|\Z|(?:of|in|above|below)\b)", rest, re.IGNORECASE)
    return not (closes and ends)


def _unproven_alternative(
    reference: str, start: int, end: int, before: str, after: str
) -> bool:
    """Whether the number at reference[start:end] is an `and`/`or` element
    that the reference does not prove.

    The element counts only when it has the shape of the head element (a
    bare number after a bare number: `Section 202 or 236`), holds no
    thousands separator, and no `whichever`, `greater of` or `lesser of`
    context surrounds the reference: `paragraph (1) or 20, whichever is
    greater` and `the lesser of the amount in section 5 or 2,500` read a
    value.
    """

    if not re.search(r"\b(?:and|or)\s+\Z", reference[:start], re.IGNORECASE):
        return False
    number = reference[start:end]
    if "," in number:
        return True
    if _ALTERNATIVE_CONTEXT.search(before) or _ALTERNATIVE_CONTEXT.search(after):
        return True
    head = re.search(r"(?:[A-Za-z§]+\.?\s+)([(\w])", reference)
    return not (head and head.group(1).isdigit() and number[:1].isdigit())


def _is_layout_header(header: str) -> bool:
    """Whether every word of ``header`` names a layout column."""

    words = [word.lower() for word in re.findall(r"[^\W\d_]+", header)]
    content = [word for word in words if word not in _HEADER_FUNCTION_WORDS]
    return bool(content) and all(word in _LAYOUT_HEADER_WORDS for word in content)


def citation_profile(corpus_citation_path: str) -> str:
    from axiom_encode.harness import validator_pipeline as vp

    return vp._numeric_profile_for_citation_path(corpus_citation_path)


def _reading(
    source_text: str, span: tuple[int, int] | None, profile: str, occurrence: object
) -> ObligationReading:
    try:
        return classify_numeric_occurrence(
            source_text, span, profile=profile, occurrence=occurrence
        )
    except Exception:  # report-only: an unreadable number stays an obligation
        return ObligationReading(True, "ambiguous:error")


def numeric_recall_obligation_shadow(
    source_text: str,
    *,
    demanded: Sequence[tuple[object, tuple[int, int] | None]],
    missing: Sequence[tuple[object, tuple[int, int] | None]],
    corpus_citation_path: str,
) -> dict[str, Any] | None:
    """The report-only record for one analysis.

    ``demanded`` are the source occurrences numeric recall demands and
    ``missing`` the ones it refuses (no named scalar), each with its span in
    ``source_text``. ``would_lift_values`` are the refused values whose every
    refused occurrence has a layout proof; ``would_lift_refusal`` is true
    when that holds for every refused value. Returns ``None`` instead of
    raising.
    """

    try:
        profile = citation_profile(corpus_citation_path)
        deadline = time.monotonic() + SHADOW_TIME_BUDGET_SECONDS
        readings: dict[tuple[object, bool, bool], ObligationReading] = {}

        def read(span, occurrence) -> ObligationReading:
            # The reading depends on the span and on the occurrence's own
            # context flags, so both make the key.
            key = (
                tuple(span) if span is not None else None,
                bool(getattr(occurrence, "has_rate_context", False)),
                bool(getattr(occurrence, "has_temporal_context", False)),
            )
            if key not in readings:
                if time.monotonic() > deadline:
                    return ObligationReading(True, "ambiguous:budget")
                readings[key] = _reading(source_text, key[0], profile, occurrence)
            return readings[key]

        items = []
        obligations = 0
        for occurrence, span in demanded:
            reading = read(span, occurrence)
            obligations += reading.obligation
            items.append(
                {
                    "value": float(getattr(occurrence, "value", 0.0)),
                    "span": list(span) if span is not None else None,
                    "obligation": reading.obligation,
                    "signal": reading.signal,
                }
            )
        refused: dict[float, bool] = {}
        for occurrence, span in missing:
            value = float(getattr(occurrence, "value", 0.0))
            reading = read(span, occurrence)
            refused[value] = refused.get(value, False) or reading.obligation
        refused_values = sorted(refused)
        lifted = [value for value in refused_values if not refused[value]]
        return {
            "schema": SHADOW_SCHEMA,
            "demanded_count": len(items),
            "obligation_count": obligations,
            "non_obligation_count": len(items) - obligations,
            "demanded": items[:SHADOW_ITEM_LIMIT],
            "demanded_truncated": len(items) > SHADOW_ITEM_LIMIT,
            "refused_count": len(refused_values),
            "refused_values": refused_values[:SHADOW_ITEM_LIMIT],
            "would_lift_count": len(lifted),
            "would_lift_values": lifted[:SHADOW_ITEM_LIMIT],
            "values_truncated": len(refused_values) > SHADOW_ITEM_LIMIT,
            "would_lift_refusal": bool(refused_values)
            and len(lifted) == len(refused_values),
        }
    except Exception:
        return None
