"""Positive-obligation reading of numeric recall (report-only shadow).

Numeric recall works by exclusion: every source number is an obligation
unless a shape rule proves it is layout. This module reads the opposite
way, for report only. A source number is an obligation when a positive
structural signal, read with the reader's existing structures, shows that it
is a legal value:

1. ``unit``: a currency sign or word, a percent or rate marker, or a unit or
   quantity noun bound to the number (before or after it).
2. ``operand``: the number is an operand of a comparison, limit, range,
   fraction or arithmetic phrase, or the complement of a verb, function word
   or person attribute.
3. ``date``: the number is a date component.
4. ``table``: the number sits in a table block whose header names a quantity.

When the context cannot be read the number is an obligation too: an
unmapped position, a table block without a header, a number joined by a
hyphen to a word, or a number directly followed by a noun or abbreviation
that the reader cannot type. Every other number has no positive signal.

The word and sign sets come from structures the reader already uses
(``validator_pipeline`` currency, rate, date, limitation and fraction
patterns; ``source_completeness`` recall-unit, quantity-caption,
locator-quantity, locator-arithmetic, quantity-continuation, gate-predicate
and noun-head structures; the CLI's source-quantity unit body).

`numeric_recall_obligation_shadow` builds the per-attempt record. It never
raises and never changes an issue, a check outcome or a refusal.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

SHADOW_SCHEMA = "numeric-recall-obligation-shadow/v1"
# At most this many demanded numbers are listed; the counts cover all.
SHADOW_ITEM_LIMIT = 400


@dataclass(frozen=True)
class ObligationReading:
    obligation: bool
    signal: str  # e.g. "unit:currency", "operand:before", "none"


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
    try:  # the CLI's source-quantity unit body (units after a number)
        from axiom_encode import cli

        quantity_body = cli._SOURCE_QUANTITY_BODY_PATTERN
    except Exception:  # pragma: no cover - optional
        quantity_body = None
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
        "quantity_body": quantity_body,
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


def _table_header(text: str, start: int, end: int) -> tuple[bool, str | None]:
    """(in_table, header) for the number at text[start:end].

    A table line holds a run of two adjacent bare number cells; a line with
    two or more number cells next to a table line belongs to the same block.
    The header is the line's text before its first number plus the nearest
    non-table line above the block and the line above that.
    """

    line_start, line_end = _line_bounds(text, start, end)
    line = text[line_start:line_end]
    if not _is_numeric_row(line):
        if sum(_numeric_flags(line)) < 2 or not any(
            _is_numeric_row(neighbour)
            for neighbour in _neighbour_lines(text, line_start, line_end)
        ):
            return False, None
    first = re.search(r"\d", line)
    prefix = line[: first.start()] if first else ""
    header_parts = [prefix] if prefix.strip() else []
    cursor = line_start - 1
    found = 0
    while cursor > 0 and found < 2:
        prev_start = text.rfind("\n", 0, cursor) + 1
        prev = text[prev_start:cursor]
        cursor = prev_start - 1
        if not prev.strip():
            continue
        if _is_numeric_row(prev) and found == 0:
            continue
        header_parts.append(prev)
        found += 1
    header = " ".join(part.strip() for part in header_parts if part.strip())
    return True, (header or None)


def classify_numeric_occurrence(
    source_text: str,
    span: tuple[int, int] | None,
    *,
    profile: str = "legacy",
    occurrence: object | None = None,
    _coordination: bool = True,
) -> ObligationReading:
    """Read whether the source number at ``span`` is a legal-value obligation."""

    if span is None:
        return ObligationReading(True, "ambiguous:unmapped")
    start, end = span
    if not (0 <= start < end <= len(source_text)):
        return ObligationReading(True, "ambiguous:unmapped")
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
    if s["quantity_body"] is not None:
        tail = re.match(r"[ \t]*-?[ \t]*", unit_after)
        if s["quantity_body"].match(unit_after[tail.end() :]):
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
                source_text, partner, profile=profile, _coordination=False
            ).obligation:
                return ObligationReading(True, "operand:coordinated")
    if raw.isalpha() and s["fraction_numerator"].search(before):
        return ObligationReading(True, "operand:fraction")
    if vp._WORD_QUANTITY_FRACTION_PATTERN.search(
        window[max(0, offset - 12) : offset + len(raw) + 12]
    ):
        for match in vp._WORD_QUANTITY_FRACTION_PATTERN.finditer(window):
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
                    r"[+*/=×·∙∗]|\s[−–-]\s|plus|minus|less|mal", operator, re.IGNORECASE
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

    # 4. Table value cell under a quantity header.
    in_table, header = _table_header(source_text, start, end)
    if in_table:
        if header is None:
            return ObligationReading(True, "ambiguous:table-without-header")
        if sc._MANUAL_QUANTITY_CAPTION.search(
            header
        ) or vp._TABLE_RATE_HEADER_PATTERN.search(header):
            return ObligationReading(True, "table:quantity-header")
        return ObligationReading(False, "table:non-quantity-header")

    return ObligationReading(False, "none")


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
    refused occurrence has no positive signal; ``would_lift_refusal`` is true
    when that holds for every refused value. Returns ``None`` instead of
    raising.
    """

    try:
        profile = citation_profile(corpus_citation_path)
        items = []
        obligations = 0
        for occurrence, span in demanded:
            reading = _reading(source_text, span, profile, occurrence)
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
            reading = _reading(source_text, span, profile, occurrence)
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
            "refused_values": refused_values,
            "would_lift_values": lifted,
            "would_lift_refusal": bool(refused_values)
            and len(lifted) == len(refused_values),
        }
    except Exception:
        return None
