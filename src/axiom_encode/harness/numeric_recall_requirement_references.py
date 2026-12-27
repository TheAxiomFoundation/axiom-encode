"""Requirement references that complete-source numeric recall discharges.

A number can be the first element of a hyphenated compound modifier inside a
definite noun phrase that names a requirement: "not meeting the five-year
residency requirement". The phrase refers to a requirement as a whole, which
the module can take as one value (a reason or status), and the number is not
an operative quantity of the unit. Numeric recall still demands it unless all
of these hold (``RULE_REQUIREMENT_REFERENCE``):

1. Source grammar: ``the N-<word> [modifier [modifier]] requirement``. N is a
   cardinal (digits or a number word) directly joined by a hyphen to a word,
   and the head noun is ``requirement`` or ``requirements``. The modifiers are
   plain words, none of them a function word, so the phrase is one noun phrase.
2. No operative arithmetic in the sentence: the sentence that holds the phrase
   holds no other number, as digits or as a number word. The sentence ends at
   `!`, `?`, `;`, a blank line, the text bounds, or a period that a capital
   letter follows and no abbreviation (`Sec.`, `U.S.C.`) precedes; a doubtful
   period does not end it, so the window only grows.
3. The module names the phrase as a value: an input name, or a string literal
   of a formula (a status or reason value), whose tokens hold the number
   (digits or the same number word), the compound word directly after it, and
   later the head noun, with only the phrase's own modifiers between them. A
   rule name does not count: a rule may compute the requirement, and then the
   number is operative.

The rule reads US units only, as the structural label rules do.

Only the number of a phrase that passes all three is discharged; the same
value elsewhere in the unit keeps its demand. "within 5 years", "five years
after entry" and "the 5-year period" are never discharged.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Iterable

import yaml

from .numeric_recall_structural_labels import (
    RULE_REQUIREMENT_REFERENCE,
    StructuralLabelDischarge,
    _is_us,
)

_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
}
_NUMBER_WORD = "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True))
# A function word never stands in the noun phrase between the compound and
# the head noun; such a word would join two phrases ("the 5-year period and
# the requirement").
_FUNCTION_WORD = (
    r"(?:and|or|nor|but|of|the|a|an|to|for|in|on|at|by|with|from|that|which|"
    r"who|is|are|be|was|were|not|than)"
)
_MODIFIER = rf"(?!{_FUNCTION_WORD}\b)[a-z]+"
_REQUIREMENT_REFERENCE_PATTERN = re.compile(
    rf"\bthe[ \t]+(?P<number>\d{{1,3}}|(?:{_NUMBER_WORD}))[-‐‑]"
    rf"(?P<compound>[a-z]+)"
    rf"(?P<modifiers>(?:[ \t]+{_MODIFIER}){{0,2}}?)"
    r"[ \t]+(?P<head>requirements?)\b",
    flags=re.IGNORECASE,
)
_ANY_NUMBER_PATTERN = re.compile(
    rf"\d|\b(?:{_NUMBER_WORD})\b",
    flags=re.IGNORECASE,
)
_SENTENCE_END_PATTERN = re.compile(
    r"[!?;](?=\s|\Z)|\n[ \t]*\n|[.](?=[ \t]*\Z|\s+[\"“‘'(●•]?[A-Z])"
)
# The word before a period: a capitalized word of up to four letters (`Sec.`,
# `Pub.`, `L.`) or a dotted initialism (`U.S.C.`) is an abbreviation, and its
# period does not end the sentence.
_WORD_BEFORE_PERIOD_PATTERN = re.compile(r"(?<![A-Za-z.])([A-Za-z][A-Za-z.]*)\.\Z")
#: How far before a period its word is read; a longer word is no abbreviation.
_WORD_BEFORE_PERIOD_WINDOW = 40


def _ends_sentence(text: str, match: re.Match[str]) -> bool:
    if match.group() != ".":
        return True
    word = _WORD_BEFORE_PERIOD_PATTERN.search(
        text, max(0, match.end() - _WORD_BEFORE_PERIOD_WINDOW), match.end()
    )
    if word is None:
        return True
    token = word.group(1)
    return "." not in token and not (token[0].isupper() and len(token) <= 4)


def _sentence_ends(text: str) -> list[tuple[int, int]]:
    return [
        match.span()
        for match in _SENTENCE_END_PATTERN.finditer(text)
        if _ends_sentence(text, match)
    ]


_STRING_LITERAL_PATTERN = re.compile(r"\"([^\"\n]*)\"|'([^'\n]*)'")
_TOKEN_PATTERN = re.compile(r"[a-z]+|\d+")


def _number_value(token: str) -> int | None:
    token = token.lower()
    if token.isdigit():
        return int(token)
    return _NUMBER_WORDS.get(token)


def _sentence_span(
    ends: list[tuple[int, int]], text_length: int, start: int, end: int
) -> tuple[int, int]:
    index = bisect.bisect_left(ends, (start, start))
    sentence_start = ends[index - 1][1] if index else 0
    later = bisect.bisect_left(ends, (end, end))
    return sentence_start, ends[later][0] if later < len(ends) else text_length


def _module_name_token_sequences(content: str) -> list[list[str]]:
    """Token lists of every input name and formula string literal."""
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    texts: list[str] = []
    for section in ("inputs", "rules"):
        entries = payload.get(section)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if section == "inputs" and isinstance(name, str):
                texts.append(name)
            versions = entry.get("versions")
            if not isinstance(versions, list):
                continue
            for version in versions:
                formula = version.get("formula") if isinstance(version, dict) else None
                if isinstance(formula, str):
                    texts.extend(
                        match.group(1) if match.group(1) is not None else match.group(2)
                        for match in _STRING_LITERAL_PATTERN.finditer(formula)
                    )
    return [_TOKEN_PATTERN.findall(text.lower()) for text in texts]


def _module_names_reference(
    sequences: Iterable[list[str]],
    *,
    number: int,
    compound: str,
    modifiers: frozenset[str],
    head: str,
) -> bool:
    compound_forms = {compound, f"{compound}s"}
    head_forms = {head, f"{head}s"}
    for tokens in sequences:
        for index, token in enumerate(tokens[:-2]):
            if (
                _number_value(token) != number
                or tokens[index + 1] not in compound_forms
            ):
                continue
            for later in range(index + 2, len(tokens)):
                if tokens[later] in head_forms:
                    if set(tokens[index + 2 : later]) <= modifiers:
                        return True
                    break
    return False


def requirement_reference_discharges(
    source_text: str,
    content: str,
    *,
    corpus_citation_path: str,
) -> tuple[StructuralLabelDischarge, ...]:
    """Discharges of numbers in module-named requirement references."""

    if not _is_us(corpus_citation_path):
        return ()
    matches = list(_REQUIREMENT_REFERENCE_PATTERN.finditer(source_text))
    if not matches:
        return ()
    sequences = _module_name_token_sequences(content)
    if not sequences:
        return ()
    ends = _sentence_ends(source_text)
    discharges: list[StructuralLabelDischarge] = []
    for match in matches:
        number = _number_value(match.group("number"))
        if number is None:
            continue
        sentence_start, sentence_end = _sentence_span(
            ends, len(source_text), match.start(), match.end()
        )
        number_start, number_end = match.span("number")
        if any(
            not (number_start <= other.start() and other.end() <= number_end)
            for other in _ANY_NUMBER_PATTERN.finditer(
                source_text, sentence_start, sentence_end
            )
        ):
            continue
        head = match.group("head").lower()
        if head.endswith("s"):
            head = head[:-1]
        if not _module_names_reference(
            sequences,
            number=number,
            compound=match.group("compound").lower(),
            modifiers=frozenset(match.group("modifiers").lower().split()),
            head=head,
        ):
            continue
        discharges.append(
            StructuralLabelDischarge(
                rule=RULE_REQUIREMENT_REFERENCE,
                span=(number_start, number_end),
                matched=match.span(),
            )
        )
    return tuple(discharges)
