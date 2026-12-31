"""Digits of a quoted text that the source prints word for word.

Numeric grounding asks the source for every number of a formula. The digits in
``document == "MDHHS-3688"`` are no number of the rule: the formula compares a text, and
the page prints this text as the name of a form. The page reader does not list the
digits of such a name as a value, so grounding could not find them.

A quoted text is read this way only when

* it stands directly beside ``==`` or ``!=``,
* it holds a letter, so ``"3688"`` stays a number, and is no day of a month
  (``"Jul 18"``), and
* the source prints it whole, in the same letter case. Only the white space may differ.
  A longer word, number or name (``Section 273.9``, ``MDHHS-3688-A``) does not print a
  part of it.

Everything else in the formula is asked for as before, also the same digits at another
place of the same formula.
"""

from __future__ import annotations

import re

_QUOTED = re.compile(r"\"(?P<double>[^\"\n]*)\"|'(?P<single>[^'\n]*)'")
_COMPARED_BEFORE = re.compile(r"[=!]=\s*\Z")
_COMPARED_BEHIND = re.compile(r"\s*[=!]=")
_LETTER = re.compile(r"[^\W\d_]")
_MONTH_AND_DAY = re.compile(
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d",
    re.IGNORECASE,
)
# The printed text is no part of a longer word, number or name.
_START = r"(?<!\w)(?<!\w[-–—/])(?<!\d[.,])"
_END = r"(?!\w)(?![-–—/]\w)(?![.,]\d)"


def without_quoted_source_words(formula: str, source: str) -> str:
    """The formula with an empty text for each compared text that the source prints."""

    def blank(match: re.Match[str]) -> str:
        words = (match["double"] or match["single"] or "").split()
        text = " ".join(words)
        compared = _COMPARED_BEFORE.search(
            formula, 0, match.start()
        ) or _COMPARED_BEHIND.match(formula, match.end())
        if not compared or not _LETTER.search(text) or _MONTH_AND_DAY.search(text):
            return match.group()
        printed = r"\s+".join(map(re.escape, words))
        if not re.search(_START + printed + _END, source):
            return match.group()
        return '""'

    return _QUOTED.sub(blank, formula)


def digits_stand_only_in_quoted_source_words(
    digits: str, formula: str, source: str
) -> bool:
    """Whether every place of ``digits`` in the formula is in such a text.

    The digits of an input or rule name (``dfa5_given``) are no such place.
    """

    rest = without_quoted_source_words(formula, source)
    rest = re.sub(r"(?<!\w)[A-Za-z_]\w*", " ", rest)
    rest = re.sub(r"(?<=\d)[,_](?=\d)", "", rest)
    return not re.search(rf"(?<!\d){re.escape(digits)}(?!\d)", rest)
