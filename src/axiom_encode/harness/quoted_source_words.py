"""Digits of a quoted text that the source prints word for word.

Numeric grounding asks the source for every number of a formula. The digits in
``document == "MDHHS-3688"`` are no number of the rule: the formula compares a text, and
the page prints this text as the name of a form. The page reader does not list the
digits of such a name as a value, so grounding could not find them.

A quoted text is read this way only when

* it stands directly beside ``==`` or ``!=``,
* it holds a letter, so ``"3688"`` stays a number, and
* the source prints it whole, in the same letter case. Only the white space may differ,
  and no letter or digit may stand directly before or behind it.

Everything else in the formula is asked for as before, also the same number at another
place of the same formula.
"""

from __future__ import annotations

import re

_QUOTED = re.compile(r"\"(?P<double>[^\"\\\n]*)\"|'(?P<single>[^'\\\n]*)'")
_COMPARED_BEFORE = re.compile(r"[=!]=\s*\Z")
_COMPARED_BEHIND = re.compile(r"\s*[=!]=")
_LETTER = re.compile(r"[^\W\d_]")


def without_quoted_source_words(formula: str, source: str) -> str:
    """The formula with a blank for each compared text that the source prints."""

    def blank(match: re.Match[str]) -> str:
        words = (match["double"] or match["single"] or "").split()
        compared = _COMPARED_BEFORE.search(
            formula, 0, match.start()
        ) or _COMPARED_BEHIND.match(formula, match.end())
        if not compared or not _LETTER.search(" ".join(words)):
            return match.group()
        printed = r"\s+".join(map(re.escape, words))
        if not re.search(rf"(?<!\w){printed}(?!\w)", source):
            return match.group()
        return '""'

    return _QUOTED.sub(blank, formula)
