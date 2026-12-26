"""An amount of time, or a percentage, that a comma sets apart from one citation.

`Under § 273.2, 30 days after the notice` cites one section and states an amount. The
citation patterns of the tokenizer and of numeric recall also read lists (`§§ 5, 30`),
so they take the 30 along. `set_amounts_apart` prevents that in one form only: a
citation with one number, a comma, a number, and right behind it a unit of time or
`percent`. Two readers use it: the two gates of numeric recall, and the reader of
evidence. The others read the text as before: for them `under § 273.2, 30 days` could
become the limit `under 30`, and the 30 a part of the computation beside it.
"""

from __future__ import annotations

import re

_BLANK = r"[ \t\u00a0\u2009\u202f]"
_CODE = r"\d+\s+(?:U\.?\s*S\.?\s*C\.?|C\.?\s*F\.?\s*R\.?|C\.?\s*C\.?\s*R\.?)\s+"
_CFR = r"\d+\s+C\.?\s*F\.?\s*R\.?\s+"
_PERCENT = rf"{_BLANK}?(?:percent\b|%)"
_ONE_CITATION_AND_AN_AMOUNT = re.compile(
    # A plural (`§§`, `parts`) needs a second number, so it is not read here.
    rf"(?<![\w§.,-])(?:(?i:{_CODE})?(?:§(?!§)\s*|(?i:section|sec\.?|chapter|part)\s+)"
    rf"|(?i:{_CFR}))"
    # One number with its paragraphs: `273.2(a)(1)`, `1396a`, `26-2-108`. `785.11-785.13`
    # is two.
    r"\d+[A-Za-z]{0,3}(?:\.\d+[A-Za-z]{0,3})*(?:-\d+[A-Za-z]{0,3})*(?:\([A-Za-z0-9]+\))*"
    rf"(?P<amount>,{_BLANK}+)"
    # `273.10 days` can be the next section, so an amount of time has no point.
    rf"(?:(?:\d{{1,3}}(?:,\d{{3}})+|\d+){_BLANK}+"
    r"(?:(?:calendar|business|working)\s+days?|days?|months?|years?|hours?)\b"
    # `part 225, 226 day care homes`
    r"(?!\s+care\b)"
    rf"|\d+(?:\.\d+)?(?P<percent>{_PERCENT}))"
)
_ANY_PERCENTAGE = re.compile(r"%|\bper\s?cent|\bpct\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r";|[.:](?=\s+[A-Z(]|\s*$)|\n\s*\n")


def _is_only_percentage(text: str, start: int, end: int) -> bool:
    """Whether the clause around a percentage names no other one."""

    # A clause is read 1,000 characters to each side, so a long text stays linear.
    first = max(0, start - 1000)
    ends = [found.end() for found in _CLAUSE_END.finditer(text, first, start)]
    last = _CLAUSE_END.search(text, end, end + 1000)
    clause = text[ends[-1] if ends else first : last.start() if last else end + 1000]
    return len(_ANY_PERCENTAGE.findall(clause)) == 1


def set_amounts_apart(text: str) -> str:
    """The text with each such citation blanked, and a semicolon for its comma.

    No reader takes the amount for a further number of a citation then, also not of an
    earlier one: `paragraph (a) of 7 CFR 273.2, 30 days`. Every character keeps its place.
    """

    def blank(found: re.Match[str]) -> str:
        start, comma = found.start(), found.start("amount")
        if found["percent"] and not _is_only_percentage(text, comma, found.end()):
            return found.group()
        line = text[text.rfind("\n", 0, start) + 1 : start]
        if not line.strip() and found.group()[:1] in "CcPp":
            return found.group()  # `Part 2, 12 months` opens a heading.
        return " " * (comma - start) + ";" + found.group()[comma - start + 1 :]

    return _ONE_CITATION_AND_AN_AMOUNT.sub(blank, text)
