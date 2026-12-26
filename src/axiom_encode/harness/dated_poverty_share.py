"""One product that a sentence with a slash date can ask for.

A page of Arizona's SNAP manual opens with "200% of the current Federal Poverty Level
(FPL) is used for all of the following: Effective 03/01/2026, the maximum gross
monthly income of ...". The check for a witnessed computation reads the slashes of the
date as a division, so it refused every draft that multiplies the rate by the monthly
level.

This module reads one form for certain: plain numbers times one amount whose name says
that it is the monthly poverty level. If the numbers come to the printed percentage,
the date alone asks for nothing. An unexplained twelfth is wrong. That
check decides about every other formula and every other sentence as if this module
didn't exist.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Iterable, Iterator
from typing import Any

# A whole date: "03/01/2026", "1/1/14", "31/03/2026". A longer chain of slashes, a
# decimal part (`0.5/12/2026`) and an amount (`$5/10/25`) are none.
_SLASH_DATE = re.compile(
    r"(?<![\w/.$])(?:(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2]))/(?:(?:19|20)\d{2}|\d{2})"
    r"(?![\w/%]|\.\d)"
)
# A percentage, with the words that take it of the poverty level if they follow.
_PERCENTAGE = re.compile(
    r"(?<![\d.,])(\d+(?:\.\d+)?)\s*(?:%|per\s?cent\b)"
    r"(\s*of\s+(?:(?:the|current|federal|income)\s+)*"
    r"(?:poverty\s+(?:level|guideline|line)s?|fpi?[lg])\b)?",
    re.IGNORECASE,
)
_YEARLY = re.compile(r"\b(?:years?|annum)\b|annual|yearly", re.IGNORECASE)
_PERCENT_MARK = re.compile(r"%|per\s*cent\b", re.IGNORECASE)
_DIVISION = re.compile(
    r"[/÷⁄∕¼½¾⅐-⅞↉]|\b(?:divid(?:e[ds]?|ing)|fraction|twelfths?|twelve|12)\b",
    re.IGNORECASE,
)
_JURISDICTION = (
    r"us|united_states|al|ak|az|ar|ca|co|ct|de|dc|fl|ga|hi|id|il|in|ia|ks|ky|la|"
    r"me|md|ma|mi|mn|ms|mo|mt|ne|nv|nh|nj|nm|ny|nc|nd|oh|ok|or|pa|ri|sc|sd|tn|"
    r"tx|ut|vt|va|wa|wv|wi|wy|pr|gu|vi|as|mp|alabama|alaska|arizona|arkansas|"
    r"california|colorado|connecticut|delaware|district_of_columbia|florida|"
    r"georgia|hawaii|idaho|illinois|indiana|iowa|kansas|kentucky|louisiana|"
    r"maine|maryland|massachusetts|michigan|minnesota|mississippi|missouri|"
    r"montana|nebraska|nevada|new_hampshire|new_jersey|new_mexico|new_york|"
    r"north_carolina|north_dakota|ohio|oklahoma|oregon|pennsylvania|rhode_island|"
    r"south_carolina|south_dakota|tennessee|texas|utah|vermont|virginia|"
    r"washington|west_virginia|wisconsin|wyoming|puerto_rico|guam|virgin_islands|"
    r"american_samoa|northern_mariana_islands"
)
_LEVEL = r"(?:poverty_(?:level|guideline|line)s?|fpi?[lg])"
_MONTHLY_LEVEL = re.compile(
    rf"(?:(?:current|federal|the|{_JURISDICTION})_)*"
    rf"(?:monthly_(?:(?:current|federal|income)_)*{_LEVEL}|{_LEVEL}_monthly)"
    r"(?:_amount)?(?:_(?:for|by)_\w+)?"
)
# What ends the opening of a list on the line of its first entry.
_OPENING_END = re.compile(r"(?:[:—●•]|–(?!\d))(?!\Z)")
ADVICE = (
    " This sentence takes a percentage of the poverty level. Compute that product in a "
    "rule of its own: the rate times one amount named as the monthly poverty level, "
    "such as `monthly_federal_poverty_level`, or times a yearly level divided by 12, "
    "and nothing else. For its formula, quote words of this sentence that the page "
    "prints only once, up to its end. Include nothing of the opening of a list, which a "
    "colon, a dash, a bullet or a line break ends, and nothing from another entry."
)


def dated_poverty_share(text: str) -> float | None:
    """The rate, if a slash date and one percentage of the poverty level are printed.

    Another percentage beside it, or a yearly amount, leaves the sentence unread.
    """

    # The Arizona page's navigation heading is outside the first sentence.
    text = text.removeprefix("Previous Years\n\n")
    if not _SLASH_DATE.search(text) or _YEARLY.search(text):
        return None
    percentage = _PERCENTAGE.search(text)
    if not percentage or not percentage[2] or len(_PERCENT_MARK.findall(text)) != 1:
        return None

    from . import source_completeness as sc

    remaining = without_slash_dates(text)
    if _DIVISION.search(remaining) or re.search(
        rf"\b{sc._ENGLISH_FRACTION_PHRASE}\b", remaining, re.IGNORECASE
    ):
        return None
    return float(percentage[1]) / 100


def without_slash_dates(text: str) -> str:
    """Blank each slash date and keep the offsets.

    The blank is no space, so the words around it can't meet a sign beside it.
    """

    return _SLASH_DATE.sub(lambda match: "\0" * len(match.group()), text)


def is_monthly_share(
    leaf: str, share: float, environment: dict[str, Any]
) -> bool | None:
    """Whether a formula is the share of the monthly level, or None if unread."""

    from . import source_completeness as sc

    number = 1.0
    amounts = []
    for factor, divides in _factors(sc._parse_formula_expression(leaf)):
        value = sc._known_numeric_formula_value(factor, environment)
        if value is None:
            amounts.append((factor, divides))
        elif divides:
            number = number / float(value) if value else math.nan
        else:
            number *= float(value)
    if len(amounts) != 1 or amounts[0][1] or not _is_monthly_level(amounts[0][0]):
        return None
    if math.isclose(number, share):
        return True
    return False if math.isclose(number, share / 12) else None


def quotes_own_words(quotes: Iterable[str], text: str, page: str) -> bool:
    """Whether a rule quotes words that the page prints in this sentence only.

    The opening of a list doesn't count. Where only a line break ends it, it looks like
    a sentence that goes on, so a quotation has to reach the last line.
    """

    entry = _OPENING_END.split(text.strip())[-1]
    own, last_line = _one_line(entry), _one_line(entry.rpartition("\n")[2])
    whole = _one_line(page)
    return any(
        quote in own
        and own.find(quote) + len(quote) > len(own) - len(last_line)
        and 0 <= whole.find(quote) == whole.rfind(quote)
        for quote in map(_one_line, quotes)
    )


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _factors(
    node: ast.expr | None, divides: bool = False
) -> Iterator[tuple[ast.expr | None, bool]]:
    """The factors of a product, each with whether the product divides by it."""

    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        yield from _factors(node.left, divides)
        yield from _factors(node.right, divides != isinstance(node.op, ast.Div))
    else:
        yield node, divides


def _is_monthly_level(node: ast.expr) -> bool:
    """Whether a name, or the name of a table that is looked up, says so."""

    if isinstance(node, ast.Subscript):
        node = node.value
    return isinstance(node, ast.Name) and bool(_MONTHLY_LEVEL.fullmatch(node.id))
