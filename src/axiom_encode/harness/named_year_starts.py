"""A start on the first day of a fiscal or income tax year that the text names.

"There is appropriated $283,000,000 for fiscal year 2006" prints no day, but the
fiscal year of the United States begins on October 1 of the year before
(31 U.S.C. 1102). "For the 2023 income tax year and each income tax year
thereafter" names the first year of a rule, and a calendar-year taxpayer begins it
on January 1.

The forms are a closed list. Words that only mention a year ("in effect during
fiscal year 1994", "through fiscal year 2034") are no form, and a wording that is
not here is no basis. Form names are those of the reader standard.

A form dates one thing, not the whole unit:

* an amount (A, B) dates only a version whose formula is that amount;
* the other forms date only a rule whose own proof quotes the words of the form.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date

# Codes only: "us/statute/42/...", "us/regulation/7/...". A public law, a bill or a
# session law also prints the text that it strikes; its paths have a name there.
_FEDERAL_CODE = re.compile(r"us/(?:statute|regulation)/[0-9]+[A-Za-z]?/.+")
_STATE_CODE = re.compile(r"us-[a-z]{2}/(?:statute|regulation)/[0-9][^/]*(?:/.+)?")

# The federal fiscal year began on July 1 up to fiscal year 1976.
_YEAR = r"(?P<year>19(?:7[7-9]|[89]\d)|20\d\d)(?!\d)"
_FISCAL = r"(?:Federal )?fiscal years? "
_AMOUNT = r"\$ ?(?P<amount>\d[\d,]*(?:\.\d+)?)(?: (?P<scale>million|billion))?"
_APPROPRIATED = r",? (?:is |are )?(?:appropriated )?for "
_LATER = r"(?:succeeding|subsequent|following)"


def _open_ended(unit: str) -> str:
    """ "... and each {unit} thereafter", "... and each succeeding {unit}"."""

    return (
        r",? and,? (?:(?:for|in|during) )?(?:(?:each|every|all) )?"
        rf"(?:{_LATER} {unit}|{unit} thereafter)\b"
    )


_AMOUNT_FORMS = (
    # A: "$2,000,000 for fiscal year 1993".
    re.compile(rf"{_AMOUNT}{_APPROPRIATED}{_FISCAL}{_YEAR}", re.IGNORECASE),
    # B: "$140,000,000 for the period of fiscal years 2009 through 2015".
    re.compile(
        rf"{_AMOUNT}{_APPROPRIATED}(?:the period of|each of(?: the)?) {_FISCAL}{_YEAR}"
        r"(?=,| and\b| through\b| to\b)",
        re.IGNORECASE,
    ),
)
_FISCAL_FORMS = (
    # C: "Beginning in fiscal year 1992, ...", only where a clause begins.
    re.compile(
        r"(?:^|[.;:,(\u2014\u2013] ?|\band )(?:beginning|starting) (?:with|in|on) "
        rf"(?:the )?{_FISCAL}{_YEAR}",
        re.IGNORECASE,
    ),
    # D: "for fiscal year 2027 and each fiscal year thereafter".
    re.compile(
        rf"\b(?:for|in|during) {_FISCAL}{_YEAR}{_open_ended('fiscal years?')}",
        re.IGNORECASE,
    ),
    # E: "for fiscal year 1985 and thereafter".
    re.compile(
        rf"\b(?:for|in|during) {_FISCAL}{_YEAR},? and thereafter\b", re.IGNORECASE
    ),
)
# "For the 2023 income tax year and each income tax year thereafter". The year is that
# of the taxpayer, so no taxpayer begins it before January 1. Only this wording: a
# plain "tax year" can be the real property tax year, which begins on October 1 in the
# District of Columbia.
_INCOME = r"income tax years?"
_INCOME_TAX_FORMS = (
    re.compile(rf"\bfor the {_YEAR} {_INCOME}{_open_ended(_INCOME)}", re.IGNORECASE),
)


def _folded(text: str) -> str:
    return " ".join(text.split())


def _amount(match: re.Match[str]) -> float:
    scale = {"million": 1e6, "billion": 1e9}.get((match["scale"] or "").lower(), 1)
    return round(float(match["amount"].replace(",", "")) * scale, 2)


def _formula_amount(formula: object) -> float | None:
    if isinstance(formula, bool) or not isinstance(formula, int | float | str):
        return None
    text = str(formula).strip()
    if not re.fullmatch(r"\d+(?:_\d+)*(?:\.\d+)?", text):
        return None
    return round(float(text.replace("_", "")), 2)


def _quoted_spans(text: str, quotes: Sequence[str]) -> Iterator[tuple[int, int]]:
    for quote in map(_folded, quotes):
        at = text.find(quote) if quote else -1
        while at >= 0:
            yield at, at + len(quote)
            at = text.find(quote, at + 1)


@dataclass(frozen=True)
class _NamedYear:
    """One form in the unit text: the day, the words and, for A and B, the amount."""

    start: date
    words: str
    begin: int
    end: int
    amount: float | None = None


def _named_years(citation_path: str, text: str) -> Iterator[_NamedYear]:
    if _FEDERAL_CODE.fullmatch(citation_path):
        forms, month, before = (*_AMOUNT_FORMS, *_FISCAL_FORMS), 10, 1
    elif _STATE_CODE.fullmatch(citation_path):
        forms, month, before = _INCOME_TAX_FORMS, 1, 0
    else:
        return
    for form in forms:
        for match in form.finditer(text):
            words = match[0].lstrip(" .;:,(\u2014\u2013")
            yield _NamedYear(
                date(int(match["year"]) - before, month, 1),
                words,
                match.end() - len(words),
                match.end(),
                _amount(match) if form in _AMOUNT_FORMS else None,
            )


def named_year_start(
    start: date,
    *,
    citation_path: str,
    unit_text: str,
    formula: object,
    quotes: Sequence[str],
) -> str | None:
    """The words of the unit that name the year which begins on ``start``.

    ``quotes`` are the proof texts of the rule. The words are read in the unit
    text, so a quote that is cut in the middle of a phrase makes no form.
    """

    text = _folded(unit_text)
    amount = _formula_amount(formula)
    spans = list(_quoted_spans(text, quotes))
    for named in _named_years(citation_path, text):
        if named.start == start and (
            named.amount == amount
            if named.amount is not None
            else any(a <= named.begin and named.end <= b for a, b in spans)
        ):
            return named.words
    return None


def named_year_offers(
    citation_path: str, unit_text: str
) -> tuple[tuple[date, str], ...]:
    """Each day that a form of the unit gives, with its first words."""

    offers: dict[date, str] = {}
    for named in _named_years(citation_path, _folded(unit_text)):
        offers.setdefault(named.start, named.words)
    return tuple(sorted(offers.items()))
