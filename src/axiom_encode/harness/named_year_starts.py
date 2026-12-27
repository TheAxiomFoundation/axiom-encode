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

* an amount (A, B) dates only a version whose formula is that amount, in a rule whose
  own proof quotes the amount at that place;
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
# The comma of a list is not part of the amount: "for fiscal year 1991, $5,000,000, for
# fiscal year 1992, $10,000,000" puts each amount behind its year.
_AMOUNT = (
    r"(?:^|(?<=[\s(\u2014\u2013]))\$ ?(?P<amount>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?![\d,.])(?: (?P<scale>million|billion))?"
)
_APPROPRIATED = r" (?:is |are )?(?:appropriated )?for "
_LATER = r"(?:succeeding|subsequent|following)"
# The words open a clause: a capital letter, or a small one at the start of the text,
# behind a punctuation mark (also with "and") or a list mark of a clause. So "except for
# fiscal year 2003 and each ..." and "shall not apply for ..." are no form. An amount in
# front makes it form A, which ties the year to the version with that amount.
_LIST_MARK = r"(?:^|[.;:] (?:(?:and|or) )?|\u2014 ?)(?:\([0-9A-Za-z]{1,6}\) ?)+"
_OPENS = (
    rf"(?:(?:^|\s)(?-i:(?=[FDI]))|(?:^|{_LIST_MARK}|[.;:,(\u2014\u2013] ?|[,;] and )"
    r"(?-i:(?=[fdi])))"
)
# Behind the words the clause goes on. A capital letter or a bracket there shows that
# they stand in a heading, and the text below it can name another year.
_GOES_ON = r"(?-i:(?! ?[A-Z(]|\. ?[\u2014\u2013]))"


def _open_ended(unit: str) -> str:
    """ "... and each {unit} thereafter", "... and each succeeding {unit}"."""

    return (
        r",? and,? (?:(?:for|in|during) )?(?:(?:each|every|all) )?"
        rf"(?:{_LATER} {unit}|{unit} thereafter)\b{_GOES_ON}"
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
        rf"{_OPENS}(?P<words>(?:for|in|during) {_FISCAL}{_YEAR}"
        rf"{_open_ended('fiscal years?')})",
        re.IGNORECASE,
    ),
    # E: "for fiscal year 1985 and thereafter".
    re.compile(
        rf"{_OPENS}(?P<words>(?:for|in|during) {_FISCAL}{_YEAR},? and thereafter\b"
        rf"{_GOES_ON})",
        re.IGNORECASE,
    ),
)
# "For the 2023 income tax year and each income tax year thereafter". The year is that
# of the taxpayer, so no taxpayer begins it before January 1. Only this wording: a
# plain "tax year" can be the real property tax year, which begins on October 1 in the
# District of Columbia.
_INCOME = r"income tax years?"
_INCOME_TAX_FORMS = (
    re.compile(
        rf"{_OPENS}(?P<words>for the {_YEAR} {_INCOME}{_open_ended(_INCOME)})",
        re.IGNORECASE,
    ),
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
            words = (
                match["words"]
                if "words" in form.groupindex
                else match[0].lstrip(" .;:,(\u2014\u2013").removeprefix("and ")
            )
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
    text, so a quote that is cut in the middle of a phrase makes no form. For an
    amount the quote need hold only the amount, not the year behind it.
    """

    text = _folded(unit_text)
    amount = _formula_amount(formula)
    spans = list(_quoted_spans(text, quotes))
    for named in _named_years(citation_path, text):
        quoted_to = (
            named.end
            if named.amount is None
            else named.begin + re.match(r"\$ ?[\d,.]*\d", named.words).end()
        )
        if (
            named.start == start
            and (named.amount is None or named.amount == amount)
            and any(a <= named.begin and quoted_to <= b for a, b in spans)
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
