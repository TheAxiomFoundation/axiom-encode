"""Whether the dates of a statute or regulation say nothing against the capture day.

The capture day claims only that the text was in force when the corpus read it.
"An alien who was lawfully residing in the United States on August 22, 1996"
does not make that false. A later date, a printed start, an end and a date that
is not read in full can: they bar the capture day, as every date did before.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct")
_MONTHS += ("nov", "dec")
_MONTH = (
    r"(?P<month>Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|Apr(?:il|\.)?|May|June?"
    r"|July?|Aug(?:ust|\.)?|Sept?(?:ember|\.)?|Oct(?:ober|\.)?|Nov(?:ember|\.)?"
    r"|Dec(?:ember|\.)?)"
)
# A month in words, a day and a four-digit year: the one form with one reading.
_FULL_DATE = re.compile(
    rf"(?<![\w/-]){_MONTH}\s+(?P<day>\d{{1,2}})\s?,\s*(?P<year>(?:19|20)\d\d)(?![\w/-])"
)
# An end or a deadline in the clause of the date, before or after it.
_CLAUSE_LIMIT = re.compile(
    r"\b(?:before|until|till|through|thru|prior|preced\w*|deadline|end(?:s|ed|ing)?"
    r"|clos\w*|ceas\w*|terminat\w*|no\s+longer|not\s+apply|unless|between)\b",
    re.IGNORECASE,
)
# "by September 30, 2006", "not later than 180 days after September 19, 1988"
_NEAR_LIMIT = re.compile(
    r"\b(?:(?:by|to)|(?:than|within)\b(?:\s+\S+){0,5})\s*$", re.IGNORECASE
)
# The end of a rule, anywhere in the unit.
_RULE_END = re.compile(
    r"\b(?:expir|sunset|repeal|rescind|rescission|suspend|discontinu|abolish|eliminat"
    r"|void|inoperative|supersed|former)\w*",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[.;:\u2014]\s|\s\([0-9A-Za-z]{1,5}\)\s")


def only_past_dates_that_start_and_end_nothing(
    text: str,
    capture: date,
    *,
    starts: Callable[[date], bool],
    prints_any_date: Callable[[str], bool],
) -> bool:
    """Whether every date of ``text`` is full, past, and no start or end.

    ``starts`` says whether the text starts a rule on a date or on the day after
    it ("years beginning after December 31, 2010"); ``prints_any_date``
    is the broad reader, which must find nothing else in the text: a bare year, a
    month with its year and a numeric date still bar the capture day.
    """

    if _RULE_END.search(text):
        return False
    found = list(_FULL_DATE.finditer(text))
    for match in found:
        month = _MONTHS.index(match["month"][:3].lower()) + 1
        try:
            day = date(int(match["year"]), month, int(match["day"]))
        except ValueError:
            return False
        if day > capture or starts(day):
            return False
        before = _CLAUSE_END.split(text[: match.start()])[-1]
        after = _CLAUSE_END.split(text[match.end() :])[0]
        if (
            _CLAUSE_LIMIT.search(before)
            or _CLAUSE_LIMIT.search(after)
            or _NEAR_LIMIT.search(before)
        ):
            return False
    return bool(found) and not prints_any_date(_FULL_DATE.sub("the day", text))
