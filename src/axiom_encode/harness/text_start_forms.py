"""Whether a unit text says that something begins on a date that it prints (#2941).

A printed date can be the day of an example person, the end of a rule, or the
day of another event. It supports a start only where the text around it says
that something begins, and only when the unit prints the same date nowhere
without that. "Entered on 5/16/80 ... beginning 5/16/80" tells of one person.
"Prior to July 1, 2004 ... on or after July 1, 2004" holds two rules, and the
date starts only one of them, which code cannot tell apart.

Only the forms below count. There is no list of contexts that are no start.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import date

_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
)
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
#: A date with its day, in each form that the reader of a printed date reads.
FULL_DATE = re.compile(
    r"(?<![\d/-])(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/-]\d{1,2}[/-](?:\d{4}|\d{2}))"
    r"(?![\d/-])"
    rf"|\b{_MONTH}\s+{_DAY},?\s+\d{{4}}(?!\d)"
    rf"|(?<![\d/-]){_DAY}(?:(?:\s+day)?\s+of)?\s+{_MONTH},?\s+\d{{4}}(?!\d)"
    # "18 Nov 25", but no "2 June 15, 2026".
    rf"|(?<![\d/-]){_DAY}\s+{_MONTH},?\s+\d{{2}}(?!\d)(?!(?:st|nd|rd|th)?,?\s*\d{{4}})",
    re.IGNORECASE,
)
# Directly in front of the date. "No longer effective" and "not effective" turn
# the form around. A stamp of an edition ("Revised", "Issued") must open its
# clause, as it must in front of a month with a year.
_BEGINS_BEFORE = re.compile(
    r"(?:"
    r"(?<!\bnot )(?<!\blonger )(?<!\bnever )"
    r"\b(?:(?:in )?effect|effective|eff)\b\.?(?: dates?)?"
    r"|\b(?:begin(?:s|ning)?|start(?:s|ing)?|commenc(?:es?|ing))\b"
    r"|\b(?:on (?:or|and)|from and) after"
    r"|\b(?:issue|revision|start|beginning) date"
    r"|(?:^|[^\w\s]) ?(?:revised|rev|updated|issued|dated)\b\.?"
    r") ?[:;,|(-]{0,2} ?(?:(?:is|on|as of|from|with) )?(?:the )?\Z",
    re.IGNORECASE,
)
# Directly behind the date: the end of a period, or "and after".
_BEGINS_BEHIND = re.compile(
    r",? ?(?:(?:to|through|thru|until|[-\u2010-\u2014]) ?(?P<end>.+)"
    r"|(?:(?:and|or) (?:after|later|thereafter)|onwards?|forward)\b)",
    re.IGNORECASE,
)
_WINDOW = 48


def says_start(text: str, start: int, end: int) -> bool:
    """Whether the text around the date at ``start`` says that something begins."""

    before = re.sub(r"\s+", " ", text[max(0, start - _WINDOW) : start])
    if start > _WINDOW:
        # The window does not begin at the start of the text.
        before = "x" + before
    if _BEGINS_BEFORE.search(before):
        return True
    behind = _BEGINS_BEHIND.match(re.sub(r"\s+", " ", text[end : end + _WINDOW]))
    return behind is not None and (
        behind["end"] is None or FULL_DATE.match(behind["end"]) is not None
    )


def text_prints_start(
    text: str, value: date, prints: Callable[[str, date], bool]
) -> bool:
    """Whether ``text`` prints ``value``, and as a start wherever it prints it.

    ``prints`` is the reader of a printed date
    (``start_date_evidence.text_prints_date``). It has its own positive form for
    a month with a year, so only a date with its day is judged here. A date that
    is not the first of a month and that :data:`FULL_DATE` misses is no start.
    """

    if not prints(text, value):
        return False
    places = [
        says_start(text, *found.span())
        for found in FULL_DATE.finditer(text)
        if prints(found.group(0), value)
    ]
    return all(places) if places else value.day == 1
