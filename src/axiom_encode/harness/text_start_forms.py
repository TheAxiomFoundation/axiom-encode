"""Whether a manual says that something begins on a date that it prints (#2941).

A printed date can be the day of an example person, the end of a rule, or the
day of another event. It supports a start only where the text around it says
that something begins, and only when the unit prints the same date nowhere
without that. "Entered on 5/16/80 ... beginning 5/16/80" tells of one person.
"Prior to July 1, 2004 ... on or after July 1, 2004" holds two rules, and the
date starts only one of them, which code cannot tell apart. The end of a period
is a start where the text prints the period as one: "beginning on or after
January 1, 2025, but before January 1, 2027". The next state begins there.

Only the forms below count. There is no list of contexts that are no start. Only
the text of a manual is judged. A statute or a regulation often gives a right
start without a form ("to $2,400 on January 1, 1985").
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
# The forms below read text in which each run of white space is one space or one
# line break (`_one_line`). Stored text wraps, so a line break can stand between
# any two words of a form.
# Directly in front of the date. A stamp of an edition ("Revised", "Issued") must
# open its line or its clause. A small letter behind a line break goes on with the
# sentence of the line before ("The notice was\nissued July 1, 2024").
_BEGINS_BEFORE = re.compile(
    r"(?:"
    r"(?<!\w[-\u00ad\u2010-\u2014])"
    r"\b(?:(?:takes?|took|go(?:es)?\sinto)\seffect|effective|operative|eff)\b\.?"
    r"(?:\sdates?)?"
    r"|\b(?:com(?:es?|ing)|came)\sinto\s(?:force|effect|operation)\b"
    r"|\b(?:(?:with|has|have|in)\seffect|in\sforce)\sfrom\b"
    r"|\b(?:begins?|starts?|commences?)\b"
    r"|(?P<time>\b(?:beginning\b|starting\b|commencing\b|(?:on\s(?:or|and)|from\sand)\safter))"
    r"|\b(?:issue|revision|release|start|beginning)\sdate"
    r"|(?:^|\n(?-i:(?![a-z]))|[.:;|*\u2022\u2010-\u2014-])\s?(?:last\s)?(?:revised|rev|updated|issued)\b\.?"
    r"|\((?:revised|rev|updated)\b\.?"
    r")[\s:;,|*(\u2010-\u2014-]{0,6}(?:(?:is|on|as\sof|of|from|with)\s)?(?:the\s)?\Z",
    re.IGNORECASE,
)
# A negation of the beginning itself turns the form around: "no longer effective",
# "may not become effective", "does not begin", "ceases to be effective". A negation
# of anything else does not, and never one in front of a point in time (`time`): from
# that day on, "the limit does not apply on or after July 1, 2023", "they are not
# lawfully present beginning 10/15/2001".
_NEGATED = re.compile(
    r"\b(?:no\slonger|not|never|cannot|ceases?\sto)(?:\s(?:yet|again|be|become))*\s\Z",
    re.IGNORECASE,
)
# The end of a period directly in front of the date, and what opens that period
# in the same sentence. "At the beginning of the interview" opens none. A small
# letter or a number behind a full stop goes on with the sentence ("Jan. 1").
_BUT_BEFORE = re.compile(r"\bbut\s+before\s+(?:the\s+)?\Z", re.IGNORECASE)
_PERIOD_OPENS = re.compile(
    r"\b(?:beginning(?!\s+of\b)|on\s+(?:or|and)\s+after)\b", re.IGNORECASE
)
_SENTENCE_ENDS = re.compile(r"[.!?][\"')\]\u2019\u201d]*\s+(?=[^\sa-z\d])|\n[^\S\n]*\n")
# Directly behind the date: the end of a period, or "and after". A dash on the next
# line opens a list item and no end of a period.
_BEGINS_BEHIND = re.compile(
    r",?(?:(?:\s?(?:to|through|thru|until)| ?[-\u2010-\u2014]{1,2})\s?(?P<end>.+)"
    r"|\s?(?:(?:and|or)\s(?:after|later|thereafter)|onwards?|forward)\b(?P<more>.*))",
    re.IGNORECASE | re.DOTALL,
)
# A word in front of the date that makes it the end of a period or the last day
# before one: "prior to 10/01/22 or after 9/30/24" opens no period on 10/01/22.
_ENDS_THERE = re.compile(
    r"(?:\b(?:before|prior\sto|until|through|thru|by|than|after)|\d,?\sto)\s?(?:the\s)?\Z",
    re.IGNORECASE,
)
#: How many characters are read on each side of the date.
_WINDOW = 400


def _one_line(text: str) -> str:
    """``text`` with each run of white space as one line break or one space."""

    return re.sub(r"\s+", lambda run: "\n" if "\n" in run[0] else " ", text)


def says_start(text: str, start: int, end: int) -> bool:
    """Whether the text around the date at ``start`` says that something begins."""

    raw = text[max(0, start - _WINDOW) : start]
    if _BUT_BEFORE.search(raw) is not None:
        sentence = _SENTENCE_ENDS.split(raw)[-1]
        return _PERIOD_OPENS.search(sentence) is not None
    before = _one_line(raw)
    if start > _WINDOW:
        # The window does not begin at the start of the text.
        before = "x" + before
    form = _BEGINS_BEFORE.search(before)
    if form is not None:
        negated = _NEGATED.search(before[: form.start()]) is not None
        return form["time"] is not None or not negated
    behind = _BEGINS_BEHIND.match(_one_line(text[end : end + _WINDOW]))
    if behind is None or _ENDS_THERE.search(before) is not None:
        return False
    if behind["end"] is None:
        return FULL_DATE.match(behind["more"].lstrip()) is None
    return FULL_DATE.match(behind["end"]) is not None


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
