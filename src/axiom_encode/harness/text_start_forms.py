"""Whether a unit text says that something begins on a date that it prints (#2941).

A printed date can be the day of an example person, the end of a rule, or the
day of another event. It supports a start only where the text around it says
that something begins, and only when the unit prints the same date nowhere
without that. "Entered on 5/16/80 ... beginning 5/16/80" tells of one person.
"Prior to July 1, 2004 ... on or after July 1, 2004" holds two rules, and the
date starts only one of them, which code cannot tell apart. The end of a period
is a start where the text prints the period as one: "beginning on or after
January 1, 2025, but before January 1, 2027". The next state begins there.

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
# Directly in front of the date, on text with single spaces and line breaks. A
# stamp of an edition ("Revised", "Issued") must open its line or its clause.
_BEGINS_BEFORE = re.compile(
    r"(?:"
    r"(?<!\w[-\u00ad\u2010-\u2014])"
    r"\b(?:(?:takes?|go(?:es)? into) effect|took effect|effective|operative|eff)\b\.?"
    r"(?:\sdates?)?"
    r"|\b(?:com(?:es?|ing)|came) into (?:force|effect|operation)\b"
    r"|\b(?:(?:with|has|have|in) effect|in force) from\b"
    r"|\b(?:begin(?:s|ning)?|start(?:s|ing)?|commenc(?:es?|ing))\b"
    r"|\b(?:on (?:or|and)|from and) after"
    r"|\b(?:issue|revision|release|start|beginning)\sdate"
    r"|(?:^|\n|[.:;|*\u2022\u2010-\u2014-])\s?(?:last\s)?(?:revised|rev|updated|issued)\b\.?"
    r"|\((?:revised|rev|updated)\b\.?"
    r")[\s:;,|*(\u2010-\u2014-]{0,6}(?:(?:is|on|as of|of|from|with)\s)?(?:the )?\Z",
    re.IGNORECASE,
)
# A negation up to two words in front of the form turns it around: "no longer
# effective", "may not become effective", "does not begin", "ceases to be
# effective".
_NEGATED = re.compile(
    r"\b(?:no longer|not|never|cannot|ceases? to)(?: \w+){0,2} ?\Z", re.IGNORECASE
)
# The end of a period directly in front of the date, and what opens that period
# in the same sentence. "At the beginning of the interview" opens none. A small
# letter or a number behind a full stop goes on with the sentence ("Jan. 1").
_BUT_BEFORE = re.compile(r"\bbut\s+before\s+(?:the\s+)?\Z", re.IGNORECASE)
_PERIOD_OPENS = re.compile(
    r"\b(?:beginning(?!\s+of\b)|on\s+(?:or|and)\s+after)\b", re.IGNORECASE
)
_SENTENCE_ENDS = re.compile(r"[.!?][\"')\]\u2019\u201d]*\s+(?=[^\sa-z\d])|\n[^\S\n]*\n")
# Directly behind the date: the end of a period, or "and after".
_BEGINS_BEHIND = re.compile(
    r",? ?(?:(?:to|through|thru|until|[-\u2010-\u2014]{1,2})\s?(?P<end>.+)"
    r"|(?:(?:and|or) (?:after|later|thereafter)|onwards?|forward)\b(?P<more>.*))",
    re.IGNORECASE | re.DOTALL,
)
# Where such a period can open: at the start of a line or clause, behind a
# number, a word in "-ed" ("suspended 1/1/25 through 6/30/25"), a word in capitals
# (the title of a table) or one of these words. "Prior to 10/01/22 or after
# 9/30/24" opens none.
_OPENS_PERIOD = re.compile(
    r"(?:^|\n|[\d.:;,|*(\u2022]"
    r"|\b(?:from|of|on|is|are|was|were|for|period|dates?|[a-z]+ed)"
    r"|(?-i:\b[A-Z]{2,}))\s?\Z",
    re.IGNORECASE,
)
_RAW, _WINDOW = 400, 64


def _one_line(text: str) -> str:
    """``text`` with each run of white space as one line break or one space."""

    return re.sub(r"\s+", lambda run: "\n" if "\n" in run[0] else " ", text)


def says_start(text: str, start: int, end: int) -> bool:
    """Whether the text around the date at ``start`` says that something begins."""

    raw = text[max(0, start - _RAW) : start]
    if _BUT_BEFORE.search(raw) is not None:
        sentence = _SENTENCE_ENDS.split(raw)[-1]
        return _PERIOD_OPENS.search(sentence) is not None
    before = _one_line(raw)
    if start > _RAW or len(before) > _WINDOW:
        # The window does not begin at the start of the text.
        before = "x" + before[-_WINDOW:]
    form = _BEGINS_BEFORE.search(before)
    if form is not None:
        return _NEGATED.search(before[: form.start()]) is None
    behind = _BEGINS_BEHIND.match(_one_line(text[end : end + _RAW])[:_WINDOW])
    if behind is None or _OPENS_PERIOD.search(before) is None:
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
