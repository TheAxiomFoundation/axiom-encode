"""Numbers that only name something, which numeric recall discharges in US units.

A section number, the number of an act or of a form, the year of a date, the mark of
a footnote and the count of a printed list are no rule. No module can state one, so a
right module was refused for it. Each form here is one whole printed form with its
surroundings, and those prove what the number is. The number is released only there.
A form that lacks a part of its proof keeps its demand. ``numeric_recall_closed_forms``
registers and applies these rules.

``form-code/omb-control-number``
    One number ``<4 digits>-<4 digits>`` behind ``OMB`` or ``Office of Management and
    Budget``, with only the words of the label between them (``OMB Control
    Number: 0938-1148``). The label says ``number``, or the number stands directly
    behind ``OMB`` and one half has a leading zero (``OMB 0938-1188``, not ``OMB
    1500-2000``). Two halves that both read as years (``OMB 2025-2026``) are no control
    number. A second number of a list keeps its demand.
``citation/public-act-number``
    One number ``Public Act <year or General Assembly>-<n>`` (also ``P.A.``, ``Public
    Acts``, ``No.``) in a unit of Connecticut or Illinois, whose acts are numbered so. A
    second number of a list keeps its demand: ``24-81 and 24-82, 30-60 minutes``.
``citation/state-rule-number``
    A rule number of Ohio or Oklahoma, on that State's pages only: ``rule 5101:4-5-07
    of the Administrative Code``, ``OAC 340:50-11-111;``. The word before it and the
    end that the State prints behind it hold the number, or the whole list, on both
    sides. A list with anything else behind it keeps its demand.
``citation/cfr-title-before-sign``
    The second 7 in ``Title 7 of the Code of Federal Regulations (7 § C.F.R. 273.4)``,
    as Oklahoma prints it: the words before the bracket name the same title.
``date/year-before-amount``
    ``Effective <Month> <day>, <year>`` directly before a currency sign and its digits
    (``Effective October 1, 2026 $616``): the year. The number reader takes the
    sign for the end of an amount (``2026 $``). The comma is needed: ``October 1
    2026 $616`` can be a row of a table, and so can a date without ``Effective``. A
    date that decides keeps its year: ``born before January 2, 1960 $16,525``,
    ``contracts effective January 1, 1983``, and any date in a sentence with
    ``before``, ``after``, ``between``, ``until`` or ``since``.
``heading/own-section-number``
    ``CHANGE #04-2026 OCTOBER 01, 2026 360.01 DEDUCTIONS AND MAXIMUM ...``: behind the
    change notice of a manual page, a number whose section the citation path names,
    before a title of capital words. No other section's number stands before a title
    in the unit, since then the numbers can be the rows of a table.
``reference/own-section-number``
    The same section number behind words that point to it, in a manual or regulation:
    ``referenced in 220.04 Loss of ...``. Behind the number stands a word with a
    capital, a subdivision or the end of the sentence; before ``a month`` or ``to
    425.25`` the number keeps its demand. ``provided at 364.400 (G)`` needs the
    subdivision in brackets, because an amount is ``provided at 360.01`` too.
``heading/section-run``
    The headings ``<a>.1 <Title>``, ``<a>.2 <Title>`` ... of one manual page, with no
    gap. The first stands directly behind the page's own header. Eight words or more
    and a finished sentence stand between two of them, no two titles open with the same
    word, and the page prints no other number ``<a>.<n>``.
``footnote/marked-note``
    The number that opens a note, ``1 For SNAP purposes, ...``, behind a finished
    sentence or at the start of a line. The note opens with a function word (``For``,
    ``The``, ``If``), which no number can count, and its first sentence has eight words
    or more. The marks of the unit run from 1 up to this number, each glued to a word in
    small letters (``an elderly1 or disabled member``), and each number that opens a
    note has its mark. So the rows of a table (``18 If employed``) are no notes.
``list-count/written-twice``
    ``four (4) criteria``: the number as a word, the same number in brackets, and a
    noun. ``all of the following criteria:`` with the same noun opens a list with exactly
    that many numbered items. No period of time stands in these sentences: ``four (4)
    visits per year`` is a limit. ``four (4) months`` and ``at least two (2)
    conditions`` keep their demand.
``date/signature-time-zone``
    The offset behind the clock time of a digital signature, ``Digitally signed by ...
    Date: 2026.08.21 ... 10:39:52 -04'00'``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

RULE_OMB_NUMBER = "form-code/omb-control-number"
RULE_PUBLIC_ACT = "citation/public-act-number"
RULE_STATE_RULE = "citation/state-rule-number"
RULE_CFR_TITLE = "citation/cfr-title-before-sign"
RULE_DATE_YEAR = "date/year-before-amount"
RULE_OWN_SECTION_HEADING = "heading/own-section-number"
RULE_OWN_SECTION_REFERENCE = "reference/own-section-number"
RULE_SECTION_RUN = "heading/section-run"
RULE_MARKED_NOTE = "footnote/marked-note"
RULE_LIST_COUNT = "list-count/written-twice"
RULE_SIGNATURE_ZONE = "date/signature-time-zone"

#: The registered rules and what each proves.
IDENTIFIER_FORM_RULES = {
    RULE_OMB_NUMBER: "an OMB control number behind its label",
    RULE_PUBLIC_ACT: "the number of a Public Act of Connecticut or Illinois",
    RULE_STATE_RULE: "the number of a rule of Ohio or Oklahoma",
    RULE_CFR_TITLE: "the title of a federal regulation before a section sign",
    RULE_DATE_YEAR: "the year of an effective date that stands before a dollar amount",
    RULE_OWN_SECTION_HEADING: "a section of the unit's own path behind its page header",
    RULE_OWN_SECTION_REFERENCE: "a section of the unit's own document in a reference",
    RULE_SECTION_RUN: "a member of a run of numbered section headings",
    RULE_MARKED_NOTE: "the number of a footnote whose mark stands in the text",
    RULE_SIGNATURE_ZONE: "the time zone behind the clock time of a signature",
    RULE_LIST_COUNT: "the count of a list that follows with exactly that many items",
}

_Span = tuple[int, int]

# -- identifiers ---------------------------------------------------------------

_JOIN = r"[ \t]?[-‐‑–][ \t]?"
_END = r"(?![\w%]|[.,/‐-―−-][0-9])"
_CONTROL_NUMBER = rf"[0-9]{{4}}{_JOIN}[0-9]{{4}}(?![0-9])"
_OMB = re.compile(
    r"(?<![A-Za-z])(?:OMB|(?i:Office\s+of\s+Management\s+and\s+Budget))"
    r"(?P<label>(?:[\s.:,#()‘’“”\"']|(?i:approval|approved|assigned|clearance|collection|control"
    r"|current|for|information|is|nos?|numbers?|project|the|this|under|valid)\b"
    r"|OMB\b){1,24}+)"
    rf"(?P<number>{_CONTROL_NUMBER}){_END}"
)
# What proves the label: a word for `number`. Directly behind `OMB`, a half with a
# leading zero proves it, since no amount is printed so (`OMB 1500-2000`).
_NUMBER_LABEL = re.compile(r"(?i:\b(?:nos?|numbers?)\b)|#")
_LEADING_ZERO = re.compile(r"(?<![0-9])0[0-9]{3}")
_YEARS = re.compile(r"(?:19|20)[0-9]{2}\D+(?:19|20)[0-9]{2}")
_ACT_NUMBER = r"[0-9]{2,3}-[0-9]{1,4}(?![0-9])"
_PUBLIC_ACT = re.compile(
    r"(?<![\w-])(?:(?:Public|public|PUBLIC)\s+(?:[Aa]cts?|ACTS?)|P\.[ \t]?A\.)\s+"
    r"(?:(?:[Nn]os?\.?|NOS?\.?|[Nn]umbers?)\s+)?"
    rf"(?P<number>{_ACT_NUMBER}){_END}"
)
_PUBLIC_ACT_STATES = ("us-ct/", "us-il/")
# Every dash counts as a hyphen.
_AS_HYPHEN = str.maketrans(dict.fromkeys("‐‑‒–—―−﹘﹣－", "-"))
# A State's rule numbers: the word before a list, the number, what a later number needs
# if the word doesn't stand before it again (in Oklahoma the full form, since `100:1`
# can be a ratio), and the end behind the list. The ends are those that the State's own
# pages print, so that no unit, sign, colon or further digit can stand behind a number
# that goes.
_STATE_RULES = {
    "us-oh": (
        r"(?i:rules?|chapters?|divisions?)\s+",
        r"(?>[0-9]{4}:[0-9](?:-[0-9]{1,2}(?:-[0-9]{2}(?:\.[0-9]{1,2})?)?)?)",
        r"(?=[0-9]{4}:)",
        r"\s+of\s+the\s+(?i:Administrative\s+Code)\b",
    ),
    "us-ok": (
        r"(?:\(?OAC\)?|Oklahoma\s+Administrative\s+Code)\s+",
        r"(?>[0-9]{3}(?::[0-9]{1,3}(?:-[0-9]{1,2}(?:-[0-9]{1,3}(?:\.[0-9]{1,2})?)?)?"
        r"|-[0-9]{1,3}-[0-9]{1,2}-[0-9]{1,3}))",
        r"(?=[0-9]{3}[:-][0-9]{1,3}-[0-9]{1,2}-[0-9])",
        r"\s*(?:\.(?!\s*[0-9])|[;\])]|\Z)"
        r"|,?\s+(?:(?:and|or|to)\s+)?(?:applies|are|before|cannot|determine|during|has"
        r"|is|may|must|the|verify|when|who|whose|within|without)\b"
        r"|,?\s+(?:in\s+)?which\b"
        r"|,?\s+for\s+(?:(?:head\s+of\s+household|more|resource)\s+)?information\b"
        r"|,?\s+(?:for\s+non-)?categorically\b"
        r"|\s+and\s+\([0-9]{1,2}\)\s+of\s+this\s+subsection\b",
    ),
}
_PARAGRAPH = r"(?: ?\([A-Za-z]\))?+(?:\((?:[A-Za-z]|[ivxIVX]{2,5}|[0-9]{1,2})\))*+"
_LIST_GOES_ON = r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|through|to)\s+)"
_STATE_RULE = {
    state: (
        re.compile(
            rf"(?<![A-Za-z]){cue}{number}{_PARAGRAPH}"
            rf"(?:{_LIST_GOES_ON}(?:{cue}|{later}){number}{_PARAGRAPH})*+"
        ),
        re.compile(number),
        re.compile(end),
    )
    for state, (cue, number, later, end) in _STATE_RULES.items()
}
_CFR_TITLE = re.compile(
    r"(?<![A-Za-z])Title (?P<title>[1-9][0-9]?) of the Code of Federal Regulations "
    r"\((?P<number>(?P=title)) §{1,2} ?C\.F\.R\. [1-9][0-9]{0,3}\.[0-9]{1,4}"
    r"(?:\([A-Za-z0-9]{1,5}\))*+\)"
)
_MONTH = (
    r"(?i:jan(?:uary|\.)?|feb(?:ruary|\.)?|mar(?:ch|\.)?|apr(?:il|\.)?|may"
    r"|june?\.?|july?\.?|aug(?:ust|\.)?|sept?(?:ember|\.)?|oct(?:ober|\.)?"
    r"|nov(?:ember|\.)?|dec(?:ember|\.)?)"
)
_DATE_BEFORE_AMOUNT = re.compile(
    rf"(?<![\w-])(?:Effective|EFFECTIVE)(?:\s+(?i:date))?:?\s+{_MONTH}\s+(?:0?[1-9]|[12][0-9]|3[01])(?:st|nd|rd|th)?,\s*"
    r"(?P<number>(?:19|20)[0-9]{2})(?=\s*\$\s?[0-9])"
)
# Any date behind the label, and any full date before an amount.
_LABELLED_DATE = re.compile(
    r"(?<![\w-])(?i:(?:effective|eff\.)(?:\s+(?:date|on))?)\s*:?\s*"
    rf"(?:(?P<month>{_MONTH})\s+(?:(?P<day>[0-9]{{1,2}})(?:st|nd|rd|th)?,?\s+)?"
    r"(?P<year>(?:19|20)[0-9]{2})"
    r"|(?P<figures>[0-9]{1,2}/[0-9]{1,2}/(?:[0-9]{4}|[0-9]{2})))(?![0-9])"
    rf"|(?<![\w-])(?P<month_2>{_MONTH})\s+(?P<day_2>[0-9]{{1,2}})(?:st|nd|rd|th)?,\s*"
    r"(?P<year_2>(?:19|20)[0-9]{2})(?=\s*\$\s?[0-9])"
)
# A date that decides who gets the amount is a rule: `born before January 2, 1960`.
_DECIDING_WORD = re.compile(
    r"(?i:\b(?:claims?|filed|dates?\s+of\s+service|contracts?|coverage|balances?|born"
    r"|prior\s+to|before|after|through|until|since|as\s+of|between)\b)"
)
_DATE_GOES_ON = re.compile(r"\b(?:for|if|when|and|or|to)\b")
# The rest of the date's own line, and the lines that go on with a small letter.
_REST_OF_LINE = re.compile(r"[^\n]*(?:\n\s*(?=[a-z(])[^\n]*)*")
_FULL_STOP = re.compile(r"(?<=[a-z0-9)”\"’'][.?!])\s+(?=[A-Z0-9(“\"])")
_PROSE_GOES_ON = re.compile(r",?\s+[a-z]")
_AMOUNT_IN_SENTENCE = re.compile(
    r"[$%¢£€]|(?i:\b(?:percent|per\s+cent|dollars?|cents?)\b)"
)

# -- footnotes and list counts -------------------------------------------------

# The word before a mark is in small letters: `Table18` names a table.
_NOTE_MARK = re.compile(
    r"(?<![\w'’-])[a-z]{4,}[.,;)\"”]?(?P<mark>[1-9][0-9]?)(?=[\s.,;)])"
)
# A note that opens with an article, a pronoun, a preposition, a conjunction or `See`:
# after a number none of them can be what it counts. Another opening proves nothing.
_NOTE = re.compile(
    r"(?<![\w.,/$¢£€+=×÷*#&‐-―−-])(?P<number>[1-9][0-9]?)[ \t]+"
    r"(?:An?|The|This|These|That|Those|It|They|For|In|Under|By|To|As|If|When|Where"
    r"|While|Unless|Although|Because|See)\s+[A-Za-z(]"
)
_ROW_NUMBER = re.compile(r"(?P<number>[1-9][0-9]?)(?![0-9]|[.,][0-9])")
_COUNT_WORDS = {
    word: value
    for value, word in enumerate(
        ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 2
    )
}
# Only what a unit must meet is counted here. A count of visits or units is a limit.
_LIST_COUNT = re.compile(
    rf"(?<![\w-])(?P<number>(?P<word>(?i:{'|'.join(_COUNT_WORDS)}))\s+"
    r"\((?P<digits>[0-9]{1,2})\))\s+(?:[a-z]{3,}\s+)?"
    r"(?P<noun>requirements?|criteri(?:a|on)|conditions?|tests?)\b"
)
_SOME_OF_THEM = re.compile(
    r"(?i:\b(?:least|most|any|than|to|minimum|maximum|of|first|last|other|additional))"
    r"\s+\Z"
)
# Words of an allowance: with one of them in its sentences, a count is a limit.
_ALLOWANCE = re.compile(
    r"(?i:\b(?:visits?|services?|treatments?|items?|units?|days?|weeks?|months?|quarters?"
    r"|years?|periods?|pregnanc(?:y|ies)|admissions?|persons?|amounts?|daily|weekly"
    r"|monthly|quarterly|annual(?:ly)?|yearly)\b)"
)
# North Carolina's name for the SNAP household.
_HOUSEHOLD_NAME = re.compile(r"\bFNS units?\b")
_ITEM_LABELS = (
    re.compile(r"(?<![\w.,$/#&‐-―−(-])(?P<n>[1-9][0-9]?)\.(?=\s+[A-Z(“\"])"),
    re.compile(r"(?<![\w.,$/#&‐-―−(-])(?P<n>[1-9][0-9]?)\)(?=\s+\S)"),
    re.compile(r"(?<![\w)])\((?P<n>[1-9][0-9]?)\)(?=\s+\S)"),
)
_LEAD_IN_WINDOW = 400
_ITEM_WINDOW = 1500

# A sentence also ends where a line opens with a number: that's the next row.
_SENTENCE_END = re.compile(r"(?<=[.?!])\s|\n\s*\n|\n(?=\s*[0-9])")
_WORD = re.compile(r"[A-Za-z][\w'’-]*")
_PROSE_WORDS = 8

# The clock time and the offset that a digital signature prints: `10:39:52 -04'00'`.
_SIGNATURE_TIME = re.compile(
    r"(?<![\w:.])(?:[01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9][ \t]*[+−–-]"
    r"(?P<number>(?:0[0-9]|1[0-4])['’](?:00|30|45))['’](?!\w)"
)
_SIGNATURE = re.compile(
    r"(?i:signed\s+by)\b.{0,200}Date:?\s*(?:19|20)[0-9]{2}[. ]\s?[0-9]{2}[. ]\s?[0-9]{2}"
    r"\b[^0-9]{0,60}\Z",
    re.DOTALL,
)
_SIGNATURE_WINDOW = 320

# -- section headings ----------------------------------------------------------

# A segment of the path that opens with a section number: `fns-360-determining`,
# `600-standards--edition-2026-10`, `section-800`, and `364` of `106-cmr/364/400`.
_PATH_SECTION = re.compile(
    r"(?:(?:section|chapter|fns)-)?(?P<section>[1-9][0-9]{2,4})"
    r"(?P<title>-(?![0-9])[a-z0-9-]+)?"
)
# `na-200-percent-fpl-standard`: the number of the title is an amount.
_PATH_QUANTITY = re.compile(
    r"-(?:percent|dollars?|days?|weeks?|months?|years?|hours?|persons?)(?:-|\Z)"
)
_PATH_PAGE = re.compile(r"/page-(?P<page>[1-9][0-9]{0,3})\Z")
_DOTTED = re.compile(
    r"(?<![\w.,/$¢£€+=×÷*#&‐-―−-])(?P<whole>[1-9][0-9]{0,4})\.(?P<part>[0-9]{1,3})"
    r"(?![\w%]|[.,/‐-―−-][0-9])"
    r"(?=(?P<title>\s+(?:[A-Z]{3}|[A-Z][a-zﬀ-ﬆ]{2}|[A-Z][a-z]\s)[^\n]{0,80}))"
)
_CHANGE_NOTICE = re.compile(
    rf"(?i:change)[ \t]*#[ \t]*[0-9]{{1,2}}[ \t]*-[ \t]*(?:19|20)[0-9]{{2}}[ \t]+{_MONTH}"
    r"[ \t]+[0-9]{1,2},[ \t]+(?:19|20)[0-9]{2}\s+\Z"
)
_SENTENCE_BETWEEN = re.compile(r"[a-z]{2}[)\"”’]?[.?!](?:\s|\Z)")
# A title that names a factor or a row of a table, wherever the heading stands:
# `1.3 Conversion Factor`, `360.01 Household Size 1`.
_ROW_TITLE = re.compile(
    r"(?i:\b(?:factors?|multipliers?|ratios?|rates?|times|points?|x)\b)"
    r"|\A\s*(?:\S+\s+){0,3}[$0-9]|\A\s*(?:\S+\s+){0,2}(?i:sizes?)\b"
)
_AMOUNT_BEFORE = re.compile(r"\$[ \t]?[0-9][0-9,]*(?:\.[0-9]{2})?\*?\s+\Z")
# Words that point to a section. `in` alone proves nothing (`results in 220.04`), and
# an amount can stand behind `provided at`, `found at` or `set forth under`.
_SECTION_WORD = r"\s+(?:(?:FNS|FSM|FAM|MAM|AAM)\s+)?\Z"
_REFERENCE_CUE = re.compile(
    r"(?<![A-Za-z])(?i:see|refer(?:red)?\s+to|in\s+accordance\s+with|according\s+to"
    r"|(?:referenced|described|listed|outlined|found|defined|specified|explained"
    rf"|set\s+forth)\s+in){_SECTION_WORD}"
)
_WEAK_CUE = re.compile(
    r"(?<![A-Za-z])(?i:(?:referenced|described|listed|outlined|found|defined|specified"
    rf"|explained|provided|set\s+forth)\s+(?:in|at|under)){_SECTION_WORD}"
)
# What proves a reference behind its number: a subdivision, a word with a capital, a
# word that goes on with the reference, or the end of the sentence.
_SUBDIVISION = re.compile(r"\s?\([A-Z]\)")
_REFERENCE_END = re.compile(
    r"\((?:[A-Za-z]|[0-9]{1,2})\)|,?\s+[A-Z](?:[a-z]{2,}|(?=[\s.,;)]|\Z))"
    r"|\s+(?:for|below|above|when)\b|\s*[.;)](?!\s*[$0-9])(?=[\s.,;)]|\Z)|\s*\Z"
)
# One digit behind the point proves nothing: `see 130.5` can be a decimal.
_REFERRED = re.compile(
    r"(?<![\w.,/$¢£€+=×÷*#&‐-―−-])(?P<whole>[1-9][0-9]{2,4})\.(?P<part>[0-9]{2,3})"
    r"(?:[A-Z](?![A-Za-z]))?(?![\w%]|[.,/‐-―−-][0-9])"
)


def _value_follows(text: str, end: int) -> bool:
    """Whether a unit, a sign or a counted noun stands behind `end`."""

    from axiom_encode.harness.source_completeness import (
        _MORE_VALUE_AFTER,
        _US_LOCATOR_WINDOW,
        _us_locator_is_bound,
    )

    window = " x" + text[end : end + 2 * _US_LOCATOR_WINDOW]
    return (
        _us_locator_is_bound(window, 1, 2)
        or _MORE_VALUE_AFTER.match(text, end) is not None
    )


def _date_values(text: str) -> Iterator[tuple[int, int, int]]:
    """Each date that stands behind the label or before an amount: year, month, day.

    A date that running text goes on from, in a sentence without an amount, belongs to
    no row or column (``Effective October 1, 2008, a four-tiered ... was implemented``).
    """

    for match in _LABELLED_DATE.finditer(text):
        if _PROSE_GOES_ON.match(text, match.end()):
            stop = _FULL_STOP.search(text, match.end())
            sentence = text[match.end() : stop.start() if stop else len(text)]
            if _AMOUNT_IN_SENTENCE.search(sentence) is None:
                continue
        if match["figures"]:
            month, day, year = (int(part) for part in match["figures"].split("/"))
            yield year if year > 99 else 2000 + year, month, day
            continue
        name = (match["month"] or match["month_2"])[:3].lower()
        yield (
            int(match["year"] or match["year_2"]),
            "janfebmaraprmayjunjulaugsepoctnovdec".index(name) // 3 + 1,
            int(match["day"] or match["day_2"] or 0),
        )


def _date_decides(text: str, date: re.Match[str]) -> bool:
    """Whether the date's sentence or the heading above it says who gets the amount.

    A word of a claim or a comparison does, and so do words behind the amount that go on
    from the date (``for each new member``).
    """

    start = date.start()
    line = text.rfind("\n", 0, start) + 1
    heading = text.rfind("\n", 0, len(text[:line].rstrip())) + 1
    window = max(0, start - _LEAD_IN_WINDOW)
    # Where the date opens its sentence, the sentence before it counts too.
    opening = max(
        (stop.end() for stop in _FULL_STOP.finditer(text, window, start)),
        default=window,
    )
    before = text[min(opening, heading if line else opening) : start]
    rest = _REST_OF_LINE.match(text, date.end())[0]
    stop = _FULL_STOP.search(rest)
    rest = rest[: stop.start()] if stop else rest
    return (
        _DECIDING_WORD.search(before) is not None
        or _DECIDING_WORD.search(rest) is not None
        or _DATE_GOES_ON.search(rest) is not None
    )


def _first_sentence_is_prose(text: str, start: int) -> bool:
    sentence = _SENTENCE_END.split(text[start : start + 400].lstrip(), maxsplit=1)[0]
    return len(_WORD.findall(sentence)) >= _PROSE_WORDS


def _numbered_rows(text: str) -> list[tuple[int, int | None]]:
    """Where each line starts, with the number it starts with.

    A text without line breaks is read by sentences: a full stop, a space, and a capital
    letter or a digit.
    """

    if "\n" in text.strip():
        starts = [
            match.start("row") for match in re.finditer(r"(?m)^\s*(?P<row>\S)", text)
        ]
    else:
        starts = [0, *(match.end() for match in re.finditer(r"\. +(?=[A-Z0-9])", text))]
    rows = []
    for start in starts:
        number = _ROW_NUMBER.match(text, start)
        rows.append((start, int(number["number"]) if number else None))
    return rows


def _note_spans(text: str) -> Iterator[tuple[str, _Span, _Span]]:
    notes = list(_NOTE.finditer(text))
    marks: dict[int, int] = {}
    for mark in _NOTE_MARK.finditer(text) if notes else ():
        marks.setdefault(int(mark["mark"]), mark.start())
    if not marks:
        return
    rows = _numbered_rows(text)
    places = {start: index for index, (start, _number) in enumerate(rows)}
    # A number without its mark opens a row of a table, and so can its neighbours.
    if not {int(note["number"]) for note in notes if note.start() in places} <= set(
        marks
    ):
        return
    for note in notes:
        index, number = places.get(note.start()), int(note["number"])
        if (
            index is not None
            and all(
                marks.get(other, len(text)) < note.start()
                for other in range(1, number + 1)
            )
            # Two rows with the number, or the next number beside it: a table.
            and [
                start for start, row in rows if row == number and start > marks[number]
            ]
            == [note.start()]
            and all(
                row != number + 1 for _start, row in rows[max(0, index - 1) : index + 2]
            )
            # The next row can stand behind a wrapped line.
            and (
                number + 1 in marks
                or next((row for _, row in rows[index + 1 :] if row), 0) != number + 1
            )
            # `1 For each child` counts.
            and not _value_follows(text, note.end("number"))
            and _first_sentence_is_prose(text, note.end("number"))
        ):
            yield RULE_MARKED_NOTE, note.span("number"), note.span("number")


def _list_follows(text: str, count: re.Match[str]) -> bool:
    """Whether ``all of the following <noun>:`` opens a list of exactly that length.

    The noun is the counted one, and no word of an allowance stands from the sentence
    of the count to the colon (``four (4) criteria per month``).
    """

    start, end = count.start(), count.end("noun")
    lead_in = re.compile(
        rf".*\b(?i:all)\s+of\s+the\s+following\s+{re.escape(count['noun'])}\s*:\s*",
        re.DOTALL,
    )
    opening = max(0, start - _LEAD_IN_WINDOW)
    for sentence_end in _SENTENCE_END.finditer(text, opening, start):
        opening = sentence_end.end()
    for form in _ITEM_LABELS:
        labels = list(form.finditer(text, end, end + _LEAD_IN_WINDOW))
        if not labels:
            continue
        first = labels[0]
        if (
            first["n"] != "1"
            or not lead_in.fullmatch(text, end, first.start())
            or _ALLOWANCE.search(_HOUSEHOLD_NAME.sub("", text[opening : first.start()]))
        ):
            continue
        values, last = [1], first.end()
        for label in form.finditer(text, first.end()):
            if label.start() - last > _ITEM_WINDOW or int(label["n"]) == 1:
                break
            values.append(int(label["n"]))
            last = label.end()
        length = int(count["digits"])
        return values[: length + 1] == list(range(1, length + 1))
    return False


def _list_count_spans(text: str) -> Iterator[tuple[str, _Span, _Span]]:
    for match in _LIST_COUNT.finditer(text):
        if (
            _COUNT_WORDS[match["word"].lower()] == int(match["digits"])
            and not _SOME_OF_THEM.search(
                text, max(0, match.start() - 24), match.start()
            )
            and not _value_follows(text, match.end("number"))
            and _list_follows(text, match)
        ):
            yield RULE_LIST_COUNT, match.span("number"), match.span()


def _own_sections(corpus_citation_path: str) -> frozenset[str]:
    """The section numbers in the path, without those that are an amount."""

    return frozenset(
        match["section"]
        for segment in corpus_citation_path.split("/")[3:]
        if (match := _PATH_SECTION.fullmatch(segment))
        and not _PATH_QUANTITY.match(match["title"] or "")
    )


def _behind_own_header(text: str, start: int, corpus_citation_path: str) -> bool:
    """Whether the page's own running header ends directly before `start`."""

    page = _PATH_PAGE.search(corpus_citation_path)
    if page is None:
        return False
    before = text[max(0, start - 80) : start]
    if _CHANGE_NOTICE.search(before):
        return True
    header = re.search(
        r"(?<![\w.])(?P<section>[1-9][0-9]{2,3})\s+Page\s+(?P<page>[0-9]{1,4})\s+\Z",
        before,
    )
    return (
        header is not None
        and header["page"] == page["page"]
        and header["section"] in _own_sections(corpus_citation_path)
    )


def _reference_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    sections = _own_sections(corpus_citation_path)
    for match in _REFERRED.finditer(text) if sections else ():
        before = (text, max(0, match.start() - 48), match.start())
        cue = _REFERENCE_CUE.search(*before)
        if cue is None or not _REFERENCE_END.match(text, match.end()):
            cue = _WEAK_CUE.search(*before)
            if cue is None or not _SUBDIVISION.match(text, match.end()):
                continue
        if (
            match["whole"] in sections
            and int(match["part"]) > 0
            and not _value_follows(text, match.end())
        ):
            yield (
                RULE_OWN_SECTION_REFERENCE,
                (match.start(), match.end("part")),
                (cue.start(), match.end()),
            )


def _heading_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    from axiom_encode.harness.source_completeness import (
        _us_locator_is_bound,
        _us_locator_opens_line_or_sentence,
        _us_manual_title_follows,
    )

    titled = list(_DOTTED.finditer(text))
    tokens = [
        match
        for match in titled
        if not _us_locator_is_bound(text, match.start(), match.end("part"))
        and not _value_follows(text, match.end("part"))
    ]
    sections = _own_sections(corpus_citation_path)
    runs: dict[str, list[re.Match[str]]] = {}
    for match in tokens:
        runs.setdefault(match["whole"], []).append(match)
        number = (match.start(), match.end("part"))
        if (
            match["whole"] in sections
            and int(match["part"]) > 0
            and _CHANGE_NOTICE.search(text, max(0, match.start() - 80), match.start())
            and _us_manual_title_follows(text, match.end("part"))
            and _ROW_TITLE.search(" ".join(match["title"].split()[:8])) is None
            # `360.01 BASIC GRANT` and `420.01 SECOND GRANT` are rows.
            and all(other["whole"] == match["whole"] for other in titled)
        ):
            yield RULE_OWN_SECTION_HEADING, number, number
    for major, run in runs.items():
        printed = re.findall(rf"(?<![\w.,]){major}\.[0-9]+(?![\w])", text)
        words = [match["title"].split()[0].lower() for match in run]
        if (
            len(run) >= 2
            and _behind_own_header(text, run[0].start(), corpus_citation_path)
            and [match["part"] for match in run]
            == [str(number) for number in range(1, len(run) + 1)]
            and len(printed) == len(run)
            and len(set(words)) == len(words)
            and not any(
                _ROW_TITLE.search(" ".join(match["title"].split()[:8])) for match in run
            )
            and all(
                _SENTENCE_BETWEEN.search(text, before.end("part"), match.start())
                and len(_WORD.findall(text, before.end("part"), match.start()))
                >= _PROSE_WORDS
                and (
                    _us_locator_opens_line_or_sentence(text, match.start())
                    or _AMOUNT_BEFORE.search(
                        text, max(0, match.start() - 24), match.start()
                    )
                )
                for before, match in zip(run, run[1:])
            )
        ):
            for match in run:
                number = (match.start(), match.end("part"))
                yield RULE_SECTION_RUN, number, number


def _state_rule_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule numbers of each closed list in a unit of Ohio or Oklahoma. Each one is
    its own evidence, so a long list stays short in the records."""

    state = corpus_citation_path.partition("/")[0]
    if state not in _STATE_RULE:
        return
    text = text.translate(_AS_HYPHEN)
    numbers, number, end = _STATE_RULE[state]
    # The search goes on behind a list, never inside it: each part is read once.
    position = 0
    while (found := numbers.search(text, position)) is not None:
        position = found.end()
        if end.match(text, position) is None:
            continue
        start = found.start()
        for match in number.finditer(text, start, position):
            yield RULE_STATE_RULE, match.span(), (start, match.end())
            start = match.end()
    if state == "us-ok":
        for match in _CFR_TITLE.finditer(text):
            yield RULE_CFR_TITLE, match.span("number"), match.span()


def identifier_form_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule, the discharged span and the whole match of each form."""

    for match in _OMB.finditer(text):
        if (
            not _value_follows(text, match.end())
            and _YEARS.fullmatch(match["number"]) is None
            and (
                _NUMBER_LABEL.search(match["label"])
                or (
                    not match["label"].strip(" \t\r\n:")
                    and _LEADING_ZERO.search(match["number"])
                )
            )
        ):
            yield RULE_OMB_NUMBER, match.span("number"), match.span()
    if corpus_citation_path.startswith(_PUBLIC_ACT_STATES):
        for match in _PUBLIC_ACT.finditer(text):
            if not _value_follows(text, match.end()):
                yield RULE_PUBLIC_ACT, match.span("number"), match.span()
    yield from _state_rule_spans(text, corpus_citation_path=corpus_citation_path)
    dates = list(_DATE_BEFORE_AMOUNT.finditer(text))
    # Another date of the text can decide who gets the amount.
    if dates and len(set(_date_values(text))) > 1:
        dates = []
    for match in dates:
        if not _date_decides(text, match):
            yield RULE_DATE_YEAR, match.span("number"), match.span()
    for match in _SIGNATURE_TIME.finditer(text):
        window = (text, max(0, match.start() - _SIGNATURE_WINDOW), match.start())
        if _SIGNATURE.search(*window):
            yield RULE_SIGNATURE_ZONE, match.span("number"), match.span()
    yield from _note_spans(text)
    yield from _list_count_spans(text)
    kind = corpus_citation_path.split("/")[1:2]
    if kind in (["manual"], ["regulation"]):
        yield from _reference_spans(text, corpus_citation_path=corpus_citation_path)
    if kind == ["manual"]:
        yield from _heading_spans(text, corpus_citation_path=corpus_citation_path)
