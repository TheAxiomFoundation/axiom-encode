"""Numbers that only name something, which numeric recall discharges in US units.

A section number, the number of an act or of a form, and the year of a date are no
rule. No module can state one, so a right module was refused for it. Each form
here is one whole printed form, and the form proves what the number is. The number
is released only there: the same value elsewhere in the unit keeps its demand, and
so does a number with an amount, an operator, a percent sign or a unit directly
beside it. ``numeric_recall_closed_forms`` registers and applies these rules.

``form-code/omb-control-number``
    ``<4 digits>-<4 digits>`` behind ``OMB`` or ``Office of Management and
    Budget``, with only the words of the label between them (``OMB Control
    Number: 0938-1148``, ``under control numbers 0584-0064 and 0584-0083``). The
    label says ``number``, or the number stands directly behind ``OMB`` and one
    half has a leading zero (``OMB 0938-1188``, not ``OMB 1500-2000``). Two halves
    that both read as years (``OMB 2025-2026``) are no control number.
``citation/public-act-number``
    ``Public Act <year or General Assembly>-<n>`` (also ``P.A.``, ``Public Acts``,
    ``No.``, a list) in a unit of Connecticut or Illinois, whose acts are numbered so.
``date/year-before-amount``
    ``<Month> <day>, <year>`` directly before a currency sign and its digits
    (``Effective October 1, 2026 $616``): the year. The number reader takes the
    sign for the end of an amount (``2026 $``). The comma is needed: ``October 1
    2026 $616`` can be a row of a table.
``heading/own-section-number``
    A section number that the citation path of a manual unit proves, before the
    section's title. Either the path gives the whole number (``.../707-05-
    penalties-...`` prints ``707.05 Penalties``), or the path gives the part before
    the point and the number stands behind the page's own header (``Section 106
    Page 1 106.1 Purpose``, ``CHANGE #04-2026 OCTOBER 01, 2026 360.01
    DEDUCTIONS``), or it opens a line or a sentence and no word of its title names
    an amount.
``reference/own-section-number``
    The same section number behind words that point to it: ``see 106.4``,
    ``referenced in 220.04 Loss of ...``. ``in`` alone proves nothing (``results in
    220.04``).
``heading/section-run``
    The headings ``<a>.1 <Title>``, ``<a>.2 <Title>``, ``<a>.3 <Title>`` ... of one
    manual page, with no gap: three or more when the first opens a line, two or more
    when it stands behind the page's own header. Each later one opens a line or a
    sentence or stands behind a dollar amount, a finished sentence stands between
    two of them, no two titles open with the same word, and the page prints no other
    number ``<a>.<n>``. A page of factors does not have this form.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

RULE_OMB_NUMBER = "form-code/omb-control-number"
RULE_PUBLIC_ACT = "citation/public-act-number"
RULE_DATE_YEAR = "date/year-before-amount"
RULE_OWN_SECTION_HEADING = "heading/own-section-number"
RULE_OWN_SECTION_REFERENCE = "reference/own-section-number"
RULE_SECTION_RUN = "heading/section-run"

#: The registered rules and what each proves.
IDENTIFIER_FORM_RULES = {
    RULE_OMB_NUMBER: "an OMB control number behind its label",
    RULE_PUBLIC_ACT: "the number of a Public Act of Connecticut or Illinois",
    RULE_DATE_YEAR: "the year of a full date that stands before a dollar amount",
    RULE_OWN_SECTION_HEADING: "a section number that the unit's own path proves",
    RULE_OWN_SECTION_REFERENCE: "a section of the unit's own document in a reference",
    RULE_SECTION_RUN: "a member of a run of numbered section headings",
}

_Span = tuple[int, int]

# -- identifiers ---------------------------------------------------------------

_JOIN = r"[ \t]?[-‐‑–][ \t]?"
_NEXT = r"(?:,\s*(?:and\s+)?|;\s*|\s+and\s+)"
_END = r"(?![\w%]|[.,/‐-―−-][0-9])"
_CONTROL_NUMBER = rf"[0-9]{{4}}{_JOIN}[0-9]{{4}}(?![0-9])"
_OMB = re.compile(
    r"(?<![A-Za-z])(?:OMB|(?i:Office\s+of\s+Management\s+and\s+Budget))"
    r"(?P<label>(?:[\s.:,#()‘’“”\"']|(?i:approval|approved|assigned|clearance|collection|control"
    r"|current|for|information|is|nos?|numbers?|project|the|this|under|valid)\b"
    r"|OMB\b){1,24}+)"
    rf"(?P<number>{_CONTROL_NUMBER})(?P<more>(?:{_NEXT}{_CONTROL_NUMBER})*){_END}"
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
    rf"(?P<number>{_ACT_NUMBER})(?P<more>(?:{_NEXT}{_ACT_NUMBER})*){_END}"
)
# Only a label in the plural (`control numbers`, `Public Acts`) owns a list: behind
# one number, `and 18-64` can be a range of ages.
_PLURAL_LABEL = re.compile(r"(?i:\b(?:numbers|nos|acts)\b)[.:\s]*\Z")
_PUBLIC_ACT_STATES = ("us-ct/", "us-il/")
_MONTH = (
    r"(?i:jan(?:uary|\.)?|feb(?:ruary|\.)?|mar(?:ch|\.)?|apr(?:il|\.)?|may"
    r"|june?\.?|july?\.?|aug(?:ust|\.)?|sept?(?:ember|\.)?|oct(?:ober|\.)?"
    r"|nov(?:ember|\.)?|dec(?:ember|\.)?)"
)
_DATE_BEFORE_AMOUNT = re.compile(
    rf"(?<![\w-]){_MONTH}\s+(?:0?[1-9]|[12][0-9]|3[01])(?:st|nd|rd|th)?,\s*"
    r"(?P<number>(?:19|20)[0-9]{2})(?=\s*\$\s?[0-9])"
)

# -- section headings ----------------------------------------------------------

# A segment of the path that opens with a section number: `fns-360-determining`,
# `106-abawds--edition-2026-08`, `707-05-penalties`, `3099-04`, `section-800`.
_PATH_SECTION = re.compile(
    r"(?:(?:section|chapter|fns)-)?(?P<section>[1-9][0-9]{2,4})"
    r"(?:-(?P<part>[0-9]{1,3}))?(?P<title>-(?![0-9])[a-z0-9-]+)?"
)
# `na-200-percent-fpl-standard`: the number of the title is an amount.
_PATH_QUANTITY = re.compile(
    r"-(?:percent|dollars?|days?|weeks?|months?|years?|hours?|persons?)(?:-|\Z)"
)
_PATH_PAGE = re.compile(r"/page-(?P<page>[1-9][0-9]{0,3})\Z")
_DOTTED = re.compile(
    r"(?<![\w.,/$¢£€+=×÷*#&‐-―−-])(?P<whole>[1-9][0-9]{0,4})\.(?P<part>[0-9]{1,3})"
    r"(?![\w%]|[.,/‐-―−-][0-9])"
    r"(?=(?P<title>\s+(?:[A-Z]{3}|[A-Z][a-z]{2}|[A-Z][a-z]\s)[^\n]{0,80}))"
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
_NUMBER_OR_SIGN = re.compile(r"\s*(?:[$0-9]|(?i:x)\b)")
_AMOUNT_BEFORE = re.compile(r"\$[ \t]?[0-9][0-9,]*(?:\.[0-9]{2})?\*?\s+\Z")
# Words that point to a section. `in` alone proves nothing (`results in 220.04`).
_REFERENCE_CUE = re.compile(
    r"(?<![A-Za-z])(?i:see|refer(?:red)?\s+to|in\s+accordance\s+with|according\s+to"
    r"|(?:referenced|described|listed|outlined|found|defined|specified|explained"
    r"|provided|set\s+forth)\s+(?:in|at|under))\s+(?:(?:FNS|FSM|FAM|MAM|AAM)\s+)?\Z"
)
_REFERRED = re.compile(
    r"(?<![\w.,/$¢£€+=×÷*#&‐-―−-])(?P<whole>[1-9][0-9]{2,4})\.(?P<part>[0-9]{1,3})"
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


def _labelled_number(text: str, match: re.Match[str]) -> _Span | None:
    """The number behind the label, or the list of a plural label.

    None when a value follows, so that the whole form keeps its demand.
    """

    start, end = match.span("number")
    if match["more"] and _PLURAL_LABEL.search(text, match.start(), start):
        end = match.end("more")
    return None if _value_follows(text, end) else (start, end)


def _own_sections(corpus_citation_path: str) -> tuple[frozenset[str], frozenset[str]]:
    """The section numbers in the path: parts before the point, whole numbers."""

    parents, whole = set(), set()
    for segment in corpus_citation_path.split("/")[3:]:
        match = _PATH_SECTION.fullmatch(segment)
        if match is None or _PATH_QUANTITY.match(match["title"] or ""):
            continue
        if match["part"] is None:
            parents.add(match["section"])
        else:
            whole.add(f"{match['section']}.{match['part']}")
    return frozenset(parents), frozenset(whole)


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
        and header["section"] in _own_sections(corpus_citation_path)[0]
    )


def _heading_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    from axiom_encode.harness.source_completeness import (
        _STRUCTURAL_POLICY_TITLE_WORD,
        _US_LOCATOR_QUANTITY_WORD,
        _us_locator_is_bound,
        _us_locator_opens_line,
        _us_locator_opens_line_or_sentence,
    )

    tokens = [
        match
        for match in _DOTTED.finditer(text)
        if not _us_locator_is_bound(text, match.start(), match.end("part"))
        and not _value_follows(text, match.end("part"))
    ]
    parents, whole = _own_sections(corpus_citation_path)
    for match in _REFERRED.finditer(text) if parents else ():
        cue = _REFERENCE_CUE.search(text, max(0, match.start() - 48), match.start())
        if (
            cue is not None
            and match["whole"] in parents
            and int(match["part"]) > 0
            and not _value_follows(text, match.end())
            and _NUMBER_OR_SIGN.match(text, match.end()) is None
        ):
            yield (
                RULE_OWN_SECTION_REFERENCE,
                (match.start(), match.end("part")),
                (cue.start(), match.end()),
            )
    runs: dict[str, list[re.Match[str]]] = {}
    for match in tokens:
        number = (match.start(), match.end("part"))
        title = match["title"]
        printed = f"{match['whole']}.{match['part']}"
        runs.setdefault(match["whole"], []).append(match)
        opens = _us_locator_opens_line_or_sentence(text, match.start())
        named = " ".join(title.split()[:8])
        if (printed in whole and opens) or (
            match["whole"] in parents
            and int(match["part"]) > 0
            and _ROW_TITLE.search(named) is None
            and (
                _behind_own_header(text, match.start(), corpus_citation_path)
                or (
                    opens
                    and _US_LOCATOR_QUANTITY_WORD.search(named) is None
                    and _STRUCTURAL_POLICY_TITLE_WORD.search(named) is None
                )
            )
        ):
            yield RULE_OWN_SECTION_HEADING, number, number
    for major, run in runs.items():
        printed = re.findall(rf"(?<![\w.,]){major}\.[0-9]+(?![\w])", text)
        headed = _behind_own_header(text, run[0].start(), corpus_citation_path)
        words = [match["title"].split()[0].lower() for match in run]
        if (
            len(run) >= (2 if headed else 3)
            and [match["part"] for match in run]
            == [str(number) for number in range(1, len(run) + 1)]
            and len(printed) == len(run)
            and len(set(words)) == len(words)
            and not any(
                _ROW_TITLE.search(" ".join(match["title"].split()[:8])) for match in run
            )
            and (headed or _us_locator_opens_line(text, run[0].start()))
            and all(
                _SENTENCE_BETWEEN.search(text, before.end("part"), match.start())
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


def identifier_form_spans(
    text: str, *, corpus_citation_path: str
) -> Iterator[tuple[str, _Span, _Span]]:
    """The rule, the discharged span and the whole match of each form."""

    for match in _OMB.finditer(text):
        span = _labelled_number(text, match)
        if (
            span is not None
            and _YEARS.fullmatch(match["number"]) is None
            and (
                _NUMBER_LABEL.search(match["label"])
                or (
                    not match["label"].strip(" \t\r\n:")
                    and _LEADING_ZERO.search(match["number"])
                )
            )
        ):
            yield RULE_OMB_NUMBER, span, (match.start(), span[1])
    if corpus_citation_path.startswith(_PUBLIC_ACT_STATES):
        for match in _PUBLIC_ACT.finditer(text):
            span = _labelled_number(text, match)
            if span is not None:
                yield RULE_PUBLIC_ACT, span, (match.start(), span[1])
    for match in _DATE_BEFORE_AMOUNT.finditer(text):
        yield RULE_DATE_YEAR, match.span("number"), match.span()
    if corpus_citation_path.split("/")[1:2] == ["manual"]:
        yield from _heading_spans(text, corpus_citation_path=corpus_citation_path)
