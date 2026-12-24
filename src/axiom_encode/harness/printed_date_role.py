"""Whether the words around a printed date make it the start of a rule.

A statute prints many dates that start nothing: "lawfully residing in the
United States on August 22, 1996" names a group of people, "until January 1,
2005" ends a rule. In a statute or regulation a printed date is a start basis
only in one of the closed forms below. Every other date gives no basis.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

START_WORDS_TEXT = (
    'only behind words that start a rule, such as "effective", "beginning", '
    '"for months on or after" or "to $50 on", or as the first date of a period; '
    '"residing on", "until" and "before" start nothing'
)

_SPACE = re.compile(r"\s+")

_TIME = (
    r"(?:(?:fiscal|calendar|taxable|tax|benefit|plan|program|school|award)\s+)?"
    r"(?:years?|months?|quarters?|periods?|weeks?|days?)"
)
_JOIN = r"(?:\s+(?:on|as\s+of|from|with|in|the|and\s+after|or\s+after))*"
# Directly before the date. "In effect on", "after", "since" and "as of" alone
# are not here: they date a plan, an event or a group.
_START_LEAD = re.compile(
    r"(?:"
    rf"\beffective(?:\s+date)?(?:\s+(?:is|for|{_TIME}))*{_JOIN}\s*[:,]?"
    r"|\beff(?:\.|\b)(?:\s+date)?\s*[:,]?"
    rf"|\boperative(?:\s+date)?{_JOIN}\s*[:,]?"
    rf"|\b(?:beginning|commencing|starting|begins?|commences?|starts?){_JOIN}"
    rf"|\b(?:takes?|taking|took)\s+effect{_JOIN}"
    rf"|\b(?:comes?|coming|came|enters?|entering|entered)\s+into\s+force{_JOIN}"
    rf"|\b{_TIME}\s+on\s+(?:or|and)\s+after"
    # At the start of a sentence or paragraph, also behind an exception:
    # "(1) Except as provided in subsection (3), on and after".
    r"|(?:^|[.;:\u2014]\)?)\s*(?:\([0-9A-Za-z]{1,5}\)\s*)*"
    r"(?:(?:except|notwithstanding|subject\s+to)\b(?:[^.;:\u2014]|\.(?=\d))*,\s*)?"
    r"(?:on\s+(?:or|and)\s+after|as\s+of)"
    r")\s*$",
    re.IGNORECASE,
)
# "For tax years that begin after December 31, 2011" starts on 1 January 2012.
_DAY_BEFORE_LEAD = re.compile(
    r"\b(?:effective|beginning|commencing|starting|begins?|commences?|starts?)"
    r"\s+after\s*$",
    re.IGNORECASE,
)
# "increased to $1,600 on January 1, 1985"
_AMOUNT_LEAD = re.compile(
    r"\b(?:to|by)\s+(?:\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:percent\b|%))"
    r"\s*,?\s+on\s*$",
    re.IGNORECASE,
)
_ANY_DATE = (
    r"(?:(?:jan|feb|mar|apr|may|june?|july?|aug|sept?|oct|nov|dec)[a-z]*\.?\s+"
    r"(?:\d{1,2}(?:st|nd|rd|th)?,?\s+)?(?:19|20)\d\d"
    r"|\d{1,2}[/-]\d{1,2}[/-](?:(?:19|20)\d\d|\d\d)|(?:19|20)\d\d-\d\d-\d\d)"
)
# The first date of a period: "July 1, 2023, through June 30, 2024".
_RANGE_TAIL = re.compile(
    rf"\s*,?\s*(?:to|through|thru|until|[-\u2010-\u2015])\s*{_ANY_DATE}",
    re.IGNORECASE,
)
# These make the date an end or a limit. They only take the basis away. A
# repeal counts in the whole clause ("is repealed, effective June 30, 2026"),
# the other words after the last comma ("but before January 1, 2006, and on").
_REPEAL = re.compile(
    r"\b(?:repeal|rescind|rescission|expir|terminat|sunset|ceas)\w*", re.IGNORECASE
)
_LIMIT = re.compile(
    r"\b(?:end(?:s|ed|ing)?|before|prior\s+to|until|not|no|unless)\b", re.IGNORECASE
)
_CLAUSE_END = re.compile(r"[;:\u2014\[]|[.)]\s+(?=[A-Z(])")
_COMMA = re.compile(r"\s?,\s")
_READ = 400


def needs_start_words(citation_paths: Iterable[str]) -> bool:
    """Whether a printed date of the unit needs start words to be a start.

    Statutes and regulations; the tariff schedule has forms of its own and
    stays out.
    """

    return any(
        path.split("/")[1:2] in (["statute"], ["regulation"])
        and path.split("/")[1:3] != ["statute", "hts"]
        for path in citation_paths
    )


def starts_a_rule(
    text: str,
    spans: Sequence[tuple[int, int]],
    day_before: Sequence[tuple[int, int]] = (),
) -> bool:
    """Whether one of the printed dates at ``spans`` stands in a start form.

    ``day_before`` are the places of the day before the date: "beginning after
    December 31, 2011" starts the period on a printed 1 January 2012.
    """

    return any(_is_start(text, *span) for span in spans) or (
        bool(spans)
        and any(
            _DAY_BEFORE_LEAD.search(before) and not _ends(before)
            for before in (_text_before(text, start) for start, _end in day_before)
        )
    )


def _text_before(text: str, start: int) -> str:
    # The mark keeps a cut text from looking like the start of a paragraph.
    cut = "\u2026" if start > _READ else ""
    return cut + _SPACE.sub(" ", text[max(0, start - _READ) : start])


def _is_start(text: str, start: int, end: int) -> bool:
    before = _text_before(text, start)
    if not (
        _START_LEAD.search(before)
        or _AMOUNT_LEAD.search(before)
        or _RANGE_TAIL.match(_SPACE.sub(" ", text[end : end + 80]))
    ):
        return False
    return not _ends(before)


def _ends(before: str) -> bool:
    clause = _CLAUSE_END.split(before.rstrip(" :\u2014"))[-1]
    last = _COMMA.split(clause.rstrip(" ,"))[-1]
    return bool(_REPEAL.search(clause) or _LIMIT.search(last))
