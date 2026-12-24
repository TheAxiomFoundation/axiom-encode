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
    '"for months on or after" or "increased to $50 on"; "residing on" starts '
    'nothing, and a day behind "until" or "before" starts only the version that '
    "follows an earlier version of the same rule"
)

_SPACE = re.compile(r"\s+")

_PERIODS = r"(?:years?|months?|quarters?|periods?)"
_AFTER = r"on\s+(?:or|and)\s+after"
_JOIN = r"(?:\s+(?:on|as\s+of|from|with|in|the|and\s+after|or\s+after))*"
# Directly before the date. "In effect on", "after", "since" and "as of" inside
# a sentence are not here: they date a plan, an event or a group.
_START_LEAD = re.compile(
    r"(?:"
    rf"\beffective(?:\s+date)?(?:\s+(?:is|for|{_PERIODS}))*{_JOIN}\s*[:,]?"
    r"|\beff(?:\.|\b)(?:\s+date)?\s*[:,]?"
    rf"|\boperative(?:\s+date)?{_JOIN}\s*[:,]?"
    rf"|\b(?:beginning|commencing|starting|begins?|commences?|starts?){_JOIN}"
    rf"|\b(?:takes?|taking|took)\s+effect{_JOIN}"
    rf"|\b(?:comes?|coming|came|enters?|entering|entered)\s+into\s+force{_JOIN}"
    r"|\bwith\s+effect\s+from"
    # The rule applies; "an alien who applies on or after" is a person.
    r"|\b(?:this|the)\s+(?:section|subsection|paragraph|subparagraph|subdivision"
    r"|part|subpart|chapter|rule|regulation)\s+(?:shall\s+)?"
    rf"appl(?:y|ies)\s+{_AFTER}"
    # "for months on or after", never "for 3 months on or after"
    r"|\b(?:for|to)\s+(?:(?:all|any|each|the|fiscal|calendar|taxable|tax|benefit)\s+)*"
    rf"{_PERIODS}\s+{_AFTER}"
    # With its capital at the start of the text or of a sentence, also behind an
    # exception: "(1) Except as provided in subsection (3), on and after".
    r"|(?:^|\.\)?\s)\s*(?:\([0-9A-Za-z]{1,5}\)\s*)*(?-i:"
    r"(?:On\s+(?:or|and)\s+after|As\s+of|From(?:\s+and\s+after)?)"
    r"|(?:Except\s+as\s+(?:otherwise\s+)?(?:provided|allowed|permitted|specified)"
    r"|Notwithstanding|Subject\s+to)\b(?:[^,.;:\u2014]|\.(?=\d))*,\s*"
    r"(?:on\s+(?:or|and)\s+after|as\s+of|from))"
    r")\s*$",
    re.IGNORECASE,
)
# "For tax years that begin after December 31, 2011" starts on 1 January 2012.
# An event that the rule itself is about: "for sales made on or after". Each
# word stands here because two readers named it on a statute page. A person's
# past is not one ("an alien who entered on or after"), see _PERSON. "Tax years
# ending on or after December 31, 1987" is not one: a yearly rule that starts on
# that day misses the tax year 1987. The day
# after an event day is no form: "any vehicle placed in service after December
# 31, 2023" stands in an exclusion of 26 USC 30D, beside "before January 1, 2024".
_EVENT_LEAD = re.compile(
    r"\b(?:made|purchased|issued|begun|occurring|earned|owed|took\s+place"
    r"|placed\s+in\s+service|medical\s+assistance"
    r"|(?:returns?|claims?|applications?)\b[^.,;:\u2014]{0,25}\bfiled)"
    rf"\s+{_AFTER}(?:\s?\u2014\s*(?:\([0-9A-Za-z]{{1,5}}\)\s*)*)?\s*$",
    re.IGNORECASE,
)
_DAY_BEFORE_LEAD = re.compile(
    r"\b(?:effective|beginning|commencing|starting|begins?|commences?|starts?)"
    r"\s+after\s*$",
    re.IGNORECASE,
)
_PERSON = re.compile(r"\b(?:who|whom|whose)\b", re.IGNORECASE)
# "On December 1, 2021, the support amount will be": the sentence opens with the
# day, and the next words say what then happens.
_ON_LEAD = re.compile(
    r"(?:(?:^|\.\)?\s)\s*(?:\([0-9A-Za-z.]{1,5}\)\s*)*(?-i:On)"
    r"|(?:^|\.\)?\s)\s*(?:\([0-9A-Za-z.]{1,5}\)\s*)*(?-i:Notwithstanding)\b"
    r"(?:[^,.;:\u2014]|\.(?=\d))*,\s*on)\s*$",
    re.IGNORECASE,
)
_THEN = re.compile(r"^\s?,\s[^:]*\b(?:shall|will)\b", re.IGNORECASE)
# "on October 1, 2025, and on each October 1 thereafter"
_YEARLY_LEAD = re.compile(r"\b(?:on|as\s+of)\s*$", re.IGNORECASE)
_YEARLY = re.compile(
    r"^\s?,?\sand\s(?:on\s)?(?:each|every)\s(?:\w+\s){1,3}thereafter\b", re.IGNORECASE
)
# "shall be increased to $1,600 on January 1, 1985, to $1,700 on"
_AMOUNT_LEAD = re.compile(
    r"\b(?:increas|decreas|reduc|rais|lower|adjust|chang)\w*\b[^.;:\u2014]*"
    r"\b(?:to|by)\s+(?:\$\s?\d[\d,]*(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:percent\b|%))"
    r"\s*,?\s+on\s*$",
    re.IGNORECASE,
)
_VERSION_END_LEAD = re.compile(r"\b(?:before|prior\s+to|until)\s*$", re.IGNORECASE)
# These make the date an end, a limit or an example. They only take the basis
# away. The end of a rule counts in the whole clause before the date and in the
# next words of the sentence ("is repealed, effective June 30, 2026", "Beginning January
# 1, 2027, this paragraph no longer applies"), a limit only after the last comma
# before the date ("but before January 1, 2006, and on or after").
_RULE_END = re.compile(
    r"\b(?:(?:repeal|rescind|rescission|expir|terminat|sunset|ceas|discontinu"
    r"|suspend|void|eliminat|abolish|inoperative)\w*|no\s+longer|(?:shall|does|do|will)\s+not\s+apply"
    r"|not\s+be\s+(?:allowed|available|paid))\b",
    re.IGNORECASE,
)
_ENDED_BEFORE = re.compile(
    r"\b(?:repeal|repealed|rescinded|expired|terminated)\b[^.:]{0,20}"
    r"(?:\.\d[\d-]*)?[.:)\]]+\s*"
    r"[A-Za-z]+(?:\s+[a-z]+){0,3}\s*:?\s*$",
    re.IGNORECASE,
)
_LIMIT = re.compile(
    r"\b(?:end(?:s|ed|ing)?|before|prior\s+to|until|not|no(?!\.)|unless)\b",
    re.IGNORECASE,
)
# "Beginning January 1, 2014, subsection (1) of this section does not apply to"
# starts an exception, and "as of the end of the fiscal year commencing on" ends
# nothing.
_EXCEPTION_STARTS = re.compile(
    r"\b(?:subsection|paragraph|subparagraph|subdivision)(?:\s?\([0-9A-Za-z.]{1,5}\))+"
    r"(?:\s+of\s+this\s+\w+)?\s+(?:does|do|shall)\s+not\s+apply\s+to\b",
    re.IGNORECASE,
)
_AT_THE_END = re.compile(r"\b(?:as\s+of|at)\s+the\s+end\s+of\s+the\b", re.IGNORECASE)
_EXAMPLE = re.compile(r"\bexamples?\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[;:\u2014\[]|[.)]\s+(?=[A-Z(])")
_SENTENCE_END = re.compile(r"[.;](?=\s|$)")
_COMMA = re.compile(r"\s?,\s")
_READ = 400
_READ_AFTER = 120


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

    return any(_is_start(text, *span, *_LEADS) for span in spans) or (
        bool(spans) and starts_the_next_day(text, day_before)
    )


def starts_the_next_day(text: str, spans: Sequence[tuple[int, int]]) -> bool:
    """Whether a period begins after a date at ``spans``, whose next day is not printed."""

    return any(_is_start(text, *span, _DAY_BEFORE_LEAD) for span in spans)


def ends_a_version(text: str, spans: Sequence[tuple[int, int]]) -> bool:
    """Whether the text says "before", "prior to" or "until" one of the dates.

    "For tax years before January 1, 2026, a credit is allowed": the version
    with the credit ends there, so the next version of the same rule starts there.
    """

    for start, _end in spans:
        before = _SPACE.sub(" ", text[max(0, start - _READ) : start])
        if _VERSION_END_LEAD.search(before) and not _PERSON.search(
            _CLAUSE_END.split(before)[-1]
        ):
            return True
    return False


def _is_start(text: str, start: int, end: int, *leads: re.Pattern[str]) -> bool:
    # The mark keeps a cut text from looking like the start of the text.
    cut = "\u2026" if start > _READ else ""
    before = cut + _SPACE.sub(" ", text[max(0, start - _READ) : start])
    follows = _SPACE.sub(" ", text[end : end + _READ_AFTER])
    clause = _CLAUSE_END.split(before.rstrip(" :\u2014"))[-1]
    if not (
        any(lead.search(before) for lead in leads)
        or leads == _LEADS
        and (
            (_EVENT_LEAD.search(before) and not _PERSON.search(clause))
            or (_ON_LEAD.search(before) and _THEN.search(follows))
            or (_YEARLY_LEAD.search(before) and _YEARLY.search(follows))
        )
    ):
        return False
    after = _EXCEPTION_STARTS.sub("applies to", _SENTENCE_END.split(follows)[0])
    last = _AT_THE_END.sub("in the", _COMMA.split(clause.rstrip(" ,"))[-1])
    return not (
        _RULE_END.search(clause)
        or _RULE_END.search(after)
        or _ENDED_BEFORE.search(before)
        or _LIMIT.search(last)
        or _EXAMPLE.search(before)
    )


_LEADS = (_START_LEAD, _AMOUNT_LEAD)
