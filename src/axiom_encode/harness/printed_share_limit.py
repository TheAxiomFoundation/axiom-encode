"""Sentences that plainly grant something up to a percentage of one base.

"A person whose income is at or below 133% of the federal poverty guideline may
enroll." One closed form is read, for a check that would otherwise refuse the rule.
Every part of the form is a short list of words. A sentence that bars people, adds a
condition, changes the base or says more has other words, so it is judged as if this
module didn't exist.
"""

from __future__ import annotations

import re

_PERSON = (
    r"(?:(?:an?|any|each|every|the|all) )?(?:persons?|people|individuals?|applicants?|"
    r"claimants?|recipients?|participants?|households?|famil(?:y|ies))"
)
_AMOUNT = (
    r"(?P<amount>(?!(?:no|not|never|neither|nor|any|some|if|in|of|for|with|and|or|"
    r"is|are|that|which|who|whose|from|than)\b)[a-z]+(?:['’]s)?"
    r"(?: (?!(?:no|not|in|of|for|with|and|or|is|are|that|which|who|whose|from|than|"
    r"but|exceeds?|does|do|must|shall|may|can)\b)[a-z]+(?:['’]s)?){0,5})"
    r"(?: for the (?:month|year)| of the (?:person|individual|applicant|family|"
    r"household))?"
)
_LIMIT = (
    r"(?:at or (?:below|under)|below|under|less than(?: or equal to)?|"
    r"equal to or less than|(?:no|not) (?:more|greater|higher) than|at most|"
    r"not (?:over|above))"
)
_SHARE = (
    r"\d+(?:\.\d+)? ?(?:%|percent) of "
    r"(?P<base>(?:the )?(?:(?:current|applicable|annual|monthly|federal|state) ){0,4}"
    r"(?:(?:income )?poverty (?:income )?(?:guideline|level|line)s?|FP[GL]|"
    r"median income|need standard)"
    r"(?: for (?:(?:the|a|an|their|his or her) )?(?:applicable )?"
    r"(?:(?:family|household) size|(?:family|household) of (?:the same|that) size))?)"
)
_AT_LIMIT = rf"(?:(?:(?:is|are) )?{_LIMIT}|(?:does|do) not exceed) {_SHARE}"
_BENEFIT = (
    r"(?:(?:the|this|such) )?(?:(?:medical|health|cash|food|public) )?(?:assistance|"
    r"aid|benefits?|coverage|insurance|care|program|plan|medicaid|chip|snap|credit|"
    r"enrollment|services)"
)
_GRANT = (
    r"(?:(?:(?:is|are|shall be|will be) (?:eligible(?: for)?|entitled to)|"
    r"qualif(?:y|ies)(?: for)?|(?:may|can|shall|will) (?:enroll|participate|"
    rf"qualify)(?: in| for)?)(?: {_BENEFIT})?)"
)
_SENTENCES = tuple(
    re.compile(rf"(?:\(\w{{1,4}}\) )?{form}\.?", re.IGNORECASE)
    for form in (
        rf"{_PERSON} (?:whose|with) {_AMOUNT} {_AT_LIMIT} {_GRANT}",
        rf"{_PERSON} {_GRANT} if {_AMOUNT} {_AT_LIMIT}",
        r"(?:to (?:be eligible|qualify|enroll|participate), )?"
        rf"{_AMOUNT} (?:(?:must|shall|may|can) not exceed|"
        rf"(?:must|shall) be {_LIMIT}) {_SHARE}",
    )
)

#: Words that say whose amount it is, or nothing.
_OWNER = frozenset(
    "the a an their his her its person individual applicant claimant recipient "
    "participant household family amount".split()
)
_PERIOD = frozenset(("monthly", "annual"))
#: Words that a name of the base may hold though the sentence doesn't print them.
_BASE_FILLER = _PERIOD | frozenset(
    "the federal poverty income guideline level line fpg fpl amount for family "
    "household size applicable current".split()
)
_FOLLOW_UP = re.compile(
    r"(?:this|these|that|those|such|it|they|however|but|except|unless|the "
    r"(?:limit|person|individual|applicant|household|income))\b",
    re.IGNORECASE,
)


def _words(text: str) -> set[str]:
    return {word.removesuffix("s") for word in re.split(r"['’\W_]+", text.lower())} - {
        ""
    }


def _same_amount(printed: str, name: str) -> bool:
    """Whether the name says the printed amount, no more and no less."""

    printed_words, name_words = _words(printed) - _OWNER, _words(name) - _OWNER
    if not printed_words & _PERIOD:
        name_words -= _PERIOD
    return bool(printed_words) and printed_words == name_words


def _stands_alone(source_text: str, start: int, end: int) -> bool:
    """Whether the clause is a paragraph, and no text around it speaks of it."""

    before = re.split(r"\n[ \t]*\n", source_text[:start])
    after = re.split(r"\n[ \t]*\n", source_text[end:])
    return (
        not before[-1].strip()
        and not "".join(before).rstrip().endswith(":")
        and not after[0].strip(" \t\n.")
        and not any(_FOLLOW_UP.match(paragraph.strip()) for paragraph in after)
    )


def grants_up_to_share_of(
    source_text: str, start: int, end: int, *, amount_name: str, base_name: str
) -> bool:
    """Whether the clause is such a sentence about this amount and this base."""

    if not _stands_alone(source_text, start, end):
        return False
    sentence = " ".join(source_text[start:end].split())
    return any(
        _same_amount(match["amount"], amount_name)
        and _words(base_name) <= _words(match["base"]) | _BASE_FILLER
        for form in _SENTENCES
        if (match := form.fullmatch(sentence))
    )
