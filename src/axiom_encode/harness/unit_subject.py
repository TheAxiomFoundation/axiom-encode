"""Whether the subject of a sentence's result is a unit, not a member of one.

"An EU with a member who is disqualified for trafficking cannot be eligible"
names a person, and the person's disqualification is only a condition. The
sentence is about the unit: the unit is the subject of its main clause.
"A participant is disqualified when the household ..." is about a person.
"""

from __future__ import annotations

import re

_UNIT = (
    r"(?:(?:an?|the|any|each|every|no|all|such|that)\s+)?(?:(?:entire|new)\s+)?"
    # The name of a program: "the WV WORKS AG", "NA budgetary units".
    r"(?:(?-i:[A-Z][A-Z-]+)\s+){0,3}"
    r"(?:households?|famil(?:y|ies)"
    r"|(?:budgetary|food\s+assistance|assistance|eligibility)\s+units?"
    r"|(?:financial|filing|assistance)\s+groups?"
    # The short names of the manuals: assistance unit, eligibility unit,
    # assistance group, eligibility determination group.
    r"|(?-i:(?:AU|EU|AG|EDG)s?|SNAP\s+case))"
)
# Not `must`, `may`, `can` or `has`: "The household must report the change" is a duty.
# `_DUTY` finds the same words behind a description with a verb of its own.
_VERB = (
    r"(?:is|are|was|does|do|will|cannot|becomes?"
    r"|remains?|loses?|meets?|continues?|qualif(?:y|ies)|fails?)\b"
)
# "household with a member who ...": what describes the unit before its verb.
_DESCRIPTION = (
    r"\s+(?:that|which|who|with|without|containing|in\s+which)\b[^.;:!?]{0,240}?"
)
_UNIT_AND_ITS_VERB = rf"{_UNIT}(?:{_DESCRIPTION})?,?(?:\s+(?:also|then))?\s+{_VERB}"
_MARK = r"(?:(?:note|exception)\s*:\s*)?(?:\(\w{1,4}\)\s*|\w{1,3}[.)]\s+|[•*–-]\s+)?"
_RESULT_FOR_THE_UNIT = re.compile(
    rf"{_MARK}(?:{_UNIT_AND_ITS_VERB}"
    # "Resource standards are applied to budgetary units when ..."
    rf"|[^,;:.()]{{0,120}}?\b(?:is|are)\s+(?:not\s+)?applied\s+to\s+{_UNIT}"
    r"(?=[,.;:]|\s+(?:with|that|when|if|unless)\b|$)"
    # "Consider EUs with a member who ... as categorically eligible"
    rf"|(?:do\s+not\s+)?consider\s+{_UNIT}(?:{_DESCRIPTION}(?=\s+as\b))?"
    r"(?:\s+as)?(?:\s+categorically)?\s+eligible\b"
    # "Expanded eligibility exists when the budgetary unit has ..."
    r"|(?:(?:NA|basic|expanded|categorical|\([^()]*\))\s+){0,4}"
    r"eligibility(?:\s*\([^()]*\)){0,2}"
    r"\s+(?:exists|does\s+not\s+exist)\s+(?:when|if)\s+"
    rf"(?:{_UNIT_AND_ITS_VERB}"
    rf"|(?:all|any|one)\s+of\s+the\s+following\s+appl(?:y|ies)\s+to\s+{_UNIT}:))",
    re.IGNORECASE,
)
# "If a member is disqualified, the household is ineligible."
_CONDITION_FIRST = re.compile(
    rf"{_MARK}(?:if|when|unless|even\s+though|after|for|in|during)\b", re.IGNORECASE
)
_RESULT_AFTER_THE_CONDITION = re.compile(
    rf",\s+(?:then\s+)?{_UNIT_AND_ITS_VERB}", re.IGNORECASE
)
_PERSON_NOUN = (
    r"(?:(?:individual|person|member|participant|applicant|recipient|client|student|alien"
    r"|non-?citizen|immigrant|adult|parent|spouse|striker|resident|minor|employee|worker"
    r"|veteran|head)s?|child(?:ren)?|(?:wo)?m[ae]n|people)"
)
# ", the individual is ineligible", "but the member is not": the sentence has a result
# for a person too.
_RESULT_FOR_A_PERSON = re.compile(
    r"(?:,|\b(?:and|but))\s+(?:then\s+)?(?:an?|the|that|this|such|each|every|no|any|all|only)\s+"
    rf"(?:\w+\s+){{0,2}}{_PERSON_NOUN}"
    r"(?:\s+(?:who|that)\s[^.,;:]{0,120}?)?\s+(?:is|are|was|has|have|does|do|may|must|shall|will|can|cannot"
    r"|becomes?|remains?|loses?)\b",
    re.IGNORECASE,
)
# "Households that are denied benefits shall not be required to apply again."
_DESCRIBED_UNIT = re.compile(rf"{_UNIT}{_DESCRIPTION}$", re.IGNORECASE)
_DUTY = re.compile(r"\b(?:must|may|shall|should|can|ha(?:s|ve)\s+the\s+right)\b", re.I)
# What makes a person eligible or not: "The member is disqualified", "An individual who
# quits a job shall be permanently ineligible", "then that client cannot take part".
_PERSON = (
    # Words such as "no other AU", but none that opens a condition or describes a unit.
    r"(?:(?!(?:if|when|unless|though|although|while|until|after|for|during"
    r"|with|without|containing|in|of|has|have)\b)[\w-]+\s+){0,5}?"
    rf"(?:{_PERSON_NOUN}|anyone|no\s+one|he|she)"
)
_PERSON_CLAUSE = (
    # The verb of "who ..." is not the one of the person, and behind a comma no unit
    # takes over as the subject.
    rf"{_PERSON}(?:,?\s+(?:(?:who|whose|that)\s+\w+|with|without|in|of|from|under"
    r"|for|on|at|and|or|not|found|\w+ed|\w+ing)\b"
    rf"(?:(?!,\s+(?:then\s+)?{_UNIT}\s)[^;:!?]){{0,240}}?)?"
    r",?(?:\s+(?:if|unless)\s[^,;:!?]{0,120},)?"
    r"\s+(?:is|are|was|were|will|would|shall|should|may|must|can|cannot|could|does|do"
    r"|has|have|becomes?|remains?|loses?)\b"
)
_PERSON_IS_ELIGIBLE_OR_NOT = re.compile(
    rf"(?:^{_MARK}|(?:[,;:]|\b(?:and|but|then))\s+)"
    rf"{_PERSON_CLAUSE}(?:\s+[\w-]+){{0,5}}?\s+"
    r"(?:(?:in)?eligib\w+|(?:dis)?qualif\w+|excluded|barred"
    r"|(?P<part>participat\w+|take\s+part))\b",
    re.IGNORECASE,
)
# "All members have the right to participate" takes nothing from a person.
_NOT = re.compile(
    r"\b(?:no|not|never|cannot|unable|prohibited|denied)\b", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\"“•])|\n[ \t]*\n")


def states_a_result_for_the_unit(text: str) -> bool:
    """Whether a sentence of the text has the unit, not a member, as its subject."""

    for part in _SENTENCE_END.split(text):
        sentence = " ".join(part.split())
        if _CONDITION_FIRST.match(sentence):
            result = _RESULT_AFTER_THE_CONDITION.search(sentence)
        else:
            result = _RESULT_FOR_THE_UNIT.match(sentence)
        if not result or _RESULT_FOR_A_PERSON.search(sentence):
            continue
        if _DESCRIBED_UNIT.search(result.group()) and _DUTY.search(
            sentence, result.end()
        ):
            continue
        return True
    return False


def makes_a_person_eligible_or_not(text: str) -> bool:
    """Whether a sentence makes a person eligible, ineligible or disqualified.

    "Eligibility does not exist when a participant is disqualified" does not: the
    person is only in its condition.
    """

    return any(
        not match["part"] or _NOT.search(match.group())
        for part in _SENTENCE_END.split(text)
        for match in _PERSON_IS_ELIGIBLE_OR_NOT.finditer(" ".join(part.split()))
    )


def the_unit_is_the_subject(texts: list[str]) -> bool:
    """Whether a text has a result for a unit, and no text decides on a person."""

    return any(map(states_a_result_for_the_unit, texts)) and not any(
        map(makes_a_person_eligible_or_not, texts)
    )
