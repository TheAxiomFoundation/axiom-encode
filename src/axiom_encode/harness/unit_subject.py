"""Whether a sentence states its result for a unit, not for a member of one.

"An EU with a member who is disqualified for trafficking cannot be eligible"
names a person, and the person's disqualification is only a condition. The
sentence is about the unit: the unit is the subject of its main clause.
"A participant is disqualified when the household ..." is about a person.
"""

from __future__ import annotations

import re

_UNIT = (
    r"(?:households?|famil(?:y|ies)"
    r"|(?:budgetary|food\s+assistance|assistance|eligibility|benefit|filing|tax"
    r"|snap|spm|fns)\s+units?"
    r"|(?:financial|benefit|filing|eligibility|eligibility\s+determination"
    r"|assistance|program|snap|fap)\s+groups?"
    # The short names that manuals use: assistance unit, eligibility unit,
    # assistance group, eligibility determination group, budgetary unit.
    r"|(?-i:(?:AU|EU|AG|EDG|BU)s?|SNAP\s+cases?))"
)
_PERSON = (
    r"(?:members?|participants?|persons?|individuals?|clients?|recipients?"
    r"|applicants?|child(?:ren)?|heads?)"
)
# "The household members", "the household's income" and "the AG size" name
# something of the unit, not the unit.
_OF_THE_UNIT = (
    rf"(?:{_PERSON}|size|composition|income|resources?|expenses?"
    r"|benefits?|eligibility|case|application)"
)
_THE_UNIT = (
    r"(?:(?:an?|the|any|each|every|no|all|such|that|this|these|those|some|most)\s+)?"
    r"(?:(?:entire|whole|remaining|certified|eligible|ineligible|participating"
    r"|applicant|new|other|same|individual)\s+)*"
    # The name of a program: "the WV WORKS AG", "NA budgetary units".
    r"(?:(?-i:[A-Z][A-Z-]+)\s+){0,3}"
    rf"{_UNIT}(?!['’\w-])(?!\s+{_OF_THE_UNIT}\b)"
)
_VERB = (
    r"(?:is|are|was|were|has|have|had|does|do|did|may|must|shall|will|can|cannot"
    r"|should|would|becomes?|remains?|loses?|receives?|contains?|includes?|meets?"
    r"|continues?|consists?|qualif(?:y|ies)|fails?)\b"
)
# What can stand between the unit and its verb: a phrase that describes the unit.
_DESCRIBED = (
    r"(?:\s+(?:that|which|who|whose|with|without|containing|consisting|composed"
    r"|having|in\s+which|where|of|on|for|under|not)\b[^.;:!?]{0,240}?)?,?"
    r"(?:\s+(?:also|then|only|automatically))?"
)
_UNIT_AND_ITS_VERB = re.compile(rf"{_THE_UNIT}{_DESCRIBED}\s+{_VERB}", re.IGNORECASE)
_APPLIES_TO_THE_UNIT = (
    rf"(?:(?:is|are)\s+(?:not\s+)?applied|appl(?:y|ies))\s+to\s+{_THE_UNIT}"
)
# "Resource standards are applied to budgetary units", not "a person who applies".
_STANDARD_FOR_THE_UNIT = re.compile(
    rf"(?:(?!\b{_PERSON}\b)[^,;:.()]){{0,120}}?\b{_APPLIES_TO_THE_UNIT}", re.IGNORECASE
)
_UNIT_IS_CONSIDERED_ELIGIBLE = re.compile(
    rf"(?:do\s+not\s+)?(?:consider|treat)\s+{_THE_UNIT}[^.;:]{{0,320}}?\beligible\b",
    re.IGNORECASE,
)
_ELIGIBILITY_EXISTS_WHEN_THE_UNIT = re.compile(
    r"(?:[\w()-]+\s+){0,6}eligibility(?:\s*\([^()]*\)){0,2}\s+"
    r"(?:exists|applies|does\s+not\s+(?:exist|apply))\s+(?:when|if|unless)\s+"
    rf"(?:{_THE_UNIT}\s+{_VERB}"
    rf"|(?:all|any|one)\s+of\s+the\s+following\s+{_APPLIES_TO_THE_UNIT})",
    re.IGNORECASE,
)
_CONDITION_FIRST = re.compile(
    r"(?:if|when|whenever|unless|where|because|since|although|even\s+though|after"
    r"|before|once|while|until|for|in|to|under|upon|during)\b",
    re.IGNORECASE,
)
_MARK = re.compile(
    r"(?:(?:note|exception|example)\s*:\s*)?"
    r"(?:\(\w{1,4}\)\s*|\w{1,3}[.)]\s+|[•\-–*]\s+)?",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\"“•])|\n[ \t]*\n")


def states_a_result_for_the_unit(text: str) -> bool:
    """Whether a sentence of the text has the unit, not a member, as its subject."""

    for part in _SENTENCE_END.split(text):
        sentence = " ".join(part.split())
        sentence = sentence[_MARK.match(sentence).end() :]
        # The main clause starts the sentence, or follows its condition.
        starts = [0]
        if _CONDITION_FIRST.match(sentence):
            starts = [
                comma.end() for comma in re.finditer(r",\s+(?:then\s+)?", sentence)
            ]
        elif _STANDARD_FOR_THE_UNIT.match(sentence):
            return True
        if any(_UNIT_AND_ITS_VERB.match(sentence, start) for start in starts):
            return True
        if _UNIT_IS_CONSIDERED_ELIGIBLE.match(sentence):
            return True
        if _ELIGIBILITY_EXISTS_WHEN_THE_UNIT.match(sentence):
            return True
    return False
