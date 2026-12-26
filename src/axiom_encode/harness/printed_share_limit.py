"""Sentences that plainly grant something up to a percentage of one base.

"A person whose income is at or below 133% of the federal poverty guideline may
enroll." One closed form is read, for a check that would otherwise refuse the rule.
A sentence that bars people, adds a condition or names a second base has words that
the form doesn't hold, so it is judged as if this module didn't exist.
"""

from __future__ import annotations

import re

#: A plain word. Words that negate, exclude, add a condition or choose between
#: amounts are none, and neither are numbers, commas and "isn't".
_WORD = (
    r"(?!(?:no|not|never|neither|nor|none|without|and|or|but|if|unless|except|"
    r"excluding|other|than|rather|only|provided|providing|subject|when|where|while|"
    r"until|before|after|who|whom|whose|which|that|is|are|was|were|be|has|have|had|"
    r"must|shall|should|may|might|can|will|would|exceeds?|plus|minus|less|more|"
    r"greater|greatest|lesser|least|higher|highest|lower|lowest|average|sum|total|"
    r"half|twice|double|difference|whichever|either|both|under|over|above|below)\b)"
    r"[a-z]+(?:-[a-z]+)*(?:['’]s)?"
)
_PERSON = (
    r"(?:(?:an?|any|each|every|the|all) )?(?:persons?|people|individuals?|applicants?|"
    r"claimants?|recipients?|participants?|members?|households?|famil(?:y|ies))"
)
_AMOUNT = rf"(?P<amount>{_WORD}(?: {_WORD}){{0,6}})"
_LIMIT = (
    r"(?:at or (?:below|under)|below|under|less than(?: or equal to)?|"
    r"equal to or less than|(?:no|not) (?:more|greater|higher) than|at most|"
    r"not (?:over|above))"
)
_SHARE = (
    r"\d+(?:\.\d+)? ?(?:%|percent) of "
    rf"{_WORD}(?: {_WORD}){{0,11}}?"
)
_AT_LIMIT = rf"(?:(?:(?:is|are) )?{_LIMIT}|(?:does|do) not exceed) {_SHARE}"
_GRANT = (
    r"(?:(?:is|are|shall be|will be|may be) (?:eligible|entitled)|qualif(?:y|ies)|"
    r"(?:may|can|shall|will) (?:enroll|participate|qualify))"
    rf"(?: (?:for|in|to) {_WORD}(?: {_WORD}){{0,9}}?)?"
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


def grants_up_to_share_of(text: str, amount_name: str) -> bool:
    """Whether the whole text is such a sentence about the amount of that name.

    The noun of the printed amount ("countable income of the family") has to be a
    word of the name.
    """

    sentence = " ".join(text.split())
    for form in _SENTENCES:
        if match := form.fullmatch(sentence):
            noun = re.split(r" (?:of|for|in|from) ", match["amount"].lower())[0]
            return noun.split()[-1].rstrip("s") in {
                word.rstrip("s") for word in amount_name.lower().split("_")
            }
    return False
