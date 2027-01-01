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
# What follows finds a sentence that decides on a person: "The member is disqualified",
# "No individual over the age of 15 shall be eligible", "he cannot take part".
_MANY = (
    r"ABAWD|boarder|caretaker|citizen|claimant|convict|dependent|father|felon|fugitive"
)
_PERSON_WORD = re.compile(
    rf"\b(?:non-?)?(?:(?P<own>(?:any|every|some|no)(?:one|body)|whoever|no\s+one|one\s+who|(?:he/|s/)?s?he|those\s+who)"
    rf"|{_PERSON_NOUN}|(?:{_MANY}|(?:grand|step)parent|stepchild|guardian|inmate|mother|refugee|relative"
    r"|roomer|sibling|sponsor|youth)s?)(?:\(s\))?(?:/[\w-]+)*"
    # Not "the member's income" or "the striker household".
    rf"(?!['’-]|\s+(?:{_UNIT}))\b",
    re.IGNORECASE,
)
_CONDITION = (
    r"(?:if|when|whenever|where|wherever|unless|though|although|while|until|after|before"
    r"|once|because|since|as|than|for|during|whether)"
)
_DESCRIBES = (
    r"(?:with|without|containing|including|of|in|whose|which|whom|from|by|to|on|under"
    r"|about|against|has|have|is|are|was|were)"
)
_DETERMINER = (
    r"(?:an?|the|any|all|each|every|no|such|that|this|these|those|other|only|both)"
)
# "no physically and mentally fit" before "individual", with the word in front of it.
_BEFORE_THE_NOUN = re.compile(
    rf"(?:^|(?P<front>\S+)\s+|[—(\[\"“])(?P<first>{_DETERMINER})\s+"
    rf"(?:{_DETERMINER}\s+)*"
    rf"(?:(?!(?:{_CONDITION}|{_DESCRIBES}|{_DETERMINER})\b)[\w.()-]+\s+){{0,5}}$",
    re.IGNORECASE,
)
# "Members are ineligible", "and disabled members are ineligible".
_STARTS_A_CLAUSE = re.compile(
    rf"(?:^(?:{_MARK}){{1,3}}|[,;:—–]\s*|\b(?:and|but|then|or)\s+)"
    rf"(?:(?!(?:{_CONDITION}|{_DESCRIBES})\b)[\w.()-]+\s+){{0,4}}$",
    re.IGNORECASE,
)
_HOLDS_THE_PERSON = re.compile(rf"\W*(?:{_CONDITION}|{_DESCRIBES})", re.IGNORECASE)
_ONE_OF = re.compile(
    r"\b(?:one|any|each|all|none|some|either|neither|both|most|many|two)\s+of\s+$",
    re.IGNORECASE,
)
# The verb of "who ..." is not the one of the person.
_RELATIVE = re.compile(
    r",?\s+(?:(?:who|that|which),?|whose\s+\S+)\s+\S+", re.IGNORECASE
)
_RESULT_OF_A_PERSON = re.compile(
    r"\b(?:(?P<own>qualifies|(?:fails?|ceases?)\s+to\s+(?:qualify|be\s+eligible)"
    r"|(?:loses?|lost|regains?)\s+(?:\w+\s+){0,3}eligibility)"
    r"|(?:in)?eligible|disqualified|qualif(?:y|ied)|excluded|barred"
    r"|subject\s+to\s+(?:\w+\s+)?disqualification"
    r"|(?P<part>participat(?:e|ing)|take\s+part))\b",
    re.IGNORECASE,
)
_AUXILIARY = re.compile(
    r"\b(?:is|are|was|were|will|would|shall|should|may|might|must|can|cannot"
    r"|could|does|do|did|has|have|becomes?|remains?|stays?|continues?"
    r"|\w+n['’]t)\b",
    re.IGNORECASE,
)
# "All members have the right to participate" takes nothing from a person.
_NOT = re.compile(
    r"\b(?:no|nobody|not|never|cannot|unable|prohibited|denied|\w+n['’]t)\b",
    re.IGNORECASE,
)
# ", the AU is", "when the AU is": another subject takes over, but not in "a member of
# that household is" or "a person who applies for the household is".
_UNIT_TAKES_OVER = re.compile(
    rf"[,;:]\s+(?:{_MARK}){{0,2}}(?:(?:and|or|but|then)\s+)?{_UNIT}"
    rf"(?:{_DESCRIPTION})?,?\s+\w"
    rf"|\b(?!(?:as|for|than)\b)(?:{_CONDITION}|(?<!of )(?<!in )(?<!from )that|but|then)"
    rf"\s+{_UNIT_AND_ITS_VERB}",
    re.IGNORECASE,
)
_UNIT_RESULT_IN_FRONT = re.compile(
    rf"\b{_UNIT_AND_ITS_VERB}[^,;:]*\s{_CONDITION}\s[^,;:]*,?\s+or\s+$", re.IGNORECASE
)
_STARTS_WITH_A_CONDITION = re.compile(
    rf"(?:{_MARK}){{1,3}}{_CONDITION}\b(?:[^,;:]*|.*\b(?:and|or)\s+)$", re.IGNORECASE
)
_THEN_THE_UNIT = re.compile(
    rf"[^,;:]*,\s+(?:then\s+)?{_UNIT}(?:{_DESCRIPTION})?,?\s+\w", re.IGNORECASE
)
# "To be eligible, a person must ..." makes the person eligible or not.
_TO_BE_ELIGIBLE = re.compile(
    rf"(?:^(?:{_MARK}){{1,3}}|[,;:—]\s*|\border\s+"
    rf"|\bfor\s+(?:(?!{_DESCRIBES}\b)[\w-]+\s+){{0,4}}{_PERSON_NOUN}\s+)to\s+"
    r"(?:(?:be|become|remain|stay)\s+(?:\w+\s+){0,2}eligible|qualify|participate)\b"
    r"[^,;:]*,\s+$",
    re.IGNORECASE,
)
_DISQUALIFY = re.compile(
    rf"\b(?:disqualif(?:y|ies)|(?P<object>considers?))\s+(?:{_DETERMINER}\s+)?"
    rf"(?:(?!{_DESCRIBES}\b)[\w-]+\s+){{0,3}}?{_PERSON_NOUN}\b(?!['’])"
    r"(?(object)\s+(?:as\s+)?(?:\w+\s+)?(?:in)?eligible)",
    re.IGNORECASE,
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


def _is_in_a_condition(before: str, after: str) -> bool:
    """Whether the person, between these texts, is only in a condition of a unit.

    "During the time a member is disqualified, the AU is ..." and "The AU is ... if it
    moves or a member is disqualified". A condition with another main clause is not
    enough: "If an individual quits a job the individual is ineligible."
    """

    return bool(
        _UNIT_RESULT_IN_FRONT.search(before)
        or _STARTS_WITH_A_CONDITION.match(before)
        and _THEN_THE_UNIT.match(after)
    )


def _decides_on_a_person(sentence: str) -> bool:
    for person in _PERSON_WORD.finditer(sentence):
        start = person.start()
        before = sentence[max(0, start - 160) : start]
        named = None if person["own"] else _BEFORE_THE_NOUN.search(before)
        if named:
            start -= len(before) - named.start("first")
        elif not person["own"] and not _STARTS_A_CLAUSE.search(before):
            continue
        before = sentence[max(0, start - 400) : start]
        before = _ONE_OF.sub("", before)
        front = before.rsplit(maxsplit=1)[-1:] or [""]
        if _HOLDS_THE_PERSON.fullmatch(front[0]):
            continue
        after = sentence[person.end() : person.end() + 600]
        if _TO_BE_ELIGIBLE.search(before):
            return True
        takes_over = _UNIT_TAKES_OVER.search(after)
        reach = after[: takes_over.start()] if takes_over else after
        relative = _RELATIVE.match(reach)
        begin = relative.end() if relative else 0
        for result in _RESULT_OF_A_PERSON.finditer(reach, begin):
            verbs = reach[max(begin, result.start() - 120) : result.start()]
            verb = _AUXILIARY.search(verbs)
            if not result["own"] and not verb:
                continue
            if result["part"] and not _NOT.search(
                f"{sentence[start : person.end()]} {verbs[verb.start() :]}"
            ):
                continue
            if not _is_in_a_condition(before, after[result.end() :]):
                return True
    return any(
        not _is_in_a_condition(
            sentence[max(0, match.start() - 400) : match.start()],
            sentence[match.end() : match.end() + 400],
        )
        for match in _DISQUALIFY.finditer(sentence)
    )


def makes_a_person_eligible_or_not(text: str) -> bool:
    """Whether a sentence makes a person eligible, ineligible or disqualified.

    "Eligibility does not exist when a participant is disqualified" does not: the
    person is only in its condition.
    """

    return any(
        _decides_on_a_person(" ".join(part.split()))
        for part in _SENTENCE_END.split(text)
    )


def the_unit_is_the_subject(texts: list[str]) -> bool:
    """Whether a text has a result for a unit, and no text decides on a person."""

    return any(map(states_a_result_for_the_unit, texts)) and not any(
        map(makes_a_person_eligible_or_not, texts)
    )
