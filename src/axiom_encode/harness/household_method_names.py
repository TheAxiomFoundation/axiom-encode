"""Names of a counting method or a number that hold the word "household".

"People ... are eligible for MA if their income is below 100% FPG using the
MinnesotaCare income methodology and household composition rules." The sentence is
about people. "Household" stands only in the name of the method that counts their
income, so the sentence states no test of a household.

A name is read as one only where the sentence shows it, and every other form keeps
the unit reading:

- the sentence's subject is a person noun, alone or after an introductory clause;
- a preposition governs the name ("for the household size"), or the name closes a
  pair of methods ("using the income methodology and household composition rules").
  A name with a predicate of its own ("the household composition must include a
  child") is a test of the household;
- the text holds no other unit noun, and no pronoun that could stand for a unit.
"""

from __future__ import annotations

import re

_COMPOSITION = r"household\s+composition(?:\s+rules?)?"
_INCOME_METHOD = r"household\s+income\s+methodolog(?:y|ies)"
_SIZE = r"household\s+sizes?"
_MAGI_HOUSEHOLD = r"modified\s+adjusted\s+gross\s+income\s+household"
_NAME = rf"(?:{_COMPOSITION}|{_INCOME_METHOD}|{_SIZE}|{_MAGI_HOUSEHOLD})"

#: The words that may stand between the preposition and the name.
_DETERMINERS = (
    r"(?:(?:the|a|an|this|that|his|her|their)\s+)?"
    r"(?:(?:person|individual|applicant|child)['’]s\s+)?"
    r"(?:(?:applicable|appropriate|same|given|corresponding|relevant)\s+)?"
)
#: What may follow a governed name: the end of its clause, a linking word, or the
#: verb of the phrase around it ("the limit for the household size is met"). A noun
#: ("household size requirement"), "that", "including" and a modal verb are left out.
_AFTER_GOVERNED = (
    r"(?=\s*(?:[.,;:!?)]|\Z)"
    r"|\s+(?:and|or|but|for|in|at|on|by|as|if|when|under|using|is|are)\b)"
)
_GOVERNED_NAME = re.compile(
    r"\b(?:using|under|for|of|by|on|to|from|in|per|with)\s+"
    rf"{_DETERMINERS}(?P<name>{_NAME}){_AFTER_GOVERNED}"
    # A count belongs to the size alone: "for a household size of three".
    rf"|\b(?:for|with|of|to)\s+{_DETERMINERS}(?P<counted>{_SIZE})(?=\s+of\b)",
    re.IGNORECASE,
)
#: "with" states what the household is made of: "with a household composition ...".
_WITH = re.compile(r"with\b", re.IGNORECASE)
_SIZE_NAME = re.compile(_SIZE, re.IGNORECASE)

#: A word of the first method's name; a clause word or a verb ends the phrase.
_METHOD_WORD = (
    r"(?!(?:if|unless|when|where|who|whose|which|that|and|or|but|is|are|was|were|"
    r"be|been|has|have|had|does|do|must|shall|should|may|might|will|would|can|"
    r"could)\b)[A-Za-z0-9][\w’'-]*"
)
_PAIRED_NAME = re.compile(
    rf"\b(?:using|under|by|on|to)\s+(?:{_METHOD_WORD}\s+){{1,8}}(?:and|or)\s+"
    rf"(?P<name>{_COMPOSITION}|{_INCOME_METHOD}|{_SIZE})"
    r"(?=\s*(?:[.,;:!?)]|\Z)|\s+(?:is|are)\s+(?:not\s+)?(?:in)?eligible\b)",
    re.IGNORECASE,
)

_PERSON_SUBJECT = re.compile(
    r"\A\s*[\"“'‘(]?\s*(?:(?:\(\w{1,4}\)|\w{1,2}[.)])\s+)?"
    # "When these situations arise, people are ..."
    r"(?:(?:when|if|where|in|for|under|after|before|during|unless)\b[^,]{1,160},\s+)?"
    r"(?:(?:all|each|every|any|no|the|such|certain|those|these|a|an)\s+)?"
    r"(?:(?:eligible|ineligible|qualifying|qualified|resident|nonresident|"
    r"pregnant|disabled|elderly|other)\s+)?"
    r"(?:persons?|people|individuals?|applicants?|child|children)"
    # The noun is the subject itself, not the first word of another one
    # ("child support") or an owner ("a person's household").
    r"(?=,|\s+(?:whose|who|with|without|under|over|aged|in|is|are|was|were|may|"
    r"must|shall|will|can|has|have|does|do|qualify|qualifies|meets?|receives?)\b)",
    re.IGNORECASE,
)
#: Words that can stand for a unit without naming it.
_UNIT_STAND_IN = re.compile(r"\b(?:units?|groups?|it|its)\b", re.IGNORECASE)
_SENTENCE = re.compile(r"(?:(?![.;:!?]\s|\n[ \t]*\n)[\s\S])+[.;:!?]?")


def household_words_only_name_a_method(text: str, unit_noun: re.Pattern[str]) -> bool:
    """Whether each unit noun of the text stands in the name of a method or number.

    ``unit_noun`` finds every unit noun the caller reads; the text holds at least one.
    """
    if _UNIT_STAND_IN.search(text):
        return False
    characters = list(text)
    for sentence in _SENTENCE.finditer(text):
        words = sentence.group(0)
        if _PERSON_SUBJECT.match(words) is None:
            continue
        for match in (*_GOVERNED_NAME.finditer(words), *_PAIRED_NAME.finditer(words)):
            group = match.lastgroup
            if _WITH.match(match.group(0)) and not _SIZE_NAME.match(match.group(group)):
                continue
            start, end = (sentence.start() + at for at in match.span(group))
            characters[start:end] = " " * (end - start)
    return unit_noun.search("".join(characters)) is None
