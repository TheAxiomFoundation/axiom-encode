"""Take words out of a fact's name that have no partner in the condition (#2968).

The pair check compares each longer word of a fact's name with the words of the
condition. Two kinds of words have no partner there although the fact is the condition:

* **A helping verb.** "If circumstances change" has the fact
  ``circumstances_have_changed``. "Were" and "been", and "have" before a past form, add
  a tense only.
* **The subject that a condition of one word leaves out.** "Accept the client's
  statement unless questionable" has the fact ``client_statement_questionable``. The
  subject of the main clause is also the subject of "questionable".

``plain_name`` returns the name without these words, and the present rules decide on the
rest. So the check takes no pair that it would refuse under the shorter name.

The subject is read in two closed forms, each from the start of its sentence:

* an order, "Accept SUBJECT ...";
* a statement, "SUBJECT is [considered] accepted [as proof]".

The name must hold further words, the last word of SUBJECT, and the word of the
condition, in this order. A further word stands in SUBJECT too, or it is the first noun
of what the subject states: ``resource_statement`` for "statement declaring that their
resources are ...".
"""

from __future__ import annotations

import re

from .exception_fact_orientation import _DENIAL

_HELPING = re.compile(r"_(?:were|been)(?=_)|_have(?=_(?:been_)?[a-z]+ed(?:_|$))")
_ONE_WORD = re.compile(
    r"(?P<cue>(?:if|when|unless)\s+(?P<word>[a-z]+))\s*"
    r"(?:[.;]?\s*$|,\s*(?:if|when)\b)",
    re.IGNORECASE,
)
_SUBJECT = r"(?P<subject>[a-z]+(?:['\u2019]s?)?(?:\s+[a-z]+(?:['\u2019]s?)?){0,5}?)"
_ORDER = re.compile(
    rf"accept\s+{_SUBJECT}"
    r"(?P<rest>\s+(?:that|of|on|about|for|from|by|in|as|to|with|[a-z]+ing)\b.*,"
    r"|\s+as\s+[a-z]+|,)?\s*",
    re.IGNORECASE | re.DOTALL,
)
_STATEMENT = re.compile(
    rf"{_SUBJECT}\s+(?:is|are)\s+(?:considered\s+)?accept(?:ed|able)"
    r"(?P<rest>(?:\s+as)?\s+[a-z]+)?,?\s*",
    re.IGNORECASE,
)
_STATES = re.compile(
    r"\s+(?:(?:declaring|stating)\s+)?(?:that|of|on|about)\s+"
    r"(?:(?:the|their|his|her|an?)\s+)?(?P<noun>[a-z]+)\b(?!['\u2019])",
    re.IGNORECASE,
)
# A second clause can have another subject.
_SECOND = re.compile(r"\b(?:and|or|but|if|when|unless|except)\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[.?!:;]\s+|\n\s*\n\s*")


def _same_word(left: str, right: str) -> bool:
    """Whether two words are one, but for a plural "s"."""

    return right in {left, f"{left}s"} or left == f"{right}s"


def _before(source_text: str, start: int | None, cue: str) -> str:
    """The clause of the law at ``start`` up to its one ``cue``."""

    if start is None or not 0 <= start < len(source_text):
        return ""
    ends = [match.end() for match in _CLAUSE_END.finditer(source_text)]
    opens = max((end for end in ends if end <= start), default=0)
    closes = min((end for end in ends if end > start), default=len(source_text))
    before, found, behind = source_text[opens:closes].partition(cue)
    return before if found and cue not in behind else ""


def plain_name(name: str, condition: str, source_text: str, start: int | None) -> str:
    """``name`` without helping verbs and without a subject that the condition omits."""

    name = _HELPING.sub("", name)
    match = _ONE_WORD.match(condition.strip())
    if match is None:
        return name
    before = _before(source_text, start, match["cue"])
    clause = _ORDER.fullmatch(before) or _STATEMENT.fullmatch(before)
    *further, last = [word for word in name.split("_") if word not in {"is", "are"}]
    if (
        clause is None
        or _DENIAL.search(before)
        or _SECOND.search(before)
        or last != match["word"].lower()
        or not further
    ):
        return name
    subject = re.findall(r"[a-z]+", clause["subject"].lower())
    states = _STATES.match(clause["rest"] or "")
    known = [*subject, states["noun"].lower()] if states else subject
    if _same_word(further[-1], subject[-1]) and all(
        any(_same_word(word, other) for other in known) for word in further
    ):
        return last
    return name
