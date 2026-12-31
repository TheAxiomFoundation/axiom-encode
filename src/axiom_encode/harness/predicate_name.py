"""Take words out of a fact's name that have no partner in the condition (#2968).

The pair check compares each longer word of a fact's name with the words of the
condition. In two closed forms a word has no partner there although the fact is the
condition. ``plain_name`` returns the name without it, and the present rules decide on
the shorter name.

* **A helping verb.** "If circumstances change" has the fact
  ``circumstances_have_changed``, and "if a penalty is imposed" has
  ``penalty_has_been_imposed``. "Have" goes when the condition holds the same verb
  without a form of "be" before it. "Been" and "were" make a passive, so they go only
  when the condition has a form of "be" directly before the same verb.
* **A statement that is questionable.** "Accept the client's statement unless
  questionable" has the fact ``client_statement_questionable``. The clause opens with
  "Accept ... statement", or it is "... statement is [considered] accepted". The name
  must hold further words, "statement" and "questionable", in this order. A further word
  stands before "statement" in the clause, or it is one of a few things that the
  statement is about: ``resource_statement`` for "statement declaring that their
  resources are ...".
"""

from __future__ import annotations

import re

from .exception_fact_orientation import _DENIAL

_BE = r"(?:is|are|was|were|be|been|being)"
_HELPING = re.compile(r"(?:_(?P<be>(?:have_)?(?:been|were))|_have)_(?P<verb>[a-z]+)")
_QUESTIONABLE = re.compile(
    r"(?P<cue>unless\s+questionable)(?:[.;]?\s*$|,\s*(?:if|when)\b)", re.IGNORECASE
)
# At most one owner: "the client's employer's statement" isn't the client's.
_STATEMENT = (
    r"(?P<owner>(?:[a-z]+\s+){0,4}(?:[a-z]+['\u2019]s?\s+)?(?:[a-z]+\s+){0,4}?)"
    r"statements?"
)
_ORDER = re.compile(
    rf"accept\s+{_STATEMENT}"
    r"(?P<rest>\s+(?:declaring|stating|that|of|on|about)\b.*,|\s+as\s+[a-z]+|,)?\s*",
    re.IGNORECASE | re.DOTALL,
)
_ACCEPTED = re.compile(
    rf"{_STATEMENT}\s+(?:is|are)\s+(?:considered\s+)?accept(?:ed|able)"
    r"(?P<rest>(?:\s+as)?\s+[a-z]+)?,?\s*",
    re.IGNORECASE,
)
_ABOUT = re.compile(
    r"\s+(?:(?:declaring|stating)\s+)?(?:that|of|on|about)\s+"
    r"(?:(?:the|their|his|her)\s+)?(?P<thing>resource|income|asset|expense)s?\b",
    re.IGNORECASE,
)
_PREPOSITION = re.compile(
    r"\b(?:from|by|of|on|about|for|in|at|to|with|without|against|under)\b",
    re.IGNORECASE,
)
# A second clause can have another subject.
_SECOND = re.compile(r"\b(?:and|or|but|if|when|unless|except)\b", re.IGNORECASE)
_CLAUSE_END = re.compile(r"[.?!:;]\s+|\n\s*\n\s*")


def _same_word(left: str, right: str) -> bool:
    """Whether two words are one, but for a plural "s"."""

    return right in {left, f"{left}s"} or left == f"{right}s"


def _without_helping_verb(name: str, condition: str) -> str:
    """``name`` without the helping verb of a verb that the condition holds."""

    helping = _HELPING.search(name)
    if helping is None:
        return name
    verb = helping["verb"]
    forms = {verb, verb.removesuffix("d"), verb.removesuffix("ed")}
    found = re.search(
        rf"(?P<be>\b{_BE}\s+)?\b(?:{'|'.join(sorted(forms - {''}))})\b",
        condition,
        re.IGNORECASE,
    )
    if found is None or bool(found["be"]) != bool(helping["be"]):
        return name
    return f"{name[: helping.start()]}_{verb}{name[helping.end() :]}"


def _before(source_text: str, start: int | None, cue: str) -> str:
    """The clause of the law at ``start`` up to its one ``cue``."""

    if start is None or not 0 <= start < len(source_text):
        return ""
    ends = [match.end() for match in _CLAUSE_END.finditer(source_text)]
    opens = max((end for end in ends if end <= start), default=0)
    closes = min((end for end in ends if end > start), default=len(source_text))
    before, found, behind = source_text[opens:closes].partition(cue)
    return before if found and cue not in behind else ""


def _names_the_statement(name: str, before: str) -> bool:
    """Whether ``name`` says that the statement of the clause is questionable."""

    clause = _ORDER.fullmatch(before) or _ACCEPTED.fullmatch(before)
    words = re.fullmatch(r"([a-z_]+)_statements?_(?:(?:is|are)_)?questionable", name)
    if (
        clause is None
        or words is None
        or _DENIAL.search(before)
        or _SECOND.search(before)
        or _PREPOSITION.search(clause["owner"])
    ):
        return False
    known = re.findall(r"[a-z]+", clause["owner"].lower())
    if about := _ABOUT.match(clause["rest"] or ""):
        known.append(about["thing"].lower())
    return all(
        any(_same_word(word, other) for other in known) for word in words[1].split("_")
    )


def plain_name(name: str, condition: str, source_text: str, start: int | None) -> str:
    """``name`` without the words that have no partner in ``condition``."""

    match = _QUESTIONABLE.match(condition.strip())
    if match and _names_the_statement(name, _before(source_text, start, match["cue"])):
        return "questionable"
    return _without_helping_verb(name, condition)
