"""Take words out of a fact's name that have no partner in the condition (#2968).

The pair check compares each longer word of a fact's name with the words of the
condition. In two closed forms a word can lack a partner there although the fact is the
condition. ``plain_name`` returns the name without it, and the present rules decide on
the shorter name too.

* **The helping verb "have".** "If circumstances change" has the fact
  ``circumstances_have_changed``. "Have" goes only before a form on "-ed" that the
  condition holds without a form of "be" before it. In front of "have", the name holds
  the words that stand before the verb in the condition, all of them and no other, but
  for articles and the like. The next word of the name stands directly behind the verb, after an article
  at most. A name without a next word needs a condition that ends at the verb.
  "Been" and "were" stay: "the rent is paid by the client" is not
  ``client_has_been_paid``.
* **A statement that is questionable.** "Accept the client's statement unless
  questionable" has the fact ``client_statement_questionable``. The clause opens with
  "Accept ... statement", or it is "... statement is [considered] accepted". The name
  must hold at least one further word, "statement" and "questionable", in this order. The clause
  has one word at most before "statement", beside an article and a few words such as
  "current" and "written". The further word is one of these words, or one of a few
  things that the statement is about: ``resource_statement`` for "statement declaring that their
  resources are ...".
"""

from __future__ import annotations

import re

from .exception_fact_orientation import _DENIAL

_BE = r"(?:is|are|was|were|be|been|being)"
_HAVE = re.compile(r"_have_(?P<verb>[a-z]+ed)(?:_(?P<next>[a-z]+)|$)")
# Words before the verb that name nothing: "if it is shown that the ...".
_SMALL = {"a", "an", "the", "any", "such", "his", "her", "their", "it", "is", "that"}
_QUESTIONABLE = re.compile(
    r"(?P<cue>unless\s+questionable)(?:[.;]?\s*$|,\s*(?:if|when)\b)", re.IGNORECASE
)
# "A letter confirming the client's statement" is a letter.
_KIND = r"(?:(?:current|written|signed|own)\s+)*"
_STATEMENT = (
    r"(?P<owner>(?:(?:the|an?|any|each|every|all|his|her|their)\s+)?"
    rf"{_KIND}(?:[a-z]+(?:['\u2019]s?)?\s+)?{_KIND})statements?"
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
# A second clause can have another subject.
_SECOND = re.compile(
    r"\b(?:and|or|but|if|when|unless|except|together|along|well|plus|while)\b",
    re.IGNORECASE,
)
_CLAUSE_END = re.compile(r"[.?!:;]\s+|\n\s*\n\s*")


def _same_word(left: str, right: str) -> bool:
    """Whether two words are one, but for a plural "s"."""

    return right in {left, f"{left}s"} or left == f"{right}s"


def _without_have(name: str, condition: str) -> str:
    """``name`` without the "have" of a verb that the condition holds."""

    helping = _HAVE.search(name)
    if helping is None:
        return name
    verb = helping["verb"]
    found = re.search(
        rf"(?P<be>\b{_BE}\s+)?\b(?:{verb}|{verb[:-1]}|{verb[:-2]})\b",
        condition,
        re.IGNORECASE,
    )
    if found is None or found["be"]:
        return name
    # The fact is about the subject: not "if they need aid" with
    # ``clients_have_needed_aid``.
    words = name[: helping.start()].split("_")
    subject = set(re.findall(r"[a-z0-9]+", condition[: found.start()].lower())[1:])
    if not subject - _SMALL or any(
        not any(_same_word(word, other) for other in words) for word in subject - _SMALL
    ):
        return name
    # And no further word: not ``landlord_circumstances_have_changed``.
    if any(
        not any(_same_word(word, other) for other in subject)
        for word in words
        if word not in _SMALL
    ):
        return name
    # A name that ends at the verb says nothing of the words behind it: "if they report
    # no change", "if their report is late".
    behind = (
        rf"\s+(?:(?:an?|the|his|her|their)\s+)?{helping['next']}\b"
        if helping["next"]
        else r"\W*$"
    )
    if not re.match(behind, condition[found.end() :], re.IGNORECASE):
        return name
    return f"{name[: helping.start()]}_{name[helping.start('verb') :]}"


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
    return _without_have(name, condition)
