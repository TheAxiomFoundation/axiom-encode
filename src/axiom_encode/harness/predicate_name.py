"""Take a fact's name that states a short condition with its subject (#2968).

"The hearing officer can limit attendance if space is limited" has the fact
``space_at_hearing_is_limited``, and "is accepted unless questionable" has the fact
``resource_statement_is_questionable``. The pair check compares the words of a name
with the condition alone. A name that also says what is limited or questionable has
too many other words for it.

``states_the_condition`` accepts such a name only when all of these hold:

* **The condition is one plain statement**: "if", "when" or "unless" and at most eight
  words. It has no number, no negation, no "and" or "or", and no word that ties it to
  something else ("that", "before", "than", "other").
* **The name holds every other word of the condition, in the same order, and ends with
  its last word.** A word can differ only in a plural "s" or in a past "d" or "ed".
* **Each further word of the name stands before that end and in the same sentence of
  the law.** None of them denies, joins or shifts the statement ("not", "or",
  "former", "request").
* **The pair shows the direction of the sentence.** The result is a yes or no, and
  neither the sentence nor the result's name denies it. Where the sentence takes
  something away ("ends", "is suspended"), the result's name says so too. The fact
  turns the result on after "if" or "when" and off after "unless".
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from . import source_completeness as sc
from .exception_fact_orientation import _DENIAL

_CONDITION = re.compile(
    r"(?P<cue>if|when|unless)\s+(?P<words>[a-z]+(?:[\s-]+[a-z]+){0,7})\s*"
    r"(?:[.;]?\s*$|,\s*(?:if|when)\b)",
    re.IGNORECASE,
)
# Words of a plain statement that a name can leave out.
_LEFT_OUT = frozenset(
    "a an the this these its their his her such it they he she is are was were be "
    "been being has have had by in of at to for on".split()
)
# With one of these the condition isn't one plain statement.
_TIED = re.compile(
    r"\b(?:not|no|nor|none|never|neither|cannot|without|lacks?|lacking|fail\w*|"
    r"refus\w*|and|or|but|that|which|who|whom|whose|where|when|if|unless|except|as|"
    r"than|before|after|until|since|while|during|within|from|with|under|over|"
    r"because|due|other|otherwise|another|any|some|only|both|either|same|so|there|"
    r"more|less|fewer|least|most|later|earlier|first|last|next|previous\w*|prior|"
    r"former\w*|may|can|could|would|should|must|shall|will|might|does|do|did)\b",
    re.IGNORECASE,
)
# A further word of the name that makes it another statement.
_SHIFTS = re.compile(
    r"\b(?:request\w*|ask\w*|report\w*|claims?|claiming|alleg\w*|state[ds]?|stating|"
    r"say\w*|said|declares?|declared|notif\w*|inform\w*|notice|appl(?:y|ies|ied)|"
    r"verif\w*|determin\w*|decid\w*|decision|find\w*|found|expect\w*|appear\w*|"
    r"seem\w*|requir\w*|need\w*|becom\w*|became|partly|partial\w*|almost|part|"
    r"exceed\w*|un\w+|in(?:complete|correct))\b",
    re.IGNORECASE,
)
# Before the cue: it states no condition of its own.
_NO_CONDITION = re.compile(
    r"\b(?:even|as|regardless|irrespective|whether|except|than|until|till|to|of|"
    r"on|by|from|before|after|since|about|for)\s*$",
    re.IGNORECASE,
)
# Before "when": it only names a time or a case.
_A_TIME = re.compile(
    r"\b(?:date|day|time|week|month|year|period|point|moment|case|instance|situation|"
    r"circumstance|event)s?\s*$",
    re.IGNORECASE,
)
# The sentence takes something away. The result must then name the same act. ``_DENIAL``
# holds "disqualified" and "rejected" and refuses the sentence.
_TAKES_AWAY = re.compile(
    r"\b(?:(end)(?:s|ed|ing)?|(los)(?:es?|t|ing|s)|"
    r"(ceas|stop|terminat|clos|discontinu|suspen|reduc|limit|restrict|remov|withdr|"
    r"revok|cancel|expir|exclu|exempt|waiv|disregard|omit|forfeit|withh|"
    r"refus|return)\w*)\b",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[.?!](?:\s|$)")


def _same_word(left: str, right: str) -> bool:
    """Whether two words are one, but for a plural "s" or a past "d" or "ed"."""

    short, long = sorted((left, right), key=len)
    if short == long:
        return True
    if len(short) < 4 or not long.startswith(short):
        return False
    return long[len(short) :] in ({"s", "d"} if short.endswith("e") else {"s", "ed"})


def _sentence(source_text: str, start: int | None, clause: str) -> str:
    """The sentence of the law in which the clause at ``start`` stands."""

    if start is None or not 0 <= start < len(source_text):
        return ""
    ends = [match.end() for match in _SENTENCE_END.finditer(source_text)]
    opens = max((end for end in ends if end <= start), default=0)
    closes = next((end for end in ends if end > start), len(source_text))
    sentence = sc._collapse_text(source_text[opens:closes])
    return sentence if sc._collapse_text(clause) in sentence else ""


def _name_states(name: str, words: list[str], sentence: str) -> bool:
    """Whether ``name`` is the statement of ``words`` with more of its sentence."""

    tokens = [token for token in name.split("_") if token not in _LEFT_OUT]
    further = []
    rest = list(words)
    for token in tokens:
        if rest and _same_word(token, rest[0]):
            rest.pop(0)
        else:
            further.append(token)
    spoken = re.findall(r"[a-z]+", sentence.lower())
    return (
        not rest
        and _same_word(tokens[-1], words[-1])
        and not _TIED.search(" ".join(further))
        and not _SHIFTS.search(" ".join(further))
        and all(any(_same_word(token, word) for word in spoken) for token in further)
    )


def states_the_condition(
    witness: Any,
    branch: Any,
    *,
    condition_text: str,
    source_text: str,
    rule: Mapping[str, Any],
) -> bool:
    """Whether the pair's fact is the short condition, named with its subject."""

    condition = _CONDITION.match(sc._collapse_text(condition_text))
    if (
        condition is None
        or witness.numeric_transition is not None
        or not witness.active_value
        or not witness.boolean_effect
        or _TIED.search(condition["words"])
    ):
        return False
    words = [
        word
        for word in re.findall(r"[a-z]+", condition["words"].lower())
        if word not in _LEFT_OUT
    ]
    sentence = _sentence(source_text, branch.start, condition[0])
    result = sc._normalized_selector_name(witness.rule_name).replace("_", " ")
    before, _cue, behind = sentence.partition(condition[0])
    if (
        not words
        or not sentence
        or _NO_CONDITION.search(before)
        or (condition["cue"].lower() == "when" and _A_TIME.search(before))
        or _DENIAL.search(f"{before} {behind}")
        or _DENIAL.search(result)
        or any(
            not re.search(rf"\b{act[act.lastindex]}", result, re.IGNORECASE)
            for act in _TAKES_AWAY.finditer(f"{before} {behind}")
        )
    ):
        return False
    turns_off = condition["cue"].lower() == "unless"
    return (
        witness.blocks == turns_off
        and not sc._rule_has_negative_output_semantics(
            rule, fallback_name=witness.rule_name
        )
        and _name_states(
            sc._normalized_selector_name(witness.selector_name), words, sentence
        )
    )
