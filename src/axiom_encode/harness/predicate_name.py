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
* **The sentence has one act before the condition, and the result names it**: "may
  limit", "the authority to approve", "is accepted", "Accept the statement". No word
  denies it, no "and" or "or" stands behind it, and no verb there can ask the condition
  as a question ("determine if"). Each word of the result's name is in the sentence or
  only says that the act is allowed or due.
* **The name holds every other word of the condition, in the same order, and ends with
  its last word.** A word can differ only in a plural "s" or in a past "d" or "ed".
* **Each further word of the name is in the same sentence and leaves the subject as it
  is.** It stands before the first word of the condition, or behind a preposition
  ("space at hearing is limited"). Where the condition names no subject ("unless
  questionable"), the word before it is in the result's name too.
* **The pair shows the direction of the sentence.** The result is a yes or no. The fact
  turns it on after "if" or "when" and off after "unless".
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
_ARTICLES = frozenset(
    "a an the this these its their his her such it they he she".split()
)
_VERBS = frozenset("is are was were be been being has have had".split())
_PREPOSITIONS = frozenset("by in of at to for on".split())
# Words of a plain statement that a name can leave out.
_LEFT_OUT = _ARTICLES | _VERBS | _PREPOSITIONS
# They stand before the subject.
_EACH = frozenset({"all", "each", "every"})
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
    r"exceed\w*|un\w+|in(?:complete|correct)|average|gross|net|projected|estimated|"
    r"new|total|m(?:in|ax)imum|initial|final|potential\w*|possib\w*|proposed|future|"
    r"half)\b",
    re.IGNORECASE,
)
# One act that a sentence allows, orders or states.
_ACT = re.compile(
    r"\b(?:may|can|must|shall|will|(?:right|authority|discretion)\s+to)\s+(?:be\s+)?"
    r"(?:eligible\s+for\s+)?([a-z]+)|"
    r"\b(?:is|are)\s+(?:considered\s+)?((?:accept|allow|permit)\w*)|"
    r"^\W*(accept|allow|permit)\b",
    re.IGNORECASE,
)
# The other words that the name of the result can hold.
_ALLOWED_OR_DUE = frozenset(
    "may can must permitted allowed required available discretion authority "
    "right".split()
)
_DENIES = re.compile(
    rf"{_DENIAL.pattern}|\b(?:cannot|never|nor|without|hardly|unable|fail\w*|"
    r"instead|rather)\b|n['\u2019]t\b",
    re.IGNORECASE,
)
# Behind the act: a second act, or a verb that can ask the condition as a question.
_ASKS = re.compile(
    r"\b(?:and|or|but|determin\w*|sees?|asks?|checks?|verif(?:y|ies)|decides?|finds?|"
    r"knows?|learns?|documents?|records?|indicates?|confirms?|considers?|"
    r"establish(?:es)?|tells?|inquires?|reviews?|evaluates?|notes?|explains?|"
    r"specif(?:y|ies)|states?|discuss(?:es)?|assess(?:es)?|informs?|reports?)\b",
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
_SENTENCE_END = re.compile(r"[.?!](?:\s|$)")
# A full stop that can stand inside a sentence.
_SHORT_FORM = re.compile(
    r"(?:\b[a-z]|\b(?:secs?|nos?|arts?|pars?|paras?|pts?|chs?|regs?|apps?|exs?|figs?|"
    r"dept|st|inc|etc|vs|approx|mrs?|ms|dr|jr|sr|co|corp|stat|supp|rev|vol|pp?))\.\s?$",
    re.IGNORECASE,
)


def _same_word(left: str, right: str) -> bool:
    """Whether two words are one, but for a plural "s" or a past "d" or "ed"."""

    short, long = sorted((left, right), key=len)
    if short == long:
        return True
    if len(short) < 4 or not long.startswith(short):
        return False
    return long[len(short) :] in ({"s", "d"} if short.endswith("e") else {"s", "ed"})


def _same_act(left: str, right: str) -> bool:
    """Whether two words name one act ("approve", "approval")."""

    return left[:5] == right[:5]


def _sentence(source_text: str, start: int | None, clause: str) -> str:
    """The sentence of the law in which the clause at ``start`` stands."""

    if start is None or not 0 <= start < len(source_text):
        return ""
    ends = [match.end() for match in _SENTENCE_END.finditer(source_text)]
    opens = max((end for end in ends if end <= start), default=0)
    closes = next((end for end in ends if end > start), len(source_text))
    if _SHORT_FORM.search(source_text[:opens]) or _SHORT_FORM.search(
        source_text[opens:closes]
    ):
        return ""
    sentence = sc._collapse_text(source_text[opens:closes])
    return sentence if sc._collapse_text(clause) in sentence else ""


def _names_the_act(result: list[str], before: str, sentence: list[str]) -> bool:
    """Whether the words of ``result`` say that the one act of the sentence holds."""

    acts = list(_ACT.finditer(before))
    if len(acts) != 1 or _ASKS.search(before[acts[0].end() :]):
        return False
    act = acts[0][acts[0].lastindex].lower()
    return any(_same_act(act, word) for word in result) and all(
        word in _LEFT_OUT | _ALLOWED_OR_DUE
        or any(_same_act(word, spoken) for spoken in sentence)
        for word in result
    )


def _name_states(
    name: str, words: list[str], sentence: list[str], result: list[str]
) -> bool:
    """Whether ``name`` is the statement of ``words`` with more of its sentence."""

    rest = list(words)
    before: list[str] = []
    further: list[str] = []
    named = behind_preposition = False
    for token in name.split("_"):
        if rest and _same_word(token, rest[0]):
            named = rest.pop(0) not in _EACH
            behind_preposition = False
        elif token in _PREPOSITIONS:
            if before and not named:
                return False
            behind_preposition = True
        elif token not in _LEFT_OUT:
            if not named:
                before.append(token)
            elif not behind_preposition:
                return False
            further.append(token)
    return (
        not rest
        and _same_word(name.split("_")[-1], words[-1])
        and (
            len(words) > 1
            or bool(before)
            and any(_same_word(before[-1], word) for word in result)
        )
        and not _TIED.search(" ".join(further))
        and not _SHIFTS.search(" ".join(further))
        and all(any(_same_word(token, word) for word in sentence) for token in further)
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
    result = sc._normalized_selector_name(witness.rule_name).split("_")
    before, _cue, behind = sentence.partition(condition[0])
    if (
        not words
        or not sentence
        or _NO_CONDITION.search(before)
        or (condition["cue"].lower() == "when" and _A_TIME.search(before))
        or _DENIES.search(f"{before} {behind}")
    ):
        return False
    spoken = re.findall(r"[a-z]+", sentence.lower())
    turns_off = condition["cue"].lower() == "unless"
    return (
        witness.blocks == turns_off
        and not sc._rule_has_negative_output_semantics(
            rule, fallback_name=witness.rule_name
        )
        and _names_the_act(result, before, spoken)
        and _name_states(
            sc._normalized_selector_name(witness.selector_name), words, spoken, result
        )
    )
