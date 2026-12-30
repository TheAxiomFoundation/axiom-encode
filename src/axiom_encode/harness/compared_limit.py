"""Tell a deadline or a time limit of a decision from an amount that changes a result.

The modifier check looks for a parameter whose source speaks of an increase, a
decrease or a replacement, and asks for a numeric result that applies it. In "issue the
increased benefits within 10 days" the 10 changes nothing: it is a deadline, and the
rule that states it is a decision.

``time_limits`` names a parameter only when all of these hold:

* **The module has no numeric result.** Each derived rule is a yes/no rule or a text.
* **The formulas use it as a limit.** Derived yes/no rules compare it with one fact or
  result (``<``, ``<=``, ``>`` or ``>=``). No rule uses it in another way, and a rule
  that holds it has no arithmetic and no call.
* **The text states it as a limit of time.** The number of each version stands with its
  unit behind "within", "at least", "more than" and the like, or in a form such as
  "10-day notice period". The number has no other use with a unit of time.
* **The text does not apply it.** The number is not what something is increased,
  reduced or extended by or to, also not behind "at least", and is not itself replaced.
  The text of the parameter states no sum of money and no percentage, and has no
  "substitute", "in lieu of" or "instead of".

Money, sizes, ages, rates and every other form stay with the check.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_YES_NO = frozenset({"bool", "boolean", "judgment"})
_TEXT = frozenset({"string", "text", "enum", "date"})
_COUNTS = frozenset({"count", "integer", "decimal", "number"})

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_STRING = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"")
_COMMENT = re.compile(r"(?:^|(?<=\s))#[^\n]*", re.MULTILINE)
_ARITHMETIC_OR_CALL = re.compile(rf"[-+*/%]|(?!(?:and|or|not|if|else)\b)\b{_NAME}\s*\(")
# A comparison ends at a parenthesis, at "and", "or", "not" and ":", or at the end.
_LEFT_END = r"(?:^|\(|\b(?:and|or|not|if|else)\b|:)\s*"
_RIGHT_END = r"(?=\s*(?:$|\)|:|\b(?:and|or|else)\b))"

_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()

_TIME = r"(?:(?:calendar|working|business)[\s-]+)?(?:hour|day|week|month|year)s?\b"
_THAN = r"(?:(?:no|not)\s+)?(?:more|less|fewer|later|longer)\s+than"
_WITHIN = r"\bwithin\s+(?:the\s+|a\s+)?"
_LIMIT = rf"(?:at\s+least|at\s+most|{_THAN})\s+(?:once\s+every\s+)?"
_PERIOD = r"[\s-]+(?:[a-z]+\s+){0,2}(?:period|notice|deadline)\b"

_CHANGE = (
    r"\b(?:increas|decreas|replac|reduc|reduct|rais|lower|capp|cut|adjust|multipl|"
    r"chang|add|subtract|deduct|exten|short|higher)[a-z]*\b"
)
_SENTENCE = r"[^.;:]"
# Words that start a new phrase: behind them the number is no amount of the change.
_NEW_PHRASE = r"(?:within|during|before|after|if|when|that|who|be|been)\b"
_BY_OR_TO = (
    r"(?:by|(?<!due\s)to|at(?!\s+(?:least|most))|with|from|for|plus|minus|times)"
)
_APPLIED_BEFORE = re.compile(
    rf"{_CHANGE}{_SENTENCE}*?\b{_BY_OR_TO}\s+(?:(?!{_NEW_PHRASE})[\w$,'’()-]+\s+){{0,8}}$"
    rf"|{_CHANGE}(?:\s+in(?:\s+\w+){{1,5}}?)?\s+(?:of|is|are|(?:must|shall|may|will|can)\s+"
    rf"(?:not\s+)?be)\s+(?:(?!{_NEW_PHRASE})\w+\s+){{0,6}}$"
    rf"|{_CHANGE}\s+$"
    rf"|\b(?:by|to|of)\s+within\s+(?:\w+\s+)?$",
    re.IGNORECASE,
)
_APPLIED_BEHIND = re.compile(
    r"(?:(?!\b(?:if|when|but|who|that|because)\b)[^.;:]){0,80}?\b(?:"
    r"(?:is|are|was|were|be|been|being)\s+(?:[a-z]+\s+){0,2}(?:increased|decreased|"
    r"replaced|reduced|raised|lowered|added|subtracted|deducted|extended|shortened|"
    r"changed|adjusted|cut)|(?:increases?|decreases?|rises?|changes?|extends?|falls?)\s+"
    r"(?:to|by|from))\b",
    re.IGNORECASE,
)
_OTHER_AMOUNT = re.compile(
    r"[$£€%]|\b(?:dollars?|cents?|percent|per\s+cent|percentage|substitut[a-z]*|"
    r"in\s+lieu\s+of|instead\s+of)\b",
    re.IGNORECASE,
)


def _is_a(rule: Mapping[str, Any], kind: str) -> bool:
    return str(rule.get("kind") or "").strip().lower() == kind


def _dtype(rule: Mapping[str, Any]) -> str:
    return str(rule.get("dtype") or "").strip().lower()


def _formulas(rule: Mapping[str, Any]) -> list[str]:
    versions = rule.get("versions")
    if not isinstance(versions, list):
        return []
    texts = [
        str(item.get("formula", "")) for item in versions if isinstance(item, dict)
    ]
    return [
        " ".join(_COMMENT.sub(" ", _STRING.sub(" '' ", text)).split()) for text in texts
    ]


def _numbers(rule: Mapping[str, Any]) -> list[str] | None:
    """The number of each version, or None when a version is not one plain number."""

    versions = rule.get("versions")
    if not isinstance(versions, list) or not versions:
        return None
    numbers = [
        str(item.get("formula", "")).strip() if isinstance(item, dict) else ""
        for item in versions
    ]
    if all(re.fullmatch(r"\d{1,6}(?:\.\d{1,6})?", number) for number in numbers):
        return numbers
    return None


def _written(number: str) -> str:
    """A pattern for ``number`` as a text writes it, with a repeat in parentheses."""

    whole, _, part = number.partition(".")
    part = part.rstrip("0")
    value = int(whole)
    forms = [rf"(?:{value:,}|{value})" + (rf"\.{part}0*" if part else "")]
    if not part and value < 20:
        forms.append(_UNITS[value])
    elif not part and value < 100:
        tens, ones = _TENS[value // 10 - 2], value % 10
        forms.append(tens + (rf"[\s-]{_UNITS[ones]}" if ones else ""))
    either = f"(?:{'|'.join(forms)})"
    return rf"(?<![\w.,/$-]){either}(?!\w|[.,/]\d)(?:\s*\({either}\))?"


def _is_stated_as_a_limit(number: str, text: str) -> bool:
    """Whether the text states ``number`` as a limit of time, and in no other way."""

    found = False
    for match in re.finditer(_written(number), text, re.IGNORECASE):
        # Only the sentence counts; a sentence longer than this is not read.
        before = re.split(
            r"[.;:]\s", text[max(0, match.start() - 600) : match.start()]
        )[-1]
        behind = text[match.end() : match.end() + 200]
        if len(before) == 600 or _APPLIED_BEFORE.search(before):
            return False
        with_unit = re.match(rf"[\s-]+{_TIME}", behind, re.IGNORECASE)
        if with_unit is None:
            # "before month 2"
            found = found or bool(
                re.search(r"\bbefore\s+month\s+$", before, re.IGNORECASE)
            )
            continue
        rest = behind[with_unit.end() :]
        if _APPLIED_BEHIND.match(rest) or not (
            re.search(rf"{_WITHIN}$|\b{_LIMIT}$", before, re.IGNORECASE)
            or re.match(_PERIOD, rest, re.IGNORECASE)
            and re.search(
                r"(?:^|,\s+|\b(?:a|an|the|this|that|any)\s+)$", before, re.IGNORECASE
            )
        ):
            return False
        found = True
    return found


def _is_only_compared(name: str, rules: Sequence[Mapping[str, Any]]) -> bool:
    """Whether each use of ``name`` is one side of a comparison in a yes/no rule."""

    # Two parameters or truth values beside each other decide nothing about a case.
    fixed = [
        re.escape(str(rule.get("name"))) for rule in rules if _is_a(rule, "parameter")
    ]
    fact = rf"(?!(?:{'|'.join([*fixed, 'true', 'false'])})\b){_NAME}"
    compared = re.compile(
        rf"{_LEFT_END}{fact}\s*(?:<=|>=|<|>)\s*{name}\b{_RIGHT_END}"
        rf"|{_LEFT_END}{name}\s*(?:<=|>=|<|>)\s*{fact}{_RIGHT_END}"
    )
    uses = 0
    for rule in rules:
        for formula in _formulas(rule):
            here = len(re.findall(rf"(?<!\w){name}(?!\w)", formula))
            if not here:
                continue
            if (
                not _is_a(rule, "derived")
                or _dtype(rule) not in _YES_NO
                or _ARITHMETIC_OR_CALL.search(formula)
                or len(compared.findall(formula)) != here
            ):
                return False
            uses += here
    return uses > 0


def time_limits(
    texts: Mapping[str, Sequence[str]], rules: Sequence[Mapping[str, Any]]
) -> frozenset[str]:
    """The parameters of ``texts`` that the text and the formulas use as a time limit.

    ``texts`` holds the source texts of each parameter in question by its name, and
    ``rules`` are all rules of the module.
    """

    if any(
        _is_a(rule, "derived") and _dtype(rule) not in _YES_NO | _TEXT for rule in rules
    ):
        return frozenset()
    parameters = {
        str(rule.get("name") or "").strip(): rule
        for rule in rules
        if _is_a(rule, "parameter")
    }
    limits = set()
    for name, parts in texts.items():
        # Two texts are never read as one sentence.
        joined = " ; ".join(" ".join(part.split()) for part in parts)
        rule = parameters.get(name, {})
        numbers = _numbers(rule)
        if (
            _dtype(rule) in _COUNTS
            and not str(rule.get("unit") or "").strip()
            and numbers
            and re.fullmatch(_NAME, name)
            and not _OTHER_AMOUNT.search(joined)
            and all(_is_stated_as_a_limit(number, joined) for number in numbers)
            and _is_only_compared(name, rules)
        ):
            limits.add(name)
    return frozenset(limits)
