"""Tell a time limit of a decision from an amount that changes a result.

The modifier check looks for a parameter whose source speaks of an increase, a
decrease or a replacement, and asks for a numeric result that applies it. In "issue the
increased benefits within 10 days of the report" the 10 changes nothing: it is a
deadline, and the rule that states it is a decision.

``deadlines`` names a parameter only when all of these hold:

* **The parameter is a plain count.** It has no unit, and each version is one number.
* **The module has only decisions and texts.** Each derived rule is a yes/no rule or a
  text.
* **The formulas use it as a limit.** Derived yes/no rules compare it with one fact or
  result (``<``, ``<=``, ``>`` or ``>=``). No rule uses it in another way, and a rule
  that holds it has no arithmetic and no call.
* **The text has the number of each version in one of two phrases** that say when
  something happens: "within 10 days of" (or "after", "from", "following", "before"),
  not directly behind "to", "of", "than" or "from", and "issued at least 10 days
  before" or "issued no later than 10 days after" (also "sent", "given", "mailed",
  "filed" and so on). "Provided at least 3 months after" can be a length of time, so
  it is no such phrase.
* **No other rule has the same name.**
* **The number has no other place** in the texts of the parameter, but for a bare
  "within 10 days". It is read in digits, also in "5-10" and "20/10", and up to
  ninety-nine as a word.

``_ANOTHER_READING`` lists words that a text must not hold, because they can state
another amount, a sum that the time measures ("based on", "wages earned within"), a
wording that is struck or replaced, or an example. The list can only keep a finding.
Every other form stays with the check.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_YES_NO = frozenset({"bool", "boolean", "judgment"})
_TEXT = frozenset({"string", "text", "enum"})
_COUNTS = frozenset({"count", "integer", "decimal", "number"})

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_STRING = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"")
_COMMENT = re.compile(r"(?:^|(?<=\s))#[^\n]*", re.MULTILINE)
_ARITHMETIC_OR_CALL = re.compile(rf"[-+*/%]|(?!(?:and|or|not|if|else)\b)\b{_NAME}\s*\(")
# A comparison ends at a parenthesis, at "and", "or", "else" and ":", or at the end.
_LEFT_END = r"(?:^|\(|\b(?:and|or|not|if|else)\b|:)\s*"
_RIGHT_END = r"(?=\s*(?:$|\)|:|\b(?:and|or|else)\b))"

_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_ORDINALS = (
    "zeroth first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
    "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()

_TIME = r"(?:(?:calendar|working|business)[\s-]+)?(?:hour|day|week|month|year)s?"
_BEFORE_WITHIN = r"(?<!\bto\s)(?<!\bof\s)(?<!\bthan\s)(?<!\bfrom\s)\bwithin\s+$"
_ISSUED = r"\b(?:issued|sent|given|mailed|provided|filed|received|submitted)\s+"
_AT_LEAST = _ISSUED + r"(?:at\s+least|(?:no|not)\s+(?:less|fewer)\s+than)\s+$"
_NO_LATER = _ISSUED + r"(?:no|not)\s+later\s+than\s+$"
# What stands before the number and what stands behind it.
_PHRASES = (
    (_BEFORE_WITHIN, rf"[\s-]+{_TIME}\s+(?:of|after|from|following)\s"),
    (_AT_LEAST, rf"[\s-]+{_TIME}\s+(?:before|prior\s+to)\s"),
    (_NO_LATER, rf"[\s-]+{_TIME}\s+(?:before|after|prior\s+to|from)\s"),
)
_BARE = (_BEFORE_WITHIN, rf"[\s-]+{_TIME}\b")
_CHANGED = r"(?:increas|decreas|reduc|replac|extend|chang|rais|lower)"
_RULE = (
    r"(?:requirements?|rules?|provisions?|polic(?:y|ies)|deadlines?|periods?|limits?|"
    r"times?|timeframes?)"
)
# Verbs of a sum. "Paid within 10 days" is a deadline where the text says "is paid" or
# "must be paid", but not in "wages paid", "costs that are paid" or "a cost if it is paid".
_EARNED = r"(?:earned|incurred|lost|recovered|transferred|withheld)"
_PAID = r"(?:paid|made|received|due|owed|spent)"
_ANOTHER_READING = re.compile(
    # Another amount, or a sum that the number helps to measure.
    r"[$£€¢%]|\b(?:dollars?|cents?|usd|percent|per\s+cent(?:um)?|percentage|half|"
    r"third|quarter|twice|double|times|multipl[a-z]*|[a-z]+fold)\b|\d/\d"
    rf"|\b{_CHANGED}[a-z]*\s+(?:\w+\s+){{0,6}}by\b|\b(?:equal|averag|includ)[a-z]*\b"
    r"|\b(?:sum|total|value|cover|based\s+on|comput[a-z]*|calculat[a-z]*)\b"
    rf"|\b{_EARNED}\b[^.;]{{0,80}}\bwithin\b"
    rf"|(?<!\bis\s)(?<!\bbe\s)\b{_PAID}\b[^.;]{{0,80}}\bwithin\b"
    rf"|\b(?:that|which|if\s+it)\s+(?:is|be)\s+{_PAID}\b[^.;]{{0,80}}\bwithin\b"
    rf"|\b{_PAID}\b[^.;]{{0,80}}\bwithin\b[^.;]{{0,40}}\bbefore\b"
    # A quotation, or a wording that is replaced or no longer in force.
    r"|[\"“”‘]|``|(?:^|\s)'(?=\w)|\bsubstitut[a-z]*\b"
    r"|\b(?:rather\s+than|instead\s+of|in\s+(?:lieu|place)\s+of)\b"
    r"|\b(?:formerly|previously|no\s+longer|used\s+to|had\s+to|(?:was|were)\s+within)\b"
    r"|\b(?:delet|repeal|rescind|rescission|strik|struck|abolish|current|supersed)[a-z]*\b"
    rf"|\b(?:{_CHANGED}|remov|eliminat|suspend)[a-z]*\s+(?:the|a|any)\s+{_RULE}\b"
    rf"|\b(?:prior|previous|old|former)\s+{_RULE}\b"
    rf"|\bwithin\b[^.;]{{0,120}}\b(?:is|are|was|were|been|be)\s+{_CHANGED}[a-z]*\b"
    rf"|\bwithin\b[^.;]{{0,120}}\b{_CHANGED}[a-z]*\s+to\b|\b(?:waiv|end)ed\b"
    r"|\b(?:old|new)\s*:"
    # An example.
    r"|\bexamples?\b|\bfor\s+instance\b|\be\.g\.|\b(?:mr|mrs|ms)\b",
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
    """A pattern for ``number`` as a text writes it, also as an ordinal."""

    whole, _, part = number.partition(".")
    part = part.rstrip("0")
    value = int(whole)
    digits = rf"(?:{value:,}|{value})"
    forms = [digits + (rf"\.{part}0*" if part else r"(?:\.0+|st|nd|rd|th)?")]
    if not part and value < 20:
        forms += [_UNITS[value], _ORDINALS[value]]
    elif not part and value < 100:
        tens, ones = _TENS[value // 10 - 2], value % 10
        forms += (
            [rf"{tens}[\s-]{_UNITS[ones]}", rf"{tens}[\s-]{_ORDINALS[ones]}"]
            if ones
            else [tens, f"{tens[:-1]}ieth"]
        )
    either = f"(?:{'|'.join(forms)})"
    return rf"(?<![\w.,/$-]){either}(?!\w|[.,/]\d)(?:\s*\({either}\))?"


def _is_a_deadline(number: str, text: str) -> bool:
    """Whether ``number`` stands in a phrase, and nowhere else but in a bare one."""

    if re.search(rf"(?<![-–/\d])\d+[-–/]{number}(?![-–/\d])", text):
        return False
    found = False
    for match in re.finditer(_written(number), text, re.IGNORECASE):
        before = text[max(0, match.start() - 60) : match.start()]
        behind = text[match.end() : match.end() + 80]
        if any(
            re.search(start, before, re.IGNORECASE)
            and re.match(end, behind, re.IGNORECASE)
            for start, end in _PHRASES
        ):
            found = True
        elif not (
            re.search(_BARE[0], before, re.IGNORECASE)
            and re.match(_BARE[1], behind, re.IGNORECASE)
        ):
            return False
    return found


def _is_only_compared(name: str, rules: Sequence[Mapping[str, Any]]) -> bool:
    """Whether each use of ``name`` is one side of a comparison in a yes/no rule."""

    # Two parameters or truth values beside each other decide nothing about a case.
    fixed = [
        re.escape(str(rule.get("name"))) for rule in rules if _is_a(rule, "parameter")
    ]
    fact = rf"(?!(?:{'|'.join([*fixed, '(?i:true|false)'])})\b){_NAME}"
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


def deadlines(
    texts: Mapping[str, Sequence[str]], rules: Sequence[Mapping[str, Any]]
) -> frozenset[str]:
    """The parameters of ``texts`` that the text and the formulas use as a time limit.

    ``texts`` holds the source texts of each parameter in question by its name, and
    ``rules`` are all rules of the module.
    """

    for rule in rules:
        if _is_a(rule, "derived") and _dtype(rule) not in _YES_NO | _TEXT:
            return frozenset()
    parameters = {
        str(rule.get("name") or "").strip(): rule
        for rule in rules
        if _is_a(rule, "parameter")
    }
    names = [str(rule.get("name") or "").strip() for rule in rules]
    limits = set()
    for name, parts in texts.items():
        # Two texts are never read as one phrase.
        joined = " ; ".join(" ".join(part.split()) for part in parts)
        rule = parameters.get(name, {})
        numbers = _numbers(rule)
        if (
            _dtype(rule) in _COUNTS
            and not str(rule.get("unit") or "").strip()
            and numbers
            and re.fullmatch(_NAME, name)
            and names.count(name) == 1
            and not _ANOTHER_READING.search(joined)
            and all(_is_a_deadline(number, joined) for number in numbers)
            and _is_only_compared(name, rules)
        ):
            limits.add(name)
    return frozenset(limits)
