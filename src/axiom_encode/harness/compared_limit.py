"""Tell a limit that a yes/no rule compares from an amount that changes a result.

The modifier check looks for a parameter whose source speaks of an increase, a
decrease or a replacement, and asks for a numeric result that applies it. Some such
parameters are no amount of change: in "issue the increased benefits within 10 days" the
10 is a limit, and the rule that states it is a decision.

``compared_limits`` names a parameter only when all of these hold:

* **The formulas use it as a limit.** A yes/no rule compares it with one fact or result (``<``,
  ``<=``, ``>`` or ``>=``), and no formula of the module uses it in another way.
* **The text states it as a limit.** The number of each version stands behind a word such
  as "within" or "at least", before "or more", or in "10-day period".
* **The text does not apply it.** The number is nowhere what an amount changes by or to
  ("increased by $50", "substituting $750 for $600"), and is not itself replaced.
* **No numeric result of the same kind is there.** Next to a money result a money
  parameter stays with the check, and next to a count a count.

Anything that is not read leaves the parameter with the check.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_YES_NO = frozenset({"bool", "boolean", "judgment"})
_COUNTS = frozenset({"count", "integer", "decimal", "number"})
_TEXT = frozenset({"string", "text", "enum", "date"})

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_STRING = re.compile(r"'[^'\n]*'|\"[^\"\n]*\"")
_COMMENT = re.compile(r"#[^\n]*")
# A comparison ends at a parenthesis, at "and", "or", "not" and ":", or at the end.
_LEFT_END = r"(?:^|\(|\b(?:and|or|not|if|else)\b|:)\s*"
_RIGHT_END = r"(?=\s*(?:$|\)|:|\b(?:and|or|else)\b))"

_UNITS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()

_TIME = r"(?:hour|day|week|month|year)s?"
_LIMIT_BEFORE = (
    r"\b(?:within|at\s+least|at\s+most|(?:more|less|fewer|greater|longer|later|older|"
    r"younger)\s+than|exceed(?:s|ing)?|before|over|under)\s+"
    r"(?:(?:a|an|the|age|month|once\s+every)\s+)?"
)
_LIMIT_BEHIND = (
    rf"\)?\s+(?:{_TIME}\s+|dollars\s+)?or\s+(?:more|less|fewer|older|younger|longer|later)\b"
    rf"|[\s-]+(?:calendar[\s-]+|working[\s-]+|business[\s-]+)?{_TIME}['’]?\s+"
    r"(?:[a-z]+\s+){0,3}(?:period|notice|limit|deadline)\b"
)
_CHANGE = (
    r"(?:substitut|increas|decreas|replac|reduc|rais|lower|capp|cut|adjust|multipl|"
    r"chang|add|subtract|deduct|disregard|exten)[a-z]*"
)
_SAME_CLAUSE = r"[^.;:()]"
_FILLER = r"(?:(?:an?|the|additional|amount\s+of|exactly|only)\s+)*"
_APPLIED_BEFORE = (
    rf"\b(?:{_CHANGE}\b(?:{_SAME_CLAUSE}{{0,80}}?\s(?:by|to|at|with|from|for))?|"
    rf"in\s+lieu\s+of|instead\s+of|higher\s+amount\s+of|plus|minus|times)\s+{_FILLER}"
)
_APPLIED_BEHIND = (
    rf"{_SAME_CLAUSE}{{0,60}}?\b(?:is|are|was|were|be|been|being)\s+(?:[a-z]+ly\s+)?"
    r"(?:substituted|increased|decreased|replaced|reduced|raised|lowered|added|"
    r"subtracted|deducted|disregarded|extended|changed)\b"
    r"|\s*(?:%|percent\b|per\s+cent)"
)


def _kind(rule: Mapping[str, Any]) -> str | None:
    """``money``, ``count`` or ``yes/no``; None for a rate or an undeclared kind."""

    dtype = str(rule.get("dtype") or "").strip().lower()
    if dtype in _YES_NO:
        return "yes/no"
    if dtype in _TEXT:
        return "text"
    if dtype == "money":
        return "money"
    if dtype in _COUNTS and not str(rule.get("unit") or "").strip():
        return "count"
    return None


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
    if all(re.fullmatch(r"\d+(?:\.\d+)?", number) for number in numbers):
        return numbers
    return None


def _written(number: str) -> str:
    """A pattern for ``number`` as a text writes it."""

    whole, _, part = number.partition(".")
    part = part.rstrip("0")
    value = int(whole)
    digits = "|".join({re.escape(f"{value:,}"), str(value)})
    forms = [rf"\$?\s?(?:{digits})" + (rf"\.{part}0*" if part else r"(?:\.0+)?")]
    if not part and value < 20:
        forms.append(_UNITS[value])
    elif not part and value < 100:
        tens, ones = _TENS[value // 10 - 2], value % 10
        forms.append(tens + (rf"[\s-]{_UNITS[ones]}" if ones else ""))
    # A number of the text is taken whole: neither "10" of "10.5" nor "10" of "110".
    return rf"(?<![\w.,$])(?:{'|'.join(forms)})(?![\w]|[.,]\d)(?:\s*\((?:\$?[\d,.]+|[a-z-]+)\))?"


def _is_stated_as_a_limit(number: str, text: str) -> bool:
    written = _written(number)
    quote = r"[\"“”'‘’]?"
    found = False
    for match in re.finditer(written, text, re.IGNORECASE):
        before = text[max(0, match.start() - 200) : match.start()]
        behind = text[match.end() : match.end() + 200]
        if re.search(rf"{_APPLIED_BEFORE}{quote}$", before, re.IGNORECASE) or re.match(
            rf"{quote}(?:{_APPLIED_BEHIND})", behind, re.IGNORECASE
        ):
            return False
        found = found or bool(
            re.search(rf"{_LIMIT_BEFORE}$", before, re.IGNORECASE)
            or re.match(_LIMIT_BEHIND, behind, re.IGNORECASE)
        )
    return found


def _is_a(rule: Mapping[str, Any], kind: str) -> bool:
    return str(rule.get("kind") or "").strip().lower() == kind


def _is_only_compared(name: str, rules: Sequence[Mapping[str, Any]]) -> bool:
    """Whether each use of ``name`` is one side of a comparison in a yes/no rule."""

    # Two parameters beside each other decide nothing about a case.
    fixed = [
        re.escape(str(rule.get("name"))) for rule in rules if _is_a(rule, "parameter")
    ]
    fact = rf"(?!(?:{'|'.join(fixed)})\b){_NAME}"
    compared = re.compile(
        rf"{_LEFT_END}{fact}\s*(?:<=|>=|<|>)\s*{name}\b{_RIGHT_END}"
        rf"|{_LEFT_END}{name}\s*(?:<=|>=|<|>)\s*{fact}{_RIGHT_END}"
    )
    uses = 0
    for rule in rules:
        for formula in _formulas(rule):
            here = len(re.findall(rf"(?<![\w.#/]){name}(?!\w)", formula))
            if not here:
                continue
            if _kind(rule) != "yes/no" or len(compared.findall(formula)) != here:
                return False
            uses += here
    return uses > 0


def compared_limits(
    texts: Mapping[str, Sequence[str]], rules: Sequence[Mapping[str, Any]]
) -> frozenset[str]:
    """The parameters of ``texts`` that a yes/no rule compares and the text calls a limit.

    ``texts`` holds the source texts of each parameter in question by its name, and
    ``rules`` are all rules of the module.
    """

    parameters = {str(rule.get("name") or "").strip(): rule for rule in rules}
    results = {_kind(rule) for rule in rules if _is_a(rule, "derived")}
    limits = set()
    for name, parts in texts.items():
        # Two texts are never read as one clause.
        joined = " ; ".join(" ".join(part.split()) for part in parts)
        rule = parameters.get(name, {})
        kind, numbers = _kind(rule), _numbers(rule)
        if (
            kind in {"money", "count"}
            and kind not in results
            and None not in results
            and numbers
            and re.fullmatch(_NAME, name)
            and all(_is_stated_as_a_limit(number, joined) for number in numbers)
            and _is_only_compared(name, rules)
        ):
            limits.add(name)
    return frozenset(limits)
