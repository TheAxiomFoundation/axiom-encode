"""Read the formula of one paragraph in a New Zealand list of cases (#3005).

New Zealand ends the paragraphs of a list with a colon. The formula check ends a clause
at a semicolon or a full stop. So it joins a computation at the end of one paragraph with
the paragraphs below it, and asks its formula for their numbers too:

    b
    for a single beneficiary with 1 or more dependent children,—
    i
    the maximum weekly rate of a benefit ...; plus
    ii
    the maximum annual rate of family tax credit (divided by 52) ...:
    c
    for a beneficiary with a partner under the age of 18 years, ...

No formula can meet that. This module reads the paragraph by itself, where it can read all
of it: the list holds cases ("for ...", "if ..."), and the paragraph gives an amount
divided by a number, alone or added to one other amount. A formula counts only if it is
exactly that in a test case of this very paragraph, and only by the facts of the case.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

_LABEL_LINE = re.compile(
    r"^[^\S\n]*([0-9]+[A-Z]*|[a-z]{1,4}|[A-Z]{1,2})[^\S\n]*$", re.MULTILINE
)
_DIVIDED_BY = re.compile(r"\(divided by ([1-9][0-9]*)\)")
_LETTERS = "abcdefgh"  # An "i" after "h" can be a letter or a numeral.
_NUMERALS = ("i", "ii", "iii", "iv", "v")
# "For each child" adds up, so it opens no case of its own.
_CASE = re.compile(
    r"(?:for|if|where|when|in the case of|in any other case)\b"
    r"(?!\s+(?:each|every|all|the\s+purposes?)\b)",
    re.IGNORECASE,
)
# "The base rate is as follows:", and nothing that could make one amount of the cases.
_OPENS_CASES = re.compile(
    r"[^.;:\u2014]*\b(?:is|are|must\s+be)(?:\s+as\s+follows)?\s*[:\u2014]"
)
_ONE_AMOUNT = re.compile(
    r"\b(?:sum|total|aggregate|amounts|formula|calculated|worked\s+out|both|all|each|"
    r"every|together|\w+est|\w+er\s+of)\b",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(r"\b(?:not|no|never|neither|nor|without|unless|except)\b", re.I)
_SMALL_WORDS = frozenset(
    "a an and any are as at by for from has have in is of on or that the their this "
    "to under who with year".split()
)


@dataclass(frozen=True)
class _Part:
    label: str
    label_start: int
    start: int
    end: int


@dataclass(frozen=True)
class CaseFormula:
    """What one paragraph states, at ``start:end`` of the source text."""

    start: int
    end: int
    divisor: int
    # The words that only the divided amount and only the other amount have (none if the
    # quotient stands alone).
    divided: frozenset[str]
    added: frozenset[str]
    # The words of this case that not every case of the list has.
    case: frozenset[str]
    # The lowest number that "1 or more dependent children" allows.
    at_least: int

    def is_formula(self, text: str, value_of: Callable[[ast.expr], Any]) -> bool:
        """Whether a formula is this very quotient, or it plus the other amount."""

        try:
            node = ast.parse(text.strip(), mode="eval").body
        except SyntaxError:
            return False
        if not self.added:
            return self._is_quotient(node, value_of)
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)):
            return False
        return any(
            self._is_quotient(quotient, value_of)
            and _names(other, self.added, self.divided)
            for other, quotient in (
                (node.left, node.right),
                (node.right, node.left),
            )
        )

    def _is_quotient(self, node: ast.expr, value_of: Callable[[ast.expr], Any]) -> bool:
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and value_of(node.right) == self.divisor
            and _names(node.left, self.divided, self.added)
        )

    def holds(self, name: str, value: Any) -> bool:
        """Whether a fact says, by its name and value, that this case applies."""

        if not _words(name) & self.case:
            return False
        if isinstance(value, bool):
            return value
        try:
            return value >= self.at_least
        except TypeError:
            return False

    def is_named_by(self, facts: Iterable[str]) -> bool:
        """Whether the facts name the whole case, such as "single" and "children"."""

        return self.case <= frozenset().union(*map(_words, facts))


def _words(text: str) -> frozenset[str]:
    return frozenset(
        "child" if word == "children" else word.removesuffix("s")
        for word in re.findall(r"[a-z]+|\d+", text.lower())
        if word not in _SMALL_WORDS
    )


def _names(node: ast.expr, mine: frozenset[str], other: frozenset[str]) -> bool:
    if not isinstance(node, ast.Name):
        return False
    words = _words(node.id)
    return len(words & mine) > len(words & other)


def read_case_formula(source_text: str, start: int, end: int) -> CaseFormula | None:
    """Read the paragraph with the one computation of the clause at ``start:end``.

    ``None`` if the clause holds no later paragraph, or anything isn't sure.
    """

    quotients = list(_DIVIDED_BY.finditer(source_text, start, end))
    if len(quotients) != 1:
        return None
    parts = _parts(source_text)
    at = next(i for i, part in enumerate(parts) if quotients[0].start() < part.end)
    found = _list_of_cases(parts, at)
    if found is None:
        return None
    chapeau, cases = found
    number = next(i for i, case in enumerate(cases) if at in case)
    if at != cases[number][-1] or number + 1 == len(cases):
        return None

    def text(index: int) -> str:
        return source_text[parts[index].start : parts[index].end].strip()

    opening = text(chapeau)
    phrases = [re.split(r"[,:;\u2014]", text(case[0]), maxsplit=1)[0] for case in cases]
    computation = text(at)
    if (
        parts[cases[number + 1][0]].label_start >= end
        or not computation.endswith(":")
        or not _OPENS_CASES.fullmatch(opening)
        or _ONE_AMOUNT.search(opening)
        or not _is_plain(opening)
        or not all(_CASE.match(phrase) for phrase in phrases)
        or _NEGATIVE.search(phrases[number])
        or len(numbers := re.findall(r"\d+", phrases[number])) > 1
        or (numbers and f"{numbers[0]} or more " not in phrases[number])
    ):
        return None
    quotient = _DIVIDED_BY.sub(" ", computation)
    if len(cases[number]) == 1:
        # "for a red kite, the yearly levy (divided by 52):"
        quotient = quotient[len(phrases[number]) :]
        other = ""
        piece = max(start, parts[at].label_start)
    elif len(cases[number]) == 3:
        # "for ...,— (i) one amount; plus (ii) the other (divided by 52):"
        other, _, joint = text(cases[number][1]).rpartition(";")
        if (
            text(cases[number][0]).rstrip(" \t\r\n,:\u2014") != phrases[number]
            or joint.strip() not in {"plus", "and"}
            or source_text[start : parts[at].label_start].strip() != joint.strip()
        ):
            return None
        piece = start
    else:
        return None
    if not _is_plain(quotient) or not _is_plain(other):
        return None
    divided, added = _words(quotient), _words(other)
    case = _words(phrases[number]) - frozenset.intersection(*map(_words, phrases))
    reading = CaseFormula(
        piece,
        parts[at].start + len(source_text[parts[at].start : parts[at].end].rstrip()),
        int(quotients[0][1]),
        divided - added,
        added - divided,
        case - {"more", *numbers},
        int(numbers[0]) if numbers else 1,
    )
    if not reading.case or not reading.divided or bool(other) != bool(reading.added):
        return None
    return reading


def _parts(source_text: str) -> list[_Part]:
    """The text cut at each line that holds only a label."""

    labels = list(_LABEL_LINE.finditer(source_text))
    starts = [(("", 0), 0), *(((m[1], m.start(1)), m.end()) for m in labels)]
    ends = [*(m.start() for m in labels), len(source_text)]
    return [
        _Part(label, label_start, start, stop)
        for ((label, label_start), start), stop in zip(starts, ends, strict=True)
    ]


def _list_of_cases(parts: list[_Part], at: int) -> tuple[int, list[list[int]]] | None:
    """The lettered list around a part: its opening words, and the parts of each letter."""

    for first, part in enumerate(parts):
        opening = parts[first - 1].label if first else "-"
        if part.label != "a" or not re.fullmatch(r"(?:[0-9]+[A-Z]*)?", opening):
            continue
        cases = [[first]]
        for index in range(first + 1, len(parts)):
            label, items = parts[index].label, len(cases[-1]) - 1
            if label == dict(enumerate(_NUMERALS)).get(items):
                cases[-1].append(index)
            elif label == dict(enumerate(_LETTERS)).get(len(cases)):
                cases.append([index])
            else:
                break
        if first <= at <= cases[-1][-1]:
            return first - 1, cases
    return None


def _is_plain(text: str) -> bool:
    """Whether a text names amounts without an operation or a condition."""

    from . import source_completeness as sc

    return not (
        sc._formula_operation_kinds(text)
        or sc._UNREAD_OPERATION.search(text)
        or any(cue.search(text) for cue in sc._MARKED_CLAUSE_OPERATIONS.values())
        or sc._source_exception_or_applicability_matches(text)
    )
