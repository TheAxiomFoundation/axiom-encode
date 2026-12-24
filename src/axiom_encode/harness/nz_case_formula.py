"""Read "(i) one amount; plus (ii) another (divided by 52)" in a list of cases (#3005).

New Zealand ends the paragraphs of a list with a colon, and the formula check ends a
clause at a semicolon or a full stop. So it joins the computation of paragraph (b) with
paragraph (c), and asks the formula of (b) for the numbers of (c). No rule can meet that.
This reads paragraph (b) by itself, but only where it can read all of it.
"""

import ast
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

_LABEL_LINE = re.compile(r"^[^\S\n]*(\d+[A-Z]*|[a-z]{1,4}|[A-Z]{1,2})[^\S\n]*$", re.M)
_ITEMS = "(?: i(?: ii(?: iii)?)?)?"
# "a", its items, "b", its items ... An "i" after "h" can be a letter or an item.
_LIST = re.compile(
    "a" + _ITEMS + "".join(f"(?: {c}{_ITEMS}" for c in "bcdefgh") + ")?" * 7
)
_DIVIDED = re.compile(r"\(divided by ([1-9]\d*)\)")
# "For each child" adds up, so it is no case of its own.
_CASE = re.compile(r"(?:for|if|where|when|in)\b(?!\s+(?:each|every|all|the)\b)", re.I)
_OPENING = re.compile(r"[^.;:\u2014]*\b(?:is|are)(?:\s+as\s+follows)?\s*[:\u2014]")
_ONE_AMOUNT = re.compile(
    r"\b(?:sum|total|aggregate|amounts|formula|calculated|both|all|together|\w+est)\b",
    re.I,
)
_NEGATIVE = re.compile(r"\b(?:not|no|never|neither|nor|without|unless|except)\b", re.I)
_SMALL_WORDS = frozenset(
    "a an and any are as at by for from has have in is of on or that the their this "
    "to under who with year".split()
)


@dataclass(frozen=True)
class CaseFormula:
    """What one paragraph states, at ``start:end`` of the source text."""

    start: int
    end: int
    divisor: int
    # The words that only the divided amount has, and those that only the other has.
    divided: frozenset[str]
    added: frozenset[str]
    # The words of this case that not every case of the list has.
    case: frozenset[str]
    # The lowest number that "1 or more dependent children" allows.
    at_least: int

    def is_formula(self, text: str, value_of: Callable[[ast.expr], Any]) -> bool:
        """Whether a formula is this sum: names, order of the steps and divisor."""

        def names(node: ast.expr, mine: frozenset[str], other: frozenset[str]) -> bool:
            words = _words(node.id) if isinstance(node, ast.Name) else frozenset()
            return len(words & mine) > len(words & other)

        node = ast.parse(text.strip(), mode="eval").body
        return (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Add)
            and any(
                isinstance(quotient, ast.BinOp)
                and isinstance(quotient.op, ast.Div)
                and value_of(quotient.right) == self.divisor
                and names(quotient.left, self.divided, self.added)
                and names(other, self.added, self.divided)
                for other, quotient in (
                    (node.left, node.right),
                    (node.right, node.left),
                )
            )
        )

    def without(self, name: str, value: Any) -> Any:
        """The value of a fact that no longer says that the case applies, if it does."""

        if not _words(name) & self.case:
            return None
        if isinstance(value, bool):
            return False if value else None
        if isinstance(value, int | float) and value >= self.at_least:
            return self.at_least - 1
        return None

    def is_named_by(self, facts: Iterable[str]) -> bool:
        return self.case <= frozenset().union(*map(_words, facts))


def _words(text: str) -> frozenset[str]:
    return frozenset(
        "child" if word == "children" else word.removesuffix("s")
        for word in re.findall(r"[a-z]+|\d+", text.lower())
        if word not in _SMALL_WORDS
    )


def read_case_formula(source_text: str, start: int, end: int) -> CaseFormula | None:
    """Read the paragraph whose item (ii) opens the clause at ``start:end``."""

    lines = list(_LABEL_LINE.finditer(source_text))
    ends = [*(line.start() for line in lines[1:]), len(source_text)]
    labels = [line[1] for line in lines]
    texts = [source_text[a.end() : b].strip() for a, b in zip(lines, ends, strict=True)]
    at = next((i for i, line in enumerate(lines) if line.start() >= start), 0)
    if at < 2 or at + 1 == len(lines) or lines[at + 1].start() >= end:
        return None
    first = max((i for i in range(at) if labels[i] == "a"), default=0)
    letters = _LIST.match(" ".join(labels[first:]))
    if letters is None or (first and not labels[first - 1][0].isdigit()):
        return None
    paragraphs = [
        i
        for i in range(first, first + len(letters.group().split()))
        if labels[i] in "abcdefgh"
    ]
    quotients = _DIVIDED.findall(texts[at])
    if (
        labels[at - 1 : at + 1] != ["i", "ii"]
        or not {at - 2, at + 1} <= {*paragraphs}
        or source_text[start : lines[at].start()].strip() not in {"plus", "and"}
        or not texts[at].endswith(":")
        or len(quotients) != 1
    ):
        return None
    opening = texts[first - 1] if first else source_text[: lines[0].start()].strip()
    phrases = [re.split(r"[,:;\u2014]", texts[i])[0] for i in paragraphs]
    phrase = phrases[paragraphs.index(at - 2)]
    numbers = re.findall(r"\d+", phrase)
    one, other = texts[at - 1].rpartition(";")[0], _DIVIDED.sub(" ", texts[at])
    if (
        not _OPENING.fullmatch(opening)
        or _ONE_AMOUNT.search(opening)
        or not all(map(_CASE.match, phrases))
        or texts[at - 2].rstrip(",\u2014: ") != phrase
        or _NEGATIVE.search(phrase)
        or numbers != re.findall(r"(\d+) or more ", phrase)[:1]
        or not all(map(_is_plain, (opening, one, other)))
    ):
        return None
    case = _words(phrase) - frozenset.intersection(*map(_words, phrases))
    reading = CaseFormula(
        start,
        lines[at].end() + source_text[lines[at].end() : ends[at]].rindex(":") + 1,
        int(quotients[0]),
        _words(other) - _words(one),
        _words(one) - _words(other),
        case - {"more", *numbers},
        int(numbers[0]) if numbers else 1,
    )
    return reading if reading.case else None


def _is_plain(text: str) -> bool:
    """Whether a text names an amount without an operation or a condition."""

    from . import source_completeness as sc

    return not (
        sc._formula_operation_kinds(text)
        or sc._UNREAD_OPERATION.search(text)
        or any(cue.search(text) for cue in sc._MARKED_CLAUSE_OPERATIONS.values())
        or sc._source_exception_or_applicability_matches(text)
    )
