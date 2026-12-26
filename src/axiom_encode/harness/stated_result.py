"""The result that a clause prints, in one of six closed forms.

============  =========================================  =====================
Form          The clause prints                          The formula must be
============  =========================================  =====================
rate          ``is 3 percent of such income``            ``income * rate``
flat          ``is $40``                                 ``flat``
excess        ``is $40 plus 3 percent of the amount of   ``flat + rate *
              income above $5,000``                      (income - edge)``
quotient      ``the yearly dues, divided by 4; minus     ``dues / 4 - 6 *
              $6 for each helper``                       helpers``
bare amount   ``shall be the unpaid balance of dues``    ``balance``
============  =========================================  =====================

The sixth is the minimum, ``if amount < minimum: minimum else: amount``: its clause
prints a flat amount, and the amount itself is the result on the edge.

A clause that states anything else, before, inside or after the form, has no form
here. Nothing is guessed.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_MONEY = rf"\$({_NUMBER})"
_PERCENT = rf"({_NUMBER})\s*(?:percent|per\s+centum|%)"
_ITEM = r"(?:\(\w{1,5}\)\s*)?"
_OPERATION = (
    r"\b(?:plus|minus|less(?!\s+than)|times|twice|thrice|double|half|halves|thirds?"
    r"|multipl\w+|divid\w+|product|quotient|sum|difference|ratio|reduc\w+|increas\w+"
    r"|decreas\w+|add\w*|subtract\w*|deduct\w*|round\w*|nearest|(?:greater|least|lower)"
    r"\s+of|greatest|lesser|larger|largest|smaller|smallest|higher|highest|lowest)\b"
    r"|percent|per\s+centum|%"
)
# What an amount's words may not hold: a number, a second amount, or a limit.
_BEYOND = (
    rf"{_OPERATION}|[$\d;]|\b(?:over|above|beyond|excess|exceed\w*"
    r"|limit\w*|capped|up\s+to|not|except\w*|unless)\b"
)
_RESULT = (
    rf"(?P<before>.*)\b(?:is|are|equals?|equal\s+to|shall\s+(?:be|equal))"
    rf"\s*(?:[—–]\s*)?{_ITEM}"
)
_CLOSE = r"\s*[.;,]?(?:\s*(?:and|or))?\s*"
_FORMS = {
    kind: re.compile(_RESULT + form + _CLOSE, re.IGNORECASE | re.DOTALL)
    for kind, form in {
        "rate": rf"{_PERCENT}\s+of\s+(?P<words>.+?)",
        "flat": _MONEY,
        "excess": (
            rf"{_MONEY},?\s+plus\s+{_PERCENT}\s+of\s+(?:the\s+excess\s+(?:of\s+)?)?"
            rf"(?P<words>.*?)\s*\b(?:in\s+excess\s+of|above|over|exceeding)\s+{_MONEY}"
        ),
        "quotient": (
            rf"(?P<words>[^;]+?),?\s+divided\s+by\s+({_NUMBER})[;,]?\s+minus\s+{_ITEM}"
            rf"{_MONEY}\s+for\s+each\s+(?P<each>[a-z]+)(?P<rest>[^;.()]*)"
            r"(?:\((?P<aside>[^()]*)\))?"
        ),
        "bare": r"(?P<words>(?:the|such)\s.+?)",
    }.items()
}


@dataclass(frozen=True)
class StatedResult:
    kind: str
    numbers: tuple[float, ...]
    words: str = ""
    each: str = ""

    def amount(
        self,
        expression: ast.expr,
        constant: Callable[[ast.expr], float | None],
        named: Callable[[str, str], bool],
        counts: Callable[[str, str], bool],
    ) -> str | None:
        """The formula's one amount ("" for a flat result), or None if it differs.

        ``named(name, words)`` says whether an amount's name fits the printed words,
        ``counts(name, noun)`` whether a name is a count of that noun.
        """

        def number(node: ast.expr, printed: float) -> bool:
            value = constant(node)
            return value is not None and math.isclose(value, printed, rel_tol=1e-9)

        def name(node: ast.expr) -> str | None:
            plain = isinstance(node, ast.Name) and constant(node) is None
            return node.id if plain else None

        def pair(node: ast.expr, kind: type[ast.operator]) -> list[tuple]:
            if not isinstance(node, ast.BinOp) or not isinstance(node.op, kind):
                return []
            sides = [(node.left, node.right)]
            return sides + ([sides[0][::-1]] if kind in (ast.Add, ast.Mult) else [])

        if self.kind == "flat":
            return "" if number(expression, *self.numbers) else None
        if self.kind == "rate":
            for rate, amount in pair(expression, ast.Mult):
                if number(rate, *self.numbers):
                    return name(amount)
        elif self.kind == "excess":
            flat, percent, edge = self.numbers
            for first, second in pair(expression, ast.Add):
                for rate, above in (
                    pair(second, ast.Mult) if number(first, flat) else ()
                ):
                    for amount, limit in pair(above, ast.Sub):
                        if number(rate, percent) and number(limit, edge):
                            return name(amount)
        elif self.kind == "quotient":
            divisor, each = self.numbers
            for quotient, minus in pair(expression, ast.Sub):
                for amount, by in pair(quotient, ast.Div):
                    for money, count in pair(minus, ast.Mult):
                        whole, counted = name(amount), name(count)
                        if (
                            number(by, divisor)
                            and number(money, each)
                            and whole
                            and named(whole, self.words)
                            and counted
                            and counts(counted, self.each)
                        ):
                            return whole
        elif self.kind == "edge":
            return name(expression)
        elif self.kind == "bare":
            bare = name(expression)
            return bare if bare and named(bare, self.words) else None
        return None


def stated_result(source: str, start: int, end: int) -> StatedResult | None:
    """The form of the clause at ``source[start:end]``, if it is one of the six."""

    # A clause cut at "divided by 4;" goes on after the cut.
    if re.match(rf"\s*(?:and\s+)?{_ITEM}(?:{_OPERATION})", source[end:], re.IGNORECASE):
        stop = re.compile(r"\.(?=\s|$)|\n").search(source, end)
        end = stop.end() if stop else len(source)
    text = source[start:end].strip()
    opening = re.split(r"\n|\.\s", source[:start])[-1].split("—")[0]
    for kind, form in _FORMS.items():
        found = form.fullmatch(text)
        if found is None:
            continue
        parts = found.groupdict()
        other = f"{opening}\n{found['before']}\n{parts.get('rest') or ''}"
        aside = parts.get("aside") or ""
        if re.search(_OPERATION, other, re.IGNORECASE) or re.search(
            _BEYOND, f"{parts.get('words') or ''}\n{aside}", re.IGNORECASE
        ):
            continue
        named = set(form.groupindex.values())
        numbers = [
            float(value.replace(",", ""))
            for index, value in enumerate(found.groups(), 1)
            if index not in named
        ]
        if kind in ("rate", "excess"):
            numbers[-1 if kind == "rate" else 1] /= 100
        return StatedResult(
            kind, tuple(numbers), parts.get("words") or "", parts.get("each") or ""
        )
    return None


def clauses(source: str) -> Iterable[tuple[int, int]]:
    """The places of the pieces between dashes, semicolons and full stops."""

    start = 0
    for stop in re.finditer(r"—|;|\n|\.(?=\s|$)|$", source):
        if source[start : stop.end()].strip():
            yield start, stop.end()
        start = stop.end()


def shared_words(name: str, words: str) -> int:
    """How many words of a name stand among the printed words, plurals alike."""

    def plain(text: str) -> set[str]:
        found = re.findall(r"[a-z]{3,}", text.lower())
        return {w.removesuffix("s") for w in found} - {"the", "and", "for", "all"}

    return len(plain(name.replace("_", " ")) & plain(words))
