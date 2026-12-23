"""Compare a formula with the one product that a clause of the source prints.

The formula check asks which operations and which numbers a formula has. It
doesn't see a factor used twice, or a day added to a number of days. A formula
that needs the engine's count of rows must therefore be the printed product
itself, such as "yearly amount × counted days ÷ 365". The factors of a product
can change places, so none of them can stand in the wrong one.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Collection, Mapping
from decimal import Decimal
from typing import Any

_SIGN = re.compile(
    r"(?P<times>[×*·]|\b(?:times|multiplied\s+by)\b)|[÷/]|\bdivided\s+by\b",
    re.IGNORECASE,
)
_BRACKET = re.compile(r"(?P<divides>(?:[÷/]|\bdivided\s+by)\s*)?[()]", re.IGNORECASE)
# Where the words around the product end. A point or comma in a number is no end.
_STOP = re.compile(r"[:;=—\n]|[.,](?=\s|$)")
# The words that lead in to the product, as in "The credit is $50 multiplied by".
_LEAD_IN = re.compile(
    rf"{_STOP.pattern}|\b(?:is|are|be|equals?|equal\s+to)\s", re.IGNORECASE
)
_NUMBER = re.compile(r"[$£€]?\s*(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*(%?)")
_WORD = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*['’]?"
_WORDS = re.compile(rf"{_WORD}(?:\s+{_WORD})*")

# Factors in words or names, factors in numbers, and numbers divided by.
_Product = tuple[Counter[str], Counter[Decimal], Counter[Decimal]]


def _printed_product(text: str) -> _Product | None:
    """Read the product, or nothing if the clause states any other operation."""
    from . import source_completeness as sc

    # Brackets change nothing in a product, unless one follows a division.
    divided_bracket = any(bracket["divides"] for bracket in _BRACKET.finditer(text))
    text = _BRACKET.sub(" ", text)
    signs = list(_SIGN.finditer(text))
    rest = _SIGN.sub(";", text)
    if (
        divided_bracket
        or not signs
        or sc._formula_operation_kinds(rest)
        or sc._UNREAD_OPERATION.search(rest)
    ):
        return None
    operands = [
        _LEAD_IN.split(text[: signs[0].start()].rstrip())[-1],
        *(text[a.end() : b.start()] for a, b in zip(signs, signs[1:])),
        _STOP.split(text[signs[-1].end() :].lstrip(), maxsplit=1)[0],
    ]
    words, times, over = Counter(), Counter(), Counter()
    for index, operand in enumerate(operands):
        divides = index > 0 and signs[index - 1]["times"] is None
        operand = re.sub(r"\s+(?:and|then)$", "", " ".join(operand.split()))
        if number := _NUMBER.fullmatch(operand):
            value = Decimal(number[1].replace(",", ""))
            (over if divides else times)[value / 100 if number[2] else value] += 1
        elif (
            not divides
            and _WORDS.fullmatch(operand)
            and not {"and", "or"} & set(operand.casefold().split())
        ):
            words[operand.casefold()] += 1
        else:
            return None
    return words, times, over


def _formula_product(
    leaf: str, constants: Mapping[str, Any], printed: Collection[Decimal]
) -> _Product | None:
    """Read a formula that only multiplies, and divides by numbers alone.

    A named constant is a number if the clause prints its value, else a factor.
    """
    from . import source_completeness as sc

    try:
        pending = [(ast.parse(leaf.strip(), mode="eval").body, False)]
    except (SyntaxError, ValueError):
        return None
    names, times, over = Counter(), Counter(), Counter()
    while pending:
        node, divides = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            pending.append((node.left, divides))
            pending.append((node.right, divides != isinstance(node.op, ast.Div)))
            continue
        name = node.id if isinstance(node, ast.Name) else None
        number = sc._rulespec_runtime_decimal(
            constants.get(name) if name else getattr(node, "value", None)
        )
        if number is not None and (name is None or number in printed):
            (over if divides else times)[number] += 1
        elif name and not divides:
            names[name] += 1
        else:
            return None
    return names, times, over


def is_printed_product(
    text: str, leaf: str, *, constants: Mapping[str, Any], counts: Collection[str]
) -> bool:
    """Whether the formula is the clause's product, with a count as a factor."""
    printed = _printed_product(text)
    if printed is None:
        return False
    words, times, over = printed
    formula = _formula_product(leaf, constants, {*times, *over})
    return (
        formula is not None
        and formula[1:] == (times, over)
        and sorted(formula[0].values()) == sorted(words.values())
        and not formula[0].keys().isdisjoint(counts)
    )
