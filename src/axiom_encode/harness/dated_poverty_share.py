"""A sentence that takes a percentage of the poverty level and prints a slash date.

A page of Arizona's SNAP manual opens with "200% of the current Federal Poverty Level
(FPL) is used for all of the following: Effective 03/01/2026, the maximum gross
monthly income of ...". The check for a witnessed computation reads the slashes of the
date as a division, so it refused every right draft, and one that divides could pass.

In a sentence of this kind the date asks for nothing now. Otherwise that check only
compares kinds of operation and numbers. It doesn't ask what a percentage is taken of.
A wrong draft that the date kept out must not come in with the right one, so here the
check asks for more:

- The reached formula is the printed rate times an amount whose name says that it is
  the poverty level, with nothing added. It can compare or round that product, and
  divide a yearly level by 12.
- Where a list follows a colon and rules quote the words after the colon, only those
  rules count. A rule for another entry of the list quotes the shared opening too.

Every other sentence with a slash date is read as before.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import Any

# A whole date: "03/01/2026", "1/1/14", "31/03/2026". A longer chain of slashes, a
# decimal part (`0.5/12/2026`) and an amount (`$5/10/25`) are none.
_SLASH_DATE = re.compile(
    r"(?<![\w/.$])(?:(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|1[0-2]))/(?:(?:19|20)\d{2}|\d{2})"
    r"(?![\w/%]|\.\d)"
)
# "200% of the current Federal Poverty Level", "133 percent of FPL".
_POVERTY_SHARE = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:\.\d+)?)\s*(?:%|per\s*cent(?:um)?\b)\s*of\s+"
    r"(?:[a-z]+\s+){0,4}?(?:poverty\b|fpi?[lg]\b)",
    re.IGNORECASE,
)
_NAMES_POVERTY = re.compile(r"poverty|(?:^|_)fpi?[lg](?:_|$)", re.IGNORECASE)
ADVICE = (
    " This sentence takes a percentage of the poverty level. In a rule that quotes "
    "the sentence's own words, after its colon if it has one, multiply that rate by "
    "an amount whose name says that it is the poverty level, such as "
    "`monthly_federal_poverty_level`, and add nothing else."
)


def dated_poverty_shares(text: str) -> frozenset[float]:
    """The rates of the poverty level in a text that also prints a slash date."""

    if _SLASH_DATE.search(text) is None:
        return frozenset()
    return frozenset(
        float(match.group(1)) / 100 for match in _POVERTY_SHARE.finditer(text)
    )


def without_slash_dates(text: str) -> str:
    """Blank each slash date and keep the offsets.

    The blank is no space, so the words around it can't meet a sign beside it.
    """

    return _SLASH_DATE.sub(lambda match: "\0" * len(match.group()), text)


def takes_poverty_shares(
    leaf: str, shares: Collection[float], environment: dict[str, Any]
) -> bool:
    """Whether the reached formula is, compares or rounds each share."""

    from . import source_completeness as sc

    expression = sc._parse_formula_expression(leaf)
    if expression is None:
        return False
    amounts = list(_amounts(expression))
    return all(
        any(_is_share(amount, share, environment) for amount in amounts)
        for share in shares
    )


def rules_with_own_words(
    text: str,
    names: set[str],
    excerpts: Mapping[str, Sequence[str]],
) -> set[str]:
    """The rules that quote words after the colon, or all when none does."""

    parts = re.split(r":(?=\s)", text)
    own = _plain(parts[-1])
    if len(parts) == 1 or not own or not dated_poverty_shares(text):
        return names
    quoting = {
        name
        for name in names
        if any(
            quoted and (quoted in own or own in quoted)
            for quoted in map(_plain, excerpts.get(name, ()))
        )
    }
    return quoting or names


def _plain(text: str) -> str:
    return " ".join(re.sub(r"[●•▪◦]", " ", text).split()).casefold()


def _amounts(node: ast.expr) -> Iterator[ast.expr]:
    """The amounts that a formula consists of, compares or rounds."""

    if isinstance(node, ast.BoolOp):
        for value in node.values:
            yield from _amounts(value)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        yield from _amounts(node.operand)
    elif isinstance(node, ast.Compare):
        for side in (node.left, *node.comparators):
            yield from _amounts(side)
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"ceil", "floor", "round"}
        and node.args
    ):
        yield from _amounts(node.args[0])
    else:
        yield node


def _factors(node: ast.expr, divides: bool = False) -> list[tuple[ast.expr, bool]]:
    """The factors of a product, each with whether the product divides by it."""

    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        right = divides != isinstance(node.op, ast.Div)
        return [*_factors(node.left, divides), *_factors(node.right, right)]
    return [(node, divides)]


def _terms(node: ast.expr) -> list[ast.expr]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return [*_terms(node.left), *_terms(node.right)]
    return [node]


def _is_share(node: ast.expr, share: float, environment: dict[str, Any]) -> bool:
    """Whether an amount is the share times the poverty level.

    A yearly level can be divided by 12.
    """

    from . import source_completeness as sc

    def is_number(factor: tuple[ast.expr, bool], number: float, divides: bool) -> bool:
        value = sc._known_numeric_formula_value(factor[0], environment)
        return (
            factor[1] is divides
            and value is not None
            and math.isclose(float(value), number)
        )

    factors = _factors(node)
    for level in factors:
        if level[1] or not all(map(_names_poverty, _terms(level[0]))):
            continue
        rest = [factor for factor in factors if factor is not level]
        if len(rest) == 2 and "month" not in ast.unparse(level[0]).lower():
            rest = [factor for factor in rest if not is_number(factor, 12, True)]
        if len(rest) == 1 and is_number(rest[0], share, False):
            return True
    return False


def _names_poverty(node: ast.expr) -> bool:
    """Whether a name says so; the index of a table doesn't count."""

    if isinstance(node, ast.Subscript):
        return _names_poverty(node.value)
    if isinstance(node, ast.Name):
        return _NAMES_POVERTY.search(node.id) is not None
    return any(
        _names_poverty(child)
        for child in ast.iter_child_nodes(node)
        if isinstance(child, ast.expr)
    )
