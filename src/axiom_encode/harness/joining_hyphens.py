"""Three printed words whose hyphens join their parts and subtract nothing.

"The cost-of-living adjustment" names one amount. The scans for printed arithmetic
read cost − of − living. Here such a word becomes one operand, ``cost_of_living``, of
the same length, so a clause is read as if it printed an ordinary single word.

A clause whose only computation is one product with such a word, as in "such dollar
amount, multiplied by the cost-of-living adjustment", asks for more: the formula has to
be that product. The scans compare only the kinds of operation there, and would not see
the adjustment applied twice.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import functools
import re
from collections.abc import Iterator
from itertools import permutations

# The list is closed: every other hyphen is read as before. The law prints the index in
# capitals.
_WORD = re.compile(r"\b(?:(?i:cost-of-living|out-of-pocket)|C-CPI-U)\b")
# C or U as a symbol of its own, not the label "(C)" and not a part of "U.S.C.".
_SYMBOL = re.compile(
    r"(?<![\w-])(?<![A-Z]\.)(?!(?<=\()[CU]\))[CU](?![\w-]|\.[A-Z])",
)
# Whether the unit under analysis has such a symbol anywhere. Then C-CPI-U can be a
# subtraction ("where C is the charge"), and its hyphens are read as before.
_UNIT_HAS_SYMBOLS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_UNIT_HAS_SYMBOLS", default=False
)
_ONE = r"(?:cost_of_living|out_of_pocket|C_CPI_U)\b"
_JOINED = re.compile(rf"\b{_ONE}", re.IGNORECASE)
_SIGN = r"[*×·•∗∙]"
# The word with up to three words that belong to it ("the applicable cost-of-living
# adjustment"), and a label of an item in front of it.
_OPERAND = (
    r"(?:[\s:;—–]*[‘“\"']*\(\w+\))?\s*"
    r"(?:(?!(?:by|of|in|to|for|from|which|that|and|or)\b)[A-Za-z]+\s+){0,3}"
    rf"{_ONE}"
)
_NAME_GOES_ON = r"(?:\s+(?!(?:by|and|or)\b)[A-Za-z]+){0,6}\s*"
_BETWEEN = r"\s[^.;:]{1,120}?\s"
_PRODUCT = re.compile(
    rf"\bmultiplied\s+by\b{_OPERAND}"
    rf"|\bmultiply(?:ing)?{_BETWEEN}by\b{_OPERAND}"
    rf"|\bproduct\s+of{_BETWEEN}and\b{_OPERAND}"
    rf"|{_SIGN}{_OPERAND}"
    rf"|\bmultiply(?:ing)?\b{_OPERAND}{_NAME_GOES_ON}by\b"
    rf"|\bproduct\s+of\b{_OPERAND}{_NAME_GOES_ON}and\b"
    rf"|{_OPERAND}{_NAME_GOES_ON}(?:{_SIGN}|,?\s*multiplied\s+by\b)",
    re.IGNORECASE,
)
# A second product, or another step, can stand anywhere in the clause. Then the scans
# decide alone, as for every other word.
_PRODUCT_WORD = re.compile(
    rf"{_SIGN}|\b(?:multipl(?:y|ied|ying|ication)|product|times|twice|doubled?"
    r"|tripled?|squared?|compounded)\b",
    re.IGNORECASE,
)
_ANOTHER_STEP = re.compile(
    r"[+/÷=%]|\s[−–-]\s"
    r"|\b(?:per|percent|cent|half|quarter|fraction|ratio|proportion\w*"
    r"|percentage\s+of|for\s+each|reduc\w+|decreas\w+|less|minus|plus|sum|exce\w+"
    r"|difference|subtract\w*|add(?:ed|ing)?|divid\w+|quotient"
    r"|(?:greater|lesser|larger|smaller|higher|lower)\s+of)\b",
    re.IGNORECASE,
)


@contextlib.contextmanager
def symbol_scope(unit_source_text: str) -> Iterator[None]:
    """Look for the symbols in the whole unit, so that each clause reads alike."""

    token = _UNIT_HAS_SYMBOLS.set(_SYMBOL.search(unit_source_text) is not None)
    try:
        yield
    finally:
        _UNIT_HAS_SYMBOLS.reset(token)


def joined(text: str) -> str:
    """The text with each of the words as one operand, at the same offsets."""

    if "-" not in text or not _WORD.search(text):
        return text
    symbols = _UNIT_HAS_SYMBOLS.get() or _SYMBOL.search(text) is not None
    return _WORD.sub(
        lambda word: (
            word[0] if symbols and word[0] == "C-CPI-U" else word[0].replace("-", "_")
        ),
        text,
    )


@functools.lru_cache(maxsize=4096)
def prints_one_product(text: str) -> bool:
    """Whether a joined text computes one product with one of the words, and no more."""

    return (
        _JOINED.search(text) is not None
        and len(_PRODUCT_WORD.findall(text)) == 1
        and not _ANOTHER_STEP.search(text)
        and _PRODUCT.search(text) is not None
    )


class _WithoutRounding(ast.NodeTransformer):
    """Read ``floor(p / 50 + 0.5)`` as ``p / 50``, and a table lookup as its table."""

    def visit_Call(self, node: ast.Call) -> ast.expr:
        self.generic_visit(node)
        if not (
            isinstance(node.func, ast.Name)
            and node.func.id in {"floor", "ceil", "round"}
            and node.args
        ):
            return node
        inner = node.args[0]
        if (
            isinstance(inner, ast.BinOp)
            and isinstance(inner.op, ast.Add)
            and isinstance(inner.right, ast.Constant)
            and inner.right.value == 0.5
        ):
            return inner.left
        return inner

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        return node.value if isinstance(node.value, ast.Name) else node


def is_one_product(formula: str) -> bool:
    """Whether a formula is one product of two operands.

    It may be rounded to a multiple, limited by ``min`` or ``max``, or added to one of
    its two operands, as an increase is. With any other step it is another formula.
    """

    from . import source_completeness as sc

    expression = sc._parse_formula_expression(formula)
    if expression is None:
        return False
    if (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Name)
        and expression.func.id in {"min", "max"}
    ):
        products = [
            part
            for part in expression.args
            if any(isinstance(node, ast.Mult) for node in ast.walk(part))
        ]
        return len(products) == 1 and is_one_product(ast.unparse(products[0]))
    expression = _WithoutRounding().visit(expression)
    symbols = {
        node.id: sc._arithmetic_symbol("name", node.id)
        for node in ast.walk(expression)
        if isinstance(node, ast.Name)
    }
    numbers = {
        sc._number_symbol(node.value)
        for node in ast.walk(expression)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float)
    } - {0, 1}
    value = sc._arithmetic_value(expression, symbols)
    return value is not None and any(
        value in (one * other, one + one * other)
        for one, other in permutations({*symbols.values(), *numbers}, 2)
    )
