"""A RuleSpec formula as a tree of frozen dataclasses with exact numbers.

Used by the stating-text checks (``source_statement_checks``). Equality of
two nodes is field-by-field over every semantic field (operators, names,
match patterns, exact numeric values); an AST dump is never used for
comparison. Numbers are ``fractions.Fraction`` built from the literal's own
text, so no comparison or fold depends on a decimal context; the
original lexeme is kept (outside equality) for printing and wording.
"""

from __future__ import annotations

import ast
import dataclasses
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Iterator, Union


@dataclass(frozen=True)
class Num:
    value: Fraction
    lexeme: str = field(default="", compare=False)


@dataclass(frozen=True)
class Name:
    id: str


@dataclass(frozen=True)
class Lit:
    """A non-numeric literal: a string, ``true``/``false``, ``None``."""

    value: Any


@dataclass(frozen=True)
class Unary:
    op: str
    operand: "Node"


@dataclass(frozen=True)
class Bin:
    op: str
    left: "Node"
    right: "Node"


@dataclass(frozen=True)
class BoolOp:
    op: str
    values: tuple["Node", ...]


@dataclass(frozen=True)
class Compare:
    left: "Node"
    ops: tuple[str, ...]
    comparators: tuple["Node", ...]


@dataclass(frozen=True)
class Call:
    func: str
    args: tuple["Node", ...]
    keywords: tuple[tuple[str, "Node"], ...] = ()


@dataclass(frozen=True)
class Subscript:
    value: "Node"
    index: "Node"


@dataclass(frozen=True)
class Attribute:
    value: "Node"
    attr: str


@dataclass(frozen=True)
class If:
    test: "Node"
    body: "Node"
    orelse: "Node"


@dataclass(frozen=True)
class Match:
    subject: "Node"
    patterns: tuple[str, ...]
    arms: tuple["Node", ...]


@dataclass(frozen=True)
class Other:
    """Any other expression, compared by its exact source text."""

    text: str


Node = Union[
    Num,
    Name,
    Lit,
    Unary,
    Bin,
    BoolOp,
    Compare,
    Call,
    Subscript,
    Attribute,
    If,
    Match,
    Other,
]
NODE_TYPES: tuple[type, ...] = (
    Num,
    Name,
    Lit,
    Unary,
    Bin,
    BoolOp,
    Compare,
    Call,
    Subscript,
    Attribute,
    If,
    Match,
    Other,
)

_OPS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
    ast.USub: "-",
    ast.UAdd: "+",
    ast.Not: "not",
    ast.And: "and",
    ast.Or: "or",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.In: "in",
    ast.NotIn: "not in",
    ast.Is: "is",
    ast.IsNot: "is not",
}
_LEXEME = re.compile(r"^[0-9][0-9_]*(?:\.[0-9_]*)?(?:[eE][+-]?[0-9]+)?$|^\.[0-9_]+$")


def number(lexeme: str) -> Num | None:
    """An exact number from a numeric literal's text."""
    text = lexeme.strip()
    if not _LEXEME.match(text):
        return None
    try:
        return Num(Fraction(text.replace("_", "")), text)
    except (ValueError, ZeroDivisionError):
        return None


def from_ast(node: ast.AST, source: str | None = None) -> Node:
    """Convert a Python expression ``ast`` into a node tree.

    ``source`` is the text the expression was parsed from (default: the
    ``_rulespec_source_text`` the formula parser attaches), used to read each
    numeric literal's exact lexeme.
    """
    source = (
        source if source is not None else getattr(node, "_rulespec_source_text", None)
    )

    def convert(item: ast.AST) -> Node:
        if isinstance(item, ast.Constant):
            value = item.value
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                lexeme = ast.get_source_segment(source, item) if source else None
                exact = number(lexeme) if lexeme else None
                return exact or Num(Fraction(repr(value)), repr(value))
            return Lit(value)
        if isinstance(item, ast.Name):
            if item.id in ("true", "false"):
                return Lit(item.id == "true")
            return Name(item.id)
        if isinstance(item, ast.UnaryOp):
            return Unary(_OPS[type(item.op)], convert(item.operand))
        if isinstance(item, ast.BinOp):
            return Bin(_OPS[type(item.op)], convert(item.left), convert(item.right))
        if isinstance(item, ast.BoolOp):
            return BoolOp(_OPS[type(item.op)], tuple(convert(v) for v in item.values))
        if isinstance(item, ast.Compare):
            return Compare(
                convert(item.left),
                tuple(_OPS[type(op)] for op in item.ops),
                tuple(convert(c) for c in item.comparators),
            )
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Name):
            return Call(
                item.func.id,
                tuple(convert(a) for a in item.args),
                tuple((k.arg or "**", convert(k.value)) for k in item.keywords),
            )
        if isinstance(item, ast.Subscript):
            return Subscript(convert(item.value), convert(item.slice))
        if isinstance(item, ast.Attribute):
            return Attribute(convert(item.value), item.attr)
        if isinstance(item, ast.IfExp):
            return If(convert(item.test), convert(item.body), convert(item.orelse))
        segment = ast.get_source_segment(source, item) if source else None
        return Other(segment or ast.unparse(item))

    return convert(node)


def children(node: Node) -> Iterator[Node]:
    for item in dataclasses.fields(node):  # type: ignore[arg-type]
        value = getattr(node, item.name)
        if isinstance(value, NODE_TYPES):
            yield value
        elif isinstance(value, tuple):
            for element in value:
                if isinstance(element, NODE_TYPES):
                    yield element
                elif isinstance(element, tuple):
                    yield from (e for e in element if isinstance(e, NODE_TYPES))


def walk(node: Node) -> Iterator[Node]:
    """Every node, breadth first (like ``ast.walk``)."""
    queue = [node]
    while queue:
        current = queue.pop(0)
        yield current
        queue.extend(children(current))


def transform(node: Node, function: Callable[[Node], Node]) -> Node:
    """Rebuild bottom-up, applying ``function`` to each rebuilt node."""
    if not isinstance(node, NODE_TYPES):
        return node
    changes: dict[str, Any] = {}
    for item in dataclasses.fields(node):  # type: ignore[arg-type]
        value = getattr(node, item.name)
        if isinstance(value, NODE_TYPES):
            changes[item.name] = transform(value, function)
        elif isinstance(value, tuple):
            changes[item.name] = tuple(
                transform(e, function)
                if isinstance(e, NODE_TYPES)
                else (
                    tuple(
                        transform(x, function) if isinstance(x, NODE_TYPES) else x
                        for x in e
                    )
                    if isinstance(e, tuple)
                    else e
                )
                for e in value
            )
    return function(dataclasses.replace(node, **changes) if changes else node)  # type: ignore[arg-type]


_ZERO = Fraction(0)
_ONE = Fraction(1)


def _fold_one(node: Node) -> Node:
    if (
        isinstance(node, Unary)
        and node.op == "+"
        and isinstance(node.operand, NODE_TYPES)
    ):
        return node.operand
    if isinstance(node, Unary) and node.op == "-" and isinstance(node.operand, Num):
        return Num(-node.operand.value, f"-{node.operand.lexeme}")
    if isinstance(node, Bin):
        left = node.left.value if isinstance(node.left, Num) else None
        right = node.right.value if isinstance(node.right, Num) else None
        if node.op == "*" and (left == _ZERO or right == _ZERO):
            return Num(_ZERO, "0")
        if node.op in ("/", "//") and left == _ZERO:
            return Num(_ZERO, "0")
        if node.op == "*" and left == _ONE:
            return node.right
        if node.op in ("*", "/") and right == _ONE:
            return node.left
        if node.op == "+" and left == _ZERO:
            return node.right
        if node.op in ("+", "-") and right == _ZERO:
            return node.left
        if node.op == "-" and left == _ZERO:
            return Unary("-", node.right)
    return node


def fold(node: Node) -> Node:
    """Elementary folds: ``0 * x`` and ``0 / x`` are ``0``; ``x + 0``,
    ``x - 0``, ``x * 1``, ``x / 1`` are ``x``; ``0 - x`` is ``-x``; a sign
    on a number is part of the number."""
    return transform(node, _fold_one)


def same(first: Node | None, second: Node | None) -> bool:
    """Structural equality of two whole subtrees after elementary folds."""
    return first is not None and second is not None and fold(first) == fold(second)


def substitute(node: Node, name: str, replacement: Node) -> Node:
    return transform(
        node, lambda n: replacement if isinstance(n, Name) and n.id == name else n
    )


def _arg(node: Node) -> str:
    text = render(node)
    return f"({text})" if isinstance(node, (If, Match)) else text


def render(node: Node) -> str:
    """The node in formula syntax, with each number as it was written."""
    if isinstance(node, Num):
        return node.lexeme or exact_text(node.value) or str(node.value)
    if isinstance(node, Name):
        return node.id
    if isinstance(node, Lit):
        if isinstance(node.value, bool):
            return "true" if node.value else "false"
        return repr(node.value) if node.value is not None else "None"
    if isinstance(node, Unary):
        return (
            f"not {_wrap(node.operand)}"
            if node.op == "not"
            else f"{node.op}{_wrap(node.operand)}"
        )
    if isinstance(node, Bin):
        return f"{_wrap(node.left)} {node.op} {_wrap(node.right)}"
    if isinstance(node, BoolOp):
        return f" {node.op} ".join(_wrap(v) for v in node.values)
    if isinstance(node, Compare):
        text = _wrap(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            text += f" {op} {_wrap(comparator)}"
        return text
    if isinstance(node, Call):
        args = [_arg(a) for a in node.args] + [
            f"{k}={_arg(v)}" for k, v in node.keywords
        ]
        return f"{node.func}({', '.join(args)})"
    if isinstance(node, Subscript):
        return f"{_wrap(node.value)}[{_arg(node.index)}]"
    if isinstance(node, Attribute):
        return f"{_wrap(node.value)}.{node.attr}"
    if isinstance(node, If):
        return f"if {_arg(node.test)}: {_arg(node.body)} else: {_arg(node.orelse)}"
    if isinstance(node, Match):
        arms = "; ".join(f"{p} => {_arg(a)}" for p, a in zip(node.patterns, node.arms))
        return f"match {_arg(node.subject)}: {arms}"
    return node.text  # type: ignore[union-attr]


def _wrap(node: Node) -> str:
    text = render(node)
    simple = isinstance(node, (Num, Name, Lit, Call, Subscript, Attribute))
    return text if simple else f"({text})"


def exact_text(value: Fraction) -> str | None:
    """The exact decimal text of ``value``, or ``None`` when it has none.

    Integer arithmetic only: no decimal context is involved.
    """
    numerator, denominator = value.numerator, value.denominator
    reduced = denominator
    for prime in (2, 5):
        while reduced % prime == 0:
            reduced //= prime
    if reduced != 1:
        return None
    places = 0
    while (10**places) % denominator:
        places += 1
    scale = 10**places
    digits = abs(numerator) * (scale // denominator)
    sign = "-" if numerator < 0 else ""
    if places == 0:
        return f"{sign}{digits}"
    whole, fraction = divmod(digits, scale)
    return f"{sign}{whole}.{str(fraction).rjust(places, '0')}"
