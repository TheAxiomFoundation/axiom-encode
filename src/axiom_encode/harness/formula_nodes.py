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
import collections
import dataclasses
import functools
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


TOO_DEEP = "too-deep"


@dataclass(frozen=True)
class Other:
    """Any other expression, compared by its exact source text.

    ``reason`` says why it is opaque: ``"unsupported"`` (syntax or an
    operator this tree does not model), ``"number-out-of-range"`` (a
    literal beyond :data:`MAX_LITERAL_DIGITS` / :data:`MAX_EXPONENT`) or
    :data:`TOO_DEEP` (nesting beyond the interpreter's recursion limit; the
    subtree is not converted).
    """

    text: str
    reason: str = "unsupported"
    #: The expressions inside the opaque part, converted, so that a bound
    #: inside it (``[max(0, x)]``) is still discovered. Outside equality:
    #: the text decides.
    children: tuple["Node", ...] = field(default=(), compare=False)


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

_LEXEME = re.compile(
    r"^(?P<mantissa>[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)"
    r"(?:[eE](?P<exponent>[+-]?[0-9_]+))?$"
)
#: Bounds on a numeric literal, checked on its text before any number is
#: built, so no literal can make the checks slow or raise.
MAX_LITERAL_DIGITS = 64
MAX_EXPONENT = 64


def number(lexeme: str) -> Num | Other | None:
    """An exact number from a numeric literal's text.

    ``None`` when the text is not a literal; an ``Other`` marked
    ``number-out-of-range`` when it has more than :data:`MAX_LITERAL_DIGITS`
    digits or an exponent beyond :data:`MAX_EXPONENT`.
    """
    text = lexeme.strip()
    match = _LEXEME.match(text)
    if match is None:
        return None
    digits = sum(character.isdigit() for character in match.group("mantissa"))
    exponent_text = (match.group("exponent") or "0").replace("_", "")
    exponent_digits = exponent_text.lstrip("+-")
    if (
        digits > MAX_LITERAL_DIGITS
        or len(exponent_digits) > 4
        or abs(int(exponent_text)) > MAX_EXPONENT
    ):
        return Other(text, "number-out-of-range")
    try:
        return Num(Fraction(text.replace("_", "")), text)
    except (ValueError, ZeroDivisionError):
        return None


_UNARY = {ast.USub: "-", ast.UAdd: "+", ast.Not: "not"}  # ast.Invert: unsupported
_BINARY = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Pow: "**",
}  # shifts, bit operators and matrix multiplication: unsupported
_BOOLEAN = {ast.And: "and", ast.Or: "or"}
_COMPARE = {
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


@functools.lru_cache(maxsize=256)
def _encoded_lines(source: str) -> tuple[bytes, ...]:
    """The source's lines as ``ast.get_source_segment`` splits them, encoded
    once per source (that function splits the whole source on every call,
    which is quadratic over a formula's nodes)."""
    return tuple(line.encode() for line in ast._splitlines_no_ff(source))  # type: ignore[attr-defined]


def _segment(source: str, item: ast.AST) -> str | None:
    """``ast.get_source_segment(source, item)``, with the lines cached."""
    if (
        getattr(item, "end_lineno", None) is None
        or getattr(item, "end_col_offset", None) is None
    ):
        return None
    lineno = item.lineno - 1  # type: ignore[attr-defined]
    end_lineno = item.end_lineno - 1  # type: ignore[attr-defined]
    col_offset = item.col_offset  # type: ignore[attr-defined]
    end_col_offset = item.end_col_offset  # type: ignore[attr-defined]
    lines = _encoded_lines(source)
    if end_lineno == lineno:
        return lines[lineno][col_offset:end_col_offset].decode()
    first = lines[lineno][col_offset:].decode()
    last = lines[end_lineno][:end_col_offset].decode()
    middle = [line.decode() for line in lines[lineno + 1 : end_lineno]]
    return "".join([first, *middle, last])


def _text_of(item: ast.AST, source: str | None) -> str:
    """The original source text of a subtree (``unparse`` only without it)."""
    if source:
        try:
            segment = _segment(source, item)
        except (AttributeError, TypeError, ValueError, IndexError):
            segment = None
        if segment:
            return segment
    try:
        return ast.unparse(item)
    except Exception:  # a malformed node: its type is the only text
        return type(item).__name__


def expression_children(item: ast.AST) -> list[ast.expr]:
    """The nearest expression descendants of ``item``, in source order,
    reached through every child field, also through non-expression
    containers (``keyword``, ``comprehension``, ``arguments``, ...)."""
    found: list[ast.expr] = []
    stack = list(reversed(list(ast.iter_child_nodes(item))))
    while stack:
        child = stack.pop()
        if isinstance(child, ast.expr):
            found.append(child)
        else:
            stack.extend(reversed(list(ast.iter_child_nodes(child))))
    return found


#: ``Other.reason`` of a whole expression whose conversion kept fewer
#: ``min``/``max`` calls or conditionals than its ``ast`` holds.
BOUND_HIDDEN = "bound-hidden"


def _ast_bound_count(node: ast.AST) -> int:
    """``min``/``max`` calls and conditionals in the ``ast``, by a generic
    walk over all child fields (independent of the conversion)."""
    return sum(
        1
        for item in ast.walk(node)
        if isinstance(item, ast.IfExp)
        or (
            isinstance(item, ast.Call)
            and isinstance(getattr(item, "func", None), ast.Name)
            and getattr(item.func, "id", None) in ("min", "max")
        )
    )


def _tree_bound_count(node: "Node") -> int:
    return sum(
        1
        for item in walk(node)
        if isinstance(item, If)
        or (isinstance(item, Call) and item.func in ("min", "max"))
    )


def from_ast(node: ast.AST, source: str | None = None) -> Node:
    """Convert a Python expression ``ast`` into a node tree; never raises.

    A generic walk of the ``ast`` counts its ``min``/``max`` calls and
    conditionals; if the converted tree holds fewer, the whole expression
    becomes ``Other`` with reason :data:`BOUND_HIDDEN` (read as FORM NOT
    RECOGNIZED), so no syntax can hide a bound.
    """
    tree = _from_ast(node, source)
    try:
        expected = _ast_bound_count(node)
    except (AttributeError, TypeError, RecursionError):  # a malformed ast
        expected = 0
    if _tree_bound_count(tree) < expected:
        return Other(_text_of(node, _source_of(node, source)), BOUND_HIDDEN, (tree,))
    return tree


def _source_of(node: ast.AST, source: str | None) -> str | None:
    return (
        source if source is not None else getattr(node, "_rulespec_source_text", None)
    )


def _from_ast(node: ast.AST, source: str | None = None) -> Node:
    """Convert a Python expression ``ast`` into a node tree; never raises.

    Every supported node type and operator becomes its node; anything else
    becomes ``Other`` with the original source text of that subtree.
    ``source`` is the text the expression was parsed from (default: the
    ``_rulespec_source_text`` the formula parser attaches).
    """
    source = (
        source if source is not None else getattr(node, "_rulespec_source_text", None)
    )

    def opaque(item: ast.AST) -> Node:
        inner: list[Node] = []
        try:
            for child in expression_children(item):
                inner.append(convert(child))
        except RecursionError:
            return Other(_text_of(item, source), TOO_DEEP)
        except (AttributeError, TypeError, ValueError):
            inner = []
        return Other(_text_of(item, source), "unsupported", tuple(inner))

    def convert(item: Any) -> Node:
        try:
            return _convert(item)
        except RecursionError:
            # Nesting deeper than the interpreter allows: the subtree is not
            # converted, and the caller treats the formula as too large.
            return Other(_text_of(item, source), TOO_DEEP)
        except (AttributeError, TypeError, ValueError, KeyError):
            return opaque(item)

    def _convert(item: Any) -> Node:
        if isinstance(item, ast.Constant):
            value = item.value
            if isinstance(value, bool) or value is None or isinstance(value, str):
                return Lit(value)
            if isinstance(value, int | float):
                lexeme = _text_of(item, source)
                exact = number(lexeme)
                if exact is not None:
                    return exact
                return number(repr(value)) or opaque(item)
            return opaque(item)
        if isinstance(item, ast.Name):
            if item.id in ("true", "false"):
                return Lit(item.id == "true")
            return Name(item.id)
        if isinstance(item, ast.UnaryOp) and type(item.op) in _UNARY:
            return Unary(_UNARY[type(item.op)], convert(item.operand))
        if isinstance(item, ast.BinOp) and type(item.op) in _BINARY:
            return Bin(_BINARY[type(item.op)], convert(item.left), convert(item.right))
        if isinstance(item, ast.BoolOp) and type(item.op) in _BOOLEAN:
            return BoolOp(
                _BOOLEAN[type(item.op)], tuple(convert(v) for v in item.values)
            )
        if isinstance(item, ast.Compare) and all(
            type(op) in _COMPARE for op in item.ops
        ):
            return Compare(
                convert(item.left),
                tuple(_COMPARE[type(op)] for op in item.ops),
                tuple(convert(c) for c in item.comparators),
            )
        if isinstance(item, ast.Call) and isinstance(item.func, ast.Name):
            # A starred argument (`max(*values)`) becomes an opaque part, so
            # the call keeps its identity (and is FORM NOT RECOGNIZED).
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
        return opaque(item)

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
    queue = collections.deque([node])
    while queue:
        current = queue.popleft()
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


def fold(node: Node, constants: Any = None) -> Node:
    """Elementary folds: ``0 * x`` and ``0 / x`` are ``0``; ``x + 0``,
    ``x - 0``, ``x * 1``, ``x / 1`` are ``x``; ``0 - x`` is ``-x``; a sign
    on a number is part of the number. ``constants`` maps a parameter name to
    its exact value (a ``Fraction``); such a name folds as that number."""
    if constants:

        def resolve(item: Node) -> Node:
            if isinstance(item, Name):
                value = constants.get(item.id)
                if isinstance(value, Fraction):
                    return Num(value, item.id)
            return _fold_one(item)

        return transform(node, resolve)
    return transform(node, _fold_one)


class Folder:
    """:func:`fold` and structural comparison, memoised per node object.

    One folder serves one analysis: each node is folded once (its children
    come from the memo), and each folded node gets one integer key from its
    type, its compared fields and its children's keys (hash-consing), so
    comparing two subtrees costs O(1) after the first key of each. All of a
    formula's folds and comparisons are linear in its node count.
    """

    def __init__(self, constants: Any = None) -> None:
        self.constants = constants or {}
        self._folded: dict[int, tuple[Node, Node]] = {}
        self._keys: dict[int, tuple[Node, int]] = {}
        self._intern: dict[tuple[Any, ...], int] = {}

    def fold(self, node: Node) -> Node:
        hit = self._folded.get(id(node))
        if hit is not None and hit[0] is node:
            return hit[1]
        if isinstance(node, Name):
            value = self.constants.get(node.id)
            result: Node = Num(value, node.id) if isinstance(value, Fraction) else node
        else:
            changes: dict[str, Any] = {}
            for item in dataclasses.fields(node):  # type: ignore[arg-type]
                value = getattr(node, item.name)
                if isinstance(value, NODE_TYPES):
                    changes[item.name] = self.fold(value)
                elif isinstance(value, tuple):
                    changes[item.name] = tuple(self._fold_element(e) for e in value)
            rebuilt = dataclasses.replace(node, **changes) if changes else node  # type: ignore[arg-type]
            result = _fold_one(rebuilt)
        self._folded[id(node)] = (node, result)
        return result

    def _fold_element(self, element: Any) -> Any:
        if isinstance(element, NODE_TYPES):
            return self.fold(element)
        if isinstance(element, tuple):
            return tuple(
                self.fold(x) if isinstance(x, NODE_TYPES) else x for x in element
            )
        return element

    def key(self, node: Node) -> int:
        """The structural key of the folded node."""
        return self._key(self.fold(node))

    def _key(self, node: Node) -> int:
        hit = self._keys.get(id(node))
        if hit is not None and hit[0] is node:
            return hit[1]
        fields: list[Any] = [type(node).__name__]
        for item in dataclasses.fields(node):  # type: ignore[arg-type]
            if not item.compare:
                continue
            fields.append(self._field_key(getattr(node, item.name)))
        signature = tuple(fields)
        key = self._intern.setdefault(signature, len(self._intern))
        self._keys[id(node)] = (node, key)
        return key

    def _field_key(self, value: Any) -> Any:
        if isinstance(value, NODE_TYPES):
            return ("n", self._key(value))
        if isinstance(value, tuple):
            return ("t", tuple(self._field_key(e) for e in value))
        return ("v", value)

    def same(self, first: Node | None, second: Node | None) -> bool:
        return (
            first is not None
            and second is not None
            and self.key(first) == self.key(second)
        )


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


#: Longest decimal text :func:`exact_text` produces.
MAX_TEXT_PLACES = 160


def exact_text(value: Fraction) -> str | None:
    """The exact decimal text of ``value``, or ``None`` when it has none.

    Integer arithmetic only: no decimal context is involved.
    """
    numerator, denominator = value.numerator, value.denominator
    twos = fives = 0
    reduced = denominator
    while reduced % 2 == 0:
        reduced //= 2
        twos += 1
    while reduced % 5 == 0:
        reduced //= 5
        fives += 1
    places = max(twos, fives)
    if reduced != 1 or places > MAX_TEXT_PLACES:
        return None
    scale = 10**places
    digits = abs(numerator) * (scale // denominator)
    if len(str(digits)) > MAX_TEXT_PLACES * 2:
        return None
    sign = "-" if numerator < 0 else ""
    if places == 0:
        return f"{sign}{digits}"
    whole, fraction = divmod(digits, scale)
    return f"{sign}{whole}.{str(fraction).rjust(places, '0')}"
