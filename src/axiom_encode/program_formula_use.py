"""How a RuleSpec formula uses each name that it reads.

The program assembler joins rules of different files by name. A name says
nothing about what the value is, so before it joins two rules it asks the
reader's formula: is the name read as a yes or no, as dollars, or as a plain
number? Is it read on the record of the reader, or on the members of a
relation? And when the answer moves from yes to no, can the reader's own
answer move from no to yes?

``formula_uses`` answers from the formula's tree (``formula_tree``, the parser
of the stating-text checks). What the formula does not show stays ``None``
("not shown"); a formula that does not parse gives ``None`` for the whole
reading. Callers treat both as "cannot tell", never as "fits".
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

YES_NO = "yes or no"
MONEY = "Money"
NUMBER = "number"

#: Polarity of a read: the reader's yes follows the name's yes (``SAME``), its
#: no (``TURNED``), or the formula does not say (``UNCLEAR``).
SAME = "same"
TURNED = "turned"
UNCLEAR = "unclear"

_YES_NO_TYPES = frozenset({"judgment", "boolean", "bool"})
_NUMBER_TYPES = frozenset(
    {"rate", "decimal", "number", "count", "integer", "int", "float"}
)
_FLIP = {SAME: TURNED, TURNED: SAME, UNCLEAR: UNCLEAR}


@dataclass(frozen=True)
class Measure:
    """What a value is: its kind, and its unit when the rule states one."""

    kind: str
    unit: str | None = None

    def __str__(self) -> str:
        if self.kind == MONEY:
            return f"Money in {self.unit}" if self.unit else "Money without a unit"
        return f"{self.kind} in {self.unit}" if self.unit else self.kind


@dataclass(frozen=True)
class Use:
    """One read of a name in a formula."""

    name: str
    #: What the formula needs the value to be; ``None``: not shown.
    needs: Measure | None
    #: The relation on whose members the name is read; ``None``: the reader's
    #: own record.
    members_of: str | None
    polarity: str


Lookup = Callable[[str], "Measure | None"]


def measure_of(dtype: str | None, unit: str | None) -> Measure | None:
    """The measure of a declared ``dtype`` and ``unit``; ``None`` without a dtype."""

    if not isinstance(dtype, str) or not dtype.strip():
        return None
    word = dtype.strip().lower()
    if word in _YES_NO_TYPES:
        return Measure(YES_NO)
    if word == "money":
        return Measure(MONEY, unit)
    if word in _NUMBER_TYPES:
        return Measure(NUMBER, unit)
    return Measure(word, unit)


def misfit(needed: Measure | None, found: Measure | None) -> str | None:
    """Why ``found`` is not what the formula needs; ``None`` when it may be.

    Two stated units must be equal. Money for a formula that works in a stated
    unit must state its own: an amount without a unit could be cents.
    """

    if needed is None:
        return None
    if found is None:
        return f"the formula needs {needed}, and the rule states no type"
    if needed.kind != found.kind:
        return f"the formula needs {needed}, and the rule gives {found}"
    if needed.unit is None or needed.unit == found.unit:
        return None
    if found.unit is None and needed.kind != MONEY:
        return None
    return f"the formula needs {needed}, and the rule gives {found}"


@functools.lru_cache(maxsize=4096)
def _tree(formula: str):
    # The parser lives in the encoder's validation harness, which takes
    # seconds to import; a caller that never asks does not pay for it.
    from axiom_encode.harness.source_statement_checks import formula_tree

    try:
        return formula_tree(formula)
    except (RecursionError, ValueError):
        return None


def formula_uses(
    formula: str, result: Measure | None, measure: Lookup
) -> tuple[Use, ...] | None:
    """Every read of ``formula``, whose own value is ``result``.

    ``measure`` gives the measure of a name that is known already, so that
    ``wages <= limit`` shows what ``wages`` is. ``None``: it does not parse.
    """

    tree = _tree(formula)
    if tree is None:
        return None
    reader = _Reader(measure)
    reader.visit(tree, result, None, SAME)
    return tuple(reader.uses)


class _Reader:
    def __init__(self, measure: Lookup) -> None:
        from axiom_encode.harness import formula_nodes

        self.fn = formula_nodes
        self.measure = measure
        self.uses: list[Use] = []

    # -- what an expression is ------------------------------------------------

    def of(self, node) -> Measure | None:
        fn = self.fn
        if isinstance(node, fn.Name):
            return self.measure(node.id)
        if isinstance(node, fn.Lit):
            return Measure(YES_NO) if isinstance(node.value, bool) else None
        if isinstance(node, fn.Unary):
            return Measure(YES_NO) if node.op == "not" else self.of(node.operand)
        if isinstance(node, (fn.BoolOp, fn.Compare)):
            return Measure(YES_NO)
        if isinstance(node, fn.Subscript):
            return self.of(node.value)
        if isinstance(node, fn.If):
            return self.first([node.body, node.orelse])
        if isinstance(node, fn.Match):
            return self.first(node.arms)
        if isinstance(node, fn.Bin):
            left, right = self.of(node.left), self.of(node.right)
            if node.op in ("+", "-"):
                return left or right
            if node.op == "*":
                for one, other, plain in (
                    (left, right, node.right),
                    (right, left, node.left),
                ):
                    if one and one.kind == MONEY and self.is_number(other, plain):
                        return one
                return None
            if node.op == "/" and left and left.kind == MONEY:
                return left if self.is_number(right, node.right) else None
            return None
        if isinstance(node, fn.Call):
            if node.func in ("count_where", "len"):
                return Measure(NUMBER)
            if node.func in ("max", "min", "ceil", "floor", "round"):
                return self.first(node.args)
            if node.func == "sum_where" and len(node.args) > 1:
                return self.of(node.args[1])
            if node.func == "sum" and node.args:
                inner = node.args[0]
                if isinstance(inner, fn.Attribute):
                    return self.measure(inner.attr)
        return None

    def is_number(self, measure: Measure | None, node) -> bool:
        return (measure is not None and measure.kind == NUMBER) or isinstance(
            node, self.fn.Num
        )

    def first(self, nodes) -> Measure | None:
        return next((found for node in nodes if (found := self.of(node))), None)

    # -- what an expression needs ---------------------------------------------

    def visit(
        self, node, needs: Measure | None, members: str | None, polarity: str
    ) -> None:
        fn = self.fn
        yes_no = Measure(YES_NO)
        if isinstance(node, fn.Name):
            self.uses.append(Use(node.id, needs, members, polarity))
        elif isinstance(node, fn.Unary):
            if node.op == "not":
                self.visit(node.operand, yes_no, members, _FLIP[polarity])
            else:
                self.visit(node.operand, needs, members, _FLIP[polarity])
        elif isinstance(node, fn.BoolOp):
            for value in node.values:
                self.visit(value, yes_no, members, polarity)
        elif isinstance(node, fn.Compare):
            self.compare(node, members, polarity)
        elif isinstance(node, fn.Bin):
            self.arithmetic(node, needs, members, polarity)
        elif isinstance(node, fn.If):
            self.visit(node.test, yes_no, members, self.switch(node, polarity))
            for arm in (node.body, node.orelse):
                self.visit(arm, needs, members, polarity)
        elif isinstance(node, fn.Match):
            self.visit(node.subject, None, members, UNCLEAR)
            for arm in node.arms:
                self.visit(arm, needs, members, polarity)
        elif isinstance(node, fn.Subscript):
            self.visit(node.value, needs, members, polarity)
            self.visit(node.index, Measure(NUMBER), members, UNCLEAR)
        elif isinstance(node, fn.Attribute):
            if isinstance(node.value, fn.Name):
                self.uses.append(Use(node.attr, needs, node.value.id, polarity))
            else:
                self.visit(node.value, None, members, UNCLEAR)
        elif isinstance(node, fn.Call):
            self.call(node, needs, members, polarity)
        else:
            for child in fn.children(node):
                self.visit(child, None, members, UNCLEAR)

    def switch(self, node, polarity: str) -> str:
        """``if test: a else: b`` follows its test only where an arm is a plain
        no: ``else: false`` keeps the direction, ``if test: false`` turns it."""

        if isinstance(node.orelse, self.fn.Lit) and node.orelse.value is False:
            return polarity
        if isinstance(node.body, self.fn.Lit) and node.body.value is False:
            return _FLIP[polarity]
        return UNCLEAR

    def compare(self, node, members: str | None, polarity: str) -> None:
        sides = [node.left, *node.comparators]
        for position, side in enumerate(sides):
            others = sides[:position] + sides[position + 1 :]
            direction = UNCLEAR
            if len(node.ops) == 1:
                op, first = node.ops[0], position == 0
                other = others[0]
                if op in (">", ">="):
                    direction = polarity if first else _FLIP[polarity]
                elif op in ("<", "<="):
                    direction = _FLIP[polarity] if first else polarity
                elif isinstance(other, self.fn.Lit) and isinstance(other.value, bool):
                    kept = other.value is (op == "==")
                    direction = polarity if kept else _FLIP[polarity]
            self.visit(side, self.first(others), members, direction)

    def arithmetic(self, node, needs, members: str | None, polarity: str) -> None:
        left, right = node.left, node.right
        if node.op in ("+", "-"):
            self.visit(left, needs or self.of(right), members, polarity)
            turned = polarity if node.op == "+" else _FLIP[polarity]
            self.visit(right, needs or self.of(left), members, turned)
            return
        for one, other in ((left, right), (right, left)):
            needed = None
            if needs is not None and needs.kind == MONEY and node.op in ("*", "/"):
                if self.is_number(self.of(other), other) and (
                    node.op == "*" or one is left
                ):
                    needed = needs
                elif node.op == "*" and (found := self.of(other)) is not None:
                    needed = Measure(NUMBER) if found.kind == MONEY else None
            self.visit(one, needed, members, UNCLEAR)

    def call(self, node, needs, members: str | None, polarity: str) -> None:
        relation = (
            node.args[0].id
            if node.args and isinstance(node.args[0], self.fn.Name)
            else None
        )
        if node.func in ("count_where", "sum_where") and relation is not None:
            values = node.args[1:]
            if node.func == "sum_where" and len(values) == 2:
                self.visit(values[0], needs, relation, polarity)
                self.visit(values[1], Measure(YES_NO), relation, UNCLEAR)
                return
            for value in values:
                self.visit(value, Measure(YES_NO), relation, polarity)
            return
        if node.func == "len":
            return
        if node.func in ("max", "min"):
            for position, arg in enumerate(node.args):
                others = node.args[:position] + node.args[position + 1 :]
                self.visit(arg, needs or self.first(others), members, polarity)
            return
        if node.func in ("sum", "ceil", "floor", "round"):
            for arg in node.args:
                self.visit(arg, needs, members, polarity)
            return
        for arg in node.args:
            self.visit(arg, None, members, UNCLEAR)


def asks_for_a_member(formula: str) -> bool:
    """Whether the formula says no as soon as a relation has nobody.

    ``count_where(members, test) > 0`` and ``len(members) >= 1`` do, alone or
    as one condition among others that must hold.
    """

    from axiom_encode.harness import formula_nodes as fn

    def asks(node) -> bool:
        if isinstance(node, fn.BoolOp):
            return (any if node.op == "and" else all)(asks(v) for v in node.values)
        if not isinstance(node, fn.Compare) or len(node.ops) != 1:
            return False
        left, op, right = node.left, node.ops[0], node.comparators[0]
        if isinstance(left, fn.Num) and isinstance(right, fn.Call):
            left, right = right, left
            op = {"<": ">", "<=": ">="}.get(op, op)
        return (
            isinstance(left, fn.Call)
            and left.func in ("count_where", "len")
            and isinstance(right, fn.Num)
            and (op == ">" and right.value >= 0 or op == ">=" and right.value > 0)
        )

    tree = _tree(formula)
    return tree is not None and asks(tree)
