"""How a RuleSpec formula uses each name that it reads.

The program assembler joins rules of different files by name. A name says
nothing about what the value is, so before it joins two rules it asks the
reader's formula: is the name read as a yes or no, as dollars, or as a plain
number? Is it read on the record of the reader, or on the members of a
relation?

``formula_uses`` answers from the formula's tree (``formula_tree``, the parser
of the stating-text checks). What the formula does not show stays ``None``
("not shown"); a formula that does not parse gives ``None`` for the whole
reading. Callers treat both as "cannot tell", never as "fits".
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection
from dataclasses import dataclass

from axiom_encode.formula_tokens import formula_identifiers

YES_NO = "yes or no"
MONEY = "Money"
NUMBER = "number"

_YES_NO_TYPES = frozenset({"judgment", "boolean", "bool"})
_NUMBER_TYPES = frozenset(
    {"rate", "decimal", "number", "count", "integer", "int", "float"}
)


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


def formula_names(formula: str) -> frozenset[str] | None:
    """Every name that ``formula`` reads, from its tree; ``None``: it does not parse.

    A called function is no read, and neither is anything in a comment or a
    text. ``members.pay`` reads the relation and the value.
    """

    from axiom_encode.harness import formula_nodes as fn

    tree = _tree(formula)
    if tree is None:
        return None
    found: set[str] = set()
    nodes = [tree]
    while nodes:
        node = nodes.pop()
        if isinstance(node, fn.Other):
            return None
        if isinstance(node, fn.Name):
            found.add(node.id)
        elif isinstance(node, fn.Attribute):
            found.add(node.attr)
        nodes.extend(fn.children(node))
    return frozenset(found)


def formula_relations(formula: str) -> frozenset[str]:
    """The names of the relations whose members ``formula`` counts or adds up."""

    from axiom_encode.harness import formula_nodes as fn

    found: set[str] = set()
    nodes = [tree] if (tree := _tree(formula)) is not None else []
    while nodes:
        node = nodes.pop()
        if isinstance(node, fn.Attribute) and isinstance(node.value, fn.Name):
            found.add(node.value.id)
        elif (
            isinstance(node, fn.Call)
            and node.func in ("count_where", "sum_where", "len")
            and node.args
            and isinstance(node.args[0], fn.Name)
        ):
            found.add(node.args[0].id)
        nodes.extend(fn.children(node))
    return frozenset(found)


#: The words of a formula that are neither a name nor a function.
_WORDS = frozenset(
    "and or not if elif else match _ true false True False period_start period_end".split()
)
#: How a formula may read a list, and how many names each function takes. ``sum`` takes
#: ``list.fact``. Every pinned engine reads these, and the rule files use no other form.
LIST_FORMS = (
    "len(list), sum(list.fact), count_where(list, fact) or sum_where(list, fact, fact)"
)
_LIST_CALLS = {"len": 1, "count_where": 2, "sum_where": 3}


def not_understood(
    formula: str, reads: Collection[str], lists: Collection[str], *, of_a_filter: bool
) -> list[str]:
    """What a formula has in it that nobody here can tell for certain.

    The stops of a program follow what its formulas read. So each word has to be a name
    that the formula ``reads``, a function or a word of the language. The name of a list
    stands in one of ``LIST_FORMS`` or nowhere, and in a filter nowhere at all: there,
    the engine can take it for the question whether somebody is on that list.
    """

    from axiom_encode.harness import formula_nodes as fn

    if (tree := _tree(formula)) is None:
        return []  # The assembler refuses a formula that doesn't parse.
    nodes, called, misused = [tree], set(), set()
    while nodes:
        node = nodes.pop()
        parts = list(fn.children(node))
        if isinstance(node, fn.Call):
            called.add(node.func)
            if node.func == "sum" or node.func in _LIST_CALLS:
                if node.func == "sum" and parts and isinstance(parts[0], fn.Attribute):
                    parts = [*fn.children(parts[0]), fn.Name(parts[0].attr), *parts[1:]]
                wanted = _LIST_CALLS.get(node.func, 2)
                bare = len(parts) == wanted and not node.keywords
                bare = bare and all(isinstance(part, fn.Name) for part in parts)
                if of_a_filter or not bare:
                    misused.add(node.func)
                parts = parts[1:]
        elif isinstance(node, fn.Name) and node.id in lists:
            misused.add(node.id)
        elif isinstance(node, fn.Attribute):
            misused.add(node.attr)
        nodes += parts
    unknown = formula_identifiers(formula) - set(reads) - called - _WORDS
    where = "in a filter" if of_a_filter else f"otherwise than in {LIST_FORMS}"
    return [
        *(f"has the word {word}, which nobody here knows" for word in sorted(unknown)),
        *(f"has {word} {where}" for word in sorted(misused)),
    ]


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
    reader.visit(tree, result, None)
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

    def visit(self, node, needs: Measure | None, members: str | None) -> None:
        fn = self.fn
        yes_no = Measure(YES_NO)
        if isinstance(node, fn.Name):
            self.uses.append(Use(node.id, needs, members))
        elif isinstance(node, fn.Unary):
            self.visit(node.operand, yes_no if node.op == "not" else needs, members)
        elif isinstance(node, fn.BoolOp):
            for value in node.values:
                self.visit(value, yes_no, members)
        elif isinstance(node, fn.Compare):
            self.compare(node, members)
        elif isinstance(node, fn.Bin):
            self.arithmetic(node, needs, members)
        elif isinstance(node, fn.If):
            self.visit(node.test, yes_no, members)
            for arm in (node.body, node.orelse):
                self.visit(arm, needs, members)
        elif isinstance(node, fn.Match):
            self.visit(node.subject, None, members)
            for arm in node.arms:
                self.visit(arm, needs, members)
        elif isinstance(node, fn.Subscript):
            self.visit(node.value, needs, members)
            self.visit(node.index, Measure(NUMBER), members)
        elif isinstance(node, fn.Attribute):
            if isinstance(node.value, fn.Name):
                self.uses.append(Use(node.attr, needs, node.value.id))
            else:
                self.visit(node.value, None, members)
        elif isinstance(node, fn.Call):
            self.call(node, needs, members)
        else:
            for child in fn.children(node):
                self.visit(child, None, members)

    def compare(self, node, members: str | None) -> None:
        sides = [node.left, *node.comparators]
        for position, side in enumerate(sides):
            others = sides[:position] + sides[position + 1 :]
            self.visit(side, self.first(others), members)

    def arithmetic(self, node, needs, members: str | None) -> None:
        left, right = node.left, node.right
        if node.op in ("+", "-"):
            self.visit(left, needs or self.of(right), members)
            self.visit(right, needs or self.of(left), members)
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
            self.visit(one, needed, members)

    def call(self, node, needs, members: str | None) -> None:
        relation = (
            node.args[0].id
            if node.args and isinstance(node.args[0], self.fn.Name)
            else None
        )
        if node.func in ("count_where", "sum_where") and relation is not None:
            values = node.args[1:]
            if node.func == "sum_where" and len(values) == 2:
                self.visit(values[0], needs, relation)
                self.visit(values[1], Measure(YES_NO), relation)
                return
            for value in values:
                self.visit(value, Measure(YES_NO), relation)
            return
        if node.func == "len":
            return
        if node.func in ("max", "min"):
            for position, arg in enumerate(node.args):
                others = node.args[:position] + node.args[position + 1 :]
                self.visit(arg, needs or self.first(others), members)
            return
        if node.func in ("sum", "ceil", "floor", "round"):
            for arg in node.args:
                self.visit(arg, needs, members)
            return
        for arg in node.args:
            self.visit(arg, None, members)
