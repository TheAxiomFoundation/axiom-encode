"""Two exact sentences of New Zealand law, and the one formula each states.

``source_completeness._formula_clause_readings`` gives no reading without label
numbers to a clause that states an operation it can't read. These sentences are the
exception. Each is matched whole, so any added word closes the reading. The rule's
whole formula must then be written in one of a few forms, which hold no operation and
no number but the sentence's own. The reduction over a period has a floor because
"for every $1" counts whole dollars. Nothing is computed, so an unusual right
formula stays refused.
"""

import ast
import re
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction

_AMOUNT = r"\$((?:\d{1,12}|\d{1,3}(?:,\d{3}){1,3})(?:\.\d{1,2})?)"
_REDUCTION = re.compile(
    r"Income Test \d means that the applicable rate of benefit must be reduced by"
    r" (\d{1,2}) cents for every \$1 of (?:the )?total income of the beneficiary and"
    r" the beneficiary['’]s spouse or partner that is more than"
    rf" {_AMOUNT} a week\.?",
    re.IGNORECASE,
)
_QUARTER = re.compile(
    r"(?:\(?\d+[A-Z]*\)? )?The amount of the tax credit is an amount equal to"
    r" (?:a )?quarter of a person['’]s total member credit contributions for the tax"
    r" credit year for all of their complying superannuation funds and KiwiSaver"
    rf" schemes up to a maximum amount of {_AMOUNT} ?\.?",
    re.IGNORECASE,
)
# After the quarter's subsection the row ends or numbers its next subsection.
_SUBSECTION_AHEAD = re.compile(
    r"\s*(?:\Z|\n\s*\(?(?P<label>\d+[A-Z]*)\)?\s*[A-ZĀĒĪŌŪ(])"
)
_PARTNER = frozenset({"spouse", "partner"})
_DENIALS = frozenset({"excluded", "exempt", "no", "non", "not", "other", "without"})


def _number(text: str) -> Fraction:
    return Fraction(text.replace(",", ""))


@dataclass(frozen=True)
class FormulaShape:
    """The numbers of a matched sentence: a rate with a limit or with a cap."""

    rate: Fraction
    limit: Fraction | None = None
    cap: Fraction | None = None

    def is_its_amount(self, names: tuple[str, ...]) -> bool:
        """Whether the names can stand for the amount that the sentence takes.

        Each has the sentence's word for it. Only the income may be a sum, of one
        person's and the spouse's or partner's.
        """

        words = [set(name.lower().split("_")) for name in names]
        if any(name & _DENIALS for name in words):
            return False
        if self.limit is None:
            return len(words) == 1 and bool(
                words[0] & {"contribution", "contributions"}
            )
        return all("income" in name for name in words) and (
            len(words) == 1 or sum(bool(name & _PARTNER) for name in words) == 1
        )


def formula_shape(
    row: str, start: int, end: int, labels: Collection[tuple[int, int]] = ()
) -> FormulaShape | None:
    """The shape of the clause at these places of its row, or ``None``.

    A reduction must be the whole row, and a quarter a whole subsection: only one of
    the publisher's ``labels`` opens the next one, since "50 NZD is then taken off"
    can stand on a line of its own too.
    """

    # A row of a definition is one sentence, so a long row is no reduction.
    text = " ".join(row.split()) if len(row) < 2000 else ""
    if reduction := _REDUCTION.fullmatch(text):
        return FormulaShape(
            Fraction(int(reduction[1]), 100), limit=_number(reduction[2])
        )
    quarter = _QUARTER.fullmatch(" ".join(row[start:end].split()))
    ahead = _SUBSECTION_AHEAD.match(row, end)
    if quarter and ahead and (ahead["label"] is None or ahead.span("label") in labels):
        return FormulaShape(Fraction(1, 4), cap=_number(quarter[1]))
    return None


class _Unread(Exception):
    """The formula has a part that no form holds."""


@dataclass(frozen=True)
class _Amount:
    names: tuple[str, ...]
    # An alias gives the same amount, but only a fact can supply the weeks.
    direct: bool = field(default=False, compare=False)


# A formula with constants and the module's other rules filled in.
_Tree = Fraction | _Amount | tuple
_COMPARISONS = {ast.Gt: ">", ast.GtE: ">", ast.Lt: "<", ast.LtE: "<"}
_OPERATIONS = {ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


@dataclass
class _Reader:
    """Reads a whole formula, with each arm that a case may never reach."""

    constants: Collection[str]
    rule_text: Callable[[str], str | None]
    texts_read: int = 0

    def text(self, text: str) -> _Tree:
        from .source_completeness import (
            _first_formula_branch_node,
            _formula_branch_spans_expression,
            _parse_formula_expression,
        )

        # Rules that read each other again and again would take very long.
        self.texts_read += 1
        if self.texts_read > 50:
            raise _Unread
        if node := _first_formula_branch_node(text):
            if node.kind != "if":
                raise _Unread
            choice = ("if", *map(self.text, (*node.selectors, *node.choices)))
            if _formula_branch_spans_expression(text, node):
                return choice
            # Stand in for an inline comparison until we can see its enclosing call.
            if "..." in text:
                raise _Unread
            outer = _parse_formula_expression(
                text[: node.start] + "..." + text[node.end :]
            )
            if outer is None:
                raise _Unread
            for call in ast.walk(outer):
                match call:
                    case ast.Call(func=ast.Name(id="floor"), args=[arg], keywords=[]):
                        for part in ast.walk(arg):
                            if (
                                isinstance(part, ast.Constant)
                                and part.value is Ellipsis
                            ):
                                part.value = choice
                                return self.tree(outer)
            raise _Unread
        expression = _parse_formula_expression(text)
        if expression is None:
            raise _Unread
        return self.tree(expression)

    def tree(self, node: ast.expr) -> _Tree:
        from .source_completeness import _formula_expression_source

        match node:
            case ast.Constant(value=tuple() as choice):
                return choice
            case ast.Constant(value=value) if type(value) in (int, float):
                written = _formula_expression_source(node)
                return Fraction(Decimal(written.replace("_", "")))
            case ast.Name(id=name):
                text = self.rule_text(name)
                if text is None:
                    if name in self.constants:
                        raise _Unread
                    return _Amount((name,), direct=True)
                tree = self.text(text)
                # A constant needs the text of a number: its value is a float, which
                # has lost digits.
                if name not in self.constants or isinstance(tree, Fraction):
                    return _Amount(tree.names) if isinstance(tree, _Amount) else tree
            case ast.BinOp(left=left, op=ast.Add(), right=right):
                # Only two amounts are ever added.
                match self.tree(left), self.tree(right):
                    case _Amount((one,)), _Amount((other,)):
                        return _Amount(tuple(sorted((one, other))))
            case ast.BinOp(left=left, op=operator, right=right) if (
                type(operator) in _OPERATIONS
            ):
                return _OPERATIONS[type(operator)], self.tree(left), self.tree(right)
            case ast.Call(
                func=ast.Name(id="min" | "max" as name), args=[one, other], keywords=[]
            ):
                return name, self.tree(one), self.tree(other)
            case ast.Call(func=ast.Name(id="floor"), args=[value], keywords=[]):
                return "floor", self.tree(value)
            case ast.Compare(left=left, ops=[operator], comparators=[right]) if (
                type(operator) in _COMPARISONS
            ):
                return _COMPARISONS[type(operator)], self.tree(left), self.tree(right)
        raise _Unread


def _one_of(name: str, tree: _Tree, number: Fraction) -> _Tree | None:
    """The other operand of a product, minimum or maximum with this number."""
    match tree:
        case (str() as found, one, other) if found == name:
            return other if one == number else one if other == number else None
    return None


def _when_above(tree: _Tree) -> tuple[_Tree, _Tree, _Tree, _Tree] | None:
    """``a, b, then, otherwise`` of a conditional that asks whether a is above b.

    At the point where both are equal, each form gives the same in either arm.
    """
    match tree:
        case ("if", (">", a, b), then, otherwise):
            return a, b, then, otherwise
        case ("if", ("<", a, b), then, otherwise):
            return b, a, then, otherwise
    return None


def _factors(tree: _Tree) -> tuple[list[_Tree], list[_Tree]]:
    """What a chain of products and quotients multiplies, and what it divides by."""
    match tree:
        case ("*", left, right):
            (ups, downs), (more_ups, more_downs) = _factors(left), _factors(right)
            return ups + more_ups, downs + more_downs
        case ("/", left, right):
            ups, downs = _factors(left)
            return ups, [*downs, right]
    return [tree], []


def _base_at_rate(tree: _Tree, shape: FormulaShape) -> _Tree | None:
    return _product_at_rate(*_factors(tree), shape)


def _product_at_rate(
    ups: list[_Tree], downs: list[_Tree], shape: FormulaShape, *, period: bool = False
) -> _Tree | None:
    """What is multiplied by the sentence's rate, in one of the ways to write it.

    A reduction is by 0.35, or by 35 and divided by 100, and may be divided by the
    printed $1 too. A quarter is 0.25, or a division by 4.
    """
    bases = [up for up in ups if not isinstance(up, Fraction)]
    if len(bases) != 1 or not all(isinstance(down, Fraction) for down in downs):
        return None
    written = sorted(up for up in ups if isinstance(up, Fraction)), sorted(downs)
    if shape.cap is not None:
        ways = [([shape.rate], []), ([], [Fraction(4)])]
    else:
        ways = []
        for by, over in (([shape.rate], []), ([shape.rate * 100], [Fraction(100)])):
            ways.extend(((by, over), (by, [Fraction(1), *over])))
            if period:
                ways.append((sorted([*by, Fraction(1)]), over))
    return bases[0] if written in ways else None


def _period_excess(tree: _Tree, shape: FormulaShape) -> tuple[_Tree, str] | None:
    """The excess inside the floor and the weeks that divide the whole dollars."""
    ups, downs = _factors(tree)
    match [down for down in downs if not isinstance(down, Fraction)]:
        case [_Amount((name,), direct=True) as weeks]:
            words = set(name.lower().split("_"))
            if words & _DENIALS or not words & {"week", "weeks"}:
                return None
            downs.remove(weeks)
        case _:
            return None
    match _product_at_rate(ups, downs, shape, period=True):
        case ("floor", ("/", excess, 1)):
            return excess, name
        case ("floor", excess):
            return excess, name
    return None


def _amount_of_reduction(tree: _Tree, shape: FormulaShape) -> _Tree | None:
    """The income, when the tree is the rate times the income above the limit."""

    limit, nothing = shape.limit, Fraction(0)
    weeks = None

    def is_limit(taken: _Tree) -> bool:
        if weeks is None:
            return taken == limit
        match _one_of("*", taken, limit):
            case _Amount((name,), direct=True):
                return name == weeks
        return False

    def above_limit(excess: _Tree | None) -> _Tree | None:
        match excess:
            case ("-", _Amount() as income, taken) if is_limit(taken):
                return income
        return None

    def floored(value: _Tree, inside: Callable[[_Tree], _Tree | None]) -> _Tree | None:
        """The income in ``max(0, value)`` or in a conditional that does the same."""
        if (kept := _one_of("max", value, nothing)) is not None:
            return inside(kept)
        if (arms := _when_above(value)) is None:
            return None
        a, b, then, otherwise = arms
        if is_limit(b) and otherwise == nothing and inside(then) == a:
            return a
        if is_limit(a) and then == nothing and inside(otherwise) == b:
            return b
        return None

    if period := _period_excess(tree, shape):
        excess, weeks = period
        return floored(excess, above_limit)
    if (base := _base_at_rate(tree, shape)) is not None:
        return floored(base, above_limit)
    return floored(tree, lambda value: above_limit(_base_at_rate(value, shape)))


def _amount_of_quarter(tree: _Tree, shape: FormulaShape) -> _Tree | None:
    """The contributions, when the tree is a quarter of them up to the cap."""

    cap = shape.cap
    if (kept := _one_of("max", tree, Fraction(0))) is not None:
        tree = kept
    if (quarter := _one_of("min", tree, cap)) is not None:
        return _base_at_rate(quarter, shape)
    if (arms := _when_above(tree)) is None:
        return None
    a, b, then, otherwise = arms
    if (b, then) == (cap, cap):
        one, other = a, otherwise
    elif (a, otherwise) == (cap, cap):
        one, other = b, then
    else:
        return None
    contributions = _base_at_rate(one, shape)
    return contributions if contributions == _base_at_rate(other, shape) else None


def formula_states_shape(
    shape: FormulaShape,
    text: str,
    constants: Collection[str],
    rule_text: Callable[[str], str | None],
) -> bool:
    """Whether the rule's whole formula is written in one of the sentence's forms.

    ``text`` is the rule's formula and ``rule_text`` the formula of another rule that
    it reads, also of a constant, whose digits only that text holds. A name in
    ``constants`` without a text, such as an import, closes the reading.
    """

    try:
        tree = _Reader(constants, rule_text).text(text)
    except (_Unread, ArithmeticError, RecursionError, ValueError):
        return False
    find = _amount_of_reduction if shape.cap is None else _amount_of_quarter
    match find(tree, shape):
        case _Amount(names):
            return shape.is_its_amount(names)
    return False
