"""Two exact sentences of New Zealand law, and the one formula each states.

``source_completeness._formula_clause_readings`` gives no reading without label
numbers to a clause that states an operation it can't read. These sentences are the
exception. Each is matched whole, so any added word closes the reading, and the
rule's whole formula, with every branch, must be the function that the sentence
states: the reduction above a limit, or a quarter up to a cap.
"""

import ast
import re
from collections.abc import Callable, Collection, Mapping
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
# Where the walk over all amounts starts.
_START = Fraction(-(10**15))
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

    @property
    def numbers(self) -> frozenset[Fraction]:
        """The numbers that a formula may use anywhere: the sentence's, 0 and 1."""
        if self.limit is None:
            return frozenset({Fraction(0), Fraction(1), self.rate, self.cap})
        cents = self.rate * 100
        return frozenset(
            {Fraction(0), Fraction(1), Fraction(1, 100), self.rate, cents, self.limit}
        )

    @property
    def divisor(self) -> Fraction:
        """The number by which it may also divide: 4, or the cents of a dollar."""
        return Fraction(4 if self.limit is None else 100)

    def is_its_amount(self, names: frozenset[str]) -> bool:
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
            len(words) == 1
            or (len(words) == 2 and sum(bool(name & _PARTNER) for name in words) == 1)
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
    """The formula has a part that the proof doesn't read."""


def _exact(value: Fraction) -> Fraction:
    """The value, if the runtime's decimal arithmetic holds it without rounding.

    It has 28 digits. With at most 10 decimals here, a sum or a product of an amount
    in cents stays within them.
    """
    if (value * 10**10).denominator != 1 or abs(value) > 10**18:
        raise _Unread
    return value


# A value at a point: how much it is there, and how fast it grows to the right.
_Line = tuple[Fraction, Fraction]


@dataclass
class _Reader:
    """Evaluates a rule's formula where its one unknown amount is ``at``.

    ``crossings`` collects the places to the right where a comparison that was
    made on the way can turn out differently. Up to the nearest one, the formula
    is the line that was found.
    """

    shape: FormulaShape
    constants: Mapping[str, object]
    rule_text: Callable[[str], str | None]
    at: _Line
    crossings: set[Fraction] = field(default_factory=set)
    amounts: set[frozenset[str]] = field(default_factory=set)
    texts_read: int = 0
    branches: dict[str, str] = field(default_factory=dict)
    open_rules: tuple[str, ...] = ()

    def text(self, text: str, read: Callable) -> object:
        """Read a formula text, whose conditionals aren't Python's."""
        from .source_completeness import (
            _first_formula_branch_node,
            _formula_branch_spans_expression,
            _parse_formula_expression,
        )

        # Rules that read each other again and again could take very long.
        self.texts_read += 1
        if self.texts_read > 500:
            raise _Unread
        branches = {}
        while node := _first_formula_branch_node(text):
            if node.kind != "if" or len(node.choices) != len(node.selectors) + 1:
                raise _Unread
            if _formula_branch_spans_expression(text, node):
                for selector, choice in zip(node.selectors, node.choices, strict=False):
                    if self.text(selector, self.truth):
                        return self.text(choice, read)
                return self.text(node.choices[-1], read)
            name = f"_branch_{len(self.open_rules)}_{len(branches)}"
            branches[name] = text[node.start : node.end]
            text = f"{text[: node.start]}({name}){text[node.end :]}"
        expression = _parse_formula_expression(text)
        if expression is None:
            raise _Unread
        outer, self.branches = self.branches, branches
        try:
            return read(expression)
        finally:
            self.branches = outer

    def named(self, name: str, read: Callable) -> object | None:
        """What a conditional inside the text, or another rule, gives."""
        if name in self.branches:
            return self.text(self.branches[name], read)
        if name.startswith("_branch_"):
            raise _Unread
        text = self.rule_text(name)
        if text is None:
            return None
        if name in self.open_rules:
            raise _Unread
        self.open_rules += (name,)
        try:
            return self.text(text, read)
        finally:
            self.open_rules = self.open_rules[:-1]

    def order(self, left: _Line, right: _Line) -> int:
        """-1, 0 or 1, just to the right of the point when the lines have slopes."""
        gap, turn = left[0] - right[0], left[1] - right[1]
        if turn and (step := -gap / turn) > 0:
            self.crossings.add(self.at[0] + step)
        elif turn and step <= 0 and self.at[0] == _START:
            raise _Unread  # It turns before or where the walk starts.
        decisive = gap or turn
        return (decisive > 0) - (decisive < 0)

    def number(self, node: ast.expr) -> Fraction | None:
        """A number written in the formula or held by a constant, with every digit."""
        from .source_completeness import (
            _formula_expression_source,
            _rulespec_runtime_decimal,
        )

        match node:
            case ast.Constant(value=value) if type(value) in (int, float):
                written = _formula_expression_source(node)
                return Fraction(Decimal(written.replace("_", "")))
            case ast.Name(id=name) if name in self.constants:
                value = _rulespec_runtime_decimal(self.constants[name])
                if value is None:
                    raise _Unread
                return Fraction(value)
        return None

    def amount(self, node: ast.expr) -> _Line:
        if (number := self.number(node)) is not None:
            if number not in self.shape.numbers:
                raise _Unread
            return number, Fraction(0)
        match node:
            case ast.Name(id=name):
                if (value := self.named(name, self.amount)) is not None:
                    return value
                self.amounts.add(frozenset({name}))
                return self.at
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                value, slope = self.amount(operand)
                return -value, -slope
            case ast.BinOp(op=ast.Add()) if names := self.sum_of_amounts(node):
                self.amounts.add(names)
                return self.at
            case ast.BinOp(left=left, op=operator, right=right):
                a, s = self.amount(left)
                if (
                    isinstance(operator, ast.Div)
                    and self.number(right) == self.shape.divisor
                ):
                    b, t = self.shape.divisor, Fraction(0)
                else:
                    b, t = self.amount(right)
                match operator:
                    case ast.Add():
                        return _exact(a + b), _exact(s + t)
                    case ast.Sub():
                        return _exact(a - b), _exact(s - t)
                    case ast.Mult() if not (s and t):
                        return _exact(a * b), _exact(a * t + b * s)
                    case ast.Div() if b and not t:
                        return _exact(a / b), _exact(s / b)
            case ast.Call(
                func=ast.Name(id="min" | "max" as name), args=[_, _, *_] as args
            ) if not node.keywords:
                values = [self.amount(argument) for argument in args]
                best = values[0]
                for value in values[1:]:
                    if self.order(value, best) == (1 if name == "max" else -1):
                        best = value
                return best
            case ast.IfExp(test=test, body=body, orelse=orelse):
                return self.amount(body if self.truth(test) else orelse)
        raise _Unread

    def sum_of_amounts(self, node: ast.expr) -> frozenset[str] | None:
        """The names in ``a + b + c``, when each is an input and is there once."""
        names = []
        while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            names.append(node.right)
            node = node.left
        names.append(node)
        if not all(
            isinstance(name, ast.Name)
            and name.id not in self.constants
            and name.id not in self.branches
            and self.rule_text(name.id) is None
            for name in names
        ):
            return None
        distinct = frozenset(name.id for name in names)
        return distinct if len(distinct) == len(names) else None

    def truth(self, node: ast.expr) -> bool:
        match node:
            case ast.Constant(value=bool() as value):
                return value
            case ast.UnaryOp(op=ast.Not(), operand=operand):
                return not self.truth(operand)
            case ast.BoolOp(op=operator, values=values):
                found = [self.truth(value) for value in values]
                return all(found) if isinstance(operator, ast.And) else any(found)
            case ast.Name(id=name):
                if name in self.constants:
                    if isinstance(self.constants[name], bool):
                        return self.constants[name]
                    raise _Unread
                if (value := self.named(name, self.truth)) is not None:
                    return value
            case ast.Compare(left=left, ops=operators, comparators=comparators):
                sides = [self.amount(side) for side in (left, *comparators)]
                return all(
                    self.compare(operator, self.order(a, b))
                    for operator, a, b in zip(operators, sides, sides[1:], strict=False)
                )
        raise _Unread

    def compare(self, operator: ast.cmpop, order: int) -> bool:
        match operator:
            case ast.Lt():
                return order < 0
            case ast.LtE():
                return order <= 0
            case ast.Gt():
                return order > 0
            case ast.GtE():
                return order >= 0
            case ast.Eq():
                return order == 0
            case ast.NotEq():
                return order != 0
        raise _Unread


def _stated(shape: FormulaShape, at: _Line) -> set[_Line]:
    """What the sentence gives there, and where it bends, whatever the formula.

    Below nothing, a capped quarter may be negative or nothing.
    """

    (x, slope), rate, nothing = at, shape.rate, (Fraction(0), Fraction(0))
    if (limit := shape.limit) is not None:
        above = x > limit or (x == limit and slope)
        return {((x - limit) * rate, slope * rate) if above else nothing}
    if x > shape.cap / rate or (x == shape.cap / rate and slope):
        return {(shape.cap, Fraction(0))}
    share = (x * rate, slope * rate)
    return {share, nothing} if x < 0 or (x == 0 and not slope) else {share}


def formula_states_shape(
    shape: FormulaShape,
    text: str,
    constants: Mapping[str, object],
    rule_text: Callable[[str], str | None],
) -> bool:
    """Whether the rule gives what the sentence states, for every amount.

    ``text`` is the rule's whole formula and ``rule_text`` the formula of another
    rule that it reads. Only one amount may be unknown. A number that the sentence
    doesn't print, a quotient that the runtime would round, a call, a further operand
    or a further condition isn't read, so it refuses the formula.
    """

    bend = shape.limit if shape.limit is not None else shape.cap / shape.rate
    amounts: set[frozenset[str]] = set()
    place = _START
    # A formula that turns more often than this isn't one of the shapes.
    for _step in range(64):
        for slope in (0, 1):
            at = (place, Fraction(slope))
            reader = _Reader(shape, constants, rule_text, at)
            try:
                if reader.text(text, reader.amount) not in _stated(shape, at):
                    return False
            except (_Unread, ArithmeticError, RecursionError, ValueError):
                return False
            amounts |= reader.amounts
        ahead = {turn for turn in reader.crossings | {bend, 0} if turn > place}
        if not ahead:
            return len(amounts) == 1 and shape.is_its_amount(*amounts)
        place = Fraction(min(ahead))
    return False
