"""Two exact sentences of New Zealand law, and the one formula each states.

``source_completeness._formula_clause_readings`` gives no reading without label
numbers to a clause that states an operation it can't read. These sentences are the
exception. Each is matched whole, so any added word closes the reading, and the
rule's whole formula, with every branch, must be the function that the sentence
states: the reduction above a limit, or a quarter up to a cap.
"""

import ast
import re
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

_AMOUNT = r"\$(\d+(?:,\d{3})*(?:\.\d+)?)"
_REDUCTION = (
    r"(?:Income Test \d means that )?the applicable rate of benefit must be reduced by"
    r" (\d{1,2}) cents for every \$1 of (?:the )?total income of the beneficiary and"
    r" the beneficiary['’]s spouse or partner that is more than"
)
_ONE_LIMIT = re.compile(rf"{_REDUCTION} {_AMOUNT} a week\.?", re.IGNORECASE)
_KIND = r"((?:if|for|in) [^$;.—]+?)"
_TWO_LIMITS = re.compile(
    rf"{_REDUCTION},? ?[-–—]+ ?\(?a\)? {_KIND},? {_AMOUNT} a week[;,]?(?: or| and)?"
    rf" \(?b\)? {_KIND},? {_AMOUNT} a week\.?",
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
_NEXT_SUBSECTION = re.compile(r"\s*(?:\Z|\n\s*\(?\d+[A-Z]*\)?(?=\s))")
_NEGATION = re.compile(
    r"\b(?:not?|non|neither|never|other|without|except|exclud\w*|unless)\b"
)
_CITATION = re.compile(
    r"\b(?:clause|part|schedule|section|subsection) \d+\b", re.IGNORECASE
)
_OTHER_CASE = re.compile(r"in any other case", re.IGNORECASE)
# Words of a paragraph that don't say which kind of benefit it is about.
_COMMON_WORDS = frozenset(
    "applicable beneficiary benefit case clause income limit part payable person rate"
    " rates schedule section stated test that under week weekly which with zealand".split()
)


def _number(text: str) -> Fraction:
    return Fraction(text.replace(",", ""))


@dataclass(frozen=True)
class FormulaShape:
    """The numbers of a matched sentence, with the kind of benefit of each limit."""

    rate: Fraction
    limits: tuple[tuple[str, Fraction], ...] = ()
    cap: Fraction | None = None


def formula_shape(
    row: str, start: int, end: int, unread: Callable[[str], object]
) -> FormulaShape | None:
    """The shape of the clause at these places of its row, or ``None``.

    A reduction must be the whole row, and a quarter a whole subsection.
    ``unread`` finds an operation in the words for a kind of benefit.
    """

    # A row of a definition is one sentence, so a long row is no reduction.
    text = " ".join(row.split()) if len(row) < 2000 else ""
    if one := _ONE_LIMIT.fullmatch(text):
        return FormulaShape(Fraction(int(one[1]), 100), (("", _number(one[2])),))
    if two := _TWO_LIMITS.fullmatch(text):
        kinds = (two[2], two[4])
        if any(
            unread(kind)
            or re.search(r"\d", _CITATION.sub("", kind))
            or (_NEGATION.search(kind.lower()) and not _OTHER_CASE.fullmatch(kind))
            for kind in kinds
        ):
            return None
        return FormulaShape(
            Fraction(int(two[1]), 100),
            ((two[2], _number(two[3])), (two[4], _number(two[5]))),
        )
    quarter = _QUARTER.fullmatch(" ".join(row[start:end].split()))
    if quarter and _NEXT_SUBSECTION.match(row, end):
        return FormulaShape(Fraction(1, 4), cap=_number(quarter[1]))
    return None


class _Unread(Exception):
    """The formula has a part that the proof doesn't read."""


# A value at a point: how much it is there, and how fast it grows to the right.
_Line = tuple[Fraction, Fraction]


@dataclass
class _Reader:
    """Evaluates a rule's formula where its one unknown amount is ``at``.

    ``crossings`` collects the places to the right where a comparison that was
    made on the way can turn out differently. Up to the nearest one, the formula
    is the line that was found.
    """

    constants: Mapping[str, object]
    rule_text: Callable[[str], str | None]
    at: _Line
    condition: bool | None
    crossings: set[Fraction] = field(default_factory=set)
    amounts: set[frozenset[str]] = field(default_factory=set)
    conditions: set[tuple[str, ...]] = field(default_factory=set)
    branches: dict[str, str] = field(default_factory=dict)
    open_rules: tuple[str, ...] = ()

    def text(self, text: str, read: Callable) -> object:
        """Read a formula text, whose conditionals aren't Python's."""
        from .source_completeness import (
            _first_formula_branch_node,
            _formula_branch_spans_expression,
            _parse_formula_expression,
        )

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
        decisive = gap or turn
        return (decisive > 0) - (decisive < 0)

    def amount(self, node: ast.expr) -> _Line:
        zero = Fraction(0)
        match node:
            case ast.Constant(value=value) if type(value) in (int, float):
                return Fraction(str(value)), zero
            case ast.Name(id=name):
                if name in self.constants:
                    value = self.constants[name]
                    try:
                        if isinstance(value, bool):
                            raise ValueError
                        return Fraction(str(value)), zero
                    except ValueError:
                        raise _Unread from None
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
                (a, s), (b, t) = self.amount(left), self.amount(right)
                match operator:
                    case ast.Add():
                        return a + b, s + t
                    case ast.Sub():
                        return a - b, s - t
                    case ast.Mult() if not (s and t):
                        return a * b, a * t + b * s
                    case ast.Div() if b and not t:
                        return a / b, s / b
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
                return self.free_condition(name)
            case ast.Compare(
                left=ast.Name(id=name),
                ops=[ast.Eq()],
                comparators=[ast.Constant(value=str() as value)],
            ) if name not in self.constants and self.rule_text(name) is None:
                return self.free_condition(name, value)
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

    def free_condition(self, *words: str) -> bool:
        if self.condition is None:
            raise _Unread
        self.conditions.add(words)
        return self.condition


def _stated(shape: FormulaShape, limit: Fraction | None, at: _Line) -> set[_Line]:
    """What the sentence gives there, and where it bends, whatever the formula.

    Below nothing, a capped quarter may be negative or nothing.
    """

    (x, slope), rate, nothing = at, shape.rate, (Fraction(0), Fraction(0))
    if limit is not None:
        above = x > limit or (x == limit and slope)
        return {((x - limit) * rate, slope * rate) if above else nothing}
    if x > shape.cap / rate or (x == shape.cap / rate and slope):
        return {(shape.cap, Fraction(0))}
    share = (x * rate, slope * rate)
    return {share, nothing} if x < 0 or (x == 0 and not slope) else {share}


def _gives(
    shape: FormulaShape,
    limit: Fraction | None,
    text: str,
    readers: Callable[[_Line], _Reader],
) -> Iterator[_Reader]:
    """The readers of one walk over all amounts, or ``_Unread`` at a wrong value."""

    bends = {limit if limit is not None else shape.cap / shape.rate, Fraction(0)}
    place = Fraction(-(10**15))
    # A formula that turns more often than this isn't one of the shapes.
    for _step in range(64):
        for slope in (0, 1):
            at = (place, Fraction(slope))
            reader = readers(at)
            if reader.text(text, reader.amount) not in _stated(shape, limit, at):
                raise _Unread
            yield reader
        ahead = {turn for turn in reader.crossings | bends if turn > place}
        if not ahead:
            return
        place = min(ahead)
    raise _Unread


def formula_states_shape(
    shape: FormulaShape,
    text: str,
    constants: Mapping[str, object],
    rule_text: Callable[[str], str | None],
) -> bool:
    """Whether the rule gives what the sentence states, for every amount.

    ``text`` is the rule's whole formula and ``rule_text`` the formula of another
    rule that it reads. Exactly one amount may be unknown, or one sum of amounts.
    With two limits, exactly one condition may be, and its name must share a word
    with the kind of benefit whose limit it selects. Rounding, a call, a further
    operand or a further condition isn't read, so it refuses the formula.
    """

    limits = shape.limits or (("", None),)
    orders = [(limits[0][1], limits[-1][1]), (limits[-1][1], limits[0][1])]
    for turned, order in enumerate(orders[: len(limits)]):
        amounts, conditions = set(), set()
        try:
            for condition, limit in zip((True, False), order, strict=True):
                for reader in _gives(
                    shape,
                    limit,
                    text,
                    lambda at, condition=condition: _Reader(
                        constants,
                        rule_text,
                        at,
                        condition if len(limits) == 2 else None,
                    ),
                ):
                    amounts |= reader.amounts
                    conditions |= reader.conditions
        except (_Unread, RecursionError):
            continue
        if len(amounts) != 1:
            return False
        if len(limits) == 1:
            return True
        if limits[0][1] == limits[1][1] and len(conditions) < 2:
            return True
        return len(conditions) == 1 and _names_kind(
            " ".join(*conditions), limits[turned][0], limits[1 - turned][0]
        )
    return False


def _names_kind(condition: str, kind: str, other: str) -> bool:
    """Whether the condition's name is about this kind of benefit only."""

    words = re.sub(r"[\W_]+", " ", condition.lower())
    if _NEGATION.search(words):
        return False
    named = set(words.split()) - _COMMON_WORDS
    kinds, others = (
        {word for word in re.findall(r"[a-zāēīōū]{4,}", text.lower())}
        for text in (kind, other)
    )
    return bool(named & (kinds - others)) and not named & (others - kinds)
