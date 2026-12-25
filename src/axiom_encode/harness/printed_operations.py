"""Whether a rule works out something else than the line of a form that it stands for.

The formula check asks whether a test case shows the printed operation, not what else
the formula does. The engine's record supplies values that the check can't work out, so
a record doesn't count for a rule that differs from its line.

A line begins with "Line 3:" or "Line 3 is" and runs to the next one. It's compared only
if a small grammar reads it to its last word: lines and named amounts, numbers, plus,
minus, times, divided by, a percentage of, the sum, product, greater or lesser of two, a
cap ("but not more than", "maximum") and a floor of zero. The formula, with the rules
that it reads put in, must then give the same amount as the words for 400 made-up sets
of amounts. None is below zero: rules guard an amount with `max(0, ...)`. Where the words can be taken in two ways, such as
"5% of line 2 plus line 3", either will do.

One word left over, such as a condition, a rounding or a "do not", and the record counts
as it does without this comparison. So it does where the formula or the rule can't be
compared: a "match", another function, a quotation from outside the line, or a printed
amount that the formula has under another name.

An added limit or condition may be printed elsewhere on the page. It's only refused
where every other line can be read too.

All that holds for a person, whose record counts without this comparison. For a rule
about a tax unit, a household or another entity no record counts without it. There every
doubt refuses the record: the line must have one reading, the formula must always give
the amount that it prints, and the lines that it names must be readable too. Two more
forms are read for them, a condition ("For a covered person, ..." or "The credit of a
covered trust is ...") and an amount such as "the income of the trust".
"""

from __future__ import annotations

import ast
import copy
import itertools
import operator
import random
import re
from collections.abc import Iterator, Mapping
from decimal import Decimal
from fractions import Fraction
from typing import Any

# A line begins with "Line 3:" or "Line 3 is".
_LINE = re.compile(r"(?:\A|(?<=[.;:\n]))[ \t]*Line\s+(\w+)(?::|\s+is\b)", re.I)
_ZERO = r"[\"“]?(?:0|zero)\b[\"”]?"
_NEGATIVE = r"\bif\s+(?:(?:the\s+result|it)\s+is\s+)?"
_NUMBER = r"\$?\d+(?:,\d\d\d)*(?:\.\d+)?"
# Each kind of token. ``{names}`` are the amounts that the module knows.
_TOKENS = rf"""(?:
    (?P<skip>\A(?:enter|add:) | \b(?:the|an?|your)\b | ,\s*encoded\s+as\s+{_NUMBER}
        | \({_NEGATIVE}negative,\s+show\s+in\s+brackets\))
    | (?P<floor>[.,]?\s*\(?(?:\bfloored\s+at
        | {_NEGATIVE}(?:negative|less\s+than\s+zero|zero\s+or\s+less),\s+enter)\s+{_ZERO}\)?)
    | (?P<max>[.,]?\s*\b(?:but\s+not|do\s+not\s+enter)\s+less\s+than\b)
    | (?P<min>[.,]?\s*\b(?:but\s+not|do\s+not\s+enter)\s+more\s+than\b | ,\s*maximum\b)
    | \bline[\s_]+(?P<line>\d+[a-z]?|[a-z])\b
    | (?P<name>{{names}})
    | (?P<share>{_NUMBER}\s*(?:%|per\s?cent))\s+of\b
    | (?P<number>{_NUMBER}(?:\s*(?:%|per\s?cent\b))?|\bzero\b)
    | (?P<sign>\+|\bplus\b|(?<=\s)[−–-](?=\s)|\bminus\b|[×*]|\btimes\b|\bmultiplied\s+by\b
        |[÷/]|\bdivided\s+by\b)
    | (?P<two>\badd\b(?!:)|\b(?:(?:sum|total|product|(?:less|low|small)er
        |(?:great|high|larg)er)\s+of|subtract|multiply|divide)\b)
    | (?P<word>[()]|\b(?:and|from|by)\b)
    )\s*"""
_SIGNS = {
    **dict.fromkeys(("+", "plus"), ast.Add),
    **dict.fromkeys(("−", "–", "-", "minus"), ast.Sub),
    **dict.fromkeys(("×", "*", "times", "multiplied by"), ast.Mult),
    **dict.fromkeys(("÷", "/", "divided by"), ast.Div),
}
# An operation on two amounts, and the word between them.
_OF_TWO = {
    **{"add": (ast.Add, "and"), "sum of": (ast.Add, "and")},
    **{"total of": (ast.Add, "and"), "product of": (ast.Mult, "and")},
    **{"subtract": (ast.Sub, "from"), "multiply": (ast.Mult, "by")},
    "divide": (ast.Div, "by"),
}
_WORK = {
    **{ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul},
    **{ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt},
    **{ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne},
    **{ast.Div: operator.truediv, ast.USub: operator.neg, ast.Not: operator.not_},
}
_PICKS = {"min": min, "max": max}
_READABLE = (
    *(ast.Constant, ast.Name, ast.expr_context, ast.IfExp, ast.BinOp, ast.UnaryOp),
    *(ast.BoolOp, ast.boolop, ast.Compare, ast.Call, *_WORK),
)


class _Unread(Exception):
    """Words or a formula that this comparison doesn't read."""


def _pick(limit: str, *amounts: ast.expr) -> ast.expr:
    return ast.Call(ast.Name(limit), [*amounts], [])


def _number(text: str) -> ast.expr:
    if text.casefold() == "zero":
        return ast.Constant(0)
    figure = Decimal(re.sub(r"[^\d.]", "", text))
    return ast.Constant(figure if text[-1].isdigit() else figure / 100)


class _Page:
    """The lines of a source text, each read into the expressions that it can mean."""

    def __init__(
        self,
        text: str,
        names: set[str],
        rules: Mapping[str, Any],
        gate: tuple[str, set[str]] | None = None,
    ) -> None:
        self.rules, self.gate = rules, gate
        self.names = {
            " ".join(n.casefold().replace("_", " ").split()): n for n in names
        }
        if gate is not None:
            for *owner, amount in map(str.split, [*self.names]):
                for article in ("the", "a", "an", "your"):
                    self.names.setdefault(
                        " ".join((amount, "of", article, *owner)),
                        self.names[" ".join((*owner, amount))],
                    )
        longest = sorted(filter(None, self.names), key=len, reverse=True)
        printed = "|".join(r"[\s_]+".join(map(re.escape, n.split())) for n in longest)
        self.token = re.compile(
            _TOKENS.format(names=rf"\b(?:{printed})\b"), re.I | re.VERBOSE
        )
        heads = [(m.start(), m.end(), m[1]) for m in _LINE.finditer(text)]
        ends = [start for start, _end, _number in heads] + [len(text)]
        self.lines = [(0, "", text[: ends[0]])] + [
            (start, number.casefold(), text[end:stop])
            for (start, end, number), stop in zip(heads, ends[1:], strict=True)
        ]
        # The lines that another line names, by a name such as "line 2".
        self.named: dict[str, list[ast.expr]] = {}

    def read(self, words: str) -> list[ast.expr]:
        """Each way to read all of the words, or none."""
        words, found, at = words.strip().removesuffix("."), [], 0
        facts, at = self._facts(words)
        while at < len(words):
            token = self.token.match(words, at)
            if token is None:
                return []
            if (kind := str(token.lastgroup)) != "skip":
                found.append((kind, " ".join(token[kind].casefold().split())))
            at = token.end()
        # Each of these can have two readings.
        nested = sum(kind in ("share", "two") for kind, _text in found)
        if nested > 4 or len(found) > 60:
            return []
        try:
            readings = list(self._limited([*found, ("end", "")]))
        except _Unread:
            return []
        if facts:
            gate = ast.BoolOp(ast.And(), facts)
            readings = [ast.IfExp(gate, r, ast.Constant(0)) for r in readings]
        return list({ast.dump(reading): reading for reading in readings}.values())

    def _facts(self, words: str) -> tuple[list[ast.expr], int]:
        """The facts of a printed condition, and where the words after it start."""
        name, known = self.gate or ("", set())
        own = r"[\s_]+".join(map(re.escape, name.split("_")))
        said = re.match(
            r"for\s+(?:an?|the)\s+([\w\s]+),\s*"
            rf"|(?:the\s+)?{own}\s+of\s+(?:an?|the)\s+([\w\s]+?)\s+is\s+",
            words,
            re.I,
        )
        if self.gate is None or said is None:
            return [], 0
        printed = {*(said[1] or said[2]).casefold().split()}
        telling = {f: {*f.casefold().split("_")} - {"is", "has"} for f in known}
        held = sorted(fact for fact in telling if telling[fact] <= printed)
        if printed != set().union(*(telling[fact] for fact in held)):
            return [], 0
        return [ast.Name(fact) for fact in held], said.end()

    def _limited(self, found) -> Iterator[ast.expr]:
        pending = list(self._sums(found, 0))
        while pending:
            amount, at = pending.pop()
            kind = found[at][0]
            if kind == "end":
                yield amount
            elif kind == "floor":
                pending.append((_pick("max", amount, ast.Constant(0)), at + 1))
            elif kind in _PICKS:
                pending += [
                    (_pick(kind, amount, limit), end)
                    for limit, end in self._amounts(found, at + 1)
                ]

    def _sums(self, found, at) -> Iterator[tuple[ast.expr, int]]:
        # "a × b + c" is read. In "a + b × c" the words don't say what comes first.
        pending = [(*first, True) for first in self._amounts(found, at)]
        while pending:
            left, at, product = pending.pop()
            yield left, at
            kind, text = found[at]
            sign = _SIGNS.get(text) if kind == "sign" else None
            again = product and sign in (ast.Mult, ast.Div)
            if sign in (ast.Add, ast.Sub) or again:
                pending += [
                    (ast.BinOp(left, sign(), right), end, again)
                    for right, end in self._amounts(found, at + 1)
                ]

    def _amounts(self, found, at) -> Iterator[tuple[ast.expr, int]]:
        kind, text = found[at]
        if kind == "line":
            yield self._line(text), at + 1
        elif kind == "name":
            yield ast.Name(self.names[" ".join(re.split(r"[\s_]+", text))]), at + 1
        elif kind == "number":
            yield _number(text), at + 1
        elif kind == "share":
            for amount, end in self._sums(found, at + 1):
                yield ast.BinOp(_number(text), ast.Mult(), amount), end
        elif text == "(":
            for amount, end in self._sums(found, at + 1):
                if found[end][1] == ")":
                    yield amount, end + 1
        elif kind == "two":
            limit = "max" if text[:4] in ("grea", "high", "larg") else "min"
            sign, between = _OF_TWO.get(text, (None, "and"))
            for first, middle in self._sums(found, at + 1):
                if found[middle][1] != between:
                    continue
                for second, end in self._sums(found, middle + 1):
                    if sign is None:
                        yield _pick(limit, first, second), end
                    elif between == "from":
                        yield ast.BinOp(second, sign(), first), end
                    else:
                        yield ast.BinOp(first, sign(), second), end

    def _line(self, number: str) -> ast.expr:
        """The amount of a line: what is printed there, or the amount with its name."""
        line, name = f"line {number}", self.names.get(f"line {number}")
        printed = [words for _start, other, words in self.lines if other == number]
        if line not in self.named and len(printed) == 1:
            # A line that names itself has no reading.
            self.named[line] = []
            self.named[line] = self.read(printed[0])
        if len(self.named.get(line, ())) == 1 and (name is None or name in self.rules):
            return ast.Name(line)
        if printed and name is None:
            raise _Unread
        return ast.Name(name or line)


class _PutIn(ast.NodeTransformer):
    """An expression with the lines, the rules and the numbers of the law put in."""

    def __init__(self, rules, case, numbers, lines) -> None:
        self.rules, self.case, self.numbers, self.lines = rules, case, numbers, lines
        # The rules that were put in, and those that can't be: each stays an amount.
        self.read: set[str] = set()
        self.unread: set[str] = set()
        # Each rule is put in where it is read, so a long chain has an end here.
        self.left = 60

    def formula(self, text: str) -> ast.expr:
        from . import source_completeness as s

        branch = s._parse_first_formula_branch_node(text)
        if branch is None:
            node = s._parse_formula_expression(text)
            if node is None:
                raise _Unread
            return self.visit(node)
        if branch.kind != "if" or (text[: branch.start] + text[branch.end :]).strip():
            raise _Unread
        *choices, last = map(self.formula, branch.choices)
        conditions = map(self.formula, branch.selectors)
        for condition, choice in reversed([*zip(conditions, choices, strict=True)]):
            last = ast.IfExp(condition, choice, last)
        return last

    def generic_visit(self, node: ast.AST) -> ast.AST:
        if not isinstance(node, _READABLE):
            raise _Unread
        return super().generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        if not isinstance(node.value, int | float | Decimal):
            raise _Unread
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        limit = node.func.id if isinstance(node.func, ast.Name) else None
        if limit not in _PICKS or node.keywords or len(node.args) < 2:
            raise _Unread
        return _pick(limit, *map(self.visit, node.args))

    def visit_Name(self, node: ast.Name) -> ast.expr:
        from . import source_completeness as s

        name = node.id
        if name in ("true", "false"):
            return ast.Constant(name == "true")
        if name in self.numbers:
            return self.visit_Constant(ast.Constant(self.numbers[name]))
        if name not in self.rules and name not in self.lines:
            return ast.Name(name)
        self.left -= 1
        if name in self.lines:
            if self.left < 0:
                raise _Unread
            return self.visit(copy.deepcopy(self.lines[name][0]))
        text = s._rule_formula_text_for_case(self.rules[name], self.case)
        self.read.add(name)
        try:
            if text is None or self.left < 0:
                raise _Unread
            return self.formula(text)
        except _Unread:
            self.unread.add(name)
            return ast.Name(name)


def _value(node: ast.expr, amounts: Mapping[str, Any], picked: list[int]) -> Any:
    """The amount of an expression. ``picked`` gets each choice that it makes."""

    def of(part: ast.expr) -> Any:
        return _value(part, amounts, picked)

    match node:
        case ast.Constant(value):
            return Fraction(str(value)) if type(value) is not bool else value
        case ast.Name(name):
            return amounts[name]
        case ast.IfExp(condition, choice, other):
            picked.append(bool(of(condition)))
            return of(choice if picked[-1] else other)
        case ast.BoolOp(ast.And(), parts):
            return all(map(of, parts))
        case ast.BoolOp(_, parts):
            return any(map(of, parts))
        case ast.UnaryOp(sign, part):
            return _WORK[type(sign)](of(part))
        case ast.Compare(left, [sign], [right]) | ast.BinOp(left, sign, right):
            shared, among = of(left), of(right)
            if isinstance(sign, ast.Div) and among <= 0:
                # No form says what a share among nobody is, and a rule may guard it.
                raise ZeroDivisionError
            return _WORK[type(sign)](shared, among)
        case ast.Call(ast.Name(limit), parts):
            values = [*map(of, parts)]
            picked.append(values.index(value := _PICKS[limit](values)))
            return value
    raise _Unread


def _names_and_numbers(tree: ast.expr) -> tuple[set[str], set[str], set[Any]]:
    """The amounts, the facts of the conditions and the numbers of an expression."""
    conditions, names, numbers = [], [], set()
    for node in ast.walk(tree):
        match node:
            case ast.IfExp(condition):
                conditions.append(condition)
            case ast.BoolOp(_, parts):
                conditions += parts
            case ast.UnaryOp(ast.Not(), part):
                conditions.append(part)
            case ast.Name(name) if name not in _PICKS:
                names.append(node)
            case ast.Constant(value):
                numbers.add(Fraction(str(value * 1)))
    places = {id(condition) for condition in conditions}
    amounts = {node.id for node in names if id(node) not in places}
    return amounts, {node.id for node in names} - amounts, numbers


def _differs(printed: ast.expr, formula: ast.expr, everywhere: bool) -> bool | None:
    """Whether the formula gives another amount than the words, or None in doubt."""
    asked, conditions, figures = _names_and_numbers(printed)
    used, facts, numbers = _names_and_numbers(formula)
    facts = sorted((facts | conditions) - asked - used)
    if len(facts) > 4:
        return None
    if used - asked and (asked - used or figures - numbers - {0}):
        # The formula may have a printed amount under another name.
        return None
    chance = random.Random(0)
    digits = len(str(int(max(figures | numbers | {1})))) + 4
    # For each printed case, such as "over the cap", whether the two agree.
    agree: dict[tuple[int, ...], list[bool]] = {}
    for _ in range(400):
        amounts = {
            name: Fraction(
                chance.randrange(10**9, 10 ** (digits + 9)),
                10 ** chance.randint(9, digits + 9),
            )
            for name in sorted(asked | used)
        }
        if everywhere:
            # Whole amounts and nothing: a rule may ask for at least 1.
            amounts = {name: int(amount) for name, amount in amounts.items()}
        for held in itertools.product((True, False), repeat=len(facts)):
            given, picked = amounts | dict(zip(facts, held)), []
            try:
                wanted = _value(printed, given, picked)
                same = _value(formula, given, []) == wanted
            except ZeroDivisionError:
                continue
            agree.setdefault(tuple(picked), []).append(same)
    if everywhere:
        return not all(map(all, agree.values())) if agree else None
    # A case that few of the amounts reach says nothing.
    return not all(any(same) or len(same) < 30 for same in agree.values())


def contradicts_the_print(
    name: str,
    case: dict[str, Any],
    branch: Any,
    *,
    source_text: str,
    rules: Mapping[str, dict[str, Any]],
    numbers: Mapping[str, Any],
) -> bool:
    """Whether a rule surely gives another amount than the line of ``branch`` prints.

    For another entity than a person, also whether that can't be told. ``numbers`` are
    the numbers of the law by name.
    """
    from . import source_completeness as s

    def quotes(rule: str) -> list[str]:
        return [
            " ".join(excerpt.casefold().split())
            for _path, _citation, excerpt in s._rule_source_excerpt_atoms(rules[rule])
        ]

    def holds(words: str, *readers: str) -> bool:
        """Whether every quotation of the rules is in the words."""
        words = " ".join(words.casefold().split())
        return all(quote in words for reader in readers for quote in quotes(reader))

    formula = _PutIn(rules, case, numbers, {})
    tree = formula.visit(ast.Name(name))
    given = {re.split(r"[#.]", str(key))[-1] for key in case.get("input") or ()}
    amounts, facts, _numbers = _names_and_numbers(tree)
    known = {*rules, *given, *amounts, *facts}
    doubt = rules[name].get("entity") != "Person"
    page = _Page(source_text, known, rules, (name, facts) if doubt else None)
    at = max(i for i, line in enumerate(page.lines) if line[0] <= branch.start)
    start, _number, words = page.lines[at]
    stop = page.lines[at + 1][0] if page.lines[at + 1 :] else len(source_text)
    readings = page.read(words)
    if not holds(source_text[start:stop], name):
        return doubt
    # Where other words are left on the page, they may print a limit or a condition.
    everywhere = doubt or (
        holds(source_text, *formula.read)
        and all(page.read(line) for _start, _number, line in page.lines if line.strip())
    )
    if doubt and len(readings) != 1:
        return True
    for reading in readings:
        printed = _PutIn(rules, case, numbers, page.named)
        try:
            wanted = printed.visit(reading)
            surely = _differs(wanted, tree, everywhere)
        except _Unread:
            return doubt
        if doubt:
            # A rule that the words need is only as right as its own line.
            return surely is not False or bool(printed.read)
        if not surely or formula.unread - printed.unread:
            return False
    return bool(readings)
