"""Ask the reviewer whether a yes/no gives two printed amounts to the right groups.

"Resources may not exceed $A, or $B for a household with C" names two groups. Which
words belong to which amount is for a reader to say, so this module only puts side by
side what the rule does and what the source prints. It may miss a rule.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator, Mapping
from decimal import Decimal
from typing import Any

from . import source_completeness as sc

_MOST_QUESTIONS = 5
_LONG = 400
_SENTENCE_END = re.compile(
    r"(?<!\bSec)(?<!\bP\.L)[.!?][\"”’)]*\s+(?=[\"“(]?[A-Z0-9$£€])"
    r"|\n\s*\n|\n(?=\s*(?:\(\w{1,4}\)|[-•*]\s))"
)
_NAMES = re.compile(r"(?:not )?\w+(?: (?:and|or) (?:not )?\w+)*")
_Limits = Mapping[str, Decimal | None]
_Choices = Iterator[tuple[str, Decimal | None, Decimal | None]]


def limit_questions(
    payload: Mapping[str, Any],
    source_text: str,
    extract_numbers: sc.NumericOccurrenceExtractor,
) -> list[tuple[str, str]]:
    """The yes/no and the text of each question, five at most."""

    formulas = {
        str(rule["name"]): str(max(rule["versions"], key=_start).get("formula") or "")
        for rule in payload.get("rules") or ()
        if rule.get("versions")
    }
    limits = {name: _decimal(formula) for name, formula in formulas.items()}
    choices = {
        (name, *choice): None
        for name, formula in formulas.items()
        for choice in _choices(sc._mask_formula_comments(formula), limits)
    }
    printed: dict[Decimal | None, list[int]] = {}
    for number in extract_numbers(source_text) if choices else ():
        for value in {_decimal(number.value), _decimal(number.source_value)}:
            printed.setdefault(value, []).append(number.start)
    questions = [
        (
            condition,
            f"[complete-source-unit:tests] A question for the reviewer: `{name}` takes "
            f"{yes:,f} for a yes of `{condition}` and {no:,f} for a no. The source "
            f"says: {_sentences(source_text, printed[yes], printed[no])}. Is it this "
            "way round?",
        )
        for name, condition, yes, no in choices
        if yes != no and yes in printed and no in printed
    ]
    return questions[:_MOST_QUESTIONS]


def _choices(formula: str, limits: _Limits) -> _Choices:
    """Every ``if condition: amount else: amount`` of a formula, also inside another."""

    if (node := sc._first_formula_branch_node(formula)) is None:
        yield from _either_or(formula, limits)
        return
    for part in (*node.choices, formula[node.end :]):
        yield from _choices(part, limits)
    condition = " ".join(node.selectors[-1].split())
    if set(node.patterns) in (set(), {"true", "false"}) and _NAMES.fullmatch(condition):
        yes, no = (_amount(choice, limits) for choice in node.choices[-2:])
        if node.patterns[:1] == ("false",):
            yes, no = no, yes
        yield condition, yes, no


def _either_or(formula: str, limits: _Limits) -> _Choices:
    """The same as ``(condition and x <= amount) or (not condition and x <= amount)``."""

    for node in ast.walk(sc._parse_formula_expression(formula) or ast.Module()):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            sides = {
                ast.unparse(value): _amount(ast.unparse(part), limits)
                for part in node.values
                if isinstance(part, ast.BoolOp)
                for value in part.values
            }
            for condition, yes in sides.items():
                yield condition, yes, sides.get(f"not {condition}")


def _amount(text: str, limits: _Limits) -> Decimal | None:
    """The one amount that an answer reads, if it reads one. 0 and 1 don't count."""

    found = {
        limits.get(node.id) if isinstance(node, ast.Name) else _decimal(node.value)
        for node in ast.walk(sc._parse_formula_expression(text) or ast.Module())
        if isinstance(node, (ast.Name, ast.Constant))
    } - {None, Decimal(0), Decimal(1)}
    return found.pop() if len(found) == 1 else None


def _sentences(text: str, yes: list[int], no: list[int]) -> str:
    """A sentence with both amounts, or else the first sentence with each."""

    ends = [0, *(match.end() for match in _SENTENCE_END.finditer(text)), len(text)]
    starts = {at: max(end for end in ends if end <= at) for at in (*yes, *no)}
    both = {starts[at] for at in yes} & {starts[at] for at in no}
    shown = []
    for places in (yes, no):
        at = next((at for at in places if starts[at] in both), places[0])
        start = max(starts[at], at - _LONG)
        end = min([at + _LONG, *(end for end in ends if end > at)])
        shown.append(f"`{' '.join(text[start:end].split()).replace('`', chr(39))}`")
    return " and ".join(dict.fromkeys(shown))


def _start(version: Mapping[str, Any]) -> str:
    return str(version.get("effective_from"))


def _decimal(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value).replace("_", "").strip())
    except ArithmeticError:
        return None
