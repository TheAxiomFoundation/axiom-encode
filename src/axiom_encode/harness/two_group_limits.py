"""Ask the reviewer whether a yes/no gives two printed amounts to the right groups.

"Resources may not exceed $A, or $B for a household with C" names two groups. Which
words belong to which amount is for a reader to say, so this module only says which
amount a rule takes for a yes and for a no. It may miss a rule.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from decimal import Decimal
from typing import Any

from . import source_completeness as sc

_MOST_QUESTIONS = 5
_NAMES = re.compile(r"(?:not )?\w+(?: (?:and|or) (?:not )?\w+)*")
_Amounts = set[Decimal | None]
_Limits = Mapping[str, Decimal | None]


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
    # All amounts that a rule takes for a yes, and all for a no, of one condition.
    sides: dict[tuple[str, str], tuple[_Amounts, _Amounts]]
    sides = defaultdict(lambda: (set(), set()))
    for name, formula in formulas.items():
        for condition, *amounts in _choices(sc._mask_formula_comments(formula), limits):
            for side, found in zip(sides[name, condition], amounts, strict=True):
                side |= found
    printed = {
        _decimal(value)
        for number in (extract_numbers(source_text) if sides else ())
        for value in (number.value, number.source_value)
    }
    questions = [
        (
            condition,
            f"[complete-source-unit:tests] A question for the reviewer: `{name}` takes "
            f"{min(yes):,f} for a yes of `{condition}` and {min(no):,f} for a no. Look "
            "in the source: which amount belongs to a yes, and which to a no?",
        )
        for (name, condition), (yes, no) in sides.items()
        if len(yes) == len(no) == 1 and yes != no and yes | no <= printed
    ]
    return questions[:_MOST_QUESTIONS]


def _choices(formula: str, limits: _Limits) -> Iterator[tuple[str, _Amounts, _Amounts]]:
    """Every ``if condition: amount else: amount`` of a formula, also inside another."""

    if (node := sc._first_formula_branch_node(formula)) is None:
        yield from _either_or(formula, limits)
        return
    for part in (*node.choices, formula[node.end :]):
        yield from _choices(part, limits)
    condition = " ".join(node.selectors[-1].split())
    if set(node.patterns) in (set(), {"true", "false"}) and _NAMES.fullmatch(condition):
        yes, no = (
            _amounts(sc._parse_formula_expression(choice), limits)
            for choice in node.choices[-2:]
        )
        if node.patterns[:1] == ("false",):
            yes, no = no, yes
        yield condition, yes, no


def _either_or(
    formula: str, limits: _Limits
) -> Iterator[tuple[str, _Amounts, _Amounts]]:
    """The same as ``(condition and x <= amount) or (not condition and x <= amount)``."""

    for node in ast.walk(sc._parse_formula_expression(formula) or ast.Module()):
        if not isinstance(node, ast.BoolOp) or not isinstance(node.op, ast.Or):
            continue
        parts = [(_required(part), _amounts(part, limits)) for part in node.values]
        for condition in sorted(
            {text for needs, _found in parts for text, _yes in needs}
        ):
            if _NAMES.fullmatch(condition):
                # What a yes can take is all but the parts that require a no.
                yes, no = (
                    set().union(
                        *(found for needs, found in parts if other not in needs)
                    )
                    for other in ((condition, False), (condition, True))
                )
                yield condition, yes, no


def _required(part: ast.expr) -> set[tuple[str, bool]]:
    """The conditions that must be a yes, or a no, for ``a and not b and ...``."""

    return {
        (ast.unparse(value.operand), False)
        if isinstance(value, ast.UnaryOp)
        else (ast.unparse(value), True)
        for value in (part.values if isinstance(part, ast.BoolOp) else [part])
    }


def _amounts(tree: ast.expr | None, limits: _Limits) -> _Amounts:
    """The amounts in an answer; 0 and 1 don't count. None: it can't be read."""

    if tree is None:
        return {None}
    return {
        limits.get(node.id) if isinstance(node, ast.Name) else _decimal(node.value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Name, ast.Constant))
    } - {None, Decimal(0), Decimal(1)}


def _start(version: Mapping[str, Any]) -> str:
    return str(version.get("effective_from"))


def _decimal(value: Any) -> Decimal | None:
    try:
        return Decimal(str(value).replace("_", "").strip())
    except ArithmeticError:
        return None
