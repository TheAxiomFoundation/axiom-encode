"""Refuse a printed percentage that a formula uses as an amount of money.

"The credit is 5 percent of the income" means ``income * credit_rate``. The formula check
finds the number in a formula, but it reads no operation in these words. So the sentence
was also met by ``income + credit_rate``, by ``max(income, credit_rate)`` and by
``credit_rate`` alone.

A percentage has no unit. It can multiply an amount of money, but it can't be added to
one, taken off, limit one, be compared with one or be one. That is true whatever the
sentence says. So this check takes only the printed percentages from the source, and
reads the types that the module declares.
"""

from __future__ import annotations

import ast
import contextlib
import functools
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

CHECK_RATE_AS_AMOUNT = declare_check(
    "complete-source-unit:formula/rate-as-amount",
    title="A formula uses a printed percentage as an amount of money",
    requires=(
        "A `Rate` that holds a percentage of the source multiplies or divides an "
        "amount. It isn't added to a `Money` value, taken off, a limit of one, "
        "compared with one, or the result of a `Money` rule."
    ),
    why=(
        "A percentage has no unit. A formula such as `income + credit_rate` has the "
        "printed number in it, so it passes for the sentence, but its result is wrong."
    ),
    fix=(
        "Multiply the amount that the source names by the rate. If the formula is "
        "right, correct the declared type: `Rate` is for a percentage or a share, also "
        "for an amount per dollar, and `Money` is for an amount."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/rate_as_amount.py:rate_as_amount_issues",
)

_Names = frozenset[str]


@functools.lru_cache(maxsize=4096)
def _terms(formula: str) -> tuple[_Names, tuple[_Names, ...]]:
    """The names that make up the result of a formula, and those that stand together.

    A sum, a difference and a limit are made up of their names, and a cell of its table. A
    product, a quotient or another function isn't: it has a unit of its own. Names also
    stand together where a comparison has them on its two sides.
    """
    from . import source_completeness as s

    together: list[_Names] = []
    compared: list[_Names] = []
    branches: dict[str, tuple[_Names, list[_Names]]] = {}

    def terms(node: ast.AST) -> _Names:
        if isinstance(node, ast.Name):
            names, inside = branches.get(node.id, (frozenset((node.id,)), []))
            together.extend(inside)
            return names
        start = len(together)
        parts = [terms(part) for part in ast.iter_child_nodes(node)]
        names = frozenset().union(*parts)
        match node:
            case ast.BinOp(op=ast.Mult() | ast.Div()):
                # A factor can change the unit: `price * (tax_per_dollar + city_rate)`.
                del together[start:]
            case ast.Subscript():
                return parts[0]
            case ast.Compare():
                compared.append(names)
            case (
                ast.BinOp(op=ast.Add() | ast.Sub())
                | ast.UnaryOp()
                | ast.Call(func=ast.Name(id="min" | "max" | "ceil" | "floor" | "round"))
            ):
                together.append(names)
                return names
        return frozenset()

    def result(text: str) -> _Names:
        while branch := s._first_formula_branch_node(text):
            for condition in branch.selectors:
                result(condition)
            start = len(together)
            names = frozenset().union(*map(result, branch.choices))
            place = f"_branch_{len(branches)}"
            branches[place] = names, together[start:]
            del together[start:]
            text = f"{text[: branch.start]}{place}{text[branch.end :]}"
        expression = s._parse_formula_expression(text)
        return terms(expression) if expression else frozenset()

    try:
        return result(formula), (*together, *compared)
    except RecursionError:
        return frozenset(), ()


def _numbers_in(value: Any) -> Iterable[float]:
    """The number that a parameter holds, or those in the cells of its table."""
    if isinstance(value, Mapping):
        for cell in value.values():
            yield from _numbers_in(cell)
    else:
        with contextlib.suppress(TypeError, ValueError):
            yield float(value)


def rate_as_amount_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
    numbers: Callable[[str], Iterable[Any]],
) -> tuple[ValidationIssue, ...]:
    """One finding for each formula that uses a printed percentage as an amount."""
    from . import source_completeness as s

    named = {
        str(entry["name"]): entry
        for entry in (*(payload.get("inputs") or ()), *(payload.get("rules") or ()))
        if isinstance(entry, Mapping) and entry.get("name")
    }
    types = {name: str(entry.get("dtype")).lower() for name, entry in named.items()}
    # Not a `Decimal`: 0.5 is 50 percent, but also what `floor(amount + 0.5)` adds.
    held = {
        name: {
            round(number, 6)
            for version in s._rule_version_mappings(entry)
            for key in ("formula", "value", "values")
            for number in _numbers_in(version.get(key))
        }
        for name, entry in named.items()
        if types[name] == "rate"
    }
    if not any(held.values()):
        return ()
    # A percentage is read as a hundredth. "A rate of $0.05" is an amount, and it equals 5
    # percent. Zero percent of an amount is zero.
    percentages, amounts = set(), {0}
    for number in numbers(source_text):
        if not number.requires_rate_context:
            amounts.add(round(number.value, 6))
        elif number.has_rate_context:
            percentages.add(round(number.value, 6))
    rates = {name for name, values in held.items() if values & percentages - amounts}
    if not rates:
        return ()
    formulas = {
        name: [str(v.get("formula")) for v in s._rule_version_mappings(entry)]
        for name, entry in named.items()
    }
    # A `Rate` that passes one of them on is one too, such as the rate that applies. One
    # that multiplies it may be money: "75 percent of the hourly rate".
    while more := {
        name
        for name in formulas.keys() - rates
        if types[name] == "rate"
        and any(rates & _terms(formula)[0] for formula in formulas[name])
    }:
        rates |= more

    issues = []
    for name, formula in ((n, f) for n, versions in formulas.items() for f in versions):
        result, together = _terms(formula)
        if types[name] == "money":
            together = (result | {name}, *together)
        for names in together:
            money = sorted(part for part in names if types.get(part) == "money")
            if money and (used := sorted(names & rates)):
                break
        else:
            continue
        beside = [part for part in money if part != name]
        issues.append(
            ValidationIssue(
                f"[complete-source-unit:formula] `{name}` uses the rate `{used[0]}` as "
                "an amount of money"
                + (f", together with `{beside[0]}`" if beside else "")
                + f": `{' '.join(formula.split())}`. The rate comes from a percentage "
                "that the source prints. A percentage can multiply an amount, but it "
                "can't be added to one, taken off, limit one, be compared with one or "
                "be one. Multiply by the rate, or correct a wrong declared type.",
                check=CHECK_RATE_AS_AMOUNT,
                subject=IssueSubject(citation=corpus_citation_path or None, rule=name),
                expected="an amount multiplied by the rate",
                found=f"`{used[0]}` as an amount",
                evidence=formula,
            )
        )
    return tuple(issues)
