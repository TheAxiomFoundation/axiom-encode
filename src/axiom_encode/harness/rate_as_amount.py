"""Refuse a printed percentage that a formula uses as an amount of money.

"The credit is 5 percent of the income" means ``income * credit_rate``. The formula check
finds the number in a formula, but it reads no operation in these words. So the sentence
was also met by ``income + credit_rate``, by ``max(income, credit_rate)`` and by
``credit_rate`` alone.

A percentage has no unit. It can multiply an amount of money, but it can't be added to
one, taken off, limit one, be compared with one or be one. That is true whatever the
sentence says. So this check takes only the printed percentages from the source, and
reads the types that the module declares.

One table can hold percentages and amounts, and a value can change from one to the other
on a date. So the unit belongs to the cell that a formula picks, on a day.
"""

from __future__ import annotations

import ast
import contextlib
import functools
import itertools
from collections.abc import Callable, Iterable, Mapping
from datetime import date, timedelta
from typing import Any, NamedTuple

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


class _Use(NamedTuple):
    """A name in a formula, with the cell of its table, or a choice between results."""

    name: str = ""
    cell: str | None = None  # None: no cell, or one that the formula doesn't tell.
    choices: tuple[frozenset[_Use], ...] = ()


_Uses = frozenset[_Use]
_NEUTRAL = _Use(cell="0 or 1")  # Fits every unit: nothing, or the whole.
_OTHER = _Use()  # A product, another number, or a function: a unit of its own.


def _leaves(uses: Iterable[_Use]) -> Iterable[_Use]:
    """The names in it, also those of each choice."""
    for use in uses:
        if use.name:
            yield use
        for choice in use.choices:
            yield from _leaves(choice)


def _always(use: _Use, unit: Callable[[_Use], bool]) -> bool:
    """Whether it has the unit, for a choice with every result."""
    if not use.choices:
        return unit(use)
    known = [choice for choice in use.choices if choice != {_NEUTRAL}]
    return bool(known) and all(any(_always(u, unit) for u in c) for c in known)


def _side_by_side(
    uses: _Uses, is_percentage: Callable[[_Use], bool], is_money: Callable[[_Use], bool]
) -> Iterable[tuple[str, str]]:
    """Each percentage and amount of money that stand together, in different places.

    Two results of one choice don't. Of two choices, one must have its unit in every
    result, because both can ask the same question.
    """
    for one, other in itertools.permutations(uses, 2):
        if (
            one.choices
            and other.choices
            and not _always(one, is_percentage)
            and not _always(other, is_money)
        ):
            continue
        for rate in filter(is_percentage, _leaves([one])):
            for amount in filter(is_money, _leaves([other])):
                yield rate.name, amount.name


@functools.lru_cache(maxsize=4096)
def _terms(formula: str) -> tuple[_Uses, tuple[_Uses, ...]]:
    """What makes up the result of a formula, and what stands together in it.

    A sum, a difference and a limit are made up of their names, and a cell of its table. A
    product, a quotient or another function isn't: it has a unit of its own. Names also
    stand together where a comparison has them on its two sides.
    """
    from . import source_completeness as s

    together: list[_Uses] = []
    compared: list[_Uses] = []
    branches: dict[str, tuple[_Uses, list[_Uses]]] = {}

    def terms(node: ast.AST) -> _Uses:
        match node:
            case ast.Name():
                uses, inside = branches.get(node.id, (frozenset([_Use(node.id)]), []))
                together.extend(inside)
                return uses
            case ast.Constant():
                return frozenset([_NEUTRAL if node.value in (0, 1) else _OTHER])
            case ast.Attribute():
                # `sum(members.income)`: the value that each member has.
                return frozenset([_Use(node.attr)])
        start = len(together)
        parts = [terms(part) for part in ast.iter_child_nodes(node)]
        uses = frozenset().union(*parts)
        match node:
            case ast.BinOp(op=ast.Mult() | ast.Div()):
                # A factor can change the unit: `price * (tax_per_dollar + city_rate)`.
                del together[start:]
            case ast.Subscript(value=ast.Name(id=table), slice=ast.Constant(value=key)):
                return frozenset([_Use(table, str(key))])
            case ast.Subscript():
                return parts[0]
            case ast.Compare():
                compared.append(uses)
            case (
                ast.BinOp(op=ast.Add() | ast.Sub())
                | ast.UnaryOp()
                | ast.Call(
                    func=ast.Name(
                        id="min" | "max" | "ceil" | "floor" | "round" | "abs" | "sum"
                    )
                )
            ):
                together.append(uses)
                return uses
        return frozenset([_OTHER])

    def result(text: str) -> _Uses:
        while branch := s._first_formula_branch_node(text):
            for condition in branch.selectors:
                result(condition)
            start = len(together)
            choice = _Use(choices=tuple(map(result, branch.choices)))
            place = f"_branch_{len(branches)}"
            branches[place] = frozenset([choice]), together[start:]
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


def _held(version: Mapping[str, Any], cell: str | None) -> set[float]:
    """The numbers of the cell. Without one, or if the table lacks it, all of them."""
    fields = [version.get(key) for key in ("formula", "value", "values")]
    cells = {str(k): v for f in fields if isinstance(f, Mapping) for k, v in f.items()}
    if cell in cells:
        fields = [cells[cell]]
    return {round(number, 6) for field in fields for number in _numbers_in(field)}


def _bounds(version: Mapping[str, Any]) -> tuple[date, date]:
    """The first and the last day of a version. Without a date, it has no bound there."""

    def day(key: str, otherwise: date) -> date:
        try:
            return date.fromisoformat(str(version.get(key)).strip()[:10])
        except ValueError:
            return otherwise

    return day("effective_from", date.min), day("effective_to", date.max)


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
    if "rate" not in types.values():
        return ()
    # A percentage is read as a hundredth. "A rate of $0.05" is an amount, and it equals 5
    # percent. Zero percent of an amount is zero.
    percentages, amounts = set(), {0}
    for number in numbers(source_text):
        if not number.requires_rate_context:
            amounts.add(round(number.value, 6))
        if number.has_rate_context:
            # Under "Percent of wages" a 1 is read as it stands, and means 0.01. This is
            # the reading of `numeric_value_is_grounded`.
            percentages.add(round(number.value, 6))
            if number.source_value is not None:
                percentages.add(round(number.source_value / 100, 6))
    printed = percentages - amounts
    if not printed:
        return ()

    versions = {
        name: [(*_bounds(v), v) for v in s._rule_version_mappings(entry)]
        for name, entry in named.items()
    }
    # Between two of these days the same versions apply.
    days = {start for spans in versions.values() for start, _, _ in spans}
    days |= {
        end + timedelta(days=1)
        for spans in versions.values()
        for _, end, _ in spans
        if end < date.max
    }
    # What each formula does in each version of the rates that it names.
    seen: dict[tuple[str, int], list[tuple[str, str] | None]] = {}
    texts: dict[tuple[str, int], str] = {}

    def is_money(use: _Use) -> bool:
        return types.get(use.name) == "money"

    for day in sorted(days):
        # As the engine does: of the versions that include the day, the latest.
        applies = {
            name: max(
                (span for span in spans if span[0] <= day <= span[1]),
                key=lambda span: span[0],
                default=(day, day, {}),
            )[2]
            for name, spans in versions.items()
        }
        passed_on: set[str] = set()

        def is_percentage(use: _Use) -> bool:
            # Not a `Decimal`: 0.5 is 50 percent, but also what `floor(amount + 0.5)` adds.
            if types.get(use.name) != "rate":
                return False
            cells = _held(applies[use.name], use.cell)
            # A cell of "0 percent" has the unit of the percentages beside it.
            whole = printed | ({0} & percentages)
            return use.name in passed_on or bool(cells & printed) and cells <= whole

        formulas = {n: str(v.get("formula")) for n, v in applies.items() if v}
        # A `Rate` that passes a percentage on is one too, such as the rate that applies.
        # One that multiplies it may be money: "75 percent of the hourly rate".
        while more := {
            name
            for name in formulas.keys() - passed_on
            if types[name] == "rate"
            and any(_always(use, is_percentage) for use in _terms(formulas[name])[0])
        }:
            passed_on |= more
        for name, formula in formulas.items():
            result, together = _terms(formula)
            if types[name] == "money":
                together = (result | {_Use(name)}, *together)
            pairs = [
                pair
                for uses in together
                for pair in _side_by_side(uses, is_percentage, is_money)
            ]
            key = name, id(applies[name])
            texts[key] = formula
            if pairs:
                pair = min(pairs, key=lambda pair: (pair[0], pair[1] == name, pair[1]))
                seen.setdefault(key, []).append(pair)
            elif all(
                applies[use.name]
                for uses in together
                for use in _leaves(uses)
                if versions.get(use.name)
            ):
                seen.setdefault(key, []).append(None)

    found: dict[tuple[str, str], tuple[str, str]] = {}
    for key, pairs in seen.items():
        # A formula with a choice can ask for the date: then an arm sees one version only.
        if None in pairs and s._first_formula_branch_node(texts[key]):
            continue
        for pair in filter(None, pairs):
            found.setdefault((key[0], texts[key]), pair)

    issues = []
    for (name, formula), (used, amount) in found.items():
        issues.append(
            ValidationIssue(
                f"[complete-source-unit:formula] `{name}` uses the rate `{used}` as "
                "an amount of money"
                + (f", together with `{amount}`" if amount != name else "")
                + f": `{' '.join(formula.split())}`. The rate comes from a percentage "
                "that the source prints. A percentage can multiply an amount, but it "
                "can't be added to one, taken off, limit one, be compared with one or "
                "be one. Multiply by the rate, or correct a wrong declared type.",
                check=CHECK_RATE_AS_AMOUNT,
                subject=IssueSubject(citation=corpus_citation_path or None, rule=name),
                expected="an amount multiplied by the rate",
                found=f"`{used}` as an amount",
                evidence=formula,
            )
        )
    return tuple(issues)
