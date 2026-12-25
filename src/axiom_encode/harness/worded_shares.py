"""A share that a sentence states in words: "5 percent of", "the ratio that A bears to B".

The formula check asks a formula for the operations that a clause names. In these words it
reads none, and then every formula met the clause: the whole amount, the income plus 0.05,
or a rule that only says yes or no. ``why_no_share`` names what can't be the share. It runs
nothing, and it says nothing wherever it can't be sure.
"""

from __future__ import annotations

import ast
import functools
import itertools
import re
import textwrap
from collections.abc import Callable, Collection, Iterable, Mapping
from typing import Any

# "The same proportion of A as B bears to C". A member also bears a tax or a relationship.
_BEARS = re.compile(
    r"\b(?:proportion|ratio)s?\b((?:[^.]|\.\S){0,400}?)\bbears?\s+to\b"
    r"(?!(?:[^.]|\.\S){0,100}?\brelation)",
    re.IGNORECASE,
)
_AS_LARGE_AS = re.compile(r"\s*,?\s*(?:which|that)\b|[\s\S]*\bas\b", re.IGNORECASE)
# After these words, the rest of the sentence can state a fact instead of a computation.
_ASIDE = re.compile(
    r"\b(?:if(?!\s+(?:any|less)\b)|unless|whether|when(?:ever)?|where(?:ver)?|until|once"
    r"|extent|provided\s+that|who(?:se|m)?|not?|without|regardless|irrespective)\b",
    re.IGNORECASE,
)
# "26 U.S.C. 21", "Pub. L." and "section 5. (a)" end no sentence.
_SENTENCE_END = re.compile(r"(?<=[a-z0-9()]{3})\.[\"”’)]*\s+(?=[A-Z(\"“])")
_LIMITS = frozenset(("min", "max", "ceil", "floor", "round"))
_YES_OR_NO = frozenset(("judgment", "boolean", "bool"))
_RATES = frozenset(("rate", "decimal", "number", "float"))


def _states_a_proportion(clause: str, before: str) -> bool:
    """Whether a clause says that an amount is as large a part as A is of B."""
    from . import source_completeness as s

    def lead(end: int) -> str:
        """The sentence up to the share, which can begin in an earlier clause."""
        # No sentence of a law is longer than 10,000 characters.
        text = (before[-10_000:] + clause[:end])[-10_000:]
        return _SENTENCE_END.split(text)[-1]

    return not s._formula_operation_kinds(clause) and any(
        _AS_LARGE_AS.match(words[1]) and not _ASIDE.search(lead(words.start()))
        for words in _BEARS.finditer(clause)
    )


@functools.lru_cache(maxsize=4096)
def _added(formula: str) -> tuple[frozenset[str | float], ...]:
    """The names and numbers that each result of a formula adds, takes off or limits.

    Nothing when it may do more: multiply, divide, look up, call another function. What a
    condition or a comparison reads is no part of a result.
    """
    from . import source_completeness as s

    results: list[set[str | float]] = []
    waiting: list[tuple[str, set[str | float] | None]] = [(formula, None)]
    while waiting:
        text, parts = waiting.pop()
        text = textwrap.dedent(text).strip()
        branch = s._first_formula_branch_node(text)
        if parts is None:
            if branch and s._formula_branch_spans_expression(text, branch):
                waiting += [(choice, None) for choice in branch.choices]
                continue
            results.append(parts := set())
        while branch:
            waiting += [(choice, parts) for choice in branch.choices]
            text = f"{text[: branch.start]}0{text[branch.end :]}"
            branch = s._first_formula_branch_node(text)
        nodes = [(s._parse_formula_expression(text), parts)]
        while nodes:
            node, found = nodes.pop()
            match node:
                case ast.Name():
                    found.add(node.id)
                case ast.Constant(value=int() | float()):
                    found.add(round(float(node.value), 6))
                case ast.BinOp(op=ast.Add() | ast.Sub()):
                    nodes += [(node.left, found), (node.right, found)]
                case ast.UnaryOp():
                    nodes.append((node.operand, found))
                case ast.Call(func=ast.Name(id=name), keywords=[]) if name in _LIMITS:
                    nodes += [(value, found) for value in node.args]
                case ast.Compare() | ast.BoolOp():
                    nodes += [
                        (value, set())
                        for value in ast.iter_child_nodes(node)
                        if isinstance(value, ast.expr)
                    ]
                case _:
                    return ()
    return tuple(map(frozenset, results))


def _reached(start: Iterable[str], step: Callable[[str], Collection[str]]) -> set[str]:
    waiting, seen = [*start], set()
    while waiting:
        if (name := waiting.pop()) not in seen:
            seen.add(name)
            waiting += step(name)
    return seen


def why_no_share(
    clause: str,
    before: str,
    percentages: Collection[float],
    *,
    quoting: Collection[str],
    unbound: Collection[str],
    rules: Mapping[str, Mapping[str, Any]],
    declared: Mapping[str, Mapping[str, Any]],
) -> str:
    """Why no rule works out the share that a clause states in words, or ``""``.

    ``before`` is the source up to the clause, ``percentages`` those that it prints, and
    ``declared`` the rules, parameters and inputs of the module. The rules that count are
    those ``quoting`` the clause, their readers, the ``unbound`` ones that quote no
    computation, and those whose amounts these take over.
    """
    from . import source_completeness as s

    percentages = {rate for rate in percentages if rate}
    proportion = _states_a_proportion(clause, before)
    if not quoting or not percentages and not proportion:
        return ""
    formulas = {
        name: [
            str(version.get("formula", version.get("value")))
            for version in s._rule_version_mappings(about)
        ]
        for name, about in declared.items()
    }
    added = {name: [*map(_added, texts)] for name, texts in formulas.items()}
    results = {name: [*itertools.chain(*found)] for name, found in added.items()}
    reads = {
        name: set().union(*map(s._formula_read_names, formulas[name])) for name in rules
    }

    def dtype(name: str | float) -> str:
        return str(declared[name].get("dtype")).lower() if name in declared else ""

    def readers(name: str) -> list[str]:
        return [other for other in rules if name in reads[other]]

    def rates_with(part: str | float) -> list[str]:
        return [
            name
            for name in declared
            if dtype(name) == "rate" and any(part in parts for parts in results[name])
        ]

    users = _reached(quoting, readers)
    seen = _reached(
        {*users, *unbound}, lambda name: rules.keys() & set().union(*results[name])
    )
    may_work = not all(added[name] and all(added[name]) for name in seen)
    rates = _reached((n for p in percentages for n in rates_with(p)), rates_with)
    for name in sorted(seen):
        for parts in results[name]:
            money = any(dtype(part) == "money" for part in parts)
            if parts & rates and (money or dtype(name) == "money" and not may_work):
                return (
                    f" The sentence states a percentage of an amount, but `{name}` adds "
                    "the rate itself, takes it off, limits an amount by it or gives it "
                    "as the amount. Multiply the amount by the rate."
                )
    if (
        may_work
        or not proportion
        or any(dtype(name) in _RATES and not readers(name) for name in users)
        or any(
            isinstance(part, str) and part not in declared
            for name in seen
            if dtype(name) not in _YES_OR_NO
            for parts in results[name]
            for part in parts
        )
    ):
        return ""
    return (
        " The sentence states a share in words, as large a part as one amount is of "
        "another, but no rule that quotes it, reads such a rule or is read by one "
        "multiplies or divides. Let the rule that works the share out quote it."
    )
