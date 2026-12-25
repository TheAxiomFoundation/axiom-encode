"""A share that a sentence states in words: "the same proportion", "5 percent of".

The formula check asks a formula for the operations that a clause names. In these words
it reads none, and then every formula met the clause: the whole amount, an added rate, or
a rule that only says yes or no. So such a clause also needs a rule that can work the
share out. The check refuses only where it is sure that none can: every formula consists
of names, numbers, sums, differences, limits and yes-or-no operators. It runs nothing, so
a rule that waits for an imported value keeps its credit.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Collection, Mapping
from typing import Any

# "The same proportion of A as B bears to C". "Bears interest" and "the tax that the
# member bears to a foreign country" state no share.
_PROPORTION = re.compile(
    r"\bsame\s+(?:proportion|ratio)\b"
    r"|\b(?:proportion|ratio)\b[^.;:]{0,400}?\bbears?\s+to\b",
    re.IGNORECASE,
)
# A share in a condition or right after the word of a limit may be compared or be a fact.
_NOT_PLAIN = re.compile(
    r"\b(?:if|unless|whether|when(?:ever)?|where(?:ver)?|until)\b"
    r"|\b(?:than|exceed\w*|excess\s+of|least|most|up\s+to|above|below|over|under|within"
    r"|limited\s+to|(?:max|min)imum(?:\s+of)?)\s+(?:the\s+)?\Z",
    re.IGNORECASE,
)
# "100 percent of" the benefits is the benefits, and needs no operation.
_WHOLE_OR_NONE = re.compile(
    r"(?:(?:0|100)(?:[.,]0+)?|zero|(?:one\s+)?hundred)\s*per", re.IGNORECASE
)
_ADDS_ONLY = (
    *(
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.UnaryOp,
        ast.unaryop,
        ast.BoolOp,
        ast.boolop,
    ),
    *(ast.BinOp, ast.Add, ast.Sub, ast.Call),
)
_LIMITS = frozenset(("min", "max", "ceil", "floor", "round"))
_RATES = frozenset(("rate", "decimal", "number", "float"))


def _stated_shares(clause: str) -> tuple[bool, bool]:
    """Whether a clause plainly states a proportion, and whether a percentage."""
    from . import source_completeness as s

    def plain(pattern: re.Pattern[str]) -> bool:
        return any(
            not _NOT_PLAIN.search(
                re.split(r"[.;:—](?:\s|\Z)", clause[: words.start()])[-1]
            )
            and not _WHOLE_OR_NONE.match(words[0])
            for words in pattern.finditer(clause)
        )

    if s._formula_operation_kinds(clause):
        return False, False
    percentages = (
        s._EXPLICIT_NUMERIC_PERCENTAGE_OF,
        s._ENGLISH_WORDED_PERCENTAGE_OF,
        s._ENGLISH_FRACTIONAL_PERCENTAGE_OF,
    )
    return plain(_PROPORTION), any(map(plain, percentages))


def _adds_only(formula: str, imported: Collection[str]) -> bool:
    """Whether a formula surely works out no share, whichever branch a case reaches."""
    from . import source_completeness as s

    leaves = s._formula_structural_leaves(formula) or ()
    selectors = set(s._formula_expression_texts(formula)) - set(leaves)
    for text in (*leaves, *selectors):
        expression = s._parse_formula_expression(text)
        if expression is None:
            return False
        for node in ast.walk(expression):
            if text in selectors and isinstance(node, (ast.Compare, ast.cmpop)):
                continue
            if (
                not isinstance(node, _ADDS_ONLY)
                or (
                    isinstance(node, ast.Call) and ast.unparse(node.func) not in _LIMITS
                )
                or (
                    isinstance(node, ast.Name)
                    and node.id in imported
                    and text in leaves
                )
            ):
                return False
    return bool(leaves)


def lacks_the_share(
    clause: str,
    names: Collection[str],
    *,
    rules: Mapping[str, Mapping[str, Any]],
    imported: Collection[str],
) -> bool:
    """Whether a clause plainly states a share that none of its rules can work out.

    ``names`` are the rules that quote the clause. A rule of them that gives no money is
    for the rules that read it, so these count too, and so does all that they read. An
    import may be a share of an amount, but not for a percentage: a rule that uses the
    printed rate itself has to multiply by it.
    """
    from . import source_completeness as s

    proportion, percentage = _stated_shares(clause)
    if not proportion and not percentage:
        return False
    formulas = {
        name: [
            str(version.get("formula") or "")
            for version in rule.get("versions") or ()
            if isinstance(version, Mapping)
        ]
        for name, rule in rules.items()
    }
    reads = {
        name: {read for text in texts for read in s._formula_read_names(text)}
        for name, texts in formulas.items()
    }

    def dtype(name: str) -> str:
        return str(rules[name].get("dtype")).lower()

    def readers(name: str) -> set[str]:
        return {other for other in rules if name in reads[other]}

    def reached(start: Collection[str], step: Callable[[str], set[str]]) -> set[str]:
        waiting, seen = [*start], set()
        while waiting:
            name = waiting.pop()
            if name not in seen:
                seen.add(name)
                waiting += step(name)
        return seen

    users = reached(names, lambda n: readers(n) if dtype(n) != "money" else set())
    seen = reached(users, lambda n: reads[n] & rules.keys())
    # The amount that a rate is for can be in another module.
    if any(dtype(name) in _RATES and not readers(name) for name in names):
        return False
    return bool(seen) and all(
        formulas[name]
        and all(
            _adds_only(text, () if percentage else imported) for text in formulas[name]
        )
        for name in seen
    )
