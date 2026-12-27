"""The one sentence with which title 26 adds excluded income to adjusted gross income.

"... adjusted gross income increased by any amount excluded from gross income under
section 911, 931, or 933." stands in many sections, always in these words. The three
numbers name sections: income earned abroad, in a possession, and in Puerto Rico. So
numeric recall asks for no value for them, and the formula check asks no formula to
use them. In exchange the formula has to be the sum that the sentence states:

- a plain sum of different names, with nothing else in it;
- one of them has ``adjusted_gross_income`` in its name, and each other one says that
  it is excluded (``excluded`` or ``exclusion``);
- none of them is an amount that the module itself fixes;
- if a name holds the number of one of the sections, all three have to be named.

Any other wording, and any other formula, is judged as before.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Container

_SECTIONS = ("911", "931", "933")
_ADDITION = re.compile(
    r"\bincreased\s+by\s+any\s+amount\s+excluded\s+from\s+gross\s+income\s+under"
    r"\s+section\s+(911),\s+(931),\s+or\s+(933)(?=[.;,)](?!\d))"
)
ADVICE = (
    " This clause adds. Write it as one plain sum of names: the amount with "
    "`adjusted_gross_income` in its name plus the excluded income, either as one amount "
    "or as one for each of the sections 911, 931 and 933, each with `excluded` in its "
    "name."
)


def additions(
    text: str, *, corpus_citation_path: str
) -> tuple[tuple[tuple[int, int], tuple[tuple[int, int], ...]], ...]:
    """The span of each such phrase in a unit of title 26, with its three numbers."""

    if not corpus_citation_path.startswith("us/statute/26/"):
        return ()
    return tuple(
        (found.span(), tuple(found.span(number) for number in (1, 2, 3)))
        for found in _ADDITION.finditer(text)
    )


def is_the_sum(expression: ast.expr | None, fixed: Container[str]) -> bool:
    """Whether a formula is the sum that the phrase states."""

    names: list[str] = []
    pending = [expression]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            pending += [node.left, node.right]
        elif isinstance(node, ast.Name) and node.id not in fixed:
            names.append(node.id)
        else:
            return False
    excluded = [n for n in names if {"excluded", "exclusion"} & {*n.split("_")}]
    income = [n for n in names if n not in excluded]
    named = {part for name in excluded for part in name.split("_")} & {*_SECTIONS}
    return (
        len(income) == 1
        and "adjusted_gross_income" in income[0]
        and len(excluded) == len({*excluded}) > 0
        and len(named) in (0, len(_SECTIONS))
    )
