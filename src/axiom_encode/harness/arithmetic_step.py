"""Entries for words that only describe an arithmetic step.

"The excess (if any) of A over B", "A (or, if greater, the B)" and "If the amount is not a
multiple of $50, such amount shall be rounded to the next lowest multiple of $50" hold a
condition word, but ask no fact: the step itself answers it. An entry with the reading
`arithmetic_step` says so for one of these three printed forms. The pair of cases for that
word then falls away if the formula shows the step. Which amounts belong to the step is
for the reviewers.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

# Plain words that name an amount, and no word that can state a condition.
_WORD = (
    r"(?!(?:and|are|except|if|is|not|only|or|provided|subject|that|unless|when|where|"
    r"which|who|whose|without)\b)[a-z]+(?:-[a-z]+)*"
)
_PLACE = r"(?:(?:sub)?(?:section|paragraph)|(?:sub)?clause)\s+(?:\([0-9A-Za-z]{1,5}\))+"


class Form(NamedTuple):
    """The whole printed words of an entry, and the questions that it has to ask.

    The first question is about the source, the second about the file under review.
    """

    printed: re.Pattern[str]
    questions: tuple[str, str]


FORMS = {
    "excess_if_any": Form(
        re.compile(r"excess \(if any\) of"),
        (
            "Which amount is taken from which, and is the whole difference meant, before "
            "anything else is done with it?",
            "Does the file put the floor at zero on exactly this difference, on the whole "
            "of it and in every branch, and does it do nothing to the result that the page "
            "doesn't say?",
        ),
    ),
    "greater_of": Form(
        re.compile(rf"\(or, if greater, the(?:\s+{_WORD}){{1,8}}\)", re.ASCII),
        (
            "Which two amounts does the page compare, and where does it use the greater "
            "one?",
            "Does the file compare exactly these two amounts, in every branch, and does it "
            "use the greater one where the page says so, and nowhere else?",
        ),
    ),
    "rounding_applies": Form(
        re.compile(
            r"If\s+(?:any|the)\s+(?:dollar\s+)?amount"
            rf"(?:\s+in\s+{_PLACE})?(?:,\s+after\s+being\s+increased\s+under\s+{_PLACE},)?"
            r"\s+is\s+not\s+a\s+multiple\s+of\s+\$([1-9]\d*),\s+such\s+amount\s+shall\s+be"
            r"\s+rounded\s+to\s+the\s+next\s+lowest\s+multiple\s+of\s+\$\1\.",
            re.ASCII,
        ),
        (
            "Which amount is rounded, after which steps, and is anything done to it "
            "afterwards?",
            "Does the file round exactly this amount, down to this multiple and in every "
            "branch, and does it do nothing to the result that the page doesn't say?",
        ),
    ),
}


def is_valid(row: Mapping[str, Any]) -> bool:
    """Whether an entry prints the form that it names and asks that form's questions."""

    form = FORMS.get(row["step"]) if isinstance(row["step"], str) else None
    return (
        form is not None
        and form.printed.fullmatch(row["text"]) is not None
        and set(form.questions) <= set(row["reviewer_must_verify"])
    )


def _call(node: ast.AST, function: str) -> list[ast.expr]:
    """The arguments of one call of ``function``, and nothing for anything else."""

    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == function
    ):
        return node.args
    return []


def _is_step(step: str, node: ast.AST) -> bool:
    """``max(0, a - b)``, ``max(a, b)`` or ``floor(a / unit) * unit``."""

    if step == "rounding_applies":
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
            return False
        return any(
            isinstance(part, ast.BinOp)
            and isinstance(part.op, ast.Div)
            and not isinstance(part.left, ast.Constant)
            and ast.dump(part.right) == ast.dump(node.right)
            for part in _call(node.left, "floor")
        )
    arguments = _call(node, "max")
    if len(arguments) != 2:
        return False
    one, two = arguments
    if step == "greater_of":
        return (
            isinstance(one, ast.Name) and isinstance(two, ast.Name) and one.id != two.id
        )
    return any(
        isinstance(zero, ast.Constant)
        and zero.value == 0
        and isinstance(rest, ast.BinOp)
        and isinstance(rest.op, ast.Sub)
        and ast.dump(rest.left) != ast.dump(rest.right)
        for zero, rest in ((one, two), (two, one))
    )


def is_carried(
    row: Mapping[str, Any], clause: Iterable[str], rules: Mapping[str, dict[str, Any]]
) -> bool:
    """Whether the rules that quote the entry's words have its step in their formulas.

    ``clause`` names the rules that cite the clause or a part of it. At least one of them
    quotes the words in a formula proof. Each that does has the step in every version, and
    every other amount of the clause reads it or is read by it.
    """

    from . import source_completeness as sc
    from .reviewed_readings import related

    words = sc._collapse_text(row["text"])
    clause = set(clause)
    quoting = {
        name
        for name in clause
        if any(
            related(cite, row["citation_path"]) and words in sc._collapse_text(excerpt)
            for cite, excerpt in sc._rule_formula_source_excerpts(rules[name])
        )
    }
    reads = {name: sc._rule_transitive_read_names(name, rules) for name in clause}
    amounts = {
        name
        for name in clause
        if str(rules[name].get("dtype")).lower() not in ("boolean", "judgment")
    }
    return bool(quoting) and all(
        all(
            any(
                _is_step(row["step"], node)
                for expression in sc._parsed_formula_expressions(
                    str(version["formula"])
                )
                for node in ast.walk(expression)
            )
            for version in rules[name]["versions"]
        )
        and all(
            name in reads[other] or other in reads[name] for other in amounts - {name}
        )
        for name in quoting
    )
