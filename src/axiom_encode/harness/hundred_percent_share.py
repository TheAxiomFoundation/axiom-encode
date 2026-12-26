"""A printed "100 percent" and its named share of 1, read like any other percentage.

The checks for a witnessed computation and for a witnessed rounding simplify a formula
before they compare it with a clause. ``level * share`` with a share of 1 became
``level``, so "The net income limit is 100% of the FPL" refused the product of the level
and its named share. With 99 or 130 percent that product passed.

Here the same checks get the same question about another percentage. One that the clause
and the formula don't use stands in for each "100 percent" of the clause, and its value
for each share that quotes it. The checks then decide with their own code. So a clause
with 100 percent passes where it would pass with 130 percent, and no other number in it
can be taken for the share. Nothing else in the clause is read here.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .source_completeness import SourceStructureBranch, _FormulaExecution

_Extractor = Callable[[str], Sequence[Any]]

# Each has the length of what it stands for, so every place in a text stays where it is.
_IN_DIGITS = ("131", "137", "139", "149", "151", "157", "163")
# "One hundred percent", also with "(100%)" after it, and the words that rule each out.
_IN_WORDS = {
    "600": ("six", re.compile(r"\bsix|sechs", re.IGNORECASE)),
    "200": (
        "two",
        re.compile(
            r"\b(?:two|twi|doubl|second|hal[fv])|zwei|doppel|hälfte|halb", re.IGNORECASE
        ),
    ),
}
_WRITTEN = re.compile(r"100|one[\s-]+hundred", re.IGNORECASE)


@functools.lru_cache(maxsize=256)
def _places(text: str, extract: _Extractor) -> tuple[int, ...]:
    """Where the text prints 100 percent, as the shared extractor reads numbers."""

    if _WRITTEN.search(text) is None:
        return ()
    return tuple(
        number.start
        for number in extract(text)
        if number.has_rate_context
        and number.value == 1
        and number.source_value == 100
        and _WRITTEN.match(text, number.start)
    )


def prints_hundred_percent(text: str, extract: _Extractor) -> bool:
    return bool(_places(text, extract))


def quoted_whole_shares(
    declarations: Mapping[str, dict[str, Any]],
    environment: Mapping[str, Any],
    *,
    case: dict[str, Any],
    citation: str,
    extract: _Extractor,
) -> dict[str, tuple[str, ...]]:
    """The rates worth 1 in this case, with the "100 percent" that each quotes.

    ``environment`` holds the constants, so an input or a computed rate is none. Only quotations count that the page itself has for the version in force.
    """

    from . import source_completeness as sc

    shares = {}
    for name, declaration in declarations.items():
        if (
            str(declaration.get("dtype")).lower() != "rate"
            or sc._rulespec_runtime_decimal(environment.get(name)) != 1
        ):
            continue
        selected = sc._selected_rule_formula_version_index(declaration, case)
        quotes = tuple(
            quote
            for path, source, quote in sc._rule_source_excerpt_atoms(declaration)
            if selected is not None
            and sc._formula_proof_version_index(path) == selected
            and source.strip("/").casefold() == citation.strip("/").casefold()
            and prints_hundred_percent(quote, extract)
        )
        if quotes:
            shares[name] = quotes
    return shares


def with_shares_kept(
    environment: dict[str, Any], shares: Iterable[str]
) -> dict[str, Any]:
    """The constants for simplifying a formula in which these shares must stay."""

    return {**environment, **dict.fromkeys(shares, int(_IN_DIGITS[0]) / 100)}


def at_another_percentage(
    execution: _FormulaExecution,
    branch: SourceStructureBranch,
    shares: Mapping[str, Sequence[str]],
    context: Mapping[str, Any],
) -> tuple[_FormulaExecution, SourceStructureBranch, dict[str, Any]] | None:
    """The same formula, clause and context with another percentage for the 100.

    ``None`` if no share in the formula quotes a "100 percent" of this clause.
    """

    from . import source_completeness as sc

    extract = context["extract_numeric_occurrences"]
    source_text = context.get("source_text", "")
    printed = context.get("printed_operations")
    clause = branch.computation_text
    evidence = "\n".join(
        (execution.leaf, *(text for step in execution.trace for text in step.selectors))
    )
    names = set(sc._FORMULA_IDENTIFIER.findall(evidence))
    own = [
        name
        for name in sorted(names & shares.keys())
        if any(_shares_words(quote, branch, extract) for quote in shares[name])
    ]
    if not own or (
        # The operands of a recognized form are bound to its text as printed.
        printed is not None
        and (
            printed.bound_form is not None
            or printed.operation_projection(
                branch,
                source_text=source_text,
                citation_path=context.get("corpus_citation_path", ""),
            )
            is not None
        )
    ):
        return None
    percent = _unused_percentage(clause, evidence, names, execution, extract)
    if percent is None:
        return None

    word = _IN_WORDS.get(percent, ("",))[0]

    def swapped(text: str) -> str:
        for start in _places(text, extract):
            # Another part of the page can have words where the clause has digits.
            if new := percent if text[start] == "1" else word:
                text = text[:start] + new + text[start + 3 :]
        return text

    def requoted(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                key: swapped(item)
                if key == "excerpt" and isinstance(item, str)
                else requoted(item)
                for key, item in value.items()
            }
        return [requoted(item) for item in value] if isinstance(value, list) else value

    branch = replace(
        branch,
        text=swapped(branch.text),
        computation_chapeaux=tuple(
            (start, end, swapped(text))
            for start, end, text in branch.computation_chapeaux
        ),
    )
    constants = {
        **execution.constant_environment,
        **dict.fromkeys(own, int(percent) / 100),
    }
    return (
        replace(execution, constant_environment=constants),
        branch,
        {
            **context,
            "printed_operations": None,
            "source_text": swapped(source_text),
            "source_rule": requoted(context.get("source_rule")),
        },
    )


def _shares_words(
    quote: str, branch: SourceStructureBranch, extract: _Extractor
) -> bool:
    """Whether the words that quotation and clause have in common say 100 percent."""

    from . import source_completeness as sc

    quoted = sc._normalized_formula_clause_text(quote)
    texts = (branch.text, *(text for _, _, text in branch.computation_chapeaux))
    return any(
        prints_hundred_percent(quoted if quoted in text else text, extract)
        for text in map(sc._normalized_formula_clause_text, texts)
        if text and quoted and (quoted in text or text in quoted)
    )


def _unused_percentage(
    clause: str,
    evidence: str,
    names: Iterable[str],
    execution: _FormulaExecution,
    extract: _Extractor,
) -> str | None:
    from . import source_completeness as sc

    used = {
        float(value)
        for number in (*extract(clause), *extract(evidence))
        for value in (number.value, number.source_value, *number.alternative_values)
        if value is not None
    }
    for name in names:
        value = sc._rulespec_runtime_decimal(execution.constant_environment.get(name))
        if value is not None:
            used.add(float(value))
    in_words = any(clause[start] != "1" for start in _places(clause, extract))
    for percent in (
        [percent for percent, (_, near) in _IN_WORDS.items() if not near.search(clause)]
        if in_words
        else _IN_DIGITS
    ):
        if used.isdisjoint({float(percent), int(percent) / 100}):
            return percent
    return None
