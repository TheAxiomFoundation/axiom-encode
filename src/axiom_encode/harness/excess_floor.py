""" "The excess (if any) of A over B" asks for a floor, not for a pair of cases.

"(if any)" says that the result is never below zero. No fact of its own switches it. The
exception-pair check takes such a place as shown when

- the only condition word of its clause stands in "excess (if any) of" or "excess, if
  any, of",
- a rule of its path holds ``max(0, A - B)``, a different one for each place,
- cases assert that rule once at zero and once above it, and
- the rules of its path, and the module's rules that they read, hold no subtraction
  without such a floor.

Anything else stays as it was. The words of the law say which amount exceeds which; this
module can't.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from . import source_completeness as sc

_EXCESS_IF_ANY = re.compile(
    r"\bexcess\s*(?:\(\s*if\s+any\s*\)|,\s*if\s+any\s*,)\s*of\b", re.IGNORECASE
)
_TOKEN = re.compile(r"\"[^\"]*\"|'[^']*'|\w+(?:\.\w+)?|\S")
_OPERAND_END = re.compile(r"(?!(?:and|else|if|in|not|or)\Z).*[\w\"')\]]")
_NOTE = (
    " `Excess (if any) of` needs no pair when a rule of its path holds `max(0, A - B)`, "
    "with one case at zero and one above, and no rule of that path, or rule that it "
    "reads, subtracts anything without such a floor. A sum in A or B stands in brackets. "
    "Add no floor that the source doesn't state."
)


def excesses_left(
    missing: Sequence[Any],
    *,
    notes: dict[Any, str],
    payload: Mapping[str, Any],
    principal_rule_paths: dict[str, set[tuple[str, ...]]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
) -> tuple[Any, ...]:
    """The conditions that still need a pair; an excess among them gets a note."""

    formulas: dict[str, list[str]] = {}
    for rule in payload.get("rules") or ():
        if isinstance(rule, dict) and isinstance(rule.get("versions"), list):
            formulas.setdefault(str(rule.get("name")), []).extend(
                sc._mask_formula_comments(str(version.get("formula") or ""))
                for version in rule["versions"]
                if isinstance(version, dict)
            )
    places: dict[tuple[Any, int], set[tuple[str, str]]] = {}
    for branch in missing:
        names = [
            name
            for name in sc._rules_covering_branch(branch, principal_rule_paths)
            if branch.required_principal_output in (None, name)
        ]
        for place in range(_lone_excesses(branch.text)):
            places[branch, place] = _floors(names, formulas, asserted_by_rule)
    unshown = {branch for branch, _ in sc._unmatched_evidence_obligations(places)}
    for branch in [branch for branch in missing if branch in unshown][:1]:
        notes[branch] = notes.get(branch, "") + _NOTE
    shown = {branch for branch, _ in places} - unshown
    return tuple(branch for branch in missing if branch not in shown)


def _lone_excesses(text: str) -> int:
    """How many such places a clause has; 0 if it has another condition word."""

    places = [match.span() for match in _EXCESS_IF_ANY.finditer(text)]
    lone = all(
        any(start < cue.start() and cue.end() < end for start, end in places)
        for cue in sc._source_exception_or_applicability_matches(
            text, branch_openers=True
        )
    )
    return len(places) if lone else 0


def _floors(
    names: Sequence[str],
    formulas: Mapping[str, list[str]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
) -> set[tuple[str, str]]:
    """The floored subtractions of these rules that can show a place, or none."""

    pending, read = list(names), set()
    while pending:
        name = pending.pop()
        if name in read:
            continue
        read.add(name)
        for formula in formulas.get(name, ()):
            if _floored_subtractions(formula) is None:
                return set()
            pending += formulas.keys() & set(sc._FORMULA_IDENTIFIER.findall(formula))
    found = set()
    for name in names:
        values = [
            sc._rulespec_runtime_decimal(
                sc._test_case_asserted_output_value(case, name)
            )
            for case in asserted_by_rule.get(name, ())
        ]
        if 0 in values and any(value is not None and value > 0 for value in values):
            # A rule with several versions has the floor in each of them.
            texts = formulas.get(name) or [""]
            versions = [_floored_subtractions(text) or set() for text in texts]
            found |= {(name, text) for text in min(versions, key=len)}
    return found


def _floored_subtractions(formula: str) -> set[str] | None:
    """Each ``A - B`` of ``max(0, A - B)``; None if any other minus is in the formula.

    A sum beside the minus has to stand in brackets: ``max(0, a + b - c)`` could be the
    sum of ``a`` and an excess that has no floor.
    """

    found: set[str] = set()
    # One entry for each open bracket: whether it is a call of `max`, and its arguments.
    open_brackets: list[tuple[bool, list[list[str]]]] = [(False, [[]])]
    before = ""
    for token in _TOKEN.findall(formula):
        if token in ("(", "[", "{"):
            open_brackets.append((token == "(" and before == "max", [[]]))
        elif token in (")", "]", "}"):
            is_max, arguments = open_brackets.pop()
            if not open_brackets:
                return None
            for argument in arguments:
                if "-" in argument:
                    if (
                        not is_max
                        or len(arguments) != 2
                        or ["0"] not in arguments
                        or "+" in argument
                    ):
                        return None
                    found.add(" ".join(argument))
            inner = ", ".join(" ".join(argument) for argument in arguments)
            open_brackets[-1][1][-1].append(f"({inner})")
        elif token == ",":
            open_brackets[-1][1].append([])
        elif token == "-" and not _OPERAND_END.fullmatch(before):
            return None
        else:
            open_brackets[-1][1][-1].append(token)
        before = token
    left = [argument for _, arguments in open_brackets for argument in arguments]
    return None if any("-" in argument for argument in left) else found
