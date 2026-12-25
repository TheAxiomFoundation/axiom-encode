"""An item of a printed formula that another section of the Act works out.

"Net income is the net income, calculated using the formula in section ME 3" makes a
list of items look like a computation of its own, but the arithmetic is in section
ME 3, and so is its proof. So the list is met when every amount that the module gives
is the printed formula, with the import from the module of section ME 3 where the
formula prints "net income". The check of the formula itself compares only the kinds of
operation, so without this the import could stand twice or in another place. A module
that uses the import in another way keeps today's demand of a case for the list, and
one that doesn't use it is refused: an input is not enough.
"""

from __future__ import annotations

import ast
import contextlib
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .imported_export_evidence import ResolvedImportedExport, _named, _payload
from .same_case_execution import SameCaseEvidence

# A whole section of the same Act: not "section ME 3(2)", "section 8 of the Tax Act"
# or "section ME 3 or ME 4".
_ELSEWHERE = re.compile(
    r"\b(?:calculated|computed)\s+(?:using\s+the\s+formula\s+in|under)\s+section\s+"
    r"(?P<section>(?:[A-Z]{1,3}\s)?\d+[A-Z]{0,3})\b"
    r"(?!\s*\(|\s+(?:of|in)\s+(?:the|that|an?)\s|,?\s+(?:and|or|to)\s+(?:[A-Z]{1,3}\s)?\d)"
)
# The start of an item: its label, alone on a line or in brackets, may come first.
_START = r"(?:\A|[:;—]|\n)\s*(?:\([a-z]{1,4}\)\s+|[a-z]{1,4}[^\S\n]*\n\s*)?"
_ITEM = re.compile(
    _START + r"(?P<name>[^\W\d_][^:;,—.\n]*?)\s+(?:is|are|means)\s[^.:;]*\Z"
)
# A condition or a limit in words that the shared readers of operations don't know.
_MORE = re.compile(
    r"\b(?:if|unless|except|when|where|while|until|only|but|not|no|nil|zero|provided"
    r"|however|instead|otherwise|without|ignor\w*|disregard\w*|treat\w*|limit\w*"
    r"|(?:max|min)imum|at\s+(?:least|most)|half|double|twice|nearest|round\w*"
    r"|calculated|computed|determined)\b",
    re.IGNORECASE,
)
_FORMULA = re.compile(
    r"\bformula(?:\s+is)?\s*[—:]\s*(?P<printed>(?:[^.;:—]|\.(?=\d))+)(?:[.;]|\Z)"
)
_PART = re.compile(
    r"(?P<name>[^\W\d_](?:[\w'’-]|[^\S\n](?=[^\W\d_]))*)"
    r"|\d[\d,]*(?:\.\d+)?|[−–+×÷*/()-]|\s+"
)
_SIGNS = str.maketrans("−–×÷", "--*/", ",")
_NO_AMOUNT = frozenset(("judgment", "boolean", "bool", "text", "string", "date"))


@dataclass(frozen=True)
class CitedItems:
    """The items that other sections work out, and the printed formula they are in."""

    sections: Mapping[str, str]
    formula: ast.expr


def _spelled(name: str) -> str:
    """A printed name as a module writes it: "net income" is ``net_income``."""
    return "_".join(re.sub(r"[^\w\s]", "", name).lower().split())


def _names(expression: ast.expr) -> set[str]:
    return {node.id for node in ast.walk(expression) if isinstance(node, ast.Name)}


def _printed_formula(text: str, items: Collection[str]) -> ast.expr | None:
    """The one printed formula with these items, if the text defines all its names."""
    from . import source_completeness as s

    found = []
    for printed in _FORMULA.finditer(text):
        parts = list(_PART.finditer(printed["printed"]))
        spelled = " ".join(
            _spelled(part["name"]) if part["name"] else part[0].translate(_SIGNS)
            for part in parts
        )
        defined = all(
            re.search(rf"{_START}{re.escape(name)}(?:\s*,|\s+(?:is|are|means)\s)", text)
            for part in parts
            if (name := part["name"])
        )
        with contextlib.suppress(SyntaxError):
            formula = ast.parse(f"({spelled})", mode="eval").body
            if (
                defined
                and not _PART.sub("", printed["printed"])
                and s._is_supported_arithmetic_expression(formula)
                and set(items) <= _names(formula)
            ):
                found.append(formula)
    return found[0] if len(found) == 1 else None


def cited_items(clause: str, citation: str, source_text: str) -> CitedItems | None:
    """The items that other sections work out, if the clause states nothing else.

    The clause has to say what something is: "a person with an amount calculated under
    section ME 3 must file a return" gives no item.
    """
    from . import source_completeness as s

    act, _, own = citation.strip("/").rpartition("/section/")
    rest = _ELSEWHERE.sub(" ", clause)
    more = (_MORE, s._UNREAD_OPERATION, *s._MARKED_CLAUSE_OPERATIONS.values())
    found = list(_ELSEWHERE.finditer(clause))
    items = [_ITEM.search(clause[: place.start()]) for place in found]
    sections = [place["section"].lower().replace(" ", "-") for place in found]
    if (
        not act.startswith("nz/statute/")
        or not found
        or None in items
        or len({own.split("/")[0], *sections}) <= len(sections)
        or s.source_states_explicit_computation(rest)
        or s._formula_operation_kinds(rest)
        or any(words.search(rest) for words in more)
    ):
        return None
    names = [_spelled(item["name"]) for item in items]
    formula = _printed_formula(source_text, names)
    if formula is None:
        return None
    paths = (f"{act}/section/{section}" for section in sections)
    return CitedItems(dict(zip(names, paths, strict=True)), formula)


def _is_amount(rule: Mapping[str, Any]) -> bool:
    return (
        rule.get("kind") == "derived"
        and str(rule.get("dtype")).lower() not in _NO_AMOUNT
    )


def _imported_from(section: str, exports: Sequence[ResolvedImportedExport]) -> set[str]:
    """The imported amounts that the module of a section gives, not its steps."""
    from . import source_completeness as s

    names = set()
    for export in exports:
        name = export.export_name
        module = (export.canonical_target or export.import_uri).partition("#")[0]
        rules = _named(_payload(export.content) or {}, "rules") or {}
        read = {
            read
            for other, rule in rules.items()
            for version in rule.get("versions") or ()
            for read in s._formula_read_names(str(version.get("formula")))
            if other != read
        }
        if (
            module in s._own_unit_targets(section)
            and _is_amount(rules.get(name) or {})
            and name not in read
        ):
            names.add(name)
    return names


def _is_printed(
    amount: ast.expr,
    items: CitedItems,
    imported: Mapping[str, set[str]],
    constants: Mapping[str, Any],
) -> bool:
    """Whether an amount is the printed formula, with each import in its place.

    Any other name stands for the printed words that it ends with, as
    ``kite_credit_weekly_periods`` does for "weekly periods", or for a printed number
    that is its value.
    """
    from . import source_completeness as s

    if isinstance(amount, ast.Call):
        # No amount below zero is a condition, and those are for other checks.
        rest = [
            side
            for side in amount.args
            if s._known_numeric_formula_value(side, dict(constants)) != 0
        ]
        if ast.unparse(amount.func) != "max" or (len(amount.args), len(rest)) != (2, 1):
            return False
        return _is_printed(rest[0], items, imported, constants)
    printed = {name: 10**9 + n for n, name in enumerate(sorted(_names(items.formula)))}
    numbers = {
        s._rulespec_runtime_decimal(node.value)
        for node in ast.walk(items.formula)
        if isinstance(node, ast.Constant)
    }
    stands: dict[str, Any] = {}
    for name in _names(amount):
        item = [item for item, names in imported.items() if name in names]
        ends = [place for place in printed if f"_{name}".endswith(f"_{place}")]
        place = max(item or ends, key=len, default=None)
        number = s._rulespec_runtime_decimal(constants.get(name))
        if place in items.sections and not item:
            return False
        if place is None and (number is None or number not in numbers):
            return False
        stands[name] = number if place is None else printed[place]
    return s._formula_arithmetic_topology(
        ast.unparse(amount), environment=stands
    ) == s._formula_arithmetic_topology(ast.unparse(items.formula), environment=printed)


def uses_the_import(
    items: CitedItems,
    *,
    exports: Sequence[ResolvedImportedExport],
    rules: Mapping[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    formula_environment: dict[str, Any],
    evidence: SameCaseEvidence | None,
    content: str,
) -> bool | None:
    """Whether every amount of the module is the printed formula in all its cases.

    ``False`` if no amount uses the import, and ``None`` if one does in another way.
    A case that gives zero without the formula says nothing, but one has to show it.
    An amount that another one is worked out from is a step, and is read there.
    """
    from . import source_completeness as s

    derived = {n: rule for n, rule in rules.items() if rule.get("kind") == "derived"}
    imported = {
        item: _imported_from(section, exports)
        for item, section in items.sections.items()
    }
    shown: dict[str, list[bool]] = {n: [] for n, r in derived.items() if _is_amount(r)}
    steps: set[str] = set()
    used: set[str] = set()
    for name, case in (
        (n, case) for n in shown for case in asserted_by_rule.get(n, ())
    ):
        recorded = evidence.values(case, content) if evidence is not None else None
        environment = {**formula_environment, **(recorded[0] if recorded else {})}
        known = s._case_asserted_dependency_environment(
            derived, case, formula_environment=environment
        )
        reached = {"formula_environment": environment, "dependency_environment": known}
        execution = s._case_formula_execution(derived[name], case, **reached)
        amount = execution and s._parse_formula_expression(
            s._expand_reached_formula_dependencies(
                execution.leaf, principal_rules=derived, case=case, **reached
            )
        )
        if amount is None:
            # A condition on the import, for one, can't be read without its value.
            used |= s._formula_read_names(
                str(s._rule_formula_text_for_case(derived[name], case))
            )
            shown[name].append(False)
            continue
        steps |= s._formula_read_names(execution.leaf)
        used |= _names(amount)
        constants = s._formula_environment_for_case(formula_environment, case)
        if s._known_numeric_formula_value(amount, constants) != 0:
            shown[name].append(
                not derived.keys() & _names(amount)
                and _is_printed(amount, items, imported, constants)
            )
    if not all(names & used for names in imported.values()):
        return False
    given = shown.keys() - steps
    return all(shown[name] and all(shown[name]) for name in given) or None
