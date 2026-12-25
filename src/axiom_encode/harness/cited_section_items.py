"""An item of a printed formula that another section of the Act works out.

"Net income is the net income, calculated using the formula in section ME 3" makes a
list of items look like a computation of its own, but the arithmetic is in section
ME 3, and so is its proof. Such a list needs no case of its own when the module surely
gives the printed formula: in every case each amount is that formula or zero, with the
import from the module of section ME 3 where the formula prints "net income". The check
of the formula itself compares only the kinds of operation, so it would not see the
import twice or in another place. Any other text and any other module keep the demand,
an input for the item too.
"""

from __future__ import annotations

import ast
import contextlib
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from .imported_export_evidence import ResolvedImportedExport, _named, _payload
from .same_case_execution import SameCaseEvidence

_START = r"(?:\A|[:;—\n])\s*(?:\([a-z]{1,4}\)\s+)?"
_NAME = r"[^\W\d_](?:\w|-(?=[^\W\d_])|[^\S\n](?=[^\W\d_]))*"
# The whole text of the item. After the section, with or without its title, it may only
# say for which period and of whom.
_ITEM = re.compile(
    rf"{_START}(?P<name>{_NAME}?)\s+(?:is|are|means)\s+the\s+"
    r"(?:amount(?:\s+of(?:\s+the)?\s+(?P=name))?|(?P=name))\s*,?\s+"
    r"(?:calculated|computed)\s+(?:using\s+the\s+formula\s+in|under)\s+section\s+"
    r"(?P<section>(?:[A-Z]{1,3}\s)?\d+[A-Z]{0,3})(?:\s+\([A-Z][a-z][^()\d]*\))?"
    r"(?:,?\s+for\s+(?:an?|the)\s+(?:[a-z-]+\s+){0,3}(?:period|year)"
    r"(?:\s+containing\s+the\s+(?:[a-z-]+\s+){0,3}(?:period|year))?)?"
    r"(?:,?\s+of\s*(?:—\s*(?:\(?i\)?\s+)?)?the\s+person)?\s*(?=[:;.]|\Z)"
)
# Limits and shares that the shared readers of operations don't know, and conditions.
_LIMIT = re.compile(
    r"[$%]|\b(?:maximum|minimum|limit\w*|ceiling|cap|capped|half|halve[ds]?|doubled?"
    r"|twice|nearest|round\w*|least|most|exceed\w*|percent\w*|proportion\w*)\b",
    re.IGNORECASE,
)
_CONDITION = re.compile(
    r"\b(?:if|unless|except|when|where|while|until|only|but|not|no|nil|zero|provided"
    r"|however|instead|otherwise|without|ignor\w*|disregard\w*|treat\w*"
    r"|calculated|computed|determined)\b",
    re.IGNORECASE,
)
# One line. A formula on more lines can be a fraction.
_FORMULA = re.compile(r"\bformula(?:\s+is)?\s*[—:]\s*(?P<printed>[^\n]+?)\.(?=\s|\Z)")
_PART = re.compile(rf"(?P<name>{_NAME})|\d[\d,]*(?:\.\d+)?|[−+×÷()]|[^\S\n]+")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_SIGNS = str.maketrans("−×÷", "-*/", ",")


@dataclass(frozen=True)
class CitedItems:
    """The items that other sections work out, and the printed formula they are in."""

    sections: Mapping[str, str]
    formula: ast.expr
    # The numbers that the list gives to other names of the formula.
    stated: Mapping[str, Decimal]


def _spelled(name: str) -> str:
    """A printed name as a module writes it: "whānau in-kind" is ``whanau_in_kind``."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[-\s]+", "_", plain.strip()).lower()


def _names(expression: ast.expr) -> set[str]:
    return {node.id for node in ast.walk(expression) if isinstance(node, ast.Name)}


def cited_items(clause: str, citation: str, source_text: str) -> CitedItems | None:
    """What a clause says about items of other sections, if all of it is understood.

    ``None`` if the clause has a computation, a condition or a limit of its own, if the
    source prints no other computation or limit but one formula with these items, and
    if that formula can't be read whole.
    """
    from . import source_completeness as s

    act, _, own = citation.strip("/").rpartition("/section/")
    items = list(_ITEM.finditer(clause))
    if not act.startswith("nz/") or not items:
        return None
    paths = [i["section"].lower().replace(" ", "-") for i in items]
    sections = dict(zip([_spelled(i["name"]) for i in items], paths, strict=True))
    found = [
        (printed, formula)
        for printed in _FORMULA.finditer(source_text)
        if (formula := _printed_formula(printed["printed"]))
        and sections.keys() <= _names(formula)
    ]
    if len(found) != 1 or own.split("/")[0] in paths or len({*paths}) < len(paths):
        return None
    ((printed, formula),) = found
    stated = {}
    for part in _PART.finditer(printed["printed"]):
        if not part["name"] or (name := _spelled(part["name"])) in sections:
            continue
        defined = re.search(
            rf"{_START}{re.escape(part['name'])}(?:\s*,|\s+(?:is|are|means)\b)"
            r"(?P<text>(?:[^:;.]|\.(?=\d))*)",
            source_text,
        )
        numbers = _NUMBER.findall(defined["text"]) if defined else ()
        if not defined or len(numbers) > 1:
            return None
        if numbers:
            stated[name] = Decimal(numbers[0].replace(",", ""))
            # Only the amount itself: "$36,000", not "40 cents in the dollar".
            if not re.search(rf"[\s$]{re.escape(numbers[0])}\s*\Z", defined["text"]):
                return None
            source_text = source_text.replace(f"${numbers[0]}", " ")
            clause = clause.replace(f"${numbers[0]}", " ")
    clause = _ITEM.sub(" ", clause)
    rest = _ITEM.sub(" ", source_text.replace(printed["printed"], " "))
    more = (_LIMIT, s._UNREAD_OPERATION, *s._MARKED_CLAUSE_OPERATIONS.values())
    if (
        _CONDITION.search(clause)
        or s._formula_operation_kinds(rest)
        or any(words.search(rest) for words in more)
    ):
        return None
    paths = {item: f"{act}/section/{path}" for item, path in sections.items()}
    return CitedItems(paths, formula, stated)


def _printed_formula(printed: str) -> ast.expr | None:
    from . import source_completeness as s

    spelled = " ".join(
        _spelled(part["name"]) if part["name"] else part[0].translate(_SIGNS)
        for part in _PART.finditer(printed)
    )
    with contextlib.suppress(SyntaxError):
        formula = ast.parse(f"({spelled})", mode="eval").body
        if s._is_supported_arithmetic_expression(formula) and not _PART.sub(
            "", printed
        ):
            return formula
    return None


def _imported(
    item: str, section: str, exports: Sequence[ResolvedImportedExport]
) -> str | None:
    """The import of what the module of a section calls by the item's name.

    Of ``net_income`` and ``weekly_net_income`` that is the first, and of
    ``weekly_net_income`` and ``yearly_net_income`` neither is sure.
    """
    from . import source_completeness as s

    for export in exports:
        name = export.export_name
        module = (export.canonical_target or export.import_uri).partition("#")[0]
        rules = _named(_payload(export.content) or {}, "rules") or {}
        named = {rule for rule in rules if f"_{rule}".endswith(f"_{item}")}
        if module in s._own_unit_targets(section) and (name == item or named == {name}):
            return name
    return None


def _is_printed(
    amount: ast.expr,
    items: CitedItems,
    imported: Mapping[str, str | None],
    constants: dict[str, Any],
) -> bool:
    """Whether an amount is the printed formula, with each import in its place.

    Any other name stands for the printed words that it ends with, as
    ``kite_credit_weekly_periods`` does for "weekly periods", and has the number that
    the list gives. A name without printed words has to be a number of the formula.
    """
    from . import source_completeness as s

    if isinstance(amount, ast.Call):
        # No amount below zero is a condition, and those are for other checks.
        rest = [
            side
            for side in amount.args
            if s._known_numeric_formula_value(side, constants) != 0
        ]
        return (
            ast.unparse(amount.func) == "max"
            and len(rest) == 1
            and _is_printed(rest[0], items, imported, constants)
        )
    printed = {name: 10**9 + n for n, name in enumerate(sorted(_names(items.formula)))}
    stands: dict[str, Any] = {}
    for name in _names(amount):
        ends = [place for place in printed if f"_{name}".endswith(f"_{place}")]
        place = max(ends, key=len, default=None)
        number = s._rulespec_runtime_decimal(constants.get(name))
        if (
            imported.get(place, name) != name
            or items.stated.get(place, number) != number
        ):
            return False
        stands[name] = printed.get(place, number)
    return s._formula_arithmetic_topology(
        ast.unparse(amount), environment=stands
    ) == s._formula_arithmetic_topology(ast.unparse(items.formula), environment=printed)


def _is_reached(rule: Mapping[str, Any], reached: set[str]) -> bool:
    """Whether the cases reach every branch of a rule that isn't plainly zero."""
    from . import source_completeness as s

    leaves = [
        s._formula_structural_leaves(str(version.get("formula")))
        for version in rule.get("versions") or ()
    ]
    expressions = [
        s._parse_formula_expression(leaf)
        for of_version in leaves
        for leaf in of_version or ("",)
    ]
    return all(
        expression is not None
        and (
            ast.unparse(expression) in reached
            or s._known_numeric_formula_value(expression, {}) == 0
        )
        for expression in expressions
    )


def gives_the_printed_formula(
    items: CitedItems,
    *,
    exports: Sequence[ResolvedImportedExport],
    rules: dict[str, dict[str, Any]],
    asserted_by_rule: Mapping[str, Sequence[dict[str, Any]]],
    formula_environment: dict[str, Any],
    evidence: SameCaseEvidence | None,
    content: str,
) -> bool:
    """Whether in every case each amount of the module is the printed formula or zero.

    An amount that another one is worked out from in the same case is a step of that
    one. Nothing is sure if a case can't be worked out, if a rounding changes an amount,
    or if no case reaches some branch.
    """
    from . import source_completeness as s

    imported = {
        item: _imported(item, section, exports)
        for item, section in items.sections.items()
    }
    amounts = {n for n, rule in rules.items() if rule.get("dtype") != "Judgment"}
    cases = {id(c): c for name in amounts for c in asserted_by_rule.get(name, ())}
    reached: dict[str, set[str]] = {name: set() for name in amounts}
    unshown = set(amounts)
    for case in cases.values():
        recorded = evidence.values(case, content) if evidence is not None else None
        environment = {**formula_environment, **(recorded[0] if recorded else {})}
        known = s._case_asserted_dependency_environment(
            rules, case, formula_environment=environment
        )
        values = {"formula_environment": environment, "dependency_environment": known}
        leaves = {}
        for name in amounts:
            if not any(case is asserted for asserted in asserted_by_rule.get(name, ())):
                continue
            execution = s._case_formula_execution(rules[name], case, **values)
            leaf = execution and s._parse_formula_expression(execution.leaf)
            if leaf is None or execution.unrounded_value not in (
                None,
                s._rulespec_runtime_decimal(
                    s._formula_execution_runtime_value(execution)
                ),
            ):
                return False
            leaves[name] = ast.unparse(leaf)
            reached[name].add(leaves[name])
        steps = set().union(*map(s._formula_read_names, leaves.values()))
        constants = s._formula_environment_for_case(formula_environment, case)
        for name in leaves.keys() - steps:
            amount = s._parse_formula_expression(
                s._expand_reached_formula_dependencies(
                    leaves[name], principal_rules=rules, case=case, **values
                )
            )
            if s._known_numeric_formula_value(amount, constants) == 0:
                continue
            if rules.keys() & _names(amount) or not _is_printed(
                amount, items, imported, constants
            ):
                return False
            unshown.discard(name)
        unshown -= leaves.keys() & steps
    return (
        bool(amounts)
        and not unshown
        and all(_is_reached(rules[name], reached[name]) for name in amounts)
    )
