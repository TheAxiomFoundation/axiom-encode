"""Derived rules, bounds and fallbacks must quote source text that states them.

The owner's principle: no hand-written rules; the definition has to come from
somewhere. Three checks read a RuleSpec module and its proof atoms. They are
structural and lexical: they authenticate that a rule quotes real text of the
right unit as a whole sentence or clause, and that a bound or fallback is
accompanied by wording of the right class and direction (a fallback's wording
must also share a word with its condition).
They do not prove that a quote means what the formula does; a reviewer still
judges that.

``proof:source-evidence/excerpt-required``
    A derived rule (``derived``, ``derived_relation``, or a ``parameter`` whose
    formula computes) needs a ``source`` proof atom on a ``versions[i].formula``
    path that cites the module's own unit (or a descendant path of it) and
    quotes it verbatim, as a whole sentence or clause of at least
    :data:`MIN_EXCERPT_WORDS` words. An ``import`` atom supports only the
    imported term.

``proof:operator-support/floor-unstated``
    A floor or clamp (``min``/``max``, or the equivalent ``if a < b: a else:
    b``) needs, in an admissible excerpt on the same version's formula, a
    phrase of that construct's own class and direction, not negated, and in
    the same clause as a literal bound.

``proof:operator-support/default-unstated``
    A conditional whose final ``else`` (or ``_ =>`` arm) is a literal or
    trivially folded zero, ``false`` or empty value needs, in an admissible
    excerpt on the same version's formula, a phrase that states the zero or
    negative outcome and that shares a word with the condition.

An excerpt is admissible for checks 2 and 3 when its unit is the module's
unit, an ancestor or a descendant of it, the unit of a module the module
imports, or a unit the module's own text cites (see
:func:`admissible_units`).

Each check has a mode, read at call time: ``"off"`` produces nothing,
``"report"`` produces findings that the CI step records apart from its issues
(they change no verdict), and ``"refuse"`` makes them blocking CI issues. A
floor that an existing validator demands (``find_nonnegative_amount_reduction
_issues``) is never refused by check 2, whatever its mode: it is reported as
``demanded-floor`` until the owner decides that demand.

The constructs come from the formula parser the encoder already uses
(``source_completeness._first_formula_branch_node`` for conditionals and
matches, Python's ``ast`` for each leaf expression). The stating wording is a
closed allow-list per construct and per language; no list names words that
refuse. English is the only language of the corpus these lists were built
from (``data/corpus/provisions`` of the pinned release holds only ``us*``
jurisdictions), so a module in another language finds no stating phrase.
"""

from __future__ import annotations

import ast
import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Final, Iterable, Iterator, Mapping

import yaml

from ..checks import IssueSubject, ValidationIssue, declare_check, issue_record
from . import source_completeness as sc
from .amendment_timing import normalize_proof_location
from .proof_validator import (
    _source_contains_proof_evidence,
    _source_proof_evidence_spans,
    proof_source_evidence_texts,
    rule_proof_atoms,
)

# --------------------------------------------------------------------------
# Modes. Each is read when the check runs, so a test (or a later change of
# one line) moves a single check between the three modes.
# --------------------------------------------------------------------------

MODE_OFF: Final = "off"
MODE_REPORT: Final = "report"
MODE_REFUSE: Final = "refuse"
MODES: Final = (MODE_OFF, MODE_REPORT, MODE_REFUSE)

EXCERPT_REQUIRED_MODE: Final[str] = MODE_REPORT
FLOOR_UNSTATED_MODE: Final[str] = MODE_REPORT
DEFAULT_UNSTATED_MODE: Final[str] = MODE_REPORT

#: Bounds for the report-mode record kept in a CI result (the verdict metric
#: that persists it is limited to 32 MiB in all).
MAX_REPORT_RECORDS: Final = 200
MAX_REPORT_BYTES: Final = 256 * 1024
MAX_REPORT_MESSAGE_CHARS: Final = 2000

#: Shortest quote that counts as a stating sentence or clause (check 1). On
#: main, verbatim formula excerpts that hand reads judged stating ran from 5
#: words up; 99% of all verbatim formula excerpts have at least 4 words.
MIN_EXCERPT_WORDS: Final = 4

_SITE = "axiom_encode/harness/source_statement_checks.py:find_source_statement_issues"

CHECK_EXCERPT_REQUIRED = declare_check(
    "proof:source-evidence/excerpt-required",
    title="Derived rule quotes no whole sentence or clause of its own unit",
    requires=(
        "Each `derived` / `derived_relation` rule, and each `parameter` whose "
        "formula computes, has a proof atom on a `versions[i].formula` path "
        "with `source.corpus_citation_path` equal to the module's unit (or a "
        "descendant path of it) and a `source.excerpt` that is verbatim in "
        "that text, is a whole sentence or clause of it (starts and ends at "
        "a sentence or clause boundary, at least 4 words). An `import` atom "
        "never satisfies "
        "this. The check authenticates the quote; it does not prove that the "
        "quote states the formula."
    ),
    why=(
        "A rule is not hand-written only if a sentence of the text states it. "
        "A citation path without an excerpt names a document, not the sentence "
        "that defines the rule, so nothing shows where the formula comes from."
    ),
    fix=(
        "Add a `source` proof atom at `versions[i].formula` whose "
        "`corpus_citation_path` is the module's unit and whose `excerpt` "
        "copies, verbatim and contiguous, the whole sentence or clause that "
        "states this rule. For a rule that only renames an imported term, "
        "quote the sentence that states the equivalence. If no sentence of "
        "the unit states the rule, remove the rule."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_FLOOR_UNSTATED = declare_check(
    "proof:operator-support/floor-unstated",
    title="Floor or clamp that no excerpt of the rule states",
    requires=(
        "A formula with `max(0, X)`, a `min`/`max` with a literal or parameter "
        "bound, a `min`/`max` of two values, a bound inside a table index, or "
        "the same bound written as `if a < b: a else: b` has, in an "
        "admissible excerpt on the same version's formula, a phrase of that "
        "construct's class and direction that no negator precedes in its "
        "clause, in the same clause as a literal bound."
    ),
    why=(
        "A floor or a cap changes results at the boundary. When the text does "
        "not state it, the bound is invented: a zero floor hides a negative "
        "result that the text leaves to another rule, and a clamped table "
        "index answers for a household size the table does not cover."
    ),
    fix=(
        "Quote, in a `source` atom on this version's formula, the sentence "
        "that states the bound (for example 'not to exceed $500', 'the lesser "
        "of', 'the excess, if any'). If the text does not state it, remove the "
        "bound: write the computation the text states and nothing more. A "
        "floor that a validator demands (taxable income, benefit reductions) "
        "is reported, not refused, until the owner decides that demand."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_DEFAULT_UNSTATED = declare_check(
    "proof:operator-support/default-unstated",
    title="Zero or false fallback branch that no excerpt states",
    requires=(
        "A conditional whose final `else:` branch (or `_ =>` match arm) is "
        "`0`, `false` or an empty value (also after trivial folding such as "
        "`0 * x`) has, in an admissible excerpt on the same version's formula, "
        "a phrase that states the zero or negative outcome and shares a word "
        "with the condition."
    ),
    why=(
        "A fallback of zero or false is a rule about the cases the text does "
        "not describe. When the text is silent, the fallback is invented and "
        "decides real cases."
    ),
    fix=(
        "Quote, in a `source` atom on this version's formula, the sentence "
        "that states the zero or negative outcome ('no benefits shall be "
        "issued', 'is not eligible', 'shall receive nothing'), or (pending "
        "owner decision) one that restricts the amount to the condition's "
        "population ('shall be limited to those households whose ...'); a "
        "sentence of another unit is admissible only when the module imports "
        "that unit's module or its own text cites that unit. The rules engine "
        "requires `else:`, so when no sentence states or restricts it, do not "
        "write the conditional: encode the amount as an ungated rule and the "
        "condition as its own Judgment rule, or defer the gated output in "
        "`module.deferred_outputs`."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)

_CHECK_MODE_NAMES: Final = {
    CHECK_EXCERPT_REQUIRED.id: "EXCERPT_REQUIRED_MODE",
    CHECK_FLOOR_UNSTATED.id: "FLOOR_UNSTATED_MODE",
    CHECK_DEFAULT_UNSTATED.id: "DEFAULT_UNSTATED_MODE",
}

#: ``IssueSubject.field`` of a floor finding whose floor an existing validator
#: demands; such a finding is reported in every mode except ``off``.
DEMANDED_FLOOR_FIELD: Final = "demanded-floor"


def check_mode(check_id: str) -> str:
    """The current mode of one of the three checks.

    Read at call time from this module's constants. A value outside
    :data:`MODES` raises, so a typo never silently changes a verdict.
    """
    name = _CHECK_MODE_NAMES.get(check_id)
    if name is None:
        raise KeyError(check_id)
    mode = globals()[name]
    if not isinstance(mode, str) or mode not in MODES:
        raise ValueError(f"{name} must be one of {MODES}, not {mode!r}")
    return mode


def source_statement_checks_refuse() -> bool:
    """Whether any of the three checks is in ``"refuse"`` mode now."""
    return any(check_mode(check_id) == MODE_REFUSE for check_id in _CHECK_MODE_NAMES)


# --------------------------------------------------------------------------
# Rule scope
# --------------------------------------------------------------------------

_DERIVED_KINDS: Final = frozenset({"derived", "derived_relation"})
_FORMULA_PATH = re.compile(r"^versions\[(\d+)\]\.formula(?![\w\[])")


def _rule_formulas(rule: Mapping[str, Any]) -> tuple[tuple[int, str], ...]:
    versions = rule.get("versions")
    if not isinstance(versions, list):
        return ()
    return tuple(
        (index, str(version["formula"]))
        for index, version in enumerate(versions)
        if isinstance(version, dict)
        and version.get("formula") is not None
        and not isinstance(version.get("formula"), (dict, list))
    )


def _is_literal_expression(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_literal_expression(node.operand)
    return isinstance(node, ast.Name) and node.id in {"true", "false"}


def _formula_computes(formula: str) -> bool:
    """A formula that is more than one literal value."""
    expression = sc._parse_formula_expression(formula)
    return not _is_literal_expression(expression)


def rule_is_derived(rule: Mapping[str, Any]) -> bool:
    """The rules check 1 covers: derived kinds and computing parameters."""
    kind = str(rule.get("kind") or "").strip()
    formulas = _rule_formulas(rule)
    if kind in _DERIVED_KINDS:
        return bool(formulas) or kind == "derived_relation"
    if kind == "parameter":
        return any(_formula_computes(formula) for _, formula in formulas)
    return False


# --------------------------------------------------------------------------
# Formula structure: conditionals from the branch parser, leaves from ``ast``
# --------------------------------------------------------------------------

_MAX_FORMULA_DEPTH: Final = 32
_BRANCH_PLACEHOLDER: Final = "__axiom_branch__"


@dataclass(frozen=True)
class FormulaParts:
    """The leaf expressions and the conditionals of one formula."""

    expressions: tuple[ast.expr, ...]
    branches: tuple[Any, ...]  # source_completeness._FormulaBranchNode
    parsed: bool


def formula_parts(formula: str) -> FormulaParts:
    expressions: list[ast.expr] = []
    branches: list[Any] = []
    parsed = _collect_formula_parts(formula, expressions, branches, depth=0)
    return FormulaParts(tuple(expressions), tuple(branches), parsed)


def _collect_formula_parts(
    text: str, expressions: list[ast.expr], branches: list[Any], *, depth: int
) -> bool:
    if depth > _MAX_FORMULA_DEPTH:
        return False
    stripped = text.strip()
    if not stripped:
        return True
    node = sc._first_formula_branch_node(stripped)
    if node is None:
        expression = sc._parse_formula_expression(stripped)
        if expression is None:
            return False
        expressions.append(expression)
        return True
    branches.append(node)
    ok = True
    if not sc._formula_branch_spans_expression(stripped, node):
        outer = stripped[: node.start] + _BRANCH_PLACEHOLDER + stripped[node.end :]
        ok = _collect_formula_parts(outer, expressions, branches, depth=depth + 1)
    for part in (*node.selectors, *node.choices):
        ok = _collect_formula_parts(part, expressions, branches, depth=depth + 1) and ok
    return ok


def _number(node: ast.AST | None, constants: Mapping[str, float]) -> float | None:
    """The numeric value of a literal, a signed literal or a literal parameter."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return None if isinstance(node.value, bool) else float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _number(node.operand, constants)
        if value is None:
            return None
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    return None


def _literal_number(node: ast.AST | None) -> float | None:
    return _number(node, {})


def _is_zero(node: ast.AST | None, constants: Mapping[str, float]) -> bool:
    return _number(node, constants) == 0


def _is_false(node: ast.AST | None) -> bool:
    return (isinstance(node, ast.Constant) and node.value is False) or (
        isinstance(node, ast.Name) and node.id == "false"
    )


def _folds_to_empty_or_false(
    node: ast.AST | None, constants: Mapping[str, float]
) -> bool:
    """``0``, ``false``, ``""``, an empty literal, or a trivial fold to one.

    The folds are closed: a product with a zero factor, a quotient with a
    zero numerator, a sign on a zero, and a conjunction with a ``false``.
    """
    if node is None:
        return False
    if _is_zero(node, constants) or _is_false(node):
        return True
    if isinstance(node, ast.Constant):
        return node.value == "" or node.value is None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult):
            return _folds_to_empty_or_false(
                node.left, constants
            ) or _folds_to_empty_or_false(node.right, constants)
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            return _folds_to_empty_or_false(node.left, constants)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _folds_to_empty_or_false(node.operand, constants)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return any(_is_false(value) for value in node.values)
    return False


# Floor / clamp constructs (check 2). Closed: a call of ``max`` or ``min``
# with two or more positional arguments, or an ``if`` that selects between
# the two operands of its own single comparison, classified by its operands.
CONSTRUCT_ZERO_FLOOR: Final = "zero-floor"  # max(0, X)
CONSTRUCT_CONSTANT_CAP: Final = "constant-cap"  # min(X, C)
CONSTRUCT_CONSTANT_FLOOR: Final = "constant-floor"  # max(X, C), C != 0
CONSTRUCT_LESSER_OF: Final = "lesser-of"  # min(X, Y), no constant
CONSTRUCT_GREATER_OF: Final = "greater-of"  # max(X, Y), no constant
CONSTRUCT_INDEX_UPPER: Final = "index-upper-clamp"  # table[min(n, 8)]
CONSTRUCT_INDEX_LOWER: Final = "index-lower-clamp"  # table[max(n, 1)]
FLOOR_CONSTRUCTS: Final = (
    CONSTRUCT_ZERO_FLOOR,
    CONSTRUCT_CONSTANT_CAP,
    CONSTRUCT_CONSTANT_FLOOR,
    CONSTRUCT_LESSER_OF,
    CONSTRUCT_GREATER_OF,
    CONSTRUCT_INDEX_UPPER,
    CONSTRUCT_INDEX_LOWER,
)


@dataclass(frozen=True)
class Construct:
    kind: str
    text: str
    #: The literal bound (for constant and index constructs), else ``None``.
    bound: float | None = None
    #: Words of the operands (for the relevance of a default's condition).
    condition_text: str = ""


@dataclass(frozen=True)
class _Bound:
    function: str  # "min" or "max"
    operands: tuple[ast.expr, ...]
    text: str


def _clamp_call(node: ast.AST) -> _Bound | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"max", "min"}
        and len(node.args) >= 2
        and not node.keywords
    ):
        return _Bound(node.func.id, tuple(node.args), ast.unparse(node))
    return None


def _negated(value: ast.AST) -> ast.AST | None:
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
        return value.operand
    if (
        isinstance(value, ast.BinOp)
        and isinstance(value.op, ast.Sub)
        and _literal_number(value.left) == 0
    ):
        return value.right
    return None


def _is_absolute_value(bound: _Bound) -> bool:
    """``max(X, -X)`` / ``max(X, 0 - X)``: an absolute value, not a bound."""
    if bound.function != "max" or len(bound.operands) != 2:
        return False
    first, second = bound.operands
    return any(
        inner is not None and ast.dump(inner) == ast.dump(other)
        for inner, other in ((_negated(second), first), (_negated(first), second))
    )


def _classify(bound: _Bound, constants: Mapping[str, float]) -> Construct:
    if bound.function == "max" and any(_is_zero(o, constants) for o in bound.operands):
        return Construct(CONSTRUCT_ZERO_FLOOR, bound.text)
    literal = next(
        (
            value
            for operand in bound.operands
            if (value := _literal_number(operand)) is not None
        ),
        None,
    )
    has_constant = literal is not None or any(
        isinstance(operand, ast.Name) and operand.id in constants
        for operand in bound.operands
    )
    if bound.function == "min":
        kind = CONSTRUCT_CONSTANT_CAP if has_constant else CONSTRUCT_LESSER_OF
    else:
        kind = CONSTRUCT_CONSTANT_FLOOR if has_constant else CONSTRUCT_GREATER_OF
    return Construct(kind, bound.text, literal)


_COMPARISONS: Final = {ast.Lt: "lt", ast.LtE: "lt", ast.Gt: "gt", ast.GtE: "gt"}


def _conditional_bound(node: Any) -> _Bound | None:
    """``if a < b: a else: b`` is ``min(a, b)``; ``if a > b: a else: b`` max."""
    if node.kind != "if" or len(node.selectors) != 1 or len(node.choices) != 2:
        return None
    test = sc._parse_formula_expression(node.selectors[0])
    then, other = (sc._parse_formula_expression(choice) for choice in node.choices)
    if (
        not isinstance(test, ast.Compare)
        or len(test.ops) != 1
        or type(test.ops[0]) not in _COMPARISONS
        or then is None
        or other is None
    ):
        return None
    left, right = test.left, test.comparators[0]
    pair = {ast.dump(left), ast.dump(right)}
    if {ast.dump(then), ast.dump(other)} != pair or len(pair) != 2:
        return None
    takes_left = ast.dump(then) == ast.dump(left)
    smaller = (_COMPARISONS[type(test.ops[0])] == "lt") == takes_left
    text = f"if {node.selectors[0].strip()}: {node.choices[0].strip()} else: "
    text += node.choices[1].strip()
    return _Bound("min" if smaller else "max", (left, right), text)


def floor_constructs(
    parts: FormulaParts, constants: Mapping[str, float] | Iterable[str]
) -> tuple[Construct, ...]:
    """Each bound of the formula, classified.

    ``constants`` maps a same-module literal parameter to its value (an
    iterable of names is read as parameters of unknown value). Each
    ``min``/``max`` inside a subscript index is an index clamp of its own
    direction; ``max(X, -X)`` is an absolute value and no construct.
    """
    values = _constant_values(constants)
    found: list[Construct] = []
    for expression in parts.expressions:
        index_calls: set[int] = set()
        for node in ast.walk(expression):
            if not isinstance(node, ast.Subscript):
                continue
            for inner in ast.walk(node.slice):
                bound = _clamp_call(inner)
                if bound is None or id(inner) in index_calls:
                    continue
                index_calls.add(id(inner))
                literal = next(
                    (
                        value
                        for operand in bound.operands
                        if (value := _literal_number(operand)) is not None
                    ),
                    None,
                )
                kind = (
                    CONSTRUCT_INDEX_UPPER
                    if bound.function == "min"
                    else CONSTRUCT_INDEX_LOWER
                )
                found.append(Construct(kind, bound.text, literal))
        for node in ast.walk(expression):
            bound = _clamp_call(node)
            if bound is None or id(node) in index_calls or _is_absolute_value(bound):
                continue
            found.append(_classify(bound, values))
    for node in parts.branches:
        bound = _conditional_bound(node)
        if bound is not None:
            found.append(_classify(bound, values))
    return tuple(found)


def _constant_values(
    constants: Mapping[str, float] | Iterable[str],
) -> Mapping[str, float]:
    if isinstance(constants, Mapping):
        return constants
    return {name: float("nan") for name in constants}


CONSTRUCT_ELSE_DEFAULT: Final = "else-default"
CONSTRUCT_MATCH_DEFAULT: Final = "match-default"


def default_constructs(
    parts: FormulaParts, constants: Mapping[str, float] | None = None
) -> tuple[Construct, ...]:
    """Each conditional whose fallback branch folds to zero/false/empty."""
    values = constants or {}
    found: list[Construct] = []
    for node in parts.branches:
        if node.kind == "if":
            if len(node.choices) != len(node.selectors) + 1:
                continue
            kind = CONSTRUCT_ELSE_DEFAULT
        elif node.kind == "match":
            if not node.patterns or node.patterns[-1].strip() != "_":
                continue
            kind = CONSTRUCT_MATCH_DEFAULT
        else:
            continue
        fallback = node.choices[-1]
        if sc._first_formula_branch_node(fallback.strip()) is not None:
            continue
        if _conditional_bound(node) is not None:
            continue  # an elementary bound, read by check 2
        if _folds_to_empty_or_false(sc._parse_formula_expression(fallback), values):
            label = "else:" if kind == CONSTRUCT_ELSE_DEFAULT else "_ =>"
            found.append(
                Construct(
                    kind,
                    f"{label} {fallback.strip()}",
                    condition_text=" ".join(node.selectors),
                )
            )
    return tuple(found)


# --------------------------------------------------------------------------
# Stating wording: closed allow-lists, per construct, direction and language
# --------------------------------------------------------------------------

#: Phrases that state a bound, per construct and direction, for English
#: text. Each list is closed: a construct passes only when one of its own
#: phrases occurs in an admissible excerpt, no negator (:data:`NEGATORS`)
#: precedes it in its clause, and (for a literal bound) the clause also
#: prints that number. The phrases were chosen from the excerpts of the 2,690
#: rules on rulespec-us main ``1aaae575`` whose formula has one of these
#: constructs (1- to 4-word n-grams ranked by lift over all excerpts on main)
#: and corrected by hand reads: wording that names a computation without a
#: bound ("subtract", "minus", "difference", "reduced by", "balance") is on
#: no list, and a cap phrase never supports a floor (nor the reverse).
_EN_CAP: Final = (
    "not to exceed",
    "not exceed",
    "not exceeding",
    "never exceed",
    "no more than",
    "not more than",
    "not greater than",
    "up to",
    "a maximum of",
    "maximum of",
    "limited to",
    "limit of",
    "limitation of",
    "capped at",
    "cap of",
    "at most",
    "in no event exceed",
    "or more",
    "and over",
    "or over",
    "and above",
)
_EN_FLOOR: Final = (
    "not less than",
    "no less than",
    "not be less than",
    "at least",
    "a minimum of",
    "minimum of",
    "minimum",
    "never fall below",
    "not fall below",
    "not below",
    "reduced below",
)
_EN_LESSER_OF: Final = (
    "lesser of",
    "smaller of",
    "lower of",
    "lesser amount",
    "the lesser",
    "whichever is less",
    "whichever is lower",
    "whichever is smaller",
    "whichever is smallest",
    "amount is smallest",
    "whichever is earlier",
    "if earlier",
    "not exceed the",
    "not to exceed the",
    "not exceeding the",
    "no more than the",
    "not more than the",
    "limited to the",
    "up to the",
)
_EN_GREATER_OF: Final = (
    "greater of",
    "larger of",
    "higher of",
    "greater amount",
    "the greater",
    "whichever is greater",
    "whichever is larger",
    "whichever is higher",
    "whichever is largest",
    "amount is largest",
    "whichever is later",
    "if later",
    "not less than the",
    "no less than the",
    "at least the",
)
_EN_NONNEGATIVE: Final = (
    "excess",
    "exceeds",
    "exceeding",
    "in excess of",
    "if any",
    "to the extent that",
    "remainder",
    "below zero",
    "less than zero",
    "to zero",
    "below $0",
    "less than $0",
    "to $0",
    "zero or less",
    "enter -0-",
    "nonnegative",
    "non-negative",
    "cannot be negative",
    "not be negative",
    "greater of zero",
    "greater of 0",
    "greater of $0",
)
_EN_INDEX_UPPER: Final = (
    "or more",
    "and over",
    "or over",
    "and above",
    "or larger",
    "or any larger",
    "or greater",
    "lesser of",
    "maximum of",
    "up to",
    "not to exceed",
)
_EN_INDEX_LOWER: Final = (
    "at least",
    "not less than",
    "or fewer",
    "or less",
    "minimum",
    "greater of",
)
_EN_DEFAULT: Final = (
    "not eligible",
    "is ineligible",
    "are ineligible",
    "be ineligible",
    "becomes ineligible",
    "ineligible for",
    "no benefits shall be",
    "no benefit shall be",
    "shall not be issued",
    "not be issued",
    "shall be zero",
    "is zero",
    "be zero",
    "equal to zero",
    "equals zero",
    "zero for",
    "$0",
    "entitled to no",
    "not entitled",
    "receive nothing",
    "receives nothing",
    "get nothing",
    "gets nothing",
    "no credit shall be",
    "no credit is allowed",
    "no deduction shall be",
    "no deduction is allowed",
    "no payment shall be",
    "no allowance shall be",
    "shall not be allowed",
    "not be allowed",
    "is not allowed",
    "are not allowed",
    "is not counted",
    "are not counted",
    "not be counted",
    "do not count",
    "does not count",
    "shall not count",
    "does not apply",
    "shall not apply",
    "not be applicable",
    "not available",
    "does not qualify",
    "do not qualify",
    "not payable",
    "not be paid",
    "only if",
    "only when",
    "only for",
    "only to",
    "do not allow",
    "does not allow",
    "do not include",
    "do not get",
    "does not get",
    # PENDING OWNER DECISION: a restriction of the benefit to the gated
    # population states the zero only by its contrapositive. Example: 7 USC
    # 2014(a) "Participation in the supplemental nutrition assistance
    # program shall be limited to those households whose incomes ...".
    "limited to those",
    "be limited to households",
    "restricted to those",
    "only those",
    "only households",
    "only individuals",
    "only persons",
)

#: Allow-lists per language. Only English text exists in the corpus the
#: checks were built against; a module in another language finds no phrase.
STATING_PHRASES: Final[Mapping[str, Mapping[str, tuple[str, ...]]]] = {
    "en": {
        CONSTRUCT_ZERO_FLOOR: _EN_NONNEGATIVE,
        # A two-value phrase of the same direction also states a constant
        # bound ("$50 or the amount ..., whichever is less").
        CONSTRUCT_CONSTANT_CAP: _EN_CAP + _EN_LESSER_OF,
        CONSTRUCT_LESSER_OF: _EN_LESSER_OF,
        CONSTRUCT_CONSTANT_FLOOR: _EN_FLOOR + _EN_GREATER_OF,
        CONSTRUCT_GREATER_OF: _EN_GREATER_OF,
        CONSTRUCT_INDEX_UPPER: _EN_INDEX_UPPER,
        CONSTRUCT_INDEX_LOWER: _EN_INDEX_LOWER,
        CONSTRUCT_ELSE_DEFAULT: _EN_DEFAULT,
        CONSTRUCT_MATCH_DEFAULT: _EN_DEFAULT,
    },
}

#: Words that negate a bound phrase when they precede it in its clause,
#: within :data:`NEGATION_WINDOW` words ("does not have a maximum of").
NEGATORS: Final = frozenset(
    {"not", "no", "never", "without", "nor", "neither", "cannot", "none"}
)
NEGATION_WINDOW: Final = 4
#: Constructs whose phrases are themselves negative outcomes: no negation
#: window applies to them.
_NEGATIVE_OUTCOME_CONSTRUCTS: Final = frozenset(
    {CONSTRUCT_ELSE_DEFAULT, CONSTRUCT_MATCH_DEFAULT}
)

_TYPOGRAPHIC: Final = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "‐": "-",
        "‑": "-",
        "‒": "-",
        "–": "-",
        "—": "-",
        " ": " ",
    }
)


def _normalized_wording(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHIC).casefold()
    return re.sub(r"\s+", " ", text).strip()


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    words = [re.escape(word) for word in _normalized_wording(phrase).split(" ")]
    # A phrase is a whole-word match: "$0" does not match "$0.54" or "$05".
    return re.compile(r"(?<![\w$])" + r"\s+".join(words) + r"(?!\w|[.,]\d)")


_PHRASE_PATTERNS: Final = {
    language: {
        construct: tuple((phrase, _phrase_pattern(phrase)) for phrase in phrases)
        for construct, phrases in lists.items()
    }
    for language, lists in STATING_PHRASES.items()
}

# A clause ends at sentence or clause punctuation (not a decimal point or a
# thousands separator) or a line end.
_CLAUSE_SPLIT = re.compile(r"(?<!\d)[.](?!\d)|[;:!?\n]|(?<=\D),|,(?=\D)")
_SMALL_NUMBER_WORDS: Final = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()


def _clauses(text: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_SPLIT.split(text) if part.strip()]


def _sentences(text: str) -> list[str]:
    return [
        part.strip()
        for part in re.split(r"(?<!\d)[.](?!\d)|[;!?\n]", text)
        if part.strip()
    ]


def _prints_number(clause: str, value: float) -> bool:
    if value != value:  # NaN: an unknown parameter value
        return True
    if value == int(value):
        whole = int(value)
        forms = {str(whole), f"{whole:,}"}
        if 0 <= whole < len(_SMALL_NUMBER_WORDS):
            forms.add(_SMALL_NUMBER_WORDS[whole])
    else:
        forms = {f"{value:g}", f"{value:,.2f}"}
    return any(
        re.search(r"(?<![\w.])\$?" + re.escape(form) + r"(?![\w]|[.,]\d)", clause)
        for form in forms
    )


def _negated_before(clause: str, start: int) -> bool:
    words = re.findall(r"[a-z']+", clause[:start])
    return any(
        word in NEGATORS or word.endswith("n't") for word in words[-NEGATION_WINDOW:]
    )


def stating_phrase(
    construct: str,
    excerpts: Iterable[str],
    *,
    bound: float | None = None,
) -> str | None:
    """The first allow-listed phrase of ``construct`` that states it.

    The phrase must occur in a clause of an excerpt with no negator before it
    in that clause (except for negative-outcome constructs) and, when the
    construct has a literal ``bound``, with that number in the same clause.
    The number may sit in the clause's own sentence for a cap or floor
    phrase that ends its clause ("limited to $500").
    """
    texts = [_normalized_wording(excerpt) for excerpt in excerpts]
    for lists in _PHRASE_PATTERNS.values():
        for phrase, pattern in lists.get(construct, ()):
            for text in texts:
                for sentence in _sentences(text):
                    for clause in _clauses(sentence):
                        for match in pattern.finditer(clause):
                            if (
                                construct not in _NEGATIVE_OUTCOME_CONSTRUCTS
                                and _negated_before(clause, match.start())
                            ):
                                continue
                            if bound is not None and not _prints_number(clause, bound):
                                continue
                            return phrase
    return None


# --------------------------------------------------------------------------
# Excerpts: verbatim, shape, relevance and admissible units
# --------------------------------------------------------------------------


def _citation_in_unit(citation_path: str, unit: str | None) -> bool:
    if not unit:
        return False
    unit = unit.strip().strip("/")
    citation_path = citation_path.strip().strip("/")
    return citation_path == unit or citation_path.startswith(unit + "/")


#: The joins landed excerpts use between quoted fragments: an ellipsis
#: (``...``, ``…``, ``[...]``) or a semicolon. Proof validation has no
#: fragment syntax (``proof:source-evidence/not-found`` refuses such an
#: excerpt as a whole); this check reads the joins that exist in the data and
#: invents none.
_FRAGMENT_JOIN = re.compile(r"\s*(?:\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…|;)\s*")


def excerpt_fragments(excerpt: str) -> tuple[str, ...]:
    """The fragments of an excerpt split at its joins; each has a word."""
    return tuple(
        fragment.strip()
        for fragment in _FRAGMENT_JOIN.split(excerpt)
        if re.search(r"\w", fragment)
    )


def excerpt_is_verbatim(*, source_text: str, excerpt: str) -> bool:
    """Whether the source prints the excerpt, or each of its joined fragments.

    The test is the proof validator's (``_source_contains_proof_evidence``)
    with its normalisation; a joined excerpt passes only when every fragment
    passes that same test on its own.
    """
    if _source_contains_proof_evidence(source_text=source_text, evidence_text=excerpt):
        return True
    fragments = excerpt_fragments(excerpt)
    return len(fragments) > 1 and all(
        _source_contains_proof_evidence(source_text=source_text, evidence_text=part)
        for part in fragments
    )


# A quote starts a sentence or clause when the source text before it ends at
# sentence or clause punctuation, a closing list label, a dash, a line end or
# a clause conjunction (or the text starts there, or the quote starts with a
# capital letter after a heading); it ends one when it ends with such
# punctuation or the text after it starts with one, a line end or a clause
# conjunction. Positive and closed: these are the only boundaries.
_CLAUSE_CONJUNCTIONS: Final = (
    "and|or|but|that|which|who|whom|whose|where|when|if|unless|except|then|provided"
)
_CLAUSE_START_BEFORE = re.compile(
    r"(?:^|[.;:!?,)\]\u2014\u2013-]|\n)[ \t\"'\u201c\u2018]*$|^\s*$"
    rf"|\b(?:{_CLAUSE_CONJUNCTIONS})\s+$",
    flags=re.IGNORECASE,
)
_CLAUSE_END_AFTER = re.compile(
    r"^[ \t]*(?:$|[.;:!?,)\u2014\u2013]|\n|-{1,2}\s)"
    rf"|^\s+(?:{_CLAUSE_CONJUNCTIONS})\b",
    flags=re.IGNORECASE,
)


def _span_is_clause(source_text: str, start: int, end: int) -> bool:
    before = source_text[max(0, start - 80) : start]
    after = source_text[end : end + 80]
    quote = source_text[start:end].rstrip()
    starts = (
        start == 0
        or _CLAUSE_START_BEFORE.search(before) is not None
        or quote[:1].isupper()
    )
    ends = quote[-1:] in ".;:!?," or _CLAUSE_END_AFTER.search(after) is not None
    return starts and ends


def _fragment_is_clause(source_text: str, fragment: str) -> bool:
    if len(re.findall(r"\w+", fragment)) < MIN_EXCERPT_WORDS:
        return False
    spans = _source_proof_evidence_spans(
        source_text=source_text, evidence_text=fragment
    )
    return any(_span_is_clause(source_text, start, end) for start, end in spans)


def excerpt_is_clause(*, source_text: str, excerpt: str) -> bool:
    """Whether the excerpt (or each of its fragments) is a whole clause."""
    if _fragment_is_clause(source_text, excerpt):
        return True
    fragments = excerpt_fragments(excerpt)
    return len(fragments) > 1 and all(
        _fragment_is_clause(source_text, fragment) for fragment in fragments
    )


def _tokens(text: str) -> frozenset[str]:
    """Content tokens, by the gate-token normalisation of the complete-source
    checks (``source_completeness._source_gate_semantic_tokens``)."""
    return sc._source_gate_semantic_tokens(re.sub(r"[_\W]+", " ", text))


def _formula_identifiers(formula: str) -> str:
    return " ".join(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula))


def excerpt_is_relevant(excerpt: str, *, name: str, formula: str) -> bool:
    """The excerpt shares a content token with the rule name or formula."""
    return bool(
        _tokens(excerpt) & (_tokens(name) | _tokens(_formula_identifiers(formula)))
    )


#: Corpus jurisdiction document kinds, from a RuleSpec import target segment.
_IMPORT_KINDS: Final = {"statutes": "statute", "regulations": "regulation"}


def _import_unit(target: str) -> str | None:
    """``us:statutes/7/2014`` -> ``us/statute/7/2014``;
    ``us:regulations/7-cfr/273/9`` -> ``us/regulation/7/273/9``."""
    match = re.match(r"^([a-z]{2}(?:-[a-z]{2})?):([a-z]+)/(.+?)(?:#.*)?$", target)
    if match is None or match.group(2) not in _IMPORT_KINDS:
        return None
    rest = re.sub(r"^(\d+)-cfr/", r"\1/", match.group(3))
    return f"{match.group(1)}/{_IMPORT_KINDS[match.group(2)]}/{rest}"


def _text_cited_units(unit: str | None, text: str | None) -> set[str]:
    """Units of the same code that the unit's own text cites.

    Closed readers: in a ``<j>/statute/<title>/...`` unit, "section <n>"
    (with "of this title" or no title) and "<title> U.S.C. <n>"; in a
    ``<j>/regulation/<title>/...`` unit, "§ <part>.<section>" and
    "<part>.<section>" of the same title.
    """
    if not unit or not text:
        return set()
    parts = unit.strip("/").split("/")
    if len(parts) < 3:
        return set()
    jurisdiction, kind, title = parts[0], parts[1], parts[2]
    cited: set[str] = set()
    if kind == "statute":
        for match in re.finditer(r"\bsection\s+(\d+[A-Za-z0-9-]*)", text):
            tail = re.sub(
                r"^(?:\s*\([^)]*\))*", "", text[match.end() : match.end() + 120]
            )
            other_law = re.match(r"\s+of\s+(?:the\b|title\s+(?!this\b))", tail)
            if other_law is None or re.match(r"\s+of\s+this\s+title\b", tail):
                cited.add(f"{jurisdiction}/statute/{title}/{match.group(1)}")
        for match in re.finditer(
            rf"\b{re.escape(title)}\s+U\.?\s?S\.?\s?C\.?\s+(\d+[A-Za-z0-9-]*)", text
        ):
            cited.add(f"{jurisdiction}/statute/{title}/{match.group(1)}")
    elif kind == "regulation":
        for match in re.finditer(r"(?:§+\s*)?\b(\d{2,4})\.(\d+[a-z]?)\b", text):
            cited.add(
                f"{jurisdiction}/regulation/{title}/{match.group(1)}/{match.group(2)}"
            )
    return cited


def admissible_units(
    unit: str | None,
    *,
    imports: Iterable[str] = (),
    unit_text: str | None = None,
) -> frozenset[str]:
    """Units whose quotes may support a bound or fallback of this module.

    The module's unit (with its ancestors and descendants), the units of the
    statute and regulation modules it imports, and the units its own text
    cites (:func:`_text_cited_units`); each admits its descendants too.
    """
    units = {unit.strip().strip("/")} if unit else set()
    units.update(mapped for target in imports if (mapped := _import_unit(str(target))))
    units.update(_text_cited_units(unit, unit_text))
    return frozenset(units)


def _admissible(citation_path: str, units: frozenset[str], unit: str | None) -> bool:
    path = citation_path.strip().strip("/")
    if unit and (unit.strip("/") + "/").startswith(path + "/"):
        return True  # an ancestor of the module's unit
    return any(path == other or path.startswith(other + "/") for other in units)


@dataclass(frozen=True)
class _Excerpt:
    citation_path: str
    text: str
    verbatim: bool
    version: int | None  # index of the formula it anchors, else None
    clause: bool


def _rule_excerpts(
    rule: Mapping[str, Any],
    *,
    source_texts: Mapping[str, str | None] | None,
) -> tuple[tuple[_Excerpt, ...], int, int]:
    """The rule's source excerpts, plus counts of path-only and import atoms."""
    excerpts: list[_Excerpt] = []
    path_only = imports = 0
    for atom in rule_proof_atoms(rule):
        path = normalize_proof_location(str(atom.get("path") or ""))
        anchor = _FORMULA_PATH.match(path)
        source = atom.get("source")
        if not isinstance(source, Mapping):
            if atom.get("import") is not None:
                imports += 1
            continue
        citation_path = str(source.get("corpus_citation_path") or "").strip()
        texts = proof_source_evidence_texts(source)
        if not texts:
            path_only += 1
            continue
        resolved = None if source_texts is None else source_texts.get(citation_path)
        for _field, text in texts:
            if source_texts is None:
                verbatim = True
                clause = len(re.findall(r"\w+", text)) >= MIN_EXCERPT_WORDS
            else:
                verbatim = resolved is not None and excerpt_is_verbatim(
                    source_text=resolved, excerpt=text
                )
                clause = verbatim and excerpt_is_clause(
                    source_text=resolved,  # type: ignore[arg-type]
                    excerpt=text,
                )
            excerpts.append(
                _Excerpt(
                    citation_path,
                    text,
                    verbatim,
                    int(anchor.group(1)) if anchor else None,
                    clause,
                )
            )
    return tuple(excerpts), path_only, imports


def _quote(text: str, limit: int = 160) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _examined(excerpts: Iterable[_Excerpt]) -> str:
    quoted = [f'"{_quote(item.text)}"' for item in excerpts]
    return "; ".join(quoted) if quoted else "none"


# --------------------------------------------------------------------------
# Floors an existing validator demands (find_nonnegative_amount_reduction_
# issues in validator_pipeline): taxable income outputs and benefit-style
# reductions. Check 2 reports, never refuses, a zero floor of such a rule.
# --------------------------------------------------------------------------

_DEMANDED_DTYPES: Final = frozenset(
    {"money", "currency", "decimal", "integer", "number"}
)


def floor_is_demanded(rule: Mapping[str, Any]) -> bool:
    """Whether the nonnegative-floor validator demands a floor for this rule."""
    from . import validator_pipeline as vp  # imported late: vp imports this module

    if str(rule.get("kind") or "").strip().lower() != "derived":
        return False
    if str(rule.get("dtype") or "").strip().lower() not in _DEMANDED_DTYPES:
        return False
    name = str(rule.get("name") or "").strip()
    return bool(
        vp._NONNEGATIVE_TAXABLE_INCOME_NAME_PATTERN.fullmatch(name)
        or vp._NONNEGATIVE_REDUCTION_AMOUNT_NAME_PATTERN.search(name)
    )


# --------------------------------------------------------------------------
# The checks
# --------------------------------------------------------------------------


def find_source_statement_issues(
    content: str | Mapping[str, Any],
    *,
    source_texts: Mapping[str, str | None] | None,
    module_citation_path: str | None = None,
) -> list[ValidationIssue]:
    """Findings of the three checks for one module, whatever their modes.

    ``source_texts`` maps a corpus citation path to the proof evidence text
    the proof validator authenticates against; ``None`` means no corpus is
    bound, and then a non-empty excerpt is not tested for being verbatim or a
    whole clause (as ``proof:source-evidence/not-found`` is not run either).
    The module's unit is ``module.source_verification.corpus_citation_path``
    unless ``module_citation_path`` is given.
    """
    if isinstance(content, Mapping):
        payload: Any = content
    else:
        try:
            payload = yaml.safe_load(content)
        except (yaml.YAMLError, ValueError):
            return []
    if not isinstance(payload, Mapping) or payload.get("format") != "rulespec/v1":
        return []
    module = payload.get("module")
    module = module if isinstance(module, Mapping) else {}
    if str(module.get("kind") or "").strip() == "composition":
        return []
    unit = module_citation_path
    if unit is None:
        verification = module.get("source_verification")
        if isinstance(verification, Mapping):
            unit = verification.get("corpus_citation_path")
    unit = str(unit).strip() if isinstance(unit, str) and unit.strip() else None
    rules = payload.get("rules")
    if not isinstance(rules, list):
        return []
    imports = payload.get("imports")
    units = admissible_units(
        unit,
        imports=[str(item) for item in imports] if isinstance(imports, list) else (),
        unit_text=(source_texts or {}).get(unit) if unit else None,
    )
    constants: dict[str, float] = {}
    for rule in rules:
        if (
            isinstance(rule, Mapping)
            and str(rule.get("kind") or "").strip() == "parameter"
            and rule.get("name")
        ):
            formulas = _rule_formulas(rule)
            values = {
                _literal_number(sc._parse_formula_expression(formula))
                for _, formula in formulas
            }
            constants[str(rule["name"])] = (
                values.pop()
                if len(values) == 1 and None not in values
                else float("nan")
            )
    issues: list[ValidationIssue] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, Mapping):
            continue
        issues.extend(
            _rule_issues(
                rule,
                name=str(rule.get("name") or f"rules[{index}]"),
                unit=unit,
                units=units,
                source_texts=source_texts,
                constants=constants,
            )
        )
    return issues


def _rule_issues(
    rule: Mapping[str, Any],
    *,
    name: str,
    unit: str | None,
    units: frozenset[str],
    source_texts: Mapping[str, str | None] | None,
    constants: Mapping[str, float],
) -> Iterator[ValidationIssue]:
    excerpts, path_only, imports = _rule_excerpts(rule, source_texts=source_texts)
    citation = unit or None
    formulas = _rule_formulas(rule)
    if rule_is_derived(rule):
        own = [
            item
            for item in excerpts
            if item.version is not None
            and item.verbatim
            and _citation_in_unit(item.citation_path, unit)
        ]
        shaped = [item for item in own if item.clause]
        # A shared-word test with the rule name or formula was measured and
        # left out: 18 of 20 hand-read rules it would refuse on main quote
        # stating text in other words ("reduced" for `cooperative_reduction`,
        # bracket rows for a bracket selector).
        supporting = shaped
        if not supporting:
            alias = bool(formulas) and all(
                isinstance(sc._parse_formula_expression(formula), ast.Name)
                for _, formula in formulas
            )
            reasons = []
            if not excerpts:
                reasons.append(
                    f"{path_only} source atom(s) with a citation path only"
                    if path_only
                    else "no source atom with an excerpt"
                )
            else:
                outside = [
                    item
                    for item in excerpts
                    if not _citation_in_unit(item.citation_path, unit)
                ]
                not_verbatim = [item for item in excerpts if not item.verbatim]
                unanchored = [item for item in excerpts if item.version is None]
                if outside:
                    reasons.append(f"{len(outside)} excerpt(s) cite another unit")
                if not_verbatim:
                    reasons.append(f"{len(not_verbatim)} excerpt(s) not verbatim")
                if unanchored:
                    reasons.append(
                        f"{len(unanchored)} excerpt(s) not on a versions[i].formula path"
                    )
                if own and not shaped:
                    reasons.append(
                        f"{len(own)} excerpt(s) not a whole sentence or clause "
                        f"of at least {MIN_EXCERPT_WORDS} words"
                    )
            if imports:
                reasons.append(f"{imports} import atom(s), which support only imports")
            shape = "alias of one name" if alias else "derived rule"
            yield ValidationIssue(
                f"[proof:source-evidence/excerpt-required] Rule `{name}` "
                f"({shape}) quotes no whole sentence of `{unit or '<no unit>'}` "
                f"on its formula path: "
                f"{'; '.join(reasons) or 'none qualifies'}. "
                f"Excerpts examined: {_examined(excerpts)}. "
                + (
                    "Quote the sentence that states the equivalence, or remove "
                    "the alias."
                    if alias
                    else "Quote the sentence of the unit that states this rule."
                ),
                check=CHECK_EXCERPT_REQUIRED,
                subject=IssueSubject(citation=citation, rule=name),
                expected=f"whole-clause verbatim excerpt of {unit or 'the module unit'}",
                found="; ".join(reasons) or "none",
                evidence=_examined(excerpts),
            )
    if not formulas:
        return
    demanded = floor_is_demanded(rule)
    seen: set[tuple[str, str]] = set()
    for version, formula in formulas:
        admissible = [
            item
            for item in excerpts
            if item.version == version
            and item.verbatim
            and _admissible(item.citation_path, units, unit)
        ]
        stating = [item.text for item in admissible]
        parts = formula_parts(formula)
        for construct in floor_constructs(parts, constants):
            key = (construct.kind, construct.text)
            if key in seen:
                continue
            seen.add(key)
            if stating_phrase(construct.kind, stating, bound=construct.bound):
                continue
            is_demanded = demanded and construct.kind == CONSTRUCT_ZERO_FLOOR
            yield ValidationIssue(
                f"[proof:operator-support/floor-unstated] Rule `{name}` "
                f"versions[{version}] has a {construct.kind} "
                f"`{_quote(construct.text, 120)}` that no admissible excerpt on "
                f"that formula states. Excerpts examined: {_examined(admissible)}. "
                + (
                    "An existing validator demands this floor; it is reported "
                    "for the owner, not refused."
                    if is_demanded
                    else "Quote the sentence that states the bound, or remove it."
                ),
                check=CHECK_FLOOR_UNSTATED,
                subject=IssueSubject(
                    citation=citation,
                    rule=name,
                    field=DEMANDED_FLOOR_FIELD if is_demanded else None,
                ),
                expected=f"an excerpt stating the {construct.kind}",
                found=construct.text[:400],
                evidence=_examined(admissible),
            )
        for construct in default_constructs(parts, constants):
            key = (construct.kind, construct.text)
            if key in seen:
                continue
            seen.add(key)
            condition_tokens = _tokens(construct.condition_text)
            relevant = [
                text
                for text in stating
                if condition_tokens and (_tokens(text) & condition_tokens)
            ]
            if stating_phrase(construct.kind, relevant):
                continue
            yield ValidationIssue(
                f"[proof:operator-support/default-unstated] Rule `{name}` "
                f"versions[{version}] falls back to `{construct.text}` and no "
                f"admissible excerpt on that formula that shares a word with "
                f"the condition states that outcome. Excerpts examined: "
                f"{_examined(admissible)}. Quote the sentence that states it; "
                "if no sentence does, do not write the conditional (encode the "
                "stated amount and the condition as separate rules).",
                check=CHECK_DEFAULT_UNSTATED,
                subject=IssueSubject(citation=citation, rule=name),
                expected="an excerpt stating the zero or negative outcome",
                found=construct.text[:400],
                evidence=_examined(admissible),
            )


def partition_source_statement_issues(
    issues: Iterable[Any],
) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
    """Split the findings into ``(refused, reported)`` by each check's mode.

    A finding whose check is ``off`` is dropped. A demanded floor
    (:data:`DEMANDED_FLOOR_FIELD`) is reported even in ``refuse``. Read at
    call time.
    """
    refused: list[ValidationIssue] = []
    reported: list[ValidationIssue] = []
    for issue in issues:
        check_id = getattr(issue, "check", None)
        if check_id not in _CHECK_MODE_NAMES:
            continue
        mode = check_mode(check_id)
        demanded = getattr(getattr(issue, "subject", None), "field", None) == (
            DEMANDED_FLOOR_FIELD
        )
        if mode == MODE_REFUSE and not demanded:
            refused.append(issue)
        elif mode in (MODE_REPORT, MODE_REFUSE):
            reported.append(issue)
    return refused, reported


def bounded_report(
    issues: Iterable[ValidationIssue],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """``validation-issue/v2`` records of reported findings, bounded.

    At most :data:`MAX_REPORT_RECORDS` records and
    :data:`MAX_REPORT_BYTES` of serialized JSON are kept, each message cut at
    :data:`MAX_REPORT_MESSAGE_CHARS`; the second value counts, per check, the
    findings left out.
    """
    records: list[dict[str, Any]] = []
    truncated: dict[str, int] = {}
    size = 2
    for issue in issues:
        record = issue_record(issue, gate="ci", message_limit=MAX_REPORT_MESSAGE_CHARS)
        record_size = len(json.dumps(record, sort_keys=True).encode("utf-8")) + 1
        if len(records) >= MAX_REPORT_RECORDS or size + record_size > MAX_REPORT_BYTES:
            check_id = str(getattr(issue, "check", "") or "")
            truncated[check_id] = truncated.get(check_id, 0) + 1
            continue
        records.append(record)
        size += record_size
    return records, truncated
