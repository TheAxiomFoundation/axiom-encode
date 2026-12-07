"""Derived rules, bounds and fallbacks must quote source text that states them.

The owner's principle: no hand-written rules; the definition has to come from
somewhere. Three checks read a RuleSpec module and its proof atoms. They are
structural and lexical: they authenticate that a rule quotes real text of the
right unit (at least four words, or a number with its label), and that a bound or fallback is
accompanied by wording of the right class and direction (a fallback's wording
must also share a word with its condition).
They do not prove that a quote means what the formula does; a reviewer still
judges that.

``proof:source-evidence/excerpt-required``
    A derived rule (``derived``, ``derived_relation``, or a ``parameter`` whose
    formula computes) needs a ``source`` proof atom on a ``versions[i].formula``
    path that cites the module's own unit (or a descendant path of it) and
    quotes it verbatim, in at least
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
(they change no verdict), and ``"refuse"`` makes them blocking CI issues.
``FLOOR_UNSTATED_MODE`` must not move to ``"refuse"`` while a name-scoped
nonnegative-floor check of the validator pipeline
(``convention:nonnegative-floor/*``) is in ``"refuse"``: one check would
refuse the floor and the other its absence. Those checks ship in
``"report"`` (owner decision of 2026-12-01).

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
import bisect
import contextvars
import dataclasses
import functools
import json
import re
import time
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Final, Iterable, Iterator, Mapping

import yaml

from ..checks import IssueSubject, ValidationIssue, declare_check, issue_record
from . import formula_nodes as fn
from . import source_completeness as sc
from .amendment_timing import normalize_proof_location
from .proof_validator import (
    _source_evidence_span_is_bounded,
    bind_maqaf_space,
    collapse_evidence_whitespace,
    proof_source_evidence_texts,
    rule_proof_atoms,
    split_proof_evidence_text,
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

#: Shortest quote that counts (check 1), unless it prints a number. On
#: main 95.8% of verbatim own-unit formula excerpts have at least 4 words;
#: most shorter ones are amounts or table cells, which the number exemption
#: keeps.
MIN_EXCERPT_WORDS: Final = 4

_SITE = "axiom_encode/harness/source_statement_checks.py:find_source_statement_issues"

CHECK_EXCERPT_REQUIRED = declare_check(
    "proof:source-evidence/excerpt-required",
    title="Derived rule quotes no text of its own unit on its formula",
    requires=(
        "Each `derived` / `derived_relation` rule, and each `parameter` whose "
        "formula computes, has a proof atom on a `versions[i].formula` path "
        "with `source.corpus_citation_path` equal to the module's unit (or a "
        "descendant path of it) and a `source.excerpt` that is verbatim in "
        "that text and has at least 4 words (or prints a number with its unit "
        "or label). An `import` atom "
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
        "copies, verbatim and contiguous, the sentence that "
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
        "bound: write the computation the text states and nothing more."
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


#: Wall-time budget for the three checks on one module.
MAX_CHECK_SECONDS: Final = 10.0


class _OverBudget(Exception):
    """The module's deadline has passed or its work budget is spent."""


#: The category of a check-timeout report entry (a plain message, no check).
CHECK_TIMEOUT_CATEGORY: Final = "source-statement:check-timeout"


class _RuleOverBudget(Exception):
    """One rule's work budget or input cap is spent; the next rule goes on."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


#: Work budget, in work units, kept in two per-rule counters. Formula work:
#: one unit per formula character and per tree node visited. Evidence work:
#: one unit per proof atom, per excerpt character, per source character an
#: evidence test may scan and per excerpt character matched against a
#: construct. Every loop of the checks spends units before its work. Per rule,
#: a spent counter or more than :data:`MAX_PROOF_ATOMS_PER_RULE` atoms ends
#: that rule with one check-timeout report entry; per module, the sum of all
#: work or the wall-clock deadline ends the module (check-timeout for the
#: rest). The limits are set well above the largest values among the
#: provision modules on rulespec-us main 1aaae575: 78,373 formula units and
#: 10,552,313 evidence units for one rule, 21 proof atoms on one rule and
#: 33,422,135 units for one module.
MAX_RULE_FORMULA_WORK: Final = 500_000
MAX_RULE_EVIDENCE_WORK: Final = 50_000_000
MAX_MODULE_WORK: Final = 200_000_000
MAX_PROOF_ATOMS_PER_RULE: Final = 100
#: Per proof atom, for the evidence tests and the wording analysis: an
#: excerpt or a cited source longer than this ends the rule with one
#: check-timeout entry.
MAX_EXCERPT_CHARS: Final = 5_000
MAX_ATOM_SOURCE_CHARS: Final = 4_000_000


class WorkBudget:
    """Counts work units against the per-rule and per-module budgets and
    the module's wall-clock deadline."""

    def __init__(
        self,
        deadline: float | None = None,
        *,
        module_units: int = -1,
    ) -> None:
        self.deadline = deadline
        self.module_left = MAX_MODULE_WORK if module_units < 0 else module_units
        self.formula_left: int | None = None
        self.evidence_left: int | None = None
        #: Parser results of this module, by (kind, text).
        self.parsed: dict[tuple[str, str], Any] = {}

    def start_rule(self) -> None:
        self.formula_left = MAX_RULE_FORMULA_WORK
        self.evidence_left = MAX_RULE_EVIDENCE_WORK

    def end_rule(self) -> None:
        self.formula_left = self.evidence_left = None

    def check(self) -> None:
        """The module's deadline (no units spent)."""
        self._module(0)

    def _module(self, units: int) -> None:
        self.module_left -= units
        if self.module_left < 0 or (
            self.deadline is not None and time.monotonic() > self.deadline
        ):
            raise _OverBudget

    def spend(self, units: int = 1) -> None:
        """Formula work."""
        self._module(units)
        if self.formula_left is not None:
            self.formula_left -= units
            if self.formula_left < 0:
                raise _RuleOverBudget(
                    f"formula work budget of {MAX_RULE_FORMULA_WORK:,} units spent"
                )

    def examine(self, units: int) -> None:
        """Evidence work."""
        self._module(units)
        if self.evidence_left is not None:
            self.evidence_left -= units
            if self.evidence_left < 0:
                raise _RuleOverBudget(
                    f"evidence work budget of {MAX_RULE_EVIDENCE_WORK:,} units spent"
                )


#: The budget of the module being checked. The formula parser and the
#: tokenizer of ``source_completeness`` are reached only through the four
#: wrappers below, and each spends its input length from this budget before
#: it runs, so every parse anywhere in the checks is counted.
_ACTIVE_BUDGET: contextvars.ContextVar[WorkBudget | None] = contextvars.ContextVar(
    "source_statement_budget", default=None
)


class _ParseExhausted(Exception):
    """The parser could not read a text within its resources (too deep a
    nesting, stack overflow, memory, or any other parser failure): the
    formula is reported as "formula too large"."""


#: Nesting limits checked on the characters of a text before it is parsed:
#: the depth of brackets, and the longest run of prefix operators (``+``,
#: ``-``, ``~``, ``not``). On rulespec-us main 1aaae575 the deepest formula
#: has a bracket depth of 52 and an operator run of
#: 1 (Python's own parser refuses a bracket depth of 200).
MAX_BRACKET_DEPTH: Final = 150
MAX_OPERATOR_RUN: Final = 20
_PREFIX_OPERATORS = re.compile(
    r"(?:(?:\bnot\b|[-+~])\s*){%d,}" % (MAX_OPERATOR_RUN + 1)
)


def _too_deep(text: str) -> bool:
    """One pass over the text: a bracket depth over
    :data:`MAX_BRACKET_DEPTH`, or a run of more than :data:`MAX_OPERATOR_RUN`
    prefix operators."""
    depth = 0
    for character in text:
        if character in "([{":
            depth += 1
            if depth > MAX_BRACKET_DEPTH:
                return True
        elif character in ")]}":
            depth -= 1
    return _PREFIX_OPERATORS.search(text) is not None


def _guarded_parse(text: str, parse: Callable[[], Any]) -> Any:
    if _too_deep(text):
        raise _ParseExhausted
    try:
        return parse()
    except (_OverBudget, _RuleOverBudget):
        raise
    except Exception:  # MemoryError, RecursionError, SyntaxError, any other
        raise _ParseExhausted from None


def _parsed(kind: str, text: str, parse: Callable[[], Any]) -> Any:
    """One parse per (kind, text) and module: a repeated parse of the same
    text is served from the active budget's memo and spends nothing; a new
    one spends its input length first. A parse the parser cannot complete
    raises :class:`_ParseExhausted`, also when repeated."""
    budget = _ACTIVE_BUDGET.get()
    if budget is None:
        return _guarded_parse(text, parse)
    key = (kind, text)
    if key in budget.parsed:
        result = budget.parsed[key]
        if result is _PARSE_FAILED:
            raise _ParseExhausted
        return result
    budget.spend(1 + len(text))
    try:
        result = _guarded_parse(text, parse)
    except _ParseExhausted:
        budget.parsed[key] = _PARSE_FAILED
        raise
    budget.parsed[key] = result
    return result


_PARSE_FAILED: Final = object()


def _parse_expression(text: str) -> Any:
    return _parsed("expression", text, lambda: sc._parse_formula_expression(text))


def _first_branch_node(text: str) -> Any:
    return _parsed("branch", text, lambda: sc._first_formula_branch_node(text))


def _branch_spans_expression(text: str, node: Any) -> bool:
    return _parsed(
        f"spans:{node.start}:{node.end}",
        text,
        lambda: sc._formula_branch_spans_expression(text, node),
    )


def _semantic_tokens(text: str) -> frozenset[str]:
    return _parsed("tokens", text, lambda: sc._source_gate_semantic_tokens(text))


def _spend(budget: WorkBudget | None, units: int = 1) -> None:
    if budget is not None:
        budget.spend(units)


def _examine(budget: WorkBudget | None, units: int) -> None:
    if budget is not None:
        budget.examine(units)


#: Input limits: a formula beyond any of them is not analysed (one FORM NOT
#: RECOGNIZED finding, "formula too large"). On rulespec-us main 1aaae575 the
#: largest formula has 6,788 characters and 364 tree nodes, and no
#: ``min``/``max`` call has more than 5 arguments.
MAX_FORMULA_CHARS: Final = 20_000
MAX_FORMULA_NODES: Final = 2_000
MAX_BOUND_ARGUMENTS: Final = 32


class SourceStatementTimeout(Exception):
    """The checks exceeded :data:`MAX_CHECK_SECONDS` on a module; carries the
    findings of the rules checked so far (report only, never a hang)."""

    def __init__(self, issues: list[Any], checked: int, total: int) -> None:
        super().__init__(f"check-timeout after {checked} of {total} rules")
        self.issues = issues
        self.checked = checked
        self.total = total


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


def _is_name_formula(formula: str) -> bool:
    try:
        return isinstance(_parse_expression(formula), ast.Name)
    except _ParseExhausted:
        return False


def _parameter_value(formula: str) -> Fraction | None:
    if len(formula) > MAX_FORMULA_CHARS:
        return None
    try:
        return _literal_number(formula_tree(formula))
    except (_ParseExhausted, RecursionError):
        return None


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
    """A formula that is more than one literal value (a formula the parser
    cannot read counts as one that computes)."""
    try:
        expression = _parse_expression(formula)
    except _ParseExhausted:
        return True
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
#: Placeholders stand for an embedded conditional while the text around it
#: is parsed. Each formula gets a prefix proven absent from its own text,
#: so a formula that itself uses such a name cannot collide with one.
INTERNAL_PREFIX: Final = "__axiom_"


def placeholder_prefix(formula: str, stem: str) -> str:
    """``__axiom_<stem>_`` extended until it does not occur in ``formula``."""
    prefix = f"{INTERNAL_PREFIX}{stem}_"
    # One pass: the longest run of "x_" after any occurrence of the prefix.
    longest = -1
    for match in re.finditer(re.escape(prefix) + r"((?:x_)*)", formula):
        longest = max(longest, len(match.group(1)) // 2)
    return prefix + "x_" * (longest + 1)


@dataclass(frozen=True)
class FormulaParts:
    """The leaf expressions and the conditionals of one formula (used by the
    default check; the bound check reads :func:`formula_tree`)."""

    expressions: tuple[ast.expr, ...]
    branches: tuple[Any, ...]  # source_completeness._FormulaBranchNode
    parsed: bool
    #: Each placeholder that stands for an embedded conditional, with that
    #: conditional's original text.
    placeholders: Mapping[str, str] = dataclasses.field(default_factory=dict)
    #: The formula text these parts were read from.
    source: str = ""

    def original(self, text: str) -> str:
        """``text`` with each placeholder replaced by its conditional."""
        for _ in range(_MAX_FORMULA_DEPTH):
            if not any(placeholder in text for placeholder in self.placeholders):
                break
            for placeholder, branch in self.placeholders.items():
                text = text.replace(placeholder, f"({branch})")
        return text


def formula_parts(formula: str) -> FormulaParts:
    expressions: list[ast.expr] = []
    branches: list[Any] = []
    placeholders: dict[str, str] = {}
    prefix = placeholder_prefix(formula, "branch")
    parsed = _collect_formula_parts(
        formula, expressions, branches, placeholders, prefix, depth=0
    )
    return FormulaParts(
        tuple(expressions), tuple(branches), parsed, placeholders, formula
    )


def _collect_formula_parts(
    text: str,
    expressions: list[ast.expr],
    branches: list[Any],
    placeholders: dict[str, str],
    prefix: str,
    *,
    depth: int,
) -> bool:
    if depth > _MAX_FORMULA_DEPTH:
        return False
    stripped = text.strip()
    if not stripped:
        return True
    node = _first_branch_node(stripped)
    if node is None:
        expression = _parse_expression(stripped)
        if expression is None:
            return False
        expressions.append(expression)
        return True
    branches.append(node)
    ok = True
    if not _branch_spans_expression(stripped, node):
        placeholder = f"{prefix}{len(placeholders)}__"
        placeholders[placeholder] = stripped[node.start : node.end].strip()
        outer = stripped[: node.start] + placeholder + stripped[node.end :]
        ok = _collect_formula_parts(
            outer, expressions, branches, placeholders, prefix, depth=depth + 1
        )
    for part in (*node.selectors, *node.choices):
        ok = (
            _collect_formula_parts(
                part, expressions, branches, placeholders, prefix, depth=depth + 1
            )
            and ok
        )
    return ok


#: The value of a same-module parameter whose value is not one literal.
UNKNOWN_VALUE: Final = object()


def _node(item: Any) -> fn.Node | None:
    """A formula node from a node, a Python ``ast`` or ``None``."""
    if item is None or isinstance(item, fn.NODE_TYPES):
        return item
    if isinstance(item, ast.AST):
        return fn.from_ast(item)
    return None


def _leaf(text: str) -> fn.Node | None:
    """A branch-free part of a formula as a node, or ``None``."""
    return _node(_parse_expression(text))


def _number(
    node: Any, constants: Mapping[str, Any], folder: fn.Folder | None = None
) -> Any:
    """The exact value (a ``Fraction``) of a number or of an expression of
    same-module parameters that folds to one (``-z``, ``0 - cap``),
    :data:`UNKNOWN_VALUE` for such a parameter whose value is not one
    literal (also under a sign), or ``None``. ``folder`` (built on the same
    constants) memoises the fold across calls."""
    node = _node(node)
    if node is None:
        return None
    folder = folder or fn.Folder(_fractions(constants))
    node = folder.fold(node)
    # The tree is folded bottom-up, so the signs above a value are read
    # without folding again (one pass over the chain of signs).
    negative = False
    while isinstance(node, fn.Unary) and node.op in ("-", "+"):
        negative ^= node.op == "-"
        node = node.operand
    if isinstance(node, fn.Num):
        value: Any = node.value
    elif isinstance(node, fn.Name) and node.id in constants:
        value = constants[node.id]
    else:
        return None
    if isinstance(value, Fraction) and negative:
        return -value
    return value


def _fractions(constants: Mapping[str, Any]) -> dict[str, Fraction]:
    return {
        name: value for name, value in constants.items() if isinstance(value, Fraction)
    }


def _literal_number(node: Any) -> Fraction | None:
    value = _number(node, {})
    return value if isinstance(value, Fraction) else None


def _folds_to_empty_or_false(
    item: Any, constants: Mapping[str, Any], folder: fn.Folder | None = None
) -> bool:
    """``0``, ``false``, ``""``, an empty literal, or a trivial fold to one:
    a product with a zero factor, a quotient with a zero numerator, a sign on
    a zero, a conjunction with a ``false``."""
    node = _node(item)
    if node is None:
        return False
    # Same-module parameters fold as their values: with `z = 0`, `z * x`
    # and `z / x` are zero.
    folder = folder or fn.Folder(_fractions(constants))
    node = folder.fold(node)
    if _number(node, constants, folder) == 0:
        return True
    if isinstance(node, fn.Lit):
        return node.value in (False, "", None) and node.value is not True
    if isinstance(node, fn.Other):
        return re.sub(r"\s+", "", node.text) in {"[]", "()", "{}", "set()"}
    if isinstance(node, fn.BoolOp) and node.op == "and":
        return any(isinstance(v, fn.Lit) and v.value is False for v in node.values)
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
    "bound-form-not-recognized",
)


@dataclass(frozen=True)
class Construct:
    kind: str
    text: str
    #: The literal bound (for constant and index constructs), else ``None``.
    bound: float | None = None
    #: Words of the operands (for the relevance of a default's condition).
    condition_text: str = ""
    #: The node it comes from: ``e<expression>:<ast.walk position>`` or
    #: ``b<branch>``. One node yields at most one construct.
    origin: str = dataclasses.field(default="", compare=False)


@dataclass(frozen=True)
class _Bound:
    function: str  # "min" or "max"
    operands: tuple[fn.Node, ...]
    text: str


def _same(first: Any, second: Any) -> bool:
    """Structural equality of two whole subtrees after elementary folds."""
    return fn.same(_node(first), _node(second))


def _negated(value: fn.Node, folder: fn.Folder | None = None) -> fn.Node | None:
    folded = (folder or fn.Folder()).fold(value)
    if isinstance(folded, fn.Unary) and folded.op == "-":
        return folded.operand
    if isinstance(folded, fn.Num) and folded.value < 0:
        return fn.Num(-folded.value)
    return None


def _numeric_operands(
    bound: _Bound, constants: Mapping[str, Any], folder: fn.Folder | None = None
) -> tuple[list[Fraction], bool]:
    """Known exact operand values, and whether any operand is a constant."""
    values: list[Fraction] = []
    has_constant = False
    for operand in bound.operands:
        value = _number(operand, constants, folder)
        if value is None:
            continue
        has_constant = True
        if isinstance(value, Fraction):
            values.append(value)
    return values, has_constant


def _effective(bound: _Bound, values: list[Fraction]) -> Fraction | None:
    if not values:
        return None
    return min(values) if bound.function == "min" else max(values)


def _classify(
    bound: _Bound, constants: Mapping[str, Any], folder: fn.Folder | None = None
) -> Construct:
    """Classify by the effective bound: the least numeric operand of a
    ``min`` and the greatest of a ``max`` (parameters at their values)."""
    values, has_constant = _numeric_operands(bound, constants, folder)
    effective = _effective(bound, values)
    if bound.function == "max" and effective == 0:
        return Construct(CONSTRUCT_ZERO_FLOOR, bound.text)
    if bound.function == "min":
        kind = CONSTRUCT_CONSTANT_CAP if has_constant else CONSTRUCT_LESSER_OF
    else:
        kind = CONSTRUCT_CONSTANT_FLOOR if has_constant else CONSTRUCT_GREATER_OF
    return Construct(kind, bound.text, effective)


#: Kind of a bound-like expression this check does not classify: reported
#: once with the marker FORM NOT RECOGNIZED, never with a class and never
#: passed silently.
CONSTRUCT_FORM_NOT_RECOGNIZED: Final = "bound-form-not-recognized"
_ORDER_OPS: Final = {"<": "lt", "<=": "lt", ">": "gt", ">=": "gt"}


# --------------------------------------------------------------------------
# The formula tree (``formula_nodes``): the whole DSL formula as one tree of
# frozen dataclasses, read from the original text. Conditionals are ``If``
# (an ``elif`` chain nests in ``orelse``), a ``match`` is ``Match`` with its
# patterns, and every number is an exact ``Fraction`` from its own lexeme.
# Bound discovery (check 2) runs on this tree only.
# --------------------------------------------------------------------------


def formula_tree(formula: str) -> fn.Node | None:
    """The whole formula as one tree, or ``None`` when a part does not parse.

    An embedded conditional is parsed on its own; while the text around it
    is parsed, a placeholder whose prefix is proven absent from the formula
    stands for it, and the exact placeholder node is then replaced by the
    conditional's tree. An opaque part (``Other``) that holds a placeholder
    gets the conditional's original text back.
    """
    budget = _ACTIVE_BUDGET.get()
    if budget is None:
        return _unbudgeted_tree(formula)
    # Check 2 and check 3 read the same tree: built once per module and text.
    key = ("tree", formula)
    if key in budget.parsed:
        tree = budget.parsed[key]
        if tree is _PARSE_FAILED:
            raise _ParseExhausted
        return tree
    try:
        tree = _tree(formula, placeholder_prefix(formula, "tree"), [0], 0)
    except _ParseExhausted:
        budget.parsed[key] = _PARSE_FAILED
        raise
    budget.parsed[key] = tree
    return tree


@functools.lru_cache(maxsize=512)
def _unbudgeted_tree(formula: str) -> fn.Node | None:
    """A tree outside a module check (no budget): trees are immutable, so
    the two checks of one formula share it."""
    return _tree(formula, placeholder_prefix(formula, "tree"), [0], 0)


def _tree(formula: str, prefix: str, counter: list[int], depth: int) -> fn.Node | None:
    if depth > _MAX_FORMULA_DEPTH:
        return None
    text = formula.strip()
    if not text:
        return None
    node = _first_branch_node(text)
    if node is None:
        return _leaf(text)
    branch = _branch_tree(node, prefix, counter, depth)
    if branch is None or _branch_spans_expression(text, node):
        return branch
    placeholder = f"{prefix}{counter[0]}__"
    counter[0] += 1
    original = text[node.start : node.end].strip()
    outer = _tree(
        text[: node.start] + placeholder + text[node.end :], prefix, counter, depth + 1
    )
    if outer is None:
        return None
    outer = fn.substitute(outer, placeholder, branch)

    def restore(node: fn.Node) -> fn.Node:
        if isinstance(node, fn.Other) and placeholder in node.text:
            return dataclasses.replace(
                node, text=node.text.replace(placeholder, f"({original})")
            )
        if isinstance(node, fn.Call) and node.func == placeholder:
            # A conditional used as the callee: an opaque part, original text,
            # with the conditional, the arguments and the keyword values kept
            # discoverable.
            arguments = ", ".join(
                [fn.render(arg) for arg in node.args]
                + [
                    f"**{fn.render(value)}"
                    if key == "**"
                    else f"{key}={fn.render(value)}"
                    for key, value in node.keywords
                ]
            )
            return fn.Other(
                f"({original})({arguments})",
                "unsupported",
                (branch, *node.args, *(value for _, value in node.keywords)),
            )
        return node

    return fn.transform(outer, restore)


def _branch_tree(
    node: Any, prefix: str, counter: list[int], depth: int
) -> fn.Node | None:
    parts = [
        _tree(part, prefix, counter, depth + 1)
        for part in (*node.selectors, *node.choices)
    ]
    if any(part is None for part in parts):
        return None
    selectors = parts[: len(node.selectors)]
    choices = parts[len(node.selectors) :]
    if node.kind == "match":
        return fn.Match(
            selectors[0],  # type: ignore[arg-type]
            tuple(p.strip() for p in node.patterns),
            tuple(choices),  # type: ignore[arg-type]
        )
    if len(choices) == len(selectors) + 1:
        tree = choices[-1]
    elif len(choices) == len(selectors):
        tree = _NO_ELSE
    else:
        return None
    for selector, choice in reversed(list(zip(selectors, choices))):
        tree = fn.If(selector, choice, tree)  # type: ignore[arg-type]
    return tree


#: The fallback of a conditional written without ``else`` (the engine
#: requires one; this tree keeps the shape). Known by identity.
_NO_ELSE: Final = fn.Lit(None)


def tree_text(node: fn.Node) -> str:
    """The node in formula syntax, with each number as written."""
    return fn.render(node)


def _is_conditional(node: Any) -> bool:
    return isinstance(node, (fn.If, fn.Match))


def _tree_bound_like(
    node: fn.Node,
    budget: WorkBudget | None = None,
    folder: fn.Folder | None = None,
) -> bool:
    """A conditional one of whose arms (any expression, a conditional
    included) equals, as a whole subtree, a side of a comparison anywhere in
    its selector subtree (also under ``not``, ``and``, ``or`` and nested
    conditionals)."""
    if isinstance(node, fn.If):
        selector, arms = node.test, [node.body, node.orelse]
    elif isinstance(node, fn.Match):
        selector, arms = node.subject, list(node.arms)
    else:
        return False
    # Each arm and each side is folded once and compared by hash (linear).
    folder = folder or fn.Folder()
    arm_keys = {folder.key(arm) for arm in arms}
    for inner in fn.walk(selector):
        _spend(budget)
        if isinstance(inner, fn.Compare):
            for side in (inner.left, *inner.comparators):
                if folder.key(side) in arm_keys:
                    return True
    return False


def _tree_elementary_bound(
    node: fn.Node, folder: fn.Folder | None = None, *, render: bool = True
) -> _Bound | None:
    """``if a OP b: x else: y`` with one ordering comparison and arms that
    are exactly its two operands (whole subtrees, after elementary folds)."""
    if not isinstance(node, fn.If):
        return None
    test = node.test
    if (
        not isinstance(test, fn.Compare)
        or len(test.ops) != 1
        or test.ops[0] not in _ORDER_OPS
    ):
        return None
    left, right = test.left, test.comparators[0]
    same = (folder or fn.Folder()).same
    if same(left, right):
        return None
    if same(node.body, left) and same(node.orelse, right):
        takes_left = True
    elif same(node.body, right) and same(node.orelse, left):
        takes_left = False
    else:
        return None
    smaller = (_ORDER_OPS[test.ops[0]] == "lt") == takes_left
    return _Bound(
        "min" if smaller else "max",
        (left, right),
        tree_text(node) if render else "",
    )


def _elementary_bound(branch: Any) -> _Bound | None:
    """The same test for a parsed branch of ``formula_parts``."""
    if branch.kind != "if" or len(branch.selectors) != 1 or len(branch.choices) != 2:
        return None
    parts = [formula_tree(text) for text in (branch.selectors[0], *branch.choices)]
    if any(part is None for part in parts):
        return None
    return _tree_elementary_bound(fn.If(*parts))  # type: ignore[arg-type]


def _tree_call(node: Any) -> bool:
    """Every ``min``/``max`` call, of any arity."""
    return isinstance(node, fn.Call) and node.func in {"min", "max"}


def bound_like_nodes(
    tree: fn.Node,
    budget: WorkBudget | None = None,
    folder: fn.Folder | None = None,
) -> list[fn.Node]:
    """Discovery: every ``min``/``max`` call and every bound-like or
    elementary conditional of the formula tree, breadth first."""
    folder = folder or fn.Folder()
    found: list[fn.Node] = []
    for node in fn.walk(tree):
        _spend(budget)
        if _tree_call(node) or (
            _is_conditional(node)
            and (
                _tree_bound_like(node, budget, folder)
                or _tree_elementary_bound(node, folder, render=False)
            )
        ):
            found.append(node)
    return found


def _is_abs_form(bound: _Bound, folder: fn.Folder | None = None) -> bool:
    """``max``/``min`` of an operand and its negation (an absolute value).

    Linear: each operand gets one structural key, and its negation's key is
    looked up.
    """
    folder = folder or fn.Folder()
    seen = {folder.key(operand) for operand in bound.operands}
    for operand in bound.operands:
        negation = _negated(operand, folder)
        if negation is not None and folder.key(negation) in seen:
            return True
    return False


def _index_construct(
    bound: _Bound, values: Mapping[str, Any], folder: fn.Folder | None = None
) -> Construct:
    numbers, _ = _numeric_operands(bound, values, folder)
    kind = CONSTRUCT_INDEX_UPPER if bound.function == "min" else CONSTRUCT_INDEX_LOWER
    return Construct(kind, bound.text, _effective(bound, numbers))


_BOUND_WORDS = re.compile(r"\b(?:min|max)\s*\(|\bif\b|\bmatch\b")


def floor_constructs(
    parts: Any,
    constants: Mapping[str, Any] | Iterable[str],
    *,
    budget: WorkBudget | None = None,
) -> tuple[Construct, ...]:
    """Exactly one construct for each bound-like node of the formula tree.

    Discovery (:func:`bound_like_nodes`) runs on the original formula tree;
    each discovered node is then mapped to one of a recognized class or
    FORM NOT RECOGNIZED:

    - a ``min``/``max`` call with fewer than two arguments or with keyword
      arguments, or of an operand and its negation: FORM NOT RECOGNIZED;
    - a call or an elementary conditional inside a table index: an index
      clamp only when it is the whole index of a lookup that is not itself
      inside another index, else FORM NOT RECOGNIZED;
    - outside an index, a call is classified by its operands and an
      elementary conditional as its ``min``/``max``;
    - any other bound-like conditional (and every ``match``): FORM NOT
      RECOGNIZED.

    A formula whose text does not parse and holds ``min(``, ``max(``, ``if``
    or ``match`` gets one FORM NOT RECOGNIZED finding.
    """
    values = _constant_values(constants)
    source = parts.source if isinstance(parts, FormulaParts) else str(parts)
    if len(source) > MAX_FORMULA_CHARS:
        return (_too_large(source),)
    active = _ACTIVE_BUDGET.set(budget) if budget is not None else None
    try:
        tree = formula_tree(source)
    except (_ParseExhausted, RecursionError):
        return (_too_large(source),)
    finally:
        if active is not None:
            _ACTIVE_BUDGET.reset(active)
    if tree is None:
        if _BOUND_WORDS.search(source):
            return (
                Construct(
                    CONSTRUCT_FORM_NOT_RECOGNIZED,
                    _quote(source, 200),
                    origin="unparsed",
                ),
            )
        return ()
    nodes = list(fn.walk(tree))
    _spend(budget, len(nodes))
    if (
        len(nodes) > MAX_FORMULA_NODES
        or any(
            isinstance(node, fn.Other) and node.reason == fn.TOO_DEEP for node in nodes
        )
        or any(
            _tree_call(node) and len(node.args) > MAX_BOUND_ARGUMENTS  # type: ignore[union-attr]
            for node in nodes
        )
    ):
        return (_too_large(source),)
    if any(
        isinstance(node, fn.Other) and node.reason == fn.BOUND_HIDDEN for node in nodes
    ):
        # The generic ast walk found a min/max call or conditional that the
        # conversion did not keep: the formula is read by hand.
        return (
            Construct(
                CONSTRUCT_FORM_NOT_RECOGNIZED,
                f"bound in syntax this check does not model: {_quote(source, 160)}",
                origin="hidden",
            ),
        )
    try:
        return _classified(tree, nodes, values, budget)
    except RecursionError:
        # Nesting too deep to fold within the interpreter's recursion limit.
        return (_too_large(source),)


def _classified(
    tree: fn.Node,
    nodes: list[fn.Node],
    values: Mapping[str, Any],
    budget: WorkBudget | None,
) -> tuple[Construct, ...]:
    """One construct per discovered node. Linear in the node count: the
    index depth, the opaque-part flag and the structural keys of every node
    are computed once (top-down, bottom-up and memoised)."""
    plain = fn.Folder()
    valued = fn.Folder(_fractions(values))
    position = {id(node): index for index, node in enumerate(nodes)}
    # Top-down (breadth-first order): how many table indexes are above each
    # node, and whether the node is itself the whole index of a lookup.
    index_depth: dict[int, int] = {id(tree): 0}
    direct_index: dict[int, bool] = {id(tree): False}
    for node in nodes:
        _spend(budget)
        for child in fn.children(node):
            is_index = isinstance(node, fn.Subscript) and child is node.index
            index_depth[id(child)] = index_depth[id(node)] + is_index
            direct_index[id(child)] = is_index
    # Bottom-up (reverse breadth-first order): whether a subtree holds an
    # opaque part.
    has_opaque: dict[int, bool] = {}
    for node in reversed(nodes):
        _spend(budget)
        has_opaque[id(node)] = isinstance(node, fn.Other) or any(
            has_opaque[id(child)] for child in fn.children(node)
        )
    found: list[Construct] = []
    for node in bound_like_nodes(tree, budget, plain):
        _spend(budget)
        depth = index_depth[id(node)]
        direct = direct_index[id(node)]
        if _tree_call(node):
            bound = (
                None
                if len(node.args) < 2 or node.keywords  # type: ignore[union-attr]
                else _Bound(node.func, node.args, "")  # type: ignore[union-attr]
            )
            if bound is not None and _is_abs_form(bound, plain):
                bound = None
        else:
            bound = _tree_elementary_bound(node, plain, render=False)
        if bound is not None and has_opaque[id(node)]:
            bound = None  # an opaque part (unsupported syntax, huge literal)
        text = tree_text(node)
        _spend(budget, len(text))
        if bound is not None:
            bound = dataclasses.replace(bound, text=text)
        if bound is None:
            construct = Construct(CONSTRUCT_FORM_NOT_RECOGNIZED, text)
        elif depth:
            construct = (
                _index_construct(bound, values, valued)
                if direct and depth == 1
                else Construct(CONSTRUCT_FORM_NOT_RECOGNIZED, text)
            )
        else:
            construct = _classify(bound, values, valued)
        found.append(dataclasses.replace(construct, origin=f"t{position[id(node)]}"))
    return tuple(found)


def _too_large(source: str) -> Construct:
    return Construct(
        CONSTRUCT_FORM_NOT_RECOGNIZED,
        f"formula too large: {_quote(source, 160)}",
        origin="too-large",
    )


def _constant_values(constants: Mapping[str, Any] | Iterable[str]) -> Mapping[str, Any]:
    if isinstance(constants, Mapping):
        return constants
    return {name: UNKNOWN_VALUE for name in constants}


CONSTRUCT_ELSE_DEFAULT: Final = "else-default"
CONSTRUCT_MATCH_DEFAULT: Final = "match-default"


def default_constructs(
    parts: Any,
    constants: Mapping[str, float] | None = None,
    *,
    budget: WorkBudget | None = None,
) -> tuple[Construct, ...]:
    """Each conditional whose fallback folds to zero/false/empty.

    Read from the same original formula tree as check 2 (no placeholders):
    an ``if``/``elif`` chain (an ``If`` whose ``orelse`` is an ``If``) is one
    conditional with the chain's tests as its condition; a whole elementary
    bound is check 2's, not a default; ``if not C: 0 else: A`` is
    ``if C: A else: 0``; a ``match`` defaults on its ``_`` arm. A formula
    that is too large or not readable has no default construct (check 2
    reports it).
    """
    values = constants or {}
    source = parts.source if isinstance(parts, FormulaParts) else str(parts)
    if len(source) > MAX_FORMULA_CHARS:
        return ()
    active = _ACTIVE_BUDGET.set(budget) if budget is not None else None
    try:
        tree = formula_tree(source)
    except (_ParseExhausted, RecursionError):
        return ()
    finally:
        if active is not None:
            _ACTIVE_BUDGET.reset(active)
    if tree is None:
        return ()
    nodes = list(fn.walk(tree))
    _spend(budget, len(nodes))
    if len(nodes) > MAX_FORMULA_NODES or any(
        isinstance(node, fn.Other) and node.reason in (fn.TOO_DEEP, fn.BOUND_HIDDEN)
        for node in nodes
    ):
        return ()
    try:
        return _default_constructs(nodes, values, budget)
    except RecursionError:
        return ()


def _default_constructs(
    nodes: list[fn.Node], values: Mapping[str, Any], budget: WorkBudget | None
) -> tuple[Construct, ...]:
    plain = fn.Folder()
    valued = fn.Folder(_fractions(values))
    chained = {
        id(node.orelse)
        for node in nodes
        if isinstance(node, fn.If) and isinstance(node.orelse, fn.If)
    }
    found: list[Construct] = []
    for node in nodes:
        _spend(budget)
        if isinstance(node, fn.If):
            if id(node) in chained:
                continue  # inside a chain: its head reads the whole chain
            tests: list[fn.Node] = []
            links: list[fn.If] = []
            current: fn.Node = node
            while isinstance(current, fn.If):
                _spend(budget)
                tests.append(current.test)
                links.append(current)
                current = current.orelse
            fallback = current
            if len(tests) == 1 and (
                _tree_elementary_bound(node, plain, render=False) is not None
            ):
                continue  # a whole elementary bound, read by check 2
            # `if not C: 0 else: A` is `if C: A else: 0`, for each link of
            # the chain (an `else: if` written out is one more link).
            negated = False
            for link in links:
                test = link.test
                if (
                    isinstance(test, fn.Unary)
                    and test.op == "not"
                    and _folds_to_empty_or_false(link.body, values, valued)
                ):
                    negated = True
                    text = f"if {tree_text(test)}: {tree_text(link.body)}"
                    condition = tree_text(test.operand)
                    _spend(budget, len(text) + len(condition))
                    found.append(
                        Construct(
                            CONSTRUCT_ELSE_DEFAULT, text, condition_text=condition
                        )
                    )
            if fallback is _NO_ELSE or (negated and len(links) == 1):
                continue
            # The whole fallback is folded, also when it holds a conditional
            # (`0 * (if s: x else: y)`); its inner conditionals are examined
            # as conditionals of their own.
            if _folds_to_empty_or_false(fallback, values, valued):
                text = f"else: {tree_text(fallback)}"
                condition = " ".join(tree_text(item) for item in tests)
                _spend(budget, len(text) + len(condition))
                found.append(
                    Construct(CONSTRUCT_ELSE_DEFAULT, text, condition_text=condition)
                )
        elif isinstance(node, fn.Match):
            if not node.patterns or node.patterns[-1].strip() != "_":
                continue
            if _folds_to_empty_or_false(node.arms[-1], values, valued):
                text = f"_ => {tree_text(node.arms[-1])}"
                # The subject and every non-default pattern name the
                # population of the other arms ("rural" in `match class:
                # "rural" => ...`).
                condition = " ".join(
                    [
                        tree_text(node.subject),
                        *(p for p in node.patterns if p.strip() != "_"),
                    ]
                )
                _spend(budget, len(text) + len(condition))
                found.append(
                    Construct(CONSTRUCT_MATCH_DEFAULT, text, condition_text=condition)
                )
    return tuple(found)


# --------------------------------------------------------------------------
# Stating wording: closed allow-lists, per construct, direction and language
# --------------------------------------------------------------------------

#: Phrases that state a bound, per construct and direction, for English
#: text. Each list is closed. A plain phrase states the bound only when no
#: negator (:data:`NEGATORS`) precedes it within :data:`NEGATION_WINDOW`
#: words of its clause ("at least", "up to"). A phrase marked ``!`` names
#: the forbidden region and states the bound only as a prohibition, that is
#: with such a negator before it ("shall not exceed", "may never fall below",
#: "(but not below zero)"); "may be below zero" states nothing. For a known
#: numeric bound the clause (a sentence part between ``.;:!?`` or a line end;
#: commas and parentheses do not split it) must also print that number
#: exactly, in figures, with thousands separators, as a small number word,
#: or as a percentage. The phrases were chosen from the excerpts of the
#: 2,690 rules on rulespec-us main ``1aaae575`` whose formula has one of these
#: constructs (n-grams ranked by lift over all excerpts on main) and corrected
#: by hand reads. Wording that names a computation without a bound
#: ("subtract", "minus", "difference", "reduced by", "balance") is on no
#: list, and a cap phrase never supports a floor (nor the reverse). These are
#: lexical tests: they do not decide what a sentence means.
_EN_CAP: Final = (
    "!exceed",
    "!exceeding",
    "!more than",
    "!greater than",
    "up to",
    "a maximum of",
    "maximum of",
    "limited to",
    "limit of",
    "limitation of",
    "capped at",
    "cap of",
    "at most",
    "the first",
)
_EN_FLOOR: Final = (
    "!below",
    "!less than",
    "at least",
    "a minimum of",
    "minimum of",
    "minimum",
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
    "amount is lower",
    "amount is less",
    "whichever is earlier",
    "if earlier",
    "!exceed the",
    "!exceeding the",
    "!more than the",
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
    "amount is higher",
    "amount is greater",
    "whichever is later",
    "if later",
    "!less than the",
    "!below the",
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
    "the first",
    "reduced to zero",
    "zero or less",
    "enter -0-",
    "nonnegative",
    "non-negative",
    "greater of zero",
    "greater of 0",
    "greater of $0",
    "!below zero",
    "!less than zero",
    "!below $0",
    "!less than $0",
    "!negative",
)
_EN_INDEX_UPPER: Final = (
    "or more",
    "and over",
    "or over",
    "and above",
    "or larger",
    "or any larger",
    "or greater",
    "exceeding",
    "lesser of",
    "maximum of",
    "up to",
    "!exceed",
)
_EN_INDEX_LOWER: Final = (
    "at least",
    "or fewer",
    "or less",
    "below",
    "minimum",
    "greater of",
    "!less than",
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

#: A sentence that names the other cases explicitly ("In all other cases,
#: the payment shall be zero.") links its outcome to the fallback branch
#: without a shared word.
_EN_OTHER_CASES: Final = (
    "in all other cases",
    "in any other case",
    "in other cases",
    "otherwise",
    "every other",
    "all other",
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

#: Words that negate the phrase after them within :data:`NEGATION_WINDOW`
#: words of its clause.
NEGATORS: Final = frozenset(
    {"not", "no", "never", "without", "nor", "neither", "cannot", "none"}
)
NEGATION_WINDOW: Final = 4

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
        construct: tuple(
            (phrase, phrase.startswith("!"), _phrase_pattern(phrase.lstrip("!")))
            for phrase in phrases
        )
        for construct, phrases in lists.items()
    }
    for language, lists in STATING_PHRASES.items()
}
_OTHER_CASES_PATTERNS: Final = tuple(_phrase_pattern(p) for p in _EN_OTHER_CASES)

# A clause ends at sentence punctuation (not a decimal point), a semicolon,
# a colon or a line end. Commas and parentheses do not end it.
_CLAUSE_SPLIT = re.compile(r"(?<!\d)[.](?!\d)|[;:!?\n]")
_SMALL_NUMBER_WORDS: Final = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
).split()


def _clauses(text: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_SPLIT.split(text) if part.strip()]


def _number_forms(value: Fraction) -> set[str]:
    """Exact printed forms of ``value`` (integer arithmetic, no rounding)."""
    forms: set[str] = set()
    if value.denominator == 1:
        whole = value.numerator
        forms.update({str(whole), f"{whole:,}", f"{whole:,}.00", f"{whole}.00"})
        if 0 <= whole < len(_SMALL_NUMBER_WORDS):
            forms.add(_SMALL_NUMBER_WORDS[whole])
        return forms
    plain = fn.exact_text(value)
    if plain is not None:
        forms.add(plain)
        if len(plain.split(".")[1]) == 1:
            forms.add(plain + "0")  # 12.5 printed as 12.50
    return forms


def _prints_number(clause: str, value: Any) -> bool:
    if not isinstance(value, Fraction):  # a parameter of unknown value
        return True
    figure = r"(?<![\w.,])\$?{}(?![\w]|[.,]\d)"
    if any(
        re.search(figure.format(re.escape(form)), clause)
        for form in _number_forms(value)
    ):
        return True
    if 0 < value < 1:  # a rate may be printed as a percentage
        for form in _number_forms(value * 100):
            if re.search(
                r"(?<![\w.,])"
                + re.escape(form)
                + r"\s*(?:%|percent\b|per\s*cent\b|per\s+centum\b)",
                clause,
            ):
                return True
    return False


_WORD = re.compile(r"[a-z']+")


def _is_negator(word: str) -> bool:
    return word in NEGATORS or word.endswith("n't")


class _Clause:
    """One clause of normalised wording, read once: its words (with their
    positions) for the negation look-up and, per bound, whether it prints
    the bound. Every query is linear in the clause or O(log n)."""

    __slots__ = ("text", "_starts", "_ends", "_words", "_prints")

    def __init__(self, text: str) -> None:
        self.text = text
        self._starts: list[int] | None = None
        self._ends: list[int] = []
        self._words: list[str] = []
        self._prints: dict[Any, bool] = {}

    def _index(self) -> None:
        if self._starts is None:
            self._starts = []
            for match in _WORD.finditer(self.text):
                self._starts.append(match.start())
                self._ends.append(match.end())
                self._words.append(match.group())

    def negated_before(self, start: int) -> bool:
        """A negator among the last :data:`NEGATION_WINDOW` words before
        ``start`` (a word cut by ``start`` counts as its part before it)."""
        self._index()
        assert self._starts is not None
        count = bisect.bisect_left(self._starts, start)
        for index in range(max(0, count - NEGATION_WINDOW), count):
            word = self._words[index]
            if self._ends[index] > start:
                word = self.text[self._starts[index] : start]
            if _is_negator(word):
                return True
        return False

    def prints(self, value: Any) -> bool:
        if value not in self._prints:
            self._prints[value] = _prints_number(self.text, value)
        return self._prints[value]

    def states(
        self,
        pattern: re.Pattern[str],
        prohibition: bool,
        bound: Any,
        budget: WorkBudget | None,
    ) -> bool:
        for match in pattern.finditer(self.text):
            _examine(budget, 1)
            if self.negated_before(match.start()) != prohibition:
                continue
            if bound is not None and not self.prints(bound):
                continue
            return True
        return False


def _negated_before(clause: str, start: int) -> bool:
    return _Clause(clause).negated_before(start)


def _phrase_states(
    pattern: re.Pattern[str], prohibition: bool, clause: str, bound: float | None
) -> bool:
    return _Clause(clause).states(pattern, prohibition, bound, None)


def wording_clauses(
    excerpts: Iterable[str], budget: WorkBudget | None = None
) -> list[_Clause]:
    """The clauses of the excerpts' normalised wording, in order."""
    clauses: list[_Clause] = []
    for excerpt in excerpts:
        _examine(budget, 1 + len(excerpt))
        clauses.extend(_Clause(part) for part in _clauses(_normalized_wording(excerpt)))
    return clauses


def stating_phrase(
    construct: str,
    excerpts: Iterable[str],
    *,
    bound: float | None = None,
    budget: WorkBudget | None = None,
    clauses: list[_Clause] | None = None,
) -> str | None:
    """The first allow-listed phrase of ``construct`` that states it.

    A plain phrase must not be negated in its clause, a ``!`` phrase must be
    (a prohibition), and a known ``bound`` must be printed in the same
    clause. ``clauses`` (from :func:`wording_clauses`) lets one reading of
    the excerpts serve several constructs. Work: one scan of every clause
    per phrase, spent from ``budget``.
    """
    if clauses is None:
        clauses = wording_clauses(excerpts, budget)
    for lists in _PHRASE_PATTERNS.values():
        for phrase, prohibition, pattern in lists.get(construct, ()):
            for clause in clauses:
                _examine(budget, 1 + len(clause.text))
                if clause.states(pattern, prohibition, bound, budget):
                    return phrase.lstrip("!")
    return None


def default_is_stated(
    construct: str,
    excerpts: Iterable[str],
    condition_tokens: frozenset[str],
    *,
    budget: WorkBudget | None = None,
) -> str | None:
    """A default phrase linked to the fallback, or ``None``.

    Linked means: in a sentence that names the other cases ("in all other
    cases", "otherwise"), or in an excerpt that shares a content word with
    the condition (generic entity words do not count).
    """
    for excerpt in excerpts:
        _examine(budget, 1 + len(excerpt) * (1 + len(_OTHER_CASES_PATTERNS)))
        text = _normalized_wording(excerpt)
        for sentence in re.split(r"(?<!\d)[.](?!\d)|[!?\n]", text):
            if any(pattern.search(sentence) for pattern in _OTHER_CASES_PATTERNS):
                phrase = stating_phrase(construct, [sentence], budget=budget)
                if phrase:
                    return phrase
        if condition_tokens & _tokens(excerpt):
            phrase = stating_phrase(construct, [excerpt], budget=budget)
            if phrase:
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


#: Quote authentication. The decision is the proof validator's
#: (``_source_contains_proof_evidence``): the same segments, the same three
#: forms of the excerpt (as written, whitespace collapsed, maqaf bound), the
#: same occurrence search and the same boundary test for each occurrence, in
#: the same order (a randomised test checks the decisions are equal), but each
#: boundary test reads a bounded window of the source (see
#: :data:`CONTEXT_MARGIN`) instead of copying the whole source. Each
#: occurrence examined spends evidence units, and more than
#: :data:`MAX_EVIDENCE_OCCURRENCES` occurrences of one excerpt form in one
#: segment end the rule with a check-timeout entry.
MAX_EVIDENCE_OCCURRENCES: Final = 1_000
#: Squared window characters per evidence unit (the boundary test's copies
#: of the context run are C-level, much cheaper per character than the
#: Python-level work the other units count).
CONTEXT_COPY_DIVISOR: Final = 256


#: The proof validator's boundary test reads, on each side of an occurrence,
#: only the run of characters that are not letters or ``_`` next to it
#: (spaces, format marks, currency signs, digits, punctuation: what it
#: strips and walks over) and at most 40 characters past that run. So the
#: test is given a window of the source: that run plus
#: :data:`CONTEXT_MARGIN` characters on each side (or up to the source's
#: end). Its decision on the window equals its decision on the whole source
#: (a randomised test checks this), and it never copies the whole source.
#: A run longer than :data:`MAX_CONTEXT_RUN` ends the rule with a
#: check-timeout entry.
CONTEXT_MARGIN: Final = 64
#: Weights of the two normalising passes over a source segment (a regex
#: with a Python call per whitespace run, and the maqaf binding): measured
#: at about this many times the per-character cost the other units count.
COLLAPSE_UNITS_PER_CHARACTER: Final = 4
MAQAF_UNITS_PER_CHARACTER: Final = 8
MAX_CONTEXT_RUN: Final = 4_000


def _is_context_character(character: str) -> bool:
    return not (character.isalpha() or character == "_")


def _context_window(source: str, start: int, end: int) -> tuple[int, int]:
    left = start
    while left > 0 and _is_context_character(source[left - 1]):
        left -= 1
        if start - left > MAX_CONTEXT_RUN:
            raise _RuleOverBudget(
                f"a run of more than {MAX_CONTEXT_RUN:,} non-letter characters "
                "next to a quoted excerpt"
            )
    right = end
    while right < len(source) and _is_context_character(source[right]):
        right += 1
        if right - end > MAX_CONTEXT_RUN:
            raise _RuleOverBudget(
                f"a run of more than {MAX_CONTEXT_RUN:,} non-letter characters "
                "next to a quoted excerpt"
            )
    return max(0, left - CONTEXT_MARGIN), min(len(source), right + CONTEXT_MARGIN)


def span_is_bounded(evidence: str, source: str, start: int, end: int) -> bool:
    """The proof validator's boundary test on the context window."""
    low, high = _context_window(source, start, end)
    return _source_evidence_span_is_bounded(
        evidence_text=evidence,
        source_text=source[low:high],
        start=start - low,
        end=end - low,
    )


def _occurrence_is_bounded(
    evidence: str, source: str, budget: WorkBudget | None
) -> bool:
    if not evidence:
        return False
    for count, match in enumerate(re.finditer(re.escape(evidence), source)):
        if budget is not None and count >= MAX_EVIDENCE_OCCURRENCES:
            raise _RuleOverBudget(
                f"more than {MAX_EVIDENCE_OCCURRENCES:,} occurrences of one "
                "excerpt in its cited source"
            )
        low, high = _context_window(source, match.start(), match.end())
        # The boundary test strips and walks over the context run, copying
        # it at each step: up to the window's length squared.
        window = high - low
        _examine(budget, 1 + window + window * window // CONTEXT_COPY_DIVISOR)
        if _source_evidence_span_is_bounded(
            evidence_text=evidence,
            source_text=source[low:high],
            start=match.start() - low,
            end=match.end() - low,
        ):
            return True
    return False


def _normalized_segment(
    kind: str, segment: str, budget: WorkBudget | None, units_per_character: int
) -> str:
    """A whitespace-collapsed (and, for ``maqaf``, maqaf-bound) segment, made
    once per module and segment text; a new one spends its weight first."""

    def build() -> str:
        if kind == "maqaf":
            return collapse_evidence_whitespace(bind_maqaf_space(segment))
        return collapse_evidence_whitespace(segment)

    if budget is None:
        return build()
    key = (kind, segment)
    if key not in budget.parsed:
        budget.examine(1 + units_per_character * len(segment))
        budget.parsed[key] = build()
    return budget.parsed[key]


def evidence_in_source(
    *, source_text: str, evidence_text: str, budget: WorkBudget | None = None
) -> bool:
    """Whether the source prints the excerpt: the proof validator's decision,
    with each segment and each occurrence spent from ``budget``. The
    collapsed and maqaf-bound forms of a segment are made once per module."""
    normalized_evidence = collapse_evidence_whitespace(evidence_text)
    if not normalized_evidence:
        return False
    maqaf_evidence = collapse_evidence_whitespace(bind_maqaf_space(evidence_text))
    for segment in split_proof_evidence_text(source_text):
        _examine(budget, 1 + len(segment))
        if _occurrence_is_bounded(evidence_text, segment, budget):
            return True
        normalized_segment = _normalized_segment(
            "collapsed", segment, budget, COLLAPSE_UNITS_PER_CHARACTER
        )
        if _occurrence_is_bounded(normalized_evidence, normalized_segment, budget):
            return True
        if "\u05be" in segment and _occurrence_is_bounded(
            maqaf_evidence,
            _normalized_segment("maqaf", segment, budget, MAQAF_UNITS_PER_CHARACTER),
            budget,
        ):
            return True
    return False


def excerpt_is_verbatim(
    *, source_text: str, excerpt: str, budget: WorkBudget | None = None
) -> bool:
    """Whether the source prints the excerpt, or each of its joined fragments.

    The test is the proof validator's (``_source_contains_proof_evidence``)
    with its normalisation; a joined excerpt passes only when every fragment
    passes that same test on its own. Each test spends from ``budget``
    (see :func:`evidence_in_source`).
    """
    if evidence_in_source(
        source_text=source_text, evidence_text=excerpt, budget=budget
    ):
        return True
    fragments = excerpt_fragments(excerpt)
    if len(fragments) < 2:
        return False
    for part in fragments:
        if not evidence_in_source(
            source_text=source_text, evidence_text=part, budget=budget
        ):
            return False
    return True


#: A short quote that prints a number with at most a unit or label ("$209",
#: "5% FPL disregard", "6+ Members $299") is a table cell or amount and is
#: exempt from :data:`MIN_EXCERPT_WORDS`. A list or section label such as
#: "(1)", "(a)" or "1." is numbering, not a number.
_NUMBER_TOKEN = re.compile(r"\d")
_NUMBERING = re.compile(r"\(\s*[0-9A-Za-z]{1,5}\s*\)|(?:^|\s)\d{1,3}[.)](?=\s|$)|§+")


def _fragment_is_long_enough(fragment: str) -> bool:
    words = re.findall(r"\w+", fragment)
    return len(words) >= MIN_EXCERPT_WORDS or (
        bool(words) and _NUMBER_TOKEN.search(_NUMBERING.sub(" ", fragment)) is not None
    )


def excerpt_is_long_enough(excerpt: str, *, contiguous: bool = True) -> bool:
    """At least 4 words, or a number with its unit or label.

    An excerpt that the source prints as one contiguous quotation is judged
    whole ("The allowance is $50; payable monthly."); only an excerpt
    authenticated fragment by fragment needs each fragment to qualify. No
    sentence shape is required: partial quotes, table rows and computations
    state rules too.
    """
    fragments = excerpt_fragments(excerpt)
    if not contiguous and len(fragments) > 1:
        return all(map(_fragment_is_long_enough, fragments))
    return _fragment_is_long_enough(excerpt)


def _tokens(text: str) -> frozenset[str]:
    """Content tokens, by the gate-token normalisation of the complete-source
    checks (``source_completeness._source_gate_semantic_tokens``)."""
    return _semantic_tokens(re.sub(r"[_\W]+", " ", text))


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
    # The path itself or one of its ancestors is a unit: one set look-up per
    # path segment, whatever the number of units.
    parts = path.split("/")
    return any("/".join(parts[:count]) in units for count in range(1, len(parts) + 1))


@dataclass(frozen=True)
class _Excerpt:
    citation_path: str
    text: str
    verbatim: bool
    version: int | None  # index of the formula it anchors, else None
    clause: bool
    #: The cited unit could not be resolved in the bound corpus, so the
    #: quote could not be authenticated (not the same as a mismatch).
    unresolved: bool = False


def _rule_excerpts(
    rule: Mapping[str, Any],
    *,
    source_texts: Mapping[str, str | None] | None,
    budget: WorkBudget | None = None,
) -> tuple[tuple[_Excerpt, ...], int, int]:
    """The rule's source excerpts, plus counts of path-only and import atoms."""
    excerpts: list[_Excerpt] = []
    path_only = imports = 0
    atoms = list(rule_proof_atoms(rule))
    if budget is not None and len(atoms) > MAX_PROOF_ATOMS_PER_RULE:
        raise _RuleOverBudget(
            f"{len(atoms):,} proof atoms, more than the limit of "
            f"{MAX_PROOF_ATOMS_PER_RULE:,}"
        )
    for number, atom in enumerate(atoms):
        _examine(budget, 1 + len(str(atom.get("path") or "")))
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
        if (
            budget is not None
            and resolved is not None
            and (len(resolved) > MAX_ATOM_SOURCE_CHARS)
        ):
            raise _RuleOverBudget(
                f"proof atom {number}: cited source of {len(resolved):,} "
                f"characters, more than the limit of {MAX_ATOM_SOURCE_CHARS:,}"
            )
        for _field, text in texts:
            if budget is not None and len(text) > MAX_EXCERPT_CHARS:
                raise _RuleOverBudget(
                    f"proof atom {number}: excerpt of {len(text):,} characters, "
                    f"more than the limit of {MAX_EXCERPT_CHARS:,}"
                )
            _examine(budget, 1 + len(text))
            contiguous = source_texts is None
            if resolved is not None:
                contiguous = evidence_in_source(
                    source_text=resolved, evidence_text=text, budget=budget
                )
            verbatim = contiguous
            if not verbatim and resolved is not None:
                verbatim = excerpt_is_verbatim(
                    source_text=resolved, excerpt=text, budget=budget
                )
            clause = excerpt_is_long_enough(text, contiguous=contiguous)
            excerpts.append(
                _Excerpt(
                    citation_path,
                    text,
                    verbatim,
                    int(anchor.group(1)) if anchor else None,
                    clause,
                    unresolved=source_texts is not None and resolved is None,
                )
            )
    return tuple(excerpts), path_only, imports


def _quote(text: str, limit: int = 160) -> str:
    """The text with whitespace runs collapsed, cut at ``limit`` characters.
    Reads only the words it keeps (linear in ``limit``, not in the text)."""
    kept: list[str] = []
    size = 0
    for match in re.finditer(r"\S+", text):
        kept.append(match.group())
        size += len(match.group()) + 1
        if size > limit + 1:
            break
    collapsed = " ".join(kept)
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _examined(excerpts: Iterable[_Excerpt], budget: WorkBudget | None = None) -> str:
    quoted = []
    for item in excerpts:
        _examine(budget, 200)
        quoted.append(f'"{_quote(item.text)}"')
    return "; ".join(quoted) if quoted else "none"


# --------------------------------------------------------------------------
# The name scope of the validator's nonnegative-floor checks
# (find_nonnegative_amount_reduction_issues): used only to add one sentence
# to a zero-floor finding. No floor is exempt.
# --------------------------------------------------------------------------

_NONNEGATIVE_SCOPE_DTYPES: Final = frozenset(
    {"money", "currency", "decimal", "integer", "number"}
)


def rule_in_nonnegative_floor_scope(rule: Mapping[str, Any]) -> bool:
    """Whether the validator's name-scoped nonnegative-floor checks look at
    this rule at all (rule level only: they may or may not ask for a given
    floor)."""
    from . import validator_pipeline as vp  # imported late: vp imports this module

    if str(rule.get("kind") or "").strip().lower() != "derived":
        return False
    if str(rule.get("dtype") or "").strip().lower() not in _NONNEGATIVE_SCOPE_DTYPES:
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
    timeouts: list[str] | None = None,
) -> list[ValidationIssue]:
    """Findings of the three checks for one module, whatever their modes.

    A rule whose work budget or input cap is spent is not checked; one
    check-timeout entry (a ``[source-statement:check-timeout]`` message) for
    it is appended to ``timeouts`` and the next rule goes on. A spent module
    budget or deadline raises :class:`SourceStatementTimeout`.

    ``source_texts`` maps a corpus citation path to the proof evidence text
    the proof validator authenticates against; ``None`` means no corpus is
    bound, and then a non-empty excerpt is not tested for being verbatim or a
    long enough (as ``proof:source-evidence/not-found`` is not run either).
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
    imports = [str(item) for item in imports] if isinstance(imports, list) else []
    unit_text = (source_texts or {}).get(unit) if unit else None
    budget = WorkBudget(time.monotonic() + MAX_CHECK_SECONDS)
    active = _ACTIVE_BUDGET.set(budget)
    try:
        try:
            # The unit's text is read once for the units it cites (linear).
            if unit_text is not None and len(unit_text) > MAX_ATOM_SOURCE_CHARS:
                raise _OverBudget
            budget.spend(1 + len(imports) + len(unit_text or ""))
        except _OverBudget:
            raise SourceStatementTimeout([], 0, len(rules)) from None
        units = admissible_units(unit, imports=imports, unit_text=unit_text)
        constants: dict[str, Any] = {}
        formulas_by_name: dict[str, str] = {}
        try:
            # Preprocessing spends from the module budget only.
            for rule in rules:
                budget.spend()
                if not isinstance(rule, Mapping):
                    continue
                formulas = _rule_formulas(rule)
                for _, formula in formulas:
                    budget.spend(1 + len(formula))
                if rule.get("name"):
                    formulas_by_name[str(rule.get("name"))] = " ".join(
                        formula for _, formula in formulas
                    )
                if str(rule.get("kind") or "").strip() == "parameter" and rule.get(
                    "name"
                ):
                    values = {
                        _parameter_value(formula)
                        if len(formula) <= MAX_FORMULA_CHARS
                        else None
                        for _, formula in formulas
                    }
                    constants[str(rule["name"])] = (
                        values.pop()
                        if len(values) == 1 and None not in values
                        else UNKNOWN_VALUE
                    )
        except _OverBudget:
            raise SourceStatementTimeout([], 0, len(rules)) from None
        issues: list[ValidationIssue] = []
        for index, rule in enumerate(rules):
            if not isinstance(rule, Mapping):
                continue
            name = str(rule.get("name") or f"rules[{index}]")
            budget.start_rule()
            try:
                budget.spend()
                found = list(
                    _rule_issues(
                        rule,
                        name=name,
                        unit=unit,
                        units=units,
                        source_texts=source_texts,
                        constants=constants,
                        formulas_by_name=formulas_by_name,
                        budget=budget,
                    )
                )
                budget.check()  # the deadline, when the rule is complete
            except _RuleOverBudget as exc:
                if timeouts is not None and any(
                    check_mode(check_id) != MODE_OFF for check_id in _CHECK_MODE_NAMES
                ):
                    timeouts.append(
                        f"[{CHECK_TIMEOUT_CATEGORY}] Rule `{name}` was not "
                        f"checked: {exc.reason}."
                    )
                continue
            except _OverBudget:
                raise SourceStatementTimeout(issues, index, len(rules)) from None
            finally:
                budget.end_rule()
            issues.extend(found)
        return issues
    finally:
        _ACTIVE_BUDGET.reset(active)


def _rule_issues(
    rule: Mapping[str, Any],
    *,
    name: str,
    unit: str | None,
    units: frozenset[str],
    source_texts: Mapping[str, str | None] | None,
    constants: Mapping[str, float],
    formulas_by_name: Mapping[str, str] | None = None,
    budget: WorkBudget | None = None,
) -> Iterator[ValidationIssue]:
    formulas_by_name = formulas_by_name or {}
    excerpts, path_only, imports = _rule_excerpts(
        rule, source_texts=source_texts, budget=budget
    )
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
                _is_name_formula(formula) for _, formula in formulas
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
                unresolved = [item for item in excerpts if item.unresolved]
                not_verbatim = [
                    item
                    for item in excerpts
                    if not item.verbatim and not item.unresolved
                ]
                unanchored = [item for item in excerpts if item.version is None]
                if outside:
                    reasons.append(f"{len(outside)} excerpt(s) cite another unit")
                if unresolved:
                    reasons.append(
                        f"{len(unresolved)} excerpt(s) unauthenticated: source "
                        "unavailable (the cited unit could not be resolved)"
                    )
                if not_verbatim:
                    reasons.append(f"{len(not_verbatim)} excerpt(s) not verbatim")
                if unanchored:
                    reasons.append(
                        f"{len(unanchored)} excerpt(s) not on a versions[i].formula path"
                    )
                if own and not shaped:
                    reasons.append(
                        f"{len(own)} excerpt(s) shorter than "
                        f"{MIN_EXCERPT_WORDS} words with no number"
                    )
            if imports:
                reasons.append(f"{imports} import atom(s), which support only imports")
            shape = "alias of one name" if alias else "derived rule"
            yield ValidationIssue(
                f"[proof:source-evidence/excerpt-required] Rule `{name}` "
                f"({shape}) quotes no text of `{unit or '<no unit>'}` "
                f"on its formula path: "
                f"{'; '.join(reasons) or 'none qualifies'}. "
                f"Excerpts examined: {_examined(excerpts, budget)}. "
                + (
                    "Quote the sentence that states the equivalence, or remove "
                    "the alias."
                    if alias
                    else "Quote the sentence of the unit that states this rule."
                ),
                check=CHECK_EXCERPT_REQUIRED,
                subject=IssueSubject(citation=citation, rule=name),
                expected=f"verbatim excerpt of {unit or 'the module unit'}",
                found="; ".join(reasons) or "none",
                evidence=_examined(excerpts, budget),
            )
    if not formulas:
        return
    # Every construct of every version is examined on its own: no
    # deduplication across versions or across branches of one formula.
    for version, formula in formulas:
        _spend(budget, 1 + len(formula))
        admissible = [
            item
            for item in excerpts
            if item.version == version
            and item.verbatim
            and _admissible(item.citation_path, units, unit)
        ]
        stating = [item.text for item in admissible]
        # The wording is read once per version and serves every construct.
        clauses = wording_clauses(stating, budget)
        examined = _examined(admissible, budget)
        parts = formula  # both checks read the formula tree of this text
        for construct in floor_constructs(parts, constants, budget=budget):
            if stating_phrase(
                construct.kind,
                stating,
                bound=construct.bound,
                budget=budget,
                clauses=clauses,
            ):
                continue
            in_scope = construct.kind == CONSTRUCT_ZERO_FLOOR and (
                rule_in_nonnegative_floor_scope(rule)
            )
            convention_refuses = in_scope and _a_convention_floor_check_refuses()
            yield ValidationIssue(
                f"[proof:operator-support/floor-unstated] Rule `{name}` "
                f"versions[{version}] has a {construct.kind} "
                f"`{_quote(construct.text, 120)}` "
                + (
                    "(FORM NOT RECOGNIZED: a conditional that returns one side "
                    "of its own comparison in a form this check does not "
                    "classify; read it by hand). "
                    if construct.kind == CONSTRUCT_FORM_NOT_RECOGNIZED
                    else ""
                )
                + f"that no admissible excerpt on "
                f"that formula states. Excerpts examined: {examined}. "
                "Quote the sentence that states the bound, or remove it."
                + (
                    (
                        " A convention check may currently ask for this floor; "
                        "see convention:nonnegative-floor/*."
                        if convention_refuses
                        else " A convention check (convention:nonnegative-floor/*)"
                        " names this floor by the rule's name only; it reports"
                        " and does not support the floor."
                    )
                    if in_scope
                    else ""
                ),
                check=CHECK_FLOOR_UNSTATED,
                subject=IssueSubject(citation=citation, rule=name),
                expected=f"an excerpt stating the {construct.kind}",
                found=construct.text[:400],
                evidence=examined,
            )
        for construct in default_constructs(parts, constants, budget=budget):
            condition_tokens = _condition_tokens(
                construct.condition_text, formulas_by_name, budget
            )
            if default_is_stated(
                construct.kind, stating, condition_tokens, budget=budget
            ):
                continue
            yield ValidationIssue(
                f"[proof:operator-support/default-unstated] Rule `{name}` "
                f"versions[{version}] falls back to `{construct.text}` "
                f"(condition `{_quote(construct.condition_text, 100)}`) and no "
                f"admissible excerpt on that formula states that outcome for "
                f"the other cases. Excerpts examined: "
                f"{examined}. Quote the sentence that states it; "
                "if no sentence does, do not write the conditional (encode the "
                "stated amount and the condition as separate rules).",
                check=CHECK_DEFAULT_UNSTATED,
                subject=IssueSubject(citation=citation, rule=name),
                expected="an excerpt stating the zero or negative outcome",
                found=construct.text[:400],
                evidence=examined,
            )


#: Entity words that every condition shares with every sentence of a
#: program; they link no population.
_GENERIC_TOKENS: Final = frozenset(
    {
        "household",
        "person",
        "individual",
        "member",
        "taxpayer",
        "applicant",
        "recipient",
        "unit",
        "family",
        "client",
        "participant",
        "au",
        "eu",
        "case",
        "amount",
    }
)


def _condition_tokens(
    condition: str,
    formulas_by_name: Mapping[str, str],
    budget: WorkBudget | None = None,
) -> frozenset[str]:
    """Content tokens of a condition, with one level of same-module aliases.

    A condition naming a rule of the module (``qualifies``) also carries the
    words of that rule's formula (``annual_income < 10000``).
    """
    _spend(budget, 1 + len(condition))
    parts = [condition]
    # Each named rule once: a repeated name adds no words.
    for identifier in dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", condition)):
        if identifier in formulas_by_name:
            _spend(budget, 1 + len(formulas_by_name[identifier]))
            parts.append(_formula_identifiers(formulas_by_name[identifier]))
    return _tokens(" ".join(parts)) - _GENERIC_TOKENS


def _a_convention_floor_check_refuses() -> bool:
    """Whether a ``convention:nonnegative-floor/*`` check refuses (call time)."""
    from . import validator_pipeline as vp  # imported late: vp imports this module

    return any(
        vp.nonnegative_floor_check_mode(check.id) == MODE_REFUSE
        for check in (
            vp.CHECK_NONNEGATIVE_FLOOR_TAXABLE_INCOME,
            vp.CHECK_NONNEGATIVE_FLOOR_AMOUNT_REDUCTION,
            vp.CHECK_NONNEGATIVE_FLOOR_INCOME_BASE,
        )
    )


def rule_zero_floor_statement(
    rule: Mapping[str, Any],
    *,
    source_texts: Mapping[str, str | None] | None,
) -> tuple[str | None, tuple[str, ...]]:
    """The phrase that states a zero floor in the rule's own excerpts, if any.

    Returns the first allow-listed ``zero-floor`` phrase found in a verbatim
    excerpt of the rule's ``source`` atoms (the test of
    ``proof:operator-support/floor-unstated``), and those excerpts.
    """
    excerpts, _path_only, _imports = _rule_excerpts(rule, source_texts=source_texts)
    stating = tuple(item.text for item in excerpts if item.verbatim)
    return stating_phrase(CONSTRUCT_ZERO_FLOOR, stating), stating


def partition_source_statement_issues(
    issues: Iterable[Any],
) -> tuple[list[ValidationIssue], list[ValidationIssue]]:
    """Split the findings into ``(refused, reported)`` by each check's mode.

    A finding whose check is ``off`` is dropped. Read at call time.
    """
    refused: list[ValidationIssue] = []
    reported: list[ValidationIssue] = []
    for issue in issues:
        check_id = getattr(issue, "check", None)
        if check_id not in _CHECK_MODE_NAMES:
            continue
        mode = check_mode(check_id)
        if mode == MODE_REFUSE:
            refused.append(issue)
        elif mode == MODE_REPORT:
            reported.append(issue)
    return refused, reported


def bounded_report(
    issues: Iterable[ValidationIssue | str],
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
        question = reviewer_question(issue)
        if question is not None:
            record["reviewer_question"] = question
        # Each record plus its ", " separator in a JSON list.
        record_size = len(json.dumps(record, sort_keys=True).encode("utf-8")) + 2
        if len(records) >= MAX_REPORT_RECORDS or size + record_size > MAX_REPORT_BYTES:
            check_id = str(getattr(issue, "check", "") or "") or (
                CHECK_TIMEOUT_CATEGORY if isinstance(issue, str) else ""
            )
            truncated[check_id] = truncated.get(check_id, 0) + 1
            continue
        records.append(record)
        size += record_size
    return records, truncated


def reviewer_question(issue: Any) -> dict[str, Any] | None:
    """A floor or default finding as a yes/no question for a reviewer.

    Data only: the lexical check does not decide meaning, so each finding of
    checks 2 and 3 can be put to a reviewer as "does this quoted sentence
    state this construct?". Nothing sends it yet.
    """
    check_id = getattr(issue, "check", None)
    if check_id not in (CHECK_FLOOR_UNSTATED.id, CHECK_DEFAULT_UNSTATED.id):
        return None
    construct = str(getattr(issue, "found", "") or "")
    subject = getattr(issue, "subject", None)
    what = "bound" if check_id == CHECK_FLOOR_UNSTATED.id else "fallback outcome"
    return {
        "schema": "axiom-encode/stating-text-question/v1",
        "check": check_id,
        "rule": getattr(subject, "rule", None),
        "citation": getattr(subject, "citation", None),
        "construct": construct,
        "quotes": str(getattr(issue, "evidence", "") or ""),
        "question": (
            f"Does any quoted sentence state the {what} `{construct}` for "
            f"rule `{getattr(subject, 'rule', '')}`? Answer yes or no and "
            "name the sentence."
        ),
    }
