"""Every derived rule is stated by a quoted sentence of the text it encodes.

The owner's principle: no hand-written rules; the definition has to come from
somewhere. Three checks read a RuleSpec module and its proof atoms:

``proof:source-evidence/excerpt-required``
    A derived rule (``derived``, ``derived_relation``, or a ``parameter`` whose
    formula computes) needs a ``source`` proof atom on a ``versions[i].formula``
    path that cites the module's own unit (or a descendant path of it) and
    quotes it verbatim. An ``import`` atom supports only the imported term.

``proof:operator-support/floor-unstated``
    A formula with a floor or clamp construct needs an excerpt of its own
    source atoms that states the bound.

``proof:operator-support/default-unstated``
    A conditional whose final ``else`` (or ``_ =>`` arm) is a literal zero,
    ``false`` or an empty value needs an excerpt that states that outcome.

Each check has a mode, read at call time: ``"off"`` produces nothing,
``"report"`` produces findings that the CI step records apart from its issues
(they change no verdict), and ``"refuse"`` makes them blocking CI issues.

The constructs come from the formula parser the encoder already uses
(``source_completeness._first_formula_branch_node`` for conditionals and
matches, Python's ``ast`` for each leaf expression). The stating wording is a
closed allow-list per construct and per language; no list names words that
refuse. English is the only language of the corpus these lists were built
from (``data/corpus/provisions`` of the pinned release holds only ``us*``
jurisdictions), so a module in another language finds no stating phrase and
reports its floors and defaults until a list for that language is added.
"""

from __future__ import annotations

import ast
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Final, Iterable, Iterator, Mapping

import yaml

from ..checks import IssueSubject, ValidationIssue, declare_check
from . import source_completeness as sc
from .amendment_timing import normalize_proof_location
from .proof_validator import (
    _source_contains_proof_evidence,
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

_SITE = "axiom_encode/harness/source_statement_checks.py:find_source_statement_issues"

CHECK_EXCERPT_REQUIRED = declare_check(
    "proof:source-evidence/excerpt-required",
    title="Derived rule has no verbatim excerpt of its own unit",
    requires=(
        "Each `derived` / `derived_relation` rule, and each `parameter` whose "
        "formula computes, has a proof atom on a `versions[i].formula` path "
        "with `source.corpus_citation_path` equal to the module's unit (or a "
        "descendant path of it) and a non-empty `source.excerpt` that is "
        "verbatim in that text. An `import` atom never satisfies this."
    ),
    why=(
        "A rule is not hand-written only if a sentence of the text states it. "
        "A citation path without an excerpt names a document, not the sentence "
        "that defines the rule, so nothing shows where the formula comes from."
    ),
    fix=(
        "Add a `source` proof atom at `versions[i].formula` whose "
        "`corpus_citation_path` is the module's unit and whose `excerpt` "
        "copies, verbatim and contiguous, the sentence that states this rule. "
        "For a rule that only renames an imported term, quote the sentence "
        "that states the equivalence. If no sentence of the unit states the "
        "rule, remove the rule."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_FLOOR_UNSTATED = declare_check(
    "proof:operator-support/floor-unstated",
    title="Floor or clamp that no excerpt of the rule states",
    requires=(
        "A formula with `max(0, X)`, `max(X, 0)`, a `min`/`max` with a literal "
        "or same-module parameter bound, a `min`/`max` of two values, or a "
        "`min`/`max` inside a table index has, among the excerpts of the "
        "rule's own source atoms, a phrase from the allow-list of that "
        "construct that states the bound."
    ),
    why=(
        "A floor or a cap changes results at the boundary. When the text does "
        "not state it, the bound is invented: a zero floor hides a negative "
        "result that the text leaves to another rule, and a clamped table "
        "index answers for a household size the table does not cover."
    ),
    fix=(
        "Quote, in a `source` atom of this rule, the sentence that states the "
        "bound (for example 'not to exceed', 'the lesser of', 'if any'). If "
        "the text does not state it, remove the `min`/`max`: write the "
        "computation the text states and nothing more."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_DEFAULT_UNSTATED = declare_check(
    "proof:operator-support/default-unstated",
    title="Zero or false fallback branch that no excerpt states",
    requires=(
        "A conditional whose final `else:` branch (or `_ =>` match arm) is a "
        "literal `0`, `false` or an empty value has, among the excerpts of "
        "the rule's own source atoms, a phrase from the allow-list that states "
        "the zero or negative outcome."
    ),
    why=(
        "A fallback of zero or false is a rule about the cases the text does "
        "not describe. When the text is silent, the fallback is invented and "
        "decides real cases."
    ),
    fix=(
        "Quote, in a `source` atom of this rule, the sentence that states the "
        "zero or negative outcome ('no benefits shall be issued', 'is not "
        "eligible') or that restricts the amount to the condition's population "
        "('participation ... shall be limited to those households whose ...', "
        "'only households that ...'); it may cite another unit. Example: "
        "`snap_benefit: if snap_eligible: allotment else: 0` is supported by "
        "an atom quoting 7 USC 2014(a) 'Participation in the supplemental "
        "nutrition assistance program shall be limited to those households "
        "whose incomes'. The rules engine requires `else:`, so when no "
        "sentence states or restricts it, do not write the conditional: "
        "encode the amount as an ungated rule and the condition as its own "
        "Judgment rule, or defer the gated output in "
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


def check_mode(check_id: str) -> str:
    """The current mode of one of the three checks; an unknown value is off.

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


def _is_zero_literal(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return not isinstance(node.value, bool) and float(node.value) == 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_zero_literal(node.operand)
    return False


def _is_nonzero_number_literal(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return not isinstance(node.value, bool) and float(node.value) != 0
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _is_nonzero_number_literal(node.operand)
    return False


def _is_empty_or_false_literal(node: ast.AST | None) -> bool:
    """``0``, ``false``, ``""`` or an empty list/tuple/set/mapping literal."""
    if _is_zero_literal(node):
        return True
    if isinstance(node, ast.Constant):
        return node.value is False or node.value == "" or node.value is None
    if isinstance(node, ast.Name):
        return node.id == "false"
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    return False


# Floor / clamp constructs (check 2). Closed: a call of ``max`` or ``min``
# with two or more positional arguments, classified by its arguments.
CONSTRUCT_ZERO_FLOOR: Final = "zero-floor"  # max(0, X), max(X, 0)
CONSTRUCT_CONSTANT_CAP: Final = "constant-cap"  # min(X, C)
CONSTRUCT_CONSTANT_FLOOR: Final = "constant-floor"  # max(X, C), C != 0
CONSTRUCT_LESSER_OF: Final = "lesser-of"  # min(X, Y), no constant
CONSTRUCT_GREATER_OF: Final = "greater-of"  # max(X, Y), no constant
CONSTRUCT_INDEX_CLAMP: Final = "index-clamp"  # table[max(min(n, 8), 1)]
FLOOR_CONSTRUCTS: Final = (
    CONSTRUCT_ZERO_FLOOR,
    CONSTRUCT_CONSTANT_CAP,
    CONSTRUCT_CONSTANT_FLOOR,
    CONSTRUCT_LESSER_OF,
    CONSTRUCT_GREATER_OF,
    CONSTRUCT_INDEX_CLAMP,
)


@dataclass(frozen=True)
class Construct:
    kind: str
    text: str


def _clamp_call(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"max", "min"}
        and len(node.args) >= 2
        and not node.keywords
    ):
        return node.func.id
    return None


def _is_absolute_value(node: ast.Call) -> bool:
    """``max(X, -X)`` / ``max(X, 0 - X)``: an absolute value, not a bound."""
    if node.func.id != "max" or len(node.args) != 2:  # type: ignore[attr-defined]
        return False
    first, second = node.args

    def negated(value: ast.AST) -> ast.AST | None:
        if isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.USub):
            return value.operand
        if (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Sub)
            and _is_zero_literal(value.left)
        ):
            return value.right
        return None

    return any(
        inner is not None and ast.dump(inner) == ast.dump(other)
        for inner, other in ((negated(second), first), (negated(first), second))
    )


def _classify_clamp(node: ast.Call, constant_names: frozenset[str]) -> str:
    function = node.func.id  # type: ignore[attr-defined]
    if function == "max" and any(_is_zero_literal(arg) for arg in node.args):
        return CONSTRUCT_ZERO_FLOOR
    has_constant = any(
        _is_nonzero_number_literal(arg)
        or (function == "min" and _is_zero_literal(arg))
        or (isinstance(arg, ast.Name) and arg.id in constant_names)
        for arg in node.args
    )
    if function == "min":
        return CONSTRUCT_CONSTANT_CAP if has_constant else CONSTRUCT_LESSER_OF
    return CONSTRUCT_CONSTANT_FLOOR if has_constant else CONSTRUCT_GREATER_OF


def floor_constructs(
    parts: FormulaParts, constant_names: frozenset[str]
) -> tuple[Construct, ...]:
    """Each ``min``/``max`` call of the formula, classified, outermost first.

    A ``min``/``max`` anywhere inside a subscript index is one index clamp
    (the nested calls of that index are not counted again).
    """
    found: list[Construct] = []
    for expression in parts.expressions:
        index_calls: set[int] = set()
        for node in ast.walk(expression):
            if isinstance(node, ast.Subscript):
                calls = [inner for inner in ast.walk(node.slice) if _clamp_call(inner)]
                if calls and id(calls[0]) not in index_calls:
                    found.append(Construct(CONSTRUCT_INDEX_CLAMP, ast.unparse(node)))
                index_calls.update(id(call) for call in calls)
        for node in ast.walk(expression):
            if id(node) in index_calls or not _clamp_call(node):
                continue
            if _is_absolute_value(node):  # type: ignore[arg-type]
                continue
            found.append(
                Construct(
                    _classify_clamp(node, constant_names),  # type: ignore[arg-type]
                    ast.unparse(node),
                )
            )
    return tuple(found)


CONSTRUCT_ELSE_DEFAULT: Final = "else-default"
CONSTRUCT_MATCH_DEFAULT: Final = "match-default"


def default_constructs(parts: FormulaParts) -> tuple[Construct, ...]:
    """Each conditional whose fallback branch is a literal zero/false/empty."""
    found: list[Construct] = []
    for node in parts.branches:
        if node.kind == "if":
            if len(node.choices) != len(node.selectors) + 1:
                continue
            fallback = node.choices[-1]
            kind = CONSTRUCT_ELSE_DEFAULT
        elif node.kind == "match":
            if not node.patterns or node.patterns[-1].strip() != "_":
                continue
            fallback = node.choices[-1]
            kind = CONSTRUCT_MATCH_DEFAULT
        else:
            continue
        if sc._first_formula_branch_node(fallback.strip()) is not None:
            continue
        if _is_empty_or_false_literal(sc._parse_formula_expression(fallback)):
            label = "else:" if kind == CONSTRUCT_ELSE_DEFAULT else "_ =>"
            found.append(Construct(kind, f"{label} {fallback.strip()}"))
    return tuple(found)


# --------------------------------------------------------------------------
# Stating wording: closed allow-lists, per construct and language
# --------------------------------------------------------------------------

#: Phrases that state a bound, per construct, for English text. Each list is
#: closed: a construct passes only when one of its own phrases occurs in a
#: verbatim excerpt of the rule. The phrases were chosen from the excerpts of
#: the 2,690 rules on rulespec-us main ``1aaae575`` whose formula has one of
#: these constructs (1- to 4-word n-grams ranked by their lift over all
#: excerpts on main), keeping only wording that itself states the bound.
#: Wording that names a computation without a bound ("subtract", "minus",
#: "difference", "reduced by") is not on any list.
_EN_UPPER_BOUND: Final = (
    "not to exceed",
    "not exceed",
    "not exceeding",
    "no more than",
    "not more than",
    "not greater than",
    "up to",
    "a maximum",
    "maximum of",
    "limited to",
    "limit of",
    "limitation",
    "capped",
    "cap of",
    "at most",
    "in no event",
    "lesser of",
    "smaller of",
    "lower of",
    "lesser amount",
    "whichever is less",
    "whichever is lower",
    "whichever is smaller",
    "the lesser",
    "if earlier",
    "whichever is earlier",
    "or more",
    "and over",
)
_EN_LOWER_BOUND: Final = (
    "not less than",
    "no less than",
    "not be less than",
    "at least",
    "minimum",
    "not below",
    "reduced below",
    "in no event",
    "greater of",
    "larger of",
    "higher of",
    "greater amount",
    "whichever is greater",
    "whichever is larger",
    "whichever is higher",
    "the greater",
    "if later",
    "whichever is later",
)
_EN_NONNEGATIVE: Final = (
    "excess",
    "exceeds",
    "exceed",
    "exceeding",
    "in excess of",
    "if any",
    "to the extent that",
    "remaining",
    "remainder",
    "balance",
    "below zero",
    "less than zero",
    "to zero",
    "below $0",
    "less than $0",
    "to $0",
    "cannot be negative",
    "may not be negative",
    "shall not be negative",
    "not be negative",
    "not result in a negative",
)
_EN_INDEX_CLAMP: Final = (
    "or more",
    "and over",
    "or over",
    "and above",
    "or larger",
    "or greater",
    "each additional",
    "additional member",
    "additional person",
    "additional individual",
    "additional household member",
    "additional family member",
    "up to",
    "a maximum",
    "maximum of",
    "not to exceed",
    "at least",
)
_EN_DEFAULT: Final = (
    "not eligible",
    "is ineligible",
    "are ineligible",
    "be ineligible",
    "becomes ineligible",
    "ineligible for",
    "no benefits shall be issued",
    "no benefit shall be issued",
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
    "no benefit",
    "no benefits",
    "no credit",
    "no deduction",
    "no exemption",
    "no payment",
    "no allowance",
    "shall not be allowed",
    "not be allowed",
    "is not allowed",
    "are not allowed",
    "disallowed",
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
    # A restriction of the benefit to the gated population states, by its
    # contrapositive, that everyone else gets none: 7 USC 2014(a)
    # "Participation in the supplemental nutrition assistance program shall
    # be limited to those households whose incomes ..." supports
    # `if snap_eligible: allotment else: 0`.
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
        CONSTRUCT_CONSTANT_CAP: _EN_UPPER_BOUND,
        CONSTRUCT_LESSER_OF: _EN_UPPER_BOUND,
        CONSTRUCT_CONSTANT_FLOOR: _EN_LOWER_BOUND,
        CONSTRUCT_GREATER_OF: _EN_LOWER_BOUND,
        CONSTRUCT_INDEX_CLAMP: _EN_INDEX_CLAMP,
        CONSTRUCT_ELSE_DEFAULT: _EN_DEFAULT,
        CONSTRUCT_MATCH_DEFAULT: _EN_DEFAULT,
    },
}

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


def stating_phrase(construct: str, excerpts: Iterable[str]) -> str | None:
    """The first allow-listed phrase of ``construct`` in any excerpt."""
    texts = [_normalized_wording(excerpt) for excerpt in excerpts]
    for lists in _PHRASE_PATTERNS.values():
        for phrase, pattern in lists.get(construct, ()):
            if any(pattern.search(text) for text in texts):
                return phrase
    return None


# --------------------------------------------------------------------------
# Excerpts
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


@dataclass(frozen=True)
class _Excerpt:
    citation_path: str
    text: str
    verbatim: bool
    formula_anchored: bool
    import_only: bool = False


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
        anchored = _FORMULA_PATH.match(path) is not None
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
            verbatim = (
                True
                if source_texts is None
                else resolved is not None
                and excerpt_is_verbatim(source_text=resolved, excerpt=text)
            )
            excerpts.append(_Excerpt(citation_path, text, verbatim, anchored))
    return tuple(excerpts), path_only, imports


def _quote(text: str, limit: int = 160) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "…"


def _examined(excerpts: Iterable[_Excerpt]) -> str:
    quoted = [f'"{_quote(item.text)}"' for item in excerpts]
    return "; ".join(quoted) if quoted else "none"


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
    bound, and then a non-empty excerpt is not tested for being verbatim (as
    ``proof:source-evidence/not-found`` is not run either). The module's
    unit is ``module.source_verification.corpus_citation_path`` unless
    ``module_citation_path`` is given.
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
    constant_names = frozenset(
        str(rule.get("name"))
        for rule in rules
        if isinstance(rule, Mapping)
        and str(rule.get("kind") or "").strip() == "parameter"
        and rule.get("name")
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
                source_texts=source_texts,
                constant_names=constant_names,
            )
        )
    return issues


def _rule_issues(
    rule: Mapping[str, Any],
    *,
    name: str,
    unit: str | None,
    source_texts: Mapping[str, str | None] | None,
    constant_names: frozenset[str],
) -> Iterator[ValidationIssue]:
    excerpts, path_only, imports = _rule_excerpts(rule, source_texts=source_texts)
    citation = unit or None
    if rule_is_derived(rule):
        supporting = [
            item
            for item in excerpts
            if item.formula_anchored
            and item.verbatim
            and _citation_in_unit(item.citation_path, unit)
        ]
        if not supporting:
            formulas = _rule_formulas(rule)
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
                unanchored = [item for item in excerpts if not item.formula_anchored]
                if outside:
                    reasons.append(f"{len(outside)} excerpt(s) cite another unit")
                if not_verbatim:
                    reasons.append(f"{len(not_verbatim)} excerpt(s) not verbatim")
                if unanchored:
                    reasons.append(
                        f"{len(unanchored)} excerpt(s) not on a versions[i].formula path"
                    )
            if imports:
                reasons.append(f"{imports} import atom(s), which support only imports")
            shape = "alias of one name" if alias else "derived rule"
            yield ValidationIssue(
                f"[proof:source-evidence/excerpt-required] Rule `{name}` "
                f"({shape}) has no verbatim excerpt of `{unit or '<no unit>'}` "
                f"on its formula path: {'; '.join(reasons) or 'none qualifies'}. "
                f"Excerpts examined: {_examined(excerpts)}. "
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
                evidence=_examined(excerpts),
            )
    formulas = _rule_formulas(rule)
    if not formulas:
        return
    stating = [item.text for item in excerpts if item.verbatim]
    seen: set[tuple[str, str]] = set()
    for _version, formula in formulas:
        parts = formula_parts(formula)
        for construct in floor_constructs(parts, constant_names):
            key = (construct.kind, construct.text)
            if key in seen:
                continue
            seen.add(key)
            if stating_phrase(construct.kind, stating) is not None:
                continue
            yield ValidationIssue(
                f"[proof:operator-support/floor-unstated] Rule `{name}` has a "
                f"{construct.kind} `{_quote(construct.text, 120)}` that no "
                f"excerpt of its source atoms states. Excerpts examined: "
                f"{_examined(item for item in excerpts if item.verbatim)}. "
                "Quote the sentence that states the bound, or remove it.",
                check=CHECK_FLOOR_UNSTATED,
                subject=IssueSubject(citation=citation, rule=name),
                expected=f"an excerpt stating the {construct.kind}",
                found=construct.text[:400],
                evidence=_examined(item for item in excerpts if item.verbatim),
            )
        for construct in default_constructs(parts):
            key = (construct.kind, construct.text)
            if key in seen:
                continue
            seen.add(key)
            if stating_phrase(construct.kind, stating) is not None:
                continue
            yield ValidationIssue(
                f"[proof:operator-support/default-unstated] Rule `{name}` "
                f"falls back to `{construct.text}` and no excerpt of its "
                f"source atoms states that outcome. Excerpts examined: "
                f"{_examined(item for item in excerpts if item.verbatim)}. "
                "Quote the sentence that states it or that restricts the "
                "amount to the condition's population (it may cite another "
                "unit); if no sentence does, do not write the conditional "
                "(encode the stated amount and the condition as separate "
                "rules).",
                check=CHECK_DEFAULT_UNSTATED,
                subject=IssueSubject(citation=citation, rule=name),
                expected="an excerpt stating the zero or negative outcome",
                found=construct.text[:400],
                evidence=_examined(item for item in excerpts if item.verbatim),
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
