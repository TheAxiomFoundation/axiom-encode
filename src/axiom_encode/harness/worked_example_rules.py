"""Checks for a worked example that is encoded as a rule.

A manual often shows a rule at work on one case: a sample person, a wage stub,
two account balances and the result. Those numbers belong to the case. A module
that turns them into a derived output states a rule that the source does not
state, and its own companion tests pass because they assert the same numbers.

Two checks read the module alone (names and formula references; no source
text), so the same module gives the same findings everywhere.

``complete-source-unit:worked-example/example-named-output`` (blocking)
    A rule whose own name marks a worked example or a sample person, unless it
    is a parameter that states one value, or a rule whose formula reads a name
    that does. The name shape is exact, see :func:`name_marks_worked_example`.
    A parameter with such a name that no formula reads is not a finding: numeric recall asks for a named scalar for
    every number of the source, also for the numbers of an example, and that
    parameter is how a module keeps such a number out of its rules.

``complete-source-unit:worked-example/computed-from-constants`` (advisory)
    A derived amount whose formula combines stated numbers and depends on no
    input, import, relation or period. This is the shape of an example with
    neutral names, and also the shape of a legitimate fixed standard (a
    threshold that the law states as half of another one). The structure cannot
    tell them apart, so the finding goes to the reviewer and does not refuse.

Not seen by either check, by design: an example under neutral names that has
one input, that renames one stated number (an alias), that is a Judgment, or
that reads its numbers from a parameter table or an import. The reviewer
instruction and the source text are the control for those.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

_SITE = "axiom_encode/harness/worked_example_rules.py:worked_example_issues"

CHECK_EXAMPLE_NAMED_OUTPUT = declare_check(
    "complete-source-unit:worked-example/example-named-output",
    title="Worked example or sample person encoded as a rule",
    requires=(
        "Only a parameter that states one value is named for a worked "
        "example or a sample person, and no formula reads a rule or input "
        "with such a name."
    ),
    why=(
        "A worked example applies a rule to one case. A derived output for "
        "that case returns the example's own result for every household, and "
        "companion tests that assert the same numbers pass."
    ),
    fix=(
        "Remove the output that restates the example. If the source unit "
        "states a rule or a method of computation (also inside the example, "
        "such as a bill divided by its interval), encode that as a general "
        "rule: document-root `inputs` for the facts that the example fixes, "
        "and names that do not mark an example. Keep a number that only the "
        "example states as a parameter with an `example_` name that no "
        "formula reads; do not move it to a parameter with another name. If "
        "the unit states no rule and no computation, derive nothing: keep "
        "only those parameters, or defer the unit as illustrative "
        "(`module.status: deferred`, `rules: []`) when it states no number."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)

CHECK_COMPUTED_FROM_CONSTANTS = declare_check(
    "complete-source-unit:worked-example/computed-from-constants",
    title="Derived amount is computed from stated numbers only",
    requires=(
        "A derived amount that combines numbers depends on at least one "
        "input, import, relation or period, unless the source itself fixes "
        "the amount from fixed standards."
    ),
    why=(
        "A formula over stated numbers alone returns one amount for every "
        "household. That is right for a fixed standard, and wrong when the "
        "numbers are the facts of one worked example."
    ),
    fix=(
        "If the numbers are the facts of an example, replace them by "
        "document-root `inputs` and keep the general rule, or remove the "
        "output when the unit states no general rule. If the source fixes "
        "the amount from fixed standards, keep it."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
    # Advisory: measured on the landed modules, this shape is mostly a
    # legitimate fixed standard, and no rule over the module alone separates
    # the two. The reviewer has the source text and decides.
    enforcement="advisory",
)

_EXAMPLE_TOKEN = re.compile(r"example\d*")
_HONORIFIC_TOKENS = frozenset({"mr", "mrs", "ms"})
_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_NUMBER_LITERAL = re.compile(r"(?:\d[\d_,]*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
_BARE_REFERENCE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\[\]]*\])?")
# A one-letter part after `ms`, `mr` or `mrs` is a form or entity letter, not
# a person, before one of these parts or a number (`ms_s_corporation_...`,
# `ms_w_2_...`, `ms_k_12_...`, `ms_e_and_t_...`).
_LETTER_IS_NOT_A_PERSON_BEFORE = frozenset({"and", "corp", "corporation"})
# Words of the formula language that name no rule and no input. A word that
# is not listed is read as an input, so a missing entry can only silence the
# advisory check; it cannot make a finding.
_FORMULA_WORDS = frozenset(
    {
        "abs",
        "all",
        "and",
        "any",
        "ceil",
        "count",
        "count_where",
        "elif",
        "else",
        "false",
        "floor",
        "holds",
        "if",
        "in",
        "len",
        "match",
        "max",
        "min",
        "none",
        "not",
        "not_holds",
        "null",
        "or",
        "round",
        "sum",
        "sum_where",
        "true",
    }
)
_AMOUNT_DTYPES = frozenset({"Count", "Decimal", "Integer", "Money", "Rate"})


def name_marks_worked_example(
    name: str, dtype: str = "", *, jurisdiction: str = ""
) -> bool:
    """Return whether a rule or input name marks an example or a sample person.

    The name is split at underscores and compared without case. It is marked
    when

    - its first part is ``example``, alone or with digits (``example_rent``,
      ``example2_rent``);
    - a part ``mr``, ``mrs`` or ``ms`` is followed by a part of exactly one
      letter (``ms_j_...``, as in "Ms. J"), unless a number or one of
      ``and``, ``corp``, ``corporation`` follows the letter (``ms_w_2_...``,
      ``ms_w_2g_...``, ``ms_s_corporation_...``); a jurisdiction prefix such
      as ``ms_snap_...`` is not marked, and in a unit of ``jurisdiction``
      ``us-ms`` the part ``ms`` is the prefix and never a title; or
    - a later part is ``example`` (with or without digits) and ``dtype`` is an
      amount type (``stated_example_gross_income``, Money).

    The last shape is limited to amounts because the landed modules use it in
    Judgment rules for a member of a list that the law gives as examples
    (``..._verification_example_present``). The plural ``examples`` is never
    a mark for the same reason (``notice_gives_document_examples``).
    """

    parts = name.lower().split("_")
    for index, part in enumerate(parts):
        if _EXAMPLE_TOKEN.fullmatch(part) and (index == 0 or dtype in _AMOUNT_DTYPES):
            return True
        if (
            part in _HONORIFIC_TOKENS
            and not (part == "ms" and jurisdiction == "us-ms")
            and index + 1 < len(parts)
            and len(parts[index + 1]) == 1
            and parts[index + 1].isalpha()
        ):
            after = parts[index + 2] if index + 2 < len(parts) else ""
            if not (after[:1].isdigit() or after in _LETTER_IS_NOT_A_PERSON_BEFORE):
                return True
    return False


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _formulas(rule: Mapping[str, Any]) -> list[str] | None:
    """Return the formula of every version, or None when one cannot be read."""

    versions = rule.get("versions")
    if not isinstance(versions, list) or not versions:
        return None
    formulas: list[str] = []
    for version in versions:
        if not isinstance(version, Mapping):
            return None
        formula = version.get("formula")
        if isinstance(formula, bool) or not isinstance(formula, (str, int, float)):
            return None
        formulas.append(str(formula))
    return formulas


def _code(formula: str) -> str:
    """Return a formula with each string literal as ``""`` and no comment."""

    out: list[str] = []
    quote = ""
    index = 0
    while index < len(formula):
        char = formula[index]
        if quote:
            if char == "\\":
                index += 1
            elif char == quote:
                quote = ""
        elif char in {"'", '"'}:
            quote = char
            out.append('""')
        elif char == "#":
            end = formula.find("\n", index)
            index = len(formula) if end < 0 else end
            continue
        else:
            out.append(char)
        index += 1
    return "".join(out)


def _formula_names(formula: str) -> set[str]:
    return {
        name
        for name in _IDENTIFIER.findall(_code(formula))
        if name.lower() not in _FORMULA_WORDS
    }


def _version_names(rule: Mapping[str, Any]) -> set[str]:
    """Return every name that any version formula of the rule reads."""

    names: set[str] = set()
    versions = rule.get("versions")
    for version in versions if isinstance(versions, list) else ():
        formula = version.get("formula") if isinstance(version, Mapping) else None
        if isinstance(formula, str):
            names |= _formula_names(formula)
    return names


def _outer_parentheses_match(text: str) -> bool:
    if not (text.startswith("(") and text.endswith(")")):
        return False
    depth = 0
    for index, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if depth == 0:
            return index == len(text) - 1
    return False


def _is_computation(formula: str) -> bool:
    """Return whether a formula does more than state or rename one value.

    One number, one string or one name is not a computation, also with a sign
    or inside parentheses.
    """

    text = _code(formula).strip()
    while True:
        if text[:1] in {"+", "-"}:
            text = text[1:].strip()
        elif _outer_parentheses_match(text):
            text = text[1:-1].strip()
        else:
            break
    return not (
        text == '""'
        or _NUMBER_LITERAL.fullmatch(text)
        or _BARE_REFERENCE.fullmatch(text)
    )


def _any_version_computes(rule: Mapping[str, Any]) -> bool:
    versions = rule.get("versions")
    for version in versions if isinstance(versions, list) else ():
        formula = version.get("formula") if isinstance(version, Mapping) else None
        if isinstance(formula, str) and _is_computation(formula):
            return True
    return False


def worked_example_issues(
    payload: Mapping[str, Any], *, corpus_citation_path: str
) -> list[ValidationIssue]:
    """Return the worked-example findings of one RuleSpec payload."""

    rules_value = payload.get("rules")
    rules = [
        rule
        for rule in (rules_value if isinstance(rules_value, list) else ())
        if isinstance(rule, Mapping) and str(rule.get("name") or "").strip()
    ]
    by_name: dict[str, Mapping[str, Any]] = {}
    duplicated: set[str] = set()
    for rule in rules:
        name = str(rule["name"]).strip()
        if name in by_name:
            duplicated.add(name)
        by_name[name] = rule

    input_dtypes: dict[str, str] = {}
    inputs = payload.get("inputs")
    if isinstance(inputs, Mapping):
        declared = list(inputs.items())
    elif isinstance(inputs, list):
        declared = [
            (item.get("name"), item) for item in inputs if isinstance(item, Mapping)
        ]
    else:
        declared = []
    for input_name, item in declared:
        if isinstance(input_name, str) and isinstance(item, Mapping):
            input_dtypes[input_name.strip()] = _text(item.get("dtype"))

    def marked(name: str) -> bool:
        """Whether a local rule, a declared input or a free name is marked."""

        if name in by_name:
            dtype = "" if name in duplicated else _text(by_name[name].get("dtype"))
        else:
            dtype = input_dtypes.get(name, "")
        return name_marks_worked_example(name, dtype, jurisdiction=jurisdiction)

    jurisdiction = corpus_citation_path.partition("/")[0].lower()
    constant: dict[str, bool] = {}

    reads_cache: dict[str, frozenset[str] | None] = {}

    def reads_of(name: str) -> frozenset[str] | None:
        """Names a local parameter or derived rule reads; None if not readable."""

        if name not in reads_cache:
            rule = by_name.get(name)
            formulas = None
            if (
                rule is not None
                and name not in duplicated
                and _text(rule.get("kind")) in {"derived", "parameter"}
            ):
                formulas = _formulas(rule)
            reads_cache[name] = (
                None
                if formulas is None
                else frozenset(
                    read for formula in formulas for read in _formula_names(formula)
                )
            )
        return reads_cache[name]

    def depends_on_no_input(root: str) -> bool:
        """Whether a local parameter or derived rule reads stated numbers only.

        The walk keeps its own stack, so a long chain of rules cannot exhaust
        the interpreter stack. A rule that reads itself, directly or through
        other rules, is not constant.
        """

        stack = [root]
        open_names: set[str] = set()
        while stack:
            name = stack[-1]
            if name in constant:
                stack.pop()
                continue
            reads = reads_of(name)
            if reads is None:
                constant[name] = False
                stack.pop()
                continue
            open_names.add(name)
            pending = [read for read in reads if read not in constant]
            if any(constant.get(read) is False for read in reads) or any(
                read in open_names for read in pending
            ):
                constant[name] = False
            elif pending:
                stack.extend(sorted(pending))
                continue
            else:
                constant[name] = True
            open_names.discard(name)
            stack.pop()
        return constant[root]

    issues: list[ValidationIssue] = []
    for rule in rules:
        name = str(rule["name"]).strip()
        kind = _text(rule.get("kind"))
        derived = kind == "derived"
        formulas = _formulas(rule)
        # A marked parameter that states one value is how a module keeps a
        # number of an example out of its rules. Every other marked rule
        # is an output for the example.
        states_one_value = kind == "parameter" and not _any_version_computes(rule)
        if marked(name) and not states_one_value:
            issues.append(
                ValidationIssue(
                    "[complete-source-unit:worked-example] Rule "
                    f"`{name}` is named for a worked example or a sample "
                    "person. An example applies a rule to one case; it is not "
                    "a rule of the source. Remove the output, or encode the "
                    "general rule that the source states with inputs for the "
                    "facts of the case. If the rule is already a general rule "
                    "of the source, give it a name that does not mark an "
                    "example.",
                    check=CHECK_EXAMPLE_NAMED_OUTPUT,
                    subject=IssueSubject(citation=corpus_citation_path, rule=name),
                    expected="no output named for an example",
                    found=name,
                )
            )
            continue
        marked_reads = sorted(read for read in _version_names(rule) if marked(read))
        if marked_reads:
            listed = ", ".join(f"`{read}`" for read in marked_reads)
            issues.append(
                ValidationIssue(
                    "[complete-source-unit:worked-example] The formula of rule "
                    f"`{name}` reads {listed}, named for a worked example or a "
                    "sample person. A rule must not compute from the facts of "
                    "one example. Read document-root inputs for those facts "
                    "under names that do not mark an example, or remove the "
                    "rule when the source states no general rule.",
                    check=CHECK_EXAMPLE_NAMED_OUTPUT,
                    subject=IssueSubject(citation=corpus_citation_path, rule=name),
                    expected="no formula reads a name that marks an example",
                    found=", ".join(marked_reads),
                )
            )
            continue
        if not derived or _text(rule.get("dtype")) not in _AMOUNT_DTYPES:
            continue
        if (
            formulas is not None
            and any(_is_computation(formula) for formula in formulas)
            and depends_on_no_input(name)
        ):
            issues.append(
                ValidationIssue(
                    "[complete-source-unit:worked-example] Derived amount "
                    f"`{name}` is computed from stated numbers only: its "
                    "formula reads no input, import, relation or period. "
                    "Examine whether the numbers are the facts of one worked "
                    "example (then the output is not a rule) or fixed "
                    "standards of the source.",
                    check=CHECK_COMPUTED_FROM_CONSTANTS,
                    subject=IssueSubject(citation=corpus_citation_path, rule=name),
                    expected="a formula that reads an input, or a fixed standard",
                    found="stated numbers only",
                )
            )
    return issues
