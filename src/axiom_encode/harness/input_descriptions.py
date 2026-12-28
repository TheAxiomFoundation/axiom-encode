"""Whether each fact that a new file asks for says what it means.

Somebody who enters a fact sees its name and, where a tool shows it, the
``description`` of its entry in the document-root ``inputs`` list. A name alone
leaves open what counts, whose fact it is and for which day.

:func:`find_input_description_issues` refuses a fact of a new file without a
description. It runs where ``encode`` judges what it is about to hand over, first on
the draft and with ``--apply`` once more on the final files before they are signed. A
file that stands in the checkout already gets the same findings as a report.

Facts of the file are the entries of its list and the inputs that the compiled
file reads under the file's own name. An input that only an imported file reads is
that file's fact. Whether a description is right is for a reader to say.

A fact that a formula compares with a word (``cost_kind == "rent"``) has further
``choices``: each word that the file or its tests use, with what belongs under it.
The rules engine doesn't read them.
"""

from __future__ import annotations

import ast
import functools
import logging
import re
import textwrap
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any, TypeVar

import yaml

from axiom_encode.checks import (
    Check,
    IssueSubject,
    ValidationIssue,
    advisory_log_line,
    declare_check,
    partition_by_enforcement,
)

from .source_completeness import (
    _first_formula_branch_node,
    _formula_with_body,
    _parse_formula_expression,
)

logger = logging.getLogger(__name__)

_SITE = "axiom_encode/harness/input_descriptions.py:find_input_description_issues"

CHECK_MISSING = declare_check(
    "rulespec:input-description/missing",
    title="A fact has no description",
    requires=(
        "Each fact that a new file asks for has an entry in the document-root "
        "`inputs` list with a `description` in words."
    ),
    why=(
        "Whoever enters the fact doesn't see the page. A name alone leaves open "
        "what counts, whose fact it is and for which day."
    ),
    fix=(
        "Write a `description` for each fact that the message names: what counts, "
        "whose fact it is, and for which day or month where that matters. Send each "
        "entry whole, with its `entity`, `dtype` and `period`."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_CHOICES = declare_check(
    "rulespec:input-choices/missing",
    title="A word that a fact can have isn't explained",
    requires=(
        "A fact that a formula compares with a word has `choices`: a list with "
        "`value` and `label` for each word that a formula of the file or its tests "
        "use."
    ),
    why=(
        "Whoever enters the fact has to choose one of the words and doesn't see the "
        "page that says what belongs under each."
    ),
    fix=(
        "Give the fact's entry in `inputs` the `choices` that the message asks for. "
        "`value` is the word itself, `label` says what belongs under it. Send the "
        "entry whole."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)
CHECK_LOOK_AGAIN = declare_check(
    "rulespec:input-description/look-again",
    title="The list of facts needs a look",
    requires=(
        "A description says more than the name, a label more than its word, and "
        "each listed fact and each choice is used."
    ),
    why="Words that only repeat the name don't help whoever enters the fact.",
    fix="Say in the description what the name leaves open, or take the fact out.",
    cause="encoder_output",
    gate="ci",
    site=_SITE,
    enforcement="advisory",
)


#: False outside ``encode``: no other caller gets the check.
_ON: ContextVar[bool] = ContextVar("axiom_encode_input_descriptions", default=False)
_T = TypeVar("_T")


def checked_for_descriptions(run: Callable[..., _T]) -> Callable[..., _T]:
    """``run`` with the check on, for one try of ``encode``."""

    @functools.wraps(run)
    def checked(*args: Any, **kwargs: Any) -> _T:
        token = _ON.set(True)
        try:
            return run(*args, **kwargs)
        finally:
            _ON.reset(token)

    return checked


def check_is_on() -> bool:
    return _ON.get()


def _load(content: str) -> dict[Any, Any]:
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError, RecursionError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _rules(payload: Mapping[Any, Any]) -> list[dict[Any, Any]]:
    rules = payload.get("rules")
    return [r for r in rules if isinstance(r, dict)] if isinstance(rules, list) else []


def listed_facts(payload: Mapping[Any, Any]) -> list[tuple[str, Mapping[Any, Any]]]:
    """Name and entry of each listed input, from the list or the mapping form."""
    block = payload.get("inputs")
    if isinstance(block, dict):
        pairs: Iterable[tuple[Any, Any]] = block.items()
    elif isinstance(block, list):
        pairs = [(e.get("name"), e) for e in block if isinstance(e, dict)]
    else:
        return []
    return [
        (name, entry if isinstance(entry, dict) else {})
        for name, entry in pairs
        if isinstance(name, str) and name
    ]


def _description(entry: Mapping[Any, Any]) -> str:
    text = entry.get("description")
    return text.strip() if isinstance(text, str) else ""


def _read_facts(
    compiled: Mapping[str, Any], module: str, payload: Mapping[Any, Any]
) -> tuple[dict[str, set[str]], set[str]] | None:
    """The inputs that the compiled file reads: its own with all their request
    names, and those of others alone.

    ``compiled`` is the compile step's ``details``. None without a readable catalog,
    as after a failed compile. The catalog also holds each ``indexed_by`` of a table,
    which can name a rule; ``rule_names`` are those of the whole compiled program,
    imports included.
    """
    catalog = compiled.get("input_catalog")
    if not isinstance(catalog, list):
        return None
    rules = {rule.get("name") for rule in _rules(payload)}
    rules.update(compiled.get("rule_names") or ())
    own: dict[str, set[str]] = {}
    others: set[str] = set()
    for entry in catalog:
        slot = entry.get("slot") if isinstance(entry, dict) else None
        names = entry.get("request_names") if isinstance(entry, dict) else None
        if not isinstance(slot, str) or not isinstance(names, list):
            return None
        if slot in rules:
            continue
        if f"{module}#input.{slot}" in names:
            own[slot] = {name for name in names if isinstance(name, str)}
        else:
            others.add(slot)
    return own, others


_SMALL_WORDS = frozenset(
    "a an and any are as at by does each for has have if in is it its no not of on "
    "one or that the their there these this to was whether which who whose with "
    "yes".split()
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _SMALL_WORDS


def _repeats_the_name(name: str, description: str) -> bool:
    return _words(description) <= _words(name)


def _parsed(text: str) -> ast.expr | None:
    # The parser reads Python's grammar, which knows more warnings than RuleSpec.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _parse_formula_expression(text)


def _word(node: ast.AST | None) -> str | None:
    is_text = isinstance(node, ast.Constant) and isinstance(node.value, str)
    return node.value if is_text else None


def _comparisons_in(formula: str) -> Iterator[tuple[str, str]]:
    """Each name that a formula compares with a word, and the word.

    A comparison is ``==`` or ``!=``, either way round, or an arm of ``match name:``.
    """
    todo = [formula]
    while todo:
        text = textwrap.dedent(todo.pop()).strip()
        node = _first_formula_branch_node(text) if text else None
        if node is not None:
            todo += (*node.selectors, *node.choices)
            # The rest of the expression, with a number in the branch's place.
            if text[: node.start].strip() or text[node.end :].strip():
                todo.append(_formula_with_body(text, node, "0"))
            subject = _parsed(node.selectors[0]) if node.kind == "match" else None
            if isinstance(subject, ast.Name):
                for pattern in node.patterns:
                    if (word := _word(_parsed(pattern))) is not None:
                        yield subject.id, word
            continue
        for part in ast.walk(_parsed(text) or ast.Pass()):
            if not isinstance(part, ast.Compare):
                continue
            sides = [part.left, *part.comparators]
            for operator, left, right in zip(part.ops, sides, sides[1:], strict=False):
                if not isinstance(operator, (ast.Eq, ast.NotEq)):
                    continue
                for name, other in ((left, right), (right, left)):
                    if (
                        isinstance(name, ast.Name)
                        and (word := _word(other)) is not None
                    ):
                        yield name.id, word


def _compared_words(payload: Mapping[Any, Any]) -> dict[str, list[str]]:
    """Each name that a formula of the file compares with a word, and the words."""
    found: dict[str, dict[str, None]] = {}
    for rule in _rules(payload):
        versions = rule.get("versions")
        texts = [rule.get("formula")]
        texts += [
            version.get("formula")
            for version in (versions if isinstance(versions, list) else ())
            if isinstance(version, dict)
        ]
        for text in texts:
            if isinstance(text, str) and ('"' in text or "'" in text):
                for name, word in _comparisons_in(text):
                    found.setdefault(name, {})[word] = None
    return {name: list(words) for name, words in found.items()}


def _tested_words(tests: str | None, request_names: Iterable[str]) -> list[str]:
    """The words that the companion tests give to one input, by any of its names."""
    wanted = set(request_names)
    try:
        todo = [yaml.safe_load(tests or "")]
    except (yaml.YAMLError, ValueError, RecursionError):
        return []
    words: dict[str, None] = {}
    seen: set[int] = set()
    while todo:
        node = todo.pop()
        if not isinstance(node, (dict, list)) or id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            for name in wanted & node.keys():
                if isinstance(node[name], str):
                    words[node[name]] = None
        todo.extend(node.values() if isinstance(node, dict) else node)
    return sorted(words)


def _choices(entry: Mapping[Any, Any]) -> dict[str, str] | None:
    """Word and label of each choice; None without a list in the right form."""
    listed = entry.get("choices")
    if not isinstance(listed, list) or not listed:
        return None
    choices: dict[str, str] = {}
    for item in listed:
        if (
            not isinstance(item, dict)
            or set(item) != {"value", "label"}
            or not all(isinstance(text, str) and text.strip() for text in item.values())
            or item["value"] in choices
        ):
            return None
        choices[item["value"]] = item["label"]
    return choices


def _choice_findings(
    payload: Mapping[Any, Any],
    entries: Mapping[str, Mapping[Any, Any]],
    facts: Mapping[str, Iterable[str]],
    *,
    tests: str | None,
) -> tuple[list[str], list[str]]:
    """What is missing, and what needs a look, each as a sentence.

    ``facts`` holds the request names of each fact.
    """
    compared = _compared_words(payload)
    missing: list[str] = []
    look: list[str] = []
    for name, request_names in facts.items():
        choices = _choices(entries.get(name, {}))
        if name not in compared and choices is None:
            continue
        tested = _tested_words(tests, request_names)
        used = list(dict.fromkeys([*compared.get(name, ()), *tested]))
        if choices is None:
            missing.append(
                f"A formula compares `{name[:120]}` with a word. Give its entry "
                "`choices`, a list of exactly `value` and `label`, both texts and no "
                f"value twice. The words in use: {_quoted(used)}."
            )
            continue
        left_out = [word for word in used if word not in choices]
        if left_out and name in compared:
            missing.append(
                f"The `choices` of `{name[:120]}` leave out {_quoted(left_out)}, which "
                "a formula or a test uses."
            )
        if extra := [word for word in choices if word not in used]:
            look.append(
                f"No formula and no test uses these choices of `{name[:120]}`: "
                f"{_quoted(extra)}."
            )
        if bare := [w for w, label in choices.items() if _repeats_the_name(w, label)]:
            look.append(
                f"These labels of `{name[:120]}` only repeat the word: {_quoted(bare)}."
            )
    return missing, look


def _quoted(words: Iterable[str]) -> str:
    return ", ".join(repr(word[:120]) for word in words)


def _shown(names: Iterable[str]) -> str:
    return ", ".join(f"`{name[:120]}`" for name in names)


def _input_issue(
    check: Check,
    text: str,
    module_path: str | None,
    category: str = CHECK_MISSING.category,
) -> ValidationIssue:
    return ValidationIssue(
        f"[{category}] {text}",
        check=check,
        subject=IssueSubject(module=module_path, field="inputs"),
    )


def find_input_description_issues(
    content: str,
    *,
    module: str,
    compiled: Mapping[str, Any],
    tests: str | None = None,
    module_path: str | None = None,
    new_file: bool = True,
) -> list[ValidationIssue]:
    """The findings on the facts of a file.

    ``module`` is the file's own name (``us-xx:policies/…``) and ``compiled`` the
    ``details`` of its compile step. Without a catalog there, only the entries of the
    list are looked at. ``tests`` is the text of the companion tests. All findings on a
    file that isn't new are reports.
    """
    payload = _load(content)
    head = payload.get("module")
    if isinstance(head, dict) and head.get("kind") == "composition":
        return []
    entries = listed_facts(payload)
    read = _read_facts(compiled, module, payload)
    own, others = read if read is not None else ({}, set())
    foreign = others - own.keys()
    missing = list(
        dict.fromkeys(
            name
            for name, entry in entries
            if name not in foreign and not _description(entry)
        )
    )
    unlisted = sorted(own.keys() - {name for name, _entry in entries})
    issues = []
    if missing or unlisted:
        parts = []
        if missing:
            parts.append(f"These facts have no description: {_shown(missing)}.")
        if unlisted:
            parts.append(
                f"The rules read these facts, but `inputs` doesn't list them: "
                f"{_shown(unlisted)}. Give each one an entry with `name`, `entity`, "
                "`dtype`, `period` and `description`."
            )
        parts.append(
            "A `description` says what counts, whose fact it is, and for which day "
            "or month where that matters. Whoever enters the fact doesn't see the "
            "page."
        )
        issues.append(
            _input_issue(
                CHECK_MISSING if new_file else CHECK_LOOK_AGAIN,
                " ".join(parts),
                module_path,
            )
        )
    repeated = [
        name
        for name, entry in entries
        if name not in foreign
        and (text := _description(entry))
        and _repeats_the_name(name, text)
    ]
    local = [name for name, _entry in entries if name not in foreign]
    unexplained, look = _choice_findings(
        payload,
        dict(entries),
        {
            name: own.get(name, {f"{module}#input.{name}"})
            for name in dict.fromkeys([*local, *unlisted])
        },
        tests=tests,
    )
    if unexplained:
        issues.append(
            _input_issue(
                CHECK_CHOICES if new_file else CHECK_LOOK_AGAIN,
                " ".join(unexplained),
                module_path,
                CHECK_CHOICES.category,
            )
        )
    issues.extend(
        _input_issue(CHECK_LOOK_AGAIN, text, module_path, CHECK_CHOICES.category)
        for text in look
    )
    if repeated:
        issues.append(
            _input_issue(
                CHECK_LOOK_AGAIN,
                f"These descriptions only repeat the name: {_shown(repeated)}.",
                module_path,
            )
        )
    unused = (
        [] if read is None else [name for name, _entry in entries if name not in own]
    )
    if unused:
        issues.append(
            _input_issue(
                CHECK_LOOK_AGAIN,
                f"No rule of this file reads these listed facts: {_shown(unused)}.",
                module_path,
            )
        )
    return issues


def add_to_ci_result(
    ci_result: Any, issues: Iterable[ValidationIssue], *, unit: str | None
) -> None:
    """Put findings into the CI step's result, as that step does with its own."""
    blocking, reports = partition_by_enforcement(issues)
    for report in reports:
        if (line := advisory_log_line(report, unit=unit)) is not None:
            logger.warning("%s", line)
    ci_result.advisory_issues.extend(reports)
    if blocking:
        ci_result.passed = False
        ci_result.issues.extend(blocking)
        ci_result.error = ci_result.error or blocking[0]
