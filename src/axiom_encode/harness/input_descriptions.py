"""Whether each fact that a new file asks for says what it means.

Somebody who enters a fact sees its name and, where a tool shows it, the
``description`` of its entry in the document-root ``inputs`` list. A name alone
leaves open what counts, whose fact it is and for which day.

:func:`find_input_description_issues` refuses a fact of the file without a
description. It runs where ``encode`` judges its own draft for a path at which no
file stands yet (:func:`checked_for_descriptions`), and nowhere else. A run that
starts from an earlier candidate, made when nobody asked for descriptions, gets
the finding as a report.

Facts of the file are the entries of its list and the inputs that the compiled
file reads under the file's own name. An input that only an imported file reads is
that file's fact. Whether a description is right is for a reader to say.

A fact that a formula compares with a word (``cost_kind == "rent"``) has further
``choices``: each word that the file or its tests use, with what belongs under it.
The rules engine doesn't read them.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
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

from .source_completeness import _rulespec_formula_tokens, _rulespec_string_token_value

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


@dataclass(frozen=True)
class _Run:
    """One ``encode`` run: the earlier candidate that it starts from, if any."""

    candidate: str | None = None
    #: The findings on that candidate.
    findings: tuple[str, ...] = ()

    def asked_for(self, check: Check) -> bool:
        return any(f"[{check.category}]" in text for text in self.findings)


#: None outside ``encode``: no other caller gets the check.
_RUN: ContextVar[_Run | None] = ContextVar(
    "axiom_encode_input_descriptions", default=None
)
_T = TypeVar("_T")


def checked_for_descriptions(
    run: Callable[..., _T],
    *,
    candidate: str | None = None,
    candidate_findings: Sequence[str] = (),
) -> Callable[..., _T]:
    """``run`` with the check on, for one try of ``encode``.

    ``candidate`` is the RuleSpec of the earlier candidate from which the whole
    command starts, not that of an earlier try of the same command.
    """
    findings = tuple(str(text) for text in candidate_findings)

    @functools.wraps(run)
    def checked(*args: Any, **kwargs: Any) -> _T:
        token = _RUN.set(_Run(candidate, findings))
        try:
            return run(*args, **kwargs)
        finally:
            _RUN.reset(token)

    return checked


def check_is_on() -> bool:
    return _RUN.get() is not None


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
    catalog: Any, module: str, payload: Mapping[Any, Any]
) -> tuple[set[str], set[str]] | None:
    """The inputs that the compiled file reads: its own, and those of others.

    None without a readable catalog, as after a failed compile. The catalog also
    holds each ``indexed_by`` of a table, which can name a rule. A local rule is
    left out here; with imports, an unlisted one may be an imported rule and is
    left out too.
    """
    if not isinstance(catalog, list):
        return None
    listed = {name for name, _entry in listed_facts(payload)}
    rules = _rules(payload)
    unsure = {rule.get("name") for rule in rules}
    if payload.get("imports"):
        unsure |= {rule.get("indexed_by") for rule in rules} - listed
    own: set[str] = set()
    others: set[str] = set()
    for entry in catalog:
        slot = entry.get("slot") if isinstance(entry, dict) else None
        names = entry.get("request_names") if isinstance(entry, dict) else None
        if not isinstance(slot, str) or not isinstance(names, list):
            return None
        if slot in unsure:
            continue
        (own if f"{module}#input.{slot}" in names else others).add(slot)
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


def _came_without(run: _Run, missing: Sequence[str]) -> bool:
    """Whether the earlier candidate already had such a fact, unasked."""
    if run.candidate is None or run.asked_for(CHECK_MISSING):
        return False
    payload = _load(run.candidate)
    listed = listed_facts(payload)
    if any(not _description(entry) for _name, entry in listed):
        return True
    names = {name for name, _entry in listed}
    return any(
        name not in names and re.search(rf"\b{re.escape(name)}\b", run.candidate)
        for name in missing
    )


def _compared_words(payload: Mapping[Any, Any]) -> dict[str, list[str]]:
    """Each name that a formula of the file compares with a word, and the words.

    Read from ``name == "word"``, ``!=``, the same the other way round, and the arms
    of a formula's only ``match name:``.
    """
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
            tokens = _rulespec_formula_tokens(text) if isinstance(text, str) else None
            pairs = [(kind, value) for kind, value, _start, _end in tokens or ()]
            kinds = [kind for kind, _value in pairs]
            for index, (kind, value) in enumerate(pairs):
                if kind != "STRING":
                    continue
                name = None
                if kinds[max(0, index - 2) : index] in (
                    ["IDENT", "EQ"],
                    ["IDENT", "NE"],
                ):
                    name = pairs[index - 2][1]
                elif kinds[index + 1 : index + 3] in (["EQ", "IDENT"], ["NE", "IDENT"]):
                    name = pairs[index + 2][1]
                elif (
                    kinds[index + 1 : index + 2] == ["ARROW"]
                    and kinds.count("MATCH") == 1
                ):
                    start = kinds.index("MATCH")
                    if kinds[start + 1 : start + 3] == ["IDENT", "COLON"]:
                        name = pairs[start + 1][1]
                if name is not None:
                    word = _rulespec_string_token_value(value)
                    found.setdefault(name, {})[word] = None
    return {name: list(words) for name, words in found.items()}


def _has_no_choices(candidate: str) -> bool:
    """Whether the earlier candidate compares a fact with a word, without choices."""
    payload = _load(candidate)
    entries = dict(listed_facts(payload))
    rules = {rule.get("name") for rule in _rules(payload)}
    return any(
        name not in rules and "choices" not in entries.get(name, {})
        for name in _compared_words(payload)
    )


def _tested_words(tests: str | None, request_name: str) -> list[str]:
    """The words that the companion tests give to one input."""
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
        if isinstance(node, dict) and isinstance(node.get(request_name), str):
            words[node[request_name]] = None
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
    facts: Iterable[str],
    *,
    module: str,
    tests: str | None,
) -> tuple[list[str], list[str]]:
    """What is missing, and what needs a look, each as a sentence."""
    compared = _compared_words(payload)
    missing: list[str] = []
    look: list[str] = []
    for name in facts:
        if name not in compared:
            continue
        tested = _tested_words(tests, f"{module}#input.{name}")
        used = list(dict.fromkeys([*compared[name], *tested]))
        choices = _choices(entries.get(name, {}))
        if choices is None:
            missing.append(
                f"A formula compares `{name[:120]}` with a word. Give its entry "
                "`choices`, a list of exactly `value` and `label`, both texts and no "
                f"value twice. The words in use: {_quoted(used)}."
            )
            continue
        if left_out := [word for word in used if word not in choices]:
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


def find_input_description_issues(
    content: str,
    *,
    module: str,
    catalog: Any = None,
    tests: str | None = None,
    module_path: str | None = None,
) -> list[ValidationIssue]:
    """The findings on the facts of a new file; empty while the check is off.

    ``module`` is the file's own name (``us-xx:policies/…``) and ``catalog`` the
    ``input_catalog`` of the compiled file. Without one, only the entries of the
    list are looked at. ``tests`` is the text of the companion tests.
    """
    run = _RUN.get()
    payload = _load(content)
    head = payload.get("module")
    if run is None or (isinstance(head, dict) and head.get("kind") == "composition"):
        return []
    entries = listed_facts(payload)
    read = _read_facts(catalog, module, payload)
    own, others = read if read is not None else (set(), set())
    foreign = others - own
    missing = list(
        dict.fromkeys(
            name
            for name, entry in entries
            if name not in foreign and not _description(entry)
        )
    )
    unlisted = sorted(own - {name for name, _entry in entries})

    def issue(
        check: Check, text: str, category: str = CHECK_MISSING.category
    ) -> ValidationIssue:
        return ValidationIssue(
            f"[{category}] {text}",
            check=check,
            subject=IssueSubject(module=module_path, field="inputs"),
        )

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
        came = _came_without(run, [*missing, *unlisted])
        issues.append(
            issue(CHECK_LOOK_AGAIN if came else CHECK_MISSING, " ".join(parts))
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
        dict.fromkeys([*local, *unlisted]),
        module=module,
        tests=tests,
    )
    if unexplained:
        came = (
            run.candidate is not None
            and not run.asked_for(CHECK_CHOICES)
            and _has_no_choices(run.candidate)
        )
        issues.append(
            issue(
                CHECK_LOOK_AGAIN if came else CHECK_CHOICES,
                " ".join(unexplained),
                CHECK_CHOICES.category,
            )
        )
    issues.extend(
        issue(CHECK_LOOK_AGAIN, text, CHECK_CHOICES.category) for text in look
    )
    if repeated:
        issues.append(
            issue(
                CHECK_LOOK_AGAIN,
                f"These descriptions only repeat the name: {_shown(repeated)}.",
            )
        )
    unused = (
        [] if read is None else [name for name, _entry in entries if name not in own]
    )
    if unused:
        issues.append(
            issue(
                CHECK_LOOK_AGAIN,
                f"No rule of this file reads these listed facts: {_shown(unused)}.",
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
