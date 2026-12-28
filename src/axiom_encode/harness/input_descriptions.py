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
that file's fact. The label of a table (``indexed_by``) is a fact where a formula of
the file reads it. Whether a description is right is for a reader to say.
"""

from __future__ import annotations

import functools
import logging
import re
from collections.abc import Callable, Iterable, Mapping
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
from axiom_encode.program_formula_use import formula_names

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
CHECK_LOOK_AGAIN = declare_check(
    "rulespec:input-description/look-again",
    title="The list of facts needs a look",
    requires=(
        "A description says more than the name, and a rule of the file reads each "
        "listed fact."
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
) -> tuple[set[str], set[str]] | None:
    """The inputs that the compiled file reads: its own and those of others alone.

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
    own: set[str] = set()
    others: set[str] = set()
    for entry in catalog:
        slot = entry.get("slot") if isinstance(entry, dict) else None
        names = entry.get("request_names") if isinstance(entry, dict) else None
        if not isinstance(slot, str) or not isinstance(names, list):
            return None
        if slot not in rules:
            (own if f"{module}#input.{slot}" in names else others).add(slot)
    return own, others


def _labels_alone(payload: Mapping[Any, Any]) -> set[str]:
    """The labels of tables (``indexed_by``) that no formula of the file reads.

    The compiled file lists each label as an input, also where every lookup uses
    another name (``amount_table[people_who_count]``). A formula that doesn't parse
    shows no read.
    """
    labels: set[str] = set()
    read: set[str] = set()
    for rule in _rules(payload):
        keys = rule.get("indexed_by")
        for key in keys if isinstance(keys, list) else [keys]:
            if isinstance(key, str):
                labels.add(key.strip())
        versions = rule.get("versions")
        for version in versions if isinstance(versions, list) else []:
            formula = version.get("formula") if isinstance(version, dict) else None
            if isinstance(formula, str):
                read |= formula_names(formula) or set()
    return labels - read


_SMALL_WORDS = frozenset(
    "a an and any are as at by does each for has have if in is it its no not of on "
    "one or that the their there these this to was whether which who whose with "
    "yes".split()
)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) - _SMALL_WORDS


def _repeats_the_name(name: str, description: str) -> bool:
    return _words(description) <= _words(name)


def _shown(names: Iterable[str]) -> str:
    return ", ".join(f"`{name[:120]}`" for name in names)


def _input_issue(check: Check, text: str, module_path: str | None) -> ValidationIssue:
    return ValidationIssue(
        f"[{CHECK_MISSING.category}] {text}",
        check=check,
        subject=IssueSubject(module=module_path, field="inputs"),
    )


def find_input_description_issues(
    content: str,
    *,
    module: str,
    compiled: Mapping[str, Any],
    module_path: str | None = None,
    new_file: bool = True,
) -> list[ValidationIssue]:
    """The findings on the facts of a file.

    ``module`` is the file's own name (``us-xx:policies/…``) and ``compiled`` the
    ``details`` of its compile step. Without a catalog there, only the entries of the
    list are looked at. All findings on a file that isn't new are reports.
    """
    payload = _load(content)
    head = payload.get("module")
    if isinstance(head, dict) and head.get("kind") == "composition":
        return []
    entries = listed_facts(payload)
    read = _read_facts(compiled, module, payload)
    own, others = read if read is not None else (set(), set())
    foreign = others - own
    missing = list(
        dict.fromkeys(
            name
            for name, entry in entries
            if name not in foreign and not _description(entry)
        )
    )
    listed = {name for name, _entry in entries}
    unlisted = sorted(own - listed - _labels_alone(payload))
    issues = []
    if missing or unlisted:
        parts = []
        if missing:
            parts.append(f"These facts have no description: {_shown(missing)}.")
        if unlisted:
            parts.append(
                f"The rules read these facts, but `inputs` doesn't list them: "
                f"{_shown(unlisted)}. Give each one an entry with `name`, `entity`, "
                "`dtype`, `period` and `description`. If an imported file lists one "
                "already, list it here too, with its description."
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
