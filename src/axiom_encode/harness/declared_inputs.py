"""The `inputs` list of a module names the inputs that its rules read.

The rules engine does not compare the two. It makes a request name from each
name that a formula reads, and a companion case that sets this name passes. A
declaration in another spelling (`non citizen_status` for `noncitizen_status`)
therefore changes no result, but a request that is built from the declarations
uses a name that the compiled module does not have.

The compiled input catalog decides what is read, not a second reading of the
formulas. It also holds the index of a table that a rule computes, so a slot
with the name of a rule of the module needs no declaration.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

UNREAD_INPUT_FIX = (
    "If no rule should read an input, remove it with an item containing only "
    "name: <input> and repair_remove: true, and remove or rewrite any companion "
    "case that sets it. If a rule should read the input, make that rule read it."
)
_UNDECLARED_FIX = (
    "Give the input one name, spelled the same in the `inputs` list, in each "
    "formula and in each companion case. Add an input that has no entry."
)

UNREAD_INPUT = declare_check(
    "rulespec:unread-input",
    title="Declared input has no compiled slot",
    requires="Declared runtime inputs have request names in the compiled catalog.",
    why="A request built from the declarations can fail before any rule executes.",
    fix=UNREAD_INPUT_FIX,
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/declared_inputs.py:unread_input_issue",
)
UNDECLARED_INPUT = declare_check(
    "rulespec:undeclared-input",
    title="A rule reads an input that the module does not declare",
    requires=(
        "A module with an `inputs` list declares each input that its own rules "
        "read, under the name that they read."
    ),
    why=(
        "The compiler makes an input from any name that it does not know, so a "
        "request built from the declarations leaves this input out."
    ),
    fix=_UNDECLARED_FIX,
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/declared_inputs.py:find_declared_input_issues",
)


def unread_input_issue(
    names: Sequence[str] | None, *, module_path: str
) -> ValidationIssue:
    """Return the issue for declared inputs without a slot, or for no catalog."""

    if names is None:
        detail = "The final compiled artifact has no usable input catalog."
    else:
        listed = ", ".join(f"`{name}`" for name in names)
        detail = (
            f"Declared inputs missing from the compiled catalog: {listed}. "
            f"{UNREAD_INPUT_FIX}"
        )
    return ValidationIssue(
        f"[{UNREAD_INPUT.category}] {detail}",
        check=UNREAD_INPUT,
        subject=IssueSubject(module=module_path, field="inputs"),
        expected="compiled request names for the declared inputs",
        found=list(names) if names is not None else "input catalog unavailable",
    )


def _undeclared_input_issue(
    name: str, declared_as: Sequence[str], *, module_path: str
) -> ValidationIssue:
    other = "".join(f" It declares `{spelling}`." for spelling in declared_as)
    return ValidationIssue(
        f"[{UNDECLARED_INPUT.category}] A rule reads `{name}`, which the `inputs` "
        f"list of the module does not declare.{other} {_UNDECLARED_FIX}",
        check=UNDECLARED_INPUT,
        subject=IssueSubject(module=module_path, field="inputs"),
        expected=f"an `inputs` entry with the name `{name}`",
        found=list(declared_as) or "no entry",
    )


def _names(entries: Any) -> set[str]:
    """Return the names of a list of entries, or of a mapping from name to entry."""

    if isinstance(entries, dict):
        entries = [{"name": name} for name in entries]
    return {
        entry["name"]
        for entry in (entries if isinstance(entries, list) else [])
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }


def _letters(name: str) -> str:
    return re.sub(r"[\W_]", "", name).casefold()


def find_declared_input_issues(
    content: str,
    compiled_payload: dict[str, Any],
    *,
    input_prefix: str,
    module_path: str,
) -> list[ValidationIssue]:
    """Compare the `inputs` list of a module with the slots of its compiled rules.

    ``input_prefix`` starts each request name of the module's own inputs, such as
    ``us:statutes/7/2017/a#input.``. A module without an `inputs` list gets no
    finding: it has nothing to compare.
    """

    payload = yaml.safe_load(content)
    if not isinstance(payload, dict) or payload.get("inputs") is None:
        return []
    declared = _names(payload["inputs"])
    metadata = compiled_payload.get("metadata")
    catalog = metadata.get("input_catalog") if isinstance(metadata, dict) else None
    if not isinstance(catalog, list):
        return [unread_input_issue(None, module_path=module_path)]
    slots = {
        entry["slot"]
        for entry in catalog
        if f"{input_prefix}{entry['slot']}" in entry["request_names"]
    }
    unread = declared - slots
    found = []
    for name in sorted(slots - declared - _names(payload.get("rules"))):
        same = sorted(other for other in unread if _letters(other) == _letters(name))
        found.append(_undeclared_input_issue(name, same, module_path=module_path))
        unread -= set(same)
    if unread:
        found.append(unread_input_issue(sorted(unread), module_path=module_path))
    return found
