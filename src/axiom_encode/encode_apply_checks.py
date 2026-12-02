"""Validation checks on the primary pair that encode is about to apply."""

import hashlib
import json
from typing import Any, Sequence

import yaml

from .checks import IssueSubject, ValidationIssue, declare_check
from .harness.validator_pipeline import _safe_load_unique_keys

_REVIEW_FIX = (
    "Make the change requested by the finding or record the genuinely blocked "
    "output under module.deferred_outputs."
)
_UNREAD_FIX = (
    "If no rule should read an input, remove it with an item containing only "
    "name: <input> and repair_remove: true, and remove or rewrite any companion "
    "case that sets it. If a rule should read the input, make that rule read it."
)

_REVIEW_FINDING_UNADDRESSED = declare_check(
    "review-finding:unaddressed",
    title="Replacement leaves the mandatory review finding unaddressed",
    requires="A replacement with mandatory review findings changes the applied pair.",
    why="An unchanged replacement leaves the reviewed problem in the repository.",
    fix=_REVIEW_FIX,
    cause="encoder_output",
    gate="overlay",
    site="axiom_encode/encode_apply_checks.py:review_finding_noop",
)
_UNREAD_INPUT = declare_check(
    "rulespec:unread-input",
    title="Declared input has no compiled slot",
    requires="Declared runtime inputs have request names in the compiled catalog.",
    why="A request built from the declarations can fail before any rule executes.",
    fix=_UNREAD_FIX,
    cause="encoder_output",
    gate="overlay",
    site="axiom_encode/encode_apply_checks.py:unread_input_issue",
)


def _named_items(items: object, key: str) -> list[dict[str, Any]]:
    if not isinstance(items, list) or any(
        not isinstance(item, dict) or not isinstance(item.get(key), str)
        for item in items
    ):
        raise ValueError(f"Expected a list of mappings with a string {key}")
    return sorted(items, key=lambda item: item[key])


def _parsed_yaml_digest(value: Any, memo: dict[int, str]) -> str:
    """Hash typed YAML values without depending on map or alias spelling."""
    if id(value) in memo:
        return memo[id(value)]
    kind = type(value).__name__
    if isinstance(value, dict):
        parts = sorted(
            (_parsed_yaml_digest(key, memo), _parsed_yaml_digest(item, memo))
            for key, item in value.items()
        )
    elif isinstance(value, (list, tuple, set)):
        parts = [_parsed_yaml_digest(item, memo) for item in value]
        if isinstance(value, set):
            parts.sort()
    else:
        parts = repr(value)
    digest = hashlib.sha256(json.dumps([kind, parts]).encode("utf-8")).hexdigest()
    memo[id(value)] = digest
    return digest


def _comparison_digest(rulespec: bytes, tests: bytes | None) -> tuple[str, set[str]]:
    document = _safe_load_unique_keys(rulespec.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Expected a RuleSpec mapping")
    module = document.get("module") or {}
    if not isinstance(module, dict):
        raise ValueError("Expected a module mapping")
    cases = _safe_load_unique_keys(tests.decode("utf-8")) if tests is not None else []
    if isinstance(cases, dict):
        cases = cases.get("cases")
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        raise ValueError("Expected a list of companion case mappings")
    if all(isinstance(case.get("name"), str) for case in cases):
        cases = _named_items(cases, "name")

    deferred = _named_items(module.get("deferred_outputs", []), "output")
    compared = {
        "imports": document.get("imports", []),
        "units": _named_items(document.get("units", []), "name"),
        "inputs": _named_items(document.get("inputs", []), "name"),
        "rules": _named_items(document.get("rules", []), "name"),
        "deferred_outputs": deferred,
        "cases": cases,
    }
    # Compare parsed content and keep all fields within each selected item.
    # The two source_verification keys stamped during apply are outside it.
    digest = _parsed_yaml_digest(compared, {})
    return digest, {item["output"] for item in deferred}


def review_finding_noop(
    replaced: tuple[bytes, bytes | None] | None,
    candidate: tuple[bytes, bytes | None] | None,
    *,
    module_path: str,
) -> tuple[dict[str, Any], ValidationIssue | None]:
    """Compare the replacement and candidate even when YAML is reformatted."""
    baseline_sha256 = candidate_sha256 = added_deferred_output = None
    message = None
    try:
        if replaced is None or candidate is None:
            raise ValueError("Missing RuleSpec pair")
        baseline_sha256, existing_deferrals = _comparison_digest(*replaced)
        candidate_sha256, new_deferrals = _comparison_digest(*candidate)
    except (ValueError, yaml.YAMLError, RecursionError):
        message = (
            "Unable to compare the candidate with the replaced module's RuleSpec "
            "and companion cases. " + _REVIEW_FIX
        )
    else:
        added_deferred_output = bool(new_deferrals - existing_deferrals)
        if baseline_sha256 == candidate_sha256 and not added_deferred_output:
            message = (
                "The output equals the replaced module and its companion cases. "
                "The mandatory review finding was not addressed. " + _REVIEW_FIX
            )
    record = {
        "baseline_sha256": baseline_sha256,
        "candidate_sha256": candidate_sha256,
        "added_deferred_output": added_deferred_output,
    }
    issue = (
        ValidationIssue(
            f"[{_REVIEW_FINDING_UNADDRESSED.category}] {message}",
            check=_REVIEW_FINDING_UNADDRESSED,
            subject=IssueSubject(module=module_path),
        )
        if message is not None
        else None
    )
    return record, issue


def unread_input_issue(
    names: Sequence[str] | None, *, module_path: str
) -> ValidationIssue:
    if names is None:
        detail = "The final compiled artifact has no usable input catalog."
    else:
        listed = ", ".join(f"`{name}`" for name in names)
        detail = f"Declared inputs missing from the compiled catalog: {listed}. {_UNREAD_FIX}"
    return ValidationIssue(
        f"[{_UNREAD_INPUT.category}] {detail}",
        check=_UNREAD_INPUT,
        subject=IssueSubject(module=module_path, field="inputs"),
        expected="compiled request names for the declared inputs",
        found=list(names) if names is not None else "input catalog unavailable",
    )
