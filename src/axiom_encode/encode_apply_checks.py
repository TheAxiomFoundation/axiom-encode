"""Validation checks on the primary pair that encode is about to apply."""

import hashlib
import json
from decimal import InvalidOperation
from typing import Any, Sequence

import yaml

from .checks import IssueSubject, ValidationIssue, declare_check
from .harness.validator_pipeline import (
    RuleSpecCompanionActuals,
    _safe_load_unique_keys,
)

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
_APPLY_PLAN_VALIDATION_BINDING = declare_check(
    "apply-plan:validation-binding",
    title="Apply plan cannot be bound to validated artifacts",
    requires="The planned primary pair matches the successful validation snapshot.",
    why="Review findings must be evaluated on the same bytes that apply installs.",
    fix="Rerun overlay validation and apply with candidate files that remain readable and unchanged.",
    cause="validator",
    gate="overlay",
    site="axiom_encode/encode_apply_checks.py:apply_plan_capture_issue",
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


def _comparison_payload(
    rulespec: bytes, tests: bytes | None
) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
    document = _safe_load_unique_keys(rulespec.decode("utf-8"))
    if not isinstance(document, dict):
        raise ValueError("Expected a RuleSpec mapping")
    raw_module = document.get("module")
    if raw_module is not None and not isinstance(raw_module, dict):
        raise ValueError("Expected a module mapping")
    document = dict(document)
    module = dict(raw_module or {})
    verification = module.get("source_verification")
    if isinstance(verification, dict):
        verification = dict(verification)
        verification.pop("corpus_citation_path", None)
        verification.pop("source_sha256", None)
        module["source_verification"] = verification
    # The stamp can also create its enclosing mappings.
    if verification is None or verification == {}:
        module.pop("source_verification", None)
    if module:
        document["module"] = module
    else:
        document.pop("module", None)

    for key in ("units", "inputs", "rules"):
        if key in document:
            document[key] = _named_items(document[key], "name")
    deferred = _named_items(module.get("deferred_outputs", []), "output")
    if "deferred_outputs" in module:
        module["deferred_outputs"] = deferred

    payload = _safe_load_unique_keys(tests.decode("utf-8")) if tests is not None else []
    companion = dict(payload) if isinstance(payload, dict) else {"cases": payload}
    cases = companion.get("cases")
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        raise ValueError("Expected a list of companion case mappings")
    return document, companion, {item["output"] for item in deferred}


def _ordered_cases(cases: list[dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    indexed = list(enumerate(cases, 1))
    if all(isinstance(case.get("name"), str) for case in cases):
        indexed.sort(key=lambda entry: entry[1]["name"])
    return indexed


def _numeric_output(actual: Any) -> bool:
    if isinstance(actual, list):
        return bool(actual) and all(
            isinstance(item, dict) and _numeric_output(item) for item in actual
        )
    if not isinstance(actual, dict):
        return False
    scalar = actual.get("value") if actual.get("kind") == "scalar" else actual
    return isinstance(scalar, dict) and scalar.get("kind") in ("integer", "decimal")


def _both_expectations_accept_numeric_output(
    actuals: RuleSpecCompanionActuals,
    *,
    case_index: int,
    case_name: str,
    output_name: str,
    expected: Any,
    previous: Any,
) -> bool:
    actual = actuals.outputs.get((case_index, output_name))
    if not _numeric_output(actual):
        return False
    try:
        return all(
            actuals.compare_output(
                case_name=case_name,
                output_name=output_name,
                expected_value=value,
                actual_output=actual,
            )
            is None
            for value in (expected, previous)
        )
    except (ValueError, InvalidOperation):
        return False


def _normalize_companion_expectations(
    cases: list[tuple[int, dict[str, Any]]],
    replaced: list[tuple[int, dict[str, Any]]],
    actuals: RuleSpecCompanionActuals | None,
) -> list[dict[str, Any]]:
    """Normalize when both expectations accept the same validated numeric output."""
    if actuals is None or len(cases) != len(replaced):
        return [case for _, case in cases]
    normalized = []
    for (index, case), (_, previous) in zip(cases, replaced, strict=True):
        outputs, previous_outputs = case.get("output"), previous.get("output")
        if (
            case.get("name") == previous.get("name")
            and isinstance(outputs, dict)
            and isinstance(previous_outputs, dict)
        ):
            outputs = dict(outputs)
            for name, value in outputs.items():
                if (
                    name in previous_outputs
                    and _both_expectations_accept_numeric_output(
                        actuals,
                        case_index=index,
                        case_name=str(case.get("name") or f"#{index}"),
                        output_name=str(name),
                        expected=value,
                        previous=previous_outputs[name],
                    )
                ):
                    outputs[name] = previous_outputs[name]
            case = {
                **case,
                "output": outputs,
            }
        normalized.append(case)
    return normalized


def review_finding_noop(
    replaced: tuple[bytes, bytes | None] | None,
    candidate: tuple[bytes, bytes | None] | None,
    *,
    module_path: str,
    companion_actuals: RuleSpecCompanionActuals | None = None,
) -> tuple[dict[str, Any], ValidationIssue | None]:
    """Compare the replacement and candidate even when YAML is reformatted."""
    baseline_sha256 = candidate_sha256 = added_deferred_output = None
    message = None
    try:
        if replaced is None or candidate is None:
            raise ValueError("Missing RuleSpec pair")
        previous, previous_companion, existing_deferrals = _comparison_payload(
            *replaced
        )
        proposed, proposed_companion, new_deferrals = _comparison_payload(*candidate)
        if companion_actuals is not None and (
            candidate[1] is None
            or hashlib.sha256(candidate[1]).hexdigest()
            != companion_actuals.companion_sha256
        ):
            raise ValueError("Companion results do not match the apply plan")
        previous_cases = _ordered_cases(previous_companion["cases"])
        proposed_companion["cases"] = _normalize_companion_expectations(
            _ordered_cases(proposed_companion["cases"]),
            previous_cases,
            companion_actuals,
        )
        previous_companion["cases"] = [case for _, case in previous_cases]
        baseline_sha256 = _parsed_yaml_digest((previous, previous_companion), {})
        candidate_sha256 = _parsed_yaml_digest((proposed, proposed_companion), {})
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


def apply_plan_capture_issue(error: Exception, *, module_path: str) -> ValidationIssue:
    return ValidationIssue(
        f"[{_APPLY_PLAN_VALIDATION_BINDING.category}] {error}",
        check=_APPLY_PLAN_VALIDATION_BINDING,
        subject=IssueSubject(module=module_path),
    )
