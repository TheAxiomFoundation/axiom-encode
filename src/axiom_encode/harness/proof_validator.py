"""RuleSpec proof-tree validation.

This module intentionally validates proof structure without knowing how to
encode policy. It checks that executable RuleSpec atoms point to direct,
release-bound corpus source text or explicit RuleSpec import exports. Mutable
claim references are rejected.

It also derives *money proof obligations* (see
``find_missing_money_proof_atoms``). Where explicit proof validation is
per-file opt-in via ``module.proof_validation.required: true``, the money-atom
derivation is unconditional: every policy-bearing monetary value (currency
parameters, currency parameter-table cells, and currency literals inside
derived-rule formulas) is expected to carry a proof atom that cites a
provision. This closes the enforcement gap where a repository can ship
monetary parameters with no proof atoms at all because no file opts in.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import re
import unicodedata
from array import array
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

import yaml

from ..checks import IssueSubject, ValidationIssue, declare_check, retype
from ..corpus_resolver import (
    PROOF_EVIDENCE_SEGMENT_SEPARATOR,
    InvalidCorpusCitationError,
    require_canonical_corpus_citation_path,
    split_proof_evidence_text,
)
from .amendment_timing import (
    _proof_atoms,
    indexed_proof_path_issue,
    normalize_proof_location,
)
from .leaf_paragraph_roman import (
    LeafRomanItem,
    leaf_paragraph_roman_items,
    leaf_paragraph_unit_chain,
    rule_source_unit_scope,
    rule_source_us_code_chains,
    us_code_unit_chain,
)
from .unique_key_yaml import safe_load_unique_keys_with_position
from .us_code_item_scope import (
    cites_the_capital_letter_that_opens,
    item_that_the_source_leaves_out,
)
from .us_regulation_item_scope import (
    item_that_the_regulation_source_leaves_out,
    stands_in_what_the_regulation_source_cites,
)


@dataclass(frozen=True)
class ProofValidationResult:
    """Result for standalone RuleSpec proof validation."""

    passed: bool
    issues: list[str]
    atoms_checked: int
    proof_required: bool
    anchor_notes: list[str] = field(default_factory=list)


PROOF_ATOM_KINDS = frozenset(
    {
        "amount",
        "condition",
        "definition",
        "default",
        "effective_period",
        "exception",
        "formula",
        "import",
        "ordering",
        "parameter",
        "parameter_table",
        "predicate",
        "table_cell",
        "unit",
    }
)
POLICY_RULE_KINDS = frozenset({"derived", "derived_relation", "parameter"})
#: The ``source`` fields of a proof atom whose text is authenticated against
#: the cited corpus provision.
PROOF_SOURCE_EVIDENCE_FIELDS = ("excerpt", "quote")
_MISSING_INTERPRETATION_ID = object()
#: What `yaml.safe_load` raises: a YAML error, or a plain Python error for a value
#: that does not fit its explicit tag, such as `!!bool tru`.
YAML_LOAD_ERRORS = (yaml.YAMLError, ValueError, KeyError, IndexError, AttributeError)


def find_plural_corpus_citation_path_issues(payload: object) -> list[str]:
    """Reject the retired plural corpus-source field anywhere in a RuleSpec.

    This accepts an already parsed payload so proof, validation, and signed
    manifest gates can enforce the same recursive hard cut without reparsing
    different byte snapshots.
    """

    plural_locations: list[str] = []
    seen_containers: set[int] = set()
    stack: list[tuple[str, object]] = [("$", payload)]
    while stack:
        location, value = stack.pop()
        if isinstance(value, (dict, list)):
            identity = id(value)
            if identity in seen_containers:
                continue
            seen_containers.add(identity)
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{location}.{key}"
                if key == "corpus_citation_paths":
                    plural_locations.append(child)
                stack.append((child, item))
        elif isinstance(value, list):
            stack.extend(
                (f"{location}[{index}]", item) for index, item in enumerate(value)
            )
    if not plural_locations:
        return []
    return [
        "Plural corpus source paths are not supported: replace "
        + ", ".join(sorted(plural_locations)[:5])
        + ("; ..." if len(plural_locations) > 5 else "")
        + " with exactly one resolver-attested `corpus_citation_path` per "
        "RuleSpec module. Encode other sources separately and import them."
    ]


def find_noncanonical_corpus_citation_path_issues(payload: object) -> list[str]:
    """Reject aliases in every singular corpus machine-identity field."""

    issues: list[str] = []
    seen_containers: set[int] = set()
    stack: list[tuple[str, object]] = [("$", payload)]
    while stack:
        location, value = stack.pop()
        if isinstance(value, (dict, list)):
            identity = id(value)
            if identity in seen_containers:
                continue
            seen_containers.add(identity)
        if isinstance(value, dict):
            for key, item in value.items():
                child = f"{location}.{key}"
                if key == "corpus_citation_path":
                    if not isinstance(item, str):
                        issues.append(
                            f"Corpus citation path at `{child}` must be a string."
                        )
                    else:
                        try:
                            require_canonical_corpus_citation_path(item)
                        except InvalidCorpusCitationError as exc:
                            issues.append(
                                f"Noncanonical corpus citation path at `{child}`: {exc}"
                            )
                stack.append((child, item))
        elif isinstance(value, list):
            stack.extend(
                (f"{location}[{index}]", item) for index, item in enumerate(value)
            )
    return issues


def find_rulespec_proof_issues(
    content: str,
    *,
    source_texts: Mapping[str, str | None] | None = None,
) -> list[str]:
    """Return proof-validation issues for a RuleSpec YAML document."""
    return validate_rulespec_proofs(content, source_texts=source_texts).issues


def proof_source_citation_paths(content: str) -> tuple[str, ...]:
    """Return corpus citations needing proof or interpretation excerpt checks.

    Interpretation texts are evidence to validate, never executable proof atoms.
    """

    try:
        payload = safe_load_unique_keys_with_position(content)
    except yaml.YAMLError:
        return ()
    if not isinstance(payload, dict):
        return ()
    paths = list(interpretation_source_citation_paths(payload))
    rules = payload.get("rules")
    if not isinstance(rules, list):
        return tuple(paths)
    for rule in rules:
        if not isinstance(rule, dict):
            continue
        proof = _rule_proof(rule)
        atoms = proof.get("atoms") if isinstance(proof, dict) else None
        if not isinstance(atoms, list):
            continue
        for atom in atoms:
            source = atom.get("source") if isinstance(atom, dict) else None
            if not isinstance(source, dict):
                continue
            citation_path = str(source.get("corpus_citation_path") or "").strip()
            if citation_path and citation_path not in paths:
                paths.append(citation_path)
    return tuple(paths)


def interpretation_source_citation_paths(payload: dict[str, Any]) -> tuple[str, ...]:
    """Collect interpretation citations without treating their texts as proofs."""

    module = payload.get("module")
    entries = module.get("interpretations") if isinstance(module, dict) else None
    if not isinstance(entries, list):
        return ()
    paths: list[str] = []
    for entry in entries:
        texts = entry.get("texts") if isinstance(entry, dict) else None
        if not isinstance(texts, list):
            continue
        for text in texts:
            path = text.get("corpus_citation_path") if isinstance(text, dict) else None
            if isinstance(path, str) and path.strip() and path not in paths:
                paths.append(path)
    return tuple(paths)


def validate_rulespec_proofs(
    content: str,
    *,
    require_policy_proofs: bool = False,
    source_texts: Mapping[str, str | None] | None = None,
) -> ProofValidationResult:
    """Validate explicit proof trees in a RuleSpec YAML document.

    Strict proof validation is enabled with:

    ```yaml
    module:
      proof_validation:
        required: true
    ```

    When strict mode is off, any proof blocks that are present are still checked.
    """
    try:
        payload = safe_load_unique_keys_with_position(content)
    except yaml.YAMLError as exc:
        interpretation_yaml_issues = []
        with contextlib.suppress(yaml.YAMLError, ValueError):
            interpretation_yaml_issues = find_interpretation_yaml_issues(content)
        return ProofValidationResult(
            passed=False,
            issues=[
                *interpretation_yaml_issues,
                *_unread_requirement_issues(content, exc),
                f"RuleSpec proof YAML parse failed: {exc}",
            ],
            atoms_checked=0,
            proof_required=False,
        )

    if not isinstance(payload, dict) or payload.get("format") != "rulespec/v1":
        return ProofValidationResult(
            passed=True,
            issues=[],
            atoms_checked=0,
            proof_required=False,
        )

    module = payload.get("module")
    proof_required = require_policy_proofs or _module_requires_proofs(module)
    interpretation_yaml_issues, numeric_id_paths = (
        _interpretation_yaml_constraints(content)
        if isinstance(module, dict) and "interpretations" in module
        else ([], set())
    )
    issues = [
        *_proof_requirement_issues(module),
        *find_plural_corpus_citation_path_issues(payload),
        *find_noncanonical_corpus_citation_path_issues(payload),
        *interpretation_yaml_issues,
        *_validate_module_interpretations(
            payload, source_texts=source_texts, numeric_id_paths=numeric_id_paths
        ),
    ]
    if isinstance(module, dict) and "source_claims" in module:
        issues.append(
            "Source claims are not supported: `module.source_claims` must be "
            "migrated to immutable release-bound corpus citation paths and "
            "direct proof `source` atoms."
        )

    rules = payload.get("rules")
    if not isinstance(rules, list):
        return ProofValidationResult(
            passed=len(issues) == 0,
            issues=issues,
            atoms_checked=0,
            proof_required=proof_required,
        )

    atoms_checked = 0
    anchor_notes: list[str] = []
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            continue
        rule_name = str(rule.get("name") or f"rules[{index}]").strip() or (
            f"rules[{index}]"
        )
        issues.extend(_version_proof_location_issues(rule, rule_name, anchor_notes))
        proof = _rule_proof(rule)
        if proof is None:
            if proof_required and _is_policy_bearing_rule(rule):
                issues.append(
                    "Proof missing: "
                    f"rule `{rule_name}` is policy-bearing and must declare "
                    "`metadata.proof.atoms`."
                )
            continue
        rule_issues, rule_atom_count = _validate_rule_proof(
            anchor_notes=anchor_notes,
            rule_name=rule_name,
            rule=rule,
            proof=proof,
            source_texts=source_texts,
        )
        issues.extend(rule_issues)
        atoms_checked += rule_atom_count

    return ProofValidationResult(
        passed=len(issues) == 0,
        issues=issues,
        atoms_checked=atoms_checked,
        proof_required=proof_required,
        anchor_notes=anchor_notes,
    )


def _interpretation_mapping(
    value: Any, *, label: str, allowed: set[str], issues: list[str]
) -> bool:
    if not isinstance(value, dict):
        issues.append(f"{label} must be a mapping.")
        return False
    for key in value:
        if key not in allowed:
            issues.append(f"{label} has unknown key `{key}`.")
    return True


def _interpretation_string(value: Any, *, label: str, issues: list[str]) -> bool:
    if not isinstance(value, str) or not value.strip():
        issues.append(f"{label} must be a non-blank string.")
        return False
    return True


def find_interpretation_yaml_issues(content: str) -> list[str]:
    """Check interpretation syntax before any YAML load-and-dump rewrite.

    YAML parse errors propagate so callers can retain their parser diagnostics.
    Unlike safe loading, this preserves duplicate keys and explicit tag spelling.
    """

    issues, numeric_id_paths = _interpretation_yaml_constraints(content)
    return [
        *issues,
        *(
            f"{location} must be a quoted string when YAML reads this scalar "
            "as a number."
            for location in sorted(numeric_id_paths)
        ),
    ]


def _interpretation_yaml_constraints(content: str) -> tuple[list[str], set[str]]:
    """Inspect raw interpretation nodes before PyYAML discards their spelling.

    The engine uses YAML 1.2 numeric resolution, whereas PyYAML leaves some
    plain exponent and octal scalars as strings. Composition with the same
    SafeLoader preserves quoting, explicit string tags, duplicate mapping keys,
    and merge keys without changing how the rest of the module is loaded.
    """

    root = yaml.compose(content, Loader=yaml.SafeLoader)
    explicit_node_tags = {
        event.start_mark.index: event.tag
        for event in yaml.parse(content, Loader=yaml.SafeLoader)
        if isinstance(
            event,
            (
                yaml.events.ScalarEvent,
                yaml.events.SequenceStartEvent,
                yaml.events.MappingStartEvent,
            ),
        )
        and event.tag is not None
    }
    issues: list[str] = []
    numeric_id_paths: set[str] = set()
    number_pattern = re.compile(
        r"[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?0o[0-7]+|[-+]?0x[0-9a-fA-F]+"
    )
    if not isinstance(root, yaml.MappingNode):
        return issues, numeric_id_paths
    stack: list[tuple[str, yaml.Node]] = []
    for key, module in root.value:
        if not isinstance(key, yaml.ScalarNode) or key.value != "module":
            continue
        if isinstance(module, yaml.MappingNode):
            interpretations = [
                value
                for field, value in module.value
                if isinstance(field, yaml.ScalarNode)
                and field.value == "interpretations"
            ]
            if len(interpretations) > 1:
                issues.append("module has duplicate key `interpretations`.")
            stack.extend(("module.interpretations", value) for value in interpretations)
            stack.extend(
                ("module key `interpretations`", field)
                for field, _value in module.value
                if isinstance(field, yaml.ScalarNode)
                and field.value == "interpretations"
            )
    seen_nodes: set[int] = set()
    while stack:
        location, node = stack.pop()
        if id(node) in seen_nodes:
            continue
        seen_nodes.add(id(node))
        explicit_tag = explicit_node_tags.get(node.start_mark.index)
        if explicit_tag is not None and not isinstance(node, yaml.ScalarNode):
            issues.append(
                f"{location} must not use YAML tags on interpretation collections."
            )
        if isinstance(node, yaml.SequenceNode):
            stack.extend(
                (f"{location}[{index}]", value)
                for index, value in enumerate(node.value)
            )
        elif isinstance(node, yaml.MappingNode):
            seen_keys: set[str] = set()
            for key, value in node.value:
                if not isinstance(key, yaml.ScalarNode):
                    continue
                if key.value in seen_keys:
                    issues.append(f"{location} has duplicate key `{key.value}`.")
                seen_keys.add(key.value)
                if key.value == "<<":
                    issues.append(f"{location} must not use YAML merge keys.")
                child = f"{location}.{key.value}"
                stack.append((f"{location} key `{key.value}`", key))
                stack.append((child, value))
        elif isinstance(node, yaml.ScalarNode):
            if explicit_tag is not None and explicit_tag != "tag:yaml.org,2002:str":
                issues.append(
                    f"{location} has unsupported YAML tag `{explicit_tag}`; "
                    "only the canonical string tag `!!str` "
                    "(`tag:yaml.org,2002:str`) is supported."
                )
            elif (
                explicit_tag is None
                and node.tag == "tag:yaml.org,2002:str"
                and node.style is None
                and number_pattern.fullmatch(node.value)
            ):
                if location.endswith(".id"):
                    numeric_id_paths.add(location)
                else:
                    issues.append(
                        f"{location} must be a quoted string when YAML reads "
                        "this scalar as a number."
                    )
    return issues, numeric_id_paths


def _interpretation_id(
    value: Any, *, label: str, numeric_scalar: bool, issues: list[str]
) -> bool:
    if isinstance(value, bool):
        issues.append(
            f"{label} must be a quoted string when YAML reads it as a boolean."
        )
        return False
    if value is None or isinstance(value, (int, float, date)):
        scalar_type = (
            "null"
            if value is None
            else "a timestamp"
            if isinstance(value, date)
            else "a number"
        )
        issues.append(
            f"{label} must be a quoted string when YAML reads it as {scalar_type}."
        )
        return False
    if not _interpretation_string(value, label=label, issues=issues):
        return False
    if numeric_scalar:
        issues.append(
            f"{label} must be a quoted string when YAML reads this scalar as a number."
        )
        return False
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", value):
        issues.append(f"{label} must match [a-z0-9]+(-[a-z0-9]+)*.")
        return False
    return True


def _interpretation_list(value: Any, *, label: str, issues: list[str]) -> bool:
    if not isinstance(value, list) or not value:
        issues.append(f"{label} must be a non-empty list.")
        return False
    return True


def _validate_interpretation_record(
    record: Any, *, label: str, confirmation: bool, issues: list[str]
) -> None:
    allowed = {"by", "date", "record"}
    if confirmation:
        allowed.add("excerpt")
    if not _interpretation_mapping(record, label=label, allowed=allowed, issues=issues):
        return
    _interpretation_string(record.get("by"), label=f"{label}.by", issues=issues)
    if confirmation:
        _interpretation_string(
            record.get("excerpt"), label=f"{label}.excerpt", issues=issues
        )
    recorded_date = record.get("date")
    valid_date = type(recorded_date) is date  # Unquoted YAML dates use date objects.
    if isinstance(recorded_date, str) and re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}", recorded_date
    ):
        with contextlib.suppress(ValueError):
            date.fromisoformat(recorded_date)
            valid_date = True
    if not valid_date:
        issues.append(f"{label}.date must be a real YYYY-MM-DD date.")
    if not confirmation or "record" in record:
        url = record.get("record")
        valid_url = False
        if (
            isinstance(url, str)
            and url.startswith("https://")
            and not re.search(r"\s", url)
        ):
            with contextlib.suppress(ValueError):
                parsed = urlsplit(url)
                _ = parsed.port
                valid_url = parsed.scheme == "https" and bool(parsed.hostname)
        if not valid_url:
            issues.append(
                f"{label}.record must be an https URL beginning with literal `https://`."
            )


def _validate_module_interpretations(
    payload: dict[str, Any],
    *,
    source_texts: Mapping[str, str | None] | None,
    numeric_id_paths: set[str] | None = None,
) -> list[str]:
    """Check inert interpretation metadata, even with a pre-field engine pin.

    Canonical citation identities are checked by the recursive corpus-path gate
    in ``validate_rulespec_proofs``; excerpt checks reuse the proof-atom matcher.
    These texts never increment ``atoms_checked`` or satisfy proof obligations.
    """

    module = payload.get("module")
    if not isinstance(module, dict) or "interpretations" not in module:
        return []
    entries = module["interpretations"]
    if not isinstance(entries, list):
        return ["module.interpretations must be a list."]
    numeric_id_paths = numeric_id_paths or set()
    issues: list[str] = []
    seen_ids: set[str] = set()
    rules = payload.get("rules")
    rule_names = (
        {
            rule["name"]
            for rule in rules
            if isinstance(rule, dict) and isinstance(rule.get("name"), str)
        }
        if isinstance(rules, list)
        else set()
    )
    deferred = module.get("deferred_outputs")
    deferred_names = (
        {
            record["output"].rsplit("#", 1)[-1].strip()
            for record in deferred
            if isinstance(record, dict) and isinstance(record.get("output"), str)
        }
        if isinstance(deferred, list)
        else set()
    )
    for index, entry in enumerate(entries):
        location = f"module.interpretations[{index}]"
        entry_id = (
            entry.get("id", _MISSING_INTERPRETATION_ID)
            if isinstance(entry, dict)
            else None
        )
        label = (
            f"Interpretation `{entry_id}` ({location})"
            if isinstance(entry_id, str) and entry_id.strip()
            else location
        )
        if not _interpretation_mapping(
            entry,
            label=label,
            allowed={
                "id",
                "question",
                "texts",
                "reading",
                "alternatives",
                "basis",
                "status",
                "ruling",
                "confirmation",
                "affects",
            },
            issues=issues,
        ):
            continue
        if _interpretation_id(
            entry_id,
            label=f"{label}.id",
            numeric_scalar=f"{location}.id" in numeric_id_paths,
            issues=issues,
        ):
            if entry_id in seen_ids:
                issues.append(f"{label}.id duplicates interpretation `{entry_id}`.")
            seen_ids.add(entry_id)
        for field_name in ("question", "reading", "basis"):
            _interpretation_string(
                entry.get(field_name), label=f"{label}.{field_name}", issues=issues
            )
        texts = entry.get("texts")
        if _interpretation_list(texts, label=f"{label}.texts", issues=issues):
            for text_index, text in enumerate(texts):
                text_label = f"{label}.texts[{text_index}]"
                if not _interpretation_mapping(
                    text,
                    label=text_label,
                    allowed={"corpus_citation_path", "excerpt"},
                    issues=issues,
                ):
                    continue
                valid_path = _interpretation_string(
                    text.get("corpus_citation_path"),
                    label=f"{text_label}.corpus_citation_path",
                    issues=issues,
                )
                valid_excerpt = _interpretation_string(
                    text.get("excerpt"),
                    label=f"{text_label}.excerpt",
                    issues=issues,
                )
                if valid_path and valid_excerpt:
                    issues.extend(
                        _validate_source_proof_atom(
                            source=text,
                            label=text_label,
                            kind="definition",
                            rule_source=None,
                            source_texts=source_texts,
                        )
                    )
        alternatives = entry.get("alternatives")
        if _interpretation_list(
            alternatives, label=f"{label}.alternatives", issues=issues
        ):
            seen_alternative_ids: set[str] = set()
            for alternative_index, alternative in enumerate(alternatives):
                alternative_label = f"{label}.alternatives[{alternative_index}]"
                if not _interpretation_mapping(
                    alternative,
                    label=alternative_label,
                    allowed={"id", "reading", "effect"},
                    issues=issues,
                ):
                    continue
                alternative_id = alternative.get("id", _MISSING_INTERPRETATION_ID)
                if _interpretation_id(
                    alternative_id,
                    label=f"{alternative_label}.id",
                    numeric_scalar=(
                        f"{location}.alternatives[{alternative_index}].id"
                        in numeric_id_paths
                    ),
                    issues=issues,
                ):
                    if alternative_id in seen_alternative_ids:
                        issues.append(
                            f"{alternative_label}.id duplicates alternative `{alternative_id}`."
                        )
                    seen_alternative_ids.add(alternative_id)
                for field_name in ("reading", "effect"):
                    if field_name == "reading" or field_name in alternative:
                        _interpretation_string(
                            alternative.get(field_name),
                            label=f"{alternative_label}.{field_name}",
                            issues=issues,
                        )
        status = entry.get("status")
        if not isinstance(status, str) or status not in {
            "open",
            "ruled",
            "confirmed",
            "contradicted",
        }:
            issues.append(
                f"{label}.status must be open, ruled, confirmed or contradicted."
            )
        else:
            for field, required in (
                ("ruling", status != "open"),
                ("confirmation", status in {"confirmed", "contradicted"}),
            ):
                if not required:
                    if field in entry:
                        issues.append(
                            f"{label}.{field} must be absent when status is `{status}`."
                        )
                elif field not in entry:
                    issues.append(
                        f"{label}.{field} must be a mapping when status is `{status}`."
                    )
                else:
                    _validate_interpretation_record(
                        entry[field],
                        label=f"{label}.{field}",
                        confirmation=field == "confirmation",
                        issues=issues,
                    )
            if status == "contradicted":
                issues.append(
                    f"{label}: publisher contradicted this reading; repair the module, "
                    "move the old reading into alternatives, and set the new status"
                )
        affects = entry.get("affects")
        if _interpretation_list(affects, label=f"{label}.affects", issues=issues):
            for affect_index, name in enumerate(affects):
                affect_label = f"{label}.affects[{affect_index}]"
                if not _interpretation_string(name, label=affect_label, issues=issues):
                    continue
                if name in deferred_names:
                    issues.append(
                        f"{affect_label} must not name deferred output `{name}`."
                    )
                elif name not in rule_names:
                    issues.append(
                        f"{affect_label} must name a rule defined in this module."
                    )
    return issues


CHECK_PROOF_REQUIREMENT_MALFORMED = declare_check(
    "proof:requirement/malformed",
    title="Proof requirement is not a real true or false",
    requires=(
        "`module.proof_validation`, when written, is a mapping that is empty or "
        "holds only the key `required`, once, with a YAML true or false."
    ),
    why=(
        "Only a real true makes a module ask for a proof on each policy rule. "
        "Another value, a mistyped key or a repeated key can turn that off "
        "without an error."
    ),
    fix="Write `required: true` under `module.proof_validation`, once.",
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/proof_validator.py:_proof_requirement_issues",
)


def _proof_requirement_issue(
    field: str, message: str, found: str | None = None
) -> ValidationIssue:
    return ValidationIssue(
        f"Proof requirement malformed: `{field}` {message}",
        check=CHECK_PROOF_REQUIREMENT_MALFORMED,
        subject=IssueSubject(field=field),
        expected="true or false",
        found=found,
    )


def _proof_requirement_issues(module: Any) -> list[ValidationIssue]:
    """Refuse a written proof requirement that is not a real true or false."""
    if not isinstance(module, dict) or "proof_validation" not in module:
        return []
    block = module["proof_validation"]
    field = "module.proof_validation"
    if not isinstance(block, dict):
        found = _written_value(block)
        return [
            _proof_requirement_issue(
                field,
                "must be a mapping with `required: true` or `required: false`, "
                f"not {found}.",
                found,
            )
        ]
    issues = [
        # Such as `require: true`, or `{required:true}`, which YAML reads as one key.
        _proof_requirement_issue(
            field,
            f"has the unknown key {_written_value(key)}. Its only key is `required`.",
            _written_value(key),
        )
        for key in block
        if key != "required"
    ]
    if "required" in block and not isinstance(block["required"], bool):
        found = _written_value(block["required"])
        issues.append(
            _proof_requirement_issue(
                f"{field}.required",
                f"must be a YAML true or false, not {found}.",
                found,
            )
        )
    return issues


def _unread_requirement_issues(
    content: str, error: yaml.YAMLError
) -> list[ValidationIssue]:
    """Name the requirement beside a parse error when its line shows the field."""
    mark = getattr(error, "problem_mark", None)
    lines = content.splitlines()
    if mark is None or mark.line >= len(lines):
        return []
    line = lines[mark.line]
    indent = len(line) - len(line.lstrip())
    parent = next(
        (
            above
            for above in reversed(lines[: mark.line])
            if above.strip() and len(above) - len(above.lstrip()) < indent
        ),
        "",
    )
    block = re.compile(r"\bproof_validation[\"']?\s*:")
    if re.search(r"\brequired[\"']?\s*:", line) and (
        block.search(line) or block.search(parent)
    ):
        field = "module.proof_validation.required"
    elif block.search(line):
        field = "module.proof_validation"
    else:
        return []
    return [_proof_requirement_issue(field, "cannot be read: see the parse error.")]


def _written_value(value: Any) -> str:
    """A short text for the value: its type and, for a scalar, at most 40 characters."""
    kind = "null" if value is None else type(value).__name__
    # Python refuses to print a very large integer, also inside a container.
    if not isinstance(value, (str, int, float, date)) or (
        isinstance(value, int) and value.bit_length() > 64
    ):
        return kind
    text = str(value)
    return f"{kind} {text[:40]!r}" + (" (cut)" if len(text) > 40 else "")


def _module_requires_proofs(module: Any) -> bool:
    if not isinstance(module, dict):
        return False
    proof_validation = module.get("proof_validation")
    if isinstance(proof_validation, dict):
        return proof_validation.get("required") is True
    return False


def proof_source_evidence_texts(source: object) -> tuple[tuple[str, str], ...]:
    """``(field, text)`` for each evidence text of a proof atom ``source``.

    The one reader of the evidence spellings: proof validation authenticates
    exactly these texts, and a check that reads proof evidence reads the same.
    """
    if not isinstance(source, Mapping):
        return ()
    return tuple(
        (field, text.strip())
        for field in PROOF_SOURCE_EVIDENCE_FIELDS
        if isinstance(text := source.get(field), str) and text.strip()
    )


def rule_proof_atoms(rule: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """The rule-level proof atoms that proof validation authenticates.

    ``rules[].metadata.proof.atoms``, or ``rules[].proof.atoms`` when the rule
    has no ``metadata.proof`` mapping (the precedence of ``_rule_proof``).
    """
    proof = _rule_proof(rule) if isinstance(rule, dict) else None
    atoms = proof.get("atoms") if proof is not None else None
    return tuple(
        atom
        for atom in (atoms if isinstance(atoms, list) else ())
        if isinstance(atom, dict)
    )


def _rule_proof(rule: dict[str, Any]) -> dict[str, Any] | None:
    metadata = rule.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("proof"), dict):
        return metadata["proof"]
    proof = rule.get("proof")
    if isinstance(proof, dict):
        return proof
    return None


def _is_policy_bearing_rule(rule: dict[str, Any]) -> bool:
    kind = str(rule.get("kind") or "").strip()
    if kind in POLICY_RULE_KINDS:
        return True
    if kind in {"data_relation", "source_relation"}:
        return False
    return bool(rule.get("versions"))


def _version_proof_location_issues(
    rule: dict[str, Any], rule_name: str, anchor_notes: list[str]
) -> list[str]:
    """Check version-owned indices even when no rule-level proof is present."""
    versions = rule.get("versions")
    if not isinstance(versions, list):
        return []
    issues: list[str] = []
    for version_index, version in enumerate(versions):
        if not isinstance(version, dict):
            continue
        for atom_index, atom in enumerate(_proof_atoms(version)):
            if not isinstance(atom, dict):
                continue
            label = (
                f"rule `{rule_name}` versions[{version_index}] proof atom {atom_index}"
            )
            path = normalize_proof_location(str(atom.get("path") or ""))
            issue = indexed_proof_path_issue(
                path,
                versions=versions,
                label=label,
                owner_version_index=version_index,
            )
            if issue is not None:
                issues.append(issue)
            elif note := _version_field_note(path, atom, rule, label):
                anchor_notes.append(note)
    return issues


def _validate_rule_proof(
    *,
    anchor_notes: list[str],
    rule_name: str,
    rule: dict[str, Any],
    proof: dict[str, Any],
    source_texts: Mapping[str, str | None] | None,
) -> tuple[list[str], int]:
    atoms = proof.get("atoms")
    if not isinstance(atoms, list) or not atoms:
        return (
            [
                "Proof malformed: "
                f"rule `{rule_name}` must declare non-empty "
                "`metadata.proof.atoms`."
            ],
            0,
        )

    issues: list[str] = []
    atoms_checked = 0
    for index, atom in enumerate(atoms):
        label = f"rule `{rule_name}` proof atom {index}"
        if not isinstance(atom, dict):
            issues.append(f"Proof atom malformed: {label} must be a mapping.")
            continue
        atoms_checked += 1
        issues.extend(
            _validate_proof_atom(
                anchor_notes=anchor_notes,
                atom=atom,
                label=label,
                rule=rule,
                source_texts=source_texts,
            )
        )
    return issues, atoms_checked


def _validate_proof_atom(
    *,
    anchor_notes: list[str],
    atom: dict[str, Any],
    label: str,
    rule: dict[str, Any],
    source_texts: Mapping[str, str | None] | None,
) -> list[str]:
    issues: list[str] = []
    path = str(atom.get("path") or "").strip()
    if not path:
        issues.append(f"Proof atom missing path: {label} must declare `path`.")
    else:
        normalized = normalize_proof_location(path)
        anchor_issue = _atom_anchor_issue(path=normalized, label=label, rule=rule)
        if anchor_issue is not None:
            issues.append(anchor_issue)
        elif note := _version_field_note(normalized, atom, rule, label):
            anchor_notes.append(note)

    kind = str(atom.get("kind") or "").strip()
    if kind not in PROOF_ATOM_KINDS:
        allowed = ", ".join(sorted(PROOF_ATOM_KINDS))
        issues.append(
            "Proof atom kind invalid: "
            f"{label} has kind `{kind or '<missing>'}`; allowed kinds are {allowed}."
        )

    proof_source_count = sum(
        1 for key in ("source", "import") if atom.get(key) is not None
    )
    if proof_source_count == 0:
        issues.append(
            "Proof atom missing evidence: "
            f"{label} must declare at least one of `source` or `import`."
        )

    if "source" in atom:
        issues.extend(
            _validate_source_proof_atom(
                source=atom.get("source"),
                label=label,
                kind=kind,
                rule_source=rule.get("source"),
                source_texts=source_texts,
            )
        )
    if "claim" in atom:
        issues.append(
            "Proof claim references are not supported: "
            f"{label} must cite an immutable release-bound corpus provision "
            "through proof atom `source` with `corpus_citation_path`, or an "
            "explicit RuleSpec `import`."
        )
    if "import" in atom:
        issues.extend(_validate_import_proof_atom(atom.get("import"), label))

    return issues


# A ``versions[i].values`` proof atom anchors a parameter *table* (the cells
# live under ``values``); a ``versions[i].formula`` atom anchors a scalar
# formula. Enforcing that an atom's declared anchor matches the version's actual
# shape makes ``versions[i].values`` the single, authoritative contract for
# table atoms across the whole proof system, rather than a shape only the
# money-atom gate happens to accept. Without this, a table atom could claim
# ``versions[i].formula`` (which no ``values``-only version has) and pass base
# validation while failing the money gate — the mutual-exclusivity trap from
# rulespec-be#31/#80 and axiom-encode#1032.
_ANCHOR_FIELD_PATTERN = re.compile(r"^versions\[(\d+)\]\.(values|formula)\b")


def _version_field_note(
    path: str, atom: dict[str, Any], rule: dict[str, Any], label: str
) -> str | None:
    """Check the first field after a validated version index."""
    match = re.match(r"^versions\[(\d+)\]\.([^.\[]+)", path)
    if not match:
        return None
    # The engine reads `from` and `to` as `effective_from` and `effective_to`.
    alias = {"from": "effective_from", "to": "effective_to"}
    version = {
        alias.get(key, key): value
        for key, value in rule["versions"][int(match[1])].items()
    }
    field = alias.get(match[2], match[2])
    prefix = f"Proof atom anchor mismatch: {label} anchors `{path}`, but"
    if field not in version:
        return f"{prefix} that version declares no `{field}`."
    if (
        field == "effective_from"
        and str(atom.get("kind") or "").strip() == "effective_period"
        and str(version[field]) == "0001-01-01"
    ):
        return (
            f"{prefix} 0001-01-01 is a fallback start, which no excerpt supports. "
            "If the excerpt states when this version starts or ends, write that date "
            "into the version and anchor this atom on it; otherwise remove the atom."
        )
    return None


def _atom_anchor_issue(
    *,
    path: str,
    label: str,
    rule: dict[str, Any],
) -> str | None:
    """Require indexed anchors to exist, then check formula/table shapes.

    Every indexed anchor must resolve, including dates and Boolean rule paths.
    A ``.values`` anchor additionally requires a ``values`` table; a ``.formula``
    anchor requires a ``formula``. Bare fields remain available to other checks.
    """
    location_issue = indexed_proof_path_issue(
        path, versions=rule.get("versions"), label=label
    )
    if location_issue is not None:
        return location_issue
    match = _ANCHOR_FIELD_PATTERN.match(path)
    if match is None:
        return None

    version_index = int(match.group(1))
    field = match.group(2)
    version = rule["versions"][version_index]

    if field == "values":
        if not isinstance(version.get("values"), dict):
            return (
                f"Proof atom anchor mismatch: {label} anchors `versions[{version_index}]"
                ".values`, but that version declares no `values` table. Anchor a "
                "scalar rule at `versions[i].formula` instead."
            )
    elif version.get("formula") is None:
        return (
            f"Proof atom anchor mismatch: {label} anchors `versions[{version_index}]"
            ".formula`, but that version declares no `formula`. Anchor a parameter "
            "table at `versions[i].values` instead."
        )
    return None


def _validate_source_proof_atom(
    *,
    source: Any,
    label: str,
    kind: str,
    rule_source: Any,
    source_texts: Mapping[str, str | None] | None,
) -> list[str]:
    if not isinstance(source, dict):
        return [f"Proof source malformed: {label} `source` must be a mapping."]

    issues: list[str] = []
    citation_path = str(source.get("corpus_citation_path") or "").strip()
    if not citation_path:
        issues.append(
            "Proof source missing corpus path: "
            f"{label} `source.corpus_citation_path` is required."
        )

    if citation_path and source_texts is not None:
        resolved_text = source_texts.get(citation_path)
        if resolved_text is None:
            issues.append(
                "Proof source unresolved: "
                f"{label} cites `{citation_path}`, which was not found in "
                "corpus.provisions."
            )
        else:
            for field, evidence_text in proof_source_evidence_texts(source):
                # The excerpt must quote the source as printed. A spelling
                # that only matches typographically is not accepted here;
                # the generated-artifact repair rewrites it to the printed
                # text (align_proof_excerpt) before validation reruns.
                if not _source_contains_proof_evidence(
                    source_text=resolved_text,
                    evidence_text=evidence_text,
                ):
                    issues.append(
                        ValidationIssue(
                            "Proof source evidence not found: "
                            f"{label} `source.{field}` does not appear in "
                            f"`{citation_path}`."
                            + _nearest_exact_excerpt_hint(
                                source_text=resolved_text,
                                evidence_text=evidence_text,
                                citation_path=citation_path,
                            ),
                            check=CHECK_PROOF_EVIDENCE_NOT_FOUND,
                            subject=IssueSubject(
                                citation=citation_path,
                                field=f"{label} source.{field}",
                            ),
                            expected=f"excerpt present in {citation_path}",
                            found="excerpt not in the resolved source text",
                            evidence=evidence_text,
                        )
                    )
                else:
                    scope_issues = _proof_excerpt_subsection_scope_issues(
                        source_text=resolved_text,
                        evidence_text=evidence_text,
                        rule_source=rule_source,
                        label=label,
                        field=field,
                        corpus_citation_path=citation_path,
                    )
                    if scope_issues:
                        hint = _nearest_exact_excerpt_hint(
                            source_text=resolved_text,
                            evidence_text=evidence_text,
                            citation_path=citation_path,
                            rule_source=rule_source,
                            scoped=True,
                        )
                        scope_issues = [
                            retype(issue, str(issue) + hint) for issue in scope_issues
                        ]
                    issues.extend(scope_issues)

    table = source.get("table")
    if kind == "table_cell":
        if not isinstance(table, dict):
            issues.append(
                "Proof table provenance missing: "
                f"{label} is `table_cell` and must declare `source.table`."
            )
        else:
            missing = [
                field
                for field in ("header", "row", "column")
                if not str(table.get(field) or "").strip()
            ]
            if missing:
                issues.append(
                    "Proof table cell provenance incomplete: "
                    f"{label} `source.table` must declare "
                    + ", ".join(f"`{field}`" for field in missing)
                    + "."
                )
    elif kind == "parameter_table" and isinstance(table, dict):
        if not str(table.get("header") or "").strip():
            issues.append(
                "Proof table provenance incomplete: "
                f"{label} `source.table.header` is required for parameter tables."
            )
        has_row_key = bool(str(table.get("row_key") or table.get("row") or "").strip())
        has_column_key = bool(
            str(table.get("column_key") or table.get("column") or "").strip()
        )
        if not has_row_key or not has_column_key:
            issues.append(
                "Proof table provenance incomplete: "
                f"{label} parameter table proof should declare row and column keys."
            )

    return issues


# A line ends in "\r\n", "\r" or "\n" (a Windows, a classic Mac or a Unix
# source, or one that mixes them); a bare carriage return is one only when no
# newline follows, so a CRLF is one line end to a pattern that backtracks,
# never a CR and an LF that make a blank line. The numeric readers share
# these fragments, so the two read whitespace alike.
LINE_END_FRAGMENT = "(?:\\r\\n|\\r(?!\\n)|\\n)"
# Every whitespace character is horizontal space, a line end or a paragraph
# separator -- the information separators U+001C-U+001F, whitespace to every
# reader's \s, are horizontal space -- so the collapse below and the bindings
# partition whitespace alike, and no character is a space to one and a
# boundary to the other.
# A bidirectional formatting mark inside a token ("−\u200f.5%", "3\u200f%") is
# nothing to the readers; the one class serves them and the binding below.
BIDI_MARKS_FRAGMENT = r"[\u200e\u200f\u202a-\u202e\u2066-\u2069\u061c]"
HORIZONTAL_SPACE_FRAGMENT = (
    "[ \\t\\x1c-\\x1f\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
)
# Whitespace a bound token may run across: spaces of any width and a single
# line wrap, never a blank line or a paragraph separator.
WRAP_SPACE_FRAGMENT = (
    "(?:"
    + HORIZONTAL_SPACE_FRAGMENT
    + "|"
    + LINE_END_FRAGMENT
    + "(?!"
    + HORIZONTAL_SPACE_FRAGMENT
    + "*"
    + LINE_END_FRAGMENT
    + "))"
)
# A maqaf (U+05BE) binds the Hebrew word before it -- a prefix stack ("ו־",
# "ל־", "וכש־") or a word of a compound ("שלושה־רבעים", "שנים־עשר") -- to the
# word or number after it; a source that sets wrap space after the maqaf
# ("ל־ 1⁄2", "ו־\nשלושה", "שלושה־ רבעים") and one that does not quote the
# same text. A blank line or a paragraph separator after the maqaf is a
# boundary the binding does not cross. The word begins at a word boundary,
# so a maqaf inside an identifier ("121א־2", section 121a-2) or after a
# digit binds nothing; a unary sign before the word ("−שלושה־עשר", with any
# formatting marks after it) belongs to the word and moves with it, and a
# hyphen a letter precedes ("מאה-שלושה") is no boundary the word begins at.
# This one pattern is the binding evidence matching applies and the
# binding the numeric cleaner applies, so the two never accept different
# texts: group 1 is the word -- or the chain of maqaf-joined words, with wrap
# space after any inner maqaf ("מאה־ ו־ כ־ שלושה"), bound as one, since a
# space moved ahead of one word would land after the maqaf before it -- 2
# the last maqaf, 3 the wrap space after it.
HEBREW_MAQAF_WRAP_SPACE_PATTERN = re.compile(
    "(?<![\u0590-\u05ff\\w\\-\u2212])((?:[\\-\u2212]"
    + BIDI_MARKS_FRAGMENT
    + "*)?[\u05d0-\u05ea]+(?:\u05be"
    + WRAP_SPACE_FRAGMENT
    + "*[\u05d0-\u05ea]+)*)(\u05be)("
    + WRAP_SPACE_FRAGMENT
    + "+)(?=[\u0590-\u05ff\\d.\u00bc-\u00be\u2150-\u215e])"
)


# Longest nearest-span hint quoted in full; a longer span is quoted by its start.
_NEAREST_EXCERPT_HINT_MAX_CHARACTERS = 600


def _nearest_exact_excerpt_hint(
    *,
    source_text: str,
    evidence_text: str,
    citation_path: str,
    rule_source: Any = None,
    scoped: bool = False,
) -> str:
    """A refusal hint: where the excerpt must come from, and a span if safe.

    The pipeline does not rewrite a proof excerpt into a span the model did
    not quote (only a typographic alignment is stored). The hint names an
    exact source span only when that span holds exactly the excerpt's numbers
    (the same multiset of numeric tokens), so it cannot lead the model to a
    wider proof with other values; when the near span holds other numbers it
    names only the location, and without a near span there is no hint. For
    an out-of-scope excerpt (``scoped``) the search stays inside the rule's
    declared subsection, and without a declared subsection there is no hint.
    A hint never changes the verdict, so any failure gives no span.
    """
    if scoped and not isinstance(rule_source, str):
        return ""
    where = f"`{citation_path}`" + (f" inside `{rule_source}`" if scoped else "")
    location_only = (
        f" The excerpt must be an exact span of {where} that states what it "
        "proves; it is not re-anchored for you."
    )
    try:
        # Lazy: the span search lives with the repair helpers in the CLI module,
        # which imports this module.
        from axiom_encode import cli

        nearest = cli._nearest_exact_proof_excerpt(
            source_text=source_text,
            excerpt=evidence_text,
            citation_path=citation_path,
            rule_source=rule_source if scoped else None,
        )
    except Exception:  # noqa: BLE001 - a hint is advisory text only
        return ""
    if not nearest:
        # No near span at all: the message stays as the check states it.
        return ""
    if len(nearest) > _NEAREST_EXCERPT_HINT_MAX_CHARACTERS or excerpt_numeric_tokens(
        nearest
    ) != excerpt_numeric_tokens(evidence_text):
        return location_only
    return (
        f' The exact span of {where} with the same numbers is: "{nearest}".'
        + location_only
    )


def _bind_maqaf_chain(match: "re.Match[str]") -> str:
    """The chain with the wrap space after each of its maqafs dropped, and its last maqaf."""
    return "".join(
        character for character in match.group(1) if not character.isspace()
    ) + match.group(2)


def bind_maqaf_space(text: str) -> str:
    """Drop the wrap space a source sets after a maqaf: "ל־ 1⁄2" reads "ל־1⁄2", "מאה־ ו־ כ־ שלושה" "מאה־ו־כ־שלושה"."""
    return HEBREW_MAQAF_WRAP_SPACE_PATTERN.sub(_bind_maqaf_chain, text)


# A paragraph gap -- a blank line or a paragraph separator -- is a boundary
# an excerpt must quote as one: "ו־ שלושה" does not quote "ו־\n\nשלושה", whose
# twenty and three are two numbers, and no run of spaces or a single line
# wrap stands in for it. Each run of whitespace is read once, in one pass,
# and becomes a blank line when it holds a paragraph separator or a second
# line end, and a space otherwise.
_WHITESPACE_RUN_PATTERN = re.compile(r"\s+")
_LINE_BREAK_PATTERN = re.compile(LINE_END_FRAGMENT)
_PARAGRAPH_SEPARATOR_PATTERN = re.compile("[\u2028\u2029\x0b\x0c\x85]")


def _collapse_whitespace_run(match: re.Match[str]) -> str:
    run = match.group(0)
    if _PARAGRAPH_SEPARATOR_PATTERN.search(run):
        return "\n\n"
    first = _LINE_BREAK_PATTERN.search(run)
    if first is not None and _LINE_BREAK_PATTERN.search(run, first.end()):
        return "\n\n"
    return " "


def collapse_evidence_whitespace(text: str) -> str:
    """Collapse whitespace for evidence matching, keeping every paragraph gap.

    A paragraph gap becomes one blank line and any other run of whitespace
    one space, so "A B" matches "A\nB" and never "A\n\nB".
    """
    return _WHITESPACE_RUN_PATTERN.sub(_collapse_whitespace_run, text).strip()


def _source_contains_proof_evidence(
    *,
    source_text: str,
    evidence_text: str,
) -> bool:
    """Whether the source prints the excerpt (up to whitespace or a maqaf wrap)."""
    normalized_evidence = collapse_evidence_whitespace(evidence_text)
    if not normalized_evidence:
        return False
    maqaf_evidence = collapse_evidence_whitespace(bind_maqaf_space(evidence_text))
    for segment in split_proof_evidence_text(source_text):
        if _bounded_source_evidence_match(evidence_text, segment):
            return True
        normalized_segment = collapse_evidence_whitespace(segment)
        if _bounded_source_evidence_match(normalized_evidence, normalized_segment):
            return True
        if "\u05be" in segment and _bounded_source_evidence_match(
            maqaf_evidence, collapse_evidence_whitespace(bind_maqaf_space(segment))
        ):
            return True
    return False


def source_contains_proof_evidence(*, source_text: str, evidence_text: str) -> bool:
    """Public name of the excerpt test proof validation applies.

    Callers outside validation (the source-staleness report) use this so an
    excerpt is judged exactly as ``proof:source-evidence/not-found`` judges it.
    """
    return _source_contains_proof_evidence(
        source_text=source_text, evidence_text=evidence_text
    )


def _located_proof_evidence(*, source_text: str, evidence_text: str) -> tuple[str, ...]:
    """Return the evidence as the source prints it; empty when it is absent.

    An excerpt the source contains as written (up to whitespace, or a maqaf
    wrap) is returned unchanged as the only form. An excerpt that matches only
    through the typographic view is returned as each distinct exact source
    span it matched. This locates evidence for a repair; it never accepts it.
    """
    return tuple(
        dict.fromkeys(
            text
            for _, _, text in _located_proof_evidence_occurrences(
                source_text=source_text, evidence_text=evidence_text
            )
        )
    )


# A located occurrence: its raw source span and the text printed there. An
# excerpt accepted as written has no span of its own (-1, -1).
_LocatedProofText = tuple[int, int, str]


def _located_proof_evidence_occurrences(
    *, source_text: str, evidence_text: str
) -> tuple[_LocatedProofText, ...]:
    if _source_contains_proof_evidence(
        source_text=source_text, evidence_text=evidence_text
    ):
        return ((-1, -1, evidence_text),)
    return tuple(
        (start, end, source_text[start:end])
        for start, end in _typographic_source_evidence_spans(
            source_text=source_text,
            evidence_text=evidence_text,
        )
    )


# End marks a model adds to a quotation that the source does not print there
# ("... early retirement age." for "... early retirement age;").
_PROOF_ADDED_END_MARKS = ".;,"


def _distinct_printed_forms(
    occurrences: Sequence[_LocatedProofText],
) -> tuple[str, ...]:
    """One entry per printed text among independent occurrences.

    A match inside the span of another match ("magic phrase" inside
    "\u201cmagic phrase\u201d" at the same place) is part of that occurrence,
    so only the enclosing match counts. Matches at different places stay
    separate occurrences, and occurrences that print one text (up to
    whitespace) are one form.
    """
    outer: list[_LocatedProofText] = [
        occurrence for occurrence in occurrences if occurrence[0] < 0
    ]
    max_end = -1
    for occurrence in sorted(
        (occurrence for occurrence in occurrences if occurrence[0] >= 0),
        key=lambda occurrence: (occurrence[0], -occurrence[1]),
    ):
        if occurrence[1] <= max_end:
            continue
        outer.append(occurrence)
        max_end = occurrence[1]
    by_text: dict[str, str] = {}
    for _, _, text in outer:
        by_text.setdefault(collapse_evidence_whitespace(text), text)
    return tuple(by_text.values())


def align_proof_excerpt(*, source_text: str, excerpt: str) -> str | None:
    """Return the exact source text a proof excerpt quotes, or ``None``.

    Locating is tolerant; the result is exact. The excerpt is located through
    the typographic view (quotation marks, dashes, ligatures, wraps, a
    recased first letter), with an added end mark dropped. The result is
    returned only when every independent occurrence prints one text and
    ``_source_contains_proof_evidence`` accepts that text, so the stored
    excerpt is always the printed source text and no check gets looser.
    """
    excerpt = excerpt.strip()
    if not excerpt:
        return None
    if _source_contains_proof_evidence(source_text=source_text, evidence_text=excerpt):
        return excerpt
    queries = [excerpt]
    trimmed = excerpt.rstrip(_PROOF_ADDED_END_MARKS).rstrip()
    if trimmed and trimmed != excerpt:
        queries.append(trimmed)
    # The excerpt as written first; the trimmed excerpt only if that finds nothing.
    occurrences: tuple[_LocatedProofText, ...] = ()
    for query in queries:
        occurrences = _located_proof_evidence_occurrences(
            source_text=source_text, evidence_text=query
        )
        if occurrences:
            break
    distinct = _distinct_printed_forms(occurrences)
    if len(distinct) != 1:
        return None
    (form,) = distinct
    if not _source_contains_proof_evidence(source_text=source_text, evidence_text=form):
        return None
    return form


# The closed set of character differences under which a stored excerpt is
# still the model's own quotation, only printed differently. A repair may
# replace the model's excerpt by an exact source span only when the two differ
# by nothing else (``is_typographic_excerpt_alignment``):
# - whitespace of any kind, in any amount, or none (line breaks, tabs, a
#   non-breaking or narrow space): the token sequence must stay the same, and
#   a number with its separators is one token, so no space may enter a number;
# - an invisible format character of _TYPOGRAPHIC_EXCERPT_INVISIBLES (soft
#   hyphen, zero-width space or joiners, word joiner, BOM, bidi controls);
# - a hyphen or dash variant (one of _TYPOGRAPHIC_EXCERPT_DASHES);
# - a quotation-mark variant (curly, low-9 or straight; single or double);
# - a Latin presentation ligature (U+FB00-U+FB06) for its letters.
# Nothing else: no letter, digit, case, sign, end mark, list marker or word may
# be added, dropped or changed.
_TYPOGRAPHIC_EXCERPT_DASHES = frozenset("-‐‑‒–—―−﹘﹣－")
_TYPOGRAPHIC_EXCERPT_SINGLE_QUOTES = frozenset("'‘’‚‛")
_TYPOGRAPHIC_EXCERPT_DOUBLE_QUOTES = frozenset('"“”„‟')
_TYPOGRAPHIC_EXCERPT_LIGATURES = {
    "ﬀ": "ff",
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "ﬅ": "st",
    "ﬆ": "st",
}
# A number with its internal separators is one token, so a space inside a
# number ("1. 5", "$1, 500") changes the token sequence.
# A minus sign is part of its number when it stands directly before the
# digits and does not follow a letter or digit ("-5", "x -5"; not the range
# "1-2"). Dash variants are mapped to "-" first, so "−5" and "–5" read as "-5".
# "- 5" is a dash and the number 5, so "-5" and "- 5" differ, as do "1-2" and
# "1 -2". A space between a currency or percent mark and its number ("$ 5",
# "50 %") changes no value or sign and stays typographic.
_EXCERPT_NUMBER_TOKEN = r"(?:(?<!\w)-)?\d+(?:[.,]\d+)*"
_TYPOGRAPHIC_EXCERPT_WORD_PATTERN = re.compile(_EXCERPT_NUMBER_TOKEN + r"|\w+")
_EXCERPT_NUMBER_PATTERN = re.compile(_EXCERPT_NUMBER_TOKEN)
# Invisible format characters that carry no content: soft hyphen, zero-width
# space/non-joiner/joiner, word joiner, byte-order mark and the bidirectional
# controls. Other Cf characters (invisible times, invisible separator, ...)
# can carry meaning and are compared as written.
_TYPOGRAPHIC_EXCERPT_INVISIBLES = frozenset(
    "\u00ad\u200b\u200c\u200d\u2060\ufeff"
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069"
)


def _typographic_excerpt_text(value: str) -> str:
    """``value`` with the closed set of typographic variants mapped to one form.

    Whitespace is kept (as one space per run) so the words stay separable.
    """
    characters: list[str] = []
    for character in value:
        if character in _TYPOGRAPHIC_EXCERPT_INVISIBLES:
            continue
        if character.isspace():
            characters.append(" ")
        elif character in _TYPOGRAPHIC_EXCERPT_DASHES:
            characters.append("-")
        elif character in _TYPOGRAPHIC_EXCERPT_SINGLE_QUOTES:
            characters.append("'")
        elif character in _TYPOGRAPHIC_EXCERPT_DOUBLE_QUOTES:
            characters.append('"')
        else:
            characters.append(_TYPOGRAPHIC_EXCERPT_LIGATURES.get(character, character))
    return "".join(characters)


def excerpt_numeric_tokens(value: str) -> Counter[str]:
    """The numbers of an excerpt as written (with separators), as a multiset."""
    return Counter(_EXCERPT_NUMBER_PATTERN.findall(_typographic_excerpt_text(value)))


def is_typographic_excerpt_alignment(excerpt: str, aligned: str) -> bool:
    """Whether ``aligned`` is ``excerpt`` up to typography alone.

    True exactly when, after the closed set of mappings above, the two texts
    are equal once all whitespace is removed and have the same token sequence
    (words, and numbers with their separators), so whitespace can neither
    join nor split a word or a number. Letters, digits, case,
    signs and all other punctuation are compared as written, so the numbers,
    in order and with their separators, are the same too.
    """
    model = _typographic_excerpt_text(str(excerpt))
    source = _typographic_excerpt_text(str(aligned))
    if "".join(model.split()) != "".join(source.split()):
        return False
    return _TYPOGRAPHIC_EXCERPT_WORD_PATTERN.findall(
        model
    ) == _TYPOGRAPHIC_EXCERPT_WORD_PATTERN.findall(source)


# Typographic normalization for proof evidence. A PDF, an HTML export and a
# model each spell the same printed text differently: ligatures ("\ufb01ve"),
# curly or straight quotation marks, hyphen/en dash/minus variants, a
# compound word wrapped after its hyphen ("twenty- five"), a word hyphenated
# at a line end ("employ-\nment"), a space set between a currency or section
# sign and its number ("$ 4,000", "\u00a7 273.4"), and a space set before a comma
# ("2006 , established"). None of these changes a word, number or sign, so
# the matcher reads both texts through one canonical view. It never removes a
# letter, digit or sign that one text has and the other lacks (other than a
# line-end hyphen that splits one word), never crosses a paragraph gap or a
# source-record separator, and keeps every token-boundary check.
_PROOF_TYPOGRAPHIC_CHARACTER_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201b": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u201f": '"',
}
# Hyphen, non-breaking hyphen, figure dash and en dash read as one hyphen only
# between two letters or between two digits ("90.1\u20132004", "self\u2010help"),
# or between two letters across a line wrap. A dash in sign position, or
# between a letter and a digit, stays as printed, so no excerpt can add, drop
# or swap the sign of a number. A minus sign (U+2212) is never folded; an em
# dash or horizontal bar is clause punctuation ("who\u2014(i)").
_PROOF_TYPOGRAPHIC_INFIX_DASHES = frozenset("\u2010\u2011\u2012\u2013")
_PROOF_WRAP_DASH = "[-\u2010\u2011\u2012\u2013]"
# Horizontal space of any width (never an information separator) and one
# line wrap.
_PROOF_HORIZONTAL_SPACE = "[ \\t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]"
_PROOF_WRAP_GAP = (
    "(?:"
    + _PROOF_HORIZONTAL_SPACE
    + "+|"
    + _PROOF_HORIZONTAL_SPACE
    + "*"
    + LINE_END_FRAGMENT
    + _PROOF_HORIZONTAL_SPACE
    + "*)"
)
_PROOF_LINE_WRAP = (
    _PROOF_HORIZONTAL_SPACE + "*" + LINE_END_FRAGMENT + _PROOF_HORIZONTAL_SPACE + "*"
)
# "twenty- five" / "self\u2010\nemployment": keep one hyphen, drop the wrap.
_PROOF_COMPOUND_HYPHEN_WRAP_PATTERN = re.compile(
    r"(?<=[^\W\d_])(" + _PROOF_WRAP_DASH + ")(" + _PROOF_WRAP_GAP + r")(?=[^\W\d_])"
)
# "employ-\nment": a line-end hyphen between lowercase letters splits a word.
_PROOF_SOFT_HYPHEN_WRAP_PATTERN = re.compile(
    r"(?<=[a-z])(" + _PROOF_WRAP_DASH + _PROOF_LINE_WRAP + r")(?=[a-z])"
)
# A soft hyphen (U+00AD) between two letters is an invisible break
# opportunity: it goes, with the line wrap it may sit at. Elsewhere it stays,
# since some extractions print a real hyphen as U+00AD ("18\u00ad64" is a
# range, never the number 1864).
_PROOF_SOFT_HYPHEN_CHARACTER_PATTERN = re.compile(
    r"(?<=[^\W\d_])(\u00ad(?:" + _PROOF_LINE_WRAP + r")?)(?=[^\W\d_])"
)
_PROOF_SIGN_DIGIT_GAP_PATTERN = re.compile(
    r"[$\u00a2-\u00a5\u20a0-\u20cf\u00a7\u00b6](" + _PROOF_WRAP_GAP + r")(?=\d)"
)
# Only a comma or semicolon that a word follows: a spaced colon or stop can be
# numeric notation ("100 : 200" is a ratio, not a label).
_PROOF_SPACE_BEFORE_PUNCTUATION_PATTERN = re.compile(
    r"(?<=\S)("
    + _PROOF_HORIZONTAL_SPACE
    + r"+)(?=[,;](?:"
    + _PROOF_WRAP_GAP
    + r"[^\W\d_]|$))"
)
# Whether a record has a line-end hyphen that the joined view would read
# differently; most records do not, and need only the one view.
_PROOF_LINE_END_HYPHEN_PATTERN = re.compile(
    "[a-z\ufb00-\ufb06]" + _PROOF_WRAP_DASH + _PROOF_LINE_WRAP + "[a-z\ufb00-\ufb06]"
)


def _is_folded_infix_dash(text: str, index: int) -> bool:
    if not 0 < index < len(text) - 1:
        return False
    before, after = text[index - 1], text[index + 1]
    return (before.isalpha() and after.isalpha()) or (
        before.isdecimal() and after.isdecimal()
    )


def _typographic_evidence_view(
    text: str,
    *,
    join_soft_hyphens: bool = False,
) -> tuple[str, array]:
    """Return the canonical typographic view of ``text`` and its raw offsets.

    Each canonical character records the index of the raw character it came
    from, so a match in the view maps back to an exact span of ``text``.
    """
    characters: list[str] = []
    offsets: list[int] = []
    for index, character in enumerate(text):
        if character in _PROOF_TYPOGRAPHIC_INFIX_DASHES:
            mapped_text = "-" if _is_folded_infix_dash(text, index) else character
        else:
            mapped_text = _PROOF_TYPOGRAPHIC_CHARACTER_MAP.get(character, character)
        for mapped in mapped_text:
            characters.append(mapped)
            offsets.append(index)
    translated = "".join(characters)
    deleted: set[int] = set()
    if join_soft_hyphens:
        for match in _PROOF_SOFT_HYPHEN_WRAP_PATTERN.finditer(translated):
            deleted.update(range(match.start(1), match.end(1)))
    for match in _PROOF_COMPOUND_HYPHEN_WRAP_PATTERN.finditer(translated):
        if match.start(1) in deleted:
            continue
        characters[match.start(1)] = "-"
        deleted.update(range(match.start(2), match.end(2)))
    for pattern in (
        _PROOF_SOFT_HYPHEN_CHARACTER_PATTERN,
        _PROOF_SIGN_DIGIT_GAP_PATTERN,
        _PROOF_SPACE_BEFORE_PUNCTUATION_PATTERN,
    ):
        for match in pattern.finditer(translated):
            deleted.update(range(match.start(1), match.end(1)))
    kept = [
        (character, offset)
        for position, (character, offset) in enumerate(
            zip(characters, offsets, strict=True)
        )
        if position not in deleted
    ]
    view: list[str] = []
    view_offsets: list[int] = []
    position = 0
    while position < len(kept):
        character, offset = kept[position]
        if not character.isspace():
            view.append(character)
            view_offsets.append(offset)
            position += 1
            continue
        run_end = position
        while run_end < len(kept) and kept[run_end][0].isspace():
            run_end += 1
        run = "".join(character for character, _ in kept[position:run_end])
        collapsed = _WHITESPACE_RUN_PATTERN.sub(_collapse_whitespace_run, run)
        view.extend(collapsed)
        view_offsets.extend([offset] * len(collapsed))
        position = run_end
    while view and view[0].isspace():
        view.pop(0)
        view_offsets.pop(0)
    while view and view[-1].isspace():
        view.pop()
        view_offsets.pop()
    return "".join(view), array("I", view_offsets)


# A source record's view is reused across every excerpt that misses it
# literally; excerpt views are small and computed per call. Offsets are a
# compact unsigned array (about 4 bytes a character beside the text itself).
_typographic_segment_view = functools.lru_cache(maxsize=32)(_typographic_evidence_view)


_PROOF_ENCLOSING_QUOTATION_PAIRS = (
    ('"', '"'),
    ("\u201c", "\u201d"),
    ("\u201c", '"'),
    ('"', "\u201d"),
    ("\u201e", "\u201c"),
    ("\u2018", "\u2019"),
)


def _typographic_evidence_variants(evidence_text: str) -> tuple[str, ...]:
    """Canonical views of an excerpt under quotation conventions.

    A quotation may be wrapped in its own quotation marks, and its first
    letter may be recased to fit the quoting sentence ("an unmarried child"
    for "An unmarried child"). Neither changes a word of the quoted text.
    """
    evidence = evidence_text.strip()
    if not evidence:
        return ()
    candidates = [evidence]
    for opening, closing in _PROOF_ENCLOSING_QUOTATION_PAIRS:
        inner = evidence[len(opening) : -len(closing)].strip()
        if (
            len(evidence) > len(opening) + len(closing)
            and evidence.startswith(opening)
            and evidence.endswith(closing)
            and inner
            and opening not in inner
            and closing not in inner
        ):
            candidates.append(inner)
            break
    for candidate in list(candidates):
        first = candidate[0]
        recased = first.lower() if first.isupper() else first.upper()
        if first.isalpha() and len(recased) == 1 and recased != first:
            candidates.append(recased + candidate[1:])
    variants: list[str] = []
    for candidate in candidates:
        view, _ = _typographic_evidence_view(candidate)
        if view and view not in variants:
            variants.append(view)
    return tuple(variants)


def _typographic_source_evidence_spans(
    *,
    source_text: str,
    evidence_text: str,
    first_only: bool = False,
) -> tuple[tuple[int, int], ...]:
    """Locate an excerpt in the source through the typographic view.

    Returns bounded raw source spans (offsets into ``source_text``). A match
    must pass the same token-boundary checks as a literal match, inside one
    source record. ``first_only`` stops at the first bounded match.
    """
    variants = _typographic_evidence_variants(evidence_text)
    if not variants:
        return ()
    spans: set[tuple[int, int]] = set()
    base = 0
    for segment in split_proof_evidence_text(source_text):
        joins = (
            (False, True)
            if _PROOF_LINE_END_HYPHEN_PATTERN.search(segment)
            else (False,)
        )
        for join_soft_hyphens in joins:
            view, offsets = _typographic_segment_view(
                segment,
                join_soft_hyphens=join_soft_hyphens,
            )
            for variant in variants:
                for match in re.finditer(re.escape(variant), view):
                    # The view's whitespace is collapsed, so a bounded window
                    # holds every character the boundary checks read.
                    window_start = max(0, match.start() - _PROOF_BOUNDARY_WINDOW)
                    window = view[window_start : match.end() + _PROOF_BOUNDARY_WINDOW]
                    if not _source_evidence_span_is_bounded(
                        evidence_text=variant,
                        source_text=window,
                        start=match.start() - window_start,
                        end=match.end() - window_start,
                    ):
                        continue
                    start = offsets[match.start()]
                    end = offsets[match.end() - 1] + 1
                    spans.add((base + start, base + end))
                    if first_only:
                        return ((base + start, base + end),)
        base += len(segment) + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR)
    return tuple(sorted(spans))


_PROOF_BOUNDARY_WINDOW = 256


def source_contains_typographic_proof_evidence(
    *,
    source_text: str,
    evidence_text: str,
) -> bool:
    """Whether the source holds the excerpt up to typographic spelling."""
    return bool(
        _typographic_source_evidence_spans(
            source_text=source_text,
            evidence_text=evidence_text,
            first_only=True,
        )
    )


def _source_proof_evidence_spans(
    *, source_text: str, evidence_text: str
) -> tuple[tuple[int, int], ...]:
    """Locate bounded proof occurrences without losing source coordinates.

    Paragraph gaps and source-record separators retain their ordinary proof
    meaning. The optional maqaf normalization only deletes existing wrap
    whitespace; its character map recovers the original source coordinates.
    """
    evidence = evidence_text.strip()
    if not evidence:
        return ()
    spans: set[tuple[int, int]] = set()
    base = 0
    for segment in split_proof_evidence_text(source_text):
        variants: list[tuple[str, str, list[int] | None]] = [(segment, evidence, None)]
        if "\u05be" in segment:
            removed = {
                index
                for match in HEBREW_MAQAF_WRAP_SPACE_PATTERN.finditer(segment)
                for index in range(match.start(), match.end())
                if segment[index].isspace()
            }
            coordinates = [i for i in range(len(segment)) if i not in removed]
            variants.append(
                (
                    "".join(segment[i] for i in coordinates),
                    bind_maqaf_space(evidence),
                    coordinates,
                )
            )
        for text, quote, coordinates in variants:
            pattern = r"\s+".join(re.escape(part) for part in quote.split())
            if not pattern:
                continue
            compiled = re.compile(pattern)
            search_start = 0
            while (match := compiled.search(text, search_start)) is not None:
                # Overlapping full contexts are also ambiguous occurrences.
                search_start = match.start() + 1
                if collapse_evidence_whitespace(match.group()) != (
                    collapse_evidence_whitespace(quote)
                ):
                    continue
                if not _source_evidence_span_is_bounded(
                    evidence_text=quote,
                    source_text=text,
                    start=match.start(),
                    end=match.end(),
                ):
                    continue
                start = coordinates[match.start()] if coordinates else match.start()
                end = coordinates[match.end() - 1] + 1 if coordinates else match.end()
                spans.add((base + start, base + end))
        base += len(segment) + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR)
    return tuple(sorted(spans))


def _bounded_source_evidence_match(evidence_text: str, source_text: str) -> bool:
    if not evidence_text:
        return False
    return any(
        _source_evidence_span_is_bounded(
            evidence_text=evidence_text,
            source_text=source_text,
            start=match.start(),
            end=match.end(),
        )
        for match in re.finditer(re.escape(evidence_text), source_text)
    )


def _source_evidence_span_is_bounded(
    *,
    evidence_text: str,
    source_text: str,
    start: int,
    end: int,
) -> bool:
    """Reject source spans that omit part of a word or numeric token."""

    before = _without_page_number_line_above(source_text[:start])
    after = _without_page_number_line_below(source_text[end:])
    if (
        before
        and (before[-1].isalnum() or before[-1] == "_")
        and not (
            _span_starts_after_fused_footnote_marker(
                evidence_text=evidence_text,
                before=before,
            )
        )
    ):
        return False
    if after and (after[0].isalnum() or after[0] == "_"):
        return False

    evidence_begins_numeric = _evidence_begins_with_numeric_token(evidence_text)
    evidence_ends_numeric = _evidence_ends_with_numeric_token(evidence_text)

    if evidence_begins_numeric:
        if _span_starts_inside_space_grouped_number(
            evidence_text=evidence_text,
            before=before,
        ):
            return False
        if _left_context_omits_numeric_sign(before):
            return False
        if _left_context_continues_numeric_token(before):
            return False
        if _span_omits_accounting_parentheses(
            evidence_text=evidence_text,
            before=before,
            after=after,
        ):
            return False

    if evidence_ends_numeric:
        if _span_ends_inside_space_grouped_number(after=after):
            return False
        right = after.lstrip()
        while right and unicodedata.category(right[0]) == "Cf":
            right = right[1:]
        # A PDF table often flattens adjacent money cells as "$744 $1,189".
        # The second currency marker begins a new amount, not a suffix of
        # the excerpted first cell. Keep rejecting an actual trailing marker
        # ("744 $") and non-currency suffixes such as percent signs.
        next_money_cell = bool(
            after
            and after[0].isspace()
            and right
            and _is_currency_marker(right[0])
            and len(right) > 1
            and right[1].isdecimal()
        )
        if right and _is_numeric_suffix_marker(right[0]) and not next_money_cell:
            return False
        if _right_context_starts_textual_numeric_suffix(after):
            return False
        if _right_context_continues_numeric_token(after):
            return False
    if _span_omits_trailing_accounting_sign(
        evidence_text=evidence_text,
        before=before,
        after=after,
    ):
        return False
    return True


# A page number printed between two dashes, such as "- 9 -". The spaces are equal
# too: "-500 -" is a negative amount. Long dashes are left out, because the checks
# below never read one as a sign.
_PRINTED_PAGE_NUMBER = re.compile(r"([-\u2010-\u2013\u2212])([^\S\n]*)\d{1,4}\2\1")


def _without_page_number_line_above(before: str) -> str:
    """Drop a printed page number that fills the line above the span.

    Its closing dash is no sign of the number that opens the next page. The
    text above it stays, so a sign there still counts.
    """

    head, line_break, same_line = before.rpartition("\n")
    if not line_break:
        return before
    text = head.rstrip()
    line = text.rpartition("\n")[2]
    if not _PRINTED_PAGE_NUMBER.fullmatch(line.strip()):
        return before
    return f"{text[: len(text) - len(line)]}\n{same_line}"


def _without_page_number_line_below(after: str) -> str:
    """Drop a printed page number that fills the line below the span."""

    rest_of_line, line_break, below = after.partition("\n")
    if not line_break or rest_of_line.strip():
        return after
    line, _, next_page = below.lstrip().partition("\n")
    if not _PRINTED_PAGE_NUMBER.fullmatch(line.strip()):
        return after
    return f"{rest_of_line}\n{next_page}"


def _evidence_begins_with_numeric_token(evidence_text: str) -> bool:
    text = evidence_text.lstrip()
    while text and _is_currency_marker(text[0]):
        text = text[1:].lstrip()
    return bool(text and text[0].isdecimal())


def _evidence_ends_with_numeric_token(evidence_text: str) -> bool:
    text = evidence_text.rstrip()
    return bool(text and text[-1].isdecimal())


_NUMERIC_SIGN_MARKERS = frozenset(
    {
        "+",
        "-",
        "\N{PLUS-MINUS SIGN}",
        "\N{FIGURE DASH}",
        "\N{MINUS SIGN}",
        "\N{MINUS-OR-PLUS SIGN}",
        "\N{SMALL PLUS SIGN}",
        "\N{SMALL HYPHEN-MINUS}",
        "\N{FULLWIDTH PLUS SIGN}",
        "\N{FULLWIDTH HYPHEN-MINUS}",
        "\N{SUPERSCRIPT PLUS SIGN}",
        "\N{SUPERSCRIPT MINUS}",
        "\N{SUBSCRIPT PLUS SIGN}",
        "\N{SUBSCRIPT MINUS}",
    }
)
_SPACED_NUMERIC_CONNECTOR_NAME_WORDS = frozenset(
    {"ASTERISK", "CARET", "DIVISION", "MINUS", "MULTIPLICATION", "RATIO"}
)
_SPACED_NUMERIC_CONNECTOR_NAME_PHRASES = (
    "FRACTION SLASH",
    "SOLIDUS",
)


def _span_starts_inside_space_grouped_number(
    *,
    evidence_text: str,
    before: str,
) -> bool:
    text = evidence_text.lstrip()
    leading_digits = re.match(r"\d+", text)
    return bool(
        leading_digits
        and len(leading_digits.group(0)) == 3
        and len(before) >= 2
        and before[-1].isspace()
        and before[-2].isdecimal()
    )


def _span_ends_inside_space_grouped_number(*, after: str) -> bool:
    return bool(
        len(after) >= 4
        and after[0].isspace()
        and all(character.isdecimal() for character in after[1:4])
        and (len(after) == 4 or not after[4].isdecimal())
    )


def _left_context_omits_numeric_sign(before: str) -> bool:
    left = before.rstrip()
    while left:
        if unicodedata.category(left[-1]) == "Cf" or _is_currency_marker(left[-1]):
            left = left[:-1].rstrip()
            continue
        break
    return bool(left and _is_numeric_sign_marker(left[-1]))


def _left_context_continues_numeric_token(before: str) -> bool:
    separated_from_evidence = bool(before and before[-1].isspace())
    left = before.rstrip()
    connectors = ""
    while left and _is_connector_character(left[-1]):
        connectors = left[-1] + connectors
        left = left[:-1]
    connector_preceded_by_space = bool(left and left[-1].isspace())
    left = left.rstrip()
    if not connectors or not left or not left[-1].isdecimal():
        return False
    return bool(
        (not separated_from_evidence and not connector_preceded_by_space)
        or any(_is_spaced_numeric_connector(character) for character in connectors)
        or (
            connector_preceded_by_space
            and any(
                unicodedata.normalize("NFKC", character) == ":"
                for character in connectors
            )
        )
    )


def _right_context_continues_numeric_token(after: str) -> bool:
    separated_from_evidence = bool(after and after[0].isspace())
    right = after.lstrip()
    connectors = ""
    while right and _is_connector_character(right[0]):
        connectors += right[0]
        right = right[1:]
    connector_followed_by_space = bool(right and right[0].isspace())
    right = right.lstrip()
    if not connectors or not right or not right[0].isdecimal():
        return False
    return bool(
        (not separated_from_evidence and not connector_followed_by_space)
        or any(_is_spaced_numeric_connector(character) for character in connectors)
        or (
            connector_followed_by_space
            and any(
                unicodedata.normalize("NFKC", character) == ":"
                for character in connectors
            )
        )
    )


def _span_omits_accounting_parentheses(
    *,
    evidence_text: str,
    before: str,
    after: str,
) -> bool:
    left = before.rstrip()
    while left and _is_currency_marker(left[-1]):
        left = left[:-1].rstrip()
    carried_closing = evidence_text.rstrip().endswith(")")
    if carried_closing:
        return left.endswith("(")
    if (
        _is_numeric_date_label(evidence_text)
        or _is_substantive_numeric_prose(evidence_text)
    ) and not (
        # A sign outside the parentheses ("-($500 in the case of ...)") makes
        # the parenthetical a signed amount, not a clause.
        left.endswith("(") and _left_context_omits_numeric_sign(left[:-1])
    ):
        return False
    omitted_closing = after.lstrip().startswith(")")
    return bool(left.endswith("(") and omitted_closing)


def _is_numeric_date_label(text: str) -> bool:
    """Recognize a complete date-only legal effective-period label."""

    date = r"\d{1,4}/\d{1,2}/\d{1,4}"
    return bool(
        re.fullmatch(
            rf"\s*{date}(?:\s*(?:-|[\u2010-\u2015]|to)\s*{date})?\s*",
            text,
            flags=re.IGNORECASE,
        )
    )


def _span_starts_after_fused_footnote_marker(
    *,
    evidence_text: str,
    before: str,
) -> bool:
    """Recognize OCR text that fuses a one-digit footnote to sentence prose."""

    text = evidence_text.lstrip()
    lead = re.match(r"[^\W\d_]+", text)
    words = re.findall(r"[^\W\d_]+", text)
    left_context = before[:-1].rstrip()
    follows_document_boundary = bool(
        re.search(r"\$\d[\d,]*(?:\.\d+)?$", left_context)
        or left_context.endswith((".", "!", "?"))
    )
    return bool(
        lead
        and lead.group(0) == "The"
        and len(words) >= 4
        and len(before) >= 2
        and before[-1] in "123456789"
        and before[-2].isspace()
        and left_context
        and follows_document_boundary
    )


def _is_substantive_numeric_prose(text: str) -> bool:
    """Distinguish a parenthesized legal clause from accounting notation."""

    normalized = re.sub(r"\s+", " ", text).strip()
    return bool(
        re.fullmatch(
            r"\d+(?:\.\d+)?%\s+of\s+\w+\s+meals\s+(?:a|per)\s+"
            r"(?:day|week|month|year)",
            normalized,
            flags=re.IGNORECASE,
        )
        or re.fullmatch(
            r"\d+\s+(?:days?|weeks?|months?|years?)\s+or\s+the\s+period\s+"
            r"for\s+which\b.+",
            normalized,
            flags=re.IGNORECASE,
        )
        # The Code's alternative-amount parenthetical: "$80,000 ($160,000 in
        # the case of a joint return)". The parentheses close a clause, not a
        # negative amount.
        or re.fullmatch(
            r"\$?\d[\d,]*(?:\.\d+)?\s+in\s+the\s+case\s+of\s+[^\W\d_].*",
            normalized,
            flags=re.IGNORECASE,
        )
    )


def _span_omits_trailing_accounting_sign(
    *,
    evidence_text: str,
    before: str,
    after: str,
) -> bool:
    del evidence_text, before
    if not after or after[0].isspace():
        return False
    right = after
    while right and unicodedata.category(right[0]) == "Cf":
        right = right[1:]
    return bool(right and _is_numeric_sign_marker(right[0]))


def _is_currency_marker(character: str) -> bool:
    return unicodedata.category(character) == "Sc"


def _is_connector_character(character: str) -> bool:
    return bool(
        not character.isspace() and not character.isalnum() and character != "_"
    )


def _is_spaced_numeric_connector(character: str) -> bool:
    normalized = unicodedata.normalize("NFKC", character)
    if (
        normalized in "/*^+-"
        or character == "\N{EN DASH}"
        or _is_numeric_sign_marker(character)
    ):
        return True
    name = unicodedata.name(character, "")
    name_words = frozenset(name.split())
    return bool(
        name_words & _SPACED_NUMERIC_CONNECTOR_NAME_WORDS
        or any(phrase in name for phrase in _SPACED_NUMERIC_CONNECTOR_NAME_PHRASES)
    )


def _is_numeric_suffix_marker(character: str) -> bool:
    if _is_currency_marker(character):
        return True
    name = unicodedata.name(character, "")
    return any(
        phrase in name
        for phrase in ("PERCENT SIGN", "PER MILLE SIGN", "PER TEN THOUSAND SIGN")
    )


def _is_numeric_sign_marker(character: str) -> bool:
    if character in _NUMERIC_SIGN_MARKERS:
        return True
    normalized = unicodedata.normalize("NFKC", character)
    if normalized in "+-":
        return True
    name = unicodedata.name(character, "")
    return any(word in name.split() for word in ("HYPHEN", "MINUS", "PLUS"))


def _right_context_starts_textual_numeric_suffix(after: str) -> bool:
    # Read only as far as the longest suffix could reach: separators, then at
    # most 40 significant characters. The match below is anchored, so this is
    # exact, and it keeps each boundary check independent of the text length.
    prefix: list[str] = []
    significant = 0
    for character in after:
        if (
            character.isspace()
            or unicodedata.category(character) == "Cf"
            or _is_hyphen_marker(character)
        ):
            prefix.append(" ")
            continue
        prefix.append(character)
        significant += 1
        if significant >= 40:
            break
    normalized = "".join(prefix)
    return bool(
        re.match(
            r"\s*(?:"
            r"per\s+cent|percent(?:age)?s?|"
            r"per\s+mille|per\s+ten\s+thousand|"
            r"basis\s+points?|bps"
            r")\b",
            normalized,
            flags=re.IGNORECASE,
        )
    )


def _is_hyphen_marker(character: str) -> bool:
    normalized = unicodedata.normalize("NFKC", character)
    return bool(
        normalized == "-" or "HYPHEN" in unicodedata.name(character, "").split()
    )


_ALPHA_SUBSECTION_RANGE_RE = re.compile(
    r"\((?P<start>[a-z])\)\s*(?P<separator>[^\w\s])\s*"
    r"\((?P<end>[a-z])\)"
)
_NUMERIC_PARENT_ALPHA_RANGE_RE = re.compile(
    r"\((?P<parent>\d+)\)\s*\((?P<start>[a-z])\)\s*"
    r"(?P<separator>[^\w\s])\s*\((?P<end>[a-z])\)"
)
_STRUCTURAL_COORDINATE_TOKEN = r"(?:\d+|[a-z]|[IVXLCDM]|[ivxlcdmIVXLCDM]{2,})"
_NUMERIC_PARENT_ALPHA_SINGLETON_RE = re.compile(
    r"\((?P<parent>\d+)\)\s*\((?P<child>[a-z])\)"
    rf"(?!\s*\({_STRUCTURAL_COORDINATE_TOKEN}\))"
)
_DEEPER_ROMAN_COORDINATE_RE = re.compile(
    r"(?P<outer_chain>(?:\(\d+\)\s*)*)"
    r"\((?P<parent>[a-z])\)(?P<numeric_chain>(?:\s*\(\d+\))*)\s*"
    r"\((?P<start>[ivxlcdmIVXLCDM]+)\)"
    r"(?:\s*(?P<separator>[^\w\s])\s*"
    r"\((?P<end>[ivxlcdmIVXLCDM]+)\))?"
)
# One citation of a Roman item under an uppercase paragraph: (b)(1)(A)(i).
_UPPERCASE_ROMAN_CITATION_RE = re.compile(
    r"[^()]*\(([a-z])\)\s*\((\d+)\)\s*\(([A-Z])\)\s*\([ivxlcdm]+\)[^()]*"
)
_SUBSECTION_RANGE_SEPARATORS = frozenset(
    {
        "-",  # HYPHEN-MINUS
        "\u2010",  # HYPHEN
        "\u2011",  # NON-BREAKING HYPHEN
        "\u2012",  # FIGURE DASH
        "\u2013",  # EN DASH
        "\u2014",  # EM DASH
        "\u2015",  # HORIZONTAL BAR
        "\u2212",  # MINUS SIGN
        "\uff0d",  # FULLWIDTH HYPHEN-MINUS
    }
)
_UNRESOLVED_NUMERIC_ALPHA_PARENT = "<unresolved>"


def _is_subsection_range_separator(character: str) -> bool:
    """Recognize legal hyphen/dash glyphs without admitting other punctuation."""
    return character in _SUBSECTION_RANGE_SEPARATORS


def _canonical_roman_value(token: str) -> int | None:
    """Return a bounded canonical Roman value, independent of source case."""
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    upper = token.upper()
    total = 0
    previous = 0
    for character in reversed(upper):
        value = values[character]
        if value < previous:
            total -= value
        else:
            total += value
            previous = value
    if not 0 < total <= 3999:
        return None

    remainder = total
    rendered = []
    for value, numeral in (
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ):
        count, remainder = divmod(remainder, value)
        rendered.append(numeral * count)
    return total if "".join(rendered) == upper else None


def _canonical_roman_marker(value: int) -> str:
    """Render a validated Roman coordinate in its normalized lowercase form."""
    remainder = value
    rendered = []
    for number, numeral in (
        (1000, "m"),
        (900, "cm"),
        (500, "d"),
        (400, "cd"),
        (100, "c"),
        (90, "xc"),
        (50, "l"),
        (40, "xl"),
        (10, "x"),
        (9, "ix"),
        (5, "v"),
        (4, "iv"),
        (1, "i"),
    ):
        count, remainder = divmod(remainder, number)
        rendered.append(numeral * count)
    return "".join(rendered)


def _deeper_roman_match_markers(match: re.Match[str]) -> frozenset[str]:
    """Expand one canonical singleton/range, failing closed on malformed ranges."""
    start = _canonical_roman_value(match.group("start"))
    if start is None:
        return frozenset()
    end_token = match.group("end")
    if end_token is None:
        return frozenset({_canonical_roman_marker(start)})
    separator = match.group("separator")
    end = _canonical_roman_value(end_token)
    if (
        separator is None
        or not _is_subsection_range_separator(separator)
        or end is None
        or start > end
        or end - start > 100
    ):
        return frozenset()
    return frozenset(_canonical_roman_marker(value) for value in range(start, end + 1))


def _rule_source_deeper_roman_scope(
    rule_source: str,
) -> dict[tuple[str, ...], frozenset[str] | None]:
    """Parse exact Roman children with their complete alpha/numeric ownership."""
    scope: dict[tuple[str, ...], set[str] | None] = {}
    for match in _DEEPER_ROMAN_COORDINATE_RE.finditer(rule_source):
        chain = (
            *re.findall(r"\((\d+)\)", match.group("outer_chain")),
            match.group("parent"),
            *re.findall(r"\((\d+)\)", match.group("numeric_chain")),
        )
        markers = _deeper_roman_match_markers(match)
        if not markers:
            scope[chain] = None
        elif scope.get(chain, set()) is not None:
            current = scope.setdefault(chain, set())
            assert isinstance(current, set)
            current.update(markers)
        item = re.match(r"\s*\(([ivxlcdm]+)\)", rule_source[match.end() :])
        if match.group("start").isupper() and item is not None:
            # In (b)(6)(I)(i), (I) can also be a paragraph with an item (i).
            paragraph = (*chain, match.group("start"))
            scope[paragraph] = (scope.get(paragraph) or set()) | {item.group(1)}
    return {
        chain: None if markers is None else frozenset(markers)
        for chain, markers in scope.items()
    }


def _roman_chain_alpha_parent(chain: tuple[str, ...]) -> str:
    """Return the single alphabetic owner retained in a Roman coordinate chain."""
    return next(coordinate for coordinate in chain if not coordinate.isdigit())


def _rule_source_broad_structural_chains(
    rule_source: str,
) -> frozenset[tuple[str, ...]]:
    """Retain broad numeric/alpha ancestry at arbitrary structural depth."""
    chains: set[tuple[str, ...]] = set()
    coordinate_pattern = re.compile(
        r"\((?P<coordinate>\d+|[a-z]|[ivxlcdmIVXLCDM]{2,}|[IVXLCDM])\)"
    )
    groups: list[tuple[int, int, tuple[str, ...]]] = []
    current: list[re.Match[str]] = []
    for match in coordinate_pattern.finditer(rule_source):
        if current and rule_source[current[-1].end() : match.start()].strip():
            groups.append(
                (
                    current[0].start(),
                    current[-1].end(),
                    tuple(item.group("coordinate") for item in current),
                )
            )
            current = []
        current.append(match)
    if current:
        groups.append(
            (
                current[0].start(),
                current[-1].end(),
                tuple(item.group("coordinate") for item in current),
            )
        )

    previous_end: int | None = None
    previous_chain: tuple[str, ...] | None = None
    connected_range_active = False
    connected_range_chains: set[tuple[str, ...]] = set()
    for start, end, coordinates in groups:
        gap = "" if previous_end is None else rule_source[previous_end:start].strip()
        if len(gap) == 1 and (_is_subsection_range_separator(gap) or gap == "/"):
            if connected_range_active:
                chains.difference_update(connected_range_chains)
                connected_range_chains.clear()
                previous_chain = None
                previous_end = end
                continue
            suffix = coordinates[0] if len(coordinates) == 1 else None
            range_values: list[str] = []
            if (
                previous_chain is not None
                and _is_subsection_range_separator(gap)
                and suffix is not None
            ):
                if previous_chain[-1].isdigit() and suffix.isdigit():
                    if len(previous_chain[-1]) <= 10 and len(suffix) <= 10:
                        range_start = int(previous_chain[-1])
                        range_end = int(suffix)
                        if range_start <= range_end and range_end - range_start <= 100:
                            range_values = [
                                str(value)
                                for value in range(range_start, range_end + 1)
                            ]
                elif (
                    re.fullmatch(r"[a-z]", previous_chain[-1]) is not None
                    and re.fullmatch(r"[a-z]", suffix) is not None
                ):
                    range_start = ord(previous_chain[-1])
                    range_end = ord(suffix)
                    if range_start <= range_end and range_end - range_start <= 25:
                        range_values = [
                            chr(value) for value in range(range_start, range_end + 1)
                        ]
            if previous_chain is not None:
                chains.discard(previous_chain)
            if range_values:
                prefix = previous_chain[:-1]
                connected_range_chains = {(*prefix, value) for value in range_values}
                chains.update(connected_range_chains)
                previous_chain = (*prefix, range_values[-1])
            else:
                previous_chain = None
            connected_range_active = True
            previous_end = end
            continue

        connected_range_active = False
        connected_range_chains.clear()

        if gap == "," and len(coordinates) == 1:
            if (
                previous_chain is not None
                and previous_chain[-1].isdigit() == coordinates[0].isdigit()
            ):
                shorthand = (*previous_chain[:-1], coordinates[0])
                chains.add(shorthand)
                previous_chain = shorthand
            else:
                previous_chain = None
            previous_end = end
            continue

        alpha_coordinates = [
            coordinate for coordinate in coordinates if not coordinate.isdigit()
        ]
        chain = (
            coordinates
            if len(alpha_coordinates) == 1
            and re.fullmatch(r"[a-z]", alpha_coordinates[0]) is not None
            else None
        )
        if chain is not None:
            chains.add(chain)
        previous_chain = chain
        previous_end = end
    return frozenset(chains)


def _expanded_alpha_subsection_range_markers(value: str) -> frozenset[str]:
    """Expand bounded ascending single-letter subsection ranges."""
    expanded: set[str] = set()
    for match in _ALPHA_SUBSECTION_RANGE_RE.finditer(value):
        if not _is_subsection_range_separator(match.group("separator")):
            continue
        start = ord(match.group("start"))
        end = ord(match.group("end"))
        if start <= end and end - start <= 25:
            expanded.update(chr(codepoint) for codepoint in range(start, end + 1))
    return frozenset(expanded)


def _numeric_parent_alpha_range_match_markers(
    segment: str,
    match: re.Match[str],
) -> frozenset[str]:
    """Return a direct alphabetic child range or fail closed for nested/Roman use."""
    prefix = segment[: match.start()]
    if re.search(rf"\({_STRUCTURAL_COORDINATE_TOKEN}\)\s*$", prefix):
        return frozenset()
    return _expanded_alpha_subsection_range_markers(match.group(0))


def _masked_numeric_parent_alpha_segment(
    segment: str,
) -> tuple[str, dict[str, set[str]], str | None]:
    """Mask handled direct numeric-parent alpha coordinates in one segment."""
    masked = segment
    scope: dict[str, set[str]] = {}
    rightmost_parent: tuple[int, str] | None = None
    for match in reversed(list(_NUMERIC_PARENT_ALPHA_RANGE_RE.finditer(masked))):
        markers = _numeric_parent_alpha_range_match_markers(masked, match)
        if not markers:
            continue
        scope.setdefault(match.group("parent"), set()).update(markers)
        if rightmost_parent is None or match.end() > rightmost_parent[0]:
            rightmost_parent = (match.end(), match.group("parent"))
        masked = (
            masked[: match.start()]
            + " " * (match.end() - match.start())
            + masked[match.end() :]
        )
    for match in reversed(list(_NUMERIC_PARENT_ALPHA_SINGLETON_RE.finditer(masked))):
        prefix = masked[: match.start()]
        if re.search(rf"\({_STRUCTURAL_COORDINATE_TOKEN}\)\s*$", prefix):
            continue
        scope.setdefault(match.group("parent"), set()).add(match.group("child"))
        if rightmost_parent is None or match.end() > rightmost_parent[0]:
            rightmost_parent = (match.end(), match.group("parent"))
        masked = (
            masked[: match.start()]
            + " " * (match.end() - match.start())
            + masked[match.end() :]
        )
    if rightmost_parent is not None and re.search(
        rf"\({_STRUCTURAL_COORDINATE_TOKEN}\)",
        masked[rightmost_parent[0] :],
    ):
        rightmost_parent = None
    return masked, scope, None if rightmost_parent is None else rightmost_parent[1]


def _masked_deeper_roman_segment(segment: str) -> tuple[str, frozenset[str]]:
    """Mask unsupported deeper Roman coordinates while preserving other scope."""
    masked = segment
    parents: set[str] = set()
    for match in reversed(list(_DEEPER_ROMAN_COORDINATE_RE.finditer(segment))):
        parents.add(match.group("parent"))
        masked = (
            masked[: match.start()]
            + " " * (match.end() - match.start())
            + masked[match.end() :]
        )
    return masked, frozenset(parents)


def _masked_numeric_parent_alpha_segments(
    rule_source: str,
) -> list[tuple[str, dict[str, set[str]]]]:
    """Mask direct coordinates and carry exact alpha comma shorthand ownership."""
    results: list[tuple[str, dict[str, set[str]]]] = []
    current_parent: str | None = None
    carry_blocked = False
    for raw_segment in str(rule_source).split(","):
        masked, segment_scope, rightmost_parent = _masked_numeric_parent_alpha_segment(
            raw_segment
        )
        if segment_scope:
            current_parent = rightmost_parent
            carry_blocked = rightmost_parent is None
        elif shorthand := re.fullmatch(
            r"\s*\((?P<child>[a-z])\)\s*",
            raw_segment,
        ):
            if current_parent is not None:
                segment_scope = {current_parent: {shorthand.group("child")}}
                masked = " " * len(raw_segment)
            elif carry_blocked:
                segment_scope = {
                    _UNRESOLVED_NUMERIC_ALPHA_PARENT: {shorthand.group("child")}
                }
                masked = " " * len(raw_segment)
        else:
            current_parent = None
            carry_blocked = False
        results.append((masked, segment_scope))
    return results


def _rule_source_numeric_parent_alpha_scope(
    rule_source: str,
) -> dict[str, frozenset[str]]:
    """Parse direct numeric-parent alphabetic coordinates without flattening."""
    raw_scope: dict[str, set[str]] = {}
    for _, segment_scope in _masked_numeric_parent_alpha_segments(rule_source):
        for parent, markers in segment_scope.items():
            raw_scope.setdefault(parent, set()).update(markers)
    valid_pairs = {
        chain
        for chain in _rule_source_broad_structural_chains(rule_source)
        if len(chain) == 2 and chain[0].isdigit() and not chain[1].isdigit()
    }
    scope: dict[str, set[str]] = {}
    for parent, markers in raw_scope.items():
        if parent == _UNRESOLVED_NUMERIC_ALPHA_PARENT:
            scope.setdefault(parent, set()).update(markers)
            continue
        for marker in markers:
            if (parent, marker) in valid_pairs:
                scope.setdefault(parent, set()).add(marker)
            else:
                scope.setdefault(_UNRESOLVED_NUMERIC_ALPHA_PARENT, set()).add(marker)
    return {parent: frozenset(markers) for parent, markers in scope.items()}


_SITE_PROOF_ATOM = "axiom_encode/harness/proof_validator.py:_validate_source_proof_atom"
_PROOF_EVIDENCE_WHY = (
    "A proof atom ties a rule to the exact source words it implements. An "
    "excerpt that is not in the cited provision, or not in the rule's own "
    "subsection, proves nothing and can hide an invented value or condition."
)
CHECK_PROOF_EVIDENCE_NOT_FOUND = declare_check(
    "proof:source-evidence/not-found",
    title="Proof excerpt does not appear in the cited provision",
    requires=(
        "Each proof atom `source.excerpt` / `source.quote` is a contiguous "
        "verbatim span of the provision named by its `corpus_citation_path`."
    ),
    why=_PROOF_EVIDENCE_WHY,
    fix=(
        "Copy a short contiguous excerpt verbatim from the cited provision "
        "(no ellipsis, paraphrase or joined fragments), or cite the provision "
        "that holds the text."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE_PROOF_ATOM,
)
CHECK_PROOF_EVIDENCE_OUT_OF_SCOPE = declare_check(
    "proof:source-evidence/out-of-scope",
    title="Proof excerpt lies outside the rule's declared subsection",
    requires=(
        "A proof excerpt that starts with a subsection marker lies inside the "
        "subsection scope of the rule's own `source`."
    ),
    why=_PROOF_EVIDENCE_WHY,
    fix=(
        "Take the excerpt from inside the rule's declared subsection, or "
        "correct the rule's `source` to the subsection the excerpt is from."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/proof_validator.py:_proof_excerpt_subsection_scope_issues",
)


def _out_of_scope_issue(
    *,
    label: str,
    field: str,
    rule_source: str,
    marker: str,
    evidence_text: str,
) -> ValidationIssue:
    return ValidationIssue(
        "Proof source evidence not found: "
        f"{label} `source.{field}` appears outside the rule's declared "
        f"subsection scope `{rule_source}` (excerpt begins at `({marker})`).",
        check=CHECK_PROOF_EVIDENCE_OUT_OF_SCOPE,
        subject=IssueSubject(clause=rule_source, field=f"{label} source.{field}"),
        expected=f"excerpt inside {rule_source}",
        found=f"excerpt begins at ({marker})",
        evidence=evidence_text,
    )


def _proof_excerpt_subsection_scope_issues(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: Any,
    label: str,
    field: str,
    corpus_citation_path: str = "",
) -> list[str]:
    """Reject an explicit excerpt marker outside the rule citation."""
    if not isinstance(rule_source, str):
        return []
    if any(
        in_scope(
            source_text=source_text,
            evidence_text=evidence_text,
            rule_source=rule_source,
            corpus_citation_path=corpus_citation_path,
        )
        for in_scope in (
            _leaf_paragraph_roman_excerpt_is_in_scope,
            _us_code_unit_excerpt_is_in_scope,
            cites_the_capital_letter_that_opens,
            stands_in_what_the_regulation_source_cites,
        )
    ):
        return []
    left_out = next(
        filter(
            None,
            (
                leaves_out(
                    source_text=source_text,
                    evidence_text=evidence_text,
                    rule_source=rule_source,
                    corpus_citation_path=corpus_citation_path,
                )
                for leaves_out in (
                    item_that_the_source_leaves_out,
                    item_that_the_regulation_source_leaves_out,
                )
            ),
        ),
        None,
    )
    if left_out is not None:
        return [
            _out_of_scope_issue(
                label=label,
                field=field,
                rule_source=rule_source,
                marker=left_out,
                evidence_text=evidence_text,
            )
        ]
    scope = _rule_source_subsection_scope(rule_source)
    numeric_parent_alpha_scope = _rule_source_numeric_parent_alpha_scope(rule_source)
    declared = {
        match.group("marker")
        for match in re.finditer(r"\((?P<marker>[a-z])\)", rule_source)
    }
    excerpt_marker = re.match(r"^\s*\((?P<marker>[a-z])\)(?:\s|$)", evidence_text)
    marker = excerpt_marker.group("marker") if excerpt_marker is not None else None
    parent_scoped_markers = {
        child for children in numeric_parent_alpha_scope.values() for child in children
    }
    unresolved_parent_scoped_markers = numeric_parent_alpha_scope.get(
        _UNRESOLVED_NUMERIC_ALPHA_PARENT,
        frozenset(),
    )
    if marker is not None and marker in unresolved_parent_scoped_markers:
        resolved_numeric_parent_alpha_scope = {
            parent: children
            for parent, children in numeric_parent_alpha_scope.items()
            if parent != _UNRESOLVED_NUMERIC_ALPHA_PARENT
        }
        if marker in {
            child
            for children in resolved_numeric_parent_alpha_scope.values()
            for child in children
        } and _is_alpha_marker_in_declared_numeric_parent_scope(
            source_text=source_text,
            evidence_text=evidence_text,
            marker=marker,
            scope=resolved_numeric_parent_alpha_scope,
        ):
            return []
        authoritative_broad_chains = _rule_source_broad_structural_chains(rule_source)
        if (
            marker,
        ) in authoritative_broad_chains and _source_evidence_is_direct_alpha_header(
            source_text=source_text,
            evidence_text=evidence_text,
        ):
            return []
        return [
            _out_of_scope_issue(
                label=label,
                field=field,
                rule_source=rule_source,
                marker=marker,
                evidence_text=evidence_text,
            )
        ]
    if marker is not None and marker in parent_scoped_markers and marker not in scope:
        if _is_alpha_marker_in_declared_numeric_parent_scope(
            source_text=source_text,
            evidence_text=evidence_text,
            marker=marker,
            scope=numeric_parent_alpha_scope,
        ):
            return []
        return [
            _out_of_scope_issue(
                label=label,
                field=field,
                rule_source=rule_source,
                marker=marker,
                evidence_text=evidence_text,
            )
        ]
    deeper_roman_scope = _rule_source_deeper_roman_scope(rule_source)
    deeper_roman_parents = frozenset(
        _roman_chain_alpha_parent(chain) for chain in deeper_roman_scope
    )
    independently_broad = (
        marker is not None and marker in scope and scope[marker] is None
    )
    roman_evidence_marker = re.match(
        r"^\s*\([a-z]\)\s*\((?P<marker>[ivxlcdmIVXLCDM]+)\)(?:\s|$)",
        evidence_text,
    ) or re.match(
        r"^\s*\((?P<marker>[ivxlcdmIVXLCDM]+)\)(?:\s|$)",
        evidence_text,
    )
    source_chain = _source_roman_evidence_chain(
        source_text=source_text,
        evidence_text=evidence_text,
    )
    cited_owner = _UPPERCASE_ROMAN_CITATION_RE.fullmatch(rule_source)
    if (
        roman_evidence_marker is not None
        and cited_owner is not None
        and source_chain is not None
        and source_chain[-1].isupper()
        and source_chain != cited_owner.groups()
    ):
        # The text itself puts the item under another uppercase paragraph.
        return [
            _out_of_scope_issue(
                label=label,
                field=field,
                rule_source=rule_source,
                marker=roman_evidence_marker.group("marker"),
                evidence_text=evidence_text,
            )
        ]
    verified_broad_alpha = independently_broad and (
        _source_text_is_exact_evidence_scalar(source_text, evidence_text)
        or _source_evidence_is_direct_alpha_header(
            source_text=source_text,
            evidence_text=evidence_text,
        )
    )
    roman_marker_is_authorized = False
    if (
        deeper_roman_parents
        and roman_evidence_marker is not None
        and not verified_broad_alpha
    ):
        roman_marker = roman_evidence_marker.group("marker")
        normalized_roman_marker = _canonical_roman_value(roman_marker)
        broad_roman_chains = set(_rule_source_broad_structural_chains(rule_source))
        broad_roman_parents = {
            _roman_chain_alpha_parent(chain) for chain in broad_roman_chains
        }
        matching_broad_chains = (
            []
            if source_chain is None
            else [
                chain
                for chain in broad_roman_chains
                if source_chain[: len(chain)] == chain
            ]
        )
        broad_roman_parent = (
            source_chain is not None
            and len(matching_broad_chains) == 1
            and normalized_roman_marker is not None
            and _source_roman_coordinate_occurrence_count(
                source_text=source_text,
                chain=source_chain,
                marker=_canonical_roman_marker(normalized_roman_marker),
            )
            == 1
        ) or (
            source_chain is None
            and _source_text_is_exact_evidence_scalar(source_text, evidence_text)
            and len(broad_roman_chains) == 1
            and len(deeper_roman_parents) == 1
            and deeper_roman_parents <= broad_roman_parents
        )
        roman_marker_is_owned = (
            normalized_roman_marker is not None
            and _is_roman_marker_in_declared_scope(
                source_text=source_text,
                evidence_text=evidence_text,
                marker=_canonical_roman_marker(normalized_roman_marker),
                scope=deeper_roman_scope,
            )
        )
        if not broad_roman_parent and not roman_marker_is_owned:
            return [
                _out_of_scope_issue(
                    label=label,
                    field=field,
                    rule_source=rule_source,
                    marker=roman_marker,
                    evidence_text=evidence_text,
                )
            ]
        roman_marker_is_authorized = True
    if (
        marker is not None
        and marker in deeper_roman_parents
        and not independently_broad
        and not roman_marker_is_authorized
    ):
        return [
            _out_of_scope_issue(
                label=label,
                field=field,
                rule_source=rule_source,
                marker=marker,
                evidence_text=evidence_text,
            )
        ]
    if declared and marker is not None and marker not in declared:
        has_explicit_deeper_alpha_coordinate = (
            re.search(r"\([a-z]\)\s*\(\d+\)\s*\([a-z]\)", rule_source) is not None
        )
        if not has_explicit_deeper_alpha_coordinate and (
            _is_nested_alpha_marker_in_declared_numeric_scope(
                source_text=source_text,
                evidence_text=evidence_text,
                marker=marker,
                scope=scope,
            )
        ):
            return []
        return [
            _out_of_scope_issue(
                label=label,
                field=field,
                rule_source=rule_source,
                marker=marker,
                evidence_text=evidence_text,
            )
        ]

    numeric_marker = re.match(r"^\s*\((?P<marker>\d+)\)(?:\s|$)", evidence_text)
    if numeric_marker is None or not scope:
        return []
    # A broad top-level citation, such as ``(f)``, admits all of its children.
    # Only reject a numeric sibling when every declared top-level subsection is
    # itself narrowed to explicit numeric children.
    if any(children is None for children in scope.values()):
        return []
    numeric = numeric_marker.group("marker")
    declared_numeric = {
        child for children in scope.values() for child in (children or ())
    }
    if numeric in declared_numeric:
        return []
    return [
        _out_of_scope_issue(
            label=label,
            field=field,
            rule_source=rule_source,
            marker=numeric,
            evidence_text=evidence_text,
        )
    ]


def _leaf_run_of_excerpt(
    *,
    source_text: str,
    evidence_text: str,
    corpus_citation_path: str,
) -> tuple[tuple[LeafRomanItem, ...], int, int] | None:
    """Return a leaf unit's run, the index of the item that the excerpt opens
    with, and the excerpt's end.

    The excerpt must occur exactly once, as a bounded span, and the run is read
    only inside the evidence record that holds it, so another record never
    lends it an owner.
    """

    words = re.split(r"\s+", evidence_text.strip())
    evidence_pattern = r"\s+".join(re.escape(word) for word in words)
    evidence_matches = [
        match
        for match in re.finditer(evidence_pattern, source_text)
        if _source_evidence_span_is_bounded(
            evidence_text=evidence_text,
            source_text=source_text,
            start=match.start(),
            end=match.end(),
        )
    ]
    if len(evidence_matches) != 1:
        return None
    evidence_start = evidence_matches[0].start()
    record_start = source_text.rfind(
        PROOF_EVIDENCE_SEGMENT_SEPARATOR, 0, evidence_start
    )
    record_start = (
        0 if record_start < 0 else record_start + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR)
    )
    record_end = source_text.find(PROOF_EVIDENCE_SEGMENT_SEPARATOR, evidence_start)
    record_end = len(source_text) if record_end < 0 else record_end
    items = leaf_paragraph_roman_items(
        source_text,
        corpus_citation_path,
        start=record_start,
        end=record_end,
    )
    evidence_end = evidence_matches[0].end()
    if evidence_end > record_end:
        return None
    for index, item in enumerate(items):
        if item.marker_start == evidence_start:
            return items, index, evidence_end
    return None


def _leaf_paragraph_roman_excerpt_owner(
    *,
    source_text: str,
    evidence_text: str,
    corpus_citation_path: str,
) -> tuple[tuple[str, ...], str, bool] | None:
    """Return the owner chain, roman label and child flag of a roman excerpt.

    The flag says whether the excerpt runs into one of the item's own
    uppercase children.

    The excerpt's own ``corpus_citation_path`` names a leaf CFR paragraph unit
    ``.../<letter>/<number>``, and the excerpt starts at an item of the roman
    run under that unit's root (``leaf_paragraph_roman``), as
    :func:`_leaf_run_of_excerpt` locates it.
    """

    chain = leaf_paragraph_unit_chain(corpus_citation_path)
    if chain is None:
        return None
    opening = re.match(r"^\s*\((?P<marker>[ivxlcdm]+)\)(?:\s|$)", evidence_text)
    if opening is None:
        return None
    located = _leaf_run_of_excerpt(
        source_text=source_text,
        evidence_text=evidence_text,
        corpus_citation_path=corpus_citation_path,
    )
    if located is None:
        return None
    items, index, evidence_end = located
    item = items[index]
    if len(item.path) != 1 or item.label != opening.group("marker"):
        return None
    # The excerpt stays inside its item and the item's own children: it ends
    # before the next roman item of the run.
    reached = [later for later in items[index + 1 :] if later.line_start < evidence_end]
    if any(len(later.path) == 1 for later in reached):
        return None
    return chain, item.label, bool(reached)


def _us_code_unit_excerpt_is_in_scope(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> bool:
    """Admit a U.S. Code unit's list excerpt that the rule's own source covers.

    The unit's address gives the excerpt's item its full chain, such as
    ``(z)(1)(E)(ii)``. The rule's ``source`` must be one citation of the unit's
    section (`rule_source_us_code_chains`) that names the unit or an ancestor,
    the item, or a level under the item. The excerpt must end inside the cited
    item. A citation of a listed item below it covers its lead text only: a
    child that the run does not hold may stand inside that text.
    """

    unit_chain = us_code_unit_chain(corpus_citation_path)
    chains = rule_source_us_code_chains(rule_source, corpus_citation_path)
    if unit_chain is None or not chains:
        return False
    located = _leaf_run_of_excerpt(
        source_text=source_text,
        evidence_text=evidence_text,
        corpus_citation_path=corpus_citation_path,
    )
    if located is None:
        return False
    items, index, evidence_end = located
    unit = tuple(level.lower() for level in unit_chain)
    owner = (*unit, *items[index].path)
    listed = {(*unit, *item.path) for item in items}
    reached = [
        (*unit, *later.path)
        for later in items[index + 1 :]
        if later.line_start < evidence_end
    ]
    return any(
        all(path[: len(cited)] == cited for path in (owner, *reached))
        or (cited[: len(owner)] == owner and cited in listed and not reached)
        for cited in chains
    )


def _leaf_paragraph_roman_excerpt_is_in_scope(
    *,
    source_text: str,
    evidence_text: str,
    rule_source: str,
    corpus_citation_path: str,
) -> bool:
    """Admit a leaf unit's roman excerpt that the rule's own source covers.

    The rule's ``source`` must cite the unit's own CFR section once and
    nothing else, and its chains are read only after that citation
    (`rule_source_unit_scope`).

    A body that starts at its own paragraph marker holds no ancestor heading,
    so the excerpt's owner comes from the unit's citation path. The rule's
    ``source`` covers the excerpt when it names that roman item under the same
    chain (``(a)(4)(ii)`` for item (ii) of unit ``.../a/4``), or when it names
    no roman item under that chain and cites the chain itself or an ancestor
    of it (``(a)(3)`` or ``(a)`` for an item of unit ``.../a/3``). Anything
    else is left to the other scope rules.
    """

    unit_scope = rule_source_unit_scope(rule_source, corpus_citation_path)
    if unit_scope is None:
        return False
    owner = _leaf_paragraph_roman_excerpt_owner(
        source_text=source_text,
        evidence_text=evidence_text,
        corpus_citation_path=corpus_citation_path,
    )
    if owner is None:
        return False
    chain, roman, holds_child = owner
    deeper_roman_scope = _rule_source_deeper_roman_scope(unit_scope)
    if chain in deeper_roman_scope:
        children = deeper_roman_scope[chain]
        if children is None or roman not in children:
            return False
        # A rule that cites a coordinate below the roman item, such as
        # (c)(3)(i)(B), covers the item's lead text but none of its children.
        return not (
            holds_child
            and re.search(
                rf"\(\s*{re.escape(roman)}\s*\)\s*\(\s*[A-Za-z0-9]+\s*\)",
                unit_scope,
            )
        )
    return any(
        len(declared) <= len(chain) and chain[: len(declared)] == declared
        for declared in _rule_source_broad_structural_chains(unit_scope)
    )


def _is_roman_marker_in_declared_scope(
    *,
    source_text: str,
    evidence_text: str,
    marker: str,
    scope: Mapping[tuple[str, ...], frozenset[str] | None],
) -> bool:
    """Require a Roman excerpt to belong to its cited alpha/numeric chain."""
    declared_chains = {
        chain
        for chain, children in scope.items()
        if children is not None and marker in children
    }
    if not declared_chains:
        return False

    if _source_text_is_exact_evidence_scalar(source_text, evidence_text):
        # Some corpus units are already the exact cited scalar, with no parent
        # headings available to resolve. Marker membership is the tightest
        # ownership proof possible for that established representation.
        return len(declared_chains) == 1

    source_chain = _source_roman_evidence_chain(
        source_text=source_text,
        evidence_text=evidence_text,
    )
    return source_chain in declared_chains and (
        _source_roman_coordinate_occurrence_count(
            source_text=source_text,
            chain=source_chain,
            marker=marker,
        )
        == 1
    )


def _source_roman_coordinate_occurrence_count(
    *,
    source_text: str,
    chain: tuple[str, ...],
    marker: str,
) -> int:
    """Count a complete Roman coordinate without carrying ancestry across records."""
    count = 0
    header_pattern = re.compile(
        r"(?m)^(?P<indent>[ \t]*)"
        r"\((?P<marker>\d+|[ivxlcdmIVXLCDM]{2,}|[IVXLCDM]|[a-z])\)"
        r"[ \t]+"
    )
    for record in source_text.split(PROOF_EVIDENCE_SEGMENT_SEPARATOR):
        stack: list[tuple[int, str]] = []
        for header in header_pattern.finditer(record):
            indent = len(header.group("indent").expandtabs(2))
            while stack and indent <= stack[-1][0]:
                stack.pop()
            raw_marker = header.group("marker")
            roman_value = (
                _canonical_roman_value(raw_marker)
                if re.fullmatch(r"[ivxlcdmIVXLCDM]+", raw_marker) is not None
                else None
            )
            if (
                tuple(value for _, value in stack) == chain
                and roman_value is not None
                and _canonical_roman_marker(roman_value) == marker
            ):
                count += 1
            stack.append((indent, raw_marker))
    return count + sum(
        1
        for flattened_chain, flattened_marker, _ in (
            _source_flattened_roman_coordinate_occurrences(source_text)
        )
        if flattened_chain == chain and flattened_marker == marker
    )


def _source_flattened_roman_coordinate_occurrences(
    source_text: str,
) -> list[tuple[tuple[str, ...], str, int]]:
    """Recover unambiguous Roman ownership from flat leading coordinates.

    Some released statute text puts compound parents such as ``(1) (a)`` and
    ``(b) (i)`` at the record's baseline indentation, followed by Roman peers
    such as ``(ii)`` at that same baseline. The ordinary indentation stack must
    remain authoritative for structured text, so this fallback considers only
    baseline, line-leading coordinate bundles. It resets at every evidence
    record and numeric peer, and carries a Roman continuation only in canonical
    ascending order from an established alpha owner.
    """
    header_pattern = re.compile(
        r"(?m)^(?P<indent>[ \t]*)(?P<bundle>"
        rf"(?:\({_STRUCTURAL_COORDINATE_TOKEN}\)[ \t]*)+"
        r")"
    )
    coordinate_pattern = re.compile(rf"\((?P<value>{_STRUCTURAL_COORDINATE_TOKEN})\)")
    occurrences: list[tuple[tuple[str, ...], str, int]] = []
    record_offset = 0
    for record in source_text.split(PROOF_EVIDENCE_SEGMENT_SEPARATOR):
        headers = list(header_pattern.finditer(record))
        baseline_indent = min(
            (len(header.group("indent").expandtabs(2)) for header in headers),
            default=None,
        )
        numeric_prefix: tuple[str, ...] = ()
        current_chain: tuple[str, ...] | None = None
        next_roman_value = 1
        roman_sequence_established = False
        for header_index, header in enumerate(headers):
            indent = len(header.group("indent").expandtabs(2))
            if baseline_indent is None or indent != baseline_indent:
                continue
            tokens = [
                match.group("value")
                for match in coordinate_pattern.finditer(header.group("bundle"))
            ]
            if not tokens:
                continue
            header_start = record_offset + header.start("bundle")
            if len(tokens) == 1:
                token = tokens[0]
                if token.isdigit():
                    numeric_prefix = (token,)
                    current_chain = None
                    next_roman_value = 1
                    roman_sequence_established = False
                    continue
                roman_value = (
                    _canonical_roman_value(token)
                    if re.fullmatch(r"[ivxlcdmIVXLCDM]+", token) is not None
                    else None
                )
                ambiguous_lower_alpha = len(token) == 1 and token.islower()
                has_roman_successor = False
                has_direct_alpha_progression = False
                if ambiguous_lower_alpha and roman_value is not None:
                    for successor in headers[header_index + 1 :]:
                        successor_indent = len(successor.group("indent").expandtabs(2))
                        if successor_indent != baseline_indent:
                            continue
                        successor_tokens = [
                            match.group("value")
                            for match in coordinate_pattern.finditer(
                                successor.group("bundle")
                            )
                        ]
                        successor_roman_value = (
                            _canonical_roman_value(successor_tokens[0])
                            if len(successor_tokens) == 1
                            and re.fullmatch(r"[ivxlcdmIVXLCDM]+", successor_tokens[0])
                            is not None
                            else None
                        )
                        has_roman_successor = successor_roman_value == roman_value + 1
                        owner_alpha_index = next(
                            (
                                index
                                for index, coordinate in enumerate(current_chain or ())
                                if len(coordinate) == 1 and coordinate.islower()
                            ),
                            None,
                        )
                        owner_alpha = (
                            current_chain[owner_alpha_index]
                            if current_chain is not None
                            and owner_alpha_index is not None
                            else None
                        )
                        successor_alpha_index = next(
                            (
                                index
                                for index, coordinate in enumerate(successor_tokens)
                                if not coordinate.isdigit()
                            ),
                            None,
                        )
                        successor_alpha = (
                            successor_tokens[successor_alpha_index]
                            if successor_alpha_index is not None
                            else None
                        )
                        successor_owner_prefix = (
                            tuple(successor_tokens[:successor_alpha_index])
                            if successor_alpha_index is not None
                            else ()
                        )
                        successor_suffix = (
                            successor_tokens[successor_alpha_index + 1 :]
                            if successor_alpha_index is not None
                            else []
                        )
                        successor_roman_suffix = (
                            successor_suffix[-1]
                            if successor_suffix
                            and re.fullmatch(r"[ivxlcdmIVXLCDM]+", successor_suffix[-1])
                            is not None
                            else None
                        )
                        successor_numeric_suffix = (
                            successor_suffix[:-1]
                            if successor_roman_suffix is not None
                            else successor_suffix
                        )
                        has_direct_alpha_progression = (
                            owner_alpha is not None
                            and successor_alpha is not None
                            and len(successor_alpha) == 1
                            and successor_alpha.islower()
                            and (
                                not successor_owner_prefix
                                or successor_owner_prefix
                                == current_chain[:owner_alpha_index]
                            )
                            and all(
                                coordinate.isdigit()
                                for coordinate in successor_numeric_suffix
                            )
                            and ord(token) == ord(owner_alpha) + 1
                            and ord(successor_alpha) == ord(token) + 1
                        )
                        break
                if (
                    current_chain is not None
                    and roman_value == next_roman_value
                    and not has_direct_alpha_progression
                    and (
                        not ambiguous_lower_alpha
                        or roman_sequence_established
                        or has_roman_successor
                    )
                ):
                    marker = _canonical_roman_marker(roman_value)
                    occurrences.append((current_chain, marker, header_start))
                    next_roman_value = roman_value + 1
                    roman_sequence_established = True
                    continue
                if len(token) == 1 and token.islower() and numeric_prefix:
                    current_chain = (*numeric_prefix, token)
                    next_roman_value = 1
                    roman_sequence_established = False
                else:
                    current_chain = None
                    next_roman_value = 1
                    roman_sequence_established = False
                continue

            alpha_index = next(
                (index for index, token in enumerate(tokens) if not token.isdigit()),
                None,
            )
            if alpha_index is None:
                numeric_prefix = tuple(tokens)
                current_chain = None
                next_roman_value = 1
                roman_sequence_established = False
                continue
            alpha = tokens[alpha_index]
            explicit_numeric_prefix = tuple(tokens[:alpha_index])
            owner_prefix = explicit_numeric_prefix or numeric_prefix
            suffix = tokens[alpha_index + 1 :]
            roman_token = (
                suffix[-1]
                if suffix
                and re.fullmatch(r"[ivxlcdmIVXLCDM]+", suffix[-1]) is not None
                and all(token.isdigit() for token in suffix[:-1])
                else None
            )
            numeric_suffix = suffix[:-1] if roman_token is not None else suffix
            if (
                not owner_prefix
                or len(alpha) != 1
                or not alpha.islower()
                or not all(token.isdigit() for token in numeric_suffix)
            ):
                current_chain = None
                next_roman_value = 1
                roman_sequence_established = False
                continue
            numeric_prefix = owner_prefix
            current_chain = (*owner_prefix, alpha, *numeric_suffix)
            next_roman_value = 1
            roman_sequence_established = False
            if roman_token is None:
                continue
            roman_value = _canonical_roman_value(roman_token)
            if roman_value is None:
                current_chain = None
                roman_sequence_established = False
                continue
            marker = _canonical_roman_marker(roman_value)
            occurrences.append((current_chain, marker, header_start))
            next_roman_value = roman_value + 1
            roman_sequence_established = True
        record_offset += len(record) + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR)
    occurrences.extend(
        _source_flattened_roman_occurrences_with_direct_lists(source_text)
    )
    return list(dict.fromkeys(occurrences))


def _source_flattened_alpha_numeric_roman_coordinate_occurrences(
    source_text: str,
) -> list[tuple[tuple[str, ...], str, int]]:
    """Recover flat ``(a) -> (1) -> (i)`` federal-style ownership.

    Flat federal regulation text commonly places every coordinate at the same
    indentation.  This pass recognizes only alphabetic parents established in
    ascending order and Roman children established in canonical ascending
    order.  Those constraints keep an isolated Roman-looking letter or a
    numeric sibling from being assigned to the claimed parent.  An uppercase
    paragraph, as in ``(b)(1)(A)(i)``, joins the chain when it stands before
    any Roman item and the letters run in order from ``(A)``.
    """
    flat_coordinate_token = rf"(?:{_STRUCTURAL_COORDINATE_TOKEN}|[A-Z])"
    header_pattern = re.compile(
        r"(?m)^(?P<indent>[ \t]*)(?P<bundle>"
        rf"(?:\({flat_coordinate_token}\)[ \t]*)+"
        r")"
    )
    coordinate_pattern = re.compile(rf"\((?P<value>{flat_coordinate_token})\)")
    occurrences: list[tuple[tuple[str, ...], str, int]] = []
    record_offset = 0
    for record in source_text.split(PROOF_EVIDENCE_SEGMENT_SEPARATOR):
        headers = list(header_pattern.finditer(record))
        baseline_indent = min(
            (len(header.group("indent").expandtabs(2)) for header in headers),
            default=None,
        )
        baseline_headers = [
            header
            for header in headers
            if baseline_indent is not None
            and len(header.group("indent").expandtabs(2)) == baseline_indent
        ]
        alpha_parent: str | None = None
        next_alpha = "a"
        current_chain: tuple[str, ...] | None = None
        next_roman_value = 1
        roman_sequence_established = False
        alpha_sequence_started = False
        leading_numeric_owner_seen = False
        suspended_chain: tuple[str, ...] | None = None
        suspended_next_roman_value = 1
        suspended_chain_tainted = False
        for header_index, header in enumerate(baseline_headers):
            tokens = [
                match.group("value")
                for match in coordinate_pattern.finditer(header.group("bundle"))
            ]
            if len(tokens) != 1:
                if suspended_chain is not None:
                    suspended_chain_tainted = True
                alpha_parent = None
                current_chain = None
                roman_sequence_established = False
                continue
            token = tokens[0]
            successor_tokens = (
                [
                    match.group("value")
                    for match in coordinate_pattern.finditer(
                        baseline_headers[header_index + 1].group("bundle")
                    )
                ]
                if header_index + 1 < len(baseline_headers)
                else []
            )
            roman_value = (
                _canonical_roman_value(token)
                if re.fullmatch(r"[ivxlcdmIVXLCDM]+", token) is not None
                else None
            )
            successor_roman_value = (
                _canonical_roman_value(successor_tokens[0])
                if len(successor_tokens) == 1
                and re.fullmatch(r"[ivxlcdmIVXLCDM]+", successor_tokens[0]) is not None
                else None
            )
            successor_is_numeric = (
                len(successor_tokens) == 1 and successor_tokens[0].isdigit()
            )
            successor_is_expected_alpha = (
                len(successor_tokens) == 1
                and len(successor_tokens[0]) == 1
                and successor_tokens[0] == next_alpha
            )
            ambiguous_single_letter = len(token) == 1 and token.islower()
            successor_is_next_alpha_after_token = (
                len(successor_tokens) == 1
                and len(successor_tokens[0]) == 1
                and ambiguous_single_letter
                and successor_tokens[0] == chr(ord(token) + 1)
            )
            successor_is_upper_alpha = (
                len(successor_tokens) == 1
                and len(successor_tokens[0]) == 1
                and successor_tokens[0].isupper()
            )
            uppercase_roman_transition = (
                token.isupper()
                and current_chain is not None
                and len(current_chain) == 2
                and roman_value == next_roman_value
                and (
                    len(token) > 1
                    or successor_roman_value == roman_value + 1
                    or successor_is_numeric
                    or successor_is_expected_alpha
                    or successor_is_upper_alpha
                    or not successor_tokens
                )
            )
            if token.isupper() and not uppercase_roman_transition:
                if current_chain is not None and (
                    token == chr(ord(current_chain[2]) + 1)
                    if len(current_chain) == 3
                    else token == "A" and not roman_sequence_established
                ):
                    # (A) before any Roman item is a paragraph; (B) follows it.
                    current_chain = (*current_chain[:2], token)
                    next_roman_value = 1
                    roman_sequence_established = False
                    continue
                if current_chain is not None and suspended_chain is None:
                    suspended_chain = current_chain
                    suspended_next_roman_value = next_roman_value
                    # Only a Roman list begun right under the number resumes.
                    suspended_chain_tainted = (
                        len(current_chain) == 3 or not roman_sequence_established
                    )
                current_chain = None
                roman_sequence_established = False
                continue
            if (
                token.isdigit()
                and current_chain is not None
                and len(current_chain) == 3
                and not roman_sequence_established
            ):
                # A number right under (A) may open a deeper list.
                alpha_parent = None
            if suspended_chain is not None and token.isdigit():
                suspended_chain_tainted = True
                current_chain = None
                roman_sequence_established = False
                continue
            if suspended_chain is not None and roman_value is not None:
                if (
                    not suspended_chain_tainted
                    and roman_value == suspended_next_roman_value
                ):
                    current_chain = suspended_chain
                    next_roman_value = suspended_next_roman_value
                suspended_chain = None
                suspended_chain_tainted = False
            alpha_transition = (
                ambiguous_single_letter
                and token == next_alpha
                and not (leading_numeric_owner_seen and not alpha_sequence_started)
                and (
                    successor_is_numeric
                    or current_chain is None
                    or roman_value != next_roman_value
                    or successor_is_next_alpha_after_token
                )
            )
            roman_transition = (
                current_chain is not None
                and roman_value == next_roman_value
                and not alpha_transition
                and (
                    token != next_alpha
                    or successor_roman_value == roman_value + 1
                    or successor_is_numeric
                    or successor_is_upper_alpha
                )
                and (
                    not ambiguous_single_letter
                    or roman_sequence_established
                    or successor_roman_value == roman_value + 1
                    or successor_is_numeric
                    or successor_is_expected_alpha
                    or successor_is_upper_alpha
                    or not successor_tokens
                )
            )
            if alpha_transition:
                alpha_parent = token
                suspended_chain = None
                suspended_chain_tainted = False
                alpha_sequence_started = True
                next_alpha = chr(ord(token) + 1)
                current_chain = None
                next_roman_value = 1
                roman_sequence_established = False
                continue
            if token.isdigit():
                if alpha_parent is None and not alpha_sequence_started:
                    leading_numeric_owner_seen = True
                current_chain = (
                    (alpha_parent, token) if alpha_parent is not None else None
                )
                next_roman_value = 1
                roman_sequence_established = False
                continue
            if roman_transition:
                occurrences.append(
                    (
                        current_chain,
                        _canonical_roman_marker(roman_value),
                        record_offset + header.start("bundle"),
                    )
                )
                next_roman_value = roman_value + 1
                roman_sequence_established = True
                continue
            alpha_parent = None
            current_chain = None
            suspended_chain = None
            suspended_chain_tainted = False
            roman_sequence_established = False
            if ambiguous_single_letter:
                next_alpha = ""
        record_offset += len(record) + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR)
    return occurrences


def _source_flattened_roman_occurrences_with_direct_lists(
    source_text: str,
) -> list[tuple[tuple[str, ...], str, int]]:
    """The flat federal pass, with a direct Roman list on listed records only.

    Every source runs
    :func:`_source_flattened_alpha_numeric_roman_coordinate_occurrences`,
    unchanged, except the records listed in ``_FLAT_DIRECT_ROMAN_LIST_RECORDS``
    inside an exact ``str``. A ``str`` subclass can override ``split`` and its
    records' methods, so it goes to that function untouched, which calls the
    same methods in the same order as it does without the list. An exact
    ``str`` with no listed record goes there whole. One with a listed record
    is split here: each listed record runs
    :func:`_flat_direct_roman_list_record_occurrences` and every other record
    runs the unchanged pass on its own. That pass resets its state at every
    record, so each record's owners are the ones it gets in the whole source.
    """
    if type(source_text) is not str:
        return _source_flattened_alpha_numeric_roman_coordinate_occurrences(source_text)
    records = str.split(source_text, PROOF_EVIDENCE_SEGMENT_SEPARATOR)
    listed = [_flat_direct_roman_list_record_is_listed(record) for record in records]
    if not any(listed):
        return _source_flattened_alpha_numeric_roman_coordinate_occurrences(source_text)
    occurrences: list[tuple[tuple[str, ...], str, int]] = []
    record_offset = 0
    for record, record_is_listed in zip(records, listed, strict=True):
        record_occurrences = (
            _flat_direct_roman_list_record_occurrences(record)
            if record_is_listed
            else _source_flattened_alpha_numeric_roman_coordinate_occurrences(record)
        )
        occurrences.extend(
            (chain, marker, record_offset + start)
            for chain, marker, start in record_occurrences
        )
        record_offset += len(record) + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR)
    return occurrences


def _flat_direct_roman_list_record_occurrences(
    record: str,
) -> list[tuple[tuple[str, ...], str, int]]:
    """Run the flat pass on one listed record, with its direct Roman list.

    This is the pass in
    :func:`_source_flattened_alpha_numeric_roman_coordinate_occurrences` for a
    single record, plus a direct Roman list: Roman items printed directly
    under an alpha paragraph, as 42 CFR 435.554(a) prints (i)-(iv) under (a).
    Offsets are relative to the record. It runs only on a record listed in
    ``_FLAT_DIRECT_ROMAN_LIST_RECORDS``.
    """
    if not _flat_direct_roman_list_record_is_listed(record):
        raise ValueError("only a listed record can open a direct Roman list")
    flat_coordinate_token = rf"(?:{_STRUCTURAL_COORDINATE_TOKEN}|[A-Z])"
    header_pattern = re.compile(
        r"(?m)^(?P<indent>[ \t]*)(?P<bundle>"
        rf"(?:\({flat_coordinate_token}\)[ \t]*)+"
        r")"
    )
    coordinate_pattern = re.compile(rf"\((?P<value>{flat_coordinate_token})\)")
    occurrences: list[tuple[tuple[str, ...], str, int]] = []
    headers = list(header_pattern.finditer(record))
    baseline_indent = min(
        (len(header.group("indent").expandtabs(2)) for header in headers),
        default=None,
    )
    baseline_headers = [
        header
        for header in headers
        if baseline_indent is not None
        and len(header.group("indent").expandtabs(2)) == baseline_indent
    ]
    header_position = {header.start(): index for index, header in enumerate(headers)}
    alpha_prefix_length = 0
    # Only the bare, sequential alpha headers at the start of a
    # record can introduce a direct Roman list.
    for header in headers:
        if (
            alpha_prefix_length >= 26
            or header.group("bundle").strip()
            != f"({chr(ord('a') + alpha_prefix_length)})"
            or len(header.group("indent").expandtabs(2)) != baseline_indent
            or not _flat_header_starts_sentence(record, header.start("bundle"))
        ):
            break
        alpha_prefix_length += 1
    direct_list_record = (
        alpha_prefix_length > 0
        and _flat_direct_list_allows_record_prefix(record[: headers[0].start()])
        and all(
            _flat_header_has_sentence_text(record, header)
            for header in baseline_headers
        )
    )
    alpha_parent: str | None = None
    alpha_header: re.Match[str] | None = None
    next_alpha = "a"
    current_chain: tuple[str, ...] | None = None
    direct_list_start: int | None = None
    direct_list_opened = False
    next_roman_value = 1
    roman_sequence_established = False
    alpha_sequence_started = False
    leading_numeric_owner_seen = False
    suspended_chain: tuple[str, ...] | None = None
    suspended_next_roman_value = 1
    suspended_chain_tainted = False
    for header_index, header in enumerate(baseline_headers):
        tokens = [
            match.group("value")
            for match in coordinate_pattern.finditer(header.group("bundle"))
        ]
        token = tokens[0] if len(tokens) == 1 else ""
        roman_value = (
            _canonical_roman_value(token)
            if re.fullmatch(r"[ivxlcdmIVXLCDM]+", token) is not None
            else None
        )
        if direct_list_start is not None and (
            header_position[header.start()]
            != header_position[baseline_headers[header_index - 1].start()] + 1
            or _FLAT_POSSIBLE_OUTLINE_HEADER.search(
                record,
                baseline_headers[header_index - 1].end("bundle"),
                header.start(),
            )
            is not None
            or not _flat_direct_list_accepts_header(
                record, header, token, roman_value, next_alpha, next_roman_value
            )
        ):
            # Discard tentative owners and prevent later alpha transitions.
            # An unexpected header can mean the entire list was embedded.
            del occurrences[direct_list_start:]
            direct_list_start = None
            alpha_parent = None
            next_alpha = ""
            current_chain = None
            suspended_chain = None
            suspended_chain_tainted = False
            roman_sequence_established = False
            continue
        if not token:
            if suspended_chain is not None:
                suspended_chain_tainted = True
            alpha_parent = None
            current_chain = None
            roman_sequence_established = False
            continue
        successor = (
            baseline_headers[header_index + 1]
            if header_index + 1 < len(baseline_headers)
            else None
        )
        successor_tokens = (
            [
                match.group("value")
                for match in coordinate_pattern.finditer(successor.group("bundle"))
            ]
            if successor is not None
            else []
        )
        successor_roman_value = (
            _canonical_roman_value(successor_tokens[0])
            if len(successor_tokens) == 1
            and re.fullmatch(r"[ivxlcdmIVXLCDM]+", successor_tokens[0]) is not None
            else None
        )
        successor_is_numeric = (
            len(successor_tokens) == 1 and successor_tokens[0].isdigit()
        )
        successor_is_expected_alpha = (
            len(successor_tokens) == 1
            and len(successor_tokens[0]) == 1
            and successor_tokens[0] == next_alpha
        )
        ambiguous_single_letter = len(token) == 1 and token.islower()
        successor_is_next_alpha_after_token = (
            len(successor_tokens) == 1
            and len(successor_tokens[0]) == 1
            and ambiguous_single_letter
            and successor_tokens[0] == chr(ord(token) + 1)
        )
        successor_is_upper_alpha = (
            len(successor_tokens) == 1
            and len(successor_tokens[0]) == 1
            and successor_tokens[0].isupper()
        )
        uppercase_roman_transition = (
            token.isupper()
            and current_chain is not None
            and roman_value == next_roman_value
            and (
                len(token) > 1
                or successor_roman_value == roman_value + 1
                or successor_is_numeric
                or successor_is_expected_alpha
                or successor_is_upper_alpha
                or not successor_tokens
            )
        )
        if token.isupper() and not uppercase_roman_transition:
            if current_chain is not None and suspended_chain is None:
                suspended_chain = current_chain
                suspended_next_roman_value = next_roman_value
                suspended_chain_tainted = False
            current_chain = None
            roman_sequence_established = False
            continue
        if suspended_chain is not None and token.isdigit():
            suspended_chain_tainted = True
            current_chain = None
            roman_sequence_established = False
            continue
        if suspended_chain is not None and roman_value is not None:
            if (
                not suspended_chain_tainted
                and roman_value == suspended_next_roman_value
            ):
                current_chain = suspended_chain
                next_roman_value = suspended_next_roman_value
            suspended_chain = None
            suspended_chain_tainted = False
        alpha_transition = (
            ambiguous_single_letter
            and token == next_alpha
            and not (leading_numeric_owner_seen and not alpha_sequence_started)
            and (
                successor_is_numeric
                or current_chain is None
                or roman_value != next_roman_value
                or successor_is_next_alpha_after_token
            )
        )
        roman_transition = (
            current_chain is not None
            and roman_value == next_roman_value
            and not alpha_transition
            and (
                token != next_alpha
                or successor_roman_value == roman_value + 1
                or successor_is_numeric
                or successor_is_upper_alpha
            )
            and (
                not ambiguous_single_letter
                or roman_sequence_established
                or successor_roman_value == roman_value + 1
                or successor_is_numeric
                or successor_is_expected_alpha
                or successor_is_upper_alpha
                or not successor_tokens
            )
        )
        if alpha_transition:
            alpha_parent = token
            alpha_header = header
            next_alpha = chr(ord(token) + 1)
            if direct_list_opened and not _flat_direct_list_header_starts_sentence(
                record, header
            ):
                # A wrapped reference can begin with uppercase text. A
                # direct list must not make it reachable as an alpha owner.
                alpha_parent = None
                next_alpha = ""
            direct_list_start = None
            suspended_chain = None
            suspended_chain_tainted = False
            alpha_sequence_started = True
            current_chain = None
            next_roman_value = 1
            roman_sequence_established = False
            continue
        if token.isdigit():
            if alpha_parent is None and not alpha_sequence_started:
                leading_numeric_owner_seen = True
            current_chain = (alpha_parent, token) if alpha_parent is not None else None
            next_roman_value = 1
            roman_sequence_established = False
            continue
        if roman_transition:
            occurrences.append(
                (
                    current_chain,
                    _canonical_roman_marker(roman_value),
                    header.start("bundle"),
                )
            )
            next_roman_value = roman_value + 1
            roman_sequence_established = True
            continue
        if (
            direct_list_record
            and alpha_parent is not None
            and alpha_header is not None
            and current_chain is None
            and suspended_chain is None
            and token == "i"
            and successor is not None
            and successor_tokens == ["ii"]
            and header_position[successor.start()]
            == header_position[header.start()] + 1
            and _flat_direct_list_header_starts_sentence(record, successor)
            and header_position[alpha_header.start()] < alpha_prefix_length
            and header_position[header.start()]
            == header_position[alpha_header.start()] + 1
            and _flat_direct_list_has_introducer(
                record, headers[0], alpha_header, header
            )
            and not _flat_text_has_marker_outside_alpha_prefix(
                record, headers, header_position[header.start()]
            )
        ):
            # 42 CFR 435.554(a) lists Roman items directly under (a).
            # Keep their owners tentative until the list ends cleanly.
            current_chain = (alpha_parent,)
            direct_list_start = len(occurrences)
            direct_list_opened = True
            occurrences.append(
                (
                    current_chain,
                    _canonical_roman_marker(roman_value),
                    header.start("bundle"),
                )
            )
            next_roman_value = roman_value + 1
            roman_sequence_established = True
            continue
        alpha_parent = None
        current_chain = None
        suspended_chain = None
        suspended_chain_tainted = False
        roman_sequence_established = False
        if ambiguous_single_letter:
            next_alpha = ""
    if direct_list_start is not None and _FLAT_POSSIBLE_OUTLINE_HEADER.search(
        record, baseline_headers[-1].end("bundle")
    ):
        del occurrences[direct_list_start:]
    return occurrences


# Flat regulation records whose Roman items sit directly under an alpha
# paragraph, as 42 CFR 435.554(a) lists (i)-(iv) under its "Caretaker
# relative" definition. Each entry pairs the SHA-256 of the exact UTF-8 record
# the validator receives with its length in characters. Only these records can
# open a direct Roman list; a record with any other bytes, including one
# character changed, gets the owners the pass assigns without it. A tuple of
# string and integer pairs has no mutable part to reach, through
# gc.get_referents or otherwise. tests/test_flat_direct_roman_list_gate.py
# pins the listed record's owners to eCFR's paragraph hierarchy. If a second
# source needs this path, revisit the design rather than lengthen this list
# (axiom-encode#2365).
_FLAT_DIRECT_ROMAN_LIST_RECORDS: tuple[tuple[str, int], ...] = (
    # us/regulation/42/435/554 in axiom-corpus version
    # 2026-06-29-cms-2454-ifc-42-cfr-435-community-engagement-corrected-
    # r2026-07-24-self-contained-r2026-11-26-fr-page-markers, signed and
    # locked in TheAxiomFoundation/axiom-corpus#1018.
    ("1edf90a97135cdf21fb051c3cf55fbebff88b892480e70e0e601243e658e5751", 8649),
)


def _flat_direct_roman_list_record_is_listed(record: str) -> bool:
    """Whether ``record`` is exactly one of the listed records.

    Only an exact ``str`` qualifies. A subclass can override ``encode`` or
    ``__len__``, so its hash need not cover the text the patterns read.
    """
    if type(record) is not str:
        return False
    length = str.__len__(record)
    if all(length != listed for _digest, listed in _FLAT_DIRECT_ROMAN_LIST_RECORDS):
        return False
    # surrogatepass keeps the hash from raising on text main accepts.
    digest = hashlib.sha256(str.encode(record, "utf-8", "surrogatepass")).hexdigest()
    return (digest, length) in _FLAT_DIRECT_ROMAN_LIST_RECORDS


# Any short parenthesized token: a structural marker or a citation to one.
_FLAT_INLINE_MARKER = re.compile(r"\([ \t]*[^()\s]{1,8}[ \t]*\)")
_FLAT_SENTENCE_END_CHARACTERS = ".:;-\u2013\u2014"
_FLAT_CLOSING_QUOTE_CHARACTERS = "\"'\u2019\u201d"
_FLAT_OPENING_QUOTE_CHARACTERS = "\"'\u2018\u201c"
_FLAT_CURLY_DOUBLE_QUOTE = re.compile("[“”]")
_FLAT_LIST_INTRODUCER_ENDINGS = (":", "—", "-")
# Dotted and spaced coordinates can mark an intervening outline level even
# though the flat parser cannot assign owners to them.
_FLAT_POSSIBLE_OUTLINE_HEADER = re.compile(
    rf"(?m)^[ \t]*(?:(?:{_STRUCTURAL_COORDINATE_TOKEN}|[A-Z])[.)](?=[ \t]|$)"
    rf"|\([ \t]*(?:{_STRUCTURAL_COORDINATE_TOKEN}|[A-Z])[ \t]*\))"
)


def _flat_header_starts_sentence(
    record: str, start: int, *, blank_line_starts_sentence: bool = True
) -> bool:
    """Whether a line-leading marker at ``start`` opens a new paragraph.

    It does when it begins the record, follows a blank line, or follows
    sentence-final punctuation (a closing quote may intervene). A marker
    after any other text may be a wrapped cross-reference such as
    "paragraph\n(b) of this section".
    """
    index = start - 1
    newlines = 0
    while index >= 0 and record[index].isspace():
        newlines += record[index] == "\n"
        index -= 1
    if index < 0 or (blank_line_starts_sentence and newlines >= 2):
        return True
    while index >= 0 and record[index] in _FLAT_CLOSING_QUOTE_CHARACTERS:
        index -= 1
    return index >= 0 and record[index] in _FLAT_SENTENCE_END_CHARACTERS


def _flat_header_has_sentence_text(record: str, header: re.Match[str]) -> bool:
    first = record[header.end("bundle") : header.end("bundle") + 1]
    return bool(first) and (
        first.isupper() or first.isdigit() or first in _FLAT_OPENING_QUOTE_CHARACTERS
    )


def _flat_direct_list_allows_record_prefix(prefix: str) -> bool:
    lines = prefix.strip().splitlines()
    return not lines or (len(lines) == 1 and lines[0].startswith(("Sec.", "§")))


def _flat_direct_list_has_introducer(
    record: str, first_header: re.Match[str], alpha: re.Match[str], roman: re.Match[str]
) -> bool:
    if _FLAT_POSSIBLE_OUTLINE_HEADER.search(record, alpha.end("bundle"), roman.start()):
        return False
    lines = record[alpha.end("bundle") : roman.start()].splitlines()
    if not lines:
        return False
    if any(not line.strip() for line in lines):
        # The headed eCFR paragraph-per-block shape inserts a blank between
        # every line in the record. Require each block of the introduction to
        # lead into the next one, as the definitions in 435.554(a) do.
        blocks = record.strip().splitlines()
        if (
            not record[: first_header.start()].strip()
            or not all(line.strip() for line in blocks[::2])
            or any(blocks[1::2])
            or not all(
                line.rstrip().endswith(_FLAT_LIST_INTRODUCER_ENDINGS)
                for line in lines[::2]
            )
        ):
            return False
    elif not lines[-1].rstrip().endswith(_FLAT_LIST_INTRODUCER_ENDINGS):
        return False
    curly_depth = 0
    for quote in _FLAT_CURLY_DOUBLE_QUOTE.finditer(record, 0, roman.start()):
        curly_depth = curly_depth + 1 if quote[0] == "“" else max(0, curly_depth - 1)
    return curly_depth == 0 and record.count('"', 0, roman.start()) % 2 == 0


def _flat_direct_list_header_starts_sentence(
    record: str, header: re.Match[str]
) -> bool:
    return _flat_header_has_sentence_text(
        record, header
    ) and _flat_header_starts_sentence(
        record, header.start("bundle"), blank_line_starts_sentence=False
    )


def _flat_direct_list_accepts_header(
    record: str,
    header: re.Match[str],
    token: str,
    roman_value: int | None,
    next_alpha: str,
    next_roman: int,
) -> bool:
    if not token.islower() or not _flat_direct_list_header_starts_sentence(
        record, header
    ):
        return False
    # A marker that could be either the next Roman item or the next alpha
    # sibling, such as (v) under (u), leaves both possibilities unresolved.
    return (token == next_alpha) != (roman_value == next_roman)


def _flat_text_has_marker_outside_alpha_prefix(
    record: str, headers: list[re.Match[str]], roman_position: int
) -> bool:
    """Whether any marker precedes ``headers[roman_position]`` in its prose.

    Only the line-leading bundles of the headers before it are exempt.
    """
    text_start = 0
    for header in headers[:roman_position]:
        if _FLAT_INLINE_MARKER.search(record, text_start, header.start("bundle")):
            return True
        text_start = header.end("bundle")
    return (
        _FLAT_INLINE_MARKER.search(
            record, text_start, headers[roman_position].start("bundle")
        )
        is not None
    )


def _source_text_is_exact_evidence_scalar(
    source_text: str,
    evidence_text: str,
) -> bool:
    """Recognize an established corpus unit containing only the proof scalar."""
    return source_text.strip() == evidence_text.strip()


def _source_roman_evidence_chain(
    *,
    source_text: str,
    evidence_text: str,
) -> tuple[str, ...] | None:
    """Resolve one Roman excerpt's structural owner within one evidence record."""
    words = re.split(r"\s+", evidence_text.strip())
    evidence_pattern = r"\s+".join(re.escape(word) for word in words)
    evidence_matches = [
        match
        for match in re.finditer(evidence_pattern, source_text)
        if _source_evidence_span_is_bounded(
            evidence_text=evidence_text,
            source_text=source_text,
            start=match.start(),
            end=match.end(),
        )
    ]
    if len(evidence_matches) != 1:
        return None
    evidence_match = evidence_matches[0]
    record_start = source_text.rfind(
        PROOF_EVIDENCE_SEGMENT_SEPARATOR,
        0,
        evidence_match.start(),
    )
    record_start = (
        0
        if record_start < 0
        else (record_start + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR))
    )

    structural_headers = list(
        re.compile(
            r"(?m)^(?P<indent>[ \t]*)"
            r"\((?P<marker>\d+|[ivxlcdmIVXLCDM]{2,}|[IVXLCDM]|[a-z])\)"
            r"[ \t]+",
        ).finditer(source_text, record_start, evidence_match.end())
    )
    stack: list[tuple[int, str]] = []
    for header in structural_headers:
        if header.start() > evidence_match.start():
            break
        indent = len(header.group("indent").expandtabs(2))
        while stack and indent <= stack[-1][0]:
            stack.pop()
        marker_start = header.start("marker") - 1
        if marker_start == evidence_match.start():
            ancestry = tuple(value for _, value in stack)
            alpha_indexes = [
                index
                for index, coordinate in enumerate(ancestry)
                if not coordinate.isdigit()
            ]
            if len(alpha_indexes) != 1:
                break
            alpha = ancestry[alpha_indexes[0]]
            if len(alpha) != 1 or not alpha.islower():
                break
            return ancestry
        stack.append((indent, header.group("marker")))
    flattened_chains = {
        chain
        for chain, _, header_start in _source_flattened_roman_coordinate_occurrences(
            source_text
        )
        if header_start == evidence_match.start()
    }
    if len(flattened_chains) == 1:
        return next(iter(flattened_chains))
    return None


def _source_evidence_is_direct_alpha_header(
    *,
    source_text: str,
    evidence_text: str,
) -> bool:
    """Prove a Roman-looking singleton is a direct alpha header, not nested."""
    words = re.split(r"\s+", evidence_text.strip())
    evidence_pattern = r"\s+".join(re.escape(word) for word in words)
    evidence_matches = [
        match
        for match in re.finditer(evidence_pattern, source_text)
        if _source_evidence_span_is_bounded(
            evidence_text=evidence_text,
            source_text=source_text,
            start=match.start(),
            end=match.end(),
        )
    ]
    if len(evidence_matches) != 1:
        return False
    evidence_match = evidence_matches[0]
    record_start = source_text.rfind(
        PROOF_EVIDENCE_SEGMENT_SEPARATOR,
        0,
        evidence_match.start(),
    )
    record_start = (
        0
        if record_start < 0
        else (record_start + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR))
    )
    record_end = source_text.find(
        PROOF_EVIDENCE_SEGMENT_SEPARATOR,
        evidence_match.end(),
    )
    record_end = len(source_text) if record_end < 0 else record_end
    headers = list(
        re.compile(
            r"(?m)^(?P<indent>[ \t]*)"
            r"\((?P<marker>\d+|[ivxlcdmIVXLCDM]{2,}|[IVXLCDM]|[a-z])\)"
            r"[ \t]+"
        ).finditer(source_text, record_start, record_end)
    )
    evidence_header = next(
        (
            header
            for header in headers
            if header.start("marker") - 1 == evidence_match.start()
            and re.fullmatch(r"[a-z]", header.group("marker")) is not None
        ),
        None,
    )
    if evidence_header is None:
        return False
    evidence_indent = len(evidence_header.group("indent").expandtabs(2))
    direct_indent = min(
        (len(header.group("indent").expandtabs(2)) for header in headers),
        default=evidence_indent,
    )
    if evidence_indent != direct_indent:
        return False
    same_depth_same_marker = [
        header
        for header in headers
        if header.group("marker") == evidence_header.group("marker")
        and len(header.group("indent").expandtabs(2)) == evidence_indent
    ]
    if len(same_depth_same_marker) != 1:
        return False
    direct_alpha_headers = [
        header
        for header in headers
        if re.fullmatch(r"[a-z]", header.group("marker")) is not None
        and len(header.group("indent").expandtabs(2)) == evidence_indent
    ]
    if len(direct_alpha_headers) > 1:
        expected = direct_alpha_headers[0].group("marker")
        ordered_headers = []
        previous_header = None
        for header in direct_alpha_headers:
            if header.group("marker") != expected:
                if previous_header is None or not any(
                    previous_header.start() < nested.start() < header.start()
                    and len(nested.group("indent").expandtabs(2)) > evidence_indent
                    for nested in headers
                ):
                    break
                expected = header.group("marker")
            ordered_headers.append(header)
            expected = chr(ord(expected) + 1)
            previous_header = header
        if evidence_header not in ordered_headers:
            return False
    prior_same_depth_numerics = [
        header
        for header in headers
        if header.start() < evidence_header.start()
        and header.group("marker").isdigit()
        and len(header.group("indent").expandtabs(2)) == evidence_indent
    ]
    if not prior_same_depth_numerics:
        return True
    prior_numeric = prior_same_depth_numerics[-1]
    return any(
        prior_numeric.start() < header.start() < evidence_header.start()
        and len(header.group("indent").expandtabs(2)) > evidence_indent
        for header in headers
    )


def _is_alpha_marker_in_declared_numeric_parent_scope(
    *,
    source_text: str,
    evidence_text: str,
    marker: str,
    scope: Mapping[str, frozenset[str]],
) -> bool:
    """Match a ranged alpha child to its declared numeric parent in the source."""
    words = re.split(r"\s+", evidence_text.strip())
    evidence_pattern = r"\s+".join(re.escape(word) for word in words)
    scoped_blocks = [
        (start, end)
        for _, child, start, end in _source_numeric_parent_alpha_range_blocks(
            source_text,
            scope,
        )
        if child == marker
    ]
    for evidence_match in re.finditer(evidence_pattern, source_text):
        if not _source_evidence_span_is_bounded(
            evidence_text=evidence_text,
            source_text=source_text,
            start=evidence_match.start(),
            end=evidence_match.end(),
        ):
            continue
        if any(start <= evidence_match.start() < end for start, end in scoped_blocks):
            return True
    return False


def _source_numeric_parent_alpha_range_blocks(
    source_text: str,
    scope: Mapping[str, frozenset[str]],
) -> list[tuple[str, str, int, int]]:
    """Return ordered alpha-child blocks owned by cited numeric parents."""
    # A numeric paragraph may open with its first alpha child on the same
    # line ("(1)(a) A tax is imposed ..."), as Oregon and other codes print
    # them. That line opens both the numeric parent and its first child; the
    # stable sort below keeps the parent ahead of the child at one offset.
    events = [
        *(
            (match.start(), "numeric", match)
            for match in re.finditer(
                r"(?m)^(?P<indent>[ \t]*)\((?P<marker>\d+)\)"
                r"(?:[ \t]+|(?=\([a-z]\)[ \t]))",
                source_text,
            )
        ),
        *(
            (match.start(), "alpha", match)
            for match in re.finditer(
                r"(?m)^(?P<indent>[ \t]*)(?:\(\d+\))?\((?P<marker>[a-z])\)[ \t]+",
                source_text,
            )
        ),
        *(
            (match.start(), "boundary", match)
            for match in re.finditer(
                re.escape(PROOF_EVIDENCE_SEGMENT_SEPARATOR),
                source_text,
            )
        ),
    ]
    events.sort(key=lambda event: event[0])
    candidate_blocks: dict[str, list[list[tuple[str, str, int, int]]]] = {}
    parent_occurrence_counts: dict[str, int] = {}
    for event_index, (parent_start, kind, parent_match) in enumerate(events):
        if kind != "numeric":
            continue
        parent = parent_match.group("marker")
        allowed_children = scope.get(parent)
        if not allowed_children:
            continue
        parent_indent = len(parent_match.group("indent").expandtabs(2))
        record_start = source_text.rfind(
            PROOF_EVIDENCE_SEGMENT_SEPARATOR,
            0,
            parent_start,
        )
        record_start = (
            0
            if record_start < 0
            else (record_start + len(PROOF_EVIDENCE_SEGMENT_SEPARATOR))
        )
        record_end = source_text.find(
            PROOF_EVIDENCE_SEGMENT_SEPARATOR,
            parent_start,
        )
        record_end = len(source_text) if record_end < 0 else record_end
        record_structural_indents = [
            len(match.group("indent").expandtabs(2))
            for start, event_kind, match in events
            if event_kind in {"numeric", "alpha"} and record_start <= start < record_end
        ]
        if parent_indent != min(record_structural_indents, default=parent_indent):
            continue
        parent_occurrence_counts[parent] = parent_occurrence_counts.get(parent, 0) + 1
        prior_record_events = [
            (start, event_kind, match)
            for start, event_kind, match in events[:event_index]
            if record_start <= start < parent_start
            and event_kind in {"numeric", "alpha"}
        ]
        previous_peer_numeric_position = max(
            (
                position
                for position, (_, event_kind, match) in enumerate(prior_record_events)
                if event_kind == "numeric"
                and len(match.group("indent").expandtabs(2)) == parent_indent
            ),
            default=-1,
        )
        prior_alpha_after_peer = any(
            event_kind == "alpha"
            for _, event_kind, _ in prior_record_events[
                previous_peer_numeric_position + 1 :
            ]
        )
        # Alpha markers after the previous numeric peer could make this
        # numeric marker a child of one of them. When both this paragraph and
        # its previous peer open with their first alpha child on the same line
        # ("(1)(a) ..." then "(2)(a) ..."), the printed order states the
        # nesting: those alpha markers belong to the previous peer.
        fused_peer_sequence = (
            previous_peer_numeric_position >= 0
            and source_text.startswith("(", parent_match.end())
            and source_text.startswith(
                "(",
                prior_record_events[previous_peer_numeric_position][2].end(),
            )
        )
        if prior_alpha_after_peer and not fused_peer_sequence:
            continue
        sequence: list[tuple[str, int]] = []
        expected = "a"
        inside_nested_numeric = False
        ambiguous_nested_alpha = False
        direct_alpha_indent: int | None = None
        boundary = len(source_text)
        for start, child_kind, child_match in events[event_index + 1 :]:
            if child_kind == "boundary":
                boundary = start
                break
            if child_kind == "numeric":
                numeric_indent = len(child_match.group("indent").expandtabs(2))
                if not sequence or numeric_indent <= parent_indent:
                    boundary = start
                    break
                inside_nested_numeric = True
                continue
            child = child_match.group("marker")
            child_indent = len(child_match.group("indent").expandtabs(2))
            if (
                not sequence
                and child in allowed_children
                and child_indent > parent_indent
            ):
                direct_alpha_indent = child_indent
                sequence.append((child, start))
                expected = chr(ord(child) + 1)
                inside_nested_numeric = False
                continue
            if (
                child in allowed_children
                and any(existing == child for existing, _ in sequence)
                and child_indent == direct_alpha_indent
            ):
                ambiguous_nested_alpha = True
                break
            if (
                inside_nested_numeric
                and child in "ivxlcdm"
                and direct_alpha_indent is not None
                and direct_alpha_indent > parent_indent
                and child_indent > direct_alpha_indent
            ):
                continue
            if child == expected:
                if direct_alpha_indent is None:
                    if child_indent < parent_indent:
                        ambiguous_nested_alpha = True
                        break
                    direct_alpha_indent = child_indent
                elif child_indent != direct_alpha_indent:
                    ambiguous_nested_alpha = True
                    break
            if child != expected:
                boundary = start
                break
            sequence.append((child, start))
            expected = chr(ord(expected) + 1)
            inside_nested_numeric = False
        if ambiguous_nested_alpha:
            continue
        candidate: list[tuple[str, str, int, int]] = []
        for child_index, (child, start) in enumerate(sequence):
            if child not in allowed_children:
                continue
            end = (
                sequence[child_index + 1][1]
                if child_index + 1 < len(sequence)
                else boundary
            )
            candidate.append((parent, child, start, end))
        if candidate:
            candidate_blocks.setdefault(parent, []).append(candidate)
    blocks: list[tuple[str, str, int, int]] = []
    for parent, candidates in candidate_blocks.items():
        if len(candidates) == 1 and parent_occurrence_counts.get(parent) == 1:
            blocks.extend(candidates[0])
    return blocks


def _is_nested_alpha_marker_in_declared_numeric_scope(
    *,
    source_text: str,
    evidence_text: str,
    marker: str,
    scope: Mapping[str, frozenset[str] | None],
) -> bool:
    """Recognize an alphabetic list nested inside a cited numeric paragraph."""
    if not any(children for children in scope.values()):
        return False

    words = re.split(r"\s+", evidence_text.strip())
    evidence_pattern = r"\s+".join(re.escape(word) for word in words)
    reference_context_cache: dict[int, bool] = {}
    for evidence_match in re.finditer(evidence_pattern, source_text):
        if not _source_evidence_span_is_bounded(
            evidence_text=evidence_text,
            source_text=source_text,
            start=evidence_match.start(),
            end=evidence_match.end(),
        ):
            continue
        prefix = source_text[: evidence_match.start()]
        numeric_matches = [
            match
            for match in re.finditer(r"\((?P<marker>\d+)\)", prefix)
            if _source_marker_has_numeric_paragraph_context(
                source_text,
                match.start(),
                reference_context_cache=reference_context_cache,
            )
        ]
        if not numeric_matches:
            continue
        numeric_parent = numeric_matches[-1]
        top_level_scope = _source_top_level_marker_for_numeric_parent(
            source_text, numeric_parent.start()
        )
        if top_level_scope is None:
            continue
        top_level, top_level_style = top_level_scope
        declared_children = scope.get(top_level)
        if (
            declared_children is None
            or numeric_parent.group("marker") not in declared_children
        ):
            continue

        nested_matches = list(
            re.finditer(
                r"\((?P<marker>[a-z])\)(?:\s|$)",
                source_text[numeric_parent.end() : evidence_match.start()],
            )
        )
        nested_markers = []
        for nested_match in nested_matches:
            nested_start = numeric_parent.end() + nested_match.start()
            if _source_marker_has_nested_list_context(
                source_text,
                start=nested_start,
                lower_bound=numeric_parent.end(),
                allow_period=(bool(nested_markers) and top_level_style == "dotted"),
            ):
                nested_markers.append(nested_match.group("marker"))
        if not _source_marker_has_nested_list_context(
            source_text,
            start=evidence_match.start(),
            lower_bound=numeric_parent.end(),
            allow_period=bool(nested_markers) and top_level_style == "dotted",
        ):
            continue
        nested_markers.append(marker)
        expected = [chr(ord("a") + index) for index in range(len(nested_markers))]
        if nested_markers == expected:
            return True
    return False


def _source_top_level_marker_for_numeric_parent(
    source_text: str, numeric_start: int
) -> tuple[str, str] | None:
    """Resolve alpha parents from one ordered structural-marker stream."""
    numeric_end = source_text.find(")", numeric_start)
    end_position = len(source_text) if numeric_end < 0 else numeric_end + 1
    events = [
        *(
            (match.start(), "dotted", match)
            for match in re.compile(r"(?<![A-Za-z])(?P<marker>[a-z])\.(?=\s)").finditer(
                source_text, 0, end_position
            )
        ),
        *(
            (match.start(), "parenthesized", match)
            for match in re.compile(r"\((?P<marker>[a-z])\)(?=\s)").finditer(
                source_text, 0, end_position
            )
        ),
        *(
            (match.start(), "numeric", match)
            for match in re.compile(r"\(\d+\)").finditer(source_text, 0, end_position)
        ),
    ]
    events.sort(key=lambda event: event[0])

    current_parent: tuple[str, str] | None = None
    numeric_parent_end: int | None = None
    numeric_parent_scope: tuple[str, str] | None = None
    nested_markers: list[str] = []
    reference_context_cache: dict[int, bool] = {}
    for start, kind, match in events:
        if start > numeric_start:
            break
        if kind == "numeric":
            if not _source_marker_has_numeric_paragraph_context(
                source_text,
                start,
                reference_context_cache=reference_context_cache,
            ):
                continue
            if start == numeric_start:
                return current_parent
            numeric_parent_end = match.end()
            numeric_parent_scope = current_parent
            nested_markers = []
            continue

        if kind == "dotted":
            if _source_marker_has_top_level_context(source_text, start):
                current_parent = (match.group("marker"), "dotted")
            continue

        is_subordinate = False
        if numeric_parent_end is not None and numeric_parent_scope is not None:
            _, numeric_parent_style = numeric_parent_scope
            if _source_marker_has_nested_list_context(
                source_text,
                start=start,
                lower_bound=numeric_parent_end,
                allow_period=(
                    bool(nested_markers) and numeric_parent_style == "dotted"
                ),
            ):
                nested_markers.append(match.group("marker"))
                expected = [
                    chr(ord("a") + index) for index in range(len(nested_markers))
                ]
                is_subordinate = nested_markers == expected
        if not is_subordinate and _source_marker_has_top_level_context(
            source_text, start
        ):
            current_parent = (match.group("marker"), "parenthesized")
    return None


def _source_marker_has_top_level_context(source_text: str, start: int) -> bool:
    line_start = source_text.rfind("\n", 0, start)
    index = start - 1
    while index >= 0 and source_text[index].isspace():
        index -= 1
    if index < 0 or index <= line_start:
        return True
    return source_text[index] in ".?!:"


def _source_marker_has_numeric_paragraph_context(
    source_text: str,
    start: int,
    *,
    reference_context_cache: dict[int, bool] | None = None,
) -> bool:
    if _source_position_follows_reference_word(
        source_text, start, cache=reference_context_cache
    ):
        return False
    index = start - 1
    while index >= 0 and source_text[index].isspace():
        index -= 1
    context_index = index
    line_start = source_text.rfind("\n", 0, start)
    if context_index < 0 or context_index <= line_start:
        return True
    follows_parenthesized_alpha = (
        source_text[context_index] == ")"
        and context_index >= 2
        and source_text[context_index - 2] == "("
        and source_text[context_index - 1].islower()
        and source_text[context_index - 1].isalpha()
    )
    follows_dotted_alpha = (
        source_text[context_index] == "."
        and context_index >= 1
        and source_text[context_index - 1].islower()
        and source_text[context_index - 1].isalpha()
        and (context_index < 2 or not source_text[context_index - 2].isalpha())
    )
    return (
        source_text[context_index] in ".?!:;"
        or follows_parenthesized_alpha
        or follows_dotted_alpha
    )


def _source_position_follows_reference_word(
    source_text: str,
    start: int,
    *,
    cache: dict[int, bool] | None = None,
) -> bool:
    if cache is not None and start in cache:
        return cache[start]
    chain_starts = [start]
    current_start = start
    result: bool | None = None
    while True:
        index = current_start - 1
        while index >= 0 and source_text[index].isspace():
            index -= 1
        if index >= 0 and source_text[index] == ")":
            marker_start = source_text.rfind("(", 0, index)
            if marker_start >= 0 and re.fullmatch(
                r"(?:[a-z]|\d+)", source_text[marker_start + 1 : index]
            ):
                if cache is not None and marker_start in cache:
                    result = cache[marker_start]
                    break
                chain_starts.append(marker_start)
                current_start = marker_start
                continue
        if (
            index >= 1
            and source_text[index] == "."
            and source_text[index - 1].islower()
            and source_text[index - 1].isalpha()
            and (index < 2 or not source_text[index - 2].isalpha())
        ):
            marker_start = index - 1
            if cache is not None and marker_start in cache:
                result = cache[marker_start]
                break
            chain_starts.append(marker_start)
            current_start = marker_start
            continue
        break
    if result is None:
        word_end = index + 1
        while index >= 0 and source_text[index].isalpha():
            index -= 1
        result = source_text[index + 1 : word_end].lower() in {
            "paragraph",
            "paragraphs",
            "subparagraph",
            "subparagraphs",
            "subsection",
            "subsections",
            "section",
            "sections",
            "clause",
            "clauses",
            "item",
            "items",
        }
    if cache is not None:
        cache.update(dict.fromkeys(chain_starts, result))
    return result


def _source_marker_has_nested_list_context(
    source_text: str,
    *,
    start: int,
    lower_bound: int,
    allow_period: bool,
) -> bool:
    line_start = source_text.rfind("\n", lower_bound, start)
    if line_start >= lower_bound:
        line_prefix = source_text[line_start + 1 : start]
        if line_prefix and not line_prefix.strip():
            return len(line_prefix.expandtabs(2)) >= 2

    index = start - 1
    while index >= lower_bound and source_text[index].isspace():
        index -= 1
    word_end = index + 1
    while index >= lower_bound and source_text[index].isalpha():
        index -= 1
    if source_text[index + 1 : word_end].lower() in {"and", "or"}:
        while index >= lower_bound and source_text[index].isspace():
            index -= 1
    punctuation = (":", ";", ",", ".") if allow_period else (":", ";", ",")
    return index >= lower_bound and source_text[index] in punctuation


def _rule_source_subsection_scope(
    rule_source: str,
) -> dict[str, frozenset[str] | None]:
    """Parse top-level markers and explicit numeric child ranges."""
    scope: dict[str, set[str] | None] = {}
    current_top: str | None = None
    for segment, parent_alpha_scope in _masked_numeric_parent_alpha_segments(
        rule_source
    ):
        segment, deeper_roman_parents = _masked_deeper_roman_segment(segment)
        if deeper_roman_parents and re.search(r"\([a-z]\)", segment) is None:
            current_top = None
            continue
        if parent_alpha_scope and re.search(r"\([a-z]\)", segment) is None:
            current_top = None
            continue
        top_match = re.search(r"\((?P<top>[a-z])\)", segment)
        if top_match is not None:
            current_top = top_match.group("top")
            suffix = segment[top_match.end() :]
        elif current_top is not None:
            if (
                re.fullmatch(
                    r"\s*\(\d+\)(?:\s*-\s*\(\d+\))?\s*",
                    segment,
                )
                is None
            ):
                current_top = None
                continue
            suffix = segment
        else:
            continue
        top = current_top
        assert top is not None
        numeric = {
            match.group("value") for match in re.finditer(r"\((?P<value>\d+)\)", suffix)
        }
        for match in re.finditer(r"\((?P<start>\d+)\)\s*-\s*\((?P<end>\d+)\)", suffix):
            start_token = match.group("start")
            end_token = match.group("end")
            if len(start_token) <= 10 and len(end_token) <= 10:
                start = int(start_token)
                end = int(end_token)
                if start <= end and end - start <= 100:
                    numeric.update(str(value) for value in range(start, end + 1))
        if not numeric:
            scope[top] = None
        elif scope.get(top, set()) is not None:
            current = scope.setdefault(top, set())
            assert isinstance(current, set)
            current.update(numeric)
    return {
        top: None if children is None else frozenset(children)
        for top, children in scope.items()
    }


def _validate_import_proof_atom(raw_import: Any, label: str) -> list[str]:
    if not isinstance(raw_import, dict):
        return [f"Proof import malformed: {label} `import` must be a mapping."]

    missing = [
        field
        for field in ("target", "output", "hash")
        if not str(raw_import.get(field) or "").strip()
    ]
    if missing:
        return [
            "Proof import contract incomplete: "
            f"{label} `import` must declare "
            + ", ".join(f"`{field}`" for field in missing)
            + "."
        ]

    hash_value = str(raw_import.get("hash") or "")
    if not hash_value.startswith("sha256:"):
        return [
            "Proof import hash invalid: "
            f"{label} `import.hash` must start with `sha256:`."
        ]
    return []


def source_proof_paths(content: str) -> list[str]:
    """Return explicit proof atom paths, useful for debugging and tests."""
    with contextlib.suppress(yaml.YAMLError, TypeError, ValueError):
        payload = yaml.safe_load(content)
        if not isinstance(payload, dict):
            return []
        rules = payload.get("rules")
        if not isinstance(rules, list):
            return []
        paths: list[str] = []
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            proof = _rule_proof(rule)
            if not isinstance(proof, dict):
                continue
            atoms = proof.get("atoms")
            if not isinstance(atoms, list):
                continue
            for atom in atoms:
                if isinstance(atom, dict) and str(atom.get("path") or "").strip():
                    paths.append(str(atom["path"]))
        return paths
    return []


# ---------------------------------------------------------------------------
# Money proof obligations
#
# Strict proof validation (``validate_rulespec_proofs``) is per-file opt-in via
# ``module.proof_validation.required: true``. That leaves a gap: a repository
# with zero opted-in files can ship monetary parameters carrying no proof atom
# at all. ``find_missing_money_proof_atoms`` closes the money-scoped part of
# that gap by deriving obligations directly from the compiled RuleSpec: every
# policy-bearing monetary value must have a proof atom at a matching path whose
# source cites a provision (direct corpus source or an explicit import).
# ---------------------------------------------------------------------------

# Currency units that mark a value as monetary. Matched case-insensitively.
MONEY_UNITS = frozenset({"eur", "usd", "gbp", "cad", "aud", "nzd", "chf", "jpy"})
# dtypes that mark a rule as monetary regardless of unit.
MONEY_DTYPES = frozenset({"money", "currency"})


@dataclass(frozen=True)
class MoneyProofObligation:
    """A single derived money proof obligation for one RuleSpec location."""

    rule_name: str
    path: str
    kind: str
    reason: str
    satisfied: bool


@dataclass
class MoneyAtomReport:
    """Per-module result of money proof-obligation derivation."""

    obligations: list[MoneyProofObligation] = field(default_factory=list)

    @property
    def missing(self) -> list[MoneyProofObligation]:
        return [
            obligation for obligation in self.obligations if not obligation.satisfied
        ]

    @property
    def missing_count(self) -> int:
        return len(self.missing)

    @property
    def obligation_count(self) -> int:
        return len(self.obligations)


def find_missing_money_proof_atoms(content: str) -> MoneyAtomReport:
    """Derive money proof obligations for a RuleSpec YAML document.

    An obligation is *satisfied* when the rule declares a proof atom whose
    ``path`` matches the money-bearing location (``versions[i].formula`` or
    ``versions[i].values``) and whose evidence cites an immutable provision (a
    ``source`` with a ``corpus_citation_path``) or an explicit ``import``.

    Non-monetary values, and monetary formulas whose only numeric literals are
    structural sentinels (``{-1, 0, 1, 2, 3}`` and half-up ``0.5``), create no
    obligation. This mirrors the encoder's own numeric-grounding exclusions so
    the money-atom surface never diverges from what grounding treats as a
    policy number.
    """
    try:
        payload = yaml.safe_load(content)
    except YAML_LOAD_ERRORS:
        return MoneyAtomReport()

    if not isinstance(payload, dict) or payload.get("format") != "rulespec/v1":
        return MoneyAtomReport()

    rules = payload.get("rules")
    if not isinstance(rules, list):
        return MoneyAtomReport()

    selector_table_keys = _selector_table_keys(rules)

    report = MoneyAtomReport()
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            continue
        if not _is_policy_bearing_rule(rule):
            continue
        if not _rule_is_monetary(rule):
            continue

        rule_name = str(rule.get("name") or f"rules[{index}]").strip() or (
            f"rules[{index}]"
        )
        satisfied_paths = _cited_proof_atom_paths(rule)
        selector_keys = (
            selector_table_keys.get(rule_name)
            if _rule_is_structural_selector(rule)
            else None
        )

        versions = rule.get("versions")
        if not isinstance(versions, list):
            continue
        for version_index, version in enumerate(versions):
            if not isinstance(version, dict):
                continue
            for path, kind, reason in _money_locations_for_version(
                version,
                version_index=version_index,
                selector_keys=selector_keys,
            ):
                report.obligations.append(
                    MoneyProofObligation(
                        rule_name=rule_name,
                        path=path,
                        kind=kind,
                        reason=reason,
                        satisfied=_normalize_atom_path(path) in satisfied_paths,
                    )
                )
    return report


def _rule_is_monetary(rule: dict[str, Any]) -> bool:
    dtype = str(rule.get("dtype") or "").strip().lower()
    if dtype in MONEY_DTYPES:
        return True
    unit = str(rule.get("unit") or "").strip().lower()
    return unit in MONEY_UNITS


def _rule_is_structural_selector(rule: dict[str, Any]) -> bool:
    """Reuse the encoder's structural-selector test for formula extraction."""
    from .validator_pipeline import _is_structural_selector_rule

    return bool(_is_structural_selector_rule(rule))


def _selector_table_keys(rules: list[Any]) -> dict[str, set[str]]:
    """Reuse the encoder's index-selector key map for structural exclusions."""
    from .validator_pipeline import _rulespec_index_selector_keys

    return _rulespec_index_selector_keys(rules)


def _money_locations_for_version(
    version: dict[str, Any],
    *,
    version_index: int,
    selector_keys: set[str] | None,
) -> list[tuple[str, str, str]]:
    """Return (path, atom_kind, reason) for each money-bearing spot in a version.

    ``atom_kind`` is the proof-atom ``kind`` the location is expected to use so
    error messages can point the encoder at the right shape.
    """
    from .validator_pipeline import (
        GROUNDING_ALLOWED_VALUES,
        _extract_formula_grounding_values,
        _numeric_rule_value,
    )

    locations: list[tuple[str, str, str]] = []

    formula = version.get("formula")
    formula_has_money_literal = False
    if isinstance(formula, (int, float)) and not isinstance(formula, bool):
        formula_has_money_literal = float(formula) not in GROUNDING_ALLOWED_VALUES
    elif isinstance(formula, str):
        formula_has_money_literal = bool(
            _extract_formula_grounding_values(
                1,
                formula,
                structural_selector_keys=selector_keys,
            )
        )
    if formula_has_money_literal:
        locations.append(
            (
                f"versions[{version_index}].formula",
                "parameter",
                "monetary formula carries a policy numeric literal",
            )
        )

    table_values = version.get("values")
    if isinstance(table_values, dict):
        for cell_value in table_values.values():
            extracted = _numeric_rule_value(cell_value)
            if extracted is None:
                continue
            _, value = extracted
            if value in GROUNDING_ALLOWED_VALUES:
                continue
            locations.append(
                (
                    f"versions[{version_index}].values",
                    "parameter_table",
                    "monetary parameter table carries policy cell values",
                )
            )
            break

    return locations


def _cited_proof_atom_paths(rule: dict[str, Any]) -> set[str]:
    """Return normalized proof-atom paths that cite a provision.

    A proof atom counts only when it names a path AND carries at least one of
    ``source`` (with a ``corpus_citation_path``), ``claim``, or ``import``. An
    atom with a path but no evidence does not satisfy a money obligation.
    """
    proof = _rule_proof(rule)
    if not isinstance(proof, dict):
        return set()
    atoms = proof.get("atoms")
    if not isinstance(atoms, list):
        return set()

    paths: set[str] = set()
    for atom in atoms:
        if not isinstance(atom, dict):
            continue
        path = str(atom.get("path") or "").strip()
        if not path:
            continue
        if _atom_cites_provision(atom):
            normalized = _normalize_atom_path(path)
            paths.add(normalized)
            if normalized == "versions" and atom.get("kind") == "parameter_table":
                paths.update(_version_table_atom_paths(rule))
    return paths


def _version_table_atom_paths(rule: dict[str, Any]) -> set[str]:
    """Return table-value paths covered by a broad ``path: versions`` atom."""
    versions = rule.get("versions")
    if not isinstance(versions, list):
        return set()
    return {
        f"versions[{index}].values"
        for index, version in enumerate(versions)
        if isinstance(version, dict) and isinstance(version.get("values"), dict)
    }


def _atom_cites_provision(atom: dict[str, Any]) -> bool:
    source = atom.get("source")
    if (
        isinstance(source, dict)
        and str(source.get("corpus_citation_path") or "").strip()
    ):
        return True
    raw_import = atom.get("import")
    if isinstance(raw_import, dict) and str(raw_import.get("target") or "").strip():
        return True
    return False


_ATOM_PATH_INDEX_PATTERN = re.compile(r"\[\s*(\d+)\s*\]")


def _normalize_atom_path(path: str) -> str:
    """Normalize a proof-atom path for matching.

    A ``versions[0].values`` atom covers the whole table, so cell suffixes such
    as ``versions[0].values.household_size_1`` are folded to the table path. A
    bare ``versions.formula`` (no index) is treated as ``versions[0].formula``
    so authors are not forced to index a single-version rule.
    """
    normalized = re.sub(r"\s+", "", str(path)).strip().rstrip(".")
    normalized = _ATOM_PATH_INDEX_PATTERN.sub(r"[\1]", normalized)
    # Fold a bare `versions.<field>` to `versions[0].<field>`.
    normalized = re.sub(r"^versions\.", "versions[0].", normalized)
    # Fold table-cell suffixes onto the table path.
    match = re.match(r"^(versions\[\d+\]\.values)\b", normalized)
    if match:
        return match.group(1)
    match = re.match(r"^(versions\[\d+\]\.formula)\b", normalized)
    if match:
        return match.group(1)
    return normalized


# ---------------------------------------------------------------------------
# Ratchet file support
#
# A repository burns its money-atom debt down over time. The ratchet file
# records the allowance so CI can fail on any *new* atom-less monetary value
# while tolerating the known backlog. Two shapes are accepted:
#
#   total_allowed: 217          # a single repo-wide budget, OR
#   paths:                      # a per-file budget (path relative to repo root)
#     be/statutes/x.yaml: 12
#     be/statutes/y.yaml: 3
#
# When both are present, per-path budgets take precedence for listed files and
# ``total_allowed`` covers everything else. An absent ratchet file means a
# strict zero allowance.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MoneyAtomRatchet:
    """Parsed money-atom ratchet allowances."""

    total_allowed: int | None
    per_path: dict[str, int]

    @classmethod
    def empty(cls) -> MoneyAtomRatchet:
        return cls(total_allowed=None, per_path={})


def load_money_atom_ratchet(text: str) -> MoneyAtomRatchet:
    """Parse a money-atom ratchet YAML document.

    Raises ``ValueError`` for a malformed ratchet so CI fails loudly rather
    than silently treating a typo as a zero allowance.
    """
    payload = yaml.safe_load(text)
    if payload is None:
        return MoneyAtomRatchet.empty()
    if not isinstance(payload, dict):
        raise ValueError("money-atom ratchet must be a mapping")

    total_allowed: int | None = None
    if "total_allowed" in payload:
        raw_total = payload.get("total_allowed")
        if isinstance(raw_total, bool) or not isinstance(raw_total, int):
            raise ValueError("`total_allowed` must be an integer")
        if raw_total < 0:
            raise ValueError("`total_allowed` must not be negative")
        total_allowed = raw_total

    per_path: dict[str, int] = {}
    raw_paths = payload.get("paths")
    if raw_paths is not None:
        if not isinstance(raw_paths, dict):
            raise ValueError("`paths` must be a mapping of file path to integer")
        for key, value in raw_paths.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"`paths.{key}` must be an integer")
            if value < 0:
                raise ValueError(f"`paths.{key}` must not be negative")
            per_path[str(key)] = value

    return MoneyAtomRatchet(total_allowed=total_allowed, per_path=per_path)


@dataclass
class MoneyAtomFileResult:
    """Money-atom result for a single file, keyed by its display path."""

    path: str
    report: MoneyAtomReport

    @property
    def missing_count(self) -> int:
        return self.report.missing_count

    @property
    def obligation_count(self) -> int:
        return self.report.obligation_count


@dataclass
class MoneyAtomRun:
    """Aggregate money-atom result across a set of files, with ratchet verdict."""

    files: list[MoneyAtomFileResult]
    ratchet: MoneyAtomRatchet
    over_budget_paths: dict[str, tuple[int, int]] = field(default_factory=dict)
    total_over_budget: tuple[int, int] | None = None

    @property
    def total_missing(self) -> int:
        return sum(file.missing_count for file in self.files)

    @property
    def total_obligations(self) -> int:
        return sum(file.obligation_count for file in self.files)

    @property
    def passed(self) -> bool:
        return not self.over_budget_paths and self.total_over_budget is None


def evaluate_money_atoms(
    files: list[tuple[str, str]],
    ratchet: MoneyAtomRatchet | None = None,
) -> MoneyAtomRun:
    """Run the money-atom check across ``(display_path, content)`` pairs.

    The ratchet verdict works as follows. Any file with an explicit per-path
    budget is checked against that budget individually. All remaining files'
    missing counts are summed and checked against ``total_allowed`` (0 when the
    ratchet omits it). This keeps a single repo-wide budget simple while still
    letting a repo pin per-file allowances where that is clearer.
    """
    ratchet = ratchet or MoneyAtomRatchet.empty()

    file_results = [
        MoneyAtomFileResult(
            path=display_path, report=find_missing_money_proof_atoms(content)
        )
        for display_path, content in files
    ]

    over_budget_paths: dict[str, tuple[int, int]] = {}
    untracked_missing = 0
    for result in file_results:
        if result.path in ratchet.per_path:
            allowed = ratchet.per_path[result.path]
            if result.missing_count > allowed:
                over_budget_paths[result.path] = (result.missing_count, allowed)
        else:
            untracked_missing += result.missing_count

    total_over_budget: tuple[int, int] | None = None
    total_budget = ratchet.total_allowed if ratchet.total_allowed is not None else 0
    if untracked_missing > total_budget:
        total_over_budget = (untracked_missing, total_budget)

    return MoneyAtomRun(
        files=file_results,
        ratchet=ratchet,
        over_budget_paths=over_budget_paths,
        total_over_budget=total_over_budget,
    )


def emit_money_atom_ratchet(files: list[tuple[str, str]]) -> str:
    """Return a seed ratchet YAML capturing the current missing-atom backlog.

    The seed uses a single ``total_allowed`` equal to the current repo-wide
    missing count, plus a commented per-path breakdown so the backlog is
    visible and can be burned down file by file.
    """
    file_results = [
        (display_path, find_missing_money_proof_atoms(content).missing_count)
        for display_path, content in files
    ]
    per_path = {display_path: count for display_path, count in file_results if count}
    total = sum(per_path.values())

    lines = [
        "# Money-atom proof-obligation ratchet.",
        "#",
        "# Each count is the number of monetary values (currency parameters,",
        "# currency parameter-table cells, and currency literals in derived",
        "# formulas) that still lack a proof atom citing a provision.",
        "# `axiom-encode proof-validate --require-money-atoms` fails when the",
        "# untracked missing count exceeds `total_allowed`. Burn this down; do",
        "# not raise it. Regenerate with `--emit-ratchet`.",
        f"total_allowed: {total}",
    ]
    if per_path:
        lines.append("# Current per-file backlog (informational):")
        for display_path in sorted(per_path):
            lines.append(f"#   {display_path}: {per_path[display_path]}")
    return "\n".join(lines) + "\n"
