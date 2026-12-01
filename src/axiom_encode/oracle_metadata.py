"""Tool-written ``metadata.oracle`` on each executable rule of a RuleSpec module.

INACTIVE until the encode pipeline calls :func:`apply_oracle_metadata` (see
"Hook" below). The class comes from :mod:`axiom_encode.oracle_classification`
with no PolicyEngine parameter tree, so only the deterministic, file-decided
classes can appear: ``comparable:<mapping_type>``,
``not_comparable:registry_declared``, ``proposed:direct_variable``, the two
prefix classes, ``not_comparable:interval_bound_helper``,
``not_comparable:date_valued`` and ``unclassified``.
``proposed:parameter_value`` needs a PolicyEngine parameter tree and is out of
scope here.

Closed schema (every executable rule, and only executable rules)::

    metadata:
      oracle:
        class: <one class above>
        reason: <the fixed sentence REASONS gives for the class group>
        basis: sha256:<64 hex>      # identity of the classifier inputs
        target: <PolicyEngine variable/parameter/expression>  # only when the
                                                              # classifier names one

``basis`` is the SHA-256 of :data:`BASIS_SCHEMA`, the classifier schema and
the bytes of the axiom-oracles registry mapping files and adapter catalog the
classifier read. It does not depend on how the package was installed.

The model never writes this block. :func:`apply_oracle_metadata` removes any
``oracle`` key it finds under a rule's ``metadata`` and writes the computed one,
then re-parses the result and fails closed unless the only change is the
computed blocks. :func:`oracle_metadata_issues` is the typed check: it refuses
a module whose blocks are missing, carry unknown keys or types, sit on a
non-executable rule, or disagree with what the tool computes from the same
basis. A block with a different ``basis`` is reported with the
``STALE_BASIS_PREFIX`` so a caller can tell "inputs moved since encode" from
"bytes disagree with the tool".

Hook (not wired here): in ``harness/evals.py`` ``_normalize_main_eval_content``
after the last repair (``repair_unsupported_chained_conditionals``) call
``apply_oracle_metadata(normalized, module=<checkout-relative target path>)``;
in ``harness/validator_pipeline.py`` add ``oracle_metadata_issues`` to the
compile-stage structural issues for generated modules.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from axiom_encode import oracle_classification as oc

BASIS_SCHEMA = "axiom-encode/oracle-metadata-basis/v1"
ORACLE_KEY = "oracle"
REQUIRED_KEYS = frozenset({"class", "reason", "basis"})
OPTIONAL_KEYS = frozenset({"target"})
STALE_BASIS_PREFIX = "metadata.oracle basis is stale"
_BASIS_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

REASONS: Mapping[str, str] = {
    "comparable": "The pinned axiom-oracles registry maps this legal ID to a comparable PolicyEngine target.",
    "not_comparable:registry_declared": "The pinned axiom-oracles registry declares this legal ID not comparable.",
    "proposed:direct_variable": "A PolicyEngine adapter variable has this rule name; a person must confirm the mapping.",
    "not_comparable:no_counterpart_model": "A not-comparable registry prefix inside the jurisdiction covers this legal ID.",
    "not_comparable:jurisdiction_blanket_prefix": "A not-comparable registry prefix for the whole jurisdiction covers this legal ID.",
    "not_comparable:interval_bound_helper": "The output is a generated interval-bound helper.",
    "not_comparable:date_valued": "The output is Date-valued; PolicyEngine holds no date values.",
    "unclassified": "No deterministic rule assigns a class.",
}


class OracleMetadataError(ValueError):
    """The tool could not compute or write ``metadata.oracle``."""


def _group(oracle_class: str) -> str:
    return "comparable" if oracle_class.startswith("comparable:") else oracle_class


def classifier_basis(
    *,
    registry_files: Mapping[str, bytes] | None = None,
    adapter_files: Mapping[str, bytes] | None = None,
) -> str:
    """Return ``sha256:<hex>`` over the classifier schema and its input files."""

    if registry_files is None or adapter_files is None:
        import axiom_oracles.bridges.adapters as adapters_module
        import axiom_oracles.bridges.coverage as coverage_module
        import axiom_oracles.bridges.registry as registry_module

        mapping_dir = Path(registry_module.__file__).with_name("mappings")
        if registry_files is None:
            registry_files = {
                path.name: path.read_bytes()
                for path in sorted(mapping_dir.glob("*.yaml"))
            }
        if adapter_files is None:
            adapter_files = {
                "adapters.py": Path(adapters_module.__file__).read_bytes(),
                "coverage.py": Path(coverage_module.__file__).read_bytes(),
            }
    if not registry_files:
        raise OracleMetadataError("axiom-oracles registry has no mapping files")
    payload = {
        "basis_schema": BASIS_SCHEMA,
        "classifier_schema": oc.SCHEMA,
        "registry": {
            name: hashlib.sha256(raw).hexdigest()
            for name, raw in sorted(registry_files.items())
        },
        "adapters": {
            name: hashlib.sha256(raw).hexdigest()
            for name, raw in sorted(adapter_files.items())
        },
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_oracle_metadata(
    content: str,
    *,
    module: str,
    basis: str,
    registry: Any = None,
    rule_index: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    """Return ``{rule_name: oracle block}`` for every executable rule."""

    if _BASIS_RE.fullmatch(basis) is None:
        raise OracleMetadataError(f"Malformed oracle metadata basis: {basis!r}")
    try:
        payload = yaml.load(content, Loader=oc._TextDateLoader)
    except yaml.YAMLError as exc:
        raise OracleMetadataError(f"Unreadable RuleSpec YAML: {module}") from exc
    registry = registry if registry is not None else oc._default_registry()
    rule_index = rule_index if rule_index is not None else oc._default_rule_index()
    blocks: dict[str, dict[str, str]] = {}
    for output in oc.module_outputs(module, payload):
        if output.rule_name in blocks:
            raise OracleMetadataError(
                f"Duplicate executable rule name in {module}: {output.rule_name}"
            )
        row = oc.classify_output(
            output, registry=registry, rule_index=rule_index, parameter_index=None
        )
        block = {
            "class": row.oracle_class,
            "reason": REASONS[_group(row.oracle_class)],
            "basis": basis,
        }
        if row.target:
            block["target"] = str(row.target)
        blocks[output.rule_name] = block
    return blocks


# ---------------------------------------------------------------------------
# Text writer


_RULES_LINE = re.compile(r"^rules:\s*$")
_TOP_KEY = re.compile(r"^[^\s#-][^:]*:")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _rule_spans(lines: list[str]) -> list[tuple[int, int, int]]:
    """Return ``(start, end, key_indent)`` for each item of top-level ``rules``."""

    try:
        start = next(i for i, line in enumerate(lines) if _RULES_LINE.match(line))
    except StopIteration:
        return []
    end = next(
        (
            i
            for i in range(start + 1, len(lines))
            if lines[i].strip() and _TOP_KEY.match(lines[i])
        ),
        len(lines),
    )
    item_starts: list[tuple[int, int]] = []
    item_indent: int | None = None
    for i in range(start + 1, end):
        stripped = lines[i].lstrip(" ")
        if not stripped.startswith("- "):
            continue
        indent = _indent(lines[i])
        if item_indent is None:
            item_indent = indent
        if indent == item_indent:
            item_starts.append((i, indent + 2))
    spans = []
    for index, (item_start, key_indent) in enumerate(item_starts):
        item_end = item_starts[index + 1][0] if index + 1 < len(item_starts) else end
        while item_end > item_start + 1 and not lines[item_end - 1].strip():
            item_end -= 1
        spans.append((item_start, item_end, key_indent))
    return spans


def _key_line(
    lines: list[str], start: int, end: int, indent: int, key: str
) -> int | None:
    pattern = re.compile(rf"^{' ' * indent}{re.escape(key)}:(\s|$)")
    first = re.compile(rf"^{' ' * (indent - 2)}- {re.escape(key)}:(\s|$)")
    for i in range(start, end):
        if pattern.match(lines[i]) or (i == start and first.match(lines[i])):
            return i
    return None


def _block_end(lines: list[str], line: int, end: int, indent: int) -> int:
    i = line + 1
    while i < end and (not lines[i].strip() or _indent(lines[i]) > indent):
        i += 1
    return i


def _render_block(block: Mapping[str, str], indent: int) -> list[str]:
    pad = " " * indent
    rendered = [f"{pad}{ORACLE_KEY}:"]
    for key in ("class", "reason", "basis", "target"):
        if key in block:
            rendered.append(f"{pad}  {key}: {json.dumps(block[key])}")
    return rendered


def _strip_oracle(content: str) -> Any:
    payload = yaml.safe_load(content)
    for rule in (payload or {}).get("rules") or []:
        if isinstance(rule, dict) and isinstance(rule.get("metadata"), dict):
            rule["metadata"].pop(ORACLE_KEY, None)
            if not rule["metadata"]:
                rule.pop("metadata")
    return payload


def apply_oracle_metadata(
    content: str,
    *,
    module: str,
    basis: str | None = None,
    registry: Any = None,
    rule_index: Mapping[str, Any] | None = None,
) -> str:
    """Write the computed ``metadata.oracle`` into every executable rule.

    Any existing ``metadata.oracle`` (for example one a model wrote) is
    replaced. Fails closed with :class:`OracleMetadataError` unless the result
    parses to the input plus exactly the computed blocks.
    """

    basis = basis if basis is not None else classifier_basis()
    blocks = compute_oracle_metadata(
        content, module=module, basis=basis, registry=registry, rule_index=rule_index
    )
    payload = yaml.safe_load(content)
    lines = content.splitlines()
    spans = _rule_spans(lines)
    rules = payload.get("rules") if isinstance(payload, dict) else None
    if not isinstance(rules, list) or len(spans) != len(rules):
        if blocks:
            raise OracleMetadataError(
                f"Cannot locate the rules list items of {module} in its text"
            )
        return content
    for (start, end, key_indent), rule in reversed(list(zip(spans, rules))):
        name = str(rule.get("name") or "").strip() if isinstance(rule, dict) else ""
        metadata_line = _key_line(lines, start, end, key_indent, "metadata")
        if metadata_line is not None:
            metadata_end = _block_end(lines, metadata_line, end, key_indent)
            if lines[metadata_line].split(":", 1)[1].strip():
                raise OracleMetadataError(
                    f"Rule {name} in {module} has inline metadata; cannot edit it"
                )
            oracle_line = _key_line(
                lines, metadata_line + 1, metadata_end, key_indent + 2, ORACLE_KEY
            )
            if oracle_line is not None:
                oracle_end = _block_end(
                    lines, oracle_line, metadata_end, key_indent + 2
                )
                del lines[oracle_line:oracle_end]
                metadata_end -= oracle_end - oracle_line
                end -= oracle_end - oracle_line
                if metadata_end == metadata_line + 1:
                    del lines[metadata_line]
                    end -= 1
                    metadata_line = None
        if name not in blocks:
            continue
        rendered = _render_block(blocks[name], key_indent + 2)
        if metadata_line is not None:
            lines[metadata_line + 1 : metadata_line + 1] = rendered
        else:
            insert_at = end
            while insert_at > start + 1 and not lines[insert_at - 1].strip():
                insert_at -= 1
            lines[insert_at:insert_at] = [f"{' ' * key_indent}metadata:", *rendered]
    result = "\n".join(lines) + ("\n" if content.endswith("\n") else "")
    try:
        if _strip_oracle(result) != _strip_oracle(content):
            raise OracleMetadataError(
                f"Writing metadata.oracle changed other content of {module}"
            )
    except yaml.YAMLError as exc:
        raise OracleMetadataError(
            f"Writing metadata.oracle made {module} unparseable"
        ) from exc
    issues = oracle_metadata_issues(
        result, module=module, basis=basis, registry=registry, rule_index=rule_index
    )
    if issues:
        raise OracleMetadataError("; ".join(issues))
    return result


def oracle_metadata_issues(
    content: str,
    *,
    module: str,
    basis: str | None = None,
    registry: Any = None,
    rule_index: Mapping[str, Any] | None = None,
) -> list[str]:
    """Typed check: every executable rule carries exactly the computed block."""

    basis = basis if basis is not None else classifier_basis()
    try:
        expected = compute_oracle_metadata(
            content,
            module=module,
            basis=basis,
            registry=registry,
            rule_index=rule_index,
        )
        payload = yaml.load(content, Loader=oc._TextDateLoader)
    except (OracleMetadataError, oc.OracleClassificationError) as exc:
        return [f"metadata.oracle cannot be computed for {module}: {exc}"]
    issues: list[str] = []
    rules = payload.get("rules") if isinstance(payload, dict) else None
    for rule in rules if isinstance(rules, list) else []:
        if not isinstance(rule, dict):
            continue
        name = str(rule.get("name") or "").strip()
        metadata = rule.get("metadata")
        observed = metadata.get(ORACLE_KEY) if isinstance(metadata, dict) else None
        label = f"{module}#{name}: metadata.oracle"
        if name not in expected:
            if observed is not None:
                issues.append(f"{label} is only allowed on an executable rule")
            continue
        if observed is None:
            issues.append(f"{label} is missing; the encoder writes it")
            continue
        if not isinstance(observed, dict):
            issues.append(f"{label} must be a mapping")
            continue
        keys = set(observed)
        if not REQUIRED_KEYS <= keys or keys - REQUIRED_KEYS - OPTIONAL_KEYS:
            issues.append(
                f"{label} must hold exactly class, reason, basis and optional target "
                f"(got {sorted(keys)})"
            )
            continue
        if not all(isinstance(value, str) for value in observed.values()):
            issues.append(f"{label} values must be strings")
            continue
        if observed["basis"] != expected[name]["basis"]:
            issues.append(
                f"{STALE_BASIS_PREFIX}: {module}#{name} was written with "
                f"{observed['basis']}, the tool now computes from {expected[name]['basis']}"
            )
            continue
        if observed != expected[name]:
            issues.append(
                f"{label} disagrees with the tool: wrote {observed}, "
                f"computed {expected[name]}"
            )
    return issues
