"""Pure, base-bound migration of retired RuleSpec source metadata.

No function in this module installs files, invokes a model, signs, or writes Git.
The caller supplies authenticated base blobs and owns the journaled installation.
Receipt replay regenerates both primary edits and the complete proof-pin cascade.
"""

from __future__ import annotations

import copy
import datetime
import decimal
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Mapping, Sequence

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode
from yaml.tokens import AliasToken, AnchorToken

from .checks import ValidationIssue
from .constants import RULESPEC_ATOMIC_MODULE_ROOTS
from .corpus_resolver import (
    normalize_corpus_identifier,
    require_canonical_corpus_citation_path,
)
from .harness.validator_pipeline import (
    _parse_rulespec_target,
    evaluate_numeric_grounding_values_scoped,
    find_ungrounded_numeric_issues_scoped,
)
from .owner_checks import LEGACY_V1_OWNER_SHAPE_CHECK
from .proof_hash_migration import (
    _proof_import_scalar_nodes,
    _ProofImportScan,
    _render_scalar,
    _resolve_base_bound_cascade,
)
from .validation_waiver_migration import (
    WaiverTransition,
    load_waiver_transition,
    require_importers_reach_changed_files,
)
from .validation_waivers import ValidationWaiverError

PLAN_SCHEMA: Final = "axiom-encode/retired-source-metadata-migration-plan/v1"
RECEIPT_SCHEMA: Final = "axiom-encode/retired-source-metadata-migration-receipt/v1"
PLAN_SCHEMA_V2: Final = "axiom-encode/retired-source-metadata-migration-plan/v2"
RECEIPT_SCHEMA_V2: Final = "axiom-encode/retired-source-metadata-migration-receipt/v2"
# v3 adds the decided shape for plural citation lists that have no single
# ancestor ("Option A"): the first listed path becomes the one
# ``corpus_citation_path`` and every listed path is kept in
# ``upstream_source_check.checked_paths``. It also refuses to drop a ``values``
# history that disagrees with the module's own parameter rules.
PLAN_SCHEMA_V3: Final = "axiom-encode/retired-source-metadata-migration-plan/v3"
RECEIPT_SCHEMA_V3: Final = "axiom-encode/retired-source-metadata-migration-receipt/v3"
PLAN_SCHEMAS: Final = (PLAN_SCHEMA, PLAN_SCHEMA_V2, PLAN_SCHEMA_V3)
# The plan of ``migrate-rule-end-date`` (``rule_end_date``): it adds
# ``effective_to`` to named rules of one module and removes no metadata. It
# shares this module's receipt, hash pins and replay.
PLAN_SCHEMA_END_DATE: Final = "axiom-encode/rule-end-date-migration-plan/v1"
RECEIPT_SCHEMA_END_DATE: Final = "axiom-encode/rule-end-date-migration-receipt/v1"
END_DATE_KEY: Final = "end_date"
_URL_PLAN_SCHEMAS: Final = (PLAN_SCHEMA_V2, PLAN_SCHEMA_V3)
RECEIPT_SCHEMA_BY_PLAN: Final = {
    PLAN_SCHEMA: RECEIPT_SCHEMA,
    PLAN_SCHEMA_V2: RECEIPT_SCHEMA_V2,
    PLAN_SCHEMA_V3: RECEIPT_SCHEMA_V3,
    PLAN_SCHEMA_END_DATE: RECEIPT_SCHEMA_END_DATE,
}
# These plans may change a module without a verified v5 generator owner, and
# their receipts bind the corpus rows that they rest on.
CORPUS_BOUND_PLAN_SCHEMAS: Final = frozenset({PLAN_SCHEMA_V3, PLAN_SCHEMA_END_DATE})
# The record written when a plural list is migrated and the module has no
# ``upstream_source_check`` of its own. The engine requires all three fields.
PLURAL_HISTORY_STATUS: Final = "plural_citation_history"
PLURAL_HISTORY_RATIONALE: Final = (
    "The removed plural corpus_citation_paths field listed these paths and "
    "the first listed path is the primary citation"
)
# Optional section of a v3 plan: the waiver ledger operations of the migrated
# files (retire, reduce, consume). The receipt binds the plan, so it binds
# each operation, both fingerprints, both outcomes and the removed findings.
WAIVER_TRANSITION_KEY: Final = "waiver_transition"
MIGRATION_TOOL: Final = "axiom-encode migrate-retired-source-metadata"
RECEIPT_DIR: Final = Path(".axiom") / "retired-source-metadata-migrations"
_GIT_OBJECT = re.compile(r"[0-9a-f]{40}")
_JURISDICTION = re.compile(r"[a-z]{2}(?:-[a-z0-9_]+)*")
_ROOTS = RULESPEC_ATOMIC_MODULE_ROOTS
_PIN_PREFIX = re.compile(rb"(?<![A-Za-z0-9_])sha256:")
_MAX_RECEIPT_BYTES = 16 * 1024 * 1024
_SHAPE_DECISION = (
    "pending source shape decision: Max's d034 Option A checked_paths, Pavel's "
    "source_documents from rulespec-us#1363, or primary-only collapse from #1307"
)


class RetiredSourceMetadataError(ValueError):
    """A requested edit cannot be proved to be the admitted neutral migration.

    ``issues`` holds the typed issues of a declared check that caused the
    refusal, so a caller that reports the refusal can keep the check id.
    """

    def __init__(self, *args: object, issues: Sequence[object] = ()) -> None:
        super().__init__(*args)
        self.issues: tuple[ValidationIssue, ...] = tuple(
            issue for issue in issues if isinstance(issue, ValidationIssue)
        )


@dataclass(frozen=True, slots=True)
class RetiredSourceMetadataPlan:
    base_commit: str
    modules: tuple[Path, ...]
    payload: Mapping[str, object]
    canonical_bytes: bytes
    sha256: str


@dataclass(frozen=True, slots=True)
class SourceMetadataRewrite:
    after: bytes
    removed_values: Mapping[object, object] | None
    removed_values_yaml: str | None
    removed_corpus_citation_paths: tuple[str, ...] | None
    corpus_citation_path: str | None
    removed_source_urls: tuple[str, ...] | None = None
    removed_source_urls_yaml: str | None = None
    added_checked_paths: tuple[str, ...] | None = None
    created_upstream_source_check: bool = False
    removed_values_versions: Mapping[str, str] | None = None
    rule_cited_paths: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class MigrationFile:
    path: Path
    before: bytes
    after: bytes
    primary: bool


@dataclass(frozen=True, slots=True)
class RetiredSourceMetadataMigration:
    plan: RetiredSourceMetadataPlan
    base_tree: str
    files: tuple[MigrationFile, ...]
    cascade_rewrites: tuple[dict[str, object], ...]
    receipt: Mapping[str, object]
    receipt_bytes: bytes
    receipt_sha256: str
    receipt_relative: Path


LEGACY_OWNER_SCHEMA: Final = "axiom-encode/applied-rulespec/v1"
OWNER_KIND_LEGACY: Final = "legacy"
OWNER_KIND_ABSENT: Final = "absent"
OWNER_KIND_MIGRATED: Final = "migrated"
# No owner record at the canonical position; only stale records at old-layout
# positions, which the migration deletes. Unlike ``legacy``, no record of this
# kind is required to bind the current bytes of the module.
OWNER_KIND_OLD_LAYOUT: Final = "old-layout"
# Fields that state a lineage or a transaction of the signed v5 lane. A v1
# manifest that carries one is not the plain historical owner this rule admits.
_LEGACY_OWNER_FORBIDDEN_FIELDS: Final = (
    "migrated_manifest",
    "retired_manifest",
    "replacement_manifest",
    "retained_successor_manifest",
    "prior_manifest",
    "retired_source_metadata",
    "reviewed_replacement_pin_refresh",
    "legacy_migration",
    "replacement",
)


def legacy_owner_manifest_issues(
    raw: bytes, *, expected_files: Mapping[str, str] | None
) -> tuple[dict[str, object] | None, list[str]]:
    """Check one historical v1 owner as untrusted lineage; trust no field of it.

    A v1 manifest carries an HMAC that the guard does not verify, so its tool,
    backend and model fields prove nothing and are not read. The rule is
    structural: strict JSON, the v1 label with the v1 signature shape, no
    lineage field of the signed lane, and ``applied_files`` equal to the exact
    base bytes of every file the migration manifest will cover
    (``expected_files``; ``None`` skips only that last comparison).
    """

    def unique_object(pairs):
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    issues: list[str] = []

    def refuse(message: str) -> None:
        issues.append(ValidationIssue(message, check=LEGACY_V1_OWNER_SHAPE_CHECK))

    try:
        payload = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    except (ValueError, UnicodeError, RecursionError):
        refuse("legacy owner manifest is not strict JSON")
        return None, issues
    if not isinstance(payload, dict):
        refuse("legacy owner manifest is not a JSON object")
        return None, issues

    if payload.get("schema_version") != LEGACY_OWNER_SCHEMA:
        refuse("legacy owner manifest is not schema v1")
    tool = payload.get("tool")
    if not isinstance(tool, str) or not tool.strip():
        refuse("legacy owner manifest names no tool")
    signature = payload.get("signature")
    if (
        not isinstance(signature, dict)
        or signature.get("algorithm") != "hmac-sha256"
        or not isinstance(signature.get("key_id"), str)
        or not isinstance(signature.get("value"), str)
    ):
        refuse("legacy owner manifest does not have the v1 signature shape")
    if any(field in payload for field in _LEGACY_OWNER_FORBIDDEN_FIELDS):
        refuse("legacy owner manifest claims signed-lane lineage")
    entries = payload.get("applied_files")
    actual: dict[str, str] = {}
    if not isinstance(entries, list) or not entries:
        refuse("legacy owner manifest applied_files is malformed")
    else:
        for index, entry in enumerate(entries):
            if (
                not isinstance(entry, dict)
                or set(entry) != {"path", "sha256"}
                or not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("sha256"), str)
                or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None
                or entry["path"] in actual
            ):
                refuse(f"legacy owner manifest applied_files[{index}] is malformed")
                continue
            actual[entry["path"]] = entry["sha256"]
    # ``None``: a stale record at an old owner position. It is deleted, not
    # carried, so it must have the v1 shape but need not bind current bytes.
    if expected_files is not None and actual != dict(expected_files):
        refuse(
            "legacy owner manifest does not bind the exact base bytes of the "
            "files it covers"
        )
    return (payload if not issues else None), issues


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_json_bytes(payload: Mapping[str, object]) -> bytes:
    """Return the unambiguous JSON representation used by plan and identity."""

    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (TypeError, ValueError, RecursionError) as exc:
        raise RetiredSourceMetadataError(
            "retired source metadata history is not a finite JSON-compatible mapping"
        ) from exc


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise RetiredSourceMetadataError(
                f"JSON object contains duplicate key {key!r}"
            )
        result[key] = value
    return result


def _load_json(raw: bytes, *, label: str, limit: int) -> object:
    if len(raw) > limit:
        raise RetiredSourceMetadataError(f"{label} exceeds its byte bound")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise RetiredSourceMetadataError(f"{label} is not valid UTF-8 JSON") from exc


def _primary_path(raw: object, *, field: str) -> Path:
    if not isinstance(raw, str) or not raw:
        raise RetiredSourceMetadataError(f"{field} must be a repository path")
    path = Path(raw)
    if (
        path.is_absolute()
        or path.as_posix() != raw
        or any(part in {"", ".", ".."} for part in path.parts)
        or len(path.parts) < 3
        or _JURISDICTION.fullmatch(path.parts[0]) is None
        or path.parts[1] not in _ROOTS
        or path.suffix != ".yaml"
        or path.name.endswith(".test.yaml")
        or any(ord(character) < 32 or character == "\\" for character in raw)
    ):
        raise RetiredSourceMetadataError(
            f"{field} is not a canonical primary RuleSpec path"
        )
    return path


def load_plan_bytes(raw: bytes) -> RetiredSourceMetadataPlan:
    """Parse exact-schema authority bound to a full RuleSpec base commit."""

    payload = _load_json(raw, label="migration plan", limit=1024 * 1024)
    end_date = (
        isinstance(payload, dict)
        and payload.get("schema_version") == PLAN_SCHEMA_END_DATE
    )
    required = [
        "schema_version",
        "base_commit",
        "modules",
        *([END_DATE_KEY] if end_date else []),
    ]
    if not isinstance(payload, dict) or set(payload) - {WAIVER_TRANSITION_KEY} != (
        set(required)
    ):
        raise RetiredSourceMetadataError(
            f"migration plan must contain exactly {', '.join(required)}"
        )
    if payload["schema_version"] not in tuple(RECEIPT_SCHEMA_BY_PLAN):
        raise RetiredSourceMetadataError("migration plan schema_version is unsupported")
    if WAIVER_TRANSITION_KEY in payload:
        # Only the v3 plan may carry the waiver ledger transition, and its
        # exact schema and proofs are those of validation_waiver_migration.
        if payload["schema_version"] != PLAN_SCHEMA_V3:
            raise RetiredSourceMetadataError(
                "only a v3 migration plan may carry waiver_transition"
            )
        try:
            load_waiver_transition(payload[WAIVER_TRANSITION_KEY])
        except ValidationWaiverError as exc:
            raise RetiredSourceMetadataError(
                f"migration plan waiver_transition is invalid: {exc}"
            ) from exc
    base = payload["base_commit"]
    if not isinstance(base, str) or _GIT_OBJECT.fullmatch(base) is None:
        raise RetiredSourceMetadataError(
            "migration plan base_commit must be a full Git object ID"
        )
    raw_modules = payload["modules"]
    if not isinstance(raw_modules, list) or not 1 <= len(raw_modules) <= 256:
        raise RetiredSourceMetadataError(
            "migration plan modules must contain 1 to 256 paths"
        )
    modules = tuple(
        _primary_path(item, field=f"modules[{index}]")
        for index, item in enumerate(raw_modules)
    )
    if len(set(modules)) != len(modules):
        raise RetiredSourceMetadataError(
            "migration plan modules contains a duplicated path"
        )
    if end_date:
        if len(modules) != 1:
            raise RetiredSourceMetadataError("an end date plan names one module")
        from .rule_end_date import load_end_date

        load_end_date(payload, modules[0])
    canonical = canonical_json_bytes(payload)
    return RetiredSourceMetadataPlan(
        base, modules, payload, canonical, _sha256(canonical)
    )


class _UniqueLoader(yaml.SafeLoader):
    pass


def _construct_mapping(loader: _UniqueLoader, node: MappingNode, deep: bool = False):
    result = {}
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            raise RetiredSourceMetadataError("RuleSpec contains a YAML merge key")
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in result:
                raise RetiredSourceMetadataError(
                    f"RuleSpec contains duplicate key {key!r}"
                )
            result[key] = loader.construct_object(value_node, deep=deep)
        except TypeError as exc:
            raise RetiredSourceMetadataError(
                "RuleSpec mapping contains a nonscalar key"
            ) from exc
    return result


_UniqueLoader.add_constructor("tag:yaml.org,2002:map", _construct_mapping)


def _yaml(raw: bytes) -> tuple[str, dict[str, object], MappingNode]:
    try:
        text = raw.decode("utf-8")
        if re.search(r"\r(?!\n)|[\x85\u2028\u2029]", text):
            raise RetiredSourceMetadataError(
                "RuleSpec contains an unsupported YAML line break"
            )
        payload = yaml.load(text, Loader=_UniqueLoader)
        root = yaml.compose(text)
    except (UnicodeError, yaml.YAMLError, RecursionError) as exc:
        raise RetiredSourceMetadataError("RuleSpec is not valid UTF-8 YAML") from exc
    if not isinstance(payload, dict) or not isinstance(root, MappingNode):
        raise RetiredSourceMetadataError("RuleSpec root must be a mapping")
    return text, payload, root


def _fields(node: MappingNode) -> dict[str, tuple[ScalarNode, Node]]:
    return {
        key.value: (key, value)
        for key, value in node.value
        if isinstance(key, ScalarNode)
    }


def _last_content_end(node: Node) -> int:
    if isinstance(node, MappingNode):
        return max(
            (_last_content_end(value) for _, value in node.value),
            default=node.end_mark.index,
        )
    if isinstance(node, SequenceNode):
        return max(
            (_last_content_end(value) for value in node.value),
            default=node.end_mark.index,
        )
    return node.end_mark.index


def _require_canonical_value_node(node: Node, *, column: int, text: str) -> None:
    """Require two-space block nesting for the values history we remove."""

    error = "values does not have canonical block YAML indentation"
    if isinstance(node, MappingNode):
        if node.flow_style or node.start_mark.column != column:
            raise RetiredSourceMetadataError(error)
        for key, value in node.value:
            if not isinstance(key, ScalarNode) or key.start_mark.column != column:
                raise RetiredSourceMetadataError(error)
            _require_canonical_value_node(value, column=column + 2, text=text)
    elif isinstance(node, SequenceNode):
        if node.flow_style or node.start_mark.column != column:
            raise RetiredSourceMetadataError(error)
        for value in node.value:
            if value.start_mark.column != column + 2:
                raise RetiredSourceMetadataError(error)
            _require_canonical_value_node(value, column=column + 2, text=text)
    elif isinstance(node, ScalarNode) and node.style in {"|", ">"}:
        lines = text.splitlines()[node.start_mark.line + 1 : node.end_mark.line]
        indents = [len(line) - len(line.lstrip(" ")) for line in lines if line.strip()]
        if indents and min(indents) != column:
            raise RetiredSourceMetadataError(error)


def _block_span(
    text: str, key: ScalarNode, value: Node, *, field: str
) -> tuple[int, int]:
    start = text.rfind("\n", 0, key.start_mark.index) + 1
    header_end = text.find("\n", start)
    if (
        key.style is not None
        or key.start_mark.column != 4
        or text[start : header_end + 1] != f"    {field}:\n"
        or not isinstance(value, (MappingNode, SequenceNode))
        or value.flow_style
    ):
        raise RetiredSourceMetadataError(f"{field} does not have canonical block YAML")
    if field == "values":
        _require_canonical_value_node(value, column=6, text=text)
    content_end = _last_content_end(value)
    # Block-scalar end marks include their terminal newline and any trailing
    # blank lines consumed by YAML, including |+ history. Ordinary scalar marks
    # precede their newline, so blank lines after ordinary scalars stay outside
    # the removed span.
    if content_end > start and text[content_end - 1 : content_end] == "\n":
        end = content_end
    else:
        newline = text.find("\n", content_end)
        if newline < 0:
            raise RetiredSourceMetadataError(f"{field} block must end with a newline")
        end = newline + 1
    return start, end


def _citation_paths(
    raw: object, *, label: str, canonical: bool = False
) -> tuple[str, ...]:
    if (
        not isinstance(raw, list)
        or not raw
        or not all(isinstance(item, str) and item for item in raw)
    ):
        raise RetiredSourceMetadataError(f"{label} must be a non-empty citation list")
    try:
        parse = (
            require_canonical_corpus_citation_path
            if canonical
            else normalize_corpus_identifier
        )
        return tuple(parse(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise RetiredSourceMetadataError(
            f"{label} must contain exact canonical corpus citation paths"
            if canonical
            else f"{label} contains an invalid corpus identifier"
        ) from exc


def _typed_structure(value: object) -> object:
    """Return a type-preserving YAML form with stable nonfinite float values."""

    if isinstance(value, dict):
        return (
            "mapping",
            frozenset(
                (_typed_structure(key), _typed_structure(item))
                for key, item in value.items()
            ),
        )
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_typed_structure(item) for item in value))
    if isinstance(value, set):
        return ("set", frozenset(_typed_structure(item) for item in value))
    if isinstance(value, float):
        return ("float", value.hex())
    if isinstance(value, (datetime.date, datetime.datetime)):
        return (type(value).__name__, value.isoformat())
    if value is None or isinstance(value, (str, bool, int, bytes)):
        return (type(value).__name__, value)
    raise RetiredSourceMetadataError("RuleSpec contains an unsupported YAML value")


def _history(value: object) -> object:
    """Preserve YAML types JSON cannot represent, alongside the exact raw block.

    Ordinary string-keyed numeric mappings remain ordinary JSON mappings.
    Numeric mapping keys use an explicit entry list so integer ``1`` and string
    ``"1"`` cannot be merged by JSON's mandatory string-key coercion.
    """

    if isinstance(value, dict):
        if all(isinstance(key, str) for key in value):
            return {key: _history(item) for key, item in value.items()}
        return {
            "yaml_mapping_entries": [
                {"key": _history(key), "value": _history(item)}
                for key, item in value.items()
            ]
        }
    if isinstance(value, (list, tuple)):
        return [_history(item) for item in value]
    if isinstance(value, (datetime.date, datetime.datetime)):
        return {"yaml_timestamp": value.isoformat()}
    if isinstance(value, bytes):
        return {"yaml_binary_hex": value.hex()}
    if isinstance(value, set):
        return {"yaml_set": sorted((_history(item) for item in value), key=repr)}
    if isinstance(value, float) and (
        value != value or value in {float("inf"), float("-inf")}
    ):
        return {"yaml_float": repr(value)}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise RetiredSourceMetadataError(
        "removed YAML history contains an unsupported value"
    )


# ASCII digits only: ``\d`` also matches digits of other scripts.
_NUMERIC_LITERAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _same_removed_value(removed: object, candidate: object) -> bool:
    """True when a parameter version states exactly the removed value."""

    if removed is None or candidate is None:
        # A null states no value, so it cannot restate one.
        return False
    if isinstance(removed, bool) or isinstance(candidate, bool):
        return removed is candidate
    if isinstance(removed, (int, float)):
        if isinstance(candidate, str) and _NUMERIC_LITERAL.fullmatch(candidate.strip()):
            candidate = decimal.Decimal(candidate.strip())
        if isinstance(candidate, (int, float, decimal.Decimal)):
            try:
                return decimal.Decimal(str(removed)) == decimal.Decimal(str(candidate))
            except decimal.InvalidOperation:
                return False
        return False
    try:
        return _typed_structure(removed) == _typed_structure(candidate)
    except RetiredSourceMetadataError:
        return False


def _latest_version(versions: object, *, name: object) -> tuple[str, Mapping]:
    """Return the version with the one greatest ``effective_from`` date."""

    dated: list[tuple[str, Mapping]] = []
    for version in versions if isinstance(versions, list) else ():
        start = version.get("effective_from") if isinstance(version, dict) else None
        if isinstance(start, datetime.datetime):
            start = None
        elif isinstance(start, datetime.date):
            start = start.isoformat()
        if not isinstance(start, str) or _ISO_DATE.fullmatch(start) is None:
            raise RetiredSourceMetadataError(
                f"parameter rule {name!r} has a version without an ISO "
                "effective_from date"
            )
        dated.append((start, version))
    latest = max((start for start, _ in dated), default=None)
    matches = [version for start, version in dated if start == latest]
    if len(matches) != 1:
        raise RetiredSourceMetadataError(
            f"parameter rule {name!r} does not have exactly one latest version"
        )
    return latest, matches[0]


def require_values_match_parameters(
    payload: Mapping[str, object], values: Mapping[object, object]
) -> dict[str, str]:
    """Refuse to drop a ``values`` history that its module does not restate.

    Each removed entry must name exactly one ``kind: parameter`` rule of the
    same module. A removed entry carries no date, so it is compared with the
    LATEST version of that rule only (the one greatest ``effective_from``):
    that version must state the same value (``values``, ``value``, or a formula
    that is one numeric literal). An earlier version never satisfies the
    proof. A table compares as a whole: a missing row is a difference.

    Returns the matched ``effective_from`` date for each removed entry.
    """

    rules = payload.get("rules")
    by_name: dict[object, list[Mapping[str, object]]] = {}
    for rule in rules if isinstance(rules, list) else ():
        if isinstance(rule, dict) and rule.get("kind") == "parameter":
            by_name.setdefault(rule.get("name"), []).append(rule)
    matched: dict[str, str] = {}
    for name, removed in values.items():
        owners = by_name.get(name, [])
        if not isinstance(name, str) or len(owners) != 1:
            raise RetiredSourceMetadataError(
                f"removed values entry {name!r} does not name exactly one "
                "parameter rule of the module"
            )
        effective_from, latest = _latest_version(owners[0].get("versions"), name=name)
        candidates = [
            latest[key] for key in ("values", "value", "formula") if key in latest
        ]
        if not any(_same_removed_value(removed, item) for item in candidates):
            raise RetiredSourceMetadataError(
                f"removed values entry {name!r} differs from the latest version "
                f"({effective_from}) of its parameter rule"
            )
        matched[name] = effective_from
    return matched


def rule_cited_paths(payload: Mapping[str, object]) -> tuple[str, ...]:
    """Return every unit that a proof atom of the module's rules cites.

    Only ``proof.atoms[].source.corpus_citation_path`` counts, under a rule's
    ``metadata.proof`` or, when the rule has none, its own ``proof``: the place
    the validator reads a rule's source units from. A ``corpus_citation_path``
    key anywhere else under ``rules`` (a note, a comment record) is no proof
    binding and does not make its unit a primary.
    """

    found: set[str] = set()
    rules = payload.get("rules")
    for rule in rules if isinstance(rules, list) else ():
        if not isinstance(rule, dict):
            continue
        metadata = rule.get("metadata")
        proof = metadata.get("proof") if isinstance(metadata, dict) else None
        if not isinstance(proof, dict):
            proof = rule.get("proof")
        atoms = proof.get("atoms") if isinstance(proof, dict) else None
        for atom in atoms if isinstance(atoms, list) else ():
            source = atom.get("source") if isinstance(atom, dict) else None
            cited = (
                source.get("corpus_citation_path") if isinstance(source, dict) else None
            )
            if isinstance(cited, str):
                found.add(cited)
    return tuple(sorted(found))


def _node_shape(node: Node) -> object:
    """A constructor-free statement of one YAML node: tags and scalar text."""

    if isinstance(node, ScalarNode):
        return (node.tag, node.value)
    if isinstance(node, SequenceNode):
        return (node.tag, [_node_shape(item) for item in node.value])
    if isinstance(node, MappingNode):
        return (
            node.tag,
            [(_node_shape(key), _node_shape(item)) for key, item in node.value],
        )
    raise RetiredSourceMetadataError("RuleSpec has an unsupported YAML node")


def _shape_outside_source_verification(raw: bytes) -> object:
    """Parse ``raw`` on its own and drop only ``module.source_verification``."""

    try:
        root = yaml.compose(raw.decode("utf-8"), Loader=yaml.SafeLoader)
    except (UnicodeError, yaml.YAMLError, RecursionError) as exc:
        raise RetiredSourceMetadataError("RuleSpec is not valid YAML") from exc
    if not isinstance(root, MappingNode):
        raise RetiredSourceMetadataError("RuleSpec root is not a mapping")
    entries = []
    for key, item in root.value:
        shape = _node_shape(item)
        if (
            isinstance(key, ScalarNode)
            and key.value == "module"
            and isinstance(item, MappingNode)
        ):
            shape = (
                item.tag,
                [
                    (_node_shape(inner_key), _node_shape(inner))
                    for inner_key, inner in item.value
                    if not (
                        isinstance(inner_key, ScalarNode)
                        and inner_key.value == "source_verification"
                    )
                ],
            )
        entries.append((_node_shape(key), shape))
    return entries


def _checked_paths_insertion(
    text: str, upstream_node: Node, missing: tuple[str, ...]
) -> tuple[int, int, str]:
    """Return the edit that appends ``missing`` to a canonical block list."""

    error = "upstream_source_check.checked_paths does not have canonical block YAML"
    if not isinstance(upstream_node, MappingNode) or upstream_node.flow_style:
        raise RetiredSourceMetadataError(error)
    key, value = _fields(upstream_node).get("checked_paths", (None, None))
    if (
        key is None
        or key.style is not None
        or not isinstance(value, SequenceNode)
        or value.flow_style
        or not value.value
    ):
        raise RetiredSourceMetadataError(error)
    columns = set()
    for item in value.value:
        line_start = text.rfind("\n", 0, item.start_mark.index) + 1
        prefix = text[line_start : item.start_mark.index]
        if (
            not isinstance(item, ScalarNode)
            or item.style is not None
            or item.start_mark.line != item.end_mark.line
            or prefix != " " * (len(prefix) - 2) + "- "
            or text[item.start_mark.index : item.end_mark.index] != item.value
        ):
            raise RetiredSourceMetadataError(error)
        columns.add(len(prefix) - 2)
        # No comment or other text may follow an item on its line.
        line_end = text.find("\n", item.end_mark.index)
        if line_end < 0 or text[item.end_mark.index : line_end].strip():
            raise RetiredSourceMetadataError(error)
    # No comment or blank line may stand between two items.
    if any(
        right.start_mark.line != left.start_mark.line + 1
        for left, right in zip(value.value, value.value[1:])
    ):
        raise RetiredSourceMetadataError(error)
    last = value.value[-1]
    newline = text.find("\n", last.end_mark.index)
    if len(columns) != 1:
        raise RetiredSourceMetadataError(error)
    indent = " " * columns.pop()
    return (
        newline + 1,
        newline + 1,
        "".join(f"{indent}- {item}\n" for item in missing),
    )


def rewrite_source_metadata(
    raw: bytes, *, plan_schema: str = PLAN_SCHEMA
) -> SourceMetadataRewrite:
    """Perform versioned R1/R2/R3 edits, then prove exact structural equality."""

    if plan_schema not in PLAN_SCHEMAS:
        raise RetiredSourceMetadataError("migration plan schema_version is unsupported")
    allow_urls = plan_schema in _URL_PLAN_SCHEMAS
    option_a = plan_schema == PLAN_SCHEMA_V3
    text, payload, root = _yaml(raw)
    module = payload.get("module")
    verification = (
        module.get("source_verification") if isinstance(module, dict) else None
    )
    if not isinstance(verification, dict) or not (
        (
            {"values", "corpus_citation_paths"}
            | ({"source_urls"} if allow_urls else set())
        )
        & verification.keys()
    ):
        raise RetiredSourceMetadataError(
            "nothing-to-migrate: module has neither retired shape"
        )
    try:
        if any(
            isinstance(token, (AnchorToken, AliasToken)) for token in yaml.scan(text)
        ):
            raise RetiredSourceMetadataError(
                "migration refuses YAML anchors or aliases"
            )
    except (yaml.YAMLError, RecursionError) as exc:
        raise RetiredSourceMetadataError("RuleSpec is not valid YAML") from exc
    module_node = _fields(root).get("module", (None, None))[1]
    verification_node = (
        _fields(module_node).get("source_verification", (None, None))[1]
        if isinstance(module_node, MappingNode)
        else None
    )
    if not isinstance(verification_node, MappingNode) or verification_node.flow_style:
        raise RetiredSourceMetadataError(
            "source_verification must be canonical block YAML"
        )
    fields = _fields(verification_node)
    expected = copy.deepcopy(payload)
    expected_verification = expected["module"]["source_verification"]
    edits: list[tuple[int, int, str]] = []
    values = None
    values_yaml = None
    values_versions = None
    cited = None
    removed_paths = None
    ancestor = None
    removed_urls = None
    removed_urls_yaml = None
    added_checked = None
    created_upstream = False
    if allow_urls and "source_urls" in verification:
        citation = verification.get("corpus_citation_path")
        if not isinstance(citation, str) or not citation.strip():
            raise RetiredSourceMetadataError(
                "source_urls removal requires a singular citation"
            )
        try:
            normalize_corpus_identifier(citation)
        except (TypeError, ValueError) as exc:
            raise RetiredSourceMetadataError(
                "source_urls has an invalid singular citation"
            ) from exc
        urls = verification["source_urls"]
        if (
            not isinstance(urls, list)
            or not urls
            or not all(isinstance(url, str) and url.strip() for url in urls)
        ):
            raise RetiredSourceMetadataError(
                "source_urls must be a non-empty string list"
            )
        start, end = _block_span(text, *fields["source_urls"], field="source_urls")
        url_node = fields["source_urls"][1]
        if (
            not isinstance(url_node, SequenceNode)
            or url_node.start_mark.column != 6
            or any(
                not isinstance(item, ScalarNode)
                or item.start_mark.column != 8
                or item.style in {"|", ">"}
                or item.start_mark.line != item.end_mark.line
                for item in url_node.value
            )
        ):
            raise RetiredSourceMetadataError(
                "source_urls does not have canonical block YAML"
            )
        removed_urls = tuple(urls)
        removed_urls_yaml = text[start:end]
        edits.append((start, end, ""))
        del expected_verification["source_urls"]
    if "values" in verification:
        values = verification["values"]
        if not isinstance(values, dict) or not values:
            raise RetiredSourceMetadataError(
                "source_verification.values must be a non-empty mapping"
            )
        if option_a:
            values_versions = require_values_match_parameters(payload, values)
        start, end = _block_span(text, *fields["values"], field="values")
        values_yaml = text[start:end]
        if option_a and "#" in values_yaml:
            # A comment is not part of the parsed history the proof compares.
            raise RetiredSourceMetadataError(
                "source_verification.values contains a comment or a '#' character"
            )
        edits.append((start, end, ""))
        del expected_verification["values"]
    if "corpus_citation_paths" in verification:
        mixed = "corpus_citation_path" in verification
        if mixed and not option_a:
            raise RetiredSourceMetadataError(
                "source_verification mixes singular and plural citation fields"
            )
        if "source_sha256" in verification:
            raise RetiredSourceMetadataError(
                "plural source_sha256 has ambiguous aggregate source identity; "
                + _SHAPE_DECISION
            )
        raw_paths = verification["corpus_citation_paths"]
        paths = _citation_paths(
            raw_paths, label="corpus_citation_paths", canonical=True
        )
        candidates = [
            item
            for item in paths
            if all(item == other or other.startswith(item + "/") for other in paths)
        ]
        single_ancestor = len(candidates) == 1 and not mixed
        if not single_ancestor and not option_a:
            raise RetiredSourceMetadataError(
                "plural citations do not have exactly one ancestor; " + _SHAPE_DECISION
            )
        if any(
            any(character in item for character in "\r\n#'\"") or item.strip() != item
            for item in raw_paths
        ):
            raise RetiredSourceMetadataError(
                "corpus_citation_paths must use canonical plain YAML scalars"
            )
        upstream = verification.get("upstream_source_check")
        has_upstream = "upstream_source_check" in verification
        checked: tuple[str, ...] = ()
        if has_upstream:
            if not isinstance(upstream, dict):
                raise RetiredSourceMetadataError(
                    "upstream_source_check is inconsistent with plural citation history"
                )
            checked = _citation_paths(
                upstream.get("checked_paths"),
                label="upstream_source_check.checked_paths",
            )
        start, end = _block_span(
            text, *fields["corpus_citation_paths"], field="corpus_citation_paths"
        )
        # v3 also admits the indentless block list ("    - item"), the form
        # most modules on main carry; both are the same block sequence.
        item_indents = ("      ", "    ") if option_a else ("      ",)
        item_indent = next(
            (
                indent
                for indent in item_indents
                if text[start:end]
                == "    corpus_citation_paths:\n"
                + "".join(f"{indent}- {item}\n" for item in raw_paths)
            ),
            None,
        )
        if item_indent is None:
            raise RetiredSourceMetadataError(
                "corpus_citation_paths does not have exact canonical block YAML"
            )
        replacement = ""
        if single_ancestor and not option_a:
            ancestor = candidates[0]
            if has_upstream and (
                ancestor not in checked or not set(paths).issubset(checked)
            ):
                raise RetiredSourceMetadataError(
                    "upstream_source_check is inconsistent with plural citation history"
                )
        else:
            # Option A: no listed path is lost; each one is kept in
            # checked_paths. A list with one ancestor of all its paths takes
            # that ancestor as the primary citation. Any other list spans
            # units and takes its first listed path.
            if list(raw_paths) != list(paths) or len(set(paths)) != len(paths):
                raise RetiredSourceMetadataError(
                    "corpus_citation_paths must list distinct canonical paths"
                )
            ancestor = candidates[0] if single_ancestor else paths[0]
            if mixed and verification["corpus_citation_path"] != ancestor:
                raise RetiredSourceMetadataError(
                    "the singular citation is not the first listed plural path"
                )
            cited = rule_cited_paths(payload)
            if not single_ancestor and ancestor not in cited:
                # The list spans units, so the primary must be a unit that the
                # module's own rules bind. Without that evidence the choice of
                # a primary needs a reviewed decision.
                raise RetiredSourceMetadataError(
                    "the first listed plural path is not a unit that the "
                    "module's rules cite; the primary citation needs a reviewed "
                    "decision"
                )
            if has_upstream:
                if (
                    set(upstream) != {"status", "checked_paths", "rationale"}
                    or not isinstance(upstream["status"], str)
                    or not isinstance(upstream["rationale"], str)
                ):
                    raise RetiredSourceMetadataError(
                        "upstream_source_check is not the exact three-field record"
                    )
                missing = tuple(item for item in paths if item not in checked)
                if missing:
                    edits.append(
                        _checked_paths_insertion(
                            text, fields["upstream_source_check"][1], missing
                        )
                    )
                    expected_verification["upstream_source_check"]["checked_paths"] = [
                        *upstream["checked_paths"],
                        *missing,
                    ]
                added_checked = missing
            else:
                replacement = (
                    "    upstream_source_check:\n"
                    f"      status: {PLURAL_HISTORY_STATUS}\n"
                    "      checked_paths:\n"
                    + "".join(f"  {item_indent}- {item}\n" for item in paths)
                    + f"      rationale: {PLURAL_HISTORY_RATIONALE}\n"
                )
                expected_verification["upstream_source_check"] = {
                    "status": PLURAL_HISTORY_STATUS,
                    "checked_paths": list(paths),
                    "rationale": PLURAL_HISTORY_RATIONALE,
                }
                added_checked = tuple(paths)
                created_upstream = True
        if not mixed:
            replacement = f"    corpus_citation_path: {ancestor}\n" + replacement
        edits.append((start, end, replacement))
        removed_paths = tuple(raw_paths)
        del expected_verification["corpus_citation_paths"]
        expected_verification["corpus_citation_path"] = ancestor
    updated = text
    # Edits never overlap: each one is a whole block or an insertion point
    # inside a different block of source_verification.
    ordered = sorted(edits)
    if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
        raise RetiredSourceMetadataError("migration edits overlap")
    for start, end, replacement in reversed(ordered):
        updated = updated[:start] + replacement + updated[end:]
    after = updated.encode("utf-8")
    _, actual, _ = _yaml(after)
    if _typed_structure(actual) != _typed_structure(expected):
        raise RetiredSourceMetadataError(
            "migration changed unrelated RuleSpec structure"
        )
    if option_a and _shape_outside_source_verification(
        after
    ) != _shape_outside_source_verification(raw):
        # A second proof that shares no parsed object with the first one: both
        # byte strings are composed again, and every node outside
        # module.source_verification (rules, parameters, tests, every other
        # module field) must have the same tags, order and scalar text.
        raise RetiredSourceMetadataError(
            "migration changed RuleSpec content outside source_verification"
        )
    return SourceMetadataRewrite(
        after,
        values,
        values_yaml,
        removed_paths,
        ancestor,
        removed_urls,
        removed_urls_yaml,
        added_checked,
        created_upstream,
        values_versions,
        cited,
    )


_BINDING_KEYS: Final = frozenset(
    {
        "release_name",
        "release_content_sha256",
        "release_selector_sha256",
        "primaries",
    }
)
_BINDING_PRIMARY_KEYS: Final = frozenset(
    {
        "path",
        "corpus_citation_path",
        "resolved_corpus_citation_path",
        "record_id",
        "source_sha256",
    }
)
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def _promoted_primaries(
    primary_records: list[dict[str, object]],
) -> list[tuple[str, str]]:
    """Return ``(module path, citation)`` for each source that needs a binding.

    That is each primary that a plural list gave, and each source that an end
    date plan quotes.
    """

    return [
        (record["path"], record["corpus_citation_path"])
        for record in primary_records
        if record.get("removed_corpus_citation_paths") is not None
    ] + [
        (record["path"], citation)
        for record in primary_records
        for citation in record.get("cited_sources", ())
    ]


def _validated_corpus_binding(
    binding: object, primary_records: list[dict[str, object]]
) -> dict[str, object]:
    """Require the exact binding shape for exactly the promoted primaries."""

    error = "migration corpus binding does not have the exact schema"
    if (
        not isinstance(binding, dict)
        or set(binding) != _BINDING_KEYS
        or not isinstance(binding["release_name"], str)
        or not binding["release_name"]
        or not isinstance(binding["primaries"], list)
        or any(
            not isinstance(binding[key], str)
            or _SHA256_HEX.fullmatch(binding[key]) is None
            for key in ("release_content_sha256", "release_selector_sha256")
        )
    ):
        raise RetiredSourceMetadataError(error)
    for record in binding["primaries"]:
        if (
            not isinstance(record, dict)
            or set(record) != _BINDING_PRIMARY_KEYS
            or any(not isinstance(value, str) or not value for value in record.values())
            or _SHA256_HEX.fullmatch(record["source_sha256"]) is None
        ):
            raise RetiredSourceMetadataError(error)
        if record["resolved_corpus_citation_path"] != record["corpus_citation_path"]:
            raise RetiredSourceMetadataError(
                f"{record['path']}: primary citation "
                f"{record['corpus_citation_path']} is not bound to its own "
                "exact corpus row"
            )
    if [
        (record["path"], record["corpus_citation_path"])
        for record in binding["primaries"]
    ] != _promoted_primaries(primary_records):
        raise RetiredSourceMetadataError(
            "migration corpus binding does not cover exactly the promoted primaries"
        )
    return {
        **{key: binding[key] for key in sorted(_BINDING_KEYS - {"primaries"})},
        "primaries": [dict(record) for record in binding["primaries"]],
    }


def bind_primaries_to_corpus(
    migration: "RetiredSourceMetadataMigration",
    resolve,
    *,
    release_name: str,
    release_content_sha256: str,
    release_selector_sha256: str,
) -> dict[str, object]:
    """Bind each promoted primary path to its own exact row of one release.

    ``resolve`` reads one citation path from the bound corpus release and
    raises when the release has no such provision. The row it returns must be
    the row of the requested path itself: a parent row that only contains the
    requested unit is refused. Only a path this migration promoted from a
    plural list is bound: an unchanged singular citation is the validator's
    subject, as before.
    """

    records = []
    for path, primary in _promoted_primaries(list(migration.receipt["primaries"])):
        try:
            resolved = resolve(primary)
        except (OSError, ValueError, RuntimeError, LookupError) as exc:
            raise RetiredSourceMetadataError(
                f"{path}: primary citation {primary} does not resolve "
                f"in the bound corpus release: {exc}"
            ) from exc
        row = getattr(resolved, "row", None)
        if (
            getattr(resolved, "citation_path", None) != primary
            or getattr(row, "citation_path", None) != primary
            or getattr(resolved, "slice_required", True) is not False
        ):
            raise RetiredSourceMetadataError(
                f"{path}: primary citation {primary} has no exact row of its "
                "own in the bound corpus release"
            )
        records.append(
            {
                "path": path,
                "corpus_citation_path": primary,
                "resolved_corpus_citation_path": resolved.citation_path,
                "record_id": row.record_id,
                "source_sha256": resolved.stored_body_sha256,
            }
        )
    return _validated_corpus_binding(
        {
            "release_name": release_name,
            "release_content_sha256": release_content_sha256,
            "release_selector_sha256": release_selector_sha256,
            "primaries": records,
        },
        list(migration.receipt["primaries"]),
    )


def require_no_new_numeric_finding(
    migration: "RetiredSourceMetadataMigration",
    *,
    base_files: Mapping[str, bytes],
    source_text,
) -> None:
    """Refuse a promoted primary that makes a rule's number ungrounded.

    A plural list let every listed unit ground the module's numbers. One
    primary citation does not. The validator reads, for each number, the
    module source (the primary) and the evidence of the proof atom at the
    number's own path. For a module that this migration writes (the record
    ``plural_citation_history``), an atom that cites a listed unit also gets
    the text of that unit (owner decision of 2026-12-17), so a table on the
    second listed page stays grounded when its own rule cites that page. A
    number that only another listed unit states, or a rule with no atom at the
    number's path, is not grounded. So
    the validator's own grounding check runs twice for each module whose
    primary a plural list gave: on the base bytes with the text of all listed
    units as the module source, and on the migrated bytes with the text of the
    primary alone. A finding that only the second run has means the migration
    would change a validator result. The module then needs a reviewed decision
    (one module for each unit, or a waiver) and is refused here.

    ``source_text`` returns the release text of one citation path, or ``None``
    when the release has no such unit. No model is called.
    """

    after_bytes = {item.path.as_posix(): item.after for item in migration.files}
    for record in migration.receipt["primaries"]:
        listed = record.get("removed_corpus_citation_paths")
        primary = record.get("corpus_citation_path")
        if listed is None or primary is None:
            continue
        path = record["path"]
        proof_texts = {
            cited: source_text(cited) for cited in record.get("rule_cited_paths") or ()
        }
        try:
            before = find_ungrounded_numeric_issues_scoped(
                base_files[path].decode("utf-8"),
                module_source_text="\n\n".join(
                    text for text in map(source_text, listed) if text
                ),
                proof_source_texts=proof_texts,
            )
            after = find_ungrounded_numeric_issues_scoped(
                after_bytes[path].decode("utf-8"),
                module_source_text=source_text(primary),
                module_citation_path=primary,
                proof_source_texts=proof_texts,
            )
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise RetiredSourceMetadataError(
                f"{path}: cannot compare numeric grounding before and after: {exc}"
            ) from exc
        known = set(before)
        new = [issue for issue in after if issue not in known]
        if new:
            raise RetiredSourceMetadataError(
                f"{path}: with {primary} as the one primary citation, "
                f"{len(new)} numeric finding(s) appear that the listed paths "
                f"together do not have (first: {new[0]}); the module needs a "
                "reviewed decision (one module for each unit, or a waiver)"
            )


# The two findings that the retired layout itself causes. The validator has no
# typed check for either, so each is named by its exact message text; a test
# pins both texts against the validator's own output.
RETIRED_LAYOUT_FINDINGS: Final = (
    "Plural corpus source paths are not supported: replace "
    "$.module.source_verification.corpus_citation_paths with exactly one "
    "resolver-attested `corpus_citation_path` per RuleSpec module. Encode "
    "other sources separately and import them.",
    "Rule source locator required: module.source_verification must include "
    "exactly one `corpus_citation_path` when executable rules are present.",
)
# The finding that the source text does not state a ``values`` entry.
_REMOVED_VALUES_FINDING: Final = "Source verification value missing: "
# How a finding names the unit of a module that has none.
_NO_MODULE_UNIT_LABELS: Final = ("<no unit>", "the module unit")
# The one check whose finding the missing unit explains: "this rule quotes no
# text of the module unit". Another check that names the missing unit in its
# message is not explained by it.
_NO_MODULE_UNIT_CHECK: Final = "proof:source-evidence/excerpt-required"
_MODULE_UNIT: Final = "<module unit>"


def finding_identity(
    finding: Mapping[str, object], *, module_unit: str | None = None
) -> tuple[str, str]:
    """Return ``(check id, fingerprint)`` of one validator finding.

    A typed finding is identified as the validator identifies it: by its
    check id, its subject and its expected value. An untyped finding has the
    check id ``untyped`` and is identified by its message. A report-mode
    finding has the prefix ``report:``.

    One thing is left out of the identity: the name of the module's own unit.
    A plural module has no unit, so a finding about "the module unit" names
    none on the base bytes and names the primary on the migrated bytes. That
    is one finding said twice, so ``module_unit`` (the primary) and the two
    labels of a missing unit are replaced by one token on both sides.
    """

    labels = (*((module_unit,) if module_unit else ()), *_NO_MODULE_UNIT_LABELS)

    def blind(value: object) -> object:
        if not isinstance(value, str):
            return value
        for label in labels:
            value = value.replace(label, _MODULE_UNIT)
        return value

    check = finding.get("check")
    prefix = "report:" if finding.get("mode") == "report" else ""
    if isinstance(check, str) and check:
        subject = finding.get("subject")
        payload: object = [
            check,
            {
                str(key): blind(value)
                for key, value in sorted(
                    (subject if isinstance(subject, Mapping) else {}).items()
                )
                if not (key == "citation" and value in labels)
            },
            blind(finding.get("expected")),
        ]
        name = prefix + check
    else:
        payload = [None, blind(str(finding.get("message")))]
        name = prefix + "untyped"
    return name, _sha256(canonical_json_bytes(payload))[:16]


# The validator's finding for a number that its evidence does not state. The
# validator has no typed check for it; a test pins this text against the
# validator's own output.
_NUMERIC_FINDING: Final = re.compile(
    r"Ungrounded generated numeric literal: (?P<display>.+?) does not appear "
    r"as a substantive numeric value in the source text\."
)


# The validator's finding for a proof import whose declared hash is not the
# hash of the target module. The validator has no typed check for it; a test
# pins this text against the validator's own output.
_PROOF_IMPORT_HASH_FINDING: Final = re.compile(
    r"Proof import hash mismatch: `(?P<rule>[^`]+)` proof atom (?P<atom>\d+) "
    r"imports `(?P<target>[^`]+)` with `hash: (?P<declared>[^`]+)`, "
    r"expected `(?P<expected>sha256:[0-9a-f]{64})`\."
)
_MASKED_TARGET_HASH: Final = "<target module hash>"
CASCADE_REKEYED_REASON: Final = "cascade-rekeyed-stale-pin"


def cascade_rekeyed_findings(
    before: "Sequence[Mapping[str, object]]",
    after: "Sequence[Mapping[str, object]]",
    cascade_rewrites: "Sequence[Mapping[str, object]]",
) -> list[Mapping[str, object]] | None:
    """Return the base findings that the cascade only re-keyed, or ``None``.

    A proof import that pins a target module at a hash that is already stale
    on the base keeps that pin: the cascade rewrites only current pins. When
    the migration changes the target module, the validator's finding for the
    stale pin names the new hash of the target as the expected value. That is
    the same finding with a new key. It is accepted only when all three hold:

    1. the declared hash is unchanged: the finding text, with only the
       expected hash masked, is byte-identical on both sides;
    2. the expected hash moves exactly from the base hash to the replacement
       hash of the one cascade pair that the migration's own receipt records
       for the same target module (every rewrite of that module carries the
       same pair);
    3. with the expected hash masked, the base and after finding sets of the
       module are the same multiset.

    Anything else returns ``None``, and the caller refuses as before. The
    result lists the base findings whose expected hash moved.
    """

    pairs: dict[str, set[tuple[object, object]]] = {}
    for record in cascade_rewrites:
        pairs.setdefault(str(record.get("target_path")), set()).add(
            (record.get("base_target_hash"), record.get("replacement_hash"))
        )

    def keyed(findings):
        groups: dict[tuple[str, str], list[tuple[str | None, str | None]]] = {}
        for finding in findings:
            message = str(finding.get("message"))
            match = (
                None
                if finding.get("check")
                else _PROOF_IMPORT_HASH_FINDING.fullmatch(message)
            )
            if match is None:
                identity = finding_identity(finding)
                groups.setdefault(identity, []).append((None, None))
                continue
            masked = (
                message[: match.start("expected")]
                + _MASKED_TARGET_HASH
                + message[match.end("expected") :]
            )
            identity = finding_identity({**finding, "message": masked})
            groups.setdefault(identity, []).append((match["target"], match["expected"]))
        return groups

    base_groups, after_groups = keyed(before), keyed(after)
    if {key: len(value) for key, value in base_groups.items()} != {
        key: len(value) for key, value in after_groups.items()
    }:
        return None
    moved: set[tuple[str, str]] = set()
    for key, base_items in base_groups.items():
        after_items = after_groups[key]
        if sorted(base_items, key=str) == sorted(after_items, key=str):
            continue
        target = base_items[0][0]
        if target is None:
            return None
        reference = _parse_rulespec_target(target)
        if reference is None:
            return None
        target_path = (Path(reference.prefix) / reference.relative_path).as_posix()
        recorded = pairs.get(target_path, set())
        if len(recorded) != 1:
            return None
        ((old, new),) = recorded
        if not isinstance(old, str) or not isinstance(new, str) or old == new:
            return None
        if any(expected != old for _, expected in base_items) or any(
            expected != new for _, expected in after_items
        ):
            return None
        moved.add(key)
    if not moved:
        return None
    result = []
    for finding in before:
        message = str(finding.get("message"))
        match = (
            None
            if finding.get("check")
            else _PROOF_IMPORT_HASH_FINDING.fullmatch(message)
        )
        if match is None:
            continue
        masked = (
            message[: match.start("expected")]
            + _MASKED_TARGET_HASH
            + message[match.end("expected") :]
        )
        if finding_identity({**finding, "message": masked}) in moved:
            result.append(finding)
    return result


def _has_evidence_atom_without_citation(content: bytes) -> bool:
    """Say whether a proof atom carries evidence text and cites no unit."""

    try:
        payload = yaml.safe_load(content.decode("utf-8"))
    except (UnicodeError, yaml.YAMLError):
        return True
    rules = payload.get("rules") if isinstance(payload, dict) else None
    for rule in rules if isinstance(rules, list) else ():
        metadata = rule.get("metadata") if isinstance(rule, dict) else None
        proof = metadata.get("proof") if isinstance(metadata, dict) else None
        if not isinstance(proof, dict) and isinstance(rule, dict):
            proof = rule.get("proof")
        atoms = proof.get("atoms") if isinstance(proof, dict) else None
        for atom in atoms if isinstance(atoms, list) else ():
            source = atom.get("source") if isinstance(atom, dict) else None
            if not isinstance(source, dict):
                continue
            cited = source.get("corpus_citation_path")
            if isinstance(cited, str) and cited.strip():
                continue
            if any(
                isinstance(source.get(field), str) and source[field].strip()
                for field in ("excerpt", "quote")
            ) or isinstance(source.get("table"), dict):
                return True
    return False


def own_unit_grounded_numbers(
    after: bytes, *, listed_paths: "Sequence[str]", source_text
) -> frozenset[str]:
    """Return the numbers of a migrated module that their own units state.

    A number is in the result only when the text of the unit that its own
    rule cites, in the proof atom at the number's own path, states it. The
    validator's grounding function decides that, as it does for a module with
    one source; no module source text is given, so nothing but the rule's own
    atom can ground a number. Only the listed units are read: an atom that
    cites another unit, or a listed unit that the release does not hold, has no
    text. A rule with no atom at the number's path grounds nothing. A number
    that the module writes in several places is in the result only when every
    place is grounded this way.

    The validator accepts an excerpt, a quote or a table cell of an atom that
    cites no unit as it is written, with no unit text to hold it to. Such an
    atom states a number that no listed unit is known to state, so a module
    that has one gets the empty result: the function cannot tell which
    numbers that atom grounded.

    Each number is named as the validator's finding names it (``0.20 (0.2)``).
    ``source_text`` returns the release text of one citation path, or ``None``.
    """

    if _has_evidence_atom_without_citation(after):
        return frozenset()
    texts = {path: source_text(path) for path in listed_paths}
    grounded: dict[str, bool] = {}
    for _line, raw, value, is_grounded in evaluate_numeric_grounding_values_scoped(
        after.decode("utf-8"),
        module_source_text=None,
        proof_source_texts=texts,
    ):
        display = raw if raw == f"{value:g}" else f"{raw} ({value:g})"
        grounded[display] = grounded.get(display, True) and bool(is_grounded)
    return frozenset(display for display, every in grounded.items() if every)


def finding_changes(
    before: "Sequence[Mapping[str, object]]",
    after: "Sequence[Mapping[str, object]]",
    *,
    module_unit: str | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Return the findings that ``after`` gains and the ones it loses.

    Findings are counted by identity: a second finding with an identity that
    ``before`` has once is a gained finding. Each returned record has
    ``check``, ``fingerprint`` and ``message``.
    """

    def records(findings):
        found = []
        for finding in findings:
            check, fingerprint = finding_identity(finding, module_unit=module_unit)
            found.append(
                {
                    "check": check,
                    "fingerprint": fingerprint,
                    "message": str(finding.get("message")),
                }
            )
        return found

    def surplus(records_, others):
        left: dict[tuple[str, str], int] = {}
        for other in others:
            key = (other["check"], other["fingerprint"])
            left[key] = left.get(key, 0) + 1
        found = []
        for record in records_:
            key = (record["check"], record["fingerprint"])
            if left.get(key, 0) > 0:
                left[key] -= 1
            else:
                found.append(record)
        return found

    before_records, after_records = records(before), records(after)
    return (
        surplus(after_records, before_records),
        surplus(before_records, after_records),
    )


def require_no_new_finding(
    migration: "RetiredSourceMetadataMigration",
    *,
    findings,
    source_text=None,
) -> list[dict[str, object]]:
    """Refuse a migration that changes a validator finding of a changed module.

    The numeric check above compares one check under one reading of the
    plural list. This check compares every finding of the validator's CI
    stage that needs no rules engine, on the bytes as they are: ``findings``
    is called with a changed path and ``"before"`` (the base tree) or
    ``"after"`` (the base tree with every planned file) and returns the
    finding records of that module (``static_ci_findings``). Today the
    validator reads no module source text from a plural list, so each check
    that reads that text is silent on the base bytes and can speak on the
    migrated bytes. Every file that the migration changes is compared: the
    primaries, and the importers whose pins the cascade rewrites, because a
    check of an importer can read the module it imports.

    A gained finding refuses the whole plan. A finding that the migrated
    module no longer has refuses it too, unless the retired layout itself
    explains it. Four explanations are accepted, each only on a primary and
    each decided with no judgment (the first three from the finding's own
    text, the fourth by the validator's grounding function):

    - ``retired-layout``: one of the two findings that the layout causes
      (``RETIRED_LAYOUT_FINDINGS``). The migration exists to remove them.
    - ``no-module-unit``: a finding of the check
      ``proof:source-evidence/excerpt-required`` (blocking or report mode)
      that names the missing unit of a module whose plural list the migration
      removes ("quotes no text of ``<no unit>``"). Its premise was that the
      validator could read no unit. A finding of another check is not
      explained, whatever its message names.
    - ``removed-values``: a finding that the source text does not state a
      ``values`` entry, on a module whose ``values`` the migration removes.
      The parameter rule restates that entry (the v3 proof), and the numeric
      grounding check still reads the rule's own number.
    - ``own-unit-grounding`` (owner decision of 2026-12-17): an "Ungrounded
      generated numeric literal" finding on a module whose plural list the
      migration removes, when the unit that the number's own rule cites states
      the number (``own_unit_grounded_numbers``). On the base bytes the
      validator reads no text for a plural list, so it reports the number; on
      the migrated bytes it reads the cited unit. The explanation needs
      ``source_text`` (the release text of one citation path, or ``None``);
      without it no numeric finding is explained.

    Any other finding that goes is a validator result that one primary
    changed and nobody read: a check that the primary's text now satisfies or
    exempts. That is the same event as a gained finding with the sign turned,
    so it needs the same reviewed decision. The accepted ones do not go
    unseen: every one is returned with its explanation, and the command
    prints the list.

    One more case, only on a changed file that is no primary (owner decision
    of 2026-12-18): a stale proof pin that the cascade keeps, whose finding
    only names the target module's new hash (``cascade_rekeyed_findings``).
    Its gained and gone findings are one finding with the reason
    ``cascade-rekeyed-stale-pin``.

    No model, oracle or engine is called.
    """

    primaries = {
        str(record["path"]): record for record in migration.receipt["primaries"]
    }

    def explanation(path: str, record: Mapping[str, str]) -> str | None:
        primary = primaries.get(path)
        if primary is None:
            return None
        message = record["message"]
        if record["check"] == "untyped" and message in RETIRED_LAYOUT_FINDINGS:
            return "retired-layout"
        if (
            primary.get("removed_corpus_citation_paths") is not None
            and record["check"].removeprefix("report:") == _NO_MODULE_UNIT_CHECK
            and any(label in message for label in _NO_MODULE_UNIT_LABELS)
        ):
            return "no-module-unit"
        if (
            primary.get("removed_values") is not None
            and record["check"] == "untyped"
            and message.startswith(_REMOVED_VALUES_FINDING)
        ):
            return "removed-values"
        listed = primary.get("removed_corpus_citation_paths")
        numeric = _NUMERIC_FINDING.match(message)
        if (
            listed is not None
            and source_text is not None
            and record["check"] == "untyped"
            and numeric is not None
        ):
            if path not in own_unit:
                own_unit[path] = own_unit_grounded_numbers(
                    after_bytes[path], listed_paths=listed, source_text=source_text
                )
            if numeric["display"] in own_unit[path]:
                return "own-unit-grounding"
        return None

    after_bytes = {item.path.as_posix(): item.after for item in migration.files}
    own_unit: dict[str, frozenset[str]] = {}
    report: list[dict[str, object]] = []
    for item in sorted(migration.files, key=lambda item: item.path.as_posix()):
        path = item.path.as_posix()
        unit = primaries.get(path, {}).get("corpus_citation_path")
        try:
            before = list(findings(path, "before"))
            after = list(findings(path, "after"))
            gained, removed = finding_changes(
                before, after, module_unit=unit if isinstance(unit, str) else None
            )
        except RetiredSourceMetadataError:
            raise
        except Exception as exc:
            raise RetiredSourceMetadataError(
                f"{path}: cannot compare validator findings before and after: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        explained = [(record, explanation(path, record)) for record in removed]
        unexplained = [record for record, reason in explained if reason is None]
        rekeyed = (
            cascade_rekeyed_findings(
                before, after, migration.receipt.get("cascade_rewrites") or ()
            )
            if (gained or unexplained) and path not in primaries
            else None
        )
        if rekeyed is not None:
            # A stale pin of an importer that the cascade does not rewrite:
            # the same findings, keyed by the target module's new hash.
            moved = {str(finding.get("message")) for finding in rekeyed}
            explained = [
                (
                    record,
                    CASCADE_REKEYED_REASON if record["message"] in moved else reason,
                )
                for record, reason in explained
            ]
            gained = []
            unexplained = [record for record, reason in explained if reason is None]
        if gained or unexplained:
            changed = gained or unexplained
            raise RetiredSourceMetadataError(
                f"{path}: the migration changes the module's validator findings: "
                f"{len(gained)} gained, {len(unexplained)} gone that the retired "
                "layout does not explain (checks: "
                f"{', '.join(sorted({record['check'] for record in changed}))}; "
                f"first: {changed[0]['message'][:300]}); the module needs a "
                "reviewed decision (a repair, or a waiver)"
            )
        report.append(
            {
                "path": path,
                "findings_before": len(before),
                "findings_after": len(after),
                "removed_findings": [
                    {**record, "message": record["message"][:300], "reason": reason}
                    for record, reason in explained
                ],
            }
        )
    return report


def require_corpus_binding(migration: "RetiredSourceMetadataMigration") -> None:
    """Refuse a receipt that a signed manifest binds with no corpus binding."""

    if (
        migration.plan.payload["schema_version"] in CORPUS_BOUND_PLAN_SCHEMAS
        and migration.receipt.get("corpus_binding") is None
    ):
        raise RetiredSourceMetadataError(
            "migration receipt has no corpus release binding"
        )


def _atomic_path(path: str) -> bool:
    try:
        _primary_path(path, field="base file")
        return True
    except RetiredSourceMetadataError:
        return False


def _cascade(base_files: Mapping[str, bytes], rewritten: Mapping[str, bytes]):
    """Reuse the existing bounded fixed-point resolver against virtual blobs."""

    module_bytes = {path: raw for path, raw in base_files.items() if _atomic_path(path)}
    module_bytes.update(rewritten)
    candidates: list[_ProofImportScan] = []
    ignored = []
    for path, raw in sorted(module_bytes.items()):
        # compose() can obtain a base-authorized sha256 scalar only from its
        # literal text or a quoted YAML escape. Keep every escaped document on
        # the full parser path, including escaped mapping keys and hashes.
        if _PIN_PREFIX.search(raw) is None and b"\\" not in raw:
            continue
        try:
            nodes = _proof_import_scalar_nodes(raw.decode("utf-8"))
        except (ValueError, UnicodeError, yaml.YAMLError, RecursionError) as exc:
            raise RetiredSourceMetadataError(
                f"cannot scan proof imports in {path}: {exc}"
            ) from exc
        for target_node, hash_node in nodes:
            target = target_node.value.strip()
            declared = hash_node.value.strip()
            reference = _parse_rulespec_target(target)
            if declared == "sha256:local" or reference is None:
                continue
            target_path = (Path(reference.prefix) / reference.relative_path).as_posix()
            base = base_files.get(target_path)
            if base is None:
                # Existing unresolved imports are outside the transaction.
                continue
            base_hash = "sha256:" + _sha256(base)
            current = module_bytes.get(target_path, base)
            scan = _ProofImportScan(
                importer_path=path,
                target=target,
                target_path=target_path,
                line=hash_node.start_mark.line + 1,
                declared_hash=declared,
                base_target_hash=base_hash,
                current_target_hash="sha256:" + _sha256(current),
                start_index=hash_node.start_mark.index,
                end_index=hash_node.end_mark.index,
                scalar_style=hash_node.style,
            )
            (candidates if declared == base_hash else ignored).append(scan)
    try:
        final = _resolve_base_bound_cascade(
            module_bytes=module_bytes,
            candidates=candidates,
            current_target_bytes=dict(base_files),
        )
    except ValueError as exc:
        raise RetiredSourceMetadataError(str(exc)) from exc
    # A pin that was already current despite differing from base cannot become
    # stale. Preexisting invalid pins are preserved as preexisting invalid pins.
    for scan in ignored:
        final_target = final.get(scan.target_path, base_files[scan.target_path])
        if (
            scan.declared_hash == scan.current_target_hash
            and scan.declared_hash != "sha256:" + _sha256(final_target)
        ):
            raise RetiredSourceMetadataError(
                "cascade would stale a non-base-authorized proof import: "
                + scan.importer_path
            )
    records = []
    for scan in candidates:
        replacement = "sha256:" + _sha256(
            final.get(scan.target_path, base_files[scan.target_path])
        )
        if replacement != scan.declared_hash:
            records.append(
                scan.occurrence(
                    status="eligible", replacement=replacement
                ).public_record()
            )
    # The existing resolver can only edit scalar hash spans. Independently
    # reconstruct each cascade postimage to pin this locality guarantee.
    for path in final:
        if final[path] == module_bytes[path]:
            continue
        text = module_bytes[path].decode("utf-8")
        for scan in sorted(
            (item for item in candidates if item.importer_path == path),
            key=lambda item: item.start_index,
            reverse=True,
        ):
            replacement = "sha256:" + _sha256(
                final.get(scan.target_path, base_files[scan.target_path])
            )
            if replacement == scan.declared_hash:
                continue
            text = (
                text[: scan.start_index]
                + _render_scalar(replacement, scan.scalar_style)
                + text[scan.end_index :]
            )
        if text.encode("utf-8") != final[path]:
            raise RetiredSourceMetadataError(
                f"cascade changed bytes outside proof hashes: {path}"
            )
    return final, tuple(records)


def receipt_identity_sha256(payload: Mapping[str, object]) -> str:
    """Hash the complete replay authority, excluding its self-referential ID."""

    return _sha256(
        canonical_json_bytes(
            {key: value for key, value in payload.items() if key != "identity_sha256"}
        )
    )


def _leaves_first(
    paths: set[str], rewrites: tuple[dict[str, object], ...]
) -> tuple[str, ...]:
    """Order changed targets before their pin importers, breaking ties by path."""

    dependencies: dict[str, set[str]] = {path: set() for path in paths}
    for item in rewrites:
        importer = item["importer_path"]
        target = item["target_path"]
        if importer in paths and target in paths:
            dependencies[importer].add(target)
    result = []
    pending = set(paths)
    while pending:
        ready = sorted(path for path in pending if not dependencies[path] & pending)
        if not ready:
            raise RetiredSourceMetadataError(
                "changed proof-pin dependency graph contains a cycle"
            )
        result.extend(ready)
        pending.difference_update(ready)
    return tuple(result)


def plan_waiver_transition(
    plan: RetiredSourceMetadataPlan,
) -> WaiverTransition | None:
    """Return the plan's parsed waiver ledger transition, if it carries one."""

    raw = plan.payload.get(WAIVER_TRANSITION_KEY)
    if raw is None:
        return None
    try:
        return load_waiver_transition(raw)
    except ValidationWaiverError as exc:
        raise RetiredSourceMetadataError(
            f"migration plan waiver_transition is invalid: {exc}"
        ) from exc


def build_migration(
    plan: RetiredSourceMetadataPlan,
    *,
    base_tree: str,
    base_files: Mapping[str, bytes],
    prior_manifests: Mapping[str, Mapping[str, str]] | None = None,
    corpus_binding: Mapping[str, object] | None = None,
) -> RetiredSourceMetadataMigration:
    """Plan primaries, leaves-first fixed-point pins, and their durable receipt.

    ``corpus_binding`` is recorded authority, not a recomputed fact: a replay
    has no corpus. Its shape and its coverage of the promoted primaries are
    checked here; the signed manifest and the receipt identity bind its bytes.
    """

    if not isinstance(base_tree, str) or _GIT_OBJECT.fullmatch(base_tree) is None:
        raise RetiredSourceMetadataError("base_tree must be a full Git tree object ID")
    # Re-parse frozen authority so a caller cannot hand-build an overbroad plan.
    parsed = load_plan_bytes(plan.canonical_bytes)
    if (
        parsed.payload != plan.payload
        or parsed.modules != plan.modules
        or parsed.sha256 != plan.sha256
        or parsed.base_commit != plan.base_commit
    ):
        raise RetiredSourceMetadataError(
            "migration plan object differs from its canonical authority"
        )
    rewritten = {}
    primary_records = []
    for path in sorted(plan.modules):
        relative = path.as_posix()
        if relative not in base_files:
            raise RetiredSourceMetadataError(
                f"primary is absent from authenticated base: {relative}"
            )
        if plan.payload["schema_version"] == PLAN_SCHEMA_END_DATE:
            from .rule_end_date import build_end_dates

            try:
                rewritten[relative], record = build_end_dates(
                    plan.payload, path, base_files
                )
            except RetiredSourceMetadataError as exc:
                raise RetiredSourceMetadataError(f"{relative}: {exc}") from exc
            primary_records.append(record)
            continue
        try:
            rewrite = rewrite_source_metadata(
                base_files[relative], plan_schema=plan.payload["schema_version"]
            )
        except RetiredSourceMetadataError as exc:
            raise RetiredSourceMetadataError(f"{relative}: {exc}") from exc
        rewritten[relative] = rewrite.after
        primary_records.append(
            {
                "path": relative,
                "removed_values": _history(rewrite.removed_values),
                "removed_values_yaml": rewrite.removed_values_yaml,
                "removed_corpus_citation_paths": list(
                    rewrite.removed_corpus_citation_paths
                )
                if rewrite.removed_corpus_citation_paths is not None
                else None,
                "corpus_citation_path": rewrite.corpus_citation_path,
            }
        )
        if plan.payload["schema_version"] == PLAN_SCHEMA_V3:
            primary_records[-1].update(
                added_checked_paths=list(rewrite.added_checked_paths)
                if rewrite.added_checked_paths is not None
                else None,
                created_upstream_source_check=rewrite.created_upstream_source_check,
                removed_values_versions=dict(rewrite.removed_values_versions)
                if rewrite.removed_values_versions is not None
                else None,
                rule_cited_paths=list(rewrite.rule_cited_paths)
                if rewrite.rule_cited_paths is not None
                else None,
            )
        if plan.payload["schema_version"] in _URL_PLAN_SCHEMAS:
            primary_records[-1].update(
                removed_source_urls=list(rewrite.removed_source_urls)
                if rewrite.removed_source_urls is not None
                else None,
                removed_source_urls_yaml=rewrite.removed_source_urls_yaml,
            )
    final, cascade = _cascade(base_files, rewritten)
    ordered_paths = _leaves_first(
        {path for path, after in final.items() if after != base_files[path]},
        cascade,
    )
    order = {path: index for index, path in enumerate(ordered_paths)}
    cascade = tuple(
        sorted(
            cascade,
            key=lambda item: (
                order[item["importer_path"]],
                item["line"],
                item["target"],
            ),
        )
    )
    files = tuple(
        MigrationFile(Path(path), base_files[path], final[path], path in rewritten)
        for path in ordered_paths
    )
    transition = plan_waiver_transition(plan)
    if transition is not None and not transition.changed_paths <= set(ordered_paths):
        raise RetiredSourceMetadataError(
            "waiver_transition names a path that the migration does not change: "
            + ", ".join(sorted(transition.changed_paths - set(ordered_paths)))
        )
    if transition is not None and transition.importers:
        # An importer keeps its bytes. The plan only names it: its import
        # closure is read from the base tree, here and in every replay.
        try:
            require_importers_reach_changed_files(
                transition, base_files=base_files, changed_paths=ordered_paths
            )
        except ValidationWaiverError as exc:
            raise RetiredSourceMetadataError(
                f"migration plan waiver_transition is invalid: {exc}"
            ) from exc
    if prior_manifests is not None and set(prior_manifests) != set(ordered_paths):
        raise RetiredSourceMetadataError(
            "prior owners must cover every migrated file exactly"
        )
    receipt = {
        "schema_version": RECEIPT_SCHEMA_BY_PLAN[plan.payload["schema_version"]],
        "base_commit": plan.base_commit,
        "base_tree": base_tree,
        "plan": dict(plan.payload),
        "plan_sha256": plan.sha256,
        "primaries": primary_records,
        "files": [
            {
                "path": item.path.as_posix(),
                "before_sha256": _sha256(item.before),
                "after_sha256": _sha256(item.after),
                "primary": item.primary,
                **(
                    {"prior_manifest": dict(prior_manifests[item.path.as_posix()])}
                    if prior_manifests is not None
                    else {}
                ),
            }
            for item in files
        ],
        "cascade_rewrites": list(cascade),
    }
    if plan.payload["schema_version"] in CORPUS_BOUND_PLAN_SCHEMAS:
        receipt["corpus_binding"] = (
            _validated_corpus_binding(corpus_binding, primary_records)
            if corpus_binding is not None
            else None
        )
    elif corpus_binding is not None:
        raise RetiredSourceMetadataError(
            "a corpus binding needs migration plan schema v3"
        )
    identity = receipt_identity_sha256(receipt)
    receipt["identity_sha256"] = identity
    raw = canonical_json_bytes(receipt) + b"\n"
    if len(raw) > _MAX_RECEIPT_BYTES:
        raise RetiredSourceMetadataError("migration receipt exceeds its byte bound")
    return RetiredSourceMetadataMigration(
        plan,
        base_tree,
        files,
        cascade,
        receipt,
        raw,
        _sha256(raw),
        RECEIPT_DIR / f"{identity}.json",
    )


def verify_migration_replay(
    receipt_raw: bytes,
    *,
    base_files: Mapping[str, bytes],
    prior_manifests: Mapping[str, Mapping[str, str]] | None = None,
) -> RetiredSourceMetadataMigration:
    """Require exact receipt schema and byte-identical deterministic replay."""

    receipt = _load_json(
        receipt_raw, label="migration receipt", limit=_MAX_RECEIPT_BYTES
    )
    keys = {
        "schema_version",
        "identity_sha256",
        "base_commit",
        "base_tree",
        "plan",
        "plan_sha256",
        "primaries",
        "files",
        "cascade_rewrites",
    }
    if isinstance(receipt, dict) and receipt.get("schema_version") in (
        RECEIPT_SCHEMA_V3,
        RECEIPT_SCHEMA_END_DATE,
    ):
        keys.add("corpus_binding")
    if (
        not isinstance(receipt, dict)
        or set(receipt) != keys
        or receipt.get("schema_version") not in RECEIPT_SCHEMA_BY_PLAN.values()
    ):
        raise RetiredSourceMetadataError(
            "migration receipt has an unsupported exact schema"
        )
    if not isinstance(receipt["plan"], dict):
        raise RetiredSourceMetadataError("migration receipt plan is not an object")
    plan = load_plan_bytes(canonical_json_bytes(receipt["plan"]))
    if (
        RECEIPT_SCHEMA_BY_PLAN[plan.payload["schema_version"]]
        != receipt["schema_version"]
    ):
        raise RetiredSourceMetadataError(
            "migration receipt schema does not match its plan schema"
        )
    migration = build_migration(
        plan,
        base_tree=receipt["base_tree"],
        base_files=base_files,
        prior_manifests=prior_manifests,
        corpus_binding=receipt.get("corpus_binding"),
    )
    if migration.receipt_bytes != receipt_raw:
        raise RetiredSourceMetadataError(
            "migration receipt does not equal deterministic replay"
        )
    return migration
