"""Oracle class of each output of a RuleSpec module, kept in a sidecar file.

INACTIVE until the encode pipeline calls :func:`write_sidecar` (see "Hook").

Owner decision, 2026-12-02: the oracle class of an output is a fact about the
comparison, not law, and it changes when a mapping or the PolicyEngine version
changes. The rule bytes are signed and must not change for that reason. So the
class lives beside the module in a separate file, never in the RuleSpec YAML.

Location
--------

``.axiom/oracle-class/<jurisdiction>/<root>/<path>.json`` at the top of the
rules repository, mirroring the canonical owner-manifest layout
(``.axiom/encoding-manifests/<jurisdiction>/<root>/<path>.json``). For
``us-dc/statutes/4/4-261/04.yaml`` it is
``.axiom/oracle-class/us-dc/statutes/4/4-261/04.json``. Why there:

* a ``.yaml`` file beside the module is read as a rule module by every module
  enumerator (``*.yaml`` minus ``*.test.yaml``) and refused by the
  guard-generated check, which wants a signed manifest for every changed
  ``.yaml`` under a module root;
* a ``.json`` file inside ``<jurisdiction>/`` is hashed into the apply
  transaction's jurisdiction content identity, so a sidecar refresh there
  would collide with an apply;
* ``.axiom/**`` accepts ``.json`` in the layout gate, and no encoder
  provenance check claims ``.axiom/oracle-class`` (they claim
  ``encoding-manifests``, ``path-migrations``, ``legacy-replacements`` and
  ``retired-source-metadata-migrations``); the name never case-folds to them.

Schema ``axiom-encode/oracle-class-sidecar/v1`` (keys sorted, two-space
indent, UTF-8, one trailing newline; :func:`read_sidecar` refuses any other
serialization of the same content)::

    {
      "schema": "axiom-encode/oracle-class-sidecar/v1",
      "module": "us-dc/statutes/4/4-261/04.yaml",
      "rule_sha256": "<sha256 of the module bytes>",
      "classifier_schema": "axiom-encode/oracle-classification/v1",
      "mapping_source": {
        "repository": "TheAxiomFoundation/axiom-oracles",
        "revision": "<40-hex commit or null>",
        "content_sha256": "<sha256 over the registry mapping files and adapters>"
      },
      "policyengine": null | {
        "package": "policyengine-us",
        "version": "2.157.1",
        "parameters_sha256": "<content sha256 of the parameters tree>"
      },
      "outputs": [
        {"legal_id": "...", "rule_name": "...", "class": "...",
         "mapping_id": "<registry legal id or prefix, or null>",
         "target": "<PolicyEngine variable/parameter/expression, or null>"}
      ]
    }

``outputs`` is sorted by ``legal_id``. ``policyengine`` is ``null`` when the
classes were judged without a PolicyEngine parameter tree (registry and
adapter catalog only).

Staleness
---------

:func:`sidecar_status` never answers "pass". It answers ``current`` only when
the sidecar is valid, its ``rule_sha256`` equals the module bytes' digest, and
its ``mapping_source``, ``classifier_schema`` and ``policyengine`` bindings
equal what the caller states now; otherwise ``stale`` (with the reasons),
``invalid``, ``missing`` or, with ``recompute``, ``mismatch`` (same inputs,
different classes).

Hook (not wired here)
---------------------

At encode time, after the module bytes are final and before the apply
transaction is planned, call :func:`write_sidecar` with the checkout root, the
module path, its bytes and the bindings. Two encoder changes come with that
hook: ``_is_canonical_apply_transaction_target`` in ``cli.py`` must admit
``.axiom/oracle-class/**.json`` as a planned write, and the rules repository's
shared validate workflow treats any changed root path except ``.axiom/index/``
as cross-cutting (full matrix); ``.axiom/oracle-class/`` needs the same
exemption there (TheAxiomFoundation/.github). No layout-config change is needed
in rulespec-us.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final

import yaml

from axiom_encode import oracle_classification as oc
from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS

SCHEMA: Final = "axiom-encode/oracle-class-sidecar/v1"
SIDECAR_ROOT: Final = ".axiom/oracle-class"
SIDECAR_SUFFIX: Final = ".json"
MAPPING_REPOSITORY: Final = "TheAxiomFoundation/axiom-oracles"
POLICYENGINE_PACKAGE: Final = "policyengine-us"

STATE_CURRENT: Final = "current"
STATE_STALE: Final = "stale"
STATE_INVALID: Final = "invalid"
STATE_MISSING: Final = "missing"
STATE_MISMATCH: Final = "mismatch"
STATES: Final = (
    STATE_CURRENT,
    STATE_STALE,
    STATE_INVALID,
    STATE_MISSING,
    STATE_MISMATCH,
)

_TOP_KEYS: Final = frozenset(
    {
        "schema",
        "module",
        "rule_sha256",
        "classifier_schema",
        "mapping_source",
        "policyengine",
        "outputs",
    }
)
_MAPPING_KEYS: Final = frozenset({"repository", "revision", "content_sha256"})
_PE_KEYS: Final = frozenset({"package", "version", "parameters_sha256"})
_OUTPUT_KEYS: Final = frozenset(
    {"legal_id", "rule_name", "class", "mapping_id", "target"}
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*(?:[a-z0-9.+-]*)")


class OracleSidecarError(ValueError):
    """The sidecar cannot be built, written or read."""


# --------------------------------------------------------------------------
# Bindings
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MappingSource:
    """The axiom-oracles registry the classes were judged against."""

    revision: str | None
    content_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "repository": MAPPING_REPOSITORY,
            "revision": self.revision,
            "content_sha256": self.content_sha256,
        }


@dataclass(frozen=True)
class PolicyEngineBinding:
    """The PolicyEngine-US release whose parameters tree was read."""

    version: str
    parameters_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "package": POLICYENGINE_PACKAGE,
            "version": self.version,
            "parameters_sha256": self.parameters_sha256,
        }


def mapping_content_sha256(
    registry_files: Mapping[str, bytes], adapter_files: Mapping[str, bytes]
) -> str:
    """SHA-256 over the classifier schema and the registry and adapter files."""

    if not registry_files:
        raise OracleSidecarError("axiom-oracles registry has no mapping files")
    payload = {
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
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def installed_mapping_source() -> MappingSource:
    """The binding of the installed axiom-oracles package (files only)."""

    import importlib.metadata

    import axiom_oracles.bridges.adapters as adapters_module
    import axiom_oracles.bridges.coverage as coverage_module
    import axiom_oracles.bridges.registry as registry_module

    mapping_dir = Path(registry_module.__file__).with_name("mappings")
    registry_files = {
        path.name: path.read_bytes() for path in sorted(mapping_dir.glob("*.yaml"))
    }
    adapter_files = {
        "adapters.py": Path(adapters_module.__file__).read_bytes(),
        "coverage.py": Path(coverage_module.__file__).read_bytes(),
    }
    revision = None
    try:
        direct = importlib.metadata.distribution("axiom-oracles").read_text(
            "direct_url.json"
        )
        commit = (json.loads(direct or "{}").get("vcs_info") or {}).get("commit_id")
        if isinstance(commit, str) and _COMMIT.fullmatch(commit):
            revision = commit
    except (importlib.metadata.PackageNotFoundError, json.JSONDecodeError):
        revision = None
    return MappingSource(
        revision, mapping_content_sha256(registry_files, adapter_files)
    )


# --------------------------------------------------------------------------
# Path
# --------------------------------------------------------------------------


def sidecar_path(module: str) -> str:
    """The checkout-relative sidecar path of a checkout-relative module path."""

    if not module.endswith(".yaml"):
        raise OracleSidecarError(f"Module path must end in .yaml: {module}")
    try:
        jurisdiction, path = oc.legal_id_prefix_for_module(module)
    except oc.OracleClassificationError as exc:
        raise OracleSidecarError(str(exc)) from exc
    root = PurePosixPath(path).parts[0]
    if root not in RULESPEC_ATOMIC_MODULE_ROOTS or len(PurePosixPath(path).parts) < 2:
        raise OracleSidecarError(
            f"Not a module under an atomic root {sorted(RULESPEC_ATOMIC_MODULE_ROOTS)}: "
            f"{module}"
        )
    return f"{SIDECAR_ROOT}/{jurisdiction}/{path}{SIDECAR_SUFFIX}"


def module_for_sidecar(sidecar: str) -> str:
    """The module path a sidecar path belongs to (inverse of ``sidecar_path``)."""

    prefix = f"{SIDECAR_ROOT}/"
    if not sidecar.startswith(prefix) or not sidecar.endswith(SIDECAR_SUFFIX):
        raise OracleSidecarError(f"Not an oracle-class sidecar path: {sidecar}")
    module = sidecar[len(prefix) : -len(SIDECAR_SUFFIX)] + ".yaml"
    if sidecar_path(module) != sidecar:
        raise OracleSidecarError(f"Not an oracle-class sidecar path: {sidecar}")
    return module


# --------------------------------------------------------------------------
# Build and serialize
# --------------------------------------------------------------------------


def _mapping_id(row: oc.OutputClass) -> str | None:
    prefix = row.detail.get("prefix") if isinstance(row.detail, Mapping) else None
    if isinstance(prefix, str) and (
        row.oracle_class.startswith("comparable:")
        or row.oracle_class
        in (
            "not_comparable:no_counterpart_model",
            "not_comparable:jurisdiction_blanket_prefix",
        )
    ):
        return prefix
    if row.oracle_class == "not_comparable:registry_declared" or (
        row.oracle_class.startswith("comparable:")
        and row.detail.get("match") == "exact"
    ):
        return row.legal_id
    return None


def classify_outputs(
    module: str,
    module_bytes: bytes,
    *,
    registry: Any = None,
    rule_index: Mapping[str, Any] | None = None,
    parameter_index: oc.ParameterIndex | None = None,
) -> list[dict[str, Any]]:
    """The ``outputs`` list of a sidecar for ``module`` (sorted by legal id)."""

    try:
        payload = yaml.load(module_bytes, Loader=oc._TextDateLoader)
    except yaml.YAMLError as exc:
        raise OracleSidecarError(f"Unreadable RuleSpec YAML: {module}") from exc
    registry = registry if registry is not None else oc._default_registry()
    rule_index = rule_index if rule_index is not None else oc._default_rule_index()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for output in oc.module_outputs(module, payload):
        if output.legal_id in seen:
            raise OracleSidecarError(f"Duplicate output {output.legal_id}")
        seen.add(output.legal_id)
        row = oc.classify_output(
            output,
            registry=registry,
            rule_index=rule_index,
            parameter_index=parameter_index,
        )
        rows.append(
            {
                "legal_id": row.legal_id,
                "rule_name": row.rule_name,
                "class": row.oracle_class,
                "mapping_id": _mapping_id(row),
                "target": str(row.target) if row.target else None,
            }
        )
    return sorted(rows, key=lambda item: item["legal_id"])


def build_sidecar(
    module: str,
    module_bytes: bytes,
    *,
    mapping_source: MappingSource,
    policyengine: PolicyEngineBinding | None = None,
    registry: Any = None,
    rule_index: Mapping[str, Any] | None = None,
    parameter_index: oc.ParameterIndex | None = None,
) -> dict[str, Any]:
    """The sidecar document for one module. Pure over its inputs.

    A parameter tree and a PolicyEngine binding go together: a class judged
    against a tree must name the release, and a release names a tree.
    """

    if (parameter_index is None) != (policyengine is None):
        raise OracleSidecarError(
            "Give the PolicyEngine binding exactly when a parameter tree is used"
        )
    if (
        parameter_index is not None
        and policyengine is not None
        and parameter_index.content_sha256 != policyengine.parameters_sha256
    ):
        raise OracleSidecarError(
            "The PolicyEngine binding names another parameters tree"
        )
    sidecar_path(module)
    document = {
        "schema": SCHEMA,
        "module": module,
        "rule_sha256": hashlib.sha256(module_bytes).hexdigest(),
        "classifier_schema": oc.SCHEMA,
        "mapping_source": mapping_source.as_dict(),
        "policyengine": policyengine.as_dict() if policyengine is not None else None,
        "outputs": classify_outputs(
            module,
            module_bytes,
            registry=registry,
            rule_index=rule_index,
            parameter_index=parameter_index,
        ),
    }
    problems = validate_sidecar(document)
    if problems:
        raise OracleSidecarError("; ".join(problems))
    return document


def serialize_sidecar(document: Mapping[str, Any]) -> bytes:
    """The one byte form of a sidecar document."""

    return (
        json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    ).encode("utf-8")


def write_sidecar(
    checkout: Path,
    module: str,
    module_bytes: bytes,
    *,
    mapping_source: MappingSource,
    policyengine: PolicyEngineBinding | None = None,
    registry: Any = None,
    rule_index: Mapping[str, Any] | None = None,
    parameter_index: oc.ParameterIndex | None = None,
) -> Path:
    """Build the sidecar for ``module`` and write it atomically under
    ``checkout``. Returns the written path. Writes nothing else; the module
    file is not read or touched (its bytes come from the caller)."""

    document = build_sidecar(
        module,
        module_bytes,
        mapping_source=mapping_source,
        policyengine=policyengine,
        registry=registry,
        rule_index=rule_index,
        parameter_index=parameter_index,
    )
    root = Path(checkout).resolve()
    target = root / sidecar_path(module)
    if root not in target.resolve().parents:
        raise OracleSidecarError(f"Sidecar path leaves the checkout: {target}")
    for parent in (target, *target.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise OracleSidecarError(f"Sidecar path has a symlink: {parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        dir=target.parent, prefix=".oracle-class-", suffix=".tmp"
    )
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(serialize_sidecar(document))
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return target


# --------------------------------------------------------------------------
# Read and validate
# --------------------------------------------------------------------------


def _optional_str(value: Any) -> bool:
    return value is None or (isinstance(value, str) and bool(value))


def validate_sidecar(document: Any) -> list[str]:
    """Schema problems of a parsed sidecar (empty when it is valid)."""

    if not isinstance(document, dict):
        return ["sidecar must be a JSON object"]
    problems: list[str] = []
    if document.get("schema") != SCHEMA:
        return [f"unknown sidecar schema {document.get('schema')!r}"]
    if set(document) != _TOP_KEYS:
        problems.append(f"sidecar keys must be {sorted(_TOP_KEYS)}")
        return problems
    module = document["module"]
    try:
        sidecar_path(str(module))
    except OracleSidecarError as exc:
        problems.append(f"module: {exc}")
    if not isinstance(document["rule_sha256"], str) or not _SHA256.fullmatch(
        document["rule_sha256"]
    ):
        problems.append("rule_sha256 must be 64 lower-case hex digits")
    if not isinstance(document["classifier_schema"], str):
        problems.append("classifier_schema must be a string")
    source = document["mapping_source"]
    if not isinstance(source, dict) or set(source) != _MAPPING_KEYS:
        problems.append(f"mapping_source keys must be {sorted(_MAPPING_KEYS)}")
    else:
        if source["repository"] != MAPPING_REPOSITORY:
            problems.append(f"mapping_source.repository must be {MAPPING_REPOSITORY}")
        if source["revision"] is not None and not (
            isinstance(source["revision"], str)
            and _COMMIT.fullmatch(source["revision"])
        ):
            problems.append("mapping_source.revision must be a 40-hex commit or null")
        if not isinstance(source["content_sha256"], str) or not _SHA256.fullmatch(
            source["content_sha256"]
        ):
            problems.append("mapping_source.content_sha256 must be 64 hex digits")
    engine = document["policyengine"]
    if engine is not None:
        if not isinstance(engine, dict) or set(engine) != _PE_KEYS:
            problems.append(f"policyengine keys must be {sorted(_PE_KEYS)} or null")
        else:
            if engine["package"] != POLICYENGINE_PACKAGE:
                problems.append(f"policyengine.package must be {POLICYENGINE_PACKAGE}")
            if not isinstance(engine["version"], str) or not _VERSION.fullmatch(
                engine["version"]
            ):
                problems.append("policyengine.version must be a release version")
            if not isinstance(engine["parameters_sha256"], str) or not (
                _SHA256.fullmatch(engine["parameters_sha256"])
            ):
                problems.append("policyengine.parameters_sha256 must be 64 hex digits")
    outputs = document["outputs"]
    if not isinstance(outputs, list):
        return [*problems, "outputs must be a list"]
    legal_ids: list[str] = []
    for index, item in enumerate(outputs):
        where = f"outputs[{index}]"
        if not isinstance(item, dict) or set(item) != _OUTPUT_KEYS:
            problems.append(f"{where} keys must be {sorted(_OUTPUT_KEYS)}")
            continue
        if not all(
            isinstance(item[key], str) and item[key]
            for key in ("legal_id", "rule_name", "class")
        ):
            problems.append(f"{where}: legal_id, rule_name and class must be strings")
            continue
        if not (_optional_str(item["mapping_id"]) and _optional_str(item["target"])):
            problems.append(f"{where}: mapping_id and target must be strings or null")
        oracle_class = item["class"]
        if oracle_class.startswith("comparable:"):
            known = bool(oracle_class.partition(":")[2])
        else:
            known = oracle_class in oc.CLASS_ORDER and oracle_class != "comparable"
        if not known:
            problems.append(f"{where}: unknown class {oracle_class!r}")
        if not item["legal_id"].endswith(f"#{item['rule_name']}"):
            problems.append(f"{where}: legal_id does not name rule_name")
        legal_ids.append(item["legal_id"])
    if legal_ids != sorted(legal_ids) or len(set(legal_ids)) != len(legal_ids):
        problems.append("outputs must be sorted by legal_id without duplicates")
    return problems


def read_sidecar(raw: bytes) -> dict[str, Any]:
    """Parse and validate sidecar bytes; refuse a non-canonical byte form."""

    try:
        document = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OracleSidecarError("sidecar is not UTF-8 JSON") from exc
    problems = validate_sidecar(document)
    if problems:
        raise OracleSidecarError("; ".join(problems))
    if serialize_sidecar(document) != raw:
        raise OracleSidecarError("sidecar is not in its canonical serialization")
    return document


# --------------------------------------------------------------------------
# Staleness
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SidecarStatus:
    """``state`` is one of ``STATES``; only ``current`` means the sidecar
    still describes these rule bytes under these bindings. Nothing here
    means "pass"."""

    state: str
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"unknown sidecar state {self.state!r}")


def sidecar_status(
    raw: bytes | None,
    module: str,
    module_bytes: bytes,
    *,
    mapping_source: MappingSource,
    policyengine: PolicyEngineBinding | None = None,
    recompute: Iterable[dict[str, Any]] | None = None,
) -> SidecarStatus:
    """Compare a sidecar with the module bytes and the bindings of now.

    ``recompute``, when given, is ``classify_outputs`` for the same inputs;
    a current sidecar whose outputs differ from it is ``mismatch``.
    """

    if raw is None:
        return SidecarStatus(STATE_MISSING, (f"no {sidecar_path(module)}",))
    try:
        document = read_sidecar(raw)
    except OracleSidecarError as exc:
        return SidecarStatus(STATE_INVALID, (str(exc),))
    if document["module"] != module:
        return SidecarStatus(
            STATE_INVALID, (f"sidecar is for {document['module']}, not {module}",)
        )
    reasons: list[str] = []
    if document["rule_sha256"] != hashlib.sha256(module_bytes).hexdigest():
        reasons.append("rule bytes changed since the sidecar was written")
    if document["classifier_schema"] != oc.SCHEMA:
        reasons.append(
            f"classifier schema {document['classifier_schema']} is not {oc.SCHEMA}"
        )
    if document["mapping_source"] != mapping_source.as_dict():
        reasons.append("mapping source revision or content changed")
    expected_engine = policyengine.as_dict() if policyengine is not None else None
    if document["policyengine"] != expected_engine:
        reasons.append("PolicyEngine binding changed")
    if reasons:
        return SidecarStatus(STATE_STALE, tuple(reasons))
    if recompute is not None and list(recompute) != document["outputs"]:
        return SidecarStatus(
            STATE_MISMATCH, ("same inputs, different classes than the tool computes",)
        )
    return SidecarStatus(STATE_CURRENT)
