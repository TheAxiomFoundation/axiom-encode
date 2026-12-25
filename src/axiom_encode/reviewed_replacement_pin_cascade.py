"""The proof-pin cascade of a reviewed same-path replacement.

``PIN_CASCADE_ENABLED`` is ``True``: the readers accept a signed pin refresh. No
writer makes one while the replacement lane is off. While it is not exactly
``True`` every public entry point below refuses, and the lane keeps its
blanket refusal of a primary that another module pins
(``reviewed_replacement_universe.proof_import_pins``). The readers of an
installed pin refresh also need ``REVIEWED_REPLACEMENT_RECEIPT_ENABLED``
(``readers_enabled``); the derivation, admission and whole-tree entry points
need all three switches of the replacement lane as well (``enabled``).

The problem. A proof atom ``import: {target: <module>#<name>, hash: sha256:<h>}``
pins the exact bytes of the module that the pinner imports a value or a name
from. Replacing that module makes the pin stale: the engines ignore proof
metadata, but the CI ``validate`` stage reports ``Proof import hash mismatch``
for the pinner forever. A replacement that changes no value the pinner
imports can refresh the pin in the same signed transaction.

This module is pure. It derives the cascade from the base bytes and the new
primary bytes only; no caller supplies it. It holds:

- ``derive_cascade``: every module of the base tree that pins a changed file
  (the primary, then transitively every pinner whose own bytes change), and
  for each the exact new bytes, where only the ``hash:`` value of the proof
  import atoms that target a changed file differs (proved by re-derivation
  and a whole-file comparison). A pin whose declared hash is not the base
  hash of its target is pre-existing stale: it is never touched, and it is
  recorded.
- ``semantic_issues``: the reason the pin exists. A pin is refreshed only
  when every name the pinner imports from the changed file keeps its
  meaning: the same kind, type, unit, indexing, interface and the same
  definitions and dates for every effective period. Compared on the parsed
  YAML, not on compiled artifacts (the old roots do not compile under the
  validation engine).
- ``candidate_issues`` and ``closure_issues``: a candidate tree carries
  exactly the derived cascade, byte for byte, and no module of the
  candidate tree holds a pin of a changed file that is neither fresh nor a
  recorded pre-existing stale pin.
- the shape and replay of the per-pinner pin-refresh binding that the signed
  pin-refresh manifest carries, for the guard.

See ``docs/reviewed-replacement-cross-jurisdiction.md``, section 10.1.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Callable, Final, Iterable, Mapping, Sequence

from .checks import ValidationIssue, declare_check

# --- The switch. ON. ----------------------------------------------------------
#
# A constant on encoder main, read at call time: no environment variable, CLI
# flag, dispatch input or repository setting turns it. Turning it on is a
# reviewed change of this line. The readers of a signed pin refresh run with
# this switch and the receipt switch (``readers_enabled``); everything that
# makes one needs all three switches of the replacement lane too (``enabled``).
PIN_CASCADE_ENABLED: Final[bool] = True
SWITCHED_OFF: Final = "reviewed replacement pin cascade is switched off"

# --- The owner decision. ON. --------------------------------------------------
#
# Whether a pin refresh may supersede a pinner owner that does not count as
# generated (a v1 manual or deterministic-repair manifest, or no owner).
# Off: a cascade is admitted only when every pinner has at least one owner
# and each owner it supersedes counts as generated; otherwise it refuses
# (``CHECK_PIN_OWNER``). Turning it on is the owner's decision, in a reviewed
# change of this line. Either way, a pin-refresh manifest is its own owner
# kind (``OWNER_PIN_REFRESH``), never a generator owner.
PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER: Final[bool] = True

OWNER_GENERATED: Final = "generated"
OWNER_NOT_GENERATED: Final = "not-generated"
OWNER_PIN_REFRESH: Final = "pin-refresh"
OWNER_NONE: Final = "none"
# A pin refresh that superseded only generator owners: it may itself be
# superseded by a later pin refresh with the owner decision off.
OWNER_PIN_REFRESH_OF_GENERATED: Final = "pin-refresh-of-generated"
OWNER_CLASSES: Final = frozenset(
    {
        OWNER_GENERATED,
        OWNER_NOT_GENERATED,
        OWNER_PIN_REFRESH,
        OWNER_PIN_REFRESH_OF_GENERATED,
    }
)
_ACCEPTED_PRIOR: Final = frozenset({OWNER_GENERATED, OWNER_PIN_REFRESH_OF_GENERATED})
# ``cli.APPLIED_ENCODING_GENERATED_BACKENDS`` and the tools
# ``cli._applied_manifest_counts_as_generated`` counts (a test keeps them
# equal), read here without importing the CLI.
GENERATED_BACKENDS: Final = frozenset({"codex", "openai", "claude"})
GENERATED_TOOLS: Final = frozenset(
    {
        "axiom-encode encode --apply --legacy-exact-dependent-rulespec-path",
        "axiom-encode encode --apply --legacy-retained-successor-rulespec-path",
        "axiom-encode promote-reviewed-candidate",
        "axiom-encode apply-reviewed-repair",
    }
)
NESTED_OWNER_FIELDS: Final = {
    "axiom-encode migrate-rulespec-paths": "migrated_manifest",
    "axiom-encode encode --apply --replace-legacy-rulespec-path": (
        "replacement_manifest"
    ),
    "axiom-encode migrate-retired-source-metadata": "prior_manifest",
}

CASCADE_SCHEMA: Final = "axiom-encode/reviewed-replacement-pin-cascade/v1"
PIN_REFRESH_FIELD: Final = "reviewed_replacement_pin_refresh"
PIN_REFRESH_SCHEMA: Final = "axiom-encode/reviewed-replacement-pin-refresh/v1"
# The tool of the signed manifest that owns one refreshed pinner. Equal to
# ``cli.APPLIED_ENCODING_PIN_REFRESH_TOOL`` (a test pins it).
PIN_REFRESH_TOOL: Final = "axiom-encode promote-reviewed-candidate pin-refresh"
LOCAL_HASH: Final = "sha256:local"

# Positive allow-lists: the only fields that may differ between the old and
# the new bytes of a changed file without changing what a pinner imports
# from it. They agree with ``replacement_check``: rule ``source`` and
# ``summary`` (``NON_INTERFACE_KEYS``), rule ``metadata.proof`` only
# (``_RULE_METADATA_PROVENANCE_KEYS``; ``metadata.private`` and every other
# metadata key are interface), and module ``summary``,
# ``source_verification`` and ``proof_validation``
# (``_MODULE_METADATA_KEYS``). Every other field is compared.
DESCRIPTIVE_RULE_FIELDS: Final = frozenset({"source", "summary"})
DESCRIPTIVE_RULE_METADATA_FIELDS: Final = frozenset({"proof"})
DESCRIPTIVE_MODULE_FIELDS: Final = frozenset(
    {"summary", "source_verification", "proof_validation"}
)
# Rule fields that make up a name's interface (what an importer binds to).
INTERFACE_RULE_FIELDS: Final = (
    "kind",
    "dtype",
    "unit",
    "indexed_by",
    "entity",
    "period",
)
# Version fields that date a definition.
VERSION_DATE_FIELDS: Final = ("effective_from", "effective_to", "from", "to")

FINDING_REMOVED: Final = "removed"
FINDING_UNKNOWN: Final = "not-in-base"
FINDING_INTERFACE: Final = "interface"
FINDING_REDATED: Final = "re-dated"
FINDING_VALUE: Final = "value"
FINDING_DEFINITION: Final = "definition"
FINDING_MODULE: Final = "module"
FINDING_UNREADABLE: Final = "unreadable"
FINDING_NONCANONICAL: Final = "non-canonical-scalar"
FINDING_CAPTURE: Final = "captured-name"
FINDING_DECLARED: Final = "declared-change"
FINDINGS: Final = frozenset(
    {
        FINDING_NONCANONICAL,
        FINDING_CAPTURE,
        FINDING_DECLARED,
        FINDING_REMOVED,
        FINDING_UNKNOWN,
        FINDING_INTERFACE,
        FINDING_REDATED,
        FINDING_VALUE,
        FINDING_DEFINITION,
        FINDING_MODULE,
        FINDING_UNREADABLE,
    }
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PIN_HASH = re.compile(r"sha256:[0-9a-f]{64}")
_SHA1 = re.compile(r"[0-9a-f]{40}")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_REPOSITORY = re.compile(r"TheAxiomFoundation/rulespec-[a-z]{2}")
_EVIDENCE = re.compile(r"[A-Za-z0-9._:/@+=; -]{1,1000}")

_CHECK_WHY: Final = (
    "A proof-import pin certifies that the pinner's proof was checked against "
    "exact bytes of the module it imports from. A pin refreshed without that "
    "module keeping the meaning of every imported name would make the pinner's "
    "proof claim false while CI reports it as current."
)
_CHECK_FIX: Final = (
    "Do not edit pins by hand. Put exactly the derived pin rewrites in the "
    "candidate, keep every imported name's meaning, or give the pinner its own "
    "reviewed unit; then admit and sign the replacement again on current main."
)
_CHECK_SITE: Final = "axiom_encode/reviewed_replacement_pin_cascade.py"
CHECK_PIN_CASCADE = declare_check(
    "manifest:reviewed-replacement/pin-cascade",
    title="Reviewed replacement pin cascade is not the derived, complete cascade",
    requires=(
        "Every module that pins a changed file is in the cascade or holds only "
        "a recorded pre-existing stale pin, and each refreshed pinner differs "
        "from its base bytes only in the hash values that the cascade derives."
    ),
    why=_CHECK_WHY,
    fix=_CHECK_FIX,
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:derive_cascade",
)
CHECK_PIN_SEMANTICS = declare_check(
    "manifest:reviewed-replacement/pin-semantics",
    title="A pinned name changes meaning in a reviewed replacement",
    requires=(
        "Every name a pinner imports from a changed file exists on both sides "
        "with the same kind, type, unit, indexing, definitions and dates."
    ),
    why=_CHECK_WHY,
    fix=_CHECK_FIX,
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:semantic_issues",
)
CHECK_PIN_REFRESH = declare_check(
    "manifest:reviewed-replacement/pin-refresh",
    title="A pin-refresh manifest does not replay to its pinner's bytes",
    requires=(
        "The pin-refresh binding is exact, its base pinner bytes plus its "
        "recorded rewrites give the signed bytes, and the replacement receipt "
        "of the same transaction lists the pinner with the same digests."
    ),
    why=_CHECK_WHY,
    fix=_CHECK_FIX,
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:pin_refresh_issues",
)


CHECK_PIN_OWNER = declare_check(
    "manifest:reviewed-replacement/pin-owner-class",
    title="A pin refresh would supersede an owner that is not a generator owner",
    requires=(
        "Every pinner has an owner manifest, and each one the pin refresh "
        "supersedes counts as generated, unless the owner decision "
        "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER is on."
    ),
    why=(
        "A hash-only pin refresh does not re-encode its pinner. Superseding a "
        "manual or deterministic owner with it would change who vouches for the "
        "pinner's content without any encode or owner consent."
    ),
    fix=(
        "Give the pinner its own reviewed unit (a fresh encode), or ask the owner "
        "to decide PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER; then admit and sign "
        "the replacement again on current main."
    ),
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:owner_class_issues",
)


def owner_class(raw: bytes) -> str:
    """The owner kind of one owner manifest's bytes, as the guard counts it.

    ``generated``: what ``cli._applied_manifest_counts_as_generated`` counts
    (an encoder backend, a reviewed or legacy-migrated promotion, or a
    migration whose nested prior manifest counts); ``pin-refresh``: a pin
    refresh (never a generator owner); ``not-generated``: anything else.
    """
    import json

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        return OWNER_NOT_GENERATED
    return _payload_owner_class(payload, depth=0)


def _payload_owner_class(payload: object, *, depth: int) -> str:
    if not isinstance(payload, dict) or depth >= 32:
        return OWNER_NOT_GENERATED
    tool = payload.get("tool")
    if tool == PIN_REFRESH_TOOL or PIN_REFRESH_FIELD in payload:
        binding = payload.get(PIN_REFRESH_FIELD)
        return (
            OWNER_PIN_REFRESH_OF_GENERATED
            if isinstance(binding, dict)
            and binding.get("prior_owner_class") == OWNER_GENERATED
            else OWNER_PIN_REFRESH
        )
    if str(payload.get("backend") or "").strip().lower() in GENERATED_BACKENDS:
        return OWNER_GENERATED
    if tool in NESTED_OWNER_FIELDS:
        prior = payload.get(NESTED_OWNER_FIELDS[tool])
        if tool == "axiom-encode migrate-retired-source-metadata" and isinstance(
            prior, dict
        ):
            if "kind" in prior:
                # A legacy or absent prior owner is lineage only (equal to
                # ``cli._applied_manifest_counts_as_generated``).
                return OWNER_NOT_GENERATED
            prior = prior.get("manifest")
        return (
            OWNER_GENERATED
            if _payload_owner_class(prior, depth=depth + 1) == OWNER_GENERATED
            else OWNER_NOT_GENERATED
        )
    return OWNER_GENERATED if tool in GENERATED_TOOLS else OWNER_NOT_GENERATED


def prior_owner_class(superseded: Iterable[Mapping]) -> str:
    """``generated`` when there is an owner and each superseded one counts."""
    classes = [item.get("owner_class") for item in superseded]
    if not classes:
        return OWNER_NONE
    return (
        OWNER_GENERATED
        if all(value in _ACCEPTED_PRIOR for value in classes)
        else OWNER_NOT_GENERATED
    )


def owner_class_issues(pinner: str, superseded: Iterable[Mapping]) -> list[str]:
    """Refuse, with the switch off, a pinner whose owners are not all generated."""
    superseded = list(superseded)
    if PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER is True:
        return []
    summary = prior_owner_class(superseded)
    if summary == OWNER_GENERATED:
        return []
    found = ", ".join(
        f"{item.get('path')} ({item.get('owner_class')})" for item in superseded
    )
    from .checks import IssueSubject

    return [
        ValidationIssue(
            f"pinner {pinner} owner class is {summary}"
            + (f": {found}" if found else ": it has no owner manifest")
            + "; a pin refresh supersedes only generator owners while "
            "PIN_REFRESH_MAY_SUPERSEDE_MANUAL_OWNER is off",
            check=CHECK_PIN_OWNER,
            subject=IssueSubject(module=pinner),
            found=summary,
        )
    ]


CHECK_PIN_ENGINE = declare_check(
    "manifest:reviewed-replacement/pin-engine",
    title="A pinner compiles differently against the replacement than against its base",
    requires=(
        "Every importer of the cascade compiles, with the validation engine, to "
        "the same artifact on the candidate tree and on the same tree with the "
        "base primary (its retired source metadata removed) in place of the "
        "replacement."
    ),
    why=(
        "The YAML comparison models YAML, not the engine; the engine flattens "
        "imports and merges duplicate parameters. Only the engine can say that a "
        "pinner still computes the same thing."
    ),
    fix=(
        "Keep every value a pinner can reach unchanged, or give the pinner its own "
        "reviewed unit; when the base stub cannot be built or does not compile, "
        "replace the modules it depends on first."
    ),
    cause="encoder_output",
    gate="manifest",
    site=f"{_CHECK_SITE}:base_stub",
)


class PinCascadeError(ValueError):
    """The cascade cannot be derived or admitted. Carries typed issues."""

    def __init__(self, issues: Sequence[str]):
        self.issues = list(issues)
        super().__init__("; ".join(str(issue) for issue in self.issues))


def switch_on() -> bool:
    """True only when this module's own switch is exactly ``True``."""
    return PIN_CASCADE_ENABLED is True


def enabled() -> bool:
    """True only when this switch and the three lane switches are exactly on."""
    if not switch_on():
        return False
    from . import reviewed_replacement_admission as admission
    from . import reviewed_replacement_receipt as receipt
    from . import reviewed_replacement_universe as universe

    return (
        admission.REVIEWED_REPLACEMENT_ENABLED is True
        and receipt.enabled()
        and universe.enabled()
    )


def readers_enabled() -> bool:
    """The readers' gate: this switch and the receipt switch, exactly on.

    The guard and the manifest readers verify an installed pin refresh with
    only these two, as the receipt readers need only the receipt switch; the
    writer, the admission and whole-tree validation need all four
    (``enabled``). So the readers can be switched on, and the guard pin
    moved, before any pin refresh is signed (the lane's rollout order).
    """
    if not switch_on():
        return False
    from . import reviewed_replacement_receipt as receipt

    return receipt.enabled()


def _require_readers() -> None:
    if not readers_enabled():
        raise PinCascadeError([ValidationIssue(SWITCHED_OFF, check=CHECK_PIN_CASCADE)])


def _require_enabled() -> None:
    if not enabled():
        raise PinCascadeError([ValidationIssue(SWITCHED_OFF, check=CHECK_PIN_CASCADE)])


def _cascade_issue(message: str, *, module: str | None = None, rule: str | None = None):
    from .checks import IssueSubject

    return ValidationIssue(
        message,
        check=CHECK_PIN_CASCADE,
        subject=IssueSubject(module=module, rule=rule),
    )


def _pin_semantic_issue(message: str, *, module: str, rule: str | None, finding: str):
    from .checks import IssueSubject

    return ValidationIssue(
        message,
        check=CHECK_PIN_SEMANTICS,
        subject=IssueSubject(module=module, rule=rule),
        found=finding,
    )


def _refresh_issue(label: str, message: str) -> ValidationIssue:
    return ValidationIssue(f"{label} {message}", check=CHECK_PIN_REFRESH)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def pin_hash(raw: bytes) -> str:
    """The proof-import hash of a file's exact bytes."""
    return _digest_pin(_sha256(raw))


def _digest_pin(digest: str) -> str:
    """The proof-import hash of the file whose sha256 is ``digest``."""
    return "sha256:" + digest


# --- Paths and targets --------------------------------------------------------


def _is_jurisdiction(name: str) -> bool:
    from .reviewed_replacement_receipt import is_jurisdiction

    return is_jurisdiction(name)


def is_module_path(path: str) -> bool:
    """A module unit as whole-tree validation enumerates it.

    A ``*.yaml`` that is not a ``*.test.yaml``, under a top-level directory
    that the encoder recognizes as a jurisdiction, at any depth.
    """
    parts = path.split("/")
    return (
        len(parts) > 1
        and _is_jurisdiction(parts[0])
        and path.endswith(".yaml")
        and not path.endswith(".test.yaml")
    )


def target_of(path: str) -> str:
    """``us/statutes/7/2017/a.yaml`` -> ``us:statutes/7/2017/a``."""
    jurisdiction, _, rest = path.partition("/")
    return f"{jurisdiction}:{rest.removesuffix('.yaml')}"


def companion_of(path: str) -> str:
    return path.removesuffix(".yaml") + ".test.yaml"


def pin_target_path(target: object) -> tuple[str | None, str | None]:
    """(module path, fragment) of a proof-import target, as CI resolves it.

    The CI ``validate`` stage (``find_proof_import_hash_consistency_issues``)
    parses a target with ``_parse_rulespec_target``; the monorepo path is the
    prefix directory joined with the parsed relative path, as
    ``proof_hash_migration`` resolves it. ``(None, None)`` when it does not
    parse.
    """
    from .harness.validator_pipeline import _parse_rulespec_target

    if not isinstance(target, str):
        return None, None
    reference = _parse_rulespec_target(target)
    if reference is None:
        return None, None
    path = (
        PurePosixPath(reference.prefix) / reference.relative_path.as_posix()
    ).as_posix()
    return path, reference.symbol


def _names_target(target: object, path: str) -> bool:
    """Whether a decoded ``import.target`` names the module at ``path``.

    Two readings, either suffices: the lane's own rule
    (``proof_import_pins``: the raw text starts with ``<target>#``) and the
    CI reading (``pin_target_path``). So a target that only one of them
    resolves still counts.
    """
    if not isinstance(target, str):
        return False
    if target.startswith(target_of(path) + "#"):
        return True
    return pin_target_path(target)[0] == path


# --- Reading -----------------------------------------------------------------


def load_module(raw: bytes, path: str) -> object:
    """Parse one module with the lane's own loader, or refuse.

    ``replacement_check._UniqueKeyLoader``: PyYAML safe loading that refuses
    a repeated mapping key (serde_yaml, in both engines, refuses one where
    PyYAML keeps the last) and keeps every number that is not a plain
    decimal as its text (YAML 1.1 reads ``010`` as 8, YAML 1.2 as 10). The
    values of guarded names are compared on their source tokens as well
    (``token_tree``), so no YAML-version difference decides a comparison.
    """
    import yaml

    from .replacement_check import _DuplicateKeyError, _UniqueKeyLoader

    try:
        return yaml.load(raw.decode("utf-8"), Loader=_UniqueKeyLoader)  # noqa: S506
    except _DuplicateKeyError as exc:
        raise PinCascadeError(
            [
                _cascade_issue(
                    f"{path} repeats a mapping key ({exc}); the engines refuse a "
                    "duplicate key",
                    module=path,
                )
            ]
        ) from exc
    except Exception as exc:  # yaml.YAMLError, UnicodeError, RecursionError
        raise PinCascadeError(
            [
                _cascade_issue(
                    f"{path} cannot be read for proof-import pins: {exc}", module=path
                )
            ]
        ) from exc


def _import_targets(node: object) -> Iterable[object]:
    """Every ``import.target`` value at any nesting depth of a decoded module."""
    return (item["target"] for item in _import_mappings(node))


def _import_mappings(node: object) -> Iterable[dict]:
    """Every ``import`` mapping with a ``target``, at any nesting depth.

    The lane's rule (``proof_import_pins``). No structure decides which places
    count.
    """
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            imported = current.get("import")
            if isinstance(imported, dict) and "target" in imported:
                yield imported
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)


@dataclass(frozen=True)
class _Pin:
    """One proof-import atom found by the exact scanner, with its hash span."""

    importer: str
    target: str
    target_path: str
    fragment: str | None
    declared: str
    line: int
    start: int
    end: int
    style: str | None


def _exact_pins(raw: bytes, path: str) -> list[_Pin]:
    """The proof-import atoms of ``rules[].metadata.proof.atoms`` with spans.

    ``proof_hash_migration._proof_import_scalar_nodes`` is the scanner every
    existing cascade uses: it refuses aliases, anchors and merge keys around
    a non-local pin, so each hash has exactly one span in the file.
    """
    from .proof_hash_migration import _proof_import_scalar_nodes

    try:
        nodes = _proof_import_scalar_nodes(raw.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise PinCascadeError(
            [_cascade_issue(f"cannot scan proof imports in {path}: {exc}", module=path)]
        ) from exc
    except Exception as exc:  # yaml.YAMLError
        raise PinCascadeError(
            [_cascade_issue(f"cannot scan proof imports in {path}: {exc}", module=path)]
        ) from exc
    pins = []
    for target_node, hash_node in nodes:
        target = target_node.value.strip()
        target_path, fragment = pin_target_path(target)
        if target_path is None:
            continue
        pins.append(
            _Pin(
                importer=path,
                target=target,
                target_path=target_path,
                fragment=fragment,
                declared=hash_node.value.strip(),
                line=hash_node.start_mark.line + 1,
                start=hash_node.start_mark.index,
                end=hash_node.end_mark.index,
                style=hash_node.style,
            )
        )
    return pins


class _Tree:
    """Lazy, cached reads of one tree's module bytes."""

    def __init__(self, files: Mapping[str, bytes]):
        self.files = {path: raw for path, raw in files.items() if is_module_path(path)}
        self._decoded: dict[str, object] = {}
        self._exact: dict[str, list[_Pin]] = {}

    def decoded(self, path: str) -> object:
        if path not in self._decoded:
            self._decoded[path] = load_module(self.files[path], path)
        return self._decoded[path]

    def exact(self, path: str) -> list[_Pin]:
        if path not in self._exact:
            self._exact[path] = _exact_pins(self.files[path], path)
        return self._exact[path]

    def may_name(self, path: str, target: str) -> bool:
        """A cheap, sound pre-filter: a pin needs an ``import`` key.

        A decoded mapping can hold an ``import`` key only if the raw bytes
        hold the word literally or through a YAML escape (a backslash). The
        filter does not look for the target's text: a target can name a
        module in more than one spelling (``us:statutes/9/./f`` resolves to
        ``us:statutes/9/f``), and every spelling is read by the target
        resolvers below, never by text search.
        """
        del target
        raw = self.files[path]
        return b"import" in raw or b"\\" in raw

    def pinners_of(self, target: str) -> dict[str, list[object]]:
        """{module: [decoded targets naming ``target``]} by the lane's rule."""
        found: dict[str, list[object]] = {}
        for path in sorted(self.files):
            if path == target or not self.may_name(path, target):
                continue
            named = [
                item
                for item in _import_targets(self.decoded(path))
                if _names_target(item, target)
            ]
            if named:
                found[path] = named
        return found


# --- Derivation ---------------------------------------------------------------


@dataclass(frozen=True)
class Rewrite:
    """One refreshed pin: its line, its target and the old and new hash."""

    line: int
    target: str
    target_path: str
    old_hash: str
    new_hash: str

    def record(self) -> dict:
        return {
            "line": self.line,
            "new_hash": self.new_hash,
            "old_hash": self.old_hash,
            "target": self.target,
            "target_path": self.target_path,
        }


@dataclass(frozen=True)
class StalePin:
    """A pin of a changed file that was already stale on the base. Untouched."""

    importer_path: str
    target: str
    target_path: str
    line: int
    declared_hash: str
    base_target_hash: str

    def record(self) -> dict:
        return {
            "base_target_hash": self.base_target_hash,
            "declared_hash": self.declared_hash,
            "importer_path": self.importer_path,
            "line": self.line,
            "target": self.target,
            "target_path": self.target_path,
        }


@dataclass(frozen=True)
class Pinner:
    """One module whose bytes the cascade changes: only its pin hashes."""

    path: str
    level: int
    before_sha256: str
    after_sha256: str
    after: bytes = field(repr=False)
    rewrites: tuple[Rewrite, ...]

    def record(self) -> dict:
        return {
            "after_sha256": self.after_sha256,
            "before_sha256": self.before_sha256,
            "level": self.level,
            "path": self.path,
            "rewrites": [item.record() for item in self.rewrites],
        }


@dataclass(frozen=True)
class Guarded:
    """What the semantic guard compared for one (importer, changed file)."""

    importer_path: str
    target_path: str
    whole_module: bool
    names: tuple[str, ...]

    def record(self) -> dict:
        return {
            "importer_path": self.importer_path,
            "names": list(self.names),
            "target_path": self.target_path,
            "whole_module": self.whole_module,
        }


@dataclass(frozen=True)
class Cascade:
    """The derived cascade of one replacement."""

    primary: str
    old_primary_sha256: str
    new_primary_sha256: str
    pinners: tuple[Pinner, ...]
    stale: tuple[StalePin, ...]
    # Every (importer, changed file) pair, eligible or stale: what the
    # semantic guard must compare.
    importers: tuple[tuple[str, str], ...]

    @property
    def changed(self) -> dict[str, str]:
        """{changed path: new sha256}: the primary and every pinner."""
        result = {self.primary: self.new_primary_sha256}
        result.update({item.path: item.after_sha256 for item in self.pinners})
        return result

    def pinner(self, path: str) -> Pinner | None:
        return next((item for item in self.pinners if item.path == path), None)

    def pinner_records(self) -> list[dict]:
        return [item.record() for item in self.pinners]

    def stale_records(self) -> list[dict]:
        return [item.record() for item in self.stale]


def derive_cascade(
    base_files: Mapping[str, bytes], primary: str, new_primary: bytes
) -> Cascade:
    """The complete pin cascade of replacing ``primary`` with ``new_primary``.

    ``base_files`` maps every module path of the base tree to its exact
    bytes (other paths are ignored). Derived from these bytes alone:

    1. Breadth first from the primary: every module that pins a changed file
       by target, at any nesting depth (the lane's rule). Each such pin must
       be a ``rules[].metadata.proof.atoms`` import atom that the exact
       scanner finds, or the cascade refuses: a pin elsewhere cannot be
       rewritten byte-exactly.
    2. A pin whose declared hash is the base hash of its target is refreshed.
       Any other pin of a changed file is pre-existing stale: never touched,
       recorded. A module with at least one refreshed pin changes, so the
       modules that pin it are visited next (depth 2 and more).
    3. The new hashes are the fixed point of
       ``proof_hash_migration._resolve_base_bound_cascade``; a cycle refuses.
    4. Each pinner's new bytes are rebuilt independently from its base bytes
       by splicing only the hash spans; any other difference refuses.
    5. The new primary must not pin a file of its own cascade: that pin
       would go stale with no file left to refresh it.
    """
    _require_enabled()
    from .proof_hash_migration import (
        _ProofImportScan,
        _render_scalar,
        _resolve_base_bound_cascade,
    )

    if not is_module_path(primary) or primary not in base_files:
        raise PinCascadeError(
            [
                _cascade_issue(
                    f"{primary} is not a module of the base tree", module=primary
                )
            ]
        )
    tree = _Tree(base_files)
    if new_primary == tree.files[primary]:
        raise PinCascadeError(
            [
                _cascade_issue(
                    "a replacement must change the primary bytes", module=primary
                )
            ]
        )
    level = {primary: 0}
    queue = [primary]
    eligible: list[_Pin] = []
    stale: list[StalePin] = []
    importers: set[tuple[str, str]] = set()
    issues: list[str] = []
    index = 0
    while index < len(queue):
        changed = queue[index]
        index += 1
        base_hash = pin_hash(tree.files[changed])
        for importer, named in sorted(tree.pinners_of(changed).items()):
            if importer == primary:
                # The replaced bytes are not the installed bytes; the new
                # primary is checked below.
                continue
            importers.add((importer, changed))
            exact = [pin for pin in tree.exact(importer) if pin.target_path == changed]
            if len(exact) != len(named):
                issues.append(
                    _cascade_issue(
                        f"{importer} pins {changed} in {len(named)} place(s), "
                        f"{len(exact)} of them in rules[].metadata.proof.atoms; a "
                        "pin anywhere else cannot be refreshed byte-exactly",
                        module=importer,
                    )
                )
                continue
            fresh = [pin for pin in exact if pin.declared == base_hash]
            for pin in exact:
                if pin.declared != base_hash:
                    stale.append(
                        StalePin(
                            importer_path=importer,
                            target=pin.target,
                            target_path=changed,
                            line=pin.line,
                            declared_hash=pin.declared,
                            base_target_hash=base_hash,
                        )
                    )
            eligible.extend(fresh)
            if fresh and importer not in level:
                level[importer] = level[changed] + 1
                queue.append(importer)
    if issues:
        raise PinCascadeError(issues)
    changed_paths = set(level)
    # The new primary may not pin a file of its own cascade.
    new_decoded = load_module(new_primary, primary)
    for item in _import_targets(new_decoded):
        for other in sorted(changed_paths - {primary}):
            if _names_target(item, other):
                issues.append(
                    _cascade_issue(
                        f"the replacement {primary} pins {other}, which its own "
                        "pin cascade changes; that pin would go stale",
                        module=primary,
                    )
                )
    if issues:
        raise PinCascadeError(issues)

    module_bytes = {primary: new_primary}
    module_bytes.update({path: tree.files[path] for path in changed_paths - {primary}})
    scans = [
        _ProofImportScan(
            importer_path=pin.importer,
            target=pin.target,
            target_path=pin.target_path,
            line=pin.line,
            declared_hash=pin.declared,
            base_target_hash=pin.declared,
            current_target_hash=pin_hash(module_bytes[pin.target_path]),
            start_index=pin.start,
            end_index=pin.end,
            scalar_style=pin.style,
        )
        for pin in eligible
    ]
    try:
        final = _resolve_base_bound_cascade(
            module_bytes=dict(module_bytes),
            candidates=scans,
            current_target_bytes=dict(tree.files),
        )
    except ValueError as exc:
        raise PinCascadeError(
            [_cascade_issue(f"the pin cascade of {primary} has no fixed point: {exc}")]
        ) from exc
    if final[primary] != new_primary:
        raise PinCascadeError(
            [
                _cascade_issue(
                    "the pin cascade rewrote the replacement itself", module=primary
                )
            ]
        )

    pinners = []
    by_importer: dict[str, list[_Pin]] = defaultdict(list)
    for pin in eligible:
        by_importer[pin.importer].append(pin)
    for path in sorted(changed_paths - {primary}):
        before = tree.files[path]
        text = before.decode("utf-8")
        rewrites = []
        for pin in sorted(by_importer[path], key=lambda item: item.start, reverse=True):
            new_hash = pin_hash(final[pin.target_path])
            if new_hash == pin.declared:
                raise PinCascadeError(
                    [
                        _cascade_issue(
                            f"{path} line {pin.line} keeps its hash", module=path
                        )
                    ]
                )
            text = (
                text[: pin.start]
                + _render_scalar(new_hash, pin.style)
                + text[pin.end :]
            )
            rewrites.append(
                Rewrite(
                    line=pin.line,
                    target=pin.target,
                    target_path=pin.target_path,
                    old_hash=pin.declared,
                    new_hash=new_hash,
                )
            )
        after = text.encode("utf-8")
        if after != final[path] or after == before:
            raise PinCascadeError(
                [
                    _cascade_issue(
                        f"the pin cascade changed {path} outside its proof hashes",
                        module=path,
                    )
                ]
            )
        pinners.append(
            Pinner(
                path=path,
                level=level[path],
                before_sha256=_sha256(before),
                after_sha256=_sha256(after),
                after=after,
                rewrites=tuple(sorted(rewrites, key=lambda item: item.line)),
            )
        )
    return Cascade(
        primary=primary,
        old_primary_sha256=_sha256(tree.files[primary]),
        new_primary_sha256=_sha256(new_primary),
        pinners=tuple(pinners),
        stale=tuple(
            sorted(
                set(stale),
                key=lambda item: (item.importer_path, item.line, item.target_path),
            )
        ),
        importers=tuple(sorted(importers)),
    )


# --- The semantic guard ------------------------------------------------------
#
# The comparison reads the SOURCE TOKENS of each guarded definition, not the
# values one YAML reader builds from them. PyYAML (YAML 1.1) and serde_yaml
# (YAML 1.2, both engines) read some plain scalars differently (``0321``,
# ``010``, ``1:20``, ``1_000``, ``yes``, a merge key ``<<``). So every plain
# scalar of a guarded definition, keys included, must be in a canonical form
# that every YAML version reads the same way, or the replacement refuses:
#
# - an integer: ``0`` or ``-?[1-9][0-9]*`` (no leading zero, sign ``+``,
#   underscore, hex, octal, binary or sexagesimal form);
# - a decimal: ``-?(0|[1-9][0-9]*)\.[0-9]+`` (no exponent, no leading dot);
# - a boolean: ``true`` or ``false`` only;
# - a plain string that starts with a letter or ``_`` and is not one of the
#   YAML 1.1 or 1.2 boolean or null words in any case (``y``, ``n``, ``yes``,
#   ``no``, ``on``, ``off``, ``true``, ``false``, ``null``);
# - and any quoted (``'...'``, ``"..."``) or block (``|``, ``>``) scalar,
#   which both versions read as a string.
#
# An empty plain value, a plain date, a timestamp, an explicit tag, an alias
# and a merge key refuse. Two definitions are equal only when their token
# trees are equal: the same scalar kind and text at every position, mappings
# compared regardless of key order.

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")
_CANONICAL_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)\.[0-9]+")
_CANONICAL_WORD = re.compile(r"[A-Za-z_][^\n]*")
_YAML_SPECIAL_WORDS: Final = frozenset(
    {"y", "n", "yes", "no", "on", "off", "true", "false", "null"}
)
_PLAIN_TAGS: Final = {
    "tag:yaml.org,2002:str",
    "tag:yaml.org,2002:int",
    "tag:yaml.org,2002:float",
    "tag:yaml.org,2002:bool",
    "tag:yaml.org,2002:null",
    "tag:yaml.org,2002:timestamp",
    "tag:yaml.org,2002:merge",
    "tag:yaml.org,2002:value",
}


# The aliased nodes of the module whose tokens are being read.
_ALIASED: "contextvars.ContextVar[frozenset[int]]" = contextvars.ContextVar(
    "_ALIASED", default=frozenset()
)


class _NonCanonical(Exception):
    """A guarded scalar or structure that two YAML readers could read apart."""


def _plain_token(text: str) -> tuple[str, str]:
    """The token of a plain scalar in a canonical form, or refuse."""
    if _CANONICAL_INT.fullmatch(text):
        return ("int", text)
    if _CANONICAL_DECIMAL.fullmatch(text):
        return ("decimal", text)
    if text in {"true", "false"}:
        return ("bool", text)
    if (
        _CANONICAL_WORD.fullmatch(text)
        and text.strip().lower() not in _YAML_SPECIAL_WORDS
        and text == text.strip()
    ):
        return ("str", text)
    raise _NonCanonical(f"plain scalar {text!r} is not in a canonical form")


def _token(node, seen: set[int]) -> object:
    """The token tree of one node: kinds and source texts, key order free."""
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    if id(node) in seen or id(node) in _ALIASED.get():
        raise _NonCanonical("an alias repeats a node")
    seen.add(id(node))
    if isinstance(node, ScalarNode):
        if node.style is None or node.style == "":
            if node.tag not in _PLAIN_TAGS or node.tag.endswith(":merge"):
                raise _NonCanonical(f"scalar {node.value!r} has a tag or merge key")
            return _plain_token(node.value)
        if node.tag != "tag:yaml.org,2002:str":
            raise _NonCanonical(f"quoted scalar {node.value!r} has an explicit tag")
        return ("str", node.value)
    if isinstance(node, SequenceNode):
        if node.tag != "tag:yaml.org,2002:seq":
            raise _NonCanonical("a sequence has an explicit tag")
        return ("seq", tuple(_token(item, seen) for item in node.value))
    if isinstance(node, MappingNode):
        if node.tag != "tag:yaml.org,2002:map":
            raise _NonCanonical("a mapping has an explicit tag")
        pairs = []
        keys = set()
        for key, value in node.value:
            if not isinstance(key, ScalarNode) or key.value == "<<":
                raise _NonCanonical("a mapping has a non-scalar or merge key")
            key_token = _token(key, seen)
            if key_token in keys:
                raise _NonCanonical(f"mapping key {key.value!r} is repeated")
            keys.add(key_token)
            pairs.append((key_token, _token(value, seen)))
        return ("map", tuple(sorted(pairs, key=repr)))
    raise _NonCanonical("an unknown node kind")


def _entries(node) -> dict[str, object]:
    """{plain or quoted key text: value node} of a mapping node, else {}."""
    from yaml.nodes import MappingNode, ScalarNode

    if not isinstance(node, MappingNode):
        return {}
    return {
        key.value: value for key, value in node.value if isinstance(key, ScalarNode)
    }


@dataclass(frozen=True)
class _Definitions:
    """The guarded parts of one module, as nodes."""

    rules: dict[str, object]  # name -> rule mapping node
    root: object
    aliased: frozenset[int] = frozenset()
    # Character offsets of every explicit tag and anchor in the document.
    properties: tuple[int, ...] = ()


def _aliased_nodes(root) -> set[int]:
    """Ids of the nodes that the document reaches more than once (aliases)."""
    from yaml.nodes import MappingNode, SequenceNode

    seen: set[int] = set()
    repeated: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            repeated.add(id(node))
            continue
        seen.add(id(node))
        if isinstance(node, SequenceNode):
            stack.extend(node.value)
        elif isinstance(node, MappingNode):
            for key, value in node.value:
                stack.extend((key, value))
    return repeated


def _compose(raw: bytes, path: str) -> _Definitions:
    """The node graph of a module (one document), with its rules by name."""
    import yaml
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    try:
        root = yaml.compose(raw.decode("utf-8"), Loader=yaml.SafeLoader)
    except Exception as exc:  # yaml.YAMLError, UnicodeError, RecursionError
        raise PinCascadeError(
            [_cascade_issue(f"{path} cannot be read: {exc}", module=path)]
        ) from exc
    if not isinstance(root, MappingNode):
        raise PinCascadeError(
            [_cascade_issue(f"{path} is not a RuleSpec mapping", module=path)]
        )
    rules: dict[str, object] = {}
    sequence = _entries(root).get("rules")
    if sequence is not None and not isinstance(sequence, SequenceNode):
        raise PinCascadeError(
            [_cascade_issue(f"{path} rules is not a list", module=path)]
        )
    for rule in sequence.value if sequence is not None else []:
        name = _entries(rule).get("name")
        if not isinstance(name, ScalarNode) or not name.value:
            raise PinCascadeError(
                [_cascade_issue(f"{path} has a rule without a name", module=path)]
            )
        if name.value in rules:
            raise PinCascadeError(
                [
                    _cascade_issue(
                        f"{path} defines the rule {name.value} twice",
                        module=path,
                        rule=name.value,
                    )
                ]
            )
        rules[name.value] = rule
    from yaml.tokens import AnchorToken, TagToken

    properties = tuple(
        token.start_mark.index
        for token in yaml.scan(raw.decode("utf-8"), Loader=yaml.SafeLoader)
        if isinstance(token, (TagToken, AnchorToken))
    )
    return _Definitions(
        rules=rules,
        root=root,
        aliased=frozenset(_aliased_nodes(root)),
        properties=properties,
    )


def _semantic_token(rule, *, keep_source: bool = False) -> dict[str, object]:
    """{field: token tree} of a rule outside the descriptive allow-list.

    ``metadata`` is kept without its ``proof`` key; a metadata mapping with
    nothing else left is dropped, as ``replacement_check`` drops it.
    """
    from yaml.nodes import MappingNode, ScalarNode

    if not isinstance(rule, MappingNode) or any(
        not isinstance(key, ScalarNode) for key, _value in rule.value
    ):
        raise _NonCanonical("a rule is not a mapping with text keys")
    if len({key.value for key, _value in rule.value}) != len(rule.value):
        raise _NonCanonical("a rule repeats a key")
    result: dict[str, object] = {}
    for key, value in _entries(rule).items():
        if key in DESCRIPTIVE_RULE_FIELDS and not (keep_source and key == "source"):
            continue
        if key == "metadata" and isinstance(value, MappingNode):
            if any(not isinstance(inner, ScalarNode) for inner, _item in value.value):
                raise _NonCanonical("rule metadata has a non-text key")
            kept = tuple(
                sorted(
                    (inner, _token(item, set()))
                    for inner, item in _entries(value).items()
                    if inner not in DESCRIPTIVE_RULE_METADATA_FIELDS
                )
            )
            if kept:
                result[key] = kept
            continue
        result[key] = _token(value, set())
    return result


def _module_token(definitions: "_Definitions") -> object:
    """Everything outside ``rules`` and the descriptive module fields.

    An explicit tag or anchor inside a compared field refuses.
    """
    root = definitions.root

    def check(node) -> None:
        if any(
            node.start_mark.index <= index < node.end_mark.index
            for index in definitions.properties
        ):
            raise _NonCanonical("a module field holds an explicit tag or an anchor")

    rest = {}
    for key, value in _entries(root).items():
        if key == "rules":
            continue
        if key == "module":
            kept = {
                inner: item
                for inner, item in _entries(value).items()
                if inner not in DESCRIPTIVE_MODULE_FIELDS
            }
            for item in kept.values():
                check(item)
            rest[key] = tuple(
                sorted((inner, _token(item, set())) for inner, item in kept.items())
            )
            continue
        check(value)
        rest[key] = _token(value, set())
    return rest


def _token_strings(token: object) -> Iterable[str]:
    stack = [token]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
        elif isinstance(current, tuple):
            if (
                len(current) == 2
                and current[0] in {"str", "int", "decimal", "bool"}
                and isinstance(current[1], str)
            ):
                yield current[1]
            else:
                stack.extend(current)
        elif isinstance(current, str):
            yield current


def _identifiers(token: object) -> set[str]:
    return {
        word for text in _token_strings(token) for word in _IDENTIFIER.findall(text)
    }


def _redated(before: Mapping, after: Mapping) -> bool:
    def dates(rule: Mapping) -> object:
        versions = rule.get("versions")
        if not (isinstance(versions, tuple) and versions[:1] == ("seq",)):
            return versions
        rows = []
        for version in versions[1]:
            fields = dict(version[1]) if version[:1] == ("map",) else {}
            rows.append(tuple(fields.get(("str", key)) for key in VERSION_DATE_FIELDS))
        return tuple(rows)

    return dates(before) != dates(after)


def _rule_findings(before: Mapping, after: Mapping) -> list[str]:
    """The finding kinds of one name whose token tree differs."""
    findings = []
    if any(
        before.get(key) != after.get(key)
        for key in (*INTERFACE_RULE_FIELDS, "metadata")
    ):
        findings.append(FINDING_INTERFACE)
    if _redated(before, after):
        findings.append(FINDING_REDATED)
    elif before.get("versions") != after.get("versions"):
        findings.append(FINDING_VALUE)
    others = (
        (set(before) | set(after))
        - set(INTERFACE_RULE_FIELDS)
        - {"versions", "metadata"}
    )
    if any(before.get(key) != after.get(key) for key in others):
        findings.append(FINDING_DEFINITION)
    return findings or [FINDING_DEFINITION]


def _imports_whole_module(payload: object, target_path: str) -> bool:
    """Whether a module's top-level ``imports`` bring in ``target_path`` whole.

    The engines read a top-level import as the whole module (the program
    engine cuts any ``#`` fragment off, ``engine_import_target``), so every
    exported name is imported. Anything that is not a list of strings is read
    as importing the whole module.
    """
    from .reviewed_replacement_universe import engine_import_target

    if not isinstance(payload, dict) or "imports" not in payload:
        return False
    imports = payload.get("imports")
    if not isinstance(imports, list) or not all(
        isinstance(item, str) for item in imports
    ):
        return True
    for item in imports:
        prefix, relative = engine_import_target(item)
        if f"{prefix}/{relative}" == target_path:
            return True
    return False


def import_closure(tree: "_Tree", start: str) -> set[str]:
    """Every module that ``start`` reaches through top-level ``imports``.

    As the engines read them (``engine_import_target``), transitively, over
    the tree's modules. A module whose ``imports`` is not a list of strings
    cannot be followed, so everything in the tree counts as reached.
    """
    from .reviewed_replacement_universe import engine_import_target

    reached: set[str] = set()
    pending = [start]
    while pending:
        current = pending.pop()
        if current not in tree.files:
            continue
        payload = tree.decoded(current)
        imports = payload.get("imports") if isinstance(payload, dict) else None
        if imports is None:
            continue
        if not isinstance(imports, list) or not all(
            isinstance(i, str) for i in imports
        ):
            return set(tree.files)
        for item in imports:
            prefix, relative = engine_import_target(item)
            path = f"{prefix}/{relative}"
            if path not in reached:
                reached.add(path)
                pending.append(path)
    return reached


def declared_names(tree: "_Tree", modules: Iterable[str]) -> set[str]:
    """Rule names declared by the given modules of the tree."""
    names: set[str] = set()
    for path in modules:
        if path not in tree.files:
            continue
        payload = tree.decoded(path)
        rules = payload.get("rules") if isinstance(payload, dict) else None
        for rule in rules if isinstance(rules, list) else []:
            if isinstance(rule, dict) and isinstance(rule.get("name"), str):
                names.add(rule["name"])
    return names


def _verification_token(definitions: "_Definitions") -> object:
    try:
        module = _entries(definitions.root).get("module")
        node = _entries(module).get("source_verification")
        return None if node is None else _token(node, set())
    except _NonCanonical:
        return ("unreadable", id(definitions))


def _decoded_strings(node: object) -> Iterable[str]:
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            yield current
        elif isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)


def imported_names(
    importer_payload: object,
    importer_named_targets: Iterable[object],
    target_path: str,
    target_tokens: Mapping[str, Mapping],
) -> tuple[bool, set[str]]:
    """(whole module, names) that an importer takes from ``target_path``.

    The fragments of its pins, every name of the module when a top-level
    import brings the module in whole, then closed over the names those
    rules read inside the module: a name is read when it appears as an
    identifier in a non-descriptive field of a rule already in the set, so
    a pinned derived rule brings in the table it computes from.
    """
    names: set[str] = set()
    for target in importer_named_targets:
        if isinstance(target, str):
            fragment = target.strip().strip("'\"").partition("#")[2].strip()
            if fragment:
                names.add(fragment)
    whole = _imports_whole_module(importer_payload, target_path)
    if whole:
        names |= set(target_tokens)
    pending = [name for name in names if name in target_tokens]
    while pending:
        name = pending.pop()
        for word in _identifiers(target_tokens[name]):
            if word in target_tokens and word not in names:
                names.add(word)
                pending.append(word)
    return whole, names


def _tokens_of(
    definitions: _Definitions, path: str, side: str, *, keep_source: bool = False
) -> tuple[dict, list]:
    """{name: token dict} of every rule, and findings for unreadable ones."""
    tokens = {}
    problems = []
    _ALIASED.set(definitions.aliased)
    for name, rule in definitions.rules.items():
        try:
            if any(
                rule.start_mark.index <= index < rule.end_mark.index
                for index in definitions.properties
            ):
                raise _NonCanonical("the rule holds an explicit tag or an anchor")
            tokens[name] = _semantic_token(rule, keep_source=keep_source)
        except _NonCanonical as exc:
            tokens[name] = None
            problems.append((name, f"{side} {path}#{name}: {exc}"))
    return tokens, problems


def semantic_issues(
    base_files: Mapping[str, bytes],
    cascade: Cascade,
    *,
    new_primary: bytes,
) -> tuple[list[str], list[Guarded]]:
    """The semantic guard over every (importer, changed file) of a cascade.

    For each importer that pins a changed file, fresh or stale: the names it
    imports (``imported_names``) must keep their meaning between the base
    bytes and the new bytes of the changed file, compared on source tokens
    in canonical form (see the comment above ``_plain_token``). Allowed to
    differ are only the fields on the descriptive allow-lists. Refused, each
    with a typed finding naming the importer and the name:

    - a guarded scalar in a non-canonical form, on either side;
    - a removed name, or a changed interface, date, value or definition;
    - a change of the module-level definition;
    - an added name that could capture a guarded reference: for an importer
      of the whole module, any added name; otherwise any added name that
      occurs as an identifier in a guarded definition (a formula that read
      ``x`` as an input would read the new rule ``x``).

    Over-refusal, by design: a pre-existing stale importer is guarded like
    a fresh one, so a change it would not notice through its broken pin
    still refuses.
    """
    _require_enabled()
    tree = _Tree(base_files)
    new_bytes = {cascade.primary: new_primary}
    new_bytes.update({item.path: item.after for item in cascade.pinners})
    issues: list[str] = []
    guarded: list[Guarded] = []
    sides: dict[str, tuple] = {}
    for importer, target in cascade.importers:
        if target not in new_bytes:
            issues.append(
                _cascade_issue(f"{target} is not a changed file of the cascade")
            )
            continue
        if target not in sides:
            # Both sides through the lane's own loader first: a repeated key
            # (``versions:`` twice) refuses on the base as on the replacement.
            load_module(tree.files[target], target)
            load_module(new_bytes[target], target)
            old_defs = _compose(tree.files[target], target)
            new_defs = _compose(new_bytes[target], target)
            old_tokens, old_problems = _tokens_of(old_defs, target, "base")
            new_tokens, new_problems = _tokens_of(new_defs, target, "replacement")
            old_sourced, _ = _tokens_of(old_defs, target, "base", keep_source=True)
            new_sourced, _ = _tokens_of(
                new_defs, target, "replacement", keep_source=True
            )
            verification_changed = _verification_token(old_defs) != _verification_token(
                new_defs
            )
            try:
                _ALIASED.set(old_defs.aliased)
                old_module = _module_token(old_defs)
                _ALIASED.set(new_defs.aliased)
                module_changed = old_module != _module_token(new_defs)
            except _NonCanonical:
                module_changed = True
            finally:
                _ALIASED.set(frozenset())
            sides[target] = (
                old_tokens,
                new_tokens,
                dict(old_problems),
                dict(new_problems),
                module_changed,
                old_sourced,
                new_sourced,
                verification_changed,
            )
        (
            old_tokens,
            new_tokens,
            old_problems,
            new_problems,
            module_changed,
            old_sourced,
            new_sourced,
            verification_changed,
        ) = sides[target]
        named = [
            item
            for item in _import_targets(tree.decoded(importer))
            if _names_target(item, target)
        ]
        readable = {
            name: value for name, value in old_tokens.items() if value is not None
        }
        whole, names = imported_names(tree.decoded(importer), named, target, readable)
        closure = import_closure(tree, importer)
        if not whole and target in closure:
            # The engine flattens imports: a module the importer imports that
            # imports ``target`` (at any depth) brings every name of it into
            # the importer's namespace, so every name is imported.
            whole = True
            names |= set(readable)
            pending = list(names)
            while pending:
                name = pending.pop()
                for word in _identifiers(readable[name]):
                    if word in readable and word not in names:
                        names.add(word)
                        pending.append(word)
        names |= {name for name in old_problems if whole}
        # Names that another module of the importer's import closure also
        # declares: the engine merges or refuses duplicate parameters by
        # comparing them, ``source`` and the citation included, so for these
        # ``source`` and ``source_verification`` are not descriptive.
        shadowed = names & declared_names(tree, closure - {target})
        guarded.append(
            Guarded(
                importer_path=importer,
                target_path=target,
                whole_module=whole,
                names=tuple(sorted(names)),
            )
        )
        for name in sorted(shadowed):
            if name in old_sourced and old_sourced.get(name) != new_sourced.get(name):
                issues.append(
                    _pin_semantic_issue(
                        f"{importer} imports {target}#{name}, which another module "
                        "it imports also declares; its source changes, which "
                        "decides how the engine merges the two",
                        module=importer,
                        rule=name,
                        finding=FINDING_DEFINITION,
                    )
                )
        if shadowed and verification_changed:
            issues.append(
                _pin_semantic_issue(
                    f"{importer} imports {target}, whose names "
                    f"{', '.join(sorted(shadowed))} another imported module also "
                    "declares; its source_verification changes",
                    module=importer,
                    rule=None,
                    finding=FINDING_MODULE,
                )
            )
        if names and any(
            raw.startswith(b"\xef\xbb\xbf") or "\ufeff".encode() in raw
            for raw in (tree.files[target], new_bytes[target])
        ):
            issues.append(
                _pin_semantic_issue(
                    f"{importer} imports from {target}, which holds a byte order "
                    "mark; the YAML readers and the engine do not agree on it",
                    module=importer,
                    rule=None,
                    finding=FINDING_NONCANONICAL,
                )
            )
        if names and module_changed:
            issues.append(
                _pin_semantic_issue(
                    f"{importer} imports from {target}, whose module-level "
                    "definition (imports, inputs or a non-descriptive module "
                    "field) changes or is not in canonical form",
                    module=importer,
                    rule=None,
                    finding=FINDING_MODULE,
                )
            )
        added = set(new_tokens) - set(old_tokens)
        if whole:
            captured = added
        else:
            captured = added & {
                word
                for name in names
                if readable.get(name) is not None
                for word in _identifiers(readable[name])
            }
        for name in sorted(captured):
            issues.append(
                _pin_semantic_issue(
                    f"{importer} imports from {target}, where the replacement adds "
                    f"{name}, which a guarded reference could now bind to",
                    module=importer,
                    rule=name,
                    finding=FINDING_CAPTURE,
                )
            )
        for name in sorted(names):
            if name in old_problems or name in new_problems:
                issues.append(
                    _pin_semantic_issue(
                        f"{importer} imports {target}#{name}, whose definition is "
                        "not in a canonical form that every YAML reader reads the "
                        f"same way: {old_problems.get(name) or new_problems.get(name)}",
                        module=importer,
                        rule=name,
                        finding=FINDING_NONCANONICAL,
                    )
                )
                continue
            if name not in old_tokens:
                issues.append(
                    _pin_semantic_issue(
                        f"{importer} pins {target}#{name}, which the base module "
                        "does not define",
                        module=importer,
                        rule=name,
                        finding=FINDING_UNKNOWN,
                    )
                )
                continue
            if name not in new_tokens:
                issues.append(
                    _pin_semantic_issue(
                        f"{importer} imports {target}#{name}, which the "
                        "replacement removes",
                        module=importer,
                        rule=name,
                        finding=FINDING_REMOVED,
                    )
                )
                continue
            before, after = old_tokens[name], new_tokens[name]
            if before == after:
                continue
            for finding in _rule_findings(before, after):
                issues.append(
                    _pin_semantic_issue(
                        f"{importer} imports {target}#{name}, whose {finding} "
                        "changes in the replacement",
                        module=importer,
                        rule=name,
                        finding=finding,
                    )
                )
    return issues, guarded


def declared_name_issues(
    guarded: Sequence[Guarded], primary: str, declared: Iterable[str]
) -> list[str]:
    """Refuse a guarded name of the primary that ``replacement_check`` declares.

    A declared behaviour, interface, addition or removal of a name that a
    pinner imports is a change of what the pin certifies, even when the token
    comparison saw none (a declaration is the replacement's own statement).
    """
    _require_enabled()
    declared = set(declared)
    issues = []
    for item in guarded:
        if item.target_path != primary:
            continue
        for name in sorted(declared & set(item.names)):
            issues.append(
                _pin_semantic_issue(
                    f"{item.importer_path} imports {primary}#{name}, which the "
                    "replacement declares as changed",
                    module=item.importer_path,
                    rule=name,
                    finding=FINDING_DECLARED,
                )
            )
    return issues


# --- The engine gate's base stub ----------------------------------------------
#
# The second, engine-based gate compiles every importer of the cascade twice
# with the validation engine: on the candidate tree, and on the same tree with
# the replacement swapped for a STUB of the base primary, and requires equal
# artifacts. The base primary often does not load in the validation engine
# (a retired ``source_verification`` field), so the stub is the base bytes
# with only the retired source metadata removed, by the migration tool's own
# transform (``retired_source_metadata.rewrite_source_metadata``):
#
# - a plural ``module.source_verification.corpus_citation_paths`` becomes the
#   singular ``corpus_citation_path`` of its first entry (Option A's primary
#   path; the tool refuses the plural shape, so this one step is done here, on
#   the node's exact span, before the tool runs);
# - ``module.source_verification.values`` is removed by the tool.
#
# No rule is touched. A base that has neither field is its own stub.

STUB_STEP_VALUES: Final = "module.source_verification.values removed"
STUB_STEP_PLURAL: Final = (
    "module.source_verification.corpus_citation_paths -> corpus_citation_path "
    "(first entry)"
)


def base_stub(raw: bytes, path: str) -> tuple[bytes, tuple[str, ...]]:
    """(stub bytes, the steps applied) of a base primary, or refuse."""
    import yaml
    from yaml.nodes import MappingNode, ScalarNode, SequenceNode

    from .retired_source_metadata import (
        RetiredSourceMetadataError,
        rewrite_source_metadata,
    )

    def refuse(reason: str) -> PinCascadeError:
        return PinCascadeError(
            [
                ValidationIssue(
                    f"the engine gate cannot build a base stub of {path}: {reason}",
                    check=CHECK_PIN_ENGINE,
                )
            ]
        )

    try:
        text = raw.decode("utf-8")
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except Exception as exc:  # yaml.YAMLError, UnicodeError
        raise refuse(str(exc)) from exc
    verification = _entries(_entries(root).get("module")).get("source_verification")
    steps: list[str] = []
    if isinstance(verification, MappingNode):
        for key, value in verification.value:
            if not (
                isinstance(key, ScalarNode) and key.value == "corpus_citation_paths"
            ):
                continue
            if (
                not isinstance(value, SequenceNode)
                or not value.value
                or not all(
                    isinstance(item, ScalarNode) and item.style in (None, "")
                    for item in value.value
                )
            ):
                raise refuse("corpus_citation_paths is not a list of plain paths")
            first = value.value[0].value
            # Written back as a plain scalar: only an exact canonical citation
            # path may be, so the stub can never gain structure from it.
            from .corpus_resolver import (
                InvalidCorpusCitationError,
                require_canonical_corpus_citation_path,
            )

            try:
                canonical = require_canonical_corpus_citation_path(first)
            except (InvalidCorpusCitationError, ValueError) as exc:
                raise refuse(
                    f"the first citation path is not canonical: {exc}"
                ) from exc
            if canonical != first or not re.fullmatch(r"[A-Za-z0-9._/-]+", first):
                raise refuse("the first citation path is not canonical")
            # A block sequence ends where the next token starts, after that
            # line's indentation; the replacement keeps that indentation.
            end = value.end_mark.index
            line_start = text.rfind("\n", 0, end) + 1
            lead = text[line_start:end]
            if lead.strip(" "):
                raise refuse("corpus_citation_paths is not a block list")
            tail = text[end:]
            separator = "\n" + lead
            text = (
                text[: key.start_mark.index]
                + f"corpus_citation_path: {first}"
                + separator
                + tail
            )
            steps.append(STUB_STEP_PLURAL)
            break
        keys = {
            key.value
            for key, _value in verification.value
            if isinstance(key, ScalarNode)
        }
        if "values" in keys:
            try:
                text = rewrite_source_metadata(text.encode("utf-8")).after.decode(
                    "utf-8"
                )
            except RetiredSourceMetadataError as exc:
                raise refuse(str(exc)) from exc
            steps.append(STUB_STEP_VALUES)
    stub = text.encode("utf-8")
    load_module(stub, path)
    return stub, tuple(steps)


def engine_commit_issues(identity: Mapping, toolchain_raw: bytes | None) -> list[str]:
    """The validation engine must be the one the target repository pins.

    The engine gate's meaning is the engine's: its bound commit
    (``validation_engine_identity``) must equal
    ``workflow_toolchain.axiom_rules_engine_ref`` of the repository's
    ``.axiom/workflow-toolchain.toml`` at the base commit. A missing or
    different pin refuses.
    """
    import tomllib

    pinned = None
    if toolchain_raw is not None:
        try:
            table = tomllib.loads(toolchain_raw.decode("utf-8"))
        except (UnicodeError, tomllib.TOMLDecodeError):
            table = {}
        section = table.get("workflow_toolchain")
        if isinstance(section, dict):
            pinned = section.get("axiom_rules_engine_ref")
    commit = identity.get("commit") if isinstance(identity, Mapping) else None
    if not isinstance(pinned, str) or not _SHA1.fullmatch(pinned):
        return [
            ValidationIssue(
                "the engine gate needs the base's pinned validation engine "
                "(workflow_toolchain.axiom_rules_engine_ref), and it has none",
                check=CHECK_PIN_ENGINE,
            )
        ]
    if commit != pinned:
        return [
            ValidationIssue(
                f"the engine gate ran validation engine {commit}, but the base pins "
                f"{pinned}",
                check=CHECK_PIN_ENGINE,
            )
        ]
    return []


def admit_cascade(
    base_files: Mapping[str, bytes], primary: str, new_primary: bytes
) -> tuple[Cascade, list[Guarded]]:
    """Derive the cascade and run the semantic guard; refuse on any finding."""
    cascade = derive_cascade(base_files, primary, new_primary)
    issues, guarded = semantic_issues(base_files, cascade, new_primary=new_primary)
    if issues:
        raise PinCascadeError(issues)
    return cascade, guarded


# --- Candidate and closure checks --------------------------------------------


def candidate_issues(
    cascade: Cascade,
    *,
    changed_paths: Iterable[str],
    candidate_bytes: Callable[[str], bytes | None],
    admitted_paths: Iterable[str],
) -> list[str]:
    """The candidate carries exactly the derived cascade, byte for byte.

    ``changed_paths`` are the paths whose entry differs between the base and
    the candidate; ``admitted_paths`` the ones the replacement itself may
    change (primary, companion, derived index). Every other changed path
    must be a pinner of the cascade, and every pinner must be changed, with
    exactly the derived bytes (a whole-file comparison).
    """
    _require_enabled()
    issues = []
    expected = {item.path for item in cascade.pinners}
    others = set(changed_paths) - set(admitted_paths)
    for path in sorted(others - expected):
        issues.append(
            _cascade_issue(
                f"the candidate changes {path}, which is not in the derived pin "
                f"cascade of {cascade.primary}",
                module=path,
            )
        )
    for path in sorted(expected - others):
        issues.append(
            _cascade_issue(
                f"the candidate does not refresh {path}, which pins a changed file "
                "(the cascade is incomplete)",
                module=path,
            )
        )
    for pinner in cascade.pinners:
        if pinner.path not in others:
            continue
        raw = candidate_bytes(pinner.path)
        if raw is None or raw != pinner.after:
            issues.append(
                _cascade_issue(
                    f"the candidate bytes of {pinner.path} are not the derived pin "
                    "refresh (sha256 "
                    f"{None if raw is None else _sha256(raw)} instead of "
                    f"{pinner.after_sha256})",
                    module=pinner.path,
                )
            )
    return issues


def closure_issues(candidate_files: Mapping[str, bytes], cascade: Cascade) -> list[str]:
    """No module of the candidate tree holds a pin of a changed file that is wrong.

    In place of the blanket ``proof_import_pins`` refusal, with the switch
    on: every pin, at any nesting depth, of every changed file (the primary
    and every pinner) in every module of the candidate tree is either fresh
    (it names the file's candidate bytes) or exactly a recorded pre-existing
    stale pin. The changed files themselves must hold the derived bytes.
    """
    _require_enabled()
    tree = _Tree(candidate_files)
    issues = []
    for path, digest in sorted(cascade.changed.items()):
        raw = tree.files.get(path)
        if raw is None or _sha256(raw) != digest:
            issues.append(
                _cascade_issue(
                    f"{path} does not hold its derived bytes in the tree", module=path
                )
            )
    if issues:
        return issues
    recorded = {
        (item.importer_path, item.target_path, item.line, item.declared_hash)
        for item in cascade.stale
    }
    for target in sorted(cascade.changed):
        fresh = pin_hash(tree.files[target])
        for importer, named in sorted(tree.pinners_of(target).items()):
            try:
                exact = [
                    pin for pin in tree.exact(importer) if pin.target_path == target
                ]
            except PinCascadeError as exc:
                issues.extend(exc.issues)
                continue
            if len(exact) != len(named):
                issues.append(
                    _cascade_issue(
                        f"{importer} pins {target} outside rules[].metadata.proof.atoms",
                        module=importer,
                    )
                )
                continue
            for pin in exact:
                if pin.declared == fresh:
                    continue
                if (importer, target, pin.line, pin.declared) in recorded:
                    continue
                issues.append(
                    _cascade_issue(
                        f"{importer} line {pin.line} pins {target} with a hash that "
                        "is neither its candidate bytes nor a recorded pre-existing "
                        "stale pin",
                        module=importer,
                    )
                )
    return issues


def _pin_mismatches(
    pinner_bytes: bytes, pinner: str, files: Mapping[str, bytes]
) -> set[tuple[str, int, str]]:
    """(target path, rule index, declared hash) of every mismatching pin.

    The rule of the CI ``validate`` stage
    (``find_proof_import_hash_consistency_issues``): every proof import atom
    of ``rules[].metadata.proof`` (or ``rules[].proof``) names its target's
    exact file hash, ``sha256:local`` for the module itself. A target that is
    not in ``files`` counts as a mismatch here (CI would skip it silently).
    """
    payload = load_module(pinner_bytes, pinner)
    rules = payload.get("rules") if isinstance(payload, dict) else None
    found = set()
    for index, rule in enumerate(rules if isinstance(rules, list) else []):
        if not isinstance(rule, dict):
            continue
        metadata = rule.get("metadata")
        proof = (
            metadata.get("proof")
            if isinstance(metadata, dict) and isinstance(metadata.get("proof"), dict)
            else rule.get("proof")
        )
        atoms = proof.get("atoms") if isinstance(proof, dict) else None
        for atom in atoms if isinstance(atoms, list) else []:
            if not isinstance(atom, dict) or not isinstance(atom.get("import"), dict):
                continue
            target = str(atom["import"].get("target") or "").strip()
            declared = str(atom["import"].get("hash") or "").strip()
            target_path, _fragment = pin_target_path(target)
            if target_path is None:
                continue
            if target_path == pinner:
                expected = LOCAL_HASH
            elif target_path in files:
                expected = pin_hash(files[target_path])
            else:
                found.add((target_path, index, declared))
                continue
            if declared != expected:
                found.add((target_path, index, declared))
    return found


def pinner_validate_issues(
    pinner: str,
    *,
    candidate_files: Mapping[str, bytes],
    base_files: Mapping[str, bytes],
    cascade: Cascade,
) -> tuple[list[str], list[dict]]:
    """The CI ``validate`` pin check of one pinner after the refresh.

    After the refresh no pin of a changed file may mismatch, except a
    recorded pre-existing stale pin; a pin of an unchanged file may mismatch
    only exactly as it did on the base (an unrelated pre-existing stale pin,
    returned for the record). Anything else refuses.
    """
    _require_enabled()
    after = _pin_mismatches(candidate_files[pinner], pinner, candidate_files)
    before = _pin_mismatches(base_files[pinner], pinner, base_files)
    changed = set(cascade.changed)
    recorded = {
        (item.target_path, item.declared_hash)
        for item in cascade.stale
        if item.importer_path == pinner
    }
    issues = []
    unrelated = []
    for target_path, index, declared in sorted(after):
        if target_path in changed:
            if (target_path, declared) in recorded:
                continue
        elif (target_path, index, declared) in before:
            unrelated.append(
                {
                    "declared_hash": declared,
                    "rule_index": index,
                    "target_path": target_path,
                }
            )
            continue
        issues.append(
            _cascade_issue(
                f"{pinner}: Proof import hash mismatch for {target_path} after the "
                f"pin refresh (rule {index}, declared {declared})",
                module=pinner,
            )
        )
    return issues, unrelated


# --- The cascade record ------------------------------------------------------


_REWRITE_KEYS: Final = frozenset(
    {"line", "target", "target_path", "old_hash", "new_hash"}
)
_STALE_KEYS: Final = frozenset(
    {
        "importer_path",
        "target",
        "target_path",
        "line",
        "declared_hash",
        "base_target_hash",
    }
)
_GUARDED_KEYS: Final = frozenset(
    {"importer_path", "target_path", "whole_module", "names"}
)


def _safe_repo_path(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 512
        and value.isascii()
        and not value.startswith("/")
        and PurePosixPath(value).as_posix() == value
        and not any(part in {"", ".", ".."} for part in value.split("/"))
    )


def rewrite_shape_issues(rewrites: object, label: str) -> list[str]:
    if not isinstance(rewrites, list) or not rewrites:
        return [_cascade_issue(f"{label} rewrites is not a non-empty list")]
    issues = []
    lines = []
    for index, item in enumerate(rewrites):
        if (
            not isinstance(item, dict)
            or set(item) != _REWRITE_KEYS
            or type(item["line"]) is not int
            or item["line"] <= 0
            or not isinstance(item["target"], str)
            or not 0 < len(item["target"]) <= 600
            or not _safe_repo_path(item["target_path"])
            or not isinstance(item["old_hash"], str)
            or not isinstance(item["new_hash"], str)
            or _PIN_HASH.fullmatch(item["new_hash"]) is None
            or _PIN_HASH.fullmatch(item["old_hash"]) is None
            or item["old_hash"] == item["new_hash"]
        ):
            issues.append(_cascade_issue(f"{label} rewrites[{index}] is invalid"))
            continue
        lines.append(item["line"])
    if lines != sorted(lines):
        issues.append(_cascade_issue(f"{label} rewrites are not in line order"))
    return issues


_OWNER_ENTRY_KEYS: Final = frozenset(
    {
        "pinner_path",
        "companion_sha256",
        "superseded_manifests",
        "ignored_at_position",
        "prior_owner_class",
    }
)
_NEUTRAL_KEYS: Final = frozenset({"path", "outcome", "unrelated_stale_pins"})
_OUTCOME = re.compile(r"(?:artifact|failure):[0-9a-f]{64}")


def owner_entry(
    pinner_path: str,
    *,
    companion_sha256: str | None,
    superseded_manifests: Iterable[Mapping[str, str]],
    ignored_at_position: Iterable[Mapping[str, str]],
) -> dict:
    """One pinner's owner census as the receipt binds it."""
    superseded_manifests = list(superseded_manifests)
    return {
        "companion_sha256": companion_sha256,
        "prior_owner_class": prior_owner_class(superseded_manifests),
        "ignored_at_position": sorted(
            (
                {"path": item["path"], "sha256": item["sha256"]}
                for item in ignored_at_position
            ),
            key=lambda item: item["path"],
        ),
        "pinner_path": pinner_path,
        "superseded_manifests": sorted(
            (
                {
                    "evidence": item["evidence"],
                    "layout": item["layout"],
                    "owner_class": item["owner_class"],
                    "path": item["path"],
                    "sha256": item["sha256"],
                }
                for item in superseded_manifests
            ),
            key=lambda item: item["path"],
        ),
    }


def cascade_record(
    cascade: Cascade,
    guarded: Sequence[Guarded],
    *,
    owners: Sequence[Mapping],
    neutral: Sequence[Mapping],
    engine_gate: Mapping,
) -> dict:
    """The receipt's ``pin_cascade`` field.

    The derived pinners, the pre-existing stale pins, what the semantic guard
    compared, each pinner's superseded owner census, and each pinner's
    compiled outcome, identical with and without the refresh.
    """
    return {
        "guarded": sorted(
            (item.record() for item in guarded),
            key=lambda item: (item["importer_path"], item["target_path"]),
        ),
        "neutral": sorted(
            (dict(item) for item in neutral), key=lambda item: item["path"]
        ),
        "owners": sorted(
            (dict(item) for item in owners), key=lambda item: item["pinner_path"]
        ),
        "engine_gate": json.loads(json.dumps(engine_gate)),
        "pinners": cascade.pinner_records(),
        "preexisting_stale": cascade.stale_records(),
        "schema": CASCADE_SCHEMA,
    }


_RECORD_KEYS: Final = frozenset(
    {
        "schema",
        "pinners",
        "preexisting_stale",
        "guarded",
        "owners",
        "neutral",
        "engine_gate",
    }
)
_ENGINE_GATE_KEYS: Final = frozenset(
    {"validation_engine_commit", "stub_steps", "environment", "importers"}
)
_ENGINE_ROW_KEYS: Final = frozenset(
    {"path", "candidate_sha256", "base_stub_sha256", "identical"}
)
STUB_STEPS: Final = frozenset({STUB_STEP_VALUES, STUB_STEP_PLURAL})


def engine_gate_record(engine: Mapping, commit: str) -> dict:
    """The signed form of an engine gate result (no timings)."""
    return {
        "environment": sorted(
            (
                {"path": item["path"], "steps": list(item["steps"])}
                for item in engine["environment"]
            ),
            key=lambda item: item["path"],
        ),
        "importers": sorted(
            (
                {key: row[key] for key in sorted(_ENGINE_ROW_KEYS)}
                for row in engine["importers"]
            ),
            key=lambda item: item["path"],
        ),
        "stub_steps": list(engine["stub_steps"]),
        "validation_engine_commit": commit,
    }


def engine_gate_record_issues(
    record: object, label: str, importers: set[str]
) -> list[str]:
    """The engine gate record: exact shape, every importer present and equal."""
    if not isinstance(record, dict) or set(record) != _ENGINE_GATE_KEYS:
        return [_cascade_issue(f"{label} pin_cascade engine_gate is not exact")]
    issues = []
    if not isinstance(record["validation_engine_commit"], str) or not _SHA1.fullmatch(
        record["validation_engine_commit"]
    ):
        issues.append(_cascade_issue(f"{label} engine_gate commit is invalid"))
    steps = record["stub_steps"]
    if not isinstance(steps, list) or not set(steps) <= STUB_STEPS:
        issues.append(_cascade_issue(f"{label} engine_gate stub_steps are invalid"))
    environment = record["environment"]
    if not isinstance(environment, list) or not all(
        isinstance(item, dict)
        and set(item) == {"path", "steps"}
        and _safe_repo_path(item["path"])
        and isinstance(item["steps"], list)
        and item["steps"]
        and set(item["steps"]) <= STUB_STEPS
        for item in environment
    ):
        issues.append(_cascade_issue(f"{label} engine_gate environment is invalid"))
    rows = record["importers"]
    if not isinstance(rows, list) or not all(
        isinstance(row, dict)
        and set(row) == _ENGINE_ROW_KEYS
        and _safe_repo_path(row["path"])
        and isinstance(row["candidate_sha256"], str)
        and _SHA256.fullmatch(row["candidate_sha256"]) is not None
        and row["identical"] is True
        and row["base_stub_sha256"] == row["candidate_sha256"]
        for row in rows
    ):
        issues.append(
            _cascade_issue(f"{label} engine_gate does not show every importer equal")
        )
    elif {row["path"] for row in rows} != importers:
        issues.append(
            _cascade_issue(f"{label} engine_gate does not cover exactly the importers")
        )
    return issues


def _pinners_shape_issues(pinners: object, label: str) -> tuple[list[str], list[str]]:
    if not isinstance(pinners, list) or not pinners:
        return [
            _cascade_issue(f"{label} pin_cascade pinners is not a non-empty list")
        ], []
    issues = []
    paths = []
    for index, item in enumerate(pinners):
        if (
            not isinstance(item, dict)
            or set(item)
            != {"path", "level", "before_sha256", "after_sha256", "rewrites"}
            or not _safe_repo_path(item["path"])
            or not is_module_path(item["path"])
            or type(item["level"]) is not int
            or item["level"] < 1
            or not isinstance(item["before_sha256"], str)
            or _SHA256.fullmatch(item["before_sha256"]) is None
            or not isinstance(item["after_sha256"], str)
            or _SHA256.fullmatch(item["after_sha256"]) is None
            or item["before_sha256"] == item["after_sha256"]
        ):
            issues.append(
                _cascade_issue(f"{label} pin_cascade pinners[{index}] is invalid")
            )
            continue
        issues.extend(
            rewrite_shape_issues(item["rewrites"], f"{label} pinner {item['path']}")
        )
        paths.append(item["path"])
    if paths != sorted(set(paths)):
        issues.append(
            _cascade_issue(f"{label} pin_cascade pinners are not sorted and distinct")
        )
    return issues, paths


def _owners_shape_issues(
    owners: object, label: str, pinner_paths: list[str]
) -> list[str]:
    from .reviewed_replacement_receipt import LAYOUTS, owner_layout_paths

    if not isinstance(owners, list):
        return [_cascade_issue(f"{label} pin_cascade owners is not a list")]
    issues = []
    seen = []
    for index, item in enumerate(owners):
        if not isinstance(item, dict) or set(item) != _OWNER_ENTRY_KEYS:
            issues.append(
                _cascade_issue(f"{label} pin_cascade owners[{index}] is invalid")
            )
            continue
        try:
            layouts = owner_layout_paths(item["pinner_path"])
        except (ValueError, TypeError):
            issues.append(
                _cascade_issue(f"{label} pin_cascade owners[{index}] names no module")
            )
            continue
        seen.append(item["pinner_path"])
        companion = item["companion_sha256"]
        if companion is not None and (
            not isinstance(companion, str) or _SHA256.fullmatch(companion) is None
        ):
            issues.append(
                _cascade_issue(
                    f"{label} pin_cascade owners[{index}] companion is invalid"
                )
            )
        superseded = item["superseded_manifests"]
        if (
            not isinstance(superseded, list)
            or not all(
                isinstance(owner, dict)
                and set(owner) == _SUPERSEDED_KEYS
                and owner["path"] in layouts
                and owner["layout"] == LAYOUTS[layouts.index(owner["path"])]
                and isinstance(owner["sha256"], str)
                and _SHA256.fullmatch(owner["sha256"]) is not None
                and isinstance(owner["evidence"], str)
                and _EVIDENCE.fullmatch(owner["evidence"]) is not None
                and owner["owner_class"] in OWNER_CLASSES
                for owner in superseded
            )
            or item["prior_owner_class"] != prior_owner_class(superseded)
        ):
            issues.append(
                _cascade_issue(
                    f"{label} pin_cascade owners[{index}] superseded is invalid"
                )
            )
            continue
        ignored = item["ignored_at_position"]
        if not isinstance(ignored, list) or not all(
            isinstance(entry, dict)
            and set(entry) == {"path", "sha256"}
            and entry["path"] in layouts[1:]
            and isinstance(entry["sha256"], str)
            and _SHA256.fullmatch(entry["sha256"]) is not None
            for entry in ignored
        ):
            issues.append(
                _cascade_issue(
                    f"{label} pin_cascade owners[{index}] ignored is invalid"
                )
            )
            continue
        superseded_paths = [owner["path"] for owner in superseded]
        ignored_paths = [entry["path"] for entry in ignored]
        if (
            superseded_paths != sorted(set(superseded_paths))
            or ignored_paths != sorted(set(ignored_paths))
            or set(superseded_paths) & set(ignored_paths)
            or layouts[0] in ignored_paths
        ):
            issues.append(
                _cascade_issue(
                    f"{label} pin_cascade owners[{index}] census is not exact"
                )
            )
    if seen != pinner_paths:
        issues.append(
            _cascade_issue(
                f"{label} pin_cascade owners do not name exactly the pinners"
            )
        )
    # One transaction writes each pinner's canonical owner and deletes its
    # other superseded owners: no path may be deleted twice, both written and
    # deleted, or written or deleted while another pinner expects it unchanged.
    writes: list[str] = []
    deletes: list[str] = []
    keeps: set[str] = set()
    for item in owners:
        if not isinstance(item, dict) or not isinstance(item.get("pinner_path"), str):
            continue
        try:
            canonical = owner_layout_paths(item["pinner_path"])[0]
        except ValueError:
            continue
        writes.append(canonical)
        for owner in item.get("superseded_manifests") or []:
            if isinstance(owner, dict) and owner.get("path") != canonical:
                deletes.append(owner.get("path"))
        for entry in item.get("ignored_at_position") or []:
            if isinstance(entry, dict):
                keeps.add(entry.get("path"))
    if (
        len(set(writes)) != len(writes)
        or len(set(deletes)) != len(deletes)
        or set(writes) & set(deletes)
        or keeps & (set(writes) | set(deletes))
    ):
        issues.append(
            _cascade_issue(f"{label} pin_cascade owner paths overlap between pinners")
        )
    return issues


def cascade_record_issues(record: object, label: str) -> list[str]:
    """The exact shape of the receipt's ``pin_cascade`` (no tree needed)."""
    if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
        return [_cascade_issue(f"{label} pin_cascade does not have the exact fields")]
    issues = []
    if record["schema"] != CASCADE_SCHEMA:
        issues.append(
            _cascade_issue(f"{label} pin_cascade schema is not {CASCADE_SCHEMA}")
        )
    pinner_issues, paths = _pinners_shape_issues(record["pinners"], label)
    issues.extend(pinner_issues)
    issues.extend(_owners_shape_issues(record["owners"], label, paths))
    stale = record["preexisting_stale"]
    if not isinstance(stale, list) or not all(
        isinstance(item, dict)
        and set(item) == _STALE_KEYS
        and _safe_repo_path(item["importer_path"])
        and _safe_repo_path(item["target_path"])
        and isinstance(item["target"], str)
        and type(item["line"]) is int
        and item["line"] > 0
        and isinstance(item["declared_hash"], str)
        and len(item["declared_hash"]) <= 200
        and isinstance(item["base_target_hash"], str)
        and _PIN_HASH.fullmatch(item["base_target_hash"]) is not None
        and item["declared_hash"] != item["base_target_hash"]
        for item in stale
    ):
        issues.append(
            _cascade_issue(f"{label} pin_cascade preexisting_stale is invalid")
        )
    guarded = record["guarded"]
    if not isinstance(guarded, list) or not all(
        isinstance(item, dict)
        and set(item) == _GUARDED_KEYS
        and _safe_repo_path(item["importer_path"])
        and _safe_repo_path(item["target_path"])
        and isinstance(item["whole_module"], bool)
        and isinstance(item["names"], list)
        and item["names"] == sorted(set(item["names"]))
        and all(isinstance(name, str) for name in item["names"])
        for item in guarded
    ):
        issues.append(_cascade_issue(f"{label} pin_cascade guarded is invalid"))
    issues.extend(
        engine_gate_record_issues(
            record["engine_gate"],
            label,
            {
                item.get("importer_path")
                for item in record["guarded"]
                if isinstance(record["guarded"], list) and isinstance(item, dict)
            },
        )
    )
    neutral = record["neutral"]
    if (
        not isinstance(neutral, list)
        or not all(
            isinstance(item, dict)
            and set(item) == _NEUTRAL_KEYS
            and isinstance(item["outcome"], str)
            and _OUTCOME.fullmatch(item["outcome"]) is not None
            and type(item["unrelated_stale_pins"]) is int
            and item["unrelated_stale_pins"] >= 0
            for item in neutral
        )
        or [item["path"] for item in neutral] != paths
    ):
        issues.append(
            _cascade_issue(
                f"{label} pin_cascade neutral does not cover exactly the pinners"
            )
        )
    return issues


def rewrite_target_issues(
    record: Mapping, label: str, *, primary: str, old_sha256: str, new_sha256: str
) -> list[str]:
    """Each recorded rewrite moves a pin from its target's old to its new bytes.

    The target is the primary or another listed pinner, the old hash is that
    file's digest before the replacement and the new hash its digest after
    it, all from the receipt itself. The replay proves only that the pinner's
    bytes hold the recorded hashes; this proves that those hashes are the
    ones of the files they pin. A pin that was already stale on the base is
    not a rewrite (``preexisting_stale``): its record must name a changed file
    and that file's old hash.
    ``record`` passed ``cascade_record_issues``; no tree is read, so every
    reader of a receipt runs it (``reviewed_replacement_receipt``).
    """
    digests = {primary: (old_sha256, new_sha256)}
    digests.update(
        {
            item["path"]: (item["before_sha256"], item["after_sha256"])
            for item in record["pinners"]
        }
    )
    issues = []
    for pinner in record["pinners"]:
        for item in pinner["rewrites"]:
            where = f"{label} pinner {pinner['path']} line {item['line']}"
            target = item["target_path"]
            if target not in digests:
                issues.append(
                    _cascade_issue(
                        f"{where} rewrites a pin of {target}, which the "
                        "replacement does not change",
                        module=pinner["path"],
                    )
                )
                continue
            before, after = digests[target]
            for key, digest, word in (
                ("old_hash", before, "old"),
                ("new_hash", after, "new"),
            ):
                if item[key] != _digest_pin(digest):
                    issues.append(
                        _cascade_issue(
                            f"{where} {word} hash is not the hash of the {word} "
                            f"bytes of {target}",
                            module=pinner["path"],
                        )
                    )
    for item in record["preexisting_stale"]:
        old, _new = digests.get(item["target_path"], (None, None))
        if old is None or item["base_target_hash"] != _digest_pin(old):
            issues.append(
                _cascade_issue(
                    f"{label} preexisting_stale {item['importer_path']} line "
                    f"{item['line']} does not name a changed module with the hash "
                    "of its old bytes",
                    module=item["importer_path"],
                )
            )
    return issues


def unrefreshed_pin_issues(
    record: Mapping,
    *,
    primary: str,
    old_sha256: str,
    listing: bytes,
    read_head: ReadBytes,
) -> list[str]:
    """No module of the head still pins the old bytes of a changed module.

    A receipt can name one pin of a pinner and omit a second one, or omit a
    whole pinner. The named bytes then replay, and the omitted pin lands
    stale. ``listing`` names every file of the candidate's tree. Each listed
    pinner is scanned, and each other module whose bytes hold an old digest.
    Only a pin counts, by its own target and in every form that the lane's
    rule knows (``_import_mappings``, not the exact scanner, which reads only
    atoms of kind ``import``): not a comment, and not a fresh pin of another
    module with equal bytes. A pin that was stale on the base holds another
    hash, so it does not count here.
    """
    changed = {primary: old_sha256}
    changed.update({item["path"]: item["before_sha256"] for item in record["pinners"]})
    pinners = set(changed) - {primary}
    digests = tuple(digest.encode() for digest in changed.values())
    issues = []
    for entry in listing.split(b"\0"):
        path = entry.partition(b"\t")[2].decode("utf-8", "surrogateescape")
        if not is_module_path(path):
            continue
        raw, read_issues = read_head(path)
        issues.extend(read_issues)
        if raw is None:
            if not read_issues:
                issues.append(_cascade_issue(f"cannot read {path}", module=path))
            continue
        if path not in pinners and not any(digest in raw for digest in digests):
            continue
        imports = list(_import_mappings(load_module(raw, path)))
        issues.extend(
            _cascade_issue(f"{path} still pins the old bytes of {target}", module=path)
            for target, digest in changed.items()
            if any(
                _names_target(item["target"], target)
                and digest in str(item.get("hash"))
                for item in imports
            )
        )
    return issues


def record_matches(record: Mapping, cascade: Cascade) -> bool:
    """Whether recorded pinners equal the derived ones, field for field."""
    return list(record.get("pinners") or []) == cascade.pinner_records()


# --- The pin-refresh binding (one signed manifest per pinner) -----------------


_REFRESH_KEYS: Final = frozenset(
    {
        "schema",
        "repository",
        "pr",
        "base_commit",
        "candidate_commit",
        "replacement_path",
        "replacement_receipt_path",
        "pinner_path",
        "level",
        "before_sha256",
        "after_sha256",
        "companion_sha256",
        "rewrites",
        "superseded_manifests",
        "ignored_at_position",
        "prior_owner_class",
        "validator",
    }
)
_SUPERSEDED_KEYS: Final = frozenset(
    {"path", "sha256", "layout", "evidence", "owner_class"}
)


def build_pin_refresh_binding(
    *,
    repository: str,
    pr: int,
    base_commit: str,
    candidate_commit: str,
    replacement_path: str,
    pinner: Mapping,
    companion_sha256: str | None,
    superseded_manifests: Iterable[Mapping[str, str]],
    ignored_at_position: Iterable[Mapping[str, str]],
    axiom_encode_version: str,
    axiom_encode_commit: str,
) -> dict:
    """The ``reviewed_replacement_pin_refresh`` field of one pinner's manifest."""
    _require_enabled()
    superseded_manifests = list(superseded_manifests)
    from .reviewed_replacement_receipt import owner_layout_paths

    binding = {
        "schema": PIN_REFRESH_SCHEMA,
        "repository": repository,
        "pr": pr,
        "base_commit": base_commit,
        "candidate_commit": candidate_commit,
        "replacement_path": replacement_path,
        "replacement_receipt_path": owner_layout_paths(replacement_path)[0],
        "pinner_path": pinner["path"],
        "level": pinner["level"],
        "before_sha256": pinner["before_sha256"],
        "after_sha256": pinner["after_sha256"],
        "companion_sha256": companion_sha256,
        "rewrites": [dict(item) for item in pinner["rewrites"]],
        "superseded_manifests": sorted(
            (dict(item) for item in superseded_manifests), key=lambda item: item["path"]
        ),
        "prior_owner_class": prior_owner_class(list(superseded_manifests)),
        "ignored_at_position": sorted(
            (
                {"path": item["path"], "sha256": item["sha256"]}
                for item in ignored_at_position
            ),
            key=lambda item: item["path"],
        ),
        "validator": {
            "axiom_encode_version": axiom_encode_version,
            "axiom_encode_commit": axiom_encode_commit,
        },
    }
    problems = pin_refresh_shape_issues(binding)
    if problems:
        raise PinCascadeError(problems)
    return binding


def pin_refresh_shape_issues(binding: object) -> list[str]:
    """The exact shape of one pin-refresh binding."""
    from .reviewed_replacement_receipt import LAYOUTS, owner_layout_paths

    if not isinstance(binding, dict) or set(binding) != _REFRESH_KEYS:
        return [
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "does not have the exact fields"
            )
        ]
    issues = []
    if binding["schema"] != PIN_REFRESH_SCHEMA:
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh",
                f"schema is not {PIN_REFRESH_SCHEMA}",
            )
        )
    if not isinstance(binding["repository"], str) or not _REPOSITORY.fullmatch(
        binding["repository"]
    ):
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh",
                "repository is not a RuleSpec repository",
            )
        )
    if type(binding["pr"]) is not int or binding["pr"] <= 0:
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "pr is not a positive number"
            )
        )
    for key in ("base_commit", "candidate_commit"):
        if not isinstance(binding[key], str) or not _SHA1.fullmatch(binding[key]):
            issues.append(
                _refresh_issue(
                    "reviewed_replacement_pin_refresh", f"{key} is not an exact commit"
                )
            )
    try:
        receipt_path = owner_layout_paths(binding["replacement_path"])[0]
        layouts = owner_layout_paths(binding["pinner_path"])
    except (ValueError, TypeError):
        return issues + [
            _refresh_issue(
                "reviewed_replacement_pin_refresh",
                "replacement_path or pinner_path is not a module path",
            )
        ]
    if binding["replacement_receipt_path"] != receipt_path:
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh",
                "replacement_receipt_path is not the receipt's owner path",
            )
        )
    if binding["pinner_path"] == binding["replacement_path"] or not is_module_path(
        binding["pinner_path"]
    ):
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "pinner_path is not another module"
            )
        )
    if type(binding["level"]) is not int or binding["level"] < 1:
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "level is not a positive number"
            )
        )
    for key in ("before_sha256", "after_sha256"):
        if not isinstance(binding[key], str) or not _SHA256.fullmatch(binding[key]):
            issues.append(
                _refresh_issue("reviewed_replacement_pin_refresh", f"{key} is invalid")
            )
    if binding["before_sha256"] == binding["after_sha256"]:
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "does not change the pinner bytes"
            )
        )
    if binding["companion_sha256"] is not None and (
        not isinstance(binding["companion_sha256"], str)
        or not _SHA256.fullmatch(binding["companion_sha256"])
    ):
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "companion_sha256 is invalid"
            )
        )
    issues.extend(
        ValidationIssue(str(item), check=CHECK_PIN_REFRESH)
        for item in rewrite_shape_issues(
            binding["rewrites"], "reviewed_replacement_pin_refresh"
        )
    )
    owners = binding["superseded_manifests"]
    owner_paths = []
    if not isinstance(owners, list):
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "superseded_manifests is not a list"
            )
        )
    else:
        for index, owner in enumerate(owners):
            if (
                not isinstance(owner, dict)
                or set(owner) != _SUPERSEDED_KEYS
                or owner["path"] not in layouts
                or owner["layout"] != LAYOUTS[layouts.index(owner["path"])]
                or not isinstance(owner["sha256"], str)
                or not _SHA256.fullmatch(owner["sha256"])
                or not isinstance(owner["evidence"], str)
                or not _EVIDENCE.fullmatch(owner["evidence"])
                or owner["owner_class"] not in OWNER_CLASSES
            ):
                issues.append(
                    _refresh_issue(
                        "reviewed_replacement_pin_refresh",
                        f"superseded_manifests[{index}] is invalid",
                    )
                )
                continue
            owner_paths.append(owner["path"])
        if owner_paths != sorted(set(owner_paths)):
            issues.append(
                _refresh_issue(
                    "reviewed_replacement_pin_refresh",
                    "superseded_manifests are not sorted and distinct",
                )
            )
    ignored = binding["ignored_at_position"]
    ignored_paths = []
    if not isinstance(ignored, list) or not all(
        isinstance(item, dict)
        and set(item) == {"path", "sha256"}
        and item["path"] in layouts[1:]
        and isinstance(item["sha256"], str)
        and _SHA256.fullmatch(item["sha256"])
        for item in ignored
    ):
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh", "ignored_at_position is invalid"
            )
        )
    else:
        ignored_paths = [item["path"] for item in ignored]
        if ignored_paths != sorted(set(ignored_paths)) or set(ignored_paths) & set(
            owner_paths
        ):
            issues.append(
                _refresh_issue(
                    "reviewed_replacement_pin_refresh",
                    "ignored_at_position is not sorted, distinct and disjoint",
                )
            )
    if isinstance(owners, list) and binding["prior_owner_class"] != prior_owner_class(
        [owner for owner in owners if isinstance(owner, dict)]
    ):
        issues.append(
            _refresh_issue(
                "reviewed_replacement_pin_refresh",
                "prior_owner_class does not follow from the superseded owners",
            )
        )
    validator = binding["validator"]
    if (
        not isinstance(validator, dict)
        or set(validator) != {"axiom_encode_version", "axiom_encode_commit"}
        or not isinstance(validator["axiom_encode_version"], str)
        or not validator["axiom_encode_version"]
        or not isinstance(validator["axiom_encode_commit"], str)
        or not _SHA1.fullmatch(validator["axiom_encode_commit"])
    ):
        issues.append(
            _refresh_issue("reviewed_replacement_pin_refresh", "validator is invalid")
        )
    return issues


def replay_pin_refresh(before: bytes, rewrites: Sequence[Mapping]) -> bytes:
    """The pinner bytes after its recorded rewrites, rebuilt from its base bytes.

    Each recorded rewrite must name, at its line, exactly one exact-scanner
    pin with its target and old hash; only that hash span is replaced. Any
    mismatch refuses.
    """
    from .proof_hash_migration import _render_scalar

    pins = _exact_pins(before, "pinner")
    text = before.decode("utf-8")
    used = set()
    spans = []
    for item in rewrites:
        matches = [
            pin
            for pin in pins
            if pin.line == item["line"]
            and pin.target == item["target"]
            and pin.target_path == item["target_path"]
            and pin.declared == item["old_hash"]
        ]
        if len(matches) != 1 or matches[0].start in used:
            raise PinCascadeError(
                [
                    ValidationIssue(
                        f"rewrite at line {item['line']} does not name exactly one "
                        "base pin",
                        check=CHECK_PIN_REFRESH,
                    )
                ]
            )
        used.add(matches[0].start)
        spans.append((matches[0], item["new_hash"]))
    for pin, new_hash in sorted(spans, key=lambda pair: pair[0].start, reverse=True):
        text = text[: pin.start] + _render_scalar(new_hash, pin.style) + text[pin.end :]
    return text.encode("utf-8")


ReadBytes = Callable[[str], "tuple[bytes | None, list[str]]"]


def pin_refresh_issues(
    payload: Mapping[str, object],
    *,
    manifest_label: str,
    manifest_path: str,
    read_head: ReadBytes,
    read_recorded_base: Callable[[str, str], "tuple[bytes | None, list[str]]"],
) -> list[str]:
    """Every persistent check of one pin-refresh manifest.

    The binding is exact; the manifest sits at the pinner's canonical owner
    path; its applied files are the pinner (new digest) and its companion
    when it has one; and the base pinner bytes, read at the recorded base
    commit, replay through the rewrites to the signed digest, which the head
    pinner still has. Self-contained: it reads no other manifest, so a later
    reviewed change of the replaced module does not orphan it. The
    transaction's coherence with its receipt is an installation check
    (``pin_refresh_receipt_issues``).
    """
    _require_readers()
    from .reviewed_replacement_receipt import owner_layout_paths

    binding = payload.get(PIN_REFRESH_FIELD)
    issues = [
        ValidationIssue(f"{manifest_label} {item}", check=CHECK_PIN_REFRESH)
        for item in pin_refresh_shape_issues(binding)
    ]
    if issues:
        return issues
    assert isinstance(binding, dict)
    pinner = binding["pinner_path"]
    if payload.get("tool") != PIN_REFRESH_TOOL:
        issues.append(_refresh_issue(manifest_label, "pin refresh is on another tool"))
    if manifest_path != owner_layout_paths(pinner)[0]:
        issues.append(
            _refresh_issue(
                manifest_label,
                f"pin refresh is not at the canonical owner path of {pinner}",
            )
        )
    expected = {pinner: binding["after_sha256"]}
    if binding["companion_sha256"] is not None:
        expected[companion_of(pinner)] = binding["companion_sha256"]
    applied = payload.get("applied_files")
    found = (
        {
            item.get("path"): item.get("sha256")
            for item in applied
            if isinstance(item, dict) and set(item) == {"path", "sha256"}
        }
        if isinstance(applied, list)
        else None
    )
    if found is None or len(found) != len(applied) or found != expected:
        issues.append(
            _refresh_issue(
                manifest_label,
                "pin refresh applied files are not the pinner and its companion",
            )
        )
    git = payload.get("axiom_encode_git")
    validator = binding["validator"]
    if (
        payload.get("axiom_encode_version") != validator["axiom_encode_version"]
        or not isinstance(git, dict)
        or git.get("commit") != validator["axiom_encode_commit"]
    ):
        issues.append(
            _refresh_issue(
                manifest_label, "pin refresh validator differs from the signing encoder"
            )
        )
    before, faults = read_recorded_base(binding["base_commit"], pinner)
    issues.extend(_refresh_issue(manifest_label, fault) for fault in faults)
    if not faults:
        if before is None or _sha256(before) != binding["before_sha256"]:
            issues.append(
                _refresh_issue(
                    manifest_label,
                    f"{pinner} at the recorded base is not the bound before bytes",
                )
            )
        else:
            try:
                replayed = replay_pin_refresh(before, binding["rewrites"])
            except PinCascadeError as exc:
                issues.extend(
                    _refresh_issue(manifest_label, str(item)) for item in exc.issues
                )
            else:
                if _sha256(replayed) != binding["after_sha256"]:
                    issues.append(
                        _refresh_issue(
                            manifest_label,
                            f"{pinner} base bytes and rewrites do not replay to the signed digest",
                        )
                    )
    head, faults = read_head(pinner)
    issues.extend(_refresh_issue(manifest_label, fault) for fault in faults)
    if not faults and (head is None or _sha256(head) != binding["after_sha256"]):
        issues.append(
            _refresh_issue(
                manifest_label, f"{pinner} differs from its signed pin refresh"
            )
        )
    return issues


def pin_refresh_receipt_issues(
    binding: Mapping,
    *,
    manifest_label: str,
    read_receipt_binding: Callable[[str], "Mapping | None"],
) -> list[str]:
    """At installation: the receipt of the same transaction lists this pinner.

    The ``reviewed_replacement`` binding at the bound receipt path names the
    same repository, PR, base, candidate and replaced path, and its
    ``pin_cascade`` lists this pinner with the same level, digests and
    rewrites.
    """
    _require_readers()
    pinner = binding["pinner_path"]
    issues: list[str] = []
    receipt = read_receipt_binding(binding["replacement_receipt_path"])
    listed = None
    if isinstance(receipt, dict):
        cascade = receipt.get("pin_cascade")
        if (
            receipt.get("rulespec_path") == binding["replacement_path"]
            and receipt.get("base_commit") == binding["base_commit"]
            and receipt.get("candidate_commit") == binding["candidate_commit"]
            and receipt.get("repository") == binding["repository"]
            and receipt.get("pr") == binding["pr"]
            and isinstance(cascade, dict)
        ):
            listed = next(
                (
                    item
                    for item in cascade.get("pinners") or []
                    if isinstance(item, dict) and item.get("path") == pinner
                ),
                None,
            )
    if listed is None or listed != {
        "path": pinner,
        "level": binding["level"],
        "before_sha256": binding["before_sha256"],
        "after_sha256": binding["after_sha256"],
        "rewrites": binding["rewrites"],
    }:
        issues.append(
            _refresh_issue(
                manifest_label,
                "pin refresh is not listed, with the same digests and rewrites, in "
                f"the replacement receipt at {binding['replacement_receipt_path']}",
            )
        )
    return issues


def pin_refresh_base_issues(
    binding: Mapping, *, manifest_label: str, read_base: ReadBytes
) -> list[str]:
    """At installation: the pinner's owner census at the base is the bound one."""
    _require_readers()
    from .reviewed_replacement_receipt import owner_layout_paths

    recorded = {
        item["path"]: item["sha256"]
        for item in [*binding["superseded_manifests"], *binding["ignored_at_position"]]
    }
    census = {}
    issues = []
    for path in owner_layout_paths(binding["pinner_path"]):
        raw, faults = read_base(path)
        issues.extend(
            ValidationIssue(f"{manifest_label} {fault}", check=CHECK_PIN_REFRESH)
            for fault in faults
        )
        if raw is not None:
            census[path] = _sha256(raw)
            for owner in binding["superseded_manifests"]:
                if owner["path"] == path and owner["owner_class"] != owner_class(raw):
                    issues.append(
                        ValidationIssue(
                            f"{manifest_label} pin refresh records owner class "
                            f"{owner['owner_class']} for {path}, whose base bytes "
                            f"are {owner_class(raw)}",
                            check=CHECK_PIN_REFRESH,
                        )
                    )
    if census != recorded:
        issues.append(
            ValidationIssue(
                f"{manifest_label} pin refresh superseded owners differ from the "
                "base census of its pinner",
                check=CHECK_PIN_REFRESH,
            )
        )
    return issues


def pin_refresh_persistent_issues(
    binding: Mapping, *, manifest_label: str, manifest_path: str, read_head: ReadBytes
) -> list[str]:
    """No owner layout other than the pin refresh's names the pinner."""
    _require_readers()
    from .reviewed_replacement_receipt import covers_pair, owner_layout_paths

    pinner = binding["pinner_path"]
    ignored = {item["path"] for item in binding["ignored_at_position"]}
    issues = []
    for path in owner_layout_paths(pinner):
        if path == manifest_path:
            continue
        raw, faults = read_head(path)
        issues.extend(
            ValidationIssue(f"{manifest_label} {fault}", check=CHECK_PIN_REFRESH)
            for fault in faults
        )
        if raw is None:
            continue
        if (
            path not in ignored
            or covers_pair(raw, path=path, primary=pinner) is not False
        ):
            issues.append(
                ValidationIssue(
                    f"{manifest_label} pin refresh leaves owner {path} of {pinner} "
                    "in the head",
                    check=CHECK_PIN_REFRESH,
                )
            )
    return issues


def install_paths(record: Mapping | None) -> frozenset[str]:
    """The owner paths a cascade writes (canonical) or deletes (superseded).

    Read from the receipt's ``pin_cascade`` owner census, one entry per
    pinner: its canonical owner path and every superseded owner path.
    """
    if not isinstance(record, Mapping):
        return frozenset()
    from .reviewed_replacement_receipt import owner_layout_paths

    paths = set()
    for item in record.get("owners") or []:
        paths.add(owner_layout_paths(item["pinner_path"])[0])
        paths.update(owner["path"] for owner in item["superseded_manifests"])
    return frozenset(paths)


def superseded_claims(
    payload: Mapping[str, object], replacement_bases: Mapping[str, tuple]
) -> list[str]:
    """Base owners of a pinner that this pin-refresh manifest supersedes."""
    _require_readers()
    if payload.get("tool") != PIN_REFRESH_TOOL:
        return []
    binding = payload.get(PIN_REFRESH_FIELD)
    if pin_refresh_shape_issues(binding):
        return []
    assert isinstance(binding, dict)
    claimed = []
    for owner in binding["superseded_manifests"]:
        base = replacement_bases.get(owner["path"])
        if base and base[0] == owner["sha256"]:
            claimed.append(owner["path"])
    return claimed


# --- Publication of a signed replacement --------------------------------------
#
# The hosted run signs, commits and pushes what the writer installed. These
# functions say which paths that may be, from the signed receipt alone, and
# refuse a checkout that differs from it in one path or one byte. They read
# through the caller's readers and hold no rule of their own: the shape, the
# replay, the owner census and the read sets are the ones the guard uses. A
# receipt without a pin cascade takes the same check, with no pinner.

ADDED: Final = "A"
MODIFIED: Final = "M"
DELETED: Final = "D"
_STATUS_WORDS: Final = {ADDED: "added", MODIFIED: "changed", DELETED: "deleted"}
# The part of a receipt without ``pin_cascade`` that publication reads.
_NO_CASCADE: Final[Mapping] = {"owners": (), "pinners": ()}


@dataclass(frozen=True)
class Publication:
    """The exact change set of one signed replacement, by path.

    ``installed`` is what the signing run changes on the reviewed candidate:
    owner manifests only. ``candidate`` is what the reviewed candidate changes
    on its base: the primary, its companion and the refreshed pinners. Each
    maps a path to ``A``, ``M`` or ``D``. ``owners`` maps each refreshed
    pinner to the canonical owner manifest that this publication writes.
    """

    receipt_path: str
    installed: Mapping[str, str]
    candidate: Mapping[str, str]
    owners: Mapping[str, str]

    @property
    def deleted(self) -> tuple[str, ...]:
        return tuple(
            sorted(path for path, how in self.installed.items() if how == DELETED)
        )


def belongs_to_replacement(payload: Mapping[str, object]) -> bool:
    """Whether a changed manifest is a replacement receipt or a pin refresh.

    Not gated: publication asks it with the switches off too, so that such a
    manifest is refused by ``verify_publication`` and never takes the path of
    an ordinary promotion.
    """
    from .reviewed_replacement_receipt import BINDING_FIELD

    return (
        payload.get("tool") == PIN_REFRESH_TOOL
        or PIN_REFRESH_FIELD in payload
        or BINDING_FIELD in payload
    )


def publication_set(binding: Mapping[str, object]) -> Publication:
    """The exact paths that the receipt ``binding`` lets a publication change.

    ``binding`` already passed ``reviewed_replacement_receipt.binding_issues``.
    A receipt without ``pin_cascade`` names the owners of its primary only.
    Refuses a receipt whose modules (the primary and the pinners) write,
    delete or keep the same owner path twice.
    """
    _require_enabled()
    from . import reviewed_replacement_receipt as receipt

    record = binding.get("pin_cascade", _NO_CASCADE)
    if not isinstance(record, Mapping):
        raise PinCascadeError([_cascade_issue("the receipt holds no pin cascade")])
    primary = str(binding["rulespec_path"])
    predecessor = binding["predecessor"]
    assert isinstance(predecessor, Mapping)
    installed: dict[str, str] = {}
    kept: set[str] = set()
    for module, census in [(primary, predecessor)] + [
        (item["pinner_path"], item) for item in record["owners"]
    ]:
        canonical = receipt.owner_layout_paths(module)[0]
        superseded = {item["path"] for item in census["superseded_manifests"]}
        paths = {canonical: MODIFIED if canonical in superseded else ADDED}
        paths.update({path: DELETED for path in superseded - {canonical}})
        if paths.keys() & installed.keys():
            raise PinCascadeError(
                [
                    _cascade_issue(
                        f"the receipt names an owner path of {module} for two modules",
                        module=module,
                    )
                ]
            )
        installed.update(paths)
        kept.update(item["path"] for item in census["ignored_at_position"])
    if kept & installed.keys() or installed.keys() != receipt.install_paths(binding):
        raise PinCascadeError(
            [_cascade_issue("the receipt's owner paths contradict each other")]
        )
    new = binding["candidate"]
    assert isinstance(new, Mapping)
    candidate = {primary: MODIFIED}
    old_companion = predecessor["companion_sha256"]
    if old_companion != new["companion_sha256"]:
        candidate[receipt.companion_path(primary)] = (
            ADDED if old_companion is None else MODIFIED
        )
    candidate.update({item["path"]: MODIFIED for item in record["pinners"]})
    return Publication(
        receipt_path=receipt.owner_layout_paths(primary)[0],
        installed=installed,
        candidate=candidate,
        owners={
            item["pinner_path"]: receipt.owner_layout_paths(item["pinner_path"])[0]
            for item in record["owners"]
        },
    )


def _change_set_issues(
    label: str, expected: Mapping[str, str], actual: Mapping[str, str]
) -> list[str]:
    """Every path whose change differs from the one the receipt names."""
    issues = []
    for path in sorted(expected.keys() | actual.keys()):
        want, have = expected.get(path), actual.get(path)
        if want == have:
            continue
        if want is None:
            message = (
                f"{label} has {path} {_STATUS_WORDS.get(have, have)}, which the "
                "signed receipt does not name"
            )
        elif have is None:
            message = (
                f"{label} does not have {path} {_STATUS_WORDS[want]}, as the "
                "signed receipt names it"
            )
        else:
            message = (
                f"{label} has {path} {_STATUS_WORDS.get(have, have)}, but the "
                f"signed receipt names it {_STATUS_WORDS[want]}"
            )
        issues.append(_cascade_issue(message, module=path))
    return issues


def _published_payload(path: str, read_head: ReadBytes) -> dict:
    """One owner manifest of the publication, as strict JSON, or refuse."""
    from .reviewed_replacement_receipt import strict_loads

    raw, faults = read_head(path)
    if faults or raw is None:
        raise PinCascadeError(
            [
                _cascade_issue(f"{path} {fault}")
                for fault in faults or ["is not in the publication"]
            ]
        )
    try:
        payload = strict_loads(raw)
    except (ValueError, RecursionError) as exc:
        raise PinCascadeError(
            [_cascade_issue(f"{path} is not strict JSON: {exc}")]
        ) from exc
    if not isinstance(payload, dict):
        raise PinCascadeError([_cascade_issue(f"{path} is not a manifest")])
    return payload


def _published_refresh_issues(
    entry: Mapping,
    *,
    manifest_path: str,
    receipt_path: str,
    receipt_binding: Mapping,
    read_head: ReadBytes,
    read_commit: Callable[[str, str], "tuple[bytes | None, list[str]]"],
) -> list[str]:
    """One pinner's signed pin refresh against the receipt's owner ``entry``."""
    payload = _published_payload(manifest_path, read_head)
    issues = pin_refresh_issues(
        payload,
        manifest_label=manifest_path,
        manifest_path=manifest_path,
        read_head=read_head,
        read_recorded_base=read_commit,
    )
    if issues:
        return issues
    refresh = payload[PIN_REFRESH_FIELD]
    base = str(receipt_binding["base_commit"])
    issues.extend(
        pin_refresh_persistent_issues(
            refresh,
            manifest_label=manifest_path,
            manifest_path=manifest_path,
            read_head=read_head,
        )
    )
    issues.extend(
        pin_refresh_base_issues(
            refresh,
            manifest_label=manifest_path,
            read_base=lambda path: read_commit(base, path),
        )
    )
    issues.extend(
        pin_refresh_receipt_issues(
            refresh,
            manifest_label=manifest_path,
            read_receipt_binding=lambda path: (
                receipt_binding if path == receipt_path else None
            ),
        )
    )
    census = {key: refresh[key] for key in entry}
    if census != entry or refresh["validator"] != receipt_binding["validator"]:
        issues.append(
            _refresh_issue(
                manifest_path,
                "pin refresh owner census or validator differs from the receipt",
            )
        )
    return issues


def verify_publication(
    manifest_path: str,
    *,
    rulespec_path: str | None,
    candidate_commit: str,
    installed_changes: Callable[[], Mapping[str, str]],
    candidate_changes: Callable[[str], Mapping[str, str]],
    read_head: ReadBytes,
    read_commit: Callable[[str, str], "tuple[bytes | None, list[str]]"],
    is_ancestor: Callable[[str, str], bool],
    list_tree: Callable[[str], bytes],
) -> Publication:
    """The publication of the receipt at ``manifest_path``, or refuse.

    ``installed_changes()`` is every path the checkout changes on
    ``candidate_commit``;
    ``candidate_changes(base)`` is every path that commit changes on the
    receipt's base. Both must equal, path for path and status for status, the
    set the receipt names (``publication_set``). Only without a cascade may the
    candidate also add or modify the derived index, as its admission permits
    (``reviewed_replacement_admission.replacement_scope_issue``); the receipt
    binds its bytes in the candidate's read set. ``rulespec_path`` is the
    requested primary, or None when the caller has no request to compare. The
    digests, the replay of each pinner from its base bytes, each owner census
    and both read sets are then checked by the functions the guard uses.

    It does not verify a signature: the guard does, in the same run, before
    the changes are staged and again before they are packaged.
    """
    _require_enabled()
    from . import reviewed_replacement_receipt as receipt
    from .reviewed_replacement_admission import INDEX_PATH

    payload = _published_payload(manifest_path, read_head)
    issues = receipt.binding_issues(
        payload, manifest_label=manifest_path, manifest_path=manifest_path
    )
    if issues:
        raise PinCascadeError(issues)
    binding = payload[receipt.BINDING_FIELD]
    publication = publication_set(binding)
    record = binding.get("pin_cascade", _NO_CASCADE)
    entries = record["owners"]
    if rulespec_path is not None and binding["rulespec_path"] != rulespec_path:
        issues.append(
            _cascade_issue(f"the receipt replaces another module than {rulespec_path}")
        )
    if binding["candidate_commit"] != candidate_commit:
        issues.append(
            _cascade_issue(
                f"the receipt is for another candidate than {candidate_commit}"
            )
        )
    for entry in entries:
        issues.extend(
            owner_class_issues(entry["pinner_path"], entry["superseded_manifests"])
        )
    issues.extend(
        _change_set_issues(
            "the publication", publication.installed, installed_changes()
        )
    )
    if issues:
        raise PinCascadeError(issues)

    base = binding["base_commit"]
    install = receipt.install_paths(binding)
    changed = dict(candidate_changes(base))
    if "pin_cascade" not in binding and changed.get(INDEX_PATH) in {ADDED, MODIFIED}:
        del changed[INDEX_PATH]
    issues.extend(_change_set_issues("the candidate", publication.candidate, changed))
    issues.extend(
        receipt.base_issues(
            binding,
            manifest_label=manifest_path,
            read_base=lambda path: read_commit(base, path),
            recorded_base_is_ancestor=is_ancestor(base, candidate_commit),
            installation_base_read_set=lambda: receipt.read_set(
                list_tree(base), install
            ),
        )
    )
    issues.extend(
        receipt.persistent_issues(
            binding,
            manifest_label=manifest_path,
            manifest_path=manifest_path,
            read_head=read_head,
        )
    )
    # The checkout differs from the candidate in ``install`` only (checked
    # above), so the candidate's tree is the head's tree outside it.
    issues.extend(
        receipt.installation_issues(
            binding,
            manifest_label=manifest_path,
            read_head=read_head,
            head_read_set=lambda: receipt.read_set(
                list_tree(candidate_commit), install
            ),
        )
    )
    for entry in entries:
        issues.extend(
            _published_refresh_issues(
                entry,
                manifest_path=publication.owners[entry["pinner_path"]],
                receipt_path=manifest_path,
                receipt_binding=binding,
                read_head=read_head,
                read_commit=read_commit,
            )
        )
    issues.extend(
        unrefreshed_pin_issues(
            record,
            primary=binding["rulespec_path"],
            old_sha256=binding["predecessor"]["primary_sha256"],
            # The checkout holds the candidate's modules (checked above).
            listing=list_tree(candidate_commit),
            read_head=read_head,
        )
    )
    if issues:
        raise PinCascadeError(issues)
    return publication
