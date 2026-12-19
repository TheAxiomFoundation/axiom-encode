"""A trusted store of waiver audit results, and the key that makes reuse safe.

A green full audit on protected main can store, per waiver W, ``{key, result,
trace}``. A later incremental audit reuses W's stored result only when

- the store was written by a permitted writer (``RESULT_STORE_WRITER``),
- ``key(W)`` computed now equals the stored key,
- W's waiver has not expired today (checked at use, never cached), and
- the incremental selection did not select W.

Otherwise W is audited live. The key is a sha256 over, in canonical order:

1. the waiver path, its record kind and its ledger entry (state, fingerprint,
   owner, issue, expiry);
2. the bytes, or "absent", of every file W's validation opened, except files
   that only the placement index opened (item 4 covers those);
3. the state (absent, file, directory, other) of every path W's validation
   tested for existence, and the sorted entries of every directory it listed,
   the sibling, child and section scans included;
4. the placement index lookups W's validation used: for each executable rule
   pair of W, the modules of its search roots with that pair, and the digest
   of every module of those roots whose pairs cannot be established;
5. for a composition, the digest of every YAML file of the checkout, which the
   composer loads;
6. the resolved verifier commit (also in ``main`` mode) and its mode, and the
   engine, composer and artifact-engine commits;
7. the corpus release name, its content sha256 and the digest of the signing
   trust roots;
8. the checkout name;
9. the environment: the exact ``sys.version``, the verifier's uv.lock sha256,
   the sha256 of the installed distributions, the runner image, and the rustc
   version of the engine build;
10. the audit flags that change outcomes.

Not in the key: the worker count and wall-clock data. A missing key input
makes the key unavailable, and W is then audited live (and never written).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import stat
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

RESULT_STORE_SCHEMA = "axiom-encode/validation-waiver-result-store/v1"
RESULT_KEY_SCHEMA = "axiom-encode/validation-waiver-result-key/v1"


@dataclass(frozen=True)
class WriterIdentity:
    events: tuple[str, ...]
    ref: str


# The owner's pending decision is exactly this constant. Recommendation: only
# green full audits of `push` or `schedule` runs on protected main write the
# store. A pull_request or merge_group run never writes: code of the pull
# request can run in those jobs.
RESULT_STORE_WRITER = WriterIdentity(events=("push", "schedule"), ref="refs/heads/main")

_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class ResultKeyUnavailable(ValueError):
    """The key cannot be computed soundly; the waiver is audited live."""


@dataclass(frozen=True)
class ResultKeyContext:
    """Everything of the key that is the same for every waiver of one run."""

    verifier_commit: str | None
    verifier_mode: str | None
    engine_commit: str | None
    composer_commit: str | None
    artifact_engine_commit: str | None
    corpus_release: str | None
    corpus_release_sha256: str | None
    corpus_trust_roots_sha256: str | None
    checkout: str
    python_version: str | None
    uv_lock_sha256: str | None
    site_packages_sha256: str | None
    runner_image: str | None
    rustc_version: str | None
    flags: Mapping[str, Any] = field(default_factory=dict)

    def checked(self) -> dict[str, Any]:
        """Return the context as key material, or raise when a part is missing."""

        for name in (
            "verifier_commit",
            "engine_commit",
            "composer_commit",
            "artifact_engine_commit",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _COMMIT_RE.fullmatch(value):
                raise ResultKeyUnavailable(f"{name} is not a resolved commit")
        for name in (
            "corpus_release_sha256",
            "corpus_trust_roots_sha256",
            "uv_lock_sha256",
            "site_packages_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
                raise ResultKeyUnavailable(f"{name} is not a sha256 digest")
        for name in (
            "verifier_mode",
            "corpus_release",
            "python_version",
            "runner_image",
            "rustc_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ResultKeyUnavailable(f"{name} was not given")
        material = asdict(self)
        material["flags"] = dict(sorted(dict(self.flags).items()))
        return material


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def site_packages_sha256() -> str:
    """Digest of every installed distribution name and version."""

    freeze = sorted(
        {
            f"{(dist.metadata['Name'] or '').lower()}=={dist.version}"
            for dist in importlib.metadata.distributions()
        }
    )
    return hashlib.sha256("\n".join(freeze).encode("utf-8")).hexdigest()


def trust_roots_sha256(public_key: str | Sequence[str]) -> str:
    keys = [public_key] if isinstance(public_key, str) else list(public_key)
    return hashlib.sha256(json.dumps(sorted(keys)).encode("utf-8")).hexdigest()


def python_version() -> str:
    return sys.version


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _path_state(path: Path) -> str:
    try:
        mode = os.lstat(path).st_mode
    except (FileNotFoundError, NotADirectoryError):
        return "absent"
    if stat.S_ISREG(mode):
        return "file"
    if stat.S_ISDIR(mode):
        return "directory"
    return "other"


_DETACHED_HEAD_RE = re.compile(rb"[0-9a-f]{40}\n?|[0-9a-f]{64}\n?")
_EXTRAHEADER_RE = re.compile(rb"^[ \t]*extraheader[ \t]*=.*$\n?", re.IGNORECASE | re.M)


def _git_metadata_bytes(relative: str, raw: bytes) -> bytes:
    """Bytes of a Git metadata file as the key holds them.

    Two parts differ between a push run on main and a later merge-group run
    of the same tree, and validation does not use them: the object id of a
    detached ``HEAD`` (waiver fingerprints hold no commit id), and the
    ``extraheader`` credential lines that a checkout step writes into
    ``.git/config`` for fetches (validation fetches nothing). Every other
    byte of these files stays in the key.
    """

    if relative == ".git/HEAD" and _DETACHED_HEAD_RE.fullmatch(raw):
        return b"detached HEAD\n"
    if relative == ".git/config":
        return _EXTRAHEADER_RE.sub(b"", raw)
    return raw


def _file_digest(path: Path, relative: str = "") -> str:
    state = _path_state(path)
    if state == "absent":
        return "absent"
    if state != "file":
        raise ResultKeyUnavailable(f"opened path is not a regular file: {path}")
    return hashlib.sha256(_git_metadata_bytes(relative, path.read_bytes())).hexdigest()


def _entries(path: Path) -> list[str] | str:
    state = _path_state(path)
    if state != "directory":
        return state
    return sorted(os.listdir(path))


def _relative_paths(values: object, *, label: str) -> list[str]:
    if not isinstance(values, list):
        raise ResultKeyUnavailable(f"trace {label} is not a list")
    paths: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ResultKeyUnavailable(f"trace {label} entry is not a path")
        pure = PurePosixPath(value)
        if value and (
            pure.is_absolute()
            or pure.as_posix() != value
            or any(part in {"", ".", ".."} for part in pure.parts)
        ):
            raise ResultKeyUnavailable(f"trace {label} entry is not canonical")
        paths.append(value)
    return sorted(set(paths))


@dataclass(frozen=True)
class IndexLookups:
    """The placement index of a checkout, built once per run.

    ``pairs`` maps an executable (name, signature) pair to the modules of a
    search root that hold it; ``unknown`` holds the modules whose pairs
    cannot be established, with their digests.
    """

    pairs: Mapping[tuple[str, str, str], tuple[str, ...]]
    unknown: Mapping[str, tuple[tuple[str, str], ...]]


def _root_label(root: Path, search_root: Path) -> str:
    """Name a search root without a machine-local path."""

    try:
        return Path(search_root).relative_to(root).as_posix()
    except ValueError:
        return f"dependency:{Path(search_root).parent.name}/{Path(search_root).name}"


def build_index_lookups(
    root: Path, search_roots: Mapping[str, Sequence[Path]]
) -> IndexLookups:
    """Index the modules of every search root named in ``search_roots``."""

    from axiom_encode.constants import RULESPEC_ATOMIC_MODULE_ROOTS
    from axiom_encode.validation_waiver_scope import executable_rule_facts

    roots = sorted({path for paths in search_roots.values() for path in paths})
    pairs: dict[tuple[str, str, str], list[str]] = {}
    unknown: dict[str, list[tuple[str, str]]] = {}
    for search_root in roots:
        label = _root_label(root, search_root)
        for source_name in sorted(RULESPEC_ATOMIC_MODULE_ROOTS):
            source = search_root / source_name
            if not source.is_dir():
                continue
            for module in sorted(source.rglob("*.yaml")):
                if module.name.endswith(".test.yaml") or not module.is_file():
                    continue
                relative = f"{label}/{module.relative_to(search_root).as_posix()}"
                raw = module.read_bytes()
                facts = executable_rule_facts(raw)
                if facts is None:
                    unknown.setdefault(label, []).append(
                        (relative, hashlib.sha256(raw).hexdigest())
                    )
                    continue
                for name, signature in facts:
                    pairs.setdefault((label, name, signature), []).append(relative)
    return IndexLookups(
        pairs={key: tuple(value) for key, value in pairs.items()},
        unknown={key: tuple(value) for key, value in unknown.items()},
    )


def waiver_result_key(
    path: str,
    *,
    root: Path,
    kind: str,
    entry: Mapping[str, Any],
    trace: Mapping[str, Any],
    context: ResultKeyContext,
    search_roots: Sequence[Path],
    index: IndexLookups,
    composition_sha256: str | None,
) -> str:
    """Return ``key(W)``, or raise ``ResultKeyUnavailable``."""

    from axiom_encode.validation_waiver_scope import executable_rule_facts

    root = Path(root)
    if trace.get("unhooked"):
        raise ResultKeyUnavailable("the trace counted an unhooked existence test")
    opened = _relative_paths(trace.get("opened"), label="opened")
    index_only = set(
        _relative_paths(trace.get("opened_index_only", []), label="index opens")
    )
    probed = _relative_paths(trace.get("probed"), label="probed")
    modeled = trace.get("listed_modeled", {})
    if not isinstance(modeled, Mapping):
        raise ResultKeyUnavailable("trace listed_modeled is not an object")
    listed = set(_relative_paths(trace.get("listed"), label="listed"))
    for scan in ("sibling", "child", "section"):
        listed.update(_relative_paths(modeled.get(scan, []), label=scan))
    module = root / path
    if _path_state(module) != "file":
        raise ResultKeyUnavailable(f"waived module is not a regular file: {path}")
    own = executable_rule_facts(module.read_bytes())
    if own is None:
        raise ResultKeyUnavailable("placement rules of the waived module are unknown")
    labels = sorted(_root_label(root, search_root) for search_root in search_roots)
    lookups = {
        f"{label}\0{name}\0{signature}": list(
            index.pairs.get((label, name, signature), ())
        )
        for label in labels
        for name, signature in sorted(own)
    }
    if kind not in {"active", "pending", "removed"}:
        raise ResultKeyUnavailable(f"unknown waiver record kind: {kind}")
    material = {
        "schema": RESULT_KEY_SCHEMA,
        "waiver": {"path": path, "kind": kind, "entry": dict(entry)},
        "opened": {
            relative: _file_digest(root / relative, relative)
            for relative in opened
            if relative not in index_only
        },
        "probed": {relative: _path_state(root / relative) for relative in probed},
        "listed": {relative: _entries(root / relative) for relative in sorted(listed)},
        "index": {
            "lookups": lookups,
            "unknown": {label: list(index.unknown.get(label, ())) for label in labels},
        },
        "composition": composition_sha256,
        "context": context.checked(),
    }
    return "sha256:" + hashlib.sha256(_canonical(material)).hexdigest()


def composition_digest(root: Path) -> str:
    """Digest of every YAML file of the checkout, which the composer loads."""

    digest = hashlib.sha256()
    for current, directories, files in os.walk(root):
        directories[:] = sorted(name for name in directories if name != ".git")
        for name in sorted(files):
            if not name.lower().endswith((".yaml", ".yml")):
                continue
            candidate = Path(current) / name
            relative = candidate.relative_to(root).as_posix()
            digest.update(relative.encode("utf-8") + b"\0")
            digest.update(_file_digest(candidate).encode("ascii") + b"\n")
    return digest.hexdigest()


def entry_material(entry: Any) -> dict[str, Any]:
    """Canonical key material of one ledger entry (`validation_waivers.WaiverEntry`)."""

    def metadata(value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        return {
            name: getattr(value, name, None)
            for name in ("fingerprint", "owner", "issue", "expires")
        }

    if entry is None:
        return {"active": None, "pending": None}
    return {"active": metadata(entry.active), "pending": metadata(entry.pending)}


def entry_unexpired(entry: Any, today: date) -> bool:
    """The waiver may be relied on today: checked at use, never cached.

    A record whose expiry cannot be read is treated as expired.
    """

    if entry is None:
        return True
    for value in (entry.active, entry.pending):
        if value is None:
            continue
        try:
            expiry = date.fromisoformat(value.expires)
        except (AttributeError, TypeError, ValueError):
            return False
        if expiry <= today:
            return False
    return True


def writer_identity_issue(environ: Mapping[str, str]) -> str | None:
    """Why this process may not write the store, or ``None`` when it may."""

    event = environ.get("GITHUB_EVENT_NAME")
    ref = environ.get("GITHUB_REF")
    if event not in RESULT_STORE_WRITER.events:
        return f"event {event!r} is not one of {list(RESULT_STORE_WRITER.events)}"
    if ref != RESULT_STORE_WRITER.ref:
        return f"ref {ref!r} is not {RESULT_STORE_WRITER.ref}"
    return None


def _record_name(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest() + ".json"


def write_result_store(
    directory: Path,
    *,
    environ: Mapping[str, str],
    verifier_commit: str,
    records: Mapping[str, Mapping[str, Any]],
) -> None:
    """Write metadata and one ``{path, key, result, trace}`` record per waiver."""

    issue = writer_identity_issue(environ)
    if issue is not None:
        raise ValueError(f"result store writer is not permitted: {issue}")
    directory = Path(directory)
    waivers = directory / "waivers"
    waivers.mkdir(parents=True, exist_ok=True)
    for path, record in sorted(records.items()):
        (waivers / _record_name(path)).write_bytes(_canonical(dict(record)) + b"\n")
    metadata = {
        "schema": RESULT_STORE_SCHEMA,
        "writer": {
            "event": environ.get("GITHUB_EVENT_NAME"),
            "ref": environ.get("GITHUB_REF"),
            "sha": environ.get("GITHUB_SHA"),
            "run_id": environ.get("GITHUB_RUN_ID"),
            "workflow_ref": environ.get("GITHUB_WORKFLOW_REF"),
        },
        "verifier_commit": verifier_commit,
        "waivers": len(records),
    }
    (directory / "metadata.json").write_bytes(_canonical(metadata) + b"\n")


@dataclass(frozen=True)
class ResultStore:
    """A store whose metadata names a permitted writer."""

    directory: Path
    metadata: Mapping[str, Any]

    def record(self, path: str) -> Mapping[str, Any] | None:
        candidate = self.directory / "waivers" / _record_name(path)
        if _path_state(candidate) != "file":
            return None
        try:
            record = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(record, Mapping) or record.get("path") != path:
            return None
        return record


def open_result_store(directory: Path) -> ResultStore:
    """Return the store, or raise ``ValueError`` when no permitted writer wrote it."""

    directory = Path(directory)
    try:
        metadata = json.loads((directory / "metadata.json").read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"result store metadata cannot be read: {exc}") from exc
    if not isinstance(metadata, Mapping) or metadata.get("schema") != (
        RESULT_STORE_SCHEMA
    ):
        raise ValueError("result store has no supported schema")
    writer = metadata.get("writer")
    if not isinstance(writer, Mapping):
        raise ValueError("result store does not name its writer")
    issue = writer_identity_issue(
        {
            "GITHUB_EVENT_NAME": writer.get("event"),
            "GITHUB_REF": writer.get("ref"),
        }
    )
    if issue is not None:
        raise ValueError(f"result store was not written by a permitted writer: {issue}")
    return ResultStore(directory=directory, metadata=metadata)


def reuse_issue(
    store: ResultStore, path: str, *, key: str, entry: Any, today: date
) -> str | None:
    """Why W's stored result may not be reused now, or ``None`` when it may."""

    if not entry_unexpired(entry, today):
        return "waiver has expired"
    record = store.record(path)
    if record is None:
        return "result store has no record of this waiver"
    if record.get("key") != key:
        return "key differs from the stored key"
    result = record.get("result")
    if not isinstance(result, Mapping) or result.get("success") is not True:
        return "stored result is not a green audit result"
    return None


def result_keys(
    root: Path,
    *,
    waivers: Mapping[str, tuple[str, Mapping[str, Any], Mapping[str, Any]]],
    context: ResultKeyContext,
    dependency_roots: Sequence[Path] = (),
) -> dict[str, tuple[str, str]]:
    """Return ``("key", key)`` or ``("unavailable", reason)`` for each waiver.

    ``waivers`` maps a waiver path to its record kind, its ledger entry
    material and its trace segment. Inputs shared by all waivers (the search
    roots, the placement index, the composition digest) are built once.
    """

    from axiom_encode.harness.validator_pipeline import (
        _rulespec_resolution_cache_scope,
    )
    from axiom_encode.repo_routing import _rulespec_routing_cache_scope
    from axiom_encode.validation_waiver_scope import _ReadSets

    root = Path(root).resolve()
    answers: dict[str, tuple[str, str]] = {}
    try:
        context.checked()
    except ResultKeyUnavailable as exc:
        return {path: ("unavailable", str(exc)) for path in waivers}
    places: dict[str, tuple[tuple[Path, ...], bool]] = {}
    with _rulespec_routing_cache_scope(), _rulespec_resolution_cache_scope():
        reader = _ReadSets(root, dependency_roots)
        for path in sorted(waivers):
            try:
                _module, _companion, _content, search_roots, composition = (
                    reader.waiver(path)
                )
            except (OSError, ValueError) as exc:
                answers[path] = ("unavailable", f"search roots unknown: {exc}")
                continue
            places[path] = (tuple(sorted(search_roots)), composition)
    index = build_index_lookups(
        root, {path: roots for path, (roots, _composition) in places.items()}
    )
    composition_sha256 = (
        composition_digest(root)
        if any(composition for _roots, composition in places.values())
        else None
    )
    for path, (search_roots, composition) in sorted(places.items()):
        kind, entry, trace = waivers[path]
        try:
            answers[path] = (
                "key",
                waiver_result_key(
                    path,
                    root=root,
                    kind=kind,
                    entry=entry,
                    trace=trace,
                    context=context,
                    search_roots=search_roots,
                    index=index,
                    composition_sha256=composition_sha256 if composition else None,
                ),
            )
        except (OSError, ResultKeyUnavailable) as exc:
            answers[path] = ("unavailable", str(exc))
    return answers
