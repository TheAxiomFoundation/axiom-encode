"""A trusted store of waiver audit results, and the key that makes reuse safe.

A green full audit on protected main can store, per waiver W, ``{key, result,
trace}``. A later incremental audit reuses W's stored result only when

- the store was written by a permitted writer (``RESULT_STORE_WRITER``), and
  its metadata names the run id and head commit that the caller verified
  through the GitHub API (``--trusted-run-id``, ``--trusted-head-sha``): the
  writer's own environment is only a claim, which any process can make;
- ``key(W)`` computed now equals the stored key,
- W's waiver has not expired today (checked at use, never cached), and
- the incremental selection did not select W.

Otherwise W is audited live. The key is a sha256 over, in canonical order:

1. the waiver path, its record kind and its ledger entry (state, fingerprint,
   owner, issue, expiry);
2. the bytes, or "absent", of every file W's validation opened, except files
   that only the placement index opened (item 4 covers those), and of every
   file of W's import closure and companion, whether Python opened it or
   not; the same for what the audit's parent process read for every waiver
   (its shared segment);
3. the state (absent, file, directory, other) of every path W's validation
   tested for existence, and the sorted entries of every directory it listed,
   the sibling, child and section scans included;
4. the placement index lookups W's validation used: for each executable rule
   pair of W, the modules of its search roots with that pair, and the digest
   of every module of those roots whose pairs cannot be established;
5. for a composition, the digest of every YAML file of the checkout, which the
   composer loads;
6. the resolved verifier commit (also in ``main`` mode; it must be the commit
   of the running code) and its mode, the engine, composer and
   artifact-engine commits, and the sha256 of the engine binaries and the
   composer executable that the run can use;
7. the corpus release name, its content sha256 and the digest of the signing
   trust roots;
8. the checkout name;
9. the environment: the exact ``sys.version``, the verifier's uv.lock sha256,
   the sha256 of the installed distributions, the runner image, and the rustc
   version of the engine build;
10. the audit flags that change outcomes, with the Git tree id of each
    dependency root.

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
    engine_binaries_sha256: str | None = None
    composer_sha256: str | None = None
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
            "engine_binaries_sha256",
            "composer_sha256",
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
        if any(value is None for value in dict(self.flags).values()):
            raise ResultKeyUnavailable("an audit flag input is unknown")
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


_HEAD_RE = re.compile(rb"(?:[0-9a-f]{40}|[0-9a-f]{64}|ref: refs/heads/[^\0\n]+)\n?")
_EXTRAHEADER_RE = re.compile(rb"^[ \t]*extraheader[ \t]*=", re.IGNORECASE)
_SECTION_RE = re.compile(rb"^[ \t]*\[")
_BRANCH_SECTION_RE = re.compile(rb'^[ \t]*\[branch[ \t]+"[^"\n]*"\][ \t]*$')
_INCLUDE_SECTION_RE = re.compile(rb"^[ \t]*\[include(?:if)?\b", re.IGNORECASE)
_PATH_RE = re.compile(rb"^[ \t]*path[ \t]*=", re.IGNORECASE)
_GIT_CONFIG_LABELS = {".git/config", ".git/config.worktree"}


_INCLUDE_DEPTH = 10  # Git's own limit on nested includes


def _logical_lines(raw: bytes) -> list[bytes]:
    """Physical lines joined where a backslash continues one onto the next."""

    lines: list[bytes] = []
    pending = b""
    for line in raw.splitlines(keepends=True):
        pending += line
        if not line.rstrip(b"\r\n").endswith(b"\\"):
            lines.append(pending)
            pending = b""
    if pending:
        lines.append(pending)
    return lines


def _include_token(base: Path | None, line: bytes, depth: int) -> bytes:
    """One include ``path`` as the digest of the file it names, in place.

    The token keeps Git's load order: swapping the contents of two included
    files changes the including file's bytes as the key holds them.
    """

    if base is None:
        return b"\tpath = <include>\n"
    from axiom_encode.repo_routing import _git_config_file_path

    try:
        value = line.split(b"=", 1)[1].decode("utf-8").strip()
    except (IndexError, UnicodeDecodeError):
        raise ResultKeyUnavailable("a Git include path is not text") from None
    if len(value) >= 2 and value[0] == value[-1] == '"':
        value = value[1:-1]
    target = _git_config_file_path(str(base), value)
    if target is None:
        raise ResultKeyUnavailable("a Git include path cannot be resolved")
    if depth >= _INCLUDE_DEPTH:
        raise ResultKeyUnavailable("Git includes nest too deep")
    state = _path_state(target)
    if state == "file":
        digest = hashlib.sha256(
            _git_config_bytes(target.read_bytes(), base=target.parent, depth=depth + 1)
        ).hexdigest()
    elif state in {"absent", "directory"}:
        digest = state
    else:
        raise ResultKeyUnavailable("a Git include target is not plain")
    return b"\tpath = <include " + digest.encode("ascii") + b">\n"


def _git_config_bytes(raw: bytes, *, base: Path | None = None, depth: int = 0) -> bytes:
    """A Git configuration file without what differs between checkouts.

    Drops ``extraheader`` credential lines and ``[branch "..."]`` sections,
    and holds each include ``path`` as the digest of the file it names
    (resolved from ``base``, the directory of this file): ``actions/checkout``
    can keep its credentials in a separate file of a random name, included
    from ``.git/config``. Lines continued with a backslash are one line.
    """

    kept: list[bytes] = []
    in_branch = in_include = False
    for line in _logical_lines(raw):
        if _SECTION_RE.match(line):
            in_branch = bool(_BRANCH_SECTION_RE.match(line.rstrip(b"\r\n")))
            in_include = bool(_INCLUDE_SECTION_RE.match(line))
        if in_branch or _EXTRAHEADER_RE.match(line):
            continue
        if in_include and _PATH_RE.match(line):
            line = _include_token(base, line, depth)
        kept.append(line)
    return b"".join(kept)


def _git_metadata_bytes(
    relative: str, raw: bytes, *, keep_head: bool = False, base: Path | None = None
) -> bytes:
    """Bytes of a Git metadata file as the key holds them.

    The same tree checks out differently in a push run on main and in a
    later merge-group run: ``actions/checkout`` writes ``HEAD`` as
    ``ref: refs/heads/main`` in one and ``ref: refs/heads/gh-readonly-queue/
    ...`` in the other (or a detached object id), adds a ``[branch "..."]``
    section for that branch to ``.git/config``, and writes an
    ``extraheader`` credential line there for fetches. Validation uses none
    of them: waiver fingerprints hold no branch name or commit id, and
    validation fetches nothing. The key therefore holds ``HEAD`` as one
    token when it names a branch or a commit, and ``.git/config`` without
    ``extraheader`` lines and ``[branch]`` sections. Every other byte stays.
    ``keep_head`` keeps ``HEAD`` raw: a configuration with an
    ``includeIf "onbranch:..."`` reads other files by branch name.
    """

    if relative == ".git/HEAD":
        return b"HEAD\n" if not keep_head and _HEAD_RE.fullmatch(raw) else raw
    if relative in _GIT_CONFIG_LABELS:
        return _git_config_bytes(raw, base=base)
    return raw


def _file_digest(path: Path, relative: str = "") -> str:
    state = _path_state(path)
    if state in {"absent", "directory"}:
        # Opening a directory reads no bytes; its entries are keyed only
        # where validation lists it.
        return state
    if state != "file":
        raise ResultKeyUnavailable(f"opened path is not a regular file: {path}")
    keep_head = False
    if relative == ".git/HEAD":
        config = Path(path).parent / "config"
        keep_head = (
            _path_state(config) == "file"
            and b"onbranch:" in config.read_bytes().lower()
        )
    return hashlib.sha256(
        _git_metadata_bytes(
            relative, path.read_bytes(), keep_head=keep_head, base=Path(path).parent
        )
    ).hexdigest()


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


def _trace_material(root: Path, trace: Mapping[str, Any], *, label: str) -> dict:
    """The current state of what one trace segment read: bytes, states, entries."""

    if not isinstance(trace, Mapping):
        raise ResultKeyUnavailable(f"{label} trace is not an object")
    unhooked = trace.get("unhooked", {})
    if not isinstance(unhooked, Mapping) or not all(
        isinstance(count, int) for count in unhooked.values()
    ):
        raise ResultKeyUnavailable(f"the {label} trace unhooked counts are malformed")
    if any(unhooked.values()):
        raise ResultKeyUnavailable(
            f"the {label} trace counted an unhooked existence test"
        )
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
    return {
        "opened": {
            relative: _file_digest(root / relative, relative)
            for relative in opened
            if relative not in index_only
        },
        "probed": {relative: _path_state(root / relative) for relative in probed},
        "listed": {relative: _entries(root / relative) for relative in sorted(listed)},
    }


def _place_label(root: Path, dependency_roots: Sequence[Path], path: Path) -> str:
    """Name a closure file by checkout or dependency root, never by local path."""

    path = Path(os.path.abspath(path))
    for base, prefix in (
        (root, ""),
        *(
            (Path(os.path.abspath(dependency)), f"dependency:{Path(dependency).name}/")
            for dependency in dependency_roots
        ),
    ):
        try:
            return prefix + path.relative_to(base).as_posix()
        except ValueError:
            continue
    raise ResultKeyUnavailable("an import closure file is outside every known root")


def _global_git_configs() -> dict[str, str]:
    """The global Git configuration files, by fixed slot label.

    The same candidates as the scope's Git identity inputs.
    """

    home = Path(os.environ.get("HOME", str(Path.home()))).expanduser()
    xdg = Path(os.environ.get("XDG_CONFIG_HOME", str(home / ".config"))).expanduser()
    return {
        os.path.abspath(home / ".gitconfig"): "global:.gitconfig",
        os.path.abspath(xdg / "git" / "config"): "global:git/config",
    }


def _shared_dependency_material(root: Path, paths: Sequence[Path]) -> dict[str, Any]:
    """The state of the inputs every waiver's validation reads.

    These are the ledger, ``.axiom/toolchain.toml`` and the Git identity
    inputs, read by the scope's static model whether or not the trace saw
    them. Validation reads the checkout's origin and worktree through Git,
    and a global, system or included configuration can change both (for
    example ``url.<base>.insteadOf``), so their bytes are keyed too. No
    label is a local path: a file in the checkout is named by its path
    there, a Git marker of a parent directory by its depth, a global
    configuration by its slot, and the other files outside the checkout
    (system configurations, include targets) only by the sorted list of
    their digests, so a random include file name keys the same.
    """

    root = Path(os.path.abspath(root))
    global_configs = _global_git_configs()
    material: dict[str, Any] = {}
    outside: list[str] = []
    for path in sorted({Path(os.path.abspath(value)) for value in paths}):
        state = _path_state(path)
        if state == "other":
            raise ResultKeyUnavailable("a shared validation input is not plain")
        try:
            label = path.relative_to(root).as_posix()
        except ValueError:
            label = None
        if label is not None:
            material[label] = _file_digest(path, label)
            continue
        depth = len(root.parts) - len(path.parent.parts)
        if (
            path.name == ".git"
            and 1 <= depth
            and root.parents[depth - 1] == path.parent
        ):
            material["../" * depth + ".git"] = state
            continue
        digest = (
            hashlib.sha256(
                _git_config_bytes(path.read_bytes(), base=path.parent)
            ).hexdigest()
            if state == "file"
            else state
        )
        slot = global_configs.get(str(path))
        if slot is not None:
            material[slot] = digest
        else:
            outside.append(digest)
    material["outside"] = sorted(outside)
    return material


def _closure_material(
    root: Path, dependency_roots: Sequence[Path], paths: Sequence[Path]
) -> dict[str, str]:
    return {
        _place_label(root, dependency_roots, path): _file_digest(Path(path))
        for path in sorted(set(paths))
    }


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
    closure: Mapping[str, str] | None = None,
    shared: Mapping[str, Any] | None = None,
) -> str:
    """Return ``key(W)``, or raise ``ResultKeyUnavailable``."""

    from axiom_encode.validation_waiver_scope import executable_rule_facts

    root = Path(root)
    if closure is None:
        raise ResultKeyUnavailable("the import closure was not established")
    if shared is None:
        raise ResultKeyUnavailable("the shared segment was not given")
    read = _trace_material(root, trace, label="waiver")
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
        **read,
        "closure": dict(closure),
        "shared": dict(shared),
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


def writer_run_issue(environ: Mapping[str, str]) -> str | None:
    """Why this run may not write the store: identity, run id, head, repository."""

    issue = writer_identity_issue(environ)
    if issue is None and not _RUN_ID_RE.fullmatch(str(environ.get("GITHUB_RUN_ID"))):
        issue = "GITHUB_RUN_ID is not a run id"
    if issue is None and not _COMMIT_RE.fullmatch(str(environ.get("GITHUB_SHA"))):
        issue = "GITHUB_SHA is not a commit"
    if issue is None and not _REPOSITORY_RE.fullmatch(
        str(environ.get("GITHUB_REPOSITORY"))
    ):
        issue = "GITHUB_REPOSITORY is not a repository"
    return issue


def _record_name(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest() + ".json"


_RUN_ID_RE = re.compile(r"[1-9][0-9]{0,19}")
_REPOSITORY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9._-]+")


def write_result_store(
    directory: Path,
    *,
    environ: Mapping[str, str],
    verifier_commit: str,
    records: Mapping[str, Mapping[str, Any]],
    shared_trace: Mapping[str, Any] | None = None,
) -> None:
    """Write metadata and one ``{path, key, result, trace}`` record per waiver.

    The metadata names the run (``GITHUB_RUN_ID``) and its head commit
    (``GITHUB_SHA``). A reader trusts the store only when the caller verified
    that run through the API and passes the same two values.
    """

    issue = writer_run_issue(environ)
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
            "repository": environ.get("GITHUB_REPOSITORY"),
            "workflow_ref": environ.get("GITHUB_WORKFLOW_REF"),
        },
        "verifier_commit": verifier_commit,
        "shared_trace": dict(shared_trace) if shared_trace is not None else None,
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


def open_result_store(
    directory: Path,
    *,
    trusted_run_id: str | None,
    trusted_head_sha: str | None,
    trusted_repository: str | None,
) -> ResultStore:
    """Return the store, or raise ``ValueError`` when it cannot be trusted.

    The writer identity in the metadata is self-attested: any process can set
    ``GITHUB_EVENT_NAME=push`` and ``GITHUB_REF=refs/heads/main``. Trust
    comes from the caller, which looked the run up through the GitHub API
    before it downloaded the store and passes the verified run id and head
    commit. The metadata must name exactly that run and commit, in the
    repository of the reading run.
    """

    if not isinstance(trusted_repository, str) or not _REPOSITORY_RE.fullmatch(
        trusted_repository
    ):
        raise ValueError(
            "a result store is read only in a run that names its repository "
            "(GITHUB_REPOSITORY)"
        )

    if not isinstance(trusted_run_id, str) or not _RUN_ID_RE.fullmatch(trusted_run_id):
        raise ValueError(
            "a result store is read only with --trusted-run-id, the id of the "
            "writer run that the caller verified through the GitHub API"
        )
    if not isinstance(trusted_head_sha, str) or not _COMMIT_RE.fullmatch(
        trusted_head_sha
    ):
        raise ValueError(
            "a result store is read only with --trusted-head-sha, the head "
            "commit of the verified writer run"
        )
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
    if writer.get("run_id") != trusted_run_id:
        raise ValueError(
            f"result store names run {writer.get('run_id')!r}, not the verified "
            f"run {trusted_run_id}"
        )
    if writer.get("repository") != trusted_repository:
        raise ValueError(
            f"result store names repository {writer.get('repository')!r}, not "
            f"{trusted_repository}"
        )
    if writer.get("sha") != trusted_head_sha:
        raise ValueError(
            f"result store names head {writer.get('sha')!r}, not the verified "
            f"head {trusted_head_sha}"
        )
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
    shared_trace: Mapping[str, Any] | None,
    dependency_roots: Sequence[Path] = (),
    read_sets: Any = None,
) -> dict[str, tuple[str, str]]:
    """Return ``("key", key)`` or ``("unavailable", reason)`` for each waiver.

    ``waivers`` maps a waiver path to its record kind, its ledger entry
    material and its trace segment. Inputs shared by all waivers (the search
    roots, the placement index, the composition digest) are built once.
    ``read_sets`` is the selector's own ``_ReadSets`` of this checkout, used
    when it is of the same root and dependency roots.
    """

    from axiom_encode.harness.validator_pipeline import (
        _rulespec_resolution_cache_scope,
    )
    from axiom_encode.repo_routing import _GitProbeError, _rulespec_routing_cache_scope
    from axiom_encode.validation_waiver_scope import (
        _normalize_rulespec_dependency_roots,
        _ReadSets,
    )

    root = Path(root).resolve()
    answers: dict[str, tuple[str, str]] = {}
    try:
        context.checked()
        if shared_trace is None:
            raise ResultKeyUnavailable("the shared segment was not recorded")
        shared = _trace_material(root, shared_trace, label="shared")
    except (OSError, ResultKeyUnavailable) as exc:
        return {path: ("unavailable", str(exc)) for path in waivers}
    places: dict[str, tuple[tuple[Path, ...], bool]] = {}
    closures: dict[str, dict[str, str]] = {}
    with _rulespec_routing_cache_scope(), _rulespec_resolution_cache_scope():
        try:
            reader = (
                read_sets
                if isinstance(read_sets, _ReadSets)
                and read_sets.root == root
                and read_sets.dependency_roots
                == _normalize_rulespec_dependency_roots(dependency_roots)
                else _ReadSets(root, dependency_roots)
            )
            shared = {
                **shared,
                "dependencies": _shared_dependency_material(
                    root, sorted(reader.shared_dependencies())
                ),
            }
        except (OSError, ValueError, _GitProbeError) as exc:
            reason = f"shared validation inputs unknown: {exc}"
            return {path: ("unavailable", reason) for path in waivers}
        for path in sorted(waivers):
            try:
                module, companion, content_root, search_roots, composition = (
                    reader.waiver(path)
                )
                closures[path] = _closure_material(
                    root,
                    dependency_roots,
                    [module, companion, *reader.closure(module, content_root)],
                )
            except (OSError, ValueError, _GitProbeError) as exc:
                answers[path] = ("unavailable", f"read set unknown: {exc}")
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
                    closure=closures[path],
                    shared=shared,
                ),
            )
        except (OSError, ResultKeyUnavailable) as exc:
            answers[path] = ("unavailable", str(exc))
    return answers


def engine_binaries_sha256(engine_path: Path | None) -> str | None:
    """Digest of every engine binary that validation can bind from this path.

    The path names the engine checkout (whose release, debug and bare
    binaries are candidates) or the binary itself. No binary: unknown.
    """

    from axiom_encode.engine_binding import _engine_binary_candidates

    if engine_path is None:
        return None
    engine_path = Path(engine_path)
    candidates = (
        (engine_path,)
        if engine_path.is_file()
        else _engine_binary_candidates(engine_path)
    )
    found = [
        (
            candidate.name
            if candidate == engine_path
            else candidate.relative_to(engine_path).as_posix(),
            sha256_file(candidate),
        )
        for candidate in candidates
        if _path_state(candidate) == "file"
    ]
    if not found:
        return None
    return hashlib.sha256(_canonical(found)).hexdigest()


def composer_sha256(composer_path: Path | None) -> str | None:
    """Digest of the composer executable, or unknown without one."""

    if composer_path is None or _path_state(Path(composer_path)) != "file":
        return None
    return sha256_file(Path(composer_path))
