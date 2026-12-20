"""Select a waiver for an added path from what its validation looked for.

A full audit with a per-waiver trace (`validation_waiver_read_trace`, with
probes) records three sets for each waiver W:

- ``opened(W)``: repository files that validation opened;
- ``probed(W)``: absent repository paths whose existence validation tested;
- ``listed(W)``: directories that validation listed, apart from the scans
  that the scope's place and rule-name rules already decide.

An added path P can change W's result only by a route that one of these
records. P selects W when at least one holds:

1. P is in ``opened(W)`` or in ``probed(W)``;
2. P creates a directory that is in ``probed(W)`` (for example an added
   ``7/2024/e.yaml`` creates ``7/2024``);
3. the directory whose entries P changes, the deepest ancestor of P that
   is a directory of the protected base tree, is in ``listed(W)``.

The place and rule-name rules of the scope still select independently; the
union is selected. Everything fails closed: a trace of another verifier
commit or another tree, a verifier commit that is not the commit of the
running code, a trace that counted an existence test it did not hook, an
added path in the parent process's shared record, or an added path whose
base directories cannot be established forces the full audit. A waiver with
no record in the trace is selected.
"""

from __future__ import annotations

import importlib.metadata
import json
import re
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

EXISTENCE_TRACE_SCHEMA = "axiom-encode/validation-waiver-existence-trace/v1"
_COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_TREE_RE = re.compile(r"[0-9a-f]{40}")
_SETS = ("opened", "probed", "listed")


@dataclass(frozen=True)
class WaiverProbes:
    """One waiver's recorded sets, with every path case-folded."""

    opened: frozenset[str]
    probed: frozenset[str]
    listed: frozenset[str]


@dataclass(frozen=True)
class ExistenceTrace:
    verifier_commit: str
    tree_id: str
    checkout: str
    shared: WaiverProbes
    waivers: Mapping[str, WaiverProbes]


@dataclass(frozen=True)
class AddedPath:
    """Where an added path lands, against the base tree."""

    label: str
    path: str
    created: frozenset[str]
    anchor: str


def build_existence_trace(
    *,
    verifier_commit: str,
    tree_id: str,
    checkout: str,
    shared: Mapping[str, Any],
    waivers: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Return the JSON record that a trace-writing full audit stores."""

    def segment(value: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "opened": sorted(value.get("opened", ())),
            "probed": sorted(value.get("probed", ())),
            "listed": sorted(value.get("listed", ())),
            "listed_modeled": {
                kind: sorted(paths)
                for kind, paths in sorted(dict(value.get("listed_modeled", {})).items())
            },
            "unhooked": dict(sorted(dict(value.get("unhooked", {})).items())),
            "opened_index_only": sorted(value.get("opened_index_only", ())),
        }

    return {
        "schema": EXISTENCE_TRACE_SCHEMA,
        "verifier_commit": verifier_commit,
        "tree_id": tree_id,
        "checkout": checkout,
        "unhooked": sum(
            int(count)
            for value in (shared, *waivers.values())
            for count in dict(value.get("unhooked", {})).values()
        ),
        "shared": segment(shared),
        "waivers": {path: segment(waivers[path]) for path in sorted(waivers)},
    }


def _canonical(path: object, *, label: str) -> str:
    if not isinstance(path, str):
        raise ValueError(f"existence trace {label} is not a path")
    pure = PurePosixPath(path)
    if path == "":
        return ""
    if (
        pure.is_absolute()
        or pure.as_posix() != path
        or any(part in {"", ".", ".."} for part in pure.parts)
    ):
        raise ValueError(f"existence trace {label} is not canonical: {path!r}")
    return path


def _probes(value: object, *, label: str) -> tuple[WaiverProbes, int]:
    if not isinstance(value, Mapping):
        raise ValueError(f"existence trace record of {label} is not an object")
    sets: dict[str, frozenset[str]] = {}
    for name in _SETS:
        entries = value.get(name)
        if not isinstance(entries, list):
            raise ValueError(f"existence trace {name} of {label} is not a list")
        sets[name] = frozenset(
            _canonical(entry, label=f"{name} entry of {label}").casefold()
            for entry in entries
        )
    unhooked = value.get("unhooked")
    if not isinstance(unhooked, Mapping) or any(
        not isinstance(count, int) or isinstance(count, bool) or count < 0
        for count in unhooked.values()
    ):
        raise ValueError(f"existence trace unhooked counts of {label} are invalid")
    return WaiverProbes(**sets), sum(unhooked.values())


def load_existence_trace(
    raw: object,
    *,
    verifier_commit: str | None,
    base_tree_id: str | None,
    checkout: str,
) -> ExistenceTrace:
    """Return a trace that may decide this run, or raise ``ValueError``.

    The trace must come from the same verifier commit, from the protected base
    tree itself, from a checkout of the same name, and must record no
    existence test that its hooks did not cover.
    """

    if not isinstance(raw, Mapping) or raw.get("schema") != EXISTENCE_TRACE_SCHEMA:
        raise ValueError("existence trace has no supported schema")
    if verifier_commit is None or not _COMMIT_RE.fullmatch(verifier_commit):
        raise ValueError("the running verifier commit was not given")
    recorded_commit = raw.get("verifier_commit")
    if recorded_commit != verifier_commit:
        raise ValueError(
            f"existence trace is from verifier commit {recorded_commit!r}, "
            f"not {verifier_commit}"
        )
    if base_tree_id is None or not _TREE_RE.fullmatch(base_tree_id):
        raise ValueError("the protected base tree id was not given")
    if raw.get("tree_id") != base_tree_id:
        raise ValueError(
            f"existence trace is of tree {raw.get('tree_id')!r}, not of the "
            f"protected base tree {base_tree_id}"
        )
    if raw.get("checkout") != checkout:
        raise ValueError(
            f"existence trace is of checkout {raw.get('checkout')!r}, not {checkout}"
        )
    shared, unhooked = _probes(raw.get("shared"), label="the shared record")
    records = raw.get("waivers")
    if not isinstance(records, Mapping):
        raise ValueError("existence trace waivers are not an object")
    waivers: dict[str, WaiverProbes] = {}
    for path, value in records.items():
        canonical = _canonical(path, label="waiver path")
        waivers[canonical], count = _probes(value, label=canonical)
        unhooked += count
    if raw.get("unhooked") != unhooked:
        raise ValueError("existence trace unhooked total does not match its records")
    if unhooked:
        raise ValueError(
            f"existence trace counted {unhooked} existence test(s) that it did not hook"
        )
    return ExistenceTrace(
        verifier_commit=verifier_commit,
        tree_id=base_tree_id,
        checkout=checkout,
        shared=shared,
        waivers=waivers,
    )


def added_path(base_is_directory: Callable[[str], bool], path: str) -> AddedPath:
    """Return the directories an added path creates, and the one it changes.

    ``base_is_directory`` answers from the protected base tree, never from
    the audited working tree, where an untracked file could stand in for a
    directory that the base does not have.
    """

    parts = PurePosixPath(path).parts
    created: list[str] = []
    anchor = ""
    for depth in range(len(parts) - 1, 0, -1):
        directory = "/".join(parts[:depth])
        if base_is_directory(directory):
            anchor = directory
            break
        created.append(directory)
    return AddedPath(
        label=path,
        path=path.casefold(),
        created=frozenset(directory.casefold() for directory in created),
        anchor=anchor.casefold(),
    )


def running_verifier_commit() -> str | None:
    """Return the commit of the axiom-encode code that is running, or None.

    An install from a VCS URL records the commit in ``direct_url.json``; the
    record counts only when the distribution's files are the imported ones.
    A source checkout (an editable install) answers with its Git ``HEAD``,
    and only when the package is tracked there, no tracked file differs from
    ``HEAD`` and no untracked or ignored file is in the package except
    ``__pycache__`` bytecode, which the interpreter writes as it imports and
    checks against its source. Anything else is unknown.
    """

    package = Path(__file__).resolve().parent
    try:
        distribution = importlib.metadata.distribution("axiom-encode")
        located = Path(distribution.locate_file("axiom_encode/__init__.py"))
        if located.resolve().parent == package:
            payload = json.loads(distribution.read_text("direct_url.json") or "null")
            vcs = payload.get("vcs_info") if isinstance(payload, dict) else None
            commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
            return (
                commit
                if isinstance(commit, str) and _COMMIT_RE.fullmatch(commit)
                else None
            )
    except (importlib.metadata.PackageNotFoundError, OSError, TypeError, ValueError):
        pass

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(package), *arguments],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout.strip()

    try:
        head = git("rev-parse", "HEAD")
        # The package itself must be tracked: a copy dropped into another
        # repository would otherwise answer with that repository's HEAD.
        git("ls-files", "--error-unmatch", "--", str(package / "__init__.py"))
        changed = git("status", "--porcelain", "--untracked-files=no")
        # Ignored files can run too (a legacy ``.pyc``, a ``.pth``, an
        # extension module); only cache bytecode is expected.
        untracked = git(
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--ignored",
            "--",
            str(package),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if changed or not _COMMIT_RE.fullmatch(head):
        return None
    if any(not _cache_bytecode(line) for line in untracked.splitlines()):
        return None
    return head


def _cache_bytecode(status_line: str) -> bool:
    """Whether a ``git status`` line is an ignored ``__pycache__`` ``.pyc``."""

    if not status_line.startswith("!! "):
        return False
    parts = PurePosixPath(status_line[3:]).parts
    return (
        len(parts) >= 2
        and parts[-2] == "__pycache__"
        and parts[-1].endswith(".pyc")
        and "__pycache__" not in parts[:-2]
    )


def existence_reasons(probes: WaiverProbes, added: AddedPath) -> list[str]:
    """Return why one added path can change one waiver's result."""

    reasons: list[str] = []
    if added.path in probes.opened:
        reasons.append(f"validation opened added path: {added.label}")
    if added.path in probes.probed:
        reasons.append(f"validation tested whether added path exists: {added.label}")
    created = sorted(added.created & probes.probed)
    if created:
        reasons.append(
            f"validation tested whether directory {created[0]} exists, which "
            f"added path creates: {added.label}"
        )
    if added.anchor in probes.listed:
        reasons.append(
            f"validation listed directory {added.anchor or '.'}, whose entries "
            f"added path changes: {added.label}"
        )
    return reasons
