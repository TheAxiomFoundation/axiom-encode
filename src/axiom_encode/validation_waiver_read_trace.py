"""Record which repository paths a waiver audit opens, for the shadow record.

The incremental waiver scope classifies some repository paths as never read by
an audit (`validation_waiver_scope.audit_unread_class`). That classification is
a claim about the validator. This module lets the audit check the claim on the
tree it really audits: while a trace is active, every path under the audit root
that this process, or one of its audit workers, opens is recorded. The shadow
record then names every recorded path of an unread class.

The trace is report-only. It is active only when the audit was asked for the
incremental shadow record. It never changes what a module computes.

Limits: the engine child process and the composer are not traced. A path that
is only examined with `stat` or tested for existence, and a directory that is
only listed, are not recorded: checkout admission lists every directory of the
checkout. A listing and an existence test read names and file types, which
change only when a path is added, deleted or replaced by another file type.
The scope forces the full audit for an added path of an unread class, for a
deleted path, for a symbolic link and for a path that is not a regular file.
"""

from __future__ import annotations

import os
import sys

_root: str | None = None
_opened: set[str] = set()
_hooked = False


def _relative(raw: object) -> str | None:
    root = _root
    if root is None or raw is None or isinstance(raw, int):
        return None
    try:
        text = os.fspath(raw)  # type: ignore[arg-type]
    except TypeError:
        return None
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    try:
        path = os.path.realpath(text)
    except (OSError, ValueError):
        return None
    if path.startswith(root + os.sep):
        return path[len(root) + 1 :].replace(os.sep, "/")
    return None


def _hook(event: str, args: tuple) -> None:
    if _root is None:
        return
    if event == "open":
        relative = _relative(args[0] if args else None)
        if relative:
            _opened.add(relative)


def start(root: str | os.PathLike[str]) -> None:
    """Start recording paths under ``root``. An audit hook cannot be removed;
    it records only while a root is set."""

    global _root, _hooked
    _opened.clear()
    _root = os.path.realpath(os.fspath(root))
    if not _hooked:
        sys.addaudithook(_hook)
        _hooked = True


def active() -> bool:
    return _root is not None


def drain() -> frozenset[str]:
    """Return the paths recorded since the last call, and forget them."""

    recorded = frozenset(_opened)
    _opened.clear()
    return recorded


def merge(paths: frozenset[str] | set[str]) -> None:
    """Add paths recorded by an audit worker to this process's record."""

    if _root is not None:
        _opened.update(paths)


def stop() -> frozenset[str]:
    """Stop recording and return everything recorded."""

    global _root
    recorded = drain()
    _root = None
    return recorded


def pool_arguments() -> dict[str, object]:
    """Arguments that make each audit worker record for the same root.

    Empty when no trace is active, so the worker pool is then created exactly
    as without this module.
    """

    if _root is None:
        return {}
    return {"initializer": start, "initargs": (_root,)}
