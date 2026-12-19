"""Record which repository paths a waiver audit opens, for the shadow record.

The incremental waiver scope classifies some repository paths as never read by
an audit (`validation_waiver_scope.audit_unread_class`). That classification is
a claim about the validator. This module lets the audit check the claim on the
tree it really audits: while a trace is active, every path under the audit root
that this process, or one of its audit workers, opens is recorded. The shadow
record then names every recorded path of an unread class.

The trace is report-only. It is active only when the audit was asked for the
incremental shadow record or for a per-waiver trace. It never changes what a
module computes.

**Per-waiver trace.** With ``probes=True`` the trace also records, for each
audited waiver:

- ``probed``: the absent repository paths whose existence validation tested
  through ``os.stat``, ``os.lstat``, ``os.path.exists``, ``os.path.isfile``,
  ``os.path.isdir``, ``Path.exists``, ``Path.is_file`` or ``Path.is_dir``;
- ``listed``: the directories that validation listed, except the listings
  inside the scans whose answers the scope's place and rule-name rules decide
  (``MODELED_LISTINGS``), which are kept apart in ``listed_modeled``;
- ``unhooked``: counts of existence tests that the hooks do not record as a
  probe: ``os.access`` of a repository path, a listing of an absent
  repository path, a stat relative to a directory descriptor, and a failure
  of the trace itself. The scope forces the full audit for any nonzero count.

Each waiver is then audited in a fresh spawned worker process
(``pool_arguments``), so no cache carries one waiver's probe into another.
What the audit's parent process records is shared by every waiver.

Limits: the engine child process and the composer are not traced; the scope
keeps their static read sets. A call that reaches ``os.stat`` through a
reference bound before the hooks were installed is not recorded.
"""

from __future__ import annotations

import collections
import functools
import multiprocessing
import os
import pathlib
import posixpath
import sys
import threading
from typing import Any

# Validator functions whose directory listings the incremental scope models by
# place or by rule name (`validation_waiver_scope._waiver_selection_reasons`
# and `_search_reason`), and the checkout admission walk, which an added
# regular file cannot change (the scope refuses an added symlink). A listing
# from any other function is recorded in ``listed``.
MODELED_LISTINGS = {
    "_rulespec_executable_index_for_roots": "index",
    "find_sibling_rule_name_collision_issues": "sibling",
    "find_child_fragment_reencoding_issues": "child",
    "find_missing_child_exception_import_issues": "child",
    "_same_section_output_terms": "section",
    "_reject_rulespec_checkout_symlinks": "admission",
    "_reject_rulespec_checkout_symlinks_memoized": "admission",
}

_root: str | None = None
_opened: set[str] = set()
_hooked = False
_probing = False
_probes_installed = False
# What this process itself opened, apart from what workers reported.
_own_opened: set[str] = set()
_probed: set[str] = set()
_listed: set[str] = set()
_listed_modeled: dict[str, set[str]] = {}
_unhooked: collections.Counter[str] = collections.Counter()
# Files opened inside the placement index, and files opened anywhere else.
_index_opened: set[str] = set()
_other_opened: set[str] = set()
_waivers: dict[str, dict[str, Any]] = {}
_local = threading.local()
_lock = threading.RLock()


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
    if path == root:
        return ""
    if path.startswith(root + os.sep):
        return path[len(root) + 1 :].replace(os.sep, "/")
    return None


def _modeled_listing() -> str | None:
    frame = sys._getframe(1)
    while frame is not None:
        kind = MODELED_LISTINGS.get(frame.f_code.co_name)
        if kind is not None:
            return kind
        frame = frame.f_back
    return None


def _in_index() -> bool:
    frame = sys._getframe(1)
    while frame is not None:
        if MODELED_LISTINGS.get(frame.f_code.co_name) == "index":
            return True
        frame = frame.f_back
    return False


def _busy() -> bool:
    return getattr(_local, "busy", False)


def _count_unhooked(label: str) -> None:
    with _lock:
        _unhooked[label] += 1


def _hook(event: str, args: tuple) -> None:
    if _root is None or _busy():
        return
    _local.busy = True
    try:
        if event == "open":
            relative = _relative(args[0] if args else None)
            if relative:
                index = _probing and _in_index()
                with _lock:
                    _opened.add(relative)
                    _own_opened.add(relative)
                    if _probing:
                        (_index_opened if index else _other_opened).add(relative)
        elif _probing and event in {"os.scandir", "os.listdir"}:
            raw = args[0] if args else None
            if raw is None:
                raw = "."
            relative = _relative(raw)
            if relative is None:
                return
            if not os.path.isdir(raw):
                _count_unhooked(f"{event} of an absent path")
                return
            kind = _modeled_listing()
            with _lock:
                if kind is None:
                    _listed.add(relative)
                else:
                    _listed_modeled.setdefault(kind, set()).add(relative)
    except Exception:
        # An audit hook must not raise. A lost record is counted, and the
        # scope then forces the full audit.
        if _probing:
            _count_unhooked("trace hook error")
    finally:
        _local.busy = False


def _record_probe(raw: object) -> None:
    try:
        relative = _relative(raw)
    except Exception:
        _count_unhooked("trace probe error")
        return
    if relative:
        with _lock:
            _probed.add(relative)


def _absent(raw: object) -> bool:
    try:
        os.stat(raw)  # type: ignore[arg-type]
    except (FileNotFoundError, NotADirectoryError):
        return True
    except (OSError, TypeError, ValueError):
        return False
    return False


def _stat_hook(original):
    @functools.wraps(original)
    def stat(path, *args, **kwargs):
        if _root is None or not _probing or _busy():
            return original(path, *args, **kwargs)
        _local.busy = True
        try:
            if kwargs.get("dir_fd") is not None:
                _count_unhooked(f"os.{original.__name__} with dir_fd")
                return original(path, *args, **kwargs)
            try:
                return original(path, *args, **kwargs)
            except (FileNotFoundError, NotADirectoryError):
                _record_probe(path)
                raise
        finally:
            _local.busy = False

    return stat


def _test_hook(original):
    @functools.wraps(original)
    def test(path, *args, **kwargs):
        if _root is None or not _probing or _busy():
            return original(path, *args, **kwargs)
        _local.busy = True
        try:
            result = original(path, *args, **kwargs)
            if not result and _absent(path):
                _record_probe(path)
            return result
        finally:
            _local.busy = False

    return test


def _unhooked_hook(original, label: str):
    @functools.wraps(original)
    def call(path, *args, **kwargs):
        if _root is not None and _probing and not _busy():
            _local.busy = True
            try:
                if _relative(path) is not None:
                    _count_unhooked(label)
            except Exception:
                _count_unhooked("trace probe error")
            finally:
                _local.busy = False
        return original(path, *args, **kwargs)

    return call


def _install_probes() -> None:
    """Install the existence hooks once per process. They record only while a
    probing trace is active; otherwise each calls straight through."""

    global _probes_installed
    if _probes_installed:
        return
    os.stat = _stat_hook(os.stat)
    os.lstat = _stat_hook(os.lstat)
    for name in ("exists", "isfile", "isdir"):
        setattr(posixpath, name, _test_hook(getattr(posixpath, name)))
    for name in ("exists", "is_file", "is_dir"):
        setattr(pathlib.Path, name, _test_hook(getattr(pathlib.Path, name)))
    os.access = _unhooked_hook(os.access, "os.access")
    _probes_installed = True


def start(root: str | os.PathLike[str], probes: bool = False) -> None:
    """Start recording paths under ``root``. An audit hook cannot be removed;
    it records only while a root is set. With ``probes`` the existence hooks
    record too."""

    global _root, _hooked, _probing
    with _lock:
        _opened.clear()
        _own_opened.clear()
        _waivers.clear()
    _clear_segment()
    _root = os.path.realpath(os.fspath(root))
    _probing = bool(probes)
    if _probing:
        _install_probes()
    if not _hooked:
        sys.addaudithook(_hook)
        _hooked = True


def active() -> bool:
    return _root is not None


def probing() -> bool:
    return _root is not None and _probing


def drain() -> frozenset[str]:
    """Return the paths recorded since the last call, and forget them."""

    with _lock:
        recorded = frozenset(_opened)
        _opened.clear()
    return recorded


def merge(paths: frozenset[str] | set[str]) -> None:
    """Add paths recorded by an audit worker to this process's record."""

    if _root is not None:
        with _lock:
            _opened.update(paths)


def _clear_segment() -> None:
    with _lock:
        _probed.clear()
        _listed.clear()
        _listed_modeled.clear()
        _unhooked.clear()
        _index_opened.clear()
        _other_opened.clear()


def drain_segment(opened: frozenset[str] | set[str] = frozenset()) -> dict[str, Any]:
    """Return the probes this process recorded since the last segment.

    ``opened`` is the segment's own record of opened paths.
    """

    with _lock:
        segment = {
            "opened": sorted(opened),
            "probed": sorted(_probed),
            "listed": sorted(_listed),
            "listed_modeled": {
                kind: sorted(paths) for kind, paths in sorted(_listed_modeled.items())
            },
            "unhooked": dict(sorted(_unhooked.items())),
            # Files that only the placement index opened: a result key uses
            # the index lookups for them, not their bytes.
            "opened_index_only": sorted(_index_opened - _other_opened),
        }
    _clear_segment()
    return segment


def record_waiver(path: str, segment: dict[str, Any]) -> None:
    """Keep one waiver's segment, recorded by the worker that audited it."""

    if _root is None or not _probing:
        return
    with _lock:
        earlier = _waivers.get(path)
        if earlier is None:
            _waivers[path] = segment
            return
        # The same module audited twice in one run: keep both records.
        # A file is index-only when no record opened it anywhere else.
        index_only = set(earlier.get("opened_index_only", ())) | set(
            segment.get("opened_index_only", ())
        )
        elsewhere = (
            set(earlier["opened"]) - set(earlier.get("opened_index_only", ()))
        ) | (set(segment["opened"]) - set(segment.get("opened_index_only", ())))
        earlier["opened_index_only"] = sorted(index_only - elsewhere)
        for key in ("opened", "probed", "listed"):
            earlier[key] = sorted(set(earlier[key]) | set(segment[key]))
        for kind, paths in segment["listed_modeled"].items():
            earlier["listed_modeled"][kind] = sorted(
                set(earlier["listed_modeled"].get(kind, ())) | set(paths)
            )
        counts = collections.Counter(earlier["unhooked"])
        counts.update(segment["unhooked"])
        earlier["unhooked"] = dict(sorted(counts.items()))


def waiver_segments() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return this process's own segment (``shared``) and the waivers' segments.

    Everything the parent process itself recorded is shared by all waivers.
    """

    with _lock:
        own_opened = set(_own_opened)
        waivers = {path: _waivers[path] for path in sorted(_waivers)}
    return drain_segment(own_opened), waivers


def stop() -> frozenset[str]:
    """Stop recording and return everything recorded."""

    global _root, _probing
    recorded = drain()
    _root = None
    _probing = False
    return recorded


def pool_arguments() -> dict[str, object]:
    """Arguments that make each audit worker record for the same root.

    Empty when no trace is active, so the worker pool is then created exactly
    as without this module. A probing trace runs each task in a fresh spawned
    process, so a cache of one waiver's validation never answers another
    waiver's existence test unrecorded.
    """

    if _root is None:
        return {}
    if not _probing:
        return {"initializer": start, "initargs": (_root,)}
    return {
        "initializer": start,
        "initargs": (_root, True),
        "mp_context": multiprocessing.get_context("spawn"),
        "max_tasks_per_child": 1,
    }
